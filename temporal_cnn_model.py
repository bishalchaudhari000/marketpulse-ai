"""
Temporal Convolutional Network (TCN) for next-day price prediction.

This is the project's third model beyond the course material, alongside
the LSTM (price) and XGBoost-style boosting (direction).

How it differs from the LSTM
----------------------------
* Architecture: instead of a recurrent layer that reads the sequence one
  step at a time, a TCN slides learned filters over the whole window at
  once. "Causal" padding means each output only sees past days, never
  future ones, and "dilated" filters skip days (1, 2, 4, 8 apart) so four
  small layers can still see the full 30-day window.
* Target: the LSTM predicts the next closing *price* from five scaled
  prices. Like the original Random Forest, a price-level model can
  struggle when prices move outside the range it was trained on. The TCN
  predicts the next daily *return* (percentage change) instead, which
  stays in a similar range whatever the price level, and converts it
  back into a price:

      predicted_price = previous_close * (1 + predicted_return)

* Evaluation: like every model in the project, it is compared with the
  persistence baseline (tomorrow's price = today's price) on the same
  test days.

Receptive field
---------------
With kernel size k and dilations d_1..d_n, the last output can see
1 + (k - 1) * (d_1 + ... + d_n) past days. Here: 1 + 2 * (1+2+4+8) = 31,
which covers the 30-day input window.
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import yfinance as yf

from keras import Model
from keras.callbacks import EarlyStopping
from keras.layers import Add, Conv1D, Cropping1D, Dense, Dropout, Flatten, Input
from keras.losses import Huber
from keras.models import load_model
from keras.optimizers import Adam
from sklearn.metrics import mean_absolute_error

from market_data_utils import remove_incomplete_current_day


MODEL_DIR = Path(__file__).resolve().parent / "saved_models"
MODEL_DIR.mkdir(exist_ok=True)

# Change this whenever the architecture or data preparation changes, so
# saved models built the old way are retrained instead of reused.
MODEL_CONFIG_VERSION = 1

HISTORY_PERIOD = "5y"
LOOKBACK = 30
FILTERS = 32
KERNEL_SIZE = 3
DILATIONS = (1, 2, 4, 8)
DROPOUT = 0.1
LEARNING_RATE = 0.001
MAX_EPOCHS = 100
BATCH_SIZE = 32
PATIENCE = 10
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.10
MIN_PRICES = 300
SEED = 42


# ==========================================
# MODEL
# ==========================================

def receptive_field(kernel_size=None, dilations=None):
    """How many past days the final output can see."""
    kernel_size = kernel_size or KERNEL_SIZE
    dilations = dilations or DILATIONS
    return 1 + (kernel_size - 1) * sum(dilations)


def build_temporal_cnn(lookback=LOOKBACK):
    """
    Stack of dilated causal convolution blocks with residual connections,
    followed by a small dense head that outputs one scaled return.
    """
    if receptive_field() < lookback:
        raise ValueError("The network cannot see the whole input window")

    inputs = Input(shape=(lookback, 1))
    x = inputs

    for dilation in DILATIONS:
        residual = x

        x = Conv1D(
            FILTERS,
            KERNEL_SIZE,
            padding="causal",
            dilation_rate=dilation,
            activation="relu"
        )(x)
        x = Dropout(DROPOUT)(x)

        # Residual connection: add the block's input back to its output.
        # A 1x1 convolution matches the channel count the first time.
        if residual.shape[-1] != FILTERS:
            residual = Conv1D(FILTERS, 1)(residual)

        x = Add()([x, residual])

    # Keep only the last time step: the summary of the whole window.
    x = Cropping1D((lookback - 1, 0))(x)
    x = Flatten()(x)
    x = Dense(16, activation="relu")(x)
    outputs = Dense(1)(x)

    model = Model(inputs, outputs, name="temporal_cnn")

    # Huber loss is less sensitive to rare, very large daily moves than MSE.
    model.compile(optimizer=Adam(LEARNING_RATE), loss=Huber())

    return model


# ==========================================
# DATA PREPARATION
# ==========================================

def daily_returns(close):
    """Daily percentage returns, indexed by the day each return ends."""
    return close.pct_change().dropna()


def make_windows(scaled_returns, lookback=LOOKBACK):
    """
    Turn a 1-D array of returns into model inputs and targets.

    Sample j uses returns [j, j + lookback) to predict return j + lookback,
    so every input is strictly earlier than its target.
    """
    values = np.asarray(scaled_returns, dtype="float32")

    if len(values) <= lookback:
        raise ValueError("Not enough returns for one input window")

    X = np.stack([
        values[i - lookback:i]
        for i in range(lookback, len(values))
    ])[..., np.newaxis]

    y = values[lookback:]

    return X, y


def split_points(sample_count):
    """Chronological 70% / 10% / 20% split of the samples."""
    train_end = int(sample_count * TRAIN_FRACTION)
    val_end = int(sample_count * (TRAIN_FRACTION + VALIDATION_FRACTION))

    return train_end, val_end


def returns_to_prices(previous_close, predicted_returns):
    """Convert predicted returns back into closing prices."""
    return np.asarray(previous_close) * (1 + np.asarray(predicted_returns))


def prepare_data(close, lookback=LOOKBACK):
    """
    Build scaled windows and everything needed to turn predictions back
    into prices. Scaling statistics come from the training period only,
    so no information from the validation or test periods leaks in.
    """
    close = close.dropna().astype(float)

    if len(close) < MIN_PRICES:
        raise ValueError("Not enough historical prices for the Temporal CNN")

    returns = daily_returns(close)
    sample_count = len(returns) - lookback
    train_end, val_end = split_points(sample_count)

    # Training targets are returns[lookback : lookback + train_end].
    training_returns = returns.iloc[:lookback + train_end]
    mean = float(training_returns.mean())
    std = float(training_returns.std())

    if not np.isfinite(std) or std == 0:
        raise ValueError("Returns have no variation")

    scaled = (returns.to_numpy() - mean) / std
    X, y = make_windows(scaled, lookback)

    target_dates = returns.index[lookback:]
    previous_close = close.shift(1).loc[target_dates].to_numpy()
    actual_close = close.loc[target_dates].to_numpy()

    latest_window = scaled[-lookback:].reshape(1, lookback, 1).astype("float32")

    return {
        "X": X,
        "y": y,
        "mean": mean,
        "std": std,
        "train_end": train_end,
        "val_end": val_end,
        "target_dates": target_dates,
        "previous_close": previous_close,
        "actual_close": actual_close,
        "latest_window": latest_window,
        "latest_close": float(close.iloc[-1]),
        "latest_date": str(close.index[-1].date())
    }


def load_closes(ticker):
    data = yf.download(
        ticker,
        period=HISTORY_PERIOD,
        auto_adjust=True,
        progress=False
    )
    data = remove_incomplete_current_day(data)

    if data.empty:
        raise ValueError("No stock data found")

    close = data["Close"]

    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    return close.dropna()


# ==========================================
# EVALUATION
# ==========================================

def evaluate(model, prepared):
    """Dollar MAE per split, baseline MAE and directional accuracy."""
    scaled_predictions = model.predict(prepared["X"], verbose=0).flatten()
    predicted_returns = scaled_predictions * prepared["std"] + prepared["mean"]

    predicted_prices = returns_to_prices(
        prepared["previous_close"], predicted_returns
    )

    actual = prepared["actual_close"]
    previous = prepared["previous_close"]
    train_end, val_end = prepared["train_end"], prepared["val_end"]

    def mae(start, end):
        return float(mean_absolute_error(actual[start:end], predicted_prices[start:end]))

    test = slice(val_end, None)

    actual_direction = np.sign(actual[test] - previous[test])
    predicted_direction = np.sign(predicted_prices[test] - previous[test])

    return {
        "training_mae": mae(0, train_end),
        "validation_mae": mae(train_end, val_end),
        "test_mae": mae(val_end, None),
        "baseline_test_mae": float(mean_absolute_error(actual[test], previous[test])),
        "directional_accuracy": float(np.mean(actual_direction == predicted_direction) * 100),
        "test_predictions": [
            {
                "date": str(day.date()),
                "actual": round(float(a), 2),
                "predicted": round(float(p), 2)
            }
            for day, a, p in zip(
                prepared["target_dates"][test], actual[test], predicted_prices[test]
            )
        ]
    }


def train(prepared):
    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)

    X, y = prepared["X"], prepared["y"]
    train_end, val_end = prepared["train_end"], prepared["val_end"]

    model = build_temporal_cnn(X.shape[1])

    model.fit(
        X[:train_end],
        y[:train_end],
        validation_data=(X[train_end:val_end], y[train_end:val_end]),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=False,
        callbacks=[EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            restore_best_weights=True
        )],
        verbose=0
    )

    return model


# ==========================================
# PREDICTION
# ==========================================

def _paths(ticker):
    return (
        MODEL_DIR / f"{ticker}_temporal_cnn.keras",
        MODEL_DIR / f"{ticker}_temporal_cnn.json"
    )


def predict_temporal_cnn(ticker, force_retrain=False, closes=None):
    """
    Predict the next trading day's closing price.

    A trained model is saved per ticker and reused until a new trading
    day's data arrives (or the configuration version changes).
    `closes` lets tests pass prices instead of downloading them.
    """
    ticker = ticker.upper().strip()

    if not ticker or not ticker.replace(".", "").replace("-", "").isalnum():
        raise ValueError("Invalid ticker symbol")

    close = load_closes(ticker) if closes is None else closes
    prepared = prepare_data(close)

    model_path, meta_path = _paths(ticker)
    meta = None

    if model_path.exists() and meta_path.exists() and not force_retrain:
        with open(meta_path, "r") as file:
            saved = json.load(file)

        if (
            saved.get("config_version") == MODEL_CONFIG_VERSION
            and saved.get("latest_date") == prepared["latest_date"]
        ):
            meta = saved

    if meta is not None:
        print(f"Loading saved Temporal CNN for {ticker}")
        model = load_model(model_path)
    else:
        print(f"Training new Temporal CNN for {ticker}")
        model = train(prepared)

        meta = {
            "config_version": MODEL_CONFIG_VERSION,
            "latest_date": prepared["latest_date"],
            "mean": prepared["mean"],
            "std": prepared["std"],
            **evaluate(model, prepared)
        }

        model.save(model_path)

        with open(meta_path, "w") as file:
            json.dump(meta, file, indent=2)

    # Scale the latest window with the statistics the model was trained on.
    latest_returns = prepared["latest_window"] * prepared["std"] + prepared["mean"]
    latest_window = (latest_returns - meta["mean"]) / meta["std"]

    scaled_return = float(model.predict(latest_window, verbose=0)[0][0])
    predicted_return = scaled_return * meta["std"] + meta["mean"]
    next_price = prepared["latest_close"] * (1 + predicted_return)

    return {
        "ticker": ticker,
        "predicted_price": round(float(next_price), 2),
        "predicted_return_pct": round(predicted_return * 100, 4),
        "training_mae": round(meta["training_mae"], 2),
        "validation_mae": round(meta["validation_mae"], 2),
        "test_mae": round(meta["test_mae"], 2),
        "baseline_test_mae": round(meta["baseline_test_mae"], 2),
        "directional_accuracy": round(meta["directional_accuracy"], 2),
        "latest_date": prepared["latest_date"],
        "test_predictions": meta["test_predictions"]
    }


if __name__ == "__main__":
    result = predict_temporal_cnn("AAPL", force_retrain=True)
    result.pop("test_predictions")
    print(json.dumps(result, indent=2))
