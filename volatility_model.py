import numpy as np
import pandas as pd
import yfinance as yf

from datetime import date
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits


START_DATE = "2016-11-26"
TRAINING_CUTOFF = pd.Timestamp("2024-01-01")
HORIZON = 5

FEATURES = [
    "Return_1D",
    "Return_5D",
    "Return_20D",
    "SMA_Ratio_5",
    "SMA_Ratio_20",
    "Volatility_20D",
    "Volume_Ratio",
    "Daily_Range",
    "Open_Close_Return",
    "Past_Volatility_5D",
    "Past_Volatility_20D"
]


def prepare_volatility_data(ticker):

    data = yf.download(
        ticker,
        start=START_DATE,
        end=date.today().isoformat(),
        auto_adjust=True,
        progress=False,
        threads=False
    )

    if data.empty:
        raise ValueError("No historical stock data available.")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.sort_index()

    data.index = pd.DatetimeIndex(
        data.index
    ).tz_localize(None)

    close = data["Close"].astype(float)
    volume = data["Volume"].astype(float)

    returns = close.pct_change()
    log_returns = np.log(close).diff()
    squared = log_returns.pow(2)

    frame = pd.DataFrame(index=data.index)

    # Historical price features

    frame["Return_1D"] = returns
    frame["Return_5D"] = close.pct_change(5)
    frame["Return_20D"] = close.pct_change(20)

    frame["SMA_Ratio_5"] = (
        close / close.rolling(5).mean() - 1
    )

    frame["SMA_Ratio_20"] = (
        close / close.rolling(20).mean() - 1
    )

    frame["Volatility_20D"] = (
        returns.rolling(20).std()
    )

    # Volume and trading-range features

    frame["Volume_Ratio"] = (
        volume / volume.rolling(20).mean()
    )

    frame["Daily_Range"] = (
        (data["High"] - data["Low"]) / data["Open"]
    )

    frame["Open_Close_Return"] = (
        close / data["Open"] - 1
    )

    # Historical realized volatility

    frame["Past_Volatility_5D"] = np.sqrt(
        squared.rolling(5).mean()
    )

    frame["Past_Volatility_20D"] = np.sqrt(
        squared.rolling(20).mean()
    )

    # Future five-session volatility target

    frame["Future_Volatility"] = np.sqrt(
        squared.rolling(HORIZON).mean()
    ).shift(-HORIZON)

    frame["Target_End"] = pd.Series(
        frame.index,
        index=frame.index
    ).shift(-HORIZON)

    frame = frame.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return frame


def fit_volatility_model(training, latest, threshold):

    if len(training) < 252:
        raise ValueError(
            "Insufficient historical training data."
        )

    X_train = training[FEATURES]

    y_train = (
        training["Future_Volatility"] > threshold
    ).astype(int)

    if y_train.nunique() < 2:
        raise ValueError(
            "Both volatility classes are required."
        )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    )

    # Limit computational load

    with threadpool_limits(limits=1):

        model.fit(X_train, y_train)

        probability = float(
            model.predict_proba(latest[FEATURES])[0, 1]
        )

        prediction = int(
            model.predict(latest[FEATURES])[0]
        )

    return {
        "prediction": (
            "High Volatility"
            if prediction == 1
            else "Low Volatility"
        ),
        "high_volatility_probability": round(
            probability * 100, 2
        ),
        "training_samples": int(len(training)),
        "training_start": str(
            training.index.min().date()
        ),
        "training_end": str(
            training.index.max().date()
        )
    }


def predict_volatility(ticker):

    ticker = ticker.strip().upper()

    frame = prepare_volatility_data(ticker)

    # Keep rows with complete historical features

    valid = frame.dropna(subset=FEATURES)

    if valid.empty:
        raise ValueError(
            "Insufficient historical input features."
        )

    latest = valid.iloc[[-1]]
    forecast_date = latest.index[-1]

    if forecast_date < TRAINING_CUTOFF:
        raise ValueError(
            "Recent historical data is unavailable."
        )

    labeled = valid.dropna(
        subset=["Future_Volatility", "Target_End"]
    )

    # Fixed model: use only outcomes known before cutoff

    fixed_training = labeled[
        labeled["Target_End"] < TRAINING_CUTOFF
    ]

    if len(fixed_training) < 252:
        raise ValueError(
            "Insufficient pre-2024 training history."
        )

    # Keep the original threshold fixed

    threshold = float(
        fixed_training["Future_Volatility"].median()
    )

    # Expanding model: monthly retraining
    # Only include outcomes known before month origin

    month_dates = valid.index[
        valid.index.to_period("M")
        == forecast_date.to_period("M")
    ]

    month_origin = month_dates[0]

    expanding_training = labeled[
        labeled["Target_End"] < month_origin
    ]

    fixed = fit_volatility_model(
        fixed_training,
        latest,
        threshold
    )

    expanding = fit_volatility_model(
        expanding_training,
        latest,
        threshold
    )

    return {
        "ticker": ticker,
        "as_of": str(forecast_date.date()),
        "forecast_horizon": HORIZON,
        "feature_count": len(FEATURES),
        "volatility_threshold_percent": round(
            threshold * 100, 4
        ),
        "recent_volatility_percent": round(
            float(
                latest["Past_Volatility_5D"].iloc[0]
            ) * 100, 4
        ),
        "expanding_month_origin": str(
            month_origin.date()
        ),
        "models": {
            "Fixed Logistic Regression": fixed,
            "Expanding Logistic Regression": expanding
        }
    }

