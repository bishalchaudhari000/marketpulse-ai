
import numpy as np
import pandas as pd
import yfinance as yf

from datetime import datetime
from zoneinfo import ZoneInfo
from threading import Lock
from threadpoolctl import threadpool_limits
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix
)

from direction_original.feature_engineering import (
    create_features,
    FEATURE_COLUMNS
)

from direction_original.svm.svm import svm
from direction_original.decision_tree.decision_tree import decision_tree
from direction_original.xgboost.xgboost import xgboost


MODELS = {
    "svm": svm,
    "decision_tree": decision_tree,
    "xgboost": xgboost
}

TRAINING_LOCK = Lock()


def prepare_direction_data(ticker):

    end = datetime.now(
        ZoneInfo("America/New_York")
    ).date()

    start = (
        pd.Timestamp(end) - pd.DateOffset(years=3)
    ).date()

    raw = yf.download(
        ticker,
        start=str(start),
        end=str(end),
        auto_adjust=True,
        progress=False,
        threads=False
    )

    if raw.empty:
        raise ValueError("No historical stock data available.")

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw = raw.sort_index()

    raw.index = pd.DatetimeIndex(
        raw.index
    ).tz_localize(None)

    raw = raw.loc[~raw.index.duplicated(keep="last")]

    required = ["Open", "High", "Low", "Close", "Volume"]

    if not set(required).issubset(raw.columns):
        raise ValueError("Missing required stock data.")

    if not np.isfinite(raw[required].to_numpy()).all():
        raise ValueError("Historical data contains invalid values.")

    if (raw[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("Invalid historical prices.")

    # Original next-day classification target.

    future_close = raw["Close"].shift(-1)

    raw["Target"] = (
        future_close > raw["Close"]
    ).astype("Int64")

    raw.loc[future_close.isna(), "Target"] = None

    # Reuse our original feature engineering.

    data = create_features(raw)

    data[FEATURE_COLUMNS] = data[FEATURE_COLUMNS].replace(
        [np.inf, -np.inf], np.nan
    )

    data = data.dropna(subset=FEATURE_COLUMNS)

    if data.empty or data.index[-1] != raw.index[-1]:
        raise ValueError("Latest stock features are unavailable.")

    latest = data[FEATURE_COLUMNS].tail(1)

    labeled = data.dropna(subset=["Target"])

    X = labeled[FEATURE_COLUMNS]
    y = labeled["Target"].astype(int)

    # Original chronological split and one-day gap.

    split = int(len(X) * 0.80)
    train_end = split - 1

    if train_end < 100 or len(X) - split < 20:
        raise ValueError("Insufficient historical observations.")

    X_train = X.iloc[:train_end]
    X_test = X.iloc[split:]

    y_train = y.iloc[:train_end]
    y_test = y.iloc[split:]

    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("Both direction classes are required.")

    return X_train, X_test, y_train, y_test, latest


def predict_direction(ticker, model_key):

    ticker = ticker.strip().upper()

    if model_key not in MODELS:
        raise ValueError("Unsupported classification algorithm.")

    # Only run one classifier at a time.

    with TRAINING_LOCK:

        Xtr, Xte, ytr, yte, latest = (
            prepare_direction_data(ticker)
        )

        with threadpool_limits(limits=1):

            # Original algorithm and default hyperparameters.

            result = MODELS[model_key](
                Xtr, ytr, Xte, yte, latest
            )

        predictions = np.asarray(
            result["predictions"]
        ).reshape(-1)

        actual = yte.to_numpy()

        majority = int(
            np.bincount(ytr.to_numpy()).argmax()
        )

        baseline = np.full(len(actual), majority)

        prediction = int(
            np.asarray(
                result["latest_prediction"]
            ).reshape(-1)[0]
        )

        if prediction not in (0, 1):
            raise ValueError("Invalid classification output.")


        extra = {}

        if model_key == "decision_tree":
            node = result["tree"]
            row = latest.iloc[0]
            path = []

            while node["type"] != "leaf":
                feature = int(node["feature"])
                value = float(row.iloc[feature])
                threshold = float(node["threshold"])
                left = value <= threshold

                path.append({
                    "feature": str(FEATURE_COLUMNS[feature]),
                    "value": value,
                    "threshold": threshold,
                    "branch": "<=" if left else ">",
                    "gain": float(node["gain"])
                })

                node = node["left"] if left else node["right"]

            p0 = float(node["probabilities"].get(0, 0))
            p1 = float(node["probabilities"].get(1, 0))

            entropy = -sum(
                p * np.log2(p)
                for p in [p0, p1] if p > 0
            )

            extra["tree_explanation"] = {
                "down_probability": p0,
                "up_probability": p1,
                "confidence": max(p0, p1),
                "gini": 1 - p0**2 - p1**2,
                "entropy": float(entropy),
                "classification_error": 1 - max(p0, p1),
                "samples": int(node["samples"]),
                "depth": int(node["depth"]),
                "majority_class": int(node["prediction"]),
                "path": path
            }

        return {
            **extra,
            "ticker": ticker,
            "model": model_key,
            "as_of": str(latest.index[-1].date()),
            "forecast_horizon": 1,
            "feature_count": len(FEATURE_COLUMNS),
            "prediction": (
                "UP" if prediction == 1
                else "DOWN OR UNCHANGED"
            ),
            "train_accuracy": round(
                float(result["train_accuracy"]), 2
            ),
            "test_accuracy": round(
                100 * accuracy_score(actual, predictions), 2
            ),
            "balanced_accuracy": round(
                100 * balanced_accuracy_score(
                    actual, predictions
                ), 2
            ),
            "majority_baseline_accuracy": round(
                100 * accuracy_score(actual, baseline), 2
            ),
            "majority_baseline_balanced_accuracy": round(
                100 * balanced_accuracy_score(actual, baseline), 2
            ),
            "training_samples": len(Xtr),
            "testing_samples": len(Xte),
            "training_start": str(Xtr.index[0].date()),
            "training_end": str(Xtr.index[-1].date()),
            "testing_start": str(Xte.index[0].date()),
            "testing_end": str(Xte.index[-1].date()),
            "confusion_matrix": confusion_matrix(
                actual, predictions, labels=[0, 1]
            ).tolist()
        }

