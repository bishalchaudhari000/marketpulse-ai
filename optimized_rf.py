# =============================================================================
# File: optimized_rf.py
# Purpose: Return-based Random Forest regression.
#
# Based on COMPE 510 Experiments 2-5.
#
# Design decisions:
# - Predicts percentage returns instead of absolute prices.
# - Uses four historical daily returns.
# - Restricts tree depth to reduce overfitting.
# - Preserves chronological training and testing.
# - Converts predicted returns back into closing prices.
# =============================================================================

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


def predict_optimized_rf(close, train_index, test_index):

    close = close.squeeze()
    returns = close.pct_change()

    features = pd.DataFrame({
        f"return_{lag}": returns.shift(lag)
        for lag in range(1, 5)
    })

    columns = list(features.columns)

    features["target"] = returns
    features["previous_close"] = close.shift(1)
    features["actual_price"] = close

    features = features.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    train = features.loc[train_index]
    test = features.loc[test_index]

    # =====================================================
    # Train optimized Random Forest
    # =====================================================

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=1
    )

    model.fit(
        train[columns],
        train["target"]
    )

    # =====================================================
    # Evaluate historical predictions
    # =====================================================

    predicted_returns = model.predict(
        test[columns]
    )

    predicted_prices = (
        test["previous_close"].to_numpy()
        * (1 + predicted_returns)
    )

    mae = mean_absolute_error(
        test["actual_price"],
        predicted_prices
    )

    accuracy = np.mean(
        np.sign(test["target"].to_numpy())
        == np.sign(predicted_returns)
    ) * 100

    # =====================================================
    # Predict next trading day's closing price
    # =====================================================

    latest = pd.DataFrame([{
        f"return_{lag}": float(returns.iloc[-lag])
        for lag in range(1, 5)
    }])

    next_return = model.predict(latest)[0]

    next_price = float(close.iloc[-1]) * (
        1 + next_return
    )

    result = {
        "predicted_price": round(float(next_price), 2),
        "test_mae": round(float(mae), 2),
        "directional_accuracy": round(float(accuracy), 2)
    }

    return result, predicted_prices

