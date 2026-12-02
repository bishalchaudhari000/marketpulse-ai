# =============================================================================
# File: xgboost.py
# Purpose: Coordinate the complete XGBoost-style classification algorithm.
#
# Design Decisions:
# - Implements second-order gradient boosting for binary classification.
# - Reuses previously implemented gradient boosting functions.
# - Accepts already prepared training and testing datasets.
# - Supports configurable tree and regularization hyperparameters.
# - Returns trained trees, accuracy, probabilities and loss history.
# - Maintains a similar interface to our other classification algorithms.
# - Independent of the dataset and prediction application.
# - Does not require feature normalization.
# =============================================================================

import numpy as np

from direction_original.xgboost.trainXGBoost import trainXGBoost
from direction_original.xgboost.predict import predict


def xgboost(
    X_train, y_train, X_test, y_test,
    X_latest=None,
    num_trees=100,
    learning_rate=0.1,
    max_depth=3,
    reg_lambda=1.0,
    gamma=0.0,
    min_child_weight=1.0,
    base_score=0.0
):

    # =========================================================
    # Part 1: Data Preparation
    # =========================================================

    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)

    y_train = np.asarray(y_train).reshape(-1)
    y_test = np.asarray(y_test).reshape(-1)

    # =========================================================
    # Part 2: Gradient Boosting Training
    # =========================================================

    trees, loss_history = trainXGBoost(
        X_train, y_train,
        num_trees=num_trees,
        learning_rate=learning_rate,
        max_depth=max_depth,
        reg_lambda=reg_lambda,
        gamma=gamma,
        min_child_weight=min_child_weight,
        base_score=base_score
    )

    # =========================================================
    # Part 3: Evaluate Performance
    # =========================================================

    train_predictions, _ = predict(
        trees, X_train, learning_rate, base_score
    )

    predictions, probabilities = predict(
        trees, X_test, learning_rate, base_score
    )

    train_accuracy = 100 * np.mean(
        train_predictions == y_train
    )

    test_accuracy = 100 * np.mean(
        predictions == y_test
    )

    # Predict new observations, if provided
    latest_prediction = None
    latest_probability = None

    if X_latest is not None:

        latest_prediction, latest_probability = predict(
            trees, X_latest, learning_rate, base_score
        )

    return {
        "trees": trees,
        "learning_rate": learning_rate,
        "base_score": base_score,
        "loss_history": loss_history,
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "predictions": predictions,
        "probabilities": probabilities,
        "latest_prediction": latest_prediction,
        "latest_probability": latest_probability
    }