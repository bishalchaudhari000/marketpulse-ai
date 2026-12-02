# =============================================================================
# File: random_forest.py
# Purpose: Coordinate the complete Random Forest classification algorithm.
#
# Design Decisions:
# - Uses bootstrap sampling and random feature selection.
# - Combines decision trees through majority voting.
# - Accepts already prepared training and testing datasets.
# - Supports configurable hyperparameters.
# - Returns trained trees, accuracy, predictions and vote fractions.
# - Stores bootstrap indices for future out-of-bag evaluation.
# - Maintains a similar interface to our other classification algorithms.
# - Does not require feature normalization.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.random_forest.trainRandomForest import trainRandomForest
from direction_original.random_forest.predict import predict


def random_forest(
    X_train, y_train, X_test, y_test,
    X_latest=None,
    num_trees=100,
    max_depth=5,
    max_features=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42
):

    # =========================================================
    # Part 1: Data Preparation
    # =========================================================

    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)

    y_train = np.asarray(y_train).reshape(-1)
    y_test = np.asarray(y_test).reshape(-1)

    if X_train.ndim != 2 or X_test.ndim != 2:
        raise ValueError("Features must be two-dimensional.")

    if len(X_train) != len(y_train):
        raise ValueError("Invalid training dimensions.")

    if len(X_test) != len(y_test) or len(y_test) == 0:
        raise ValueError("Invalid testing dimensions.")

    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError("Inconsistent number of features.")

    if not np.all(np.isfinite(X_test)):
        raise ValueError("Testing features must be finite.")

    if not np.all(np.isin(y_test, [0, 1])):
        raise ValueError("Testing labels must be 0 or 1.")

    # =========================================================
    # Part 2: Random Forest Training
    # =========================================================

    trees, bootstrap_indices = trainRandomForest(
        X_train,
        y_train,
        num_trees=num_trees,
        max_depth=max_depth,
        max_features=max_features,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state
    )

    # =========================================================
    # Part 3: Evaluate Performance
    # =========================================================

    train_predictions, _ = predict(trees, X_train)

    predictions, probabilities = predict(trees, X_test)

    train_accuracy = 100 * np.mean(
        train_predictions == y_train
    )

    test_accuracy = 100 * np.mean(
        predictions == y_test
    )

    # =========================================================
    # Part 4: Predict New Observations
    # =========================================================

    latest_prediction = None
    latest_probability = None

    if X_latest is not None:

        X_latest = np.atleast_2d(
            np.asarray(X_latest, dtype=float)
        )

        if X_latest.shape[1] != X_train.shape[1]:
            raise ValueError("Invalid number of prediction features.")

        if not np.all(np.isfinite(X_latest)):
            raise ValueError("Prediction features must be finite.")

        latest_prediction, latest_probability = predict(
            trees, X_latest
        )

    return {
        "trees": trees,
        "bootstrap_indices": bootstrap_indices,
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "predictions": predictions,
        "probabilities": probabilities,
        "latest_prediction": latest_prediction,
        "latest_probability": latest_probability
    }
