# =============================================================================
# File: decision_tree.py
# Purpose: Coordinate the complete Decision Tree classification algorithm.
#
# Based on: COMPE 510, Assignment 6 - Decision Trees.
#
# Design Decisions:
# - Reuses previously implemented Decision Tree functions.
# - Accepts already prepared training and testing datasets.
# - Supports Gini, entropy and classification error criteria.
# - Supports numerical and categorical attributes.
# - Provides configurable stopping conditions to control overfitting.
# - Returns training accuracy, testing accuracy and predictions.
# - Maintains a similar interface to Logistic Regression.
# - Independent of the dataset and prediction application.
# - Does not require feature normalization.
# =============================================================================

import numpy as np

from direction_original.decision_tree.buildTree import buildTree
from direction_original.decision_tree.predict import predict


def decision_tree(
    X_train, y_train, X_test, y_test,
    X_latest=None,
    criterion="gini",
    categorical_features=None,
    max_depth=5,
    min_samples_split=2,
    min_samples_leaf=1
):

    # =========================================================
    # Part 1: Data Preparation
    # =========================================================

    X_train = np.asarray(X_train, dtype=object)
    X_test = np.asarray(X_test, dtype=object)

    y_train = np.asarray(y_train).reshape(-1)
    y_test = np.asarray(y_test).reshape(-1)

    # =========================================================
    # Part 2: Train Decision Tree
    # =========================================================

    tree = buildTree(
        X_train,
        y_train,
        criterion=criterion,
        categorical_features=categorical_features,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf
    )

    # =========================================================
    # Part 3: Evaluate Performance
    # =========================================================

    train_predictions, _ = predict(tree, X_train)

    predictions, probabilities = predict(tree, X_test)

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
            tree, X_latest
        )

    return {
        "tree": tree,
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "predictions": predictions,
        "probabilities": probabilities,
        "latest_prediction": latest_prediction,
        "latest_probability": latest_probability
    }
