# =============================================================================
# File: predict.py
# Purpose: Generate predictions using a Random Forest ensemble.
#
# Design Decisions:
# - Navigates individual decision trees recursively.
# - Combines individual tree predictions using majority voting.
# - Calculates the fraction of trees voting for class 1.
# - Supports binary classification with labels 0 and 1.
# - Resolves tied votes in favor of class 0.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np


def predictSingle(tree, x):

    # Return the prediction when reaching a leaf
    if tree["type"] == "leaf":
        return tree["prediction"]

    feature = tree["feature"]
    threshold = tree["threshold"]

    # Navigate the tree
    if x[feature] <= threshold:
        return predictSingle(tree["left"], x)

    else:
        return predictSingle(tree["right"], x)


def predictTree(tree, X):

    X = np.asarray(X)

    if X.ndim == 1:
        X = X.reshape(1, -1)

    return np.asarray([
        predictSingle(tree, x) for x in X
    ])


def predict(trees, X):

    if len(trees) == 0:
        raise ValueError("Random Forest contains no trees.")

    # Collect predictions from every tree
    votes = np.asarray([
        predictTree(tree, X) for tree in trees
    ])

    # Calculate fraction of votes for class 1
    probabilities = np.mean(votes, axis=0)

    # Determine majority class
    predictions = (probabilities > 0.5).astype(int)

    return predictions, probabilities
