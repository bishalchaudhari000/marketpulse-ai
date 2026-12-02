# =============================================================================
# File: predict.py
# Purpose: Generate predictions using a trained Decision Tree.
#
# Based on: COMPE 510, Assignment 6 - Decision Trees, Problem 1(i).
#
# Design Decisions:
# - Supports numerical and categorical decision nodes.
# - Navigates the tree recursively until reaching a leaf.
# - Returns predicted classes and their estimated probabilities.
# - Uses the current node's majority class for unseen categories.
# - Supports binary and multiclass classification.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np


def predictSingle(tree, x):

    # Leaf node: return prediction and probabilities
    if tree["type"] == "leaf":
        return tree["prediction"], tree["probabilities"]

    feature = tree["feature"]

    # Numerical attribute
    if tree["type"] == "numerical":

        if float(x[feature]) <= tree["threshold"]:
            return predictSingle(tree["left"], x)

        else:
            return predictSingle(tree["right"], x)

    # Categorical attribute
    if tree["type"] == "categorical":

        value = x[feature]

        if value in tree["children"]:
            return predictSingle(tree["children"][value], x)

        # Fallback for an unseen category
        return tree["prediction"], tree["probabilities"]

    raise ValueError("Unknown tree node type.")


def predict(tree, X):

    X = np.asarray(X, dtype=object)

    if X.ndim == 1:
        X = X.reshape(1, -1)

    predictions = []
    probabilities = []

    # Classify each observation
    for x in X:

        prediction, probability = predictSingle(tree, x)

        predictions.append(prediction)
        probabilities.append(probability)

    return np.asarray(predictions), probabilities