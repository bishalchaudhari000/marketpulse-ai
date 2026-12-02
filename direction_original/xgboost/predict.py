# =============================================================================
# File: predict.py
# Purpose: Generate predictions using an ensemble of gradient boosting trees.
#
# Design Decisions:
# - Supports numerical decision nodes.
# - Navigates individual trees recursively.
# - Combines tree outputs using a configurable learning rate.
# - Includes an initial prediction score (base_score).
# - Uses sigmoid to convert raw scores into probabilities.
# - Uses a classification threshold of 0.5.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.xgboost.sigmoid import sigmoid


def predictSingle(tree, x):

    # Return the weight when reaching a leaf
    if tree["type"] == "leaf":
        return tree["weight"]

    feature = tree["feature"]
    threshold = tree["threshold"]

    # Navigate the tree
    if x[feature] <= threshold:
        return predictSingle(tree["left"], x)

    else:
        return predictSingle(tree["right"], x)


def predictTree(tree, X):

    X = np.asarray(X, dtype=float)

    if X.ndim == 1:
        X = X.reshape(1, -1)

    # Generate numerical predictions from one tree
    return np.asarray([
        predictSingle(tree, x) for x in X
    ])


def predictScores(trees, X, learning_rate=0.1,
                  base_score=0.0):

    X = np.asarray(X, dtype=float)

    if X.ndim == 1:
        X = X.reshape(1, -1)

    # Initialize raw prediction scores
    scores = np.full(X.shape[0], base_score, dtype=float)

    # Combine contributions from all trees
    for tree in trees:

        scores += learning_rate * predictTree(tree, X)

    return scores


def predict(trees, X, learning_rate=0.1,
            base_score=0.0):

    # Calculate raw ensemble scores
    scores = predictScores(
        trees, X, learning_rate, base_score
    )

    # Convert scores into probabilities
    probabilities = sigmoid(scores)

    # Convert probabilities into class labels
    predictions = (probabilities >= 0.5).astype(int)

    return predictions, probabilities