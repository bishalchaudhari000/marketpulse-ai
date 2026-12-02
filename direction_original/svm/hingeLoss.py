# =============================================================================
# File: hingeLoss.py
# Purpose: Compute hinge loss and the regularized SVM objective.
#
# Design Decisions:
# - Supports binary classification with labels -1 and +1.
# - Uses vectorized NumPy operations.
# - Includes L2 weight regularization to control model complexity.
# - Does not regularize the bias term.
# - Supports configurable regularization parameter C.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np


def hingeLoss(y, scores):

    y = np.asarray(y, dtype=float).reshape(-1)
    scores = np.asarray(scores, dtype=float).reshape(-1)

    if len(y) != len(scores):
        raise ValueError("Labels and scores have different lengths.")

    if not np.all(np.isin(y, [-1, 1])):
        raise ValueError("SVM labels must be -1 or +1.")

    losses = np.maximum(0, 1 - y * scores)

    return losses


def objectiveFunction(w, b, X, y, C=1.0):

    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float).reshape(-1)

    # Calculate decision scores
    scores = X @ w + b

    # Calculate hinge losses
    losses = hingeLoss(y, scores)

    # Calculate weight regularization
    regularization = 0.5 * np.sum(w ** 2)

    # Calculate the complete SVM objective
    objective = regularization + C * np.sum(losses)

    return objective