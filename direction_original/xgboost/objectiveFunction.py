# =============================================================================
# File: objectiveFunction.py
# Purpose: Compute binary cross-entropy loss, gradients and Hessians.
#
# Design Decisions:
# - Supports binary classification with labels 0 and 1.
# - Uses binary logistic loss.
# - Computes first-order and second-order derivatives.
# - Uses numerically stable loss calculations.
# - Uses vectorized NumPy operations.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.xgboost.sigmoid import sigmoid


def objectiveFunction(y, scores):

    y = np.asarray(y, dtype=float).reshape(-1)
    scores = np.asarray(scores, dtype=float).reshape(-1)

    if len(y) != len(scores):
        raise ValueError("Labels and scores have different lengths.")

    if len(y) == 0:
        raise ValueError("Dataset is empty.")

    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("Labels must be 0 or 1.")

    # Convert raw scores into probabilities
    p = sigmoid(scores)

    # Calculate average binary cross-entropy loss
    loss = np.mean(np.logaddexp(0, scores) - y * scores)

    # Calculate first-order derivatives
    gradients = p - y

    # Calculate second-order derivatives
    hessians = p * (1 - p)

    return loss, gradients, hessians