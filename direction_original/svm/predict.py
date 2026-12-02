# =============================================================================
# File: predict.py
# Purpose: Generate predictions using a trained Support Vector Machine.
#
# Design Decisions:
# - Supports linear binary classification.
# - Calculates decision scores using learned weights and bias.
# - Uses zero as the classification threshold.
# - Returns class labels -1 and +1.
# - Supports single and multiple observations.
# - Returns decision scores for additional analysis.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np


def decisionFunction(w, b, X):

    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float).reshape(-1)

    if X.ndim == 1:
        X = X.reshape(1, -1)

    # Calculate decision scores
    scores = X @ w + b

    return scores


def predict(w, b, X):

    # Calculate decision scores
    scores = decisionFunction(w, b, X)

    # Convert scores into binary class labels
    predictions = np.where(scores >= 0, 1, -1)

    return predictions