# =============================================================================
# File: predict.py
# Purpose: Generate binary predictions using learned Logistic Regression
#          parameters.
#
# Based on: Professor's predict.m from COMPE 510.
#
# Design Decisions:
# - Preserves compatibility with the professor's original function signature.
# - Uses the sigmoid function to calculate probabilities.
# - Uses a default classification threshold of 0.5.
# - Returns binary predictions containing zeros and ones.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.logistic_regression.sigmoid import sigmoid


def predict(beta, X, threshold=0.5):
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Classification threshold must be between 0 and 1.")

    beta = np.asarray(beta, dtype=float).reshape(-1)
    X = np.asarray(X, dtype=float)

    # Calculate predicted probabilities
    probabilities = sigmoid(X @ beta)

    # Convert probabilities into binary predictions
    p = (probabilities >= threshold).astype(int)

    return p
