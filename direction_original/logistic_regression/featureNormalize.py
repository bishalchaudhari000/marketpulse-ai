# =============================================================================
# File: featureNormalize.py
# Purpose: Normalize input features for Logistic Regression.
#
# Based on: Professor's original featureNormalize.m from COMPE 510.
#
# Design Decisions:
# - Normalizes each feature independently.
# - Computes the mean and standard deviation from training data.
# - Allows reuse of normalization parameters for testing and prediction.
# - Prevents division by zero for constant features.
# - Rejects insufficient samples when estimating sample standard deviation.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np


def featureNormalize(X, mu=None, sigma=None):
    X = np.asarray(X, dtype=float)

    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Features must be a nonempty two-dimensional array.")

    if sigma is None and X.shape[0] < 2:
        raise ValueError("At least two training observations are required to estimate sample standard deviation.")

    if mu is None:
        mu = np.mean(X, axis=0)

    if sigma is None:
        sigma = np.std(X, axis=0, ddof=1)

    sigma = np.where(sigma == 0, 1, sigma)

    X_norm = (X - mu) / sigma

    return X_norm, mu, sigma
