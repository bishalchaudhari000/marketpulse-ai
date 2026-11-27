# =============================================================================
# File: likelihoodFunction.py
# Purpose: Compute the average log-likelihood and its gradient.
#
# Based on: Professor's likelihoodFunction.m from COMPE 510.
#
# Design Decisions:
# - Preserves the professor's original function signature.
# - Computes the average log-likelihood over all training observations.
# - Returns the gradient with the same dimensions as beta.
# - Uses vectorized NumPy operations.
# - Uses numerically stable log-likelihood calculations.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.logistic_regression.sigmoid import sigmoid


def likelihoodFunction(beta, X, y):
    beta = np.asarray(beta, dtype=float)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)

    num_train = X.shape[0]

    # Linear combination
    z = X @ beta.reshape(-1)

    # Predicted probabilities
    h = sigmoid(z)

    # Average log-likelihood
    l = np.mean(y * z - np.logaddexp(0, z))

    # Gradient of the average log-likelihood
    grad = X.T @ (y - h) / num_train

    return l, grad.reshape(beta.shape)