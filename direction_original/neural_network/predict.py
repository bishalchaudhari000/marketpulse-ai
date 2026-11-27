# =============================================================================
# File: predict.py
# Purpose: Generate predictions using a trained Neural Network.
#
# Based on: Professor's predict.m from COMPE 510.
#
# Design Decisions:
# - Preserves the professor's original function signature.
# - Performs forward propagation without updating weights.
# - Includes bias terms in both layers.
# - Uses sigmoid activation in both layers.
# - Returns estimated probabilities rather than binary labels.
# - Supports single and multiple observations.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.neural_network.sigmoid import sigmoid


def predict(beta1, beta2, X):

    X = np.asarray(X, dtype=float)

    if X.ndim == 1:
        X = X.reshape(1, -1)

    beta1 = np.asarray(beta1, dtype=float)
    beta2 = np.asarray(beta2, dtype=float)

    # Input layer with bias
    a1 = np.column_stack((np.ones(X.shape[0]), X))

    # Hidden layer
    z2 = a1 @ beta1.T
    h = sigmoid(z2)

    # Hidden layer with bias
    a2 = np.column_stack((np.ones(h.shape[0]), h))

    # Output layer
    z3 = a2 @ beta2.T
    p = sigmoid(z3)

    return p