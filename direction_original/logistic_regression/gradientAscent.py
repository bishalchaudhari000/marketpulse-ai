# =============================================================================
# File: gradientAscent.py
# Purpose: Learn Logistic Regression parameters using gradient ascent.
#
# Based on: Professor's gradientAscent.m from COMPE 510.
#
# Design Decisions:
# - Preserves the professor's original function signature.
# - Uses maximum likelihood estimation.
# - Updates beta using the gradient of the log-likelihood.
# - Supports configurable learning rates and iteration counts.
# - Records log-likelihood history for convergence analysis.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.logistic_regression.likelihoodFunction import likelihoodFunction


def gradientAscent(X, y, beta, alpha, num_iters):
    beta = np.asarray(beta, dtype=float).copy()

    l_history = np.zeros(num_iters)

    for iteration in range(num_iters):

        # Compute log-likelihood and gradient
        l, grad = likelihoodFunction(beta, X, y)

        # Update model parameters
        beta = beta + alpha * grad

        # Record log-likelihood after the update
        l_history[iteration], _ = likelihoodFunction(beta, X, y)

    return beta, l_history