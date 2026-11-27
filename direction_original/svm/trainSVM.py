# =============================================================================
# File: trainSVM.py
# Purpose: Train a linear soft-margin Support Vector Machine.
#
# Design Decisions:
# - Implements batch subgradient descent using NumPy.
# - Minimizes the regularized hinge-loss objective.
# - Initializes weights and bias to zero.
# - Supports configurable learning rate and regularization parameter C.
# - Uses a decreasing learning rate for improved convergence.
# - Does not regularize the bias term.
# - Records objective history for convergence analysis.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.svm.hingeLoss import objectiveFunction


def trainSVM(X, y, C=1.0, alpha=0.1, num_iters=5000):

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)

    n, m = X.shape

    if len(y) != n:
        raise ValueError("Features and labels have different lengths.")

    if not np.all(np.isin(y, [-1, 1])):
        raise ValueError("SVM labels must be -1 or +1.")

    if C <= 0 or alpha <= 0 or num_iters < 1:
        raise ValueError("Invalid training hyperparameters.")

    # Initialize model parameters
    w = np.zeros(m)
    b = 0.0

    J_history = np.zeros(num_iters)

    for iteration in range(num_iters):

        # Calculate decision scores
        scores = X @ w + b

        # Calculate functional margins
        margins = y * scores

        # Identify observations violating the margin
        mask = margins < 1

        # Compute subgradients
        grad_w = w - C * (X[mask].T @ y[mask])
        grad_b = -C * np.sum(y[mask])

        # Calculate decreasing learning rate
        learning_rate = alpha / (n * np.sqrt(iteration + 1))

        # Update model parameters
        w = w - learning_rate * grad_w
        b = b - learning_rate * grad_b

        # Record the objective after each update
        J_history[iteration] = objectiveFunction(w, b, X, y, C)

    return w, b, J_history