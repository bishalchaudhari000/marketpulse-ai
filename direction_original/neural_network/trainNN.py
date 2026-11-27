# =============================================================================
# File: trainNN.py
# Purpose: Train a Neural Network using backpropagation.
#
# Based on: Professor's trainNN.m from COMPE 510.
#
# Design Decisions:
# - Preserves the professor's original function signature.
# - Supports a single hidden layer.
# - Uses sigmoid activation in both layers.
# - Updates weights after each training observation.
# - Includes bias terms in both layers.
# - Uses squared error as the cost function.
# - Records the average cost after each epoch.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.neural_network.sigmoid import sigmoid


def trainNN(X, y, beta1, beta2, alpha, num_epochs):

    X = np.asarray(X, dtype=float)
    beta1 = np.asarray(beta1, dtype=float).copy()
    beta2 = np.asarray(beta2, dtype=float).copy()

    n = X.shape[0]
    num_hidden = beta1.shape[0]
    num_output = beta2.shape[0]

    y = np.asarray(y, dtype=float).reshape(n, num_output)

    J_history = np.zeros(num_epochs)

    for epoch in range(num_epochs):

        Jd = 0.0

        for d in range(n):

            # =================================================
            # Step 1: Forward propagation
            # =================================================

            # Input layer with bias
            a1 = np.insert(X[d], 0, 1.0)

            # Hidden layer
            z2 = beta1 @ a1
            h = sigmoid(z2)

            # Hidden layer with bias
            a2 = np.insert(h, 0, 1.0)

            # Output layer
            z3 = beta2 @ a2
            output = sigmoid(z3)

            # =================================================
            # Step 2: Calculate output error terms
            # =================================================

            delta3 = (y[d] - output) * output * (1 - output)

            # =================================================
            # Step 3: Calculate hidden error terms
            # =================================================

            delta2 = (
                beta2[:, 1:].T @ delta3
            ) * h * (1 - h)

            # =================================================
            # Step 4: Update the weights
            # =================================================

            beta1 = beta1 + alpha * np.outer(delta2, a1)

            beta2 = beta2 + alpha * np.outer(delta3, a2)

            # Calculate squared error
            Jd += np.sum((y[d] - output) ** 2)

        # Average cost for the current epoch
        J_history[epoch] = Jd / (2 * n)

    return beta1, beta2, J_history
