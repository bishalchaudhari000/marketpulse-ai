# =============================================================================
# File: evaluateAccuracy.py
# Purpose: Evaluate the classification accuracy of a trained Neural Network.
#
# Based on: Professor's evaluateAccuracy.m from COMPE 510.
#
# Design Decisions:
# - Preserves the professor's original function signature.
# - Reuses our existing predict() function.
# - Uses a classification threshold of 0.5.
# - Returns accuracy as a percentage between 0 and 100.
# - Validates prediction and label dimensions.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.neural_network.predict import predict


def evaluateAccuracy(beta1, beta2, X, y):

    y = np.asarray(y).reshape(-1)

    if len(y) == 0:
        raise ValueError("Evaluation dataset is empty.")

    # Generate predicted probabilities
    p = predict(beta1, beta2, X)

    if p.shape != (len(y), 1):
        raise ValueError("Expected one output per observation.")

    # Convert probabilities into binary predictions
    predictions = (p.reshape(-1) >= 0.5).astype(int)

    # Calculate percentage of correct predictions
    accuracy = 100 * np.mean(predictions == y)

    return accuracy