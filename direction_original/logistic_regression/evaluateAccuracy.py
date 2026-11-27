# =============================================================================
# File: evaluateAccuracy.py
# Purpose: Evaluate the prediction accuracy of a trained model.
#
# Based on: Professor's evaluateAccuracy.m from COMPE 510.
#
# Design Decisions:
# - Preserves compatibility with the professor's original function signature.
# - Uses our existing predict() function.
# - Returns accuracy as a percentage between 0 and 100.
# - Validates the number of testing examples.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.logistic_regression.predict import predict


def evaluateAccuracy(beta, X, y, threshold=0.5):
    y = np.asarray(y).reshape(-1)

    # Number of testing examples
    num = len(y)

    if num == 0:
        raise ValueError("Testing dataset is empty.")

    # Generate predictions
    p = predict(beta, X, threshold=threshold)

    if len(p) != num:
        raise ValueError("Predictions and labels have different lengths.")

    # Calculate percentage of correct predictions
    accuracy = 100 * np.sum(p == y) / num

    return accuracy
