# =============================================================================
# File: evaluateAccuracy.py
# Purpose: Evaluate the classification accuracy of a trained SVM.
#
# Design Decisions:
# - Reuses our existing predict() function.
# - Supports binary class labels -1 and +1.
# - Returns accuracy as a percentage between 0 and 100.
# - Validates prediction and label dimensions.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.svm.predict import predict


def evaluateAccuracy(w, b, X, y):

    y = np.asarray(y).reshape(-1)

    if len(y) == 0:
        raise ValueError("Evaluation dataset is empty.")

    if not np.all(np.isin(y, [-1, 1])):
        raise ValueError("SVM labels must be -1 or +1.")

    # Generate predictions
    predictions = predict(w, b, X)

    if len(predictions) != len(y):
        raise ValueError("Predictions and labels have different lengths.")

    # Calculate percentage of correct predictions
    accuracy = 100 * np.mean(predictions == y)

    return accuracy