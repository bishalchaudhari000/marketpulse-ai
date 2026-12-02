# =============================================================================
# File: classificationError.py
# Purpose: Compute classification error and weighted classification error.
#
# Based on: COMPE 510, Assignment 6 - Decision Trees, Problem 2(e).
#
# Design Decisions:
# - Supports binary and multiclass classification.
# - Supports binary and multiway attribute splits.
# - Determines the predicted class using the majority class.
# - Returns error rates between 0 and 1.
# - Handles empty groups safely.
# - Groups related functions to avoid unnecessary files.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np


def classificationError(y):
    y = np.asarray(y).reshape(-1)

    if len(y) == 0:
        return 0.0

    # Count observations in each class
    classes, counts = np.unique(y, return_counts=True)

    # Calculate class probabilities
    probabilities = counts / len(y)

    # Calculate classification error
    error = 1 - np.max(probabilities)

    return error


def weightedClassificationError(groups):
    total = sum(len(group) for group in groups)

    if total == 0:
        return 0.0

    weighted_error = 0.0

    for group in groups:

        # Calculate the weight of each group
        weight = len(group) / total

        # Add the group's contribution
        weighted_error += weight * classificationError(group)

    return weighted_error
