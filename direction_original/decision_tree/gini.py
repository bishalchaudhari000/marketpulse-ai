# =============================================================================
# File: gini.py
# Purpose: Compute Gini impurity and weighted Gini impurity.
#
# Based on: COMPE 510, Assignment 6 - Decision Trees, Problem 1.
#
# Design Decisions:
# - Supports binary and multiclass classification.
# - Supports binary and multiway attribute splits.
# - Uses NumPy for class counts and mathematical operations.
# - Handles empty groups safely.
# - Independent of the dataset and prediction application.
# - Includes both Gini and weighted Gini to avoid unnecessary files.
# =============================================================================

import numpy as np


def gini(y):
    y = np.asarray(y).reshape(-1)

    if len(y) == 0:
        return 0.0

    # Count observations in each class
    classes, counts = np.unique(y, return_counts=True)

    # Calculate class probabilities
    probabilities = counts / len(y)

    # Calculate Gini impurity
    impurity = 1 - np.sum(probabilities ** 2)

    return impurity


def weightedGini(groups):
    # Calculate the total number of observations
    total = sum(len(group) for group in groups)

    if total == 0:
        return 0.0

    weighted_gini = 0.0

    for group in groups:

        # Calculate the weight of each group
        weight = len(group) / total

        # Add the group's contribution
        weighted_gini += weight * gini(group)

    return weighted_gini
