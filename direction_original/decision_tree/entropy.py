# =============================================================================
# File: entropy.py
# Purpose: Compute entropy, weighted entropy and information gain.
#
# Based on: COMPE 510, Assignment 6 - Decision Trees, Problem 2.
#
# Design Decisions:
# - Supports binary and multiclass classification.
# - Supports binary and multiway attribute splits.
# - Uses logarithm base 2 to measure entropy in bits.
# - Handles empty groups safely.
# - Avoids evaluating log2(0).
# - Groups related functions to avoid unnecessary files.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np


def entropy(y):
    y = np.asarray(y).reshape(-1)

    if len(y) == 0:
        return 0.0

    # Count observations in each class
    classes, counts = np.unique(y, return_counts=True)

    # Calculate class probabilities
    probabilities = counts / len(y)

    # Calculate entropy
    impurity = -np.sum(probabilities * np.log2(probabilities))

    return impurity


def weightedEntropy(groups):
    total = sum(len(group) for group in groups)

    if total == 0:
        return 0.0

    weighted_entropy = 0.0

    for group in groups:

        # Calculate the weight of each group
        weight = len(group) / total

        # Add the group's contribution
        weighted_entropy += weight * entropy(group)

    return weighted_entropy


def informationGain(y, groups):

    # Entropy before splitting
    parent_entropy = entropy(y)

    # Entropy after splitting
    child_entropy = weightedEntropy(groups)

    # Reduction in entropy
    gain = parent_entropy - child_entropy

    return gain
