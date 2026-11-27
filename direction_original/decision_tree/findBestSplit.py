# =============================================================================
# File: findBestSplit.py
# Purpose: Find the best attribute and threshold for a Decision Tree node.
#
# Based on: COMPE 510, Assignment 6 - Decision Trees, Problem 2.
#
# Design Decisions:
# - Supports Gini, entropy and classification error criteria.
# - Generates thresholds from consecutive distinct numerical values.
# - Supports multiway splits for categorical attributes.
# - Selects the split with the greatest impurity reduction.
# - Supports a minimum number of observations per leaf.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.decision_tree.gini import gini, weightedGini
from direction_original.decision_tree.entropy import entropy, weightedEntropy
from direction_original.decision_tree.classificationError import (
    classificationError,
    weightedClassificationError
)


def findBestSplit(X, y, criterion="gini",
                  categorical_features=None, min_samples_leaf=1):

    X = np.asarray(X, dtype=object)
    y = np.asarray(y).reshape(-1)

    if categorical_features is None:
        categorical_features = []

    # Select the impurity criterion
    criteria = {
        "gini": (gini, weightedGini),
        "entropy": (entropy, weightedEntropy),
        "classification_error": (
            classificationError,
            weightedClassificationError
        )
    }

    if criterion not in criteria:
        raise ValueError("Unsupported impurity criterion.")

    impurity, weightedImpurity = criteria[criterion]

    parent_impurity = impurity(y)

    best_gain = 0.0
    best_split = None

    # Examine every input feature
    for feature in range(X.shape[1]):

        column = X[:, feature]

        # Categorical attribute: multiway split
        if feature in categorical_features:

            values = np.unique(column)

            if len(values) < 2:
                continue

            groups = [y[column == value] for value in values]

            if any(len(group) < min_samples_leaf for group in groups):
                continue

            gain = parent_impurity - weightedImpurity(groups)

            if gain > best_gain:

                best_gain = gain

                best_split = {
                    "feature": feature,
                    "type": "categorical",
                    "values": values,
                    "gain": gain
                }

        # Numerical attribute: binary threshold split
        else:

            column = column.astype(float)
            values = np.unique(column)

            # Calculate numerically safe split thresholds
            lower = values[:-1]
            upper = values[1:]

            thresholds = lower + (upper - lower) / 2

            # Preserve valid partitions despite floating-point rounding
            thresholds = np.where(
                (thresholds >= lower) & (thresholds < upper),
                thresholds,
                lower
            )

            for threshold in thresholds:

                left = y[column <= threshold]
                right = y[column > threshold]

                if min(len(left), len(right)) < min_samples_leaf:
                    continue

                gain = parent_impurity - weightedImpurity(
                    [left, right]
                )

                if gain > best_gain:

                    best_gain = gain

                    best_split = {
                        "feature": feature,
                        "type": "numerical",
                        "threshold": threshold,
                        "gain": gain
                    }

    return best_split
