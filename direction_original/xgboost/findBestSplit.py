# =============================================================================
# File: findBestSplit.py
# Purpose: Find the optimal numerical split for a gradient boosting tree.
#
# Design Decisions:
# - Uses first-order gradients and second-order Hessians.
# - Includes L2 regularization on leaf weights.
# - Supports configurable minimum split gain (gamma).
# - Supports minimum child weight to control overfitting.
# - Uses cumulative sums for efficient split evaluation.
# - Supports continuous numerical features.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np


def splitGain(G_left, H_left, G_right, H_right,
              reg_lambda=1.0, gamma=0.0):

    G = G_left + G_right
    H = H_left + H_right

    gain = 0.5 * (
        G_left ** 2 / (H_left + reg_lambda)
        + G_right ** 2 / (H_right + reg_lambda)
        - G ** 2 / (H + reg_lambda)
    ) - gamma

    return gain


def findBestSplit(X, gradients, hessians,
                  reg_lambda=1.0,
                  gamma=0.0,
                  min_child_weight=1.0):

    X = np.asarray(X, dtype=float)
    gradients = np.asarray(gradients, dtype=float).reshape(-1)
    hessians = np.asarray(hessians, dtype=float).reshape(-1)

    n, m = X.shape

    if len(gradients) != n or len(hessians) != n:
        raise ValueError("Inconsistent input dimensions.")

    if reg_lambda <= 0 or gamma < 0 or min_child_weight < 0:
        raise ValueError("Invalid regularization parameters.")

    # Total gradients and Hessians
    G = np.sum(gradients)
    H = np.sum(hessians)

    best_gain = 0.0
    best_split = None

    # Examine every input feature
    for feature in range(m):

        # Sort observations by feature value
        order = np.argsort(X[:, feature])

        values = X[order, feature]
        g_sorted = gradients[order]
        h_sorted = hessians[order]

        # Calculate cumulative sums
        G_cumulative = np.cumsum(g_sorted)
        H_cumulative = np.cumsum(h_sorted)

        # Examine every valid split
        for i in range(n - 1):

            if values[i] == values[i + 1]:
                continue

            G_left = G_cumulative[i]
            H_left = H_cumulative[i]

            G_right = G - G_left
            H_right = H - H_left

            # Minimum child weight constraint
            if min(H_left, H_right) < min_child_weight:
                continue

            gain = splitGain(
                G_left, H_left,
                G_right, H_right,
                reg_lambda, gamma
            )

            if gain > best_gain:

                best_gain = gain

                # Calculate a numerically safe split threshold
                lower = values[i]
                upper = values[i + 1]

                threshold = lower + (upper - lower) / 2

                # Preserve the intended partition if rounding occurs
                if not lower <= threshold < upper:
                    threshold = lower

                best_split = {
                    "feature": feature,
                    "threshold": threshold,
                    "gain": gain
                }

    return best_split