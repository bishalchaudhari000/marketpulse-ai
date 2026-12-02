# =============================================================================
# File: findBestSplit.py
# Purpose: Find the best split among randomly selected features.
#
# Design Decisions:
# - Reuses our verified Decision Tree split-finding implementation.
# - Randomly selects features at each decision node.
# - Samples features without replacement.
# - Uses square root of total features as the default subset size.
# - Supports configurable number of candidate features.
# - Preserves original feature indices.
# - Uses a shared random number generator for reproducibility.
# =============================================================================

import numpy as np

from direction_original.decision_tree.findBestSplit import (
    findBestSplit as decisionTreeSplit
)


def findBestSplit(
    X, y,
    max_features=None,
    min_samples_leaf=1,
    rng=None
):

    X = np.asarray(X)
    y = np.asarray(y).reshape(-1)

    if rng is None:
        rng = np.random.default_rng()

    n_features = X.shape[1]

    if n_features == 0:
        raise ValueError("No features available.")

    # Default number of candidate features
    if max_features is None:
        max_features = max(1, int(np.sqrt(n_features)))

    if not 1 <= max_features <= n_features:
        raise ValueError("Invalid number of candidate features.")

    # Randomly select candidate features
    features = rng.choice(
        n_features,
        size=max_features,
        replace=False
    )

    # Find the best split among selected features
    split = decisionTreeSplit(
        X[:, features],
        y,
        criterion="gini",
        min_samples_leaf=min_samples_leaf
    )

    if split is None:
        return None

    # Restore the original feature index
    split["feature"] = int(features[split["feature"]])

    return split
