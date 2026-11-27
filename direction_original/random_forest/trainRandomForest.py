# =============================================================================
# File: trainRandomForest.py
# Purpose: Train an ensemble of Random Forest decision trees.
#
# Design Decisions:
# - Uses bootstrap sampling with replacement for each tree.
# - Uses random feature selection at each decision node.
# - Trains individual trees independently.
# - Supports configurable number of trees and tree depth.
# - Uses a shared random number generator for reproducibility.
# - Stores bootstrap indices for future out-of-bag evaluation.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.random_forest.bootstrap import bootstrap
from direction_original.random_forest.buildTree import buildTree


def trainRandomForest(
    X, y,
    num_trees=100,
    max_depth=5,
    max_features=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42
):

    X = np.asarray(X, dtype=float)
    y = np.asarray(y).reshape(-1)

    if X.ndim != 2 or len(X) != len(y) or len(y) == 0:
        raise ValueError("Invalid training dataset dimensions.")

    if not np.all(np.isfinite(X)):
        raise ValueError("Features must contain finite values.")

    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("Labels must be 0 or 1.")

    if num_trees < 1:
        raise ValueError("Number of trees must be positive.")

    if max_depth < 0:
        raise ValueError("Maximum depth cannot be negative.")

    if min_samples_split < 2 or min_samples_leaf < 1:
        raise ValueError("Invalid minimum sample constraints.")

    # Initialize reproducible random number generator
    rng = np.random.default_rng(random_state)

    # Initialize forest
    trees = []
    bootstrap_indices = []

    for iteration in range(num_trees):

        # Generate a random bootstrap training dataset
        X_sample, y_sample, indices = bootstrap(X, y, rng)

        # Construct an individual decision tree
        tree = buildTree(
            X_sample,
            y_sample,
            max_depth=max_depth,
            max_features=max_features,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            rng=rng
        )

        # Add trained tree to the forest
        trees.append(tree)

        # Store sampled observation indices
        bootstrap_indices.append(indices)

    return trees, bootstrap_indices
