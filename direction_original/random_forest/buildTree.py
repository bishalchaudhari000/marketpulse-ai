# =============================================================================
# File: buildTree.py
# Purpose: Recursively construct an individual Random Forest decision tree.
#
# Design Decisions:
# - Uses Gini impurity to evaluate splits.
# - Randomly selects candidate features at each decision node.
# - Uses a shared random number generator for reproducibility.
# - Supports configurable tree depth and minimum sample constraints.
# - Stores class predictions and probabilities at each node.
# - Represents trees using nested Python dictionaries.
# - Does not modify our existing Decision Tree implementation.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.random_forest.findBestSplit import findBestSplit


def buildTree(
    X, y,
    max_depth=5,
    max_features=None,
    min_samples_split=2,
    min_samples_leaf=1,
    rng=None,
    depth=0
):

    X = np.asarray(X)
    y = np.asarray(y).reshape(-1)

    if len(X) != len(y) or len(y) == 0:
        raise ValueError("Invalid training dataset dimensions.")

    if rng is None:
        rng = np.random.default_rng()

    # Calculate class frequencies
    classes, counts = np.unique(y, return_counts=True)

    # Determine majority class
    prediction = classes[np.argmax(counts)]

    # Calculate class probabilities
    probabilities = {
        int(c): count / len(y)
        for c, count in zip(classes, counts)
    }

    # Initialize the node as a leaf
    node = {
        "type": "leaf",
        "prediction": int(prediction),
        "probabilities": probabilities,
        "samples": len(y),
        "depth": depth
    }

    # Check stopping conditions
    if (
        depth >= max_depth
        or len(y) < min_samples_split
        or len(classes) == 1
    ):
        return node

    # Find the best split among random candidate features
    split = findBestSplit(
        X, y,
        max_features=max_features,
        min_samples_leaf=min_samples_leaf,
        rng=rng
    )

    if split is None:
        return node

    feature = split["feature"]
    threshold = split["threshold"]

    # Divide observations into two groups
    left = X[:, feature] <= threshold
    right = X[:, feature] > threshold

    # Convert leaf into a decision node
    node["type"] = "numerical"
    node["feature"] = feature
    node["threshold"] = threshold
    node["gain"] = split["gain"]

    # Parameters for recursive construction
    parameters = {
        "max_depth": max_depth,
        "max_features": max_features,
        "min_samples_split": min_samples_split,
        "min_samples_leaf": min_samples_leaf,
        "rng": rng,
        "depth": depth + 1
    }

    # Construct left subtree
    node["left"] = buildTree(
        X[left], y[left], **parameters
    )

    # Construct right subtree
    node["right"] = buildTree(
        X[right], y[right], **parameters
    )

    return node
