# =============================================================================
# File: buildTree.py
# Purpose: Recursively construct a gradient boosting tree.
#
# Design Decisions:
# - Uses gradients and Hessians instead of class impurity.
# - Calculates optimal leaf weights using L2 regularization.
# - Uses findBestSplit() to select numerical splits.
# - Supports configurable maximum tree depth.
# - Supports minimum child weight and split gain constraints.
# - Represents the tree using nested Python dictionaries.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.xgboost.findBestSplit import findBestSplit


def calculateLeafWeight(gradients, hessians, reg_lambda=1.0):

    G = np.sum(gradients)
    H = np.sum(hessians)

    weight = -G / (H + reg_lambda)

    return weight


def buildTree(X, gradients, hessians,
              max_depth=3,
              reg_lambda=1.0,
              gamma=0.0,
              min_child_weight=1.0,
              depth=0):

    X = np.asarray(X, dtype=float)
    gradients = np.asarray(gradients, dtype=float).reshape(-1)
    hessians = np.asarray(hessians, dtype=float).reshape(-1)

    if len(X) == 0:
        raise ValueError("Cannot build a tree with no observations.")

    # Calculate optimal leaf weight
    weight = calculateLeafWeight(
        gradients, hessians, reg_lambda
    )

    # Initialize the node as a leaf
    node = {
        "type": "leaf",
        "weight": weight,
        "samples": len(X),
        "depth": depth
    }

    # Check stopping conditions
    if depth >= max_depth or len(X) < 2:
        return node

    # Find the best available split
    split = findBestSplit(
        X, gradients, hessians,
        reg_lambda=reg_lambda,
        gamma=gamma,
        min_child_weight=min_child_weight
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
        "reg_lambda": reg_lambda,
        "gamma": gamma,
        "min_child_weight": min_child_weight,
        "depth": depth + 1
    }

    # Construct left subtree
    node["left"] = buildTree(
        X[left],
        gradients[left],
        hessians[left],
        **parameters
    )

    # Construct right subtree
    node["right"] = buildTree(
        X[right],
        gradients[right],
        hessians[right],
        **parameters
    )

    return node