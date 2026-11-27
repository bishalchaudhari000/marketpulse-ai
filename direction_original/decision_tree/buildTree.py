# =============================================================================
# File: buildTree.py
# Purpose: Recursively construct a Decision Tree classifier.
#
# Based on: COMPE 510, Assignment 6 - Decision Trees.
#
# Design Decisions:
# - Supports numerical and categorical attributes.
# - Supports Gini, entropy and classification error criteria.
# - Selects splits using findBestSplit().
# - Uses the majority class for leaf predictions.
# - Stores class probabilities at each node.
# - Controls overfitting through configurable stopping conditions.
# - Represents the tree using nested Python dictionaries.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.decision_tree.findBestSplit import findBestSplit


def buildTree(X, y, criterion="gini",
              categorical_features=None,
              max_depth=5,
              min_samples_split=2,
              min_samples_leaf=1,
              depth=0):

    X = np.asarray(X, dtype=object)
    y = np.asarray(y).reshape(-1)

    if categorical_features is None:
        categorical_features = []

    if len(y) == 0:
        raise ValueError("Cannot build a tree with no observations.")

    # Calculate class distributions
    classes, counts = np.unique(y, return_counts=True)

    # Determine majority class
    majority_index = np.argmax(counts)
    prediction = classes[majority_index]

    # Calculate class probabilities
    probabilities = {
        label: count / len(y)
        for label, count in zip(classes, counts)
    }

    # Initialize the node as a leaf
    node = {
        "type": "leaf",
        "prediction": prediction,
        "probabilities": probabilities,
        "samples": len(y),
        "depth": depth
    }

    # Check stopping conditions
    if len(classes) == 1:
        return node

    if max_depth is not None and depth >= max_depth:
        return node

    if len(y) < min_samples_split:
        return node

    # Find the best available split
    split = findBestSplit(
        X, y,
        criterion=criterion,
        categorical_features=categorical_features,
        min_samples_leaf=min_samples_leaf
    )

    if split is None:
        return node

    # Convert the leaf into a decision node
    node["type"] = split["type"]
    node["feature"] = split["feature"]
    node["gain"] = split["gain"]

    feature = split["feature"]
    column = X[:, feature]

    # Parameters for recursive tree construction
    parameters = {
        "criterion": criterion,
        "categorical_features": categorical_features,
        "max_depth": max_depth,
        "min_samples_split": min_samples_split,
        "min_samples_leaf": min_samples_leaf,
        "depth": depth + 1
    }

    # Numerical attribute: binary split
    if split["type"] == "numerical":

        threshold = split["threshold"]
        column = column.astype(float)

        left = column <= threshold
        right = column > threshold

        node["threshold"] = threshold

        node["left"] = buildTree(
            X[left], y[left], **parameters
        )

        node["right"] = buildTree(
            X[right], y[right], **parameters
        )

    # Categorical attribute: multiway split
    else:

        node["children"] = {}

        for value in split["values"]:

            mask = column == value

            node["children"][value] = buildTree(
                X[mask], y[mask], **parameters
            )

    return node
