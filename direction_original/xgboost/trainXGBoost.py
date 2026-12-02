# =============================================================================
# File: trainXGBoost.py
# Purpose: Train a second-order gradient boosting classifier.
#
# Design Decisions:
# - Builds boosting trees sequentially.
# - Uses first-order gradients and second-order Hessians.
# - Updates ensemble scores after each new tree.
# - Supports configurable learning rate and number of trees.
# - Supports tree depth and regularization parameters.
# - Records loss history for convergence analysis.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.xgboost.objectiveFunction import objectiveFunction
from direction_original.xgboost.buildTree import buildTree
from direction_original.xgboost.predict import predictTree


def trainXGBoost(
    X, y,
    num_trees=100,
    learning_rate=0.1,
    max_depth=3,
    reg_lambda=1.0,
    gamma=0.0,
    min_child_weight=1.0,
    base_score=0.0
):

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)

    if len(X) != len(y) or len(y) == 0:
        raise ValueError("Invalid training dataset dimensions.")

    if not np.all(np.isfinite(X)):
        raise ValueError("Features must contain finite values.")

    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("Labels must be 0 or 1.")

    if num_trees < 1 or learning_rate <= 0:
        raise ValueError("Invalid training hyperparameters.")

    # Initialize ensemble
    trees = []

    # Initialize raw prediction scores
    scores = np.full(len(y), base_score, dtype=float)

    # Store initial loss and subsequent training losses
    loss_history = np.zeros(num_trees + 1)

    loss_history[0], _, _ = objectiveFunction(y, scores)

    for iteration in range(num_trees):

        # Calculate gradients and Hessians
        _, gradients, hessians = objectiveFunction(y, scores)

        # Construct a new boosting tree
        tree = buildTree(
            X, gradients, hessians,
            max_depth=max_depth,
            reg_lambda=reg_lambda,
            gamma=gamma,
            min_child_weight=min_child_weight
        )

        # Add the new tree to the ensemble
        trees.append(tree)

        # Update the ensemble's raw scores
        scores += learning_rate * predictTree(tree, X)

        # Record loss after adding the new tree
        loss_history[iteration + 1], _, _ = objectiveFunction(
            y, scores
        )

    return trees, loss_history