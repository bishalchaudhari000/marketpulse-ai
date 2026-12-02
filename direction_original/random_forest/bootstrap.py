# =============================================================================
# File: bootstrap.py
# Purpose: Generate bootstrap samples for Random Forest training.
#
# Design Decisions:
# - Samples observations randomly with replacement.
# - Preserves the original training dataset size.
# - Uses NumPy for reproducible random sampling.
# - Accepts a shared random number generator.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np


def bootstrap(X, y, rng=None):

    X = np.asarray(X)
    y = np.asarray(y).reshape(-1)

    if len(X) != len(y) or len(y) == 0:
        raise ValueError("Invalid training dataset dimensions.")

    if rng is None:
        rng = np.random.default_rng()

    n = len(y)

    # Random sampling with replacement
    indices = rng.choice(n, size=n, replace=True)

    return X[indices], y[indices], indices
