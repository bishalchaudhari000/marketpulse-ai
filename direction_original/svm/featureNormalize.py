# =============================================================================
# File: featureNormalize.py
# Purpose: Normalize input features for Support Vector Machines.
#
# Design Decisions:
# - Reuses our previously verified normalization implementation.
# - Avoids duplicating mathematical operations.
# - Supports any number of input features.
# - Reuses training statistics for testing and prediction.
# - Prevents data leakage when used with training statistics.
# =============================================================================

from direction_original.logistic_regression.featureNormalize import featureNormalize