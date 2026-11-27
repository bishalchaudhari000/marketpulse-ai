# =============================================================================
# File: featureNormalize.py
# Purpose: Normalize input features for Neural Networks.
#
# Design Decisions:
# - Reuses our previously verified feature normalization implementation.
# - Avoids duplicating mathematical operations.
# - Supports any number of input features.
# - Reuses training statistics for testing and prediction.
# - Prevents data leakage when used with training statistics.
# =============================================================================

from direction_original.logistic_regression.featureNormalize import featureNormalize