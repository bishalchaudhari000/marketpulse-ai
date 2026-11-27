# =============================================================================
# File: sigmoid.py
# Purpose: Convert gradient boosting scores into class probabilities.
#
# Design Decisions:
# - Reuses our previously verified sigmoid implementation.
# - Avoids duplicating mathematical operations.
# - Supports scalar, vector and matrix inputs.
# - Provides numerical overflow protection.
# =============================================================================

from direction_original.logistic_regression.sigmoid import sigmoid