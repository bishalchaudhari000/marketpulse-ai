# =============================================================================
# File: sigmoid.py
# Purpose: Compute the sigmoid activation function for Logistic Regression.
#
# Based on: Professor's original sigmoid.m from COMPE 510.
#
# Design Decisions:
# - Supports scalar, vector, and matrix inputs.
# - Uses NumPy for element-wise mathematical operations.
# - Independent of the dataset and prediction application.
# - Clips extreme input values to prevent exponential overflow.
# =============================================================================

import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    z = np.clip(z, -500, 500)

    g = 1 / (1 + np.exp(-z))

    return g