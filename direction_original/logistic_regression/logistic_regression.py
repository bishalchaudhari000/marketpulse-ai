# =============================================================================
# File: logistic_regression.py
# Purpose: Coordinate the complete Logistic Regression algorithm.
#
# Based on: Professor's assignmentLogisticR.m from COMPE 510.
#
# Design Decisions:
# - Preserves the professor's three main implementation sections.
# - Reuses all previously implemented Logistic Regression functions.
# - Accepts already prepared training and testing datasets.
# - Uses training statistics to normalize testing and new observations.
# - Supports any number of input features.
# - Supports an optional classification threshold; default remains 0.5.
# - Returns model parameters, predictions, accuracy and convergence history.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.logistic_regression.featureNormalize import featureNormalize
from direction_original.logistic_regression.gradientAscent import gradientAscent
from direction_original.logistic_regression.evaluateAccuracy import evaluateAccuracy
from direction_original.logistic_regression.predict import predict
from direction_original.logistic_regression.sigmoid import sigmoid


def logistic_regression(
    X_train, y_train, X_test, y_test,
    X_latest=None, alpha=0.1, num_iters=1000, threshold=0.5
):

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Classification threshold must be between 0 and 1.")

    # =========================================================
    # Part 1: Data Preprocessing
    # =========================================================

    Xn_train, mu, sigma = featureNormalize(X_train)

    Xn_test, _, _ = featureNormalize(X_test, mu, sigma)

    num_train, m = Xn_train.shape

    # Add intercept terms
    Xn_train = np.column_stack((np.ones(num_train), Xn_train))

    Xn_test = np.column_stack(
        (np.ones(Xn_test.shape[0]), Xn_test)
    )

    # =========================================================
    # Part 2: Maximum Likelihood & Gradient Ascent
    # =========================================================

    # Initialize beta
    beta = np.zeros(m + 1)

    # Train the model
    beta, l_history = gradientAscent(
        Xn_train, y_train, beta, alpha, num_iters
    )

    # =========================================================
    # Part 3: Evaluate Performance
    # =========================================================

    train_accuracy = evaluateAccuracy(beta, Xn_train, y_train, threshold=threshold)
    test_accuracy = evaluateAccuracy(beta, Xn_test, y_test, threshold=threshold)

    predictions = predict(beta, Xn_test, threshold=threshold)
    probabilities = sigmoid(Xn_test @ beta)

    # Predict new observations, if provided
    latest_prediction = None
    latest_probability = None

    if X_latest is not None:

        Xn_latest, _, _ = featureNormalize(
            X_latest, mu, sigma
        )

        Xn_latest = np.column_stack(
            (np.ones(Xn_latest.shape[0]), Xn_latest)
        )

        latest_prediction = predict(beta, Xn_latest, threshold=threshold)
        latest_probability = sigmoid(Xn_latest @ beta)

    return {
        "beta": beta,
        "threshold": threshold,
        "mu": mu,
        "sigma": sigma,
        "l_history": l_history,
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "predictions": predictions,
        "probabilities": probabilities,
        "latest_prediction": latest_prediction,
        "latest_probability": latest_probability
    }
