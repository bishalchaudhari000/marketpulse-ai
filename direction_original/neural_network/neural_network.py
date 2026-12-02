# =============================================================================
# File: neural_network.py
# Purpose: Coordinate the complete Neural Network classification algorithm.
#
# Based on: COMPE 510 Neural Network programming assignment.
#
# Design Decisions:
# - Reuses previously implemented Neural Network functions.
# - Supports a single hidden layer with configurable neurons.
# - Uses one output neuron for binary classification.
# - Uses training statistics to normalize testing and new observations.
# - Supports reproducible random weight initialization.
# - Returns trained weights, accuracy, predictions and cost history.
# - Maintains a similar interface to our other classification algorithms.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.neural_network.featureNormalize import featureNormalize
from direction_original.neural_network.trainNN import trainNN
from direction_original.neural_network.predict import predict
from direction_original.neural_network.evaluateAccuracy import evaluateAccuracy


def neural_network(
    X_train, y_train, X_test, y_test,
    X_latest=None,
    num_hidden=5,
    alpha=0.1,
    num_epochs=100,
    random_state=42
):

    # =========================================================
    # Part 1: Data Preprocessing
    # =========================================================

    Xn_train, mu, sigma = featureNormalize(X_train)

    Xn_test, _, _ = featureNormalize(X_test, mu, sigma)

    num_features = Xn_train.shape[1]
    num_output = 1

    # =========================================================
    # Part 2: Neural Network Training
    # =========================================================

    # Reproducible random number generator
    rng = np.random.default_rng(random_state)

    # Initialize hidden layer weights
    beta1 = rng.uniform(
        -0.5, 0.5,
        size=(num_hidden, num_features + 1)
    )

    # Initialize output layer weights
    beta2 = rng.uniform(
        -0.5, 0.5,
        size=(num_output, num_hidden + 1)
    )

    # Train using backpropagation
    beta1, beta2, J_history = trainNN(
        Xn_train, y_train,
        beta1, beta2,
        alpha, num_epochs
    )

    # =========================================================
    # Part 3: Evaluate Performance
    # =========================================================

    train_accuracy = evaluateAccuracy(
        beta1, beta2, Xn_train, y_train
    )

    test_accuracy = evaluateAccuracy(
        beta1, beta2, Xn_test, y_test
    )

    probabilities = predict(
        beta1, beta2, Xn_test
    ).reshape(-1)

    predictions = (probabilities >= 0.5).astype(int)

    # Predict new observations, if provided
    latest_prediction = None
    latest_probability = None

    if X_latest is not None:

        Xn_latest, _, _ = featureNormalize(
            X_latest, mu, sigma
        )

        latest_probability = predict(
            beta1, beta2, Xn_latest
        ).reshape(-1)

        latest_prediction = (
            latest_probability >= 0.5
        ).astype(int)

    return {
        "beta1": beta1,
        "beta2": beta2,
        "mu": mu,
        "sigma": sigma,
        "J_history": J_history,
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "predictions": predictions,
        "probabilities": probabilities,
        "latest_prediction": latest_prediction,
        "latest_probability": latest_probability
    }