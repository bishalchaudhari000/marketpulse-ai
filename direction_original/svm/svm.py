# =============================================================================
# File: svm.py
# Purpose: Coordinate the complete Support Vector Machine algorithm.
#
# Design Decisions:
# - Implements linear soft-margin SVM classification.
# - Reuses previously implemented SVM functions.
# - Accepts already prepared training and testing datasets.
# - Uses training statistics for feature normalization.
# - Converts application labels (0, 1) into SVM labels (-1, +1).
# - Converts predictions back into application labels (0, 1).
# - Returns trained parameters, accuracy and objective history.
# - Returns decision scores rather than probabilities.
# - Independent of the dataset and prediction application.
# =============================================================================

import numpy as np

from direction_original.svm.featureNormalize import featureNormalize
from direction_original.svm.trainSVM import trainSVM
from direction_original.svm.predict import predict, decisionFunction
from direction_original.svm.evaluateAccuracy import evaluateAccuracy


def svm(
    X_train, y_train, X_test, y_test,
    X_latest=None,
    C=1.0,
    alpha=0.1,
    num_iters=5000
):

    # =========================================================
    # Part 1: Data Preprocessing
    # =========================================================

    y_train = np.asarray(y_train).reshape(-1)
    y_test = np.asarray(y_test).reshape(-1)

    if not np.all(np.isin(y_train, [0, 1])):
        raise ValueError("Training labels must be 0 or 1.")

    if not np.all(np.isin(y_test, [0, 1])):
        raise ValueError("Testing labels must be 0 or 1.")

    # Normalize features
    Xn_train, mu, sigma = featureNormalize(X_train)

    Xn_test, _, _ = featureNormalize(X_test, mu, sigma)

    # Convert labels from (0, 1) to (-1, +1)
    yn_train = 2 * y_train - 1
    yn_test = 2 * y_test - 1

    # =========================================================
    # Part 2: SVM Training
    # =========================================================

    w, b, J_history = trainSVM(
        Xn_train, yn_train,
        C=C,
        alpha=alpha,
        num_iters=num_iters
    )

    # =========================================================
    # Part 3: Evaluate Performance
    # =========================================================

    train_accuracy = evaluateAccuracy(
        w, b, Xn_train, yn_train
    )

    test_accuracy = evaluateAccuracy(
        w, b, Xn_test, yn_test
    )

    # Convert predictions back to (0, 1)
    predictions = (predict(w, b, Xn_test) + 1) // 2

    decision_scores = decisionFunction(w, b, Xn_test)

    # Predict new observations, if provided
    latest_prediction = None
    latest_score = None

    if X_latest is not None:

        Xn_latest, _, _ = featureNormalize(
            X_latest, mu, sigma
        )

        latest_prediction = (
            predict(w, b, Xn_latest) + 1
        ) // 2

        latest_score = decisionFunction(
            w, b, Xn_latest
        )

    return {
        "w": w,
        "b": b,
        "mu": mu,
        "sigma": sigma,
        "J_history": J_history,
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "predictions": predictions,
        "decision_scores": decision_scores,
        "latest_prediction": latest_prediction,
        "latest_score": latest_score
    }