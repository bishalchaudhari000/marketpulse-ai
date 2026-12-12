"""Tests for the weighted trading signal (signals.py)."""

import pytest

from signals import SIGNAL_MODELS, calculate_signal


def forecasts(**models):
    """Build model results: name=(predicted_price, directional_accuracy)."""
    names = {
        "lr": "Linear Regression",
        "rf": "Random Forest",
        "opt": "Random Forest - Optimized",
        "lstm": "LSTM",
    }

    return {
        names[key]: {"predicted_price": price, "directional_accuracy": accuracy}
        for key, (price, accuracy) in models.items()
    }


def test_buy_when_up_weight_wins():
    result = calculate_signal(
        forecasts(lr=(101, 60), opt=(102, 55), lstm=(99, 52)), 100
    )

    assert result["signal"] == "BUY"
    assert result["score"] == pytest.approx(15 / 17 * 100, abs=0.01)


def test_sell_when_down_weight_wins():
    result = calculate_signal(
        forecasts(lr=(99, 60), opt=(98, 55), lstm=(101, 52)), 100
    )

    assert result["signal"] == "SELL"


def test_hold_when_weights_tie():
    result = calculate_signal(
        forecasts(lr=(101, 55), opt=(99, 55), lstm=(100, 70)), 100
    )

    assert result["signal"] == "HOLD"
    assert result["score"] == pytest.approx(50.0)


def test_unreliable_when_no_model_beats_coin_flip():
    result = calculate_signal(
        forecasts(lr=(101, 50), opt=(99, 49), lstm=(102, 45)), 100
    )

    assert result["signal"] == "UNRELIABLE"
    assert result["score"] == 0.0


def test_plain_random_forest_does_not_vote():
    # The plain Random Forest flat-lines and would push SELL on its own.
    result = calculate_signal(
        forecasts(lr=(101, 52), rf=(80, 70), opt=(100, 50), lstm=(100, 50)), 100
    )

    assert "Random Forest" not in SIGNAL_MODELS
    assert result["signal"] == "BUY"
    assert result["score"] == pytest.approx(100.0)


def test_missing_model_is_skipped():
    result = calculate_signal(forecasts(lr=(101, 60)), 100)

    assert result["signal"] == "BUY"
