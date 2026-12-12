"""Tests for the Temporal CNN price model (temporal_cnn_model.py)."""

import numpy as np
import pandas as pd
import pytest

import temporal_cnn_model as tcn


def synthetic_closes(days=420, seed=0):
    """A random-walk price series on business days, starting at $100."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0005, 0.015, days)
    prices = 100 * np.cumprod(1 + returns)
    dates = pd.bdate_range("2024-01-01", periods=days)
    return pd.Series(prices, index=dates)


# ==========================================
# ARCHITECTURE
# ==========================================

def test_receptive_field_covers_window():
    assert tcn.receptive_field() == 31
    assert tcn.receptive_field() >= tcn.LOOKBACK


def test_model_outputs_one_value_per_window():
    model = tcn.build_temporal_cnn()
    windows = np.zeros((4, tcn.LOOKBACK, 1), dtype="float32")

    assert model.predict(windows, verbose=0).shape == (4, 1)


def test_convolutions_are_causal():
    model = tcn.build_temporal_cnn()
    dilated = [
        layer for layer in model.layers
        if layer.__class__.__name__ == "Conv1D" and layer.kernel_size == (tcn.KERNEL_SIZE,)
    ]

    assert [layer.dilation_rate[0] for layer in dilated] == list(tcn.DILATIONS)
    assert all(layer.padding == "causal" for layer in dilated)


def test_rejects_window_longer_than_receptive_field(monkeypatch):
    monkeypatch.setattr(tcn, "DILATIONS", (1, 2))

    with pytest.raises(ValueError):
        tcn.build_temporal_cnn()


# ==========================================
# DATA PREPARATION
# ==========================================

def test_make_windows_inputs_come_before_target():
    X, y = tcn.make_windows(np.arange(10, dtype=float), lookback=3)

    assert X.shape == (7, 3, 1)
    assert list(X[0, :, 0]) == [0, 1, 2]
    assert y[0] == 3
    assert list(X[-1, :, 0]) == [6, 7, 8]
    assert y[-1] == 9


def test_make_windows_needs_enough_data():
    with pytest.raises(ValueError):
        tcn.make_windows(np.arange(3, dtype=float), lookback=3)


def test_returns_to_prices():
    prices = tcn.returns_to_prices([100.0, 200.0], [0.01, -0.05])
    assert prices == pytest.approx([101.0, 190.0])


def test_split_is_chronological_70_10_20():
    assert tcn.split_points(100) == (70, 80)


def test_prepare_data_aligns_prices_with_targets():
    close = synthetic_closes()
    prepared = tcn.prepare_data(close)

    first_target = prepared["target_dates"][0]
    position = close.index.get_loc(first_target)

    # Each target's previous close is the close one trading day earlier.
    assert prepared["previous_close"][0] == pytest.approx(close.iloc[position - 1])
    assert prepared["actual_close"][0] == pytest.approx(close.iloc[position])
    assert len(prepared["X"]) == len(prepared["y"]) == len(prepared["target_dates"])
    assert prepared["latest_date"] == str(close.index[-1].date())


def test_scaling_uses_training_period_only():
    close = synthetic_closes()
    baseline = tcn.prepare_data(close)

    # A huge jump at the very end (test period) must not change the scaling.
    shocked = close.copy()
    shocked.iloc[-1] = shocked.iloc[-2] * 1.5
    after = tcn.prepare_data(shocked)

    assert after["mean"] == pytest.approx(baseline["mean"])
    assert after["std"] == pytest.approx(baseline["std"])


def test_prepare_data_rejects_short_history():
    with pytest.raises(ValueError):
        tcn.prepare_data(synthetic_closes(days=100))


def test_invalid_ticker_rejected():
    with pytest.raises(ValueError):
        tcn.predict_temporal_cnn("AB$C", closes=synthetic_closes())


# ==========================================
# TRAINING, SAVING AND PREDICTION
# ==========================================

@pytest.fixture
def quick_training(tmp_path, monkeypatch):
    """Save models in a temporary folder and train for only 2 epochs."""
    monkeypatch.setattr(tcn, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(tcn, "MAX_EPOCHS", 2)
    return tmp_path


def test_prediction_result(quick_training):
    close = synthetic_closes()
    result = tcn.predict_temporal_cnn("TEST", closes=close)

    prepared = tcn.prepare_data(close)
    test_samples = len(prepared["X"]) - prepared["val_end"]

    assert result["ticker"] == "TEST"
    assert result["latest_date"] == prepared["latest_date"]
    assert len(result["test_predictions"]) == test_samples
    assert 0 <= result["directional_accuracy"] <= 100
    assert result["test_mae"] > 0
    assert result["baseline_test_mae"] > 0

    # The price is the latest close moved by the predicted return.
    expected = close.iloc[-1] * (1 + result["predicted_return_pct"] / 100)
    assert result["predicted_price"] == pytest.approx(expected, abs=0.01)


def test_saved_model_is_reused_for_same_day(quick_training, capsys):
    close = synthetic_closes()

    first = tcn.predict_temporal_cnn("TEST", closes=close)
    second = tcn.predict_temporal_cnn("TEST", closes=close)

    output = capsys.readouterr().out
    assert "Training new Temporal CNN" in output
    assert "Loading saved Temporal CNN" in output
    assert second["predicted_price"] == pytest.approx(first["predicted_price"])
    assert (quick_training / "TEST_temporal_cnn.keras").exists()


def test_new_trading_day_retrains(quick_training, capsys):
    close = synthetic_closes()
    tcn.predict_temporal_cnn("TEST", closes=close.iloc[:-1])
    capsys.readouterr()

    tcn.predict_temporal_cnn("TEST", closes=close)

    assert "Training new Temporal CNN" in capsys.readouterr().out


def test_config_change_retrains(quick_training, capsys, monkeypatch):
    close = synthetic_closes()
    tcn.predict_temporal_cnn("TEST", closes=close)
    capsys.readouterr()

    monkeypatch.setattr(tcn, "MODEL_CONFIG_VERSION", tcn.MODEL_CONFIG_VERSION + 1)
    tcn.predict_temporal_cnn("TEST", closes=close)

    assert "Training new Temporal CNN" in capsys.readouterr().out
