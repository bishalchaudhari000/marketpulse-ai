"""Tests for the dashboard's prediction history panel data helpers."""

import pandas as pd
import pytest

import history_panel as hp


def run(target, reference_price, predictions, actual=None, status=None):
    """A forecast run shaped like the /history/{ticker} response."""
    return {
        "run_id": 1,
        "ticker": "AAPL",
        "prediction_date": "2026-12-09",
        "reference_date": "2026-12-09",
        "target_date": target,
        "reference_price": reference_price,
        "trading_signal": "BUY",
        "agreement_score": 70.0,
        "status": status or ("pending" if actual is None else "complete"),
        "predictions": [
            {
                "model": name,
                "predicted_price": price,
                "actual_price": actual,
                "error": None if actual is None else price - actual,
                "absolute_error": None if actual is None else abs(price - actual),
                "direction_correct": None if actual is None else (
                    None if price == reference_price
                    else (price > reference_price) == (actual > reference_price)
                )
            }
            for name, price in predictions.items()
        ]
    }


def score(mae, count=1, accuracy=None, calls=0):
    return {
        "count": count,
        "mae": mae,
        "rmse": mae,
        "directional_accuracy": accuracy,
        "direction_count": calls
    }


def metrics(*models):
    return {
        "common_target_dates": ["2026-12-10"],
        "completed_forecasts": 1,
        "models": [
            {"model": name, "common": common, "all": every}
            for name, common, every in models
        ]
    }


HISTORY = [
    run("2026-12-11", 101.0, {"LSTM": 103.0, "Baseline": 101.0}),
    run("2026-12-10", 100.0, {"LSTM": 102.0, "Baseline": 100.0}, actual=101.0),
]


# ==========================================
# FLATTENING AND SUMMARY
# ==========================================

def test_flatten_history_has_one_row_per_prediction():
    rows = hp.flatten_history(HISTORY)

    assert len(rows) == 4
    assert list(rows["Target Date"].unique()) == ["2026-12-11", "2026-12-10"]
    assert set(rows["Status"]) == {"Pending", "Complete"}


def test_flatten_empty_history_keeps_columns():
    rows = hp.flatten_history([])

    assert rows.empty
    assert "Predicted Price" in rows.columns


def test_summary_counts():
    assert hp.summarize_history(HISTORY) == {
        "total": 2, "complete": 1, "pending": 1
    }


# ==========================================
# METRICS TABLE
# ==========================================

def test_metrics_table_sorted_by_mae():
    table = hp.metrics_table(metrics(
        ("LSTM", score(3.0), score(3.0)),
        ("Baseline", score(1.0), score(1.0)),
        ("New Model", score(None, count=0), score(2.0)),
    ))

    assert list(table["Model"]) == ["Baseline", "LSTM", "New Model"]


def test_metrics_table_uses_selected_scope():
    table = hp.metrics_table(metrics(
        ("LSTM", score(3.0, count=1), score(5.0, count=4)),
    ), scope="all")

    assert table.loc[0, "MAE ($)"] == 5.0
    assert table.loc[0, "Forecasts"] == 4


def test_metrics_table_empty():
    table = hp.metrics_table({"models": []})

    assert table.empty
    assert hp.best_model(table) is None


# ==========================================
# BEST MODEL
# ==========================================

def test_best_model_beats_baseline():
    table = hp.metrics_table(metrics(
        ("LSTM", score(0.5), score(0.5)),
        ("Baseline", score(1.0), score(1.0)),
    ))

    assert hp.best_model(table) == {
        "model": "LSTM", "mae": 0.5, "beats_baseline": True
    }


def test_baseline_is_best():
    table = hp.metrics_table(metrics(
        ("LSTM", score(3.0), score(3.0)),
        ("Baseline", score(1.0), score(1.0)),
    ))

    best = hp.best_model(table)

    assert best["model"] == "Baseline"
    assert best["beats_baseline"] is None


def test_best_model_without_baseline():
    table = hp.metrics_table(metrics(("LSTM", score(3.0), score(3.0))))

    assert hp.best_model(table)["beats_baseline"] is None


def test_unscored_models_are_ignored():
    table = hp.metrics_table(metrics(
        ("New Model", score(None, count=0), score(None, count=0)),
    ))

    assert hp.best_model(table) is None


# ==========================================
# CHART DATA
# ==========================================

def test_actual_vs_predicted_has_one_actual_per_completed_date():
    chart = hp.actual_vs_predicted(hp.flatten_history(HISTORY))

    actual = chart[chart["Series"] == "Actual"]

    assert len(actual) == 1
    assert actual.iloc[0]["Price"] == 101.0
    assert actual.iloc[0]["Target Date"] == pd.Timestamp("2026-12-10")
    # Predictions for both dates, including the pending one.
    assert len(chart[chart["Series"] == "LSTM"]) == 2


def test_actual_vs_predicted_empty():
    chart = hp.actual_vs_predicted(hp.flatten_history([]))

    assert chart.empty
    assert list(chart.columns) == ["Target Date", "Series", "Price"]


def test_error_rows_only_completed():
    errors = hp.error_rows(hp.flatten_history(HISTORY))

    assert len(errors) == 2
    assert sorted(errors["Error"]) == pytest.approx([-1.0, 1.0])


def test_series_colors_known_and_new_models():
    colors = hp.series_colors(["Actual", "LSTM", "Temporal CNN", "Another"])

    assert colors[0] == hp.WHITE
    assert colors[1] == hp.MODEL_COLORS["LSTM"]
    assert colors[2] == hp.EXTRA_COLORS[0]
    assert colors[3] == hp.EXTRA_COLORS[1]


# ==========================================
# CHARTS BUILD WITHOUT ERRORS
# ==========================================

def test_charts_build():
    rows = hp.flatten_history(HISTORY)
    table = hp.metrics_table(metrics(
        ("LSTM", score(1.0, accuracy=100.0, calls=1), score(1.0)),
        ("Baseline", score(0.0), score(0.0)),
    ))

    assert hp._price_chart(hp.actual_vs_predicted(rows)).to_dict()
    assert hp._error_chart(hp.error_rows(rows)).to_dict()
    assert hp._metric_chart(table, "MAE ($)", "MAE").to_dict()
