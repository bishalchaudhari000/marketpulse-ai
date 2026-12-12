"""Tests for prediction tracking and history (issue #7)."""

import sqlite3
from datetime import date, datetime, timezone

import pytest

import database
import prediction_history as ph
from conftest import fake_closes, make_forecast


# December NYSE sessions close at 4:00 PM New York time = 21:00 UTC.
FRI_BEFORE_CLOSE = datetime(2026, 12, 11, 15, 0, tzinfo=timezone.utc)
FRI_AFTER_CLOSE = datetime(2026, 12, 11, 22, 0, tzinfo=timezone.utc)
MON_AFTER_CLOSE = datetime(2026, 12, 14, 22, 0, tzinfo=timezone.utc)


# ==========================================
# TRADING CALENDAR
# ==========================================

def test_session_not_complete_before_close():
    assert not ph.is_session_complete("2026-12-11", FRI_BEFORE_CLOSE)


def test_session_complete_after_close():
    assert ph.is_session_complete("2026-12-11", FRI_AFTER_CLOSE)


def test_future_session_not_complete():
    assert not ph.is_session_complete("2026-12-14", FRI_AFTER_CLOSE)


def test_weekend_is_never_complete():
    assert not ph.is_session_complete("2026-12-12", MON_AFTER_CLOSE)


def test_holiday_is_never_complete():
    # Christmas Day is an NYSE holiday.
    later = datetime(2026, 12, 30, tzinfo=timezone.utc)
    assert not ph.is_session_complete("2026-12-25", later)


def test_previous_session_skips_weekend():
    assert ph.previous_session("2026-12-14") == date(2026, 12, 11)


def test_previous_session_skips_holiday():
    # Monday Dec 28 follows the Christmas holiday and a weekend.
    assert ph.previous_session("2026-12-28") == date(2026, 12, 24)


# ==========================================
# COMPARABLE PRICES
# ==========================================

def test_comparable_price_without_adjustment():
    assert ph.comparable_actual_price(100.0, 100.0, 103.0) == pytest.approx(103.0)


def test_comparable_price_after_stock_split():
    # Saved at $200. After a 2-for-1 split Yahoo reports the reference day
    # as $100 and the target day as $105: a 5% rise, so $210 on the saved basis.
    assert ph.comparable_actual_price(200.0, 100.0, 105.0) == pytest.approx(210.0)


def test_comparable_price_after_dividend_adjustment():
    # A dividend lowers both adjusted prices by the same factor.
    factor = 0.98
    actual = ph.comparable_actual_price(50.0, 50.0 * factor, 51.0 * factor)
    assert actual == pytest.approx(51.0)


def test_comparable_price_rejects_bad_reference():
    with pytest.raises(ValueError):
        ph.comparable_actual_price(100.0, 0.0, 101.0)


# ==========================================
# DIRECTION
# ==========================================

def test_direction_correct_up():
    assert ph.direction_correct(100, 101, 102) is True


def test_direction_wrong():
    assert ph.direction_correct(100, 101, 99) is False


def test_flat_actual_counts_as_down():
    assert ph.direction_correct(100, 99, 100) is True


def test_no_call_when_prediction_equals_reference():
    assert ph.direction_correct(100, 100, 102) is None


def test_no_call_when_actual_unknown():
    assert ph.direction_correct(100, 101, None) is None


# ==========================================
# DATABASE
# ==========================================

def test_reference_date_is_saved():
    database.save_predictions(
        "AAPL", "2026-12-14",
        make_forecast(100.0, {"LSTM": 101.0}, reference_date="2026-12-11")
    )

    runs = database.get_pending_runs("aapl")

    assert len(runs) == 1
    assert runs[0]["reference_date"] == "2026-12-11"
    assert runs[0]["reference_price"] == 100.0


def test_old_database_gets_reference_date_column(temp_database):
    # A database created before this feature, with one saved forecast.
    with sqlite3.connect(temp_database) as conn:
        conn.execute("""
            CREATE TABLE forecast_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                prediction_date TEXT NOT NULL,
                target_date TEXT NOT NULL,
                reference_price REAL NOT NULL,
                trading_signal TEXT NOT NULL,
                agreement_score REAL NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(ticker, target_date)
            )
        """)
        conn.execute("""
            INSERT INTO forecast_runs VALUES
            (1, 'AAPL', '2026-12-03', '2026-12-04', 345.67, 'BUY', 81.75, 'x')
        """)

    database.create_database()

    with sqlite3.connect(temp_database) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(forecast_runs)")}
        count = conn.execute("SELECT COUNT(*) FROM forecast_runs").fetchone()[0]

    assert "reference_date" in columns
    assert count == 1


# ==========================================
# FILLING IN ACTUAL PRICES
# ==========================================

def test_completed_forecast_gets_actual_price():
    database.save_predictions(
        "AAPL", "2026-12-11",
        make_forecast(100.0, {"LSTM": 102.0, "Baseline": 100.0}, "2026-12-10")
    )
    fetch = fake_closes({"2026-12-10": 100.0, "2026-12-11": 101.0})

    summary = ph.update_completed_predictions("AAPL", FRI_AFTER_CLOSE, fetch)

    assert summary["updated"] == 1
    history = ph.build_history("AAPL")
    lstm = next(p for p in history[0]["predictions"] if p["model"] == "LSTM")

    assert history[0]["status"] == "complete"
    assert lstm["actual_price"] == pytest.approx(101.0)
    assert lstm["absolute_error"] == pytest.approx(1.0)
    assert lstm["direction_correct"] is True


def test_unfinished_target_day_is_not_filled():
    database.save_predictions(
        "AAPL", "2026-12-11",
        make_forecast(100.0, {"LSTM": 102.0}, "2026-12-10")
    )
    fetch = fake_closes({"2026-12-10": 100.0, "2026-12-11": 101.0})

    summary = ph.update_completed_predictions("AAPL", FRI_BEFORE_CLOSE, fetch)

    assert summary == {"updated": 0, "waiting": 1, "skipped": []}
    assert fetch.calls == []
    assert ph.build_history("AAPL")[0]["status"] == "pending"


def test_actual_price_uses_saved_basis_after_split():
    # Forecast saved at $200; a 2-for-1 split happened afterwards.
    database.save_predictions(
        "NVDA", "2026-12-11",
        make_forecast(200.0, {"LSTM": 204.0}, "2026-12-10")
    )
    fetch = fake_closes({"2026-12-10": 100.0, "2026-12-11": 101.0})

    ph.update_completed_predictions("NVDA", FRI_AFTER_CLOSE, fetch)

    lstm = ph.build_history("NVDA")[0]["predictions"][0]
    assert lstm["actual_price"] == pytest.approx(202.0)
    assert lstm["absolute_error"] == pytest.approx(2.0)


def test_forecast_without_reference_date_uses_previous_session():
    # Forecasts saved before this feature have no reference_date.
    database.save_predictions(
        "AAPL", "2026-12-14",
        make_forecast(100.0, {"LSTM": 99.0})
    )
    fetch = fake_closes({"2026-12-11": 100.0, "2026-12-14": 98.0})

    summary = ph.update_completed_predictions("AAPL", MON_AFTER_CLOSE, fetch)

    assert summary["updated"] == 1
    assert ph.build_history("AAPL")[0]["predictions"][0]["actual_price"] == pytest.approx(98.0)


def test_missing_close_is_skipped():
    database.save_predictions(
        "AAPL", "2026-12-11",
        make_forecast(100.0, {"LSTM": 102.0}, "2026-12-10")
    )
    fetch = fake_closes({"2026-12-10": 100.0})

    summary = ph.update_completed_predictions("AAPL", FRI_AFTER_CLOSE, fetch)

    assert summary["updated"] == 0
    assert summary["skipped"][0]["target_date"] == "2026-12-11"
    assert ph.build_history("AAPL")[0]["status"] == "pending"


def test_already_filled_forecast_is_not_refetched():
    database.save_predictions(
        "AAPL", "2026-12-11",
        make_forecast(100.0, {"LSTM": 102.0}, "2026-12-10")
    )
    fetch = fake_closes({"2026-12-10": 100.0, "2026-12-11": 101.0})

    ph.update_completed_predictions("AAPL", FRI_AFTER_CLOSE, fetch)
    ph.update_completed_predictions("AAPL", FRI_AFTER_CLOSE, fetch)

    assert len(fetch.calls) == 1


def test_one_download_covers_many_forecasts():
    for reference, target in [("2026-12-09", "2026-12-10"), ("2026-12-10", "2026-12-11")]:
        database.save_predictions(
            "AAPL", target,
            make_forecast(100.0, {"LSTM": 101.0}, reference)
        )
    fetch = fake_closes({
        "2026-12-09": 100.0, "2026-12-10": 100.0, "2026-12-11": 101.0
    })

    summary = ph.update_completed_predictions("AAPL", FRI_AFTER_CLOSE, fetch)

    assert summary["updated"] == 2
    assert fetch.calls == [("AAPL", date(2026, 12, 9), date(2026, 12, 11))]


# ==========================================
# HISTORY
# ==========================================

def test_empty_history_for_unknown_ticker():
    assert ph.build_history("MSFT") == []


def test_history_is_newest_first_and_per_ticker():
    database.save_predictions("AAPL", "2026-12-10", make_forecast(100.0, {"LSTM": 101.0}))
    database.save_predictions("AAPL", "2026-12-11", make_forecast(101.0, {"LSTM": 102.0}))
    database.save_predictions("MSFT", "2026-12-11", make_forecast(400.0, {"LSTM": 401.0}))

    history = ph.build_history("AAPL")

    assert [run["target_date"] for run in history] == ["2026-12-11", "2026-12-10"]
    assert all(run["ticker"] == "AAPL" for run in history)


def test_csv_export_has_one_row_per_model():
    database.save_predictions(
        "AAPL", "2026-12-11",
        make_forecast(100.0, {"LSTM": 101.0, "Linear Regression": 99.5})
    )

    lines = ph.history_csv("AAPL").strip().splitlines()

    assert lines[0].startswith("ticker,prediction_date,reference_date,target_date")
    assert len(lines) == 3


def test_csv_export_with_no_history_has_header_only():
    lines = ph.history_csv("AAPL").strip().splitlines()
    assert len(lines) == 1


# ==========================================
# METRICS
# ==========================================

def fill(ticker, target, reference_price, predictions, actual):
    """Save a forecast and fill in its actual price."""
    database.save_predictions(
        ticker, target, make_forecast(reference_price, predictions)
    )
    run_id = database.get_pending_runs(ticker)[-1]["run_id"]
    database.set_actual_price(run_id, actual)


def test_metrics_mae_rmse_and_direction():
    fill("AAPL", "2026-12-10", 100.0, {"LSTM": 102.0}, 101.0)  # error +1, right way
    fill("AAPL", "2026-12-11", 100.0, {"LSTM": 97.0}, 101.0)   # error -4, wrong way

    lstm = ph.compute_metrics("AAPL")["models"][0]["common"]

    assert lstm["count"] == 2
    assert lstm["mae"] == pytest.approx(2.5)
    assert lstm["rmse"] == pytest.approx((17 / 2) ** 0.5, abs=1e-4)
    assert lstm["directional_accuracy"] == pytest.approx(50.0)
    assert lstm["direction_count"] == 2


def test_baseline_has_no_directional_accuracy():
    fill("AAPL", "2026-12-11", 100.0, {"Baseline": 100.0}, 101.0)

    baseline = ph.compute_metrics("AAPL")["models"][0]["common"]

    assert baseline["mae"] == pytest.approx(1.0)
    assert baseline["directional_accuracy"] is None
    assert baseline["direction_count"] == 0


def test_models_compared_on_same_target_dates():
    # A model added later only has the second forecast.
    fill("AAPL", "2026-12-10", 100.0, {"LSTM": 110.0}, 100.0)
    fill("AAPL", "2026-12-11", 100.0, {"LSTM": 101.0, "New Model": 103.0}, 100.0)

    metrics = ph.compute_metrics("AAPL")
    by_name = {m["model"]: m for m in metrics["models"]}

    assert metrics["common_target_dates"] == ["2026-12-11"]
    assert by_name["LSTM"]["common"]["count"] == 1
    assert by_name["LSTM"]["common"]["mae"] == pytest.approx(1.0)
    assert by_name["LSTM"]["all"]["count"] == 2
    assert by_name["LSTM"]["all"]["mae"] == pytest.approx(5.5)
    assert by_name["New Model"]["common"]["mae"] == pytest.approx(3.0)


def test_metrics_sorted_by_lowest_error():
    fill("AAPL", "2026-12-11", 100.0, {"A": 105.0, "B": 101.0}, 100.0)

    names = [m["model"] for m in ph.compute_metrics("AAPL")["models"]]

    assert names == ["B", "A"]


def test_pending_forecasts_are_not_scored():
    database.save_predictions("AAPL", "2026-12-11", make_forecast(100.0, {"LSTM": 101.0}))

    metrics = ph.compute_metrics("AAPL")

    assert metrics["completed_forecasts"] == 0
    assert metrics["models"] == []
