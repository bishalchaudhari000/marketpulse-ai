"""
Prediction tracking and history (GitHub issue #7).

This module does three jobs:

1. Finds saved forecasts whose target trading day has finished.
2. Fills in the actual closing price for those forecasts, on the same
   price basis as the saved reference price (see below).
3. Computes accuracy metrics (MAE, RMSE, directional accuracy) so the
   models can be compared on the same target dates.

Why prices need to be made "comparable"
---------------------------------------
The models are trained on Yahoo Finance *adjusted* prices. When a company
pays a dividend or splits its stock, Yahoo rewrites all earlier adjusted
prices. A reference price saved last week may no longer match the
adjusted price Yahoo reports today for the same day.

So we never compare a saved price directly with a freshly downloaded one.
Instead we measure the actual move from the reference day to the target
day using freshly downloaded prices (both days on today's basis), and
apply that move to the saved reference price:

    comparable_actual = reference_price * (adj_target / adj_reference)

The ratio adj_target / adj_reference is unaffected by later adjustments,
because Yahoo scales both days by the same factor. The result is on the
same basis as the saved reference and predicted prices.
"""

import math
from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf

import database
from market_data_utils import MARKET_TZ, NYSE


# ==========================================
# TRADING CALENDAR HELPERS
# ==========================================

def _to_date(value):
    """Accept a date, datetime, or 'YYYY-MM-DD' string."""
    if isinstance(value, str):
        return datetime.strptime(value[:10], "%Y-%m-%d").date()

    if isinstance(value, datetime):
        return value.date()

    return value


def is_session_complete(target_date, now_utc=None):
    """
    True when the NYSE session on target_date has closed, so its daily
    closing price is final. Non-trading days are never "complete" because
    they have no closing price.
    """
    target_date = _to_date(target_date)
    now_utc = now_utc or datetime.now(timezone.utc)

    schedule = NYSE.schedule(
        start_date=target_date,
        end_date=target_date
    )

    if schedule.empty:
        return False

    market_close = schedule.iloc[0]["market_close"].to_pydatetime()

    return now_utc >= market_close


def previous_session(target_date):
    """
    The last NYSE trading session before target_date.

    Used for forecasts saved before the reference date was stored: a
    next-trading-day forecast is always based on the previous session's
    close.
    """
    target_date = _to_date(target_date)

    schedule = NYSE.schedule(
        start_date=target_date - timedelta(days=14),
        end_date=target_date - timedelta(days=1)
    )

    if schedule.empty:
        return None

    return schedule.index[-1].date()


# ==========================================
# MARKET DATA
# ==========================================

def fetch_adjusted_closes(ticker, start_date, end_date):
    """
    Download adjusted daily closes from start_date through end_date
    (inclusive). Returns a pandas Series indexed by date.

    Tests replace this function so they never call the internet.
    """
    data = yf.download(
        ticker,
        start=str(start_date),
        # yfinance treats "end" as exclusive.
        end=str(_to_date(end_date) + timedelta(days=1)),
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        return pd.Series(dtype=float)

    closes = data["Close"]

    # yfinance returns one column per ticker; we asked for one ticker.
    if isinstance(closes, pd.DataFrame):
        closes = closes.iloc[:, 0]

    closes = closes.dropna()
    closes.index = pd.DatetimeIndex(closes.index).date

    return closes


def comparable_actual_price(reference_price, adj_reference, adj_target):
    """
    Put the actual target-day close on the same basis as the saved
    reference price. See the module docstring for why.
    """
    if adj_reference <= 0:
        raise ValueError("Adjusted reference price must be positive")

    return reference_price * (adj_target / adj_reference)


# ==========================================
# FILLING IN ACTUAL PRICES
# ==========================================

def update_completed_predictions(ticker, now_utc=None, fetch=None):
    """
    Fill in actual prices for every saved forecast of this ticker whose
    target session has finished and that has no actual price yet.

    Returns a summary: how many forecasts were updated, how many are still
    waiting for their target day, and any that could not be filled.
    """
    ticker = ticker.upper().strip()
    now_utc = now_utc or datetime.now(timezone.utc)
    fetch = fetch or fetch_adjusted_closes

    pending = database.get_pending_runs(ticker)

    summary = {
        "updated": 0,
        "waiting": 0,
        "skipped": []
    }

    completed = []

    for run in pending:
        if not is_session_complete(run["target_date"], now_utc):
            summary["waiting"] += 1
            continue

        reference_date = run["reference_date"] or previous_session(
            run["target_date"]
        )

        if reference_date is None:
            summary["skipped"].append({
                "target_date": run["target_date"],
                "reason": "Reference trading day not found"
            })
            continue

        completed.append((run, _to_date(reference_date)))

    if not completed:
        return summary

    # One download covers every completed forecast.
    start = min(reference for _, reference in completed)
    end = max(_to_date(run["target_date"]) for run, _ in completed)

    closes = fetch(ticker, start, end)

    for run, reference_date in completed:
        target_date = _to_date(run["target_date"])

        if reference_date not in closes.index or target_date not in closes.index:
            summary["skipped"].append({
                "target_date": run["target_date"],
                "reason": "Closing price not available yet"
            })
            continue

        actual = comparable_actual_price(
            run["reference_price"],
            float(closes[reference_date]),
            float(closes[target_date])
        )

        database.set_actual_price(run["run_id"], round(actual, 4))
        summary["updated"] += 1

    return summary


# ==========================================
# HISTORY
# ==========================================

def direction_correct(reference_price, predicted_price, actual_price):
    """
    Did the model predict the right direction (up vs. down/flat)?

    Returns None when the model made no directional call (predicted the
    reference price exactly, as the Baseline always does) or when the
    actual price is not known yet.
    """
    if actual_price is None or predicted_price == reference_price:
        return None

    predicted_up = predicted_price > reference_price
    actual_up = actual_price > reference_price

    return predicted_up == actual_up


def build_history(ticker):
    """
    Saved forecasts for a ticker, newest target date first, with each
    model's prediction grouped under its forecast run.
    """
    rows = database.get_prediction_history(ticker)

    runs = {}

    for row in rows:
        run_id = row["run_id"]

        if run_id not in runs:
            runs[run_id] = {
                "run_id": run_id,
                "ticker": row["ticker"],
                "prediction_date": row["prediction_date"],
                "reference_date": row["reference_date"],
                "target_date": row["target_date"],
                "reference_price": row["reference_price"],
                "trading_signal": row["trading_signal"],
                "agreement_score": row["agreement_score"],
                "status": "complete",
                "predictions": []
            }

        actual = row["actual_price"]

        if actual is None:
            runs[run_id]["status"] = "pending"

        error = None if actual is None else row["predicted_price"] - actual

        runs[run_id]["predictions"].append({
            "model": row["model"],
            "predicted_price": row["predicted_price"],
            "actual_price": actual,
            "error": None if error is None else round(error, 4),
            "absolute_error": None if error is None else round(abs(error), 4),
            "direction_correct": direction_correct(
                row["reference_price"],
                row["predicted_price"],
                actual
            )
        })

    return sorted(
        runs.values(),
        key=lambda run: run["target_date"],
        reverse=True
    )


def history_rows(ticker):
    """One flat row per model prediction, for tables and CSV export."""
    rows = []

    for run in build_history(ticker):
        for prediction in run["predictions"]:
            rows.append({
                "ticker": run["ticker"],
                "prediction_date": run["prediction_date"],
                "reference_date": run["reference_date"],
                "target_date": run["target_date"],
                "reference_price": run["reference_price"],
                "trading_signal": run["trading_signal"],
                "agreement_score": run["agreement_score"],
                **prediction
            })

    return rows


def history_csv(ticker):
    columns = [
        "ticker", "prediction_date", "reference_date", "target_date",
        "reference_price", "trading_signal", "agreement_score", "model",
        "predicted_price", "actual_price", "error", "absolute_error",
        "direction_correct"
    ]

    return pd.DataFrame(history_rows(ticker), columns=columns).to_csv(
        index=False
    )


# ==========================================
# METRICS
# ==========================================

def _score(predictions):
    """MAE, RMSE and directional accuracy for a list of completed rows."""
    if not predictions:
        return {
            "count": 0,
            "mae": None,
            "rmse": None,
            "directional_accuracy": None,
            "direction_count": 0
        }

    errors = [row["predicted_price"] - row["actual_price"] for row in predictions]

    mae = sum(abs(error) for error in errors) / len(errors)
    rmse = math.sqrt(sum(error ** 2 for error in errors) / len(errors))

    calls = [
        row["direction_correct"]
        for row in predictions
        if row["direction_correct"] is not None
    ]

    accuracy = None if not calls else sum(calls) / len(calls) * 100

    return {
        "count": len(predictions),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "directional_accuracy": None if accuracy is None else round(accuracy, 2),
        "direction_count": len(calls)
    }


def compute_metrics(ticker):
    """
    Accuracy of each model on forecasts whose actual price is known.

    "common" scores every model on the same target dates only, the dates
    for which every model has a completed forecast, so the comparison is
    fair. "all" scores each model on every completed forecast it has,
    which includes more data but may cover different dates per model
    (for example, a model added later has fewer forecasts).
    """
    completed = [
        row for row in history_rows(ticker)
        if row["actual_price"] is not None
    ]

    by_model = {}

    for row in completed:
        by_model.setdefault(row["model"], []).append(row)

    if not by_model:
        common_dates = set()
    else:
        common_dates = set.intersection(*(
            {row["target_date"] for row in rows}
            for rows in by_model.values()
        ))

    models = []

    for name in sorted(by_model):
        rows = by_model[name]
        common_rows = [row for row in rows if row["target_date"] in common_dates]

        models.append({
            "model": name,
            "common": _score(common_rows),
            "all": _score(rows)
        })

    # Lowest error on the shared dates first.
    models.sort(key=lambda m: (m["common"]["mae"] is None, m["common"]["mae"] or 0))

    return {
        "ticker": ticker.upper().strip(),
        "completed_forecasts": len({row["target_date"] for row in completed}),
        "common_target_dates": sorted(common_dates),
        "models": models
    }
