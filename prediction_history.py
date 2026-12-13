# Prediction history (issue #7).
#
# Fills in the actual closing price for saved forecasts once their target
# day is over, and calculates MAE, RMSE and directional accuracy.
#
# Note: Yahoo changes old adjusted prices after dividends and splits, so a
# saved price can't be compared with a new download directly. Instead we
# take the % move from the reference day to the target day (both from the
# new download) and apply it to the saved reference price:
#
#     actual = reference_price * (adj_target / adj_reference)

import math
from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf

import database
from market_data_utils import MARKET_TZ, NYSE


# ==========================================
# TRADING CALENDAR HELPERS
# ==========================================

# Accept a date, datetime, or 'YYYY-MM-DD' string.
def _to_date(value):
    if isinstance(value, str):
        return datetime.strptime(value[:10], "%Y-%m-%d").date()

    if isinstance(value, datetime):
        return value.date()

    return value


# True if the market already closed on target_date (closing price is final).
def is_session_complete(target_date, now_utc=None):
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


# Last trading day before target_date (for old forecasts saved without a reference date).
def previous_session(target_date):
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

# Download adjusted daily closes from start_date to end_date (inclusive).
# The tests replace this so they don't need the internet.
def fetch_adjusted_closes(ticker, start_date, end_date):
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

    # only one ticker, so take its column
    if isinstance(closes, pd.DataFrame):
        closes = closes.iloc[:, 0]

    closes = closes.dropna()
    closes.index = pd.DatetimeIndex(closes.index).date

    return closes


# Actual close on the same basis as the saved reference price (see top of file).
def comparable_actual_price(reference_price, adj_reference, adj_target):
    if adj_reference <= 0:
        raise ValueError("Adjusted reference price must be positive")

    return reference_price * (adj_target / adj_reference)


# ==========================================
# FILLING IN ACTUAL PRICES
# ==========================================

# Fill in actual prices for forecasts whose target day is over.
# Returns how many were updated, are still waiting, or were skipped.
def update_completed_predictions(ticker, now_utc=None, fetch=None):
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

    # download once for all completed forecasts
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

# True/False if the model got the direction right.
# None if it didn't pick a direction (like the baseline) or there is no
# actual price yet.
def direction_correct(reference_price, predicted_price, actual_price):
    if actual_price is None or predicted_price == reference_price:
        return None

    predicted_up = predicted_price > reference_price
    actual_up = actual_price > reference_price

    return predicted_up == actual_up


# Saved forecasts for a ticker, newest first, grouped by forecast run.
def build_history(ticker):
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


# One row per model prediction (for the table and CSV).
def history_rows(ticker):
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

# MAE, RMSE and directional accuracy for a list of completed rows.
def _score(predictions):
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


# Accuracy of each model on completed forecasts.
# "common" = only dates every model has (fair comparison).
# "all" = every completed forecast, so models can cover different dates.
def compute_metrics(ticker):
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

    # lowest error first
    models.sort(key=lambda m: (m["common"]["mae"] is None, m["common"]["mae"] or 0))

    return {
        "ticker": ticker.upper().strip(),
        "completed_forecasts": len({row["target_date"] for row in completed}),
        "common_target_dates": sorted(common_dates),
        "models": models
    }
