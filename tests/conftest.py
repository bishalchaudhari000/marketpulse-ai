# Shared test setup. Each test uses its own empty database in a temp folder
# so the real predictions.db is never touched.

from datetime import date

import pandas as pd
import pytest

import database


@pytest.fixture(autouse=True)
def temp_database(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test_predictions.db")
    return tmp_path / "test_predictions.db"


# Build the dictionary that /predict passes to save_predictions.
def make_forecast(reference_price, predictions, reference_date=None, signal="BUY"):
    data = {
        "latest_close": reference_price,
        "trading_signal": {"signal": signal, "score": 75.0},
        "models": {
            name: {"predicted_price": price}
            for name, price in predictions.items()
        }
    }

    if reference_date is not None:
        data["latest_date"] = reference_date

    return data


# Fake version of fetch_adjusted_closes that returns the given prices instead of using Yahoo.
def fake_closes(prices):
    series = pd.Series({
        date.fromisoformat(day): price
        for day, price in prices.items()
    })

    calls = []

    def fetch(ticker, start_date, end_date):
        calls.append((ticker, start_date, end_date))
        return series

    fetch.calls = calls
    return fetch
