"""API tests for the prediction history endpoints (issue #7)."""

import pytest
from fastapi.testclient import TestClient

import database
import main
import prediction_history
from conftest import fake_closes, make_forecast


client = TestClient(main.app)


@pytest.fixture(autouse=True)
def no_market_data(monkeypatch):
    """Never call Yahoo Finance from these tests."""
    monkeypatch.setattr(
        prediction_history,
        "fetch_adjusted_closes",
        fake_closes({"2026-12-10": 100.0, "2026-12-11": 101.0})
    )


@pytest.mark.parametrize("path", [
    "/history/AB$C",
    "/history/AB$C/metrics",
    "/history/AB$C/export",
])
def test_invalid_ticker_returns_400(path):
    response = client.get(path)

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid stock ticker"


def test_valid_ticker_without_history_returns_empty_list():
    response = client.get("/history/MSFT")

    assert response.status_code == 200
    assert response.json()["history"] == []


def test_hyphenated_ticker_is_accepted():
    assert client.get("/history/BRK-B").status_code == 200


def test_history_fills_finished_forecast():
    database.save_predictions(
        "AAPL", "2026-12-11",
        make_forecast(100.0, {"LSTM": 102.0}, "2026-12-10")
    )

    body = client.get("/history/aapl").json()

    assert body["ticker"] == "AAPL"
    assert body["update"]["updated"] == 1
    assert body["history"][0]["predictions"][0]["actual_price"] == pytest.approx(101.0)


def test_history_without_refresh_leaves_forecast_pending():
    database.save_predictions(
        "AAPL", "2026-12-11",
        make_forecast(100.0, {"LSTM": 102.0}, "2026-12-10")
    )

    body = client.get("/history/AAPL?refresh=false").json()

    assert body["update"] is None
    assert body["history"][0]["status"] == "pending"


def test_market_data_failure_still_returns_history(monkeypatch):
    def broken(*args):
        raise ConnectionError("Yahoo Finance unreachable")

    monkeypatch.setattr(prediction_history, "fetch_adjusted_closes", broken)
    database.save_predictions(
        "AAPL", "2026-12-11",
        make_forecast(100.0, {"LSTM": 102.0}, "2026-12-10")
    )

    response = client.get("/history/AAPL")

    assert response.status_code == 200
    assert "Yahoo Finance unreachable" in response.json()["update"]["error"]
    assert response.json()["history"][0]["status"] == "pending"


def test_metrics_endpoint():
    database.save_predictions(
        "AAPL", "2026-12-11",
        make_forecast(100.0, {"LSTM": 102.0}, "2026-12-10")
    )

    body = client.get("/history/AAPL/metrics").json()

    assert body["completed_forecasts"] == 1
    assert body["models"][0]["common"]["mae"] == pytest.approx(1.0)


def test_export_returns_csv_file():
    database.save_predictions(
        "AAPL", "2026-12-11",
        make_forecast(100.0, {"LSTM": 102.0}, "2026-12-10")
    )

    response = client.get("/history/AAPL/export")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert "AAPL_prediction_history.csv" in response.headers["content-disposition"]
    assert len(response.text.strip().splitlines()) == 2
