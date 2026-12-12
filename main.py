from intraday_model import predict_next_hour
from models import predict_stock
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
import yfinance as yf
from database import save_predictions
import prediction_history
import pandas_market_calendars as mcal
import pandas as pd
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

app = FastAPI(title="MarketPulse AI API")

MARKET_TZ = ZoneInfo("America/New_York")
DISPLAY_TZ = ZoneInfo("America/Los_Angeles")

market = mcal.get_calendar("NYSE")


@app.get("/")
def home():
    return {
        "message": "MarketPulse AI API is running!",
        "status": "online"
    }


# ==========================================
# ORIGINAL STOCK ENDPOINT
# ==========================================

@app.get("/stock/{ticker}")
def get_stock(ticker: str):
    ticker = ticker.upper().strip()

    stock = yf.Ticker(ticker)
    data = stock.history(period="5d")

    if data.empty:
        raise HTTPException(
            status_code=404,
            detail="Stock not found"
        )

    return {
        "ticker": ticker,
        "price": round(float(data["Close"].iloc[-1]), 2)
    }


# ==========================================
# LATEST AVAILABLE MARKET PRICE
# ==========================================

@app.get("/live/{ticker}")
def get_live_price(ticker: str):
    ticker = ticker.upper().strip()

    if not ticker or not ticker.replace(".", "").replace("-", "").isalnum():
        raise HTTPException(
            status_code=400,
            detail="Invalid stock ticker"
        )

    try:
        # Download recent 5-minute market candles
        stock = yf.Ticker(ticker)

        data = stock.history(
            period="5d",
            interval="5m",
            auto_adjust=True,
            prepost=False
        )

        if data.empty:
            raise HTTPException(
                status_code=404,
                detail="No intraday stock data available"
            )

        data = data.dropna(subset=["Close"])

        if data.empty:
            raise HTTPException(
                status_code=404,
                detail="No valid stock prices available"
            )

        # Current time
        now_utc = datetime.now(timezone.utc)
        now_et = now_utc.astimezone(MARKET_TZ)

        # Find the most recent exchange session
        schedule = market.schedule(
            start_date=now_et.date() - timedelta(days=10),
            end_date=now_et.date() + timedelta(days=1)
        )

        if schedule.empty:
            raise HTTPException(
                status_code=503,
                detail="Market calendar unavailable"
            )

        # Determine whether regular trading is open
        market_open = False

        for _, session in schedule.iterrows():
            if (
                session["market_open"].to_pydatetime()
                <= now_utc
                < session["market_close"].to_pydatetime()
            ):
                market_open = True
                break

        # Use completed 5-minute candles only.
        # yfinance timestamps generally mark candle starts.
        data = data.sort_index()

        if data.index.tz is None:
            data.index = data.index.tz_localize(MARKET_TZ)

        candle_end = data.index + pd.Timedelta(minutes=5)

        completed = data.loc[
            candle_end <= pd.Timestamp(now_utc)
        ]

        if completed.empty:
            raise HTTPException(
                status_code=503,
                detail="No completed candles available"
            )

        latest = completed.iloc[-1]

        candle_start = completed.index[-1]
        observed_at = candle_start + pd.Timedelta(minutes=5)

        observed_at_utc = observed_at.tz_convert("UTC")
        observed_at_pt = observed_at.tz_convert(DISPLAY_TZ)

        # How old is the observation?
        age_seconds = max(
            0,
            (pd.Timestamp(now_utc) - observed_at_utc).total_seconds()
        )

        age_minutes = int(age_seconds // 60)

        latest_price = float(latest["Close"])

        # Previous completed daily close
        daily = stock.history(
            period="10d",
            interval="1d",
            auto_adjust=True
        )

        previous_close = None
        change_percent = None

        if not daily.empty:
            daily = daily.dropna(subset=["Close"])

            if not daily.empty:
                daily_dates = [
                    timestamp.date()
                    for timestamp in daily.index.tz_convert(MARKET_TZ)
                ] if daily.index.tz is not None else [
                    timestamp.date()
                    for timestamp in daily.index
                ]

                completed_daily = daily.loc[
                    [
                        date < now_et.date()
                        for date in daily_dates
                    ]
                ]

                if not completed_daily.empty:
                    previous_close = float(
                        completed_daily["Close"].iloc[-1]
                    )

                    if previous_close != 0:
                        change_percent = (
                            (latest_price - previous_close)
                            / previous_close * 100
                        )

        # Market status
        status = "OPEN" if market_open else "CLOSED"

        return {
            "ticker": ticker,
            "latest_price": round(latest_price, 2),
            "previous_close": (
                round(previous_close, 2)
                if previous_close is not None
                else None
            ),
            "change_percent": (
                round(change_percent, 2)
                if change_percent is not None
                else None
            ),
            "market_status": status,
            "price_timestamp": observed_at_pt.isoformat(),
            "price_time_display": observed_at_pt.strftime(
                "%I:%M %p PT"
            ),
            "data_age_minutes": age_minutes,
            "data_interval": "5m",
            "data_source": "Yahoo Finance",
            "is_delayed": age_minutes > 5,
            "last_refreshed": now_utc.astimezone(
                DISPLAY_TZ
            ).isoformat()
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=f"Market data unavailable: {error}"
        )


# ==========================================
# EXISTING NEXT-DAY PREDICTIONS
# ==========================================

@app.get("/predict/{ticker}")
def predict(ticker: str):
    ticker = ticker.upper().strip()

    if not ticker or not ticker.replace(".", "").replace("-", "").isalnum():
        raise HTTPException(
            status_code=400,
            detail="Invalid stock ticker"
        )

    try:
        data = predict_stock(ticker)
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=f"Prediction unavailable: {error}"
        )

    if "error" in data:
        raise HTTPException(
            status_code=404,
            detail=data["error"]
        )

    # Determine the correct target trading session.
    now_utc = datetime.now(timezone.utc)
    today = now_utc.astimezone(MARKET_TZ).date()

    schedule = market.schedule(
        start_date=today,
        end_date=today + timedelta(days=14)
    )

    if schedule.empty:
        raise HTTPException(
            status_code=503,
            detail="No upcoming trading sessions found"
        )

    target_date = None

    for session_date, session in schedule.iterrows():
        session_day = session_date.date()
        market_open = session["market_open"].to_pydatetime()

        # Before today's market opens, use today's session.
        if session_day == today and now_utc < market_open:
            target_date = session_day
            break

        # During or after today's session, use the next session.
        if session_day > today:
            target_date = session_day
            break

    if target_date is None:
        raise HTTPException(
            status_code=503,
            detail="Next trading day not found"
        )

    target_date = str(target_date)

    # Save all model forecasts and the trading signal.
    save_result = save_predictions(
        ticker,
        target_date,
        data
    )

    data["target_date"] = target_date
    data["save_status"] = save_result

    return data


# ==========================================
# PREDICTION HISTORY (issue #7)
# ==========================================

def clean_history_ticker(ticker):
    """Normalize a ticker, or raise 400 if it is not a valid symbol."""
    ticker = ticker.upper().strip()

    if not ticker or not ticker.replace(".", "").replace("-", "").isalnum():
        raise HTTPException(
            status_code=400,
            detail="Invalid stock ticker"
        )

    return ticker


def refresh_actual_prices(ticker):
    """
    Fill in actual prices for finished target days before reading history.
    If market data is unavailable, history is still returned; forecasts
    simply stay pending until the next request.
    """
    try:
        return prediction_history.update_completed_predictions(ticker)
    except Exception as error:
        return {
            "updated": 0,
            "waiting": 0,
            "skipped": [],
            "error": f"Actual prices not updated: {error}"
        }


@app.get("/history/{ticker}")
def get_history(ticker: str, refresh: bool = True):
    """
    Saved forecasts for a ticker, newest first. A valid ticker with no
    saved forecasts returns an empty list.
    """
    ticker = clean_history_ticker(ticker)

    update = refresh_actual_prices(ticker) if refresh else None

    return {
        "ticker": ticker,
        "update": update,
        "history": prediction_history.build_history(ticker)
    }


@app.get("/history/{ticker}/metrics")
def get_history_metrics(ticker: str, refresh: bool = True):
    """MAE, RMSE and directional accuracy for each model."""
    ticker = clean_history_ticker(ticker)

    if refresh:
        refresh_actual_prices(ticker)

    return prediction_history.compute_metrics(ticker)


@app.get("/history/{ticker}/export")
def export_history(ticker: str):
    """Download the prediction history as a CSV file."""
    ticker = clean_history_ticker(ticker)

    return Response(
        content=prediction_history.history_csv(ticker),
        media_type="text/csv",
        headers={
            "Content-Disposition":
                f'attachment; filename="{ticker}_prediction_history.csv"'
        }
    )



# ==========================================
# NEXT HOUR STOCK PREDICTIONS
# ==========================================

@app.get("/predict-hour/{ticker}")
def predict_hour(ticker: str):
    ticker = ticker.upper().strip()

    if not ticker or not ticker.replace(".", "").replace("-", "").isalnum():
        raise HTTPException(
            status_code=400,
            detail="Invalid stock ticker"
        )

    try:
        results = predict_next_hour(ticker)
        return results

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Unable to generate next-hour forecast"
        )



# ==========================================
# VOLATILITY AND RISK ANALYSIS
# ==========================================

@app.get("/volatility/{ticker}")
def volatility_forecast(ticker: str):

    from fastapi import HTTPException
    from volatility_model import predict_volatility

    try:
        return predict_volatility(ticker)

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail="Unable to complete volatility analysis."
        ) from error




# ==========================================
# STOCK DIRECTION CLASSIFICATION
# ==========================================

@app.get("/direction/{ticker}/{model_key}")
def direction_forecast(ticker: str, model_key: str):

    from fastapi import HTTPException
    from direction_model import predict_direction

    try:
        return predict_direction(ticker, model_key)

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except Exception as error:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail="Stock direction analysis failed."
        ) from error

