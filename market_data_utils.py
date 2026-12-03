from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_market_calendars as mcal


MARKET_TZ = ZoneInfo("America/New_York")
NYSE = mcal.get_calendar("NYSE")


def remove_incomplete_current_day(data):
    """
    Remove today's daily row while the NYSE session is still open.
    After the session closes, today's completed row is retained.
    """
    now_utc = datetime.now(timezone.utc)
    today = now_utc.astimezone(MARKET_TZ).date()

    schedule = NYSE.schedule(
        start_date=today,
        end_date=today
    )

    if schedule.empty:
        return data

    session = schedule.iloc[0]
    market_open = session["market_open"].to_pydatetime()
    market_close = session["market_close"].to_pydatetime()

    market_is_open = market_open <= now_utc < market_close

    if market_is_open:
        dates = pd.DatetimeIndex(data.index).date
        data = data.loc[dates < today]

    return data