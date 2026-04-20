"""US equity market calendar helpers.

Uses `pandas-market-calendars` (`XNYS`) — the canonical source for NYSE sessions
including early closes (day after Thanksgiving, Christmas Eve, etc.). Early
closes are valid sessions: they have a 13:00 ET close and their OHLC bars count.

All timestamps are UTC internally, with tz-aware `pd.Timestamp`. We never carry
naive timestamps; every session has an explicit close time.
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache

import pandas as pd
import pandas_market_calendars as mcal


@lru_cache(maxsize=1)
def nyse_calendar() -> mcal.MarketCalendar:
    """Cached NYSE calendar instance."""
    return mcal.get_calendar("XNYS")


@lru_cache(maxsize=8)
def sessions_between(start: date, end: date) -> pd.DatetimeIndex:
    """Return ordered NYSE trading sessions (dates) in [start, end].

    Returns DatetimeIndex of dates (tz-naive dates, not timestamps), one per
    trading session. Early closes are included. Weekends and holidays excluded.
    """
    schedule = nyse_calendar().schedule(start_date=start, end_date=end)
    return pd.DatetimeIndex(schedule.index.date)


def session_close_utc(session_date: date) -> pd.Timestamp:
    """Return the UTC timestamp of the regular or early close for `session_date`.

    Raises ValueError if `session_date` is not a trading session.
    """
    sched = nyse_calendar().schedule(start_date=session_date, end_date=session_date)
    if sched.empty:
        raise ValueError(f"{session_date} is not an NYSE trading session")
    close_ts = sched["market_close"].iloc[0]
    # pandas-market-calendars returns UTC already, but assert to be safe.
    if close_ts.tzinfo is None:
        close_ts = close_ts.tz_localize("UTC")
    return close_ts.tz_convert("UTC")


def previous_session(session_date: date) -> date:
    """Return the trading session immediately preceding `session_date`.

    Useful for the one-bar-delay lookahead test and for RV windows that need
    the prior close.
    """
    cal = nyse_calendar()
    # Look back up to 10 days to cover long weekends + holidays.
    start = pd.Timestamp(session_date) - pd.Timedelta(days=10)
    sched = cal.schedule(start_date=start.date(), end_date=session_date)
    all_dates = [d.date() if hasattr(d, "date") else d for d in sched.index]
    if not all_dates or all_dates[-1] != session_date:
        raise ValueError(f"{session_date} is not an NYSE trading session")
    if len(all_dates) < 2:
        raise ValueError(f"No prior session in lookback window for {session_date}")
    prev = all_dates[-2]
    assert isinstance(prev, date)
    return prev


def is_trading_session(session_date: date) -> bool:
    """True if `session_date` is an NYSE trading session (including early closes)."""
    sched = nyse_calendar().schedule(start_date=session_date, end_date=session_date)
    return not sched.empty
