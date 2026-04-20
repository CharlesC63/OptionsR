"""Polygon.io client — Options Advanced tier.

Scope (v0):
- Daily OHLC for stocks and indices (SPY, SPX, VIX, VIX9D, VVIX)
- VIX futures settlement prices (for M1/M2 term structure)

Not in v0:
- Options chain (deferred to HMM / signal work)
- Intraday WebSocket (deferred to Execution Context)

Point-in-time discipline: every bar returned has a `close_ts` indicating
when the data became available. For daily bars, that's the session close UTC.
Backfills that pretend data was available earlier than it was are bugs.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import httpx
import pandas as pd
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from optionsr.config.secrets import get_secret
from optionsr.utils.calendar import session_close_utc
from optionsr.utils.logging import get_logger

log = get_logger(__name__)


POLYGON_BASE_URL = "https://api.polygon.io"


@dataclass(frozen=True)
class DailyBar:
    """A single daily OHLC bar, stamped with availability time."""

    symbol: str
    session: date
    open: float
    high: float
    low: float
    close: float
    volume: float | None  # None for indices that don't publish volume
    close_ts_utc: pd.Timestamp  # when this bar became available

    def to_row(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "session": self.session,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "available_at": self.close_ts_utc,
        }


class PolygonError(RuntimeError):
    """Retryable Polygon API error."""


class PolygonClient:
    """Thin HTTPX wrapper around Polygon. One client per process."""

    def __init__(self, api_key: str | None = None, timeout: float = 15.0) -> None:
        self._api_key = api_key or get_secret("polygon")
        self._client = httpx.Client(
            base_url=POLYGON_BASE_URL,
            timeout=timeout,
            params={"apiKey": self._api_key},
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> PolygonClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @retry(
        retry=retry_if_exception_type((httpx.TransportError, PolygonError)),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """GET with retry on transport errors and 5xx."""
        r = self._client.get(path, params=params or {})
        if r.status_code == 429:
            raise PolygonError(f"Polygon rate limit: {r.text}")
        if r.status_code >= 500:
            raise PolygonError(f"Polygon {r.status_code}: {r.text}")
        r.raise_for_status()
        data: dict[str, Any] = r.json()
        status = data.get("status")
        if status not in {"OK", "DELAYED"}:
            raise PolygonError(f"Polygon status={status}: {data.get('error')}")
        return data

    # -------- Public API --------

    def aggregates_daily(
        self,
        ticker: str,
        start: date,
        end: date,
        *,
        adjusted: bool = True,
    ) -> list[DailyBar]:
        """Daily OHLC aggregates for a ticker.

        Ticker conventions:
          - Stocks/ETFs: "SPY", "AAPL"
          - Indices: "I:SPX", "I:VIX", "I:VIX9D", "I:VVIX"

        `adjusted=True` (default) returns split-and-dividend-adjusted prices.
        Set to False when the raw un-adjusted level matters, for example when
        computing cross-ticker ratios (e.g. VIXY / VIXM) where independent
        reverse-splits would distort the relationship if both sides were
        adjusted by their own split factors.
        """
        path = f"/v2/aggs/ticker/{ticker}/range/1/day/{start.isoformat()}/{end.isoformat()}"
        params = {
            "adjusted": "true" if adjusted else "false",
            "sort": "asc",
            "limit": 50000,
        }
        data = self._get(path, params=params)
        results = data.get("results") or []
        bars: list[DailyBar] = []
        for r in results:
            session = (
                pd.Timestamp(r["t"], unit="ms", tz="UTC").tz_convert("America/New_York").date()
            )
            try:
                close_ts = session_close_utc(session)
            except ValueError:
                # Polygon occasionally returns bars on non-session days (e.g. failed
                # settlement days); skip them rather than fabricate an availability
                # timestamp.
                log.warning("skipping_non_session_bar", ticker=ticker, session=session)
                continue
            bars.append(
                DailyBar(
                    symbol=ticker,
                    session=session,
                    open=float(r["o"]),
                    high=float(r["h"]),
                    low=float(r["l"]),
                    close=float(r["c"]),
                    volume=float(r["v"]) if "v" in r and r["v"] is not None else None,
                    close_ts_utc=close_ts,
                )
            )
        return bars

    def aggregates_daily_df(
        self,
        ticker: str,
        start: date,
        end: date,
        *,
        adjusted: bool = True,
    ) -> pd.DataFrame:
        """Same as aggregates_daily but as a DataFrame indexed by session."""
        bars = self.aggregates_daily(ticker, start, end, adjusted=adjusted)
        df = pd.DataFrame(bar.to_row() for bar in bars)
        if df.empty:
            return df
        df = df.set_index("session").sort_index()
        df.index = pd.DatetimeIndex(df.index, name="session")
        return df
