"""Unusual Whales API client — Advanced tier.

Scope (v0):
- ``/api/stock/{ticker}/greek-exposure`` — historical daily dealer Greek
  exposure (aggregate, not strike-level). Canonical source per spec §5.3.

Endpoint contract (verified against UW docs 2026-04-19):

- **Path**: ``/api/stock/{ticker}/greek-exposure``
- **Query params**: ``date`` (optional, single date — snapshot), ``timeframe``
  (optional — returns a historical series). We use ``timeframe`` for
  backtests and ``date`` for one-off point queries.
- **Response fields**: ``date``, ``call_gamma``, ``put_gamma``,
  ``call_delta``, ``put_delta``, ``call_charm``, ``put_charm``,
  ``call_vanna``, ``put_vanna``. No single "gex" field — net GEX is
  ``call_gamma + put_gamma`` (dealer convention: calls positive, puts
  negative; UW returns them already signed).

Required headers:
- ``Authorization: Bearer <API_KEY>``
- ``UW-CLIENT-API-ID: 100001`` (UW enforces this; missing → 401/403)
- ``Accept: application/json``

Point-in-time discipline: `/greek-exposure` historical values are reported
per trading day. Per spec §5.3 we treat them as available at that session's
close UTC (no intraday back-dating). This matches how UW itself timestamps
the field.

Env var: the UW API key is read from ``UW_API_KEY`` (matching the user's
UW skill convention), falling back to ``UNUSUAL_WHALES_API_KEY`` for
backwards-compat with the ``.env.example`` shipped earlier.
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


UW_BASE_URL = "https://api.unusualwhales.com"
UW_CLIENT_API_ID = "100001"


@dataclass(frozen=True)
class GexPoint:
    """Daily dealer Greek exposure aggregate for one ticker / one session.

    ``gex`` is the *net* dealer gamma exposure for the session, computed
    as ``call_gamma + put_gamma`` (UW returns both components already
    signed per dealer convention). The individual components are kept on
    the struct so downstream analysis can split calls vs puts.
    """

    session: date
    ticker: str
    gex: float
    call_gamma: float
    put_gamma: float
    call_delta: float
    put_delta: float
    close_ts_utc: pd.Timestamp

    def to_row(self) -> dict[str, Any]:
        return {
            "session": self.session,
            "ticker": self.ticker,
            "gex": self.gex,
            "call_gamma": self.call_gamma,
            "put_gamma": self.put_gamma,
            "call_delta": self.call_delta,
            "put_delta": self.put_delta,
            "available_at": self.close_ts_utc,
        }


class UnusualWhalesError(RuntimeError):
    """Retryable UW API error."""


def _resolve_api_key(explicit: str | None) -> str:
    """Resolve the UW API key.

    Priority:
      1. Explicit argument
      2. Secret ``unusual_whales`` from the configured backend
         (which reads ``UW_API_KEY`` first, then ``UNUSUAL_WHALES_API_KEY``).
    """
    if explicit:
        return explicit
    # get_secret("unusual_whales") maps to UNUSUAL_WHALES_API_KEY; for the
    # UW-skill-native name, try UW_API_KEY via direct secret lookup first.
    import os

    key = os.environ.get("UW_API_KEY")
    if key:
        return key
    return get_secret("unusual_whales")


class UnusualWhalesClient:
    """Thin HTTPX wrapper around Unusual Whales."""

    def __init__(self, api_key: str | None = None, timeout: float = 15.0) -> None:
        self._api_key = _resolve_api_key(api_key)
        self._client = httpx.Client(
            base_url=UW_BASE_URL,
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "UW-CLIENT-API-ID": UW_CLIENT_API_ID,
                "Accept": "application/json",
            },
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> UnusualWhalesClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @retry(
        retry=retry_if_exception_type((httpx.TransportError, UnusualWhalesError)),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        """GET with retry."""
        r = self._client.get(path, params=params or {})
        if r.status_code == 429:
            raise UnusualWhalesError(f"UW rate limit: {r.text}")
        if r.status_code >= 500:
            raise UnusualWhalesError(f"UW {r.status_code}: {r.text}")
        r.raise_for_status()
        return r.json()

    # -------- Public API --------

    def greek_exposure_history(
        self,
        ticker: str,
        timeframe: str = "YEAR",
    ) -> list[dict[str, Any]]:
        """Raw historical Greek-exposure rows for a ticker.

        ``timeframe`` values per UW docs: commonly ``DAY``, ``WEEK``,
        ``MONTH``, ``YEAR``, ``YTD``. The response is a JSON object with
        ``data`` containing a list of daily rows (one per trading session
        in the window).

        For ranges longer than ``YEAR``, call this repeatedly with
        adjusted ``date`` anchors — see ``gex_daily`` for the windowed
        helper used by the feature pipeline.
        """
        raw = self._get(
            f"/api/stock/{ticker}/greek-exposure",
            params={"timeframe": timeframe},
        )
        rows = raw.get("data") if isinstance(raw, dict) else raw
        if not isinstance(rows, list):
            raise UnusualWhalesError(f"Unexpected UW /greek-exposure response shape: {type(rows)}")
        return rows

    def gex_daily(
        self,
        ticker: str,
        start: date,
        end: date,
        timeframe: str = "YEAR",
    ) -> list[GexPoint]:
        """Historical daily dealer GEX for a ticker, filtered to ``[start, end]``.

        UW's ``/greek-exposure`` returns a full timeframe window in one
        call; we fetch once and client-side-filter. For multi-year
        backtests the caller is responsible for chunking (e.g. one call
        per year with ``timeframe="YEAR"``). A future revision of this
        method can auto-chunk if we see UW truncation.
        """
        rows = self.greek_exposure_history(ticker, timeframe=timeframe)
        points: list[GexPoint] = []
        for row in rows:
            session_str = row.get("date")
            if not session_str:
                continue
            session = pd.Timestamp(session_str).date()
            if session < start or session > end:
                continue
            call_gamma = _as_float(row.get("call_gamma"))
            put_gamma = _as_float(row.get("put_gamma"))
            if call_gamma is None or put_gamma is None:
                log.warning(
                    "skipping_incomplete_gex_row",
                    ticker=ticker,
                    session=str(session),
                    keys=list(row.keys()),
                )
                continue
            try:
                close_ts = session_close_utc(session)
            except ValueError:
                # Defensive: UW should never return a non-session date, but
                # if they do (e.g. reporting holiday roll-forward), skip.
                log.warning("skipping_non_session_gex", ticker=ticker, session=str(session))
                continue
            points.append(
                GexPoint(
                    session=session,
                    ticker=ticker,
                    gex=call_gamma + put_gamma,
                    call_gamma=call_gamma,
                    put_gamma=put_gamma,
                    call_delta=_as_float(row.get("call_delta")) or 0.0,
                    put_delta=_as_float(row.get("put_delta")) or 0.0,
                    close_ts_utc=close_ts,
                )
            )
        points.sort(key=lambda p: p.session)
        return points

    def gex_daily_df(
        self,
        ticker: str,
        start: date,
        end: date,
        timeframe: str = "YEAR",
    ) -> pd.DataFrame:
        points = self.gex_daily(ticker, start, end, timeframe=timeframe)
        df = pd.DataFrame(p.to_row() for p in points)
        if df.empty:
            return df
        df = df.set_index("session").sort_index()
        df.index = pd.DatetimeIndex(df.index, name="session")
        return df


def _as_float(value: Any) -> float | None:
    """Coerce a UW numeric field (sometimes returned as string) to float.

    UW occasionally returns high-precision Greek values as strings to avoid
    JSON float-precision loss. Treat None / empty / non-numeric as None.
    """
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
