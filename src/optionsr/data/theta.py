"""Theta Data client — local v3 Terminal.

Scope (GEX sprint):
- EOD open interest per option contract for one session and one underlying.
- EOD Greeks + IV + underlying close per option contract for one session.
- Stock EOD sanity probe.
- Option expirations listing.

Point-in-time discipline: every row returned from `fetch_daily_*` is stamped
with `session_date` (the requested trade date) and is meaningful only at that
session's close. The caller is responsible for enforcing close-availability
downstream.

Runtime assumption: Theta Terminal v3 is already running locally on port 25503.
Boot instructions live in `docs/GEX_SubSpec_v0.5.md` §6.

The client does NOT manage terminal lifecycle. If the terminal is down, every
call raises `ThetaConnectionError` and the caller should surface that to the
operator rather than silently falling back.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

import httpx
import pandas as pd
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from optionsr.utils.logging import get_logger

log = get_logger(__name__)


# Default v3 Terminal listening port (per docs/GEX_SubSpec_v0.5.md §6).
THETA_BASE_URL = "http://127.0.0.1:25503"


Right = Literal["CALL", "PUT"]


class ThetaConnectionError(RuntimeError):
    """Raised when the Theta Terminal is unreachable or returned a protocol error.

    Retryable by the caller. Distinct from :class:`ThetaTierError` (which is
    not retryable because the account does not cover the requested call).
    """


class ThetaTierError(RuntimeError):
    """Raised when the Theta endpoint exists but the account tier blocks it.

    Example: hitting `/v3/option/history/greeks/all` on Standard returns
    a tier-denied response. We never retry these.
    """


@dataclass(frozen=True)
class ThetaClientSpec:
    """Configuration for :class:`ThetaClient`.

    Keeping this as a frozen dataclass mirrors the pattern used in
    `optionsr.data.polygon.PolygonClient`'s construction.
    """

    base_url: str = THETA_BASE_URL
    timeout_seconds: float = 60.0
    max_retries: int = 3


class ThetaClient:
    """Thin HTTPX wrapper around the Theta Terminal v3 REST API.

    One client per process. Not thread-safe.
    """

    def __init__(self, spec: ThetaClientSpec | None = None) -> None:
        self._spec = spec or ThetaClientSpec()
        self._client = httpx.Client(
            base_url=self._spec.base_url,
            timeout=self._spec.timeout_seconds,
        )

    # -------- context manager -------------------------------------------------

    def __enter__(self) -> ThetaClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    # -------- request plumbing ------------------------------------------------

    @retry(
        retry=retry_if_exception_type(ThetaConnectionError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
        reraise=True,
    )
    def _get_json(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        """GET a v3 JSON endpoint with retries on transient connection errors."""
        try:
            resp = self._client.get(path, params=params)
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError) as exc:
            raise ThetaConnectionError(f"Theta Terminal unreachable: {exc}") from exc

        if resp.status_code == 410:
            raise ThetaTierError(
                f"HTTP 410 on {path} — v2 path or deprecated endpoint. "
                "See docs/GEX_SubSpec_v0.5.md §6 for v3 equivalents."
            )
        if resp.status_code == 403 or resp.status_code == 451:
            raise ThetaTierError(
                f"HTTP {resp.status_code} on {path} — account tier does not cover this endpoint."
            )
        if resp.status_code >= 500:
            # 5xx is retryable at the connection layer.
            raise ThetaConnectionError(f"HTTP {resp.status_code} on {path}: {resp.text[:200]}")
        if resp.status_code >= 400:
            # 4xx other than above: treat as terminal (bad request).
            raise RuntimeError(f"HTTP {resp.status_code} on {path}: {resp.text[:200]}")

        try:
            return resp.json()  # type: ignore[no-any-return]
        except ValueError as exc:
            raise ThetaConnectionError(f"Malformed JSON from {path}: {exc}") from exc

    # -------- public API ------------------------------------------------------

    def sanity_stock_eod(self, symbol: str, session: date) -> pd.DataFrame:
        """Single-session stock EOD — used as a liveness probe.

        Returns a one-row DataFrame. Raises ThetaConnectionError if the terminal
        is down.
        """
        day = session.strftime("%Y%m%d")
        payload = self._get_json(
            "/v3/stock/history/eod",
            params={
                "symbol": symbol,
                "start_date": day,
                "end_date": day,
                "format": "json",
            },
        )
        rows = _flatten_response(payload)
        return pd.DataFrame(rows)

    def fetch_expirations(self, symbol: str) -> list[date]:
        """List all available option expirations for a symbol."""
        payload = self._get_json(
            "/v3/option/list/expirations",
            params={"symbol": symbol},
        )
        raw = payload.get("response") or payload.get("expirations") or []
        out: list[date] = []
        for item in raw:
            val = (item.get("expiration") or item.get("date")) if isinstance(item, dict) else item
            if val is None:
                continue
            out.append(_parse_date(str(val)))
        return sorted(set(out))

    def fetch_daily_oi(self, symbol: str, session: date) -> pd.DataFrame:
        """Bulk OI snapshot for one trade date across all expirations.

        Columns: symbol, expiration, strike, right, open_interest, session_date.
        """
        day = session.strftime("%Y%m%d")
        payload = self._get_json(
            "/v3/option/history/open_interest",
            params={
                "symbol": symbol,
                "expiration": "*",
                "date": day,
                "format": "json",
            },
        )
        df = _normalise_option_payload(payload, session)
        required = {"open_interest"}
        missing = required - set(df.columns)
        if missing:
            raise ThetaConnectionError(
                f"Theta OI payload missing expected columns {missing}; got {sorted(df.columns)}"
            )
        return df

    def fetch_daily_greeks_eod(self, symbol: str, session: date) -> pd.DataFrame:
        """Bulk EOD Greeks + IV + underlying close for one trade date.

        Columns: symbol, expiration, strike, right, delta, gamma, theta, vega,
        rho, implied_vol, underlying_price, session_date.
        """
        day = session.strftime("%Y%m%d")
        payload = self._get_json(
            "/v3/option/history/greeks/eod",
            params={
                "symbol": symbol,
                "expiration": "*",
                "start_date": day,
                "end_date": day,
                "format": "json",
            },
        )
        df = _normalise_option_payload(payload, session)
        for col in ("gamma", "delta", "implied_vol", "underlying_price"):
            if col not in df.columns:
                raise ThetaConnectionError(
                    f"Theta Greeks payload missing {col}; got {sorted(df.columns)}"
                )
        return df


# ---------------------------------------------------------------------------
# payload parsing helpers (exposed for tests)
# ---------------------------------------------------------------------------


def _flatten_response(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten a Theta v3 ``{response: [{contract, data:[...]}]}`` payload.

    Returns a list of dicts where each dict is a merge of the contract fields
    with one data-row fields. Empty `data` arrays are skipped.
    """
    rows: list[dict[str, Any]] = []
    for entry in payload.get("response", []):
        if isinstance(entry, dict):
            contract = entry.get("contract", {}) or {}
            for datum in entry.get("data", []) or []:
                rows.append({**contract, **datum})
        # Theta sometimes uses a flatter shape on stock EOD; handle defensively.
        else:
            continue
    # Stock EOD shape: list of plain dicts under `response`.
    if not rows and isinstance(payload.get("response"), list):
        maybe_flat = [x for x in payload["response"] if isinstance(x, dict) and "contract" not in x]
        rows.extend(maybe_flat)
    return rows


def _normalise_option_payload(payload: dict[str, Any], session: date) -> pd.DataFrame:
    """Flatten an option payload into a tidy DataFrame.

    Stamps every row with ``session_date`` and coerces ``expiration`` to a
    ``date``. Right is upper-cased (CALL/PUT). Strike is float.
    """
    rows = _flatten_response(payload)
    if not rows:
        return pd.DataFrame(
            columns=[
                "symbol",
                "expiration",
                "strike",
                "right",
                "session_date",
            ]
        )
    df = pd.DataFrame(rows)
    if "expiration" in df.columns:
        df["expiration"] = df["expiration"].apply(lambda v: _parse_date(str(v)))
    if "right" in df.columns:
        df["right"] = df["right"].astype(str).str.upper()
    if "strike" in df.columns:
        df["strike"] = df["strike"].astype(float)
    df["session_date"] = session
    return df


def _parse_date(value: str) -> date:
    """Parse a Theta date string (YYYY-MM-DD or YYYYMMDD)."""
    s = value.strip()
    if "-" in s:
        return date.fromisoformat(s[:10])
    if len(s) == 8 and s.isdigit():
        return date(int(s[:4]), int(s[4:6]), int(s[6:8]))
    # Theta EOD Greeks timestamps can look like '2025-04-01 16:00:00'.
    return date.fromisoformat(s[:10])
