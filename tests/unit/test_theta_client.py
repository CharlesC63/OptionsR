"""Unit tests for :mod:`optionsr.data.theta` — Theta Terminal v3 client.

Uses :mod:`respx` to mock the localhost HTTPX calls, so these tests run
without a live terminal and are safe in CI.

Schema parsing uses the real probe fixtures saved to ``data/theta_probe/``
so the parser is exercised against actual Theta payloads.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
import pytest
import respx

from optionsr.data.theta import (
    ThetaClient,
    ThetaClientSpec,
    ThetaConnectionError,
    ThetaTierError,
    _normalise_option_payload,
    _parse_date,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PROBE_DIR = REPO_ROOT / "data" / "theta_probe"


# ---------------------------------------------------------------------------
# date parsing
# ---------------------------------------------------------------------------


def test_parse_date_hyphenated() -> None:
    assert _parse_date("2025-04-01") == date(2025, 4, 1)


def test_parse_date_compact() -> None:
    assert _parse_date("20250401") == date(2025, 4, 1)


def test_parse_date_with_time_suffix() -> None:
    """Theta EOD Greeks sometimes include a time suffix; we keep just the date."""
    assert _parse_date("2025-04-01 16:00:00") == date(2025, 4, 1)


# ---------------------------------------------------------------------------
# payload normalisation (against real fixtures)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (PROBE_DIR / "spx_greeks_20250401.json").exists(),
    reason="Theta probe fixture not available",
)
def test_normalise_greeks_payload_from_real_fixture() -> None:
    payload = json.loads((PROBE_DIR / "spx_greeks_20250401.json").read_text())
    df = _normalise_option_payload(payload, date(2025, 4, 1))

    assert len(df) > 7_000
    # Required columns present + stamped with session_date.
    for col in ("symbol", "expiration", "strike", "right", "gamma", "delta", "implied_vol"):
        assert col in df.columns, f"missing column {col}"
    assert (df["session_date"] == date(2025, 4, 1)).all()
    assert df["right"].isin({"CALL", "PUT"}).all()
    # Strike is float.
    assert df["strike"].dtype.kind == "f"
    # Expirations parsed to date objects.
    assert isinstance(df["expiration"].iloc[0], date)


@pytest.mark.skipif(
    not (PROBE_DIR / "spx_oi_20250401.json").exists(),
    reason="Theta probe fixture not available",
)
def test_normalise_oi_payload_from_real_fixture() -> None:
    payload = json.loads((PROBE_DIR / "spx_oi_20250401.json").read_text())
    df = _normalise_option_payload(payload, date(2025, 4, 1))
    assert "open_interest" in df.columns
    assert (df["open_interest"] >= 0).all()


def test_normalise_empty_payload() -> None:
    df = _normalise_option_payload({"response": []}, date(2025, 4, 1))
    assert df.empty
    assert "session_date" in df.columns


# ---------------------------------------------------------------------------
# HTTP behaviour (mocked)
# ---------------------------------------------------------------------------


@respx.mock
def test_fetch_daily_greeks_success_from_fixture() -> None:
    """fetch_daily_greeks_eod should return a parsed DataFrame on 200."""
    # Use a tiny synthetic response to keep the test fast.
    mock_payload = {
        "response": [
            {
                "contract": {
                    "symbol": "SPX",
                    "expiration": "2025-05-02",
                    "strike": 5000.0,
                    "right": "CALL",
                },
                "data": [
                    {
                        "delta": 0.5,
                        "gamma": 0.01,
                        "theta": -1.5,
                        "vega": 3.0,
                        "rho": 0.1,
                        "implied_vol": 0.18,
                        "underlying_price": 5633.07,
                    }
                ],
            }
        ]
    }
    respx.get("http://127.0.0.1:25503/v3/option/history/greeks/eod").mock(
        return_value=httpx.Response(200, json=mock_payload)
    )
    with ThetaClient() as client:
        df = client.fetch_daily_greeks_eod("SPX", date(2025, 4, 1))
    assert len(df) == 1
    assert df["gamma"].iloc[0] == 0.01
    assert df["underlying_price"].iloc[0] == 5633.07
    assert df["session_date"].iloc[0] == date(2025, 4, 1)


@respx.mock
def test_fetch_daily_oi_success() -> None:
    mock_payload = {
        "response": [
            {
                "contract": {
                    "symbol": "SPX",
                    "expiration": "2025-05-02",
                    "strike": 5000.0,
                    "right": "PUT",
                },
                "data": [{"open_interest": 1234}],
            }
        ]
    }
    respx.get("http://127.0.0.1:25503/v3/option/history/open_interest").mock(
        return_value=httpx.Response(200, json=mock_payload)
    )
    with ThetaClient() as client:
        df = client.fetch_daily_oi("SPX", date(2025, 4, 1))
    assert df["open_interest"].iloc[0] == 1234


@respx.mock
def test_v2_path_returns_410_raises_tier_error() -> None:
    """Calling a deprecated v2-shaped endpoint raises ThetaTierError (no retry)."""
    respx.get("http://127.0.0.1:25503/v3/option/history/open_interest").mock(
        return_value=httpx.Response(410, text="Deprecated")
    )
    with ThetaClient() as client, pytest.raises(ThetaTierError, match="410"):
        client.fetch_daily_oi("SPX", date(2025, 4, 1))


@respx.mock
def test_403_tier_denied_raises_tier_error() -> None:
    respx.get("http://127.0.0.1:25503/v3/option/history/open_interest").mock(
        return_value=httpx.Response(403, text="Tier not authorised")
    )
    with ThetaClient() as client, pytest.raises(ThetaTierError, match="403"):
        client.fetch_daily_oi("SPX", date(2025, 4, 1))


@respx.mock
def test_connection_error_retries_then_surfaces() -> None:
    """ConnectError is retried (up to 3 attempts) then re-raised."""
    route = respx.get("http://127.0.0.1:25503/v3/option/history/open_interest").mock(
        side_effect=httpx.ConnectError("econnrefused")
    )
    with ThetaClient() as client, pytest.raises(ThetaConnectionError):
        client.fetch_daily_oi("SPX", date(2025, 4, 1))
    # tenacity retries 3x total.
    assert route.call_count == 3


@respx.mock
def test_5xx_retries() -> None:
    """5xx responses surface as ThetaConnectionError and get retried."""
    route = respx.get("http://127.0.0.1:25503/v3/option/history/open_interest").mock(
        return_value=httpx.Response(503, text="try again")
    )
    with ThetaClient() as client, pytest.raises(ThetaConnectionError, match="503"):
        client.fetch_daily_oi("SPX", date(2025, 4, 1))
    assert route.call_count == 3


@respx.mock
def test_missing_expected_column_raises() -> None:
    """If Theta stops returning gamma, fetch_daily_greeks_eod fails loudly."""
    broken_payload = {
        "response": [
            {
                "contract": {
                    "symbol": "SPX",
                    "expiration": "2025-05-02",
                    "strike": 5000.0,
                    "right": "CALL",
                },
                "data": [{"delta": 0.5}],  # missing gamma etc.
            }
        ]
    }
    respx.get("http://127.0.0.1:25503/v3/option/history/greeks/eod").mock(
        return_value=httpx.Response(200, json=broken_payload)
    )
    with ThetaClient() as client, pytest.raises(ThetaConnectionError, match="missing"):
        client.fetch_daily_greeks_eod("SPX", date(2025, 4, 1))


@respx.mock
def test_custom_spec_base_url() -> None:
    """ThetaClientSpec lets callers redirect at a different base_url."""
    spec = ThetaClientSpec(base_url="http://localhost:9999")
    mock_payload = {
        "response": [
            {
                "contract": {
                    "symbol": "SPX",
                    "expiration": "2025-05-02",
                    "strike": 5000.0,
                    "right": "CALL",
                },
                "data": [{"open_interest": 10}],
            }
        ]
    }
    respx.get("http://localhost:9999/v3/option/history/open_interest").mock(
        return_value=httpx.Response(200, json=mock_payload)
    )
    with ThetaClient(spec=spec) as client:
        df = client.fetch_daily_oi("SPX", date(2025, 4, 1))
    assert len(df) == 1
