"""Live GEX integration tests.

Hit the local Theta Terminal on port 25503 and compute single-session dealer
GEX end-to-end. Skipped when the terminal isn't running — safe for CI.

The liveness probe is intentionally cheap: one stock-EOD call. If that 200s
we assume the terminal is up and exercise the Options endpoints.
"""

from __future__ import annotations

from datetime import date

import httpx
import pytest

pytestmark = pytest.mark.integration


def _theta_is_up(base_url: str = "http://127.0.0.1:25503", timeout_s: float = 2.0) -> bool:
    """Cheap liveness probe — one stock EOD call."""
    try:
        r = httpx.get(
            f"{base_url}/v3/stock/history/eod",
            params={
                "symbol": "SPY",
                "start_date": "20240102",
                "end_date": "20240102",
                "format": "json",
            },
            timeout=timeout_s,
        )
        return r.status_code == 200
    except Exception:
        return False


HAS_THETA = _theta_is_up()


@pytest.mark.skipif(not HAS_THETA, reason="Theta Terminal not running on 127.0.0.1:25503")
def test_theta_stock_eod_live() -> None:
    from optionsr.data.theta import ThetaClient

    with ThetaClient() as client:
        df = client.sanity_stock_eod("SPY", date(2024, 1, 2))
    # Stock EOD returns at least one bar (maybe zero cols if vendor changes format).
    assert len(df) >= 1


@pytest.mark.skipif(not HAS_THETA, reason="Theta Terminal not running on 127.0.0.1:25503")
def test_gex_single_session_live() -> None:
    """End-to-end single-session dealer GEX against the live terminal.

    Uses 2025-04-01 since we know from the sub-spec prototype that SPX had a
    healthy chain and positive total dealer GEX on that date.
    """
    from optionsr.data.theta import ThetaClient
    from optionsr.features.gex import GEXPipelineConfig, compute_session_gex

    with ThetaClient() as client:
        result = compute_session_gex(
            client,
            date(2025, 4, 1),
            GEXPipelineConfig(underlying="SPX"),
        )

    # Sanity bounds — magnitudes, not exact values.
    assert result.spot > 5_000, f"SPX spot looks wrong: {result.spot}"
    assert result.spot < 6_500
    assert result.n_contracts_in_scope > 1_000
    # Dealer convention: call GEX negative, put GEX positive.
    assert result.gex_call < 0
    assert result.gex_put > 0
    # Total GEX is within an order of magnitude of $1T (prototype reported +$1.79T).
    assert abs(result.gex_total) > 1e11
    assert abs(result.gex_total) < 1e14
