"""Live API integration tests.

These hit real Polygon and Unusual Whales endpoints. They're skipped
automatically when the corresponding API keys are absent, so local
``pytest`` runs and CI (without secrets) skip them; local dev with a
populated ``.env`` runs them. They cost a small number of API calls per
run — keep count low.

Run locally:
    set -a; source .env; set +a; uv run pytest tests/integration -v

These tests pin the *shape* of live responses, not specific values. A
regression here means the vendor changed their schema.
"""

from __future__ import annotations

import os
from datetime import date, timedelta

import pytest

pytestmark = pytest.mark.integration

HAS_POLYGON = bool(os.environ.get("POLYGON_API_KEY"))
HAS_UW = bool(os.environ.get("UW_API_KEY") or os.environ.get("UNUSUAL_WHALES_API_KEY"))


@pytest.mark.skipif(not HAS_POLYGON, reason="POLYGON_API_KEY not set")
def test_polygon_daily_spy_roundtrip() -> None:
    """Polygon returns SPY daily bars with the expected schema."""
    from optionsr.data.polygon import PolygonClient

    end = date.today() - timedelta(days=5)  # avoid today's partial data
    start = end - timedelta(days=14)
    with PolygonClient() as c:
        df = c.aggregates_daily_df("SPY", start=start, end=end)

    assert not df.empty, "Polygon returned no bars for a recent 2-week window"
    # Schema pins.
    for col in ("symbol", "open", "high", "low", "close", "volume", "available_at"):
        assert col in df.columns, f"missing column {col}"
    # available_at is session-close UTC. Regular close = 21:00 UTC in
    # EST, 20:00 UTC in EDT (US DST). Early close = 18:00 UTC (EST) /
    # 17:00 UTC (EDT).
    hours = set(df["available_at"].dt.hour.unique().tolist())
    allowed = {17, 18, 20, 21}
    assert hours.issubset(allowed), (
        f"unexpected available_at hours: {hours} (expected subset of {allowed})"
    )


@pytest.mark.skipif(not HAS_UW, reason="UW_API_KEY not set")
def test_uw_greek_exposure_history_shape() -> None:
    """UW /greek-exposure returns ~250 rows with the documented fields."""
    from optionsr.data.unusual_whales import UnusualWhalesClient

    with UnusualWhalesClient() as c:
        rows = c.greek_exposure_history("SPY")

    assert len(rows) > 100, f"expected ~250 trailing trading days, got {len(rows)}"
    required = {
        "date",
        "call_gamma",
        "put_gamma",
        "call_delta",
        "put_delta",
        "call_charm",
        "put_charm",
        "call_vanna",
        "put_vanna",
    }
    first = rows[0]
    missing = required - set(first.keys())
    assert not missing, f"UW schema drift: missing fields {missing} in {first.keys()}"


@pytest.mark.skipif(not HAS_UW, reason="UW_API_KEY not set")
def test_uw_gex_daily_df_recent_window() -> None:
    """gex_daily_df returns a non-empty frame for a recent 2-week window."""
    from optionsr.data.unusual_whales import UnusualWhalesClient

    end = date.today() - timedelta(days=3)
    start = end - timedelta(days=14)
    with UnusualWhalesClient() as c:
        df = c.gex_daily_df("SPY", start=start, end=end)

    assert not df.empty, "UW returned no GEX rows for a recent 2-week window"
    for col in ("gex", "call_gamma", "put_gamma", "available_at"):
        assert col in df.columns, f"missing column {col}"
    # Net GEX should equal call_gamma + put_gamma (float tolerance).
    diff = (df["gex"] - (df["call_gamma"] + df["put_gamma"])).abs()
    assert (diff < 1e-6).all(), "gex != call_gamma + put_gamma (summation bug)"
