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


@pytest.mark.skipif(not HAS_POLYGON, reason="POLYGON_API_KEY not set")
def test_polygon_tuple_axes_tickers_live() -> None:
    """All tuple-axes proxy tickers (VIXY, VIXM, SPY) return live data.

    Pins the assumption that our Polygon Stocks tier has access to the three
    equity proxies we use as VIX-level and term-structure stand-ins (ISSUE
    arising from indices tier 403s on I:VIX / I:VIX9D / I:VVIX). Also pins
    the VIXM vs VXZ decision (VXZ has a 3-month gap in Jan-May 2019 due to
    ETN maturity; VIXM is continuous).
    """
    from optionsr.data.polygon import PolygonClient

    end = date.today() - timedelta(days=5)
    start = end - timedelta(days=14)
    with PolygonClient() as c:
        for ticker in ("SPY", "VIXY", "VIXM"):
            df = c.aggregates_daily_df(ticker, start=start, end=end)
            assert not df.empty, (
                f"Polygon returned no {ticker} bars for a recent 2-week window; "
                "tuple-axes pipeline will be broken"
            )
            assert "close" in df.columns
            assert (df["close"] > 0).all()


@pytest.mark.skipif(not HAS_POLYGON, reason="POLYGON_API_KEY not set")
def test_tuple_axes_pipeline_live_smoke() -> None:
    """End-to-end: TupleAxesPipeline builds cleanly for a small recent window."""
    from optionsr.features.tuple_axes import TupleAxesPipeline, TupleAxesSpec

    end = date.today() - timedelta(days=5)
    start = end - timedelta(days=30)
    spec = TupleAxesSpec(start=start, end=end)
    with TupleAxesPipeline(spec=spec) as ta:
        frame = ta.build()

    assert len(frame) > 0, "empty tuple-axes frame on recent window"
    for col in (
        "vix_proxy_close",
        "vix_term_ratio",
        "spy_rv_9d",
        "spy_rv_20d",
        "hv_iv_premium_proxy",
        "available_at",
    ):
        assert col in frame.columns, f"missing tuple-axes column {col}"
    # Realized vol is non-negative wherever non-NaN.
    for col in ("spy_rv_9d", "spy_rv_20d"):
        vals = frame[col].dropna()
        if len(vals):
            assert (vals >= 0).all(), f"{col} has negative values"
    # vix_term_ratio stays positive; tends < 1 in normal contango but can
    # exceed 1 during stress — bound only loosely.
    ratio = frame["vix_term_ratio"].dropna()
    assert (ratio > 0).all()
    assert (ratio < 5).all(), f"implausible term ratio values: {ratio.max()}"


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
