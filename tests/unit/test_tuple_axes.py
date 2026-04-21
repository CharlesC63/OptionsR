"""Unit tests for the TupleAxesPipeline.

Every test uses a FakePolygonClient so we can pin exact pipeline behaviour
without hitting the live API. We verify:

1. Schema — all expected columns present, correct dtypes.
2. Point-in-time: the Gate 2 one-bar delay test for the merged frame.
3. NaN handling: realized-vol warmup NaNs surface (not silently zeroed).
4. Term-structure math: VIXY / VXZ ratio agrees with manual computation.
5. Calendar filter: only NYSE sessions land in the frame.
6. Integration with FeaturePipeline: include_tuple_axes=True merges cleanly.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from optionsr.features.pipeline import FeatureFrameSpec, FeaturePipeline
from optionsr.features.tuple_axes import TupleAxesPipeline, TupleAxesSpec
from optionsr.utils.calendar import session_close_utc, sessions_between


class FakePolygonClient:
    """Minimal stub mimicking PolygonClient.aggregates_daily_df for tests."""

    def __init__(self, series_by_ticker: dict[str, pd.Series]) -> None:
        # `series_by_ticker` maps ticker -> close Series indexed by session.
        self._series = series_by_ticker
        self.calls: list[tuple[str, date, date]] = []

    def aggregates_daily_df(
        self,
        ticker: str,
        start: date,
        end: date,
        *,
        adjusted: bool = True,
    ) -> pd.DataFrame:
        # `adjusted` accepted but ignored: the fake client has no splits to
        # model. The pipeline passes it distinctly for raw vs adjusted paths.
        del adjusted
        self.calls.append((ticker, start, end))
        if ticker not in self._series:
            return pd.DataFrame()
        series = self._series[ticker]
        df = pd.DataFrame({"close": series})
        df["open"] = series
        df["high"] = series * 1.005
        df["low"] = series * 0.995
        # Stub available_at to session-close UTC — matches PolygonClient behavior.
        df["available_at"] = [session_close_utc(ts.date()) for ts in df.index]
        # Trim to requested window like the real client would.
        mask = (df.index.date >= start) & (df.index.date <= end)
        return df.loc[mask].copy()

    def close(self) -> None:  # pragma: no cover - interface parity only
        pass


def _build_synthetic_series(
    start: date = date(2013, 6, 1),
    end: date = date(2014, 6, 1),
    base: float = 100.0,
    noise_std: float = 1.0,
    seed: int = 0,
) -> pd.Series:
    """Generate a synthetic close series on NYSE sessions with reproducible noise."""
    sessions = sessions_between(start, end)
    rng = np.random.default_rng(seed)
    log_returns = rng.normal(0.0, noise_std * 0.01, size=len(sessions))
    prices = base * np.exp(np.cumsum(log_returns))
    idx = pd.DatetimeIndex([pd.Timestamp(s) for s in sessions])
    return pd.Series(prices, index=idx)


@pytest.fixture
def fake_polygon() -> FakePolygonClient:
    spy = _build_synthetic_series(seed=1, base=400.0)
    vixy = _build_synthetic_series(seed=2, base=20.0, noise_std=3.0)
    vxm = _build_synthetic_series(seed=3, base=30.0, noise_std=2.0)
    return FakePolygonClient({"SPY": spy, "VIXY": vixy, "VIXM": vxm})


def test_tuple_axes_schema(fake_polygon: FakePolygonClient) -> None:
    """All expected columns present, session-indexed, available_at UTC."""
    spec = TupleAxesSpec(start=date(2014, 1, 2), end=date(2014, 5, 30))
    ta = TupleAxesPipeline(polygon=fake_polygon, spec=spec)  # type: ignore[arg-type]
    frame = ta.build()

    expected = {
        "vix_proxy_close",
        "vix_proxy_log_return",
        "vix_term_ratio",
        "vix_term_slope_log",
        "spy_rv_9d",
        "spy_rv_20d",
        "hv_iv_premium_proxy",
        "available_at",
    }
    assert expected.issubset(frame.columns)
    assert isinstance(frame.index, pd.DatetimeIndex)
    assert len(frame) > 0
    # available_at must be UTC tz-aware.
    assert pd.to_datetime(frame["available_at"], utc=True).dt.tz is not None


def test_tuple_axes_term_ratio_math(fake_polygon: FakePolygonClient) -> None:
    """vix_term_ratio == VIXY / VXZ on each row where both are present."""
    spec = TupleAxesSpec(start=date(2014, 1, 2), end=date(2014, 5, 30))
    frame = TupleAxesPipeline(polygon=fake_polygon, spec=spec).build()  # type: ignore[arg-type]

    vixy_series = fake_polygon._series["VIXY"]
    vxm_series = fake_polygon._series["VIXM"]
    for ts in frame.index[:10]:
        expected = vixy_series.loc[ts] / vxm_series.loc[ts]
        assert frame.loc[ts, "vix_term_ratio"] == pytest.approx(expected, rel=1e-12)


def test_tuple_axes_rv_warmup_nan(fake_polygon: FakePolygonClient) -> None:
    """First ~20 sessions of spy_rv_20d must be NaN — no silent forward-fill."""
    # Shrink lookback so buffer is small enough to exercise the warmup edge.
    spec = TupleAxesSpec(
        start=date(2014, 1, 2),
        end=date(2014, 5, 30),
        lookback_days=15,  # less than 20 calendar days of buffer
    )
    frame = TupleAxesPipeline(polygon=fake_polygon, spec=spec).build()  # type: ignore[arg-type]
    # With ~10 trading days of buffer (≈15 calendar days), spy_rv_20d needs
    # 20 returns → first rows of in-window frame should be NaN.
    # We only assert that at least some NaN appears at the start.
    first_rv = frame["spy_rv_20d"].iloc[:5]
    assert first_rv.isna().any(), f"expected warmup NaN, got {first_rv.tolist()}"


def test_tuple_axes_no_lookahead(fake_polygon: FakePolygonClient) -> None:
    """Truncating end date must not change earlier feature values.

    This is the tuple-axes analogue of Gate 2 (§5.5 of the spec).
    """
    full_spec = TupleAxesSpec(start=date(2014, 1, 2), end=date(2014, 5, 30))
    full_frame = TupleAxesPipeline(polygon=fake_polygon, spec=full_spec).build()  # type: ignore[arg-type]

    # Truncate data at an earlier end date. Re-fetching with the fake
    # client restricts the returned window accordingly.
    trunc_end = date(2014, 4, 1)
    trunc_spec = TupleAxesSpec(start=date(2014, 1, 2), end=trunc_end)
    trunc_frame = TupleAxesPipeline(polygon=fake_polygon, spec=trunc_spec).build()  # type: ignore[arg-type]

    # Every date that appears in both frames must have identical values for
    # features computed from t-only data (log return, ratio, slope, rv).
    common = full_frame.index.intersection(trunc_frame.index)
    assert len(common) > 0
    cols = [
        "vix_proxy_close",
        "vix_proxy_log_return",
        "vix_term_ratio",
        "vix_term_slope_log",
        "spy_rv_9d",
        "spy_rv_20d",
        "hv_iv_premium_proxy",
    ]
    pd.testing.assert_frame_equal(
        full_frame.loc[common, cols],
        trunc_frame.loc[common, cols],
        check_names=False,
    )


def test_tuple_axes_calendar_filter(fake_polygon: FakePolygonClient) -> None:
    """Output index must be a subset of NYSE sessions in [start, end]."""
    spec = TupleAxesSpec(start=date(2014, 1, 2), end=date(2014, 5, 30))
    frame = TupleAxesPipeline(polygon=fake_polygon, spec=spec).build()  # type: ignore[arg-type]
    valid_sessions = {pd.Timestamp(s) for s in sessions_between(spec.start, spec.end)}
    for ts in frame.index:
        assert pd.Timestamp(ts) in valid_sessions, f"{ts} is not a valid NYSE session"


def test_feature_pipeline_integration_with_tuple_axes(
    fake_polygon: FakePolygonClient,
) -> None:
    """FeaturePipeline with include_tuple_axes=True must merge cleanly.

    Baseline and tuple-axes share SPY's session index, so the merge is
    loss-less on available_at and produces no duplicate rows.
    """
    # Ensure SPY series has sufficient history for SMA(200).
    long_spy = _build_synthetic_series(
        start=date(2012, 1, 1), end=date(2014, 6, 1), seed=1, base=400.0
    )
    long_vixy = _build_synthetic_series(
        start=date(2012, 1, 1), end=date(2014, 6, 1), seed=2, base=20.0
    )
    long_vxm = _build_synthetic_series(
        start=date(2012, 1, 1), end=date(2014, 6, 1), seed=3, base=30.0
    )
    fake = FakePolygonClient({"SPY": long_spy, "VIXY": long_vixy, "VIXM": long_vxm})

    spec = FeatureFrameSpec(
        start=date(2014, 1, 2),
        end=date(2014, 5, 30),
        include_tuple_axes=True,
    )
    pipe = FeaturePipeline(polygon=fake, spec=spec)  # type: ignore[arg-type]
    frame = pipe.build()

    # Baseline cols still present.
    for col in ("spy_close", "spy_sma_200", "adx_14", "rsi_2"):
        assert col in frame.columns
    # Tuple-axes cols merged in.
    for col in (
        "vix_proxy_close",
        "vix_term_ratio",
        "spy_rv_20d",
        "hv_iv_premium_proxy",
    ):
        assert col in frame.columns
    # No duplicate indices from the merge.
    assert frame.index.is_unique
    # available_at still matches session close (PIT invariant holds).
    expected_close = pd.Series(
        [session_close_utc(s.date()) for s in frame.index],
        index=frame.index,
    )
    diff = (pd.to_datetime(frame["available_at"], utc=True) - expected_close).dt.total_seconds()
    assert (diff.abs() <= 60).all()


def test_feature_pipeline_without_tuple_axes_has_only_baseline(
    fake_polygon: FakePolygonClient,
) -> None:
    """include_tuple_axes=False must NOT pull in any tuple-axes columns.

    The baseline frame now also carries §5.1 trend-axis SPY EMAs
    (spy_ema20 / spy_ema50 / spy_ema20_slope). These are SPY-only and do
    not require the tuple-axes pipeline — they belong to baseline.
    """
    long_spy = _build_synthetic_series(
        start=date(2012, 1, 1), end=date(2014, 6, 1), seed=1, base=400.0
    )
    fake = FakePolygonClient({"SPY": long_spy})

    spec = FeatureFrameSpec(
        start=date(2014, 1, 2),
        end=date(2014, 5, 30),
        include_tuple_axes=False,
    )
    frame = FeaturePipeline(polygon=fake, spec=spec).build()  # type: ignore[arg-type]

    baseline_cols = {
        "spy_close",
        "spy_sma_200",
        "adx_14",
        "rsi_2",
        "spy_ema20",
        "spy_ema50",
        "spy_ema20_slope",
        "available_at",
    }
    assert set(frame.columns) == baseline_cols
