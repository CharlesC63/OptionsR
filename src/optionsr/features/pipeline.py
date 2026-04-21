"""Feature pipeline — session-close feature frames, point-in-time safe.

Contract:
  - Every row represents a single NYSE session.
  - Every column has a definition that uses only data available at or before
    the session close.
  - `available_at` column is the UTC timestamp when that row's features became
    usable for any decision. For session T, this is the regular or early close
    time of session T (~21:00 UTC on regular sessions, ~18:00 UTC on early
    closes).
  - No forward fills. No imputation. Missing data surfaces as NaN and must be
    handled by the caller.

For the baseline ZNTH classifier (§5.4), we need:
  - SPY close
  - SPY SMA(200)
  - ADX(14) on SPY daily
  - RSI(2) on SPY daily

For the regime tuple trend axis (§5.1) we also compute on SPY daily:
  - spy_ema20 — 20-session EMA of close
  - spy_ema50 — 50-session EMA of close
  - spy_ema20_slope — ln(spy_ema20_T / spy_ema20_{T-5})

(Spec §5.1 names these `spx_ema*`; we use SPY throughout because the Polygon
Stocks tier blocks SPX index aggregates. SPY/SPX daily EMA crossings are
identical up to a scalar — the trend axis is sign-only, so the proxy is exact.)

For the HMM and tuple axes (later sprints) we'll extend this frame with
SPX/VIX/VIX9D/VVIX/VIX-futures/GEX features — same contract, same availability
discipline.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from optionsr.data.polygon import PolygonClient
from optionsr.features.gex import GEXPipelineConfig, build_gex_series
from optionsr.features.indicators import adx, ema, rsi, sma
from optionsr.features.tuple_axes import TupleAxesPipeline, TupleAxesSpec
from optionsr.utils.calendar import sessions_between
from optionsr.utils.logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class FeatureFrameSpec:
    """What to build.

    v0 (baseline, §5.4): SPY OHLC + SMA(200) + ADX(14) + RSI(2).
    v0.5 (tuple axes, §5.3 proxy): VIXY / VXZ ratio + realized vol + HV/IV.
    v0.5 (§5.1 trend axis): SPY EMA(20), EMA(50), EMA(20) 5-day log slope.
    """

    start: date
    end: date
    ticker_spy: str = "SPY"  # baseline classifier anchor
    adx_period: int = 14
    rsi_period: int = 2
    sma_period: int = 200
    ema_fast_period: int = 20  # §5.1 `spx_ema20`
    ema_slow_period: int = 50  # §5.1 `spx_ema50`
    ema_slope_lookback: int = 5  # §5.1 `spx_ema20_slope` = ln(ema20_T / ema20_{T-5})
    # Tuple-axes toggle. Off by default so §5.4 baseline-only runs stay cheap.
    include_tuple_axes: bool = False
    # In-house dealer GEX toggle (Theta Terminal required). Off by default —
    # requires the local Theta Terminal to be running, and the validation gate
    # from the sub-spec to have passed. See docs/GEX_SubSpec_v0.5.md.
    include_gex: bool = False
    gex_underlying: str = "SPX"
    # Per-session parquet cache root. Default matches sub-spec layout.
    # Set to None to disable caching (fetches Theta every session).
    gex_cache_dir: Path | None = Path("data/optionsr/gex/daily")


class FeaturePipeline:
    """Builds a session-indexed feature DataFrame for the baseline classifier.

    HMM-specific features (SPX, VIX, VIX9D, VIX futures, VVIX, GEX) will be
    added as additional `_build_*` methods in later sprints, each returning a
    frame with the same `session` index and an `available_at` column. The
    public `build()` left-joins them in a single pass, asserting that every
    feature's `available_at` ≤ the session-close timestamp.
    """

    def __init__(
        self,
        polygon: PolygonClient | None = None,
        spec: FeatureFrameSpec | None = None,
    ) -> None:
        self._polygon_external = polygon is not None
        self._polygon = polygon or PolygonClient()
        self.spec = spec or FeatureFrameSpec(start=date(2014, 1, 1), end=date(2024, 12, 31))
        self._tuple_axes_pipeline: TupleAxesPipeline | None = None

    def close(self) -> None:
        if self._tuple_axes_pipeline is not None:
            # Shares our polygon client, so skip double-close.
            self._tuple_axes_pipeline = None
        if not self._polygon_external:
            self._polygon.close()

    def __enter__(self) -> FeaturePipeline:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -------- Frame builders --------

    def _build_baseline_features(self) -> pd.DataFrame:
        """SPY daily OHLC + SMA(200) + ADX(14) + RSI(2).

        To compute SMA(200) and ADX(14) on date T, we need SPY OHLC from dates
        before T. So we fetch a lookback buffer before `spec.start` and then
        trim the result to the requested window.
        """
        # Wilder indicators need ~2*period to stabilize; SMA(200) needs 200.
        # Pull ~260 trading days (≈1 year) of buffer to be safe.
        buffer_days = 400  # calendar days, generous — extra is cheap
        fetch_start = (pd.Timestamp(self.spec.start) - pd.Timedelta(days=buffer_days)).date()

        log.info(
            "fetching_spy_ohlc",
            ticker=self.spec.ticker_spy,
            fetch_start=str(fetch_start),
            end=str(self.spec.end),
        )
        df = self._polygon.aggregates_daily_df(
            self.spec.ticker_spy,
            start=fetch_start,
            end=self.spec.end,
        )
        if df.empty:
            raise RuntimeError(
                f"No SPY data returned from Polygon for {fetch_start}..{self.spec.end}"
            )

        close = df["close"]
        high = df["high"]
        low = df["low"]

        out = pd.DataFrame(index=df.index)
        out["spy_close"] = close
        out["spy_sma_200"] = sma(close, self.spec.sma_period)
        out["adx_14"] = adx(high, low, close, self.spec.adx_period)
        out["rsi_2"] = rsi(close, self.spec.rsi_period)

        # §5.1 trend-axis inputs — SPY EMA(20), EMA(50), and 5-session log
        # slope of EMA(20). Slope is NaN until the EMA(20) warmup completes
        # AND there are `ema_slope_lookback` prior EMA(20) values.
        ema_fast = ema(close, self.spec.ema_fast_period)
        ema_slow = ema(close, self.spec.ema_slow_period)
        out["spy_ema20"] = ema_fast
        out["spy_ema50"] = ema_slow
        out["spy_ema20_slope"] = np.log(ema_fast / ema_fast.shift(self.spec.ema_slope_lookback))

        out["available_at"] = df["available_at"]

        # Trim to requested window now that indicators are computed.
        # Keep only trading sessions per the NYSE calendar — Polygon
        # occasionally returns non-session bars that we want to drop.
        calendar_sessions = sessions_between(self.spec.start, self.spec.end)
        keep_mask = out.index.isin(calendar_sessions)
        out = out.loc[keep_mask].copy()

        return out

    # -------- Public API --------

    def _build_tuple_axes(self) -> pd.DataFrame:
        """Delegate to TupleAxesPipeline, sharing our Polygon client."""
        ta_spec = TupleAxesSpec(
            start=self.spec.start,
            end=self.spec.end,
            spy_ticker=self.spec.ticker_spy,
        )
        # Share the polygon client to avoid opening a second connection.
        self._tuple_axes_pipeline = TupleAxesPipeline(polygon=self._polygon, spec=ta_spec)
        return self._tuple_axes_pipeline.build()

    def _build_gex(self) -> pd.DataFrame:
        """Fetch session-indexed dealer GEX for [spec.start, spec.end] from Theta.

        Returns a frame indexed by session (pd.DatetimeIndex) with columns
        ``gex_ex_0dte``, ``gex_total``, ``gex_call``, ``gex_put``. Theta
        Standard covers 2018-01-02 onwards, so sessions before that return
        NaN in the joined frame (left-join preserves all baseline rows).
        """
        # Lazy import so unit tests for the baseline pipeline don't need
        # httpx/respx simply to import this module.
        from optionsr.data.theta import ThetaClient  # local import: no cycle

        sessions = sessions_between(self.spec.start, self.spec.end)
        cfg = GEXPipelineConfig(underlying=self.spec.gex_underlying)  # type: ignore[arg-type]
        with ThetaClient() as theta:
            raw = build_gex_series(theta, sessions, cfg, cache_dir=self.spec.gex_cache_dir)
        if raw.empty:
            return pd.DataFrame(columns=["gex_ex_0dte", "gex_total", "gex_call", "gex_put"])
        out = raw.copy()
        out.index = pd.DatetimeIndex(
            [pd.Timestamp(d) for d in out["session_date"]],
            name="session",
        )
        return out[["gex_ex_0dte", "gex_total", "gex_call", "gex_put"]]

    def build(self) -> pd.DataFrame:
        """Build the full feature frame for [spec.start, spec.end]."""
        baseline = self._build_baseline_features()
        frame = baseline

        if self.spec.include_tuple_axes:
            tuple_axes = self._build_tuple_axes()
            # Left-merge on session index. Keep baseline's available_at as
            # the source of truth (tuple-axes uses SPY close too, so they agree
            # by construction — we assert this in tests).
            tuple_cols = [c for c in tuple_axes.columns if c != "available_at"]
            frame = baseline.join(tuple_axes[tuple_cols], how="left")

        if self.spec.include_gex:
            gex_frame = self._build_gex()
            # Left-join on session index; pre-2018 rows get NaN. available_at
            # carries through from baseline — GEX is EOD and identical.
            frame = frame.join(gex_frame, how="left")

        # Point-in-time assertion — the one invariant that gates everything.
        _assert_point_in_time(frame)

        log.info(
            "feature_frame_built",
            rows=len(frame),
            cols=len(frame.columns),
            include_tuple_axes=self.spec.include_tuple_axes,
            include_gex=self.spec.include_gex,
            start=str(frame.index.min().date()) if len(frame) else None,
            end=str(frame.index.max().date()) if len(frame) else None,
        )
        return frame

    def write_parquet(self, frame: pd.DataFrame, out_dir: Path) -> Path:
        """Persist a frame to Parquet at out_dir/features_{start}_{end}.parquet."""
        out_dir.mkdir(parents=True, exist_ok=True)
        start_str = frame.index.min().date().isoformat()
        end_str = frame.index.max().date().isoformat()
        path = out_dir / f"features_{start_str}_{end_str}.parquet"
        frame.to_parquet(path, engine="pyarrow", compression="zstd")
        log.info("wrote_parquet", path=str(path), rows=len(frame))
        return path


def _assert_point_in_time(frame: pd.DataFrame) -> None:
    """Guardrail: `available_at` must not precede the session close it labels.

    For a session S with close time C(S), any row indexed at S must have
    `available_at` ≥ C(S). We tolerate exact equality (session-close features
    become available *at* close).
    """
    if frame.empty:
        return
    if "available_at" not in frame.columns:
        raise AssertionError("feature frame missing 'available_at' column")

    # Compute expected session-close UTC for each row from the index.
    from optionsr.utils.calendar import session_close_utc  # local import: avoid cycle

    expected = pd.Series(
        [session_close_utc(s.date()) for s in frame.index],
        index=frame.index,
        dtype="datetime64[ns, UTC]",
    )

    actual = pd.to_datetime(frame["available_at"], utc=True)
    diff = (actual - expected).dt.total_seconds()
    # Tolerance: ±60s for rounding differences between Polygon's reported bar
    # timestamp and our calendar's close timestamp.
    bad = diff[diff.abs() > 60]
    if not bad.empty:
        raise AssertionError(
            f"point-in-time violation on {len(bad)} rows; examples: {bad.head(3).to_dict()}"
        )
