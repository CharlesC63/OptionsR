"""Tuple-axes features — volatility regime signals for the HMM (§5.3).

The HMM state tuple has three orthogonal axes:
    (directional_momentum, volatility_regime, term_structure)

This module builds the **volatility_regime** and **term_structure** axes on
Polygon equity-tier data. We do NOT have access to Polygon's Indices tier on
the current plan, so we cannot query `I:VIX`, `I:VIX9D`, or `I:VVIX` directly.
We use ETF proxies that trade as equities and are on our tier.

**Proxy mapping — v0.5** (documented caveat: to be replaced with true indices
when Polygon Indices tier is procured or when we add an alternate provider):

    spec feature         |  proxy ticker        |  first-bar date
    ---------------------|----------------------|------------------
    VIX level            |  VIXY   (ProShares)  |  2011-01-04
    VIX term structure   |  VIXY / VIXM ratio   |  VIXM: 2011-01-04
    VVIX (vol of vol)    |  (deferred)          |  no public ETF proxy
    realized vol 20d     |  SPY close-to-close  |  computed in-house
    realized vol 9d      |  SPY close-to-close  |  stand-in for VIX9D

**Ticker history note:** VIXM (ProShares VIX Mid-Term Futures ETF) is used
rather than the older iPath VXZ ETN because VXZ matured on 2019-01-30 and
has a ~3-month data gap in Polygon's history before its replacement was
issued under a different symbol. VIXM is continuous from 2011 to present.

**Split-adjustment note:** VIXY has six reverse splits since 2013 (cumulative
≈ 6400:1 factor); VIXM has one. Polygon's default ``adjusted=true`` returns
prices normalised to the current share-count for each series independently,
which makes the VIXY/VIXM ratio meaningless across split boundaries.
We fetch **un-adjusted** prices for the level-based ``vix_term_ratio`` (so
the ratio equals what a trader actually saw on screen), and **adjusted**
prices for the log-return series (so returns are continuous through splits).

**Why not true indices:**
  - `I:VIX` → HTTP 403 NOT_AUTHORIZED on our Polygon Stocks tier
  - VIX futures (`VX`, `VXF5`, etc.) → 200 but empty result set; require
    Polygon Futures tier

**Caveats to document downstream:**
  - VIXY is futures-based. Contango/roll-yield means VIXY trends down vs.
    VIX cash over time. Use the *log-return* or *percentile rank* of VIXY,
    not the raw level, when comparing regimes across years.
  - Term-structure proxy (VIXY / VXZ) is directionally correct but scaled
    differently from the official VIX3M / VIX ratio.
  - No VVIX proxy — the vol-of-vol feature is left as NaN in v0.5. The HMM
    sprint will need to either use Polygon Indices tier or drop VVIX.

**Availability discipline** (identical to §5.4 baseline):
  - Every feature is computed from data available at or before the session
    close. No lookahead.
  - Returned frame has a `session` DatetimeIndex (tz-naive, date-only) and an
    `available_at` UTC column equal to the session close.
  - NaN during warmup periods is intentional; the HMM sprint filters those
    rows before fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from optionsr.data.polygon import PolygonClient
from optionsr.features.indicators import realized_vol, rolling_percentile, rolling_tercile
from optionsr.utils.calendar import sessions_between
from optionsr.utils.logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class TupleAxesSpec:
    """What tuple-axes features to build.

    Defaults chosen to match §5.3's intended signals on our current data tier.
    """

    start: date
    end: date
    # Proxy tickers — equity tier only.
    vix_proxy_ticker: str = "VIXY"
    vix_mid_ticker: str = "VIXM"  # mid-term futures ETF (VXZ has 2019 gap)
    spy_ticker: str = "SPY"
    # Realized vol windows (trading days).
    rv_short_period: int = 9  # stand-in for VIX9D
    rv_long_period: int = 20  # annualized 20d realized vol
    # §5.1 regime tuple inputs: 252-session rolling rank of VIX proxy and
    # tercile of 10d change in RV_20d.
    vix_pctile_window: int = 252
    rv_trajectory_lookback: int = 10  # days between RV_20d samples
    rv_trajectory_tercile_window: int = 252
    # Warmup for percentile ranks and log-return lookbacks. 400 calendar
    # days ≈ 275 trading days — enough buffer for a 252-session window.
    lookback_days: int = 600  # calendar days of buffer before `start`


class TupleAxesPipeline:
    """Builds the HMM tuple-axes feature frame.

    Outputs (all session-indexed, all point-in-time):
      - vix_proxy_close         : VIXY close (raw level, biased by roll yield)
      - vix_proxy_log_return    : log(VIXY_t / VIXY_{t-1})
      - vix_term_ratio          : VIXY / VXZ  (proxy for VIX / VIX3M slope)
      - vix_term_slope_log      : log(VIXY / VXZ) = log(VIXY) - log(VXZ)
      - spy_rv_9d               : annualized realized vol, 9-day window
      - spy_rv_20d              : annualized realized vol, 20-day window
      - hv_iv_premium_proxy     : (VIXY / 100) - spy_rv_20d
                                  (positive → market IV rich; negative → HV rich)
      - vix_proxy_pctile_252    : 252-session trailing percentile of VIXY close
                                  (§5.1 `vix_pctile_252` with VIXY proxy)
      - rv_trajectory_10d       : spy_rv_20d_T - spy_rv_20d_{T-10}
      - rv_trajectory_10d_tercile : tercile {0,1,2} of `rv_trajectory_10d`
                                    over trailing 252 sessions
      - available_at            : UTC timestamp of session close

    The frame is NOT trimmed to `[start, end]` here — the parent `FeaturePipeline`
    does the trim after merging with the baseline frame.
    """

    def __init__(
        self,
        polygon: PolygonClient | None = None,
        spec: TupleAxesSpec | None = None,
    ) -> None:
        self._polygon_external = polygon is not None
        self._polygon = polygon or PolygonClient()
        self.spec = spec or TupleAxesSpec(start=date(2014, 1, 1), end=date(2024, 12, 31))

    def close(self) -> None:
        if not self._polygon_external:
            self._polygon.close()

    def __enter__(self) -> TupleAxesPipeline:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _fetch_close(self, ticker: str, *, adjusted: bool = True) -> pd.DataFrame:
        fetch_start = (
            pd.Timestamp(self.spec.start) - pd.Timedelta(days=self.spec.lookback_days)
        ).date()
        log.info(
            "fetching_tuple_axes_ticker",
            ticker=ticker,
            fetch_start=str(fetch_start),
            end=str(self.spec.end),
            adjusted=adjusted,
        )
        df = self._polygon.aggregates_daily_df(
            ticker, start=fetch_start, end=self.spec.end, adjusted=adjusted
        )
        if df.empty:
            raise RuntimeError(
                f"No data returned for tuple-axes ticker {ticker} ({fetch_start}..{self.spec.end})"
            )
        return df

    def build(self) -> pd.DataFrame:
        """Build the tuple-axes feature frame over the requested window."""
        # Un-adjusted prices for the level/ratio (see module docstring).
        vixy_raw_df = self._fetch_close(self.spec.vix_proxy_ticker, adjusted=False)
        vxm_raw_df = self._fetch_close(self.spec.vix_mid_ticker, adjusted=False)
        # Adjusted prices for the log-return series (continuous through splits).
        vixy_adj_df = self._fetch_close(self.spec.vix_proxy_ticker, adjusted=True)
        spy_df = self._fetch_close(self.spec.spy_ticker, adjusted=True)

        vixy_raw_close = vixy_raw_df["close"]
        vxm_raw_close = vxm_raw_df["close"]
        vixy_adj_close = vixy_adj_df["close"]
        spy_close = spy_df["close"]

        # Align on SPY's index — SPY is the authoritative NYSE session calendar
        # for our purposes. Other tickers join via left-merge; any missing
        # dates surface as NaN and the caller decides how to handle them.
        out = pd.DataFrame(index=spy_df.index)
        out["vix_proxy_close"] = vixy_raw_close  # on-screen level for diagnostics
        out["vix_proxy_log_return"] = np.log(vixy_adj_close / vixy_adj_close.shift(1))

        # Term-structure slope: VIXY (short-term) / VIXM (mid-term) on
        # un-adjusted prices. Below 1.0 typically means contango (normal);
        # above 1.0 backwardation (stress).
        out["vix_term_ratio"] = vixy_raw_close / vxm_raw_close
        out["vix_term_slope_log"] = np.log(vixy_raw_close) - np.log(vxm_raw_close)

        # Realized vol on SPY.
        out["spy_rv_9d"] = realized_vol(spy_close, self.spec.rv_short_period)
        out["spy_rv_20d"] = realized_vol(spy_close, self.spec.rv_long_period)

        # HV/IV premium proxy. VIXY is a futures ETF, so this is rough — it
        # scales VIXY price to a decimal-fraction vol so it's subtractable from
        # spy_rv_20d. We expect this to be biased positive but directionally
        # informative around regime transitions.
        out["hv_iv_premium_proxy"] = (vixy_raw_close / 100.0) - out["spy_rv_20d"]

        # §5.1 regime-tuple inputs — derived from the series already built.
        # Use un-adjusted VIXY close for the percentile rank so on-screen
        # levels match backtests (splits would re-scale the rank denominator
        # and break comparability across backtest years).
        out["vix_proxy_pctile_252"] = rolling_percentile(
            vixy_raw_close, window=self.spec.vix_pctile_window
        )
        # Trajectory: 10-session change in 20-day realized vol — positive
        # = expanding vol, negative = compressing — then bin into trailing
        # 252-day terciles.
        rv_traj = out["spy_rv_20d"] - out["spy_rv_20d"].shift(self.spec.rv_trajectory_lookback)
        out["rv_trajectory_10d"] = rv_traj
        out["rv_trajectory_10d_tercile"] = rolling_tercile(
            rv_traj, window=self.spec.rv_trajectory_tercile_window
        )

        # available_at is inherited from SPY's bar close (same calendar as
        # baseline features, so PIT assertion passes by construction).
        out["available_at"] = spy_df["available_at"]

        # Restrict to sessions within our trading calendar.
        calendar_sessions = sessions_between(self.spec.start, self.spec.end)
        out = out.loc[out.index.isin(calendar_sessions)].copy()

        log.info(
            "tuple_axes_frame_built",
            rows=len(out),
            start=str(out.index.min().date()) if len(out) else None,
            end=str(out.index.max().date()) if len(out) else None,
            nan_summary={c: int(out[c].isna().sum()) for c in out.columns if c != "available_at"},
        )
        return out
