"""Technical indicators needed for the baseline ZNTH classifier (§5.4).

We implement these ourselves rather than depending on pandas-ta or TA-Lib:
1. pandas-ta is unmaintained; TA-Lib needs a C install.
2. ZNTH Chapter 4 specifies ADX(14) and RSI(2) specifically. We need to know
   exactly what our indicators compute, especially for reproducibility across
   refits and across environments.
3. Baseline is deterministic and load-bearing for Gate 4b. Bugs here would
   invalidate the HMM-vs-baseline comparison.

All functions take a price Series (close) or an OHLC DataFrame and return a
Series aligned to the input index. No forward fills, no lookahead. Warmup
periods return NaN — the feature pipeline filters those out before the
baseline classifier runs.

References:
- Wilder (1978), "New Concepts in Technical Trading Systems" — RSI and ADX.
- Standard RSI uses Wilder's smoothing (EMA with alpha = 1/period).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(close: pd.Series, period: int) -> pd.Series:
    """Simple moving average. NaN until `period` bars are available."""
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    return close.rolling(window=period, min_periods=period).mean()


def ema(close: pd.Series, period: int) -> pd.Series:
    """Exponential moving average with adjust=False (recursive, live-compatible).

    `adjust=False` matches what a streaming computation would produce, which is
    what we'll use in prod. `adjust=True` uses all historical weights and is
    slightly different at the left edge — we avoid it.
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    return close.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI.

    ZNTH uses RSI(2) for short-term mean reversion. Implementation uses Wilder's
    smoothing (alpha = 1/period) to match the canonical TA definition.
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    alpha = 1.0 / period
    avg_gain = gain.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi_val = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss == 0 and avg_gain > 0, RS is infinite → RSI should be 100.
    rsi_val = rsi_val.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)
    # When both are zero (flat), RSI is undefined → 50 by convention.
    rsi_val = rsi_val.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)
    return rsi_val


def realized_vol(
    close: pd.Series,
    period: int,
    trading_days_per_year: int = 252,
) -> pd.Series:
    """Annualized realized volatility from close-to-close log returns.

    rv_t = sqrt( var(log(close_t / close_{t-1}), over last `period` bars) * 252 )

    - Uses log returns, sample variance (ddof=1).
    - Returned in volatility units (e.g. 0.15 = 15% annualized), NOT VIX-scale
      percent. Multiply by 100 for direct comparison with VIX.
    - NaN until `period` returns are available (i.e. period+1 price bars).
    - No lookahead: each row uses only prices at or before its own timestamp.
    """
    if period < 2:
        raise ValueError(f"period must be >= 2, got {period}")
    log_ret = np.log(close / close.shift(1))
    var = log_ret.rolling(window=period, min_periods=period).var(ddof=1)
    return np.sqrt(var * trading_days_per_year)


def rolling_percentile(series: pd.Series, window: int) -> pd.Series:
    """Trailing-window percentile rank of the current value.

    For each row T, returns the fraction of values in `series[T-window+1..T]`
    (inclusive, length `window`) that are strictly less than `series[T]`, plus
    half the number equal to it, divided by `window`. This is the standard
    "average" tiebreak rank normalised to [0, 1].

    Point-in-time: each row uses only values at or before its own timestamp.
    No lookahead. NaN for the first `window - 1` rows.

    Used by §5.1 `vix_pctile_252` (window=252 sessions ≈ 1 trading year).
    """
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")

    def _pctile_of_last(window_vals: np.ndarray) -> float:
        # Exclude the current observation from the "rank" set? No — spec says
        # rank among the whole trailing window, so include it.
        last = window_vals[-1]
        if np.isnan(last):
            return np.nan
        # Denominator is `window`; if there are NaNs inside the window, we
        # skip them but don't shrink the denominator — an unfilled window is
        # still NaN-free at the warmup boundary thanks to min_periods=window.
        finite = window_vals[~np.isnan(window_vals)]
        less = float(np.sum(finite < last))
        equal = float(np.sum(finite == last))
        return (less + 0.5 * equal) / float(len(finite))

    return series.rolling(window=window, min_periods=window).apply(_pctile_of_last, raw=True)


def rolling_tercile(series: pd.Series, window: int) -> pd.Series:
    """Trailing-window tercile bin {0, 1, 2} of the current value.

    For each row T, the value at T is placed into one of three equal-count bins
    based on its rank in the trailing `series[T-window+1..T]` distribution:
      - 0 → bottom third (lowest values)
      - 1 → middle third
      - 2 → top third (highest values)

    Uses percentile rank with average tiebreak (same as `rolling_percentile`):
      - pctile < 1/3              → 0
      - 1/3  <= pctile < 2/3      → 1
      - pctile >= 2/3             → 2

    Point-in-time: each row uses only values at or before its own timestamp.
    NaN for the first `window - 1` rows, and NaN wherever the underlying
    `series` value is NaN. Returned dtype is ``float64`` so NaN can coexist
    with {0.0, 1.0, 2.0}; cast to `Int64` at the callsite if needed.

    Used by §5.1 `rv_trajectory_10d_tercile` (window=252 sessions).
    """
    if window < 3:
        raise ValueError(f"window must be >= 3 for tercile, got {window}")
    pctile = rolling_percentile(series, window)
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out[pctile < 1.0 / 3.0] = 0.0
    out[(pctile >= 1.0 / 3.0) & (pctile < 2.0 / 3.0)] = 1.0
    out[pctile >= 2.0 / 3.0] = 2.0
    # Where pctile is NaN (warmup or underlying NaN), out stays NaN.
    return out


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """True Range = max(H-L, |H-prev_close|, |L-prev_close|)."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Wilder's ADX (Average Directional Index).

    ZNTH uses ADX(14). Returns NaN during the 2*period-1 warmup (Wilder's
    double-smoothing requires period bars for DM/TR smoothing, then another
    period for DX smoothing).
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=high.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=high.index,
    )

    tr = _true_range(high, low, close)
    alpha = 1.0 / period

    atr = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / atr
    minus_di = 100.0 * minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / atr

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx_val = dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    return adx_val
