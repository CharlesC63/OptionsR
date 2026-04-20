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
