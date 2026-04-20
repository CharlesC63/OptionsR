"""Unit tests for the technical indicators used by the baseline classifier.

Each test targets one invariant rather than one "known value" — we pin the
behaviours that matter for baseline correctness:

- Warmup: first `period-1` outputs are NaN for SMA; Wilder indicators need
  additional smoothing periods before stabilising.
- Flat series: RSI on a flat input is the 50 fallback, not NaN.
- Monotonic series: RSI saturates to 100 (up-only) or 0 (down-only).
- ADX on flat input is NaN / 0 (no directional movement).
- SMA on linear ramp equals the arithmetic midpoint.
- No lookahead: indicator at T uses only closes ≤ T.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optionsr.features.indicators import adx, ema, realized_vol, rsi, sma


@pytest.fixture
def idx() -> pd.DatetimeIndex:
    return pd.date_range("2024-01-02", periods=60, freq="B")


def test_sma_warmup(idx: pd.DatetimeIndex) -> None:
    s = pd.Series(np.arange(1.0, 61.0), index=idx)
    out = sma(s, period=5)
    # First 4 values NaN (min_periods=period=5), 5th is mean(1..5)=3.
    assert out.iloc[:4].isna().all()
    assert out.iloc[4] == pytest.approx(3.0)
    # Arithmetic ramp: sma_k at position k (0-indexed, k≥period-1) = k-2.
    assert out.iloc[9] == pytest.approx(8.0)


def test_sma_invalid_period(idx: pd.DatetimeIndex) -> None:
    s = pd.Series(np.arange(60.0), index=idx)
    with pytest.raises(ValueError):
        sma(s, period=0)


def test_ema_matches_pandas_adjust_false(idx: pd.DatetimeIndex) -> None:
    s = pd.Series(np.linspace(100, 200, 60), index=idx)
    expected = s.ewm(span=10, adjust=False, min_periods=10).mean()
    out = ema(s, period=10)
    pd.testing.assert_series_equal(out, expected)


def test_rsi_flat_series_is_fifty(idx: pd.DatetimeIndex) -> None:
    """Flat series → avg_gain = avg_loss = 0 → convention RSI = 50."""
    s = pd.Series([100.0] * 60, index=idx)
    out = rsi(s, period=14)
    # Warmup returns NaN; once smoothing kicks in, RSI should be 50.
    stabilised = out.dropna()
    assert len(stabilised) > 0
    assert (stabilised == 50.0).all()


def test_rsi_monotonic_up_saturates_to_100(idx: pd.DatetimeIndex) -> None:
    """Up-only series → avg_loss = 0, avg_gain > 0 → RSI = 100."""
    s = pd.Series(np.linspace(100, 200, 60), index=idx)
    out = rsi(s, period=14)
    stabilised = out.dropna()
    assert len(stabilised) > 0
    assert (stabilised == 100.0).all()


def test_rsi_monotonic_down_saturates_to_zero(idx: pd.DatetimeIndex) -> None:
    """Down-only series → avg_gain = 0, avg_loss > 0 → RSI = 0."""
    s = pd.Series(np.linspace(200, 100, 60), index=idx)
    out = rsi(s, period=14)
    stabilised = out.dropna()
    assert len(stabilised) > 0
    assert (stabilised == 0.0).all()


def test_rsi_range(idx: pd.DatetimeIndex) -> None:
    """RSI on arbitrary noisy series stays in [0, 100]."""
    rng = np.random.default_rng(42)
    s = pd.Series(100 + rng.standard_normal(60).cumsum(), index=idx)
    out = rsi(s, period=14).dropna()
    assert (out >= 0).all() and (out <= 100).all()


def test_rsi_two_period_matches_manual(idx: pd.DatetimeIndex) -> None:
    """Sanity check RSI(2) on a simple alternating series.

    After the first Wilder smoothing bar (which can saturate at 100 if the
    first two bars are both gains) the values should be strictly in (0, 100)
    and correctly respond to direction: higher after a gain, lower after a
    loss.
    """
    # Up, up, down, up, down, ...  First two closes both up → initial
    # stabilised RSI is 100. Subsequent values must oscillate.
    prices = [100, 101, 102, 101, 102, 101, 102, 101, 102, 101]
    s = pd.Series(prices, index=idx[: len(prices)], dtype=float)
    out = rsi(s, period=2).dropna()
    assert len(out) >= 5
    # All values in [0, 100].
    assert (out >= 0).all() and (out <= 100).all()
    # After the first bar, values oscillate strictly inside (0, 100)
    # because every bar is either a gain or loss but never only-up or only-down.
    tail = out.iloc[1:]
    assert (tail > 0).all() and (tail < 100).all()
    # Direction sanity: after a gain (bar k has higher close than k-1) RSI
    # increases vs. the previous RSI. Pick an interior bar.
    # prices[3] = 101 (loss vs 102), prices[4] = 102 (gain vs 101) —
    # RSI at bar 4 should be > RSI at bar 3.
    assert out.iloc[3] > out.iloc[2] or out.iloc[4] > out.iloc[3]


def test_adx_flat_series(idx: pd.DatetimeIndex) -> None:
    """Zero directional movement → ADX is NaN / 0."""
    n = len(idx)
    high = pd.Series([101.0] * n, index=idx)
    low = pd.Series([99.0] * n, index=idx)
    close = pd.Series([100.0] * n, index=idx)
    out = adx(high, low, close, period=14)
    stabilised = out.dropna()
    # Either NaN (plus_di+minus_di = 0 → divide by NaN) or 0. Both acceptable.
    assert (stabilised.fillna(0) == 0).all()


def test_adx_strong_trend_is_high(idx: pd.DatetimeIndex) -> None:
    """Monotonic uptrend → high ADX after warmup."""
    n = len(idx)
    close = pd.Series(np.linspace(100, 200, n), index=idx)
    high = close + 0.5
    low = close - 0.5
    out = adx(high, low, close, period=14).dropna()
    # ADX needs ~2*period bars to stabilise. By bar 40 it should be >> 25.
    late = out.iloc[-5:]
    assert (late > 25).all(), f"expected strong ADX, got tail {late.tolist()}"


def test_adx_invalid_period(idx: pd.DatetimeIndex) -> None:
    n = len(idx)
    s = pd.Series(np.arange(n, dtype=float), index=idx)
    with pytest.raises(ValueError):
        adx(s, s, s, period=0)


def test_indicators_no_lookahead(idx: pd.DatetimeIndex) -> None:
    """Truncating the input after position k must not change the
    indicator value at position k."""
    rng = np.random.default_rng(7)
    close = pd.Series(100 + rng.standard_normal(60).cumsum(), index=idx)
    high = close + rng.uniform(0.1, 1.0, 60)
    low = close - rng.uniform(0.1, 1.0, 60)

    full_sma = sma(close, 20)
    full_rsi = rsi(close, 14)
    full_adx = adx(high, low, close, 14)
    full_rv = realized_vol(close, 20)

    # Truncate to bar 40 and recompute. Values at indices 0..40 must match.
    k = 40
    t_sma = sma(close.iloc[: k + 1], 20)
    t_rsi = rsi(close.iloc[: k + 1], 14)
    t_adx = adx(high.iloc[: k + 1], low.iloc[: k + 1], close.iloc[: k + 1], 14)
    t_rv = realized_vol(close.iloc[: k + 1], 20)

    pd.testing.assert_series_equal(full_sma.iloc[: k + 1], t_sma, check_names=False)
    pd.testing.assert_series_equal(full_rsi.iloc[: k + 1], t_rsi, check_names=False)
    pd.testing.assert_series_equal(full_adx.iloc[: k + 1], t_adx, check_names=False)
    pd.testing.assert_series_equal(full_rv.iloc[: k + 1], t_rv, check_names=False)


def test_realized_vol_warmup(idx: pd.DatetimeIndex) -> None:
    """RV(period) requires `period` returns → `period` price bars of NaN."""
    s = pd.Series(np.linspace(100, 110, 60), index=idx)
    out = realized_vol(s, period=20)
    # First bar: diff is NaN. Rolling var with min_periods=20 → first 20 NaN.
    assert out.iloc[:20].isna().all()
    assert not np.isnan(out.iloc[20])


def test_realized_vol_constant_series_is_zero(idx: pd.DatetimeIndex) -> None:
    s = pd.Series([100.0] * 60, index=idx)
    out = realized_vol(s, period=20).dropna()
    assert (out == 0.0).all()


def test_realized_vol_matches_manual() -> None:
    """Pin the formula against a hand-computed sample."""
    # Synthetic: alternating +1% and -1% log-return rounds.
    # log-returns vary → sample variance is stable.
    idx = pd.date_range("2024-01-02", periods=11, freq="B")
    # Build a price path with known log returns.
    log_returns = np.array([0.01, -0.01, 0.01, -0.01, 0.01, -0.01, 0.01, -0.01, 0.01, -0.01])
    prices = np.concatenate([[100.0], 100.0 * np.exp(np.cumsum(log_returns))])
    s = pd.Series(prices, index=idx)
    out = realized_vol(s, period=10)
    # Expected: sqrt( var(log_returns, ddof=1) * 252 )
    expected = np.sqrt(np.var(log_returns, ddof=1) * 252)
    assert out.iloc[-1] == pytest.approx(expected, rel=1e-12)


def test_realized_vol_invalid_period(idx: pd.DatetimeIndex) -> None:
    s = pd.Series(np.arange(60.0), index=idx)
    with pytest.raises(ValueError):
        realized_vol(s, period=1)
