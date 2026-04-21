"""Gate — rolling percentile / tercile helpers are point-in-time (§5.1).

The regime tuple's `vol_level` and `trajectory` axes both consume trailing-
window rank statistics (252-session percentile, 252-session tercile). These
helpers are used unconditionally in the regime-labeling pipeline, so a
lookahead bug here would contaminate every downstream feature.

This file pins two mechanical invariants as black-box gates:

1. **Future-insensitivity** — mutating values at rows T+1.. must leave
   outputs at rows 0..T unchanged. (Stronger than the unit test's identity
   check — here we mutate to pathological values.)

2. **Warmup NaN** — the first `window - 1` rows are NaN (min_periods=window).
   A buggy implementation that filled in early rows would leak information
   from a truncated window.

Unit-test equivalents live in `tests/unit/test_indicators.py`; we duplicate
them here so the CI gate suite visibly owns the invariant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from optionsr.features.indicators import rolling_percentile, rolling_tercile


def _rng_series(n: int, seed: int) -> pd.Series:
    idx = pd.date_range("2023-01-02", periods=n, freq="B")
    return pd.Series(np.random.default_rng(seed).standard_normal(n), index=idx)


def test_rolling_percentile_future_insensitive_pathological_mutations() -> None:
    """Mutating future rows to {+inf, -inf, NaN, 1e300} must not change past rows."""
    s = _rng_series(400, seed=11)
    baseline = rolling_percentile(s, window=252)
    for mutation in (np.inf, -np.inf, np.nan, 1e300, -1e300):
        s_mut = s.copy()
        s_mut.iloc[300:] = mutation
        mutated = rolling_percentile(s_mut, window=252)
        # Rows 0..299 must be identical (bit-for-bit where both are finite).
        pd.testing.assert_series_equal(baseline.iloc[:300], mutated.iloc[:300])


def test_rolling_tercile_future_insensitive_pathological_mutations() -> None:
    s = _rng_series(400, seed=23)
    baseline = rolling_tercile(s, window=252)
    for mutation in (np.inf, -np.inf, np.nan, 1e300, -1e300):
        s_mut = s.copy()
        s_mut.iloc[300:] = mutation
        mutated = rolling_tercile(s_mut, window=252)
        pd.testing.assert_series_equal(baseline.iloc[:300], mutated.iloc[:300])


def test_rolling_percentile_warmup_is_fully_nan() -> None:
    """First window-1 rows are NaN (no partial-window leakage)."""
    s = _rng_series(300, seed=0)
    out = rolling_percentile(s, window=252)
    assert out.iloc[:251].isna().all()
    assert out.iloc[251:].notna().all()


def test_rolling_tercile_warmup_is_fully_nan() -> None:
    s = _rng_series(300, seed=0)
    out = rolling_tercile(s, window=252)
    assert out.iloc[:251].isna().all()
    assert out.iloc[251:].notna().all()
