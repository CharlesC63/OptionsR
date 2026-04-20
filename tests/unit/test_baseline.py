"""Unit tests for the ZNTH baseline 7-state classifier (§5.4).

These tests pin the decision-tree branches so any future "simplification"
of the logic will break loudly. Every branch is exercised at least once.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from optionsr.regime.baseline import (
    ALL_REGIMES,
    classify_frame,
    classify_row,
    derive_baseline_regime,
)

# ---- Branch coverage: one test per regime label --------------------------


def test_bull_trend() -> None:
    # Above SMA, strong trend (ADX>25), RSI in [20, 80].
    assert (
        derive_baseline_regime(spy_close=450, spy_sma_200=400, adx_14=30, rsi_2=55) == "BULL_TREND"
    )


def test_bull_revert() -> None:
    # Above SMA, oversold RSI(<20), regardless of ADX.
    assert (
        derive_baseline_regime(spy_close=450, spy_sma_200=400, adx_14=30, rsi_2=10) == "BULL_REVERT"
    )


def test_chop() -> None:
    # Above SMA, weak trend (ADX<20).
    assert derive_baseline_regime(spy_close=450, spy_sma_200=400, adx_14=15, rsi_2=50) == "CHOP"


def test_bear_trend() -> None:
    # Below SMA, strong trend.
    assert (
        derive_baseline_regime(spy_close=350, spy_sma_200=400, adx_14=30, rsi_2=40) == "BEAR_TREND"
    )


def test_bear_revert() -> None:
    # Below SMA, overbought RSI (>80). Note: bear_revert is checked before
    # bear_chop in the decision tree, so an RSI>80 below-SMA case hits this
    # branch even if ADX is weak.
    assert (
        derive_baseline_regime(spy_close=350, spy_sma_200=400, adx_14=22, rsi_2=90) == "BEAR_REVERT"
    )


def test_bear_chop() -> None:
    # Below SMA, weak trend, RSI in middle.
    assert (
        derive_baseline_regime(spy_close=350, spy_sma_200=400, adx_14=15, rsi_2=50) == "BEAR_CHOP"
    )


def test_mixed_above_sma_mid_adx() -> None:
    # Above SMA, neither strong nor weak trend (20<=ADX<=25), RSI mid.
    # BULL_TREND requires ADX>25 (strict). CHOP requires ADX<20 (strict).
    # BULL_REVERT requires RSI<20. So mid-ADX above-SMA with RSI>=20 → MIXED.
    assert derive_baseline_regime(spy_close=450, spy_sma_200=400, adx_14=22, rsi_2=50) == "MIXED"


def test_mixed_above_sma_boundary_adx_equals_25() -> None:
    """ADX == 25 is not strong (strict >), not weak (strict <) → MIXED."""
    # strong_trend := adx > 25; weak_trend := adx < 20. ADX=25 is neither.
    assert derive_baseline_regime(spy_close=450, spy_sma_200=400, adx_14=25, rsi_2=50) == "MIXED"


def test_mixed_above_sma_boundary_adx_equals_20() -> None:
    """ADX == 20 is not weak (strict <) → MIXED (RSI mid, above SMA)."""
    assert derive_baseline_regime(spy_close=450, spy_sma_200=400, adx_14=20, rsi_2=50) == "MIXED"


# ---- Boundary tests on the RSI thresholds --------------------------------


def test_rsi_boundary_19p99_is_bull_revert() -> None:
    """RSI(2) < 20 strictly triggers BULL_REVERT when above SMA."""
    assert (
        derive_baseline_regime(spy_close=450, spy_sma_200=400, adx_14=30, rsi_2=19.99)
        == "BULL_REVERT"
    )


def test_rsi_boundary_20_stays_bull_trend() -> None:
    """RSI == 20 is inclusive of the BULL_TREND band (20 <= rsi <= 80)."""
    assert (
        derive_baseline_regime(spy_close=450, spy_sma_200=400, adx_14=30, rsi_2=20.0)
        == "BULL_TREND"
    )


def test_rsi_boundary_80_stays_bull_trend() -> None:
    """RSI == 80 is inclusive of the BULL_TREND band."""
    assert (
        derive_baseline_regime(spy_close=450, spy_sma_200=400, adx_14=30, rsi_2=80.0)
        == "BULL_TREND"
    )


# ---- Error handling ------------------------------------------------------


def test_nan_input_raises() -> None:
    with pytest.raises(ValueError, match="NaN"):
        derive_baseline_regime(spy_close=float("nan"), spy_sma_200=400, adx_14=30, rsi_2=50)
    with pytest.raises(ValueError, match="NaN"):
        derive_baseline_regime(spy_close=450, spy_sma_200=400, adx_14=math.nan, rsi_2=50)


# ---- Wrapper APIs --------------------------------------------------------


def test_classify_row() -> None:
    row = pd.Series({"spy_close": 450.0, "spy_sma_200": 400.0, "adx_14": 30.0, "rsi_2": 55.0})
    assert classify_row(row) == "BULL_TREND"


def test_classify_frame_skips_warmup_rows() -> None:
    idx = pd.date_range("2024-01-02", periods=4, freq="B")
    frame = pd.DataFrame(
        {
            "spy_close": [450.0, 450.0, 350.0, np.nan],
            "spy_sma_200": [400.0, 400.0, 400.0, 400.0],
            "adx_14": [30.0, 15.0, 30.0, 30.0],
            "rsi_2": [55.0, 50.0, 40.0, 50.0],
        },
        index=idx,
    )
    out = classify_frame(frame)
    assert out.iloc[0] == "BULL_TREND"
    assert out.iloc[1] == "CHOP"
    assert out.iloc[2] == "BEAR_TREND"
    assert pd.isna(out.iloc[3])


def test_classify_frame_missing_column_raises() -> None:
    frame = pd.DataFrame({"spy_close": [450.0]})  # missing the others
    with pytest.raises(ValueError, match="missing required columns"):
        classify_frame(frame)


def test_all_outputs_are_valid_labels() -> None:
    """Every call returns a label in the 7-state set, or raises."""
    rng = np.random.default_rng(123)
    for _ in range(500):
        close = float(rng.uniform(300, 500))
        sma200 = float(rng.uniform(300, 500))
        adx_14 = float(rng.uniform(5, 60))
        rsi_2 = float(rng.uniform(0, 100))
        label = derive_baseline_regime(close, sma200, adx_14, rsi_2)
        assert label in ALL_REGIMES
