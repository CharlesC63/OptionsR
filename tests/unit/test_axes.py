"""Unit tests for the regime tuple axes (§5.2).

Strategy: each axis is tested against its threshold boundaries plus a
NaN-propagation case. Then two integration tests: `derive_tuple` round-trip
on a single row, and `derive_tuple_frame` on a small synthetic frame.

Threshold numbers here must stay in sync with `configs/regime.yaml`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optionsr.regime.axes import (
    REQUIRED_FEATURES,
    derive_tuple,
    derive_tuple_frame,
)


def _base_row() -> dict[str, float]:
    """A sensible default feature row with deterministic tuple (LOW, CONTANGO, STABLE, UP)."""
    return {
        "vix_proxy_pctile_252": 0.10,  # < 0.20 → LOW
        "vix_term_ratio": 0.90,  # < 0.97 → CONTANGO
        "rv_trajectory_10d_tercile": 1.0,  # middle → STABLE
        "spy_ema20": 500.0,
        "spy_ema50": 450.0,  # ema20 > ema50 → ema_up
        "spy_ema20_slope": 0.01,  # slope_up → UP
    }


# -------- vol_level boundaries --------


@pytest.mark.parametrize(
    "pctile,expected",
    [
        (0.05, "LOW"),
        (0.199, "LOW"),
        (0.20, "MID"),
        (0.45, "MID"),
        (0.599, "MID"),
        (0.60, "HIGH"),
        (0.75, "HIGH"),
        (0.899, "HIGH"),
        (0.90, "STRESS"),
        (0.99, "STRESS"),
        (1.00, "STRESS"),
    ],
)
def test_vol_level_boundaries(pctile: float, expected: str) -> None:
    row = _base_row()
    row["vix_proxy_pctile_252"] = pctile
    assert derive_tuple(row)["vol_level"] == expected


def test_vol_level_nan_is_none() -> None:
    row = _base_row()
    row["vix_proxy_pctile_252"] = float("nan")
    assert derive_tuple(row)["vol_level"] is None


# -------- term_structure boundaries --------


@pytest.mark.parametrize(
    "ratio,expected",
    [
        (0.50, "CONTANGO"),
        (0.80, "CONTANGO"),
        (0.969, "CONTANGO"),
        (0.97, "FLAT"),
        (0.985, "FLAT"),
        (0.999, "FLAT"),
        (1.00, "BACKWARDATION"),
        (1.10, "BACKWARDATION"),
    ],
)
def test_term_structure_boundaries(ratio: float, expected: str) -> None:
    row = _base_row()
    row["vix_term_ratio"] = ratio
    assert derive_tuple(row)["term_structure"] == expected


def test_term_structure_nan_is_none() -> None:
    row = _base_row()
    row["vix_term_ratio"] = float("nan")
    assert derive_tuple(row)["term_structure"] is None


# -------- trajectory bins --------


@pytest.mark.parametrize(
    "tercile,expected",
    [
        (0.0, "COMPRESSING"),
        (1.0, "STABLE"),
        (2.0, "EXPANDING"),
    ],
)
def test_trajectory_bins(tercile: float, expected: str) -> None:
    row = _base_row()
    row["rv_trajectory_10d_tercile"] = tercile
    assert derive_tuple(row)["trajectory"] == expected


def test_trajectory_nan_is_none() -> None:
    row = _base_row()
    row["rv_trajectory_10d_tercile"] = float("nan")
    assert derive_tuple(row)["trajectory"] is None


def test_trajectory_invalid_bin_raises() -> None:
    row = _base_row()
    row["rv_trajectory_10d_tercile"] = 3.0
    with pytest.raises(ValueError):
        derive_tuple(row)


# -------- trend logic --------


@pytest.mark.parametrize(
    "ema20,ema50,slope,expected",
    [
        # both up → UP
        (500.0, 450.0, 0.01, "UP"),
        # both down → DOWN
        (450.0, 500.0, -0.01, "DOWN"),
        # ema up but slope down → mixed → SIDEWAYS
        (500.0, 450.0, -0.01, "SIDEWAYS"),
        # ema down but slope up → mixed → SIDEWAYS
        (450.0, 500.0, 0.01, "SIDEWAYS"),
        # boundary: ema20 == ema50 (not strictly up) + slope up → SIDEWAYS
        (500.0, 500.0, 0.01, "SIDEWAYS"),
        # boundary: ema20 > ema50 + slope == 0 (not strictly up) → SIDEWAYS
        (500.0, 450.0, 0.0, "SIDEWAYS"),
        # boundary: ema20 == ema50 + slope == 0 → both-down branch (not ema_up AND not slope_up) → DOWN
        (500.0, 500.0, 0.0, "DOWN"),
    ],
)
def test_trend_logic(ema20: float, ema50: float, slope: float, expected: str) -> None:
    row = _base_row()
    row["spy_ema20"] = ema20
    row["spy_ema50"] = ema50
    row["spy_ema20_slope"] = slope
    assert derive_tuple(row)["trend"] == expected


def test_trend_nan_is_none() -> None:
    row = _base_row()
    row["spy_ema20_slope"] = float("nan")
    assert derive_tuple(row)["trend"] is None


# -------- structural / integration --------


def test_derive_tuple_all_keys_present() -> None:
    out = derive_tuple(_base_row())
    assert set(out.keys()) == {"vol_level", "term_structure", "trajectory", "trend"}


def test_derive_tuple_missing_column_raises() -> None:
    row = _base_row()
    del row["vix_term_ratio"]
    with pytest.raises(KeyError):
        derive_tuple(row)


def test_derive_tuple_accepts_pd_series() -> None:
    row = _base_row()
    out = derive_tuple(pd.Series(row))
    # default row produces LOW/CONTANGO/STABLE/UP
    assert out == {
        "vol_level": "LOW",
        "term_structure": "CONTANGO",
        "trajectory": "STABLE",
        "trend": "UP",
    }


def test_derive_tuple_frame_preserves_index_and_columns() -> None:
    """Vectorised frame derivation matches row-wise `derive_tuple`."""
    idx = pd.date_range("2024-01-02", periods=5, freq="B")
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(
        {
            "vix_proxy_pctile_252": rng.uniform(0, 1, 5),
            "vix_term_ratio": rng.uniform(0.85, 1.05, 5),
            "rv_trajectory_10d_tercile": rng.integers(0, 3, 5).astype(float),
            "spy_ema20": 500 + rng.standard_normal(5),
            "spy_ema50": 500 + rng.standard_normal(5),
            "spy_ema20_slope": rng.standard_normal(5) * 0.01,
        },
        index=idx,
    )
    out = derive_tuple_frame(frame)
    # Same index, four axis columns.
    assert out.index.equals(idx)
    assert set(out.columns) == {"vol_level", "term_structure", "trajectory", "trend"}
    # Row-by-row agreement.
    for ts in idx:
        row_out = derive_tuple(frame.loc[ts])
        for axis, val in row_out.items():
            assert out.loc[ts, axis] == val


def test_derive_tuple_frame_nan_rows_propagate() -> None:
    """A warmup row with NaN features produces None across all axes."""
    idx = pd.date_range("2024-01-02", periods=2, freq="B")
    frame = pd.DataFrame(
        {
            "vix_proxy_pctile_252": [np.nan, 0.50],
            "vix_term_ratio": [np.nan, 0.95],
            "rv_trajectory_10d_tercile": [np.nan, 1.0],
            "spy_ema20": [np.nan, 500.0],
            "spy_ema50": [np.nan, 450.0],
            "spy_ema20_slope": [np.nan, 0.01],
        },
        index=idx,
    )
    out = derive_tuple_frame(frame)
    assert out.iloc[0].isna().all() or (
        # object dtype: None shows as None, not NaN; accept both.
        all(v is None for v in out.iloc[0].to_list())
    )
    assert out.iloc[1].to_list() == ["MID", "CONTANGO", "STABLE", "UP"]


def test_derive_tuple_frame_missing_column_raises() -> None:
    idx = pd.date_range("2024-01-02", periods=2, freq="B")
    frame = pd.DataFrame({"vix_term_ratio": [0.9, 0.95]}, index=idx)
    with pytest.raises(KeyError):
        derive_tuple_frame(frame)


def test_required_features_list_is_complete() -> None:
    """Guardrail: `REQUIRED_FEATURES` must name every field used by derive_tuple."""
    assert set(REQUIRED_FEATURES) == {
        "vix_proxy_pctile_252",
        "vix_term_ratio",
        "rv_trajectory_10d_tercile",
        "spy_ema20",
        "spy_ema50",
        "spy_ema20_slope",
    }
