"""Unit tests for the Risk-Agent sizing scalar (`optionsr.risk.scalar`).

Covers:
- `compute_confidence_scalar` boundary math (0 -> 0.5, 1 -> 1.0, midpoint).
- `compute_scalar` per-state values at spec defaults.
- Monotonicity in confidence (more conviction -> larger scalar at fixed state).
- Input validation: unknown semantic raises, out-of-range confidence raises
  unless `clip_confidence=True`.
- `apply_scalar` frame-level: column appendage, index preservation, idempotence
  (re-applying produces the same values).
- Spec override via `RiskScalarSpec` with validated key-set.
- `configs/risk.yaml` mirrors the code constants (prevents drift between audit
  config and source of truth).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from optionsr.risk.scalar import (
    DEFAULT_SEMANTIC_SCALAR,
    RiskScalarSpec,
    apply_scalar,
    compute_confidence_scalar,
    compute_scalar,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------- compute_confidence_scalar ----------


@pytest.mark.parametrize(
    "confidence,expected",
    [
        (0.0, 0.5),
        (1.0, 1.0),
        (0.5, 0.75),
        (0.25, 0.625),
        (0.975, 0.9875),
    ],
)
def test_confidence_scalar_boundary_values(confidence: float, expected: float) -> None:
    assert compute_confidence_scalar(confidence) == pytest.approx(expected)


def test_confidence_scalar_rejects_out_of_range_without_clip() -> None:
    with pytest.raises(ValueError, match="outside"):
        compute_confidence_scalar(1.0 + 1e-6)
    with pytest.raises(ValueError, match="outside"):
        compute_confidence_scalar(-0.01)


def test_confidence_scalar_clip_rounds_drift() -> None:
    # pomegranate softmax output can float slightly above 1 — test the clip path.
    assert compute_confidence_scalar(1.0 + 1e-9, clip=True) == pytest.approx(1.0)
    assert compute_confidence_scalar(-1e-9, clip=True) == pytest.approx(0.5)


def test_confidence_scalar_rejects_nan_inf() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="non-finite"):
            compute_confidence_scalar(bad)


# ---------- compute_scalar ----------


@pytest.mark.parametrize(
    "state,confidence,expected",
    [
        # semantic * (0.5 + 0.5*conf)
        ("LOW_VOL", 1.0, 1.00 * 1.00),
        ("LOW_VOL", 0.0, 1.00 * 0.50),
        ("MID_VOL", 1.0, 0.85 * 1.00),
        ("MID_VOL", 0.5, 0.85 * 0.75),
        ("HIGH_VOL_STRESS", 1.0, 0.40 * 1.00),
        ("HIGH_VOL_STRESS", 0.0, 0.40 * 0.50),
    ],
)
def test_compute_scalar_matches_spec(state: str, confidence: float, expected: float) -> None:
    assert compute_scalar(state, confidence) == pytest.approx(expected)


def test_compute_scalar_unknown_state_raises() -> None:
    with pytest.raises(KeyError, match="MEDIUM_VOL"):
        compute_scalar("MEDIUM_VOL", 0.9)


def test_compute_scalar_monotone_in_confidence() -> None:
    """At a fixed state, more confidence -> larger scalar."""
    prev = -np.inf
    for c in np.linspace(0.0, 1.0, 21):
        v = compute_scalar("MID_VOL", float(c))
        assert v > prev - 1e-12  # allow tiny float noise
        prev = v


def test_compute_scalar_ordering_across_states() -> None:
    """At a fixed confidence, LOW_VOL >= MID_VOL >= HIGH_VOL_STRESS."""
    for c in (0.0, 0.5, 0.97, 1.0):
        low = compute_scalar("LOW_VOL", c)
        mid = compute_scalar("MID_VOL", c)
        stress = compute_scalar("HIGH_VOL_STRESS", c)
        assert low >= mid >= stress
        assert low > stress  # defaults have a strict gap


def test_compute_scalar_v0_range_bounds() -> None:
    """For v0 defaults the scalar is in [0.20, 1.00]."""
    vals = [
        compute_scalar(s, c)
        for s in ("LOW_VOL", "MID_VOL", "HIGH_VOL_STRESS")
        for c in np.linspace(0.0, 1.0, 11)
    ]
    assert min(vals) == pytest.approx(0.40 * 0.5)  # 0.20
    assert max(vals) == pytest.approx(1.00 * 1.0)  # 1.00


# ---------- RiskScalarSpec ----------


def test_spec_defaults_match_module_constant() -> None:
    spec = RiskScalarSpec()
    assert dict(spec.semantic_scalar) == dict(DEFAULT_SEMANTIC_SCALAR)


def test_spec_rejects_missing_label() -> None:
    with pytest.raises(ValueError, match="missing"):
        RiskScalarSpec(semantic_scalar={"LOW_VOL": 1.0, "MID_VOL": 0.85})


def test_spec_rejects_extra_label() -> None:
    with pytest.raises(ValueError, match="extra"):
        RiskScalarSpec(
            semantic_scalar={
                "LOW_VOL": 1.0,
                "MID_VOL": 0.85,
                "HIGH_VOL_STRESS": 0.4,
                "EXTREME_VOL": 0.1,
            }
        )


def test_spec_rejects_negative_multiplier() -> None:
    with pytest.raises(ValueError, match="negative"):
        RiskScalarSpec(semantic_scalar={"LOW_VOL": 1.0, "MID_VOL": 0.85, "HIGH_VOL_STRESS": -0.1})


def test_spec_rejects_nan_multiplier() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        RiskScalarSpec(
            semantic_scalar={
                "LOW_VOL": 1.0,
                "MID_VOL": 0.85,
                "HIGH_VOL_STRESS": float("nan"),
            }
        )


def test_custom_spec_changes_output() -> None:
    """Re-derived multipliers would be a config swap, not a code change."""
    spec = RiskScalarSpec(semantic_scalar={"LOW_VOL": 0.9, "MID_VOL": 0.7, "HIGH_VOL_STRESS": 0.3})
    assert compute_scalar("LOW_VOL", 1.0, spec) == pytest.approx(0.9 * 1.0)
    assert compute_scalar("MID_VOL", 0.5, spec) == pytest.approx(0.7 * 0.75)


# ---------- apply_scalar ----------


@pytest.fixture
def label_frame() -> pd.DataFrame:
    idx = pd.date_range("2024-01-02", periods=6, freq="B")
    return pd.DataFrame(
        {
            "state_semantic": [
                "LOW_VOL",
                "LOW_VOL",
                "MID_VOL",
                "MID_VOL",
                "HIGH_VOL_STRESS",
                "HIGH_VOL_STRESS",
            ],
            "confidence": [1.00, 0.50, 1.00, 0.75, 1.00, 0.50],
            "other_col": [10, 20, 30, 40, 50, 60],
        },
        index=idx,
    )


def test_apply_scalar_appends_three_columns(label_frame: pd.DataFrame) -> None:
    out = apply_scalar(label_frame)
    for col in ("semantic_scalar", "confidence_scalar", "risk_scalar"):
        assert col in out.columns
    # Original columns survive unchanged.
    pd.testing.assert_index_equal(out.index, label_frame.index)
    pd.testing.assert_series_equal(out["state_semantic"], label_frame["state_semantic"])
    pd.testing.assert_series_equal(out["other_col"], label_frame["other_col"])


def test_apply_scalar_values_match_scalar_function(label_frame: pd.DataFrame) -> None:
    out = apply_scalar(label_frame)
    for i, (_, row) in enumerate(label_frame.iterrows()):
        expected = compute_scalar(row["state_semantic"], row["confidence"])
        assert out["risk_scalar"].iloc[i] == pytest.approx(expected)


def test_apply_scalar_is_idempotent(label_frame: pd.DataFrame) -> None:
    """Re-applying to the output produces the same numeric columns (but cannot
    duplicate column names — pandas overwrites)."""
    once = apply_scalar(label_frame)
    twice = apply_scalar(once)
    pd.testing.assert_series_equal(once["risk_scalar"], twice["risk_scalar"])


def test_apply_scalar_rejects_unknown_state(label_frame: pd.DataFrame) -> None:
    bad = label_frame.copy()
    bad.loc[bad.index[0], "state_semantic"] = "UNKNOWN_STATE"
    with pytest.raises(KeyError, match="UNKNOWN_STATE"):
        apply_scalar(bad)


def test_apply_scalar_rejects_missing_columns() -> None:
    frame = pd.DataFrame({"confidence": [0.9]}, index=pd.date_range("2024-01-01", periods=1))
    with pytest.raises(KeyError, match="state_semantic"):
        apply_scalar(frame)


def test_apply_scalar_out_of_range_confidence_raises() -> None:
    frame = pd.DataFrame(
        {"state_semantic": ["LOW_VOL"], "confidence": [1.05]},
        index=pd.date_range("2024-01-01", periods=1),
    )
    with pytest.raises(ValueError, match="out of"):
        apply_scalar(frame)


def test_apply_scalar_clip_confidence_silently_rounds() -> None:
    frame = pd.DataFrame(
        {"state_semantic": ["LOW_VOL"], "confidence": [1.0 + 1e-9]},
        index=pd.date_range("2024-01-01", periods=1),
    )
    spec = RiskScalarSpec(clip_confidence=True)
    out = apply_scalar(frame, spec)
    assert out["risk_scalar"].iloc[0] == pytest.approx(1.0 * 1.0)


def test_apply_scalar_respects_custom_spec(label_frame: pd.DataFrame) -> None:
    spec = RiskScalarSpec(semantic_scalar={"LOW_VOL": 0.5, "MID_VOL": 0.5, "HIGH_VOL_STRESS": 0.5})
    out = apply_scalar(label_frame, spec)
    # All semantic multipliers are 0.5, so risk_scalar = 0.5 * confidence_scalar.
    expected = 0.5 * (0.5 + 0.5 * label_frame["confidence"])
    np.testing.assert_allclose(out["risk_scalar"].to_numpy(), expected.to_numpy())


# ---------- Config-vs-code audit ----------


def test_config_file_matches_code_constants() -> None:
    """`configs/risk.yaml` must mirror the code's v0 constants exactly."""
    config_path = REPO_ROOT / "configs" / "risk.yaml"
    assert config_path.exists(), f"{config_path} not found"
    data = yaml.safe_load(config_path.read_text())
    # Semantic scalar map must equal DEFAULT_SEMANTIC_SCALAR.
    assert data["semantic_scalar"] == dict(DEFAULT_SEMANTIC_SCALAR)
    # Confidence-scalar bounds must equal the module constants.
    from optionsr.risk.scalar import CONFIDENCE_SCALAR_MAX, CONFIDENCE_SCALAR_MIN

    assert data["confidence_scalar"]["lower_bound"] == CONFIDENCE_SCALAR_MIN
    assert data["confidence_scalar"]["upper_bound"] == CONFIDENCE_SCALAR_MAX
