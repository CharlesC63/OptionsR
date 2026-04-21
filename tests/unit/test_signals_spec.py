"""Unit tests for the signal library (§9.1).

Covered:
- SignalSpec validation (unknown axis, unknown enum value, empty precondition
  list, duplicate signal_id on load).
- evaluate_signal truth table across single-axis and multi-axis predicates.
- apply_signals frame variant: column shape, per-row eligibility list, Gate 1
  label_type enforcement, missing-column errors.
- YAML round-trip through load_signal_library.
- Config-vs-code audit: the three shipped YAMLs parse cleanly and reference
  only allowed axes/values.
- AXIS_ALLOWED_VALUES stays in sync with optionsr.regime.axes and
  optionsr.regime.hmm (single source of truth pin).
"""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import pandas as pd
import pytest
import yaml

from optionsr.regime.axes import (
    _derive_term_structure,
    _derive_trajectory,
    _derive_trend,
    _derive_vol_level,
)
from optionsr.regime.hmm import SEMANTIC_LABELS
from optionsr.signals.spec import (
    AXIS_ALLOWED_VALUES,
    SUPPORTED_AXES,
    SignalSpec,
    apply_signals,
    evaluate_signal,
    load_signal_library,
)

# -----------------------------------------------------------------------------
# AXIS_ALLOWED_VALUES synchronization with regime modules
# -----------------------------------------------------------------------------


def test_state_semantic_values_match_hmm_module() -> None:
    assert AXIS_ALLOWED_VALUES["state_semantic"] == tuple(SEMANTIC_LABELS)


def test_vol_level_values_cover_all_derivable_outputs() -> None:
    # Exhaustive over the percentile space: sample enough points to see every
    # bucket the derivation function can produce.
    outputs = {_derive_vol_level(p) for p in [0.0, 0.1, 0.3, 0.7, 0.95]}
    assert outputs - {None} <= set(AXIS_ALLOWED_VALUES["vol_level"])
    # And every allowed value actually reachable.
    assert outputs - {None} == set(AXIS_ALLOWED_VALUES["vol_level"])


def test_term_structure_values_cover_all_derivable_outputs() -> None:
    outputs = {_derive_term_structure(r) for r in [0.8, 0.98, 1.1]}
    assert outputs - {None} == set(AXIS_ALLOWED_VALUES["term_structure"])


def test_trajectory_values_cover_all_derivable_outputs() -> None:
    outputs = {_derive_trajectory(b) for b in [0, 1, 2]}
    assert outputs - {None} == set(AXIS_ALLOWED_VALUES["trajectory"])


def test_trend_values_cover_all_derivable_outputs() -> None:
    # (ema20, ema50, slope) combos covering all three branches.
    outputs = {
        _derive_trend(10.0, 5.0, 1.0),
        _derive_trend(5.0, 10.0, -1.0),
        _derive_trend(10.0, 5.0, -1.0),
    }
    assert outputs - {None} == set(AXIS_ALLOWED_VALUES["trend"])


def test_supported_axes_matches_keys_of_allowed_values() -> None:
    assert frozenset(AXIS_ALLOWED_VALUES.keys()) == SUPPORTED_AXES


# -----------------------------------------------------------------------------
# SignalSpec validation
# -----------------------------------------------------------------------------


def test_spec_accepts_empty_preconditions() -> None:
    spec = SignalSpec(signal_id="s", description="d", regime_preconditions={})
    assert spec.regime_preconditions == {}


def test_spec_rejects_empty_signal_id() -> None:
    with pytest.raises(ValueError, match="signal_id"):
        SignalSpec(signal_id="", description="d")


def test_spec_rejects_unknown_axis() -> None:
    with pytest.raises(ValueError, match="unknown axis"):
        SignalSpec(
            signal_id="s",
            description="d",
            regime_preconditions={"made_up_axis": ("LOW",)},
        )


def test_spec_rejects_unknown_enum_value() -> None:
    with pytest.raises(ValueError, match="unknown values"):
        SignalSpec(
            signal_id="s",
            description="d",
            regime_preconditions={"vol_level": ("LOW", "EXTREMELY_HIGH")},
        )


def test_spec_rejects_empty_precondition_list() -> None:
    with pytest.raises(ValueError, match="empty precondition list"):
        SignalSpec(
            signal_id="s",
            description="d",
            regime_preconditions={"vol_level": ()},
        )


def test_spec_rejects_scalar_not_list() -> None:
    with pytest.raises(ValueError, match="must be a list"):
        SignalSpec(
            signal_id="s",
            description="d",
            regime_preconditions={"vol_level": "LOW"},  # type: ignore[dict-item]
        )


def test_spec_accepts_all_valid_axes_at_once() -> None:
    spec = SignalSpec(
        signal_id="everything",
        description="all axes",
        regime_preconditions={
            "vol_level": ("LOW", "MID"),
            "term_structure": ("CONTANGO",),
            "trajectory": ("STABLE",),
            "trend": ("UP",),
            "state_semantic": ("LOW_VOL",),
        },
    )
    assert set(spec.regime_preconditions.keys()) == SUPPORTED_AXES


# -----------------------------------------------------------------------------
# evaluate_signal truth table
# -----------------------------------------------------------------------------


CALM_UP_ROW = {
    "vol_level": "LOW",
    "term_structure": "CONTANGO",
    "trajectory": "STABLE",
    "trend": "UP",
    "state_semantic": "LOW_VOL",
}


def test_evaluate_empty_preconditions_always_true() -> None:
    spec = SignalSpec(signal_id="s", description="d")
    assert evaluate_signal(spec, CALM_UP_ROW) is True


def test_evaluate_single_axis_match() -> None:
    spec = SignalSpec(
        signal_id="s",
        description="d",
        regime_preconditions={"vol_level": ("LOW",)},
    )
    assert evaluate_signal(spec, CALM_UP_ROW) is True
    assert evaluate_signal(spec, {**CALM_UP_ROW, "vol_level": "HIGH"}) is False


def test_evaluate_multi_axis_conjunction() -> None:
    spec = SignalSpec(
        signal_id="s",
        description="d",
        regime_preconditions={
            "vol_level": ("LOW", "MID"),
            "trend": ("UP",),
        },
    )
    assert evaluate_signal(spec, CALM_UP_ROW) is True
    assert evaluate_signal(spec, {**CALM_UP_ROW, "vol_level": "MID", "trend": "UP"}) is True
    # Any single mismatch kills eligibility.
    assert evaluate_signal(spec, {**CALM_UP_ROW, "trend": "DOWN"}) is False
    assert evaluate_signal(spec, {**CALM_UP_ROW, "vol_level": "STRESS"}) is False


def test_evaluate_missing_axis_raises() -> None:
    spec = SignalSpec(
        signal_id="s",
        description="d",
        regime_preconditions={"vol_level": ("LOW",)},
    )
    with pytest.raises(KeyError, match="missing axis 'vol_level'"):
        evaluate_signal(spec, {"term_structure": "CONTANGO"})


def test_evaluate_ignores_extra_keys() -> None:
    spec = SignalSpec(
        signal_id="s",
        description="d",
        regime_preconditions={"trend": ("UP",)},
    )
    assert evaluate_signal(spec, {**CALM_UP_ROW, "extra_key": "whatever"}) is True


# -----------------------------------------------------------------------------
# apply_signals frame variant
# -----------------------------------------------------------------------------


def _make_label_frame(rows: list[dict[str, str]]) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.date_range("2024-01-02", periods=len(rows), freq="B"))
    return pd.DataFrame(rows, index=idx)


def test_apply_signals_adds_bool_columns_and_list_column() -> None:
    frame = _make_label_frame(
        [
            {**CALM_UP_ROW, "label_type": "filtered"},
            {**CALM_UP_ROW, "label_type": "filtered", "trend": "DOWN"},
        ]
    )
    specs = [
        SignalSpec(
            signal_id="bullish",
            description="trend UP",
            regime_preconditions={"trend": ("UP",)},
        ),
        SignalSpec(
            signal_id="always_on",
            description="no gates",
        ),
    ]
    out = apply_signals(frame, specs)
    assert "signal_bullish" in out.columns
    assert "signal_always_on" in out.columns
    assert "regime_eligible_signals" in out.columns
    assert out["signal_bullish"].tolist() == [True, False]
    assert out["signal_always_on"].tolist() == [True, True]
    assert out["regime_eligible_signals"].iloc[0] == ["bullish", "always_on"]
    assert out["regime_eligible_signals"].iloc[1] == ["always_on"]


def test_apply_signals_requires_label_type_filtered_by_default() -> None:
    frame = _make_label_frame(
        [
            {**CALM_UP_ROW, "label_type": "filtered"},
            {**CALM_UP_ROW, "label_type": "smoothed"},
        ]
    )
    with pytest.raises(ValueError, match="label_type"):
        apply_signals(frame, [SignalSpec(signal_id="s", description="d")])


def test_apply_signals_bypass_gate_when_requested() -> None:
    frame = _make_label_frame(
        [
            {**CALM_UP_ROW, "label_type": "smoothed"},
        ]
    )
    out = apply_signals(
        frame,
        [SignalSpec(signal_id="s", description="d")],
        require_label_type_filtered=False,
    )
    assert out["signal_s"].tolist() == [True]


def test_apply_signals_raises_on_missing_label_type_column() -> None:
    frame = _make_label_frame([CALM_UP_ROW])
    with pytest.raises(KeyError, match="label_type"):
        apply_signals(frame, [SignalSpec(signal_id="s", description="d")])


def test_apply_signals_raises_on_missing_axis_column() -> None:
    # Frame lacks `trend`, but the spec gates on it.
    rows = [
        {
            "vol_level": "LOW",
            "term_structure": "CONTANGO",
            "trajectory": "STABLE",
            "state_semantic": "LOW_VOL",
            "label_type": "filtered",
        }
    ]
    frame = _make_label_frame(rows)
    spec = SignalSpec(
        signal_id="s",
        description="d",
        regime_preconditions={"trend": ("UP",)},
    )
    with pytest.raises(KeyError, match="missing columns"):
        apply_signals(frame, [spec])


def test_apply_signals_rejects_empty_spec_list() -> None:
    frame = _make_label_frame([{**CALM_UP_ROW, "label_type": "filtered"}])
    with pytest.raises(ValueError, match="at least one SignalSpec"):
        apply_signals(frame, [])


def test_apply_signals_rejects_duplicate_signal_ids() -> None:
    frame = _make_label_frame([{**CALM_UP_ROW, "label_type": "filtered"}])
    spec = SignalSpec(signal_id="dupe", description="d")
    with pytest.raises(ValueError, match="duplicate signal_id 'dupe'"):
        apply_signals(frame, [spec, spec])


def test_apply_signals_preserves_index_and_other_columns() -> None:
    frame = _make_label_frame(
        [
            {**CALM_UP_ROW, "label_type": "filtered", "extra": "keep_me"},
        ]
    )
    spec = SignalSpec(signal_id="s", description="d")
    out = apply_signals(frame, [spec])
    assert list(out.index) == list(frame.index)
    assert out["extra"].tolist() == ["keep_me"]


# -----------------------------------------------------------------------------
# load_signal_library (YAML + validation)
# -----------------------------------------------------------------------------


def test_load_library_roundtrip(tmp_path: Path) -> None:
    (tmp_path / "alpha.yaml").write_text(
        "signal_id: alpha\n"
        "description: test\n"
        "regime_preconditions:\n"
        "  vol_level: [LOW, MID]\n"
        "  trend: [UP]\n",
        encoding="utf-8",
    )
    (tmp_path / "beta.yaml").write_text(
        "signal_id: beta\ndescription: always\ncalibration_status: testing\n",
        encoding="utf-8",
    )
    specs = load_signal_library(tmp_path)
    ids = [s.signal_id for s in specs]
    assert ids == ["alpha", "beta"]  # lexicographic filename order
    alpha = specs[0]
    assert alpha.regime_preconditions == {
        "vol_level": ("LOW", "MID"),
        "trend": ("UP",),
    }
    assert specs[1].calibration_status == "testing"
    assert specs[1].regime_preconditions == {}


def test_load_library_rejects_empty_dir(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"no \*.yaml files"):
        load_signal_library(tmp_path)


def test_load_library_rejects_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_signal_library(tmp_path / "does_not_exist")


def test_load_library_rejects_duplicate_ids(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("signal_id: dupe\ndescription: a\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("signal_id: dupe\ndescription: b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate signal_id 'dupe'"):
        load_signal_library(tmp_path)


def test_load_library_rejects_missing_required_key(tmp_path: Path) -> None:
    (tmp_path / "bad.yaml").write_text("signal_id: only_id\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required keys"):
        load_signal_library(tmp_path)


def test_load_library_rejects_unknown_axis(tmp_path: Path) -> None:
    (tmp_path / "bad.yaml").write_text(
        "signal_id: s\ndescription: d\nregime_preconditions:\n  nonsense: [X]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown axis"):
        load_signal_library(tmp_path)


def test_load_library_rejects_scalar_preconditions(tmp_path: Path) -> None:
    (tmp_path / "bad.yaml").write_text(
        "signal_id: s\ndescription: d\nregime_preconditions:\n  vol_level: LOW\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be a list"):
        load_signal_library(tmp_path)


def test_load_library_rejects_non_mapping_yaml(tmp_path: Path) -> None:
    (tmp_path / "bad.yaml").write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="top-level YAML must be a mapping"):
        load_signal_library(tmp_path)


# -----------------------------------------------------------------------------
# Shipped v0 signal library (config-as-test audit)
# -----------------------------------------------------------------------------


SHIPPED_LIBRARY = Path(__file__).resolve().parents[2] / "configs" / "signal_library"


def test_shipped_library_loads_cleanly() -> None:
    specs = load_signal_library(SHIPPED_LIBRARY)
    ids = sorted(s.signal_id for s in specs)
    assert ids == [
        "bull_call_spread_v1",
        "bull_put_spread_v1",
        "vrp_short_premium_v1",
    ]


def test_shipped_library_all_v0_uncalibrated() -> None:
    specs = load_signal_library(SHIPPED_LIBRARY)
    for s in specs:
        assert s.calibration_status == "structural_v0_uncalibrated", (
            f"{s.signal_id} must ship with calibration_status='structural_v0_uncalibrated' "
            "until Gate 4 calibration lands (D-008)."
        )


def test_shipped_library_only_references_allowed_axes_and_values() -> None:
    specs = load_signal_library(SHIPPED_LIBRARY)
    for spec in specs:
        for axis, values in spec.regime_preconditions.items():
            assert axis in AXIS_ALLOWED_VALUES
            for v in values:
                assert v in AXIS_ALLOWED_VALUES[axis], (
                    f"{spec.signal_id}: {axis} value {v!r} not in allowed set"
                )


def test_shipped_vrp_short_matches_spec_line_427_to_433() -> None:
    """Spec §9.1 lines 427-433 literally write out this signal. If this test
    breaks, either the YAML drifted or the spec got revised — revisit D-008.
    """
    specs = load_signal_library(SHIPPED_LIBRARY)
    vrp = next(s for s in specs if s.signal_id == "vrp_short_premium_v1")
    assert vrp.regime_preconditions["vol_level"] == ("LOW", "MID")
    assert vrp.regime_preconditions["term_structure"] == ("CONTANGO", "FLAT")
    assert vrp.regime_preconditions["trajectory"] == ("STABLE", "COMPRESSING")


def test_yaml_readable_with_safe_load() -> None:
    """Defensive: confirm no YAML file uses custom tags / unsafe features."""
    for path in SHIPPED_LIBRARY.glob("*.yaml"):
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        assert isinstance(raw, dict), f"{path} top level is not a dict"


# -----------------------------------------------------------------------------
# MappingProxyType wrapping invariant
# -----------------------------------------------------------------------------


def test_axis_allowed_values_is_immutable() -> None:
    assert isinstance(AXIS_ALLOWED_VALUES, MappingProxyType)
    with pytest.raises(TypeError):
        AXIS_ALLOWED_VALUES["new_axis"] = ("X",)  # type: ignore[index]
