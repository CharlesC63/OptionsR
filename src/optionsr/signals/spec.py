"""Signal library spec: YAML-driven regime-preconditions dict-match (§9.1).

Pure functions and a frozen dataclass. No I/O beyond YAML loading; no PnL; no
stratification. The module is the consumer surface that spec §9.1 writes out
verbatim::

    regime = redis.get("regime:current")
    if regime["tuple"]["vol_level"] == "STRESS":
        return []
    candidates = signal_library.evaluate(regime=regime, data=bar_data)

For v0, "evaluate" is a pure dict-match against the regime tuple. Per-signal
preconditions are loaded once from YAML and cached as frozen dataclass
instances.

Invariants (all raise loudly rather than silently pass/fail):

- Unknown axis keys in a YAML precondition raise `ValueError` at load time.
- Unknown enum values per axis raise `ValueError` at load time.
- Duplicate signal_ids in the library raise `ValueError` at load time.
- Label frames with `label_type != "filtered"` raise in `apply_signals`
  (Gate 1, spec §7.1). Smoothed posteriors are retrospective-only and must
  never condition live eligibility.
- Missing required label columns raise `KeyError`.

Per D-008, the `regime_preconditions` shipped with v0 are **structural
defaults** derived from spec intent, not calibrated from signal-conditional
Sharpe. Empirical re-derivation is a Gate 4 deliverable and requires an
options PnL backtester that does not exist yet.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pandas as pd
import yaml

# Canonical enum values. Single source of truth is
# `optionsr.regime.axes` (for tuple axes) and `optionsr.regime.hmm` (for
# `state_semantic`); the lists below are copied here so the signal loader can
# validate YAML without importing the whole regime package at config-load
# time. A unit test pins this copy against the upstream modules.
_VOL_LEVEL_VALUES: tuple[str, ...] = ("LOW", "MID", "HIGH", "STRESS")
_TERM_STRUCTURE_VALUES: tuple[str, ...] = ("CONTANGO", "FLAT", "BACKWARDATION")
_TRAJECTORY_VALUES: tuple[str, ...] = ("COMPRESSING", "STABLE", "EXPANDING")
_TREND_VALUES: tuple[str, ...] = ("UP", "DOWN", "SIDEWAYS")
_STATE_SEMANTIC_VALUES: tuple[str, ...] = ("LOW_VOL", "MID_VOL", "HIGH_VOL_STRESS")

# Allowed axis -> allowed values mapping, exposed publicly (read-only).
AXIS_ALLOWED_VALUES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "vol_level": _VOL_LEVEL_VALUES,
        "term_structure": _TERM_STRUCTURE_VALUES,
        "trajectory": _TRAJECTORY_VALUES,
        "trend": _TREND_VALUES,
        "state_semantic": _STATE_SEMANTIC_VALUES,
    }
)

# Axes a signal precondition may reference. state_semantic is included because
# spec §9.1's example gates on it (`if vol_level == "STRESS"`) but the broader
# filter surface is the full tuple + the HMM semantic label.
SUPPORTED_AXES: frozenset[str] = frozenset(AXIS_ALLOWED_VALUES.keys())

_LABEL_TYPE_REQUIRED: str = "filtered"


@dataclass(frozen=True)
class SignalSpec:
    """A single signal library entry (spec §9.1).

    Attributes
    ----------
    signal_id
        Globally-unique identifier; the column name for eligibility output.
    description
        Human-readable note. Not consumed programmatically.
    regime_preconditions
        Mapping from axis name (vol_level / term_structure / trajectory /
        trend / state_semantic) to a list of acceptable enum values. An axis
        omitted here means "no constraint on this axis". Per spec §9.1, this
        is the entire gating surface — no threshold math, no engine flags.
    calibration_status
        Free-text tag. `structural_v0_uncalibrated` is the v0 default; flips to
        `gate4_calibrated` once signal-conditional Sharpe re-derivation lands
        (D-008 follow-up).
    """

    signal_id: str
    description: str
    regime_preconditions: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    calibration_status: str = "structural_v0_uncalibrated"

    def __post_init__(self) -> None:
        if not self.signal_id or not isinstance(self.signal_id, str):
            raise ValueError(f"signal_id must be a non-empty string; got {self.signal_id!r}")
        for axis, values in self.regime_preconditions.items():
            if axis not in SUPPORTED_AXES:
                raise ValueError(
                    f"signal {self.signal_id!r}: unknown axis {axis!r}; expected one of "
                    f"{sorted(SUPPORTED_AXES)}"
                )
            if not isinstance(values, (tuple, list)):
                raise ValueError(
                    f"signal {self.signal_id!r}: axis {axis!r} preconditions must be a list; "
                    f"got {type(values).__name__}"
                )
            if len(values) == 0:
                raise ValueError(
                    f"signal {self.signal_id!r}: axis {axis!r} has an empty precondition list. "
                    "Omit the axis entirely to mean 'no constraint'; an empty list is ambiguous."
                )
            allowed = AXIS_ALLOWED_VALUES[axis]
            bad = [v for v in values if v not in allowed]
            if bad:
                raise ValueError(
                    f"signal {self.signal_id!r}: axis {axis!r} has unknown values {bad!r}; "
                    f"allowed values are {list(allowed)}"
                )


def _load_single_yaml(path: Path) -> SignalSpec:
    """Parse and validate one signal YAML into a `SignalSpec`."""
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path}: top-level YAML must be a mapping, got {type(raw).__name__}")
    required = {"signal_id", "description"}
    missing = required - set(raw.keys())
    if missing:
        raise ValueError(f"{path}: missing required keys {sorted(missing)}")

    preconds_raw = raw.get("regime_preconditions", {}) or {}
    if not isinstance(preconds_raw, Mapping):
        raise ValueError(
            f"{path}: regime_preconditions must be a mapping, got {type(preconds_raw).__name__}"
        )
    preconds: dict[str, tuple[str, ...]] = {}
    for axis, values in preconds_raw.items():
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            raise ValueError(
                f"{path}: regime_preconditions[{axis!r}] must be a list; "
                f"got {type(values).__name__}"
            )
        preconds[str(axis)] = tuple(str(v) for v in values)

    return SignalSpec(
        signal_id=str(raw["signal_id"]),
        description=str(raw["description"]),
        regime_preconditions=MappingProxyType(preconds),
        calibration_status=str(raw.get("calibration_status", "structural_v0_uncalibrated")),
    )


def load_signal_library(library_dir: Path) -> list[SignalSpec]:
    """Load every `*.yaml` under `library_dir` into a list of `SignalSpec`.

    Ordering is lexicographic on filename so the output is deterministic.
    Raises `ValueError` on duplicate `signal_id`.
    """
    if not library_dir.is_dir():
        raise FileNotFoundError(f"signal library dir not found: {library_dir}")
    yaml_paths = sorted(library_dir.glob("*.yaml"))
    if not yaml_paths:
        raise ValueError(f"signal library dir contains no *.yaml files: {library_dir}")

    specs: list[SignalSpec] = []
    seen: set[str] = set()
    for path in yaml_paths:
        spec = _load_single_yaml(path)
        if spec.signal_id in seen:
            raise ValueError(
                f"duplicate signal_id {spec.signal_id!r} encountered while loading {path}"
            )
        seen.add(spec.signal_id)
        specs.append(spec)
    return specs


def evaluate_signal(spec: SignalSpec, regime_row: Mapping[str, Any]) -> bool:
    """Return True iff every axis precondition matches the given regime row.

    Parameters
    ----------
    spec
        A validated `SignalSpec`.
    regime_row
        Mapping (or `pd.Series`) with the tuple axes + `state_semantic`.
        Only keys referenced by `spec.regime_preconditions` are inspected;
        other keys pass through untouched.

    A missing key raises `KeyError`; this is deliberate — if the label frame
    doesn't carry an axis the signal gates on, the signal can't be evaluated
    and silently returning False would mask the schema drift.
    """
    for axis, allowed_values in spec.regime_preconditions.items():
        if axis not in regime_row:
            raise KeyError(
                f"signal {spec.signal_id!r}: regime row missing axis {axis!r}; "
                f"available keys: {sorted(regime_row.keys())}"
            )
        value = regime_row[axis]
        if value not in allowed_values:
            return False
    return True


def apply_signals(
    labels: pd.DataFrame,
    specs: Iterable[SignalSpec],
    *,
    require_label_type_filtered: bool = True,
) -> pd.DataFrame:
    """Append one boolean column per signal + a list column of eligible IDs.

    Parameters
    ----------
    labels
        Regime label frame (from `optionsr.regime.labeling`). Must contain
        every axis referenced by any spec in `specs`, plus `label_type`
        (unless `require_label_type_filtered=False`).
    specs
        Iterable of validated `SignalSpec` instances. Column names on the
        output are `signal_{signal_id}` for the bool columns.
    require_label_type_filtered
        When True (default, and required by spec §7.1 Gate 1), any row with
        `label_type != "filtered"` raises `ValueError`. Set False only for
        unit tests inspecting the bypass path.

    Returns
    -------
    DataFrame with the same index and all original columns, plus:
      - `signal_{signal_id}` : bool per spec, one column per input spec
      - `regime_eligible_signals` : list[str] of signal_ids eligible this row
    """
    specs_list = list(specs)
    if not specs_list:
        raise ValueError("apply_signals requires at least one SignalSpec")

    ids_seen: set[str] = set()
    for spec in specs_list:
        if spec.signal_id in ids_seen:
            raise ValueError(f"apply_signals: duplicate signal_id {spec.signal_id!r}")
        ids_seen.add(spec.signal_id)

    if require_label_type_filtered:
        if "label_type" not in labels.columns:
            raise KeyError(
                "apply_signals: input frame missing 'label_type' column; "
                "required by spec §7.1 Gate 1 (filtered-only)"
            )
        bad_mask = labels["label_type"].astype(str) != _LABEL_TYPE_REQUIRED
        if bool(bad_mask.any()):
            n_bad = int(bad_mask.sum())
            first_bad = labels.index[bad_mask][0]
            raise ValueError(
                f"apply_signals: {n_bad} rows have label_type != "
                f"{_LABEL_TYPE_REQUIRED!r} (first: index={first_bad}). "
                "Gate 1 (§7.1) forbids smoothed posteriors from reaching downstream consumers."
            )

    # Pre-check that every axis referenced by any spec is present on the
    # frame. Fail up front rather than partway through a large apply.
    referenced_axes: set[str] = set()
    for spec in specs_list:
        referenced_axes.update(spec.regime_preconditions.keys())
    missing_cols = referenced_axes - set(labels.columns)
    if missing_cols:
        raise KeyError(
            f"apply_signals: label frame missing columns {sorted(missing_cols)}; "
            f"present columns: {list(labels.columns)}"
        )

    out = labels.copy()
    eligibility_matrix: dict[str, pd.Series] = {}
    for spec in specs_list:
        col = f"signal_{spec.signal_id}"
        if spec.regime_preconditions:
            # Vectorized: AND across each axis's isin() result.
            mask = pd.Series(True, index=out.index)
            for axis, allowed_values in spec.regime_preconditions.items():
                mask &= out[axis].isin(list(allowed_values))
        else:
            # No preconditions -> always eligible.
            mask = pd.Series(True, index=out.index)
        eligibility_matrix[col] = mask.astype(bool)
        out[col] = eligibility_matrix[col].to_numpy()

    # Per-row list of eligible signal_ids (stable, lexicographic on the ordering
    # passed in via `specs`).
    def _row_eligibility_ids(row_index: int) -> list[str]:
        return [
            spec.signal_id
            for spec in specs_list
            if bool(eligibility_matrix[f"signal_{spec.signal_id}"].iloc[row_index])
        ]

    out["regime_eligible_signals"] = [_row_eligibility_ids(i) for i in range(len(out))]
    return out
