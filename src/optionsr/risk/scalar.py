"""Regime-aware Risk-Agent sizing scalar (spec §9.2).

Given a regime label row — `state_semantic` (LOW_VOL / MID_VOL / HIGH_VOL_STRESS)
and `confidence` (max filtered posterior, in [0, 1]) — returns a multiplier the
Risk Agent applies to its Kelly sizing output:

    risk_scalar = semantic_scalar[state_semantic] * confidence_scalar
    confidence_scalar = 0.5 + 0.5 * confidence          # bounded [0.5, 1.0]

v0 semantic multipliers per spec §9.2:

    LOW_VOL         -> 1.00
    MID_VOL         -> 0.85
    HIGH_VOL_STRESS -> 0.40

Per spec §0 line 12 these are a *calibration deliverable*, not a hardcoded
default. Pre-deploy, they must be re-derived from training-window
signal-conditional Sharpe per HMM state. For v0 we ship the spec defaults so
downstream consumers have a stable sizing primitive; re-derivation is a
config swap (see D-007).

This module is deliberately pure: no I/O, no logging, no dependency on the
label parquet layout beyond the two columns `state_semantic` and
`confidence`. The CLI wrapper (`optionsr.risk.scalar_cli`) handles parquet
I/O and column selection.

§9.5 ZNTH overlay predicates (`death_cross`, `vix_elevated`) are not
implemented here; they are deferred per D-007 pending spec clarification on
the EMA/SMA wording mismatch and the VIXY-proxy vs VIX-level threshold
discrepancy.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import pandas as pd

# Spec §9.2 v0 defaults. Immutable (MappingProxyType) so accidental mutation
# is caught, not silently propagated. Override via `RiskScalarSpec`.
DEFAULT_SEMANTIC_SCALAR: Mapping[str, float] = MappingProxyType(
    {
        "LOW_VOL": 1.00,
        "MID_VOL": 0.85,
        "HIGH_VOL_STRESS": 0.40,
    }
)

# The three semantic labels the labeling pipeline is allowed to produce.
# Any other value must surface as an error; silent defaulting would hide a
# schema drift in the label frame.
_REQUIRED_SEMANTIC_LABELS: frozenset[str] = frozenset(DEFAULT_SEMANTIC_SCALAR.keys())

# Confidence-scalar bounds per spec §9.2: `0.5 + 0.5 * confidence` maps [0,1]
# to [0.5, 1.0]. Kept as named constants so the CLI summary can report them.
CONFIDENCE_SCALAR_MIN: float = 0.5
CONFIDENCE_SCALAR_MAX: float = 1.0


@dataclass(frozen=True)
class RiskScalarSpec:
    """Configuration for the Risk-Agent scalar.

    Attributes
    ----------
    semantic_scalar
        Mapping from `state_semantic` to a per-state multiplier. Must contain
        exactly the three v0 labels (`LOW_VOL`, `MID_VOL`, `HIGH_VOL_STRESS`)
        — no more, no less. Values must be non-negative and finite.
    clip_confidence
        If True, clamps `confidence` to [0, 1] before computing the scalar.
        This is a defensive guard against floating-point drift in posterior
        probabilities (pomegranate softmax output can occasionally be
        `1.0 + 1e-9`). Off by default so drift surfaces as a test failure in
        upstream code, not a silent clip here.
    """

    semantic_scalar: Mapping[str, float] = field(default_factory=lambda: DEFAULT_SEMANTIC_SCALAR)
    clip_confidence: bool = False

    def __post_init__(self) -> None:
        keys = frozenset(self.semantic_scalar.keys())
        if keys != _REQUIRED_SEMANTIC_LABELS:
            missing = _REQUIRED_SEMANTIC_LABELS - keys
            extra = keys - _REQUIRED_SEMANTIC_LABELS
            raise ValueError(
                "RiskScalarSpec.semantic_scalar must contain exactly "
                f"{sorted(_REQUIRED_SEMANTIC_LABELS)}; missing={sorted(missing)}, "
                f"extra={sorted(extra)}"
            )
        for label, value in self.semantic_scalar.items():
            if not np.isfinite(value):
                raise ValueError(f"semantic_scalar[{label!r}] is non-finite: {value}")
            if value < 0:
                raise ValueError(f"semantic_scalar[{label!r}] is negative: {value}")


def compute_confidence_scalar(confidence: float, *, clip: bool = False) -> float:
    """Return `0.5 + 0.5 * confidence`, the §9.2 confidence multiplier.

    Parameters
    ----------
    confidence
        Max filtered posterior probability. Must be in [0, 1] unless `clip=True`.
    clip
        If True, clamp inputs outside [0, 1] to the nearest bound before applying.
        If False (default), raise `ValueError` on out-of-range inputs so a drift
        in upstream posterior math surfaces loudly.
    """
    if not np.isfinite(confidence):
        raise ValueError(f"confidence is non-finite: {confidence}")
    if clip:
        confidence = float(np.clip(confidence, 0.0, 1.0))
    elif confidence < 0.0 or confidence > 1.0:
        raise ValueError(f"confidence={confidence} is outside [0, 1]")
    return CONFIDENCE_SCALAR_MIN + (CONFIDENCE_SCALAR_MAX - CONFIDENCE_SCALAR_MIN) * confidence


def compute_scalar(
    state_semantic: str,
    confidence: float,
    spec: RiskScalarSpec | None = None,
) -> float:
    """Return the §9.2 sizing scalar for a single label row.

    Parameters
    ----------
    state_semantic
        One of `LOW_VOL` / `MID_VOL` / `HIGH_VOL_STRESS`. Any other value raises
        `KeyError` to prevent silent mis-sizing on schema drift.
    confidence
        Max filtered posterior probability (in [0, 1]).
    spec
        Optional override of the v0 defaults. None → `RiskScalarSpec()`.

    Returns
    -------
    risk_scalar = semantic_scalar[state_semantic] * (0.5 + 0.5 * confidence)

    For the v0 defaults, the result is in [0.40 * 0.5, 1.00 * 1.0] = [0.20, 1.00].
    """
    cfg = spec or RiskScalarSpec()
    if state_semantic not in cfg.semantic_scalar:
        raise KeyError(
            f"unknown state_semantic={state_semantic!r}; expected one of "
            f"{sorted(cfg.semantic_scalar.keys())}"
        )
    semantic_mult = cfg.semantic_scalar[state_semantic]
    conf_mult = compute_confidence_scalar(confidence, clip=cfg.clip_confidence)
    return float(semantic_mult * conf_mult)


def apply_scalar(
    labels: pd.DataFrame,
    spec: RiskScalarSpec | None = None,
) -> pd.DataFrame:
    """Append `semantic_scalar`, `confidence_scalar`, `risk_scalar` columns.

    Parameters
    ----------
    labels
        A regime-label frame from `RegimeLabelingPipeline.label` (or loaded from
        the parquet it writes). Must contain `state_semantic` and `confidence`
        columns; any other columns pass through unchanged.
    spec
        Optional override of the v0 defaults.

    Returns
    -------
    DataFrame with the same index and all original columns, plus three new
    columns at the end:
      - `semantic_scalar`   -> per-row per-state multiplier
      - `confidence_scalar` -> 0.5 + 0.5 * confidence (bounded [0.5, 1.0])
      - `risk_scalar`       -> product of the two

    Raises if any row has an unknown `state_semantic` or an out-of-range
    `confidence` (with `spec.clip_confidence=False`).
    """
    for required_col in ("state_semantic", "confidence"):
        if required_col not in labels.columns:
            raise KeyError(f"apply_scalar: input frame missing required column {required_col!r}")

    cfg = spec or RiskScalarSpec()

    # Validate state_semantic values up front so we fail loudly, not per-row.
    unknown = set(labels["state_semantic"].unique()) - set(cfg.semantic_scalar.keys())
    if unknown:
        raise KeyError(
            f"apply_scalar: unknown state_semantic values {sorted(unknown)}; "
            f"expected subset of {sorted(cfg.semantic_scalar.keys())}"
        )

    # Vectorized: map state -> semantic_scalar, then do the arithmetic.
    semantic = labels["state_semantic"].map(cfg.semantic_scalar).astype(float)

    conf = labels["confidence"].astype(float)
    if cfg.clip_confidence:
        conf = conf.clip(lower=0.0, upper=1.0)
    else:
        if (conf < 0).any() or (conf > 1).any():
            bad = conf[(conf < 0) | (conf > 1)]
            raise ValueError(
                f"apply_scalar: confidence out of [0, 1] in {len(bad)} rows "
                f"(first: index={bad.index[0]}, value={bad.iloc[0]})"
            )
    conf_scalar = CONFIDENCE_SCALAR_MIN + (CONFIDENCE_SCALAR_MAX - CONFIDENCE_SCALAR_MIN) * conf

    out = labels.copy()
    out["semantic_scalar"] = semantic.to_numpy()
    out["confidence_scalar"] = conf_scalar.to_numpy()
    out["risk_scalar"] = (semantic * conf_scalar).to_numpy()
    return out
