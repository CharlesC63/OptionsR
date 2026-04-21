"""Signal library — regime-conditional signal eligibility (spec §9.1).

The Signal Research Agent consumes the canonical regime-label frame produced by
`optionsr.regime.labeling` and emits, per session, a boolean eligibility vector
over the configured signal library. v0 ships only the structural wiring:
dict-match of each signal's `regime_preconditions` against the label tuple. No
PnL, no stratification, no empirical calibration. See D-008 for scope.

Signal library entries are YAML files under `configs/signal_library/` with the
shape::

    signal_id: vrp_short_premium_v1
    description: "..."
    regime_preconditions:
      vol_level: [LOW, MID]
      term_structure: [CONTANGO, FLAT]
      trajectory: [STABLE, COMPRESSING]
    calibration_status: structural_v0_uncalibrated

Any axis omitted from `regime_preconditions` is treated as "no constraint"
(all values allowed). Unknown axis keys or unknown enum values raise at load
time so schema drift surfaces loudly.
"""

from optionsr.signals.spec import (
    AXIS_ALLOWED_VALUES,
    SUPPORTED_AXES,
    SignalSpec,
    apply_signals,
    evaluate_signal,
    load_signal_library,
)

__all__ = [
    "AXIS_ALLOWED_VALUES",
    "SUPPORTED_AXES",
    "SignalSpec",
    "apply_signals",
    "evaluate_signal",
    "load_signal_library",
]
