"""Regime tuple axes — four deterministic labels derived from features (§5.2).

The spec defines four orthogonal axes that are stamped per session alongside
the HMM's volatility regime:

    (vol_level, term_structure, trajectory, trend)

Values, per §5.2:

| Axis            | States                                           |
|-----------------|--------------------------------------------------|
| vol_level       | LOW / MID / HIGH / STRESS                        |
| term_structure  | CONTANGO / FLAT / BACKWARDATION                  |
| trajectory      | COMPRESSING / STABLE / EXPANDING                 |
| trend           | UP / SIDEWAYS / DOWN                             |

Threshold defaults are LOCKED per spec §5.2 for v0 and documented in
`configs/regime.yaml`. Changing them requires a hypothesis-workflow
entry (§3.2.1 of the Redesign Plan) — see DECISIONS.md D-006.

Proxy note: the spec's `vix_pctile_252` uses VIX cash; we use VIXY-close
as a proxy (`vix_proxy_close`) because Polygon's Stocks tier blocks I:VIX.
Term structure is VIXY/VIXM ratio. Threshold bands may need recalibration
for the proxies — tracked in D-006 for future DECISION if warranted.

Two public entry points:

- `derive_tuple(features: pd.Series | Mapping) -> dict` — single-session
  convenience function matching the spec's Python snippet (§5.2). Used in
  tests and for online serving from a single row.

- `derive_tuple_frame(features: pd.DataFrame) -> pd.DataFrame` — vectorised
  frame-level version that returns a frame indexed identically to the input,
  with one column per axis. Used by the batch labeling pipeline.

Both return NaN / None when any required input is NaN (e.g., during the
252d warmup). Callers decide whether to drop or keep those rows.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

# -------- Threshold constants (locked per spec §5.2, v0) --------

# vol_level: percentile of 252-session trailing VIX proxy level.
VOL_LEVEL_STRESS_MIN = 0.90  # ≥ 0.90 → STRESS
VOL_LEVEL_HIGH_MIN = 0.60  # 0.60 ≤ p < 0.90 → HIGH
VOL_LEVEL_MID_MIN = 0.20  # 0.20 ≤ p < 0.60 → MID
# else LOW

# term_structure: VIXY/VIXM ratio (proxy for VIX/VIX3M or VX M1/M2).
TERM_CONTANGO_MAX = 0.97  # < 0.97 → CONTANGO
TERM_FLAT_MAX = 1.00  # 0.97 ≤ r < 1.00 → FLAT
# ≥ 1.00 → BACKWARDATION

# trajectory: tercile bin of Δ(RV_20d over 10d), trailing 252d distribution.
TRAJECTORY_BIN_COMPRESSING = 0
TRAJECTORY_BIN_STABLE = 1
TRAJECTORY_BIN_EXPANDING = 2

# -------- Required feature columns --------

REQUIRED_FEATURES: tuple[str, ...] = (
    "vix_proxy_pctile_252",  # percentile of VIXY close over trailing 252 sessions
    "vix_term_ratio",  # VIXY / VIXM (proxy for VIX M1/M2 ratio)
    "rv_trajectory_10d_tercile",  # tercile {0,1,2} of Δ(RV_20d) over 10 sessions
    "spy_ema20",
    "spy_ema50",
    "spy_ema20_slope",
)


def _derive_vol_level(vix_pctile: float) -> str | None:
    if vix_pctile is None or not np.isfinite(vix_pctile):
        return None
    if vix_pctile >= VOL_LEVEL_STRESS_MIN:
        return "STRESS"
    if vix_pctile >= VOL_LEVEL_HIGH_MIN:
        return "HIGH"
    if vix_pctile >= VOL_LEVEL_MID_MIN:
        return "MID"
    return "LOW"


def _derive_term_structure(term_ratio: float) -> str | None:
    if term_ratio is None or not np.isfinite(term_ratio):
        return None
    if term_ratio < TERM_CONTANGO_MAX:
        return "CONTANGO"
    if term_ratio < TERM_FLAT_MAX:
        return "FLAT"
    return "BACKWARDATION"


def _derive_trajectory(tercile: float) -> str | None:
    if tercile is None or not np.isfinite(tercile):
        return None
    # Accept float {0.0, 1.0, 2.0} from rolling_tercile (needs to be cast from
    # NaN-containing float64; the bin is still a small integer).
    bin_int = int(tercile)
    if bin_int == TRAJECTORY_BIN_COMPRESSING:
        return "COMPRESSING"
    if bin_int == TRAJECTORY_BIN_STABLE:
        return "STABLE"
    if bin_int == TRAJECTORY_BIN_EXPANDING:
        return "EXPANDING"
    raise ValueError(f"rv_trajectory_10d_tercile must be in {{0,1,2}}, got {tercile}")


def _derive_trend(ema20: float, ema50: float, slope: float) -> str | None:
    if any(v is None or not np.isfinite(v) for v in (ema20, ema50, slope)):
        return None
    ema_up = ema20 > ema50
    slope_up = slope > 0
    if ema_up and slope_up:
        return "UP"
    if (not ema_up) and (not slope_up):
        return "DOWN"
    return "SIDEWAYS"


def derive_tuple(features: Mapping[str, Any] | pd.Series) -> dict[str, str | None]:
    """Derive the four-axis tuple for a single session (spec §5.2 snippet).

    Accepts either a mapping or a single pandas row. Returns a dict with
    keys ``vol_level``, ``term_structure``, ``trajectory``, ``trend``. Any
    axis whose inputs are NaN returns ``None`` for that axis — callers
    handle the partial result.

    Raises ``KeyError`` if a required feature column is absent entirely.
    """
    # Fail fast for structurally missing columns (different from NaN values).
    missing = [c for c in REQUIRED_FEATURES if c not in features]
    if missing:
        raise KeyError(f"derive_tuple: missing required feature columns: {missing}")

    return {
        "vol_level": _derive_vol_level(float(features["vix_proxy_pctile_252"])),
        "term_structure": _derive_term_structure(float(features["vix_term_ratio"])),
        "trajectory": _derive_trajectory(float(features["rv_trajectory_10d_tercile"])),
        "trend": _derive_trend(
            float(features["spy_ema20"]),
            float(features["spy_ema50"]),
            float(features["spy_ema20_slope"]),
        ),
    }


def derive_tuple_frame(features: pd.DataFrame) -> pd.DataFrame:
    """Vectorised frame-level derivation of all four axes.

    Input: DataFrame indexed by session (pd.DatetimeIndex) with (at least)
    the columns in ``REQUIRED_FEATURES``. Missing values propagate as NaN
    and produce ``None`` in the corresponding axis output column.

    Returns a frame with the same index and columns:
        vol_level, term_structure, trajectory, trend

    All four columns are ``object`` dtype so they can hold string labels
    or ``None`` for warmup/NaN rows.
    """
    missing = [c for c in REQUIRED_FEATURES if c not in features.columns]
    if missing:
        raise KeyError(f"derive_tuple_frame: missing required feature columns: {missing}")

    out = pd.DataFrame(index=features.index)
    out["vol_level"] = [_derive_vol_level(v) for v in features["vix_proxy_pctile_252"].to_numpy()]
    out["term_structure"] = [
        _derive_term_structure(v) for v in features["vix_term_ratio"].to_numpy()
    ]
    out["trajectory"] = [
        _derive_trajectory(v) for v in features["rv_trajectory_10d_tercile"].to_numpy()
    ]
    # Zip the three trend inputs row-wise.
    trend_inputs = zip(
        features["spy_ema20"].to_numpy(),
        features["spy_ema50"].to_numpy(),
        features["spy_ema20_slope"].to_numpy(),
        strict=True,
    )
    out["trend"] = [_derive_trend(a, b, c) for a, b, c in trend_inputs]
    return out
