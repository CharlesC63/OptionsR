"""Regime labeling pipeline (§5).

Produces the canonical per-session regime label frame that combines:

  - the HMM **filtered** posterior (P(state_T | obs_{1..T})), §4.3
  - the four deterministic tuple axes (§5.2)
  - `label_type="filtered"` stamp — no smoothed state ever reaches downstream
    consumers; smoothed posteriors are retrospective-only and are the single
    biggest lookahead-bias risk this codebase has (Gate 1, §7.1)

The pipeline is deliberately thin: it consumes a feature frame (built by
`FeaturePipeline` with `include_tuple_axes=True` and, optionally,
`include_gex=True`), a fitted `FittedHMM`, and returns a session-indexed
label frame suitable for `write_parquet`.

This is the *batch* pipeline. An online/streaming variant (single-session
append) will live separately under the Signal / Execution Context agents
once those ship; the math is the same \u2014 the batch frame is the source of
truth for backtests and the online pipeline's output must match the latest
row of the batch frame bit-for-bit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from optionsr.regime.axes import REQUIRED_FEATURES, derive_tuple_frame
from optionsr.regime.hmm import (
    OBS_COLS,
    OBS_COLS_WITH_GEX,
    FittedHMM,
    HMMSpec,
    RegimeHMM,
    build_observation_frame,
)
from optionsr.utils.logging import get_logger

log = get_logger(__name__)


# Invariant: filtered only. Any change here requires updating §7.1 Gate 1.
_LABEL_TYPE_FILTERED = "filtered"


@dataclass(frozen=True)
class RegimeLabelingSpec:
    """Configuration for the regime-labeling pipeline.

    The defaults match the short-window retrain (2024-01-02 \u2192 2026-04-17) and
    the spec's v0 observation vector. Adjust only when you know why.
    """

    # Whether the HMM uses the 3-dim GEX-augmented observation vector.
    # Must match how `fitted_hmm` was trained.
    include_gex: bool = False
    # Winsor quantile for the GEX channel when include_gex=True. Matches the
    # D-005 default (0.005 = 0.5% symmetric clip). Ignored when include_gex=False.
    gex_winsor_q: float | None = 0.005
    # Required feature columns beyond the base `spy_close` / `spy_rv_20d` that
    # `build_observation_frame` needs. These are enforced at run-time so a
    # missing tuple-axes column produces a clear error rather than silent NaN.
    required_tuple_columns: tuple[str, ...] = field(default_factory=lambda: REQUIRED_FEATURES)


class RegimeLabelingPipeline:
    """Batch labeling pipeline \u2014 HMM filtered posterior + tuple axes (\u00a75).

    Usage:

        fitted = RegimeHMM(HMMSpec(obs_cols=OBS_COLS)).fit(obs_frame)
        labels = RegimeLabelingPipeline(fitted).label(features)

    The output frame is indexed by session (DatetimeIndex) and has these
    columns in this order:

        # HMM columns (from `RegimeHMM.filtered_posterior`):
        p_state_0 ... p_state_{K-1}   # filtered posterior probabilities
        state_hmm                     # argmax HMM state (0..K-1)
        state_semantic                # LOW_VOL / MID_VOL / HIGH_VOL_STRESS
        confidence                    # max posterior probability
        label_type                    # constant string "filtered"

        # Tuple axes (from `derive_tuple_frame`):
        vol_level                     # LOW / MID / HIGH / STRESS
        term_structure                # CONTANGO / FLAT / BACKWARDATION
        trajectory                    # COMPRESSING / STABLE / EXPANDING
        trend                         # UP / SIDEWAYS / DOWN

        # Point-in-time inheritance from the feature frame:
        available_at                  # session-close UTC timestamp

    Rows present in `features` but missing either an HMM observation (e.g.
    first row of log_ret) or any required tuple column (warmup for the 252d
    percentile) are excluded from the output. This is intentional: a partial
    row is not a valid regime label. Downstream consumers can left-join if
    they need every session.
    """

    def __init__(
        self,
        fitted_hmm: FittedHMM,
        spec: RegimeLabelingSpec | None = None,
    ) -> None:
        self.fitted = fitted_hmm
        self.spec = spec or RegimeLabelingSpec()
        # Sanity check: spec's include_gex must match the fitted HMM's obs dim.
        expected_obs = OBS_COLS_WITH_GEX if self.spec.include_gex else OBS_COLS
        if tuple(self.fitted.obs_cols) != expected_obs:
            raise ValueError(
                f"fitted HMM obs_cols {self.fitted.obs_cols} do not match "
                f"spec.include_gex={self.spec.include_gex} (expected {expected_obs})"
            )

    def label(self, features: pd.DataFrame) -> pd.DataFrame:
        """Produce the per-session regime-label frame.

        `features` must carry all columns required by `build_observation_frame`
        (`spy_close`, `spy_rv_20d`, optionally `gex_ex_0dte`) plus all
        columns required by `derive_tuple_frame` (`REQUIRED_FEATURES`).
        """
        # 1. HMM observations and filtered posterior.
        obs = build_observation_frame(
            features,
            include_gex=self.spec.include_gex,
            gex_winsor_q=self.spec.gex_winsor_q,
        )
        rh = RegimeHMM(HMMSpec(seed=self.fitted.seed, obs_cols=self.fitted.obs_cols))
        post = rh.filtered_posterior(obs, self.fitted)
        # Defensive: the HMM stamps label_type itself; enforce "filtered" here
        # as the only valid value to catch any future code path that might
        # produce a smoothed label by mistake.
        if not (post["label_type"] == _LABEL_TYPE_FILTERED).all():
            raise RuntimeError(
                "RegimeLabelingPipeline invariant violated: non-filtered label "
                "reached the labeling pipeline. This is a \u00a77.1 Gate 1 failure."
            )

        # 2. Tuple axes from the feature frame.
        missing = [c for c in self.spec.required_tuple_columns if c not in features.columns]
        if missing:
            raise KeyError(f"RegimeLabelingPipeline: features missing tuple columns: {missing}")
        axes = derive_tuple_frame(features[list(self.spec.required_tuple_columns)])

        # 3. Inner-join on session index so rows with NaN on either side drop.
        #    (Left-join would carry warmup rows with None axes; that's a
        #    \"partial\" row and downstream consumers shouldn't see it.)
        labels = post.join(axes, how="inner").join(features[["available_at"]], how="inner")
        # Axes produce None values for any NaN warmup row; drop those too.
        axis_cols = ["vol_level", "term_structure", "trajectory", "trend"]
        before = len(labels)
        labels = labels.dropna(subset=axis_cols)
        dropped = before - len(labels)

        log.info(
            "regime_labels_built",
            rows=len(labels),
            dropped_warmup=dropped,
            start=str(labels.index.min().date()) if len(labels) else None,
            end=str(labels.index.max().date()) if len(labels) else None,
            include_gex=self.spec.include_gex,
            n_states=self.fitted.n_states,
        )
        return labels

    # ---------- Persistence ----------

    def write_parquet(self, labels: pd.DataFrame, out_dir: Path) -> Path:
        """Persist labels to ``out_dir/regime_labels_{start}_{end}.parquet``.

        Matches the feature-frame persistence convention so the two can live
        side-by-side in the processed-data tree.
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        start_str = labels.index.min().date().isoformat()
        end_str = labels.index.max().date().isoformat()
        path = out_dir / f"regime_labels_{start_str}_{end_str}.parquet"
        labels.to_parquet(path, engine="pyarrow", compression="zstd")
        log.info("wrote_regime_labels_parquet", path=str(path), rows=len(labels))
        return path
