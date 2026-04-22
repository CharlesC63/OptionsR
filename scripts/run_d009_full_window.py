"""D-009 full-window driver.

End-to-end run on the full 2018-01-02 -> 2026-04-17 window:

1. Build features with tuple axes + GEX (uses the cached per-session
   GEX parquets from the 2018+ backfill).
2. Fit a 3-dim HMM on the training window 2018-2024 (holdout: 2025+).
3. Run Gates D, 3, 5, 7 on the training pool.
4. Run Gates D, 3, 7 again on 2025 holdout; compare via Gate 8.
5. Write all gate reports and a summary JSON under reports/d009/.

This is a one-off driver; every primitive it uses is covered by unit
tests in tests/unit/test_{gates,refit,gates_cli,refit_cli}.py.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from optionsr.features.pipeline import FeatureFrameSpec, FeaturePipeline
from optionsr.regime.axes import derive_tuple_frame
from optionsr.regime.gates import (
    gate3_rolling_cpcv,
    gate5_parameter_stability,
    gate7_detection_lag,
    gate8_holdout_report,
    stay_prob_report,
)
from optionsr.regime.hmm import (
    OBS_COLS_WITH_GEX,
    HMMSpec,
    RegimeHMM,
    build_observation_frame,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("d009")

ROOT = Path("/home/user/workspace/OptionsR")
FEATURES_DIR = ROOT / "data" / "optionsr" / "features"
MODELS_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "d009"

START = date(2018, 1, 2)
END = date(2026, 4, 17)
TRAIN_END = date(2024, 12, 31)  # 2025+ is holdout


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str))
    log.info("wrote %s", path)


def main() -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Feature frame + observation frame
    # ------------------------------------------------------------------
    log.info("building features %s -> %s with tuple axes + GEX", START, END)
    t0 = time.time()
    spec = FeatureFrameSpec(start=START, end=END, include_tuple_axes=True, include_gex=True)
    with FeaturePipeline(spec=spec) as pipeline:
        features = pipeline.build()
        features_path = pipeline.write_parquet(features, FEATURES_DIR)
    log.info(
        "features: rows=%d cols=%d wall=%.1fs path=%s",
        len(features),
        len(features.columns),
        time.time() - t0,
        features_path,
    )

    obs = build_observation_frame(features, include_gex=True)
    log.info("obs (3-dim): rows=%d", len(obs))

    # Split train / holdout
    obs_train = obs.loc[obs.index <= pd.Timestamp(TRAIN_END)]
    obs_holdout = obs.loc[obs.index > pd.Timestamp(TRAIN_END)]
    log.info("train rows=%d holdout rows=%d", len(obs_train), len(obs_holdout))

    # ------------------------------------------------------------------
    # 2. Fit HMM on training pool
    # ------------------------------------------------------------------
    log.info("fitting 3-dim HMM on training pool")
    t0 = time.time()
    rh = RegimeHMM(HMMSpec(seed=42, obs_cols=OBS_COLS_WITH_GEX))
    fitted = rh.fit(obs_train)
    fit_path = MODELS_DIR / "hmm_2018-2024_3dim_gex.pkl"
    fitted.save(fit_path)
    stay_probs = np.exp(np.diag(fitted.log_transition))
    log.info(
        "fit: stay_probs=%s wall=%.1fs path=%s",
        [round(float(x), 4) for x in stay_probs.tolist()],
        time.time() - t0,
        fit_path,
    )

    axes_frame = derive_tuple_frame(features)

    # ------------------------------------------------------------------
    # 3. Gates on training pool
    # ------------------------------------------------------------------
    # -- Gate D
    sp_train = stay_prob_report(fitted)
    _write(REPORT_DIR / "gateD_stay_prob_train.json", sp_train)

    # -- Gate 3 (rolling CPCV)
    log.info("running Gate 3 rolling CPCV on train (this is the slow one)")
    t0 = time.time()

    def _hmm_cls(spec: HMMSpec) -> RegimeHMM:
        return RegimeHMM(spec)

    def _spec_cls(**kw: Any) -> HMMSpec:
        return HMMSpec(
            n_states=kw.get("n_states", 3),
            seed=42,
            obs_cols=OBS_COLS_WITH_GEX,
        )

    g3_train = gate3_rolling_cpcv(
        obs_train,
        hmm_cls=_hmm_cls,
        spec_cls=_spec_cls,
    )
    log.info(
        "Gate 3 train: pass_fraction=%.3f n_pass=%d/%d wall=%.1fs",
        g3_train["metrics"]["pass_fraction"],
        g3_train["metrics"]["n_pass"],
        g3_train["metrics"]["n_partitions"],
        time.time() - t0,
    )
    _write(REPORT_DIR / "gate3_cpcv_train.json", g3_train)

    # -- Gate 5 (parameter stability)
    log.info("running Gate 5 parameter stability (k in {2,3,4})")
    t0 = time.time()
    axes_train = axes_frame.reindex(obs_train.index)
    g5_train = gate5_parameter_stability(
        obs_train,
        axes_frame=axes_train,
        hmm_cls=_hmm_cls,
        spec_cls=_spec_cls,
    )
    log.info(
        "Gate 5 train: k3_best_or_tied=%s smooth_surface=%s wall=%.1fs",
        g5_train["metrics"]["k3_best_or_tied"],
        g5_train["metrics"]["smooth_surface"],
        time.time() - t0,
    )
    _write(REPORT_DIR / "gate5_param_stability_train.json", g5_train)

    # -- Gate 7 (detection lag)
    log.info("running Gate 7 detection lag on train")
    filt = rh.filtered_posterior(obs_train, fitted)["state_semantic"]
    smooth = rh.smoothed_posterior(obs_train, fitted)["state_semantic"]
    g7_train = gate7_detection_lag(filt, smooth)
    log.info(
        "Gate 7 train: n_transitions=%d median_lag=%s p90_lag=%s",
        g7_train["metrics"]["n_transitions"],
        g7_train["metrics"].get("median_lag"),
        g7_train["metrics"].get("p90_lag"),
    )
    _write(REPORT_DIR / "gate7_detection_lag_train.json", g7_train)

    # ------------------------------------------------------------------
    # 4. Gates on 2025 holdout + Gate 8 degradation
    # ------------------------------------------------------------------
    if len(obs_holdout) == 0:
        log.warning("no holdout rows in 2025+ -- skipping Gate 8")
    else:
        # Gate D on holdout uses the *training* fit's stay probs (they don't
        # change under inference); we just snapshot them.
        sp_hold = stay_prob_report(fitted)  # same object
        _write(REPORT_DIR / "gateD_stay_prob_holdout.json", sp_hold)

        # Gate 7 on holdout
        filt_h = rh.filtered_posterior(obs_holdout, fitted)["state_semantic"]
        smooth_h = rh.smoothed_posterior(obs_holdout, fitted)["state_semantic"]
        g7_hold = gate7_detection_lag(filt_h, smooth_h)
        _write(REPORT_DIR / "gate7_detection_lag_holdout.json", g7_hold)

        # Gate 8: degradation of Gate 7 p90_lag (lower is better)
        if (
            g7_train["metrics"].get("p90_lag") is not None
            and g7_hold["metrics"].get("p90_lag") is not None
        ):
            g8_lag = gate8_holdout_report(
                g7_train,
                g7_hold,
                metric_key="p90_lag",
                degradation_tolerance=3.0,
                direction="lower_is_better",
            )
            _write(REPORT_DIR / "gate8_lag_degradation.json", g8_lag)

    # ------------------------------------------------------------------
    # 5. Summary
    # ------------------------------------------------------------------
    summary = {
        "train_window": {"start": START.isoformat(), "end": TRAIN_END.isoformat()},
        "holdout_window": {
            "start": (TRAIN_END.replace(year=TRAIN_END.year + 1, month=1, day=1)).isoformat()
            if len(obs_holdout) > 0
            else None,
            "end": END.isoformat() if len(obs_holdout) > 0 else None,
        },
        "n_train": len(obs_train),
        "n_holdout": len(obs_holdout),
        "fit_path": str(fit_path),
        "stay_probs": [round(float(x), 4) for x in stay_probs.tolist()],
        "gateD_train_passed": bool(sp_train["passed"]),
        "gate3_train": {
            "passed": bool(g3_train["passed"]),
            "pass_fraction": g3_train["metrics"]["pass_fraction"],
            "n_pass": g3_train["metrics"]["n_pass"],
            "n_partitions": g3_train["metrics"]["n_partitions"],
        },
        "gate5_train": {
            "passed": bool(g5_train["passed"]),
            "k3_best_or_tied": bool(g5_train["metrics"]["k3_best_or_tied"]),
            "smooth_surface": bool(g5_train["metrics"]["smooth_surface"]),
        },
        "gate7_train": {
            "passed": bool(g7_train["passed"]),
            "n_transitions": g7_train["metrics"]["n_transitions"],
            "median_lag": g7_train["metrics"].get("median_lag"),
            "p90_lag": g7_train["metrics"].get("p90_lag"),
        },
    }
    _write(REPORT_DIR / "summary.json", summary)
    log.info("d009 full-window run complete")


if __name__ == "__main__":
    main()
