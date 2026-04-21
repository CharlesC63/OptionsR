"""HMM x GEX retrain -- short-window (2024-01 -> 2026-04).

Builds a 3-dim feature frame with tuple axes + GEX, fits a 3-dim HMM
with the GEX observation channel, and compares against a 2-dim baseline
fit on the same window.

Outputs
-------
- data/optionsr/features/features_{start}_{end}.parquet   (features)
- models/hmm_2024-2026_2dim.pkl                            (2-dim baseline)
- models/hmm_2024-2026_3dim_gex.pkl                        (3-dim GEX-augmented)
- reports/hmm_gex_retrain_v0.5/metrics.json                (summary metrics)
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
from optionsr.regime.hmm import (
    OBS_COLS,
    OBS_COLS_WITH_GEX,
    FittedHMM,
    HMMSpec,
    RegimeHMM,
    build_observation_frame,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("retrain")

START = date(2024, 1, 2)
END = date(2026, 4, 17)

ROOT = Path("/home/user/workspace/OptionsR")
FEATURES_DIR = ROOT / "data" / "optionsr" / "features"
MODELS_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "hmm_gex_retrain_v0.5"


def _run_lengths(labels: pd.Series) -> np.ndarray:
    arr = labels.to_numpy()
    if len(arr) == 0:
        return np.array([], dtype=int)
    change = np.concatenate(([True], arr[1:] != arr[:-1]))
    starts = np.flatnonzero(change)
    ends = np.concatenate((starts[1:], [len(arr)]))
    return ends - starts


def _persistence_stats(labels: pd.Series) -> dict[str, float]:
    runs = _run_lengths(labels)
    return {
        "n_runs": float(len(runs)),
        "median_run": float(np.median(runs)) if len(runs) else float("nan"),
        "p90_run": float(np.percentile(runs, 90)) if len(runs) else float("nan"),
        "min_run": float(runs.min()) if len(runs) else float("nan"),
        "max_run": float(runs.max()) if len(runs) else float("nan"),
        "mean_run": float(runs.mean()) if len(runs) else float("nan"),
    }


def _one_bar_gate(rh: RegimeHMM, fitted: FittedHMM, obs: pd.DataFrame) -> dict[str, float]:
    """Shift obs by 1 row and check row-local equivalence of hard labels."""
    post_full = rh.filtered_posterior(obs, fitted)
    shifted_labels = post_full["state_hmm"].shift(1).dropna()
    obs_shift = obs.shift(1).dropna()
    post_on_shift = rh.filtered_posterior(obs_shift, fitted)
    common = shifted_labels.index.intersection(post_on_shift.index)
    if len(common) == 0:
        return {"common_rows": 0.0, "agreement_rate": float("nan")}
    a = shifted_labels.loc[common]
    b = post_on_shift.loc[common, "state_hmm"]
    agree = float((a.to_numpy() == b.to_numpy()).mean())
    return {"common_rows": float(len(common)), "agreement_rate": agree}


def main() -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Build feature frame with tuple axes (for spy_rv_20d) + GEX.
    log.info("building feature frame %s -> %s with GEX", START, END)
    t0 = time.time()
    spec = FeatureFrameSpec(
        start=START,
        end=END,
        include_tuple_axes=True,
        include_gex=True,
    )
    # FeaturePipeline accepts clients; constructed internally from env.
    with FeaturePipeline(spec=spec) as pipeline:
        features = pipeline.build()
        log.info(
            "features built: %d rows x %d cols in %.1fs",
            len(features),
            len(features.columns),
            time.time() - t0,
        )
        features_path = pipeline.write_parquet(features, FEATURES_DIR)
    log.info("features -> %s", features_path)

    # 2) Build both observation frames on the same feature window.
    obs_2dim = build_observation_frame(features, include_gex=False)
    obs_3dim = build_observation_frame(features, include_gex=True)
    log.info("obs_2dim=%d rows, obs_3dim=%d rows", len(obs_2dim), len(obs_3dim))

    # Align 2-dim to 3-dim index so fits are comparable on identical sessions.
    common_idx = obs_2dim.index.intersection(obs_3dim.index)
    obs_2dim_c = obs_2dim.loc[common_idx]
    obs_3dim_c = obs_3dim.loc[common_idx]
    log.info("aligned obs frames on %d common sessions", len(common_idx))

    # 3) Fit 2-dim baseline.
    log.info("fitting 2-dim HMM (baseline)")
    rh2 = RegimeHMM(HMMSpec(seed=42, obs_cols=OBS_COLS))
    fit2 = rh2.fit(obs_2dim_c)
    fit2.save(MODELS_DIR / "hmm_2024-2026_2dim.pkl")

    # 4) Fit 3-dim GEX-augmented.
    log.info("fitting 3-dim HMM (+ GEX)")
    rh3 = RegimeHMM(HMMSpec(seed=42, obs_cols=OBS_COLS_WITH_GEX))
    fit3 = rh3.fit(obs_3dim_c)
    fit3.save(MODELS_DIR / "hmm_2024-2026_3dim_gex.pkl")

    # 5) Filtered posteriors, persistence, one-bar gate.
    post2 = rh2.filtered_posterior(obs_2dim_c, fit2)
    post3 = rh3.filtered_posterior(obs_3dim_c, fit3)

    metrics: dict[str, Any] = {
        "window": {"start": str(START), "end": str(END), "rows": len(common_idx)},
        "features_parquet": str(features_path),
        "two_dim": {
            "stay_probs": np.exp(np.diag(fit2.log_transition)).round(4).tolist(),
            "means": fit2.means.round(4).tolist(),
            "semantic": fit2.semantic_mapping(),
            "persistence": _persistence_stats(post2["state_hmm"]),
            "one_bar_gate": _one_bar_gate(rh2, fit2, obs_2dim_c),
        },
        "three_dim_gex": {
            "stay_probs": np.exp(np.diag(fit3.log_transition)).round(4).tolist(),
            "means": fit3.means.round(4).tolist(),
            "semantic": fit3.semantic_mapping(),
            "persistence": _persistence_stats(post3["state_hmm"]),
            "one_bar_gate": _one_bar_gate(rh3, fit3, obs_3dim_c),
        },
    }

    # 6) Label agreement between 2-dim and 3-dim on common sessions.
    sem2 = post2["state_semantic"].astype(str)
    sem3 = post3["state_semantic"].astype(str)
    agree_semantic = float((sem2.to_numpy() == sem3.to_numpy()).mean())
    metrics["label_agreement_semantic_2v3"] = agree_semantic

    report_path = REPORT_DIR / "metrics.json"
    report_path.write_text(json.dumps(metrics, indent=2, default=str))
    log.info("metrics -> %s", report_path)

    # Also dump the per-session labels for the writeup.
    combined = pd.DataFrame(
        {
            "state_hmm_2dim": post2["state_hmm"].values,
            "state_semantic_2dim": post2["state_semantic"].values,
            "state_hmm_3dim": post3["state_hmm"].values,
            "state_semantic_3dim": post3["state_semantic"].values,
        },
        index=common_idx,
    )
    combined.to_parquet(REPORT_DIR / "labels.parquet", compression="zstd")
    log.info("labels -> %s", REPORT_DIR / "labels.parquet")

    log.info("DONE")
    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
