"""Gate 6 — regime persistence (spec §7.6).

**Median regime persistence ≥ 10 sessions, p90 ≥ 25 sessions.**

This mirrors the §4.2 requirement that the Baum-Welch fit produce high
per-state stay probabilities (~0.95) so regimes persist long enough to
be actionable. If the fit converges to a noisy, rapidly-switching
transition matrix, we don't have a regime classifier — we have noise.

We measure persistence on the filtered hard labels over the full
features window (2014-2024). A "run" is a maximal contiguous span of
identical ``state_hmm`` values. The test asserts:

- median run length ≥ 10 sessions,
- p90 run length ≥ 25 sessions.

This is a *real-data* test: it loads the features parquet built by
Track A (``features_2014-01-02_2024-12-31.parquet``) and skips if the
file is missing, so CI on a fresh checkout without the data artifact
won't red-fail.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optionsr.regime.hmm import (
    HMMSpec,
    RegimeHMM,
    build_observation_frame,
)

FEATURES_PATH = Path(
    "/home/user/workspace/data/optionsr/features/features_2014-01-02_2024-12-31.parquet"
)


def _run_lengths(labels: pd.Series) -> np.ndarray:
    """Return the lengths of maximal contiguous runs of identical labels."""
    arr = labels.to_numpy()
    if len(arr) == 0:
        return np.array([], dtype=int)
    # Run starts where label[i] != label[i-1]
    change = np.concatenate(([True], arr[1:] != arr[:-1]))
    starts = np.flatnonzero(change)
    ends = np.concatenate((starts[1:], [len(arr)]))
    return ends - starts


@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    if not FEATURES_PATH.exists():
        pytest.skip(
            f"features parquet missing at {FEATURES_PATH}; run the Track A pipeline to generate it"
        )
    return pd.read_parquet(FEATURES_PATH)


def test_run_lengths_helper_on_known_sequence() -> None:
    """Sanity check the helper itself before we rely on it below."""
    s = pd.Series([0, 0, 1, 1, 1, 0, 2, 2])
    assert list(_run_lengths(s)) == [2, 3, 1, 2]


def test_filtered_regime_persistence_meets_spec(
    features: pd.DataFrame,
) -> None:
    """Gate 6: median ≥ 10 sessions, p90 ≥ 25 sessions on the filtered
    posterior over the full 2014-2024 feature window. In-sample fit is
    used here — the in-sample/out-of-sample split is exercised by later
    tests; this one just verifies the transition matrix is sharp enough
    to persist."""
    obs = build_observation_frame(features)
    # In-sample fit on 2014-2023; evaluate persistence on the full frame
    # (2014-2024) so we get ~2700+ sessions of hard labels.
    train = obs.loc["2014":"2023"]
    rh = RegimeHMM(HMMSpec(seed=42))
    fitted = rh.fit(train)
    post = rh.filtered_posterior(obs, fitted)

    runs = _run_lengths(post["state_hmm"])
    median = float(np.median(runs))
    p90 = float(np.percentile(runs, 90))

    assert median >= 10, (
        f"median regime persistence {median:.1f} sessions < 10 "
        f"(Gate 6). Runs summary: n={len(runs)} min={runs.min()} "
        f"max={runs.max()} mean={runs.mean():.1f}"
    )
    assert p90 >= 25, (
        f"p90 regime persistence {p90:.1f} sessions < 25 (Gate 6). "
        f"Runs summary: n={len(runs)} min={runs.min()} max={runs.max()}"
    )


def test_filtered_regime_persistence_stable_across_seeds(
    features: pd.DataFrame,
) -> None:
    """Regime persistence shouldn't collapse under a different seed; if
    it does, the fit is fragile and Gate 6 is a fluke. We don't require
    *identical* runs (seeds shift the EM solution) but we do require
    both seeds to land inside the Gate-6 corridor."""
    obs = build_observation_frame(features)
    train = obs.loc["2014":"2023"]

    for seed in (42, 7, 2024):
        rh = RegimeHMM(HMMSpec(seed=seed))
        fitted = rh.fit(train)
        post = rh.filtered_posterior(obs, fitted)
        runs = _run_lengths(post["state_hmm"])
        median = float(np.median(runs))
        p90 = float(np.percentile(runs, 90))
        assert median >= 10, f"seed={seed}: median {median} < 10"
        assert p90 >= 25, f"seed={seed}: p90 {p90} < 25"
