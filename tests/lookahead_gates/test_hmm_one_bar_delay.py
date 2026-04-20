"""Gate 2 — one-bar delay for HMM features (spec §7.2).

If we delay every HMM observation by one session before calling the
filtered posterior, the classifier's output must:

1. **Still be row-local** — classifying the shifted frame must be
   equivalent to classifying the original and shifting the labels. This
   is the mechanical form of "no lookahead". The HMM's forward algorithm
   is inherently row-local because it recurses on ``alpha_t`` from
   ``alpha_{t-1}`` and ``obs_t``; this test pins that guarantee.

2. **Degrade gracefully, not catastrophically** — classifying the
   shifted frame and comparing the resulting hard labels to the
   originally-shifted labels should agree on the vast majority of rows.
   Any mass disagreement would indicate the filter is secretly using
   future observations (e.g., via a bad smoothing path wired in by
   mistake).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optionsr.regime.hmm import FittedHMM, HMMSpec, RegimeHMM


def _regime_switching_data(n: int = 1500, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mus_ret = np.array([5e-4, 0.0, -5e-4])
    mus_logvol = np.array([-2.80, -2.30, -1.60])
    sigs_ret = np.array([0.004, 0.010, 0.025])
    sigs_logvol = np.array([0.07, 0.10, 0.15])
    trans = np.array([[0.97, 0.02, 0.01], [0.03, 0.94, 0.03], [0.01, 0.04, 0.95]])
    states = np.empty(n, dtype=int)
    states[0] = 0
    for t in range(1, n):
        states[t] = rng.choice(3, p=trans[states[t - 1]])
    ret = rng.normal(mus_ret[states], sigs_ret[states])
    rv = rng.normal(mus_logvol[states], sigs_logvol[states])
    idx = pd.date_range("2014-01-02", periods=n, freq="B")
    return pd.DataFrame({"log_ret": ret, "rv_20d_log": rv}, index=idx)


@pytest.fixture(scope="module")
def obs() -> pd.DataFrame:
    return _regime_switching_data()


@pytest.fixture(scope="module")
def fitted(obs: pd.DataFrame) -> FittedHMM:
    return RegimeHMM(HMMSpec(seed=42)).fit(obs)


def test_filtered_posterior_is_row_local_under_shift(obs: pd.DataFrame, fitted: FittedHMM) -> None:
    """Path A: shift features by 1 session, classify. Path B: classify,
    then shift the labels. Both paths should produce the same hard
    labels on the common index (modulo the tiny tail/head where one
    path has NaN)."""
    rh = RegimeHMM(HMMSpec(seed=42))

    # Path A: shift features then classify. Drop the new NaN head row.
    shifted_obs = obs.shift(1).dropna()
    labels_from_shifted = rh.filtered_posterior(shifted_obs, fitted)

    # Path B: classify then shift labels
    labels_then_shifted = rh.filtered_posterior(obs, fitted).shift(1)

    common = labels_from_shifted.index.intersection(labels_then_shifted.index)
    left = labels_from_shifted.loc[common, "state_hmm"]
    right = labels_then_shifted.loc[common, "state_hmm"]

    mismatch = (left != right) & left.notna() & right.notna()
    # The forward algorithm on a shifted observation sequence is EXACTLY
    # equivalent to shifting the labels of the un-shifted sequence —
    # zero mismatches expected.
    assert int(mismatch.sum()) == 0, (
        f"filtered posterior is not row-local under one-bar delay: "
        f"{int(mismatch.sum())} mismatches out of {len(common)}"
    )


def test_truncation_does_not_change_past_labels(obs: pd.DataFrame, fitted: FittedHMM) -> None:
    """Classifying obs[:t] for various t must agree with the full-frame
    classification on every row ≤ t. If not, the filter is reading
    future rows (peek-ahead in the forward pass)."""
    rh = RegimeHMM(HMMSpec(seed=42))
    full = rh.filtered_posterior(obs, fitted)

    # Sample 8 cut-points spread across the series
    cut_positions = np.linspace(200, len(obs) - 1, 8, dtype=int)
    for pos in cut_positions:
        truncated = rh.filtered_posterior(obs.iloc[: pos + 1], fitted)
        common = truncated.index
        left = truncated.loc[common, "state_hmm"].to_numpy()
        right = full.loc[common, "state_hmm"].to_numpy()
        mismatch = int((left != right).sum())
        assert mismatch == 0, (
            f"truncating to t={pos} changed {mismatch}/{len(common)} "
            f"past labels — filtered posterior is peeking at future rows"
        )


def test_one_bar_delay_label_agreement_rate(obs: pd.DataFrame, fitted: FittedHMM) -> None:
    """Even without assuming point-by-point equivalence, the filtered
    labels produced from shifted features should agree with the
    un-shifted labels (shifted by 1) on ≥ 99% of rows. A catastrophic
    disagreement means the filter is not just using the observation
    sequence it was given."""
    rh = RegimeHMM(HMMSpec(seed=42))
    shifted_obs = obs.shift(1).dropna()
    labels_a = rh.filtered_posterior(shifted_obs, fitted)["state_hmm"]
    labels_b = rh.filtered_posterior(obs, fitted)["state_hmm"].shift(1)
    common = labels_a.index.intersection(labels_b.index)
    agreement = float((labels_a.loc[common] == labels_b.loc[common]).mean())
    assert agreement >= 0.99, (
        f"one-bar-delay agreement rate {agreement:.4f} < 0.99 — "
        f"filtered posterior varies beyond what shifting alone can cause"
    )
