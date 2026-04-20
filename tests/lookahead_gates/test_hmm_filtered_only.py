"""Gate 1 — filtered-only enforcement for the HMM (spec §7.1).

The governing rule (spec §4.3): **backtests may consume only the filtered
posterior**, never the smoothed one. Smoothed posteriors use future
observations (P(state_t | obs_{1:T})) and therefore leak lookahead.

A useful sanity check from §7.1 is that a regime-posterior scored against
ground-truth latent states should be more accurate under *smoothed*
inference than under *filtered* inference on retrospective data — because
smoothing "knows" the regime more accurately once the future is visible.
If smoothed did NOT outperform filtered, either (a) smoothing is broken,
or (b) the filtered posterior is actually using future data (the very
bias we want to rule out).

This test therefore pins three things:

1. Both posteriors return a frame stamped with the right ``label_type``.

2. The live-trading harness must only ever see ``label_type == "filtered"``.
   A thin assertion helper (``_assert_filtered_only``) models the contract
   that downstream signal builders should enforce; this test verifies the
   helper trips on smoothed frames.

3. Smoothed hard-label accuracy against the true latent regimes is
   strictly higher than filtered hard-label accuracy — the substantive
   Gate-1 sanity check.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optionsr.regime.hmm import (
    SEMANTIC_LABELS,
    FittedHMM,
    HMMSpec,
    RegimeHMM,
)

# -------------------------------------------------------------------- helpers


def _assert_filtered_only(post: pd.DataFrame) -> None:
    """Backtest-side invariant: posterior frames entering a performance
    calculation must be filtered. Raises ``AssertionError`` otherwise."""
    labels = post["label_type"].unique()
    assert set(labels) == {"filtered"}, (
        f"non-filtered posterior reached the backtest: {labels}"
    )


def _posterior_accuracy(post: pd.DataFrame, true_state_labels: pd.Series) -> float:
    """Fraction of rows where the posterior's hard label matches the
    (retrospectively-known) true latent regime. Smoothed posteriors,
    which incorporate future observations, should score higher than
    filtered posteriors on windows near regime boundaries.
    """
    pred = post["state_semantic"].reindex(true_state_labels.index)
    return float((pred == true_state_labels).mean())


# -------------------------------------------------------------------- fixtures


def _regime_switching_data(
    n: int = 1500, seed: int = 7
) -> tuple[pd.DataFrame, pd.Series]:
    """3-regime Markov-chain data plus the generative true-state labels.

    Emission variances are deliberately wide so there is genuine
    ambiguity at regime boundaries for smoothing to resolve.
    """
    rng = np.random.default_rng(seed)
    mus_ret = np.array([6e-4, 0.0, -8e-4])
    mus_logvol = np.array([-2.80, -2.30, -1.60])
    sigs_ret = np.array([0.004, 0.010, 0.030])
    sigs_logvol = np.array([0.12, 0.15, 0.20])  # wide → ambiguous boundaries
    trans = np.array([[0.97, 0.02, 0.01], [0.03, 0.94, 0.03], [0.01, 0.04, 0.95]])
    states = np.empty(n, dtype=int)
    states[0] = 0
    for t in range(1, n):
        states[t] = rng.choice(3, p=trans[states[t - 1]])
    ret = rng.normal(mus_ret[states], sigs_ret[states])
    rv = rng.normal(mus_logvol[states], sigs_logvol[states])
    idx = pd.date_range("2014-01-02", periods=n, freq="B")
    obs = pd.DataFrame({"log_ret": ret, "rv_20d_log": rv}, index=idx)
    # mus_logvol is ascending → state k → SEMANTIC_LABELS[k]
    truth = pd.Series(
        [SEMANTIC_LABELS[s] for s in states], index=idx, name="true_state"
    )
    return obs, truth


@pytest.fixture(scope="module")
def obs_and_truth() -> tuple[pd.DataFrame, pd.Series]:
    return _regime_switching_data()


@pytest.fixture(scope="module")
def obs(obs_and_truth: tuple[pd.DataFrame, pd.Series]) -> pd.DataFrame:
    return obs_and_truth[0]


@pytest.fixture(scope="module")
def fitted(obs: pd.DataFrame) -> FittedHMM:
    return RegimeHMM(HMMSpec(seed=42)).fit(obs)


# -------------------------------------------------------------------- tests


def test_label_type_is_stamped_on_every_row(
    obs: pd.DataFrame, fitted: FittedHMM
) -> None:
    rh = RegimeHMM(HMMSpec(seed=42))
    f = rh.filtered_posterior(obs, fitted)
    s = rh.smoothed_posterior(obs, fitted)
    assert (f["label_type"] == "filtered").all()
    assert (s["label_type"] == "smoothed").all()


def test_filtered_only_helper_blocks_smoothed(
    obs: pd.DataFrame, fitted: FittedHMM
) -> None:
    """The contract helper must reject a smoothed frame and accept a
    filtered one — this is the downstream signal builder's tripwire."""
    rh = RegimeHMM(HMMSpec(seed=42))
    _assert_filtered_only(rh.filtered_posterior(obs, fitted))
    with pytest.raises(AssertionError, match="non-filtered posterior"):
        _assert_filtered_only(rh.smoothed_posterior(obs, fitted))


def test_filtered_only_helper_blocks_mixed_frame(
    obs: pd.DataFrame, fitted: FittedHMM
) -> None:
    """If someone concatenates filtered and smoothed rows, the helper
    must still raise — we don't want partial leakage."""
    rh = RegimeHMM(HMMSpec(seed=42))
    f = rh.filtered_posterior(obs, fitted)
    s = rh.smoothed_posterior(obs, fitted)
    mixed = pd.concat([f.head(10), s.head(10)])
    with pytest.raises(AssertionError, match="non-filtered posterior"):
        _assert_filtered_only(mixed)


def test_smoothed_accuracy_exceeds_filtered_accuracy(
    obs_and_truth: tuple[pd.DataFrame, pd.Series], fitted: FittedHMM
) -> None:
    """Gate 1 sanity (accuracy form): smoothed hard labels should match
    the ground-truth latent regime more often than filtered hard labels.

    Smoothing uses forward-backward and therefore has access to future
    observations; on ambiguous windows near regime boundaries it should
    resolve the correct state more reliably than the forward pass alone.

    If smoothed ≤ filtered we have either broken smoothing or a lookahead
    leak in the filter — both violate the posterior contract.
    """
    obs, truth = obs_and_truth
    rh = RegimeHMM(HMMSpec(seed=42))
    f_post = rh.filtered_posterior(obs, fitted)
    s_post = rh.smoothed_posterior(obs, fitted)

    # Align states on the FITTED model to the ground-truth latent
    # labels. The HMM's hidden-state IDs don't necessarily match the
    # generative process's integer IDs — but our semantic mapping via
    # rv_20d_log rank places them in comparable label space.
    acc_filt = _posterior_accuracy(f_post, truth)
    acc_smooth = _posterior_accuracy(s_post, truth)

    assert acc_smooth > acc_filt, (
        f"smoothed accuracy ({acc_smooth:.4f}) should exceed filtered "
        f"accuracy ({acc_filt:.4f}); if not, filtered is peeking at the "
        f"future or smoothing added no information."
    )
    # Both should beat random guessing (1/3) comfortably — otherwise the
    # fit itself failed on this synthetic data, and the ordering is
    # noise.
    assert acc_filt > 0.55, (
        f"filtered accuracy ({acc_filt:.4f}) near chance level (1/3); "
        f"the HMM did not recover the latent regimes on this synthetic "
        f"data, so the posterior contrast is not meaningful."
    )
