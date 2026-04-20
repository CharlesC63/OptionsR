"""Gate 1 — filtered-only enforcement for the HMM (spec §7.1).

The governing rule (spec §4.3): **backtests may consume only the filtered
posterior**, never the smoothed one. Smoothed posteriors use future
observations (P(state_t | obs_{1:T})) and therefore leak lookahead.

A useful sanity check from §7.1 is that a regime-conditional signal scored
against *smoothed* states should outperform the same signal scored against
*filtered* states on retrospective data — because smoothing "knows" the
regime more accurately once the future is visible. If smoothed did NOT
outperform filtered, either (a) smoothing is broken, or (b) the filtered
posterior is actually using future data (the very bias we want to rule out).

This test therefore pins two things:

1. Both posteriors return a frame stamped with the right ``label_type``,
   and smoothed Sharpe > filtered Sharpe on a synthetic regime-conditional
   signal (Gate 1 sanity in the spec's sense).

2. The live-trading harness must only ever see ``label_type == "filtered"``.
   A thin assertion helper (``_assert_filtered_only``) models the contract
   that downstream signal builders should enforce; this test verifies the
   helper trips on smoothed frames.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optionsr.regime.hmm import (
    FittedHMM,
    HMMSpec,
    RegimeHMM,
)

# -------------------------------------------------------------------- helpers


def _assert_filtered_only(post: pd.DataFrame) -> None:
    """Backtest-side invariant: posterior frames entering a performance
    calculation must be filtered. Raises ``AssertionError`` otherwise."""
    labels = post["label_type"].unique()
    assert set(labels) == {"filtered"}, f"non-filtered posterior reached the backtest: {labels}"


def _sharpe(returns: pd.Series) -> float:
    r = returns.dropna()
    if r.std(ddof=0) == 0:
        return 0.0
    return float(np.sqrt(252) * r.mean() / r.std(ddof=0))


def _regime_conditional_signal(post: pd.DataFrame, obs: pd.DataFrame) -> pd.Series:
    """Retrospective regime classification score: for each row, how well
    did the posterior identify the *contemporaneous* regime on a
    regime-conditional payout? Position is long on LOW_VOL, flat on MID,
    short on HIGH_VOL_STRESS, applied to the same-bar return. Because
    returns are drawn from regime-conditional distributions with positive
    mean in LOW_VOL and negative in HIGH_VOL_STRESS, a more accurate
    state estimate yields a higher Sharpe. Smoothed posteriors see the
    future and therefore identify the current regime more accurately, so
    smoothed Sharpe should exceed filtered Sharpe — the Gate-1 sanity.
    """
    ret_same = obs["log_ret"]
    pos = post["state_semantic"].map({"LOW_VOL": 1.0, "MID_VOL": 0.0, "HIGH_VOL_STRESS": -1.0})
    return (pos * ret_same).dropna()


# -------------------------------------------------------------------- fixtures


def _regime_switching_data(n: int = 1500, seed: int = 7) -> pd.DataFrame:
    """3-regime Markov-chain data with clearly separated emissions so the
    HMM recovers something close to the true latent states."""
    rng = np.random.default_rng(seed)
    mus_ret = np.array([6e-4, 0.0, -8e-4])
    mus_logvol = np.array([-2.80, -2.30, -1.60])
    sigs_ret = np.array([0.004, 0.010, 0.030])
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


# ------------------------------------------------------------------ tests


def test_label_type_is_stamped_on_every_row(obs: pd.DataFrame, fitted: FittedHMM) -> None:
    rh = RegimeHMM(HMMSpec(seed=42))
    f = rh.filtered_posterior(obs, fitted)
    s = rh.smoothed_posterior(obs, fitted)
    assert (f["label_type"] == "filtered").all()
    assert (s["label_type"] == "smoothed").all()


def test_filtered_only_helper_blocks_smoothed(obs: pd.DataFrame, fitted: FittedHMM) -> None:
    """The contract helper must reject a smoothed frame and accept a
    filtered one — this is the downstream signal builder's tripwire."""
    rh = RegimeHMM(HMMSpec(seed=42))
    _assert_filtered_only(rh.filtered_posterior(obs, fitted))
    with pytest.raises(AssertionError, match="non-filtered posterior"):
        _assert_filtered_only(rh.smoothed_posterior(obs, fitted))


def test_filtered_only_helper_blocks_mixed_frame(obs: pd.DataFrame, fitted: FittedHMM) -> None:
    """If someone concatenates filtered and smoothed rows, the helper
    must still raise — we don't want partial leakage."""
    rh = RegimeHMM(HMMSpec(seed=42))
    f = rh.filtered_posterior(obs, fitted)
    s = rh.smoothed_posterior(obs, fitted)
    mixed = pd.concat([f.head(10), s.head(10)])
    with pytest.raises(AssertionError, match="non-filtered posterior"):
        _assert_filtered_only(mixed)


def test_smoothed_sharpe_exceeds_filtered_sharpe(obs: pd.DataFrame, fitted: FittedHMM) -> None:
    """Gate 1 sanity: on a synthetic regime-conditional signal, smoothed
    states (which see the future) must yield strictly higher Sharpe than
    filtered states. If they are equal or filtered wins, filtered is
    leaking lookahead or smoothing is degenerate."""
    rh = RegimeHMM(HMMSpec(seed=42))
    f_post = rh.filtered_posterior(obs, fitted)
    s_post = rh.smoothed_posterior(obs, fitted)

    sharpe_filt = _sharpe(_regime_conditional_signal(f_post, obs))
    sharpe_smooth = _sharpe(_regime_conditional_signal(s_post, obs))

    assert sharpe_smooth > sharpe_filt, (
        f"smoothed Sharpe ({sharpe_smooth:.3f}) should exceed filtered "
        f"Sharpe ({sharpe_filt:.3f}); if not, filtered is peeking at the "
        f"future or smoothing added no information."
    )
    # Sanity check: both Sharpes should be meaningfully positive — if
    # both are near zero we have no signal at all, and the ordering is
    # noise-level.
    assert sharpe_filt > 0.1, (
        f"filtered Sharpe is near zero ({sharpe_filt:.3f}); the synthetic"
        f" regime signal is broken, not a posterior-quality issue."
    )
