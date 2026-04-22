"""Unit tests for the 3-state Gaussian HMM regime classifier (§4 of the spec).

These tests pin the four invariants the spec calls out explicitly:

- **Fit reproducibility** — same seed, same data -> byte-identical params.
- **Filtered vs smoothed** — both succeed, share the frame schema, but diverge
  in at least one row (otherwise the smoothed path is a no-op).
- **State alignment** — :func:`align_states_to` permutes state indices to
  match a reference fit within a tight tolerance.
- **Semantic mapping** — states are ranked by ``mu[rv_20d_log]`` and mapped
  to ``LOW_VOL`` / ``MID_VOL`` / ``HIGH_VOL_STRESS`` deterministically.

A single synthetic regime-switching series (seeded RNG) drives every test
so failures point at HMM code, not at feature drift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optionsr.regime.hmm import (
    GEX_OBS_COL,
    GEX_Z_WINDOW_DEFAULT,
    OBS_COLS,
    OBS_COLS_WITH_GEX,
    SEMANTIC_LABELS,
    FittedHMM,
    HMMSpec,
    RegimeHMM,
    align_states_to,
    build_observation_frame,
)

# -------------------------------------------------------------------- fixtures


def _synthetic_regime_series(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    """Generate (log_ret, rv_20d_log) from a 3-state Markov chain.

    Regime means/variances are deliberately well-separated so the HMM has
    no trouble recovering three distinct clusters. Stay probabilities are
    ~0.97 to mimic the real SPY regime persistence the spec expects.
    """
    rng = np.random.default_rng(seed)
    mus_ret = np.array([5e-4, 2e-4, -5e-4])  # calm, neutral, stress
    mus_logvol = np.array([-2.80, -2.30, -1.70])  # LOW, MID, HIGH
    sigs_ret = np.array([0.005, 0.010, 0.025])
    sigs_logvol = np.array([0.08, 0.10, 0.15])

    trans = np.array(
        [
            [0.97, 0.025, 0.005],
            [0.03, 0.94, 0.03],
            [0.01, 0.04, 0.95],
        ]
    )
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
    return _synthetic_regime_series()


@pytest.fixture(scope="module")
def fitted(obs: pd.DataFrame) -> FittedHMM:
    return RegimeHMM(HMMSpec(seed=42)).fit(obs)


# ------------------------------------------------------------------ fit tests


def test_fit_is_reproducible_same_seed(obs: pd.DataFrame) -> None:
    """Two fits on identical data with the same seed produce identical
    parameters — the scientific bedrock of every downstream backtest."""
    f1 = RegimeHMM(HMMSpec(seed=42)).fit(obs)
    f2 = RegimeHMM(HMMSpec(seed=42)).fit(obs)

    assert np.allclose(f1.means, f2.means, atol=1e-6)
    assert np.allclose(f1.variances, f2.variances, atol=1e-6)
    assert np.allclose(f1.log_transition, f2.log_transition, atol=1e-6)
    assert np.allclose(f1.start_log_probs, f2.start_log_probs, atol=1e-6)


def test_fit_recovers_three_distinct_states(fitted: FittedHMM) -> None:
    """All pairwise mean-vector distances must be non-trivial — if two
    states collapse, the HMM degenerated and downstream features are
    meaningless."""
    mu = fitted.means
    for i in range(3):
        for j in range(i + 1, 3):
            dist = float(np.linalg.norm(mu[i] - mu[j]))
            assert dist > 0.05, f"states {i},{j} too close: ||Δμ||={dist:.3f}"


def test_fit_produces_at_least_one_persistent_state(fitted: FittedHMM) -> None:
    """A regime classifier that never settles into a persistent state is
    useless — its transition matrix is near-uniform and the "state" carries
    no information. Real SPY fits show at least one stay prob ≥ 0.94 and
    typically all three ≥ 0.94; on synthetic data with deterministic
    first-k init we only assert the weaker invariant (at least one strong
    state) so the test is not fragile to init quirks. The strict §4.2
    threshold is enforced in the persistence / Gate-6 test against real
    data."""
    stay = np.exp(np.diag(fitted.log_transition))
    assert (stay >= 0.90).any(), f"no persistent state found: stay_probs={stay}"


# --------------------------------------------------------- inference tests


def test_filtered_posterior_schema_and_index(obs: pd.DataFrame, fitted: FittedHMM) -> None:
    rh = RegimeHMM(HMMSpec(seed=42))
    post = rh.filtered_posterior(obs, fitted)

    # Schema
    for k in range(3):
        assert f"p_state_{k}" in post.columns
    for col in ("state_hmm", "state_semantic", "confidence", "label_type"):
        assert col in post.columns

    # Index & label type
    assert (post.index == obs.index).all()
    assert (post["label_type"] == "filtered").all()

    # Probabilities well-formed
    probs = post[[f"p_state_{k}" for k in range(3)]].to_numpy()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    assert (probs >= -1e-6).all() and (probs <= 1 + 1e-6).all()


def test_smoothed_differs_from_filtered(obs: pd.DataFrame, fitted: FittedHMM) -> None:
    """Smoothed P(state_t | obs_{1:T}) uses future obs; filtered uses only
    past. On non-degenerate data they MUST differ somewhere — otherwise
    we've wired the same algorithm twice (silent test failure in §7.1)."""
    rh = RegimeHMM(HMMSpec(seed=42))
    f_post = rh.filtered_posterior(obs, fitted)
    s_post = rh.smoothed_posterior(obs, fitted)

    assert (f_post["label_type"] == "filtered").all()
    assert (s_post["label_type"] == "smoothed").all()

    prob_cols = [f"p_state_{k}" for k in range(3)]
    diff = np.abs(f_post[prob_cols].to_numpy() - s_post[prob_cols].to_numpy()).max()
    assert diff > 1e-3, (
        f"filtered and smoothed posteriors are identical (max diff {diff}); "
        f"either the forward-backward pass is broken or the data is too "
        f"trivial for the backward pass to add information."
    )


def test_filtered_label_disagrees_with_smoothed_somewhere(
    obs: pd.DataFrame, fitted: FittedHMM
) -> None:
    """Beyond posterior probs, the hard labels should differ on at least
    one row — smoothing typically fixes a handful of noisy switches."""
    rh = RegimeHMM(HMMSpec(seed=42))
    f_post = rh.filtered_posterior(obs, fitted)
    s_post = rh.smoothed_posterior(obs, fitted)
    disagreements = int((f_post["state_hmm"] != s_post["state_hmm"]).sum())
    assert disagreements > 0, (
        "filtered and smoothed hard labels are identical everywhere; "
        "smoothing never corrects — suspect a bug in predict_proba path."
    )


# ------------------------------------------------------- semantic mapping


def test_semantic_mapping_deterministic_and_ordered(fitted: FittedHMM) -> None:
    mapping = fitted.semantic_mapping()

    # Bijection between states and the three labels
    assert set(mapping.keys()) == {0, 1, 2}
    assert set(mapping.values()) == set(SEMANTIC_LABELS)

    # Rank by rv_20d_log matches assigned labels
    rv_idx = fitted.obs_cols.index("rv_20d_log")
    ranked_states = np.argsort(fitted.means[:, rv_idx]).tolist()
    for rank, state in enumerate(ranked_states):
        assert mapping[state] == SEMANTIC_LABELS[rank], (
            f"state {state} ranked {rank} by logvol should map to "
            f"{SEMANTIC_LABELS[rank]}, got {mapping[state]}"
        )


def test_semantic_mapping_survives_state_permutation(obs: pd.DataFrame, fitted: FittedHMM) -> None:
    """If we manually permute the fitted object's states, the semantic
    labels attached to each (μ_logvol) vector should be unchanged."""
    perm = np.array([2, 0, 1])
    permuted = FittedHMM(
        means=fitted.means[perm],
        variances=fitted.variances[perm],
        start_log_probs=fitted.start_log_probs[perm],
        log_transition=fitted.log_transition[np.ix_(perm, perm)],
        obs_cols=fitted.obs_cols,
        seed=fitted.seed,
    )
    before = {fitted.semantic_mapping()[s]: tuple(fitted.means[s]) for s in range(fitted.n_states)}
    after = {
        permuted.semantic_mapping()[s]: tuple(permuted.means[s]) for s in range(permuted.n_states)
    }
    assert before == after, "semantic mapping should be invariant under state permutation"


# ------------------------------------------------------- state alignment


def test_align_states_identity_when_already_aligned(fitted: FittedHMM) -> None:
    aligned, perm = align_states_to(fitted, fitted)
    assert np.array_equal(perm, np.arange(fitted.n_states))
    assert np.allclose(aligned.means, fitted.means)


def test_align_states_inverts_known_permutation(fitted: FittedHMM) -> None:
    """Permute a fit's states, then ``align_states_to(permuted, original)``
    should invert the permutation so means match within tolerance."""
    perm = np.array([2, 0, 1])
    permuted = FittedHMM(
        means=fitted.means[perm],
        variances=fitted.variances[perm],
        start_log_probs=fitted.start_log_probs[perm],
        log_transition=fitted.log_transition[np.ix_(perm, perm)],
        obs_cols=fitted.obs_cols,
        seed=fitted.seed,
    )
    aligned, _ = align_states_to(permuted, fitted)
    assert np.allclose(aligned.means, fitted.means, atol=1e-6)
    assert np.allclose(aligned.variances, fitted.variances, atol=1e-6)
    assert np.allclose(aligned.log_transition, fitted.log_transition, atol=1e-6)


def test_align_states_raises_on_mismatched_state_count(
    fitted: FittedHMM,
) -> None:
    smaller = FittedHMM(
        means=fitted.means[:2],
        variances=fitted.variances[:2],
        start_log_probs=fitted.start_log_probs[:2],
        log_transition=fitted.log_transition[:2, :2],
        obs_cols=fitted.obs_cols,
        seed=fitted.seed,
    )
    with pytest.raises(ValueError, match="state count"):
        align_states_to(smaller, fitted)


# ------------------------------------------------ observation frame builder


def test_build_observation_frame_drops_first_row() -> None:
    idx = pd.date_range("2024-01-02", periods=30, freq="B")
    features = pd.DataFrame(
        {
            "spy_close": 400 + np.arange(30) * 0.5,
            "spy_rv_20d": np.full(30, 0.12),
        },
        index=idx,
    )
    obs = build_observation_frame(features)
    # First row's log_ret is NaN and must be dropped
    assert len(obs) == 29
    assert obs.index[0] == idx[1]
    assert list(obs.columns) == list(OBS_COLS)
    assert not obs.isna().any().any()


def test_build_observation_frame_requires_source_columns() -> None:
    with pytest.raises(ValueError, match="spy_close"):
        build_observation_frame(pd.DataFrame({"foo": [1.0]}))
    with pytest.raises(ValueError, match="spy_rv_20d"):
        build_observation_frame(pd.DataFrame({"spy_close": [1.0, 2.0]}))


# ------------------------------------------------------- save / load


def test_save_and_load_roundtrip(tmp_path, fitted: FittedHMM) -> None:
    path = tmp_path / "hmm.pkl"
    fitted.save(path)
    loaded = FittedHMM.load(path)

    assert np.allclose(loaded.means, fitted.means)
    assert np.allclose(loaded.variances, fitted.variances)
    assert np.allclose(loaded.log_transition, fitted.log_transition)
    assert loaded.semantic_mapping() == fitted.semantic_mapping()


# ------------------------------------------------------- input validation


def test_fit_rejects_wrong_column_count() -> None:
    rh = RegimeHMM()
    with pytest.raises(ValueError, match="observation array must be"):
        rh.fit(np.zeros((100, 5), dtype=np.float32))


def test_fit_rejects_non_finite_observations() -> None:
    rh = RegimeHMM()
    arr = np.zeros((100, 2), dtype=np.float32)
    arr[50, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        rh.fit(arr)


def test_fit_rejects_frame_missing_obs_columns() -> None:
    rh = RegimeHMM()
    frame = pd.DataFrame({"foo": [1.0, 2.0], "bar": [3.0, 4.0]})
    with pytest.raises(ValueError, match="missing HMM observation"):
        rh.fit(frame)


# ------------------------------------------------------- GEX-augmented (3-dim) path


def test_build_observation_frame_include_gex_adds_z_column() -> None:
    """include_gex=True appends a z-scored ``gex_ex_0dte_z`` column.

    Uses ``gex_z_window=None`` (full-window z) explicitly so the fixture
    can stay at 50 rows. The production default is the 252-session rolling
    window — covered by the dedicated rolling-window tests below.
    """
    idx = pd.date_range("2024-01-01", periods=50, freq="B")
    rng = np.random.default_rng(0)
    features = pd.DataFrame(
        {
            "spy_close": 400.0 + np.cumsum(rng.normal(0, 0.5, size=len(idx))),
            "spy_rv_20d": 0.15 + rng.normal(0, 0.01, size=len(idx)).clip(-0.05, 0.05),
            "gex_ex_0dte": 1e12 + rng.normal(0, 3e11, size=len(idx)),
        },
        index=idx,
    )
    obs = build_observation_frame(features, include_gex=True, gex_z_window=None)
    assert list(obs.columns) == list(OBS_COLS_WITH_GEX)
    # Z-score statistics are computed over the full input (50 rows), then
    # the NaN first row from log_ret.diff() is dropped — so the surviving
    # 49 rows won't be exactly mean=0 / std=1, but must be close and
    # finite, and must preserve the raw source column's ordering.
    z = obs[GEX_OBS_COL]
    assert len(z) == len(features) - 1  # first row dropped via log_ret diff
    assert np.isfinite(z).all()
    assert abs(z.mean()) < 0.05
    assert abs(z.std(ddof=0) - 1.0) < 0.05
    # Dropped row should be the first input row.
    assert obs.index[0] == features.index[1]


def test_build_observation_frame_gex_winsor_tames_extreme_outlier() -> None:
    """Default winsorization caps a single extreme GEX outlier so the
    z-scored channel stays in a sane range (not dozens of std-devs).

    Without winsorization, a single Theta data glitch (absurd gamma) can
    push the z-score for that session past |z| = 20 and crush the rest
    of the distribution near zero. The winsor step clips at the
    0.5th/99.5th percentile before computing mean/std.
    """
    idx = pd.date_range("2024-01-01", periods=300, freq="B")
    rng = np.random.default_rng(7)
    gex = 1e12 + rng.normal(0, 3e11, size=len(idx))
    gex[150] = -5e14  # simulate the 2024-07-03-style glitch
    features = pd.DataFrame(
        {
            "spy_close": 400.0 + np.cumsum(rng.normal(0, 0.5, size=len(idx))),
            "spy_rv_20d": 0.15 + rng.normal(0, 0.01, size=len(idx)).clip(-0.05, 0.05),
            "gex_ex_0dte": gex,
        },
        index=idx,
    )
    # Default winsorization on. Force full-window z so the 300-row fixture
    # isn't smaller than the production rolling window.
    obs_winsor = build_observation_frame(features, include_gex=True, gex_z_window=None)
    # Winsorization off.
    obs_raw = build_observation_frame(
        features, include_gex=True, gex_z_window=None, gex_winsor_q=None
    )

    z_winsor = obs_winsor[GEX_OBS_COL]
    z_raw = obs_raw[GEX_OBS_COL]

    # Without winsorization the glitch's z-score is extreme.
    assert z_raw.abs().max() > 10.0
    # With default winsorization the glitch is clipped into a sane range.
    assert z_winsor.abs().max() < 5.0
    # Winsorized z-score should still be ~unit variance on the cleaned data.
    assert abs(z_winsor.std(ddof=0) - 1.0) < 0.1


def test_build_observation_frame_gex_winsor_rejects_bad_q() -> None:
    idx = pd.date_range("2024-01-01", periods=20, freq="B")
    features = pd.DataFrame(
        {
            "spy_close": np.linspace(400, 420, 20),
            "spy_rv_20d": 0.15,
            "gex_ex_0dte": 1e12,
        },
        index=idx,
    )
    with pytest.raises(ValueError, match="gex_winsor_q"):
        build_observation_frame(features, include_gex=True, gex_winsor_q=0.6)
    with pytest.raises(ValueError, match="gex_winsor_q"):
        build_observation_frame(features, include_gex=True, gex_winsor_q=-0.1)


def test_build_observation_frame_include_gex_requires_source_column() -> None:
    idx = pd.date_range("2024-01-01", periods=10, freq="B")
    features = pd.DataFrame(
        {"spy_close": np.linspace(400, 410, 10), "spy_rv_20d": 0.15},
        index=idx,
    )
    with pytest.raises(ValueError, match="gex_ex_0dte"):
        build_observation_frame(features, include_gex=True)


# ------ GEX z-window = 252 default (point-in-time) ----------------------


def test_gex_z_window_default_is_252() -> None:
    """The default GEX z-window must be 252 (one trading year).

    Pinning this in a test because:
      - it's the difference between a look-ahead bug and correctness
        (see docs/d009_audit.md)
      - future refactors can't silently revert to full-window z without
        tripping this.
    """
    assert GEX_Z_WINDOW_DEFAULT == 252


def test_gex_z_rolling_window_is_point_in_time() -> None:
    """With the default rolling window, the z-score for row T depends only
    on rows <= T — extending the frame with future data must not change
    historical rows' z-scores.

    This is the observation-level analogue of Gate 1 (one-bar-lookahead):
    the GEX channel was previously z-scored against full-window mean/std,
    which silently leaked future data into every historical observation.

    Winsorization is disabled here (``gex_winsor_q=0.0``) to isolate the
    rolling-window property. Winsor quantiles are *also* computed over the
    full input and thus have a second-order leak — tracked separately as
    a future hardening item; see docs/d009_audit.md.
    """
    idx = pd.date_range("2022-01-03", periods=400, freq="B")
    rng = np.random.default_rng(123)
    gex = 1e12 + np.cumsum(rng.normal(0, 1e10, len(idx)))
    features = pd.DataFrame(
        {
            "spy_close": 400.0 + np.cumsum(rng.normal(0, 0.5, len(idx))),
            "spy_rv_20d": 0.15 + rng.normal(0, 0.01, len(idx)).clip(-0.05, 0.05),
            "gex_ex_0dte": gex,
        },
        index=idx,
    )
    # Full frame with default rolling window, winsor disabled.
    obs_full = build_observation_frame(features, include_gex=True, gex_winsor_q=0.0)
    # Prefix the frame: drop the last 50 rows. The rolling z on the
    # remaining rows should match obs_full exactly on the overlap.
    obs_prefix = build_observation_frame(features.iloc[:-50], include_gex=True, gex_winsor_q=0.0)
    overlap = obs_full.index.intersection(obs_prefix.index)
    assert len(overlap) > 0, "fixture too short to produce overlap"
    diff = (obs_full.loc[overlap, GEX_OBS_COL] - obs_prefix.loc[overlap, GEX_OBS_COL]).abs()
    # Allow tiny numerical noise; the mean/std of the rolling window are
    # identical on overlap rows by construction.
    assert diff.max() < 1e-10, (
        f"GEX z-score on historical row peeked at future rows; max delta={diff.max()}"
    )


def test_gex_z_full_window_is_not_point_in_time() -> None:
    """Opt-in full-window z (``gex_z_window=None``) DOES peek at future rows.

    This test documents that the opt-in is a look-ahead mode, not a
    correctness regression. Also proves the default's point-in-time
    behaviour is distinct from the legacy full-window path.
    """
    idx = pd.date_range("2022-01-03", periods=300, freq="B")
    rng = np.random.default_rng(7)
    gex = 1e12 + np.cumsum(rng.normal(0, 1e10, len(idx)))
    features = pd.DataFrame(
        {
            "spy_close": 400.0 + np.cumsum(rng.normal(0, 0.5, len(idx))),
            "spy_rv_20d": 0.15 + rng.normal(0, 0.01, len(idx)).clip(-0.05, 0.05),
            "gex_ex_0dte": gex,
        },
        index=idx,
    )
    obs_full = build_observation_frame(features, include_gex=True, gex_z_window=None)
    obs_prefix = build_observation_frame(features.iloc[:-50], include_gex=True, gex_z_window=None)
    overlap = obs_full.index.intersection(obs_prefix.index)
    diff = (obs_full.loc[overlap, GEX_OBS_COL] - obs_prefix.loc[overlap, GEX_OBS_COL]).abs()
    # Legacy full-window path *does* leak future data: mean/std shift when
    # more rows are added. Assert the delta is material so this stays a
    # known look-ahead mode rather than a silent equivalence to the
    # point-in-time default.
    assert diff.max() > 0.1, "full-window GEX z unexpectedly matches rolling; fixture degenerate"


def test_fit_with_3dim_obs_cols_preserves_dimensionality() -> None:
    """Passing HMMSpec(obs_cols=OBS_COLS_WITH_GEX) produces a 3-dim fit.

    The FittedHMM's means must be (n_states, 3), obs_cols must be the
    3-tuple, and semantic_mapping still works (it looks up rv_20d_log).
    """
    # Reuse synthetic 2-dim data and bolt on a third well-separated channel
    # correlated with the stress state.
    rng = np.random.default_rng(0)
    df2 = _synthetic_regime_series(n=900, seed=0).copy()
    # Third channel: negative-mean when log_ret is negative (crude stress signal)
    df2[GEX_OBS_COL] = -1.5 * (df2["log_ret"].values < 0).astype(float) + rng.normal(
        0, 0.2, size=len(df2)
    )

    spec = HMMSpec(obs_cols=OBS_COLS_WITH_GEX, max_iter=50)
    rh = RegimeHMM(spec=spec)
    fitted = rh.fit(df2)

    assert fitted.n_obs == 3
    assert fitted.obs_cols == OBS_COLS_WITH_GEX
    assert fitted.means.shape == (3, 3)
    assert fitted.variances.shape == (3, 3)
    # Semantic mapping still lands all three labels.
    mapping = fitted.semantic_mapping()
    assert set(mapping.values()) == set(SEMANTIC_LABELS)


def test_coerce_uses_spec_obs_cols() -> None:
    """_coerce dimensionality is driven by spec.obs_cols, not module OBS_COLS."""
    spec3 = HMMSpec(obs_cols=OBS_COLS_WITH_GEX)
    rh3 = RegimeHMM(spec=spec3)
    # 2-dim ndarray rejected for a 3-dim spec.
    with pytest.raises(ValueError, match="observation array must be"):
        rh3.fit(np.zeros((100, 2), dtype=np.float32))
    # Default 2-dim spec still rejects 3-col data.
    rh2 = RegimeHMM()
    with pytest.raises(ValueError, match="observation array must be"):
        rh2.fit(np.zeros((100, 3), dtype=np.float32))
