"""Unit tests for :mod:`optionsr.regime.gates`.

Covers:
- Gap D  stay-prob floor (report + assert semantics, boundary cases)
- Gap G  Gate 7 detection lag (ground-truth detection, lag measurement,
  inconclusive path, index mismatch)
- Gap F  Gate 5 parameter stability (k-sweep, tied criterion)
- Gap E  Gate 3 CPCV (partition generator, purge+embargo, small-window error)
- Gap H  Gate 8 holdout (direction, missing metric, degradation threshold)

The heavier gates (5 and 3) are exercised against small synthetic data so the
tests run fast. End-to-end runs against the real HMM live in an integration
script, not here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optionsr.regime.gates import (
    GATE3_GROUPS_DEFAULT,
    GATE3_MEDIAN_DURATION_FLOOR,
    GATE7_GROUND_TRUTH_PERSISTENCE,
    STAY_PROB_FLOOR,
    GateFailure,
    _cpcv_partitions,
    _ground_truth_transitions,
    _run_lengths,
    _run_lengths_by_block,
    assert_gate7_detection_lag,
    assert_stay_prob_floor,
    axis_threshold_sensitivity,
    gate3_rolling_cpcv,
    gate5_parameter_stability,
    gate7_detection_lag,
    gate8_holdout_report,
    stay_prob_report,
)
from optionsr.regime.hmm import FittedHMM, HMMSpec, RegimeHMM

# ---------------------------------------------------------------------------
# Fixtures: synthetic FittedHMM instances + small observation frames
# ---------------------------------------------------------------------------


def _make_fitted(stay_probs: list[float]) -> FittedHMM:
    """Hand-build a FittedHMM with specified stay probabilities.

    Off-diagonal transition mass is split uniformly across non-self states.
    Emission parameters are placeholders (ascending rv mean so semantic
    mapping is deterministic).
    """
    k = len(stay_probs)
    trans = np.zeros((k, k), dtype=float)
    for i, s in enumerate(stay_probs):
        trans[i, i] = s
        leak = (1.0 - s) / (k - 1) if k > 1 else 0.0
        for j in range(k):
            if j != i:
                trans[i, j] = leak
    log_trans = np.log(np.clip(trans, 1e-12, None))
    # 2-D emissions (log_ret, rv_20d_log) with ascending rv means so
    # semantic_mapping gives 0->LOW_VOL, ..., k-1->HIGH_VOL_STRESS.
    means = np.zeros((k, 2))
    means[:, 1] = np.arange(k, dtype=float)
    variances = np.ones((k, 2)) * 0.01
    start_log_probs = np.log(np.full(k, 1.0 / k))
    return FittedHMM(
        means=means,
        variances=variances,
        start_log_probs=start_log_probs,
        log_transition=log_trans,
    )


@pytest.fixture
def fitted_passing() -> FittedHMM:
    # 3-state, all stays > 0.95
    return _make_fitted([0.96, 0.97, 0.96])


@pytest.fixture
def fitted_failing() -> FittedHMM:
    # 3-state, middle state fails
    return _make_fitted([0.96, 0.80, 0.96])


# ---------------------------------------------------------------------------
# Gap D  stay-prob floor
# ---------------------------------------------------------------------------


def test_stay_prob_report_passes_when_all_above_floor(fitted_passing: FittedHMM) -> None:
    rep = stay_prob_report(fitted_passing)
    assert rep["passed"] is True
    assert rep["metrics"]["stay_probs"] == pytest.approx([0.96, 0.97, 0.96])
    assert rep["metrics"]["floor"] == STAY_PROB_FLOOR
    assert rep["metrics"]["min_stay"] == pytest.approx(0.96)
    assert rep["details"]["state_below_floor"] == []


def test_stay_prob_report_flags_failing_state(fitted_failing: FittedHMM) -> None:
    rep = stay_prob_report(fitted_failing)
    assert rep["passed"] is False
    assert rep["details"]["state_below_floor"] == [1]
    assert rep["metrics"]["min_stay"] == pytest.approx(0.80)


def test_assert_stay_prob_floor_raises_on_failure(fitted_failing: FittedHMM) -> None:
    with pytest.raises(GateFailure) as exc:
        assert_stay_prob_floor(fitted_failing)
    assert exc.value.gate_name == "gate_d_stay_prob_floor"
    assert exc.value.report["details"]["state_below_floor"] == [1]


def test_assert_stay_prob_floor_returns_report_on_pass(fitted_passing: FittedHMM) -> None:
    rep = assert_stay_prob_floor(fitted_passing)
    assert rep["passed"] is True


def test_stay_prob_boundary_exact_floor_passes() -> None:
    # Exactly at the floor should pass (>= semantics)
    fitted = _make_fitted([0.95, 0.95, 0.95])
    rep = stay_prob_report(fitted)
    assert rep["passed"] is True


def test_stay_prob_boundary_just_below_floor_fails() -> None:
    fitted = _make_fitted([0.96, 0.949, 0.96])
    rep = stay_prob_report(fitted)
    assert rep["passed"] is False
    assert rep["details"]["state_below_floor"] == [1]


def test_stay_prob_custom_floor() -> None:
    fitted = _make_fitted([0.92, 0.93, 0.91])
    assert stay_prob_report(fitted)["passed"] is False
    assert stay_prob_report(fitted, floor=0.90)["passed"] is True


def test_stay_prob_rejects_invalid_floor(fitted_passing: FittedHMM) -> None:
    with pytest.raises(ValueError, match="floor must be in"):
        stay_prob_report(fitted_passing, floor=0.0)
    with pytest.raises(ValueError, match="floor must be in"):
        stay_prob_report(fitted_passing, floor=1.0)
    with pytest.raises(ValueError, match="floor must be in"):
        stay_prob_report(fitted_passing, floor=1.5)


# ---------------------------------------------------------------------------
# Gap G  Gate 7 detection lag
# ---------------------------------------------------------------------------


def _make_label_series(labels: list[str]) -> pd.Series:
    return pd.Series(labels, index=pd.RangeIndex(len(labels)))


def test_ground_truth_transitions_finds_stable_flip() -> None:
    # 25 LOW_VOL, 25 HIGH_VOL, with 20-day persistence both sides
    labels = ["LOW_VOL"] * 25 + ["HIGH_VOL_STRESS"] * 25
    sm = _make_label_series(labels)
    transitions = _ground_truth_transitions(sm, persistence=20)
    assert len(transitions) == 1
    idx, prev, new = transitions[0]
    assert idx == 25
    assert prev == "LOW_VOL"
    assert new == "HIGH_VOL_STRESS"


def test_ground_truth_transitions_rejects_short_runs() -> None:
    # Short flip in the middle: not a ground-truth transition
    labels = ["LOW_VOL"] * 25 + ["MID_VOL"] * 5 + ["LOW_VOL"] * 25
    sm = _make_label_series(labels)
    assert _ground_truth_transitions(sm, persistence=20) == []


def test_ground_truth_transitions_empty_on_short_series() -> None:
    sm = _make_label_series(["LOW_VOL"] * 5)
    assert _ground_truth_transitions(sm, persistence=20) == []


def test_gate7_detection_lag_clean_pass() -> None:
    # Smoothed has clean transition at 25; filtered detects at 27 (lag=2)
    smooth = _make_label_series(["LOW_VOL"] * 25 + ["HIGH_VOL_STRESS"] * 25)
    filt = _make_label_series(["LOW_VOL"] * 27 + ["HIGH_VOL_STRESS"] * 23)
    rep = gate7_detection_lag(filt, smooth, persistence=20)
    assert rep["passed"] is True
    assert rep["metrics"]["n_transitions"] == 1
    assert rep["metrics"]["median_lag"] == pytest.approx(2.0)
    assert rep["metrics"]["p90_lag"] == pytest.approx(2.0)


def test_gate7_detection_lag_fails_on_large_lag() -> None:
    # median lag will be 5, which exceeds default median_max=3
    smooth = _make_label_series(["LOW_VOL"] * 25 + ["HIGH_VOL_STRESS"] * 25)
    filt = _make_label_series(["LOW_VOL"] * 30 + ["HIGH_VOL_STRESS"] * 20)
    rep = gate7_detection_lag(filt, smooth, persistence=20)
    assert rep["passed"] is False
    assert rep["metrics"]["median_lag"] == pytest.approx(5.0)


def test_gate7_inconclusive_on_no_transitions() -> None:
    # Constant regime  no transitions found, passes by convention
    smooth = _make_label_series(["LOW_VOL"] * 50)
    filt = _make_label_series(["LOW_VOL"] * 50)
    rep = gate7_detection_lag(filt, smooth, persistence=20)
    assert rep["passed"] is True
    assert rep["metrics"]["n_transitions"] == 0
    assert "inconclusive" in rep["details"]["note"]


def test_gate7_rejects_index_mismatch() -> None:
    smooth = pd.Series(["LOW_VOL"] * 5, index=pd.RangeIndex(5))
    filt = pd.Series(["LOW_VOL"] * 5, index=pd.RangeIndex(1, 6))
    with pytest.raises(ValueError, match="share an index"):
        gate7_detection_lag(filt, smooth, persistence=20)


def test_assert_gate7_raises_on_failure() -> None:
    smooth = _make_label_series(["LOW_VOL"] * 25 + ["HIGH_VOL_STRESS"] * 25)
    filt = _make_label_series(["LOW_VOL"] * 40 + ["HIGH_VOL_STRESS"] * 10)
    with pytest.raises(GateFailure) as exc:
        assert_gate7_detection_lag(filt, smooth, persistence=20)
    assert exc.value.gate_name == "gate_7_detection_lag"


def test_gate7_multiple_transitions_computes_stats() -> None:
    # Two stable transitions, lag 1 and lag 3
    smooth_labels = ["LOW_VOL"] * 25 + ["HIGH_VOL_STRESS"] * 25 + ["LOW_VOL"] * 25
    filt_labels = (
        ["LOW_VOL"] * 26  # lag 1 on first transition
        + ["HIGH_VOL_STRESS"] * 27  # 50 + 3 => lag 3 on second
        + ["LOW_VOL"] * 22
    )
    rep = gate7_detection_lag(
        _make_label_series(filt_labels),
        _make_label_series(smooth_labels),
        persistence=20,
    )
    assert rep["metrics"]["n_transitions"] == 2
    assert rep["metrics"]["n_lags_measured"] == 2
    assert rep["metrics"]["median_lag"] == pytest.approx(2.0)
    assert rep["metrics"]["max_lag"] == 3


# ---------------------------------------------------------------------------
# Gap F  Gate 5 parameter stability
# ---------------------------------------------------------------------------


def test_gate5_parameter_stability_smoke() -> None:
    """Harness shape: run on tiny synthetic obs with strong regime signal.

    We don't assert pass/fail because outcome depends on pomegranate init,
    only that the report has the expected keys and types.
    """
    rng = np.random.default_rng(0)
    n = 400
    # Two latent regimes with clearly different vol; the fit should
    # converge into them.
    high = rng.normal(0, 2.0, n // 2)
    low = rng.normal(0, 0.5, n - n // 2)
    rets = np.concatenate([low, high])
    rv = np.log(np.abs(rets) + 1e-6)
    obs = pd.DataFrame({"log_ret": rets, "rv_20d_log": rv})
    # Matching per-session tuple axes (simple alternating labels).
    axes_frame = pd.DataFrame(
        {
            "vol_level": ["LOW"] * (n // 2) + ["HIGH"] * (n - n // 2),
            "trajectory": ["STABLE"] * n,
            "term_structure": ["CONTANGO"] * n,
            "trend": ["UP"] * n,
        },
        index=obs.index,
    )
    rep = gate5_parameter_stability(
        obs=obs,
        axes_frame=axes_frame,
        hmm_cls=RegimeHMM,
        spec_cls=HMMSpec,
        k_values=(2, 3),  # keep fast
    )
    assert "passed" in rep
    assert "per_k" in rep["metrics"]
    assert set(rep["metrics"]["per_k"].keys()) == {2, 3}
    for _k, body in rep["metrics"]["per_k"].items():
        assert "best_p" in body


def test_axis_threshold_sensitivity_smoke() -> None:
    n = 60
    rng = np.random.default_rng(1)
    sig = pd.Series(rng.normal(0, 1, n), index=pd.RangeIndex(n))
    labels = pd.DataFrame(
        {
            "vol_level": (["LOW"] * 30) + (["HIGH"] * 30),
            "trajectory": (["COMPRESSING"] * 20) + (["STABLE"] * 20) + (["EXPANDING"] * 20),
        },
        index=sig.index,
    )
    rep = axis_threshold_sensitivity(labels, sig, axes=("vol_level", "trajectory"))
    assert rep["passed"] is True
    assert "vol_level" in rep["metrics"]
    assert "trajectory" in rep["metrics"]


def test_gate5_rejects_index_mismatch() -> None:
    obs = pd.DataFrame(
        {"log_ret": [0.1] * 10, "rv_20d_log": [0.0] * 10},
        index=pd.RangeIndex(10),
    )
    axes = pd.DataFrame({"vol_level": ["LOW"] * 10}, index=pd.RangeIndex(10))
    sig = pd.Series([1.0] * 10, index=pd.RangeIndex(5, 15))
    with pytest.raises(ValueError, match="signal_values index"):
        gate5_parameter_stability(
            obs=obs,
            axes_frame=axes,
            hmm_cls=RegimeHMM,
            spec_cls=HMMSpec,
            signal_values=sig,
        )


# ---------------------------------------------------------------------------
# Gap E  Gate 3 rolling CPCV
# ---------------------------------------------------------------------------


def test_cpcv_partitions_count() -> None:
    parts = _cpcv_partitions(10, k_test=2)
    # C(10, 2) = 45
    assert len(parts) == 45
    # Every partition exactly 8 train + 2 test
    for train, test in parts:
        assert len(train) == 8
        assert len(test) == 2
        assert set(train).isdisjoint(test)
        assert set(train) | set(test) == set(range(10))


def test_cpcv_partitions_smaller_n() -> None:
    parts = _cpcv_partitions(4, k_test=2)
    assert len(parts) == 6  # C(4, 2)


def test_run_lengths_basic() -> None:
    arr = np.array(["A", "A", "B", "B", "B", "A"])
    assert list(_run_lengths(arr)) == [2, 3, 1]


def test_run_lengths_empty() -> None:
    assert list(_run_lengths(np.array([]))) == []


def test_run_lengths_single() -> None:
    assert list(_run_lengths(np.array(["A"]))) == [1]


def test_run_lengths_by_block_matches_flat_when_contiguous() -> None:
    """With a contiguous positions array, block-aware helper == flat helper."""
    labels = np.array(["A", "A", "B", "B", "B", "A"])
    positions = np.arange(len(labels))
    assert list(_run_lengths_by_block(labels, positions)) == list(_run_lengths(labels))


def test_run_lengths_by_block_does_not_stitch_across_gap() -> None:
    """Non-contiguous positions must *not* fuse matching labels on either
    side of the gap into a single run.

    Concretely: if block 0 ends with ``A, A`` and block 1 starts with
    ``A, A``, the flat helper would report a single length-4 run. The
    block-aware helper must report two length-2 runs.

    This is the Gate 3 regression: CPCV test groups like (0, 5) span a
    multi-year gap, and stitching silently inflates median durations on
    the test slice with a sequence the HMM never saw.
    """
    # Illustration: when boundary labels *differ*, flat and block-aware agree.
    labels = np.array(["A", "A", "B", "B", "A", "A", "B", "B"])
    flat = list(_run_lengths(labels))
    assert flat == [2, 2, 2, 2]

    # Stitching case: both blocks end/start on "B" -- this is the silent
    # look-ahead that the block-aware helper has to suppress.
    stitch_labels = np.array(["A", "A", "B", "B", "B", "B", "A", "A"])
    # Block split *between* index 3 and 4 (positions 3 → 100).
    stitch_positions = np.array([0, 1, 2, 3, 100, 101, 102, 103])
    # Flat stitches into runs [2, 4, 2].
    assert list(_run_lengths(stitch_labels)) == [2, 4, 2]
    # Block-aware splits correctly: block 0 "A A B B" → [2, 2];
    # block 1 "B B A A" → [2, 2]. Concatenated: [2, 2, 2, 2].
    assert list(_run_lengths_by_block(stitch_labels, stitch_positions)) == [
        2,
        2,
        2,
        2,
    ]


def test_run_lengths_by_block_handles_three_blocks() -> None:
    """Multiple gaps split into >2 contiguous blocks correctly."""
    labels = np.array(["X", "X", "Y", "X", "Y", "Y"])
    # Three blocks: [0,1], [50,51], [100,101]
    positions = np.array([0, 1, 50, 51, 100, 101])
    # Block 1: X X → [2]; block 2: Y X → [1, 1]; block 3: Y Y → [2].
    assert list(_run_lengths_by_block(labels, positions)) == [2, 1, 1, 2]


def test_run_lengths_by_block_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="equal length"):
        _run_lengths_by_block(np.array(["A", "B"]), np.array([0, 1, 2]))


def test_run_lengths_by_block_empty() -> None:
    assert list(_run_lengths_by_block(np.array([]), np.array([]))) == []


def test_gate3_median_duration_floor_is_calibrated_to_seven() -> None:
    """The per-fold median-duration floor must stay at the audited value.

    The 30-day §7.3 figure is a full-sample property, not a per-fold
    target — see docs/d009_audit.md. Pinning this prevents silent revert.
    """
    assert GATE3_MEDIAN_DURATION_FLOOR == 7


def test_gate3_rejects_too_few_rows() -> None:
    obs = pd.DataFrame(
        {"log_ret": np.zeros(10), "rv_20d_log": np.zeros(10)},
        index=pd.RangeIndex(10),
    )
    with pytest.raises(ValueError, match="at least"):
        gate3_rolling_cpcv(
            obs=obs,
            hmm_cls=RegimeHMM,
            spec_cls=HMMSpec,
            n_groups=GATE3_GROUPS_DEFAULT,
        )


def test_gate3_smoke_small_synthetic() -> None:
    """Smoke: run CPCV on tiny obs with only 4 groups so partition count is 6.

    This is not a realistic gate pass \u2014 too little data per fold for
    median-duration >= 30 \u2014 just confirms the harness runs end-to-end.
    """
    rng = np.random.default_rng(2)
    n = 200
    rets = rng.normal(0, 1, n)
    obs = pd.DataFrame(
        {"log_ret": rets, "rv_20d_log": np.log(np.abs(rets) + 1e-6)},
        index=pd.RangeIndex(n),
    )
    rep = gate3_rolling_cpcv(
        obs=obs,
        hmm_cls=RegimeHMM,
        spec_cls=HMMSpec,
        n_groups=4,  # C(4,2) = 6 partitions
        purge_embargo=5,
        median_floor=30,
    )
    assert rep["metrics"]["n_partitions"] == 6
    assert "pass_fraction" in rep["metrics"]
    # On pure-noise data the gate almost certainly won't pass \u2014 that's fine,
    # we only test plumbing here.


def test_gate3_posterior_mode_accepts_filtered_and_smoothed() -> None:
    """Both posterior modes run end-to-end and produce a scored report.

    Smoothing lowers flap-rate — on the same folds we expect median
    duration to be ≥ filtered in aggregate. We don't assert that here
    (small synthetic data is noisy) but do assert plumbing equivalence.
    """
    rng = np.random.default_rng(11)
    n = 200
    rets = rng.normal(0, 1, n)
    obs = pd.DataFrame(
        {"log_ret": rets, "rv_20d_log": np.log(np.abs(rets) + 1e-6)},
        index=pd.RangeIndex(n),
    )
    rep_smoothed = gate3_rolling_cpcv(
        obs=obs,
        hmm_cls=RegimeHMM,
        spec_cls=HMMSpec,
        n_groups=4,
        purge_embargo=5,
        median_floor=5,
        posterior_mode="smoothed",
    )
    rep_filtered = gate3_rolling_cpcv(
        obs=obs,
        hmm_cls=RegimeHMM,
        spec_cls=HMMSpec,
        n_groups=4,
        purge_embargo=5,
        median_floor=5,
        posterior_mode="filtered",
    )
    assert rep_smoothed["metrics"]["n_partitions"] == 6
    assert rep_filtered["metrics"]["n_partitions"] == 6
    # Reports are *structurally* the same.
    assert set(rep_smoothed["metrics"]) == set(rep_filtered["metrics"])


# ---------------------------------------------------------------------------
# Gap H  Gate 8 holdout
# ---------------------------------------------------------------------------


def test_gate8_passes_when_degradation_within_tolerance() -> None:
    base = {"passed": True, "metrics": {"median_duration": 40.0}, "details": {}}
    hold = {"passed": True, "metrics": {"median_duration": 38.0}, "details": {}}
    rep = gate8_holdout_report(base, hold, metric_key="median_duration", degradation_tolerance=5.0)
    assert rep["passed"] is True
    assert rep["metrics"]["degradation"] == pytest.approx(2.0)


def test_gate8_fails_when_degradation_exceeds_tolerance() -> None:
    base = {"passed": True, "metrics": {"median_duration": 40.0}, "details": {}}
    hold = {"passed": False, "metrics": {"median_duration": 30.0}, "details": {}}
    rep = gate8_holdout_report(base, hold, metric_key="median_duration", degradation_tolerance=5.0)
    assert rep["passed"] is False
    assert rep["metrics"]["degradation"] == pytest.approx(10.0)


def test_gate8_lower_is_better_direction() -> None:
    # median_lag: lower is better; holdout=5 vs baseline=3 => degradation=2
    base = {"passed": True, "metrics": {"median_lag": 3.0}, "details": {}}
    hold = {"passed": False, "metrics": {"median_lag": 5.0}, "details": {}}
    rep = gate8_holdout_report(
        base,
        hold,
        metric_key="median_lag",
        degradation_tolerance=1.0,
        direction="lower_is_better",
    )
    assert rep["passed"] is False
    assert rep["metrics"]["degradation"] == pytest.approx(2.0)


def test_gate8_missing_metric_returns_failed() -> None:
    base = {"passed": True, "metrics": {"x": 1.0}, "details": {}}
    hold = {"passed": True, "metrics": {"y": 2.0}, "details": {}}
    rep = gate8_holdout_report(base, hold, metric_key="x", degradation_tolerance=1.0)
    assert rep["passed"] is False
    assert "missing" in rep["details"]["error"]


# ---------------------------------------------------------------------------
# Persistence default sanity  pin the constant against spec
# ---------------------------------------------------------------------------


def test_gate7_persistence_constant_matches_spec() -> None:
    # Spec \u00a77.7: ground-truth = state persisted >=20 days both sides
    assert GATE7_GROUND_TRUTH_PERSISTENCE == 20
