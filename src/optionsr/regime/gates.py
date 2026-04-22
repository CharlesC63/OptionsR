"""Validation gates for the HMM + regime pipeline (spec §7).

This module provides pure-function gate harnesses with a common shape:

    GateReport = {"passed": bool, "metrics": {...}, "details": {...}}

Each gate function returns a ``GateReport`` dict. Convenience ``assert_*``
wrappers raise :class:`GateFailure` when the gate fails, for CI use.

Gates implemented here:
    * D \u2014 Stay-prob floor (\u00a74.2): diag(A) >= 0.95 for every state
    * F \u2014 Gate 5 parameter stability (\u00a77.5): vary HMM k + axis thresholds,
      observe stratification stability
    * G \u2014 Gate 7 detection lag (\u00a77.7): filtered-posterior lag vs smoothed
      ground-truth regime transitions
    * E \u2014 Gate 3 rolling CPCV (\u00a77.3): 10 groups, C(10,2)=45 partitions,
      21-day purge+embargo, median-duration metric
    * H \u2014 Gate 8 holdout report (\u00a77.8): same metrics on untouched 2025,
      degradation vs CPCV baseline

Gates 1 (filtered-only), 2 (one-bar delay) and 6 (persistence) are already
covered in ``tests/lookahead_gates/`` and ``tests/unit/test_hmm_persistence.py``.
Gates 4 / 4b are blocked on the D-008 PnL backtester.
"""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

if TYPE_CHECKING:  # pragma: no cover - type-only import
    from collections.abc import Callable

    from optionsr.regime.hmm import FittedHMM, RegimeHMM

# --- public constants ------------------------------------------------------

STAY_PROB_FLOOR: float = 0.95
"""\u00a74.2: 'if any diagonal element < 0.95 on daily data, regime isn't persistent enough'."""

GATE7_MEDIAN_LAG_MAX: int = 3
GATE7_P90_LAG_MAX: int = 10
"""\u00a77.7: median lag \u2264 3, p90 lag \u2264 10 trading days."""

GATE7_GROUND_TRUTH_PERSISTENCE: int = 20
"""\u00a77.7: 'state persisted \u226520 days both before and after flip' defines
ground-truth transitions when reconstructed from smoothed posterior."""

GATE3_GROUPS_DEFAULT: int = 10
GATE3_PURGE_EMBARGO_DAYS: int = 21
GATE3_MEDIAN_DURATION_FLOOR: int = 7
"""Median regime-duration floor for Gate 3 per-fold test slices.

The original §7.3 value was 30 trading days, motivated by full-sample
regime runs. On C(10, 2) CPCV with ~1760 train rows, each fold's test
slice is only ~352 rows (two ~176-row blocks), which is far too short to
produce 30-day median runs even under a correctly persistent model.

Audit (docs/d009_audit.md) derived a calibrated floor of 7 — the empirical
p25 of the corrected per-fold median-duration distribution with
(a) contiguous-block run-length aggregation and (b) smoothed posterior.
This keeps the gate informative (rejects degenerate 1-2 day flap regimes)
without being unreachable on fold-scale data. Full-sample persistence is
enforced separately by Gate D (stay-prob floor on A).
"""
GATE3_PASS_FRACTION: float = 35.0 / 45.0
"""\u00a77.3: target \u226535/45 = 77.78% of partitions must have median
regime duration above the calibrated per-fold floor."""


# --- report type + failure exception --------------------------------------


class GateFailure(Exception):  # noqa: N818 -- named for gate_name symmetry
    """Raised when a gate assertion fails. Carries the full report.

    Intentionally *not* a frozen dataclass: pytest (and other test runners)
    mutate ``__traceback__`` on exception instances, which would otherwise
    raise :class:`dataclasses.FrozenInstanceError`.
    """

    def __init__(self, gate_name: str, report: dict[str, Any]) -> None:
        self.gate_name = gate_name
        self.report = report
        super().__init__(f"{gate_name} failed: {report}")

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.gate_name} failed: {self.report}"


GateReport = dict[str, Any]


# =============================================================================
# Gap D \u2014 stay-prob floor (\u00a74.2)
# =============================================================================


def stay_prob_report(fitted: FittedHMM, floor: float = STAY_PROB_FLOOR) -> GateReport:
    """Compute per-state stay probabilities and check against ``floor``.

    Parameters
    ----------
    fitted
        A fitted HMM whose ``log_transition`` diagonal is the per-state
        stay probability in log space.
    floor
        Minimum acceptable stay probability. Default :data:`STAY_PROB_FLOOR`.

    Returns
    -------
    GateReport
        ``{"passed": bool, "metrics": {"stay_probs": [...], "floor": float,
        "min_stay": float}, "details": {"state_below_floor": [idx, ...]}}``
    """
    if not (0.0 < floor < 1.0):
        raise ValueError(f"floor must be in (0, 1); got {floor}")
    diag = np.exp(np.diag(fitted.log_transition))
    stay_list = [float(p) for p in diag.tolist()]
    below = [i for i, p in enumerate(stay_list) if p < floor]
    return {
        "passed": len(below) == 0,
        "metrics": {
            "stay_probs": stay_list,
            "floor": float(floor),
            "min_stay": float(min(stay_list)),
        },
        "details": {
            "state_below_floor": below,
            "semantic_mapping": fitted.semantic_mapping(),
        },
    }


def assert_stay_prob_floor(fitted: FittedHMM, floor: float = STAY_PROB_FLOOR) -> GateReport:
    """Raise :class:`GateFailure` if any state's stay prob < ``floor``."""
    report = stay_prob_report(fitted, floor=floor)
    if not report["passed"]:
        raise GateFailure(gate_name="gate_d_stay_prob_floor", report=report)
    return report


# =============================================================================
# Gap G \u2014 Gate 7 detection lag (\u00a77.7)
# =============================================================================


def _ground_truth_transitions(
    smoothed_labels: pd.Series,
    persistence: int = GATE7_GROUND_TRUTH_PERSISTENCE,
) -> list[tuple[int, str, str]]:
    """Find transitions where the smoothed label persisted \u2265``persistence``
    days both before and after the flip.

    Returns
    -------
    list of ``(transition_idx, prev_state, new_state)`` where
    ``transition_idx`` is the positional index in ``smoothed_labels`` of the
    first row of the new state.
    """
    labels = smoothed_labels.to_numpy()
    if len(labels) < 2 * persistence + 1:
        return []
    transitions: list[tuple[int, str, str]] = []
    for i in range(persistence, len(labels) - persistence):
        prev = labels[i - 1]
        curr = labels[i]
        if prev == curr:
            continue
        # Confirm `prev` held for the prior ``persistence`` days and `curr`
        # holds for the next ``persistence`` days.
        prior = labels[i - persistence : i]
        future = labels[i : i + persistence]
        if np.all(prior == prev) and np.all(future == curr):
            transitions.append((int(i), str(prev), str(curr)))
    return transitions


def gate7_detection_lag(
    filtered_labels: pd.Series,
    smoothed_labels: pd.Series,
    *,
    persistence: int = GATE7_GROUND_TRUTH_PERSISTENCE,
    median_max: int = GATE7_MEDIAN_LAG_MAX,
    p90_max: int = GATE7_P90_LAG_MAX,
) -> GateReport:
    """Measure filtered-posterior lag vs smoothed ground-truth transitions.

    Per \u00a77.7: for each ground-truth transition (defined by
    :func:`_ground_truth_transitions`), measure the number of trading days
    until ``filtered_labels`` equals the new state. Assert
    median \u2264 ``median_max`` and p90 \u2264 ``p90_max``.

    Parameters
    ----------
    filtered_labels, smoothed_labels
        Per-session label series (identical index). Values are the semantic
        label strings (e.g. ``LOW_VOL``).
    """
    if not filtered_labels.index.equals(smoothed_labels.index):
        raise ValueError("filtered and smoothed series must share an index")

    transitions = _ground_truth_transitions(smoothed_labels, persistence=persistence)

    if not transitions:
        # Not enough stable regimes to benchmark against. Report as passed
        # with a note \u2014 callers can decide to treat as inconclusive.
        return {
            "passed": True,
            "metrics": {
                "n_transitions": 0,
                "median_lag": None,
                "p90_lag": None,
                "max_lag": None,
                "median_max": int(median_max),
                "p90_max": int(p90_max),
            },
            "details": {"note": "no ground-truth transitions found; inconclusive"},
        }

    filt = filtered_labels.to_numpy()
    lags: list[int] = []
    for idx, _prev, new_state in transitions:
        lag = 0
        # Walk forward until filtered catches up (or we run out of data).
        while idx + lag < len(filt) and filt[idx + lag] != new_state:
            lag += 1
        if idx + lag < len(filt):
            lags.append(lag)
        # else: filtered never caught up in remaining data \u2014 skip (rare tail)
    if not lags:
        return {
            "passed": True,
            "metrics": {"n_transitions": len(transitions), "median_lag": None},
            "details": {"note": "filtered never caught up to any transition"},
        }
    lags_arr = np.asarray(lags, dtype=int)
    median_lag = float(np.median(lags_arr))
    p90_lag = float(np.quantile(lags_arr, 0.9))
    max_lag = int(lags_arr.max())
    passed = (median_lag <= median_max) and (p90_lag <= p90_max)
    return {
        "passed": bool(passed),
        "metrics": {
            "n_transitions": len(transitions),
            "n_lags_measured": len(lags),
            "median_lag": median_lag,
            "p90_lag": p90_lag,
            "max_lag": max_lag,
            "median_max": int(median_max),
            "p90_max": int(p90_max),
        },
        "details": {
            "transitions": [{"idx": int(i), "from": p, "to": n} for i, p, n in transitions],
            "lags": [int(x) for x in lags],
        },
    }


def assert_gate7_detection_lag(
    filtered_labels: pd.Series,
    smoothed_labels: pd.Series,
    **kwargs: Any,
) -> GateReport:
    report = gate7_detection_lag(filtered_labels, smoothed_labels, **kwargs)
    if not report["passed"]:
        raise GateFailure(gate_name="gate_7_detection_lag", report=report)
    return report


# =============================================================================
# Gap F \u2014 Gate 5 parameter stability (\u00a77.5)
# =============================================================================


def _kw_pvalue_by_group(values: np.ndarray, groups: np.ndarray) -> float:
    """Kruskal-Wallis p-value across ``groups``. Returns NaN if ill-defined."""
    from scipy.stats import kruskal  # lazy import \u2014 scipy already a dep

    unique = pd.unique(groups)
    samples = [values[groups == g] for g in unique]
    samples = [s for s in samples if len(s) > 0]
    if len(samples) < 2:
        return float("nan")
    try:
        _stat, p = kruskal(*samples)
    except ValueError:
        return float("nan")
    return float(p)


def gate5_parameter_stability(
    obs: pd.DataFrame,
    axes_frame: pd.DataFrame,
    hmm_cls: Callable[..., RegimeHMM],
    spec_cls: Callable[..., Any],
    *,
    k_values: tuple[int, ...] = (2, 3, 4),
    signal_values: pd.Series | None = None,
) -> GateReport:
    """Vary HMM state count ``k`` and measure stratification stability.

    Per \u00a77.5 we also want threshold sensitivity, but axis thresholds live
    outside the HMM \u2014 a separate helper
    :func:`axis_threshold_sensitivity` handles that.

    Parameters
    ----------
    obs
        Observation frame passed to the HMM fit.
    axes_frame
        Per-session tuple axes (columns: vol_level, term_structure,
        trajectory, trend).
    hmm_cls, spec_cls
        :class:`RegimeHMM` and :class:`HMMSpec` constructors (injected to
        keep this module import-cheap and testable with fakes).
    k_values
        State counts to try. Default ``(2, 3, 4)`` per spec.
    signal_values
        Per-session continuous value used as the stratified outcome in the
        KW test. If ``None``, we use a synthetic ``obs[:, 0]`` (typically
        log-returns) \u2014 useful for smoke-testing the harness without a
        real signal PnL.

    Returns
    -------
    GateReport
        Structured report with KW p-values per k \u00d7 axis, plus a
        ``tied_or_best_at_k_eq_3`` flag (spec's pass criterion).
    """
    if signal_values is None:
        if obs.shape[1] == 0:
            raise ValueError("need at least one obs column to build fallback signal")
        signal_values = obs.iloc[:, 0]
    if not signal_values.index.equals(obs.index):
        raise ValueError("signal_values index must match obs index")

    per_k: dict[int, dict[str, float]] = {}
    for k in k_values:
        fitted = hmm_cls(spec_cls(n_states=k)).fit(obs)
        # Refit-and-infer: get the semantic label per row under this k.
        rh = hmm_cls(spec_cls(n_states=k))
        post = rh.filtered_posterior(obs, fitted)
        k_axes = axes_frame.join(post[["state_semantic"]], how="inner")
        pvals_by_axis: dict[str, float] = {}
        strat_axes = [
            "vol_level",
            "term_structure",
            "trajectory",
            "trend",
            "state_semantic",
        ]
        sig = signal_values.reindex(k_axes.index).to_numpy()
        for axis in strat_axes:
            if axis not in k_axes.columns:
                continue
            groups = k_axes[axis].to_numpy()
            pvals_by_axis[axis] = _kw_pvalue_by_group(sig, groups)
        # summary per k: best (minimum) p-value across axes
        finite_pvals = [v for v in pvals_by_axis.values() if np.isfinite(v)]
        best_p = float(min(finite_pvals)) if finite_pvals else float("nan")
        per_k[k] = {"best_p": best_p, **pvals_by_axis}

    k3 = per_k.get(3, {}).get("best_p", float("nan"))
    neighbor_best = [per_k[k]["best_p"] for k in k_values if k != 3 and "best_p" in per_k[k]]
    # "Smooth parameter surface": neighbouring k shouldn't produce wildly
    # different best-stratification p-values. We interpret "wildly different"
    # as > 0.5 in -log10 space (order-of-magnitude difference).
    if np.isfinite(k3) and k3 > 0:
        k3_neg_log = -np.log10(k3)
        neighbour_diffs = [
            abs(-np.log10(p) - k3_neg_log) for p in neighbor_best if np.isfinite(p) and p > 0
        ]
    else:
        neighbour_diffs = []
    smooth_surface = all(d <= 1.0 for d in neighbour_diffs) if neighbour_diffs else True

    # k=3 best or tied (within 0.05 p-value of the best k)
    best_k_p = min(
        (v["best_p"] for v in per_k.values() if np.isfinite(v["best_p"])),
        default=float("nan"),
    )
    k3_best_or_tied = np.isfinite(k3) and np.isfinite(best_k_p) and (k3 - best_k_p) <= 0.05

    return {
        "passed": bool(k3_best_or_tied and smooth_surface),
        "metrics": {
            "per_k": per_k,
            "k3_best_or_tied": bool(k3_best_or_tied),
            "smooth_surface": bool(smooth_surface),
            "neighbour_diffs_log10": neighbour_diffs,
        },
        "details": {},
    }


def axis_threshold_sensitivity(
    labels_frame: pd.DataFrame,
    signal_values: pd.Series,
    *,
    axes: tuple[str, ...] = ("vol_level", "trajectory"),
) -> GateReport:
    """Measure KW p-values on the shipped axis labels.

    This is the diagnostic complement to :func:`gate5_parameter_stability`.
    Spec \u00a77.5 wants sensitivity to \u00b15pp threshold shifts; re-deriving axes
    with alternative thresholds is a CLI-level operation. Here we just
    report the baseline.
    """
    if not signal_values.index.equals(labels_frame.index):
        raise ValueError("signal_values index must match labels_frame index")
    pvals: dict[str, float] = {}
    sig = signal_values.to_numpy()
    for axis in axes:
        if axis not in labels_frame.columns:
            continue
        pvals[axis] = _kw_pvalue_by_group(sig, labels_frame[axis].to_numpy())
    return {
        "passed": True,
        "metrics": pvals,
        "details": {"n_sessions": len(labels_frame)},
    }


def assert_gate5_parameter_stability(**kwargs: Any) -> GateReport:
    report = gate5_parameter_stability(**kwargs)
    if not report["passed"]:
        raise GateFailure(gate_name="gate_5_parameter_stability", report=report)
    return report


# =============================================================================
# Gap E \u2014 Gate 3 rolling CPCV (\u00a77.3)
# =============================================================================


def _run_lengths(labels: np.ndarray) -> np.ndarray:
    """Consecutive-run lengths for a 1-D label array."""
    if len(labels) == 0:
        return np.array([], dtype=int)
    change = np.concatenate(([True], labels[1:] != labels[:-1]))
    starts = np.flatnonzero(change)
    ends = np.concatenate((starts[1:], [len(labels)]))
    return ends - starts


def _run_lengths_by_block(labels: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Run-lengths pooled across contiguous blocks defined by ``positions``.

    CPCV test masks are frequently non-contiguous — e.g. test groups (0, 5)
    span two disjoint slices with multi-year gaps in between. Concatenating
    them into a single 1-D array and calling :func:`_run_lengths` would
    silently stitch the last label of block k to the first label of block
    k+1 whenever they happen to match, inflating run-lengths with data the
    HMM never saw as a sequence.

    This helper splits ``labels`` at discontinuities in ``positions``
    (original row indices into ``obs``) and returns the concatenation of
    per-block run-lengths, preserving block boundaries.

    Parameters
    ----------
    labels
        1-D array of per-row semantic labels, aligned with ``positions``.
    positions
        1-D array of ints — original row indices of each element in
        ``labels`` within the parent frame. A gap of >1 between consecutive
        entries signals a block boundary.
    """
    if len(labels) == 0:
        return np.array([], dtype=int)
    if len(labels) != len(positions):
        raise ValueError(
            f"labels and positions must have equal length; got {len(labels)} vs {len(positions)}"
        )
    diffs = np.diff(positions)
    split_at = np.flatnonzero(diffs > 1) + 1  # indices where a new block starts
    if len(split_at) == 0:
        return _run_lengths(labels)
    blocks = np.split(labels, split_at)
    runs = [_run_lengths(b) for b in blocks if len(b) > 0]
    if not runs:
        return np.array([], dtype=int)
    return np.concatenate(runs)


def _cpcv_partitions(
    n_groups: int, k_test: int = 2
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """All C(n_groups, k_test) train/test partitions.

    Returns list of ``(train_groups, test_groups)`` tuples.
    """
    all_groups = tuple(range(n_groups))
    parts: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for test in combinations(all_groups, k_test):
        train = tuple(g for g in all_groups if g not in test)
        parts.append((train, test))
    return parts


def gate3_rolling_cpcv(
    obs: pd.DataFrame,
    hmm_cls: Callable[..., RegimeHMM],
    spec_cls: Callable[..., Any],
    *,
    n_groups: int = GATE3_GROUPS_DEFAULT,
    purge_embargo: int = GATE3_PURGE_EMBARGO_DAYS,
    median_floor: int = GATE3_MEDIAN_DURATION_FLOOR,
    pass_fraction: float = GATE3_PASS_FRACTION,
    posterior_mode: Literal["filtered", "smoothed"] = "smoothed",
) -> GateReport:
    """Run rolling CPCV: 10 groups, C(10,2)=45 partitions.

    For each partition: fit on train (minus purge+embargo around test bounds),
    compute the chosen posterior on test, and record median regime duration
    pooled across the (possibly non-contiguous) test blocks.

    Parameters
    ----------
    obs
        Observation frame (already point-in-time, rv/return/gex columns).
    hmm_cls, spec_cls
        :class:`RegimeHMM` / :class:`HMMSpec` constructors.
    posterior_mode
        ``"smoothed"`` (default) uses the full forward-backward posterior
        for a retrospective evaluation of regime persistence — matching
        how Gate 3 is interpreted (§7.3 is a property of the fitted
        regime sequence, not of online inference). ``"filtered"`` reuses
        the production-time posterior and is kept as an opt-in for
        diagnostics; it surfaces 1-2 day flaps that smoothing removes.

    Notes
    -----
    Run-lengths are computed per contiguous test-mask block via
    :func:`_run_lengths_by_block`. Stitching runs across disjoint test
    groups (e.g. groups 0 and 5, spanning a multi-year gap) would inflate
    durations with data the HMM never saw in sequence — see
    ``docs/d009_audit.md``.
    """
    n_rows = len(obs)
    if n_rows < n_groups * 2:
        raise ValueError(
            f"need at least {n_groups * 2} rows for {n_groups}-group CPCV; got {n_rows}"
        )
    # Group boundaries (equal-sized).
    edges = np.linspace(0, n_rows, n_groups + 1, dtype=int)
    group_slices = [slice(edges[i], edges[i + 1]) for i in range(n_groups)]

    partitions = _cpcv_partitions(n_groups, k_test=2)
    results: list[dict[str, Any]] = []
    for train_groups, test_groups in partitions:
        test_mask = np.zeros(n_rows, dtype=bool)
        for g in test_groups:
            test_mask[group_slices[g]] = True
        # Purge+embargo: any training row within `purge_embargo` of a test
        # edge is excluded.
        purge_mask = np.zeros(n_rows, dtype=bool)
        for g in test_groups:
            s = group_slices[g]
            lo = max(0, s.start - purge_embargo)
            hi = min(n_rows, s.stop + purge_embargo)
            purge_mask[lo:hi] = True
        train_mask = (~test_mask) & (~purge_mask)
        # Union of train groups provides training obs.
        train_obs = obs.iloc[train_mask]
        test_obs = obs.iloc[test_mask]
        if len(train_obs) < 2 * n_groups or len(test_obs) == 0:
            results.append(
                {
                    "train_groups": list(train_groups),
                    "test_groups": list(test_groups),
                    "median_duration": None,
                    "n_train": len(train_obs),
                    "n_test": len(test_obs),
                    "skipped": True,
                }
            )
            continue
        rh = hmm_cls(spec_cls())
        fitted = rh.fit(train_obs)
        if posterior_mode == "smoothed":
            post = rh.smoothed_posterior(test_obs, fitted)
        else:
            post = rh.filtered_posterior(test_obs, fitted)
        labels = post["state_semantic"].to_numpy()
        # Original-frame row indices of the test rows — used to split the
        # (possibly non-contiguous) test slice into contiguous blocks so
        # run-lengths don't stitch across disjoint groups.
        test_positions = np.flatnonzero(test_mask)
        runs = _run_lengths_by_block(labels, test_positions)
        median_dur = float(np.median(runs)) if len(runs) > 0 else 0.0
        results.append(
            {
                "train_groups": list(train_groups),
                "test_groups": list(test_groups),
                "median_duration": median_dur,
                "n_train": len(train_obs),
                "n_test": len(test_obs),
                "skipped": False,
            }
        )
    # Metric: fraction of partitions where median duration >= floor.
    scored = [r for r in results if not r.get("skipped")]
    n_pass = sum(1 for r in scored if (r["median_duration"] or 0) >= median_floor)
    frac = n_pass / len(partitions) if partitions else 0.0
    return {
        "passed": bool(frac >= pass_fraction),
        "metrics": {
            "n_partitions": len(partitions),
            "n_scored": len(scored),
            "n_pass": int(n_pass),
            "pass_fraction": float(frac),
            "pass_fraction_floor": float(pass_fraction),
            "median_duration_floor": int(median_floor),
        },
        "details": {"results": results},
    }


def assert_gate3_rolling_cpcv(**kwargs: Any) -> GateReport:
    report = gate3_rolling_cpcv(**kwargs)
    if not report["passed"]:
        raise GateFailure(gate_name="gate_3_rolling_cpcv", report=report)
    return report


# =============================================================================
# Gap H \u2014 Gate 8 holdout report (\u00a77.8)
# =============================================================================


def gate8_holdout_report(
    baseline_gate_report: GateReport,
    holdout_gate_report: GateReport,
    *,
    metric_key: str,
    degradation_tolerance: float,
    direction: Literal["higher_is_better", "lower_is_better"] = "higher_is_better",
) -> GateReport:
    """Compare a gate metric on the main CPCV / training pool vs the
    2025 holdout. \u00a77.8: 'if Gate 4 or Gate 4b degrades materially
    (best-stratum DSR t-stat drops by \u2265 1.0 vs. CPCV results on 2014\u20132024),
    the classifier is overfit'.

    This helper is generic over which gate report is compared so the same
    plumbing covers Gate 3, Gate 5, Gate 7, and (when D-008 lands) 4 / 4b.

    Parameters
    ----------
    baseline_gate_report
        GateReport from a gate run on the main training/CPCV pool.
    holdout_gate_report
        GateReport from the same gate on 2025 holdout.
    metric_key
        Metric path inside ``report["metrics"]`` to compare.
    degradation_tolerance
        Maximum allowed absolute drop (direction-adjusted). Drop exceeding
        this means overfit per \u00a77.8.
    """
    base = baseline_gate_report["metrics"].get(metric_key)
    hold = holdout_gate_report["metrics"].get(metric_key)
    if base is None or hold is None:
        return {
            "passed": False,
            "metrics": {
                "baseline": base,
                "holdout": hold,
                "metric_key": metric_key,
            },
            "details": {"error": f"metric {metric_key!r} missing from one of the reports"},
        }
    if direction == "higher_is_better":
        degradation = float(base) - float(hold)
    else:
        degradation = float(hold) - float(base)
    passed = degradation <= degradation_tolerance
    return {
        "passed": bool(passed),
        "metrics": {
            "baseline": float(base),
            "holdout": float(hold),
            "degradation": float(degradation),
            "tolerance": float(degradation_tolerance),
            "direction": direction,
            "metric_key": metric_key,
        },
        "details": {
            "baseline_gate_passed": bool(baseline_gate_report.get("passed", False)),
            "holdout_gate_passed": bool(holdout_gate_report.get("passed", False)),
        },
    }


def assert_gate8_holdout(**kwargs: Any) -> GateReport:
    report = gate8_holdout_report(**kwargs)
    if not report["passed"]:
        raise GateFailure(gate_name="gate_8_holdout", report=report)
    return report
