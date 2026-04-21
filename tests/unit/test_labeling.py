"""Unit tests for the regime labeling pipeline (§5).

The pipeline is thin glue: it builds HMM observations, runs the filtered
posterior, and joins the four-axis tuple. Tests pin the structural contract:

- Output frame contains HMM posterior cols + semantic label + tuple axes.
- `label_type` is always the string "filtered" (§7.1 Gate 1 invariant).
- Rows missing any required input (warmup) are dropped.
- Spec/fitted-HMM dimensionality mismatch raises.

We use a hand-built `FittedHMM` and a deterministic synthetic feature frame
so the test is hermetic — no pomegranate fit, no Polygon.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optionsr.regime.hmm import OBS_COLS, OBS_COLS_WITH_GEX, FittedHMM, HMMSpec, RegimeHMM
from optionsr.regime.labeling import RegimeLabelingPipeline, RegimeLabelingSpec


def _fit_2dim_from_synthetic() -> FittedHMM:
    """Fit a real 2-dim HMM on a short synthetic series.

    Cheaper than hand-constructing a FittedHMM with valid pomegranate
    parameters (the Dense model's covariance layout is version-sensitive).
    """
    rng = np.random.default_rng(0)
    n = 400
    mus_ret = np.array([5e-4, 2e-4, -5e-4])
    mus_logvol = np.array([-2.80, -2.30, -1.70])
    sigs_ret = np.array([0.005, 0.010, 0.025])
    sigs_logvol = np.array([0.08, 0.10, 0.15])
    trans = np.array([[0.97, 0.025, 0.005], [0.03, 0.94, 0.03], [0.01, 0.04, 0.95]])
    states = np.empty(n, dtype=int)
    states[0] = 0
    for t in range(1, n):
        states[t] = rng.choice(3, p=trans[states[t - 1]])
    ret = rng.normal(mus_ret[states], sigs_ret[states])
    rv = rng.normal(mus_logvol[states], sigs_logvol[states])
    idx = pd.date_range("2020-01-02", periods=n, freq="B")
    obs = pd.DataFrame({"log_ret": ret, "rv_20d_log": rv}, index=idx)
    return RegimeHMM(HMMSpec(seed=42, obs_cols=OBS_COLS)).fit(obs)


@pytest.fixture(scope="module")
def fitted_2dim() -> FittedHMM:
    return _fit_2dim_from_synthetic()


@pytest.fixture
def feature_frame() -> pd.DataFrame:
    """Synthetic feature frame that carries every column the pipeline needs.

    The HMM observations are derived from `spy_close` and `spy_rv_20d`; the
    tuple axes need the six columns in `REQUIRED_FEATURES`. We don't require
    the values to make regime sense — only their shapes and no-NaN status
    on the target window.
    """
    idx = pd.date_range("2021-01-04", periods=300, freq="B")
    rng = np.random.default_rng(1)
    # SPY close: geometric-brownian-ish walk so rv_20d is positive.
    log_ret = rng.normal(0.0003, 0.01, len(idx))
    close = 400.0 * np.exp(np.cumsum(log_ret))
    # Plausible realized-vol series, always > 0.
    rv = 0.10 + 0.05 * rng.uniform(0, 1, len(idx))

    frame = pd.DataFrame(index=idx)
    frame["spy_close"] = close
    frame["spy_rv_20d"] = rv
    # Tuple-axes required columns. Mostly constants in the filled band so
    # every axis produces a single deterministic label. The first 50 rows
    # have NaN for the percentile/tercile to simulate warmup.
    frame["vix_proxy_pctile_252"] = np.where(np.arange(len(idx)) < 50, np.nan, 0.10)  # LOW
    frame["vix_term_ratio"] = np.where(np.arange(len(idx)) < 50, np.nan, 0.90)  # CONTANGO
    frame["rv_trajectory_10d_tercile"] = np.where(np.arange(len(idx)) < 50, np.nan, 1.0)  # STABLE
    frame["spy_ema20"] = 500.0
    frame["spy_ema50"] = 450.0
    frame["spy_ema20_slope"] = 0.01  # positive → UP with ema20>ema50

    # available_at: session close UTC for the NYSE date.
    frame["available_at"] = pd.DatetimeIndex(frame.index).tz_localize("UTC") + pd.Timedelta(
        hours=21
    )
    return frame


def test_label_frame_has_expected_columns(
    fitted_2dim: FittedHMM, feature_frame: pd.DataFrame
) -> None:
    pipe = RegimeLabelingPipeline(fitted_2dim, RegimeLabelingSpec(include_gex=False))
    labels = pipe.label(feature_frame)
    # HMM posterior columns + axes + available_at.
    required_cols = {
        "state_hmm",
        "state_semantic",
        "confidence",
        "label_type",
        "vol_level",
        "term_structure",
        "trajectory",
        "trend",
        "available_at",
    }
    assert required_cols.issubset(set(labels.columns))
    # p_state_{k} columns exist for every state.
    for k in range(fitted_2dim.n_states):
        assert f"p_state_{k}" in labels.columns


def test_label_type_is_filtered_everywhere(
    fitted_2dim: FittedHMM, feature_frame: pd.DataFrame
) -> None:
    """§7.1 Gate 1 invariant — no smoothed labels may leak downstream."""
    pipe = RegimeLabelingPipeline(fitted_2dim)
    labels = pipe.label(feature_frame)
    assert (labels["label_type"] == "filtered").all()


def test_warmup_rows_dropped(fitted_2dim: FittedHMM, feature_frame: pd.DataFrame) -> None:
    """Rows with NaN tuple axes (first 50 of the fixture) are not in the output."""
    pipe = RegimeLabelingPipeline(fitted_2dim)
    labels = pipe.label(feature_frame)
    # Fixture has NaN axes for indices 0..49 plus row 0 drop from log_ret.
    # So output must start at or after index 50 of the original frame.
    expected_first = feature_frame.index[50]
    assert labels.index.min() >= expected_first
    # Output length = len(input) - 50 warmup rows - 1 for log_ret diff.
    assert len(labels) == len(feature_frame) - 50


def test_tuple_axes_values_match_constant_inputs(
    fitted_2dim: FittedHMM, feature_frame: pd.DataFrame
) -> None:
    """Fixture feeds constant feature inputs → output axes are all same label."""
    pipe = RegimeLabelingPipeline(fitted_2dim)
    labels = pipe.label(feature_frame)
    assert (labels["vol_level"] == "LOW").all()
    assert (labels["term_structure"] == "CONTANGO").all()
    assert (labels["trajectory"] == "STABLE").all()
    assert (labels["trend"] == "UP").all()


def test_spec_mismatch_raises_on_gex_flag(fitted_2dim: FittedHMM) -> None:
    """Fitting a 2-dim HMM but asking the pipeline for 3-dim must fail early."""
    with pytest.raises(ValueError, match="include_gex"):
        RegimeLabelingPipeline(fitted_2dim, RegimeLabelingSpec(include_gex=True))


def test_missing_required_tuple_column_raises(
    fitted_2dim: FittedHMM, feature_frame: pd.DataFrame
) -> None:
    bad = feature_frame.drop(columns=["vix_term_ratio"])
    pipe = RegimeLabelingPipeline(fitted_2dim)
    with pytest.raises(KeyError, match="vix_term_ratio"):
        pipe.label(bad)


def test_output_index_is_subset_of_feature_index(
    fitted_2dim: FittedHMM, feature_frame: pd.DataFrame
) -> None:
    pipe = RegimeLabelingPipeline(fitted_2dim)
    labels = pipe.label(feature_frame)
    assert labels.index.isin(feature_frame.index).all()


def test_confidence_is_valid_probability(
    fitted_2dim: FittedHMM, feature_frame: pd.DataFrame
) -> None:
    pipe = RegimeLabelingPipeline(fitted_2dim)
    labels = pipe.label(feature_frame)
    assert (labels["confidence"] >= 0).all()
    assert (labels["confidence"] <= 1 + 1e-6).all()  # softmax → bounded


def test_fitted_obs_cols_must_match_gex_spec() -> None:
    """A 3-dim fitted HMM with include_gex=False must also raise."""
    # Build a dummy fitted with 3-dim obs_cols. Means shape is (n_states, n_obs).
    fitted_3dim = FittedHMM(
        means=np.zeros((3, 3)),
        variances=np.ones((3, 3)),
        start_log_probs=np.log(np.ones(3) / 3),
        log_transition=np.log(np.eye(3) * 0.95 + 0.025),
        obs_cols=OBS_COLS_WITH_GEX,
        seed=42,
    )
    with pytest.raises(ValueError, match="include_gex"):
        RegimeLabelingPipeline(fitted_3dim, RegimeLabelingSpec(include_gex=False))
