"""Unit tests for :mod:`optionsr.regime.refit`.

Covers:
- Schedule generator (first trading day of month, empty window, ordering)
- Version builder (format + determinism)
- Manifest I/O (round-trip, empty manifest)
- Pickle + metadata.json round-trip for a persisted fit
- Hungarian alignment invariance across refits
- \u00a77.9: stay-prob-floor gate failure blocks persistence (no manifest entry,
  no version dir, prior version preserved)
- Rolling window slicing boundaries
- Batch driver skip-vs-raise on gate failure

Uses the real `RegimeHMM` \u2014 short synthetic time series keep tests fast.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optionsr.regime.gates import GateFailure
from optionsr.regime.hmm import HMMSpec
from optionsr.regime.refit import (
    DEFAULT_ROLLING_YEARS,
    MANIFEST_FILENAME,
    RefitEntry,
    RefitManifest,
    _slice_training_window,
    build_version,
    load_fitted_version,
    load_manifest,
    refit_and_persist,
    refit_schedule,
    run_refit_schedule,
    save_manifest,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tiny_trading_calendar() -> pd.DatetimeIndex:
    """Business-day calendar 2024-01-01 through 2024-06-30."""
    return pd.bdate_range("2024-01-01", "2024-06-30", freq="B")


@pytest.fixture
def persistent_obs(tiny_trading_calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Synthetic 2-regime observations that the HMM latches onto cleanly.

    Alternating blocks of ~60 business days with very different means and
    variances. Expected per-state stay prob \u2248 (B-1)/B \u2248 0.983 which
    clears the 0.95 floor comfortably, so the refit gate passes on this
    fixture.
    """
    idx = pd.bdate_range("2022-01-03", "2024-12-31", freq="B")
    rng = np.random.default_rng(42)
    n = len(idx)
    block = 60
    rets = np.empty(n, dtype=float)
    sigma = np.empty(n, dtype=float)
    for start in range(0, n, block):
        end = min(start + block, n)
        is_low = ((start // block) % 2) == 0
        if is_low:
            sigma[start:end] = 0.004
            rets[start:end] = rng.normal(loc=0.0005, scale=0.004, size=end - start)
        else:
            sigma[start:end] = 0.025
            rets[start:end] = rng.normal(loc=-0.0005, scale=0.025, size=end - start)
    # rv_20d_log tracks the true regime volatility (smooth, persistent) so the
    # HMM has a strong, low-noise signal to separate states. Use the known
    # per-block sigma plus a small amount of jitter to mimic rolling-window rv.
    rv = np.log(sigma + 1e-8) + rng.normal(0, 0.05, n)
    return pd.DataFrame({"log_ret": rets, "rv_20d_log": rv}, index=idx)


# ---------------------------------------------------------------------------
# Schedule generator
# ---------------------------------------------------------------------------


def test_refit_schedule_basic(tiny_trading_calendar: pd.DatetimeIndex) -> None:
    out = refit_schedule(date(2024, 1, 1), date(2024, 3, 31), tiny_trading_calendar)
    # Jan, Feb, Mar  3 entries; first business day of each
    assert len(out) == 3
    assert out[0].month == 1
    assert out[1].month == 2
    assert out[2].month == 3
    # All strictly ascending
    assert out == sorted(out)


def test_refit_schedule_first_trading_day_of_month(
    tiny_trading_calendar: pd.DatetimeIndex,
) -> None:
    out = refit_schedule(date(2024, 1, 1), date(2024, 2, 15), tiny_trading_calendar)
    # First trading day of Jan 2024 is the 1st (bdate_range); Feb 1 is Thursday
    assert out == [date(2024, 1, 1), date(2024, 2, 1)]


def test_refit_schedule_window_outside_calendar(
    tiny_trading_calendar: pd.DatetimeIndex,
) -> None:
    # No overlap with any session
    out = refit_schedule(date(2025, 1, 1), date(2025, 1, 31), tiny_trading_calendar)
    assert out == []


def test_refit_schedule_end_before_start(
    tiny_trading_calendar: pd.DatetimeIndex,
) -> None:
    with pytest.raises(ValueError, match="precedes start"):
        refit_schedule(date(2024, 3, 1), date(2024, 1, 1), tiny_trading_calendar)


def test_refit_schedule_accepts_date_list(tiny_trading_calendar: pd.DatetimeIndex) -> None:
    cal_list = [ts.date() for ts in tiny_trading_calendar]
    out = refit_schedule(date(2024, 1, 1), date(2024, 2, 15), cal_list)
    assert out == [date(2024, 1, 1), date(2024, 2, 1)]


def test_refit_schedule_is_unique() -> None:
    # Even if calendar has duplicates, schedule is de-duplicated
    cal = [date(2024, 1, 2), date(2024, 1, 2), date(2024, 1, 3), date(2024, 2, 1)]
    out = refit_schedule(date(2024, 1, 1), date(2024, 2, 28), cal)
    assert out == [date(2024, 1, 2), date(2024, 2, 1)]


# ---------------------------------------------------------------------------
# Version builder
# ---------------------------------------------------------------------------


def test_build_version_format() -> None:
    assert build_version(date(2026, 4, 1), 3, 2) == "20260401_HMM3_OBS2"
    assert build_version(date(2018, 1, 2), 3, 3) == "20180102_HMM3_OBS3"
    assert build_version(date(2020, 12, 31), 2, 2) == "20201231_HMM2_OBS2"


def test_build_version_is_deterministic() -> None:
    fd = date(2026, 4, 1)
    assert build_version(fd, 3, 2) == build_version(fd, 3, 2)


# ---------------------------------------------------------------------------
# Manifest I/O
# ---------------------------------------------------------------------------


def test_load_empty_manifest(tmp_path: Path) -> None:
    m = load_manifest(tmp_path)
    assert isinstance(m, RefitManifest)
    assert m.entries == []
    assert m.latest is None


def test_save_and_load_manifest_round_trip(tmp_path: Path) -> None:
    entry = RefitEntry(
        version="20260401_HMM3_OBS2",
        fit_date=date(2026, 4, 1),
        train_start=date(2021, 4, 1),
        train_end=date(2026, 4, 1),
        n_states=3,
        obs_cols=("log_ret", "rv_20d_log"),
        seed=42,
        n_train_rows=1260,
        stay_probs=(0.96, 0.97, 0.96),
        permutation_from_prior=None,
        prior_version=None,
        fitted_path="20260401_HMM3_OBS2/fitted.pkl",
        created_at="2026-04-01T12:00:00+00:00",
        gates_passed={"stay_prob_floor": True},
    )
    m = RefitManifest(entries=[entry])
    save_manifest(m, tmp_path)
    assert (tmp_path / MANIFEST_FILENAME).exists()
    reloaded = load_manifest(tmp_path)
    assert len(reloaded.entries) == 1
    assert reloaded.entries[0].version == "20260401_HMM3_OBS2"
    assert reloaded.latest is not None
    assert reloaded.latest.stay_probs == (0.96, 0.97, 0.96)


def test_manifest_json_is_indented(tmp_path: Path) -> None:
    save_manifest(RefitManifest(entries=[]), tmp_path)
    content = (tmp_path / MANIFEST_FILENAME).read_text()
    # indented JSON is multiline
    assert "\n" in content


# ---------------------------------------------------------------------------
# Training window slicer
# ---------------------------------------------------------------------------


def test_slice_training_window_takes_last_n_years(persistent_obs: pd.DataFrame) -> None:
    window = _slice_training_window(persistent_obs, fit_date=date(2024, 12, 31), rolling_years=1)
    assert window.index[0].date() >= date(2023, 12, 31)
    assert window.index[-1].date() <= date(2024, 12, 31)


def test_slice_training_window_rejects_non_datetime_index() -> None:
    df = pd.DataFrame(
        {"log_ret": [0.1, 0.2], "rv_20d_log": [-4.6, -4.5]},
        index=[0, 1],
    )
    with pytest.raises(TypeError, match="DatetimeIndex"):
        _slice_training_window(df, fit_date=date(2024, 6, 30), rolling_years=5)


def test_slice_training_window_empty_raises(persistent_obs: pd.DataFrame) -> None:
    # Ask for a window far before the data
    with pytest.raises(ValueError, match="no observations"):
        _slice_training_window(persistent_obs, fit_date=date(2000, 1, 1), rolling_years=1)


# ---------------------------------------------------------------------------
# refit_and_persist end-to-end
# ---------------------------------------------------------------------------


def test_refit_and_persist_writes_version_dir(persistent_obs: pd.DataFrame, tmp_path: Path) -> None:
    entry = refit_and_persist(
        persistent_obs,
        fit_date=date(2024, 12, 31),
        manifest_dir=tmp_path,
        spec=HMMSpec(n_states=2),  # 2-state converges robustly on 2-regime synthetic
        rolling_years=2,
    )
    # Version dir + pickle + metadata exist
    vdir = tmp_path / entry.version
    assert vdir.is_dir()
    assert (vdir / "fitted.pkl").exists()
    assert (vdir / "metadata.json").exists()
    # Metadata round-trips
    md = json.loads((vdir / "metadata.json").read_text())
    assert md["version"] == entry.version
    assert md["n_states"] == 2
    # Pickle load returns a working FittedHMM
    fitted = load_fitted_version(tmp_path, entry.version)
    assert fitted.n_states == 2


def test_refit_appends_to_manifest(persistent_obs: pd.DataFrame, tmp_path: Path) -> None:
    entry1 = refit_and_persist(
        persistent_obs,
        fit_date=date(2024, 6, 3),
        manifest_dir=tmp_path,
        spec=HMMSpec(n_states=2),
        rolling_years=2,
    )
    entry2 = refit_and_persist(
        persistent_obs,
        fit_date=date(2024, 12, 2),
        manifest_dir=tmp_path,
        spec=HMMSpec(n_states=2),
        rolling_years=2,
    )
    m = load_manifest(tmp_path)
    assert len(m.entries) == 2
    assert m.entries[0].version == entry1.version
    assert m.entries[1].version == entry2.version
    # Second refit records prior_version
    assert m.entries[1].prior_version == entry1.version
    # Permutation shape matches k
    assert m.entries[1].permutation_from_prior is not None
    assert len(m.entries[1].permutation_from_prior) == 2


def test_refit_alignment_is_identity_on_stable_regime(
    persistent_obs: pd.DataFrame, tmp_path: Path
) -> None:
    """When re-fitting almost the same data, the Hungarian assignment should
    produce a valid permutation of ``range(k)`` and resolve to stable
    semantic labels (LOW_VOL / MID_VOL / HIGH_VOL) across both fits.

    The raw state indices may swap between runs depending on initialization;
    the correctness criterion is that the alignment step reconciles them.
    """
    refit_and_persist(
        persistent_obs,
        fit_date=date(2024, 6, 3),
        manifest_dir=tmp_path,
        spec=HMMSpec(n_states=2),
        rolling_years=2,
    )
    second = refit_and_persist(
        persistent_obs,
        fit_date=date(2024, 12, 2),
        manifest_dir=tmp_path,
        spec=HMMSpec(n_states=2),
        rolling_years=2,
    )
    # Permutation must be a valid permutation of range(k). Alignment itself
    # is validated by the Hungarian-algorithm unit tests in test_hmm.py;
    # here we just verify the refit persists a well-formed permutation
    # and that after alignment the stay-prob floor still passes on both fits.
    assert second.permutation_from_prior is not None
    assert sorted(second.permutation_from_prior) == [0, 1]
    m = load_manifest(tmp_path)
    assert len(m.entries) == 2
    assert all(all(p >= 0.95 for p in e.stay_probs) for e in m.entries)


# ---------------------------------------------------------------------------
# \u00a77.9 gate failure blocks persistence
# ---------------------------------------------------------------------------


def test_gate_failure_prevents_manifest_bump(tmp_path: Path) -> None:
    """Pure-noise data gives low stay probs; with the floor enforced the
    refit must raise GateFailure *and* leave no artifacts behind."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2024-01-01", "2024-12-31", freq="B")
    n = len(idx)
    rets = rng.normal(0, 0.01, n)
    obs = pd.DataFrame(
        {"log_ret": rets, "rv_20d_log": np.log(np.abs(rets) + 1e-6)},
        index=idx,
    )
    # Set a very high floor so every fit fails
    with pytest.raises(GateFailure) as exc:
        refit_and_persist(
            obs,
            fit_date=date(2024, 12, 31),
            manifest_dir=tmp_path,
            spec=HMMSpec(n_states=3),
            rolling_years=2,
            stay_prob_floor=0.9999,
        )
    assert exc.value.gate_name == "refit.stay_prob_floor"
    # No version dir created; no manifest written
    assert not (tmp_path / MANIFEST_FILENAME).exists()
    dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert dirs == []


def test_gate_failure_leaves_prior_intact(persistent_obs: pd.DataFrame, tmp_path: Path) -> None:
    """Successful prior fit must not be overwritten by a failed later fit."""
    good = refit_and_persist(
        persistent_obs,
        fit_date=date(2024, 6, 3),
        manifest_dir=tmp_path,
        spec=HMMSpec(n_states=2),
        rolling_years=2,
    )
    assert (tmp_path / good.version / "fitted.pkl").exists()
    # Now force a failure on the next refit with an impossible floor.
    with pytest.raises(GateFailure):
        refit_and_persist(
            persistent_obs,
            fit_date=date(2024, 12, 2),
            manifest_dir=tmp_path,
            spec=HMMSpec(n_states=2),
            rolling_years=2,
            stay_prob_floor=0.9999,
        )
    m = load_manifest(tmp_path)
    assert len(m.entries) == 1
    assert m.entries[0].version == good.version


def test_enforce_false_lets_low_stay_prob_through(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2024-01-01", "2024-12-31", freq="B")
    rets = rng.normal(0, 0.01, len(idx))
    obs = pd.DataFrame(
        {"log_ret": rets, "rv_20d_log": np.log(np.abs(rets) + 1e-6)},
        index=idx,
    )
    # Even with terrible regime structure, enforce=False persists the fit.
    entry = refit_and_persist(
        obs,
        fit_date=date(2024, 12, 31),
        manifest_dir=tmp_path,
        spec=HMMSpec(n_states=3),
        rolling_years=2,
        enforce_stay_prob_floor=False,
        stay_prob_floor=0.9999,
    )
    assert (tmp_path / entry.version / "fitted.pkl").exists()
    # Gate report is recorded as failed, but refit succeeded
    assert entry.gates_passed["stay_prob_floor"] is False


# ---------------------------------------------------------------------------
# Batch driver
# ---------------------------------------------------------------------------


def test_run_refit_schedule_raises_on_failure(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2024-01-01", "2024-06-30", freq="B")
    rets = rng.normal(0, 0.01, len(idx))
    obs = pd.DataFrame(
        {"log_ret": rets, "rv_20d_log": np.log(np.abs(rets) + 1e-6)},
        index=idx,
    )
    cal = pd.DatetimeIndex(idx)
    with pytest.raises(GateFailure):
        run_refit_schedule(
            obs,
            start=date(2024, 2, 1),
            end=date(2024, 3, 31),
            trading_calendar=cal,
            manifest_dir=tmp_path,
            spec=HMMSpec(n_states=3),
            rolling_years=1,
            on_failure="raise",
        )


def test_run_refit_schedule_skip_continues(persistent_obs: pd.DataFrame, tmp_path: Path) -> None:
    cal = pd.DatetimeIndex(persistent_obs.index)
    # Use 2-state on persistent obs so all refits succeed.
    m = run_refit_schedule(
        persistent_obs,
        start=date(2024, 1, 2),
        end=date(2024, 3, 31),
        trading_calendar=cal,
        manifest_dir=tmp_path,
        spec=HMMSpec(n_states=2),
        rolling_years=1,
        on_failure="skip",
    )
    assert len(m.entries) >= 2  # At least Feb + Mar fits


def test_default_rolling_years_matches_spec() -> None:
    assert DEFAULT_ROLLING_YEARS == 5
