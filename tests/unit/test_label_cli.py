"""Unit tests for the regime-labeling CLI (`optionsr.regime.label_cli`).

Scope:
- Argparse contract (required args, mutually-exclusive out flags, date parsing).
- End-to-end `label` command on a hermetic synthetic feature frame + fitted HMM
  (no Polygon / no Theta): CLI returns 0, writes a parquet at the expected
  path, and the parquet round-trips to the same frame the pipeline produces
  in-process.
- Failure modes: empty window returns non-zero; --no-write skips disk.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optionsr.regime.hmm import OBS_COLS, FittedHMM, HMMSpec, RegimeHMM
from optionsr.regime.label_cli import build_parser, main

# ---------- Fixtures (mirror test_labeling.py so behaviors stay in sync) ----------


def _fit_2dim_from_synthetic() -> FittedHMM:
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
def synthetic_features() -> pd.DataFrame:
    idx = pd.date_range("2021-01-04", periods=300, freq="B")
    rng = np.random.default_rng(1)
    log_ret = rng.normal(0.0003, 0.01, len(idx))
    close = 400.0 * np.exp(np.cumsum(log_ret))
    rv = 0.10 + 0.05 * rng.uniform(0, 1, len(idx))

    frame = pd.DataFrame(index=idx)
    frame["spy_close"] = close
    frame["spy_rv_20d"] = rv
    warmup = np.arange(len(idx)) < 50
    frame["vix_proxy_pctile_252"] = np.where(warmup, np.nan, 0.10)
    frame["vix_term_ratio"] = np.where(warmup, np.nan, 0.90)
    frame["rv_trajectory_10d_tercile"] = np.where(warmup, np.nan, 1.0)
    frame["spy_ema20"] = 500.0
    frame["spy_ema50"] = 450.0
    frame["spy_ema20_slope"] = 0.01
    frame["available_at"] = pd.DatetimeIndex(frame.index).tz_localize("UTC") + pd.Timedelta(
        hours=21
    )
    return frame


# ---------- Parser contract ----------


def test_parser_rejects_unknown_subcommand() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["nope"])


def test_parser_requires_features_and_model() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["label"])


def test_parser_rejects_out_dir_and_out_file_together() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "label",
                "--features",
                "f.parquet",
                "--model",
                "m.pkl",
                "--out-dir",
                "a",
                "--out-file",
                "b.parquet",
            ]
        )


def test_parser_parses_dates_and_flags(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "label",
            "--features",
            str(tmp_path / "f.parquet"),
            "--model",
            str(tmp_path / "m.pkl"),
            "--include-gex",
            "--start",
            "2024-01-02",
            "--end",
            "2024-12-31",
            "--no-write",
        ]
    )
    assert args.cmd == "label"
    assert args.include_gex is True
    assert args.start.isoformat() == "2024-01-02"
    assert args.end.isoformat() == "2024-12-31"
    assert args.no_write is True


def test_parser_rejects_bad_date() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "label",
                "--features",
                "f.parquet",
                "--model",
                "m.pkl",
                "--start",
                "not-a-date",
            ]
        )


# ---------- End-to-end CLI ----------


def _write_inputs(
    tmp_path: Path,
    features: pd.DataFrame,
    fitted: FittedHMM,
) -> tuple[Path, Path]:
    feat_path = tmp_path / "features.parquet"
    model_path = tmp_path / "model.pkl"
    features.to_parquet(feat_path, engine="pyarrow", compression="zstd")
    fitted.save(model_path)
    return feat_path, model_path


def test_cli_label_writes_parquet_to_out_dir(
    tmp_path: Path, fitted_2dim: FittedHMM, synthetic_features: pd.DataFrame
) -> None:
    feat_path, model_path = _write_inputs(tmp_path, synthetic_features, fitted_2dim)
    out_dir = tmp_path / "labels"

    rc = main(
        [
            "label",
            "--features",
            str(feat_path),
            "--model",
            str(model_path),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    # write_parquet names file regime_labels_{start}_{end}.parquet.
    matches = list(out_dir.glob("regime_labels_*.parquet"))
    assert len(matches) == 1
    labels = pd.read_parquet(matches[0])
    # Sanity: filtered-only invariant, valid cols present.
    assert (labels["label_type"] == "filtered").all()
    for col in ("state_semantic", "vol_level", "term_structure", "trajectory", "trend"):
        assert col in labels.columns


def test_cli_label_writes_to_explicit_out_file(
    tmp_path: Path, fitted_2dim: FittedHMM, synthetic_features: pd.DataFrame
) -> None:
    feat_path, model_path = _write_inputs(tmp_path, synthetic_features, fitted_2dim)
    out_file = tmp_path / "nested" / "custom_name.parquet"

    rc = main(
        [
            "label",
            "--features",
            str(feat_path),
            "--model",
            str(model_path),
            "--out-file",
            str(out_file),
        ]
    )
    assert rc == 0
    assert out_file.exists()
    labels = pd.read_parquet(out_file)
    assert len(labels) > 0


def test_cli_label_no_write_skips_disk(
    tmp_path: Path, fitted_2dim: FittedHMM, synthetic_features: pd.DataFrame
) -> None:
    feat_path, model_path = _write_inputs(tmp_path, synthetic_features, fitted_2dim)
    out_dir = tmp_path / "labels"

    rc = main(
        [
            "label",
            "--features",
            str(feat_path),
            "--model",
            str(model_path),
            "--out-dir",
            str(out_dir),
            "--no-write",
        ]
    )
    assert rc == 0
    assert not out_dir.exists()


def test_cli_label_empty_window_returns_nonzero(
    tmp_path: Path, fitted_2dim: FittedHMM, synthetic_features: pd.DataFrame
) -> None:
    feat_path, model_path = _write_inputs(tmp_path, synthetic_features, fitted_2dim)

    rc = main(
        [
            "label",
            "--features",
            str(feat_path),
            "--model",
            str(model_path),
            "--start",
            "1999-01-01",
            "--end",
            "1999-12-31",
            "--no-write",
        ]
    )
    assert rc == 2


def test_cli_label_matches_in_process_pipeline(
    tmp_path: Path, fitted_2dim: FittedHMM, synthetic_features: pd.DataFrame
) -> None:
    """CLI output must equal what `RegimeLabelingPipeline.label` produces directly."""
    from optionsr.regime.labeling import RegimeLabelingPipeline, RegimeLabelingSpec

    feat_path, model_path = _write_inputs(tmp_path, synthetic_features, fitted_2dim)
    out_dir = tmp_path / "labels"

    rc = main(
        [
            "label",
            "--features",
            str(feat_path),
            "--model",
            str(model_path),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    disk = pd.read_parquet(next(out_dir.glob("regime_labels_*.parquet")))

    pipeline = RegimeLabelingPipeline(fitted_2dim, RegimeLabelingSpec(include_gex=False))
    in_mem = pipeline.label(synthetic_features)

    # Same index, same state_hmm, same axes. (Parquet may reorder columns,
    # so compare on the shared column set.)
    shared = sorted(set(disk.columns) & set(in_mem.columns))
    # Drop index freq metadata which doesn't survive the parquet round-trip.
    disk_idx = disk.copy()
    disk_idx.index = pd.DatetimeIndex(disk_idx.index, freq=None)
    in_mem_idx = in_mem.copy()
    in_mem_idx.index = pd.DatetimeIndex(in_mem_idx.index, freq=None)
    pd.testing.assert_frame_equal(
        disk_idx[shared].sort_index(),
        in_mem_idx[shared].sort_index(),
        check_dtype=False,  # parquet round-trip can widen int64 -> int32, etc.
    )
