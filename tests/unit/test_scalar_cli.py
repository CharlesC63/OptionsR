"""Unit tests for the Risk-Agent scalar CLI (`optionsr.risk.scalar_cli`).

Mirrors the `test_label_cli.py` pattern: argparse contract + end-to-end CLI
against a tmp-path label parquet. Hermetic — no Polygon/Theta/fitted HMM
needed; we synthesize a valid label frame in fixtures.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optionsr.risk.scalar import compute_scalar
from optionsr.risk.scalar_cli import build_parser, main


@pytest.fixture
def synthetic_labels() -> pd.DataFrame:
    """A small valid label frame. Matches the labeling-pipeline output schema
    for the columns the scalar CLI actually uses."""
    idx = pd.date_range("2024-01-02", periods=30, freq="B")
    rng = np.random.default_rng(0)
    states = rng.choice(["LOW_VOL", "MID_VOL", "HIGH_VOL_STRESS"], size=len(idx), p=[0.4, 0.4, 0.2])
    return pd.DataFrame(
        {
            "state_hmm": rng.integers(0, 3, size=len(idx)),
            "state_semantic": states,
            "confidence": rng.uniform(0.5, 1.0, size=len(idx)),
            "label_type": "filtered",
            "vol_level": rng.choice(["LOW", "MID", "HIGH", "STRESS"], size=len(idx)),
            "term_structure": rng.choice(["CONTANGO", "FLAT", "BACKWARDATION"], size=len(idx)),
            "trajectory": rng.choice(["COMPRESSING", "STABLE", "EXPANDING"], size=len(idx)),
            "trend": rng.choice(["UP", "SIDEWAYS", "DOWN"], size=len(idx)),
            "available_at": pd.DatetimeIndex(idx).tz_localize("UTC") + pd.Timedelta(hours=21),
        },
        index=idx,
    )


def _write(tmp_path: Path, labels: pd.DataFrame) -> Path:
    path = tmp_path / "labels.parquet"
    labels.to_parquet(path, engine="pyarrow", compression="zstd")
    return path


# ---------- Parser contract ----------


def test_parser_rejects_unknown_subcommand() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["nope"])


def test_parser_requires_labels() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["apply"])


def test_parser_rejects_out_dir_and_out_file_together() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "apply",
                "--labels",
                "l.parquet",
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
            "apply",
            "--labels",
            str(tmp_path / "l.parquet"),
            "--clip-confidence",
            "--start",
            "2024-01-02",
            "--end",
            "2024-12-31",
            "--no-write",
        ]
    )
    assert args.cmd == "apply"
    assert args.clip_confidence is True
    assert args.start.isoformat() == "2024-01-02"
    assert args.no_write is True


# ---------- End-to-end CLI ----------


def test_cli_apply_writes_parquet_to_out_dir(
    tmp_path: Path, synthetic_labels: pd.DataFrame
) -> None:
    labels_path = _write(tmp_path, synthetic_labels)
    out_dir = tmp_path / "risk"

    rc = main(["apply", "--labels", str(labels_path), "--out-dir", str(out_dir)])
    assert rc == 0

    matches = list(out_dir.glob("risk_labels_*.parquet"))
    assert len(matches) == 1
    out = pd.read_parquet(matches[0])
    for col in ("semantic_scalar", "confidence_scalar", "risk_scalar"):
        assert col in out.columns
    # All original columns survive.
    for col in synthetic_labels.columns:
        assert col in out.columns


def test_cli_apply_writes_to_explicit_out_file(
    tmp_path: Path, synthetic_labels: pd.DataFrame
) -> None:
    labels_path = _write(tmp_path, synthetic_labels)
    out_file = tmp_path / "nested" / "custom.parquet"

    rc = main(["apply", "--labels", str(labels_path), "--out-file", str(out_file)])
    assert rc == 0
    assert out_file.exists()
    out = pd.read_parquet(out_file)
    assert "risk_scalar" in out.columns


def test_cli_apply_no_write_skips_disk(tmp_path: Path, synthetic_labels: pd.DataFrame) -> None:
    labels_path = _write(tmp_path, synthetic_labels)
    out_dir = tmp_path / "risk"

    rc = main(["apply", "--labels", str(labels_path), "--out-dir", str(out_dir), "--no-write"])
    assert rc == 0
    assert not out_dir.exists()


def test_cli_apply_empty_window_returns_nonzero(
    tmp_path: Path, synthetic_labels: pd.DataFrame
) -> None:
    labels_path = _write(tmp_path, synthetic_labels)

    rc = main(
        [
            "apply",
            "--labels",
            str(labels_path),
            "--start",
            "1999-01-01",
            "--end",
            "1999-12-31",
            "--no-write",
        ]
    )
    assert rc == 2


def test_cli_apply_matches_in_process_pipeline(
    tmp_path: Path, synthetic_labels: pd.DataFrame
) -> None:
    """Parquet round-trip must equal per-row `compute_scalar` values."""
    labels_path = _write(tmp_path, synthetic_labels)
    out_dir = tmp_path / "risk"

    rc = main(["apply", "--labels", str(labels_path), "--out-dir", str(out_dir)])
    assert rc == 0
    disk = pd.read_parquet(next(out_dir.glob("risk_labels_*.parquet")))

    for i, (_, row) in enumerate(synthetic_labels.iterrows()):
        expected = compute_scalar(row["state_semantic"], float(row["confidence"]))
        assert disk["risk_scalar"].iloc[i] == pytest.approx(expected)


def test_cli_apply_with_clip_confidence_handles_drift(tmp_path: Path) -> None:
    """Row with confidence slightly above 1 succeeds only with --clip-confidence."""
    idx = pd.date_range("2024-01-02", periods=2, freq="B")
    labels = pd.DataFrame(
        {
            "state_semantic": ["LOW_VOL", "MID_VOL"],
            "confidence": [1.0 + 1e-9, 0.8],
        },
        index=idx,
    )
    labels_path = _write(tmp_path, labels)
    out_dir = tmp_path / "risk"

    # Without --clip-confidence the drift surfaces as a raised ValueError
    # from apply_scalar (rather than a non-zero return code). That's the
    # "loud surface" behavior we want for posterior drift.
    with pytest.raises(ValueError, match="out of"):
        main(["apply", "--labels", str(labels_path), "--no-write"])

    rc = main(
        [
            "apply",
            "--labels",
            str(labels_path),
            "--out-dir",
            str(out_dir),
            "--clip-confidence",
        ]
    )
    assert rc == 0
