"""Unit tests for the signal-library CLI (`optionsr.signals.signal_cli`).

Mirrors the `test_scalar_cli.py` / `test_label_cli.py` pattern: argparse
contract + end-to-end CLI against a tmp-path label parquet and a tmp-path
YAML library. Hermetic — no Polygon/Theta/fitted HMM needed; we synthesize a
valid label frame and a minimal 2-signal library in fixtures.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optionsr.signals.signal_cli import build_parser, main


@pytest.fixture
def synthetic_labels() -> pd.DataFrame:
    """Small valid label frame covering every enum value at least once."""
    idx = pd.date_range("2024-01-02", periods=30, freq="B")
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "state_hmm": rng.integers(0, 3, size=len(idx)),
            "state_semantic": rng.choice(
                ["LOW_VOL", "MID_VOL", "HIGH_VOL_STRESS"], size=len(idx), p=[0.4, 0.4, 0.2]
            ),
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


@pytest.fixture
def synthetic_library(tmp_path: Path) -> Path:
    """A two-signal library with non-overlapping preconditions."""
    lib = tmp_path / "library"
    lib.mkdir()
    (lib / "bullish.yaml").write_text(
        "signal_id: bullish\n"
        "description: Long-biased\n"
        "regime_preconditions:\n"
        "  trend: [UP]\n"
        "  state_semantic: [LOW_VOL, MID_VOL]\n",
        encoding="utf-8",
    )
    (lib / "neutral.yaml").write_text(
        "signal_id: neutral\ndescription: Always-on\n",
        encoding="utf-8",
    )
    return lib


def _write_labels(tmp_path: Path, labels: pd.DataFrame) -> Path:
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
        parser.parse_args(["evaluate"])


def test_parser_out_dir_and_out_file_mutually_exclusive(tmp_path: Path) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "evaluate",
                "--labels",
                str(tmp_path / "x.parquet"),
                "--out-dir",
                str(tmp_path),
                "--out-file",
                str(tmp_path / "y.parquet"),
            ]
        )


def test_parser_accepts_date_args(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "evaluate",
            "--labels",
            str(tmp_path / "x.parquet"),
            "--start",
            "2024-01-03",
            "--end",
            "2024-12-31",
        ]
    )
    assert args.start.isoformat() == "2024-01-03"
    assert args.end.isoformat() == "2024-12-31"


def test_parser_rejects_bad_date_format(tmp_path: Path) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "evaluate",
                "--labels",
                str(tmp_path / "x.parquet"),
                "--start",
                "01-02-2024",
            ]
        )


# ---------- End-to-end CLI ----------


def test_cli_no_write_returns_zero(
    tmp_path: Path, synthetic_labels: pd.DataFrame, synthetic_library: Path
) -> None:
    labels_path = _write_labels(tmp_path, synthetic_labels)
    rc = main(
        [
            "evaluate",
            "--labels",
            str(labels_path),
            "--library",
            str(synthetic_library),
            "--no-write",
        ]
    )
    assert rc == 0


def test_cli_out_dir_writes_expected_filename(
    tmp_path: Path, synthetic_labels: pd.DataFrame, synthetic_library: Path
) -> None:
    labels_path = _write_labels(tmp_path, synthetic_labels)
    out_dir = tmp_path / "out"
    rc = main(
        [
            "evaluate",
            "--labels",
            str(labels_path),
            "--library",
            str(synthetic_library),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    start_str = synthetic_labels.index.min().date().isoformat()
    end_str = synthetic_labels.index.max().date().isoformat()
    expected = out_dir / f"signal_eligibility_{start_str}_{end_str}.parquet"
    assert expected.exists()
    out = pd.read_parquet(expected)
    assert "signal_bullish" in out.columns
    assert "signal_neutral" in out.columns
    assert "regime_eligible_signals" in out.columns
    # Gate-1 discipline: every row still labeled filtered.
    assert (out["label_type"] == "filtered").all()
    # Neutral signal has no preconditions -> eligible on every row.
    assert out["signal_neutral"].all()


def test_cli_out_file_writes_exact_path(
    tmp_path: Path, synthetic_labels: pd.DataFrame, synthetic_library: Path
) -> None:
    labels_path = _write_labels(tmp_path, synthetic_labels)
    out_file = tmp_path / "custom.parquet"
    rc = main(
        [
            "evaluate",
            "--labels",
            str(labels_path),
            "--library",
            str(synthetic_library),
            "--out-file",
            str(out_file),
        ]
    )
    assert rc == 0
    assert out_file.exists()


def test_cli_start_end_narrows_window(
    tmp_path: Path, synthetic_labels: pd.DataFrame, synthetic_library: Path
) -> None:
    labels_path = _write_labels(tmp_path, synthetic_labels)
    rc = main(
        [
            "evaluate",
            "--labels",
            str(labels_path),
            "--library",
            str(synthetic_library),
            "--start",
            "2024-01-10",
            "--end",
            "2024-01-20",
            "--out-file",
            str(tmp_path / "narrow.parquet"),
        ]
    )
    assert rc == 0
    out = pd.read_parquet(tmp_path / "narrow.parquet")
    assert out.index.min() >= pd.Timestamp("2024-01-10")
    assert out.index.max() <= pd.Timestamp("2024-01-20")


def test_cli_empty_window_returns_nonzero(
    tmp_path: Path, synthetic_labels: pd.DataFrame, synthetic_library: Path
) -> None:
    labels_path = _write_labels(tmp_path, synthetic_labels)
    rc = main(
        [
            "evaluate",
            "--labels",
            str(labels_path),
            "--library",
            str(synthetic_library),
            "--start",
            "2030-01-01",
            "--end",
            "2030-12-31",
            "--no-write",
        ]
    )
    assert rc == 2


def test_cli_raises_loudly_on_smoothed_rows(
    tmp_path: Path, synthetic_labels: pd.DataFrame, synthetic_library: Path
) -> None:
    # Flip one row to smoothed; default CLI invocation must raise.
    smoothed = synthetic_labels.copy()
    smoothed.iloc[5, smoothed.columns.get_loc("label_type")] = "smoothed"
    labels_path = _write_labels(tmp_path, smoothed)
    with pytest.raises(ValueError, match="label_type"):
        main(
            [
                "evaluate",
                "--labels",
                str(labels_path),
                "--library",
                str(synthetic_library),
                "--no-write",
            ]
        )


def test_cli_allow_smoothed_bypass(
    tmp_path: Path, synthetic_labels: pd.DataFrame, synthetic_library: Path
) -> None:
    # Same as above, but --allow-smoothed makes it pass.
    smoothed = synthetic_labels.copy()
    smoothed.iloc[5, smoothed.columns.get_loc("label_type")] = "smoothed"
    labels_path = _write_labels(tmp_path, smoothed)
    rc = main(
        [
            "evaluate",
            "--labels",
            str(labels_path),
            "--library",
            str(synthetic_library),
            "--allow-smoothed",
            "--no-write",
        ]
    )
    assert rc == 0


def test_cli_with_shipped_library(tmp_path: Path, synthetic_labels: pd.DataFrame) -> None:
    """Sanity: CLI runs against the real v0 library."""
    shipped = Path(__file__).resolve().parents[2] / "configs" / "signal_library"
    labels_path = _write_labels(tmp_path, synthetic_labels)
    rc = main(
        [
            "evaluate",
            "--labels",
            str(labels_path),
            "--library",
            str(shipped),
            "--out-file",
            str(tmp_path / "shipped.parquet"),
        ]
    )
    assert rc == 0
    out = pd.read_parquet(tmp_path / "shipped.parquet")
    for expected_col in (
        "signal_vrp_short_premium_v1",
        "signal_bull_put_spread_v1",
        "signal_bull_call_spread_v1",
        "regime_eligible_signals",
    ):
        assert expected_col in out.columns
