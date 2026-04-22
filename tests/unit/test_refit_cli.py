"""Unit tests for :mod:`optionsr.regime.refit_cli`.

Hermetic: a synthetic features parquet is written to ``tmp_path`` and
the CLI is invoked in-process via :func:`optionsr.regime.refit_cli.main`.
No network, no disk I/O outside ``tmp_path``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optionsr.regime.refit_cli import build_parser, main

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _write_features_parquet(path: Path) -> pd.DataFrame:
    """Write a feature parquet that :func:`build_observation_frame` consumes.

    ``build_observation_frame`` requires ``spy_close`` and ``spy_rv_20d``.
    We synthesize block-structured regimes with two different volatilities
    so the HMM can latch onto the persistent structure.
    """
    idx = pd.bdate_range("2022-01-03", "2024-12-31", freq="B")
    rng = np.random.default_rng(42)
    n = len(idx)
    block = 60
    rets = np.empty(n, dtype=float)
    rv = np.empty(n, dtype=float)
    for start in range(0, n, block):
        end = min(start + block, n)
        is_low = ((start // block) % 2) == 0
        if is_low:
            rets[start:end] = rng.normal(0.0005, 0.004, end - start)
            rv[start:end] = 0.004 + rng.normal(0, 0.0001, end - start)
        else:
            rets[start:end] = rng.normal(-0.0005, 0.025, end - start)
            rv[start:end] = 0.025 + rng.normal(0, 0.0005, end - start)
    close = 400.0 * np.exp(np.cumsum(rets))
    frame = pd.DataFrame({"spy_close": close, "spy_rv_20d": np.abs(rv)}, index=idx)
    frame.to_parquet(path)
    return frame


@pytest.fixture
def features_parquet(tmp_path: Path) -> Path:
    path = tmp_path / "features.parquet"
    _write_features_parquet(path)
    return path


# ---------------------------------------------------------------------------
# Parser contract
# ---------------------------------------------------------------------------


def test_parser_requires_subcommand() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_parser_rejects_unknown_subcommand() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["nope"])


def test_parser_schedule_requires_args() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["schedule"])


def test_parser_run_requires_args() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["run"])


def test_parser_schedule_parses_dates(features_parquet: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "schedule",
            "--features",
            str(features_parquet),
            "--start",
            "2024-01-01",
            "--end",
            "2024-03-31",
        ]
    )
    assert args.cmd == "schedule"
    assert str(args.start) == "2024-01-01"


def test_parser_rejects_invalid_date() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "schedule",
                "--features",
                "/tmp/nope.parquet",
                "--start",
                "not-a-date",
                "--end",
                "2024-03-31",
            ]
        )


# ---------------------------------------------------------------------------
# `schedule` subcommand
# ---------------------------------------------------------------------------


def test_schedule_prints_first_trading_days(
    features_parquet: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(
        [
            "schedule",
            "--features",
            str(features_parquet),
            "--start",
            "2024-01-01",
            "--end",
            "2024-03-31",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    # The CLI writes ISO-8601 dates directly to stdout; structured log lines
    # may also land on stdout depending on log sink \u2014 we look only at the
    # YYYY-MM-DD entries.
    date_lines = [
        ln for ln in captured.out.splitlines() if len(ln) == 10 and ln[4] == "-" and ln[7] == "-"
    ]
    # Jan, Feb, Mar first trading days
    assert date_lines == ["2024-01-01", "2024-02-01", "2024-03-01"]


def test_schedule_empty_window_prints_nothing(
    features_parquet: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(
        [
            "schedule",
            "--features",
            str(features_parquet),
            "--start",
            "2100-01-01",
            "--end",
            "2100-01-31",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    date_lines = [
        ln for ln in captured.out.splitlines() if len(ln) == 10 and ln[4] == "-" and ln[7] == "-"
    ]
    assert date_lines == []


# ---------------------------------------------------------------------------
# `run` subcommand
# ---------------------------------------------------------------------------


def test_run_persists_versions_and_writes_summary(features_parquet: Path, tmp_path: Path) -> None:
    manifest_dir = tmp_path / "manifest"
    summary_path = tmp_path / "summary.json"
    rc = main(
        [
            "run",
            "--features",
            str(features_parquet),
            "--start",
            "2024-01-01",
            "--end",
            "2024-03-31",
            "--manifest-dir",
            str(manifest_dir),
            "--rolling-years",
            "1",
            "--n-states",
            "2",
            "--on-failure",
            "skip",
            "--summary-json",
            str(summary_path),
        ]
    )
    assert rc == 0
    assert manifest_dir.is_dir()
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text())
    assert summary["n_scheduled"] == 3
    # Should have persisted at least one fit; on-failure=skip allows <3
    assert summary["n_persisted"] >= 1
    assert summary["n_skipped"] == summary["n_scheduled"] - summary["n_persisted"]
    # Manifest file exists when any entry was persisted
    if summary["n_persisted"] > 0:
        assert (manifest_dir / "manifest.json").exists()


def test_run_raises_on_impossible_floor(features_parquet: Path, tmp_path: Path) -> None:
    """Feeding noise in a tiny training window yields low stay-probs.

    With ``on-failure=raise`` a ``GateFailure`` bubbles up out of ``main``
    (the CLI does not silently swallow it).
    """
    # Write a pathological features parquet where the HMM cannot fit 3 states
    # with stay probs >= 0.95: short window, pure noise.
    pure_noise_path = tmp_path / "noise.parquet"
    idx = pd.bdate_range("2024-01-01", "2024-06-30", freq="B")
    rng = np.random.default_rng(0)
    rets = rng.normal(0, 0.01, len(idx))
    rv = np.abs(rng.normal(0.01, 0.001, len(idx)))
    close = 400.0 * np.exp(np.cumsum(rets))
    pd.DataFrame({"spy_close": close, "spy_rv_20d": rv}, index=idx).to_parquet(pure_noise_path)

    from optionsr.regime.gates import GateFailure

    manifest_dir = tmp_path / "manifest_raise"
    with pytest.raises(GateFailure):
        main(
            [
                "run",
                "--features",
                str(pure_noise_path),
                "--start",
                "2024-02-01",
                "--end",
                "2024-03-31",
                "--manifest-dir",
                str(manifest_dir),
                "--rolling-years",
                "1",
                "--n-states",
                "3",
                "--on-failure",
                "raise",
            ]
        )
