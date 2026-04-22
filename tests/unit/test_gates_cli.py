"""Unit tests for :mod:`optionsr.regime.gates_cli`.

Hermetic: a synthetic features parquet + a saved FittedHMM pickle live in
``tmp_path``. The CLI is invoked in-process via ``gates_cli.main``. We
verify argparse contract, structured report JSON output, exit codes (0
for pass / 1 for fail under enforce), and the ``--no-enforce`` escape.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optionsr.regime.gates_cli import build_parser, main
from optionsr.regime.hmm import HMMSpec, RegimeHMM

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_synthetic_features(tmp_path: Path) -> Path:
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
    path = tmp_path / "features.parquet"
    frame.to_parquet(path)
    return path


def _fit_and_save(features_path: Path, out: Path, n_states: int = 2) -> Path:
    """Fit a small HMM on the synthetic features and pickle it."""
    from optionsr.regime.hmm import build_observation_frame

    frame = pd.read_parquet(features_path)
    obs = build_observation_frame(frame)
    fitted = RegimeHMM(HMMSpec(n_states=n_states, seed=42)).fit(obs)
    out.parent.mkdir(parents=True, exist_ok=True)
    fitted.save(out)
    return out


@pytest.fixture
def features_path(tmp_path: Path) -> Path:
    return _make_synthetic_features(tmp_path)


@pytest.fixture
def fitted_path(features_path: Path, tmp_path: Path) -> Path:
    return _fit_and_save(features_path, tmp_path / "fitted.pkl")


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


def test_parser_stay_prob_requires_args() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["stay-prob"])


def test_parser_gate8_requires_all_flags() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["gate8"])


def test_parser_enforce_is_default_true() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "stay-prob",
            "--model",
            "/tmp/x.pkl",
            "--out",
            "/tmp/out.json",
        ]
    )
    assert args.enforce is True


def test_parser_no_enforce_flag() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "stay-prob",
            "--model",
            "/tmp/x.pkl",
            "--out",
            "/tmp/out.json",
            "--no-enforce",
        ]
    )
    assert args.enforce is False


# ---------------------------------------------------------------------------
# stay-prob subcommand (Gate D)
# ---------------------------------------------------------------------------


def test_stay_prob_writes_report_and_returns_zero_when_passing(
    fitted_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "stay_prob.json"
    rc = main(
        [
            "stay-prob",
            "--model",
            str(fitted_path),
            "--floor",
            "0.5",  # very lax, must pass
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    assert out.exists()
    report = json.loads(out.read_text())
    assert report["passed"] is True
    assert "stay_probs" in report["metrics"]


def test_stay_prob_returns_nonzero_when_failing_under_enforce(
    fitted_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "stay_prob_fail.json"
    rc = main(
        [
            "stay-prob",
            "--model",
            str(fitted_path),
            "--floor",
            "0.9999",  # impossibly high
            "--out",
            str(out),
        ]
    )
    assert rc == 1
    assert out.exists()
    report = json.loads(out.read_text())
    assert report["passed"] is False


def test_stay_prob_no_enforce_returns_zero_even_on_failure(
    fitted_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "stay_prob_lax.json"
    rc = main(
        [
            "stay-prob",
            "--model",
            str(fitted_path),
            "--floor",
            "0.9999",
            "--out",
            str(out),
            "--no-enforce",
        ]
    )
    assert rc == 0
    report = json.loads(out.read_text())
    assert report["passed"] is False


# ---------------------------------------------------------------------------
# gate8 subcommand (holdout degradation)
# ---------------------------------------------------------------------------


def test_gate8_passes_when_degradation_within_tolerance(tmp_path: Path) -> None:
    base = tmp_path / "base.json"
    hold = tmp_path / "hold.json"
    base.write_text(json.dumps({"passed": True, "metrics": {"pass_fraction": 0.8}}))
    hold.write_text(json.dumps({"passed": True, "metrics": {"pass_fraction": 0.75}}))
    out = tmp_path / "gate8.json"
    rc = main(
        [
            "gate8",
            "--baseline",
            str(base),
            "--holdout",
            str(hold),
            "--metric-key",
            "pass_fraction",
            "--tolerance",
            "0.1",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    report = json.loads(out.read_text())
    assert report["passed"] is True
    assert abs(report["metrics"]["degradation"] - 0.05) < 1e-9


def test_gate8_fails_when_degradation_exceeds_tolerance(tmp_path: Path) -> None:
    base = tmp_path / "base.json"
    hold = tmp_path / "hold.json"
    base.write_text(json.dumps({"passed": True, "metrics": {"pass_fraction": 0.8}}))
    hold.write_text(json.dumps({"passed": True, "metrics": {"pass_fraction": 0.3}}))
    out = tmp_path / "gate8.json"
    rc = main(
        [
            "gate8",
            "--baseline",
            str(base),
            "--holdout",
            str(hold),
            "--metric-key",
            "pass_fraction",
            "--tolerance",
            "0.1",
            "--out",
            str(out),
        ]
    )
    assert rc == 1
    report = json.loads(out.read_text())
    assert report["passed"] is False


def test_gate8_direction_lower_is_better(tmp_path: Path) -> None:
    """For a 'lower is better' metric (e.g. lag), holdout > baseline is the bad direction."""
    base = tmp_path / "base.json"
    hold = tmp_path / "hold.json"
    base.write_text(json.dumps({"passed": True, "metrics": {"median_lag": 2.0}}))
    hold.write_text(json.dumps({"passed": True, "metrics": {"median_lag": 8.0}}))
    out = tmp_path / "gate8_lower.json"
    rc = main(
        [
            "gate8",
            "--baseline",
            str(base),
            "--holdout",
            str(hold),
            "--metric-key",
            "median_lag",
            "--tolerance",
            "1.0",
            "--direction",
            "lower_is_better",
            "--out",
            str(out),
        ]
    )
    assert rc == 1
    report = json.loads(out.read_text())
    assert report["metrics"]["degradation"] == pytest.approx(6.0)


# ---------------------------------------------------------------------------
# gate7 subcommand end-to-end (small but real)
# ---------------------------------------------------------------------------


def test_gate7_end_to_end_on_synthetic_fit(
    features_path: Path, fitted_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "gate7.json"
    rc = main(
        [
            "gate7",
            "--features",
            str(features_path),
            "--model",
            str(fitted_path),
            # Lax thresholds so the test isn't flaky on noisy synthetic data.
            "--median-max",
            "30",
            "--p90-max",
            "60",
            "--persistence",
            "20",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    report = json.loads(out.read_text())
    assert "n_transitions" in report["metrics"]
