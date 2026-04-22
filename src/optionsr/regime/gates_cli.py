"""CLI: run §7 regime gates on a fitted HMM + features frame.

Subcommands:

- ``stay-prob`` (Gate D, §4.2) - per-state stay probabilities vs the 0.95
  floor.
- ``gate3`` (§7.3) - rolling CPCV median-regime-duration.
- ``gate5`` (§7.5) - parameter-stability sweep across k ∈ {2, 3, 4}.
- ``gate7`` (§7.7) - filtered-vs-smoothed detection lag.
- ``gate8`` (§7.8) - compare a gate's metric on the main training pool
  against a 2025 holdout and flag material degradation.

Each subcommand writes a structured gate report to ``--out`` (JSON) and
exits non-zero if the gate fails and ``--enforce`` is set (default).

Examples
--------
Stay-prob floor on a saved fit::

    python -m optionsr.regime.gates_cli stay-prob \\
        --model ~/models/hmm_2014-2023.pkl \\
        --out ~/out/gates/stay_prob.json

Rolling CPCV on the full features frame::

    python -m optionsr.regime.gates_cli gate3 \\
        --features ~/data/optionsr/features/features_2018-01-02_2026-04-17.parquet \\
        --out ~/out/gates/gate3.json

Gate 8 holdout comparison (JSON files from prior gate runs)::

    python -m optionsr.regime.gates_cli gate8 \\
        --baseline ~/out/gates/gate3_train.json \\
        --holdout ~/out/gates/gate3_holdout.json \\
        --metric-key pass_fraction --tolerance 0.1 \\
        --direction higher_is_better \\
        --out ~/out/gates/gate8.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from optionsr.regime.axes import derive_tuple_frame
from optionsr.regime.gates import (
    GateReport,
    gate3_rolling_cpcv,
    gate5_parameter_stability,
    gate7_detection_lag,
    gate8_holdout_report,
    stay_prob_report,
)
from optionsr.regime.hmm import (
    FittedHMM,
    HMMSpec,
    RegimeHMM,
    build_observation_frame,
)
from optionsr.utils.logging import configure_logging, get_logger

log = get_logger(__name__)


def _parse_date(s: str) -> date:
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"invalid date {s!r}: expected YYYY-MM-DD") from e


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="optionsr.regime.gates_cli",
        description="Run §7 regime gates on a fitted HMM / features frame.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # -- stay-prob (Gate D) ---------------------------------------------------
    sp = sub.add_parser("stay-prob", help="Gate D: per-state stay probabilities vs floor.")
    sp.add_argument("--model", type=Path, required=True)
    sp.add_argument("--floor", type=float, default=0.95)
    sp.add_argument("--out", type=Path, required=True)
    sp.add_argument("--enforce", action="store_true", default=True)
    sp.add_argument("--no-enforce", dest="enforce", action="store_false")

    # -- gate3 (rolling CPCV) -------------------------------------------------
    g3 = sub.add_parser("gate3", help="Gate 3: rolling CPCV median regime duration (§7.3).")
    g3.add_argument("--features", type=Path, required=True)
    g3.add_argument("--start", type=_parse_date, default=None)
    g3.add_argument("--end", type=_parse_date, default=None)
    g3.add_argument("--n-states", type=int, default=3)
    g3.add_argument("--seed", type=int, default=42)
    g3.add_argument("--n-groups", type=int, default=10)
    g3.add_argument("--purge-embargo", type=int, default=21)
    g3.add_argument("--median-floor", type=int, default=30)
    g3.add_argument("--pass-fraction", type=float, default=35 / 45)
    g3.add_argument("--out", type=Path, required=True)
    g3.add_argument("--enforce", action="store_true", default=True)
    g3.add_argument("--no-enforce", dest="enforce", action="store_false")

    # -- gate5 (parameter stability) ------------------------------------------
    g5 = sub.add_parser("gate5", help="Gate 5: parameter stability sweep (§7.5).")
    g5.add_argument("--features", type=Path, required=True)
    g5.add_argument("--start", type=_parse_date, default=None)
    g5.add_argument("--end", type=_parse_date, default=None)
    g5.add_argument(
        "--k-values",
        type=str,
        default="2,3,4",
        help="Comma-separated state counts to try (default 2,3,4).",
    )
    g5.add_argument("--seed", type=int, default=42)
    g5.add_argument("--out", type=Path, required=True)
    g5.add_argument("--enforce", action="store_true", default=True)
    g5.add_argument("--no-enforce", dest="enforce", action="store_false")

    # -- gate7 (detection lag) ------------------------------------------------
    g7 = sub.add_parser("gate7", help="Gate 7: filtered-vs-smoothed detection lag (§7.7).")
    g7.add_argument("--features", type=Path, required=True)
    g7.add_argument("--model", type=Path, required=True)
    g7.add_argument("--start", type=_parse_date, default=None)
    g7.add_argument("--end", type=_parse_date, default=None)
    g7.add_argument("--median-max", type=int, default=3)
    g7.add_argument("--p90-max", type=int, default=10)
    g7.add_argument("--persistence", type=int, default=20)
    g7.add_argument("--out", type=Path, required=True)
    g7.add_argument("--enforce", action="store_true", default=True)
    g7.add_argument("--no-enforce", dest="enforce", action="store_false")

    # -- gate8 (holdout degradation) ------------------------------------------
    g8 = sub.add_parser("gate8", help="Gate 8: holdout degradation check (§7.8).")
    g8.add_argument("--baseline", type=Path, required=True, help="JSON from a prior gate run.")
    g8.add_argument(
        "--holdout", type=Path, required=True, help="JSON from the same gate on holdout."
    )
    g8.add_argument("--metric-key", required=True)
    g8.add_argument("--tolerance", type=float, required=True)
    g8.add_argument(
        "--direction",
        choices=("higher_is_better", "lower_is_better"),
        default="higher_is_better",
    )
    g8.add_argument("--out", type=Path, required=True)
    g8.add_argument("--enforce", action="store_true", default=True)
    g8.add_argument("--no-enforce", dest="enforce", action="store_false")

    return p


def _load_obs(path: Path, start: date | None, end: date | None) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"features parquet {path} does not have a DatetimeIndex")
    obs = build_observation_frame(frame)
    if start is not None:
        obs = obs.loc[obs.index >= pd.Timestamp(start)]
    if end is not None:
        obs = obs.loc[obs.index <= pd.Timestamp(end)]
    if obs.empty:
        raise ValueError(f"no observations in window [{start}, {end}]")
    return obs


def _write_report(out: Path, report: GateReport) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str))


def _exit_code(report: GateReport, enforce: bool) -> int:
    if enforce and not bool(report.get("passed", False)):
        return 1
    return 0


def _cmd_stay_prob(args: argparse.Namespace) -> int:
    fitted = FittedHMM.load(args.model)
    report = stay_prob_report(fitted, floor=args.floor)
    _write_report(args.out, report)
    log.info(
        "gates_cli.stay_prob.done",
        passed=bool(report.get("passed", False)),
        min_stay=report["metrics"]["min_stay"],
    )
    return _exit_code(report, args.enforce)


def _cmd_gate3(args: argparse.Namespace) -> int:
    obs = _load_obs(args.features, args.start, args.end)

    def _hmm_cls(spec: HMMSpec) -> RegimeHMM:
        return RegimeHMM(spec)

    def _spec_cls(**kw: Any) -> HMMSpec:
        return HMMSpec(n_states=kw.get("n_states", args.n_states), seed=args.seed)

    report = gate3_rolling_cpcv(
        obs,
        hmm_cls=_hmm_cls,
        spec_cls=_spec_cls,
        n_groups=args.n_groups,
        purge_embargo=args.purge_embargo,
        median_floor=args.median_floor,
        pass_fraction=args.pass_fraction,
    )
    _write_report(args.out, report)
    log.info(
        "gates_cli.gate3.done",
        passed=bool(report.get("passed", False)),
        pass_fraction=report["metrics"]["pass_fraction"],
    )
    return _exit_code(report, args.enforce)


def _cmd_gate5(args: argparse.Namespace) -> int:
    obs = _load_obs(args.features, args.start, args.end)
    # Load raw features too, for axes derivation.
    frame = pd.read_parquet(args.features)
    axes_frame = derive_tuple_frame(frame)
    axes_frame = axes_frame.reindex(obs.index)

    k_values = tuple(int(x.strip()) for x in args.k_values.split(","))

    def _hmm_cls(spec: HMMSpec) -> RegimeHMM:
        return RegimeHMM(spec)

    def _spec_cls(**kw: Any) -> HMMSpec:
        return HMMSpec(n_states=kw["n_states"], seed=args.seed)

    report = gate5_parameter_stability(
        obs,
        axes_frame=axes_frame,
        hmm_cls=_hmm_cls,
        spec_cls=_spec_cls,
        k_values=k_values,
    )
    _write_report(args.out, report)
    log.info(
        "gates_cli.gate5.done",
        passed=bool(report.get("passed", False)),
        k3_best_or_tied=report["metrics"]["k3_best_or_tied"],
    )
    return _exit_code(report, args.enforce)


def _cmd_gate7(args: argparse.Namespace) -> int:
    obs = _load_obs(args.features, args.start, args.end)
    fitted = FittedHMM.load(args.model)
    rh = RegimeHMM(HMMSpec(n_states=fitted.n_states, seed=fitted.seed))
    filt = rh.filtered_posterior(obs, fitted)["state_semantic"]
    smooth = rh.smoothed_posterior(obs, fitted)["state_semantic"]
    report = gate7_detection_lag(
        filt,
        smooth,
        persistence=args.persistence,
        median_max=args.median_max,
        p90_max=args.p90_max,
    )
    _write_report(args.out, report)
    log.info(
        "gates_cli.gate7.done",
        passed=bool(report.get("passed", False)),
        median_lag=report["metrics"].get("median_lag"),
        p90_lag=report["metrics"].get("p90_lag"),
    )
    return _exit_code(report, args.enforce)


def _cmd_gate8(args: argparse.Namespace) -> int:
    baseline = json.loads(args.baseline.read_text())
    holdout = json.loads(args.holdout.read_text())
    report = gate8_holdout_report(
        baseline_gate_report=baseline,
        holdout_gate_report=holdout,
        metric_key=args.metric_key,
        degradation_tolerance=args.tolerance,
        direction=args.direction,
    )
    _write_report(args.out, report)
    log.info(
        "gates_cli.gate8.done",
        passed=bool(report.get("passed", False)),
        degradation=report["metrics"].get("degradation"),
    )
    return _exit_code(report, args.enforce)


_CMDS = {
    "stay-prob": _cmd_stay_prob,
    "gate3": _cmd_gate3,
    "gate5": _cmd_gate5,
    "gate7": _cmd_gate7,
    "gate8": _cmd_gate8,
}


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    handler = _CMDS.get(args.cmd)
    if handler is None:
        raise AssertionError(f"unknown subcommand {args.cmd!r}")
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
