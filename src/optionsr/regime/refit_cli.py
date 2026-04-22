"""CLI: monthly refit driver for the regime HMM (§4.2, §7.9, §10).

Two subcommands:

- ``schedule`` - print the list of scheduled fit dates over a window.
- ``run`` - drive :func:`run_refit_schedule` on a features parquet and
  persist versioned fits to a manifest directory.

Examples
--------
Print the scheduled fit dates::

    python -m optionsr.regime.refit_cli schedule \\
        --features ~/data/optionsr/features/features_2018-01-02_2026-04-17.parquet \\
        --start 2018-01-02 --end 2024-12-31

Run monthly refits into a manifest dir, skipping dates that fail the
stay-prob floor gate::

    python -m optionsr.regime.refit_cli run \\
        --features ~/data/optionsr/features/features_2018-01-02_2026-04-17.parquet \\
        --start 2018-01-02 --end 2024-12-31 \\
        --manifest-dir ~/models/refits/ \\
        --rolling-years 5 --n-states 3 --on-failure skip
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from optionsr.regime.hmm import HMMSpec, build_observation_frame
from optionsr.regime.refit import (
    DEFAULT_ROLLING_YEARS,
    load_manifest,
    refit_schedule,
    run_refit_schedule,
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
        prog="optionsr.regime.refit_cli",
        description="Monthly refit driver for the regime HMM (§4.2, §7.9, §10).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sch = sub.add_parser("schedule", help="Print scheduled fit dates for a window.")
    sch.add_argument("--features", type=Path, required=True)
    sch.add_argument("--start", type=_parse_date, required=True)
    sch.add_argument("--end", type=_parse_date, required=True)

    run = sub.add_parser("run", help="Run monthly refits and persist versioned fits.")
    run.add_argument("--features", type=Path, required=True)
    run.add_argument("--start", type=_parse_date, required=True)
    run.add_argument("--end", type=_parse_date, required=True)
    run.add_argument("--manifest-dir", type=Path, required=True)
    run.add_argument("--rolling-years", type=int, default=DEFAULT_ROLLING_YEARS)
    run.add_argument("--n-states", type=int, default=3)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument(
        "--on-failure",
        choices=("raise", "skip"),
        default="raise",
        help=(
            "Behaviour when the stay-prob floor gate fails: 'raise' aborts "
            "the run (default, CI-safe), 'skip' logs and continues."
        ),
    )
    run.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to write a run summary JSON.",
    )

    return p


def _load_features(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"features parquet {path} does not have a DatetimeIndex")
    return build_observation_frame(frame)


def _cmd_schedule(args: argparse.Namespace) -> int:
    obs = _load_features(args.features)
    cal = pd.DatetimeIndex(obs.index)
    dates = refit_schedule(args.start, args.end, cal)
    for d in dates:
        sys.stdout.write(d.isoformat() + "\n")
    log.info(
        "refit_cli.schedule",
        n_dates=len(dates),
        start=args.start.isoformat(),
        end=args.end.isoformat(),
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    obs = _load_features(args.features)
    cal = pd.DatetimeIndex(obs.index)
    spec = HMMSpec(n_states=args.n_states, seed=args.seed)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest = run_refit_schedule(
        obs,
        start=args.start,
        end=args.end,
        trading_calendar=cal,
        manifest_dir=args.manifest_dir,
        spec=spec,
        rolling_years=args.rolling_years,
        on_failure=args.on_failure,
    )
    # Post-run reload in case we hit on_failure=skip and `run_refit_schedule`
    # returned the manifest pre-skip.
    manifest = load_manifest(args.manifest_dir)
    n_persisted = len(manifest.entries)
    n_scheduled = len(refit_schedule(args.start, args.end, cal))
    summary = {
        "n_scheduled": n_scheduled,
        "n_persisted": n_persisted,
        "n_skipped": n_scheduled - n_persisted,
        "manifest_dir": str(args.manifest_dir),
        "latest_version": (manifest.entries[-1].version if manifest.entries else None),
        "on_failure": args.on_failure,
    }
    log.info("refit_cli.run.done", **summary)
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True))
    # Non-zero exit when skips occurred and the user asked to raise; but since
    # on_failure=raise would have already re-raised, we only reach here on skip
    # or full success. Return 0 for both.
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    if args.cmd == "schedule":
        return _cmd_schedule(args)
    if args.cmd == "run":
        return _cmd_run(args)
    raise AssertionError(f"unknown subcommand {args.cmd!r}")


if __name__ == "__main__":
    sys.exit(main())
