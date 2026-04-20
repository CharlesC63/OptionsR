"""CLI: fit and run inference for the 3-state Gaussian HMM (§4).

Two subcommands:

- ``fit`` — fit an HMM on a features parquet and save a pickled
  :class:`FittedHMM` artifact.
- ``infer`` — load a saved fit and produce a filtered or smoothed
  posterior for a date range (or the full features frame).

Examples
--------
Fit on 2014-2023, save to models dir::

    python -m optionsr.regime.hmm_cli fit \\
        --features ~/data/optionsr/features/features_2014-01-02_2024-12-31.parquet \\
        --train-start 2014-01-02 --train-end 2023-12-31 \\
        --out ~/models/hmm_2014-2023.pkl

Infer filtered posterior on 2024 holdout::

    python -m optionsr.regime.hmm_cli infer \\
        --features ~/data/optionsr/features/features_2014-01-02_2024-12-31.parquet \\
        --model ~/models/hmm_2014-2023.pkl \\
        --start 2024-01-02 --end 2024-12-31 \\
        --mode filtered \\
        --out ~/out/posterior_2024.parquet
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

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
        prog="optionsr.regime.hmm_cli",
        description="Fit / run inference for the 3-state Gaussian HMM (§4).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # fit
    fit_p = sub.add_parser("fit", help="Fit an HMM and save the artifact.")
    fit_p.add_argument("--features", type=Path, required=True)
    fit_p.add_argument("--train-start", type=_parse_date, required=True)
    fit_p.add_argument("--train-end", type=_parse_date, required=True)
    fit_p.add_argument("--out", type=Path, required=True)
    fit_p.add_argument("--seed", type=int, default=42)
    fit_p.add_argument("--max-iter", type=int, default=100)
    fit_p.add_argument("--tol", type=float, default=1e-4)

    # infer
    inf_p = sub.add_parser("infer", help="Run filtered or smoothed inference over a date range.")
    inf_p.add_argument("--features", type=Path, required=True)
    inf_p.add_argument("--model", type=Path, required=True)
    inf_p.add_argument("--start", type=_parse_date, default=None)
    inf_p.add_argument("--end", type=_parse_date, default=None)
    inf_p.add_argument("--mode", choices=("filtered", "smoothed"), default="filtered")
    inf_p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output parquet path. If omitted, a summary is printed.",
    )

    return p


def _load_features_and_obs(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"features parquet {path} does not have a DatetimeIndex")
    return build_observation_frame(frame)


def _cmd_fit(args: argparse.Namespace) -> int:
    obs = _load_features_and_obs(args.features)
    train = obs.loc[pd.Timestamp(args.train_start) : pd.Timestamp(args.train_end)]
    if train.empty:
        log.error(
            "hmm_cli.fit.empty_train",
            train_start=str(args.train_start),
            train_end=str(args.train_end),
        )
        return 2

    spec = HMMSpec(seed=args.seed, max_iter=args.max_iter, tol=args.tol)
    rh = RegimeHMM(spec)
    fitted = rh.fit(train)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fitted.save(args.out)
    log.info(
        "hmm_cli.fit.saved",
        path=str(args.out),
        n_train=len(train),
        semantic=fitted.semantic_mapping(),
    )
    return 0


def _cmd_infer(args: argparse.Namespace) -> int:
    obs = _load_features_and_obs(args.features)
    fitted = FittedHMM.load(args.model)
    start = pd.Timestamp(args.start) if args.start else obs.index.min()
    end = pd.Timestamp(args.end) if args.end else obs.index.max()
    window = obs.loc[start:end]
    if window.empty:
        log.error("hmm_cli.infer.empty_window", start=str(start), end=str(end))
        return 2

    rh = RegimeHMM(HMMSpec(seed=fitted.seed))
    if args.mode == "filtered":
        post = rh.filtered_posterior(window, fitted)
    else:
        post = rh.smoothed_posterior(window, fitted)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        post.to_parquet(args.out)
        log.info(
            "hmm_cli.infer.saved",
            path=str(args.out),
            n_rows=len(post),
            mode=args.mode,
        )
    else:
        counts = post["state_semantic"].value_counts().to_dict()
        log.info(
            "hmm_cli.infer.summary",
            n_rows=len(post),
            mode=args.mode,
            semantic_counts=counts,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    if args.cmd == "fit":
        return _cmd_fit(args)
    if args.cmd == "infer":
        return _cmd_infer(args)
    raise AssertionError(f"unknown subcommand {args.cmd!r}")


if __name__ == "__main__":
    sys.exit(main())
