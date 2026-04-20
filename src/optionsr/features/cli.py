"""CLI: build a feature frame and persist it to local Parquet.

Usage:
    python -m optionsr.features.cli --start 2020-01-01 --end 2024-12-31
    python -m optionsr.features.cli --start 2023-01-01 --end 2023-12-31 \\
        --out ~/data/optionsr/features

Emits one Parquet file named `features_{start}_{end}.parquet`. The output
directory defaults to `$OPTIONSR_DATA_DIR/features` (from `.env`), falling
back to `~/data/optionsr/features`.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date, datetime
from pathlib import Path

from optionsr.features.pipeline import FeatureFrameSpec, FeaturePipeline
from optionsr.utils.logging import configure_logging, get_logger

log = get_logger(__name__)


def _parse_date(s: str) -> date:
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"invalid date {s!r}: expected YYYY-MM-DD") from e


def _default_out_dir() -> Path:
    root = os.environ.get("OPTIONSR_DATA_DIR") or str(Path.home() / "data" / "optionsr")
    return Path(root).expanduser() / "features"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="optionsr.features.cli",
        description="Build and persist the OptionsR baseline feature frame.",
    )
    p.add_argument("--start", type=_parse_date, required=True, help="Start date (YYYY-MM-DD).")
    p.add_argument("--end", type=_parse_date, required=True, help="End date (YYYY-MM-DD).")
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: $OPTIONSR_DATA_DIR/features or ~/data/optionsr/features).",
    )
    p.add_argument("--ticker", default="SPY", help="Anchor ticker (default: SPY).")
    return p


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    if args.start > args.end:
        log.error("bad_date_range", start=str(args.start), end=str(args.end))
        return 2

    out_dir = args.out.expanduser() if args.out else _default_out_dir()
    spec = FeatureFrameSpec(start=args.start, end=args.end, ticker_spy=args.ticker)
    with FeaturePipeline(spec=spec) as pipeline:
        frame = pipeline.build()
        path = pipeline.write_parquet(frame, out_dir)
    log.info("cli_done", path=str(path), rows=len(frame))
    print(str(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
