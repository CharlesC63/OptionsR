"""CLI: compute the ZNTH baseline regime for a single session.

Usage:
    python -m optionsr.regime.cli --date 2024-03-15
    python -m optionsr.regime.cli --date 2024-03-15 \\
        --features ~/data/optionsr/features/features_2020-01-01_2024-12-31.parquet

If `--features` is not provided, the CLI builds a minimal feature frame
on the fly (just enough history to compute SMA(200) and stabilise Wilder
indicators). Prefer `--features` once a Parquet frame is cached locally;
it is ~100x faster and doesn't hit Polygon.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from optionsr.features.pipeline import FeatureFrameSpec, FeaturePipeline
from optionsr.regime.baseline import classify_row
from optionsr.utils.logging import configure_logging, get_logger

log = get_logger(__name__)


def _parse_date(s: str) -> date:
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"invalid date {s!r}: expected YYYY-MM-DD") from e


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="optionsr.regime.cli",
        description="Compute the ZNTH baseline regime for one session.",
    )
    p.add_argument("--date", type=_parse_date, required=True, help="Session date (YYYY-MM-DD).")
    p.add_argument(
        "--features",
        type=Path,
        default=None,
        help="Path to a pre-built features Parquet file. If omitted, a frame "
        "is built on the fly (slower; hits Polygon).",
    )
    return p


def _load_features(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    # Parquet will have preserved the DatetimeIndex; make it tz-naive to
    # match what the pipeline produces when writing.
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"features parquet {path} does not have a DatetimeIndex")
    return frame


def _build_minimal_frame(session: date) -> pd.DataFrame:
    # SMA(200) needs ~200 trading days back; add generous buffer for
    # Wilder indicator warmup and weekends/holidays.
    start = session - timedelta(days=500)
    spec = FeatureFrameSpec(start=start, end=session)
    with FeaturePipeline(spec=spec) as pipeline:
        return pipeline.build()


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    session = pd.Timestamp(args.date)

    if args.features:
        frame = _load_features(args.features)
        if session not in frame.index:
            log.error(
                "session_not_in_features",
                session=str(args.date),
                features_path=str(args.features),
                index_min=str(frame.index.min().date()),
                index_max=str(frame.index.max().date()),
            )
            return 2
    else:
        frame = _build_minimal_frame(args.date)
        if session not in frame.index:
            log.error("session_not_a_trading_day", session=str(args.date))
            return 2

    row = frame.loc[session]
    regime = classify_row(row)
    out = {
        "as_of": args.date.isoformat(),
        "baseline_regime": regime,
        "baseline_conditions": {
            "spy_close": float(row["spy_close"]),
            "spy_sma_200": float(row["spy_sma_200"]),
            "spy_vs_sma200": 1 if row["spy_close"] > row["spy_sma_200"] else -1,
            "adx_14": float(row["adx_14"]),
            "rsi_2": float(row["rsi_2"]),
        },
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
