"""CLI: evaluate a signal library against a regime-label parquet (§9.1).

Single subcommand:

- ``evaluate`` — load a label parquet and a YAML signal library directory,
  compute per-signal eligibility + a per-row ``regime_eligible_signals`` list
  column, and write an augmented parquet at
  ``{out-dir}/signal_eligibility_{start}_{end}.parquet`` (or an explicit
  ``--out-file``). Matches ``scalar_cli.py`` / ``label_cli.py`` ergonomics.

Example — evaluate the shipped v0 signal library against the short-window
regime label frame::

    python -m optionsr.signals.signal_cli evaluate \\
        --labels  data/optionsr/regime_labels/regime_labels_2024-01-03_2026-04-17.parquet \\
        --library configs/signal_library \\
        --out-dir data/optionsr/signal_eligibility

The input parquet must carry ``label_type="filtered"`` on every row, plus
every tuple axis referenced by any loaded signal. All original columns pass
through unchanged; one ``signal_{signal_id}`` bool column per spec plus a
single ``regime_eligible_signals`` list column are appended at the end.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from optionsr.signals.spec import SignalSpec, apply_signals, load_signal_library
from optionsr.utils.logging import configure_logging, get_logger

log = get_logger(__name__)


def _parse_date(s: str) -> date:
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"invalid date {s!r}: expected YYYY-MM-DD") from e


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="optionsr.signals.signal_cli",
        description="Evaluate a signal library against a regime-label parquet (§9.1).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    ep = sub.add_parser(
        "evaluate",
        help="Append per-signal eligibility columns to a label frame.",
    )
    ep.add_argument(
        "--labels",
        type=Path,
        required=True,
        help="Path to a regime-label parquet (from `python -m optionsr.regime.label_cli`).",
    )
    ep.add_argument(
        "--library",
        type=Path,
        default=Path("configs/signal_library"),
        help="Directory of signal-library YAML files (default: configs/signal_library).",
    )
    ep.add_argument(
        "--start",
        type=_parse_date,
        default=None,
        help="Inclusive start date (YYYY-MM-DD). Defaults to the first session in labels.",
    )
    ep.add_argument(
        "--end",
        type=_parse_date,
        default=None,
        help="Inclusive end date (YYYY-MM-DD). Defaults to the last session in labels.",
    )
    ep.add_argument(
        "--allow-smoothed",
        action="store_true",
        help="Bypass the §7.1 Gate 1 label_type=='filtered' check. "
        "Only use for diagnostic runs; never for live-eligibility production output.",
    )
    out = ep.add_mutually_exclusive_group()
    out.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Write to {out-dir}/signal_eligibility_{start}_{end}.parquet. "
        "Mutually exclusive with --out-file.",
    )
    out.add_argument(
        "--out-file",
        type=Path,
        default=None,
        help="Write parquet to this exact path. Mutually exclusive with --out-dir.",
    )
    ep.add_argument(
        "--no-write",
        action="store_true",
        help="Skip writing parquet; print summary only. Overrides --out-dir/--out-file.",
    )

    return p


def _load_labels(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"labels parquet {path} does not have a DatetimeIndex")
    return frame


def _summarize(augmented: pd.DataFrame, specs: list[SignalSpec]) -> dict[str, object]:
    """Human-readable summary of an augmented label frame."""
    if augmented.empty:
        return {"rows": 0}
    per_signal: dict[str, dict[str, float | int]] = {}
    for spec in specs:
        col = f"signal_{spec.signal_id}"
        total = int(augmented[col].sum())
        per_signal[spec.signal_id] = {
            "eligible_rows": total,
            "eligibility_pct": round(100.0 * total / len(augmented), 2),
        }
    counts_per_row = augmented["regime_eligible_signals"].map(len)
    zero_count = int((counts_per_row == 0).sum())
    # Most common eligibility *sets* (as sorted tuples).
    combo_counter: Counter[tuple[str, ...]] = Counter(
        tuple(sorted(lst)) for lst in augmented["regime_eligible_signals"]
    )
    top_combos = [
        {"signals": list(combo), "count": count} for combo, count in combo_counter.most_common(5)
    ]
    summary: dict[str, object] = {
        "rows": len(augmented),
        "start": str(augmented.index.min().date()),
        "end": str(augmented.index.max().date()),
        "n_signals": len(specs),
        "per_signal": per_signal,
        "rows_with_zero_eligible": zero_count,
        "mean_eligible_per_row": round(float(counts_per_row.mean()), 3),
        "top_eligibility_combos": top_combos,
    }
    return summary


def _write_path(
    augmented: pd.DataFrame,
    out_dir: Path | None,
    out_file: Path | None,
) -> Path:
    """Resolve output parquet path and write. Returns the final path.

    List columns (`regime_eligible_signals`) round-trip through pyarrow as
    lists of strings; no special handling required.
    """
    if out_file is not None:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        augmented.to_parquet(out_file, engine="pyarrow", compression="zstd")
        return out_file
    target_dir = out_dir or Path("data/optionsr/signal_eligibility")
    target_dir.mkdir(parents=True, exist_ok=True)
    start_str = augmented.index.min().date().isoformat()
    end_str = augmented.index.max().date().isoformat()
    path = target_dir / f"signal_eligibility_{start_str}_{end_str}.parquet"
    augmented.to_parquet(path, engine="pyarrow", compression="zstd")
    return path


def _cmd_evaluate(args: argparse.Namespace) -> int:
    labels = _load_labels(args.labels)

    start = pd.Timestamp(args.start) if args.start else labels.index.min()
    end = pd.Timestamp(args.end) if args.end else labels.index.max()
    window = labels.loc[start:end]
    if window.empty:
        log.error("signal_cli.evaluate.empty_window", start=str(start), end=str(end))
        return 2

    specs = load_signal_library(args.library)
    log.info(
        "signal_cli.evaluate.library_loaded",
        library=str(args.library),
        n_signals=len(specs),
        signal_ids=[s.signal_id for s in specs],
    )

    augmented = apply_signals(
        window,
        specs,
        require_label_type_filtered=not args.allow_smoothed,
    )

    summary = _summarize(augmented, specs)
    log.info("signal_cli.evaluate.summary", **summary)

    if args.no_write:
        return 0

    path = _write_path(augmented, args.out_dir, args.out_file)
    log.info("signal_cli.evaluate.saved", path=str(path), rows=len(augmented))
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    if args.cmd == "evaluate":
        return _cmd_evaluate(args)
    raise AssertionError(f"unknown subcommand {args.cmd!r}")


if __name__ == "__main__":
    sys.exit(main())
