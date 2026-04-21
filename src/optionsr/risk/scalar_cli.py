"""CLI: apply the Risk-Agent sizing scalar to a regime-label parquet (§6 / §9.2).

Single subcommand:

- ``apply`` — load a label parquet, compute `semantic_scalar`,
  `confidence_scalar`, and `risk_scalar` per row, and write an augmented
  parquet at ``{out-dir}/risk_labels_{start}_{end}.parquet`` (or an explicit
  ``--out-file``). Matches `label_cli.py` ergonomics.

Example — apply the spec §9.2 defaults to the short-window label frame::

    python -m optionsr.risk.scalar_cli apply \\
        --labels  data/optionsr/regime_labels/regime_labels_2024-01-03_2026-04-17.parquet \\
        --out-dir data/optionsr/risk_labels

The input parquet must carry `state_semantic` and `confidence` columns (the
labeling pipeline produces both). All other columns are passed through
unchanged; the three scalar columns are appended at the end.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from optionsr.risk.scalar import RiskScalarSpec, apply_scalar
from optionsr.utils.logging import configure_logging, get_logger

log = get_logger(__name__)


def _parse_date(s: str) -> date:
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"invalid date {s!r}: expected YYYY-MM-DD") from e


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="optionsr.risk.scalar_cli",
        description="Apply the §9.2 Risk-Agent sizing scalar to a label parquet.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    ap = sub.add_parser("apply", help="Append scalar columns to a label frame.")
    ap.add_argument(
        "--labels",
        type=Path,
        required=True,
        help="Path to a regime-label parquet (from `python -m optionsr.regime.label_cli`).",
    )
    ap.add_argument(
        "--start",
        type=_parse_date,
        default=None,
        help="Inclusive start date (YYYY-MM-DD). Defaults to the first session in labels.",
    )
    ap.add_argument(
        "--end",
        type=_parse_date,
        default=None,
        help="Inclusive end date (YYYY-MM-DD). Defaults to the last session in labels.",
    )
    ap.add_argument(
        "--clip-confidence",
        action="store_true",
        help="Clip confidence to [0, 1] defensively. Off by default so upstream "
        "posterior drift surfaces as a loud error.",
    )
    out = ap.add_mutually_exclusive_group()
    out.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Write to {out-dir}/risk_labels_{start}_{end}.parquet. "
        "Mutually exclusive with --out-file.",
    )
    out.add_argument(
        "--out-file",
        type=Path,
        default=None,
        help="Write parquet to this exact path. Mutually exclusive with --out-dir.",
    )
    ap.add_argument(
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


def _summarize(augmented: pd.DataFrame) -> dict[str, object]:
    """Human-readable summary of an augmented label frame."""
    if augmented.empty:
        return {"rows": 0}
    rs = augmented["risk_scalar"].astype(float)
    summary: dict[str, object] = {
        "rows": len(augmented),
        "start": str(augmented.index.min().date()),
        "end": str(augmented.index.max().date()),
        "risk_scalar_mean": round(float(rs.mean()), 4),
        "risk_scalar_median": round(float(rs.median()), 4),
        "risk_scalar_min": round(float(rs.min()), 4),
        "risk_scalar_max": round(float(rs.max()), 4),
        "risk_scalar_p10": round(float(rs.quantile(0.10)), 4),
        "risk_scalar_p90": round(float(rs.quantile(0.90)), 4),
        # Average risk_scalar per semantic state — the calibration diagnostic.
        "mean_by_state": {
            k: round(float(v), 4)
            for k, v in augmented.groupby("state_semantic", observed=True)["risk_scalar"]
            .mean()
            .items()
        },
    }
    return summary


def _write_path(
    augmented: pd.DataFrame,
    out_dir: Path | None,
    out_file: Path | None,
) -> Path:
    """Resolve the output parquet path and write. Returns the final path."""
    if out_file is not None:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        augmented.to_parquet(out_file, engine="pyarrow", compression="zstd")
        return out_file
    target_dir = out_dir or Path("data/optionsr/risk_labels")
    target_dir.mkdir(parents=True, exist_ok=True)
    start_str = augmented.index.min().date().isoformat()
    end_str = augmented.index.max().date().isoformat()
    path = target_dir / f"risk_labels_{start_str}_{end_str}.parquet"
    augmented.to_parquet(path, engine="pyarrow", compression="zstd")
    return path


def _cmd_apply(args: argparse.Namespace) -> int:
    labels = _load_labels(args.labels)

    start = pd.Timestamp(args.start) if args.start else labels.index.min()
    end = pd.Timestamp(args.end) if args.end else labels.index.max()
    window = labels.loc[start:end]
    if window.empty:
        log.error("scalar_cli.apply.empty_window", start=str(start), end=str(end))
        return 2

    spec = RiskScalarSpec(clip_confidence=args.clip_confidence)
    augmented = apply_scalar(window, spec=spec)

    summary = _summarize(augmented)
    log.info("scalar_cli.apply.summary", **summary)

    if args.no_write:
        return 0

    path = _write_path(augmented, args.out_dir, args.out_file)
    log.info("scalar_cli.apply.saved", path=str(path), rows=len(augmented))
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    if args.cmd == "apply":
        return _cmd_apply(args)
    raise AssertionError(f"unknown subcommand {args.cmd!r}")


if __name__ == "__main__":
    sys.exit(main())
