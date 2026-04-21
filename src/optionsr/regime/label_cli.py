"""CLI: produce the regime-label parquet by joining the HMM filtered
posterior with the deterministic tuple axes (§5).

This is the thin command-line wrapper around :class:`RegimeLabelingPipeline`.
It assumes the upstream feature parquet already carries every column required
by :func:`build_observation_frame` and :func:`derive_tuple_frame` — that is,
it was built with ``FeaturePipeline(FeatureFrameSpec(include_tuple_axes=True,
include_gex=<matches fit>))``. A clear error is raised if required columns
are missing; no silent NaN propagation.

Single subcommand:

- ``label`` — load a fitted HMM + feature frame, produce the label frame for
  a date range (or the full feature window), optionally write parquet.

Example — label the short-window retrain output with the 3-dim GEX fit::

    python -m optionsr.regime.label_cli label \\
        --features data/optionsr/features/features_2024-01-02_2026-04-17.parquet \\
        --model    models/hmm_2024-2026_3dim_gex.pkl \\
        --include-gex \\
        --out-dir  data/optionsr/regime_labels

The output path follows the `RegimeLabelingPipeline.write_parquet` convention:
``{out_dir}/regime_labels_{start}_{end}.parquet``. Pass ``--out-file`` to
override with an explicit path.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from optionsr.regime.hmm import FittedHMM
from optionsr.regime.labeling import RegimeLabelingPipeline, RegimeLabelingSpec
from optionsr.utils.logging import configure_logging, get_logger

log = get_logger(__name__)


def _parse_date(s: str) -> date:
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"invalid date {s!r}: expected YYYY-MM-DD") from e


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="optionsr.regime.label_cli",
        description="Produce the regime-label parquet by joining filtered HMM "
        "posterior with the four-axis tuple (§5).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    lbl = sub.add_parser("label", help="Build the regime-label frame.")
    lbl.add_argument(
        "--features",
        type=Path,
        required=True,
        help="Path to the features parquet. Must be built with include_tuple_axes=True "
        "and (when the fitted HMM uses the GEX channel) include_gex=True.",
    )
    lbl.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to the fitted HMM pickle (from hmm_cli fit or scripts/retrain_*.py).",
    )
    lbl.add_argument(
        "--include-gex",
        action="store_true",
        help="Set when the fitted HMM was trained with the GEX observation channel "
        "(OBS_COLS_WITH_GEX). Must match how the model was fit.",
    )
    lbl.add_argument(
        "--gex-winsor-q",
        type=float,
        default=0.005,
        help="Symmetric winsor quantile applied to the GEX channel on inference "
        "(default 0.005 per D-005). Ignored when --include-gex is not set.",
    )
    lbl.add_argument(
        "--start",
        type=_parse_date,
        default=None,
        help="Inclusive start date (YYYY-MM-DD). Defaults to the first session in features.",
    )
    lbl.add_argument(
        "--end",
        type=_parse_date,
        default=None,
        help="Inclusive end date (YYYY-MM-DD). Defaults to the last session in features.",
    )
    out = lbl.add_mutually_exclusive_group()
    out.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Write parquet to {out-dir}/regime_labels_{start}_{end}.parquet. "
        "Mutually exclusive with --out-file.",
    )
    out.add_argument(
        "--out-file",
        type=Path,
        default=None,
        help="Write parquet to this exact path. Mutually exclusive with --out-dir.",
    )
    lbl.add_argument(
        "--no-write",
        action="store_true",
        help="Skip writing parquet; print summary only. Overrides --out-dir/--out-file.",
    )

    return p


def _load_features(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"features parquet {path} does not have a DatetimeIndex")
    return frame


def _summarize(labels: pd.DataFrame) -> dict[str, object]:
    """Human-readable summary of a label frame."""
    if labels.empty:
        return {"rows": 0}
    summary: dict[str, object] = {
        "rows": len(labels),
        "start": str(labels.index.min().date()),
        "end": str(labels.index.max().date()),
        "state_semantic_counts": labels["state_semantic"].value_counts().to_dict(),
        "vol_level_counts": labels["vol_level"].value_counts().to_dict(),
        "term_structure_counts": labels["term_structure"].value_counts().to_dict(),
        "trajectory_counts": labels["trajectory"].value_counts().to_dict(),
        "trend_counts": labels["trend"].value_counts().to_dict(),
        "mean_confidence": round(float(labels["confidence"].mean()), 4),
        "label_type_unique": sorted(labels["label_type"].unique().tolist()),
    }
    return summary


def _cmd_label(args: argparse.Namespace) -> int:
    features = _load_features(args.features)
    fitted = FittedHMM.load(args.model)

    # Optional date-range slice before passing to the labeling pipeline. Using
    # features.loc[start:end] keeps the full availability contract intact; the
    # pipeline re-runs build_observation_frame on the slice.
    start = pd.Timestamp(args.start) if args.start else features.index.min()
    end = pd.Timestamp(args.end) if args.end else features.index.max()
    window = features.loc[start:end]
    if window.empty:
        log.error("label_cli.label.empty_window", start=str(start), end=str(end))
        return 2

    spec = RegimeLabelingSpec(
        include_gex=args.include_gex,
        gex_winsor_q=args.gex_winsor_q if args.include_gex else None,
    )
    pipeline = RegimeLabelingPipeline(fitted, spec=spec)
    labels = pipeline.label(window)

    if labels.empty:
        log.error("label_cli.label.no_labels_after_warmup", start=str(start), end=str(end))
        return 2

    summary = _summarize(labels)
    log.info("label_cli.label.summary", **summary)

    if args.no_write:
        return 0

    if args.out_file is not None:
        args.out_file.parent.mkdir(parents=True, exist_ok=True)
        labels.to_parquet(args.out_file, engine="pyarrow", compression="zstd")
        log.info("label_cli.label.saved", path=str(args.out_file), rows=len(labels))
        return 0

    # Default: write to out-dir (or reports/regime_labels if unspecified).
    out_dir = args.out_dir or Path("data/optionsr/regime_labels")
    path = pipeline.write_parquet(labels, out_dir)
    log.info("label_cli.label.saved", path=str(path), rows=len(labels))
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    if args.cmd == "label":
        return _cmd_label(args)
    raise AssertionError(f"unknown subcommand {args.cmd!r}")


if __name__ == "__main__":
    sys.exit(main())
