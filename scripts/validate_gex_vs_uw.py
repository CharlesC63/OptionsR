#!/usr/bin/env python3
"""Validate in-house dealer GEX against Unusual Whales daily history.

Runs the §3.5 acceptance gate from ``docs/GEX_SubSpec_v0.5.md``:

1. Pull UW daily GEX history for SPX over the overlap window
   (2025-04-21 → ``--end``).
2. For each of those session dates, compute in-house dealer GEX from the
   local Theta Terminal via :func:`optionsr.features.gex.compute_session_gex`.
3. Align on session date, write
   ``data/optionsr/gex/validation_v0.5.csv`` and
   ``data/optionsr/gex/validation_v0.5.png``.
4. Print Pearson rho on levels, Pearson rho on first-differences, and the
   sign-agreement rate. Exit code 0 if gates pass, 1 otherwise.

Gates:
- Level rho ≥ 0.90.
- First-difference rho ≥ 0.70.
- Sign agreement ≥ 0.85.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from optionsr.data.theta import ThetaClient
from optionsr.data.unusual_whales import UnusualWhalesClient
from optionsr.features.gex import GEXPipelineConfig, compute_session_gex
from optionsr.utils.logging import get_logger

log = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "data" / "optionsr" / "gex"
CSV_PATH = OUT_DIR / "validation_v0.5.csv"
PNG_PATH = OUT_DIR / "validation_v0.5.png"
JSON_PATH = OUT_DIR / "validation_v0.5.json"

DEFAULT_START = date(2025, 4, 21)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation, returns NaN if either input is constant."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2 or np.isclose(a.std(), 0.0) or np.isclose(b.std(), 0.0):
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _sign_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of aligned points where a and b share sign."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    both_pos = (a > 0) & (b > 0)
    both_neg = (a < 0) & (b < 0)
    return float((both_pos | both_neg).mean())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--start",
        type=lambda s: date.fromisoformat(s),
        default=DEFAULT_START,
        help="Start date (default 2025-04-21 per sub-spec §7.2)",
    )
    parser.add_argument(
        "--end",
        type=lambda s: date.fromisoformat(s),
        default=date.today() - timedelta(days=1),
        help="End date (default yesterday)",
    )
    parser.add_argument(
        "--ticker",
        default="SPX",
        help="UW ticker (default SPX; SPY also supported)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip the scatter plot (useful in headless CI)",
    )
    parser.add_argument(
        "--max-sessions",
        type=int,
        default=None,
        help="Cap number of Theta compute sessions (for quick smoke tests)",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Pull UW daily GEX history.
    log.info("pulling_uw_gex", ticker=args.ticker, start=str(args.start), end=str(args.end))
    with UnusualWhalesClient() as uw:
        uw_df = uw.gex_daily_df(args.ticker, args.start, args.end)
    if uw_df.empty:
        print(f"ERROR: UW returned no GEX rows for {args.ticker} {args.start}→{args.end}")
        return 2
    # UW's `gex` field is call_gamma + put_gamma; units are shares, not $.
    # For the acceptance gate we care about *ordering* and *sign*, not units.

    uw_sessions: list[date] = [pd.Timestamp(s).date() for s in uw_df.index]
    if args.max_sessions:
        uw_sessions = uw_sessions[: args.max_sessions]
    log.info("uw_sessions", n=len(uw_sessions))

    # 2. Compute ours, one session at a time.
    rows = []
    with ThetaClient() as theta:
        cfg = GEXPipelineConfig(underlying=args.ticker)
        for s in uw_sessions:
            try:
                result = compute_session_gex(theta, s, cfg)
            except Exception as exc:
                log.warning("gex_compute_failed", session=str(s), error=str(exc))
                continue
            rows.append(
                {
                    "session": s,
                    "ours_gex_ex_0dte": result.gex_ex_0dte,
                    "ours_gex_total": result.gex_total,
                    "ours_spot": result.spot,
                    "ours_n_in_scope": result.n_contracts_in_scope,
                }
            )
    if not rows:
        print("ERROR: zero successful Theta sessions — aborting validation")
        return 2

    ours_df = pd.DataFrame(rows).set_index("session")
    ours_df.index = pd.DatetimeIndex(ours_df.index, name="session")

    # 3. Align and write CSV.
    uw_slim = uw_df[["gex", "call_gamma", "put_gamma"]].rename(
        columns={"gex": "uw_gex", "call_gamma": "uw_call_gamma", "put_gamma": "uw_put_gamma"}
    )
    joined = ours_df.join(uw_slim, how="inner").dropna(subset=["ours_gex_ex_0dte", "uw_gex"])
    if joined.empty:
        print("ERROR: no overlapping sessions after join")
        return 2
    # UW publishes raw gamma exposure: calls positive, puts negative.
    # We publish SpotGamma-canonical dealer GEX: calls negative, puts positive
    # (dealers short calls / long puts, per sub-spec §3.1). Flip UW to our
    # convention before comparing so the gate measures shape agreement, not
    # sign convention.
    joined = joined.assign(uw_gex_canonical=-joined["uw_gex"])
    joined.to_csv(CSV_PATH)
    log.info("wrote_csv", path=str(CSV_PATH), rows=len(joined))

    ours_level = joined["ours_gex_ex_0dte"].values
    uw_level = joined["uw_gex_canonical"].values
    ours_diff = np.diff(ours_level)
    uw_diff = np.diff(uw_level)

    level_rho = _pearson(ours_level, uw_level)
    diff_rho = _pearson(ours_diff, uw_diff)
    sign_rate = _sign_agreement(ours_level, uw_level)

    summary = {
        "ticker": args.ticker,
        "start": str(args.start),
        "end": str(args.end),
        "n_sessions": len(joined),
        "level_rho": level_rho,
        "diff_rho": diff_rho,
        "sign_agreement": sign_rate,
        "pass_level": level_rho >= 0.90,
        "pass_diff": diff_rho >= 0.70,
        "pass_sign": sign_rate >= 0.85,
    }
    summary["pass_all"] = all((summary["pass_level"], summary["pass_diff"], summary["pass_sign"]))

    JSON_PATH.write_text(json.dumps(summary, indent=2, default=str))

    print("\n=== GEX validation vs UW ===")
    print("  (UW gex flipped to SpotGamma dealer convention per sub-spec §3.1)")
    print(f"  ticker      = {args.ticker}")
    print(f"  window      = {args.start} → {args.end}")
    print(f"  sessions    = {summary['n_sessions']}")
    print(
        f"  level rho     = {level_rho:.4f}   (gate ≥ 0.90: {'PASS' if summary['pass_level'] else 'FAIL'})"
    )
    print(
        f"  1st-diff rho  = {diff_rho:.4f}   (gate ≥ 0.70: {'PASS' if summary['pass_diff'] else 'FAIL'})"
    )
    print(
        f"  sign agree  = {sign_rate:.4f}   (gate ≥ 0.85: {'PASS' if summary['pass_sign'] else 'FAIL'})"
    )

    # 4. Plot.
    if not args.no_plot:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(1, 2, figsize=(12, 5))
            ax[0].scatter(uw_level, ours_level, s=12, alpha=0.6)
            ax[0].set_xlabel("UW GEX (shares, sign-flipped to SG convention)")
            ax[0].set_ylabel("Ours GEX ($, ex-0DTE)")
            ax[0].set_title(f"Levels  rho = {level_rho:.3f}")
            ax[0].grid(alpha=0.3)

            ax[1].plot(
                joined.index, ours_level / np.nanmax(np.abs(ours_level)), label="Ours (norm)"
            )
            ax[1].plot(joined.index, uw_level / np.nanmax(np.abs(uw_level)), label="UW (norm)")
            ax[1].set_title("Normalised time series overlay")
            ax[1].legend()
            ax[1].grid(alpha=0.3)

            fig.suptitle(
                f"{args.ticker}  {args.start} → {args.end}  n={summary['n_sessions']} sessions"
            )
            fig.tight_layout()
            fig.savefig(PNG_PATH, dpi=120)
            plt.close(fig)
            log.info("wrote_plot", path=str(PNG_PATH))
        except Exception as exc:
            log.warning("plot_skipped", error=str(exc))

    return 0 if summary["pass_all"] else 1


if __name__ == "__main__":
    sys.exit(main())
