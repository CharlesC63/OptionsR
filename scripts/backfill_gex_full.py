"""Full 2018+ GEX backfill (D-006 follow-up).

Builds the per-session dealer GEX parquet cache for every NYSE session from
2018-01-02 through the last requested end date. Cache is idempotent — sessions
already on disk are served as hits; only misses hit Theta Terminal.

Measured throughput on the short-window backfill was ~3.1 s/session. A full
2018 -> present run (~2085 sessions) extrapolates to roughly 1.8 h.

Usage
-----
    uv run python scripts/backfill_gex_full.py \\
        --start 2018-01-02 --end 2026-04-17 --log /tmp/gex_backfill.log

Outputs
-------
- `data/optionsr/gex/daily/SPX/0.1500_90/{YYYY-MM-DD}.parquet` — one per session
- stdout / log file: structured progress lines every 50 sessions

Exit codes
----------
- 0 — all targeted sessions either cache-hit or successfully fetched
- 1 — unrecoverable failure (Theta unreachable, bad args, etc.)

Notes
-----
This is a *data-build* script. It does not fit an HMM, does not produce a
feature frame, and does not touch the labeling pipeline. It just fills the
cache. Downstream pipelines (feature build, HMM retrain, labeling) pick up
the cached sessions on their next run at zero additional Theta cost.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import date
from pathlib import Path

from optionsr.data.theta import ThetaClient, ThetaClientSpec
from optionsr.features.gex import (
    GEXPipelineConfig,
    _cache_subdir,
    build_gex_series,
)
from optionsr.utils.calendar import sessions_between

ROOT = Path("/home/user/workspace/OptionsR")
CACHE_DIR = ROOT / "data" / "optionsr" / "gex" / "daily"


def _setup_logging(log_path: Path | None) -> None:
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, mode="a"))
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers, force=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Full-history SPX dealer GEX backfill.")
    ap.add_argument("--start", type=date.fromisoformat, default=date(2018, 1, 2))
    ap.add_argument("--end", type=date.fromisoformat, default=date(2026, 4, 17))
    ap.add_argument("--log", type=Path, default=None, help="Optional log file path.")
    ap.add_argument(
        "--chunk", type=int, default=50, help="Progress heartbeat every N sessions."
    )
    args = ap.parse_args()

    _setup_logging(args.log)
    log = logging.getLogger("gex_backfill")

    sessions_idx = sessions_between(args.start, args.end)
    sessions: list[date] = [ts.date() for ts in sessions_idx]
    if not sessions:
        log.error("no sessions between %s and %s", args.start, args.end)
        return 1

    # Pre-count cache hits up front so the first heartbeat is meaningful.
    cfg = GEXPipelineConfig()
    subdir = _cache_subdir(CACHE_DIR, cfg)
    cached = {p.stem for p in subdir.glob("*.parquet")} if subdir.exists() else set()
    n_already = sum(1 for s in sessions if s.isoformat() in cached)
    n_todo = len(sessions) - n_already
    log.info(
        "backfill plan: %d sessions total (%s -> %s); %d already cached; %d to fetch",
        len(sessions),
        args.start,
        args.end,
        n_already,
        n_todo,
    )

    # Smoke the Theta connection before starting the long loop.
    try:
        client = ThetaClient(ThetaClientSpec())
    except Exception as exc:
        log.error("ThetaClient init failed: %s", exc)
        return 1

    # build_gex_series handles cache hit/miss internally and logs its own
    # hit/miss totals. We stream sessions in chunks so we get heartbeat output
    # without waiting for the full run to finish. Each chunk still respects
    # the per-session cache; no extra Theta calls.
    t0 = time.time()
    processed = 0
    try:
        for lo in range(0, len(sessions), args.chunk):
            chunk = sessions[lo : lo + args.chunk]
            frame = build_gex_series(client, chunk, cfg, cache_dir=CACHE_DIR)
            processed += len(chunk)
            elapsed = time.time() - t0
            log.info(
                "heartbeat %d/%d sessions (%.1f%%) rows_in_frame=%d elapsed=%.1fs",
                processed,
                len(sessions),
                100.0 * processed / len(sessions),
                len(frame),
                elapsed,
            )
    except KeyboardInterrupt:
        log.warning("backfill interrupted after %d sessions", processed)
        return 1
    except Exception as exc:
        log.error("backfill failed after %d sessions: %s", processed, exc)
        return 1

    # Final tally.
    after = {p.stem for p in subdir.glob("*.parquet")} if subdir.exists() else set()
    log.info(
        "backfill complete: cached %d sessions total (was %d); wall=%.1fs",
        len(after),
        len(cached),
        time.time() - t0,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
