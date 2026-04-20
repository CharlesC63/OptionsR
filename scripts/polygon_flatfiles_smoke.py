"""Smoke test for Polygon options flat-files access.

Verifies (1) S3 credentials work against files.massive.com, (2) the
day-aggs schema, (3) the earliest available date. Intended for one-off
diagnostic runs, not automated CI.

Usage
-----
    uv run python scripts/polygon_flatfiles_smoke.py

Requires env vars in .env:
    POLYGON_S3_ENDPOINT
    POLYGON_S3_ACCESS_KEY_ID
    POLYGON_S3_SECRET_ACCESS_KEY
    POLYGON_S3_BUCKET
"""

from __future__ import annotations

import io
import os
import sys
from typing import Any

import pandas as pd
from pyarrow import fs


def _connect() -> tuple[fs.S3FileSystem, str]:
    try:
        endpoint = os.environ["POLYGON_S3_ENDPOINT"]
        access_key = os.environ["POLYGON_S3_ACCESS_KEY_ID"]
        secret_key = os.environ["POLYGON_S3_SECRET_ACCESS_KEY"]
        bucket = os.environ["POLYGON_S3_BUCKET"]
    except KeyError as exc:
        print(f"Missing env var: {exc}. Source your .env first.", file=sys.stderr)
        raise SystemExit(1) from exc

    host = endpoint.replace("https://", "").replace("http://", "").rstrip("/")
    s3 = fs.S3FileSystem(
        access_key=access_key,
        secret_key=secret_key,
        endpoint_override=host,
        scheme="https",
    )
    return s3, bucket


def probe_layout(s3: fs.S3FileSystem, bucket: str) -> None:
    print("\n=== Top-level bucket ===")
    for e in s3.get_file_info(fs.FileSelector(bucket, recursive=False)):
        print(f"  {e.type.name:<9} {e.path}")


def earliest_day_aggs(s3: fs.S3FileSystem, bucket: str) -> str | None:
    """Walk 2014 months until we find a non-empty one."""
    print("\n=== Earliest day_aggs day ===")
    for month in ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"]:
        prefix = f"{bucket}/us_options_opra/day_aggs_v1/2014/{month}"
        entries = s3.get_file_info(fs.FileSelector(prefix, recursive=False, allow_not_found=True))
        files = [e for e in entries if e.type.name == "File"]
        if files:
            first = min(f.path for f in files)
            print(f"  first non-empty 2014 month: {month}, first file: {first}")
            return first
    print("  No 2014 data found")
    return None


def inspect_day(s3: fs.S3FileSystem, key: str) -> pd.DataFrame:
    print(f"\n=== Inspecting {key} ===")
    with s3.open_input_stream(key) as stream:
        raw: Any = stream.read()
    # Server sends Content-Encoding: gzip; pyarrow decompresses transparently.
    df = pd.read_csv(io.BytesIO(raw))
    print(f"  rows: {len(df):,}")
    print(f"  cols: {list(df.columns)}")
    spy = df["ticker"].str.startswith("O:SPY").sum()
    spx = df["ticker"].str.startswith(("O:SPX", "O:SPXW")).sum()
    print(f"  SPY rows: {spy:,}  SPX+SPXW rows: {spx:,}")
    return df


def main() -> int:
    s3, bucket = _connect()
    probe_layout(s3, bucket)
    earliest = earliest_day_aggs(s3, bucket)
    if earliest:
        inspect_day(s3, earliest)
    inspect_day(s3, f"{bucket}/us_options_opra/day_aggs_v1/2024/12/2024-12-20.csv.gz")
    print("\nOK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
