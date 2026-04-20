#!/usr/bin/env python3
"""Calibrate our Theta-derived dealer GEX against Unusual Whales on a single
overlap date (2025-04-21). Compares aggregate share-gamma totals (UW's native
unit) so conventions line up without dollar scaling.
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROBE = ROOT / "data" / "theta_probe"
DATE = "2025-04-21"


def _flatten(path: Path) -> pd.DataFrame:
    payload = json.loads(path.read_text())
    rows = []
    for e in payload["response"]:
        for d in e.get("data", []):
            rows.append({**e["contract"], **d})
    return pd.DataFrame(rows)


def main() -> None:
    greeks = _flatten(PROBE / "spx_greeks_20250421.json")
    oi = _flatten(PROBE / "spx_oi_20250421.json")

    key = ["symbol", "expiration", "strike", "right"]
    df = greeks.merge(
        oi[[*key, "open_interest"]].rename(columns={"open_interest": "oi"}),
        on=key,
        how="inner",
    )
    df["expiration"] = pd.to_datetime(df["expiration"])
    spot = df["underlying_price"].iloc[0]
    trade_dt = pd.Timestamp(DATE)
    df["dte"] = (df["expiration"] - trade_dt).dt.days

    # Use full chain (no strike band) to match UW's "total chain" aggregation.
    call = df[df["right"] == "CALL"]
    put = df[df["right"] == "PUT"]

    # UW's unit is share-gamma: gamma_per_share * OI * 100
    our_call_gamma = (call["gamma"] * call["oi"] * 100).sum()
    our_put_gamma = (put["gamma"] * put["oi"] * 100).sum()

    print(f"=== Theta-derived, SPX {DATE} (spot={spot:.2f}) ===")
    print(f"  our call_gamma (share-units):  {our_call_gamma:,.0f}")
    print(f"  our put_gamma  (share-units):  {our_put_gamma:,.0f}")

    # Fetch UW for same date
    req = urllib.request.Request(
        "https://api.unusualwhales.com/api/stock/SPX/greek-exposure",
        headers={"Authorization": os.environ["UW_API_KEY"], "Accept": "application/json"},
    )
    data = json.loads(urllib.request.urlopen(req, timeout=15).read())["data"]
    uw = next(r for r in data if r["date"] == DATE)
    print(f"\n=== UW SPX {DATE} ===")
    print(f"  uw  call_gamma: {float(uw['call_gamma']):>20,.0f}")
    print(f"  uw  put_gamma : {float(uw['put_gamma']):>20,.0f}")
    print(f"  uw  call_delta: {float(uw['call_delta']):>20,.0f}")
    print(f"  uw  put_delta : {float(uw['put_delta']):>20,.0f}")

    # Delta check too (deltas should align unconditionally)
    our_call_delta = (call["delta"] * call["oi"] * 100).sum()
    our_put_delta = (put["delta"] * put["oi"] * 100).sum()
    print(f"\n  our call_delta: {our_call_delta:>20,.0f}")
    print(f"  our put_delta : {our_put_delta:>20,.0f}")

    # Ratios
    def ratio(a, b):
        return a / b if b else float("nan")

    print("\n=== Ratios (ours / UW) ===")
    print(f"  call_gamma: {ratio(our_call_gamma, float(uw['call_gamma'])):.4f}")
    print(f"  put_gamma : {ratio(our_put_gamma, float(uw['put_gamma'])):.4f}")
    print(f"  call_delta: {ratio(our_call_delta, float(uw['call_delta'])):.4f}")
    print(f"  put_delta : {ratio(our_put_delta, float(uw['put_delta'])):.4f}")


if __name__ == "__main__":
    main()
