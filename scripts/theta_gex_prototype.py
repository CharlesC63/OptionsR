#!/usr/bin/env python3
"""Single-day SPX dealer-GEX prototype from Theta Terminal v3 payloads.

Reads the JSON responses written by the validation smoke test:
    data/theta_probe/spx_greeks_20250401.json   (/v3/option/history/greeks/eod)
    data/theta_probe/spx_oi_20250401.json       (/v3/option/history/open_interest)

Merges on (expiration, strike, right), applies the SpotGamma-canonical dealer
convention from docs/GEX_SubSpec_v0.5.md:
    dealer_gamma_$ = -sign_call * gamma * OI * 100 * spot^2
(calls negative, puts positive; dealers short calls / long puts).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROBE = Path(__file__).resolve().parent.parent / "data" / "theta_probe"
TRADE_DATE = "2025-04-01"


def _flatten(path: Path) -> pd.DataFrame:
    """Flatten a Theta v3 {response: [{contract, data:[{...}]}, ...]} payload."""
    payload = json.loads(path.read_text())
    rows = []
    for entry in payload["response"]:
        c = entry["contract"]
        for d in entry.get("data", []):
            rows.append({**c, **d})
    return pd.DataFrame(rows)


def main() -> None:
    greeks = _flatten(PROBE / "spx_greeks_20250401.json")
    oi = _flatten(PROBE / "spx_oi_20250401.json")

    print(f"Greeks rows={len(greeks):,}  cols={len(greeks.columns)}")
    print(f"OI     rows={len(oi):,}  cols={len(oi.columns)}")
    print(f"Greeks columns (first 20): {list(greeks.columns)[:20]}")

    # Merge on contract key
    key = ["symbol", "expiration", "strike", "right"]
    oi_slim = oi[[*key, "open_interest"]].rename(columns={"open_interest": "oi"})
    df = greeks.merge(oi_slim, on=key, how="inner")
    print(f"After merge: rows={len(df):,}")

    # Underlying spot price from the Greeks payload
    spot = df["underlying_price"].iloc[0]
    print(f"SPX underlying on {TRADE_DATE}: {spot:.2f}")

    # Dealer-GEX per contract (SpotGamma canonical)
    sign_call = df["right"].map({"CALL": 1, "PUT": 0}).astype(int)
    df["dealer_gex_dollar"] = -(2 * sign_call - 1) * df["gamma"] * df["oi"] * 100 * (spot**2)
    # That formula: sign=+1 for CALL (dealers short calls → negative gamma), -1 for PUT

    # DTE filter and strike band per sub-spec (±15%, DTE ≤ 90)
    df["expiration"] = pd.to_datetime(df["expiration"])
    trade_dt = pd.Timestamp(TRADE_DATE)
    df["dte"] = (df["expiration"] - trade_dt).dt.days
    band_lo, band_hi = spot * 0.85, spot * 1.15
    mask = (df["dte"] >= 0) & (df["dte"] <= 90) & (df["strike"].between(band_lo, band_hi))
    view = df[mask].copy()
    print(
        f"In-scope contracts (±15%, DTE≤90): {len(view):,} / {len(df):,}  "
        f"(strikes {band_lo:.0f}..{band_hi:.0f})"
    )

    # Headline aggregates
    gex_total = view["dealer_gex_dollar"].sum()
    view_ex0 = view[view["dte"] > 0]
    gex_ex_0dte = view_ex0["dealer_gex_dollar"].sum()

    print("\n=== Dealer GEX (SPX, 2025-04-01) ===")
    print(f"GEX total:    ${gex_total / 1e9:,.2f} B")
    print(f"GEX ex-0DTE:  ${gex_ex_0dte / 1e9:,.2f} B")
    print(f"Call GEX:     ${view[view['right'] == 'CALL']['dealer_gex_dollar'].sum() / 1e9:,.2f} B")
    print(f"Put  GEX:     ${view[view['right'] == 'PUT']['dealer_gex_dollar'].sum() / 1e9:,.2f} B")

    # Top 10 gamma strikes (absolute)
    by_strike = (
        view.groupby("strike")["dealer_gex_dollar"]
        .sum()
        .abs()
        .sort_values(ascending=False)
        .head(10)
    )
    print("\nTop 10 |GEX| strikes:")
    for k, v in by_strike.items():
        print(f"  {k:>8.0f}   ${v / 1e9:>6.2f} B")

    # Sanity: non-null coverage on Greeks we need
    needed = ["gamma", "delta", "implied_vol", "underlying_price"]
    print("\nNull-coverage check (greeks payload):")
    for col in needed:
        pct = greeks[col].isna().mean() * 100
        print(f"  {col:20s}  null={pct:5.2f}%")


if __name__ == "__main__":
    main()
