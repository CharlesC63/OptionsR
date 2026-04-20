# GEX validation vs UW — v0.5 (Track D, 2026-04-20)

Run of `scripts/validate_gex_vs_uw.py` against the full UW GEX history
overlap window (Advanced tier ≈ 1 year rolling).

## Inputs

- **Ticker**: SPX
- **Window**: 2025-04-21 → 2026-04-17
- **Sessions compared**: 250
- **Ours**: `optionsr.features.gex.compute_session_gex`
  (SpotGamma-canonical convention, strike band ±15%, DTE ≤ 90,
  Greeks from Theta Terminal v3)
- **UW**: `UnusualWhalesClient.gex_daily_df("SPX", …)` — flipped to
  SpotGamma convention (`-uw_gex`) before comparison per sub-spec §3.1.

## Gate results

| Gate | Measured | Threshold | Result |
|---|---:|---:|:---:|
| Level ρ | **+0.8082** | ≥ 0.90 | ❌ FAIL |
| 1st-diff ρ | **+0.2354** | ≥ 0.70 | ❌ FAIL |
| Sign agreement | **0.908** | ≥ 0.85 | ✅ PASS |

Overall: **partial pass** — DEFER-001 remains open pending follow-up.

## Diagnostics

Split by half (stationarity check):

| Window | n | level ρ | 1st-diff ρ | sign agreement |
|---|---:|---:|---:|---:|
| 2025-04-21 → 2025-10-16 | 125 | +0.818 | +0.378 | 0.944 |
| 2025-10-17 → 2026-04-17 | 125 | +0.809 | +0.190 | 0.872 |

Rolling 30-session level ρ: min +0.519, median +0.656, max +0.936.

Using `ours_gex_total` (incl. 0DTE) instead of `ours_gex_ex_0dte`
barely moves the numbers (level ρ +0.808 vs +0.808), ruling out
0DTE treatment as the driver.

Scale ratio |ours|/|UW| ≈ 3.15×10⁷, vs 100 × spot² expectation of
3.6×10⁹ — UW appears to report in units ~100× smaller than raw share
gamma. Does not affect unitless gates.

## Interpretation

1. **Sign gate passes decisively (91%)** — the convention correction
   (`-uw_gex`) was correct, and both series agree on regime direction
   the vast majority of sessions. For HMM regime use this is the
   gate that matters most.
2. **Level ρ of 0.81** — shape tracks but short of 0.90. The
   cross-sectional correlation is dragged down by occasional
   multi-session windows where both series diverge (rolling ρ min
   0.52). These likely correspond to macro-event clusters where
   vendor Greeks differ most.
3. **1st-diff ρ of 0.24** — the real weak point. Day-to-day deltas
   diverge. Likely causes to investigate:
   - Strike band: ±15% captures far-OTM walls that reprice noisily
     day-to-day; UW may use a tighter band closer to ATM.
   - DTE cap: DTE ≤ 90 vs UW's weighting of longer-dated positioning.
   - Greeks source: Theta's EOD Greeks vs UW's recalc may use
     different IV surfaces, producing different gamma values for the
     same contract.
   - Spot timing: UW's 4pm cash close vs Theta's EOD stamp.

## Follow-up (DEFER-001 still open)

1. Re-run with strike band ±5% + DTE ≤ 45 (tighter, closer to
   SpotGamma's public methodology).
2. Split call vs put GEX separately and correlate against UW's
   `call_gamma` / `put_gamma` individually — will isolate whether
   one leg is driving the diff-ρ miss.
3. If neither closes the gap, consider that UW's "gex" may not be
   directly comparable and compare against SpotGamma's public
   daily snapshot instead.

## Artifacts

- `validation_v0.5.csv` — 250 rows, all compute outputs + UW fields
- `validation_v0.5.json` — summary metrics + pass/fail flags
- `validation_v0.5.png` — scatter (levels) + normalised overlay
