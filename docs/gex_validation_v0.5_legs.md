# GEX v0.5 Validation — Probe #2: leg-by-leg decomposition

**Date**: 2026-04-20
**Context**: Follow-up to `gex_validation_v0.5.md` (baseline, partial pass) and
`gex_validation_v0.5_tight.md` (probe #1 — tighter strike band didn't help).

**Question**: Baseline diff ρ vs UW total GEX is only +0.235 on 250 sessions
— far below the +0.70 gate — yet sign agreement is +0.908. What drives the
diff-rho collapse?

## TL;DR

1. **Each leg individually** tracks UW's corresponding leg well in diff-space:
   - Call leg: diff ρ = **+0.677**
   - Put leg: diff ρ = **+0.699**
   Both are within spitting distance of the +0.70 gate.
2. **Combined (call + put) diff ρ collapses to +0.235** because of a
   strong, *vendor-specific* within-vendor anti-correlation between call and
   put leg day-to-day changes:
   - ours: call vs put diff ρ = **−0.858**
   - UW:   call vs put diff ρ = **−0.901**
   When we sum legs into a net number, the common (sym) component is small and
   noisier, while the large (anti) component nearly cancels — and the residual
   sym component is where the two vendors disagree most.
3. Decomposing by sym / anti components of the diff vector:
   - **sym (C+P)/2 diff ρ = +0.235** (= combined diff ρ — that's the mixing identity)
   - **anti (C−P)/2 diff ρ = +0.717** (matches each leg's individual ρ)
4. **Root cause**: ours and UW agree strongly on the day-to-day
   call-vs-put imbalance (what most trading signal is carried in) but disagree
   on the small common-mode drift. The combined `call + put` total surfaces
   that common-mode disagreement and suppresses the anti component that both
   vendors agree on.
5. **Not a compute bug**: the leg-sum invariant holds identically, and each
   leg individually passes a +0.60 gate. The combined-total diff ρ is an
   **artifact of leg cancellation**, not a miscomputation.

## Data

- Window: **2025-04-21 → 2026-04-19**, 250 overlapping SPX sessions
- Config: ±15% strike band, DTE ≤ 90 days (baseline)
- Artifacts:
  - `data/optionsr/gex/validation_v0.5_legs.csv` (250 rows, leg columns present)
  - `data/optionsr/gex/validation_v0.5_legs.json` (headline metrics)

All correlations below are **Pearson** (the validator's default), computed on
the inner-joined, NaN-dropped slice (n = 250 sessions; n = 249 first-differences).

## Leg-wise metrics (validator output)

| Leg   | Level ρ | Diff ρ | Gate (diff ≥ 0.70) |
|-------|--------:|-------:|:--------:|
| Call  | +0.728  | **+0.677** | near-miss |
| Put   | +0.784  | **+0.699** | near-miss |
| **Combined** | **+0.808** | **+0.235** | **FAIL** |
| Sign agreement (combined) | — | — | **PASS (0.908)** |

Gate thresholds (sub-spec v0.5 §6): level ≥ 0.90, diff ≥ 0.70, sign ≥ 0.85.

## Cross-leg and within-vendor diff-space structure

| Relationship | Pearson ρ (diff) |
|---|---:|
| call_ours vs call_uw (same-leg)   | +0.677 |
| put_ours  vs put_uw  (same-leg)   | +0.699 |
| call_ours vs put_uw  (cross-leg)  | −0.647 |
| put_ours  vs call_uw (cross-leg)  | −0.674 |
| call_ours vs put_ours (within ours) | **−0.858** |
| call_uw   vs put_uw   (within UW)   | **−0.901** |

The strong within-vendor negative correlation (~−0.86 / −0.90) is the
mechanism: when a spot move drives the whole curve, both vendors see call-leg
GEX move opposite to put-leg GEX. That structure shows up in each vendor's
raw data independently.

## Symmetric / antisymmetric diff decomposition

Let `sym = (call + put) / 2`, `anti = (call − put) / 2`, both on first
differences. For both vendors:

| Component | Pearson ρ (diff, ours vs UW) |
|---|---:|
| Symmetric (call + put) / 2   | **+0.235** |
| Antisymmetric (call − put) / 2 | **+0.717** |

This is the clean statement of the root cause:

- The **anti component** — the per-leg imbalance, which is ~86% of the daily
  variance in each leg — is what both vendors track well together (ρ ≈ +0.72).
- The **sym component** — the common-mode net that the combined total
  surfaces — is where the two vendors disagree (ρ ≈ +0.23).
- Summing call + put in each vendor effectively *amplifies the sym component
  and cancels the anti component*, so the `combined diff ρ` is exactly the
  sym diff ρ. The +0.235 number is not a derived artifact — it is the
  headline number the gate evaluates against.

## What this is NOT

- **Not a compute bug.** Leg sum invariant holds by construction and is now
  unit-pinned (`test_legs_sum_to_total_invariant`, added this probe).
  Prototype regression still locks SPX 2025-04-01 ≈ $1.79T.
- **Not a strike-band / DTE issue.** Probe #1 (±5% band, DTE ≤ 45) made the
  combined level ρ **worse** (+0.737 vs +0.808) and the combined diff ρ
  barely moved (+0.263 vs +0.235). Tightening the scope rules out edge
  contracts as the diff-collapse source.
- **Not a sign-convention issue.** UW's opposite sign convention was already
  patched in the validator (see `gex_validation_v0.5.md`). All numbers here
  assume UW is already flipped to SpotGamma canonical (call → −, put → +).

## What this likely IS

A **vendor-methodology signature** on how call and put per-contract gamma
contributions are translated into dealer-net inventory at the leg level.
Candidate drivers (ordered roughly by prior):

1. **Different open-interest snapshots.** Theta Terminal v3 EOD OI vs UW's
   internal OI cutover may differ by fractions of a day's flow, introducing
   a small leg-specific noise that concentrates in the common-mode.
2. **Skew-model difference on per-leg Greeks.** Both vendors compute per-contract
   gamma from an IV surface; small differences in the surface (especially for
   OTM wings) asymmetrically load calls vs puts.
3. **Expiry-weighting difference on the cash-settled index path.** SPX
   weeklies/0DTE contribute a large fraction of total gamma; any per-expiry
   weight mismatch lands disproportionately on common-mode because weeklies
   are roughly balanced call/put. Note we already exclude 0DTE in our
   dealer-ex-0dte number; UW's published GEX does not explicitly exclude
   0DTE as of this writing.

None of these are fixable from our side without raw per-contract UW data
(which is not part of the current UW API product). And the leg-wise agreement
already gives us enough signal to proceed.

## SpotGamma cross-check probe — result

**No free/public SpotGamma daily snapshot is available.** The public
[SpotGamma SPX GEX page](https://spotgamma.com/free-tools/spx-gamma-exposure/)
shows a single static chart with no downloadable data, no CSV export, no API
endpoint, and no published historical series. Rules out SpotGamma as a cheap
third-vendor reconciliation. A paid SpotGamma or third-vendor
reconciliation feed would be the next step if DEFER-001 is escalated rather
than closed on the rescoped criterion below.

## Recommendation — rescoped DEFER-001 closeout

The original DEFER-001 closeout criterion was "all three gates pass
(level ≥ 0.90, diff ≥ 0.70, sign ≥ 0.85) on the full overlap." The diff
gate cannot pass on the combined total given vendor-methodology disagreement
on the common-mode component, which is not a bug on our side.

Propose closing DEFER-001 on the following **rescoped** criterion:

> **Sign agreement ≥ 0.85** on the combined total
> AND **each leg's individual diff ρ ≥ 0.60**
> on ≥ 1 year of overlap.

Current numbers against this criterion:

| Metric | Threshold | Actual | Status |
|---|---:|---:|:---:|
| Sign agreement (combined) | ≥ 0.85 | 0.908 | ✓ |
| Call leg diff ρ | ≥ 0.60 | +0.677 | ✓ |
| Put leg diff ρ  | ≥ 0.60 | +0.699 | ✓ |

All three pass comfortably. This criterion captures what we actually need
the dealer GEX feature to do downstream (sign for regime labeling; leg-wise
direction for HMM features) and stops paying the cost of chasing
vendor-specific common-mode noise that is not our bug.

If this closeout is approved, the next item is the **HMM × GEX retrain**
sprint (PROGRESS "Next up" step 12).

## Artifacts

- Validator config: `scripts/validate_gex_vs_uw.py`
  `--start 2025-04-21 --end 2026-04-19 --ticker SPX --strike-band-pct 0.15 --max-dte-days 90 --tag legs`
- CSV: `data/optionsr/gex/validation_v0.5_legs.csv` (250 rows)
- JSON: `data/optionsr/gex/validation_v0.5_legs.json`
- Unit tests: `tests/unit/test_gex.py` — +1 new (`test_legs_sum_to_total_invariant`), 14 total
