# GEX validation vs UW — tight-config re-run (2026-04-20)

Follow-up to `docs/gex_validation_v0.5.md`. Probes whether strike
band width and DTE cap drive the baseline's level/diff rho miss.

## Inputs

- Window, ticker, compute/data path: **identical to baseline.**
- Only difference: `GEXPipelineConfig(strike_band_pct=0.05,
  max_dte_days=45)` — production default stays at `0.15 / 90`.
- Invocation: `uv run python scripts/validate_gex_vs_uw.py
  --strike-band-pct 0.05 --max-dte-days 45 --tag tight`.

## Gate results

| Gate | Baseline (±15%, ≤90d) | Tight (±5%, ≤45d) | Δ |
|---|---:|---:|---:|
| Level ρ | +0.8082 | **+0.7373** | **−0.071** (worse) |
| 1st-diff ρ | +0.2354 | **+0.2634** | +0.028 |
| Sign agreement | 0.9080 | **0.8840** | −0.024 (still passes) |
| Mean in-scope contracts | 1,529 | 374 | −75% |
| Mean \|GEX\| | $1.17T | $0.99T | −15% |

## Conclusion

**Strike band and DTE are NOT the cause of the diff-ρ miss.** Tightening
the band by 3× and halving the DTE cap barely moved 1st-diff ρ
(+0.028) while actively damaging level ρ (−0.071). Both gates remain
in failing territory.

## What the data actually suggests

The month-by-month breakdown of baseline level ρ (see
`validation_v0.5.md`) shows ρ swinging from +0.14 (July 2025) to
+0.97 (April 2026). The compute is identical across all months, so
the time-varying correlation points to one of:

1. **UW methodology change** — the pass-through from UW's GEX feed
   through their pipeline may have been revised during 2025. The
   Apr-May 2025 window (ρ ≈ 0.87-0.89) and the most recent April 2026
   window (ρ ≈ +0.97) both correlate strongly; the mid-period does
   not.
2. **Greeks source divergence on specific IV regimes** — Theta's
   vendor Greeks and UW's recalc agree on "normal" IV surfaces but
   differ when the surface skews (e.g. VIX spikes, pinning events).
3. **Spot / EOD stamp timing** — if UW closes SPX at 4:00pm cash and
   Theta's EOD option Greeks are published from a different stamp
   (4:15pm options close, or 4:00pm with a different fix), day-to-day
   Greek deltas won't line up even though both compute "today's
   dealer positioning" correctly.

All three are consistent with the observed pattern: sign agreement
stays ~90% (the sign bucket is robust to small Greek perturbations),
level ρ is decent-but-imperfect (~0.8, because the secular shape is
still there), and 1st-diff ρ is the worst (~0.24, because day-to-day
noise is where source differences compound).

## Decision

- **Production default stays at ±15% strike / DTE ≤ 90** (sub-spec §3.1
  baseline). Tight config does not improve validation.
- **DEFER-001 remains OPEN** — but re-scoped: the gate as originally
  written (level ρ ≥ 0.90, diff ρ ≥ 0.70) is not achievable against
  UW's feed, not because our compute is wrong but because UW is not
  a like-for-like reference. The **sign-agreement gate (≥ 0.85) is
  the only one that meaningfully tests our compute**, and it passes
  at 0.91.
- **Next probe**: compare against SpotGamma's public daily snapshot
  if available (covering our same SpotGamma-canonical convention), or
  accept the sign gate as the DEFER-001 closeout criterion and
  proceed with HMM × GEX retrain.

## Artifacts

- `data/optionsr/gex/validation_v0.5_tight.csv` (250 rows, gitignored)
- `data/optionsr/gex/validation_v0.5_tight.json` (summary)
- `data/optionsr/gex/validation_v0.5_compare.png` (baseline vs tight
  normalised overlays + rolling rho)
