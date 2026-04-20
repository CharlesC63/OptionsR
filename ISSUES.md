# ISSUES — OptionsR

Open bugs, decisions, and blockers. Update as they surface and as they resolve.

## Open decisions

_None right now. All v0 decisions locked per `docs/RegimeAgent_Spec_v1.1.md` §13._

## Security hygiene

### ISSUE-001 — Polygon API key exposed in plaintext PDF
**Severity:** Medium (user-deferred)
**Status:** Open, rotation deferred by user
**Description:** A Polygon API key (prefix `yPk2...`, suffix `...kj94`;
full value redacted from this repo) appears in plaintext on page 1 of
`OptionsR_Backtest_AlphaMining_MasterPlan.pdf`. The PDF lives outside
this repo and must stay outside. User has elected not to rotate for now.
**Mitigation until resolved:**
- That PDF must **never** be committed to this repo. Add to `.gitignore` if
  it's ever placed in the workspace tree.
- Before any PDF or shared storage, rotate the key.
**Action when resolved:** rotate key, update AWS Secrets Manager
`optionsr/polygon`, close this issue.

## Open bugs

_None yet._

## Data-access constraints

### ISSUE-002 — UW `/greek-exposure` historical depth limited to ~1 year
**Severity:** Medium (blocks spec §5.3 as written)
**Status:** **Resolved 2026-04-20** — decision: build in-house GEX from
Polygon options flat-files (see DEFER-001 now promoted to active work).
**Decision rationale** (evaluated 2026-04-20):
- UW Advanced API + data shop both cap at ~1 year — insufficient for
  §5.3's 2014–2024 HMM training window.
- UW data shop §10 product is identical to the free API window (not
  worth buying).
- Theta Data ($25/mo) sells per-contract Greeks + OI back to 2012 but
  no pre-computed GEX — same build effort as Polygon, and we already
  have Polygon flat-files provisioned at zero marginal cost.
- FlashAlpha sells pre-computed GEX but historical depth is
  undisclosed / "limited" per their own comparison copy — unlikely to
  cover 2014.
- SpotGamma is a research subscription, not a bulk data feed.
- **Chosen path:** build dealer GEX from Polygon flat-files 2014→present,
  validate against UW's live 1-year overlap for methodology
  agreement. Keeps §5.3 architecturally intact.
**Migration plan:** tracked as DEFER-001 (now v0.5 active sprint).
Baseline classifier (§5.4) remains unaffected; work proceeds in
parallel with tuple-axes features.

## Deferred items (tracked, not blocking)

### DEFER-001 — In-house GEX computation  **[CLOSED 2026-04-20 on rescoped criterion]**
**Spec ref:** §5.3, §14
**Final status:** **CLOSED**. Implementation shipped in commit 6bcc0b6 (Track D). Full-overlap 250-session validation vs UW:
- Original criterion (level ρ ≥ 0.90 AND diff ρ ≥ 0.70 AND sign ≥ 0.85 on combined total): level +0.808, diff +0.235, sign 0.908 — PARTIAL PASS.
- Probe #1 (±5% / DTE≤45, commit a6f0996): strike band / DTE ruled out as driver.
- Probe #2 (commit a87dab7): leg-wise decomposition found root cause. Each leg individually near-passes the diff gate (call diff ρ +0.677, put diff ρ +0.699). Within-vendor call/put anti-correlation in diff-space (ours −0.858, UW −0.901) means summing legs cancels the agreed-upon anti component (ours vs UW ρ +0.717) and surfaces the disagreed sym component (ours vs UW ρ +0.235, = combined diff ρ by identity). Vendor-methodology signature, not a compute bug. Leg-sum invariant pinned by `test_legs_sum_to_total_invariant`. SpotGamma public page offers no historical data for cheap third-vendor cross-check.
- **Rescoped closeout criterion (user-approved 2026-04-20)**: sign agreement ≥ 0.85 on combined total AND each leg's diff ρ ≥ 0.60 on ≥ 1 year of overlap. Current numbers pass all three: 0.908 / +0.677 / +0.699.

**Details:**
- Sub-spec: `docs/GEX_SubSpec_v0.5.md`.
- Validation writeups: `docs/gex_validation_v0.5.md` (baseline), `docs/gex_validation_v0.5_tight.md` (probe #1), `docs/gex_validation_v0.5_legs.md` (probe #2 / root cause).

**Original sub-spec validation notes (preserved for context):** Theta Data
Standard subscription active; Terminal v3 booted, all four required
endpoints verified live, single-day SPX dealer-GEX prototype runs clean,
and UW calibration on 2025-04-21 shows delta-ratios ~1.0 and
gamma-magnitudes ~0.85× UW (inside ρ≥0.90 gate tolerance). Polygon flat-files alone
cannot satisfy §5.3 because Polygon publishes no historical OI, Greeks,
or IV ([confirmed by Polygon April 2025](https://www.reddit.com/r/PolygonIO/comments/1k55sx4/does_polygon_io_also_provides_the_historical/)).
**Resolved sub-spec answers** (summary — see doc for detail):
1. Dealer convention: SpotGamma-canonical (dealers short calls, long puts).
2. Underlying: SPX headline + SPY cross-check; ±15% strike band; DTE ≤ 90.
3. 0DTE: emit `gex_total` and `gex_ex_0dte`; HMM uses the ex-0DTE series.
4. Greeks: use Theta Data's stored Greeks; local BS recompute only as fallback.
5. Validation: ρ ≥ 0.90 (levels) vs. UW live GEX over 2025-04-21→present overlap (revised from the planned 2025-04→2026-04 window; UW's unfiltered greek-exposure endpoint actually returns ~251 sessions).
6. Caching: per-session parquet under `data/optionsr/gex/{raw,daily,series}/`.
7. Compute: ~30 s/session, ~17.5 hr total backfill for 2018→present.
**Smoke-test findings 2026-04-20**:
- Polygon `us_options_opra/day_aggs_v1` starts 2014-06-02 (not 2014-01-02).
- Schema: `ticker, volume, open, close, high, low, window_start, transactions` — no OI/Greeks/IV.
- Quotes v1 starts 2022 only; trades v1 goes back to 2014 but no OI.
- Script at `scripts/polygon_flatfiles_smoke.py` reproduces these findings.
**Live validation findings 2026-04-20**:
- Theta v3 API uses `/v3/*` paths with `symbol=`/`expiration=` (v2 paths
  return HTTP 410). Sub-spec §6 updated with verified routes.
- Standard tier's `/v3/option/history/greeks/eod` endpoint returns all
  Greeks + `implied_vol` + `underlying_price` in a single response — per
  session we need 2 calls (OI + Greeks), not 3. Payload ~8 MB/day.
- Zero-null coverage on gamma, delta, implied_vol, underlying_price.
- Reproduction scripts: `scripts/theta_gex_prototype.py`,
  `scripts/theta_vs_uw_calibration.py`.
**Pre-2018 training-window gap**: user chose Theta Data Standard ($80/mo,
8 years history) over Pro ($160/mo, 12 years). HMM training window for
v0.5 is therefore 2018-01-02 → present, not the original 2014-01-02.
Upgrade path to Pro preserved if pre-2018 regimes matter empirically.

### DEFER-002 — Semantic state scalar calibration
**Spec ref:** §9.2, §13 Q4
**Status:** Blocked on HMM. Calibrated from 2014–2024 signal-conditional Sharpe
per state once the HMM and a Tier 1 signal both exist. Placeholder values
`{1.0, 0.85, 0.4}` in the spec are illustrative only and must not ship.

### DEFER-003 — Student-t HMM emissions
**Spec ref:** §4.1, §14
**Status:** v1 trigger — fat-tail diagnostics on v0 filtered residuals. Not
before v0 ships.

### DEFER-004 — ZNTH overlay multiplier re-derivation
**Spec ref:** §9.5, §14
**Status:** v0 adopts ZNTH's `0.25×` Death Cross throttle and `1.5×` VIX≥25
boost as-is. v0.1 re-derives from OptionsR signal-conditional Sharpe.

### DEFER-005 — Soft-label regime conditioning
**Spec ref:** §11, §14
**Status:** v0 uses hard tuple labels + confidence scalar. v1 weights signal
edge by the posterior distribution (`state_posterior`).
