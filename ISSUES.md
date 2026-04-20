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

### DEFER-001 — In-house GEX computation  **[PROMOTED to v0.5 — 2026-04-20]**
**Spec ref:** §5.3, §14
**Status:** Active sprint. Promoted because ISSUE-002 forced the
decision earlier than originally planned. v0 baseline classifier does
not depend on this; HMM sprint does.
**Sub-spec required before coding** (pending):
1. Dealer-positioning assumption (naive long-calls / short-puts vs.
   UW-style customer flow model).
2. Strike coverage (SPY vs. SPX vs. both) and expiry window (4 nearest
   per SpotGamma canon vs. full chain).
3. 0DTE handling — included in total, or separate signal?
4. Gamma recomputation vs. using Polygon-stored Greeks (if present
   in flat-files at EOD).
5. Validation plan: agreement ≥ ρ=0.90 with UW live GEX on overlapping
   2025-04→2026-04 window before accepting the historical series.
6. Caching strategy (Parquet per day under `data/optionsr/gex/`).
7. Compute cost estimate for full 2014→present backfill on this
   sandbox (2 vCPU / 8 GB).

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
