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

## Deferred items (tracked, not blocking)

### DEFER-001 — In-house GEX computation
**Spec ref:** §5.3, §14
**Status:** v1 scope. v0 uses UW `/gex` as canonical; no in-house computation.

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
