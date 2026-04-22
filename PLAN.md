# PLAN — OptionsR

Read this at the start of every session. Updated 2026-04-22.

## Mission

Build a systematic, regime-aware options trading bot that trades a $10k account
through IBKR with positive risk-adjusted edge after costs. Successor to
OptionsZenith (ZNTH) — Sprint 20 left ZNTH with 9 production blockers; OptionsR
is the from-scratch redesign that fixes the architectural roots of those
blockers.

## North star

Ship a single regime-conditioned options strategy family into live paper
trading, end-to-end, with CI-enforced validation gates, before writing a
second signal.

## Architecture (6+1 agents)

1. **Orchestrator** — state machine, circuit breakers, scheduling
2. **Regime Agent** — daily classifier + intraday execution context
3. **Hypothesis Agent** — formal hypothesis registry and lifecycle
4. **Signal Research Agent** — signal library, evaluation, gate enforcement
5. **Risk Agent** — Kelly sizing, regime-scalar composition, kill switches
6. **Execution Agent** — order construction, fills, reconciliation
7. **Monitor-Reconcile** — live vs. paper-fill diff, PnL attribution

(Agent-7 is the "Monitor" from the plan; counting it as a peer.)

As of 2026-04-22, the Regime Agent is feature-complete for v0; the Risk Agent
ships a scalar-only v0; the Signal Research Agent ships a structural v0 of the
library; the other four agents are post-v0.

## Current scope — v0.5 (in flight)

**Working title:** "v0.5 = Regime+Risk scalar+Signal library (structural),
pending empirical calibration."

Per `docs/RegimeAgent_Spec_v1.1.md`, v0.5 covers:

1. §4 — 3-state Gaussian HMM (Track C) **[SHIPPED]**
2. §5 — feature pipeline, tuple axes, regime labeling (Track A + §5 labeling) **[SHIPPED]**
3. §5.3 — in-house dealer GEX from Theta Data (Track D, replaces UW for history) **[SHIPPED]**
4. §5.4 — ZNTH 7-state baseline classifier **[SHIPPED]**
5. §6 — Risk-Agent scalar v0 (spec-default multipliers, pending re-derivation) **[SHIPPED — calibration pending]**
6. §7 — validation gates (Gate 1 filtered-only, Gate 2 one-bar delay, Gate 3
   regime stability/CPCV, Gate D stay-prob floor, Gate F k-sweep, Gate G
   detection-lag, Gate H holdout degradation) **[SHIPPED]**
7. §9.1 — signal library structural wiring (vrp_short_premium, bull_put_spread,
   bull_call_spread) **[SHIPPED — marked `structural_v0_uncalibrated`]**

v0.5 is **not deployable** until the remaining items below land.

### Critical path to deployable v0.5

One sequential chain, in order:

1. **Options PnL backtester** (D-008) — entry/exit rules for the three Tier 1
   signals: strike selection, DTE window, roll logic, defined-risk exits.
2. **Gate 4 / 4b stratification harness** — signal-conditional Sharpe per
   tuple axis and per HMM state, DSR-adjusted per Harvey/Liu/Zhu 2016, vs
   ZNTH baseline.
3. **Empirical precondition calibration** — flips each signal YAML's
   `calibration_status: structural_v0_uncalibrated` → `gate4_calibrated` with
   DSR metadata attached.
4. **§6 scalar re-derivation** (DEFER-002, spec §0 line 12) — replace the
   `{1.0, 0.85, 0.4}` placeholder multipliers with signal-conditional Sharpe
   per state. Required pre-deploy.
5. **§9.5 ZNTH overlay predicates** — blocked on two small open decisions
   (EMA vs SMA convention; VIX threshold source — VIXY ETF proxy vs true VIX).

Once (1)–(5) ship, v0.5 is a deploy candidate.

## Out of scope for v0 / v0.5

- Student-t HMM emissions (DEFER-003; v1 trigger on fat-tail residual diagnostics)
- Soft-label regime conditioning (DEFER-005; v1)
- Orchestrator, Hypothesis, Execution, Monitor-Reconcile agents
- AWS EC2 deployment (local dev only)
- Live or paper trading wires (IBKR integration is post-v0.5)
- Intraday Execution Context service

## Stack decisions (locked)

| Area | Choice | Rationale |
|---|---|---|
| Language | Python 3.12.8 (pinned) | Broad ecosystem, pomegranate compat |
| Deps | `uv` | Fast, reproducible, lockfile-first |
| Data (equities / ETF proxies) | Polygon Options Advanced | Daily aggregates, split-aware |
| Data (options Greeks + OI) | Theta Data Standard ($80/mo) | 8-year history, OI + Greeks + IV in one call |
| Data (flow / live GEX cross-check) | Unusual Whales Advanced | Cross-check only — UW history caps at ~1 year |
| GEX compute | In-house, SpotGamma-canonical | §5.3; closed DEFER-001 on rescoped criterion |
| Execution broker | IBKR + `ib_async` | `ib_insync` is dead |
| HMM lib | `pomegranate` 1.1.2 + torch 2.11 (CPU) | Extensible to Student-t in v1 |
| Storage (dev) | Local Parquet at `data/optionsr/` and `~/data/optionsr/` | Fast iteration, free |
| Storage (prod) | S3 (later) | Migration path preserved |
| Secrets | AWS Secrets Manager (prod) + `.env` (dev) | |
| CI | GitHub Actions | |
| Repo | Private, `CharlesC63/OptionsR` | |

## Non-negotiable principles

1. **No lookahead. Ever.** Every feature is stamped with `available_at` and
   backtests filter by it. Gate 2 in CI enforces this on every commit. Gate D's
   rolling-z point-in-time invariant is also CI-enforced as of D-009 audit.
2. **Filtered posterior only for backtest P&L.** Smoothed labels are
   forbidden for performance calculation; Gate 1 enforces `label_type`
   stamping. Gate 3 (retrospective regime stability) is the one sanctioned
   smoothed-posterior consumer, with filtered retained as opt-in.
3. **No p-hacking.** Thresholds live in `configs/*.yaml`, are versioned, and
   changing them requires a hypothesis-workflow entry.
4. **DSR over raw Sharpe.** Any performance claim uses the Deflated Sharpe
   Ratio (Bailey/LdP 2014) with multiple-testing adjustment.
5. **Fail open, not frozen.** If the HMM breaks, route through baseline.
   If a data feed is stale, halt entries, not exits.
6. **Version everything that makes a decision.** Models, configs, feature
   definitions. Cemetery retention for retired artifacts.
7. **Gate-failure blocks persistence.** A version bump that fails any of
   Gates D/E/F/G/H cannot overwrite the current production manifest
   (enforced by `regime.refit`, D-009).

## Compaction-safe protocol

This project is built over many sessions. To survive context compaction:

- **PLAN.md** (this file) — updated on material scope changes
- **PROGRESS.md** — state of the build, updated each session
- **ISSUES.md** — open bugs, decisions, blockers
- **docs/RegimeAgent_Spec_v1.1.md** — authoritative spec
- **docs/DECISIONS.md** — decision log
- Start every session reading PLAN.md + PROGRESS.md + ISSUES.md.
