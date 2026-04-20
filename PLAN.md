# PLAN — OptionsR

Read this at the start of every session.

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

## Architecture (6 agents)

1. **Orchestrator** — state machine, circuit breakers, scheduling
2. **Regime Agent** — daily classifier + intraday execution context
3. **Hypothesis Agent** — formal hypothesis registry and lifecycle
4. **Signal Research Agent** — signal library, evaluation, gate enforcement
5. **Risk Agent** — Kelly sizing, regime-scalar composition, kill switches
6. **Execution Agent** — order construction, fills, reconciliation
7. **Monitor-Reconcile** — live vs. paper-fill diff, PnL attribution

(Agent-6 is the "Monitor" from the plan; counting it as a peer.)

## Current scope — v0 Sprint 1

**Regime Agent — feature pipeline + baseline classifier.**

Per the refined spec (`docs/RegimeAgent_Spec_v1.1.md`), v0 builds only:

1. §5 feature pipeline (point-in-time, lookahead-safe)
2. §5.4 baseline ZNTH 7-state classifier
3. Gate 2 CI test (one-bar delay lookahead check)

The HMM, the tuple axes, and the Execution Context come in later sprints.
Baseline-first is deliberate — it gives downstream agents a live regime
channel to build against while the HMM is still in design.

## Out of scope for v0

- HMM classifier
- Tuple taxonomy (vol_level / term_structure / trajectory / trend)
- Execution Context intraday service
- All other agents
- AWS EC2 deployment (local dev only)
- Live or paper trading wires
- Backtester / alpha mining pipeline

## Stack decisions (locked)

| Area | Choice | Rationale |
|---|---|---|
| Language | Python 3.12 | Broad ecosystem, pomegranate compat |
| Deps | `uv` | Fast, reproducible, lockfile-first |
| Data (historical) | Polygon Options Advanced | Subsumes ThetaData at OptionsR tier |
| Data (flow/GEX) | Unusual Whales Advanced | `/gex` canonical for v0 (spec §5.3) |
| Execution broker | IBKR + `ib_async` | `ib_insync` is dead |
| HMM lib (next sprint) | `pomegranate` | Extensible to Student-t in v1 |
| Storage (dev) | Local Parquet at `~/data/optionsr/` | Fast iteration, free |
| Storage (prod) | S3 (later) | Migration path preserved |
| Secrets | AWS Secrets Manager (prod) + `.env` (dev) | |
| CI | GitHub Actions | |
| Repo | Private, `CharlesC63/OptionsR` | |

## Non-negotiable principles

1. **No lookahead. Ever.** Every feature is stamped with `available_at` and
   backtests filter by it. Gate 2 in CI enforces this on every commit.
2. **Filtered posterior only for backtest P&L.** Smoothed labels are
   forbidden for performance calculation. When HMM lands, this is CI-enforced.
3. **No p-hacking.** Thresholds live in `configs/*.yaml`, are versioned, and
   changing them requires a hypothesis-workflow entry.
4. **DSR over raw Sharpe.** Any performance claim uses the Deflated Sharpe
   Ratio (Bailey/LdP 2014) with multiple-testing adjustment.
5. **Fail open, not frozen.** If the HMM breaks, route through baseline.
   If a data feed is stale, halt entries, not exits.
6. **Version everything that makes a decision.** Models, configs, feature
   definitions. Cemetery retention for retired artifacts.

## Compaction-safe protocol

This project is built with Claude Code over many sessions. To survive context
compaction:

- **PLAN.md** (this file) — rarely changes
- **PROGRESS.md** — state of the build, updated each session
- **ISSUES.md** — open bugs, decisions, blockers
- Start every session reading all three.
