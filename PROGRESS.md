# PROGRESS — OptionsR

Updated: 2026-04-19 23:30 ET

## Current sprint

**v0 Sprint 1 — Regime Agent feature pipeline + baseline classifier**

## Done

- [x] Repo created (`CharlesC63/OptionsR`, private)
- [x] Project structure scaffolded (`src/`, `tests/`, `docs/`, `configs/`, `scripts/`)
- [x] `pyproject.toml` with uv, Python 3.12, dependency manifest
- [x] `.gitignore`, `README.md`, `PLAN.md`, `PROGRESS.md`, `ISSUES.md`
- [x] Regime Agent Spec v1.1 committed to `docs/`
- [x] Config / secrets abstraction (`optionsr.config.settings`, `optionsr.config.secrets`)
- [x] Trading calendar helpers (`optionsr.utils.calendar`) backed by pandas-market-calendars
- [x] Structured logging (`optionsr.utils.logging`)
- [x] Polygon client (`optionsr.data.polygon`) — daily aggregates with `available_at` stamps, tenacity retry
- [x] Unusual Whales client (`optionsr.data.unusual_whales`) — daily GEX scaffold (endpoint path to verify)
- [x] Indicator library (`optionsr.features.indicators`) — `sma`, `ema`, Wilder `rsi`, Wilder `adx`
- [x] Feature pipeline (`optionsr.features.pipeline`) — baseline frame with point-in-time assertion
- [x] Baseline ZNTH 7-state classifier (`optionsr.regime.baseline`) — deterministic, §5.4-exact
- [x] CLIs: `python -m optionsr.features.cli`, `python -m optionsr.regime.cli`
- [x] Unit tests: indicators (12) + baseline (17) = 29 cases, all passing
- [x] Gate 2 lookahead test (`tests/lookahead_gates/test_one_bar_delay.py`) — 3 cases, all passing
- [x] GitHub Actions CI (`ci.yml`) — ruff format / ruff lint / mypy strict / unit / lookahead-gate
- [x] Pre-commit config (`.pre-commit-config.yaml`) — ruff + detect-secrets + hygiene hooks
- [x] Local validation sweep: 32/32 tests pass, ruff clean, mypy strict clean

## In progress

- [ ] First real data run: build feature frame for 2014-01-01 → 2024-12-31 against live Polygon
- [ ] Sanity-check baseline regime distribution over that range

## Next up (in order)

1. Verify UW `/gex` endpoint path from the UW docs; correct it in `optionsr.data.unusual_whales` if wrong
2. Run `python -m optionsr.features.cli --start 2014-01-01 --end 2024-12-31` end-to-end
3. Run `python -m optionsr.regime.cli --date 2024-12-31 --features <path>` and eyeball the result
4. Add integration tests (hit live Polygon in a bounded range) under `tests/integration/` gated by env vars
5. Start tuple-axes feature work: VIX/VIX9D/VVIX, VIX futures term structure, RV(20d)
6. HMM sprint: `optionsr.regime.hmm` via pomegranate; filtered-posterior P&L harness; Gate 4b

## Deferred to later sprints

- HMM classifier (`optionsr.regime.hmm` via `pomegranate`)
- Tuple axes derivation
- Execution Context (intraday Redis service)
- Risk / Signal / Execution agents
- AWS EC2 deployment
- IBKR integration

## Known gotchas (living list)

- **VIX9D Polygon endpoint**: may be `I:VIX9D` under indices API, not options.
  Verify before committing.
- **VIX futures term structure**: M1/M2 ratio needs settlement prices, not
  last-trade. Polygon Options Advanced should expose this via the futures
  endpoint but we'll know when we query.
- **UW `/gex` timestamp**: confirm it's SPX close-aligned, not intraday snapshot.
- **Trading calendar**: use `pandas-market-calendars` `XNYS`. Handle early
  closes (day after Thanksgiving, Christmas Eve) correctly — they have
  valid closes that count as sessions.

## Session log

### 2026-04-19 (initial scaffold)

Scope: repo creation, project init, first commit.

Decisions made:
- Dropped ThetaData from the stack (Polygon Advanced subsumes it).
- Local Parquet storage for v0 dev, S3 migration later.
- HMM is an optional install extra (`.[hmm]`) — don't drag pomegranate/torch
  into the baseline-only install.

### 2026-04-19 (continued — v0 feature pipeline + baseline classifier landed)

Scope: wrote data clients, feature pipeline, indicators, baseline classifier,
tests, CI, pre-commit. First commit pushed with 32/32 tests green and all
static checks clean.

Notable:
- Gate 2 (one-bar delay) is the first enforced lookahead test. Implementation
  verifies the *mechanical* invariant (row-local classification + shift
  commutation) since no backtest-P&L harness exists yet — when the HMM lands,
  this gate gets a filtered-posterior P&L layer on top.
- `ISSUE-001` (exposed Polygon key) still open; carrying per user decision.
