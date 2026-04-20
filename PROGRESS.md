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
- [x] Fixed `.gitignore` footgun that excluded `src/optionsr/data/` from initial commit (commit cb9d09b)
- [x] Added `tests/unit/test_package_imports.py` to pin public import surface
- [x] Verified UW `/greek-exposure` contract against live API; corrected headers, params, schema, docstrings
- [x] **Live Polygon run**: 2014-01-02 → 2024-12-31 feature frame built in 38s (2768 sessions, all passing point-in-time assertion)
- [x] **Live regime eyeball**: 2024-12-31 → BULL_REVERT (SPY 586, SMA200 553, ADX 28, RSI2 7.8) — matches expectations
- [x] **Full distribution sanity**: CHOP 31.6% / MIXED 28.5% / BULL_TREND 12.6% / BULL_REVERT 12.6% / BEAR_TREND 8.6% / BEAR_CHOP 3.9% / BEAR_REVERT 2.2% — intuitive for a decade of mostly bull markets
- [x] Added `tests/integration/test_live_clients.py` (Polygon schema + UW schema + GEX summation). Auto-skips without keys
- [x] Logged ISSUE-002: UW GEX history on Advanced is ~1 year only, not the 10+ years spec §5.3 assumed

## In progress

- [ ] Decide on UW GEX history (ISSUE-002): email UW for full data, or drop GEX from the HMM feature set.
- [ ] Begin tuple-axes features (VIX / VIX9D / VVIX / VIX futures via Polygon).

## Next up (in order)

1. **Decide GEX policy** (ISSUE-002): email `dev@unusualwhales.com` for full history, OR amend spec §5.3 to declare GEX an execution-context-only input.
2. Evaluate Polygon flat-files (S3 `flatfiles` bucket at `files.massive.com`) for bulk historical ingest — would speed up multi-year backfills and potentially enable in-house GEX computation (DEFER-001).
3. Start tuple-axes feature work: VIX / VIX9D / VVIX / VIX futures term structure, RV(20d).
4. HMM sprint: `optionsr.regime.hmm` via pomegranate; filtered-posterior P&L harness; Gate 4b.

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
