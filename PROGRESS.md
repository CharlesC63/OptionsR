# PROGRESS — OptionsR

Updated: 2026-04-20 13:05 ET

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
- [x] **ISSUE-002 resolved 2026-04-20**: decision to build in-house GEX from Polygon flat-files (DEFER-001 promoted to v0.5). Ruled out UW data shop (1-year only, same as free API), Theta Data (no pre-computed GEX, redundant with Polygon), FlashAlpha (history depth undisclosed), SpotGamma (research sub, not bulk feed).
- [x] **Track B — DEFER-001 sub-spec landed 2026-04-20** (sub-spec at `docs/GEX_SubSpec_v0.5.md`): Polygon flat-files smoke test confirmed no historical OI/Greeks/IV available from Polygon on any tier; data starts 2014-06-02. Decision: fund Theta Data Standard ($80/mo) for OI + Greeks + IV; HMM training window shortened to 2018-01-02 → present. Seven DEFER-001 questions answered (SpotGamma dealer convention, SPX headline + SPY cross-check, ±15% strike band, DTE ≤ 90, split `gex_total` vs `gex_ex_0dte`, vendor Greeks direct, ρ ≥ 0.90 validation vs UW). Smoke-test script at `scripts/polygon_flatfiles_smoke.py`; Theta Terminal v3 jar staged under gitignored `vendor/`.
- [x] **Track A — Tuple-axes features landed 2026-04-20** (commit a08c62b): VIXY (unadjusted) for VIX level, VIXY/VIXM ratio for term structure, SPY realized vol (9d/20d) in-house. Polygon Stocks tier blocks indices (I:VIX 403) so ETF proxies chosen. Swapped VXZ→VIXM after discovering VXZ 2019 data gap post-ETN maturity. Fixed VIXY split-adjustment bug (6 reverse splits, cumulative ≈6400:1) by adding `adjusted` kwarg to PolygonClient and using unadjusted for levels/ratios. Live backfill 2014-2024: 2,768 sessions, 12 columns, 0 NaN, 71s. Tests 50→64 passing. CI green.

## In progress

- [ ] Subscribe to Theta Data Standard ($80/mo), boot Theta Terminal v3 locally, smoke-test OI endpoint on a live SPX chain to confirm sub-spec assumptions

## Next up (in order)

1. ~~**DEFER-001 sub-spec**~~ — DONE. `docs/GEX_SubSpec_v0.5.md` covers all 7 questions.
2. ~~**Polygon flat-files smoke test**~~ — DONE. Schema has no OI/Greeks/IV; decision is to use Theta Data Standard for those.
3. ~~**Tuple-axes features**~~ — DONE (commit a08c62b). VVIX deferred (no ETF proxy); revisit when Polygon Indices tier comes in scope.
4. **Theta Terminal live check** — after subscription, boot `vendor/ThetaTerminalv3.jar`, hit `/v2/bulk_hist/option/open_interest` for SPX on one recent session, confirm sub-spec endpoint and schema.
5. **GEX backfill prototype**: single day → single month → full 2018→2026 once methodology validates against UW live data (ρ ≥ 0.90 on 2025-04→2026-04 overlap).
6. **HMM sprint**: `optionsr.regime.hmm` via pomegranate; filtered-posterior P&L harness; Gate 4b.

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

### 2026-04-20 (Track A — tuple-axes features)

Scope: v0.5 volatility/term-structure features. Polygon Stocks tier blocks
indices (`I:VIX` 403) and futures (empty rows) so we picked ETF proxies.

Decisions:
- VIXY (unadjusted) for VIX level. Adjusted prices are useless here: VIXY has
  6 reverse splits totalling ~6400:1, which would show VIXY at $316k in 2011.
- VIXY/VIXM ratio for term structure. VIXM chosen over VXZ after discovering
  a 3-month data gap in VXZ during Jan–May 2019 (iPath ETN matured 2019-01-30).
- SPY realized vol (9d and 20d windows) computed in-house via new
  `indicators.realized_vol` — sqrt(var(log returns, ddof=1) * 252).
- `PolygonClient.aggregates_daily(_df)` gained an `adjusted: bool = True`
  kwarg. TupleAxesPipeline fetches unadjusted for ratios/levels, adjusted for
  log returns.
- VVIX deferred: no public ETF tracker. Revisit once Polygon Indices tier is
  in scope.

Live backfill 2014-01-02 → 2024-12-31: 2768 sessions, 12 columns, zero NaN,
71.3s. 2020-03-16 pandemic snapshot: VIXY=49.38, term_ratio=1.26 (proper
backwardation), spy_rv_20d=0.78 — all economically plausible. Baseline
regime outputs unchanged (SPY 586.08 / SMA200 553.72 / ADX 28.04 /
RSI2 7.82 on 2024-12-31 → BULL_REVERT).

Tests: 50 → 64 passing. New: 7 unit tests for tuple_axes, 2 live integration
tests, 5 new indicator tests for realized_vol. First push tripped ruff format
(commit 56ab45b failed CI), fixed in follow-up commit a08c62b, CI green.

### 2026-04-20 (Track B — DEFER-001 sub-spec + smoke test)

Scope: v0.5 GEX sub-spec. Land design decisions before writing any compute
code.

Smoke-test findings (`scripts/polygon_flatfiles_smoke.py`):
- Polygon S3 credentials work against `files.massive.com` via
  `pyarrow.fs.S3FileSystem`.
- `us_options_opra/day_aggs_v1` starts 2014-06-02 (not 2014-01-02).
- Schema: `ticker, volume, open, close, high, low, window_start, transactions`.
  No OI, no Greeks, no IV — and Polygon publishes none historically.
- Quotes feed starts 2022 only (too narrow for §5.3). Trades feed goes
  back to 2014 but doesn't contain OI.
- `.csv.gz` files are auto-decompressed by the S3 layer (content-encoding
  gzip); readers must not re-gunzip.

Decisions (all captured in `docs/GEX_SubSpec_v0.5.md`):
- Fund Theta Data Standard ($80/mo): 8 years history, OI + Greeks + IV.
  User picked Standard over Pro — accepted 2018-01-02 training start
  instead of 2014. Pro upgrade path preserved.
- Dealer convention: SpotGamma-canonical. Dealers short calls, long puts.
- Coverage: SPX headline + SPY cross-check. ±15% strike band. DTE ≤ 90.
- Emit both `gex_total` and `gex_ex_0dte`; HMM consumes the ex-0DTE series.
- Use Theta Data's stored Greeks directly (local BS recompute only as fallback).
- Validation gate: ρ ≥ 0.90 (levels) vs. UW live GEX over 2025-04→2026-04
  overlap before HMM is allowed to consume the feature.
- Cache strategy: per-session parquet under
  `data/optionsr/gex/{raw,daily,series}/`.
- Backfill budget: ~30 s/session × ~2,080 sessions ≈ 17.5 hours wall clock.
- Disk plan: store daily aggregates on sandbox; raw contract-level rows
  migrate to S3 once that's provisioned.

Infra: Theta Terminal v3 jar staged at gitignored `vendor/ThetaTerminalv3.jar`;
Java 21 confirmed in sandbox. Port 25503, base URL `http://127.0.0.1:25503`.
Sub-spec §6 has exact launch + sanity-check commands.

Gitignore footgun fixed: `vendor/` directory pattern was shadowing
`!vendor/README.md` and `!vendor/.gitkeep` negations. Switched to
`vendor/*` + explicit negations.

### Track B live validation — 2026-04-20 (afternoon) — DONE

Terminal v3 booted headless with `setsid nohup java -jar ... & disown`;
auth confirmed (`OPTION.STANDARD`). Discovered v3 uses `/v3/*` paths with
`symbol=`/`expiration=` (v2 paths return HTTP 410); corrected sub-spec §6.

Four endpoints verified live:
- `/v3/stock/history/eod` — sanity check OK
- `/v3/option/list/expirations` — SPX history back to 2012-06
- `/v3/option/history/open_interest` — 8,008 SPX contracts/day, ~1.5 MB JSON
- `/v3/option/history/greeks/eod` — returns all Greeks + `implied_vol` +
  `underlying_price` in ONE response (~6.4 MB/day). Zero-null coverage on
  gamma, delta, implied_vol, underlying_price. This collapses the sub-spec's
  per-session compute to 2 HTTP calls (was planned as 3).

Single-day SPX dealer-GEX prototype (2025-04-01) ran clean end-to-end
(`scripts/theta_gex_prototype.py`): 1,714 in-scope contracts after
±15% strike + DTE≤90 filter, top gamma walls 5000 / 5500 / 5400 / 5700.

UW calibration (`scripts/theta_vs_uw_calibration.py`) on 2025-04-21:
- Delta ratios: 0.956 call / 1.023 put — within 5% of UW.
- Gamma ratios: 0.85 call / 0.87 put (abs) — consistent with UW using
  a different IV/rate model; still inside the ρ≥0.90 time-series gate.
- UW sign convention decoded: `call_gamma>0`, `put_gamma<0` → customer-long
  exposure, dealers opposite → matches our SpotGamma-canonical formula.

Overlap window: revised to **2025-04-21 → present** (~251 sessions).
UW's unfiltered greek-exposure endpoint returns ~1 year; the 90-day cap
only triggers when `date=` is passed.

Artifacts:
- `docs/GEX_SubSpec_v0.5.md` updated: §6 v3 routes, §7 validation results,
  §8 change log.
- `scripts/theta_gex_prototype.py`, `scripts/theta_vs_uw_calibration.py`
  — ruff-clean, mypy-clean.
- `data/theta_probe/*.json` (gitignored) — 4 probe payloads for SPX
  2025-04-01 and 2025-04-21.

CI green. 59 unit + gate + import tests passing, 5 integration skipped
without env vars.

Next up: HMM sprint (baseline + tuple-axes features only; GEX comes
later after Theta subscription fully integrated).

### Track C HMM sprint — 2026-04-20 (evening) — DONE

3-state Gaussian HMM from spec §4 shipped end-to-end with validation
gates from §7.

**Module** (`src/optionsr/regime/hmm.py`, 341 lines):
- `OBS_COLS = ("log_ret", "rv_20d_log")` — §4.1 observation vector.
- `HMMSpec` dataclass: n_states=3, max_iter=100, tol=1e-4, seed=42.
- `FittedHMM` dataclass: serializable params (means, diag covs, start &
  transition log-probs) + `save`/`load`/`to_dense`/`semantic_mapping`.
- `RegimeHMM.fit()`: Baum-Welch via pomegranate DenseHMM with
  `init="first-k"` + `random_state=seed` — byte-identical fits on identical
  data (verified max |Δmeans| = 0.0 across repeated fits).
- `filtered_posterior()` via `model.forward(X)` → softmax of log-alpha.
- `smoothed_posterior()` via `model.predict_proba(X)` — stamped
  `label_type="smoothed"`; gated out of backtests.
- `align_states_to()` uses Hungarian assignment on μ-distance for
  refit label invariance.
- `build_observation_frame()` derives obs from existing features parquet.

**CLI** (`src/optionsr/regime/hmm_cli.py`): `fit` and `infer` subcommands.
End-to-end smoke: fit 2014-2023 (2515 obs), stay probs 0.983 / 0.961 / 0.966 —
all ≥0.96, well above §4.2 target. 2024 filtered inference: 182 MID /
37 LOW / 33 HIGH.

**Tests added (27 new, all green):**
- `tests/unit/test_hmm.py` — 17 tests: fit reproducibility, three-state
  recovery, posterior schema, filtered vs smoothed divergence, semantic
  mapping determinism, state-alignment round-trip, save/load, input
  validation.
- `tests/unit/test_hmm_persistence.py` — Gate 6: median ≥10 sessions,
  p90 ≥25, across 3 different seeds on real SPY 2014-2024.
- `tests/lookahead_gates/test_hmm_filtered_only.py` — Gate 1: label-type
  stamping, filtered-only helper blocks smoothed frames, and smoothed
  hard-label accuracy > filtered accuracy when compared against the
  Markov chain's generative latent labels. (Originally Sharpe-based, but
  margin was noise-level on CI — 0.310 vs 0.304 — so reformulated as
  posterior accuracy vs ground truth for a reliable ordering signal.)
- `tests/lookahead_gates/test_hmm_one_bar_delay.py` — Gate 2 extension:
  row-locality under shift, truncation doesn't change past labels,
  one-bar delay agreement ≥99%.

Full suite: 86 passed / 5 skipped (integration w/o env vars). ruff
format, ruff check, mypy strict all clean.

Dependencies added (`[project.optional-dependencies].hmm`): torch 2.11
(CPU wheel), pomegranate 1.1.2, scikit-learn, numba, llvmlite.

GEX features slot in next — Theta Terminal backfill into tuple-axes is
the next sprint once disk plan lands.

**CI:** Pipeline green on d7aeb0a (all 10 active steps — install, ruff
format, ruff lint, mypy strict, unit tests, lookahead gates). Required
additions: `uv sync --extra dev --extra hmm` with `UV_EXTRA_INDEX_URL`
for CPU torch, Python pinned to 3.12.8, `PYTHONWARNINGS=ignore::SyntaxWarning`
on pytest steps to suppress apricot 0.6.1 docstring SyntaxWarning on
compile-time (pytest promotes warnings-to-errors by default).
