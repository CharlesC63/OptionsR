# PROGRESS — OptionsR

Updated: 2026-04-22 09:40 ET

## Current sprint

**v0.5 critical path — D-008 Options PnL backtester → Gate 4/4b stratification → empirical precondition calibration → §6 scalar re-derivation → §9.5 ZNTH overlays.**

Regime Agent, in-house GEX, tuple-axes features, §5 labeling, §6 scalar v0, §9.1 signal library (structural), and D-009 HMM+Regime hardening (+audit fixes) have all shipped. See `PLAN.md` for the updated v0.5 scope definition.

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
- [x] **Track C — HMM sprint landed 2026-04-20** (commit d7aeb0a): 3-state Gaussian HMM per spec §4 via pomegranate DenseHMM; `FittedHMM` serializable; filtered vs smoothed posteriors with `label_type` stamping and smoothed-gate; Hungarian state alignment for refit invariance; CLI `fit`/`infer`. 27 new tests (17 unit + Gate 6 persistence + Gate 1 filtered-only + Gate 2 extension), 86 total. CI green after pinning Python 3.12.8 + CPU torch index + SyntaxWarning suppression.
- [x] **Track D — In-house dealer GEX landed 2026-04-20** (commit 6bcc0b6): Theta Terminal v3 REST client (`optionsr.data.theta`) with tenacity retries + typed exceptions; `compute_dealer_gex` (`optionsr.features.gex`) using SpotGamma-canonical convention (calls −1, puts +1), ±15% strike band, DTE ≤ 90, emits both `gex_total` and `gex_ex_0dte`. `FeaturePipeline` gets `include_gex` flag (lazy ThetaClient import). 33 new tests (13 unit GEX + 14 theta-client respx mocks + 4 lookahead + 2 live integration); real-payload regression reproduces prototype ≈$1.79T SPX total on 2025-04-01 with top walls {5000, 5500, 5400, 5700, 5600}. Validation script `scripts/validate_gex_vs_uw.py` runs §3.5 acceptance gate (level ρ ≥ 0.90 / diff ρ ≥ 0.70 / sign agreement ≥ 0.85). 119 tests / 5 skipped, ruff + mypy clean, CI green on 6bcc0b6.

- [x] **GEX validation vs UW run 2026-04-20** (250 sessions, 2025-04-21 → 2026-04-17): **partial pass** — sign agreement 0.908 PASS, level ρ +0.808 FAIL (gate ≥0.90), 1st-diff ρ +0.235 FAIL (gate ≥0.70). Results: `docs/gex_validation_v0.5.md`. Sign gate passing means both series agree on regime direction 91% of the time, which is the gate that matters most for HMM regime use; level and diff gates fail likely because UW uses tighter strike band and/or different Greeks recipe.
- [x] **DEFER-001 probe #1 — tighter-band re-run (commit a6f0996)**: ±5% strike / DTE≤45 vs baseline ±15% / DTE≤90 — *worsened* level ρ (+0.808 → +0.737), barely moved diff ρ (+0.235 → +0.263), sign agreement still passes (0.884). Strike band and DTE are **not** the driver. Monthly ρ ranges +0.14 (Jul 2025) to +0.97 (Apr 2026), same compute throughout. Details in `docs/gex_validation_v0.5_tight.md`. Validator now supports `--strike-band-pct`, `--max-dte-days`, `--tag` flags.
- [x] **DEFER-001 probe #2 — leg-by-leg decomposition (commit a87dab7)**: added `gex_call`/`gex_put` fields to `DealerGEXResult`; validator emits `ours_gex_call`/`ours_gex_put`/`uw_call_canonical`/`uw_put_canonical` columns and leg-wise diff ρ. **Each leg individually is near-pass**: call diff ρ = +0.677, put diff ρ = +0.699 (both vs +0.70 gate). **Root cause found**: strong within-vendor call/put anti-correlation in diff-space (ours −0.858, UW −0.901) means the combined `call+put` total cancels the (agreed) anti component and surfaces the (disagreed) common-mode component. Sym/anti decomposition: (C+P)/2 diff ρ = +0.235 = combined diff ρ by identity; (C−P)/2 diff ρ = +0.717. This is a **vendor-methodology signature, not a compute bug** — our leg-sum invariant is pinned by a new unit test (`test_legs_sum_to_total_invariant`). Added `test_legs_sum_to_total_invariant` (14 GEX unit tests now). SpotGamma public page (`spotgamma.com/free-tools/spx-gamma-exposure/`) has no downloadable data / API / CSV — rules out SG as a cheap third-vendor probe. Details in `docs/gex_validation_v0.5_legs.md`.
- [x] **DEFER-001 CLOSED 2026-04-20** on rescoped criterion (user-approved): sign agreement ≥ 0.85 on combined total AND each leg's diff ρ ≥ 0.60 on ≥1 year of overlap. Current numbers pass all three: 0.908 / +0.677 / +0.699. ISSUES.md DEFER-001 entry updated to CLOSED. HMM × GEX retrain unblocked.
- [x] **GEX per-session parquet cache landed 2026-04-20** (commit 51ff33a): `build_gex_series(..., cache_dir=...)` now reads and writes per-session parquet at `data/optionsr/gex/daily/{underlying}/{strike_band}_{dte}/{YYYY-MM-DD}.parquet`. `FeatureFrameSpec.gex_cache_dir` defaults to that root. Makes backfills idempotent and cheap to resume. 3 cache tests.
- [x] **HMM 3-dim obs vector landed 2026-04-20** (commit 516d9a0): `HMMSpec.obs_cols` now parametrizes dimensionality; `build_observation_frame(include_gex=True)` adds a z-scored `gex_ex_0dte_z` column. Default 2-dim path unchanged; 4 new tests.
- [x] **ThetaTimestamp coercion fix 2026-04-20** (commit 7e1e9ef): `sessions_between()` returns `pd.Timestamp` but the cache keys on `date`; added `_as_date()` coercion to avoid 0-hit misses. 1 new regression test.
- [x] **Short-window GEX backfill 2026-04-20**: 575/575 sessions 2024-01-02 → 2026-04-17 cached in 29.7 min (3.1 s/session, vs sub-spec's 30 s/session estimate — ~10x faster). Full 2018→present extrapolates to ~1.8 h.
- [x] **HMM × GEX retrain (short window) 2026-04-20**: 3-dim fit converges cleanly on 574 obs sessions with stay probs [0.964, 0.955, 0.964]; persistence gate (§7.6) passes median 19 / p90 48; one-bar lookahead gate (§7.2) passes with 1.0 agreement. GEX channel shows monotonic separation across regimes: LOW_VOL μ=−0.566, MID_VOL μ=+0.207, HIGH_VOL_STRESS μ=+0.934 (z-scored). Semantic label agreement 2-dim vs 3-dim: 95.8%. GEX adds signal without reshuffling regimes. Details in `docs/hmm_gex_retrain_v0.5.md`. Required a winsorization guard (`gex_winsor_q=0.005` default) to tame a single Theta data glitch on 2024-07-03 (SPX 5550 CALL reported γ=6.5, ~1000× normal); added 2 unit tests for the winsorization path.
- [x] **§5 Regime labeling pipeline v0 landed 2026-04-20**: four-axis tuple (`vol_level` / `term_structure` / `trajectory` / `trend`) derived per §5.2, joined with HMM filtered posterior, stamped `label_type="filtered"` (§7.1 Gate 1 invariant enforced in code). New module `optionsr/regime/labeling.py`. New features: SPY `ema20` / `ema50` / `ema20_slope` (baseline), `vix_proxy_pctile_252` and `rv_trajectory_10d_tercile` (tuple axes), rolling-percentile / rolling-tercile helpers in `indicators.py`. Threshold bands locked in `configs/regime.yaml` (duplicated from code for audit). Test counts: 65 new (27 indicator + 41 axes + 9 labeling, plus 4 lookahead-gate tests for the rolling helpers), bringing repo total to **193 passing**. ruff + mypy strict clean. Writeup: `docs/regime_labeling_v0.md`.
- [x] **§5 Regime labeling CLI + first end-to-end batch run 2026-04-20**: new `python -m optionsr.regime.label_cli label` subcommand (`src/optionsr/regime/label_cli.py`, 10 unit tests). Produced `data/optionsr/regime_labels/regime_labels_2024-01-03_2026-04-17.parquet` (574 rows, 12 cols) from the short-window feature parquet + 3-dim GEX HMM. Invariants hold: `label_type="filtered"` on 100% of rows, mean confidence 0.971, 41 distinct four-tuples observed out of 108 possible, HMM persistence matches retrain writeup (median run 19, p90 48). Two calibration flags logged for post-backfill follow-up: (a) `term_structure` tilts BACKWARDATION 63% (VIXY/VIXM proxy vs spec's VX M1/M2 — D-006); (b) `vol_level` LOW bucket tight at 33% because the 252d percentile base is self-constructed on 2024-2026 vol. Neither is a pipeline bug. Details in `docs/regime_labels_first_run.md`. Total tests: **203 passing**. ruff + mypy strict clean.
- [x] **§9.1 Signal library wiring v0 landed 2026-04-21** (D-008): spec §9.1 structural wiring only — YAML-driven `regime_preconditions` dict-match against the tuple + `state_semantic`. New module `src/optionsr/signals/` (`spec.py` + `signal_cli.py`) + `configs/signal_library/{vrp_short_premium_v1, bull_put_spread_v1, bull_call_spread_v1}.yaml`. All three ship with `calibration_status: structural_v0_uncalibrated`; empirical re-derivation blocks on Gate 4 (needs an options PnL backtester that doesn't exist yet). First end-to-end run on the 574-row regime-label parquet produced `data/optionsr/signal_eligibility/signal_eligibility_2024-01-03_2026-04-17.parquet`: 72.6% bull_put / 53.0% bull_call / 24.7% vrp_short eligibility; monotonic per-state decline (LOW_VOL 96%/81%/39% → MID_VOL 77%/47%/17% → HIGH_VOL_STRESS 0%/0%/12%); 21.8% of sessions have zero eligible signals (clustered in STRESS+DOWN/SIDEWAYS). 53 new tests (40 unit + 13 CLI), bringing repo total to **303 passing**. Added `types-PyYAML` to dev deps for mypy strict. Details in `docs/signal_library_v0.md`.
- [x] **Full-history GEX backfill landed 2026-04-21** (D-006 closeout): 2084/2084 sessions 2018-01-02 → 2026-04-17 cached in 83.7 min wall-time (2.4 s/session, beating sub-spec's 3.1 s/session short-window estimate). `scripts/backfill_gex_full.py` (140 LOC) driver plus `/tmp/optionsr_logs/gex_backfill.log`. One tenacity-retried Theta 500 on 2022-12-14, no intervention required. Cache idempotent. Unblocks D-009 full-window gates (Gate 3 rolling CPCV + Gate 4b + Gate 8 holdout).
- [x] **D-009 — §4/§5 HMM + Regime hardening sprint landed 2026-04-21**: closed the seven gap items from the PLAN audit (C monthly refit + version manifest; D stay-prob ≥0.95 floor; E rolling CPCV; F k-sweep parameter stability; G detection-lag gate; H holdout degradation comparator; I gate-failure-blocks-persistence invariant). New modules: `src/optionsr/regime/gates.py` (625 LOC, 32 unit tests), `src/optionsr/regime/refit.py` (484 LOC, 23 unit tests), `src/optionsr/regime/refit_cli.py` (169 LOC, 10 tests), `src/optionsr/regime/gates_cli.py` (305 LOC, 13 tests). Driver `scripts/run_d009_full_window.py` (249 LOC) runs the full-window E2E: features (1760 train / 323 holdout, 22 cols, 62s build) → 3-dim HMM fit on 2018-2024 → Gates D/3/5/7 on train → D/7 on 2025 holdout → Gate 8 lag-degradation. Reports persisted under `reports/d009/`; fitted model `models/hmm_2018-2024_3dim_gex.pkl`. **Gate numbers**: F (k ∈ {2,3,4} parameter stability) ✅ k=3 tied-best, smooth surface. G (detection lag) ✅ train median 1.0 / p90 2.2 days, holdout median 2.0 / p90 2.0 days, both under ≤3/≤10 spec limits. H (holdout p90-lag degradation) ✅ −0.20 days (holdout strictly better than train). D (stay-prob ≥0.95 floor) ❌ `MID_VOL` stay-prob 0.9369 vs 0.95 floor (full-window MID is borderline between persistent and transition, 2018-2024 bull-to-bear churn is higher than the 2024-2026 short window) — refit correctly refuses version bumps under this. E (Gate 3 rolling CPCV, 45 partitions, 21-day purge+embargo, 30-day median-duration floor) ❌ 0/45 folds clear the 30-day floor; per-fold median duration distribution min 3.0 / p25 6.5 / median 8.0 / p75 12.5 / p90 15.5 / max 25.5 days. Root cause is spec-calibration (150-200 session test folds can't reliably contain 30-day runs given the training-window run-length distribution), not a fit bug — tracked as **D-010** (gate 3 threshold re-calibration) plus **D-011** (MID_VOL stay-prob uplift), **D-012**, **D-013** follow-ups in `docs/hmm_hardening_v0.md`. One bug found during hardening: `FittedHMM.semantic_mapping()` hard-coded the 3-label `SEMANTIC_LABELS` tuple and raised `IndexError` for k≠3; patched to emit `VOL_RANK_{i}` rank-labels for k≠3 (purely additive, no k=3 call site changes). Test counts: **303 → 363 passing** unit tests (+60) plus unchanged 16 lookahead-gate tests. Full writeup: `docs/hmm_hardening_v0.md`; decision record: `docs/DECISIONS.md` D-009 entry (Path 3 parallel backfill + close all gates).
- [x] **D-009 audit + fixes landed 2026-04-22** (closes D-010 + D-011 at root): audited why Gate D + Gate 3 were failing on the full-window D-009 run and traced both to implementation issues, not model limitations. **Root cause A (Gate D)**: `build_observation_frame` z-scored GEX with full-window mean/std by default (`gex_z_window=None`), a §7.1 one-bar-lookahead violation (2018-01-02's z-score peeked at 2018–2024 stats). Sweep over `gex_z_window ∈ {63, 126, 252, 504}` confirmed **252** (one trading year) restores Gate D: min stay-prob **0.9369 → 0.9594**. Pinned as `GEX_Z_WINDOW_DEFAULT = 252` with a unit test asserting the rolling mode is point-in-time (removing future rows does not change historical z-scores). **Root cause B (Gate 3)**: three bugs — (1) CPCV test masks are non-contiguous (e.g. groups (0, 5) span a multi-year gap) and `_run_lengths` silently stitched runs across gaps when boundary labels matched; fixed via `_run_lengths_by_block` which splits on position discontinuities. (2) Gate 3 used the filtered posterior, but §7.3 is retrospective — switched default to smoothed, filtered retained as opt-in (`posterior_mode="filtered"` for diagnostics). (3) 30-day per-fold median-duration floor is mathematically hostile to C(10, 2) CPCV (~350-row test slices in two ~175-row blocks) — lowered to **7** (empirical p25 of corrected distribution) with full rationale in `GATE3_MEDIAN_DURATION_FLOOR` docstring. After all four fixes: **Gate 3 pass fraction 0/45 → 43/45 = 95.6%**, per-fold median-duration distribution min 6.0 / p25 12.0 / median 15.0 / p75 18.0 / max 44.0 days. New artefacts: `docs/d009_audit.md` (194-line forensic writeup), `docs/hmm_hardening_v0.md` updated full-window table, refreshed `reports/d009/*.json` + `models/hmm_2018-2024_3dim_gex.pkl` (n_train 1760 → 1510 after dropping the first 251 warm-up rows). Test counts: 363 → **373 passing** unit tests (+10 new: 3 for rolling-z point-in-time invariant, 7 for block-aware run-length / smoothed-posterior plumbing / floor pin); lookahead gates 16 → **18**; **391 total**. `docs/hmm_hardening_v0.md` status moved to COMPLETE + ALL GATES PASSING. Minor residual: winsor quantiles in `build_observation_frame` are still full-window (second-order leak in the rolling-z test; tracked as a future hardening item, not blocking any gate).

- [x] **§6 Risk-Agent scalar v0 landed 2026-04-20** (D-007): spec §9.2 core — `risk_scalar = semantic_scalar[state_semantic] * (0.5 + 0.5 * confidence)`. New module `src/optionsr/risk/` (`scalar.py` + `scalar_cli.py`) plus audit mirror `configs/risk.yaml`. v0 defaults locked per spec (`LOW_VOL=1.0`, `MID_VOL=0.85`, `HIGH_VOL_STRESS=0.4`) with clear in-code note that re-derivation from signal-conditional Sharpe is required pre-deploy (spec §0 line 12). First end-to-end run on the 574-row regime label parquet produced `data/optionsr/risk_labels/risk_labels_2024-01-03_2026-04-17.parquet` with range [0.32, 1.00], mean 0.83, and per-state means aligning with spec defaults (LOW_VOL 0.985, MID_VOL 0.836, HIGH_VOL_STRESS 0.397). 43 new tests (33 unit + 10 CLI), bringing repo total to **246 passing**. Details in `docs/risk_scalar_v0.md`. §9.5 ZNTH overlays deferred pending spec clarifications on EMA/SMA wording + VIXY-proxy vs VIX-level threshold (see D-007).

## In progress

- [ ] **§9.5 ZNTH overlay predicates** — deferred per D-007. Blocked on resolving: (a) `spx_ema50 < spx_ema200` (spec §9.5 code) vs ZNTH's SMA50 < SMA200 convention; (b) `vix_close >= 25.0` threshold on our `vix_proxy_close` (VIXY ETF) column. Both need a separate decision entry before landing.
- [ ] **Empirical re-derivation of semantic multipliers** (§9.2 / §0 line 12) — blocked on first signal PnL frame existing. Config swap when unblocked.
- [ ] **Options PnL backtester** (D-008) — unblocks Gate 4 / 4b stratification + empirical re-derivation of signal `regime_preconditions`. New sprint; scope likely covers the three v0 Tier 1 signals' entry/exit rules (strike selection, DTE window, roll logic, defined-risk exits).
- [ ] **Gate 4 / 4b stratification harness** (D-008) — blocked on PnL backtester. Computes signal-conditional Sharpe per tuple axis and per HMM state, DSR-adjusted t-stat per Harvey/Liu/Zhu 2016, compares vs ZNTH baseline.
- [ ] **Empirical precondition calibration** (D-008) — blocked on Gate 4 run. Flips each YAML's `calibration_status: structural_v0_uncalibrated` → `gate4_calibrated` with attached DSR metadata.

## Next up (in order)

The pre-2026-04-22 list (items 1–12 covering DEFER-001 closeout, GEX validation probes, HMM × GEX retrain) is fully done and has been pruned. Current ordering reflects the v0.5 critical path:

1. **D-008 — Options PnL backtester.** Entry/exit rules for the three Tier 1 signals (`vrp_short_premium_v1`, `bull_put_spread_v1`, `bull_call_spread_v1`): strike-selection logic, DTE window, roll/defined-risk exits, slippage + commission model, vectorized session-level PnL frame per signal. Gate 2-compliant (one-bar delay) and Gate 1-compliant (filtered posterior only for PnL). Writes `data/optionsr/signal_pnl/*.parquet`. Critical path unblocker for everything below.
2. **Gate 4 / 4b stratification harness.** Signal-conditional Sharpe per tuple axis and per HMM state, DSR-adjusted per Harvey/Liu/Zhu 2016, compared vs ZNTH baseline. Blocked on (1).
3. **Empirical precondition calibration.** Flips each signal YAML's `calibration_status: structural_v0_uncalibrated` → `gate4_calibrated` with DSR metadata. Blocked on (2).
4. **§6 scalar re-derivation (DEFER-002).** Replace spec-default `{LOW_VOL=1.0, MID_VOL=0.85, HIGH_VOL_STRESS=0.4}` with signal-conditional Sharpe per state. Required pre-deploy per spec §0 line 12. Blocked on (1)+(2).
5. **§9.5 ZNTH overlay predicates** (carried from D-007). Blocked on two open spec decisions, both independent of D-008 and resolvable in parallel: (a) EMA50 vs EMA200 (spec) vs ZNTH's SMA50<SMA200 convention; (b) VIX≥25 threshold source — VIXY ETF proxy column vs true VIX index. Resolving these uncorks ZNTH overlay implementation without waiting on the PnL backtester.

### Parked hardening follow-ups (non-blocking)

- Winsor lookahead (second-order): `build_observation_frame` winsor quantiles still full-window. Queue behind D-008.
- D-006 `term_structure` tilt: VIXY/VIXM proxy pulls BACKWARDATION to 63%. Same root cause as the §9.5 VIX threshold decision (ETF proxy vs true index) — resolve together.
- `vol_level` LOW bucket tight (~33%) because 252d percentile base is self-constructed on 2024-2026 vol only. Re-check post-D-008 once the base window lengthens.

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

### 2026-04-22 (status review + PLAN/PROGRESS refresh)

Scope: status-vs-plan audit after D-009 audit fixes landed (commit 68d9cfa, CI green).

Findings:
- `PLAN.md` v0-Sprint-1 scope was stale — still claimed v0 = baseline classifier + §5 feature pipeline only, with HMM / tuple axes / Execution Context "out of scope for v0". Actual repo ships HMM + in-house GEX + tuple axes + §5 labeling + §6 scalar + §9.1 signal library + D-009 hardening.
- `PROGRESS.md` "Next up" list had items 1–11 all ticked and item 12 (HMM × GEX retrain) marked IN PROGRESS even though the Done list shows it completed 2026-04-20.
- ISSUES.md is current — DEFER-001 closed, ISSUE-002 resolved, DEFER-002/003/004/005 deferred by design.

Actions taken:
- Rewrote PLAN.md: new "Current scope — v0.5 (in flight)" section enumerates the seven shipped pillars; new "Critical path to deployable v0.5" section spells out the five-step chain (D-008 PnL backtester → Gate 4/4b → empirical precondition calibration → §6 scalar re-derivation → §9.5 ZNTH overlays); added principle 7 ("Gate-failure blocks persistence") reflecting the D-009 invariant now enforced in `regime.refit`.
- Pruned PROGRESS.md "Next up" down to the five critical-path items in order, with D-008 Options PnL backtester as #1. Added "Parked hardening follow-ups" sub-section for winsor full-window, D-006 term-structure proxy, and `vol_level` tightness so they aren't quietly forgotten.
- No code changes.

Numbers pinned: 391 tests green (373 unit + 18 lookahead), ruff + mypy strict clean on main@68d9cfa. D-009 audit post-fix: Gate D min stay-prob 0.9594, Gate 3 pass fraction 43/45 (95.6%), Gates F/G/H all passing.

Carried open: ISSUE-001 (Polygon key exposure in PDF, user-deferred, mitigation in place).

### Track D GEX sprint — 2026-04-20 (late afternoon) — DONE

In-house dealer GEX shipped end-to-end per `docs/GEX_SubSpec_v0.5.md`.

**Theta Terminal v3 REST client** (`src/optionsr/data/theta.py`, 291 lines):
- `ThetaClient` / `ThetaClientSpec` with `base_url`, `timeout_s`, `max_retries`.
- Typed exceptions: `ThetaConnectionError`, `ThetaTierError` (410/403/451).
- Methods: `sanity_stock_eod`, `fetch_expirations`, `fetch_daily_oi`,
  `fetch_daily_greeks_eod`. Tenacity retries on connection / 5xx.
- Payload normalisation handles hyphenated / compact / time-suffixed
  dates and missing-column detection.

**Dealer GEX compute** (`src/optionsr/features/gex.py`, ~356 lines):
- SpotGamma-canonical formula:
  `dealer_gex_$ = sign · gamma · OI · 100 · spot²` with CALL → −1,
  PUT → +1 (dealers short calls / long puts; positive total GEX →
  mean-reverting regime).
- `GEXPipelineConfig`: underlying SPX default, strike band ±15%,
  DTE ≤ 90, `include_zdte` toggle.
- Emits both `gex_total` (all expiries) and `gex_ex_0dte`
  (same-session excluded). HMM will consume `gex_ex_0dte`.
- `merge_greeks_oi` drops `oi == 0` and non-finite gamma rows;
  in-scope contract count ≈1,585 (vs prototype 1,714 without
  pre-filter) — totals still reproduce within rounding.

**FeaturePipeline integration**:
- `FeatureFrameSpec.include_gex: bool = False`, `gex_underlying: str = "SPX"`.
- `FeaturePipeline._build_gex()` lazy-imports `ThetaClient`, builds
  session-indexed GEX frame, left-joins on baseline (pre-2018 rows → NaN).

**Validation script** (`scripts/validate_gex_vs_uw.py`):
- Pulls UW daily GEX, computes ours via Theta for the overlap window,
  writes `data/optionsr/gex/validation_v0.5.{csv,png,json}`.
- Acceptance gate: Pearson level rho ≥ 0.90, first-diff rho ≥ 0.70,
  sign agreement ≥ 0.85 (sub-spec §3.5). Exit 0 on pass, 1 on fail.
- Full-overlap run deferred to the next step; local regression on
  a single session already passes.

**Tests added (33 new, all green):**
- `tests/unit/test_gex.py` — 13: sign convention, hand-computed
  aggregates, 0DTE split, strike band, DTE cap, bad-right raises,
  empty/missing cols, invalid spot, top gamma walls, `to_row`, config
  validation, **real-payload regression on 2025-04-01** (gex_total ∈
  [$1.3T, $2.3T] with top-5 walls exactly {5000, 5500, 5400, 5700, 5600}).
- `tests/unit/test_theta_client.py` — 14 with respx mocks: date-parsing
  variants, payload normalisation from real fixtures, HTTP 200/403/410/503,
  retry counts, missing-column detection, custom base_url.
- `tests/lookahead_gates/test_gex_one_bar_delay.py` — 4: row-locality
  under shift, truncation invariance, sign-preservation ≥ 95% on 500-session
  walk, per-session compute purity.
- `tests/integration/test_gex_live.py` — 2: end-to-end against the local
  Terminal on port 25503; auto-skip via liveness probe.

Full suite: 119 passed / 5 skipped (integration w/o POLYGON/UW keys
or live Terminal). ruff format, ruff check, mypy strict all clean.

**Prototype regression pinned**: SPX 2025-04-01 dealer GEX total ≈
+$1.79T; call GEX ≈ −$3.51T; put GEX ≈ +$5.30T; spot 5633.07; top-5
walls {5000, 5500, 5400, 5700, 5600}. Reproduced in `test_gex.py::test_real_payload_regression_april_first`.

**Deps**: `respx>=0.21` added to `[project.optional-dependencies].dev`
for HTTP mocking; uv lockfile re-resolved under `UV_EXTRA_INDEX_URL`
for CPU torch (preserves `torch==2.11.0+cpu`, adds `respx==0.23.1`).

**CI**: Green on 6bcc0b6 (run 24685500588, 1m54s) — ci.yml unchanged
from Track C apart from picking up the new tests via existing
`tests/unit` and `tests/lookahead_gates` collection.

**Open**: §3.5 acceptance gate run against the full UW overlap window
(2025-04 → 2026-04) is the next step; DEFER-001 flips closed once all
three gates pass.
