# DECISIONS — OptionsR

Architecture-level decision records. Newest at top. Each entry is self-contained: context, decision, alternatives considered, and expected consequences. Link to the commit / PR / doc that lands the work.

Decision records here are the ones worth preserving across sessions. Session-level progress notes belong in `PROGRESS.md`; open bugs/blockers in `ISSUES.md`; spec-level contracts in `docs/RegimeAgent_Spec_v1.1.md`.

---

## D-009 — §4/§5 HMM + regime hardening: close all missing gates in one sprint; backfill runs in parallel

**Date:** 2026-04-21
**Status:** Accepted
**Owner:** user decision, agent execution

**Context.** §9.1 Signal library wiring v0 shipped and green (commit `ded1694`). Before building the Options PnL backtester (D-008) on top of regime labels, user asked to make sure §4 HMM and §5 Regime are as solid as the spec requires. Spec-vs-implementation audit surfaced these gaps:

| Gap | Spec | Status | Blocked by |
|---|---|---|---|
| A — Feature proxies (VIXY/VIXM) vs canonical (`vix_close`, `vix_m1m2_ratio`, `vix9d_over_vix`, `vvix_over_vix`) | §5.1 | Known (D-006) | Polygon Indices tier / alt vendor |
| B — Training window 574 days vs spec's rolling 5-year (~1260) | §4.2 | Known (D-006) | Full 2018+ GEX backfill (Theta down) |
| **C — Monthly refit cadence + persistence + version bump** | §4.2, §10 | **Missing** | None |
| **D — Stay-prob ≥ 0.95 floor as CI assertion** | §4.2 | **Not enforced** | None |
| E — Gate 3 Rolling CPCV | §7.3 | Missing | Full backfill (need 10 × 252-day groups) |
| **F — Gate 5 parameter stability (k + threshold sensitivity)** | §7.5 | **Missing** | None |
| **G — Gate 7 detection lag (filtered vs smoothed ground truth)** | §7.7 | **Missing** | None |
| H — Gate 8 holdout (2025 full year, touched once ever) | §7.8 | Missing | Full backfill (2025 is in short-window training set) |
| I — Version-bump-on-refit + PAGER on gate fail | §7.9, §10 | Missing | (C) refit loop |

**Theta Terminal is actually reachable (prior session summary claim that it was DOWN was wrong — probed 2026-04-21 18:31 ET; HTTP 200 on /v3/option/history/greeks/eod for both recent and 2018-01-02 sessions).** That removes the only external blocker on the full backfill.

Three paths:
1. Close C/D/F/G only; defer E/H to a later sprint.
2. Wait for the full backfill to finish, then close everything.
3. Kick off the backfill in parallel; build C/D/F/G code against short-window now; run full-window validation + land E/H when backfill completes.

**Decision.** Path 3. The backfill is launched in the background (target: ~2084 sessions 2018-01-02 → 2026-04-17; observed ~1.3 s/session; ETA ≈ 40–60 min). Code for C, D, F, G is identical whether inputs are 574 or 2084 rows, so we build and unit-test against short-window data while the backfill runs. When the backfill completes we (a) rerun HMM fit on the full window, (b) re-run all gates on full data, (c) land E (Gate 3 CPCV) and H (Gate 8 Holdout) which only become meaningful with ≈5 years + an untouched 2025 holdout. (I) rides along with (C).

**Rationale.**
- Code and data work are independent — no reason to serialize them. While Theta streams 1500 uncached sessions into parquet cache, we can land the harness code and unit-test it against the 574-row set.
- E/H were previously blocked not by technical complexity but by the absence of long-window data. That unblocks the moment the backfill finishes.
- (C) unblocks ops realism — the spec's model-version + Hungarian-alignment story isn't testable without a refit loop. The monthly-anchored schedule generator is pure-code against any dataset.
- (D) closes a silent-failure footgun: current stay probs 0.964 / 0.955 / 0.964 pass, but a future refit dropping below 0.95 would ship unless CI asserts.
- (F) is the spec's explicit overfitting check — k ∈ {2,3,4} + vol_level threshold ±5pp + trajectory tercile boundary sensitivity. Cheap to run on either window.
- (G) detection-lag can be computed on filtered + smoothed posteriors; short-window power is limited but test plumbing must exist either way, and full window gives real numbers.
- (E) Gate 3 CPCV needs 10 × ~252-day groups — only sensible on full window.
- (H) Gate 8 Holdout reserves 2025 full year untouched; only meaningful once 2018–2024 provides enough training data that we don't need to train on 2025.
- Gate 4/4b stratification is D-008, waiting on the PnL backtester. Not in this sprint.

**Alternatives rejected.**
- Path 1 (C/D/F/G only, skip E/H): rejected once Theta was confirmed up — same amount of code work for a materially weaker v0.
- Path 2 (wait sequential): rejected — wastes ~1 h of parallel compute and blocks code progress.

**Consequences.**
- New module `src/optionsr/regime/refit.py`: `refit_schedule` (month-anchored date generator), `refit_and_persist` (fit → align_to_prior → pickle → manifest update), `load_manifest`.
- New module `src/optionsr/regime/gates.py`: `assert_stay_prob_floor`, `gate5_parameter_stability`, `gate7_detection_lag`, `gate3_rolling_cpcv`, `gate8_holdout_report`. Each emits a structured report dict + raises on failure.
- New CLI entry points `python -m optionsr.regime.refit_cli` and `python -m optionsr.regime.gates_cli`.
- New on-disk layout: `data/optionsr/models/hmm/{version}/fitted.pkl` + `data/optionsr/models/hmm/manifest.json`.
- New backfill script: `scripts/backfill_gex_full.py` (shipped, idempotent per-session cache).
- CI adds: stay-prob gate assertion against the short-window fit, Gate 5 smoke, Gate 7 smoke. Gate 3 CPCV is a longer-running harness — CI smoke against a small synthetic fixture, full-window run is offline.
- No change to the §4/§5 feature pipeline, axes derivation, or labeling contract. All existing 303 tests continue to pass.

**Scope check.**
- What this ships: full 2018–2026 GEX parquet cache (backfill script + runtime run), monthly refit loop with persistence + version bumps, stay-prob CI gate, Gate 5 parameter stability harness, Gate 7 detection-lag test, Gate 3 rolling CPCV, Gate 8 holdout report (2025 untouched), CLIs, tests, docs, manifest on disk.
- What this defers: feature-proxy remediation (D-006 — canonical VIX/VX/VIX9D/VVIX access), Gate 4/4b signal stratification (D-008 PnL backtester).

**References.**
- Spec §4.2 (training protocol), §7.1–§7.9 (gates), §10 (versioning).
- Prior: D-006 (short-window HMM, full backfill deferred), D-008 (signal library v0, scope-pattern).

---

## D-008 — §9.1 Signal library wiring v0: structural predicates only; defer PnL, Gate 4 harness, empirical calibration

**Date:** 2026-04-21
**Status:** Accepted
**Owner:** user decision, agent execution

**Context.** §6 Risk-Agent scalar v0 shipped and green (commit `0f061f0`). First `risk_labels` parquet produced (574 rows, mean 0.828). Spec §9.1 specifies the Signal Research Agent consumption contract as a pure dict-match:

```python
regime = redis.get("regime:current")
if regime["tuple"]["vol_level"] == "STRESS":
    return []
candidates = signal_library.evaluate(regime=regime, data=bar_data)
```

with signal library entries declared as YAML files carrying `regime_preconditions` as lists of acceptable enum values per axis (spec lines 427-433). Spec §7.4 names three Tier 1 v0 signals for stratification testing: VRP short premium, bull put spread, bull call spread.

Three options:
1. Ship §9.1 structural wiring only — `SignalSpec` + dict-match evaluator + 3 v0 YAMLs + CLI + tests + E2E run. No PnL. Preconditions are **structural defaults**, not calibrated.
2. Include a stub PnL interface (typed boundary, no options sim yet) so the §7.4 Gate 4 harness can wire against it later.
3. Ship §9.1 + the Gate 4 stratification harness (§7.4) against real PnL. Requires option-chain entry/exit simulator — a large sprint of its own.

**Decision.** Option 1 — structural wiring only. Smallest correct surface; produces an augmented label parquet with per-signal eligibility booleans; unblocks nothing from Gate 4 (that still needs PnL) but does make the consumer surface concrete so the PnL sprint knows what shape it's plumbing into.

**Rationale.**
- Spec §9.1 is a pure dict-match against the tuple. Zero math; zero calibration; zero external dependency. Testable end-to-end today against the existing 574-row label parquet.
- A PnL stub (Option 2) would define a typed boundary before we know what a signal's entry/exit schema actually needs (DTE? strike selection rule? multi-leg structure?). Designing the interface without concrete consumers is exactly the pattern D-007 rejected for the §9.2 calibration stub.
- Gate 4 (§7.4) and 4b (§7.4b) both need real signal-conditional Sharpe, which requires an options backtester. That's its own sprint; bundling it here would balloon scope and force premature API commitments.
- Structural preconditions derived from spec intent are explicitly v0 defaults with a "not calibrated" note — same pattern §6 used for the §9.2 multipliers. Re-derivation is a Gate 4 deliverable.

**Alternatives rejected.**
- PnL stub interface: rejected because we'd commit to a typed boundary with zero downstream consumers. Better to design when the first backtest lands.
- Full Gate 4 harness: rejected because it requires an options backtester that doesn't exist; one sprint-worth of scope not two.

**Consequences.**
- `src/optionsr/signals/` ships with `spec.py` (`SignalSpec` dataclass, `load_signal_library`, `evaluate_signal`, `apply_signals`) and `signal_cli.py` (mirrors `scalar_cli.py`).
- `configs/signal_library/{vrp_short_premium_v1, bull_put_spread_v1, bull_call_spread_v1}.yaml` carry v0 structural preconditions. Each includes a `calibration_status: "structural_v0_uncalibrated"` field.
- CLI writes `{out}/signal_eligibility_{start}_{end}.parquet` with one boolean column per signal plus a `regime_eligible_signals` list column.
- Schema drift fails loudly: unknown axis keys, unknown enum values, or `label_type != "filtered"` all raise (mirrors §6 discipline).
- `PROGRESS.md` gets three follow-up items: (a) options PnL backtester (enables Gate 4), (b) Gate 4 + 4b stratification harness, (c) empirical re-derivation of `regime_preconditions` from signal-conditional Sharpe.
- No change to `optionsr.regime` or `optionsr.risk`.

**Scope check.**
- What this ships: the consumer-facing signal API surface that §9.1 specifies verbatim. Every v0 Tier 1 signal becomes a one-line `pd.Series` against the label parquet.
- What this defers: options PnL backtester, Gate 4 / 4b stratification harness, empirical precondition calibration, signal-PnL-conditional re-derivation of the §9.2 Risk scalar multipliers.

**References.**
- Spec §9.1, §7.4, §7.4b — `docs/RegimeAgent_Spec_v1.1.md`.
- Prior: D-007 (§6 Risk-Agent scalar, same scoping pattern).

---

## D-007 — §6 Risk-Agent scalar v0: ship spec §9.2 core only; defer overlays + empirical calibration

**Date:** 2026-04-20
**Status:** Accepted
**Owner:** user decision, agent execution

**Context.** §5 regime labeling pipeline shipped and green (commits `69308bc`, `fe8580d`). First real label parquet produced (574 rows, mean confidence 0.971). §9.2 of the spec specifies the Risk Agent consumption contract:

```python
scalar = semantic_scalar[state_semantic] * confidence_scalar
confidence_scalar = 0.5 + 0.5 * confidence   # 0.5..1.0
```

with v0 defaults `{LOW_VOL: 1.0, MID_VOL: 0.85, HIGH_VOL_STRESS: 0.4}`. §0 line 12 explicitly reclassifies those multipliers as a "v0 calibration deliverable, not a hardcoded default" — values to be re-derived empirically from training-window signal Sharpe per HMM state *before first deploy*. §9.5 adds two ZNTH overlay predicates (`death_cross`, `vix_elevated`) as further multipliers (0.25× / 1.50×).

Three options:
1. Ship §9.2 core only — pure function + CLI against the existing label parquet. Semantic multipliers locked to spec defaults with a clear note that re-derivation is required pre-deploy.
2. Add §9.5 ZNTH overlays too. Requires new `spy_sma_50` baseline column, plus resolving a spec-internal mismatch: §9.5 code snippet says `f["spx_ema50"] < f["spx_ema200"]` but the ZNTH Death Cross convention is SMA50 < SMA200. Also the `vix_close >= 25.0` threshold is a VIX-level number; our feature is `vix_proxy_close` (VIXY ETF price) which doesn't carry the same units.
3. Add an empirical-calibration stub + config YAML so multipliers can be swapped once signals exist. Pre-builds infra for the eventual re-derivation.

**Decision.** Option 1 — §9.2 core only. Smallest correct surface; unblocks downstream consumers (the label parquet gets an augmented `risk_scalar` column); keeps the ZNTH and calibration concerns cleanly scoped for follow-up sprints when their prerequisites are in place.

**Rationale.**
- The ZNTH predicates have real spec ambiguities worth resolving on their own (`ema` vs `sma` wording; VIX-level threshold on a VIXY proxy). Punting them means we don't bake a bad interpretation into production code on day one.
- Empirical calibration requires signal-level PnL per session, which doesn't exist yet (no signals are implemented). A stub would be premature — it'd lock in an interface before we know what the calibration inputs look like.
- Spec §9.2 is the only piece that's fully specified, testable, and consumed by a real artifact (the label parquet) today. Ship what's specified; defer what isn't.

**Alternatives rejected.**
- ZNTH overlays bundled in: rejected because the spec mismatches are non-trivial (EMA/SMA wording discrepancy, proxy-vs-level mismatch on VIX) and resolving them belongs in a standalone decision, not a coding sprint.
- Empirical calibration stub: rejected because we'd be designing the calibration interface with zero concrete inputs. Better to design it when we have the first PnL frame in hand.

**Consequences.**
- `src/optionsr/risk/scalar.py` ships as a pure `compute_scalar(state_semantic, confidence)` function + a frame-level `apply_scalar(labels_frame)` that appends `semantic_scalar`, `confidence_scalar`, `risk_scalar` columns.
- `configs/risk.yaml` mirrors the semantic-multiplier dict for audit only, following the §5 `configs/regime.yaml` pattern (code is source of truth; YAML is documentation referenced by ops/compliance). When re-derivation lands, either the constants are updated in-place or a YAML loader is introduced at that time — not before, to keep v0 diff minimal.
- CLI at `python -m optionsr.risk.scalar_cli apply` takes a label parquet and writes `{out}/risk_labels_{start}_{end}.parquet` with the scalar columns appended.
- `PROGRESS.md` adds two follow-up items: (a) ZNTH overlay decision + landing, (b) empirical calibration of semantic multipliers once first signal PnL exists.
- No change to the labeling pipeline or HMM; §6 is strictly downstream of §5.

**Scope check.**
- What this ships: the deterministic part of the sizing primitive that is 100% inferrable from the existing label frame. Testable end-to-end today.
- What this defers: §9.5 predicates, engine-family gating on death_cross/vix_elevated, and re-derived semantic multipliers from signal-conditional Sharpe.

**References.**
- Spec §9.2, §9.5, and §0 line 12 — `docs/RegimeAgent_Spec_v1.1.md`.

---

## D-006 — Start regime labeling (§5) on short-window HMM, defer full 2018+ backfill

**Date:** 2026-04-20
**Status:** Accepted
**Owner:** user decision, agent execution

**Context.** Short-window HMM × GEX retrain (2024-01 → 2026-04, 574 sessions) landed green in commits `e428c54` + `bfdcd02`. Both 2-dim baseline and 3-dim GEX-augmented fits pass §7.6 persistence (median 19 / p90 48) and §7.2 one-bar lookahead (1.0 agreement), with GEX channel showing monotonic regime separation (μ = −0.57 / +0.21 / +0.93). See `docs/hmm_gex_retrain_v0.5.md`. The backfill cache is idempotent and extending to full 2018 → present is ~1.8 h of Theta time at measured 3.1 s/session.

Two options for next work:
1. Extend backfill to full 2018+ for spec-canonical training window.
2. Move to §5 (deterministic tuple axes + regime labeling pipeline) on the short-window HMM.

**Decision.** Move to §5 **now**. The short-window HMM is a good enough stand-in for the regime-labeling pipeline bring-up. Full-history retrain is a re-run, not a redesign — can land any time once §5 is scaffolded.

**Rationale.**
- §5 work is mostly deterministic feature derivation and enum mapping — it doesn't depend on HMM fit quality.
- The persistence + lookahead gates already passed on the short window, so there's no structural risk in wiring the pipeline end-to-end against the current fits.
- Extending the backfill later is a one-liner (`/tmp/backfill_gex.py` with an earlier start date); cache hits guarantee re-running the retrain is cheap.
- Gate 4b (§7.4b) requires the HMM tuple to beat ZNTH baseline on signal stratification — the earlier §5 is wired the sooner we can run that comparison.

**Alternatives rejected.**
- Full-history retrain first. Rejected because it's a passive wait (~1.8 h Theta time), blocks forward progress on §5, and the short-window numbers are already strong enough to unblock the labeling pipeline.

**Consequences.**
- `ISSUES.md` carries a tracking entry for "Full 2018+ GEX backfill pending"; it's expected to run in a single session once §5 is wired.
- Any §7.3 rolling-CPCV or §7.4b gate work that depends on ≥5 years of labeled history will block on the full backfill landing. Short-window Gate 4b is a pre-check, not a pass.
- Regime labeling pipeline ships on the short-window fit. Consumers (Risk Agent scalar, signal gating) read `label_type: "filtered"` regardless of training window size.

**Scope check for §5 work (next sprint).** Per spec §5.1–5.2, four axes:
| Axis | Source features |
|---|---|
| `vol_level` | VIX 252-day percentile |
| `term_structure` | VIX M1/M2 futures ratio |
| `trajectory` | Δ(SPX 20d RV) over 10d, tercile of 252d |
| `trend` | SPY EMA(20) vs EMA(50), slope of EMA(20) |

Current feature inventory (via `FeaturePipeline(include_tuple_axes=True)`):
- ✅ `spy_rv_9d`, `spy_rv_20d` — covers trajectory
- ✅ `vix_proxy_close` (VIXY, unadjusted) — proxy for VIX level
- ✅ `vix_term_ratio` (VIXY / VIXM) — proxy for VIX M1/M2
- ❌ Raw VIX/VX1/VX2 indices — blocked by Polygon Stocks tier (I:VIX 403); proxies are the v0 stand-in
- ✅ `spx_ema20`, `spx_ema50`, `spx_ema20_slope` — need to add (currently only `spy_sma_200` for ZNTH baseline)

§5 work plan (separate sub-decisions to follow as code lands):
1. Add `spy_ema20`, `spy_ema50`, `spy_ema20_slope` to baseline features.
2. Add percentile + tercile helpers (252-day rolling rank, tercile bucket) with point-in-time semantics.
3. Implement `derive_tuple(row)` in `optionsr/regime/axes.py` producing (`vol_level`, `term_structure`, `trajectory`, `trend`).
4. Wire into a `RegimeLabelingPipeline` that joins HMM filtered posterior with the tuple axes, stamps `label_type: "filtered"`, writes daily parquet.
5. Unit tests on each axis; lookahead-gate tests on percentile/tercile helpers.
6. Config for thresholds in `configs/regime.yaml`, defaults locked to spec §5.2 values.

Proxy caveat to document when wiring: VIXY/VIXM replaces VIX/VIX3M and the term ratio threshold bands (0.97, 1.00 in spec §5.2) may need re-calibration. For v0, keep spec defaults and track axis-to-spec-intent agreement separately; any threshold change needs its own DECISION entry.

**Links.**
- `docs/hmm_gex_retrain_v0.5.md` — short-window retrain results.
- `docs/RegimeAgent_Spec_v1.1.md` §5 — deterministic axes feature definitions.
- `PROGRESS.md` — ongoing work log.

---

## D-005 — Default GEX winsorization in `build_observation_frame`

**Date:** 2026-04-20
**Status:** Accepted
**Commit:** `e428c54`

**Context.** Theta returned a corrupted gamma value (γ=6.5 on SPX 5550 CALL expiring 2024-07-19, OI=37,205) on **2024-07-03** (half-day session before July 4). Normal gamma for that ATM option at 16 DTE is ~0.005. The glitch produced `dealer_gex = −7.4e14` vs typical magnitude ~1e12. When z-scored across the 574-session window, this single row exceeded |z| > 23 and crushed the rest of the distribution near zero, which broke pomegranate's `first-k` initialization of the 3-dim Normal emission (`AttributeError: '_log_sigma_sqrt_2pi'`).

**Decision.** Default `gex_winsor_q = 0.005` in `build_observation_frame(include_gex=True)`. Winsorization is applied to the raw GEX series **before** computing mean/std, so a single glitch cannot contaminate the standardized channel. Set to `None` to disable.

**Rationale.**
- Single-contract Theta glitches are rare but not one-off; any future session could hit a similar error on an illiquid strike.
- 0.5% / 99.5% clipping is well below the natural regime-informative tails and removes 1-3 extreme rows on a year of data.
- Winsor-before-z-score is more defensive than winsor-after: it prevents the glitch from distorting the mean used for the whole window's standardization.

**Alternatives rejected.**
- Drop 2024-07-03 manually. Rejected: non-idempotent, hides a real issue (Theta returning garbage) that deserves a data-level guard.
- Log-sign transform on GEX (`sign(x) * log(1+|x|)`). Rejected: changes distributional assumptions for the Gaussian emission and deserves its own experiment; winsorization is the minimum diff.
- Robust z-score via median/MAD. Rejected for v0: larger change with no evidence it helps regime separation beyond what winsor + mean/std achieves.

**Consequences.**
- Default path is now safer; existing 2-dim default path is unchanged.
- Two new unit tests (`test_build_observation_frame_gex_winsor_tames_extreme_outlier`, `test_build_observation_frame_gex_winsor_rejects_bad_q`) pin the behavior.
- Documented visibly in `docs/hmm_gex_retrain_v0.5.md` §2 "Data preparation".

---

## D-004 — Start HMM × GEX retrain on short window (2024-01 → 2026-04)

**Date:** 2026-04-20
**Status:** Accepted (completed, commits `e428c54` + `bfdcd02`)

**Context.** DEFER-001 closed on rescoped criterion. HMM × GEX retrain unblocked. Theta timing probe revealed 3.1 s/session measured vs 30 s/session sub-spec estimate (~10x faster), making even the full 2018+ window feasible in a single session. User preference weighed against spending Theta time on a windows-test before validating the pipeline.

**Decision.** Run short-window retrain first (~580 sessions, ~30 min), then decide whether to extend to full history based on results.

**Consequences.** Enabled rapid iteration on the 3-dim HMM architecture and caught the pomegranate init bug (D-005) without burning 1.8 h of Theta time. The ~30-minute backfill + retrain loop was the right unit of work.

---

## D-003 — Per-session parquet cache in `build_gex_series`

**Date:** 2026-04-20
**Status:** Accepted
**Commit:** `51ff33a`

**Context.** The GEX sub-spec claimed `build_gex_series` would have a disk cache, but the shipped implementation fetched Theta on every call. Short-window backfills (~580 sessions × ~3 s) already took 30 min; re-running any experiment would re-spend that budget.

**Decision.** Add a read-through / write-through per-session parquet cache keyed by (underlying, strike_band_pct, max_dte_days, session_date). `FeatureFrameSpec.gex_cache_dir` defaults to `data/optionsr/gex/daily`; pass `None` to disable. Configuration is part of the cache key, so different configs don't collide.

**Rationale.** Backfills must be idempotent for iteration to be cheap. Parquet is the minimum-overhead format that round-trips cleanly with pandas.

---

## D-002 — DEFER-001 closeout on rescoped criterion (leg-level agreement ≥ 0.60)

**Date:** 2026-04-20
**Status:** Accepted (user-approved)
**Commit:** `5ca6062`

**Context.** GEX validation vs Unusual Whales fell short on two of three original gates (level ρ ≥ 0.90, diff ρ ≥ 0.70) but passed sign agreement (0.908). Probe #2 decomposed the combined GEX into call and put legs and found each leg's diff ρ is ~0.68–0.70 individually; the combined total's diff ρ of 0.235 is a cancellation artifact, not a compute bug. Within-vendor call/put anti-correlation (ours −0.858, UW −0.901) means the sym component (which vendors disagree on) dominates the combined signal while the anti component (which vendors agree on) gets masked.

**Decision.** Rescope the closeout criterion to:
- sign agreement ≥ 0.85 on combined total **AND**
- each leg's diff ρ ≥ 0.60 on ≥1 year of overlap.

Current numbers (0.908 / +0.677 / +0.699) pass all three. Mark DEFER-001 CLOSED. Unblock HMM × GEX retrain.

**Rationale.** Downstream consumption of GEX is for regime **sign** in the HMM observation channel, not magnitude. Sign gate passing + per-leg rank-order agreement is sufficient for that use. Combined magnitude matching is a harder problem (requires matching SpotGamma's exact Greeks/OI recipe) and doesn't change what the HMM sees.

**Consequences.** Gate 4b will re-test this end-to-end. Adding SpotGamma as a third-vendor probe remains open (no public feed), deferred to post-v0.

---

## D-001 — Fund Theta Data Standard; build in-house dealer GEX

**Date:** 2026-04-20
**Status:** Accepted
**Commit:** `6bcc0b6` (landing)

**Context.** Spec §5.3 required dealer GEX history for 2014+ to feed the HMM. UW Advanced + UW data shop both cap at ~1 year, insufficient for the training window. Polygon flat-files smoke test confirmed no historical OI/Greeks/IV available on any tier.

**Decision.** Fund Theta Data Standard ($80/mo) for OI + Greeks + IV. Shorten HMM training window to 2018-01-02 → present (Theta Standard's SPX history start). Build dealer GEX in-house via SpotGamma canonical convention (calls −1, puts +1), ±15% strike band, DTE ≤ 90, emit both `gex_total` and `gex_ex_0dte`.

**Alternatives rejected.**
- UW data shop (1-year only, same as free API).
- Theta Data pre-computed GEX (doesn't exist).
- FlashAlpha (history depth undisclosed).
- SpotGamma research subscription (not bulk feed, no API).

**Consequences.** Spec's 10+ year training window reduces to 8 years (2018–2026). Gates 3 (rolling CPCV) and 7 (detection lag) calibrate on the reduced window. GEX is the only feature with this constraint — tuple-axis history is unaffected.
