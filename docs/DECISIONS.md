# DECISIONS — OptionsR

Architecture-level decision records. Newest at top. Each entry is self-contained: context, decision, alternatives considered, and expected consequences. Link to the commit / PR / doc that lands the work.

Decision records here are the ones worth preserving across sessions. Session-level progress notes belong in `PROGRESS.md`; open bugs/blockers in `ISSUES.md`; spec-level contracts in `docs/RegimeAgent_Spec_v1.1.md`.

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
