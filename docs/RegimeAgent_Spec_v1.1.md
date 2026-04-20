# OptionsR Regime Agent — Refined Design Spec v1

Companion to OptionsR Redesign Plan and Backtest/Alpha Mining Master Plan.
Drafted April 19, 2026. Revised April 19, 2026 (v1.1) to incorporate ZNTH Ch 4 lessons and user decisions on GEX / VIX9D / HMM lib / state scalar / holdout.
Supersedes the two-paragraph "1. Regime Agent" section of the Redesign Plan.

**v1.1 changelog:**
- §4.2 HMM library locked to `pomegranate` (user decision Q3).
- §5.3 GEX source locked to UW `/gex` (user decision Q1). In-house cross-check deferred to v1.
- §5.1 VIX9D publication timestamp confirmed same-day usable (user decision Q2).
- §7.8 Holdout locked to 2025 full year (user decision Q5).
- §9.2 Semantic state scalar `{1.0, 0.85, 0.4}` reclassified as v0 CALIBRATION DELIVERABLE, not a hardcoded default (user decision Q4). Values derived empirically from training-window signal Sharpe per HMM state before first deploy.
- **NEW §5.4** Baseline ZNTH 7-state rule-based classifier shipped as parallel output day one (`baseline_regime` field).
- **NEW §7.4b** HMM tuple must beat ZNTH baseline on signal stratification with DSR-adjusted t-stat ≥ 3.0 (Harvey/Liu/Zhu 2016 threshold). If fail, v0 uses the ZNTH rules directly.
- **NEW §9.5** ZNTH overlay compatibility — Death Cross and VIX≥25 sizing overlays mapped to Risk Agent predicates derived from tuple + predicate vector.
- §8.3 Circuit breaker fallback routes through ZNTH baseline classifier instead of only defaulting to a safe-state vector.

**Security note (carried from prior session):** Polygon API key `yPk2...kj94` (full value redacted; see `ISSUES.md` ISSUE-001) is exposed in plaintext on page 1 of `OptionsR_Backtest_AlphaMining_MasterPlan.pdf`. User has elected not to rotate it for now; flagged here for future hygiene sweep before the repo or any PDF enters version control or shared storage.

---

## 0. TL;DR of what changes vs. the original plan

| Area | Original plan | This spec |
|---|---|---|
| Taxonomy | Flat enum of 5 labels, partially orthogonal | Tuple of 4 independent axes; signals condition on predicates, not enum equality |
| Model | Not specified | 3-state Gaussian HMM on SPX log returns + vol features (v0), tuple axes are **decoded from HMM state + deterministic feature thresholds** |
| Output | "Label + transition probabilities" | Filtered posterior P(state=s | info_t) + tuple label + confidence + regime duration |
| Architecture | One agent, daily + intraday | **Split**: Daily Regime Classifier service + Execution Context snapshot service |
| Validation | "Trained, validated, versioned independently" | Concrete protocol: CPCV on rolling windows, filtered-only P&L, signal stratification test, lag measurement, parameter-surface smoothness, 1-bar delay sanity check, holdout-once |
| Filtered vs. smoothed | Not addressed | **First-class constraint** — all backtest P&L uses filtered posterior only. Smoothed labels permitted for retrospective presentation, never for performance calculation. |
| Intraday gating | "(and intraday for gating)" | Narrow `is_stressed_intraday` boolean override; no re-classification |
| Regime-transition stop | "N bars" | Concrete: 3 consecutive daily trading bars, only triggered on vol-axis changes |

## 1. Why this agent exists

The Regime Classifier exists to **condition signal generation, sizing, and execution on environment**. Nothing else. Per the regime-detection paper: it is not a buy/sell signal, it is a probability-weighted description of market context. Its ROI is measured by whether signal-conditional Sharpe differs across regimes **OOS on filtered state probabilities** — not by classification accuracy and not by equity-curve Sharpe of a regime-momentum portfolio.

Concrete downstream decisions the Regime Agent must support:
1. Signal Research Agent: which Tier 1 signals are enabled and at what expected-edge estimate
2. Risk Agent: regime risk scalar applied to Kelly fraction
3. Execution Agent: `is_stressed_intraday` veto on entries within the session
4. Orchestrator: regime-transition circuit breaker (pause N bars after a vol-axis flip)

If a feature or an output is not consumed by one of these four, it does not belong in v0.

## 2. Architecture split: Classifier service + Context service

Per the Q&A decision, the old "Regime Agent" is split into two services.

### 2.1 Daily Regime Classifier (slow, labeled)

- **Cadence**: runs once per US session, at SPX close (16:00 ET settlement data available by ~16:20 ET). Emits label governing **next session's** trading decisions.
- **Inputs**: close-of-T data only. No intraday, no realtime Greeks.
- **Output artifact** (written to Postgres `regime_history` and cached in Redis at `regime:current`):
```python
{
  "as_of": "2026-04-17",        # session whose close data was used
  "effective": "2026-04-20",     # session the label governs (next trading day)
  "model_version": "hmm_v0.3.1",
  "state_hmm": 1,                # raw HMM state index
  "state_posterior": [0.04, 0.87, 0.09],  # filtered P(state | info_T)
  "tuple": {
    "vol_level": "MID",          # LOW | MID | HIGH | STRESS
    "term_structure": "CONTANGO", # CONTANGO | FLAT | BACKWARDATION
    "trajectory": "STABLE",      # COMPRESSING | STABLE | EXPANDING
    "trend": "UP"                # UP | SIDEWAYS | DOWN
  },
  "confidence": 0.87,            # = max(state_posterior)
  "days_in_current_regime": 12,
  "transitioned": false,         # true if tuple changed vs. yesterday on any axis
  "features_snapshot": { ... }   # frozen for reproducibility
}
```

### 2.2 Execution Context (fast, unlabeled)

- **Cadence**: updated on every Polygon 1-minute bar during RTH.
- **Inputs**: live spot VIX, VIX9D, realtime SPX, Polygon options chain for intraday GEX proxy.
- **Output** (Redis `context:current`, TTL 60s):
```python
{
  "ts": "2026-04-20T14:23:00Z",
  "vix_spot": 14.3,
  "vix9d_spot": 13.8,
  "vix9d_over_vix": 0.965,
  "spx_intraday_rv_15min_annualized": 0.11,
  "spx_session_return": 0.0042,
  "is_stressed_intraday": false  # see §6.2 for formula
}
```

This service has no ML, no state, no model versioning. It is plumbing. The Execution Agent reads it when deciding whether to accept a new entry fill. That's the entire contract.

**Why split:** different cadences (daily vs. tick), different validation requirements (ML vs. none), different failure modes (stale HMM vs. stale quote). Conflating them made the old spec have a "(and intraday for gating)" afterthought clause. Separation eliminates that wart.

## 3. Taxonomy: tuple of axes, not a flat enum

### 3.1 The four axes

| Axis | States | Derivation | Why it matters |
|---|---|---|---|
| `vol_level` | LOW / MID / HIGH / STRESS | VIX spot rolling percentile over 252 trading days: <20th / 20–60 / 60–90 / ≥90 | Gates short-premium size; STRESS disables VRP core families |
| `term_structure` | CONTANGO / FLAT / BACKWARDATION | VIX M1/M2 futures ratio: <0.97 contango / 0.97–1.00 flat / ≥1.00 backwardation | Conditions VRP edge magnitude; backwardation often flips sign |
| `trajectory` | COMPRESSING / STABLE / EXPANDING | Δ(SPX 20d realized vol) over trailing 10d, tercile of 252d: bottom / middle / top | Gates calendar spreads; compression → expansion is the Squeeze setup |
| `trend` | UP / SIDEWAYS / DOWN | SPX EMA(20) vs EMA(50) with slope on EMA(20): both up / mixed / both down | Gates directional families (bull put, bull call) |

Full cross-product = 4 × 3 × 3 × 3 = 108 cells. Empirically, ~12–18 are populated with ≥2% of trading days over 2012–2024. The rest are near-empty (e.g., STRESS+BACKWARDATION+EXPANDING+UP is structurally rare).

### 3.2 Why tuple, not flat enum

- **Composable**: signals can condition on any subset of axes. "VRP short requires `vol_level ∈ {LOW, MID}` AND `term_structure ∈ {CONTANGO, FLAT}`" — writable without enumerating 8 cells.
- **Handles unseen combinations gracefully**: a STRESS+BACKWARDATION+COMPRESSING+SIDEWAYS day in live trading that never appeared in-sample still gets a definition. The axis gates still fire correctly.
- **HMM integrates cleanly**: HMM produces `state_hmm` and `state_posterior`; tuple is computed deterministically from features. The HMM state is the *summary* (used for risk scalar), the tuple is the *decomposition* (used for signal gating).

### 3.3 Why HMM *and* deterministic axes (not just one)

- **Deterministic axes** are rule-based, interpretable, and have no selection-bias surface area. They cover vol/trend/trajectory directly. Perfect for signal gating.
- **HMM state** captures joint structure the axes miss — specifically, the posterior probability that the market is in a persistent adverse state. That probability is what the Risk Agent's regime scalar consumes.

The HMM is *not* used to produce the tuple label. The tuple comes from thresholds on features. The HMM comes from a separate probabilistic fit. They share features but not logic. This keeps the overfitting surface small.

## 4. HMM specification

### 4.1 Model class

**3-state Gaussian HMM** on a 2-feature observation vector. Why these choices:
- **3 states** — empirically across the referenced literature and Quantified Strategies/Hollins/WCUPA replications, 2-state (bull/bear) misses the transition/stress regime; 4+ states are sample-poor on ~10 years daily and overfit (per the classifier validation paper, "optimal number of regimes swinging across folds" is a parameter-instability red flag).
- **Gaussian emissions** — standard, fast to fit, works with EM (Baum-Welch). Revisit with Student-t emissions in v1 if fat-tail diagnostics show it matters.
- **Observation = [daily_log_return, 20d_realized_vol_log]** — matches the canonical HMM setup (Quantified Strategies; most published S&P 500 HMM work). Kept minimal to avoid overfitting. Other features feed the deterministic axes, not the HMM.

### 4.2 Training protocol

- **Fit algorithm**: Baum-Welch EM via `pomegranate.HiddenMarkovModel` with `NormalDistribution` emissions (2-D diagonal). Chosen over `hmmlearn` for compositional API that will extend cleanly to Student-t / mixture emissions in v1, and for better serialization hooks for the version-pickling story in §10. `pomegranate` API is heavier than `hmmlearn` but the complexity budget is paid once and recovered at v1.
- **Window**: rolling 5-year (≈1260 trading days) in-sample, per the classifier-validation paper's guidance that regimes evolve and expanding windows go stale.
- **Refit cadence**: monthly (first trading day of month). Model version bumps on refit.
- **Persistence prior**: none in v0 — let Baum-Welch discover transition matrix from data. Document `P(stay|state)` diagonal; if any diagonal element < 0.95 on daily data, regime isn't persistent enough (per paper's ~6-week floor).
- **Random seed**: fixed. EM is non-convex; document the seed. Refits are reproducible.
- **State alignment across refits**: permutation-invariant. After each refit, align state labels to the previous fit by matching state-conditional means (solve minimum-cost assignment on `||μ_new - μ_old||`). Version metadata records the permutation so historical `state_hmm` indices remain comparable.

### 4.3 Inference protocol — the critical discipline

**All backtest performance uses filtered posterior only.**

- **Filtered** `P(state_t | obs_{1:t})` uses only past and current observations. This is what live trading sees. Computed by the forward algorithm.
- **Smoothed** `P(state_t | obs_{1:T})` uses future observations. This is what Viterbi and forward-backward produce when run on the whole history. It is beautiful and it lies.

The Execution Context's inference at time T uses:
```
obs_{1:T}  →  forward algorithm (α_T)  →  filtered posterior  →  persisted to regime_history
```

Smoothed labels are permitted *only* for:
- Retrospective presentation (equity curves, regime-colored charts in tearsheets)
- Supervised-labeling experiments in v1+ (where forward-looking labels are acceptable during training)

Every artifact written to `regime_history` includes a `label_type: "filtered"` field. CI asserts no performance calculation reads a row where `label_type != "filtered"`.

### 4.4 Mapping HMM states to semantic interpretation

After fit, each state has (μ_return, μ_logvol). Rank states by μ_logvol:
- Lowest vol state → `state_semantic: LOW_VOL`
- Middle state → `state_semantic: MID_VOL`
- Highest vol state → `state_semantic: HIGH_VOL_STRESS`

Semantic label is what the Risk Agent consumes for its scalar. The raw `state_hmm` integer is internal.

## 5. Deterministic axes — feature definitions

All features computed at T close using data available by 16:20 ET on date T. Artifacts written to `s3://optionsr-data/processed/regime_features/{date}.parquet`.

### 5.1 Feature specifications

| Feature | Definition | Source | Publication lag |
|---|---|---|---|
| `spx_log_ret` | ln(close_T / close_{T-1}) | Polygon SPX daily | 0 (same-day close) |
| `rv_20d` | sqrt(252 × mean(spx_log_ret² over last 20 sessions ending T)) | Polygon SPX | 0 |
| `vix_close` | VIX settlement price | Polygon | 0 |
| `vix_pctile_252` | rank(vix_close_T among vix_close_{T-251..T}) / 252 | derived | 0 |
| `vix_m1m2_ratio` | VX_front_month_settle / VX_second_month_settle | CBOE/Polygon | 0 |
| `vix9d_over_vix` | VIX9D_close / VIX_close | Cboe (via Polygon) | 0 — VIX9D publishes EOD ~16:15 ET, usable same-session close and next-session open (confirmed by user) |
| `vvix_over_vix` | VVIX_close / VIX_close | Polygon | 0 |
| `rv_trajectory_10d` | rv_20d_T − rv_20d_{T-10}, then tercile of trailing 252d distribution | derived | 0 |
| `spx_ema20` | 20-session exponential MA of close | Polygon | 0 |
| `spx_ema50` | 50-session exponential MA of close | Polygon | 0 |
| `spx_ema20_slope` | ln(spx_ema20_T / spx_ema20_{T-5}) | derived | 0 |
| `dealer_gex_sign` | sign(dealer GEX in $B) | ThetaData computed or UW `/gex` daily | 0, but source-of-truth must be single-canonical (see §5.3) |

### 5.2 Axis derivation

```python
def derive_tuple(f):
    # vol_level
    if f["vix_pctile_252"] >= 0.90: vol_level = "STRESS"
    elif f["vix_pctile_252"] >= 0.60: vol_level = "HIGH"
    elif f["vix_pctile_252"] >= 0.20: vol_level = "MID"
    else: vol_level = "LOW"

    # term_structure
    if f["vix_m1m2_ratio"] < 0.97: term_structure = "CONTANGO"
    elif f["vix_m1m2_ratio"] < 1.00: term_structure = "FLAT"
    else: term_structure = "BACKWARDATION"

    # trajectory — tercile of trailing 252d Δ(RV_20d)
    if f["rv_trajectory_10d_tercile"] == 0: trajectory = "COMPRESSING"
    elif f["rv_trajectory_10d_tercile"] == 1: trajectory = "STABLE"
    else: trajectory = "EXPANDING"

    # trend
    ema_up = f["spx_ema20"] > f["spx_ema50"]
    slope_up = f["spx_ema20_slope"] > 0
    if ema_up and slope_up: trend = "UP"
    elif (not ema_up) and (not slope_up): trend = "DOWN"
    else: trend = "SIDEWAYS"

    return {"vol_level": vol_level, "term_structure": term_structure,
            "trajectory": trajectory, "trend": trend}
```

These thresholds are defaults documented in `optionsr/config/regime.yaml`. They are **not** tuned. Changing them requires a hypothesis-workflow entry (§3.2.1 of the Redesign Plan). Tuning thresholds on the same data used to backtest conditional signal performance is the classic p-hacking path the classifier paper warns against.

### 5.3 Dealer GEX — source locked

**Decision: UW `/gex` is canonical for v0.** No in-house implementation in v0. In-house SpotGamma-style computation on ThetaData chain is v1 scope, and when it lands it is a divergence cross-check only — UW remains the decision input.

Access path: the existing Unusual Whales API skill's `/gex` endpoint. Cached daily at SPX close into `s3://optionsr-data/processed/regime_features/{date}.parquet` alongside the other regime features. Same publication lag (0; same-session close).

GEX is **not** an axis in v0. It feeds the Execution Context (`is_stressed_intraday` can consider intraday GEX sign flips) and the Risk Agent scalar. Keeping it out of the tuple avoids yet another threshold to justify.

### 5.4 Baseline ZNTH classifier — shipped alongside HMM day one

ZNTH's V1 tactical classifier (per `quant_lesson_znth-2.pdf` Ch 4) is a deterministic 3-indicator decision tree producing 7 regime states. It has no training, no fit, and no overfitting surface. The OptionsR Regime Classifier ships it as a parallel output from day one.

**Inputs** (all same-day close, no delay):
- `spy_vs_sma200` — sign(SPY_close − SMA200(SPY))
- `adx_14` — 14-period ADX on SPY daily
- `rsi_2` — 2-period RSI on SPY daily

**State derivation** (exactly as ZNTH Ch 4):
```python
def derive_baseline_regime(f):
    above_sma = f["spy_close"] > f["spy_sma_200"]
    strong_trend = f["adx_14"] > 25
    weak_trend = f["adx_14"] < 20
    rsi = f["rsi_2"]
    if above_sma and strong_trend and 20 <= rsi <= 80:   return "BULL_TREND"
    if above_sma and rsi < 20:                            return "BULL_REVERT"
    if (not strong_trend) and (not weak_trend):           pass  # fall through
    if above_sma and weak_trend:                          return "CHOP"
    if (not above_sma) and strong_trend:                  return "BEAR_TREND"
    if (not above_sma) and rsi > 80:                      return "BEAR_REVERT"
    if (not above_sma) and weak_trend:                    return "BEAR_CHOP"
    return "MIXED"
```

**Output field added to `regime:current`** (from §2.1):
```python
{
  # ... existing fields ...
  "baseline_regime": "BULL_TREND",    # ZNTH 7-state, deterministic, no fit
  "baseline_conditions": {
    "spy_vs_sma200": 1,
    "adx_14": 28.4,
    "rsi_2": 54.1
  },
}
```

**Why ship it:**
1. **Zero-cost fallback.** If the HMM circuit-breaks (§8.3), signal gating can reroute to `baseline_regime` instead of defaulting to a safe-state veto.
2. **Load-bearing validation benchmark.** Gate 4b (§7.4b) requires the HMM tuple to *beat* this baseline on signal stratification. If it can't, v0 ships the baseline and the HMM goes back to design.
3. **It was ZNTH's production classifier.** Some empirical calibration is already baked in even if not rigorously validated. Keeping it as a parallel channel preserves that prior.
4. **Auditable.** Three indicators and a switch statement. No state-alignment, no filtered-vs-smoothed, no EM convergence to debug.

## 6. Intraday execution context

### 6.1 Update loop

- Driven by Polygon WebSocket 1-min bars on SPX, VIX, VIX9D (and VVIX if Advanced tier).
- Redis `context:current` rewritten on each bar, TTL 60s so a stale context is detected.
- Execution Agent reads context at fill-acceptance time. If `context:current` is absent or TTL-expired, data-quality circuit breaker fires (page 5 of Redesign Plan) — entry rejected, alert raised.

### 6.2 `is_stressed_intraday` formula (v0)

A conservative OR-of-flags with documented thresholds:
```python
is_stressed_intraday = (
    vix_spot > vix_close_prior_day * 1.15      # +15% intraday VIX spike
    or spx_session_return < -0.015             # SPX down >1.5% on the session
    or vix9d_over_vix > 1.05                   # short-dated stress (9d ≥ 30d)
    or abs(spx_intraday_rv_15min_annualized - rv_20d_prior_day) > 0.10
)
```

Any flag → entries vetoed for the remainder of the session. Already-open positions are **not** closed by the veto (that's the Exit Evaluator's job, not the Context's).

Thresholds are defaults. Calibration in v1 from the backtester.

## 7. Validation protocol — what makes this classifier deployable

Adapting the classifier-validation paper's 5-step pipeline to OptionsR's specifics.

### 7.1 Gate 1 — Filtered-only reproducibility

- Fit HMM on 2014-01-01 to 2019-12-31.
- Compute filtered posterior day-by-day on 2020-01-01 to 2024-12-31.
- Compute smoothed posterior on the same window.
- **Assert**: equity curve of any regime-conditioned signal computed on the smoothed posterior is Sharpe-higher than on the filtered posterior. (If not, something is wrong — smoothed is supposed to look better.)
- **Delete the smoothed equity curve** after this sanity check. It has no further role.

### 7.2 Gate 2 — One-bar delay test

- Artificially shift every feature by +1 bar (so regime on date T uses features from T-1).
- Re-run filtered inference across the full test window.
- **Assert**: performance degrades **gracefully** (Sharpe decline ≤ 30%, not catastrophic collapse).
- Catastrophic collapse means a feature is secretly using same-day forward info. Common culprits: VIX9D publication timestamp, dealer GEX computation that peeks at close options volume.

### 7.3 Gate 3 — Rolling CPCV (not walk-forward)

Per the alpha mining master plan §2.3, the signal library validates with CPCV. Regime classifier validates with **CPCV on the tuple label and the HMM state posterior** — same standard, applied once-removed.

- Split 2014–2024 into 10 sequential groups of ~252 trading days each.
- Generate all C(10,2) = 45 train/test partitions (choose 2 groups as test, rest as train).
- For each partition: refit HMM on train, compute filtered posterior on test, record.
- Apply a 21-day purge + embargo around each test group boundary.
- Metric: fraction of partitions where median regime duration on test ≥ 30 trading days. Target: ≥ 35/45 = 78%.

CPCV beats walk-forward for this application (per ScienceDirect 2024 paper and the LdP alpha mining thesis).

### 7.4 Gate 4 — Signal stratification test

The whole point of the regime classifier is that Tier 1 signal performance differs across regimes. If it doesn't, the classifier adds nothing.

- Pick 3 Tier 1 signals from the strategy families menu (VRP short premium, bull put spread, bull call spread).
- Run each signal's backtest on 2020–2024 unconditionally, and partitioned by (a) HMM semantic state and (b) each tuple axis.
- Kruskal-Wallis test on per-trade P&L across regime buckets.
- **Assert**: at least 2 of 3 signals show KW p < 0.10 on at least one axis or HMM state. If not, the regime classifier provides no actionable stratification — drop it and trade unconditionally.

This is the single most important gate. Without it, the regime layer is lipstick.

### 7.4b Gate 4b — HMM tuple beats ZNTH baseline (DSR-adjusted)

Gate 4 establishes the HMM+tuple stratifies signals. Gate 4b establishes it does so **better than the free baseline** from §5.4 that we already ship.

- For each of the 3 Tier 1 signals, compute signal-conditional Sharpe stratified by:
  - (a) `baseline_regime` (ZNTH 7-state)
  - (b) `tuple` (OptionsR 4-axis)
  - (c) `state_semantic` (HMM 3-state)
- For each stratification, compute **Deflated Sharpe Ratio** (Bailey/Lopez de Prado 2014) on the highest-Sharpe stratum vs. the unconditional baseline Sharpe, adjusting for the multiple-testing burden of 1 (baseline) + 4 (tuple axes) + 1 (HMM state) = 6 stratifications per signal × 3 signals = 18 effective trials.
- **Assert**: for at least 2 of 3 signals, the best-stratum DSR t-stat under HMM tuple or HMM state exceeds the best-stratum DSR t-stat under baseline_regime by ≥ 0.5, **and** the HMM-stratified t-stat clears the Harvey/Liu/Zhu 2016 ("…and the Cross-Section of Expected Returns") threshold of **t > 3.0** after Bonferroni-Holm adjustment across the 18 trials.
- **Fallback clause**: if Gate 4b fails, v0 ships `baseline_regime` as the canonical gating input to Signal Research and Risk Agent. HMM state and tuple are emitted to `regime_history` for diagnostics but not consumed by live decisions. HMM goes back to design for v0.1.

This gate is what justifies the HMM's existence at all. If a 3-indicator decision tree stratifies signals as well as a rolling 5-year HMM fit, the HMM is ceremony.

References: Harvey, Liu, Zhu (2016) "…and the Cross-Section of Expected Returns"; Bailey & Lopez de Prado (2014) "The Deflated Sharpe Ratio".

### 7.5 Gate 5 — Parameter stability

- Vary HMM state count k ∈ {2, 3, 4}.
- For each k, compute signal-stratification Kruskal-Wallis p-values from Gate 4.
- **Assert**: 3-state version is best *or* tied; neighboring k's don't produce wildly different stratification. Smooth parameter surface.
- If 2-state is substantially better, use 2-state. If 4-state is only marginally better, stay at 3 (more states = more overfitting surface).

Also vary vol_level thresholds (±5 percentile points) and trajectory tercile boundary. Signal-stratification results must be stable.

### 7.6 Gate 6 — Regime persistence

- Compute median consecutive days in each HMM state and each tuple cell over full test period.
- **Assert**: median ≥ 10 trading days (~2 weeks), 90th percentile ≥ 25 days (~5 weeks).
- Short-lived regimes are whipsaws, not regimes.

### 7.7 Gate 7 — Detection lag

- Identify "ground truth" regime transitions retrospectively using smoothed posterior + persistence filter (state persisted ≥20 days both before and after flip).
- For each ground-truth transition, measure filtered-posterior detection lag (first day filtered posterior exceeds 0.5 for new state).
- **Assert**: median lag ≤ 3 trading days; 90th percentile ≤ 10 days.
- Mitigation when deployed: hysteresis in the signal gating — enter long-vol-trade on P(HIGH_VOL) > 0.6, exit long-vol-trade on P(HIGH_VOL) < 0.4.

### 7.8 Gate 8 — Holdout (touched once, ever)

Reserve **2025-01-01 to 2025-12-31** as pure holdout (full calendar year 2025, per user decision). Touched **once**, after all of Gates 1–7 (including 4b) pass. Compute all gate metrics on holdout, including the DSR-adjusted Gate 4b comparison between HMM and ZNTH baseline. If Gate 4 or Gate 4b degrades materially (best-stratum DSR t-stat drops by ≥ 1.0 vs. CPCV results on 2014–2024), the classifier is overfit and returns to design. 2024-H2 remains part of the CPCV training/test pool.

### 7.9 Gate enforcement

These 8 gates are enforced in CI, identical to how the alpha-mining pipeline enforces its gates. A regime classifier version does not ship unless all 8 pass. `model_version` does not bump on a failed refit — the prior version continues in production and a PAGER alert fires.

## 8. Circuit breakers

### 8.1 Regime-transition stop

Your plan said "pause trading for N bars after regime flip". Concretized:

- Trigger: `transitioned == true` on any of `vol_level` or `trajectory` axes (ignore term_structure and trend flips — those are too frequent to halt on, and the axis derivation already handles them).
- Action: no new entries in regime-conditional strategy families for **3 full trading sessions** after the flip.
- Exits continue to operate normally.
- 3 sessions because: (a) the classifier-validation paper's median detection lag is 2–3 days, so 3 sessions lets the filtered posterior catch up before re-entering; (b) the HMM transition matrix in v0 is expected to have stay-probabilities ≥0.95, so 3-day churn is below the noise floor of a genuine regime.

### 8.2 Data quality stop

- Redis `regime:current` age > 26 hours (one session + 2 hour buffer) → hard halt.
- Redis `context:current` age > 5 minutes during RTH → hard halt.
- UW `/gex` feed returns null 3 consecutive minutes during RTH → hard halt.

### 8.3 HMM inference failure — fallback to baseline classifier

- If the HMM filtered posterior inference raises (convergence failure, NaN in emissions, corrupted pickle), or the monthly refit fails CI gates and the prior `model_version` is also stale (>45 days since successful refit):
  1. Emit `regime:current` with `state_hmm = null`, `state_posterior = null`, `state_semantic = null`.
  2. Keep `tuple` populated (deterministic feature thresholds don't depend on the HMM).
  3. Set `baseline_regime` as before (§5.4 is fully independent of the HMM).
  4. Signal Research Agent and Risk Agent detect `state_semantic == null` and route through the ZNTH baseline compatibility layer (§9.5). Trading continues.
- A PAGER alert fires. No hard halt — the baseline provides a coherent (if less sophisticated) regime signal, which beats freezing the system.
- This is the payoff for shipping §5.4 on day one.

## 9. Interface contracts

### 9.1 Signal Research Agent

Reads `regime:current` at bar evaluation time:
```python
regime = redis.get("regime:current")
if regime["tuple"]["vol_level"] == "STRESS":
    return []  # no entries in any family
candidates = signal_library.evaluate(regime=regime, data=bar_data)
```

Signal library entries declare regime preconditions as dict predicates:
```yaml
# signal_library/vrp_short_premium_v1.yaml
signal_id: vrp_short_premium_v1
regime_preconditions:
  vol_level: [LOW, MID]
  term_structure: [CONTANGO, FLAT]
  trajectory: [STABLE, COMPRESSING]  # expanding vol bad for short premium
```

Evaluation is pure dict-match against `regime["tuple"]`. No enum switch statements anywhere in the codebase.

### 9.2 Risk Agent

Reads `regime:current` at sizing time:
```python
scalar = {
  "LOW_VOL": 1.0,
  "MID_VOL": 0.85,
  "HIGH_VOL_STRESS": 0.4,
}[regime["state_semantic"]]
# Additional scalar from filtered posterior confidence
confidence_scalar = 0.5 + 0.5 * regime["confidence"]  # 0.5–1.0
kelly_size *= scalar * confidence_scalar
```

### 9.3 Execution Agent

Reads `context:current` at fill-acceptance time:
```python
ctx = redis.get("context:current")
if ctx is None or (now - ctx["ts"]) > 60:
    reject_with_reason("context_stale")
if ctx["is_stressed_intraday"]:
    reject_with_reason("intraday_stress_veto")
# else proceed with fill
```

### 9.4 Orchestrator

Consumes the regime-transition stop (§8.1) as a toggle on new-entry evaluation.

### 9.5 ZNTH overlay compatibility — Risk Agent mapping

ZNTH Ch 4 specified two overlay filters that acted as post-hoc sizing multipliers on top of the tactical classifier. These presumably carry some empirical prior (ZNTH Sprint 20 validated them before production blockers killed other parts of the system). OptionsR preserves them as Risk Agent predicates derived from the regime tuple + a small predicate vector, not as Regime Agent logic.

**Predicate vector** — emitted as an additional field on `regime:current`:
```python
"predicates": {
  "death_cross": (f["spx_ema50"] < f["spx_ema200"]),         # SMA50 < SMA200 on SPX (ZNTH used SPY; equivalent)
  "vix_elevated": (f["vix_close"] >= 25.0),                   # ZNTH overlay trigger
}
```

**Risk Agent consumption:**
```python
# Base regime scalar from §9.2
scalar = semantic_scalar[regime["state_semantic"]] * confidence_scalar

# ZNTH overlay compatibility (Risk Agent, not Regime Agent)
if regime["predicates"]["death_cross"]:
    scalar *= 0.25                 # ZNTH Death Cross throttle — applies to directional engines only
if regime["predicates"]["vix_elevated"]:
    scalar *= 1.50                 # ZNTH VIX≥25 boost — premium-selling engines benefit from richer IV

# Engine-family gating on the product is Risk Agent responsibility.
```

**Why this belongs in Risk, not Regime:** these are **sizing** decisions conditional on observable predicates, not state definitions. Keeping the Regime Agent free of sizing knobs maintains the clean separation between "what is the world" (Regime) and "how large should I bet" (Risk). The Regime Agent provides the primitives; the Risk Agent composes them.

**v0 calibration note:** the `0.25×` and `1.50×` ZNTH multipliers are adopted as-is for v0 on the theory that ZNTH had *some* basis for them. v0.1 re-derives them from 2014–2024 signal-conditional Sharpe, same methodology as the semantic state scalar (§9.2 / Q4 decision). If re-derivation produces wildly different values, the ZNTH multipliers were curve-fit to ZNTH's specific engine mix and don't transfer. That's an acceptable finding — we'd just use the re-derived values instead.

## 10. Versioning and cemetery

Every fitted HMM is a versioned artifact.
- `optionsr/models/regime/hmm_v{MAJOR}.{MINOR}.{PATCH}/` contains the model pickle, training config, and CI gate results.
- MAJOR changes on model-class changes (2-state → 3-state, Gaussian → Student-t).
- MINOR changes on feature-set changes.
- PATCH changes on monthly refit with identical config.

Retired regime models go to `s3://optionsr-cemetery/regime/{model_version}/` with death certificate documenting which CI gate they failed and on what data. Same moratorium as signals (252 trading days before a retired model class may be re-fit).

## 11. What's explicitly **out of scope** for v0

- Soft-label regime conditioning (signal edge weighted by posterior distribution). v0 is hard labels + confidence scalar.
- Regime-transition *prediction* (P(state_{T+1} | obs_{1:T}) marginalized over state_T). v0 predicts only state_T.
- Hierarchical HMM or multi-horizon HMM. Noted by the regime detection paper but adds too much surface area for v0.
- Macro features (rates, DXY, credit spreads). Per your plan, macro is a size scalar only, not a regime input.
- Cross-asset or single-name regime classifiers. v0 is SPX-wide; single-name strategies inherit the SPX regime.
- Intraday regime re-classification. The Execution Context is not a mini-HMM; it's a feature snapshot with a stress boolean.

All of these are legitimate v1+ upgrades; none block v0.

## 12. Build order (v0 → v1)

1. Feature pipeline (§5) — 3 days. Point-in-time tested with one-bar delay check. Includes ADX(14), RSI(2), SMA200 needed for baseline classifier.
2. **Baseline ZNTH classifier (§5.4)** — **1 day, in parallel with step 1 once ADX/RSI/SMA features exist.** No HMM dependency. Ship `baseline_regime` end-to-end (feature → Redis → sample consumer) before building the HMM. This gives us a working regime channel while HMM work proceeds, and it's the benchmark Gate 4b measures against.
3. HMM training loop + monthly refit job (§4), `pomegranate` — 2 days. Fixed seed, state alignment across refits.
4. Deterministic axes (§5.2) + tuple output (§2.1) — 1 day.
5. Predicate vector (§9.5) — 0.5 day. Emitted alongside tuple on every `regime:current` write.
6. Redis wiring: `regime:current` write on close, read on entry — 1 day.
7. Semantic state scalar calibration (§9.2 / Q4) — 1 day. Derived empirically per HMM refit; artifact pickled alongside model.
8. CI gates 1–7 + 4b (§7) — 4 days. All enforced, all reproducible. Gate 4b requires baseline from step 2 to be fully working as the comparator.
9. **Holdout on 2025** (Gate 8) — one shot. If HMM+tuple passes, deploy as `hmm_v0.3.1`. If Gate 4b fails on holdout, ship with `baseline_regime` as canonical (§7.4b fallback clause) and HMM diagnostic-only.
10. Execution Context service (§2.2, §6) — 2 days. After classifier ships, not in parallel.
11. Signal library preconditions wiring (§9.1) — 1 day.
12. Risk Agent scalar + predicate-multiplier wiring (§9.2, §9.5) — 1 day.
13. v1 scoped: Student-t emissions, in-house GEX cross-check, re-derived overlay multipliers, soft-label conditioning.

Rough total: ~2.5 weeks of focused work for v0, assuming data pipelines exist and the CI framework is live. Baseline-first sequencing means there is a live regime channel (albeit rule-based) within the first ~4 days — downstream work on Signal / Risk / Execution can unblock against it while HMM work continues in parallel.

## 13. Decisions locked (user, April 19, 2026)

| Q | Decision |
|---|---|
| Q1 GEX source | **UW `/gex`** canonical for v0. In-house cross-check deferred to v1. |
| Q2 VIX9D timestamp | **Same-session and next-session usable** per user confirmation. One-bar delay test (Gate 2) retained as guard. |
| Q3 HMM library | **`pomegranate`** (GaussianHMM with NormalDistribution emissions). Extensible to Student-t / mixture in v1. |
| Q4 Semantic state scalar | **Calibrated from data, not hardcoded.** v0 calibration deliverable: derive `{state_semantic → scalar}` from 2014–2024 signal-conditional Sharpe per state, normalized so LOW_VOL = 1.0. Emit as a pickled artifact alongside the HMM model version. Re-derive on every HMM refit. Placeholder `{1.0, 0.85, 0.4}` in §9.2 is illustrative only and must not ship. |
| Q5 Holdout window | **2025-01-01 to 2025-12-31** (full calendar year 2025). Touched once after Gates 1–7+4b pass. |
| Polygon key rotation | **Deferred by user.** Key `yPk2...kj94` (redacted — see `ISSUES.md` ISSUE-001) remains in use. Exposed plaintext in `OptionsR_Backtest_AlphaMining_MasterPlan.pdf` p.1 — flagged for hygiene sweep before any PDF enters git or shared storage. |

## 14. Open items for v0.1 / v1 (deferred)

- In-house GEX computation on ThetaData chain, with UW divergence alert.
- Student-t HMM emissions (triggered if fat-tail diagnostics on v0 filtered residuals show it matters).
- Re-derivation of ZNTH overlay multipliers (§9.5) from OptionsR signal-conditional Sharpe.
- Soft-label regime conditioning (signal edge weighted by `state_posterior` distribution) — informed by proper-scoring-rules framework in `2603.08206v4-9.pdf`.
- GEX as a first-class tuple axis (only if 4b passes on GEX-less v0, and only after in-house cross-check is live).

---

*Next action now that decisions are locked: scaffold the feature pipeline (§5) with point-in-time tests, in parallel with the baseline classifier (§5.4) which can be built and validated in a day without waiting on the HMM. The one-bar delay test (Gate 2) remains the highest-leverage lookahead-bias check in the whole system.*
