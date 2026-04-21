# §5 Regime labeling — v0 implementation notes

Dated: 2026-04-20. Ships alongside the short-window HMM (docs/hmm_gex_retrain_v0.5.md).

## What landed

The batch regime-labeling pipeline per spec §5. For each NYSE session it
produces:

- The 3-state HMM **filtered** posterior (§4.3): `p_state_0..2`, `state_hmm`,
  `state_semantic` ∈ {LOW_VOL, MID_VOL, HIGH_VOL_STRESS}, `confidence`,
  `label_type="filtered"`.
- Four deterministic tuple axes (§5.2):
  - `vol_level` ∈ {LOW, MID, HIGH, STRESS}
  - `term_structure` ∈ {CONTANGO, FLAT, BACKWARDATION}
  - `trajectory` ∈ {COMPRESSING, STABLE, EXPANDING}
  - `trend` ∈ {UP, SIDEWAYS, DOWN}

The filtered-only stamp is non-negotiable (§7.1 Gate 1). Smoothed posteriors
are retrospective-only and the pipeline will raise `RuntimeError` if a
smoothed label somehow leaks into the labeling path.

## Feature additions

New columns in the feature frame, all point-in-time:

| Column | Source | Producer |
|---|---|---|
| `spy_ema20` | `_build_baseline_features` | `ema(close, 20)` |
| `spy_ema50` | `_build_baseline_features` | `ema(close, 50)` |
| `spy_ema20_slope` | `_build_baseline_features` | `ln(ema20_T / ema20_{T-5})` |
| `vix_proxy_pctile_252` | `TupleAxesPipeline` | `rolling_percentile(VIXY_unadj_close, 252)` |
| `rv_trajectory_10d` | `TupleAxesPipeline` | `spy_rv_20d_T − spy_rv_20d_{T-10}` |
| `rv_trajectory_10d_tercile` | `TupleAxesPipeline` | `rolling_tercile(rv_trajectory_10d, 252)` |

Two new helpers in `indicators.py`:

- `rolling_percentile(series, window)` — trailing-window percentile rank
  with average tiebreak.
- `rolling_tercile(series, window)` — bins the current value into
  {0, 1, 2} based on its trailing-window percentile.

Both are strictly point-in-time (see lookahead gate below).

## Proxy caveat

Spec §5.1 names `vix_pctile_252` and `vix_m1m2_ratio` on VIX cash and VX
futures. The Polygon Stocks tier blocks `I:VIX` (HTTP 403) and returns
empty sets for `VX*` futures tickers. v0 uses VIXY close (unadjusted) and
VIXY/VIXM ratio as proxies, as already documented in `tuple_axes.py`.

D-006 notes that threshold bands may need recalibration for the proxies.
For v0 the spec thresholds are locked verbatim — changing them requires
a new DECISION entry.

## Threshold lock

`configs/regime.yaml` duplicates the §5.2 thresholds for audit/dashboards.
The source of truth is `src/optionsr/regime/axes.py`. A unit test pins the
`REQUIRED_FEATURES` tuple against the column list so silent drift between
code and config is impossible.

## Invariants under test

- **128 pre-existing + 65 new = 193 passing tests.**
- Axis boundary tests: every threshold tested at ε-below, at-boundary, and
  ε-above (41 tests in `test_axes.py`).
- Rolling-helper math: monotonic series, flat series, NaN propagation
  (27 tests including 11 new in `test_indicators.py`).
- Labeling pipeline integration: 9 tests in `test_labeling.py` cover
  column contract, `label_type=filtered` invariant, warmup drop,
  spec/fitted-HMM mismatch, missing-column errors.
- Lookahead gate: `tests/lookahead_gates/test_rolling_helpers_no_lookahead.py`
  pins future-insensitivity under pathological mutations (+∞, NaN, 1e300).

## Threshold values (copy of §5.2 for reference)

| Axis | Rule |
|---|---|
| vol_level STRESS | vix_proxy_pctile_252 ≥ 0.90 |
| vol_level HIGH | 0.60 ≤ … < 0.90 |
| vol_level MID | 0.20 ≤ … < 0.60 |
| vol_level LOW | … < 0.20 |
| term_structure BACKWARDATION | vix_term_ratio ≥ 1.00 |
| term_structure FLAT | 0.97 ≤ … < 1.00 |
| term_structure CONTANGO | … < 0.97 |
| trajectory EXPANDING | tercile == 2 |
| trajectory STABLE | tercile == 1 |
| trajectory COMPRESSING | tercile == 0 |
| trend UP | ema20 > ema50 AND slope > 0 |
| trend DOWN | NOT (ema20 > ema50) AND NOT (slope > 0) |
| trend SIDEWAYS | any other combination |

## Deferred / open

- Full 2018-present backfill (D-006). The short-window (2024-2026) HMM fit
  from `docs/hmm_gex_retrain_v0.5.md` is the v0 model the labeling pipeline
  will use once wired into a CLI. Full backfill is a cheap re-run.
- CLI wiring for `RegimeLabelingPipeline` (`python -m optionsr.regime.label`)
  — next session.
- First end-to-end label frame on real Polygon + Theta data — next session,
  once CLI lands.
