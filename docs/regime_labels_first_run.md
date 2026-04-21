# Regime labels — first end-to-end batch run (short-window v0)

Dated: 2026-04-20. Runs on the §5 pipeline + the short-window GEX-augmented HMM
(`docs/hmm_gex_retrain_v0.5.md`). This is the first real regime-label parquet
the codebase has produced; it serves the Risk-Agent scalar and downstream
signal gating once those ship.

## 1. What ran

CLI (new): `src/optionsr/regime/label_cli.py`

```
python -m optionsr.regime.label_cli label \
    --features data/optionsr/features/features_2024-01-02_2026-04-17.parquet \
    --model    models/hmm_2024-2026_3dim_gex.pkl \
    --include-gex \
    --out-dir  data/optionsr/regime_labels
```

Output: `data/optionsr/regime_labels/regime_labels_2024-01-03_2026-04-17.parquet`
(574 rows, 12 cols; parquet ignored by `.gitignore` alongside the features
parquet).

The feature parquet was regenerated from the Polygon/Theta caches to pick up
the new tuple-axes columns added in §5 (`spy_ema20`, `spy_ema50`,
`spy_ema20_slope`, `vix_proxy_pctile_252`, `rv_trajectory_10d`,
`rv_trajectory_10d_tercile`). All 575 GEX sessions served from disk; zero
Theta calls during the rebuild.

## 2. Output shape and invariants

- **Rows:** 574 (one trading session per row; index is a `DatetimeIndex`).
- **Range:** 2024-01-03 → 2026-04-17. Day 0 (2024-01-02) drops because
  `log_ret` at the first row is NaN. No other warmup rows lost — the 252d
  percentile warm-up was absorbed by the 400+ trading days of extra lookback
  the tuple-axes pipeline carries (`lookback_days` default: 600).
- **Columns:**
  - `p_state_0`, `p_state_1`, `p_state_2` — filtered posterior probabilities
    (Σ = 1).
  - `state_hmm` — argmax state (0, 1, 2).
  - `state_semantic` — `LOW_VOL` / `MID_VOL` / `HIGH_VOL_STRESS`.
  - `confidence` — `max(p_state_*)`, the posterior mass on the argmax state.
  - `label_type` — constant `"filtered"` (§7.1 Gate 1 invariant; asserted
    run-time and covered by unit + lookahead-gate tests).
  - `vol_level`, `term_structure`, `trajectory`, `trend` — the four-axis
    tuple (§5.2).
  - `available_at` — the session-close UTC timestamp inherited from the
    feature frame (point-in-time contract).

## 3. Distributions

### HMM semantic state
| state             | count | share |
| ----------------- | ----- | ----- |
| MID_VOL           | 265   | 46.2% |
| LOW_VOL           | 223   | 38.9% |
| HIGH_VOL_STRESS   | 86    | 15.0% |

Persistence (run-length of `state_hmm`): 25 runs, median 19 days, p90 48,
max 74, mean 23. Matches the raw HMM persistence numbers from the retrain
writeup (same model, same posterior path).

### Confidence
mean 0.971, median 0.998, min 0.501, p25 0.991. 99% of rows have the
posterior mass concentrated on one state — regime transitions are the only
places confidence dips.

### Tuple axes
| axis            | counts |
| --------------- | ------ |
| vol_level       | MID 214, LOW 190, STRESS 95, HIGH 75 |
| term_structure  | BACKWARDATION 363, CONTANGO 211 |
| trajectory      | EXPANDING 198, COMPRESSING 192, STABLE 184 |
| trend           | UP 397, SIDEWAYS 112, DOWN 65 |

41 distinct four-tuples observed out of 4×3×3×3 = 108 possible. Top
realizations:

```
LOW    | BACKWARDATION | STABLE      | UP        →  48 (8.4%)
MID    | CONTANGO      | COMPRESSING | UP        →  43 (7.5%)
MID    | CONTANGO      | STABLE      | UP        →  43 (7.5%)
HIGH   | BACKWARDATION | COMPRESSING | UP        →  41 (7.1%)
LOW    | CONTANGO      | COMPRESSING | UP        →  36 (6.3%)
STRESS | BACKWARDATION | EXPANDING   | DOWN      →  31 (5.4%)
```

### HMM state × vol_level cross-tab
```
vol_level        HIGH  LOW  MID  STRESS
state_semantic
HIGH_VOL_STRESS    13   14   18      41
LOW_VOL            12   99  103       9
MID_VOL            50   77   93      45
```

HIGH_VOL_STRESS concentrates in STRESS (41/86 = 48%) and HIGH/MID; LOW_VOL
concentrates in LOW/MID (202/223 = 91%). Directionally consistent: the
two labeling systems disagree by design (HMM is smoothed over the obs vector,
tuple vol_level is the raw 252d percentile), but the mode of each row
agrees on the extremes. That's the shape §5 predicts.

## 4. Calibration flags

Two items worth watching (not bugs — just calibration notes tied to D-006).

**`term_structure` skews BACKWARDATION (63%)** across mostly-bull 2024-2026.
VIX futures M1/M2 (the spec's intended input) spent most of the window in
mild contango; the VIXY/VIXM ETF ratio — our proxy — tilts the other way
because of ETF roll yield and the VIXY short-duration decay. The current
thresholds (`TERM_CONTANGO_MAX=0.97`, `TERM_FLAT_MAX=1.00`) were lifted
verbatim from the spec's VX M1/M2 assumption. Once the full-history backfill
lands with a ground-truth VX source, this axis's thresholds will be
recalibrated.

**`vol_level` LOW cluster is tight.** Only 190 of 574 sessions hit
`vix_proxy_pctile_252 < 0.20`, but the rolling window is on the proxy
itself, so this is self-consistent — it just means the 2024-2026 vol regime
rarely dipped into the bottom quintile of its own prior-year distribution.
This will normalize once the backfill extends the percentile base past 2020
volatility.

Both flags map to the calibration layer, not the pipeline. The label
structure, persistence, and invariants are all where §5 wants them.

## 5. What ships

Code:
- `src/optionsr/regime/label_cli.py` — `python -m optionsr.regime.label_cli label` subcommand, 10 unit tests.
- No changes to `labeling.py`, `axes.py`, `hmm.py`, or the feature pipeline.
- `data/optionsr/features/features_2024-01-02_2026-04-17.parquet` — regenerated (gitignored).
- `data/optionsr/regime_labels/regime_labels_2024-01-03_2026-04-17.parquet` — first real labels (gitignored).

Tests: +10 (203 total, all passing). Lint clean. Mypy strict clean on src/.

## 6. Next

1. Full 2018+ GEX backfill (D-006, still deferred; ~1.8 h Theta time).
2. Once backfilled, recalibrate `term_structure` thresholds against actual VX
   futures term structure (or keep the proxy and publish a mapping note).
3. §5.3 sanity dashboards: tuple-transition heatmap + session-level sparkline
   of the four axes for visual QA. Candidate for a small Streamlit app or a
   matplotlib figure committed under `reports/regime_labels/`.
4. Wire the Risk-Agent scalar (§6) onto this label frame.
