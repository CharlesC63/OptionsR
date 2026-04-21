# Risk-Agent sizing scalar v0 (§6)

Dated: 2026-04-20. Implements spec §9.2 core (semantic + confidence scalars)
per D-007. ZNTH overlays (§9.5) and empirical multiplier re-derivation are
deferred.

## 1. What ships

Module: `src/optionsr/risk/`
- `scalar.py` — pure functions:
  - `compute_confidence_scalar(confidence, *, clip=False) -> float`
  - `compute_scalar(state_semantic, confidence, spec=None) -> float`
  - `apply_scalar(labels_df, spec=None) -> DataFrame`
- `scalar_cli.py` — `python -m optionsr.risk.scalar_cli apply` subcommand.

Config: `configs/risk.yaml` — audit mirror of the code constants (same
convention as `configs/regime.yaml`). Unit test pins code/yaml sync.

Formula per spec §9.2:

```python
confidence_scalar = 0.5 + 0.5 * confidence          # bounded [0.5, 1.0]
risk_scalar       = semantic_scalar[state_semantic] * confidence_scalar
```

v0 semantic multipliers (spec defaults, locked):

```
LOW_VOL         -> 1.00
MID_VOL         -> 0.85
HIGH_VOL_STRESS -> 0.40
```

For v0 defaults the `risk_scalar` range is `[0.40 * 0.50, 1.00 * 1.00] = [0.20, 1.00]`.

## 2. First end-to-end batch

```
python -m optionsr.risk.scalar_cli apply \
    --labels  data/optionsr/regime_labels/regime_labels_2024-01-03_2026-04-17.parquet \
    --out-dir data/optionsr/risk_labels
```

Output: `data/optionsr/risk_labels/risk_labels_2024-01-03_2026-04-17.parquet`
(574 rows, 15 cols = original 12 + 3 appended scalar columns; gitignored).

### Distribution summary

| stat   | value  |
| ------ | ------ |
| mean   | 0.828  |
| median | 0.849  |
| std    | 0.197  |
| min    | 0.322  |
| p10    | 0.400  |
| p25    | 0.830  |
| p75    | 0.999  |
| p90    | 1.000  |
| max    | 1.000  |

### Per-state breakdown

| state_semantic    | n   | mean   | std    | min    | max  |
| ----------------- | --- | ------ | ------ | ------ | ---- |
| LOW_VOL           | 223 | 0.9848 | 0.0483 | 0.7534 | 1.00 |
| MID_VOL           | 265 | 0.8364 | 0.0301 | 0.6378 | 0.85 |
| HIGH_VOL_STRESS   | 86  | 0.3971 | 0.0127 | 0.3218 | 0.40 |

The per-state mean collapses toward the raw semantic multiplier because
confidence is high across the window (mean confidence 0.986, p25 0.996).
That's the behavior spec §9.2 designs for: on high-conviction rows the
scalar equals the semantic multiplier; on uncertain transitions the scalar
softens toward `0.5 * semantic`.

### Threshold counts

- Full sizing (`risk_scalar >= 0.95`): 206 sessions (35.9%)
- Stress throttle (`risk_scalar < 0.5`): 86 sessions (15.0%) — exactly the
  HIGH_VOL_STRESS regime count.

## 3. Invariants verified

- `risk_scalar == semantic_scalar * confidence_scalar` to `0.00e+00` max
  absolute error across all 574 rows.
- Monotone in confidence at fixed state (property test).
- Ordering `LOW_VOL >= MID_VOL >= HIGH_VOL_STRESS` at fixed confidence
  (property test).
- Unknown `state_semantic` raises `KeyError` — schema drift fails loudly.
- Confidence outside `[0, 1]` raises `ValueError` unless `--clip-confidence`.

## 4. Deferred (per D-007)

**ZNTH overlay predicates (§9.5):** `death_cross` and `vix_elevated`
multipliers (`0.25x`, `1.50x`). Blocked on two spec clarifications:
1. Death Cross: §9.5 code snippet says `spx_ema50 < spx_ema200` but the ZNTH
   convention is `SMA50 < SMA200`. Which is canonical? Need to decide before
   adding the baseline feature.
2. `vix_elevated`: spec compares `vix_close >= 25.0` but our column is
   `vix_proxy_close` (VIXY ETF price, not a VIX level). Need either a
   different proxy or a calibrated VIXY threshold.

**Empirical semantic multiplier re-derivation:** spec §0 line 12 explicitly
flags the `{1.0, 0.85, 0.4}` values as a "v0 calibration deliverable, not a
hardcoded default" — values to be re-derived from training-window
signal-conditional Sharpe per HMM state before first deploy. Blocked on
signal implementation (no signals exist yet). When it lands, it's a config
swap: update `DEFAULT_SEMANTIC_SCALAR` in `scalar.py` and mirror into
`configs/risk.yaml`, or introduce a YAML loader at that point.

## 5. Tests

- `tests/unit/test_risk_scalar.py`: 33 tests covering pure-function math,
  spec validation, frame-level apply, and code↔YAML audit sync.
- `tests/unit/test_scalar_cli.py`: 10 tests covering argparse contract,
  end-to-end CLI round-trip, and drift-handling via `--clip-confidence`.
- Total new: 43. Total repo: 246. All passing. ruff + mypy strict clean.

## 6. Next

1. Full 2018+ GEX backfill (D-006, deferred).
2. Resolve §9.5 ZNTH overlay spec ambiguities; implement when unblocked.
3. Empirical calibration of semantic multipliers once first signal PnL frame
   exists (post-§8 signal work).
