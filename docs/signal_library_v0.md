# Signal Library v0 — first end-to-end batch

**Date:** 2026-04-21
**Scope:** Spec §9.1 structural wiring only, per D-008. No PnL, no stratification, no calibration.
**Artifact:** `data/optionsr/signal_eligibility/signal_eligibility_2024-01-03_2026-04-17.parquet` (574 rows × 16 cols).

## What shipped

- `src/optionsr/signals/spec.py` — `SignalSpec` dataclass, `evaluate_signal` (pure dict-match), `apply_signals` (frame), `load_signal_library` (YAML directory loader). Zero I/O beyond YAML; no dependency on regime or risk modules at runtime.
- `configs/signal_library/{vrp_short_premium_v1, bull_put_spread_v1, bull_call_spread_v1}.yaml` — the three Tier 1 signals named in spec §7.4. All carry `calibration_status: structural_v0_uncalibrated`.
- `src/optionsr/signals/signal_cli.py` — `python -m optionsr.signals.signal_cli evaluate`, mirrors `scalar_cli.py`.
- 53 tests (40 unit + 13 CLI), repo total now 299 passing.

## Contract

For each session in the regime label parquet, `apply_signals` evaluates each loaded `SignalSpec` against the row's tuple axes (`vol_level`, `term_structure`, `trajectory`, `trend`) plus `state_semantic`. A signal is eligible iff every axis key in its `regime_preconditions` has a value in the acceptable list. An axis omitted from the preconditions means "no constraint".

Output columns appended to the label frame (all others pass through unchanged):

| Column | Type | Meaning |
|---|---|---|
| `signal_{signal_id}` | bool | One column per loaded spec; True iff every precondition matches. |
| `regime_eligible_signals` | list[str] | All eligible `signal_id`s for that row, preserving library ordering. |

## Shipped v0 preconditions (structural, not calibrated)

Derived from spec intent; sources and rationale are in each YAML's header comment. Calibration is a Gate 4 deliverable (D-008 follow-up).

| Signal | vol_level | term_structure | trajectory | trend | state_semantic |
|---|---|---|---|---|---|
| `vrp_short_premium_v1` | LOW, MID | CONTANGO, FLAT | STABLE, COMPRESSING | — | — |
| `bull_put_spread_v1` | LOW, MID, HIGH | — | — | UP, SIDEWAYS | LOW_VOL, MID_VOL |
| `bull_call_spread_v1` | — | — | STABLE, COMPRESSING | UP | LOW_VOL, MID_VOL |

Dash = no constraint (all values allowed). `vrp_short_premium_v1` matches spec §9.1 lines 427-433 verbatim; a unit test pins that equivalence.

## First batch — eligibility distribution (574 sessions, 2024-01-03 → 2026-04-17)

**Unconditional per-signal eligibility rates:**

| Signal | Eligible | Share |
|---|---:|---:|
| `bull_put_spread_v1` | 417 / 574 | 72.6% |
| `bull_call_spread_v1` | 304 / 574 | 53.0% |
| `vrp_short_premium_v1` | 142 / 574 | 24.7% |

Mean eligible signals per row: **1.503**. Zero eligible signals on **125 rows (21.8%)** — concentrated, as hoped, in adverse regimes (STRESS + DOWN/SIDEWAYS + HIGH_VOL_STRESS dominate the zero-eligible breakdown).

**Per-state_semantic breakdown (the main thing to sanity-check):**

| state_semantic | n | bull_call_v1 | bull_put_v1 | vrp_short_v1 |
|---|---:|---:|---:|---:|
| LOW_VOL | 223 | 80.7% | 96.0% | 38.6% |
| MID_VOL | 265 | 46.8% | 76.6% | 17.4% |
| HIGH_VOL_STRESS | 86 | 0.0% | 0.0% | 11.6% |

Monotonic decline across HMM regimes for the two directional signals, exactly what the state_semantic gate is supposed to enforce. `vrp_short_premium_v1` doesn't gate on `state_semantic` (only vol_level + term_structure + trajectory), so its HIGH_VOL_STRESS rate is non-zero — it reflects the ~12% of high-regime sessions where VIX still sits in CONTANGO with stable realized vol. That's an intentional disagreement between the tuple axes and the HMM state, and it's one of the things Gate 4b is supposed to quantify (does HMM gating beat tuple gating? — open question requiring real PnL).

**Top eligibility combos:**

| Combo | Count | Share |
|---|---:|---:|
| `{bull_call, bull_put}` | 157 | 27.4% |
| `{bull_put}` | 128 | 22.3% |
| `{bull_call, bull_put, vrp_short}` | 125 | 21.8% |
| `{}` (nothing eligible) | 125 | 21.8% |
| `{bull_call}` | 22 | 3.8% |

The triple-eligible combo (125 rows) is the calm-LOW_VOL regime where every signal clears. The zero-eligible set is conveniently symmetric in count — we lose exactly as many sessions to adverse conditions as we find perfect-conditions sessions. That symmetry is coincidental to this short window and will drift with regime mix in longer samples.

## Invariants enforced

- **Gate 1 (§7.1)**: `apply_signals` raises `ValueError` on any row with `label_type != "filtered"` (override via `--allow-smoothed` for diagnostic runs only). Pre-existing regime label parquets all 574 rows filtered.
- **Schema drift**: unknown axis keys, unknown enum values, empty precondition lists, duplicate `signal_id`s all raise at load time.
- **Missing columns**: `apply_signals` pre-checks every referenced axis against the input frame's columns and raises `KeyError` up front rather than per-row.
- **Immutability**: `AXIS_ALLOWED_VALUES` is wrapped in `MappingProxyType`; accidental mutation is a `TypeError`. Mirrors the §6 `DEFAULT_SEMANTIC_SCALAR` pattern.

## Known non-issues

- VRP's 11.6% HIGH_VOL_STRESS eligibility is a feature, not a bug: it surfaces where the HMM's "stress" state and the deterministic tuple disagree (VIX is elevated on a percentile basis but term structure + realized vol trajectory are calm). Useful diagnostic for Gate 4b.
- `bull_call_spread_v1` passes on only 304 sessions (53%), noticeably lower than `bull_put_spread_v1` (73%). That's the combined effect of three gates (trend=UP alone, trajectory non-expanding, state_semantic non-stress) rather than any single one being too tight.

## Deferred (per D-008)

- **Options PnL backtester.** Nothing in this module computes per-signal per-session returns. Without it, Gate 4 (§7.4), Gate 4b (§7.4b), and empirical calibration of `regime_preconditions` are all blocked.
- **Gate 4 stratification harness.** Requires PnL + the three signals' option-chain implementations. Separate sprint.
- **Empirical calibration of `regime_preconditions`.** Requires Gate 4 run on historical PnL. Once available, the `calibration_status` field on each YAML flips from `structural_v0_uncalibrated` to `gate4_calibrated` with the source DSR-adjusted t-stat attached.
- **§9.5 ZNTH overlay predicates** still blocked on the two spec ambiguities from D-007 (EMA vs SMA Death Cross wording, VIX-level threshold vs VIXY proxy).

## Reproducing the batch

```bash
uv run python -m optionsr.signals.signal_cli evaluate \
    --labels  data/optionsr/regime_labels/regime_labels_2024-01-03_2026-04-17.parquet \
    --library configs/signal_library \
    --out-dir data/optionsr/signal_eligibility
```

## References

- Spec §9.1, §7.4, §7.4b — `docs/RegimeAgent_Spec_v1.1.md`
- D-008 (scope decision) — `docs/DECISIONS.md`
- Prior: D-007 (§6 Risk-Agent scalar v0), same structural-v0 pattern
