"""Baseline ZNTH 7-state regime classifier (§5.4 of spec v1.1).

This is the deterministic decision tree from OptionsZenith's V1 tactical
classifier (per `quant_lesson_znth-2.pdf` Ch 4). Three indicators on SPY
daily bars → seven discrete states. No training, no fit, no overfitting
surface.

This classifier ships day-one as a parallel output to the HMM tuple. Its
three jobs:

1. **Fallback**: if the HMM circuit-breaks (§8.3), signal gating reroutes
   to `baseline_regime` instead of defaulting to a safe-state veto.
2. **Validation benchmark**: Gate 4b (§7.4b) requires the HMM tuple to
   beat this baseline on signal stratification with DSR-adjusted
   t-stat ≥ 3.0. If the HMM can't beat it, v0 ships this classifier.
3. **Audit-ready**: three indicators and a switch statement.

The implementation is a direct translation of §5.4. Do not "clean up" or
"simplify" the branching logic without also updating the spec — the
fall-through `pass` on the mid-ADX branch is intentional: rows with
20 ≤ ADX ≤ 25 that don't match any other predicate end up MIXED.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

import pandas as pd

from optionsr.utils.logging import get_logger

log = get_logger(__name__)

# The 7-state ZNTH label set. Downstream code should accept any of these.
BaselineRegime = Literal[
    "BULL_TREND",
    "BULL_REVERT",
    "CHOP",
    "BEAR_TREND",
    "BEAR_REVERT",
    "BEAR_CHOP",
    "MIXED",
]

ALL_REGIMES: Final[tuple[str, ...]] = (
    "BULL_TREND",
    "BULL_REVERT",
    "CHOP",
    "BEAR_TREND",
    "BEAR_REVERT",
    "BEAR_CHOP",
    "MIXED",
)

# ZNTH Ch 4 thresholds. Hard-coded here, not configurable, because any change
# to these breaks the baseline's role as an invariant validation benchmark.
_ADX_STRONG: Final[float] = 25.0
_ADX_WEAK: Final[float] = 20.0
_RSI_LOW: Final[float] = 20.0
_RSI_HIGH: Final[float] = 80.0


@dataclass(frozen=True)
class BaselineResult:
    """Single-session baseline classification output.

    Matches the `baseline_regime` / `baseline_conditions` fields spec §5.4
    appends to `regime:current`.
    """

    regime: BaselineRegime
    spy_close: float
    spy_sma_200: float
    adx_14: float
    rsi_2: float

    @property
    def spy_vs_sma200(self) -> int:
        """+1 if SPY > SMA(200), -1 otherwise. 0 if tied (rare)."""
        if self.spy_close > self.spy_sma_200:
            return 1
        if self.spy_close < self.spy_sma_200:
            return -1
        return 0

    def to_dict(self) -> dict[str, object]:
        """Dict in the shape spec §5.4 requires for regime:current."""
        return {
            "baseline_regime": self.regime,
            "baseline_conditions": {
                "spy_vs_sma200": self.spy_vs_sma200,
                "adx_14": float(self.adx_14),
                "rsi_2": float(self.rsi_2),
            },
        }


def derive_baseline_regime(
    spy_close: float,
    spy_sma_200: float,
    adx_14: float,
    rsi_2: float,
) -> BaselineRegime:
    """Return the ZNTH 7-state baseline label for one session.

    Direct translation of the decision tree in spec §5.4. NaN inputs
    raise ``ValueError`` — this classifier has no imputation policy and
    the caller must decide (typically by dropping warmup rows).

    Args:
        spy_close: SPY close price on session T.
        spy_sma_200: 200-day SMA of SPY close through T (inclusive).
        adx_14: Wilder's ADX(14) on SPY daily OHLC through T.
        rsi_2: Wilder's RSI(2) on SPY close through T.
    """
    # Any NaN → the classifier has no opinion. Refuse rather than silently
    # default to MIXED, because MIXED has real semantics downstream.
    for name, val in (
        ("spy_close", spy_close),
        ("spy_sma_200", spy_sma_200),
        ("adx_14", adx_14),
        ("rsi_2", rsi_2),
    ):
        if pd.isna(val):
            raise ValueError(f"baseline classifier input {name!r} is NaN")

    above_sma = spy_close > spy_sma_200
    strong_trend = adx_14 > _ADX_STRONG
    weak_trend = adx_14 < _ADX_WEAK
    rsi = rsi_2

    # Translated verbatim from spec §5.4. Preserve the branch order.
    if above_sma and strong_trend and _RSI_LOW <= rsi <= _RSI_HIGH:
        return "BULL_TREND"
    if above_sma and rsi < _RSI_LOW:
        return "BULL_REVERT"
    # 20 ≤ ADX ≤ 25 and none of the above match: fall through to MIXED below.
    if above_sma and weak_trend:
        return "CHOP"
    if (not above_sma) and strong_trend:
        return "BEAR_TREND"
    if (not above_sma) and rsi > _RSI_HIGH:
        return "BEAR_REVERT"
    if (not above_sma) and weak_trend:
        return "BEAR_CHOP"
    return "MIXED"


def classify_row(row: pd.Series) -> BaselineRegime:
    """Classify a single feature-frame row. Expects the schema produced by
    `optionsr.features.pipeline.FeaturePipeline`.
    """
    return derive_baseline_regime(
        spy_close=float(row["spy_close"]),
        spy_sma_200=float(row["spy_sma_200"]),
        adx_14=float(row["adx_14"]),
        rsi_2=float(row["rsi_2"]),
    )


def classify_frame(frame: pd.DataFrame) -> pd.Series:
    """Apply the baseline classifier to every session in a feature frame.

    Rows with NaN in any required column are assigned NaN (not MIXED) so
    callers can distinguish "warmup / no data" from "model says MIXED".
    The session index of the input is preserved.
    """
    required = {"spy_close", "spy_sma_200", "adx_14", "rsi_2"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"feature frame missing required columns: {sorted(missing)}")

    labels: list[str | float] = []
    for _, row in frame[list(required)].iterrows():
        if row.isna().any():
            labels.append(float("nan"))
            continue
        labels.append(
            derive_baseline_regime(
                spy_close=float(row["spy_close"]),
                spy_sma_200=float(row["spy_sma_200"]),
                adx_14=float(row["adx_14"]),
                rsi_2=float(row["rsi_2"]),
            )
        )

    out = pd.Series(labels, index=frame.index, name="baseline_regime", dtype="object")
    non_null = out.dropna()
    log.info(
        "baseline_classify_frame",
        rows=len(frame),
        classified=len(non_null),
        skipped_warmup=len(frame) - len(non_null),
        distribution=non_null.value_counts().to_dict() if len(non_null) else {},
    )
    return out
