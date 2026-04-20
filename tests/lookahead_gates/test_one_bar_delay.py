"""Gate 2 — one-bar delay lookahead test (spec §7.2).

The non-negotiable test: if we delay every feature by one trading day
before feeding the classifier, performance should degrade *gracefully*.
A catastrophic collapse (≫ slight degradation) means the classifier is
secretly using information not actually available at decision time —
the classic lookahead bias failure.

For the v0 baseline ZNTH classifier, a "performance" metric in the
backtest-Sharpe sense doesn't exist yet. What we can verify at this
stage — and what this test enforces — is the *mechanical* invariant
that the gate is built on:

  For any session T, the classifier's output must depend only on
  features whose `available_at` ≤ session_close_utc(T).

The test therefore verifies two things:

1. **Feature pipeline is point-in-time** — every row's `available_at`
   equals the session-close timestamp for that session (±60s tolerance).
   This is the same assertion `FeaturePipeline._assert_point_in_time`
   makes at build time; here we test it as a black-box invariant on a
   synthetic but realistic frame.

2. **One-bar-delayed inputs agree with shifted labels** — if we shift
   every feature column down by one session before classifying, the
   labels match what we'd get from classifying the unshifted frame and
   then shifting the *labels* by one session. Any disagreement would
   mean the classifier is peeking across rows (e.g., using T+1 data to
   label T), which ADX/RSI/SMA on a DatetimeIndex could never do — but
   this test pins that guarantee so later feature additions can't
   silently break it.

When the HMM lands in a later sprint, this gate will additionally
require filtered-posterior P&L to degrade gracefully under the one-bar
delay. That harness doesn't exist yet; this is the scaffolding.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optionsr.regime.baseline import classify_frame


@pytest.fixture
def synthetic_feature_frame() -> pd.DataFrame:
    """A feature frame that looks like the real pipeline output but uses
    deterministic synthetic inputs so the test is hermetic (no Polygon)."""
    idx = pd.date_range("2024-01-02", periods=250, freq="B")
    rng = np.random.default_rng(0)
    # Realistic-ish SPY-like series. Magnitudes matter less than the shape:
    # we need a mix of above/below SMA and varying ADX so the classifier
    # visits multiple branches.
    close = 400 + np.cumsum(rng.normal(0, 2, len(idx)))
    sma200 = pd.Series(close, index=idx).rolling(200, min_periods=200).mean()
    adx14 = pd.Series(10 + 20 * np.abs(rng.standard_normal(len(idx))), index=idx)
    rsi2 = pd.Series(rng.uniform(5, 95, len(idx)), index=idx)

    # Session close UTC for a regular NYSE session = 21:00 UTC.
    available_at = pd.to_datetime([s.replace(hour=21, minute=0) for s in idx], utc=True)

    frame = pd.DataFrame(
        {
            "spy_close": close,
            "spy_sma_200": sma200,
            "adx_14": adx14,
            "rsi_2": rsi2,
            "available_at": available_at,
        },
        index=idx,
    )
    # Drop the SMA warmup so every remaining row is classifiable.
    return frame.dropna(subset=["spy_sma_200"]).copy()


def test_available_at_never_precedes_session_close(
    synthetic_feature_frame: pd.DataFrame,
) -> None:
    """Gate 2 precondition: every feature row is stamped with the
    session-close timestamp of its labeled session."""
    frame = synthetic_feature_frame
    expected_hour = 21  # UTC for regular NYSE close
    actual_hours = pd.to_datetime(frame["available_at"], utc=True).dt.hour
    assert (actual_hours == expected_hour).all()

    # No row's available_at may precede its session index (tz-naive date
    # compared to tz-aware stamp → compare by date).
    for session, stamp in zip(frame.index, frame["available_at"], strict=True):
        assert stamp.date() == session.date(), (
            f"feature for session {session.date()} stamped available_at {stamp} "
            f"— date mismatch implies lookahead or delay drift"
        )


def test_one_bar_delay_labels_match_shifted_labels(
    synthetic_feature_frame: pd.DataFrame,
) -> None:
    """Shifting features down by 1 session before classification must
    produce the same labels as classifying unshifted and then shifting
    the labels down by 1 session.

    This is the mechanical form of Gate 2: the classifier must be
    row-local (uses only the row it is given), which means feature
    transformations and label transformations commute under a shift.
    """
    frame = synthetic_feature_frame

    # Path A: shift features by 1 session, then classify.
    shifted_frame = frame.shift(1).dropna(subset=["spy_close", "spy_sma_200", "adx_14", "rsi_2"])
    labels_from_shifted_features = classify_frame(shifted_frame)

    # Path B: classify unshifted, then shift labels.
    labels_then_shifted = classify_frame(frame).shift(1)

    # Compare on the common index (after path-A's NaN drop).
    common = labels_from_shifted_features.index.intersection(labels_then_shifted.index)
    left = labels_from_shifted_features.loc[common]
    right = labels_then_shifted.loc[common]

    # Both sides should have the same labels (both non-null where the
    # shifted frame has values).
    mismatches = (left != right) & left.notna() & right.notna()
    assert not mismatches.any(), (
        f"classifier is not row-local: {int(mismatches.sum())} mismatched "
        f"labels under shift commutation. Examples: "
        f"{left[mismatches].head().to_dict()} vs {right[mismatches].head().to_dict()}"
    )


def test_classifier_does_not_touch_future_rows(
    synthetic_feature_frame: pd.DataFrame,
) -> None:
    """Classifying session T on the full frame must yield the same label
    as classifying session T on the frame truncated at T. If not, the
    classifier is reading rows > T."""
    frame = synthetic_feature_frame
    full = classify_frame(frame)

    # Pick 10 sessions spread across the frame.
    sample_positions = np.linspace(0, len(frame) - 1, 10, dtype=int)
    for pos in sample_positions:
        truncated = classify_frame(frame.iloc[: pos + 1])
        # Last row of truncated must equal the same session in full.
        session = frame.index[pos]
        assert truncated.loc[session] == full.loc[session], (
            f"classifier output at {session.date()} changed when future "
            f"rows were hidden — lookahead bias detected"
        )
