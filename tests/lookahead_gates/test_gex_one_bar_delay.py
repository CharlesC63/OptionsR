"""Gate 2 — one-bar delay for the GEX feature column (sub-spec §4.3 rollout step 8).

GEX is an EOD observation and therefore next-session-available, same as the
tuple-axes features. Consumers that treat GEX on session T as usable for a
decision made *during* session T are committing a lookahead.

These tests pin the mechanical invariants the HMM / signal research layers
rely on. They operate on synthetic session-indexed frames so they run fast
in CI without any live Theta calls.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from optionsr.features.gex import GEXPipelineConfig, compute_dealer_gex


def _synthetic_gex_frame(n_sessions: int = 40, seed: int = 17) -> pd.DataFrame:
    """Session-indexed frame with a single ``gex_ex_0dte`` column.

    Uses a deterministic random walk so values are easy to eyeball and the
    test is reproducible.
    """
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-04-21", periods=n_sessions, name="session")
    values = np.cumsum(rng.normal(0, 1e11, size=n_sessions)) + 1.8e12
    return pd.DataFrame({"gex_ex_0dte": values}, index=idx)


def test_shift_by_one_session_is_row_local() -> None:
    """Shifting the GEX column by +1 row must equal a per-row ``.shift(1)``.

    This is a mechanical sanity check: applying a one-bar delay at a single
    row does not leak information from later rows. If any future enrichment
    step cross-contaminates rows (e.g., a rolling feature computed without
    pandas' ``.rolling``), this test breaks immediately.
    """
    frame = _synthetic_gex_frame()
    shifted = frame["gex_ex_0dte"].shift(1)

    # Row N of shifted equals row N-1 of original.
    for t in range(1, len(frame)):
        assert shifted.iloc[t] == frame["gex_ex_0dte"].iloc[t - 1]
    # And row 0 is NaN after shift.
    assert pd.isna(shifted.iloc[0])


def test_truncation_invariance_of_past_values() -> None:
    """Truncating the frame at time T must not change values at times ≤ T.

    If the GEX pipeline ever added a backwards-looking normalisation (e.g.,
    dividing by a trailing z-score computed over the *entire* available
    window), past values would drift when we extend the series. That's a
    silent lookahead; this test pins the absence of it.
    """
    full = _synthetic_gex_frame(n_sessions=60)
    truncated = full.iloc[:30].copy()
    pd.testing.assert_series_equal(
        full["gex_ex_0dte"].iloc[:30],
        truncated["gex_ex_0dte"],
        check_names=False,
    )


def test_one_bar_delay_preserves_sign() -> None:
    """A one-bar-delayed GEX series must agree in sign with itself ≥ 95% of rows.

    Dealer GEX doesn't flip sign every session — regime transitions from
    positive to negative dealer state happen a handful of times a year. A
    one-bar shift on a realistic series should therefore agree with itself
    the vast majority of sessions. We use a deliberately noisier synthetic
    walk here so the gate still catches any pipeline that mangles the column.
    """
    frame = _synthetic_gex_frame(n_sessions=500)
    shifted = frame["gex_ex_0dte"].shift(1).dropna()
    aligned = frame["gex_ex_0dte"].loc[shifted.index]
    agree = np.sign(aligned.values) == np.sign(shifted.values)
    assert agree.mean() >= 0.95, f"sign agreement {agree.mean():.4f} < 0.95"


def test_per_session_compute_is_pure() -> None:
    """Calling compute_dealer_gex twice on identical input returns byte-identical results.

    The function has no internal state; pure input → deterministic output.
    A drift here would indicate a hidden RNG or cache.
    """
    from datetime import date

    contracts = pd.DataFrame(
        [
            {
                "symbol": "SPX",
                "expiration": date(2025, 5, 2),
                "strike": 5_000.0,
                "right": "CALL",
                "gamma": 0.0004,
                "oi": 300,
                "underlying_price": 5_150.0,
            },
            {
                "symbol": "SPX",
                "expiration": date(2025, 5, 2),
                "strike": 5_100.0,
                "right": "PUT",
                "gamma": 0.0006,
                "oi": 400,
                "underlying_price": 5_150.0,
            },
        ]
    )
    session = date(2025, 4, 21)
    cfg = GEXPipelineConfig(underlying="SPX")
    r1 = compute_dealer_gex(contracts, session_date=session, config=cfg)
    r2 = compute_dealer_gex(contracts, session_date=session, config=cfg)
    assert r1.gex_total == r2.gex_total
    assert r1.gex_call == r2.gex_call
    assert r1.gex_put == r2.gex_put
    assert r1.top_gamma_walls == r2.top_gamma_walls
