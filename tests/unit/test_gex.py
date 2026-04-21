"""Unit tests for :mod:`optionsr.features.gex` — dealer-GEX math.

Verifies:
- SpotGamma-canonical sign convention (calls negative, puts positive on dealer book).
- 0DTE split (gex_total includes, gex_ex_0dte excludes).
- Strike-band filter at ±15%.
- DTE cap at 90 days.
- Aggregation math on a hand-computed fixture.
- Reproduction of published 2025-04-01 prototype numbers on the real payload.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from optionsr.features.gex import (
    DealerGEXResult,
    GEXPipelineConfig,
    build_gex_series,
    compute_dealer_gex,
    merge_greeks_oi,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PROBE_DIR = REPO_ROOT / "data" / "theta_probe"


# ---------------------------------------------------------------------------
# hand-computed fixtures
# ---------------------------------------------------------------------------


def _tiny_chain(
    session: date = date(2025, 4, 1),
    spot: float = 100.0,
) -> pd.DataFrame:
    """Minimal 4-contract chain with known GEX contributions.

    All contracts in-scope (±15%, DTE ≤ 90). Hand-computed totals used below.
    """
    exp_30d = pd.Timestamp(session) + pd.Timedelta(days=30)
    return pd.DataFrame(
        [
            # ATM call: gamma=0.01, OI=1000 → dealer contribution = -0.01*1000*100*100^2 = -10_000_000
            {
                "symbol": "SPX",
                "expiration": exp_30d.date(),
                "strike": 100.0,
                "right": "CALL",
                "gamma": 0.01,
                "oi": 1000,
                "underlying_price": spot,
            },
            # ATM put: gamma=0.01, OI=1000 → +10_000_000
            {
                "symbol": "SPX",
                "expiration": exp_30d.date(),
                "strike": 100.0,
                "right": "PUT",
                "gamma": 0.01,
                "oi": 1000,
                "underlying_price": spot,
            },
            # OTM call 105: gamma=0.005, OI=500 → -0.005*500*100*10000 = -2_500_000
            {
                "symbol": "SPX",
                "expiration": exp_30d.date(),
                "strike": 105.0,
                "right": "CALL",
                "gamma": 0.005,
                "oi": 500,
                "underlying_price": spot,
            },
            # OTM put 95: gamma=0.005, OI=500 → +2_500_000
            {
                "symbol": "SPX",
                "expiration": exp_30d.date(),
                "strike": 95.0,
                "right": "PUT",
                "gamma": 0.005,
                "oi": 500,
                "underlying_price": spot,
            },
        ]
    )


def test_sign_convention_calls_negative_puts_positive() -> None:
    """Dealer convention: call GEX < 0, put GEX > 0 (short calls / long puts)."""
    session = date(2025, 4, 1)
    result = compute_dealer_gex(_tiny_chain(session), session_date=session)
    assert result.gex_call < 0, f"call GEX should be negative, got {result.gex_call}"
    assert result.gex_put > 0, f"put GEX should be positive, got {result.gex_put}"


def test_legs_sum_to_total_invariant() -> None:
    """gex_call + gex_put must equal gex_total on any compute.

    Invariant used by the validation script's leg-by-leg probe
    (docs/gex_validation_v0.5_legs.md).
    """
    session = date(2025, 4, 1)
    result = compute_dealer_gex(_tiny_chain(session), session_date=session)
    assert result.gex_call + result.gex_put == pytest.approx(result.gex_total, abs=1e-6)


def test_hand_computed_aggregate_matches() -> None:
    """Exact match against hand-computed totals for the tiny chain."""
    session = date(2025, 4, 1)
    df = _tiny_chain(session)
    result = compute_dealer_gex(df, session_date=session)

    # Expected: calls sum to -12.5M, puts sum to +12.5M, net = 0.
    assert result.gex_call == pytest.approx(-12_500_000.0, rel=1e-9)
    assert result.gex_put == pytest.approx(+12_500_000.0, rel=1e-9)
    assert result.gex_total == pytest.approx(0.0, abs=1e-6)
    # No 0DTE in fixture → gex_ex_0dte == gex_total.
    assert result.gex_ex_0dte == pytest.approx(result.gex_total, abs=1e-6)


def test_0dte_split() -> None:
    """gex_total includes same-session expiries; gex_ex_0dte excludes them."""
    session = date(2025, 4, 1)
    df = _tiny_chain(session)

    # Add a 0DTE ATM put with big OI → shows up only in gex_total.
    df = pd.concat(
        [
            df,
            pd.DataFrame(
                [
                    {
                        "symbol": "SPX",
                        "expiration": session,
                        "strike": 100.0,
                        "right": "PUT",
                        "gamma": 0.02,
                        "oi": 2000,
                        "underlying_price": 100.0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    result = compute_dealer_gex(df, session_date=session)

    # 0DTE contribution: +0.02*2000*100*100^2 = +40_000_000
    assert result.gex_total - result.gex_ex_0dte == pytest.approx(40_000_000.0, rel=1e-9)


def test_strike_band_filter() -> None:
    """Contracts outside ±band_pct are excluded from the aggregate."""
    session = date(2025, 4, 1)
    df = _tiny_chain(session)
    far_strike = pd.DataFrame(
        [
            {
                "symbol": "SPX",
                "expiration": pd.Timestamp(session) + pd.Timedelta(days=30),
                "strike": 200.0,  # 100% OTM, way outside ±15%
                "right": "CALL",
                "gamma": 0.99,
                "oi": 999_999,
                "underlying_price": 100.0,
            }
        ]
    )
    df2 = pd.concat([df, far_strike], ignore_index=True)

    # With 15% band: only original 4 in scope.
    wide = compute_dealer_gex(
        df2, session_date=session, config=GEXPipelineConfig(strike_band_pct=0.15)
    )
    # With 150% band: all 5 in scope (huge call GEX now dominates).
    very_wide = compute_dealer_gex(
        df2, session_date=session, config=GEXPipelineConfig(strike_band_pct=1.0)
    )
    assert wide.n_contracts_in_scope == 4
    assert very_wide.n_contracts_in_scope == 5
    assert abs(very_wide.gex_call) > abs(wide.gex_call)


def test_dte_cap_filter() -> None:
    """Contracts with DTE > max_dte_days are excluded."""
    session = date(2025, 4, 1)
    far_exp = pd.Timestamp(session) + pd.Timedelta(days=365)
    df = _tiny_chain(session)
    df = pd.concat(
        [
            df,
            pd.DataFrame(
                [
                    {
                        "symbol": "SPX",
                        "expiration": far_exp.date(),
                        "strike": 100.0,
                        "right": "CALL",
                        "gamma": 0.50,  # huge
                        "oi": 100_000,
                        "underlying_price": 100.0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    result = compute_dealer_gex(df, session_date=session, config=GEXPipelineConfig(max_dte_days=90))
    # 90d cap excludes the 365-day contract.
    assert result.n_contracts_in_scope == 4
    # Expanding the cap includes it.
    result_long = compute_dealer_gex(
        df, session_date=session, config=GEXPipelineConfig(max_dte_days=400)
    )
    assert result_long.n_contracts_in_scope == 5


def test_bad_right_raises() -> None:
    """Unknown right values raise ValueError (contract bug, not data gap)."""
    session = date(2025, 4, 1)
    df = _tiny_chain(session)
    df.loc[0, "right"] = "STRADDLE"
    with pytest.raises(ValueError, match="Unknown right values"):
        compute_dealer_gex(df, session_date=session)


def test_empty_frame_raises() -> None:
    session = date(2025, 4, 1)
    with pytest.raises(ValueError, match="empty"):
        compute_dealer_gex(pd.DataFrame(), session_date=session)


def test_missing_columns_raises() -> None:
    session = date(2025, 4, 1)
    df = _tiny_chain(session).drop(columns=["gamma"])
    with pytest.raises(ValueError, match="missing columns"):
        compute_dealer_gex(df, session_date=session)


def test_invalid_spot_raises() -> None:
    session = date(2025, 4, 1)
    df = _tiny_chain(session)
    with pytest.raises(ValueError, match="invalid spot"):
        compute_dealer_gex(df, session_date=session, spot=-10.0)


def test_top_gamma_walls_sorted_by_abs_gex() -> None:
    session = date(2025, 4, 1)
    # Chain where one strike clearly dominates: 110 with a huge put OI.
    exp = pd.Timestamp(session) + pd.Timedelta(days=30)
    df = pd.DataFrame(
        [
            {
                "symbol": "SPX",
                "expiration": exp.date(),
                "strike": 105.0,
                "right": "PUT",
                "gamma": 0.01,
                "oi": 100,
                "underlying_price": 100.0,
            },
            {
                "symbol": "SPX",
                "expiration": exp.date(),
                "strike": 110.0,
                "right": "PUT",
                "gamma": 0.02,
                "oi": 5_000,  # dominant wall
                "underlying_price": 100.0,
            },
            {
                "symbol": "SPX",
                "expiration": exp.date(),
                "strike": 95.0,
                "right": "CALL",
                "gamma": 0.01,
                "oi": 50,
                "underlying_price": 100.0,
            },
        ]
    )
    result = compute_dealer_gex(df, session_date=session, top_walls=3)
    assert len(result.top_gamma_walls) == 3
    strikes = [k for k, _ in result.top_gamma_walls]
    assert strikes[0] == 110.0  # dominant wall appears first
    values = [v for _, v in result.top_gamma_walls]
    assert values == sorted(values, reverse=True)


def test_result_to_row_is_flat() -> None:
    session = date(2025, 4, 1)
    row = compute_dealer_gex(_tiny_chain(session), session_date=session).to_row()
    for key in ("session_date", "underlying", "spot", "gex_total", "gex_ex_0dte"):
        assert key in row
    assert isinstance(row, dict)


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="strike_band_pct"):
        GEXPipelineConfig(strike_band_pct=0.0)
    with pytest.raises(ValueError, match="strike_band_pct"):
        GEXPipelineConfig(strike_band_pct=2.0)
    with pytest.raises(ValueError, match="max_dte_days"):
        GEXPipelineConfig(max_dte_days=-1)


# ---------------------------------------------------------------------------
# real-payload regression against prototype
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (PROBE_DIR / "spx_greeks_20250401.json").exists(),
    reason="Theta probe fixture not available in this environment",
)
def test_real_payload_regression_2025_04_01() -> None:
    """Real SPX 2025-04-01 payload reproduces the sub-spec §7.1 numbers.

    Prototype reported:
        - In-scope 1,714 / 8,008 contracts
        - Dealer GEX total ≈ +$1.79 T
        - Call GEX ≈ -$3.51 T, Put GEX ≈ +$5.30 T
        - SPX spot 5633.07

    Any re-implementation that breaks this regression should be investigated
    before we let the HMM consume GEX.
    """
    greeks_raw = json.loads((PROBE_DIR / "spx_greeks_20250401.json").read_text())
    oi_raw = json.loads((PROBE_DIR / "spx_oi_20250401.json").read_text())

    greeks = _flatten(greeks_raw)
    oi = _flatten(oi_raw)

    # Normalise columns to match what ThetaClient would produce.
    for frame in (greeks, oi):
        frame["expiration"] = pd.to_datetime(frame["expiration"]).dt.date
        frame["right"] = frame["right"].str.upper()
        frame["strike"] = frame["strike"].astype(float)

    merged = merge_greeks_oi(greeks, oi)
    # Prototype reported 8,008 inner-merge rows; we drop OI==0 and non-finite gamma,
    # so expect ~6-8k. Just assert a healthy merge occurred.
    assert len(merged) > 5_000, f"merge produced only {len(merged)} rows"

    session = date(2025, 4, 1)
    result = compute_dealer_gex(merged, session_date=session)

    # Spot within tolerance of reported 5633.07.
    assert 5600.0 <= result.spot <= 5700.0, result.spot
    # In-scope contract count within ~10% of prototype's 1,714 (we pre-filter
    # zero-OI contracts; prototype did not, hence slightly fewer survivors).
    assert 1_500 <= result.n_contracts_in_scope <= 1_800, result.n_contracts_in_scope
    # Call GEX strongly negative, Put GEX strongly positive.
    assert result.gex_call < -1e12
    assert result.gex_put > 1e12
    # Totals within ±20% of prototype's $1.79T — compute should reproduce.
    assert 1.3e12 < result.gex_total < 2.3e12, f"gex_total={result.gex_total:.2e}"

    # Top gamma walls should match the sub-spec §7.1 list exactly.
    top_strikes = [k for k, _ in result.top_gamma_walls[:5]]
    assert set(top_strikes) == {5000.0, 5500.0, 5400.0, 5700.0, 5600.0}


def _flatten(payload: dict) -> pd.DataFrame:  # type: ignore[type-arg]
    """Local copy of the script's flatten (we don't depend on scripts/ in tests)."""
    rows = []
    for entry in payload.get("response", []):
        c = entry.get("contract", {}) or {}
        for d in entry.get("data", []) or []:
            rows.append({**c, **d})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# per-session parquet cache (build_gex_series)
# ---------------------------------------------------------------------------


class _FakeTheta:
    """Minimal stand-in for ThetaClient; counts calls, returns empty frames.

    build_gex_series only uses the client inside compute_session_gex, which
    we shim with a monkeypatch in these tests. The fake is passed by
    reference so tests can still type-check the build_gex_series signature.
    """

    def __init__(self) -> None:
        self.calls = 0


def _fake_result(session: date) -> DealerGEXResult:
    """Fabricate a DealerGEXResult for one session."""
    # Deterministic-but-arbitrary values keyed off the date so hits vs misses
    # are visible if we regenerate.
    k = session.toordinal() % 1000
    return DealerGEXResult(
        session_date=session,
        underlying="SPX",
        spot=5000.0 + k,
        n_contracts_total=1000 + k,
        n_contracts_in_scope=500 + k,
        gex_total=-1e12 + k * 1e9,
        gex_ex_0dte=-8e11 + k * 1e9,
        gex_call=-2e12 + k * 1e9,
        gex_put=1e12 + k * 1e9,
        top_gamma_walls=[],
    )


def test_cache_roundtrip_hit_miss(monkeypatch, tmp_path):
    """First call fills cache (miss); second call is a pure hit (no Theta)."""
    from optionsr.features import gex as gex_mod

    fake = _FakeTheta()

    def _shim(client, session, cfg):  # type: ignore[no-untyped-def]
        fake.calls += 1
        return _fake_result(session)

    monkeypatch.setattr(gex_mod, "compute_session_gex", _shim)

    sessions = [date(2025, 4, 1), date(2025, 4, 2), date(2025, 4, 3)]
    cfg = GEXPipelineConfig()

    # First run: 3 misses.
    df1 = build_gex_series(fake, sessions, cfg, cache_dir=tmp_path)
    assert len(df1) == 3
    assert fake.calls == 3

    # Second run with same inputs: 0 additional Theta calls.
    df2 = build_gex_series(fake, sessions, cfg, cache_dir=tmp_path)
    assert len(df2) == 3
    assert fake.calls == 3  # still 3 — all hits

    # Row payloads match across runs (byte-exact numeric columns).
    for col in ("spot", "gex_total", "gex_ex_0dte", "gex_call", "gex_put"):
        assert (df1[col].values == df2[col].values).all(), col


def test_cache_key_splits_on_config(monkeypatch, tmp_path):
    """Different (band, dte) configs must write to different cache subdirs."""
    from optionsr.features import gex as gex_mod

    fake = _FakeTheta()

    def _shim(client, session, cfg):  # type: ignore[no-untyped-def]
        fake.calls += 1
        return _fake_result(session)

    monkeypatch.setattr(gex_mod, "compute_session_gex", _shim)

    sessions = [date(2025, 4, 1)]
    cfg_a = GEXPipelineConfig(strike_band_pct=0.15, max_dte_days=90)
    cfg_b = GEXPipelineConfig(strike_band_pct=0.05, max_dte_days=45)

    build_gex_series(fake, sessions, cfg_a, cache_dir=tmp_path)
    assert fake.calls == 1
    # Different config → cache miss even though the session is the same.
    build_gex_series(fake, sessions, cfg_b, cache_dir=tmp_path)
    assert fake.calls == 2
    # Same config as (a) again → hit, no new call.
    build_gex_series(fake, sessions, cfg_a, cache_dir=tmp_path)
    assert fake.calls == 2

    # Expect two distinct subdirs.
    subdirs = sorted(p.name for p in (tmp_path / "SPX").iterdir() if p.is_dir())
    assert subdirs == ["0.0500_45", "0.1500_90"]


def test_build_gex_series_accepts_pandas_timestamps(monkeypatch, tmp_path):
    """sessions_between() returns pd.Timestamp; build_gex_series must accept them."""
    from optionsr.features import gex as gex_mod

    fake = _FakeTheta()

    def _shim(client, session, cfg):  # type: ignore[no-untyped-def]
        fake.calls += 1
        return _fake_result(session)

    monkeypatch.setattr(gex_mod, "compute_session_gex", _shim)

    # Simulate what sessions_between() produces: list of pd.Timestamp.
    sessions = [pd.Timestamp("2025-04-01"), pd.Timestamp("2025-04-02")]
    df = build_gex_series(fake, sessions, cache_dir=tmp_path)
    assert len(df) == 2
    # Cache keys should be ISO dates, not pandas timestamps.
    cached_files = sorted((tmp_path / "SPX" / "0.1500_90").glob("*.parquet"))
    assert [p.name for p in cached_files] == [
        "2025-04-01.parquet",
        "2025-04-02.parquet",
    ]


def test_cache_disabled_by_default(monkeypatch, tmp_path):
    """Passing cache_dir=None preserves the old Theta-every-time behavior."""
    from optionsr.features import gex as gex_mod

    fake = _FakeTheta()

    def _shim(client, session, cfg):  # type: ignore[no-untyped-def]
        fake.calls += 1
        return _fake_result(session)

    monkeypatch.setattr(gex_mod, "compute_session_gex", _shim)

    sessions = [date(2025, 4, 1), date(2025, 4, 2)]
    build_gex_series(fake, sessions, cache_dir=None)
    build_gex_series(fake, sessions, cache_dir=None)
    # Four total Theta calls — no cache was consulted.
    assert fake.calls == 4
    # No files under tmp_path — cache was never touched.
    assert not any(tmp_path.iterdir())
