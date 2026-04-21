"""In-house dealer GEX (Gamma Exposure) feature.

Implements the SpotGamma-canonical dealer convention from
``docs/GEX_SubSpec_v0.5.md`` §3.1:

- Dealers are short calls, long puts relative to customer flow.
- Per-contract dealer gamma (dollars per 1-unit spot move):

    dealer_gamma_$ = -sign_call * gamma * OI * 100 * spot^2

  where ``sign_call = +1`` for calls and ``-1`` for puts. Calls therefore
  contribute negatively and puts positively to dealer GEX.
- Aggregate across the in-scope chain (strike band + DTE cap + optional 0DTE
  filter) to get the headline dealer GEX number per session.
- Sign meaning: **positive GEX → dealers long gamma → mean-reverting flow**.

This module exposes two surfaces:

1. :func:`compute_dealer_gex` — pure compute, operates on a merged contract
   DataFrame (Greeks + OI + underlying close) and returns a
   :class:`DealerGEXResult`.
2. :func:`build_gex_series` — orchestrates a multi-session fetch against a
   :class:`~optionsr.data.theta.ThetaClient` and returns a session-indexed
   Series frame suitable for the HMM observation vector.

Point-in-time discipline: every session row is stamped with the session date
and values are EOD (available after close). The lookahead gate test in
``tests/lookahead_gates/test_gex_one_bar_delay.py`` enforces one-bar delay
for downstream consumers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from optionsr.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover - import only for type checking
    from optionsr.data.theta import ThetaClient

log = get_logger(__name__)


Underlying = Literal["SPX", "SPY"]


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GEXPipelineConfig:
    """Configuration for the GEX compute pipeline (sub-spec §3.2-3.3).

    Attributes:
        underlying: Symbol whose chain we aggregate (``"SPX"`` default).
        strike_band_pct: Fractional band around spot to include. ``0.15`` means
            strikes within ±15% of spot. Outside the band, per-contract gamma
            contribution is negligible for typical expiries.
        max_dte_days: Drop contracts with DTE strictly greater than this
            threshold. Sub-spec default is 90 calendar days.
        include_zdte: If False, emit a ``gex_ex_0dte`` field that filters
            same-session expiries out. We always emit both ``gex_total`` and
            ``gex_ex_0dte`` in the output — this toggle only affects the
            headline ``gex`` field used downstream.
    """

    underlying: Underlying = "SPX"
    strike_band_pct: float = 0.15
    max_dte_days: int = 90
    include_zdte: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < self.strike_band_pct <= 1.0:
            raise ValueError(f"strike_band_pct must be in (0, 1], got {self.strike_band_pct}")
        if self.max_dte_days < 0:
            raise ValueError(f"max_dte_days must be ≥0, got {self.max_dte_days}")


# ---------------------------------------------------------------------------
# result types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DealerGEXResult:
    """Output of :func:`compute_dealer_gex` for one session.

    Units: all GEX fields are dollars per 1-unit spot move.
    """

    session_date: date
    underlying: str
    spot: float
    n_contracts_total: int
    n_contracts_in_scope: int
    gex_total: float  # includes 0DTE
    gex_ex_0dte: float  # 0DTE expiries filtered out
    gex_call: float  # calls only (sign: negative for dealer convention)
    gex_put: float  # puts only (sign: positive for dealer convention)
    top_gamma_walls: list[tuple[float, float]] = field(default_factory=list)
    # list of (strike, |dealer_gex_$|) sorted descending; top 5 by default.

    def to_row(self) -> dict[str, float | int | str | date]:
        """Flat dict, one row per session, for appending to a parquet."""
        return {
            "session_date": self.session_date,
            "underlying": self.underlying,
            "spot": self.spot,
            "n_contracts_total": self.n_contracts_total,
            "n_contracts_in_scope": self.n_contracts_in_scope,
            "gex_total": self.gex_total,
            "gex_ex_0dte": self.gex_ex_0dte,
            "gex_call": self.gex_call,
            "gex_put": self.gex_put,
        }


# ---------------------------------------------------------------------------
# per-contract math
# ---------------------------------------------------------------------------


def _dealer_sign(right: pd.Series) -> pd.Series:
    """Sign of the dealer-gamma contribution per contract.

    Returns +1 where ``right == 'PUT'``, -1 where ``right == 'CALL'``. Dealers
    are assumed short calls (negative contribution) and long puts (positive).
    """
    normalised = right.astype(str).str.upper()
    valid = normalised.isin(("CALL", "PUT"))
    if not valid.all():
        bad = sorted(set(normalised[~valid].unique()))
        raise ValueError(f"Unknown right values {bad}; expected CALL/PUT only")
    # CALL → -1, PUT → +1
    return normalised.map({"CALL": -1, "PUT": 1}).astype(int)


def _per_contract_dealer_gex(df: pd.DataFrame, spot: float) -> pd.Series:
    """Per-contract dealer-GEX in dollars per 1-unit spot move.

    Requires columns: ``right``, ``gamma``, ``oi`` (or ``open_interest``).
    """
    oi_col = "oi" if "oi" in df.columns else "open_interest"
    sign = _dealer_sign(df["right"])
    return sign * df["gamma"].astype(float) * df[oi_col].astype(float) * 100.0 * (spot**2)


# ---------------------------------------------------------------------------
# single-session compute
# ---------------------------------------------------------------------------


def compute_dealer_gex(
    contracts: pd.DataFrame,
    *,
    session_date: date,
    spot: float | None = None,
    config: GEXPipelineConfig | None = None,
    top_walls: int = 5,
) -> DealerGEXResult:
    """Compute dealer GEX for one session's merged contract frame.

    Args:
        contracts: Merged rows from Greeks + OI payloads. Must have columns
            ``expiration`` (date-like), ``strike`` (float), ``right`` (CALL/PUT),
            ``gamma`` (float), ``oi`` or ``open_interest`` (int/float), and
            ``underlying_price`` (float, any row — they should all match).
        session_date: The trade date of the snapshot.
        spot: Optional explicit spot override. If None, reads
            ``contracts['underlying_price'].iloc[0]``.
        config: Filter/aggregation config. Defaults to :class:`GEXPipelineConfig`.
        top_walls: Number of highest-|dealer_gex| strikes to record.

    Returns:
        :class:`DealerGEXResult`.

    Raises:
        ValueError: on empty input, missing columns, or inconsistent spot.
    """
    cfg = config or GEXPipelineConfig()

    if contracts.empty:
        raise ValueError("compute_dealer_gex: input contracts DataFrame is empty")

    required = {"expiration", "strike", "right", "gamma"}
    missing = required - set(contracts.columns)
    if missing:
        raise ValueError(f"compute_dealer_gex: missing columns {sorted(missing)}")
    if "oi" not in contracts.columns and "open_interest" not in contracts.columns:
        raise ValueError("compute_dealer_gex: need either 'oi' or 'open_interest' column")

    if spot is None:
        if "underlying_price" not in contracts.columns:
            raise ValueError(
                "compute_dealer_gex: spot not provided and no 'underlying_price' column"
            )
        spot = float(contracts["underlying_price"].iloc[0])
    if not (spot > 0 and np.isfinite(spot)):
        raise ValueError(f"compute_dealer_gex: invalid spot={spot!r}")

    df = contracts.copy()

    # Normalise expiration → date.
    df["expiration"] = df["expiration"].apply(_as_date)
    df["dte"] = df["expiration"].apply(lambda d: (d - session_date).days)

    # Scope: DTE in [0, max_dte_days] and strike within band.
    lo = spot * (1.0 - cfg.strike_band_pct)
    hi = spot * (1.0 + cfg.strike_band_pct)
    in_scope = (
        (df["dte"] >= 0)
        & (df["dte"] <= cfg.max_dte_days)
        & (df["strike"] >= lo)
        & (df["strike"] <= hi)
    )
    scoped = df.loc[in_scope].copy()

    scoped["dealer_gex_$"] = _per_contract_dealer_gex(scoped, spot)

    gex_total = float(scoped["dealer_gex_$"].sum())
    gex_ex_0dte = float(scoped.loc[scoped["dte"] > 0, "dealer_gex_$"].sum())
    gex_call = float(scoped.loc[scoped["right"] == "CALL", "dealer_gex_$"].sum())
    gex_put = float(scoped.loc[scoped["right"] == "PUT", "dealer_gex_$"].sum())

    walls = (
        scoped.groupby("strike")["dealer_gex_$"]
        .sum()
        .abs()
        .sort_values(ascending=False)
        .head(top_walls)
    )
    top_walls_list = [(float(k), float(v)) for k, v in walls.items()]

    return DealerGEXResult(
        session_date=session_date,
        underlying=cfg.underlying,
        spot=spot,
        n_contracts_total=len(df),
        n_contracts_in_scope=len(scoped),
        gex_total=gex_total,
        gex_ex_0dte=gex_ex_0dte,
        gex_call=gex_call,
        gex_put=gex_put,
        top_gamma_walls=top_walls_list,
    )


# ---------------------------------------------------------------------------
# multi-session orchestration
# ---------------------------------------------------------------------------


def merge_greeks_oi(
    greeks: pd.DataFrame,
    oi: pd.DataFrame,
) -> pd.DataFrame:
    """Inner-merge Greeks and OI payloads on the contract key.

    Key: (symbol, expiration, strike, right). Renames ``open_interest`` to
    ``oi`` in the merged frame for compactness. Drops rows with non-finite
    gamma or zero/missing OI (they contribute nothing and bloat memory).
    """
    required_key = {"symbol", "expiration", "strike", "right"}
    for name, frame in (("greeks", greeks), ("oi", oi)):
        missing = required_key - set(frame.columns)
        if missing:
            raise ValueError(f"merge_greeks_oi: '{name}' missing key columns {sorted(missing)}")

    oi_slim = oi[[*list(required_key), "open_interest"]].rename(columns={"open_interest": "oi"})
    merged = greeks.merge(oi_slim, on=list(required_key), how="inner")
    merged = merged[merged["gamma"].apply(np.isfinite)]
    merged = merged[merged["oi"] > 0]
    return merged.reset_index(drop=True)


def compute_session_gex(
    client: ThetaClient,
    session_date: date,
    config: GEXPipelineConfig | None = None,
) -> DealerGEXResult:
    """End-to-end single-session fetch + compute.

    Pulls Greeks EOD and OI from the local Theta Terminal, merges them, and
    invokes :func:`compute_dealer_gex`. Any Theta error propagates; callers
    decide whether to retry.
    """
    cfg = config or GEXPipelineConfig()
    greeks = client.fetch_daily_greeks_eod(cfg.underlying, session_date)
    oi = client.fetch_daily_oi(cfg.underlying, session_date)
    merged = merge_greeks_oi(greeks, oi)
    return compute_dealer_gex(merged, session_date=session_date, config=cfg)


# ---------------------------------------------------------------------------
# per-session parquet cache
# ---------------------------------------------------------------------------

_CACHE_ROW_COLS = (
    "session_date",
    "underlying",
    "spot",
    "n_contracts_total",
    "n_contracts_in_scope",
    "gex_total",
    "gex_ex_0dte",
    "gex_call",
    "gex_put",
)


def _cache_subdir(cache_dir: Path, cfg: GEXPipelineConfig) -> Path:
    """Return a cache subdir keyed by (underlying, strike_band, max_dte).

    Different config values produce different GEX numbers, so they must not
    collide in the cache. Directory layout:

        {cache_dir}/{underlying}/{strike_band_pct}_{max_dte_days}/

    Example: ``data/optionsr/gex/daily/SPX/0.15_90/``.
    """
    key = f"{cfg.strike_band_pct:.4f}_{cfg.max_dte_days}"
    return cache_dir / cfg.underlying / key


def _cache_path(cache_dir: Path, cfg: GEXPipelineConfig, session: date) -> Path:
    """Path to the single-row parquet for one cached session."""
    return _cache_subdir(cache_dir, cfg) / f"{session.isoformat()}.parquet"


def _read_cached_session(
    cache_dir: Path, cfg: GEXPipelineConfig, session: date
) -> dict[str, float | int | str | date] | None:
    """Load a cached row if present; return None on miss or read failure."""
    path = _cache_path(cache_dir, cfg, session)
    if not path.exists():
        return None
    try:
        raw = pd.read_parquet(path).iloc[0].to_dict()
    except Exception as exc:  # pragma: no cover - defensive
        log.warning("GEX cache read failed for %s (%s); will refetch", path, exc)
        return None
    row: dict[str, float | int | str | date] = dict(raw)
    # Normalize session_date back to datetime.date (parquet may store Timestamp).
    sd = row.get("session_date")
    if isinstance(sd, pd.Timestamp):
        row["session_date"] = sd.date()
    elif isinstance(sd, str):
        row["session_date"] = date.fromisoformat(sd[:10])
    return row


def _write_cached_session(
    cache_dir: Path,
    cfg: GEXPipelineConfig,
    row: dict[str, float | int | str | date],
) -> None:
    """Persist a session row to the cache. Best-effort: log on failure."""
    sd = row["session_date"]
    assert isinstance(sd, date)
    path = _cache_path(cache_dir, cfg, sd)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_parquet(path, index=False)
    except Exception as exc:  # pragma: no cover - defensive
        log.warning("GEX cache write failed for %s: %s", path, exc)


def build_gex_series(
    client: ThetaClient,
    sessions: list[date],
    config: GEXPipelineConfig | None = None,
    cache_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Build a session-indexed GEX frame across ``sessions``.

    One row per session. Failures on individual sessions are logged and
    skipped; the caller can detect gaps via the returned index.

    Args:
        client: A connected :class:`ThetaClient` (used for cache misses only).
        sessions: Session dates to build GEX for.
        config: Filter/aggregation config. Defaults to
            :class:`GEXPipelineConfig`.
        cache_dir: If set, enables a per-session parquet cache under
            ``{cache_dir}/{underlying}/{band}_{dte}/{session}.parquet``.
            Hits are served from disk (no Theta call); misses call Theta
            and write-through. Recommended default:
            ``Path("data/optionsr/gex/daily")``.
    """
    cfg = config or GEXPipelineConfig()
    rows: list[dict[str, float | int | str | date]] = []
    cache_root: Path | None = Path(cache_dir) if cache_dir is not None else None
    n_hit = 0
    n_miss = 0
    for raw_session in sessions:
        s = _as_date(raw_session)  # tolerate pd.Timestamp inputs
        if cache_root is not None:
            cached = _read_cached_session(cache_root, cfg, s)
            if cached is not None:
                rows.append(cached)
                n_hit += 1
                continue
        try:
            result = compute_session_gex(client, s, cfg)
            row = result.to_row()
            rows.append(row)
            n_miss += 1
            if cache_root is not None:
                _write_cached_session(cache_root, cfg, row)
        except Exception as exc:
            log.warning("GEX compute failed for %s: %s", s.isoformat(), exc)
            continue
    if cache_root is not None:
        log.info(
            "GEX series cache: %d hits / %d misses across %d sessions",
            n_hit,
            n_miss,
            len(sessions),
        )
    if not rows:
        return pd.DataFrame(columns=list(_CACHE_ROW_COLS))
    df = pd.DataFrame(rows).sort_values("session_date").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# internal helpers
# ---------------------------------------------------------------------------


def _as_date(value: object) -> date:
    """Coerce a value to ``datetime.date``."""
    if isinstance(value, pd.Timestamp):
        result: date = value.date()
        return result
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value[:10])
    raise TypeError(f"Cannot coerce {value!r} (type {type(value).__name__}) to date")
