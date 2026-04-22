"""Monthly HMM refit loop with persistence + version manifest (spec \u00a74.2 + \u00a710).

Spec requirements this module implements:

- \u00a74.2: refit cadence = monthly (first trading day of month).
- \u00a74.2: persistence prior off; fit rediscovers transition matrix; CI gate
  (in :mod:`optionsr.regime.gates`) asserts diag(A) >= 0.95 per state.
- \u00a74.2: state alignment across refits is Hungarian-assigned on emission
  means; :func:`optionsr.regime.hmm.align_states_to` does the per-fit math.
- \u00a74.2: model_version bumps on refit (YYYYMMDD_HMM<k>DIM<d> style).
- \u00a710: version metadata records the permutation so historical
  ``state_hmm`` indices remain comparable.
- \u00a77.9: a failed refit doesn't bump ``model_version`` \u2014 the prior
  version continues in production and we raise (CI/PAGER can handle).

On-disk layout produced by this module::

    data/optionsr/models/hmm/
    manifest.json                 # rolling log of all refits
    {version}/
        fitted.pkl             # FittedHMM pickle
        metadata.json          # per-fit metadata (train window, stay probs, ...)

No networking. Pure filesystem + compute.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from optionsr.regime.gates import stay_prob_report
from optionsr.regime.hmm import OBS_COLS, FittedHMM, HMMSpec, RegimeHMM, align_states_to

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MANIFEST_FILENAME = "manifest.json"
FITTED_FILENAME = "fitted.pkl"
METADATA_FILENAME = "metadata.json"

DEFAULT_ROLLING_YEARS: int = 5
"""\u00a74.2: rolling 5-year in-sample window (~1260 trading days)."""


# ---------------------------------------------------------------------------
# Schedule generator
# ---------------------------------------------------------------------------


def refit_schedule(
    start: date,
    end: date,
    trading_calendar: pd.DatetimeIndex | list[date],
) -> list[date]:
    """First trading day of each month between ``start`` and ``end`` inclusive.

    Parameters
    ----------
    start, end
        Window bounds (inclusive).
    trading_calendar
        Sequence of valid trading sessions. Months without any trading day
        in range are silently skipped (e.g. a month entirely before ``start``).

    Returns
    -------
    list[date]
        Sorted, unique list of session dates \u2014 one per month with a
        trading day in ``[start, end]``.
    """
    if end < start:
        raise ValueError(f"end {end} precedes start {start}")
    if isinstance(trading_calendar, pd.DatetimeIndex):
        cal = [ts.date() for ts in trading_calendar]
    else:
        cal = list(trading_calendar)
    in_range = [d for d in cal if start <= d <= end]
    if not in_range:
        return []
    seen_months: set[tuple[int, int]] = set()
    out: list[date] = []
    for d in sorted(in_range):
        key = (d.year, d.month)
        if key in seen_months:
            continue
        seen_months.add(key)
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# Version naming
# ---------------------------------------------------------------------------


def build_version(fit_date: date, n_states: int, n_obs: int) -> str:
    """Version string: ``YYYYMMDD_HMM{K}_OBS{D}``.

    Examples: ``20260401_HMM3_OBS2``, ``20260401_HMM3_OBS3``.
    """
    return f"{fit_date.strftime('%Y%m%d')}_HMM{n_states}_OBS{n_obs}"


# ---------------------------------------------------------------------------
# Metadata types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RefitEntry:
    """One refit event's metadata (on disk as ``metadata.json``)."""

    version: str
    fit_date: date
    train_start: date
    train_end: date
    n_states: int
    obs_cols: tuple[str, ...]
    seed: int
    n_train_rows: int
    stay_probs: tuple[float, ...]
    permutation_from_prior: tuple[int, ...] | None
    prior_version: str | None
    fitted_path: str  # relative to manifest dir
    created_at: str  # ISO-8601 UTC
    gates_passed: dict[str, bool] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "fit_date": self.fit_date.isoformat(),
            "train_start": self.train_start.isoformat(),
            "train_end": self.train_end.isoformat(),
            "n_states": self.n_states,
            "obs_cols": list(self.obs_cols),
            "seed": self.seed,
            "n_train_rows": self.n_train_rows,
            "stay_probs": list(self.stay_probs),
            "permutation_from_prior": (
                list(self.permutation_from_prior)
                if self.permutation_from_prior is not None
                else None
            ),
            "prior_version": self.prior_version,
            "fitted_path": self.fitted_path,
            "created_at": self.created_at,
            "gates_passed": dict(self.gates_passed),
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> RefitEntry:
        return cls(
            version=d["version"],
            fit_date=date.fromisoformat(d["fit_date"]),
            train_start=date.fromisoformat(d["train_start"]),
            train_end=date.fromisoformat(d["train_end"]),
            n_states=int(d["n_states"]),
            obs_cols=tuple(d["obs_cols"]),
            seed=int(d["seed"]),
            n_train_rows=int(d["n_train_rows"]),
            stay_probs=tuple(d["stay_probs"]),
            permutation_from_prior=(
                tuple(d["permutation_from_prior"])
                if d.get("permutation_from_prior") is not None
                else None
            ),
            prior_version=d.get("prior_version"),
            fitted_path=d["fitted_path"],
            created_at=d["created_at"],
            gates_passed=dict(d.get("gates_passed", {})),
        )


@dataclass
class RefitManifest:
    """Full manifest = ordered list of :class:`RefitEntry`.

    Persisted to ``{manifest_dir}/manifest.json``.
    """

    entries: list[RefitEntry] = field(default_factory=list)

    @property
    def latest(self) -> RefitEntry | None:
        return self.entries[-1] if self.entries else None

    def append(self, entry: RefitEntry) -> None:
        self.entries.append(entry)

    def to_json(self) -> dict[str, Any]:
        return {"entries": [e.to_json() for e in self.entries]}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> RefitManifest:
        return cls(entries=[RefitEntry.from_json(e) for e in d.get("entries", [])])


# ---------------------------------------------------------------------------
# Manifest I/O
# ---------------------------------------------------------------------------


def load_manifest(manifest_dir: Path) -> RefitManifest:
    """Load the manifest from ``{manifest_dir}/manifest.json`` (empty if missing)."""
    path = Path(manifest_dir) / MANIFEST_FILENAME
    if not path.exists():
        return RefitManifest()
    with path.open() as f:
        return RefitManifest.from_json(json.load(f))


def save_manifest(manifest: RefitManifest, manifest_dir: Path) -> Path:
    """Atomic-ish write: tmp file then rename."""
    manifest_dir = Path(manifest_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    path = manifest_dir / MANIFEST_FILENAME
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w") as f:
        json.dump(manifest.to_json(), f, indent=2, sort_keys=True)
    tmp.replace(path)
    return path


# ---------------------------------------------------------------------------
# Refit driver
# ---------------------------------------------------------------------------


def _slice_training_window(
    obs: pd.DataFrame,
    *,
    fit_date: date,
    rolling_years: int,
) -> pd.DataFrame:
    """Take the last ``rolling_years`` years of ``obs`` ending on ``fit_date``.

    If the frame doesn't have that much history, returns everything up to
    ``fit_date``.
    """
    if not isinstance(obs.index, pd.DatetimeIndex):
        raise TypeError(
            f"obs must have a DatetimeIndex; got {type(obs.index).__name__}. Convert first."
        )
    fit_ts = pd.Timestamp(fit_date)
    start_ts = fit_ts - pd.DateOffset(years=rolling_years)
    window = obs.loc[(obs.index >= start_ts) & (obs.index <= fit_ts)]
    if len(window) == 0:
        raise ValueError(f"no observations in window [{start_ts.date()}, {fit_date}]")
    return window


def refit_and_persist(
    obs: pd.DataFrame,
    *,
    fit_date: date,
    manifest_dir: Path,
    spec: HMMSpec | None = None,
    rolling_years: int = DEFAULT_ROLLING_YEARS,
    enforce_stay_prob_floor: bool = True,
    stay_prob_floor: float = 0.95,
) -> RefitEntry:
    """Fit an HMM on the rolling window ending ``fit_date``, persist, and
    append to the manifest.

    Spec \u00a77.9: if a gate fails, model_version does *not* bump. We implement
    this by raising :class:`optionsr.regime.gates.GateFailure` *before* any
    filesystem write: no pickle, no manifest entry.

    Parameters
    ----------
    obs
        Full observation frame with a ``DatetimeIndex`` and the HMM's
        ``spec.obs_cols``. The caller is responsible for point-in-time
        hygiene \u2014 rows at index T should only use data available by
        close(T).
    fit_date
        Session date whose window is fit. Used for versioning and window
        slicing.
    manifest_dir
        Root of the on-disk model store.
    spec
        HMM spec. Default :class:`HMMSpec` (3-state, 2-D obs).
    rolling_years
        Training window length. Default 5 per spec \u00a74.2.
    enforce_stay_prob_floor
        If True (default), raise :class:`GateFailure` when any state's
        stay probability is below ``stay_prob_floor``.

    Returns
    -------
    RefitEntry
        The freshly persisted entry. Manifest has already been updated on
        disk before return.
    """
    manifest_dir = Path(manifest_dir)
    spec = spec or HMMSpec()
    manifest = load_manifest(manifest_dir)
    prior = manifest.latest

    # 1. Slice training window
    window = _slice_training_window(obs, fit_date=fit_date, rolling_years=rolling_years)
    train_start = window.index[0].date()
    train_end = window.index[-1].date()

    # 2. Fit
    rh = RegimeHMM(spec=spec)
    fitted = rh.fit(window)

    # 3. Align to prior if shapes match
    perm: tuple[int, ...] | None = None
    prior_version: str | None = None
    if (
        prior is not None
        and prior.n_states == spec.n_states
        and tuple(prior.obs_cols) == tuple(spec.obs_cols)
    ):
        prior_fitted = _load_fitted_from_entry(manifest_dir, prior)
        aligned, perm_arr = align_states_to(fitted, prior_fitted)
        fitted = aligned
        perm = tuple(int(x) for x in perm_arr.tolist())
        prior_version = prior.version
    elif prior is not None:
        log.warning(
            "refit: prior (%s, k=%d, obs=%s) incompatible with new spec "
            "(k=%d, obs=%s); alignment skipped",
            prior.version,
            prior.n_states,
            prior.obs_cols,
            spec.n_states,
            spec.obs_cols,
        )

    # 4. Enforce stay-prob floor BEFORE any write (spec \u00a77.9 semantics)
    stay_rep = stay_prob_report(fitted, floor=stay_prob_floor)
    gates_passed = {"stay_prob_floor": bool(stay_rep["passed"])}
    if enforce_stay_prob_floor and not stay_rep["passed"]:
        from optionsr.regime.gates import GateFailure

        raise GateFailure(gate_name="refit.stay_prob_floor", report=stay_rep)

    # 5. Compute version + paths
    version = build_version(fit_date, spec.n_states, len(spec.obs_cols))
    version_dir = manifest_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)
    fitted_path = version_dir / FITTED_FILENAME
    fitted.save(fitted_path)

    # 6. Build + persist entry
    entry = RefitEntry(
        version=version,
        fit_date=fit_date,
        train_start=train_start,
        train_end=train_end,
        n_states=spec.n_states,
        obs_cols=tuple(spec.obs_cols),
        seed=spec.seed,
        n_train_rows=len(window),
        stay_probs=tuple(float(p) for p in stay_rep["metrics"]["stay_probs"]),
        permutation_from_prior=perm,
        prior_version=prior_version,
        fitted_path=str(fitted_path.relative_to(manifest_dir)),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        gates_passed=gates_passed,
    )
    # Write per-version metadata too
    with (version_dir / METADATA_FILENAME).open("w") as f:
        json.dump(entry.to_json(), f, indent=2, sort_keys=True)

    manifest.append(entry)
    save_manifest(manifest, manifest_dir)
    log.info(
        "refit: version=%s train=[%s, %s] rows=%d stays=%s perm=%s",
        version,
        train_start,
        train_end,
        len(window),
        stay_rep["metrics"]["stay_probs"],
        perm,
    )
    return entry


def _load_fitted_from_entry(manifest_dir: Path, entry: RefitEntry) -> FittedHMM:
    path = Path(manifest_dir) / entry.fitted_path
    return FittedHMM.load(path)


def load_fitted_version(manifest_dir: Path, version: str) -> FittedHMM:
    """Public helper: load a specific persisted version by name."""
    manifest_dir = Path(manifest_dir)
    version_dir = manifest_dir / version
    return FittedHMM.load(version_dir / FITTED_FILENAME)


# ---------------------------------------------------------------------------
# Batch driver: run the full schedule
# ---------------------------------------------------------------------------


def run_refit_schedule(
    obs: pd.DataFrame,
    *,
    start: date,
    end: date,
    trading_calendar: pd.DatetimeIndex,
    manifest_dir: Path,
    spec: HMMSpec | None = None,
    rolling_years: int = DEFAULT_ROLLING_YEARS,
    on_failure: Literal["raise", "skip"] = "raise",
) -> RefitManifest:
    """Run :func:`refit_and_persist` on every scheduled fit date.

    Parameters
    ----------
    obs
        Full observation frame (DatetimeIndex).
    start, end
        Schedule bounds. Every first trading day of month in this range is
        a refit date.
    trading_calendar
        Full valid session calendar (for the schedule generator).
    manifest_dir
        Model store root.
    spec
        HMM spec. Default :class:`HMMSpec`.
    rolling_years
        Training window length.
    on_failure
        ``"raise"``: re-raise any :class:`GateFailure` or other exception
        (the manifest keeps whatever was persisted before the failure).
        ``"skip"``: log and continue; no manifest entry for the failed
        fit date (spec \u00a77.9).
    """
    dates = refit_schedule(start, end, trading_calendar)
    for fit_date in dates:
        try:
            refit_and_persist(
                obs,
                fit_date=fit_date,
                manifest_dir=manifest_dir,
                spec=spec,
                rolling_years=rolling_years,
            )
        except Exception as exc:
            if on_failure == "raise":
                raise
            log.warning("refit skip: fit_date=%s reason=%s", fit_date, exc)
            continue
    return load_manifest(manifest_dir)


__all__ = [
    "DEFAULT_ROLLING_YEARS",
    "FITTED_FILENAME",
    "MANIFEST_FILENAME",
    "METADATA_FILENAME",
    "OBS_COLS",
    "RefitEntry",
    "RefitManifest",
    "build_version",
    "load_fitted_version",
    "load_manifest",
    "refit_and_persist",
    "refit_schedule",
    "run_refit_schedule",
    "save_manifest",
]

# Reexport so `HMMSpec` users importing from this module work too
_ = HMMSpec  # keep import for typing re-export
