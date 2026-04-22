"""3-state Gaussian HMM regime classifier (§4 of RegimeAgent_Spec_v1.1).

Model
-----
- 3 hidden states with Normal (diagonal covariance) emissions.
- Observation vector: ``[log_ret, rv_20d_log]`` per session.
- Backend: ``pomegranate.hmm.DenseHMM`` + ``pomegranate.distributions.Normal``.
- Fit: Baum-Welch EM (``max_iter=100``, ``tol=1e-4`` by default), fixed seed.

Inference
---------
Two posterior flavours are supported — and they are **not** interchangeable:

``filtered_posterior(X)``
    ``P(state_t | obs_{1:t})`` — the forward-algorithm posterior. Uses only
    past and current observations. This is what live trading sees, and the
    ONLY thing backtests may consume (§4.3).

``smoothed_posterior(X)``
    ``P(state_t | obs_{1:T})`` — the forward-backward posterior. Uses future
    observations. Permitted for retrospective presentation and Gate-1 sanity
    checks; it must never feed a performance calculation.

Every returned DataFrame carries a ``label_type`` column equal to ``"filtered"``
or ``"smoothed"`` so downstream assertions can trip on misuse.

Semantic mapping
----------------
After fit, states are ranked by ``mu[rv_20d_log]`` and mapped to the
spec's semantic labels (§4.4):

- lowest vol state  -> ``LOW_VOL``
- middle state      -> ``MID_VOL``
- highest vol state -> ``HIGH_VOL_STRESS``

State alignment across refits (§4.2)
------------------------------------
When a new fit is produced, :func:`align_states_to` solves the minimum-cost
assignment between the new ``mu`` vectors and the prior fit's ``mu`` vectors.
Both the transition matrix and the distribution parameters are permuted so
the ``state_hmm`` integer is comparable across refits. Random-seed resets
still happen inside each EM run — alignment restores the labeling invariant
afterwards.

Reproducibility
---------------
``torch.manual_seed`` and ``numpy.random.seed`` are both reset on every
``RegimeHMM.fit`` call (default seed: 42, overridable via the constructor).
Two fits on identical data with identical seeds produce identical parameters
within numerical tolerance.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from pomegranate.distributions import Normal
from pomegranate.hmm import DenseHMM
from scipy.optimize import linear_sum_assignment

from optionsr.utils.logging import get_logger

log = get_logger(__name__)

OBS_COLS: tuple[str, str] = ("log_ret", "rv_20d_log")
"""Observation columns the HMM consumes. Spec §4.1."""

SEMANTIC_LABELS: tuple[str, str, str] = ("LOW_VOL", "MID_VOL", "HIGH_VOL_STRESS")
"""Labels ranked by ascending volatility. Spec §4.4."""

DEFAULT_SEED = 42


@dataclass(frozen=True)
class HMMSpec:
    """Training hyperparameters.

    ``obs_cols`` names (and orders) the observation columns the fitter
    consumes. Default is the 2-dim spec vector ``(log_ret, rv_20d_log)``.
    Pass :data:`OBS_COLS_WITH_GEX` (defined below) for the 3-dim GEX-augmented
    fit. Changing ``obs_cols`` is the ONLY way to change observation
    dimensionality; the fitter reads this to shape the emission distributions.
    """

    n_states: int = 3
    max_iter: int = 100
    tol: float = 1e-4
    seed: int = DEFAULT_SEED
    obs_cols: tuple[str, ...] = OBS_COLS


@dataclass
class FittedHMM:
    """Serializable container for a fitted HMM.

    Stores the raw parameters (start log-probs, transition log-probs,
    per-state means and variances) rather than the live pomegranate object.
    Reconstructs a ``DenseHMM`` on demand via :meth:`to_dense`. This keeps
    pickles portable across pomegranate minor versions.
    """

    means: np.ndarray  # (n_states, n_obs_dims)
    variances: np.ndarray  # (n_states, n_obs_dims), diagonal
    start_log_probs: np.ndarray  # (n_states,)
    log_transition: np.ndarray  # (n_states, n_states), log P(s_{t+1} | s_t)
    obs_cols: tuple[str, ...] = field(default_factory=lambda: OBS_COLS)
    seed: int = DEFAULT_SEED
    fit_summary: dict[str, float] = field(default_factory=dict)

    @property
    def n_states(self) -> int:
        return int(self.means.shape[0])

    @property
    def n_obs(self) -> int:
        return int(self.means.shape[1])

    def semantic_mapping(self) -> dict[int, str]:
        """Map hidden-state integer to semantic label by rv_20d_log rank.

        For the canonical k=3 case, returns the SEMANTIC_LABELS triple
        (LOW_VOL/MID_VOL/HIGH_VOL_STRESS). For other state counts (e.g.
        Gate 5 parameter stability tests k in {2,4}) we return synthetic
        rank-ordered labels ``VOL_RANK_{i}`` since the 3-label vocabulary
        no longer applies. The ordering invariant (ascending rv_20d_log)
        is preserved in all cases.
        """
        rv_idx = self.obs_cols.index("rv_20d_log")
        order = np.argsort(self.means[:, rv_idx])  # low -> high vol
        if self.n_states == len(SEMANTIC_LABELS):
            return {int(state): SEMANTIC_LABELS[rank] for rank, state in enumerate(order)}
        return {int(state): f"VOL_RANK_{rank}" for rank, state in enumerate(order)}

    def to_dense(self) -> DenseHMM:
        """Reconstruct a live pomegranate DenseHMM from the stored parameters."""
        dists = []
        for k in range(self.n_states):
            d = Normal(
                means=torch.tensor(self.means[k], dtype=torch.float32),
                covs=torch.tensor(self.variances[k], dtype=torch.float32),
                covariance_type="diag",
            )
            dists.append(d)
        model = DenseHMM(
            dists,
            edges=torch.tensor(np.exp(self.log_transition), dtype=torch.float32),
            starts=torch.tensor(np.exp(self.start_log_probs), dtype=torch.float32),
            verbose=False,
        )
        return model

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> FittedHMM:
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"expected FittedHMM at {path}, got {type(obj).__name__}")
        return obj


class RegimeHMM:
    """Training + inference wrapper around pomegranate's DenseHMM.

    Examples
    --------
    >>> rh = RegimeHMM()
    >>> fitted = rh.fit(X)              # X: (T, 2) ndarray or frame with OBS_COLS
    >>> post = rh.filtered_posterior(X, fitted)   # filtered posterior dataframe
    """

    def __init__(self, spec: HMMSpec | None = None) -> None:
        self.spec = spec or HMMSpec()

    # ---------- fit ----------

    def fit(self, x: pd.DataFrame | np.ndarray) -> FittedHMM:
        """Fit the HMM via Baum-Welch EM. Seed is reset on every call."""
        arr = self._coerce(x)

        torch.manual_seed(self.spec.seed)
        np.random.seed(self.spec.seed)

        dists = [Normal(covariance_type="diag") for _ in range(self.spec.n_states)]
        model = DenseHMM(
            dists,
            verbose=False,
            max_iter=self.spec.max_iter,
            tol=self.spec.tol,
            init="first-k",
            random_state=self.spec.seed,
        )
        t = torch.tensor(arr, dtype=torch.float32)
        model.fit([t])

        means = np.stack([d.means.detach().numpy() for d in model.distributions])
        variances = np.stack([d.covs.detach().numpy() for d in model.distributions])
        log_transition = model.edges.detach().numpy()  # edges = log probs
        start_log_probs = model.starts.detach().numpy()  # starts = log probs

        # Pomegranate stores transitions/starts already in log-space; exp first
        # only if the values are clearly in prob-space. We detect by checking
        # max: log-probs are <= 0.
        if log_transition.max() > 1e-6:
            log_transition = np.log(np.clip(log_transition, 1e-12, None))
        if start_log_probs.max() > 1e-6:
            start_log_probs = np.log(np.clip(start_log_probs, 1e-12, None))

        fitted = FittedHMM(
            means=means,
            variances=variances,
            start_log_probs=start_log_probs,
            log_transition=log_transition,
            obs_cols=tuple(self.spec.obs_cols),
            seed=self.spec.seed,
            fit_summary={
                "n_obs": float(arr.shape[0]),
                "n_iter_max": float(self.spec.max_iter),
            },
        )
        diag = np.exp(np.diag(fitted.log_transition))
        log.info(
            "hmm.fit.done",
            n_states=self.spec.n_states,
            n_obs=arr.shape[0],
            stay_probs=[round(float(p), 4) for p in diag.tolist()],
            semantic=fitted.semantic_mapping(),
        )
        return fitted

    # ---------- inference ----------

    def filtered_posterior(self, x: pd.DataFrame | np.ndarray, fitted: FittedHMM) -> pd.DataFrame:
        """P(state_t | obs_{1:t}) via the forward algorithm. Spec §4.3."""
        return self._posterior(x, fitted, mode="filtered")

    def smoothed_posterior(self, x: pd.DataFrame | np.ndarray, fitted: FittedHMM) -> pd.DataFrame:
        """P(state_t | obs_{1:T}) via forward-backward. RETROSPECTIVE ONLY."""
        return self._posterior(x, fitted, mode="smoothed")

    def _posterior(
        self,
        x: pd.DataFrame | np.ndarray,
        fitted: FittedHMM,
        mode: Literal["filtered", "smoothed"],
    ) -> pd.DataFrame:
        arr = self._coerce(x)
        t = torch.tensor(arr, dtype=torch.float32).unsqueeze(0)  # (1, T, D)
        model = fitted.to_dense()
        with torch.no_grad():
            if mode == "filtered":
                log_alpha = model.forward(t)  # (1, T, K), log-space
                probs = torch.softmax(log_alpha, dim=-1)
            else:
                probs = model.predict_proba(t)  # (1, T, K), prob-space
        probs_np = probs.squeeze(0).numpy()

        semantic = fitted.semantic_mapping()
        prob_cols = [f"p_state_{k}" for k in range(fitted.n_states)]
        df = pd.DataFrame(probs_np, columns=prob_cols)
        df["state_hmm"] = np.argmax(probs_np, axis=1)
        df["state_semantic"] = df["state_hmm"].map(semantic)
        df["confidence"] = probs_np.max(axis=1)
        df["label_type"] = mode

        if isinstance(x, pd.DataFrame):
            df.index = x.index
        return df

    # ---------- helpers ----------

    def _coerce(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Accept a frame with ``spec.obs_cols`` or a 2D ndarray; return float32.

        Observation dimensionality is driven by ``self.spec.obs_cols`` (default
        :data:`OBS_COLS`). Passing a DataFrame selects those columns in order;
        passing an ndarray requires the matching column count.
        """
        cols = tuple(self.spec.obs_cols)
        if isinstance(x, pd.DataFrame):
            missing = [c for c in cols if c not in x.columns]
            if missing:
                raise ValueError(f"frame missing HMM observation columns: {missing}")
            arr = x[list(cols)].to_numpy(dtype=np.float32)
        else:
            arr = np.asarray(x, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != len(cols):
            raise ValueError(f"HMM observation array must be (T, {len(cols)}); got {arr.shape}")
        if not np.isfinite(arr).all():
            n_bad = int((~np.isfinite(arr)).sum())
            raise ValueError(f"HMM observations contain {n_bad} non-finite values")
        return np.asarray(arr, dtype=np.float32)


# --- state alignment across refits (§4.2) ---


def align_states_to(new: FittedHMM, reference: FittedHMM) -> tuple[FittedHMM, np.ndarray]:
    """Permute ``new``'s state indices to match ``reference`` by ``mu`` distance.

    Solves the minimum-cost assignment on pairwise ``||mu_new[i] - mu_ref[j]||``
    and permutes emission parameters, start log-probs, and transition
    log-probs. Returns the aligned FittedHMM and the permutation array
    ``perm`` such that ``new_aligned.means[i] == new.means[perm[i]]``.
    """
    if new.n_states != reference.n_states:
        raise ValueError("state count differs between fits; cannot align")
    d = np.linalg.norm(
        new.means[:, None, :] - reference.means[None, :, :], axis=-1
    )  # (new_i, ref_j)
    # Hungarian assignment: minimize sum of distances where row=new, col=ref
    row_ind, col_ind = linear_sum_assignment(d)
    # We want perm so that new_aligned = new[perm] aligns column order with reference
    perm = np.empty(new.n_states, dtype=int)
    for r, c in zip(row_ind, col_ind, strict=True):
        perm[c] = r
    aligned = FittedHMM(
        means=new.means[perm],
        variances=new.variances[perm],
        start_log_probs=new.start_log_probs[perm],
        log_transition=new.log_transition[np.ix_(perm, perm)],
        obs_cols=new.obs_cols,
        seed=new.seed,
        fit_summary={**new.fit_summary, "aligned_to_prior": 1.0},
    )
    return aligned, perm


# --- observation frame builder ---


# Column name for the z-scored GEX observation channel (3-dim HMM).
GEX_OBS_COL: str = "gex_ex_0dte_z"
# Default 3-dim obs_cols for GEX-augmented fits.
OBS_COLS_WITH_GEX: tuple[str, str, str] = ("log_ret", "rv_20d_log", GEX_OBS_COL)


GEX_Z_WINDOW_DEFAULT: int = 252
"""Rolling-window size for the GEX z-score.

Set to 252 (one trading year) by default. This is *point-in-time*: the z-score
at row ``t`` only depends on rows ``[t-251, t]``. Setting this to ``None``
falls back to full-window mean/std, which is a look-ahead violation (the
fit sees future mean/variance at every row) and should only be used for
experimental comparisons. See ``docs/d009_audit.md`` for the rationale —
full-window z-scoring was the root cause of the original Gate D failure on
the 2018-2024 training pool.
"""


def build_observation_frame(
    features: pd.DataFrame,
    *,
    include_gex: bool = False,
    gex_source_col: str = "gex_ex_0dte",
    gex_z_window: int | None = GEX_Z_WINDOW_DEFAULT,
    gex_winsor_q: float | None = 0.005,
) -> pd.DataFrame:
    """Derive HMM observation columns from a feature frame.

    Required input columns: ``spy_close``, ``spy_rv_20d``. The observation
    vector is ``[log_ret, rv_20d_log]`` per §4.1, optionally extended with a
    z-scored GEX channel when ``include_gex=True``.

    ``log_ret = ln(spy_close_T / spy_close_{T-1})`` — the first row becomes
    NaN and is dropped. ``rv_20d_log = ln(max(spy_rv_20d, 1e-8))``.

    When ``include_gex=True``, ``features`` must also carry ``gex_source_col``
    (default ``gex_ex_0dte``). The GEX channel is optionally winsorized and
    then z-scored (mean 0, std 1) to put it on a scale comparable to
    ``log_ret`` and ``rv_20d_log``.

    ``gex_z_window``
        Rolling window size in trading sessions for the GEX mean/std used
        in the z-score. Default is ``GEX_Z_WINDOW_DEFAULT`` (252 ≈ one
        trading year). Setting this to ``None`` uses the full-window mean
        and std — this is a look-ahead violation and is only provided for
        historical comparisons and experiments; live inference, fitting,
        and all CI gates should use a finite rolling window. ``None`` will
        *not* silently be allowed in Gate 1 (one-bar-lookahead).

    ``gex_winsor_q``
        Symmetric quantile for winsorization **before** z-scoring. Default
        0.005 clips the bottom/top 0.5% of GEX values to the 0.5th/99.5th
        percentile respectively. This guards against single-session Theta
        data glitches (occasional absurd gamma values on illiquid contracts)
        without meaningfully distorting the regime signal. Set to None to
        disable. Winsorization is applied to the raw GEX series before the
        mean/std are computed, so a single glitch does not contaminate the
        standardized channel.

    Rows where any observation column is NaN are dropped. For
    ``include_gex=True`` with a rolling window, the first ``gex_z_window``
    sessions after the earliest GEX data are dropped (insufficient history).
    """
    for col in ("spy_close", "spy_rv_20d"):
        if col not in features.columns:
            raise ValueError(f"build_observation_frame requires '{col}'")
    out = pd.DataFrame(index=features.index)
    out["log_ret"] = np.log(features["spy_close"]).diff()
    out["rv_20d_log"] = np.log(features["spy_rv_20d"].clip(lower=1e-8))
    if include_gex:
        if gex_source_col not in features.columns:
            raise ValueError(
                f"build_observation_frame(include_gex=True) requires '{gex_source_col}' column"
            )
        gex = pd.to_numeric(features[gex_source_col], errors="coerce")
        if gex_winsor_q is not None:
            if not (0.0 <= gex_winsor_q < 0.5):
                raise ValueError(f"gex_winsor_q must be in [0, 0.5); got {gex_winsor_q}")
            if gex_winsor_q > 0.0:
                lo = gex.quantile(gex_winsor_q)
                hi = gex.quantile(1.0 - gex_winsor_q)
                gex = gex.clip(lower=lo, upper=hi)
        if gex_z_window is None:
            mu = gex.mean()
            sigma = gex.std(ddof=0)
        else:
            mu = gex.rolling(gex_z_window, min_periods=gex_z_window).mean()
            sigma = gex.rolling(gex_z_window, min_periods=gex_z_window).std(ddof=0)
        sigma_safe = sigma.replace(0.0, np.nan) if isinstance(sigma, pd.Series) else sigma
        out[GEX_OBS_COL] = (gex - mu) / sigma_safe
    out = out.dropna()
    return out
