"""Risk Agent — regime-aware sizing primitives (§6 / spec §9.2).

The Risk Agent consumes the canonical regime-label frame produced by
`optionsr.regime.labeling` and emits a sizing scalar in [0, 1.5+]. v0 ships
only the deterministic `§9.2` core: `scalar = semantic_scalar * confidence_scalar`.

ZNTH-overlay predicates (§9.5) and empirically re-derived semantic multipliers
(spec §0 line 12) are deferred per D-007.
"""

from optionsr.risk.scalar import (
    DEFAULT_SEMANTIC_SCALAR,
    RiskScalarSpec,
    apply_scalar,
    compute_confidence_scalar,
    compute_scalar,
)

__all__ = [
    "DEFAULT_SEMANTIC_SCALAR",
    "RiskScalarSpec",
    "apply_scalar",
    "compute_confidence_scalar",
    "compute_scalar",
]
