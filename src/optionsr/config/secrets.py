"""Credential access abstraction.

v0 reads from .env. Prod will read from AWS Secrets Manager at the same paths
documented in the OptionsR Redesign Plan (optionsr/polygon, optionsr/unusual-whales, etc.).

Usage:
    from optionsr.config.secrets import get_secret

    key = get_secret("polygon")

Never store the returned value in a module-level variable. Fetch per-call.
"""

from __future__ import annotations

from typing import Literal

from optionsr.config.settings import get_settings

SecretName = Literal["polygon", "unusual_whales", "ibkr_paper", "ibkr_live"]


def get_secret(name: SecretName) -> str:
    """Resolve a secret by logical name.

    Local dev: maps to a `Settings` field. Prod (`backend == 'aws'`): reads
    from Secrets Manager at `optionsr/{name}` — not implemented in v0 (fails
    loudly if selected).
    """
    s = get_settings()

    if s.optionsr_secrets_backend == "aws":
        raise NotImplementedError(
            "AWS Secrets Manager backend not yet implemented. Ship this with EC2 deploy."
        )

    mapping: dict[str, str] = {
        "polygon": s.polygon_api_key.get_secret_value(),
        "unusual_whales": s.unusual_whales_api_key.get_secret_value(),
    }

    if name not in mapping:
        raise KeyError(f"Unknown secret: {name}. IBKR creds not needed in v0.")

    value = mapping[name]
    if not value:
        raise RuntimeError(f"Secret '{name}' is empty. Populate {name.upper()}_API_KEY in .env.")
    return value
