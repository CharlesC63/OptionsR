"""Runtime settings. Credentials come from env (local dev) or AWS Secrets Manager (prod).

Design note: we never read a secret value into a long-lived attribute on an
object that might be logged or pickled. Secrets are fetched lazily per call
and returned as `pydantic.SecretStr` — accidental print logs `**********`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Top-level runtime settings, populated from .env (dev) or env (prod)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Credentials (local dev path) ---
    polygon_api_key: SecretStr = Field(default=SecretStr(""))
    unusual_whales_api_key: SecretStr = Field(default=SecretStr(""))

    # --- Paths ---
    optionsr_data_dir: Path = Field(default=Path("~/data/optionsr").expanduser())

    # --- Secrets backend ---
    optionsr_secrets_backend: Literal["env", "aws"] = Field(default="env")

    # --- IBKR (placeholder) ---
    ibkr_paper_port: int = 7497
    ibkr_live_port: int = 7496

    def data_dir(self) -> Path:
        """Create and return the local data cache directory."""
        path = self.optionsr_data_dir.expanduser()
        path.mkdir(parents=True, exist_ok=True)
        return path


_SETTINGS: Settings | None = None


def get_settings() -> Settings:
    """Singleton accessor. Importing modules should call this, not construct Settings."""
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = Settings()
    return _SETTINGS
