"""Configuration loader: reads .env and provides central constants for the review pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# Load .env from project root (one level above reviewer_ai/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")


def _get(key: str, default: str | None = None) -> str:
    """Read an env var, returning default if not set."""
    val = os.getenv(key, default)
    return val if val is not None else ""


def _get_bool(key: str, default: bool = False) -> bool:
    val = os.getenv(key, str(default)).strip().lower()
    return val in {"1", "true", "yes", "y", "on"}


def _get_choice(key: str, choices: list[str], default: str) -> str:
    val = _get(key, default)
    if val not in choices:
        return default
    return val


class Settings:
    """Runtime settings loaded from environment variables."""

    # --- LLM ---
    LLM_PROVIDER: Literal["openai", "anthropic", "google"] = _get_choice(
        "LLM_PROVIDER", ["openai", "anthropic", "google"], "openai"
    )
    # Set default model based on provider
    if LLM_PROVIDER == "openai":
        LLM_MODEL: str = _get("LLM_MODEL", "gpt-3.5-turbo")
    elif LLM_PROVIDER == "anthropic":
        LLM_MODEL: str = _get("LLM_MODEL", "claude-3-haiku-20240307")
    elif LLM_PROVIDER == "google":
        LLM_MODEL: str = _get("LLM_MODEL", "gemini-1.5-flash")

    # --- Embeddings ---
    EMBEDDING_PROVIDER: Literal["openai", "anthropic", "google"] = _get_choice(
        "EMBEDDING_PROVIDER", ["openai", "anthropic", "google"], "openai"
    )
    EMBEDDING_MODEL: str = _get("EMBEDDING_MODEL", "text-embedding-3-small")

    # --- Paths ---
    PAPERS_DIR: str = _get("PAPERS_DIR", "AI_Robotix_Hackathon_Papers")
    OUTPUT_DIR: str = _get("OUTPUT_DIR", "outputs")
    DOSSIER_DIR: str = _get("DOSSIER_DIR", "outputs/dossiers")
    SUMMARY_DIR: str = _get("SUMMARY_DIR", "outputs/summary")
    LOGS_DIR: str = _get("LOGS_DIR", "outputs/logs")

    # --- Sandbox ---
    SANDBOX_TIMEOUT: int = int(_get("SANDBOX_TIMEOUT", "30"))
    SANDBOX_WORK_DIR: str = _get("SANDBOX_WORK_DIR", "/tmp/ai_reviewer_sandbox")

    # --- Logging ---
    LOG_LEVEL: str = _get("LOG_LEVEL", "INFO")

    # Derived paths (Path objects)
    @property
    def papers_path(self) -> Path:
        return Path(_get("PAPERS_DIR", "AI_Robotix_Hackathon_Papers")).resolve()

    @property
    def output_path(self) -> Path:
        return Path(self.OUTPUT_DIR).resolve()

    @property
    def dossier_path(self) -> Path:
        return Path(self.DOSSIER_DIR).resolve()

    @property
    def summary_path(self) -> Path:
        return Path(self.SUMMARY_DIR).resolve()

    @property
    def logs_path(self) -> Path:
        return Path(self.LOGS_DIR).resolve()


# Singleton instance
settings = Settings()