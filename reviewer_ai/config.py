"""Configuration loader: reads .env and provides central constants for the review pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# Load .env from project root (one level above reviewer_ai/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_env_file(path: Path) -> None:
    """Load a ``.env`` file, letting it override stale shell variables.

    A shell that still exports ``LLM_PROVIDER`` from an earlier run would
    otherwise silently win, making edits to ``.env`` appear to do nothing.
    """
    if path.is_file():
        load_dotenv(path, override=True)


_load_env_file(_PROJECT_ROOT / ".env")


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
    LLM_PROVIDER: Literal["openai", "anthropic", "google", "openai_compatible"] = _get_choice(
        "LLM_PROVIDER",
        ["openai", "anthropic", "google", "openai_compatible"],
        "openai",
    )
    # Model IDs change over time and differ by provider; require explicit
    # configuration rather than silently selecting a stale default.
    LLM_MODEL: str = _get("LLM_MODEL", "")

    # --- Embeddings ---
    EMBEDDING_PROVIDER: Literal[
        "openai", "anthropic", "google", "openai_compatible"
    ] = _get_choice(
        "EMBEDDING_PROVIDER",
        ["openai", "anthropic", "google", "openai_compatible"],
        "openai",
    )
    EMBEDDING_MODEL: str = _get("EMBEDDING_MODEL", "")

    # --- LLM response cache ---
    # Off by default (tests / offline runs); the CLI turns it on unless
    # `--no-cache` is passed.
    LLM_CACHE: bool = _get_bool("LLM_CACHE", False)
    LLM_CACHE_DIR: str = _get("LLM_CACHE_DIR", ".llm_cache")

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