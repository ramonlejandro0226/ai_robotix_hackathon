"""Tests for the local / OpenAI-compatible provider adapter.

No network calls: every SDK client is mocked.  The provider must work with
Ollama (``http://localhost:11434/v1``) and any other OpenAI-compatible
endpoint (LM Studio, Groq, OpenRouter) configured through ``.env``.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import reviewer_ai.llm.provider as provider_module
from reviewer_ai.llm.provider import chat_completion, get_embedding


def _chat_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )


def _clean_env(monkeypatch) -> None:
    for key in (
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "EMBEDDING_BASE_URL",
        "EMBEDDING_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)


def test_chat_uses_ollama_default_endpoint(monkeypatch) -> None:
    _clean_env(monkeypatch)
    client = MagicMock()
    client.chat.completions.create.return_value = _chat_response("answer")

    with patch(
        "reviewer_ai.llm.provider.openai.OpenAI", return_value=client
    ) as factory:
        result = chat_completion(
            "openai_compatible",
            "qwen2.5:7b",
            [{"role": "user", "content": "question"}],
            max_tokens=50,
        )

    assert result == "answer"
    factory.assert_called_once_with(
        base_url="http://localhost:11434/v1",
        api_key="ollama",
        timeout=60.0,
        max_retries=0,
    )
    client.chat.completions.create.assert_called_once_with(
        model="qwen2.5:7b",
        messages=[{"role": "user", "content": "question"}],
        temperature=0.0,
        max_tokens=50,
    )


def test_chat_honours_configured_base_url_and_key(monkeypatch) -> None:
    _clean_env(monkeypatch)
    monkeypatch.setenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("LLM_API_KEY", "gsk_test")
    client = MagicMock()
    client.chat.completions.create.return_value = _chat_response("ok")

    with patch(
        "reviewer_ai.llm.provider.openai.OpenAI", return_value=client
    ) as factory:
        assert (
            chat_completion(
                "openai_compatible", "llama", [{"role": "user", "content": "hi"}]
            )
            == "ok"
        )

    factory.assert_called_once_with(
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk_test",
        timeout=60.0,
        max_retries=0,
    )


def test_openai_compatible_requires_no_provider_key(monkeypatch) -> None:
    _clean_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "")
    client = MagicMock()
    client.chat.completions.create.return_value = _chat_response("ok")

    with patch("reviewer_ai.llm.provider.openai.OpenAI", return_value=client):
        assert (
            chat_completion(
                "openai_compatible", "model", [{"role": "user", "content": "hi"}]
            )
            == "ok"
        )


def test_openai_compatible_rejects_empty_model(monkeypatch) -> None:
    _clean_env(monkeypatch)

    with pytest.raises(ValueError, match="LLM_MODEL"):
        chat_completion("openai_compatible", "  ", [{"role": "user", "content": "hi"}])


def test_embedding_uses_configured_endpoint_when_model_is_set(monkeypatch) -> None:
    _clean_env(monkeypatch)
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://localhost:11434/v1")
    client = MagicMock()
    client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])]
    )

    with patch(
        "reviewer_ai.llm.provider.openai.OpenAI", return_value=client
    ) as factory:
        vector = get_embedding("openai_compatible", "nomic-embed-text", "hello")

    assert vector == [0.1, 0.2, 0.3]
    factory.assert_called_once_with(
        base_url="http://localhost:11434/v1",
        api_key="ollama",
        timeout=60.0,
        max_retries=0,
    )
    client.embeddings.create.assert_called_once_with(
        model="nomic-embed-text", input="hello"
    )


def test_embedding_without_model_uses_local_hashed_fallback(monkeypatch) -> None:
    _clean_env(monkeypatch)

    first = get_embedding("openai_compatible", "", "alpha beta alpha")
    second = get_embedding("openai_compatible", "", "alpha beta alpha")
    different = get_embedding("openai_compatible", "", "gamma delta")

    assert first == second
    assert first != different
    assert len(first) == 256
    assert abs(sum(value * value for value in first) - 1.0) < 1e-12


def test_embedding_is_configured_only_when_model_present() -> None:
    from reviewer_ai.verification import textual_verifier as tv

    with patch.object(tv.settings, "EMBEDDING_PROVIDER", "openai_compatible"):
        with patch.object(tv.settings, "EMBEDDING_MODEL", ""):
            assert tv._embedding_is_configured() is False
        with patch.object(tv.settings, "EMBEDDING_MODEL", "nomic-embed-text"):
            assert tv._embedding_is_configured() is True


def test_config_accepts_openai_compatible_choice(monkeypatch) -> None:
    import importlib

    import reviewer_ai.config as config_module

    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai_compatible")
    reloaded = importlib.reload(config_module)

    assert reloaded.Settings.LLM_PROVIDER == "openai_compatible"
    assert reloaded.Settings.EMBEDDING_PROVIDER == "openai_compatible"

    # Restore a clean module for the rest of the suite.
    monkeypatch.undo()
    importlib.reload(config_module)


def test_project_dotenv_overrides_stale_environment(monkeypatch, tmp_path) -> None:
    """Editing ``.env`` must win over a shell variable left from another run."""
    import reviewer_ai.config as config_module

    env_file = tmp_path / ".env"
    env_file.write_text("LLM_PROVIDER=openai_compatible\n", encoding="utf-8")
    monkeypatch.setenv("LLM_PROVIDER", "google")

    config_module._load_env_file(env_file)

    assert os.getenv("LLM_PROVIDER") == "openai_compatible"
