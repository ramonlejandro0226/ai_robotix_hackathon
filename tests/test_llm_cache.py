"""Disk response cache for LLM chat + endpoint embeddings (Step 2)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import reviewer_ai.llm.provider as provider_module
from reviewer_ai.llm.provider import chat_completion, get_embedding


@pytest.fixture
def cache_env(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("LLM_CACHE", "on")
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path / ".llm_cache"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-value")
    return tmp_path / ".llm_cache"


def _chat_client(content: str = "cached answer") -> MagicMock:
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )
    return client


def _embedding_client(vector: list) -> MagicMock:
    client = MagicMock()
    client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=vector)]
    )
    return client


def test_second_identical_chat_call_hits_disk_cache(cache_env: Path) -> None:
    client = _chat_client("cached answer")
    with patch("reviewer_ai.llm.provider.openai.OpenAI", return_value=client):
        first = chat_completion(
            "openai", "model-a", [{"role": "user", "content": "hi"}]
        )
        second = chat_completion(
            "openai", "model-a", [{"role": "user", "content": "hi"}]
        )

    assert first == second == "cached answer"
    assert client.chat.completions.create.call_count == 1
    cache_files = list(cache_env.glob("*.json"))
    assert len(cache_files) == 1
    cached_value = json.loads(cache_files[0].read_text(encoding="utf-8"))
    assert cached_value == "cached answer"


def test_cache_key_changes_with_model_or_temperature(cache_env: Path) -> None:
    client = _chat_client("cached answer")
    messages = [{"role": "user", "content": "hi"}]
    with patch("reviewer_ai.llm.provider.openai.OpenAI", return_value=client):
        chat_completion("openai", "model-a", messages)
        chat_completion("openai", "model-a", messages)
        assert client.chat.completions.create.call_count == 1

        chat_completion("openai", "model-b", messages)
        assert client.chat.completions.create.call_count == 2

        chat_completion("openai", "model-a", messages, temperature=0.7)
        assert client.chat.completions.create.call_count == 3


def test_errors_are_not_cached(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LLM_CACHE", "on")
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path / ".llm_cache"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-value")
    client = MagicMock()
    client.chat.completions.create.side_effect = RuntimeError("boom")

    with patch("reviewer_ai.llm.provider.openai.OpenAI", return_value=client):
        with pytest.raises(RuntimeError):
            chat_completion("openai", "model-a", [{"role": "user", "content": "hi"}])
        with pytest.raises(RuntimeError):
            chat_completion("openai", "model-a", [{"role": "user", "content": "hi"}])

    assert client.chat.completions.create.call_count == 2
    assert not list((tmp_path / ".llm_cache").glob("*.json"))


def test_corrupt_cache_file_is_ignored(cache_env: Path) -> None:
    key = provider_module._cache_key(
        "openai", "model-a", [{"role": "user", "content": "hi"}], 0.0, None
    )
    cache_env.mkdir(parents=True, exist_ok=True)
    (cache_env / f"{key}.json").write_text("this is not json {{{", encoding="utf-8")
    client = _chat_client("fresh answer")
    with patch("reviewer_ai.llm.provider.openai.OpenAI", return_value=client):
        result = chat_completion("openai", "model-a", [{"role": "user", "content": "hi"}])

    assert result == "fresh answer"
    assert client.chat.completions.create.call_count == 1


def test_empty_response_is_not_cached(cache_env: Path) -> None:
    client = _chat_client("")
    with patch("reviewer_ai.llm.provider.openai.OpenAI", return_value=client):
        assert chat_completion("openai", "model-a", [{"role": "user", "content": "hi"}]) == ""
        assert chat_completion("openai", "model-a", [{"role": "user", "content": "hi"}]) == ""
    assert client.chat.completions.create.call_count == 2
    assert not list(cache_env.glob("*.json"))


def test_cache_never_contains_api_key(cache_env: Path) -> None:
    client = _chat_client("cached answer")
    with patch("reviewer_ai.llm.provider.openai.OpenAI", return_value=client):
        chat_completion("openai", "model-a", [{"role": "user", "content": "hi"}])
        chat_completion("openai", "model-a", [{"role": "user", "content": "hi"}])

    cache_file = next(cache_env.glob("*.json"))
    content = cache_file.read_text(encoding="utf-8")
    assert "test-key-value" not in content
    assert "sk-" not in content
    assert "Bearer" not in content


def test_local_hashed_embedding_is_not_cached(cache_env: Path) -> None:
    first = get_embedding("anthropic", "", "alpha beta")
    second = get_embedding("anthropic", "", "alpha beta")
    assert first == second


def test_endpoint_embedding_second_call_hits_cache(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LLM_CACHE", "on")
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path / ".llm_cache"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-value")
    client = _embedding_client([0.1, 0.2])
    with patch("reviewer_ai.llm.provider.openai.OpenAI", return_value=client):
        first = get_embedding("openai", "emb-a", "hello world")
        second = get_embedding("openai", "emb-a", "hello world")

    assert first == second == [0.1, 0.2]
    assert client.embeddings.create.call_count == 1


def test_endpoint_embedding_cache_invalidated_by_model(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LLM_CACHE", "on")
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path / ".llm_cache"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-value")
    client = _embedding_client([0.1, 0.2])
    with patch("reviewer_ai.llm.provider.openai.OpenAI", return_value=client):
        get_embedding("openai", "emb-a", "hello world")
        get_embedding("openai", "emb-b", "hello world")
        assert client.embeddings.create.call_count == 2


def test_no_cache_env_disables_cache(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LLM_CACHE", "off")
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path / ".llm_cache"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-value")
    client = _chat_client("cached answer")
    with patch("reviewer_ai.llm.provider.openai.OpenAI", return_value=client):
        chat_completion("openai", "model-a", [{"role": "user", "content": "hi"}])
        chat_completion("openai", "model-a", [{"role": "user", "content": "hi"}])

    assert client.chat.completions.create.call_count == 2
    assert not list((tmp_path / ".llm_cache").glob("*.json"))


def test_cli_no_cache_disables_cache(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LLM_CACHE", "on")
    monkeypatch.setattr(
        "sys.argv",
        ["reviewer-ai", "review", str(tmp_path), "--no-cache", "--offline"],
    )
    from reviewer_ai.cli import main as cli_main

    mock_run = MagicMock()
    mock_run.return_value = {
        "total_papers": 0,
        "total_claims": 0,
        "verified": 0,
        "failed": 0,
        "inconclusive": 0,
        "not_runnable": 0,
        "papers": [],
        "summary_paths": {"markdown": Path("summary.md"), "json": Path("summary.json")},
    }
    observed: dict = {}

    def _capture(*args, **kwargs):
        observed["cache"] = os.environ.get("LLM_CACHE")
        return mock_run.return_value

    mock_run.side_effect = _capture
    with patch("reviewer_ai.cli.main.run_full_review", mock_run):
        cli_main.cli()

    assert observed.get("cache") == "off"
    assert mock_run.call_args.kwargs["offline"] is True
    # The CLI restores the previous value after the run instead of leaking.
    assert os.environ.get("LLM_CACHE") == "on"
