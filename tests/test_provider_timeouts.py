"""Offline tests for bounded LLM client requests and wrapper-only retries."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import pymupdf

import reviewer_ai.llm.provider as provider
from reviewer_ai.core.pipeline import run_full_review
from reviewer_ai.llm.provider import chat_completion


MESSAGE = [{"role": "user", "content": "question"}]


def test_openai_client_uses_configured_timeout_and_disables_sdk_retries(
    monkeypatch,
) -> None:
    monkeypatch.setenv("LLM_REQUEST_TIMEOUT", "17")
    client = MagicMock()
    client.chat.completions.create.return_value.choices = [
        SimpleNamespace(message=SimpleNamespace(content="answer"))
    ]
    monkeypatch.setenv("OPENAI_API_KEY", "mock-key")

    with patch.object(provider.openai, "OpenAI", return_value=client) as factory:
        assert chat_completion("openai", "model", MESSAGE) == "answer"

    factory.assert_called_once_with(timeout=17.0, max_retries=0)


def test_openai_compatible_client_uses_configured_timeout(
    monkeypatch,
) -> None:
    monkeypatch.setenv("LLM_REQUEST_TIMEOUT", "19")
    client = MagicMock()
    client.chat.completions.create.return_value.choices = [
        SimpleNamespace(message=SimpleNamespace(content="answer"))
    ]

    with patch.object(provider.openai, "OpenAI", return_value=client) as factory:
        assert chat_completion("openai_compatible", "model", MESSAGE) == "answer"

    factory.assert_called_once_with(
        base_url="http://localhost:11434/v1",
        api_key="ollama",
        timeout=19.0,
        max_retries=0,
    )


def test_anthropic_client_uses_timeout_and_disables_sdk_retries(monkeypatch) -> None:
    monkeypatch.setenv("LLM_REQUEST_TIMEOUT", "23")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "mock-key")
    client = MagicMock()
    client.messages.create.return_value.content = [
        SimpleNamespace(type="text", text="answer")
    ]

    with patch.object(provider.anthropic, "Anthropic", return_value=client) as factory:
        assert chat_completion("anthropic", "model", MESSAGE) == "answer"

    factory.assert_called_once_with(
        api_key="mock-key", timeout=23.0, max_retries=0
    )


def test_google_client_uses_bounded_timeout_and_one_sdk_attempt(monkeypatch) -> None:
    monkeypatch.setenv("LLM_REQUEST_TIMEOUT", "29")
    monkeypatch.setenv("GOOGLE_API_KEY", "mock-key")
    http_options = SimpleNamespace(timeout=29000, retry_options=None)
    retry_options = SimpleNamespace(attempts=1)
    http_options.retry_options = retry_options

    with patch.object(provider.genai, "Client") as factory, patch.object(
        provider, "_google_http_options", return_value=http_options
    ), patch.object(
        provider,
        "_google_retry_options",
        return_value=retry_options,
    ):
        provider._google_client()

    factory.assert_called_once_with(
        api_key="mock-key", http_options=http_options
    )


def test_timeout_errors_use_wrapper_retries_and_persistent_errors_escape(
    monkeypatch,
) -> None:
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "3")
    monkeypatch.setattr(provider, "_sleep_before_retry", lambda *_args: None)
    calls = []

    def timeout_then_success():
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("request timed out")
        return "ok"

    assert provider._retry_call(timeout_then_success) == "ok"
    assert len(calls) == 2

    calls.clear()

    def always_timeout():
        calls.append(1)
        raise TimeoutError("request timed out")

    with pytest.raises(TimeoutError):
        provider._retry_call(always_timeout)
    assert len(calls) == 3


def test_persistent_timeout_is_recorded_as_pipeline_gap(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "2")
    monkeypatch.setattr(provider, "_sleep_before_retry", lambda *_args: None)
    papers = tmp_path / "papers"
    paper_dir = papers / "Synthetic"
    paper_dir.mkdir(parents=True)
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Results: a synthetic result.")
    doc.save(str(paper_dir / "paper.pdf"))
    doc.close()

    calls = []

    def fail_with_timeout():
        calls.append(1)
        raise TimeoutError("request timed out")

    def extract_timeout(*_args, **_kwargs):
        return provider._retry_call(fail_with_timeout)

    monkeypatch.setattr(
        "reviewer_ai.core.pipeline.extract_claims", extract_timeout
    )
    run_full_review(
        papers_dir=str(papers),
        output_base=tmp_path / "output",
        llm_provider="openai",
        llm_model="mock",
        embedding_provider="anthropic",
        embedding_model="",
    )

    assert len(calls) == 2
    dossier = (
        tmp_path / "output" / "dossiers" / "Synthetic.json"
    ).read_text(encoding="utf-8")
    assert "fallo del proveedor llm" in dossier.casefold()
    assert "TimeoutError" in dossier
