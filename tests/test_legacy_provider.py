"""Provider adapter tests; all SDK calls are mocked to prevent network access."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from reviewer_ai.llm.provider import chat_completion, get_embedding


def test_openai_uses_current_client_api() -> None:
    client = MagicMock()
    client.chat.completions.create.return_value.choices = [
        SimpleNamespace(message=SimpleNamespace(content="answer"))
    ]

    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}), patch(
        "reviewer_ai.llm.provider.openai.OpenAI", return_value=client
    ) as openai_client:
        result = chat_completion(
            "openai",
            "model-id",
            [{"role": "user", "content": "question"}],
            max_tokens=123,
        )

    assert result == "answer"
    openai_client.assert_called_once_with()
    client.chat.completions.create.assert_called_once_with(
        model="model-id",
        messages=[{"role": "user", "content": "question"}],
        temperature=0.0,
        max_tokens=123,
    )


def test_anthropic_preserves_conversation_roles() -> None:
    client = MagicMock()
    client.messages.create.return_value.content = [
        SimpleNamespace(type="text", text="answer")
    ]
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Question one."},
        {"role": "assistant", "content": "Prior answer."},
        {"role": "user", "content": "Question two."},
    ]

    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}), patch(
        "reviewer_ai.llm.provider.anthropic.Anthropic", return_value=client
    ):
        result = chat_completion("anthropic", "model-id", messages)

    assert result == "answer"
    client.messages.create.assert_called_once_with(
        model="model-id",
        max_tokens=1000,
        temperature=0.0,
        system="Be concise.",
        messages=[
            {"role": "user", "content": "Question one."},
            {"role": "assistant", "content": "Prior answer."},
            {"role": "user", "content": "Question two."},
        ],
    )


def test_google_receives_user_and_assistant_history() -> None:
    generative_model = MagicMock()
    generative_model.generate_content.return_value.text = "answer"
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Question one."},
        {"role": "assistant", "content": "Prior answer."},
        {"role": "user", "content": "Question two."},
    ]

    with patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"}), patch(
        "reviewer_ai.llm.provider.genai.configure"
    ), patch(
        "reviewer_ai.llm.provider.genai.GenerativeModel",
        return_value=generative_model,
    ) as model_factory:
        result = chat_completion("google", "model-id", messages, max_tokens=77)

    assert result == "answer"
    model_factory.assert_called_once_with(
        "model-id", system_instruction="Be concise."
    )
    generative_model.generate_content.assert_called_once_with(
        [
            {"role": "user", "parts": ["Question one."]},
            {"role": "model", "parts": ["Prior answer."]},
            {"role": "user", "parts": ["Question two."]},
        ],
        generation_config={"temperature": 0.0, "max_output_tokens": 77},
    )


def test_anthropic_embedding_fallback_is_local_and_deterministic() -> None:
    first = get_embedding("anthropic", "", "alpha beta alpha")
    second = get_embedding("anthropic", "", "alpha beta alpha")
    different = get_embedding("anthropic", "", "gamma delta")

    assert first == second
    assert first != different
    assert len(first) == 256
    assert abs(sum(value * value for value in first) - 1.0) < 1e-12

