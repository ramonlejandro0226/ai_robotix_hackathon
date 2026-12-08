"""Provider retry/classification regressions.

Every test here is offline: SDK clients are replaced by plain callables and
``time.sleep`` / ``_sleep_before_retry`` are mocked so the suite stays fast.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import reviewer_ai.llm.provider as provider


class StatusError(RuntimeError):
    """Minimal stand-in for SDK errors carrying an HTTP status code."""

    def __init__(
        self,
        status_code: int | None = None,
        message: str = "",
        *,
        code: object = None,
        headers: dict[str, str] | None = None,
    ):
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code
        if headers is not None:
            self.response = SimpleNamespace(
                status_code=status_code, headers=headers
            )


@pytest.fixture
def no_retry_sleep(monkeypatch):
    """Disable the real sleep seam; retries keep their call counting."""
    monkeypatch.setattr(
        provider, "_sleep_before_retry", lambda *args, **kwargs: None
    )


# ---------------------------------------------------------------------------
# Step 1: numeric substrings must never be treated as auth errors
# ---------------------------------------------------------------------------


def test_429_with_token_budget_number_is_not_auth_and_retries(no_retry_sleep) -> None:
    calls: list[int] = []

    def call():
        calls.append(1)
        if len(calls) == 1:
            raise StatusError(429, "Rate limit: 14031 tokens per minute")
        return "ok"

    assert provider._retry_call(call, max_attempts=3) == "ok"
    assert len(calls) == 2


def test_503_with_request_id_containing_401_is_not_auth_and_retries(
    no_retry_sleep,
) -> None:
    calls: list[int] = []

    def call():
        calls.append(1)
        if len(calls) == 1:
            raise StatusError(503, "upstream request id 5401abc")
        return "ok"

    assert provider._retry_call(call, max_attempts=3) == "ok"
    assert len(calls) == 2


@pytest.mark.parametrize("status_code", [401, 403])
def test_auth_status_codes_do_not_retry(no_retry_sleep, status_code: int) -> None:
    calls: list[int] = []

    def call():
        calls.append(1)
        raise StatusError(status_code, "unauthorized")

    with pytest.raises(StatusError):
        provider._retry_call(call, max_attempts=3)
    assert len(calls) == 1


def test_keyword_with_explicit_http_400_is_not_auth(no_retry_sleep) -> None:
    error = StatusError(400, "API_KEY_INVALID")

    assert provider._is_auth_error(error) is False

    calls: list[int] = []

    def call():
        calls.append(1)
        raise error

    with pytest.raises(StatusError):
        provider._retry_call(call, max_attempts=3)
    assert len(calls) == 1
