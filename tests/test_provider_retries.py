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


# ---------------------------------------------------------------------------
# Step 2: realistic, provider-hinted waits
# ---------------------------------------------------------------------------


@pytest.fixture
def recorded_sleep(monkeypatch):
    delays: list[float] = []

    def fake_sleep(seconds: float) -> None:
        delays.append(float(seconds))

    monkeypatch.setattr(provider.time, "sleep", fake_sleep)
    return delays


def test_retry_after_header_is_used(recorded_sleep) -> None:
    error = StatusError(
        429, "rate limited", headers={"Retry-After": "7"}
    )

    provider._sleep_before_retry(1, error)

    assert recorded_sleep == [7.0]


def test_retry_in_message_is_used(recorded_sleep) -> None:
    error = StatusError(429, "Rate limit exceeded; please retry in 13s")

    provider._sleep_before_retry(1, error)

    assert recorded_sleep == [13.0]


@pytest.mark.parametrize(
    "error",
    [
        StatusError(429, "rate limited", headers={"Retry-After": "120"}),
        StatusError(503, "service unavailable; retry in 999s"),
    ],
)
def test_provider_hint_is_capped_at_sixty_seconds(recorded_sleep, error) -> None:
    provider._sleep_before_retry(1, error)

    assert recorded_sleep == [60.0]


def test_exponential_backoff_starts_at_two_seconds_and_caps(
    recorded_sleep, monkeypatch
) -> None:
    monkeypatch.delenv("LLM_RETRY_BASE_SECONDS", raising=False)
    monkeypatch.setattr(provider.random, "random", lambda: 0.5)

    for attempt in (1, 2, 10):
        provider._sleep_before_retry(attempt, None)

    assert recorded_sleep == [2.0, 4.0, 60.0]


def test_retry_base_delay_is_configurable(
    recorded_sleep, monkeypatch
) -> None:
    monkeypatch.setenv("LLM_RETRY_BASE_SECONDS", "5")
    monkeypatch.setattr(provider.random, "random", lambda: 0.5)

    provider._sleep_before_retry(1, None)

    assert recorded_sleep == [5.0]


def test_llm_max_attempts_from_env_is_respected(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "3")
    sleep_attempts: list[int] = []
    monkeypatch.setattr(
        provider,
        "_sleep_before_retry",
        lambda attempt, error=None: sleep_attempts.append(attempt),
    )
    calls: list[int] = []

    def call():
        calls.append(1)
        raise StatusError(429, "rate limited")

    with pytest.raises(StatusError):
        provider._retry_call(call)

    assert len(calls) == 3
    assert sleep_attempts == [1, 2]


# ---------------------------------------------------------------------------
# Step 3: status-code fallback and secret sanitization
# ---------------------------------------------------------------------------


def test_status_code_reads_google_style_code_attribute(no_retry_sleep) -> None:
    error = StatusError(None, "quota exceeded", code=503)

    assert provider._status_code(error) == 503

    calls: list[int] = []

    def call():
        calls.append(1)
        if len(calls) == 1:
            raise error
        return "ok"

    assert provider._retry_call(call, max_attempts=3) == "ok"
    assert len(calls) == 2


def test_status_code_ignores_non_http_code_attribute() -> None:
    assert provider._status_code(StatusError(None, "boom", code=5401)) is None
    assert provider._status_code(StatusError(None, "boom", code="invalid")) is None


@pytest.mark.parametrize(
    "message, secret",
    [
        ("Authorization: Bearer tok_999", "tok_999"),
        ("authorization = Bearer tok_999", "tok_999"),
        ("Authorization: tok_999", "tok_999"),
        ('api_key="sk-live-abc123"', "sk-live-abc123"),
        ("api_key=sk-live-abc123", "sk-live-abc123"),
        ("AIzaSyD-1234567890", "AIzaSyD-1234567890"),
        ("sk-proj-abc_DEF-123", "sk-proj-abc_DEF-123"),
    ],
)
def test_error_summary_redacts_secrets(message: str, secret: str) -> None:
    summary = provider._safe_error_summary(StatusError(429, message))

    assert secret not in summary
    assert "[redacted]" in summary
