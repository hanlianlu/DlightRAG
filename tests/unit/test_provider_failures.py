# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a provider's exception means to the Agent Runtime."""

from types import SimpleNamespace

import pytest

from dlightrag.engine.agent.session.provider_failures import (
    REASONING_CONTROL_REJECTED_MESSAGE,
    provider_failure,
    public_provider_rejection_message,
    reasoning_control_rejection_message,
)
from dlightrag.engine.agent.session.runtime import (
    ProviderAttemptFailed,
    ProviderContextOverflow,
)


class _Rejection(Exception):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class _Unavailable(ConnectionError):
    def __init__(self, headers: dict[str, str] | None = None) -> None:
        super().__init__("upstream overloaded")
        self.status_code = 503
        if headers is not None:
            self.response = SimpleNamespace(headers=headers)


def _failed_attempt(exc: Exception) -> ProviderAttemptFailed:
    failure = provider_failure(exc)
    assert isinstance(failure, ProviderAttemptFailed)
    return failure


def test_provider_failure_detail_names_the_http_status_without_provider_text() -> None:
    """A durable provider error classifies the failure and stores no prompt text."""
    rejected = _failed_attempt(_Rejection("top_k must be at most 500, got 9000 for user 'secret'"))

    assert rejected.detail == "Model provider rejected the request (HTTP 400)"
    assert "secret" not in rejected.detail
    assert "top_k" not in rejected.detail
    assert not rejected.retryable

    unavailable = _failed_attempt(_Unavailable())
    assert unavailable.detail == "Model provider is temporarily unavailable (HTTP 503)"
    assert unavailable.retryable
    # Without a status there is nothing safe to add beyond the verdict.
    assert _failed_attempt(ValueError("no status")).detail == "Model provider rejected the request"


@pytest.mark.parametrize(
    ("headers", "seconds"),
    [
        ({"Retry-After": "3.5"}, 3.5),
        ({"retry-after": "0"}, None),
        ({"retry-after": "garbage"}, None),
        (None, None),
    ],
)
def test_retry_after_is_read_as_seconds_and_an_invalid_one_is_ignored(
    headers: dict[str, str] | None, seconds: float | None
) -> None:
    assert _failed_attempt(_Unavailable(headers)).retry_after_seconds == seconds


def test_the_failure_detail_names_the_control_and_the_remedy() -> None:
    rejection = _Rejection("400 Unsupported value: 'reasoning_effort' does not support 'max'")
    overflow = _Rejection("400 prompt is too long: 300000 tokens > 200000 maximum")
    thinking_history = _Rejection(
        "400 invalid_request_error: messages.3.content.0: Invalid `signature` in `thinking` block"
    )

    assert _failed_attempt(rejection).detail == f"{REASONING_CONTROL_REJECTED_MESSAGE} (HTTP 400)"
    # A refusal of anything else — including preserved-thinking history integrity 400s —
    # keeps its own reading rather than blaming the configured reasoning level.
    assert isinstance(provider_failure(overflow), ProviderContextOverflow)
    assert reasoning_control_rejection_message(overflow) is None
    assert _failed_attempt(thinking_history).detail == (
        "Model provider rejected the request (HTTP 400)"
    )
    assert reasoning_control_rejection_message(thinking_history) is None


def test_public_provider_rejection_message_passes_only_sanitized_verdicts() -> None:
    assert (
        public_provider_rejection_message("Model provider rejected the request (HTTP 402)")
        == "Model provider rejected the request (HTTP 402)"
    )
    assert (
        public_provider_rejection_message("Model provider rejected the request")
        == "Model provider rejected the request"
    )
    reasoning = f"{REASONING_CONTROL_REJECTED_MESSAGE} (HTTP 400)"
    assert public_provider_rejection_message(reasoning) == reasoning
    assert (
        public_provider_rejection_message(REASONING_CONTROL_REJECTED_MESSAGE)
        == REASONING_CONTROL_REJECTED_MESSAGE
    )

    assert public_provider_rejection_message("Model provider request failed: KeyError") is None
    assert (
        public_provider_rejection_message("Model provider is temporarily unavailable (HTTP 503)")
        is None
    )
    assert (
        public_provider_rejection_message("Model provider rejected the request: secret body")
        is None
    )
    assert (
        public_provider_rejection_message("Model provider rejected the request (HTTP 402)\nextra")
        is None
    )
    assert (
        public_provider_rejection_message("Model provider rejected the request (HTTP 999)") is None
    )


@pytest.mark.parametrize(
    "message",
    [
        "Invalid 'input[3]': expected object",
        "Invalid max_tokens: must be <= 8192",
        "Invalid thinking budget_tokens: must be >= 1024",
        "Prompt violates safety policy",
        "Invalid context parameter supplied",
    ],
)
def test_ordinary_http_400_mentioning_tokens_or_prompt_is_not_context_overflow(
    message: str,
) -> None:
    from dlightrag.engine.ai.providers.base import is_provider_context_overflow

    exc = _Rejection(message, status_code=400)
    assert is_provider_context_overflow(exc) is False
    failure = provider_failure(exc)
    assert isinstance(failure, ProviderAttemptFailed)
    assert failure.retryable is False


def test_http_400_thinking_budget_rejection_classifies_as_reasoning_rejection() -> None:
    exc = _Rejection("Invalid thinking budget_tokens: must be >= 1024", status_code=400)
    failure = _failed_attempt(exc)
    assert failure.detail == f"{REASONING_CONTROL_REJECTED_MESSAGE} (HTTP 400)"


@pytest.mark.parametrize(
    ("code", "body"),
    [
        ("context_length_exceeded", None),
        ("model_context_window_exceeded", None),
        (None, {"error": {"code": "context_length_exceeded", "message": "too big"}}),
        (None, {"error": {"type": "request_too_large"}}),
    ],
)
def test_http_400_with_explicit_overflow_code_classifies_as_context_overflow(
    code: str | None,
    body: dict[str, object] | None,
) -> None:
    from dlightrag.engine.ai.providers.base import is_provider_context_overflow

    exc = _Rejection("Bad request", status_code=400)
    if code is not None:
        exc.code = code  # type: ignore[attr-defined]
    if body is not None:
        exc.body = body  # type: ignore[attr-defined]
    assert is_provider_context_overflow(exc) is True
    assert isinstance(provider_failure(exc), ProviderContextOverflow)


def test_http_413_payload_too_large_keeps_loose_overflow_fallback() -> None:
    from dlightrag.engine.ai.providers.base import is_provider_context_overflow

    assert is_provider_context_overflow(_Rejection("input entity too large", status_code=413))
    assert isinstance(
        provider_failure(_Rejection("prompt payload too large", status_code=413)),
        ProviderContextOverflow,
    )
    assert not is_provider_context_overflow(_Rejection("body rejected", status_code=413))

    # HTTP 413 with terse outer message still inspects structured body text.
    wrapped_413 = _Rejection("Error code: 413", status_code=413)
    wrapped_413.body = {"error": {"message": "prompt payload exceeds limit"}}  # type: ignore[attr-defined]
    assert is_provider_context_overflow(wrapped_413) is True
    assert isinstance(provider_failure(wrapped_413), ProviderContextOverflow)


@pytest.mark.parametrize(
    "message",
    [
        "400 invalid_request_error: input length and max_tokens exceed context limit: 195000 + 8192 > 200000",
        "400 invalid_request_error: request exceeds the context limit",
        "Input is too long for requested model.",
        "400 invalid_request_error: input length and max_tokens exceed context limit (thinking budget_tokens included)",
        "400 invalid_request_error: prompt is too long when reasoning is enabled",
    ],
)
def test_anthropic_bedrock_and_thinking_mentioning_400_overflows_trigger_compaction(
    message: str,
) -> None:
    from dlightrag.engine.ai.providers.base import is_provider_context_overflow

    exc = _Rejection(message, status_code=400)
    assert is_provider_context_overflow(exc) is True
    assert isinstance(provider_failure(exc), ProviderContextOverflow)


def test_seeded_property_ordinary_400_validation_errors_never_trigger_compaction() -> None:
    import random

    from dlightrag.engine.ai.providers.base import is_provider_context_overflow

    rng = random.Random(20260410)
    nouns = ("input", "token", "tokens", "max_tokens", "budget_tokens", "prompt", "context")
    verbs = ("invalid", "unsupported", "missing", "malformed", "rejected", "violates policy")
    for idx in range(100):
        noun = rng.choice(nouns)
        verb = rng.choice(verbs)
        exc = _Rejection(f"400 {verb} field '{noun}[{idx}]'", status_code=400)
        assert is_provider_context_overflow(exc) is False
        assert isinstance(provider_failure(exc), ProviderAttemptFailed)
