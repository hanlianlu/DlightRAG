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
