# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a provider's exception means to the Agent Runtime.

The request exceeded the context window, or the attempt failed: with a detail that is
safe to keep, whether it may be retried, and how long the provider asked to wait.
"""

import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

from dlightrag.engine.agent.session.runtime import (
    ProviderAttemptFailed,
    ProviderContextOverflow,
)
from dlightrag.engine.ai.providers.base import (
    is_provider_context_overflow,
    is_provider_reasoning_rejection,
    provider_status_code,
)
from dlightrag.engine.dependencies import classify_transient_dependency

#: What an endpoint's refusal of a reasoning control means to an operator.
#: A model the catalogue does not know resolves to a best-effort, unverified level
#: map, so the configured level travels as-is and the provider decides; naming that
#: decision is the difference between a diagnosable failure and a generic rejection.
REASONING_CONTROL_REJECTED_MESSAGE = (
    "The model endpoint rejected this request's reasoning control. A model the "
    "catalogue does not know sends the configured level as-is, so record the levels "
    "it supports in the model catalogue, or supply the endpoint's own fields through "
    "the role's agentic model kwargs."
)


_PROVIDER_REJECTED_MESSAGE = "Model provider rejected the request"
_PROVIDER_TEMPORARILY_UNAVAILABLE_MESSAGE = "Model provider is temporarily unavailable"
_HTTP_STATUS_SUFFIX = re.compile(r"(?: \(HTTP [1-5][0-9]{2}\))?")


def reasoning_control_rejection_message(exc: BaseException) -> str | None:
    """Return the operator-facing message for a rejected reasoning control, if any."""
    return REASONING_CONTROL_REJECTED_MESSAGE if is_provider_reasoning_rejection(exc) else None


def public_provider_rejection_message(detail: str) -> str | None:
    """Return ``detail`` when it is a safe non-retryable provider rejection verdict, else None.

    Only verdicts emitted by ``_attempt_detail(..., retryable=False)`` — a curated static
    verdict plus an optional ``(HTTP NNN)`` status — pass this gate. Unexpected internal
    exception strings such as ``Model provider request failed: KeyError`` return ``None`` so
    internal exception class names or raw text never reach a public surface.
    """
    for prefix in (_PROVIDER_REJECTED_MESSAGE, REASONING_CONTROL_REJECTED_MESSAGE):
        if detail.startswith(prefix) and _HTTP_STATUS_SUFFIX.fullmatch(detail[len(prefix) :]):
            return detail
    return None


def provider_failure(exc: Exception) -> ProviderContextOverflow | ProviderAttemptFailed:
    """The Runtime's reading of one exception a provider request raised."""
    if is_provider_context_overflow(exc):
        return ProviderContextOverflow()
    retryable = classify_transient_dependency(exc, component_hint="providers") == "providers"
    return ProviderAttemptFailed(
        _attempt_detail(exc, retryable=retryable),
        retryable=retryable,
        retry_after_seconds=_extract_retry_after_seconds(exc) if retryable else None,
    )


def _attempt_detail(exc: BaseException, *, retryable: bool) -> str:
    """Store safe provider-failure detail: a verdict plus an HTTP status.

    A refusal of this request's reasoning control is named rather than folded into the
    generic rejection: an uncatalogued endpoint receives the configured level as-is, so
    "the provider rejected the request" would leave an operator with no way to tell a
    bad level from a bad question.
    """
    if retryable:
        verdict = _PROVIDER_TEMPORARILY_UNAVAILABLE_MESSAGE
    else:
        verdict = reasoning_control_rejection_message(exc) or _PROVIDER_REJECTED_MESSAGE
    return f"{verdict}{_http_suffix(exc)}"


def _http_suffix(exc: BaseException) -> str:
    """Name a provider failure by HTTP status when it carries one.

    A status classifies the failure (bad request, rate limit, upstream error)
    without persisting provider or prompt text, so it is the one part of a
    rejection that belongs in a durable error message.
    """
    status = provider_status_code(exc)
    return f" (HTTP {status})" if status is not None else ""


def _extract_retry_after_seconds(exc: BaseException) -> float | None:
    """Read a provider Retry-After header from HTTP status exceptions when present."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(text)
        except TypeError, ValueError:
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        seconds = (retry_at - datetime.now(UTC)).total_seconds()
    return seconds if seconds > 0 else None


__all__ = [
    "REASONING_CONTROL_REJECTED_MESSAGE",
    "provider_failure",
    "public_provider_rejection_message",
    "reasoning_control_rejection_message",
]
