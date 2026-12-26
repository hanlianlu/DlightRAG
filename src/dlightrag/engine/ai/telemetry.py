# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Provider-neutral telemetry contracts, the span vocabulary, and the no-op adapter.

The vocabulary is the observability contract. A span name is an API for
reviewers, dashboards, and evaluators, so names are closed, stable, and
verb-first, and never carry a model id, workspace, run, or other dynamic
value: those belong in ``model``, ``metadata``, or attribution. One unit of
work owns exactly one root observation, and everything it does nests inside
it: :meth:`Telemetry.trace` attributes a trace (conversation session and user)
for every observation opened in its scope, so no call site threads ids. Startup
capability probes and sweeps are not units of work and open no observation.
"""

from collections.abc import AsyncIterator, Mapping
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    asynccontextmanager,
    nullcontext,
)
from types import MappingProxyType
from typing import Any, Final, Literal, Protocol

from dlightrag_observability.privacy import (
    SECRET_KEY_PATTERNS,
    hides_secret_value,
    is_secret_key,
    names_a_token_count,
)

type SpanName = Literal[
    "call-rerank-model",
    "embed-text",
    "execute-agent-tool",
    "generate-agent-turn",
    "generate-answer",
    "generate-completion",
    "compact-session",
    "highlight-sources",
    "ingest-documents",
    "plan-retrieval",
    "rerank-passages",
    "retrieve-context",
    "run-answer",
    "run-retrieval",
]

type SpanType = Literal[
    "agent",
    "chain",
    "embedding",
    "generation",
    "retriever",
    "span",
    "tool",
]

SPAN_TYPES: Final[Mapping[SpanName, SpanType]] = MappingProxyType(
    {
        "call-rerank-model": "span",
        "embed-text": "embedding",
        "execute-agent-tool": "tool",
        "generate-agent-turn": "generation",
        "generate-answer": "chain",
        "generate-completion": "generation",
        "compact-session": "generation",
        "highlight-sources": "chain",
        "ingest-documents": "chain",
        "plan-retrieval": "chain",
        "rerank-passages": "span",
        "retrieve-context": "retriever",
        "run-answer": "agent",
        "run-retrieval": "chain",
    }
)


def safe_log_text(value: object, *, max_length: int = 240) -> str:
    """Return a bounded single-line string for telemetry and log fields."""
    text = str(value).replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\r")
    if len(text) <= max_length:
        return text
    if max_length <= 3:
        return text[:max_length]
    return f"{text[: max_length - 3]}..."


def bounded_telemetry_text(value: object, *, max_length: int = 4000) -> str:
    """Bound one telemetry string while preserving its original line structure."""
    text = str(value)
    if len(text) <= max_length:
        return text
    return f"{text[:max_length]}... [truncated {len(text) - max_length} chars]"


def telemetry_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bound model-message text and remove inline image bytes before telemetry."""
    summarized: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            safe_content: Any = bounded_telemetry_text(content)
        elif isinstance(content, list):
            safe_content = []
            for block in content:
                if isinstance(block, str):
                    safe_content.append(bounded_telemetry_text(block))
                elif isinstance(block, dict) and block.get("type") == "text":
                    safe_content.append(
                        {
                            **block,
                            "text": bounded_telemetry_text(block.get("text", "")),
                        }
                    )
                elif isinstance(block, dict) and block.get("type") == "image_url":
                    safe_content.append({"type": "image_url", "image_url": "[image omitted]"})
                else:
                    safe_content.append(block)
        else:
            safe_content = content
        summarized.append({**message, "content": safe_content})
    return summarized


def telemetry_error_message(exc: BaseException) -> str:
    """Return the message an observation reports for a failed operation."""
    return str(exc)


class Observation(Protocol):
    """One active operation that accepts neutral updates."""

    def update(self, **kwargs: Any) -> None: ...


class Telemetry(Protocol):
    """Create observations without coupling a core package to a telemetry SDK."""

    def trace(
        self,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> AbstractContextManager[None]: ...

    def observe(
        self,
        name: SpanName,
        *,
        input: Any | None = None,
        metadata: Any | None = None,
        model: str | None = None,
        provider: str | None = None,
        tool: str | None = None,
        model_parameters: dict[str, Any] | None = None,
    ) -> AbstractAsyncContextManager[Observation]: ...


class _NoopObservation:
    def update(self, **kwargs: Any) -> None:
        del kwargs


class NoopTelemetry:
    """Standalone telemetry adapter that records nothing."""

    def trace(
        self,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> AbstractContextManager[None]:
        del session_id, user_id
        return nullcontext()

    @asynccontextmanager
    async def observe(
        self,
        name: SpanName,
        *,
        input: Any | None = None,
        metadata: Any | None = None,
        model: str | None = None,
        provider: str | None = None,
        tool: str | None = None,
        model_parameters: dict[str, Any] | None = None,
    ) -> AsyncIterator[Observation]:
        del name, input, metadata, model, provider, tool, model_parameters
        yield _NoopObservation()


NOOP_TELEMETRY = NoopTelemetry()

__all__ = [
    "NOOP_TELEMETRY",
    "SECRET_KEY_PATTERNS",
    "SPAN_TYPES",
    "NoopTelemetry",
    "Observation",
    "SpanName",
    "SpanType",
    "Telemetry",
    "bounded_telemetry_text",
    "hides_secret_value",
    "is_secret_key",
    "names_a_token_count",
    "safe_log_text",
    "telemetry_error_message",
    "telemetry_messages",
]
