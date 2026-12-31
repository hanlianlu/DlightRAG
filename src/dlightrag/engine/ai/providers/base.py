# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Abstract base for LLM completion providers."""

import datetime
import inspect
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Iterator,
    Mapping,
)
from contextlib import asynccontextmanager
from typing import Any, cast

from dlightrag.engine.ai.contracts import ApiFamily
from dlightrag.engine.ai.messages import (
    AssistantTurn,
    ToolCallingUnavailableError,
    ToolChoice,
    ToolDefinition,
    ToolStopReason,
)
from dlightrag.engine.ai.provenance import served_model_name

logger = logging.getLogger(__name__)

#: Provider rejection texts that mean the request exceeded the model's
#: context window. Kept provider-generic: the classifier walks the full
#: exception cause chain and matches either an HTTP status or this text.
_OVERFLOW_MESSAGE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"prompt is too long",
        r"input is too long",
        r"request_too_large",
        r"exceeds the context window",
        r"exceeds?\s+(?:the\s+)?context\s+limit",
        r"exceeds (?:the )?(?:model'?s )?maximum context length",
        r"input token count.*exceeds the maximum",
        r"maximum prompt length is \d+",
        r"reduce the length of the messages",
        r"maximum context length is \d+ tokens",
        r"input \(\d+ tokens\) is longer than",
        r"exceeds the available context size",
        r"context window exceeds limit",
        r"exceeded model token limit",
        r"too large for model with \d+ maximum context length",
        r"prompt has [\d,]+ tokens?, but the configured context size is",
        r"model_context_window_exceeded",
        r"prompt too long; exceeded (?:max )?context length",
        r"range of input length should be",
        r"context[_ ]length[_ ]exceeded",
        r"too many tokens",
    )
)


#: Provider texts that mean the endpoint refused the request's *reasoning control*
#: rather than its content. An uncatalogued endpoint resolves to a best-effort,
#: unverified level map, so a level it cannot express is sent as-is and the provider
#: is the judge; this classifier is what turns that verdict into a nameable failure.
_REASONING_REJECTION_MESSAGE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"reasoning_effort",
        r"reasoning[_. ]?(?:level|budget|mode)",
        r"thinking[_ ]?(?:config|budget|type|level)",
        r"enable_thinking",
        r"chat_template_kwargs",
        r"output_config",
        # A bare control name still counts, but only beside rejection wording (the
        # marker gate below) which is what keeps benign prose out.
        r"\breasoning\b",
        r"\bthinking\b",
    )
)

#: Fields that carry reasoning *data* rather than a control. A complaint about one of
#: them is a different failure with a different remedy — our own echo is wrong, not the
#: endpoint's level map — so it must never classify as a rejected control.
_REASONING_PAYLOAD_FIELDS = (
    "reasoning_content",
    "reasoning_details",
    "reasoning_text",
    "thought_signature",
    "redacted_thinking",
    "thinking_blocks",
    "block_binding",
    "prefix_mismatch",
    "thinking-binding-controls",
)

#: Provider messages about message-history or cryptographic thinking-block integrity
#: rather than an unsupported reasoning-effort control (e.g. Anthropic HTTP 400s when a
#: replayed ``thinking`` block's signature, position, or preceding prefix fails checks).
_REASONING_HISTORY_INTEGRITY_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bmessages(?:\[\d+\]|\.\d+)\b",
        r"""[`'"]?thinking[`'"]?\s+blocks?\b""",
        r"\bsignature\b",
        r"\bcannot\s+be\s+(?:modified|altered|changed|removed)\b",
        r"\bprefix\s+(?:mismatch|check|verification|changed)\b",
        r"\b(?:conversation|binding)\s+check\b",
        r"\bdifferent\s+conversation\b",
        r"""\bexpected\s+[`'"]?thinking[`'"]?""",
    )
)

#: A rejection has to look like one: the same words appear in benign prose about
#: reasoning ("reasoning tokens: 512"). Statuses and these verbs carry the verdict.
_REASONING_REJECTION_STATUSES = frozenset({400, 404, 422})
_REASONING_REJECTION_MARKERS = (
    "unsupported",
    "not support",
    "does not support",
    "invalid",
    "unknown",
    "unrecognized",
    "unexpected",
    "not allowed",
    "not permitted",
    "must be one of",
    "allowed values",
    "no such",
    "cannot be",
)


#: What a Claude 5+ refusal of replayed thinking says (HTTP 400, ``invalid_request_error``, no
#: error code): a block no longer matches the conversation before it, or its signature does not
#: verify. A gateway wraps the provider's text in its own error body, so it is matched anywhere.
_THINKING_HISTORY_REJECTION_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"bound to a different conversation",
        r"invalid\W{1,4}signature\W{1,4}in\W{1,4}thinking\W{1,4}block",
    )
)


def _exception_chain(exc: BaseException) -> Iterator[BaseException]:
    """Yield ``exc`` and what caused it, newest first, each once."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


#: Explicit provider error codes that always indicate a context-window overflow,
#: even when the outer error message is terse or wrapped by a gateway.
_OVERFLOW_ERROR_CODES = frozenset(
    {
        "context_length_exceeded",
        "model_context_window_exceeded",
        "request_too_large",
    }
)


def _direct_status_code(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return status
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return status
    return None


def _overflow_body_texts_and_codes(exc: BaseException) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    codes: list[str] = []
    direct_code = getattr(exc, "code", None)
    if isinstance(direct_code, str) and direct_code.strip():
        codes.append(direct_code.strip().casefold())
    body = getattr(exc, "body", None)
    if isinstance(body, Mapping):
        body_map = cast(Mapping[str, Any], body)
        containers: list[Mapping[str, Any]] = [body_map]
        nested_error = body_map.get("error")
        if isinstance(nested_error, Mapping):
            containers.append(cast(Mapping[str, Any], nested_error))
        for container in containers:
            for key in ("code", "type"):
                value = container.get(key)
                if isinstance(value, str) and value.strip():
                    codes.append(value.strip().casefold())
            msg = container.get("message")
            if isinstance(msg, str) and msg.strip():
                texts.append(msg)
    return texts, codes


def is_provider_context_overflow(exc: BaseException) -> bool:
    """Return whether one exception chain is a provider context-window rejection.

    On HTTP 400 (and any unstatused error in the chain), matches only explicit
    overflow message patterns or explicit provider overflow error codes so
    ordinary validation 400s (e.g. invalid ``input``, ``max_tokens``, or
    ``budget_tokens``) never trigger compaction. The looser token/prompt keyword
    fallback applies only to HTTP 413 (Payload Too Large).
    """
    for current in _exception_chain(exc):
        message = str(current)
        body_texts, codes = _overflow_body_texts_and_codes(current)
        if any(code in _OVERFLOW_ERROR_CODES for code in codes):
            return True
        if any(
            pattern.search(text)
            for text in (message, *body_texts)
            for pattern in _OVERFLOW_MESSAGE_PATTERNS
        ):
            return True
        if _direct_status_code(current) == 413 and any(
            _overflow_status_message(text) for text in (message, *body_texts)
        ):
            return True
    return False


def is_provider_reasoning_rejection(exc: BaseException) -> bool:
    """Return whether one exception chain rejected the request's reasoning control.

    An uncatalogued endpoint gets a best-effort, unverified level map, so a level it
    cannot express travels as-is and the provider decides. This names the decision it
    made, so the failure is diagnosable instead of reading as a generic rejection: a
    strict endpoint answers 400/404/422 and its message names a reasoning control.

    Matching is deliberately narrow. The status must be a rejection, the text must
    name a reasoning parameter or level, and it must use rejection wording, because
    the same words appear in benign prose about a response's reasoning tokens.
    """
    for current in _exception_chain(exc):
        message = str(current)
        status = getattr(current, "status_code", None)
        if status in _REASONING_REJECTION_STATUSES and _reasoning_rejection_message(message):
            return True
    return False


def is_provider_thinking_history_rejection(exc: BaseException) -> bool:
    """Return whether one exception chain refused the request's replayed thinking.

    The body of each error is read beside its message: the OpenAI SDK's message names only a
    gateway's outer error, and the provider's own text stays in the body.
    """
    return provider_status_code(exc) == 400 and any(
        pattern.search(f"{current} {getattr(current, 'body', '')}")
        for current in _exception_chain(exc)
        for pattern in _THINKING_HISTORY_REJECTION_PATTERNS
    )


def _reasoning_rejection_message(message: str) -> bool:
    lowered = message.lower()
    if any(field in lowered for field in _REASONING_PAYLOAD_FIELDS):
        return False
    if any(pattern.search(message) for pattern in _REASONING_HISTORY_INTEGRITY_PATTERNS):
        return False
    if not any(marker in lowered for marker in _REASONING_REJECTION_MARKERS):
        return False
    return any(pattern.search(message) for pattern in _REASONING_REJECTION_MESSAGE_PATTERNS)


def provider_status_code(exc: BaseException) -> int | None:
    """Return the HTTP status a provider rejected with, when the chain carries one.

    Status codes are the one part of a provider failure that is safe to record:
    they classify the failure without persisting prompt content.
    """
    for current in _exception_chain(exc):
        status = getattr(current, "status_code", None)
        if isinstance(status, int) and 400 <= status <= 599:
            return status
        response = getattr(current, "response", None)
        status = getattr(response, "status_code", None)
        if isinstance(status, int) and 400 <= status <= 599:
            return status
    return None


def _overflow_status_message(message: str) -> bool:
    lowered = message.lower()
    markers = ("token", "context", "prompt", "input")
    return any(marker in lowered for marker in markers)


def usage_mapping(usage: Any) -> dict[str, Any]:
    """Flatten a usage payload to a plain mapping, including SDK extra fields.

    Handles OpenAI/Anthropic/Gemini SDK objects (declared fields in
    ``__dict__``, provider extras in ``model_extra``), plain dicts, and simple
    namespaces uniformly. ``_``-prefixed keys are dropped so mock or
    SDK-internal attributes never leak into usage.
    """
    if isinstance(usage, dict):
        raw = cast(dict[Any, Any], usage)
    else:
        base = getattr(usage, "__dict__", None)
        extra = getattr(usage, "model_extra", None)
        if not isinstance(extra, dict):
            extra = None
        if not base and not extra:
            return {}
        raw = {
            **(cast(dict[Any, Any], base) if isinstance(base, dict) else {}),
            **(cast(dict[Any, Any], extra) if isinstance(extra, dict) else {}),
        }
    return {str(k): v for k, v in raw.items() if not (isinstance(k, str) and k.startswith("_"))}


def usage_counters(usage: Any) -> dict[str, int] | None:
    """Return flat token counters from any shape a usage payload arrives in.

    Three shapes reach the same readers: a provider's own usage payload, the
    product's per-Run usage record (the counters under ``usage_details`` with child
    and inclusive breakdowns beside them), and a Session Entry's recorded usage,
    which is whichever of the two its writer had (an Answer turn the Fast path of an older
    release wrote carries the per-Run record, and the last release's wrote the provider's
    counters). Unwrapping here is what keeps that record from being read as if it were the
    provider's counters.
    """
    if isinstance(usage, Mapping):
        usage_map = cast(Mapping[str, Any], usage)
        nested = usage_map.get("usage_details")
        if isinstance(nested, Mapping):
            return usage_to_dict(nested)
    return usage_to_dict(usage)


def provider_input_tokens(usage: Mapping[str, int] | None) -> int | None:
    """Return the total prompt tokens one provider billed, or None when unstated.

    The counters are provider-specific dialects of the same fact. A total
    ``prompt_tokens`` already includes whatever the provider cached; Anthropic's
    ``input_tokens`` excludes its cache siblings, so the cache reads and writes are
    added back. This is the number a prefix cache is measured against, never an
    approximation of it.
    """
    if not usage:
        return None
    total = _first_int(usage, ("prompt_tokens",))
    if total is not None:
        return total
    uncached = _first_int(usage, ("input_tokens",))
    if uncached is None:
        return None
    return uncached + sum(
        value
        for value in (
            _first_int(usage, ("cache_read_input_tokens", "prompt_cache_hit_tokens")),
            _first_int(usage, ("cache_creation_input_tokens", "prompt_cache_miss_tokens")),
        )
        if value is not None
    )


def provider_output_tokens(usage: Mapping[str, int] | None) -> int | None:
    """Return the completion tokens one provider billed, or None when unstated.

    Reasoning counts inside it: OpenAI, Anthropic and the Responses wire count it in
    their output counter, and the Gemini adapter folds its thought tokens into
    ``completion_tokens`` to match.
    """
    if not usage:
        return None
    return _first_int(usage, ("completion_tokens", "output_tokens"))


def provider_total_tokens(usage: Mapping[str, int] | None) -> int | None:
    """Return the total one provider states for the call, or None when it states none."""
    if not usage:
        return None
    return _first_int(usage, ("total_tokens",))


def _first_int(usage: Mapping[str, int], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def provider_cache_hit_tokens(usage: Mapping[str, int] | None) -> int | None:
    """Return the prompt tokens one provider served from a prefix cache.

    None means the provider does not report caching at all, which is a different
    fact from a reported zero.
    """
    if not usage:
        return None
    return _first_int(
        usage,
        (
            "prompt_tokens_details.cached_tokens",
            "input_tokens_details.cached_tokens",
            "prompt_cache_hit_tokens",
            "cache_read_input_tokens",
            "cached_content_tokens",
        ),
    )


def provider_cache_write_tokens(usage: Mapping[str, int] | None) -> int | None:
    """Return the prompt tokens one provider wrote to a prefix cache this call.

    Anthropic bills a write apart from the prompt and states it beside ``input_tokens``; OpenAI
    states its own inside the prompt it counts. A provider that states none (DeepSeek, Gemini)
    gives None, which is a different fact from a reported zero.
    """
    if not usage:
        return None
    return _first_int(
        usage,
        (
            "cache_creation_input_tokens",
            "prompt_tokens_details.cache_write_tokens",
            "input_tokens_details.cache_write_tokens",
        ),
    )


#: How long a provider that caches keeps an entry when the request does not ask for more: Anthropic's
#: default five minutes, and OpenAI's five to ten idle ones, the shortest a supported provider
#: documents. DeepSeek keeps its cache longer, and a miss there after a pause goes unjudged.
CACHE_LIFETIME = datetime.timedelta(minutes=5)
#: What an Anthropic breakpoint that asks for ``ttl: "1h"`` is given.
CACHE_LIFETIME_HOUR = datetime.timedelta(hours=1)


def provider_cache_lifetime(usage: Mapping[str, int] | None) -> datetime.timedelta:
    """Return how long the prefix one call billed can be trusted to live in its provider's cache.

    The call states it itself: Anthropic breaks the tokens it wrote into the lifetimes they were
    asked for, so a write at one hour says the endpoint kept the request's word, which a gateway
    that ignores the field would not. A call that wrote nothing, or states no breakdown, says
    nothing, and is trusted for the shortest life any provider gives, so that a pause longer than
    that is never mistaken for a regression.
    """
    hour = _first_int(usage, ("cache_creation.ephemeral_1h_input_tokens",)) if usage else None
    return CACHE_LIFETIME_HOUR if hour else CACHE_LIFETIME


def provider_usage_buckets(usage: Mapping[str, Any]) -> dict[str, int]:
    """Map one provider's counters onto the usage buckets an observation exports.

    The GenAI registry states that ``gen_ai.usage.input_tokens`` *"SHOULD include
    all types of input tokens, including cached tokens"*, and that
    ``gen_ai.usage.cache_read.input_tokens`` *"SHOULD be included in
    ``gen_ai.usage.input_tokens``"*. The buckets therefore **nest** rather than
    partition:

    - ``input`` — the whole prompt, the cache hit inside it.
    - ``cache_read_input_tokens`` — the subset of that prompt a provider-managed
      cache served (omitted when the provider reports no caching at all, which is
      a different fact from a reported zero).
    - ``cache_write_input_tokens`` — the subset of it the call wrote to such a cache,
      which a provider that caches where the request marks bills at its own rate
      (omitted likewise when the call wrote none).
    - ``output`` — the completion with its reasoning.
    - ``total`` — the total the provider states or, when it states none, the sum
      of the *top-level* buckets: ``input + output``. A subset must not be added
      to the whole it is inside, or a cache hit would be counted twice.

    A consumer that wants the *fresh* prompt tokens — what a price table prices at
    the uncached rate — derives ``input - cache_read_input_tokens``. Nothing here
    redefines the registry's key to mean the exclusive count, because a consumer
    that sums ``input`` across spans must get the prompt total.

    Which counter holds what, in each dialect, is this module's knowledge alone:
    :func:`provider_input_tokens` already adds Anthropic's cache reads and writes
    back in, since that wire states them *beside* ``input_tokens``, while OpenAI,
    DeepSeek, Gemini and the Responses wire count a cache hit inside the prompt.
    """
    prompt = provider_input_tokens(usage)
    cached = provider_cache_hit_tokens(usage) or 0
    written = provider_cache_write_tokens(usage) or 0
    output = provider_output_tokens(usage)

    buckets: dict[str, int] = {}
    if prompt is not None:
        buckets["input"] = prompt
    if cached:
        buckets["cache_read_input_tokens"] = cached
    if written:
        buckets["cache_write_input_tokens"] = written
    if output is not None:
        buckets["output"] = output
    total = provider_total_tokens(usage)
    if not buckets and total is None:
        # An unknown provider dialect contributes no bucket: a price table keys on
        # the buckets it knows, and arbitrary keys would silently price nothing.
        logger.debug("No recognized usage keys in provider usage payload")
        return buckets
    # The cache read and write are subsets of `input`, so only the top-level buckets sum.
    top_level = sum(value for bucket, value in buckets.items() if bucket in {"input", "output"})
    buckets["total"] = top_level if total is None else total
    return buckets


def usage_to_dict(usage: Any) -> dict[str, int] | None:
    """Extract integer token counters from a provider usage payload.

    Allow-list-free and provider-agnostic: every integer field is captured, so
    flat counters (DeepSeek ``prompt_cache_hit_tokens``, Anthropic
    ``cache_read_input_tokens``, Gemini ``total_thought_tokens``) and future
    fields surface automatically. One level of nested ``*_details`` /
    ``cache_creation`` objects is flattened to ``parent.child`` keys.
    """
    if usage is None:
        return None
    result: dict[str, int] = {}
    for key, value in usage_mapping(usage).items():
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            result[key] = value
            continue
        for sub_key, sub_value in usage_mapping(value).items():
            if isinstance(sub_value, int) and not isinstance(sub_value, bool):
                result[f"{key}.{sub_key}"] = sub_value
    return result or None


def capture_stream_usage(
    holder: dict[str, Any] | None,
    usage: Any,
    *,
    cost_fn: Callable[[Any], dict[str, float] | None] | None = None,
) -> None:
    """Record a streaming call's usage/cost into a per-call holder, best-effort.

    ``holder`` is created once per streaming request by the tracing layer, so
    there is no shared provider state (safe under concurrency). Parsing failures
    are swallowed — streaming usage is optional observability and must never
    break the stream.
    """
    if holder is None or usage is None:
        return
    try:
        details = usage_to_dict(usage)
    except AttributeError, TypeError:
        details = None
    if details:
        holder["usage_details"] = details
    if cost_fn is None:
        return
    try:
        cost = cost_fn(usage)
    except AttributeError, TypeError:
        cost = None
    if cost:
        holder["cost_details"] = cost


def capture_served_model(holder: dict[str, Any] | None, model: object) -> None:
    """Record the model name a streaming call's server stated, when it stated a plain one.

    The holder is the wrapper's, one per request, like the usage a stream captures. The name
    is a note about the call and never usage: it is kept apart from the counters so nothing
    that sums them can meet it.
    """
    name = served_model_name(model)
    if holder is not None and name is not None:
        holder["served_model"] = name


@asynccontextmanager
async def closing_stream[S](stream: S) -> AsyncGenerator[S]:
    """Close one SDK response stream however its consumer leaves it.

    The OpenAI, Anthropic and Gemini SDK streams release their HTTP response only
    when read to the end or closed. A consumer that stops early, fails, or is
    cancelled would otherwise leave the response open until garbage collection
    happens to finalize it.

    While the stream is already unwinding, a failure to close it is logged and
    the original exception, cancellation included, keeps propagating.
    """
    try:
        yield stream
    except BaseException:
        try:
            await _close_stream(stream)
        except Exception:
            logger.warning("Failed to close a provider stream while unwinding", exc_info=True)
        raise
    await _close_stream(stream)


async def _close_stream(stream: object) -> None:
    close = getattr(stream, "aclose", None) or getattr(stream, "close", None)
    if callable(close):
        result = close()
        if inspect.isawaitable(result):
            await result


class CompletionOutput(str):
    """Completion text with optional observability metadata.

    The value is a plain string for every caller that reads only the text, LightRAG's
    model function among them, while a provider attaches token usage, cost, and the
    normalized stop reason for the adapters that read those.
    """

    usage_details: dict[str, int] | None
    cost_details: dict[str, float] | None
    stop_reason: ToolStopReason | None
    reasoning: str

    def __new__(
        cls,
        text: str,
        *,
        usage_details: dict[str, int] | None = None,
        cost_details: dict[str, float] | None = None,
        stop_reason: ToolStopReason | None = None,
        reasoning: str = "",
    ) -> CompletionOutput:
        value = str.__new__(cls, text)
        value.usage_details = usage_details
        value.cost_details = cost_details
        value.stop_reason = stop_reason
        value.reasoning = reasoning
        return value


class CompletionProvider(ABC):
    """Abstract base for LLM completion providers.

    All providers accept messages in OpenAI format:
    [{"role": "system"|"user"|"assistant", "content": str | list}]

    Each implementation converts internally to its SDK's native format.

    Lifecycle: callers SHOULD ``await provider.aclose()`` when done to
    release SDK clients and connection pools.  Skipping it is safe for
    ephemeral use (the SDK eventually garbage-collects), but long-lived
    server processes that create many provider instances will leak
    connections.
    """

    @property
    def marks_cache_prefix(self) -> bool:
        """Whether this wire caches a prompt prefix where the request marks it, so that a tool
        turn is told where the prefix a Run repeats ends (``stable_prefix``). A wire that caches
        by the bytes it is sent leaves this False and its requests carry nothing for the cache."""
        return False

    @property
    def supports_prompt_cache_key(self) -> bool:
        """Whether this wire routes prompt-cache affinity by a caller-supplied opaque key
        (``prompt_cache_key`` on OpenAI or ``session_id`` on OpenRouter) while staying
        stateless."""
        return False

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        api_family: ApiFamily = "chat_completion",
        timeout: float = 120.0,
        max_retries: int = 3,
        request_headers: Mapping[str, str] | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._api_family = api_family
        self._timeout = timeout
        self._max_retries = max_retries
        self._request_headers = dict(request_headers or {})

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, Any]],
        model: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        model_kwargs: dict[str, Any] | None = None,
    ) -> CompletionOutput:
        raise NotImplementedError

    @abstractmethod
    async def stream(
        self,
        messages: list[dict[str, Any]],
        model: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        model_kwargs: dict[str, Any] | None = None,
        usage_holder: dict[str, Any] | None = None,
    ) -> AsyncGenerator[str]:  # type: ignore[return]
        raise NotImplementedError
        yield ""  # pragma: no cover

    async def complete_tool_turn(
        self,
        messages: list[dict[str, Any]],
        model: str,
        *,
        tools: list[ToolDefinition],
        tool_choice: ToolChoice = "auto",
        temperature: float | None = None,
        max_tokens: int | None = None,
        model_kwargs: dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> AssistantTurn:
        """Run one structured tool-capable turn when the provider supports it.

        ``response_format`` is the form of the turn's final answer, sent beside the tools.
        """
        raise ToolCallingUnavailableError(
            f"{type(self).__name__} does not implement tool-capable turns"
        )

    async def complete_tool_turn_streaming(
        self,
        messages: list[dict[str, Any]],
        model: str,
        *,
        tools: list[ToolDefinition],
        emit_text: Callable[[str], Awaitable[None]],
        emit_reasoning: Callable[[str], Awaitable[None]] | None = None,
        tool_choice: ToolChoice = "auto",
        temperature: float | None = None,
        max_tokens: int | None = None,
        model_kwargs: dict[str, Any] | None = None,
    ) -> AssistantTurn:
        """Complete one tool-capable turn, publishing provider deltas when supported.

        The provider must return the same text that its callbacks concatenate. The
        default deliberately emits nothing, preserving a truthful non-streaming
        fallback for providers without a normalized tool-turn stream. ``emit_reasoning``
        receives the provider's own reasoning deltas; a fallback that cannot stream them
        ignores it rather than replaying the finished turn's reasoning as if it streamed.
        """
        del emit_text, emit_reasoning
        return await self.complete_tool_turn(
            messages,
            model,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            max_tokens=max_tokens,
            model_kwargs=model_kwargs,
        )

    async def stream_tool_text(
        self,
        messages: list[dict[str, Any]],
        model: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model_kwargs: dict[str, Any] | None = None,
        usage_holder: dict[str, Any] | None = None,
    ) -> AsyncGenerator[str]:  # type: ignore[return]
        """Stream final text while replaying a provider-native tool transcript."""
        raise ToolCallingUnavailableError(
            f"{type(self).__name__} does not implement tool transcript streaming"
        )
        yield ""  # pragma: no cover

    async def aclose(self) -> None:
        """Release SDK clients, connection pools, and other resources.

        The default is a no-op. Providers that hold persistent clients
        (OpenAI, Anthropic, Gemini, etc.) override this.
        """
        return


__all__ = [
    "CACHE_LIFETIME",
    "CACHE_LIFETIME_HOUR",
    "CompletionOutput",
    "CompletionProvider",
    "capture_served_model",
    "capture_stream_usage",
    "closing_stream",
    "is_provider_context_overflow",
    "is_provider_reasoning_rejection",
    "is_provider_thinking_history_rejection",
    "provider_cache_hit_tokens",
    "provider_cache_lifetime",
    "provider_cache_write_tokens",
    "provider_input_tokens",
    "provider_output_tokens",
    "provider_status_code",
    "provider_total_tokens",
    "provider_usage_buckets",
    "usage_mapping",
    "usage_to_dict",
]
