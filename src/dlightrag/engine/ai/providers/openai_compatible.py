# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible completion provider."""

import json
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import aclosing
from typing import Any

from openai import APIStatusError, AsyncOpenAI, DefaultAsyncHttpxClient

from dlightrag.engine.ai.messages import (
    AssistantTurn,
    ToolCall,
    ToolChoice,
    ToolDefinition,
    ToolStopReason,
    content_with_attachments,
)
from dlightrag.engine.ai.provenance import served_model_name
from dlightrag.engine.ai.providers.base import (
    CompletionOutput,
    CompletionProvider,
    capture_served_model,
    capture_stream_usage,
    closing_stream,
    usage_mapping,
    usage_to_dict,
)
from dlightrag.engine.ai.providers.openai_response import (
    complete_response,
    complete_response_tool_turn,
    complete_response_tool_turn_streaming,
    rejects_prompt_cache_retention,
    stream_response_text,
    supports_extended_openai_cache_retention,
)
from dlightrag.engine.ai.vendor_hosts import (
    DEEPSEEK_HOST,
    is_deepseek_base_url,
    is_official_openai_base_url,
    is_openrouter_base_url,
)
from dlightrag.engine.dependencies import ProviderUnavailableError, TransientDependencyError

logger = logging.getLogger(__name__)


class IncompleteStreamError(ProviderUnavailableError):
    """An OpenAI-compatible SSE stream ended without a terminal finish_reason."""

    def __init__(
        self, message: str = "OpenAI-compatible stream ended without a finish_reason"
    ) -> None:
        TransientDependencyError.__init__(self, "providers", message)


class _ReasoningDetailsAccumulator:
    """Coalesce streaming OpenRouter ``reasoning_details`` deltas by ``(index, id, type)``."""

    _APPENDABLE_FIELDS = ("text", "summary", "data")

    def __init__(self) -> None:
        self._items: list[Any] = []
        self._by_key: dict[tuple[Any, Any, Any], dict[str, Any]] = {}
        self._by_index_type: dict[tuple[Any, Any], dict[str, Any]] = {}

    @property
    def items(self) -> list[Any]:
        return self._items

    def extend(self, incoming: list[Any]) -> None:
        for raw in incoming:
            if not isinstance(raw, Mapping):
                self._items.append(raw)
                continue
            item = dict(raw)
            idx = item.get("index")
            item_id = item.get("id")
            item_type = item.get("type")
            if not (
                isinstance(idx, int | str | None)
                and isinstance(item_id, str | int | None)
                and isinstance(item_type, str | None)
            ):
                self._items.append(item)
                continue
            key = (idx, item_id, item_type)
            target = self._by_key.get(key)
            if target is None and item_id is None and idx is not None:
                target = self._by_index_type.get((idx, item_type))
            if target is None:
                self._items.append(item)
                self._by_key[key] = item
                if idx is not None:
                    self._by_index_type[(idx, item_type)] = item
                continue
            for field in self._APPENDABLE_FIELDS:
                if field not in item:
                    continue
                value = item[field]
                if isinstance(value, str):
                    existing = target.get(field)
                    target[field] = existing + value if isinstance(existing, str) else value
                elif value is not None and target.get(field) is None:
                    target[field] = value
            sig = item.get("signature")
            if isinstance(sig, str) and sig:
                existing_sig = target.get("signature")
                if not existing_sig:
                    target["signature"] = sig
                elif isinstance(existing_sig, str) and sig != existing_sig:
                    target["signature"] = existing_sig + sig
            for field, value in item.items():
                if field in self._APPENDABLE_FIELDS or field == "signature":
                    continue
                if target.get(field) is None and value is not None:
                    target[field] = value


def _merge_tool_call_field(existing: str, chunk: str) -> str:
    """Accumulate a streamed tool-call ``id`` or ``name`` without duplicating repeated values."""
    if not chunk:
        return existing
    if not existing:
        return chunk
    if chunk == existing:
        return existing
    if chunk.startswith(existing):
        return chunk
    return existing + chunk


_PROMPT_CACHE_KEY_MAX_LEN = 64
_EXTENDED_CACHE_RETENTION = "24h"
#: OpenRouter model families that require explicit ``cache_control`` breakpoints rather than
#: automatic/implicit prefix caching (OpenRouter Prompt Caching documentation).
_OPENROUTER_EXPLICIT_CACHE_PREFIXES = ("anthropic/", "qwen/")
_EPHEMERAL_CACHE_CONTROL: dict[str, str] = {"type": "ephemeral"}
#: Where DeepSeek holds a reply to its schema; see :meth:`OpenAICompatibleProvider._client_for`.
_DEEPSEEK_STRICT_BASE_URL = f"https://{DEEPSEEK_HOST}/beta"

_UNSUPPORTED_PARAMETER_MARKERS = (
    "invalid parameter",
    "not permitted",
    "not supported",
    "unsupported",
    "unrecognized",
    "unknown",
    "unexpected",
)


def _rejects_stream_options(exc: APIStatusError) -> bool:
    body = exc.body if isinstance(exc.body, dict) else {}
    raw_error = body.get("error")
    error: dict[str, Any] = raw_error if isinstance(raw_error, dict) else {}
    parameter = exc.param or body.get("param") or error.get("param")
    if str(parameter or "").casefold() == "stream_options":
        return True
    details = body.get("detail")
    if isinstance(details, list):
        for detail in details:
            if not isinstance(detail, dict):
                continue
            location = detail.get("loc")
            if isinstance(location, list) and any(
                str(part).casefold() == "stream_options" for part in location
            ):
                return True
    messages = (exc.message, body.get("message"), error.get("message"))
    text = " ".join(str(message) for message in messages if message).casefold()
    return "stream_options" in text and any(
        marker in text for marker in _UNSUPPORTED_PARAMETER_MARKERS
    )


def _cost_to_dict(usage: Any) -> dict[str, float] | None:
    if usage is None:
        return None
    cost = usage_mapping(usage).get("cost")
    if isinstance(cost, int | float) and not isinstance(cost, bool):
        return {"total": float(cost)}
    return None


def _openai_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project Engine messages onto OpenAI-compatible wire messages.

    A tool batch stays contiguous. An assistant message that carries tool calls must be
    answered by exactly those tool messages before any other role, and the tool role
    cannot carry pixels, so attachment images wait for the end of their batch and ride
    in one user message. Attaching them to each result instead would end the batch early:
    the provider then sees fewer tool messages than calls and rejects the whole request
    with HTTP 400 ("insufficient tool messages following tool_calls message"), which is
    how a single image-bearing result made every later request on a session fail.
    """
    converted, _ = _openai_tool_messages_with_stable(messages, None)
    return converted


def _openai_tool_messages_with_stable(
    messages: list[dict[str, Any]],
    stable_prefix: int | None,
) -> tuple[list[dict[str, Any]], int | None]:
    """Project messages onto OpenAI-compatible wire format and map ``stable_prefix`` across
    any flushed tool-image user messages."""
    converted: list[dict[str, Any]] = []
    pending_images: list[dict[str, Any]] = []
    converted_stable: int | None = 0 if stable_prefix == 0 else None

    def flush_images() -> None:
        if pending_images:
            converted.append({"role": "user", "content": list(pending_images)})
            pending_images.clear()

    for index, message in enumerate(messages):
        native = {
            key: value
            for key, value in message.items()
            if key not in {"provider_state", "is_error", "attachments"}
        }
        state = message.get("provider_state")
        if message.get("role") == "assistant" and isinstance(state, dict):
            for key in ("reasoning_content", "reasoning_details"):
                if key in state:
                    native[key] = state[key]
        # Empty tool-call arrays are invalid on strict OpenAI-compatible
        # endpoints; drop them instead of forwarding an empty list.
        if native.get("role") == "assistant" and native.get("tool_calls") == []:
            native.pop("tool_calls", None)
        if native.get("role") == "user" and message.get("attachments"):
            native["content"] = content_with_attachments(message)
        if message.get("role") != "tool":
            flush_images()
            if stable_prefix is not None and index == stable_prefix and converted_stable is None:
                converted_stable = len(converted)
        converted.append(native)
        if message.get("role") == "tool":
            for attachment in message.get("attachments") or ():
                if isinstance(attachment, dict) and attachment.get("data_url"):
                    # Tool pixels are not tool-role instructions and must not use
                    # repository-private wire fields.
                    pending_images.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": str(attachment["data_url"])},
                        }
                    )
        if (
            stable_prefix is not None
            and index + 1 == stable_prefix
            and message.get("role") != "tool"
            and converted_stable is None
        ):
            converted_stable = len(converted)
    flush_images()
    if stable_prefix is not None and converted_stable is None:
        converted_stable = len(converted)
    return converted, converted_stable


def _is_openrouter_explicit_cache_model(model: str) -> bool:
    """Whether an OpenRouter model slug requires explicit ``cache_control`` breakpoints."""
    return model.strip().casefold().startswith(_OPENROUTER_EXPLICIT_CACHE_PREFIXES)


def _mark_openai_message_cache_control(message: dict[str, Any]) -> dict[str, Any] | None:
    """Attach ``cache_control: {"type": "ephemeral"}`` to the last non-empty text block of a
    message whose OpenAI Chat Completions wire schema safely accepts content-block arrays
    (``system``, ``user``, or ``assistant`` without ``tool_calls``).

    ``role == "tool"`` messages and ``assistant`` turns with ``tool_calls`` are never converted
    to content-block arrays because OpenRouter's ``ToolResponseMessage`` / Anthropic / Qwen /
    Bedrock / Vertex schemas reject array-typed tool contents."""
    role = message.get("role")
    if role not in {"system", "user", "assistant"}:
        return None
    if role == "assistant" and message.get("tool_calls"):
        return None
    content = message.get("content")
    if isinstance(content, str):
        if not content:
            return None
        return {
            **message,
            "content": [
                {
                    "type": "text",
                    "text": content,
                    "cache_control": dict(_EPHEMERAL_CACHE_CONTROL),
                }
            ],
        }
    if not isinstance(content, list) or not content:
        return None
    for index in range(len(content) - 1, -1, -1):
        block = content[index]
        if isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
            updated = [
                {**item, "cache_control": dict(_EPHEMERAL_CACHE_CONTROL)} if i == index else item
                for i, item in enumerate(content)
            ]
            return {**message, "content": updated}
    return None


def _apply_openrouter_explicit_cache(
    call_kwargs: dict[str, Any],
    *,
    stable_prefix: int | None,
) -> None:
    """Apply OpenRouter explicit prompt caching for ``anthropic/*`` and ``qwen/*`` models.

    - Marks the leading ``system`` message so the static prompt prefix survives compaction.
    - When no volatile tail trails the request (``stable_prefix is None`` or covers all
      messages), also sets top-level ``cache_control: {"type": "ephemeral"}`` in ``extra_body``
      so OpenRouter automatically anchors the final cacheable block (including tool results).
    - When a volatile suffix trails (visual lane or ephemeral repair envelope), omits top-level
      ``cache_control`` and instead marks the last wire-safe message (``user``, or ``assistant``
      without ``tool_calls`` — never ``tool`` messages) inside ``stable_prefix`` so the volatile
      suffix is never cached and OpenRouter's ``ToolResponseMessage`` schema stays valid.
    """
    messages = call_kwargs.get("messages")
    if not isinstance(messages, list) or not messages:
        return
    updated = list(messages)
    for index, msg in enumerate(updated):
        if isinstance(msg, dict) and msg.get("role") == "system":
            marked = _mark_openai_message_cache_control(msg)
            if marked is not None:
                updated[index] = marked
    if stable_prefix is None or stable_prefix >= len(updated):
        extra = dict(call_kwargs.get("extra_body") or {})
        extra.setdefault("cache_control", dict(_EPHEMERAL_CACHE_CONTROL))
        call_kwargs["extra_body"] = extra
    else:
        limit = max(0, min(stable_prefix, len(updated)))
        for index in range(limit - 1, -1, -1):
            msg = updated[index]
            if isinstance(msg, dict) and msg.get("role") != "system":
                marked = _mark_openai_message_cache_control(msg)
                if marked is not None:
                    updated[index] = marked
                    break
    call_kwargs["messages"] = updated


def _openai_tool_payload(tools: list[ToolDefinition]) -> list[dict[str, Any]]:
    """Project tool definitions with an explicit non-strict contract.

    Agent tool schemas keep optional and mutually exclusive properties (a
    locator is exactly one of several), so they are deliberately not normalized
    into the strict subset: strict mode materializes every property and would
    turn "one of these" into "all of these". Chat Completions is non-strict by
    default, but a wire that attempts strict mode when the field is absent would
    silently rewrite arguments instead of failing, so the intent is stated here
    rather than left to a default.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
                "strict": False,
            },
        }
        for tool in tools
    ]


def _openai_provider_state(message: Any) -> dict[str, Any] | None:
    extras = getattr(message, "model_extra", None) or {}
    state = {
        key: extras[key] for key in ("reasoning_content", "reasoning_details") if key in extras
    }
    return state or None


class OpenAICompatibleProvider(CompletionProvider):
    """OpenAI-compatible Chat or Response transport selected by API Family.

    Chat supports OpenAI, Azure OpenAI, Ollama, Xinference, MiniMax, Qwen and
    OpenRouter. Response support is deliberately narrower and remains stateless.
    ``model_kwargs`` are routed to ``extra_body`` for provider extensions; on
    Response requests, product-owned policy fields are rejected first.

    Tracks ``last_reasoning`` — the ``reasoning_content`` from the most
    recent completion or stream call, for optional display or observability.
    That attribute is a read-only mirror, never the transport.

    Reasoning that must survive a tool loop travels in ``provider_state``: a
    tool turn stores the provider's own ``reasoning_content`` and
    ``reasoning_details``, and :func:`_openai_tool_messages` echoes them back
    verbatim, because signed or opaque reasoning state breaks a tool loop when
    it is rebuilt or filtered.  Current thinking-mode endpoints require that
    echo on tool turns; only non-tool turns may drop it.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._client: AsyncOpenAI | None = None
        self._strict_client: AsyncOpenAI | None = None

    @property
    def marks_cache_prefix(self) -> bool:
        """OpenRouter Chat Completions receives ``stable_prefix`` so explicit-cache model
        families (``anthropic/*``, ``qwen/*``) place breakpoints before any volatile tail."""
        return self._api_family == "chat_completion" and is_openrouter_base_url(self._base_url)

    @property
    def supports_prompt_cache_key(self) -> bool:
        """Both official OpenAI (Chat and Responses via ``prompt_cache_key``) and OpenRouter
        (Chat and Responses via sticky-routing ``session_id``) support stateless cache-affinity
        routing keys."""
        return is_official_openai_base_url(self._base_url) or is_openrouter_base_url(self._base_url)

    async def aclose(self) -> None:
        if self._client is not None:
            # The /beta copy shares this client's connection pool, so closing it closes both.
            await self._client.close()
            self._client = None
            self._strict_client = None

    @staticmethod
    def _extract_reasoning(message: Any) -> str:
        """Extract ``reasoning_content`` from an OpenAI SDK message object."""
        extras = getattr(message, "model_extra", None) or {}
        rc = extras.get("reasoning_content")
        return str(rc) if isinstance(rc, str) else ""

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                timeout=self._timeout,
                max_retries=self._max_retries,
                default_headers=self._request_headers or None,
                http_client=DefaultAsyncHttpxClient(follow_redirects=False),
            )
        return self._client

    def _client_for(self, response_format: dict[str, Any] | None) -> AsyncOpenAI:
        """The client that sends a request carrying ``response_format``.

        DeepSeek enforces a ``json_schema`` response format only under ``/beta``; at its other
        addresses it accepts the format and ignores the schema. That was observed with live calls
        to ``deepseek-flash`` on 2026-12-24 and is not documented by DeepSeek, so every reply is
        still validated. Only such a request goes there, through a copy that shares the
        Connection's pool, credential and headers; the Connection's fingerprint, catalogue entry
        and telemetry are unchanged.
        """
        client = self._get_client()
        if (
            response_format is None
            or response_format.get("type") != "json_schema"
            or not is_deepseek_base_url(self._base_url)
        ):
            return client
        if self._strict_client is None:
            self._strict_client = client.with_options(base_url=_DEEPSEEK_STRICT_BASE_URL)
        return self._strict_client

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
        if self._api_family == "response":
            return await complete_response(
                self._client_for(response_format),
                messages,
                model,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                model_kwargs=model_kwargs,
                official_openai=is_official_openai_base_url(self._base_url),
                openrouter=is_openrouter_base_url(self._base_url),
            )
        call_kwargs: dict[str, Any] = {"model": model, "messages": _openai_tool_messages(messages)}
        if temperature is not None:
            call_kwargs["temperature"] = temperature
        if max_tokens is not None:
            call_kwargs["max_tokens"] = max_tokens
        if response_format is not None:
            call_kwargs["response_format"] = response_format
        if model_kwargs:
            call_kwargs["extra_body"] = model_kwargs
        client = self._client_for(response_format)
        response = await client.chat.completions.create(**call_kwargs)
        choice = response.choices[0]
        message = choice.message
        self.last_reasoning = self._extract_reasoning(message)
        return CompletionOutput(
            message.content or "",
            usage_details=usage_to_dict(getattr(response, "usage", None)),
            cost_details=_cost_to_dict(getattr(response, "usage", None)),
            stop_reason=_openai_stop_reason(
                getattr(choice, "finish_reason", None),
                has_tool_calls=False,
            ),
        )

    def _apply_chat_tool_cache_options(
        self,
        call_kwargs: dict[str, Any],
        *,
        model: str,
        prompt_cache_key: str | None,
        stable_prefix: int | None,
    ) -> None:
        """Attach provider-scoped cache routing and retention options on Chat tool turns."""
        if is_official_openai_base_url(self._base_url):
            if prompt_cache_key:
                call_kwargs["prompt_cache_key"] = prompt_cache_key[:_PROMPT_CACHE_KEY_MAX_LEN]
            if supports_extended_openai_cache_retention(model):
                call_kwargs["prompt_cache_retention"] = _EXTENDED_CACHE_RETENTION
        elif is_openrouter_base_url(self._base_url):
            if prompt_cache_key:
                extra = dict(call_kwargs.get("extra_body") or {})
                extra.setdefault("session_id", prompt_cache_key)
                call_kwargs["extra_body"] = extra
            if _is_openrouter_explicit_cache_model(model):
                _apply_openrouter_explicit_cache(call_kwargs, stable_prefix=stable_prefix)

    async def _create_chat_completion(self, call_kwargs: dict[str, Any]) -> Any:
        """Execute a non-streaming Chat Completions call with ``prompt_cache_retention``
        rejection fallback."""
        client = self._client_for(call_kwargs.get("response_format"))
        try:
            return await client.chat.completions.create(**call_kwargs)
        except APIStatusError as exc:
            if "prompt_cache_retention" not in call_kwargs or not rejects_prompt_cache_retention(
                exc
            ):
                raise
            logger.debug(
                "prompt_cache_retention rejected by Chat endpoint; retrying without it",
                exc_info=True,
            )
            fallback = {k: v for k, v in call_kwargs.items() if k != "prompt_cache_retention"}
            return await client.chat.completions.create(**fallback)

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
        stable_prefix: int | None = None,
        prompt_cache_key: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> AssistantTurn:
        if self._api_family == "response":
            return await complete_response_tool_turn(
                self._client_for(response_format),
                messages,
                model,
                tools=tools,
                tool_choice=tool_choice,
                temperature=temperature,
                max_tokens=max_tokens,
                model_kwargs=model_kwargs,
                response_format=response_format,
                prompt_cache_key=prompt_cache_key,
                official_openai=is_official_openai_base_url(self._base_url),
                openrouter=is_openrouter_base_url(self._base_url),
            )
        converted, converted_stable = _openai_tool_messages_with_stable(messages, stable_prefix)
        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": converted,
        }
        if response_format is not None:
            call_kwargs["response_format"] = response_format
        if tools:
            call_kwargs["tools"] = _openai_tool_payload(tools)
            call_kwargs["tool_choice"] = tool_choice
        if temperature is not None:
            call_kwargs["temperature"] = temperature
        if max_tokens is not None:
            call_kwargs["max_tokens"] = max_tokens
        if model_kwargs:
            call_kwargs["extra_body"] = dict(model_kwargs)
        self._apply_chat_tool_cache_options(
            call_kwargs,
            model=model,
            prompt_cache_key=prompt_cache_key,
            stable_prefix=converted_stable,
        )

        response = await self._create_chat_completion(call_kwargs)
        choice = response.choices[0]
        message = choice.message
        self.last_reasoning = self._extract_reasoning(message)
        normalized_calls = tuple(
            _openai_tool_call(call) for call in (getattr(message, "tool_calls", None) or ())
        )
        stop_reason = _openai_stop_reason(
            getattr(choice, "finish_reason", None),
            has_tool_calls=bool(normalized_calls),
        )
        usage = getattr(response, "usage", None)
        return AssistantTurn(
            text=str(getattr(message, "content", None) or ""),
            reasoning=self.last_reasoning,
            tool_calls=normalized_calls,
            stop_reason=stop_reason,
            usage_details=usage_to_dict(usage),
            cost_details=_cost_to_dict(usage),
            provider_state=_openai_provider_state(message),
            served_model=served_model_name(getattr(response, "model", None)),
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
        stable_prefix: int | None = None,
        prompt_cache_key: str | None = None,
    ) -> AssistantTurn:
        if self._api_family == "response":
            return await complete_response_tool_turn_streaming(
                self._get_client(),
                messages,
                model,
                tools=tools,
                emit_text=emit_text,
                emit_reasoning=emit_reasoning,
                tool_choice=tool_choice,
                temperature=temperature,
                max_tokens=max_tokens,
                model_kwargs=model_kwargs,
                prompt_cache_key=prompt_cache_key,
                official_openai=is_official_openai_base_url(self._base_url),
                openrouter=is_openrouter_base_url(self._base_url),
            )
        converted, converted_stable = _openai_tool_messages_with_stable(messages, stable_prefix)
        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": converted,
            "stream": True,
        }
        if tools:
            call_kwargs["tools"] = _openai_tool_payload(tools)
            call_kwargs["tool_choice"] = tool_choice
        if temperature is not None:
            call_kwargs["temperature"] = temperature
        if max_tokens is not None:
            call_kwargs["max_tokens"] = max_tokens
        if model_kwargs:
            call_kwargs["extra_body"] = dict(model_kwargs)
        self._apply_chat_tool_cache_options(
            call_kwargs,
            model=model,
            prompt_cache_key=prompt_cache_key,
            stable_prefix=converted_stable,
        )

        response = await self._open_stream(call_kwargs)
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        reasoning_details = _ReasoningDetailsAccumulator()
        call_parts: dict[int, dict[str, str]] = {}
        finish_reason: Any = None
        usage: Any = None
        served: Any = None
        async with closing_stream(response):
            async for chunk in response:
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage = chunk_usage
                served = getattr(chunk, "model", None) or served
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                choice = choices[0]
                chunk_finish = getattr(choice, "finish_reason", None)
                if isinstance(chunk_finish, str) and chunk_finish:
                    finish_reason = chunk_finish
                delta = choice.delta
                extras = getattr(delta, "model_extra", None) or {}
                reasoning = extras.get("reasoning_content")
                if isinstance(reasoning, str) and reasoning:
                    reasoning_parts.append(reasoning)
                    if emit_reasoning is not None:
                        await emit_reasoning(reasoning)
                details = extras.get("reasoning_details")
                if isinstance(details, list):
                    reasoning_details.extend(details)
                content = getattr(delta, "content", None)
                if isinstance(content, str) and content:
                    text_parts.append(content)
                    await emit_text(content)
                for position, raw_call in enumerate(getattr(delta, "tool_calls", None) or ()):
                    index = getattr(raw_call, "index", None)
                    if not isinstance(index, int):
                        index = position
                    parts = call_parts.setdefault(
                        index,
                        {"id": "", "name": "", "arguments": ""},
                    )
                    call_id = getattr(raw_call, "id", None)
                    if isinstance(call_id, str):
                        parts["id"] = _merge_tool_call_field(parts["id"], call_id)
                    function = getattr(raw_call, "function", None)
                    name = getattr(function, "name", None)
                    if isinstance(name, str):
                        parts["name"] = _merge_tool_call_field(parts["name"], name)
                    arguments = getattr(function, "arguments", None)
                    if isinstance(arguments, str):
                        parts["arguments"] += arguments

        if finish_reason is None:
            raise IncompleteStreamError("OpenAI-compatible stream ended without a finish_reason")

        reasoning = "".join(reasoning_parts)
        self.last_reasoning = reasoning
        calls = tuple(
            _openai_tool_call_parts(
                parts["id"],
                parts["name"],
                parts["arguments"],
            )
            for _, parts in sorted(call_parts.items())
        )
        provider_state: dict[str, Any] = {}
        if reasoning:
            provider_state["reasoning_content"] = reasoning
        if reasoning_details.items:
            provider_state["reasoning_details"] = reasoning_details.items
        return AssistantTurn(
            text="".join(text_parts),
            reasoning=reasoning,
            tool_calls=calls,
            stop_reason=_openai_stop_reason(finish_reason, has_tool_calls=bool(calls)),
            usage_details=usage_to_dict(usage),
            cost_details=_cost_to_dict(usage),
            provider_state=provider_state or None,
            served_model=served_model_name(served),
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
    ) -> AsyncGenerator[str]:  # type: ignore[override]
        stream = self.stream(
            messages,
            model,
            temperature=temperature,
            max_tokens=max_tokens,
            model_kwargs=model_kwargs,
            usage_holder=usage_holder,
        )
        async with aclosing(stream):
            async for token in stream:
                yield token

    async def _open_stream(self, call_kwargs: dict[str, Any]) -> Any:
        """Open a streaming completion, requesting token usage when supported.

        ``stream_options={"include_usage": True}`` is the OpenAI-standard way to
        get a final usage chunk, and ``prompt_cache_retention`` requests extended
        prefix retention on eligible OpenAI endpoints. Fall back cleanly when an
        endpoint rejects either optional parameter rather than fail the call.
        """
        client = self._client_for(call_kwargs.get("response_format"))
        request = {**call_kwargs, "stream_options": {"include_usage": True}}
        while True:
            try:
                return await client.chat.completions.create(**request)
            except APIStatusError as exc:
                if "prompt_cache_retention" in request and rejects_prompt_cache_retention(exc):
                    logger.debug(
                        "prompt_cache_retention unsupported; streaming without it",
                        exc_info=True,
                    )
                    request = {k: v for k, v in request.items() if k != "prompt_cache_retention"}
                    continue
                if (
                    "stream_options" in request
                    and exc.status_code in {400, 422}
                    and _rejects_stream_options(exc)
                ):
                    logger.debug(
                        "stream_options unsupported; streaming without usage",
                        exc_info=True,
                    )
                    request = {k: v for k, v in request.items() if k != "stream_options"}
                    continue
                raise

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
    ) -> AsyncGenerator[str]:  # type: ignore
        if self._api_family == "response":
            stream = stream_response_text(
                self._client_for(response_format),
                messages,
                model,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                model_kwargs=model_kwargs,
                usage_holder=usage_holder,
                set_reasoning=lambda value: setattr(self, "last_reasoning", value),
                official_openai=is_official_openai_base_url(self._base_url),
                openrouter=is_openrouter_base_url(self._base_url),
            )
            async with aclosing(stream):
                async for token in stream:
                    yield token
            return
        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": _openai_tool_messages(messages),
            "stream": True,
        }
        if temperature is not None:
            call_kwargs["temperature"] = temperature
        if max_tokens is not None:
            call_kwargs["max_tokens"] = max_tokens
        if response_format is not None:
            call_kwargs["response_format"] = response_format
        if model_kwargs:
            call_kwargs["extra_body"] = model_kwargs
        response = await self._open_stream(call_kwargs)
        reasoning_parts: list[str] = []
        finish_reason: Any = None
        usage: Any = None
        served: Any = None
        async with closing_stream(response):
            async for chunk in response:
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage = chunk_usage
                served = getattr(chunk, "model", None) or served
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                choice = choices[0]
                chunk_finish = getattr(choice, "finish_reason", None)
                if isinstance(chunk_finish, str) and chunk_finish:
                    finish_reason = chunk_finish
                delta = choice.delta
                extras = getattr(delta, "model_extra", None) or {}
                rc = extras.get("reasoning_content")
                if isinstance(rc, str) and rc:
                    reasoning_parts.append(rc)
                if delta.content is not None:
                    yield delta.content
        self.last_reasoning = "".join(reasoning_parts)
        capture_stream_usage(usage_holder, usage, cost_fn=_cost_to_dict)
        capture_served_model(usage_holder, served)
        if finish_reason is None:
            raise IncompleteStreamError("OpenAI-compatible stream ended without a finish_reason")


def _openai_tool_call(raw: Any) -> ToolCall:
    function = getattr(raw, "function", None)
    return _openai_tool_call_parts(
        str(getattr(raw, "id", "") or ""),
        str(getattr(function, "name", "") or ""),
        str(getattr(function, "arguments", "") or ""),
    )


def _openai_tool_call_parts(call_id: str, name: str, encoded: str) -> ToolCall:
    try:
        parsed = json.loads(encoded)
        if not isinstance(parsed, dict):
            raise TypeError("tool arguments must be a JSON object")
    except (json.JSONDecodeError, TypeError) as exc:
        return ToolCall(
            id=call_id,
            name=name,
            arguments={},
            argument_error=str(exc),
        )
    return ToolCall(id=call_id, name=name, arguments=parsed)


def _openai_stop_reason(reason: Any, *, has_tool_calls: bool) -> ToolStopReason:
    # The output cap ends a turn whatever it holds; the runtime runs none of its calls.
    if reason == "length":
        return "length"
    if has_tool_calls:
        return "tool_use"
    if reason in {"tool_calls", "function_call"}:
        logger.warning(
            "OpenAI-compatible provider returned finish_reason=%r with no tool calls; "
            "normalizing to 'stop'",
            reason,
        )
    return "stop"
