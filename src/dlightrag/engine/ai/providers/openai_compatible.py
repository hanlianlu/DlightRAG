# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible completion provider."""

import json
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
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
    is_official_openai_base_url,
    stream_response_text,
)

logger = logging.getLogger(__name__)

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
    converted: list[dict[str, Any]] = []
    pending_images: list[dict[str, Any]] = []

    def flush_images() -> None:
        if pending_images:
            converted.append({"role": "user", "content": list(pending_images)})
            pending_images.clear()

    for message in messages:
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
    flush_images()
    return converted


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

    @property
    def supports_prompt_cache_key(self) -> bool:
        return self._api_family == "response" and is_official_openai_base_url(self._base_url)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None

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
                self._get_client(),
                messages,
                model,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                model_kwargs=model_kwargs,
                official_openai=is_official_openai_base_url(self._base_url),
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
        response = await self._get_client().chat.completions.create(**call_kwargs)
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
        prompt_cache_key: str | None = None,
    ) -> AssistantTurn:
        if self._api_family == "response":
            return await complete_response_tool_turn(
                self._get_client(),
                messages,
                model,
                tools=tools,
                tool_choice=tool_choice,
                temperature=temperature,
                max_tokens=max_tokens,
                model_kwargs=model_kwargs,
                prompt_cache_key=prompt_cache_key,
                official_openai=is_official_openai_base_url(self._base_url),
            )
        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": _openai_tool_messages(messages),
        }
        if tools:
            call_kwargs["tools"] = _openai_tool_payload(tools)
            call_kwargs["tool_choice"] = tool_choice
        if temperature is not None:
            call_kwargs["temperature"] = temperature
        if max_tokens is not None:
            call_kwargs["max_tokens"] = max_tokens
        if model_kwargs:
            call_kwargs["extra_body"] = model_kwargs

        response = await self._get_client().chat.completions.create(**call_kwargs)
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
            )
        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": _openai_tool_messages(messages),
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
            call_kwargs["extra_body"] = model_kwargs

        response = await self._open_stream(call_kwargs)
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        reasoning_details: list[Any] = []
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
                if getattr(choice, "finish_reason", None) is not None:
                    finish_reason = choice.finish_reason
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
                        parts["id"] += call_id
                    function = getattr(raw_call, "function", None)
                    name = getattr(function, "name", None)
                    if isinstance(name, str):
                        parts["name"] += name
                    arguments = getattr(function, "arguments", None)
                    if isinstance(arguments, str):
                        parts["arguments"] += arguments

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
        if reasoning_details:
            provider_state["reasoning_details"] = reasoning_details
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
        get a final usage chunk, but not every OpenAI-compatible endpoint accepts
        it. Fall back to a plain stream (no usage) rather than fail the call.
        """
        client = self._get_client()
        try:
            return await client.chat.completions.create(
                **call_kwargs, stream_options={"include_usage": True}
            )
        except APIStatusError as exc:
            if exc.status_code not in {400, 422} or not _rejects_stream_options(exc):
                raise
            # Endpoint rejected stream_options — stream again without usage metadata.
            logger.debug("stream_options unsupported; streaming without usage", exc_info=True)
            return await client.chat.completions.create(**call_kwargs)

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
                self._get_client(),
                messages,
                model,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                model_kwargs=model_kwargs,
                usage_holder=usage_holder,
                set_reasoning=lambda value: setattr(self, "last_reasoning", value),
                official_openai=is_official_openai_base_url(self._base_url),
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
                delta = choices[0].delta
                extras = getattr(delta, "model_extra", None) or {}
                rc = extras.get("reasoning_content")
                if isinstance(rc, str) and rc:
                    reasoning_parts.append(rc)
                if delta.content is not None:
                    yield delta.content
        self.last_reasoning = "".join(reasoning_parts)
        capture_stream_usage(usage_holder, usage, cost_fn=_cost_to_dict)
        capture_served_model(usage_holder, served)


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
    if has_tool_calls or reason in {"tool_calls", "function_call"}:
        return "tool_use"
    return "stop"
