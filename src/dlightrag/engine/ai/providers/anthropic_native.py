# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Anthropic native completion provider."""

import json
import logging
import re
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import aclosing
from typing import Any

from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient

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
    closing_stream,
    usage_to_dict,
)
from dlightrag.engine.ai.structured import json_schema_from_response_format

logger = logging.getLogger(__name__)

_ANTHROPIC_TOP_LEVEL_KEYS = frozenset({"thinking", "output_config", "metadata"})
_DATA_URI_RE = re.compile(r"^data:(image/[^;]+);base64,(.+)$", re.DOTALL)


def _extract_system(messages: list[dict[str, Any]]) -> tuple[str | None, list[dict[str, Any]]]:
    """Extract system messages from OpenAI-format list; return (system, non-system)."""
    system_parts: list[str] = []
    filtered: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "system":
            content = msg.get("content", "")
            if isinstance(content, str):
                system_parts.append(content)
        else:
            filtered.append(msg)
    return ("\n\n".join(system_parts) if system_parts else None), filtered


def _cache_marker() -> dict[str, str]:
    """One Anthropic cache breakpoint. ``ephemeral`` is the only type the API takes, and its
    five-minute life is refreshed by every hit."""
    return {"type": "ephemeral"}


def _with_prompt_cache(call_kwargs: dict[str, Any]) -> None:
    """Mark where Anthropic may cache this request's prefix, in place.

    Anthropic caches nothing by itself: an unmarked request is billed in full, every turn, however
    stable its prefix is. (DeepSeek's cache is automatic instead, which is why ADR 0015 is about
    composing a prefix worth storing rather than about asking for one.) Anthropic's prefix order is
    the Tools, then the system message, then the messages, and one breakpoint caches everything
    before it, so three of the four a request may carry cover the shapes this adapter sends:

    - the last Tool definition, which caches the whole Tool set;
    - the system block, which covers the Tools too and outlives the transcript beneath it — a
      compaction, a fork, or a Run that never saw the earlier messages still reads it;
    - the last content block of the last message, which is the growing transcript: the Run's next
      turn extends exactly that.

    A prefix shorter than the model's own minimum (512 to 4,096 tokens, model by model) is served
    uncached, with no error and nothing charged for the marker, so a short call loses nothing. The
    marker is a block-level one rather than the request-level automatic breakpoint, which the legacy
    Bedrock integration answers with a 400.
    """
    system = call_kwargs.get("system")
    if isinstance(system, str) and system.strip():
        call_kwargs["system"] = [{"type": "text", "text": system, "cache_control": _cache_marker()}]
    tools = call_kwargs.get("tools")
    if isinstance(tools, list) and tools and isinstance(tools[-1], dict):
        call_kwargs["tools"] = [*tools[:-1], {**tools[-1], "cache_control": _cache_marker()}]
    messages = call_kwargs.get("messages")
    if not isinstance(messages, list) or not messages:
        return
    last = messages[-1]
    if not isinstance(last, dict):
        return
    content = last.get("content")
    marked: list[Any] | None = None
    if isinstance(content, str) and content:
        marked = [{"type": "text", "text": content, "cache_control": _cache_marker()}]
    elif isinstance(content, list) and content and isinstance(content[-1], dict):
        marked = [*content[:-1], {**content[-1], "cache_control": _cache_marker()}]
    if marked is not None:
        call_kwargs["messages"] = [*messages[:-1], {**last, "content": marked}]


def _convert_content(content: str | list[Any]) -> str | list[dict[str, Any]]:
    """Convert OpenAI content blocks to Anthropic format."""
    if isinstance(content, str):
        return content
    result: list[dict[str, Any]] = []
    for block in content:
        if isinstance(block, str):
            result.append({"type": "text", "text": block})
        elif block.get("type") == "text":
            result.append({"type": "text", "text": block["text"]})
        elif block.get("type") == "image_url":
            url = (
                block["image_url"]["url"]
                if isinstance(block["image_url"], dict)
                else block["image_url"]
            )
            m = _DATA_URI_RE.match(url)
            if m:
                result.append(
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": m.group(1), "data": m.group(2)},
                    }
                )
            elif isinstance(url, str) and url.startswith("https://"):
                result.append({"type": "image", "source": {"type": "url", "url": url}})
        else:
            result.append(block)
    return result


def _attachment_image_block(data_url: str) -> dict[str, Any]:
    """Encode one tool-attachment data URL as an Anthropic image block."""
    m = _DATA_URI_RE.match(data_url)
    if m:
        return {
            "type": "image",
            "source": {"type": "base64", "media_type": m.group(1), "data": m.group(2)},
        }
    return {"type": "text", "text": "[unsupported attachment]"}


def _anthropic_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            state = message.get("provider_state")
            if isinstance(state, dict):
                thinking_blocks = state.get("thinking_blocks")
                if isinstance(thinking_blocks, list):
                    blocks.extend(
                        dict(block)
                        for block in thinking_blocks
                        if isinstance(block, dict)
                        and block.get("type") in {"thinking", "redacted_thinking"}
                    )
            content = _convert_content(message.get("content", ""))
            if isinstance(content, str):
                if content:
                    blocks.append({"type": "text", "text": content})
            else:
                blocks.extend(content)
            for call in message.get("tool_calls") or ():
                function = call.get("function") or {}
                try:
                    arguments = json.loads(str(function.get("arguments") or "{}"))
                except json.JSONDecodeError:
                    arguments = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": str(call.get("id") or ""),
                        "name": str(function.get("name") or ""),
                        "input": arguments if isinstance(arguments, dict) else {},
                    }
                )
            converted.append({"role": "assistant", "content": blocks})
            continue
        if role == "tool":
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": str(message.get("tool_call_id") or ""),
                "content": str(message.get("content") or ""),
                "is_error": bool(message.get("is_error", False)),
            }
            attachments = [
                attachment
                for attachment in message.get("attachments") or ()
                if isinstance(attachment, dict) and attachment.get("data_url")
            ]
            if attachments:
                block["content"] = [
                    {"type": "text", "text": str(message.get("content") or "")},
                    *(
                        _attachment_image_block(str(attachment["data_url"]))
                        for attachment in attachments
                    ),
                ]
            if (
                converted
                and converted[-1].get("role") == "user"
                and isinstance(converted[-1].get("content"), list)
                and all(item.get("type") == "tool_result" for item in converted[-1]["content"])
            ):
                converted[-1]["content"].append(block)
            else:
                converted.append({"role": "user", "content": [block]})
            continue
        converted.append(
            {
                "role": str(role or "user"),
                "content": _convert_content(content_with_attachments(message)),
            }
        )
    return converted


def _apply_model_kwargs(
    call_kwargs: dict[str, Any],
    model_kwargs: dict[str, Any] | None,
) -> None:
    if not model_kwargs:
        return
    for key in _ANTHROPIC_TOP_LEVEL_KEYS:
        if key not in model_kwargs:
            continue
        value = model_kwargs[key]
        if key == "output_config" and isinstance(value, dict):
            existing = call_kwargs.get(key)
            call_kwargs[key] = {
                **(existing if isinstance(existing, dict) else {}),
                **value,
            }
        else:
            call_kwargs[key] = value
    extra = {
        key: value for key, value in model_kwargs.items() if key not in _ANTHROPIC_TOP_LEVEL_KEYS
    }
    if extra:
        call_kwargs["extra_body"] = extra


def _apply_response_format(
    call_kwargs: dict[str, Any],
    response_format: dict[str, Any] | None,
) -> None:
    if response_format and response_format.get("type") == "json_object":
        raise ValueError("Anthropic native structured output requires json_schema")
    schema = json_schema_from_response_format(response_format)
    if schema is not None:
        call_kwargs["output_config"] = {
            "format": {
                "type": "json_schema",
                "schema": schema,
            }
        }


class AnthropicProvider(CompletionProvider):
    """Anthropic Claude models via native SDK.

    System messages extracted as ``system`` top-level parameter.
    Image data-URI converted to Anthropic base64 source format.
    model_kwargs keys ``thinking``, ``metadata`` routed to SDK top-level.
    JSON schema response_format routed to ``output_config.format``.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._client: Any = None

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = AsyncAnthropic(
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
        system, non_system = _extract_system(messages)

        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": _anthropic_tool_messages(non_system),
            "max_tokens": max_tokens or 8192,
        }
        if system:
            call_kwargs["system"] = system
        if temperature is not None:
            call_kwargs["temperature"] = temperature

        _apply_response_format(call_kwargs, response_format)

        _apply_model_kwargs(call_kwargs, model_kwargs)
        _with_prompt_cache(call_kwargs)

        response = await self._get_client().messages.create(**call_kwargs)
        content = response.content
        self.last_reasoning = "".join(
            b.thinking for b in content if getattr(b, "type", None) == "thinking"
        )
        text = "".join(b.text for b in content if getattr(b, "type", None) == "text")
        return CompletionOutput(
            text,
            usage_details=usage_to_dict(getattr(response, "usage", None)),
            stop_reason=_anthropic_stop_reason(
                getattr(response, "stop_reason", None),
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
    ) -> AssistantTurn:
        system, non_system = _extract_system(messages)
        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": _anthropic_tool_messages(non_system),
            "max_tokens": max_tokens or 8192,
        }
        if system:
            call_kwargs["system"] = system
        if tools:
            call_kwargs["tools"] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                }
                for tool in tools
            ]
            call_kwargs["tool_choice"] = {
                "auto": {"type": "auto"},
                "required": {"type": "any"},
                "none": {"type": "none"},
            }[tool_choice]
        if temperature is not None:
            call_kwargs["temperature"] = temperature
        _apply_model_kwargs(call_kwargs, model_kwargs)
        _with_prompt_cache(call_kwargs)

        response = await self._get_client().messages.create(**call_kwargs)
        content = response.content
        reasoning = "".join(
            str(getattr(block, "thinking", ""))
            for block in content
            if getattr(block, "type", None) == "thinking"
        )
        self.last_reasoning = reasoning
        thinking_blocks: list[dict[str, Any]] = []
        for block in content:
            block_type = getattr(block, "type", None)
            if block_type == "thinking":
                thinking_blocks.append(
                    {
                        "type": "thinking",
                        "thinking": str(getattr(block, "thinking", "")),
                        "signature": str(getattr(block, "signature", "")),
                    }
                )
            elif block_type == "redacted_thinking":
                thinking_blocks.append(
                    {
                        "type": "redacted_thinking",
                        "data": str(getattr(block, "data", "")),
                    }
                )
        calls = tuple(
            ToolCall(
                id=str(getattr(block, "id", "") or ""),
                name=str(getattr(block, "name", "") or ""),
                arguments=dict(getattr(block, "input", None) or {}),
            )
            for block in content
            if getattr(block, "type", None) == "tool_use"
        )
        text = "".join(
            str(getattr(block, "text", ""))
            for block in content
            if getattr(block, "type", None) == "text"
        )
        return AssistantTurn(
            text=text,
            reasoning=reasoning,
            tool_calls=calls,
            stop_reason=_anthropic_stop_reason(
                getattr(response, "stop_reason", None), has_tool_calls=bool(calls)
            ),
            usage_details=usage_to_dict(getattr(response, "usage", None)),
            provider_state={"thinking_blocks": thinking_blocks} if thinking_blocks else None,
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
    ) -> AssistantTurn:
        system, non_system = _extract_system(messages)
        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": _anthropic_tool_messages(non_system),
            "max_tokens": max_tokens or 8192,
            "stream": True,
        }
        if system:
            call_kwargs["system"] = system
        if tools:
            call_kwargs["tools"] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                }
                for tool in tools
            ]
            call_kwargs["tool_choice"] = {
                "auto": {"type": "auto"},
                "required": {"type": "any"},
                "none": {"type": "none"},
            }[tool_choice]
        if temperature is not None:
            call_kwargs["temperature"] = temperature
        _apply_model_kwargs(call_kwargs, model_kwargs)
        _with_prompt_cache(call_kwargs)

        response = await self._get_client().messages.create(**call_kwargs)
        text_parts: list[str] = []
        block_parts: dict[int, dict[str, Any]] = {}
        usage_parts: list[Any] = []
        stop_reason: Any = None
        served: Any = None
        async with closing_stream(response):
            async for event in response:
                event_type = getattr(event, "type", None)
                if event_type == "message_start":
                    started = getattr(event, "message", None)
                    usage_parts.append(getattr(started, "usage", None))
                    served = getattr(started, "model", None)
                    continue
                if event_type == "message_delta":
                    usage_parts.append(getattr(event, "usage", None))
                    delta = getattr(event, "delta", None)
                    delta_stop_reason = getattr(delta, "stop_reason", None)
                    if delta_stop_reason is not None:
                        stop_reason = delta_stop_reason
                    continue
                if event_type == "content_block_start":
                    index = int(getattr(event, "index", 0))
                    block = getattr(event, "content_block", None)
                    block_type = str(getattr(block, "type", "") or "")
                    parts = block_parts.setdefault(index, {"type": block_type})
                    if block_type == "text":
                        text = str(getattr(block, "text", "") or "")
                        if text:
                            text_parts.append(text)
                            await emit_text(text)
                    elif block_type == "thinking":
                        parts["thinking"] = str(getattr(block, "thinking", "") or "")
                        parts["signature"] = str(getattr(block, "signature", "") or "")
                    elif block_type == "redacted_thinking":
                        parts["data"] = str(getattr(block, "data", "") or "")
                    elif block_type == "tool_use":
                        parts["id"] = str(getattr(block, "id", "") or "")
                        parts["name"] = str(getattr(block, "name", "") or "")
                        initial = getattr(block, "input", None)
                        parts["input"] = dict(initial) if isinstance(initial, Mapping) else {}
                        parts["input_json"] = ""
                    continue
                if event_type != "content_block_delta":
                    continue
                index = int(getattr(event, "index", 0))
                delta = getattr(event, "delta", None)
                delta_type = getattr(delta, "type", None)
                parts = block_parts.setdefault(index, {"type": ""})
                if delta_type == "text_delta":
                    text = str(getattr(delta, "text", "") or "")
                    if text:
                        text_parts.append(text)
                        await emit_text(text)
                elif delta_type == "thinking_delta":
                    thinking = str(getattr(delta, "thinking", "") or "")
                    parts["thinking"] = str(parts.get("thinking") or "") + thinking
                    if thinking and emit_reasoning is not None:
                        await emit_reasoning(thinking)
                elif delta_type == "signature_delta":
                    parts["signature"] = str(parts.get("signature") or "") + str(
                        getattr(delta, "signature", "") or ""
                    )
                elif delta_type == "input_json_delta":
                    parts["input_json"] = str(parts.get("input_json") or "") + str(
                        getattr(delta, "partial_json", "") or ""
                    )

        thinking_blocks: list[dict[str, Any]] = []
        reasoning_parts: list[str] = []
        calls: list[ToolCall] = []
        for _, parts in sorted(block_parts.items()):
            block_type = parts.get("type")
            if block_type == "thinking":
                thinking = str(parts.get("thinking") or "")
                reasoning_parts.append(thinking)
                thinking_blocks.append(
                    {
                        "type": "thinking",
                        "thinking": thinking,
                        "signature": str(parts.get("signature") or ""),
                    }
                )
            elif block_type == "redacted_thinking":
                thinking_blocks.append(
                    {"type": "redacted_thinking", "data": str(parts.get("data") or "")}
                )
            elif block_type == "tool_use":
                encoded = str(parts.get("input_json") or "")
                argument_error: str | None = None
                arguments = parts.get("input") or {}
                if encoded:
                    try:
                        arguments = json.loads(encoded)
                        if not isinstance(arguments, dict):
                            raise TypeError("tool arguments must be a JSON object")
                    except (json.JSONDecodeError, TypeError) as exc:
                        arguments = {}
                        argument_error = str(exc)
                calls.append(
                    ToolCall(
                        id=str(parts.get("id") or ""),
                        name=str(parts.get("name") or ""),
                        arguments=dict(arguments),
                        argument_error=argument_error,
                    )
                )

        reasoning = "".join(reasoning_parts)
        self.last_reasoning = reasoning
        usage: dict[str, int] = {}
        for raw_usage in usage_parts:
            if raw_usage is None:
                continue
            parsed = usage_to_dict(raw_usage)
            if parsed:
                usage.update(parsed)
        return AssistantTurn(
            text="".join(text_parts),
            reasoning=reasoning,
            tool_calls=tuple(calls),
            stop_reason=_anthropic_stop_reason(stop_reason, has_tool_calls=bool(calls)),
            usage_details=usage or None,
            provider_state={"thinking_blocks": thinking_blocks} if thinking_blocks else None,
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
        system, non_system = _extract_system(messages)

        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": _anthropic_tool_messages(non_system),
            "max_tokens": max_tokens or 8192,
            "stream": True,
        }
        if system:
            call_kwargs["system"] = system
        if temperature is not None:
            call_kwargs["temperature"] = temperature

        _apply_response_format(call_kwargs, response_format)

        _apply_model_kwargs(call_kwargs, model_kwargs)
        _with_prompt_cache(call_kwargs)

        response = await self._get_client().messages.create(**call_kwargs)
        reasoning_parts: list[str] = []
        usage_start: Any = None
        usage_delta: Any = None
        served: Any = None
        async with closing_stream(response):
            async for event in response:
                etype = getattr(event, "type", None)
                if etype == "message_start":
                    started = getattr(event, "message", None)
                    usage_start = getattr(started, "usage", None)
                    served = getattr(started, "model", None)
                elif etype == "message_delta":
                    event_usage = getattr(event, "usage", None)
                    if event_usage is not None:
                        usage_delta = event_usage
                if etype != "content_block_delta":
                    continue
                delta = event.delta
                if delta.type == "text_delta":
                    yield delta.text
                elif delta.type == "thinking_delta":
                    reasoning_parts.append(delta.thinking)
        self.last_reasoning = "".join(reasoning_parts)
        capture_served_model(usage_holder, served)
        if usage_holder is not None:
            merged: dict[str, int] = {}
            for src in (usage_start, usage_delta):
                if src is None:
                    continue
                try:
                    part = usage_to_dict(src)
                except AttributeError, TypeError:
                    part = None
                if part:
                    merged.update(part)
            if merged:
                usage_holder["usage_details"] = merged


def _anthropic_stop_reason(reason: Any, *, has_tool_calls: bool) -> ToolStopReason:
    # Running out of output tokens or of context ends a turn whatever it holds; the
    # runtime runs none of its calls.
    if reason in {"max_tokens", "model_context_window_exceeded"}:
        return "length"
    if has_tool_calls or reason == "tool_use":
        return "tool_use"
    return "stop"
