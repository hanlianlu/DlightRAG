# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Anthropic native completion provider."""

import json
import logging
import re
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import aclosing
from typing import Any
from urllib.parse import urlsplit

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
from dlightrag.engine.ai.replay import requires_thinking_prefix_integrity
from dlightrag.engine.ai.structured import json_schema_from_response_format
from dlightrag.engine.dependencies import ProviderUnavailableError, TransientDependencyError

logger = logging.getLogger(__name__)


class IncompleteStreamError(ProviderUnavailableError):
    """An Anthropic SSE stream ended before a terminal event arrived."""

    def __init__(self, message: str = "Anthropic stream ended without a terminal event") -> None:
        TransientDependencyError.__init__(self, "providers", message)


_ANTHROPIC_TOP_LEVEL_KEYS = frozenset({"thinking", "output_config", "metadata"})
_DATA_URI_RE = re.compile(r"^data:(image/[^;]+);base64,(.+)$", re.DOTALL)
#: Official Anthropic beta header enabling ``thinking.block_binding`` controls and
#: ``input_transformations`` reporting on Claude 5+ models.
_THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"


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


#: The one-hour lifetime of a cache entry: ``ttl`` in ``cache_control``, a write at twice the base
#: input price where the default five minutes costs 1.25 times. A hit refreshes either.
_HOUR = "1h"


def _cache_marker(lifetime: str | None = None) -> dict[str, str]:
    """One Anthropic cache breakpoint. ``ephemeral`` is the only type the API takes. Its life is
    five minutes unless ``lifetime`` is ``"1h"``, and every hit refreshes it."""
    return {"type": "ephemeral"} if lifetime is None else {"type": "ephemeral", "ttl": lifetime}


def _is_official_anthropic_platform(base_url: str | None) -> bool:
    """Whether the endpoint is an official Anthropic Messages platform (Claude API, Claude
    Platform on AWS, Amazon Bedrock's ``bedrock-mantle``, or Microsoft Foundry).

    Prompt caching "1-hour duration is available on every platform that supports prompt caching"
    (platform.claude.com, Prompt caching), and Anthropic beta thinking-binding controls are
    likewise restricted to official platforms; gateways or imitating shims receive neither
    unexpected ``ttl`` nor beta headers.
    """
    if not base_url:
        return True
    host = (urlsplit(base_url).hostname or "").rstrip(".").lower()
    return (
        host == "api.anthropic.com"
        or host.endswith(".services.ai.azure.com")
        or (
            host.endswith(".api.aws")
            and host.startswith(("aws-external-anthropic.", "bedrock-mantle."))
        )
    )


#: The content block types a breakpoint cannot sit on: Anthropic caches thinking blocks only
#: alongside the content after them, never by marking them.
_UNMARKABLE_BLOCKS = frozenset({"thinking", "redacted_thinking"})


def _marked(message: dict[str, Any], lifetime: str | None = None) -> dict[str, Any] | None:
    """``message`` with a breakpoint on its last content block, or None if it holds no block one
    can sit on (no content, an empty text, only thinking)."""
    content = message.get("content")
    if isinstance(content, str):
        if not content:
            return None
        return {
            **message,
            "content": [
                {"type": "text", "text": content, "cache_control": _cache_marker(lifetime)}
            ],
        }
    if not isinstance(content, list) or not content or not isinstance(content[-1], dict):
        return None
    last = content[-1]
    if last.get("type") in _UNMARKABLE_BLOCKS or (
        last.get("type") == "text" and not last.get("text")
    ):
        return None
    return {
        **message,
        "content": [*content[:-1], {**last, "cache_control": _cache_marker(lifetime)}],
    }


def _markable_at_or_before(messages: list[Any], position: int) -> int | None:
    """The index of the nearest message at or before ``position`` that holds a block a breakpoint
    can sit on, or None."""
    for index in range(min(position, len(messages) - 1), -1, -1):
        message = messages[index]
        if isinstance(message, dict) and _marked(message) is not None:
            return index
    return None


def _transcript_breakpoints(messages: list[Any], stable: int) -> list[int]:
    """The indices, among the converted ``messages``, of the two breakpoints the transcript carries,
    for a prefix whose first ``stable`` messages every request of the Run repeats; none for a
    prefix of no message.

    The later one is at the end of that prefix, the nearest message that holds a block a marker can
    sit on. The earlier one is at the end of the prefix the Run's previous request ended at: the
    message before the last assistant turn the prefix holds, since that turn and what answers it are
    all the request adds. The previous request wrote an entry there, so the lookback from this
    breakpoint finds it however many blocks the turn added (twenty-some parallel calls and their
    results pass the 20 positions the later breakpoint looks back over), where the later one would
    find nothing and the whole prefix would be written again.
    """
    end = _markable_at_or_before(messages, stable - 1)
    if end is None:
        return []
    turn = next(
        (
            index
            for index in range(end, -1, -1)
            if isinstance(messages[index], dict) and messages[index].get("role") == "assistant"
        ),
        None,
    )
    earlier = None if turn is None else _markable_at_or_before(messages, turn - 1)
    return [end] if earlier is None else [earlier, end]


def _with_prompt_cache(
    call_kwargs: dict[str, Any], stable: int | None = None, *, lifetime: str | None = None
) -> None:
    """Mark where Anthropic may cache this request's prefix, in place.

    Anthropic caches nothing by itself: an unmarked request is billed in full, every turn, however
    stable its prefix is. (DeepSeek's cache is automatic instead, which is why ADR 0015 is about
    composing a prefix worth storing rather than about asking for one.) Anthropic's prefix order is
    the Tools, then the system message, then the messages, and one breakpoint caches everything
    before it. A request may carry four, and this adapter sends them all:

    - the last Tool definition, which caches the whole Tool set;
    - the system block, which covers the Tools too and outlives the transcript beneath it: a
      compaction, a fork, or a Run that never saw the earlier messages still reads it;
    - the last content block of the message that ends the stable prefix (``stable`` counts the
      messages it holds): the growing transcript, which the Run's next request extends exactly;
    - the last block before the last assistant turn that prefix holds: where the Run's previous
      request ended, so that a turn which adds more blocks than the lookback covers still finds the
      entry that request wrote (``_transcript_breakpoints``).

    What a Run composes for one request alone stands after that prefix, and is never marked: the
    breakpoint goes "on the last block that stays identical across requests", as Anthropic's
    guidance for a prompt with a varying suffix puts it, so the next request reads the transcript
    back instead of writing the suffix again. A request that names no prefix (a summarizer's, one
    user message) is marked on its last message; one whose prefix holds no message (a system prompt
    alone) is marked in no message.

    From a breakpoint the system looks back at most 20 positions for an entry an earlier request
    wrote, and every request writes at its own breakpoints. Anthropic counts a run of consecutive
    ``tool_use`` blocks as one position, and so a run of ``tool_result`` blocks, on its own API
    only. On Bedrock, Vertex AI, Foundry and the endpoints that imitate it, every block counts, and
    a batch of twenty parallel calls and their results is forty positions: the earlier breakpoint
    is what keeps the next request from writing the whole transcript again.

    ``lifetime`` is what every breakpoint of the request asks its entry to live: ``"1h"``, or None
    for the default five minutes, which every hit refreshes. The lifetime runs from the start of
    the request that wrote or read the entry, so a Run whose requests are minutes apart (a long
    Tool, a Child it waits for, a person reading an answer before the next question) finds the
    prefix gone after five and written again at 1.25 times the input price, where an hour keeps it
    and charges 2 times for each write. A request states one lifetime for all four breakpoints:
    the API wants a longer one before a shorter one, and nothing here wants two.

    A prefix shorter than the model's own minimum (512 to 4,096 tokens, model by model) is served
    uncached, with no error and nothing charged for the marker. The marker is a block-level one
    rather than the request-level automatic breakpoint, which the legacy Bedrock integration
    answers with a 400.
    """
    system = call_kwargs.get("system")
    if isinstance(system, str) and system.strip():
        call_kwargs["system"] = [
            {"type": "text", "text": system, "cache_control": _cache_marker(lifetime)}
        ]
    tools = call_kwargs.get("tools")
    if isinstance(tools, list) and tools and isinstance(tools[-1], dict):
        call_kwargs["tools"] = [
            *tools[:-1],
            {**tools[-1], "cache_control": _cache_marker(lifetime)},
        ]
    messages = call_kwargs.get("messages")
    if not isinstance(messages, list) or not messages:
        return
    if stable is None:
        last = len(messages) - 1
        positions = [last] if _markable_at_or_before(messages, last) == last else []
    else:
        positions = _transcript_breakpoints(messages, min(stable, len(messages)))
    for position in positions:
        messages = [
            _marked(message, lifetime) or message if index == position else message
            for index, message in enumerate(messages)
        ]
    call_kwargs["messages"] = messages


def _stable_messages(
    messages: list[dict[str, Any]], stable_prefix: int | None, origins: list[int]
) -> int | None:
    """How many of the messages as Anthropic is sent them hold the first ``stable_prefix`` of
    ``messages`` as the Run composed them (system messages included, which are not sent among the
    messages); None when the request names no prefix.

    ``origins`` is, for each message after the system ones were taken out, the index of the
    converted message that holds it: two tool results become one message.
    """
    if stable_prefix is None:
        return None
    held = sum(1 for message in messages[:stable_prefix] if message.get("role") != "system")
    return origins[held - 1] + 1 if held else 0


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


def _anthropic_tool_messages(
    messages: list[dict[str, Any]], origins: list[int] | None = None
) -> list[dict[str, Any]]:
    """Convert OpenAI-format messages; ``origins``, when given, receives for each of them the index
    of the converted message that holds it.

    An assistant message that says nothing, neither text nor a call, is left out: Anthropic refuses
    one with no content, and joins the user messages on either side of it into one turn.
    """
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
            if blocks:
                converted.append({"role": "assistant", "content": blocks})
            if origins is not None:
                origins.append(len(converted) - 1)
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
            if origins is not None:
                origins.append(len(converted) - 1)
            continue
        converted.append(
            {
                "role": str(role or "user"),
                "content": _convert_content(content_with_attachments(message)),
            }
        )
        if origins is not None:
            origins.append(len(converted) - 1)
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


def _has_replayed_thinking_blocks(messages: list[dict[str, Any]]) -> bool:
    """Return whether converted Anthropic ``messages`` replay any thinking block."""
    for message in messages:
        if message.get("role") != "assistant":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        if any(
            isinstance(block, dict) and block.get("type") in _UNMARKABLE_BLOCKS for block in content
        ):
            return True
    return False


def _merge_beta_header(
    call_kwargs: dict[str, Any],
    default_headers: Mapping[str, str],
    beta: str,
) -> None:
    """Merge ``beta`` into ``extra_headers['anthropic-beta']`` without clobbering existing betas."""
    existing_parts: list[str] = []
    for source in (default_headers, call_kwargs.get("extra_headers") or {}):
        if not isinstance(source, Mapping):
            continue
        for key, value in source.items():
            if isinstance(key, str) and key.lower() == "anthropic-beta" and isinstance(value, str):
                for token in value.split(","):
                    stripped = token.strip()
                    if stripped and stripped not in existing_parts:
                        existing_parts.append(stripped)
    if beta not in existing_parts:
        existing_parts.append(beta)
    extra_headers = dict(call_kwargs.get("extra_headers") or {})
    for key in [k for k in extra_headers if isinstance(k, str) and k.lower() == "anthropic-beta"]:
        extra_headers.pop(key)
    extra_headers["anthropic-beta"] = ",".join(existing_parts)
    call_kwargs["extra_headers"] = extra_headers


def _apply_thinking_block_binding(
    call_kwargs: dict[str, Any],
    *,
    model: str,
    official_platform: bool,
    multi_turn: bool,
    default_headers: Mapping[str, str],
) -> None:
    """Attach Anthropic's ``drop_block`` safety net on Claude 5+ preserved-thinking requests.

    Multi-turn tool calls carry it from Turn 1 onward so ``thinking`` stays identical across
    turns (avoiding cache invalidation); single-shot ``complete``/``stream`` calls attach it
    when ``messages`` actually replays thinking blocks. A request that states no ``thinking``
    (no reasoning level was chosen) already thinks adaptively on these models, so it states
    that default to carry the binding. Older Claude 4.x/3.x models, disabled thinking and
    non-Anthropic gateways never receive the beta header or ``block_binding`` field.
    """
    if not official_platform or not requires_thinking_prefix_integrity(model):
        return
    thinking = call_kwargs.get("thinking")
    if thinking is None:
        thinking = {"type": "adaptive"}
    if not isinstance(thinking, Mapping) or thinking.get("type") not in {"adaptive", "enabled"}:
        return
    has_explicit_binding = thinking.get("block_binding") is not None
    if not multi_turn and not has_explicit_binding:
        converted = call_kwargs.get("messages")
        if not (isinstance(converted, list) and _has_replayed_thinking_blocks(converted)):
            return
    if not has_explicit_binding:
        call_kwargs["thinking"] = {
            **thinking,
            "block_binding": {"prefix_mismatch_behavior": "drop_block"},
        }
    _merge_beta_header(call_kwargs, default_headers, _THINKING_BINDING_BETA)


def _log_input_transformations(model: str, transformations: Any) -> None:
    """Log when Anthropic's ``drop_block`` safety net removes mismatched thinking blocks."""
    if not isinstance(transformations, list) or not transformations:
        return
    dropped: list[tuple[Any, Any]] = []
    for item in transformations:
        kind = item.get("type") if isinstance(item, Mapping) else getattr(item, "type", None)
        if kind != "thinking_dropped":
            continue
        path = item.get("path") if isinstance(item, Mapping) else getattr(item, "path", None)
        reason = item.get("reason") if isinstance(item, Mapping) else getattr(item, "reason", None)
        dropped.append((path, reason))
    if dropped:
        logger.warning(
            "Anthropic dropped %d mismatched thinking block(s) for %s: %s",
            len(dropped),
            model,
            dropped,
        )


def _discard_unenforced_reply(model: str, stop_reason: Any) -> None:
    """Fail a reply Anthropic could not hold to its schema (``schema_enforcement_failed``).

    It arrives as HTTP 200, nothing in it may be used or run, and the same request can succeed
    when it is sent again.
    """
    if stop_reason == "schema_enforcement_failed":
        logger.warning("Anthropic could not hold the reply of %s to its schema", model)
        raise ProviderUnavailableError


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
    The Messages API takes no sampling parameters: ModelSettings refuses a configured
    temperature for Anthropic, so the shared ``temperature`` argument is never sent.
    """

    @property
    def marks_cache_prefix(self) -> bool:
        """Caches by breakpoint: a tool turn is told where the stable prefix of its request ends."""
        return True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._client: Any = None
        self._is_official_platform = _is_official_anthropic_platform(self._base_url)
        #: Whether the endpoint this provider talks to keeps an entry for an hour where a
        #: breakpoint asks. A tool turn's breakpoints ask; the other requests are single-use.
        self.caches_for_an_hour = self._is_official_platform
        self._turn_lifetime = _HOUR if self.caches_for_an_hour else None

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
        del temperature
        system, non_system = _extract_system(messages)

        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": _anthropic_tool_messages(non_system),
            "max_tokens": max_tokens or 8192,
        }
        if system:
            call_kwargs["system"] = system

        _apply_response_format(call_kwargs, response_format)

        _apply_model_kwargs(call_kwargs, model_kwargs)
        _apply_thinking_block_binding(
            call_kwargs,
            model=model,
            official_platform=self._is_official_platform,
            multi_turn=False,
            default_headers=self._request_headers,
        )
        _with_prompt_cache(call_kwargs)

        response = await self._get_client().messages.create(**call_kwargs)
        _log_input_transformations(model, getattr(response, "input_transformations", None))
        _discard_unenforced_reply(model, getattr(response, "stop_reason", None))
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
        stable_prefix: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> AssistantTurn:
        del temperature
        system, non_system = _extract_system(messages)
        origins: list[int] = []
        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": _anthropic_tool_messages(non_system, origins),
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
        _apply_response_format(call_kwargs, response_format)
        _apply_model_kwargs(call_kwargs, model_kwargs)
        _apply_thinking_block_binding(
            call_kwargs,
            model=model,
            official_platform=self._is_official_platform,
            multi_turn=True,
            default_headers=self._request_headers,
        )
        _with_prompt_cache(
            call_kwargs,
            _stable_messages(messages, stable_prefix, origins),
            lifetime=self._turn_lifetime,
        )

        response = await self._get_client().messages.create(**call_kwargs)
        _log_input_transformations(model, getattr(response, "input_transformations", None))
        _discard_unenforced_reply(model, getattr(response, "stop_reason", None))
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
        stable_prefix: int | None = None,
    ) -> AssistantTurn:
        del temperature
        system, non_system = _extract_system(messages)
        origins: list[int] = []
        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": _anthropic_tool_messages(non_system, origins),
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
        _apply_model_kwargs(call_kwargs, model_kwargs)
        _apply_thinking_block_binding(
            call_kwargs,
            model=model,
            official_platform=self._is_official_platform,
            multi_turn=True,
            default_headers=self._request_headers,
        )
        _with_prompt_cache(
            call_kwargs,
            _stable_messages(messages, stable_prefix, origins),
            lifetime=self._turn_lifetime,
        )

        response = await self._get_client().messages.create(**call_kwargs)
        text_parts: list[str] = []
        block_parts: dict[int, dict[str, Any]] = {}
        usage_parts: list[Any] = []
        stop_reason: Any = None
        saw_message_stop = False
        served: Any = None
        input_transformations: Any = None
        async with closing_stream(response):
            async for event in response:
                event_type = getattr(event, "type", None)
                if event_type == "message_stop":
                    saw_message_stop = True
                    continue
                if event_type == "message_start":
                    started = getattr(event, "message", None)
                    usage_parts.append(getattr(started, "usage", None))
                    served = getattr(started, "model", None)
                    started_transforms = getattr(started, "input_transformations", None)
                    if isinstance(started_transforms, list) and started_transforms:
                        input_transformations = started_transforms
                    continue
                if event_type == "message_delta":
                    usage_parts.append(getattr(event, "usage", None))
                    delta = getattr(event, "delta", None)
                    delta_stop_reason = getattr(delta, "stop_reason", None)
                    if delta_stop_reason is not None:
                        stop_reason = delta_stop_reason
                    delta_transforms = getattr(event, "input_transformations", None)
                    if isinstance(delta_transforms, list) and delta_transforms:
                        input_transformations = delta_transforms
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

        _log_input_transformations(model, input_transformations)
        if not saw_message_stop and stop_reason is None:
            raise IncompleteStreamError("Anthropic stream ended without a terminal event")
        _discard_unenforced_reply(model, stop_reason)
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
        del temperature
        system, non_system = _extract_system(messages)

        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": _anthropic_tool_messages(non_system),
            "max_tokens": max_tokens or 8192,
            "stream": True,
        }
        if system:
            call_kwargs["system"] = system

        _apply_response_format(call_kwargs, response_format)

        _apply_model_kwargs(call_kwargs, model_kwargs)
        _apply_thinking_block_binding(
            call_kwargs,
            model=model,
            official_platform=self._is_official_platform,
            multi_turn=False,
            default_headers=self._request_headers,
        )
        _with_prompt_cache(call_kwargs)

        response = await self._get_client().messages.create(**call_kwargs)
        reasoning_parts: list[str] = []
        usage_start: Any = None
        usage_delta: Any = None
        stop_reason: Any = None
        saw_message_stop = False
        served: Any = None
        input_transformations: Any = None
        async with closing_stream(response):
            async for event in response:
                etype = getattr(event, "type", None)
                if etype == "message_stop":
                    saw_message_stop = True
                elif etype == "message_start":
                    started = getattr(event, "message", None)
                    usage_start = getattr(started, "usage", None)
                    served = getattr(started, "model", None)
                    started_transforms = getattr(started, "input_transformations", None)
                    if isinstance(started_transforms, list) and started_transforms:
                        input_transformations = started_transforms
                elif etype == "message_delta":
                    event_usage = getattr(event, "usage", None)
                    if event_usage is not None:
                        usage_delta = event_usage
                    delta_stop_reason = getattr(getattr(event, "delta", None), "stop_reason", None)
                    if delta_stop_reason is not None:
                        stop_reason = delta_stop_reason
                    delta_transforms = getattr(event, "input_transformations", None)
                    if isinstance(delta_transforms, list) and delta_transforms:
                        input_transformations = delta_transforms
                if etype != "content_block_delta":
                    continue
                delta = event.delta
                if delta.type == "text_delta":
                    yield delta.text
                elif delta.type == "thinking_delta":
                    reasoning_parts.append(delta.thinking)
        _log_input_transformations(model, input_transformations)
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
        # Last, so that a truncated or discarded reply still reports the usage it was billed for.
        if not saw_message_stop and stop_reason is None:
            raise IncompleteStreamError("Anthropic stream ended without a terminal event")
        _discard_unenforced_reply(model, stop_reason)


def _anthropic_stop_reason(reason: Any, *, has_tool_calls: bool) -> ToolStopReason:
    # Running out of output tokens or of context ends a turn whatever it holds; the
    # runtime runs none of its calls.
    if reason in {"max_tokens", "model_context_window_exceeded"}:
        return "length"
    if has_tool_calls:
        return "tool_use"
    if reason == "tool_use":
        logger.warning(
            "Anthropic returned stop_reason='tool_use' with no tool calls; normalizing to 'stop'"
        )
    return "stop"
