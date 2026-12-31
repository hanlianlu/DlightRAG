# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Stateless OpenAI Responses transport under the OpenAI-compatible provider."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import aclosing, suppress
from itertools import islice
from typing import Any

from openai import APIStatusError

from dlightrag.engine.ai.messages import (
    LOAD_TOOLS,
    LOADED_TOOLS,
    AssistantTurn,
    ToolCall,
    ToolChoice,
    ToolDefinition,
    content_with_attachments,
)
from dlightrag.engine.ai.provenance import served_model_name
from dlightrag.engine.ai.providers.base import (
    CompletionOutput,
    capture_served_model,
    capture_stream_usage,
    closing_stream,
    usage_mapping,
    usage_to_dict,
)
from dlightrag.engine.ai.response_policy import (
    ResponseRequestError,
    validate_response_extensions,
)
from dlightrag.engine.dependencies import ProviderUnavailableError, TransientDependencyError

_RESPONSE_REPLAY_KEY = "response_replay"
_RESPONSE_REPLAY_VERSION = 1
_RESPONSE_IMAGE_DETAILS = frozenset({"auto", "low", "high"})
_PROMPT_CACHE_KEY_MAX_LEN = 64
_EXTENDED_CACHE_RETENTION = "24h"
_ENCRYPTED_REASONING_INCLUDE = "reasoning.encrypted_content"
#: Official OpenAI model families that support ``prompt_cache_retention="24h"``
#: (GPT-4.1 and GPT-5+ generations; excludes older GPT-4o and o-series models).
_EXTENDED_CACHE_RETENTION_MODEL_RE = re.compile(
    r"^gpt-(?:4\.1|[5-9]\d*)(?:[.-]|$)",
    re.IGNORECASE,
)
_CACHE_RETENTION_REJECTION_MARKERS = (
    "invalid",
    "not allowed",
    "not permitted",
    "not supported",
    "unsupported",
    "unrecognized",
    "unknown",
    "unexpected",
    "zero data retention",
    "zdr",
)

logger = logging.getLogger(__name__)


def supports_extended_openai_cache_retention(model: str) -> bool:
    """Whether an official OpenAI model supports ``prompt_cache_retention="24h"``."""
    return _EXTENDED_CACHE_RETENTION_MODEL_RE.match(model.strip()) is not None


def rejects_prompt_cache_retention(exc: APIStatusError) -> bool:
    """Whether an API 400/422 specifically rejected ``prompt_cache_retention``."""
    if exc.status_code not in {400, 422}:
        return False
    body = exc.body if isinstance(exc.body, dict) else {}
    raw_error = body.get("error")
    error: dict[str, Any] = raw_error if isinstance(raw_error, dict) else {}
    parameter = exc.param or body.get("param") or error.get("param")
    if str(parameter or "").casefold() == "prompt_cache_retention":
        return True
    details = body.get("detail")
    if isinstance(details, list):
        for detail in details:
            if not isinstance(detail, dict):
                continue
            location = detail.get("loc")
            if isinstance(location, list) and any(
                str(part).casefold() == "prompt_cache_retention" for part in location
            ):
                return True
    messages = (exc.message, body.get("message"), error.get("message"))
    text = " ".join(str(message) for message in messages if message).casefold()
    return "prompt_cache_retention" in text and any(
        marker in text for marker in _CACHE_RETENTION_REJECTION_MARKERS
    )


def _has_active_reasoning(reasoning: object) -> bool:
    """Return whether a Responses request asks the model to produce reasoning."""
    if not isinstance(reasoning, Mapping) or not reasoning:
        return False
    effort = reasoning.get("effort")
    if effort is None:
        return True
    return isinstance(effort, str) and effort.strip().casefold() not in {"", "none", "off"}


#: In-band Responses error codes that indicate a transient upstream outage or
#: throttling rather than a deterministic request or policy rejection.
_TRANSIENT_RESPONSE_ERROR_CODES = frozenset(
    {
        "api_error",
        "bad_gateway",
        "deadline_exceeded",
        "gateway_timeout",
        "internal",
        "internal_error",
        "model_overloaded",
        "overloaded",
        "overloaded_error",
        "provider_error",
        "rate_limit_error",
        "rate_limit_exceeded",
        "resource_exhausted",
        "server_error",
        "service_unavailable",
        "timeout",
        "timeout_error",
        "too_many_requests",
        "unavailable",
        "upstream_error",
        "vector_store_timeout",
    }
)
_NON_RETRYABLE_RESPONSE_ERROR_CODES = frozenset(
    {
        "authentication_error",
        "billing_hard_limit_reached",
        "content_policy_violation",
        "context_length_exceeded",
        "empty_image_file",
        "failed_to_download_image",
        "image_content_policy_violation",
        "image_file_not_found",
        "image_file_too_large",
        "image_parse_error",
        "image_too_large",
        "image_too_small",
        "insufficient_quota",
        "invalid_api_key",
        "invalid_base64_image",
        "invalid_image",
        "invalid_image_format",
        "invalid_image_mode",
        "invalid_image_url",
        "invalid_prompt",
        "invalid_request_error",
        "model_context_window_exceeded",
        "model_not_found",
        "permission_error",
        "unsupported_image_media_type",
    }
)


class ResponseStatusError(RuntimeError):
    """A Responses request ended without one valid completed model output."""


class ResponseUnavailableError(ResponseStatusError, ProviderUnavailableError):
    """A Responses request or stream failed in-band for a transient provider reason."""

    def __init__(self, message: str) -> None:
        TransientDependencyError.__init__(self, "providers", message)


def _response_error(
    message: str,
    code: object,
    *,
    default_transient: bool,
) -> ResponseStatusError:
    normalized = str(code).strip().casefold() if isinstance(code, str) and code.strip() else None
    suffix = f" ({code})" if code else ""
    detail = f"{message}{suffix}"
    if normalized in _TRANSIENT_RESPONSE_ERROR_CODES:
        return ResponseUnavailableError(detail)
    if normalized in _NON_RETRYABLE_RESPONSE_ERROR_CODES:
        return ResponseStatusError(detail)
    if default_transient and normalized is None:
        return ResponseUnavailableError(detail)
    return ResponseStatusError(detail)


def _response_content(
    content: object,
    *,
    allow_images: bool = False,
) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ResponseRequestError("Response message content must be text or content parts")
    projected: list[dict[str, Any]] = []
    for raw in content:
        if isinstance(raw, str):
            projected.append({"type": "input_text", "text": raw})
            continue
        if not isinstance(raw, Mapping):
            raise ResponseRequestError("Response content parts must be objects")
        part_type = raw.get("type")
        if part_type == "text":
            projected.append({"type": "input_text", "text": str(raw.get("text") or "")})
            continue
        if part_type == "image_url" and allow_images:
            image = raw.get("image_url")
            if not isinstance(image, Mapping):
                raise ResponseRequestError("Response image_url content must be an object")
            url = image.get("url")
            if not isinstance(url, str) or not url.strip():
                raise ResponseRequestError("Response image_url content requires a URL")
            response_image: dict[str, Any] = {
                "type": "input_image",
                "image_url": url.strip(),
            }
            detail = image.get("detail")
            if detail is not None:
                if not isinstance(detail, str) or detail not in _RESPONSE_IMAGE_DETAILS:
                    raise ResponseRequestError("Response image detail is unsupported")
                response_image["detail"] = detail
            projected.append(response_image)
            continue
        raise ResponseRequestError(f"unsupported Response content part: {part_type!r}")
    return projected


def _response_tool_output(message: Mapping[str, Any]) -> str | list[dict[str, Any]]:
    content = message.get("content", "")
    if not isinstance(content, str):
        raise ResponseRequestError("Response Tool output must be text")
    attachments = message.get("attachments") or ()
    if not isinstance(attachments, list | tuple):
        raise ResponseRequestError("Response Tool attachments must be a list")
    images: list[dict[str, Any]] = []
    for attachment in attachments:
        if not isinstance(attachment, Mapping):
            raise ResponseRequestError("Response Tool attachments must be objects")
        data_url = attachment.get("data_url")
        if data_url is None:
            continue
        if not isinstance(data_url, str) or not data_url.strip():
            raise ResponseRequestError("Response Tool image requires a data URL")
        images.append({"type": "input_image", "image_url": data_url.strip()})
    if not images:
        return content
    output: list[dict[str, Any]] = []
    if content:
        output.append({"type": "input_text", "text": content})
    output.extend(images)
    return output


def _canonical_tool_call(raw: object) -> dict[str, str]:
    if not isinstance(raw, Mapping):
        raise ResponseRequestError("Response Tool calls must be objects")
    call_id = raw.get("id")
    function = raw.get("function")
    if not isinstance(call_id, str) or not call_id or not isinstance(function, Mapping):
        raise ResponseRequestError("Response Tool call requires id and function")
    name = function.get("name")
    arguments = function.get("arguments")
    if not isinstance(name, str) or not name or not isinstance(arguments, str):
        raise ResponseRequestError("Response Tool call requires name and encoded arguments")
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    }


def _definitions_brought(
    messages: list[dict[str, Any]],
    turn: int,
    calls: list[dict[str, str]],
) -> dict[str, list[dict[str, Any]]]:
    """What each load of the assistant turn at ``turn`` brought, by call id: the definitions its
    Tool message carries (ADR 0137)."""
    loads = {call["call_id"] for call in calls if call["name"] == LOAD_TOOLS}
    brought: dict[str, list[dict[str, Any]]] = {}
    if not loads:
        return brought
    for message in islice(messages, turn + 1, None):
        if message.get("role") != "tool":
            break
        if message.get("tool_call_id") in loads and message.get(LOADED_TOOLS):
            brought[str(message["tool_call_id"])] = message[LOADED_TOOLS]
    return brought


def _tool_search_call(call: Mapping[str, Any]) -> dict[str, Any]:
    """A load that brought definitions, in the wire's own form of the call."""
    return {
        "type": "tool_search_call",
        "call_id": call["call_id"],
        "execution": "client",
        "arguments": json.loads(call["arguments"]),
    }


def _tool_search_output(call_id: str, definitions: list[dict[str, Any]]) -> dict[str, Any]:
    """The definitions a load brought; the item has no field for the text of its result."""
    return {
        "type": "tool_search_output",
        "call_id": call_id,
        "execution": "client",
        "tools": _response_tools([ToolDefinition(**definition) for definition in definitions]),
    }


def _plain_json(value: Any) -> Any:
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return _plain_json(dump(mode="json", exclude_none=True))
    if isinstance(value, Mapping):
        return {str(key): _plain_json(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain_json(item) for item in value]
    if value is None or isinstance(value, str | int | float | bool):
        return value
    fields = getattr(value, "__dict__", None)
    if isinstance(fields, dict):
        return {
            str(key): _plain_json(item)
            for key, item in fields.items()
            if not str(key).startswith("_")
        }
    raise ResponseStatusError(f"unsupported native Response value: {type(value).__name__}")


def _item_type(item: object) -> object:
    if isinstance(item, Mapping):
        return item.get("type")
    return getattr(item, "type", None)


def _item_value(item: object, key: str) -> Any:
    if isinstance(item, Mapping):
        return item.get(key)
    return getattr(item, key, None)


def _output_item(item: object) -> object:
    """One output item as everything past this edge reads it.

    A client-executed tool search call is an ordinary call of ``load_tools``, so no ``ToolCall``,
    replay item or stored row holds the wire's own type, and a release that does not know it reads
    what is stored. The item's own id is left out, since it is of another kind.
    """
    if _item_type(item) != "tool_search_call":
        return item
    search = _plain_json(item)
    arguments = search.get("arguments")
    if isinstance(arguments, str):
        # Text that is no JSON stays as it came, and is refused as any call's arguments are.
        with suppress(json.JSONDecodeError):
            arguments = json.loads(arguments)
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return {
        "type": "function_call",
        "call_id": search.get("call_id"),
        "name": LOAD_TOOLS,
        "arguments": arguments,
        **({"status": search["status"]} if "status" in search else {}),
    }


def _output_items(response: Any) -> list[object]:
    return [_output_item(item) for item in getattr(response, "output", None) or ()]


def _message_text(item: object) -> tuple[str, tuple[str, ...]]:
    text: list[str] = []
    refusals: list[str] = []
    content_items = _item_value(item, "content") or ()
    if not isinstance(content_items, list | tuple):
        raise ResponseStatusError("Response message content is malformed")
    for content in content_items:
        content_type = _item_type(content)
        if content_type == "output_text":
            value = _item_value(content, "text")
            if not isinstance(value, str):
                raise ResponseStatusError("Response output_text is malformed")
            text.append(value)
        elif content_type == "refusal":
            refusals.append(str(_item_value(content, "refusal") or "provider refusal"))
        else:
            raise ResponseStatusError(f"unsupported Response message content type {content_type!r}")
    return "".join(text), tuple(refusals)


def _reasoning_text(item: object) -> str:
    summaries: list[str] = []
    for summary in _item_value(item, "summary") or ():
        if _item_type(summary) == "summary_text":
            text = _item_value(summary, "text")
            if isinstance(text, str) and text:
                summaries.append(text)
    if summaries:
        return "".join(summaries)
    content: list[str] = []
    for part in _item_value(item, "content") or ():
        if _item_type(part) == "reasoning_text":
            text = _item_value(part, "text")
            if isinstance(text, str) and text:
                content.append(text)
    return "".join(content)


def _normalized_tool_call(item: object) -> ToolCall:
    call_id = _item_value(item, "call_id")
    name = _item_value(item, "name")
    encoded = _item_value(item, "arguments")
    if not isinstance(call_id, str) or not call_id:
        raise ResponseStatusError("Response function_call requires call_id")
    if not isinstance(name, str) or not name or not isinstance(encoded, str):
        raise ResponseStatusError("Response function_call is malformed")
    try:
        arguments = json.loads(encoded)
        if not isinstance(arguments, dict):
            raise TypeError("tool arguments must be a JSON object")
    except (json.JSONDecodeError, TypeError) as exc:
        return ToolCall(
            id=call_id,
            name=name,
            arguments={},
            argument_error=str(exc),
        )
    return ToolCall(id=call_id, name=name, arguments=arguments)


def _response_parts(
    response: Any,
) -> tuple[str, str, tuple[ToolCall, ...], tuple[str, ...]]:
    text: list[str] = []
    reasoning: list[str] = []
    calls: list[ToolCall] = []
    refusals: list[str] = []
    for item in _output_items(response):
        item_type = _item_type(item)
        if item_type == "message":
            item_text, item_refusals = _message_text(item)
            text.append(item_text)
            refusals.extend(item_refusals)
        elif item_type == "reasoning":
            value = _reasoning_text(item)
            if value:
                reasoning.append(value)
        elif item_type == "function_call":
            calls.append(_normalized_tool_call(item))
        else:
            raise ResponseStatusError(f"unsupported Response output item type {item_type!r}")
    return "".join(text), "".join(reasoning), tuple(calls), tuple(refusals)


def _validate_finalized_item(item: Mapping[str, Any]) -> None:
    item_type = item.get("type")
    if item_type not in {"reasoning", "message", "function_call"}:
        raise ResponseStatusError(f"unsupported Response replay item type {item_type!r}")
    if item.get("status") not in {None, "completed"}:
        raise ResponseStatusError("Response replay contains a partial output item")
    if item_type == "reasoning":
        if not isinstance(item.get("id"), str):
            raise ResponseStatusError("Response reasoning replay requires an item id")
        return
    if item_type == "message":
        if item.get("role") != "assistant" or not isinstance(item.get("content"), list):
            raise ResponseStatusError("Response message replay is malformed")
        _message_text(item)
        return
    _normalized_tool_call(item)


def _finalized_output_items(response: Any) -> list[dict[str, Any]]:
    finalized: list[dict[str, Any]] = []
    for raw in _output_items(response):
        item = _plain_json(raw)
        if not isinstance(item, dict):
            raise ResponseStatusError("Response output item is malformed")
        _validate_finalized_item(item)
        finalized.append(item)
    return finalized


def _native_replay_items(message: Mapping[str, Any]) -> list[dict[str, Any]]:
    state = message.get("provider_state")
    if not isinstance(state, Mapping):
        raise ResponseRequestError("Response provider replay state is malformed")
    replay = state.get(_RESPONSE_REPLAY_KEY)
    if not isinstance(replay, Mapping):
        raise ResponseRequestError("Response provider replay state is malformed")
    if replay.get("v") != _RESPONSE_REPLAY_VERSION:
        raise ResponseRequestError("Response provider replay version is unsupported")
    raw_items = replay.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ResponseRequestError("Response provider replay items are malformed")
    items: list[dict[str, Any]] = []
    try:
        for raw in raw_items:
            if not isinstance(raw, Mapping):
                raise ResponseRequestError("Response provider replay item is malformed")
            item = _plain_json(raw)
            if not isinstance(item, dict):
                raise ResponseRequestError("Response provider replay item is malformed")
            _validate_finalized_item(item)
            items.append(item)
    except ResponseStatusError as exc:
        raise ResponseRequestError(str(exc)) from exc

    native_text: list[str] = []
    native_calls: list[tuple[str, str]] = []
    for item in items:
        if item.get("type") == "message":
            value, refusals = _message_text(item)
            if refusals:
                raise ResponseRequestError("Response replay cannot contain a refusal")
            native_text.append(value)
        elif item.get("type") == "function_call":
            native_calls.append((str(item.get("call_id") or ""), str(item.get("name") or "")))
    content = message.get("content", "")
    if not isinstance(content, str) or "".join(native_text) != content:
        raise ResponseRequestError("Response provider replay text does not match canonical text")
    canonical_calls = [_canonical_tool_call(raw) for raw in message.get("tool_calls") or ()]
    if native_calls != [(call["call_id"], call["name"]) for call in canonical_calls]:
        raise ResponseRequestError("Response provider replay calls do not match canonical calls")
    return items


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project complete canonical local context into stateless Response items."""
    projected: list[dict[str, Any]] = []
    pending_calls: set[str] = set()
    #: The current turn's loads that brought definitions, which go in the wire's own form.
    brought: dict[str, list[dict[str, Any]]] = {}
    for turn, message in enumerate(messages):
        role = message.get("role")
        if role == "tool":
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or call_id not in pending_calls:
                raise ResponseRequestError("Response Tool output requires a matching function call")
            projected.append(
                _tool_search_output(call_id, brought[call_id])
                if call_id in brought
                else {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": _response_tool_output(message),
                }
            )
            pending_calls.remove(call_id)
            continue

        if pending_calls:
            raise ResponseRequestError("Response function calls are missing Tool outputs")
        if role not in {"system", "developer", "user", "assistant"}:
            raise ResponseRequestError(f"unsupported Response message role: {role!r}")
        if role != "assistant":
            if message.get("tool_calls") or message.get("provider_state") is not None:
                raise ResponseRequestError("Response replay state belongs to an assistant message")
            projected.append(
                {
                    "role": role,
                    "content": _response_content(
                        content_with_attachments(message), allow_images=role == "user"
                    ),
                }
            )
            continue

        raw_calls = message.get("tool_calls") or ()
        if not isinstance(raw_calls, list | tuple):
            raise ResponseRequestError("Response Tool calls must be a list")
        calls = [_canonical_tool_call(raw) for raw in raw_calls]
        call_ids = [call["call_id"] for call in calls]
        if len(call_ids) != len(set(call_ids)):
            raise ResponseRequestError("Response Tool call ids must be unique")
        brought = _definitions_brought(messages, turn, calls)
        if message.get("provider_state") is not None:
            items = _native_replay_items(message)
        else:
            content = _response_content(message.get("content", ""))
            if content or not calls:
                projected.append({"role": "assistant", "content": content})
            items = calls
        projected.extend(
            _tool_search_call(item)
            if item.get("type") == "function_call" and item.get("call_id") in brought
            else item
            for item in items
        )
        pending_calls.update(call_ids)
    if pending_calls:
        raise ResponseRequestError("Response function calls are missing Tool outputs")
    return projected


def response_text_config(response_format: dict[str, Any] | None) -> dict[str, Any] | None:
    """Translate DlightRAG's structured-output contract to Responses text.format."""
    if response_format is None:
        return None
    format_type = response_format.get("type")
    if format_type == "json_object":
        return {"format": {"type": "json_object"}}
    if format_type != "json_schema":
        raise ResponseRequestError(f"unsupported Response text format: {format_type!r}")
    schema = response_format.get("json_schema")
    if not isinstance(schema, Mapping):
        raise ResponseRequestError("json_schema response format requires an object")
    name = schema.get("name")
    definition = schema.get("schema")
    if not isinstance(name, str) or not name or not isinstance(definition, Mapping):
        raise ResponseRequestError("json_schema response format requires name and schema")
    return {
        "format": {
            "type": "json_schema",
            "name": name,
            "schema": dict(definition),
            "strict": bool(schema.get("strict", True)),
        }
    }


def _cost_details(usage: Any) -> dict[str, float] | None:
    cost = usage_mapping(usage).get("cost")
    if isinstance(cost, int | float) and not isinstance(cost, bool):
        return {"total": float(cost)}
    return None


def _terminal_status(response: Any) -> str:
    status = getattr(response, "status", None)
    if status == "failed":
        error = getattr(response, "error", None)
        code = getattr(error, "code", None)
        raise _response_error("Responses request failed", code, default_transient=True)
    if status not in {"completed", "incomplete"}:
        raise ResponseStatusError(f"Responses request ended in unsupported status {status!r}")
    if status == "incomplete":
        details = getattr(response, "incomplete_details", None)
        if getattr(details, "reason", None) != "max_output_tokens":
            raise ResponseStatusError("Responses request ended incomplete")
    return status


def _completion_output(response: Any) -> CompletionOutput:
    status = _terminal_status(response)
    text, reasoning, calls, refusals = _response_parts(response)
    if refusals:
        raise ResponseStatusError("Responses request was refused")
    if calls:
        raise ResponseStatusError("Responses text request returned unexpected function calls")
    if status == "completed" and not text:
        raise ResponseStatusError("Responses request completed without text")
    usage = getattr(response, "usage", None)
    return CompletionOutput(
        text,
        usage_details=usage_to_dict(usage),
        cost_details=_cost_details(usage),
        stop_reason="stop" if status == "completed" else "length",
        reasoning=reasoning,
    )


def _assistant_turn(response: Any) -> AssistantTurn:
    status = _terminal_status(response)
    text, reasoning, calls, refusals = _response_parts(response)
    if refusals:
        raise ResponseStatusError("Responses request was refused")
    usage = getattr(response, "usage", None)
    if status == "incomplete":
        # Out of output tokens: the runtime runs none of the calls it carries.
        return AssistantTurn(
            text=text,
            reasoning=reasoning,
            tool_calls=calls,
            stop_reason="length",
            usage_details=usage_to_dict(usage),
            cost_details=_cost_details(usage),
            served_model=served_model_name(getattr(response, "model", None)),
        )
    if not text and not calls:
        raise ResponseStatusError("Responses request completed without text or function calls")
    items = _finalized_output_items(response)
    return AssistantTurn(
        text=text,
        reasoning=reasoning,
        tool_calls=calls,
        stop_reason="tool_use" if calls else "stop",
        usage_details=usage_to_dict(usage),
        cost_details=_cost_details(usage),
        provider_state={
            _RESPONSE_REPLAY_KEY: {
                "v": _RESPONSE_REPLAY_VERSION,
                "items": items,
            }
        },
        served_model=served_model_name(getattr(response, "model", None)),
    )


def _response_tools(tools: list[ToolDefinition]) -> list[dict[str, Any]]:
    """The tools as the wire declares them; the loader is the wire's own client-executed search."""
    return [
        {
            "type": "tool_search",
            "execution": "client",
            "description": tool.description,
            "parameters": tool.parameters,
        }
        if tool.name == LOAD_TOOLS
        else {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
            "strict": False,
        }
        for tool in tools
    ]


def _call_kwargs(
    messages: list[dict[str, Any]],
    model: str,
    *,
    temperature: float | None,
    max_tokens: int | None,
    response_format: dict[str, Any] | None,
    model_kwargs: dict[str, Any] | None,
    prompt_cache_key: str | None = None,
    official_openai: bool = False,
    openrouter: bool = False,
    extended_cache_retention: bool = False,
) -> dict[str, Any]:
    call_kwargs: dict[str, Any] = {
        "model": model,
        "input": response_input(messages),
        "background": False,
        "store": False,
        "truncation": "disabled",
    }
    if temperature is not None:
        call_kwargs["temperature"] = temperature
    if max_tokens is not None:
        call_kwargs["max_output_tokens"] = max_tokens
    text = response_text_config(response_format)
    if text is not None:
        call_kwargs["text"] = text
    if model_kwargs:
        options = dict(model_kwargs)
        reasoning = options.pop("reasoning", None)
        validate_response_extensions(options)
        if reasoning is not None:
            call_kwargs["reasoning"] = reasoning
        if options:
            call_kwargs["extra_body"] = options
    if official_openai:
        if prompt_cache_key:
            call_kwargs["prompt_cache_key"] = prompt_cache_key[:_PROMPT_CACHE_KEY_MAX_LEN]
        if extended_cache_retention and supports_extended_openai_cache_retention(model):
            call_kwargs["prompt_cache_retention"] = _EXTENDED_CACHE_RETENTION
        if _has_active_reasoning(call_kwargs.get("reasoning")):
            call_kwargs["include"] = [_ENCRYPTED_REASONING_INCLUDE]
    elif openrouter and prompt_cache_key:
        extra = dict(call_kwargs.get("extra_body") or {})
        extra.setdefault("session_id", prompt_cache_key)
        call_kwargs["extra_body"] = extra
    return call_kwargs


async def _create_response(
    client: Any,
    call_kwargs: dict[str, Any],
    *,
    stream: bool = False,
) -> Any:
    """Invoke ``client.responses.create`` with a clean fallback if ``prompt_cache_retention``
    is refused (for example under an organization's Zero Data Retention policy or an
    unsupported model snapshot)."""
    request = {**call_kwargs, "stream": True} if stream else call_kwargs
    try:
        return await client.responses.create(**request)
    except APIStatusError as exc:
        if "prompt_cache_retention" not in request or not rejects_prompt_cache_retention(exc):
            raise
        logger.debug(
            "prompt_cache_retention rejected by Responses endpoint; retrying without it",
            exc_info=True,
        )
        fallback = {k: v for k, v in request.items() if k != "prompt_cache_retention"}
        return await client.responses.create(**fallback)


class _ResponseStreamAccumulator:
    """One request's typed Response event state, finalized only by one terminal."""

    _IGNORED_EVENTS = frozenset(
        {
            "response.queued",
            "response.created",
            "response.in_progress",
            "response.content_part.added",
            "response.content_part.done",
            "response.output_text.done",
            "response.output_text.annotation.added",
            "response.reasoning_summary_part.added",
            "response.reasoning_summary_part.done",
            "response.reasoning_summary_text.done",
            "response.reasoning_text.done",
            "response.refusal.delta",
            "response.refusal.done",
        }
    )

    def __init__(self) -> None:
        self._text_deltas: list[str] = []
        self._argument_deltas: dict[int, list[str]] = {}
        self._argument_item_ids: dict[int, str] = {}
        self._final_arguments: dict[int, str] = {}
        self._added_items: dict[int, tuple[object, object]] = {}
        self._done_items: dict[int, dict[str, Any]] = {}
        self._incomplete_done_items: set[int] = set()
        self._pending_reasoning: str | None = None
        self._terminal: Any | None = None
        self._validated = False

    @staticmethod
    def _output_index(event: Any) -> int:
        index = getattr(event, "output_index", None)
        if not isinstance(index, int) or index < 0:
            raise ResponseStatusError("Response stream event has an invalid output index")
        return index

    def _assert_open(self) -> None:
        if self._terminal is not None:
            raise ResponseStatusError("Response stream continued after its terminal event")

    def _record_argument_identity(self, index: int, event: Any) -> None:
        item_id = getattr(event, "item_id", None)
        if not isinstance(item_id, str) or not item_id:
            raise ResponseStatusError("Response function arguments require an item id")
        prior = self._argument_item_ids.setdefault(index, item_id)
        if prior != item_id:
            raise ResponseStatusError("Response function argument item identity changed")

    def _accept_output_item(self, event: Any, *, done: bool) -> None:
        index = self._output_index(event)
        raw_item = getattr(event, "item", None)
        item = _plain_json(_output_item(raw_item))
        if not isinstance(item, dict):
            raise ResponseStatusError("Response stream output item is malformed")
        item_id = item.get("id")
        item_type = item.get("type")
        if done:
            if index in self._done_items or index in self._incomplete_done_items:
                raise ResponseStatusError("Response stream finalized an output item twice")
            added = self._added_items.get(index)
            if added is not None and added != (item_id, item_type):
                raise ResponseStatusError("Response stream output item identity changed")
            if item.get("status") == "incomplete":
                # `done` closes this item's event lifecycle; it does not make a
                # token-truncated item safe for replay or Tool execution.
                self._incomplete_done_items.add(index)
                return
            _validate_finalized_item(item)
            # A search call's arguments were written again at the edge, so they are not its
            # deltas' bytes; the terminal response is still held to this item.
            if item_type == "function_call" and _item_type(raw_item) == "function_call":
                encoded = item.get("arguments")
                deltas = self._argument_deltas.get(index)
                if deltas is not None and "".join(deltas) != encoded:
                    raise ResponseStatusError(
                        "Response function arguments differ from their streamed deltas"
                    )
                final_arguments = self._final_arguments.get(index)
                if final_arguments is not None and final_arguments != encoded:
                    raise ResponseStatusError(
                        "Response function arguments differ from their done event"
                    )
            self._done_items[index] = item
            return
        if index in self._added_items:
            raise ResponseStatusError("Response stream added an output item twice")
        self._added_items[index] = (item_id, item_type)

    def accept(self, event: Any) -> str | None:
        """Consume one SDK event and return its sole public text delta, if any."""
        self._assert_open()
        event_type = getattr(event, "type", None)
        if event_type == "error":
            message = getattr(event, "message", None) or "Responses stream error"
            code = getattr(event, "code", None)
            raise _response_error(str(message), code, default_transient=True)
        if event_type in {
            "response.completed",
            "response.incomplete",
            "response.failed",
            "response.cancelled",
        }:
            response = getattr(event, "response", None)
            if response is None:
                raise ResponseStatusError("Response terminal event omitted its response")
            expected = event_type.removeprefix("response.")
            if getattr(response, "status", None) != expected:
                raise ResponseStatusError("Response terminal event and status disagree")
            self._terminal = response
            return None
        if event_type == "response.output_text.delta":
            delta = getattr(event, "delta", None)
            if not isinstance(delta, str):
                raise ResponseStatusError("Response output text delta is malformed")
            self._text_deltas.append(delta)
            return delta
        if event_type == "response.function_call_arguments.delta":
            index = self._output_index(event)
            self._record_argument_identity(index, event)
            delta = getattr(event, "delta", None)
            if not isinstance(delta, str):
                raise ResponseStatusError("Response function argument delta is malformed")
            self._argument_deltas.setdefault(index, []).append(delta)
            return None
        if event_type == "response.function_call_arguments.done":
            index = self._output_index(event)
            self._record_argument_identity(index, event)
            arguments = getattr(event, "arguments", None)
            if not isinstance(arguments, str):
                raise ResponseStatusError("Response function argument completion is malformed")
            if index in self._final_arguments:
                raise ResponseStatusError("Response function arguments completed twice")
            deltas = self._argument_deltas.get(index)
            if deltas is not None and "".join(deltas) != arguments:
                raise ResponseStatusError(
                    "Response function arguments differ from their streamed deltas"
                )
            self._final_arguments[index] = arguments
            return None
        if event_type == "response.output_item.added":
            self._accept_output_item(event, done=False)
            return None
        if event_type == "response.output_item.done":
            self._accept_output_item(event, done=True)
            return None
        if event_type in {
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
        }:
            delta = getattr(event, "delta", None)
            if not isinstance(delta, str):
                raise ResponseStatusError("Response reasoning delta is malformed")
            if delta:
                self._pending_reasoning = (self._pending_reasoning or "") + delta
            return None
        if event_type in self._IGNORED_EVENTS:
            return None
        # Providers add benign lifecycle/progress SSE events over time; ignore
        # unrecognized event types so live streams do not abort mid-response.
        logger.debug("Ignoring unrecognized Responses stream event %r", event_type)
        return None

    def take_reasoning(self) -> str | None:
        """Return and clear the reasoning text the last accepted event added, if any."""
        reasoning = self._pending_reasoning
        self._pending_reasoning = None
        return reasoning

    def response(self) -> Any:
        """Return the one validated terminal Response, never partial event state."""
        if self._terminal is None:
            raise ResponseUnavailableError("Response stream ended without a terminal event")
        if self._validated:
            return self._terminal
        status = _terminal_status(self._terminal)
        text, _reasoning, _calls, _refusals = _response_parts(self._terminal)
        if "".join(self._text_deltas) != text:
            raise ResponseStatusError("Response final text differs from its streamed deltas")
        if status == "completed":
            finalized = _finalized_output_items(self._terminal)
            if sorted(self._done_items) != list(range(len(finalized))):
                raise ResponseStatusError(
                    "Response stream ended before every output item finalized"
                )
            for index, item in enumerate(finalized):
                if self._done_items[index] != item:
                    raise ResponseStatusError(
                        "Response terminal output differs from its finalized stream item"
                    )
        self._validated = True
        return self._terminal


async def _response_events(
    client: Any,
    call_kwargs: dict[str, Any],
    accumulator: _ResponseStreamAccumulator,
    *,
    emit_reasoning: Callable[[str], Awaitable[None]] | None = None,
) -> AsyncGenerator[str]:
    stream = await _create_response(client, call_kwargs, stream=True)
    async with closing_stream(stream):
        async for event in stream:
            delta = accumulator.accept(event)
            reasoning = accumulator.take_reasoning()
            if reasoning is not None and emit_reasoning is not None:
                await emit_reasoning(reasoning)
            if delta is not None:
                yield delta
        accumulator.response()


async def complete_response(
    client: Any,
    messages: list[dict[str, Any]],
    model: str,
    *,
    temperature: float | None,
    max_tokens: int | None,
    response_format: dict[str, Any] | None,
    model_kwargs: dict[str, Any] | None,
    prompt_cache_key: str | None = None,
    official_openai: bool = False,
    openrouter: bool = False,
) -> CompletionOutput:
    """Issue one foreground, stateless non-streaming Responses request."""
    call_kwargs = _call_kwargs(
        messages,
        model,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format=response_format,
        model_kwargs=model_kwargs,
        prompt_cache_key=prompt_cache_key,
        official_openai=official_openai,
        openrouter=openrouter,
    )
    response = await _create_response(client, call_kwargs)
    return _completion_output(response)


async def complete_response_tool_turn(
    client: Any,
    messages: list[dict[str, Any]],
    model: str,
    *,
    tools: list[ToolDefinition],
    tool_choice: ToolChoice,
    temperature: float | None,
    max_tokens: int | None,
    model_kwargs: dict[str, Any] | None,
    response_format: dict[str, Any] | None = None,
    prompt_cache_key: str | None = None,
    official_openai: bool = False,
    openrouter: bool = False,
) -> AssistantTurn:
    """Issue one local-function Response turn and retain finalized replay items."""
    call_kwargs = _call_kwargs(
        messages,
        model,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format=response_format,
        model_kwargs=model_kwargs,
        prompt_cache_key=prompt_cache_key,
        official_openai=official_openai,
        openrouter=openrouter,
        extended_cache_retention=True,
    )
    if tools:
        call_kwargs["tools"] = _response_tools(tools)
        call_kwargs["tool_choice"] = tool_choice
        call_kwargs["parallel_tool_calls"] = True
    response = await _create_response(client, call_kwargs)
    return _assistant_turn(response)


async def complete_response_tool_turn_streaming(
    client: Any,
    messages: list[dict[str, Any]],
    model: str,
    *,
    tools: list[ToolDefinition],
    emit_text: Callable[[str], Awaitable[None]],
    emit_reasoning: Callable[[str], Awaitable[None]] | None = None,
    tool_choice: ToolChoice,
    temperature: float | None,
    max_tokens: int | None,
    model_kwargs: dict[str, Any] | None,
    prompt_cache_key: str | None = None,
    official_openai: bool = False,
    openrouter: bool = False,
) -> AssistantTurn:
    """Stream one tool turn while retaining only terminal finalized replay."""
    call_kwargs = _call_kwargs(
        messages,
        model,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format=None,
        model_kwargs=model_kwargs,
        prompt_cache_key=prompt_cache_key,
        official_openai=official_openai,
        openrouter=openrouter,
        extended_cache_retention=True,
    )
    if tools:
        call_kwargs["tools"] = _response_tools(tools)
        call_kwargs["tool_choice"] = tool_choice
        call_kwargs["parallel_tool_calls"] = True
    accumulator = _ResponseStreamAccumulator()
    events = _response_events(client, call_kwargs, accumulator, emit_reasoning=emit_reasoning)
    async with aclosing(events):
        async for delta in events:
            await emit_text(delta)
    return _assistant_turn(accumulator.response())


async def stream_response_text(
    client: Any,
    messages: list[dict[str, Any]],
    model: str,
    *,
    temperature: float | None,
    max_tokens: int | None,
    response_format: dict[str, Any] | None,
    model_kwargs: dict[str, Any] | None,
    usage_holder: dict[str, Any] | None,
    prompt_cache_key: str | None = None,
    official_openai: bool = False,
    openrouter: bool = False,
) -> AsyncGenerator[str]:
    """Stream terminal-validated Response text through the provider contract."""
    call_kwargs = _call_kwargs(
        messages,
        model,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format=response_format,
        model_kwargs=model_kwargs,
        prompt_cache_key=prompt_cache_key,
        official_openai=official_openai,
        openrouter=openrouter,
    )
    accumulator = _ResponseStreamAccumulator()
    events = _response_events(client, call_kwargs, accumulator)
    async with aclosing(events):
        async for delta in events:
            yield delta
    response = accumulator.response()
    _completion_output(response)
    usage = getattr(response, "usage", None)
    capture_stream_usage(usage_holder, usage, cost_fn=_cost_details)
    capture_served_model(usage_holder, getattr(response, "model", None))


__all__ = [
    "ResponseStatusError",
    "ResponseUnavailableError",
    "complete_response",
    "complete_response_tool_turn",
    "complete_response_tool_turn_streaming",
    "rejects_prompt_cache_retention",
    "response_input",
    "response_text_config",
    "stream_response_text",
    "supports_extended_openai_cache_retention",
]
