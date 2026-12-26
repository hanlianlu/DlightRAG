# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Provider-neutral contracts for one tool-capable model turn."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from dlightrag.engine.ai.provenance import ModelCall

type ToolChoice = Literal["auto", "required", "none"]
type ToolStopReason = Literal["stop", "length", "tool_use"]

#: The one Tool that brings the definitions of others (ADR 0137). A wire that has its own form for that
#: sends it so.
LOAD_TOOLS = "load_tools"
#: The key of a Tool message that carries the definitions its call brought, each a
#: ``{"name", "description", "parameters"}`` object.
LOADED_TOOLS = "loaded_tools"


class ToolCallingUnavailableError(RuntimeError):
    """Raised when the configured query model cannot execute tool turns."""


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """A tool exposed to a model as a JSON-schema function."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolCall:
    """One normalized model request to execute a tool."""

    id: str
    name: str
    arguments: dict[str, Any]
    argument_error: str | None = None


def content_with_attachments(message: Mapping[str, Any]) -> Any:
    """A user message's content, followed by its hydrated attachments as images.

    A durable attachment is a reference in the Session, which the Run hydrates with a
    transport-only ``data_url``. Every provider already reads an ``image_url`` block
    in a user turn, so that is what the attachments become, each after its own name,
    as the tool result that took it printed it. Without the name, two pages read as
    two unnamed pictures the user sent. A tool result places its own pixels wherever
    its provider allows them.
    """
    content = message.get("content", "")
    images: list[dict[str, Any]] = []
    for attachment in message.get("attachments") or ():
        if not (isinstance(attachment, Mapping) and attachment.get("data_url")):
            continue
        if attachment.get("safe_name"):
            images.append({"type": "text", "text": f"[{attachment['safe_name']}]"})
        images.append({"type": "image_url", "image_url": {"url": str(attachment["data_url"])}})
    if not images:
        return content
    if isinstance(content, str):
        return [*([{"type": "text", "text": content}] if content else []), *images]
    return [*content, *images]


def message_text(content: object) -> str:
    """The words of a message's content: the text itself, or its text parts joined."""
    if isinstance(content, list):
        return "\n".join(
            part["text"]
            for part in content
            if isinstance(part, Mapping) and isinstance(part.get("text"), str)
        )
    return content if isinstance(content, str) else ""


def carries_pixels(messages: list[dict[str, Any]]) -> bool:
    """Return whether any request message states pixels rather than only text."""
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") in {"image_url", "input_image"}:
                return True
    return False


def tool_call_message(call: ToolCall) -> dict[str, Any]:
    """Project one normalized tool call to its model-message shape.

    The arguments are serialized with sorted keys, so a replayed call is the same bytes
    whichever order its arguments were read back in. A Session read back from
    PostgreSQL returns them in jsonb's order (shorter keys first), not the order the
    model wrote or the Run that made the call still holds in memory, and a follow-up
    Run's first request would otherwise diverge from the previous Run's at the first
    call with more than one argument.
    """
    return {
        "id": call.id,
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": json.dumps(
                call.arguments,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ),
        },
    }


@dataclass(frozen=True, slots=True)
class AssistantTurn:
    """Complete provider response with text, reasoning, or tool calls.

    ``served_model`` is the model name the server stated for the response, which the provider
    adapter hands up. ``call`` is what the wrapper that sent the request says it ran with, set
    by that wrapper for the attempt that produced this turn; neither takes part in usage or
    cost, and a turn built from a stored entry has neither.
    """

    text: str
    tool_calls: tuple[ToolCall, ...]
    stop_reason: ToolStopReason
    reasoning: str = ""
    usage_details: dict[str, int] | None = None
    cost_details: dict[str, float] | None = None
    provider_state: dict[str, Any] | None = None
    served_model: str | None = None
    call: ModelCall | None = None


__all__ = [
    "LOADED_TOOLS",
    "LOAD_TOOLS",
    "AssistantTurn",
    "ToolCall",
    "ToolCallingUnavailableError",
    "ToolChoice",
    "ToolDefinition",
    "ToolStopReason",
    "tool_call_message",
]
