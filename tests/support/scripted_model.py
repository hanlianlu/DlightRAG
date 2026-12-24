# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A tool-capable model that answers from a script and keeps every request as it was sent."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from dlightrag.engine.ai.messages import AssistantTurn, ToolCall, ToolChoice, ToolDefinition
from dlightrag.engine.ai.structured import StructuredOutput

#: The tokens every scripted turn says it used.
USED = {"prompt_tokens": 100, "completion_tokens": 10}


@dataclass(frozen=True)
class Asked:
    "One request, and what it says of the conversation so far."

    messages: list[dict[str, Any]]
    tools: tuple[ToolDefinition, ...]
    tool_choice: ToolChoice
    max_tokens: int | None
    structured_output: StructuredOutput | None

    @property
    def system(self) -> str:
        return self.messages[0]["content"]

    @property
    def text(self) -> str:
        "The question, as it was put."
        return self.messages[1]["content"]

    @property
    def told(self) -> dict[str, Any]:
        "The question, where it was put as JSON."
        return json.loads(self.text)

    @property
    def shown(self) -> list[Any]:
        "What the calls that succeeded returned, in turn: the value where the text is JSON."
        return [
            _value(message["content"])
            for message in self.messages
            if message["role"] == "tool" and not message["is_error"]
        ]

    @property
    def errors(self) -> list[str]:
        "What was wrong, in turn: the calls that failed and the answers that were not taken."
        return [
            message["content"]
            for message in self.messages[2:]
            if message["role"] == "user" or (message["role"] == "tool" and message["is_error"])
        ]


def _value(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text


#: A whole turn, the Tools it calls, a text, an object as its JSON, or the provider's own error.
type Reply = AssistantTurn | ToolCall | Sequence[ToolCall] | str | Mapping[str, Any] | Exception
type Script = Callable[[Asked], Reply]


class ScriptedModel:
    "Gives ``replies`` in turn, the last again and again, or what a function makes of each request."

    def __init__(self, *replies: Reply | Script) -> None:
        self.replies = list(replies)
        self.asked: list[Asked] = []

    async def __call__(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[ToolDefinition],
        tool_choice: ToolChoice = "auto",
        max_tokens: int | None = None,
        stable_prefix: int | None = None,
        structured_output: StructuredOutput | None = None,
    ) -> AssistantTurn:
        del stable_prefix
        asked = Asked(
            copy.deepcopy(messages), tuple(tools), tool_choice, max_tokens, structured_output
        )
        self.asked.append(asked)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if callable(reply):
            reply = reply(asked)
        if isinstance(reply, Exception):
            raise reply
        return self._turn(reply)

    def _turn(self, reply: Reply) -> AssistantTurn:
        if isinstance(reply, AssistantTurn):
            return reply
        if isinstance(reply, str | Mapping):
            text = reply if isinstance(reply, str) else json.dumps(reply)
            return AssistantTurn(text, (), "stop", usage_details=dict(USED))
        calls = [reply] if isinstance(reply, ToolCall) else reply
        numbered = tuple(
            replace(call, id=f"call-{len(self.asked)}-{n}")
            for n, call in enumerate(calls)  # type: ignore[arg-type]
        )
        return AssistantTurn("", numbered, "tool_use", usage_details=dict(USED))


def call(tool: str, **arguments: Any) -> ToolCall:
    "A call of a Tool; the model numbers the calls it makes."
    return ToolCall("", tool, arguments)
