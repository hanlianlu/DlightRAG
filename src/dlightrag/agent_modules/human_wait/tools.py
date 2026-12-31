# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Structured user clarification tool (`ask_user`) backed by durable WaitingForHuman (ADR 0136)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dlightrag.engine.agent.run.protected_files import ProtectedFileError, refuse_reproduction
from dlightrag.engine.agent.skill_protection import MIN_MASK_CHARS, ProtectedTextIndex
from dlightrag.engine.agent.tools.contracts import (
    AgentTool,
    HumanWaitRequest,
    ToolDeclaration,
    ToolResult,
    ToolRuntime,
)

ASK_USER_TOOL: Final = "ask_user"
ASK_USER_PIN: Final = "ask_user_offered"
DEFAULT_ASK_USER_TTL_SECONDS: Final = 86_400

_MAX_OPTIONS: Final = 12
_MAX_OPTION_CHARS: Final = 200
_MAX_QUESTION_CHARS: Final = 2_000


class AskUserInput(BaseModel):
    """Arguments for asking the owner a clarifying question before continuing."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    question: str = Field(
        ...,
        min_length=1,
        max_length=_MAX_QUESTION_CHARS,
        description=(
            "A clear, concise clarifying question for the user. Ask only when a material "
            "ambiguity, missing preference, or scope choice would meaningfully change the work."
        ),
    )
    options: list[str] | None = Field(
        default=None,
        description=(
            "Optional concise choices for quick selection (at most 12 choices). Leave omitted "
            "when an open-ended answer is clearer."
        ),
    )
    allow_free_text: bool = Field(
        default=True,
        description=(
            "Whether the user may type a custom free-text response in addition to or instead of "
            "selecting an option. Defaults to true."
        ),
    )

    @field_validator("options", mode="after")
    @classmethod
    def _normalize_options(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in value:
            option = raw.strip()
            if not option:
                continue
            if len(option) > _MAX_OPTION_CHARS:
                raise ValueError(f"each option must be at most {_MAX_OPTION_CHARS} characters")
            if option not in seen:
                seen.add(option)
                cleaned.append(option)
        if len(cleaned) > _MAX_OPTIONS:
            raise ValueError(f"options may contain at most {_MAX_OPTIONS} choices")
        return cleaned or None

    @model_validator(mode="after")
    def _require_options_when_free_text_disabled(self) -> AskUserInput:
        if not self.allow_free_text and not self.options:
            raise ValueError(
                "options must include at least one choice when allow_free_text is false"
            )
        return self


def ask_user_declaration() -> ToolDeclaration:
    """Declare the durable `ask_user` clarification tool."""
    return ToolDeclaration(
        name=ASK_USER_TOOL,
        description=(
            "Pause the current turn and ask the user a concise clarifying question before "
            "continuing. Use this only when a material ambiguity, missing choice, or required "
            "preference cannot be inferred from the conversation or tools and guessing would "
            "waste work or go down the wrong path. Optionally provide concise clickable options "
            "and allow free-text input. Do not use this for routine progress updates or to ask "
            "permission before every normal tool call."
        ),
        input_model=AskUserInput,
        replay_policy="never",
        read_only=False,
        compactable=False,
    )


def ask_user_tool(
    *,
    protected_index: Callable[[], ProtectedTextIndex] | None = None,
) -> AgentTool:
    """Bind `ask_user` so execution transitions cleanly into durable `WaitingForHuman`."""

    async def execute(raw_args: BaseModel, runtime: ToolRuntime) -> ToolResult:
        del runtime
        if not isinstance(raw_args, AskUserInput):
            raise TypeError("ask_user requires AskUserInput")
        if protected_index is not None:
            protected_text = protected_index()
            try:
                refuse_reproduction(
                    protected_text,
                    "The question",
                    raw_args.question.encode("utf-8"),
                    minimum=MIN_MASK_CHARS,
                )
                if raw_args.options:
                    for option in raw_args.options:
                        refuse_reproduction(
                            protected_text,
                            "An option",
                            option.encode("utf-8"),
                            minimum=MIN_MASK_CHARS,
                        )
                    for subject, combined in (
                        ("The options", "\n".join(raw_args.options)),
                        ("The options", "".join(raw_args.options)),
                        (
                            "The question and options",
                            "\n".join((raw_args.question, *raw_args.options)),
                        ),
                        (
                            "The question and options",
                            raw_args.question + "".join(raw_args.options),
                        ),
                    ):
                        refuse_reproduction(
                            protected_text,
                            subject,
                            combined.encode("utf-8"),
                            minimum=MIN_MASK_CHARS,
                        )
            except ProtectedFileError as exc:
                return ToolResult.text(str(exc), is_error=True)
        prompt_payload: dict[str, Any] = {
            "question": raw_args.question,
            "options": list(raw_args.options) if raw_args.options is not None else None,
            "allow_free_text": raw_args.allow_free_text,
        }
        return ToolResult.text(
            "",
            subject=raw_args.question,
            human_wait=HumanWaitRequest(
                wait_kind="ask_user",
                prompt_payload=prompt_payload,
                ttl_seconds=DEFAULT_ASK_USER_TTL_SECONDS,
            ),
        )

    return ask_user_declaration().bind(execute)


__all__ = [
    "ASK_USER_PIN",
    "ASK_USER_TOOL",
    "AskUserInput",
    "DEFAULT_ASK_USER_TTL_SECONDS",
    "ask_user_declaration",
    "ask_user_tool",
]
