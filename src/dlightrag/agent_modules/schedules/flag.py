# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""``flag_for_owner``: how a Run a Schedule's Fire started tells its owner something (ADR 0007).

Watching something is a Schedule whose prompt holds the condition: each Fire checks, ends in a
sentence when nothing changed, and does the work when something did. What was missing is a way for
that Run to make the owner look. This tool is it: the Run writes one line, and the owner is told it
in a notice that opens the conversation the Run is in, where the detail is the Run's answer.

The line is the Run's own words, and the boundary around it is what makes that safe to send: it is
one line of plain text of a bounded length (:func:`one_line`), the Notice shows it as text (never as
Markdown, never as a link) under words the server fixes and the Schedule's name, and the place it
points at is inside the application (ADR 0042 §4).

Only a Run a Fire started holds it: a Schedule's plain Run (``scheduled``) and the rounds of a goal
a Fire made. A Fire names its goal after itself (:func:`fire_goal_id`), which is how a later round,
admitted by the goal driver with no word of the Fire, still says whose it is. Acceptance pins the
answer in the Run's input (:data:`SCHEDULE_FLAG_PIN`), as it pins the Schedule tools, so whichever
process executes the Run composes what it was accepted with.
"""

from __future__ import annotations

import logging
import unicodedata
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Protocol

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from dlightrag.agent_modules.schedules.tools import (
    SCHEDULE_UNAVAILABLE,
    ScheduleRefusal,
)
from dlightrag.engine.agent.run.protected_files import ProtectedFileError, refuse_reproduction
from dlightrag.engine.agent.skill_protection import MIN_MASK_CHARS, ProtectedTextIndex
from dlightrag.engine.agent.tools.contracts import (
    AgentTool,
    ToolDeclaration,
    ToolResult,
    ToolRuntime,
)

logger = logging.getLogger(__name__)

#: The one tool of this file. A Child never holds it: marking the owner is the Run's own act.
FLAG_TOOL_NAME = "flag_for_owner"

#: Where acceptance pins, in the Run's prepared input, whether the Run is offered the tool.
SCHEDULE_FLAG_PIN = "schedule_flag_offered"

#: What the id of a goal a Fire made starts with; the rest is the Fire's id.
FIRE_GOAL_PREFIX = "goal-fire-"

#: What the Schedule's plain Run is called: no other path starts a Run of this kind.
_SCHEDULED = "scheduled"
_GOAL_ROUND = "goal_round"

#: The longest line a Run may tell its owner. A notice is read at a glance and on a lock screen.
MESSAGE_MAX_CHARS = 200

#: Characters that bend a line of plain text: controls and separators that break lines, and the format
#: characters (the bidirectional marks and overrides that make words read other than they are
#: written, zero-width characters that make two strings look alike, tag characters), except the
#: two joiners that spell emoji sequences and several scripts.
_LINE_BREAKERS = frozenset({"Cc", "Cs", "Co", "Cn", "Cf", "Zl", "Zp"})
_JOINERS = frozenset("\u200c\u200d")
_SCRIPT_WHITESPACE = frozenset("\n\t")


def bends_text(char: str) -> bool:
    """Whether a character is one plain text refuses: a control, a line or paragraph separator, an
    unassigned or private-use code point, or an invisible format character such as a directional
    mark or override, a zero-width space or a tag character. The zero-width joiners are plain text."""
    return char not in _JOINERS and unicodedata.category(char) in _LINE_BREAKERS


SCHEDULES_CANNOT_FLAG = (
    "The owner cannot be told from this process; say what you found in your answer"
)


def one_line(text: str) -> str:
    """The line a Run may tell its owner: plain text on one line, with something in it.

    Surrounding space is dropped. A line break, any other control character, a separator that
    breaks lines and the bidirectional overrides are refused rather than cleaned, so a Run is told
    what was wrong and writes it again; a longer line is refused by the field's own bound.
    """
    line = text.strip()
    if not line:
        raise ValueError("say what the owner should know in one line")
    if any(bends_text(char) for char in line):
        raise ValueError("one line of plain text: no line breaks or control characters")
    return line


def plain_script(text: str) -> str:
    """The text of a script, which may run over several lines: plain text and nothing that bends it.

    Line breaks and tabs are the text's own (a carriage return is not). Any other control character, a separator that breaks
    lines, and every format character (the bidirectional marks and overrides, zero-width
    characters, tag characters) are refused, so the text an owner reads is the text that runs.
    """
    if any(char not in _SCRIPT_WHITESPACE and bends_text(char) for char in text):
        raise ValueError("plain text: no control or invisible formatting characters")
    return text


def fire_goal_id(fire_id: str) -> str:
    """The id of the goal one Fire makes: the same Fire always names the same goal, and the goal
    names its Fire, so a round of it is known for a Fire's without asking anyone."""
    return f"{FIRE_GOAL_PREFIX}{fire_id}"


def fire_of_goal(goal_id: str | None) -> str | None:
    """The Fire a goal was made by, or ``None`` for a goal that no Fire made."""
    if not goal_id or not goal_id.startswith(FIRE_GOAL_PREFIX):
        return None
    try:
        return str(uuid.UUID(goal_id[len(FIRE_GOAL_PREFIX) :]))
    except ValueError:
        return None


def fire_of_round(continuation_kind: str | None, goal_id: str | None) -> str | None:
    """The Fire a goal round is for: the one its goal is named after, or ``None`` for a round that
    no Fire's goal asked for (a person's own goal, or any Run that is not a goal round: the goal a
    turn is admitted with is its Session's, whoever made it)."""
    return fire_of_goal(goal_id) if continuation_kind == _GOAL_ROUND else None


def flag_offered(continuation_kind: str | None, goal_id: str | None) -> bool:
    """Whether a Run of this kind and goal was started by a Fire: its plain Run, or a round of its goal.

    An allowlist: a kind nobody named is not offered the tool. A goal round of a person's own
    goal (a ``/goal``, or one the Agent made) names no Fire, so it is not offered it either.
    """
    return continuation_kind == _SCHEDULED or fire_of_round(continuation_kind, goal_id) is not None


def flag_pinned(prepared_input: Mapping[str, Any]) -> bool:
    """Whether the Run was accepted with the tool; a Run with no pin was not."""
    return prepared_input.get(SCHEDULE_FLAG_PIN) is True


class RunFlags(Protocol):
    """The owner's way to be told, as one Run reaches it. Scoped to ``owner_id`` and the Run.

    It names no Schedule: the Application finds the Fire this Run belongs to (``fire_id`` when
    the Run is a round of a Fire's goal, which says whose it is, else by the Run), and a call
    whose Fire or Schedule is gone tells nobody and fails nothing.
    """

    async def flag(
        self, *, owner_id: str, run_id: str, fire_id: str | None, message: str
    ) -> None: ...


class UnavailableFlags:
    """The port of a process composed with no way to tell an owner: every call is refused.

    A Run is composed with the tools it was accepted with, whichever process executes it.
    """

    async def flag(self, **_: Any) -> None:
        raise ScheduleRefusal(SCHEDULE_UNAVAILABLE, SCHEDULES_CANNOT_FLAG)


@dataclass(slots=True)
class FlagHost:
    """One Run's identity, bound before the tool composes."""

    flags: RunFlags
    owner_id: str
    run_id: str
    #: The Fire this Run is a round of the goal of, when it is one.
    fire_id: str | None = None
    #: Whether this Run has marked its result: a second call changes nothing.
    flagged: bool = False
    #: The index of protected Skill text, which a line the owner is shown is held to, as a message
    #: to another conversation is.
    protected_index: Callable[[], ProtectedTextIndex] | None = None


# No docstring: a model's schema would carry it, and every Run that holds the tool would pay for it.
class FlagForOwnerArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: Annotated[str, AfterValidator(one_line)] = Field(
        min_length=1,
        max_length=MESSAGE_MAX_CHARS,
        description="One line of plain text for the owner: no Markdown, no links.",
    )


FLAGGED = "Marked for the owner."

_FLAG_DESCRIPTION = (
    "Tell the Schedule's owner something, in one line of your own: they get a notice that opens "
    "this conversation. Send it for what they would act on, such as a conclusion that changed or "
    "something that happened, and say that thing itself, not that you checked. Never for a "
    "routine run with nothing new; when in doubt, do not send. A second call in this run changes "
    "nothing."
)


def flag_for_owner_declaration() -> ToolDeclaration:
    return ToolDeclaration(
        name=FLAG_TOOL_NAME,
        description=_FLAG_DESCRIPTION,
        input_model=FlagForOwnerArgs,
        replay_policy="never",
        contract_version=1,
    )


def flag_tools(*, host: FlagHost) -> list[AgentTool]:
    """Bind `flag_for_owner` to one Run's identity."""

    async def flag(raw: BaseModel, runtime: ToolRuntime) -> ToolResult:
        args = FlagForOwnerArgs.model_validate(raw)
        del runtime
        details = {"schedule_action": "flag"}
        if host.flagged:
            return ToolResult.text(FLAGGED, details=details)
        try:
            refuse_reproduction(
                host.protected_index() if host.protected_index is not None else None,
                "The line",
                args.message.encode("utf-8"),
                minimum=MIN_MASK_CHARS,
            )
        except ProtectedFileError as exc:
            return ToolResult.text(f"Nothing marked: {exc}", is_error=True)
        try:
            await host.flags.flag(
                owner_id=host.owner_id,
                run_id=host.run_id,
                fire_id=host.fire_id,
                message=args.message,
            )
        except ScheduleRefusal as refusal:
            return ToolResult.text(
                f"schedule refused ({refusal.code}): {refusal}",
                details={"schedule_error": refusal.code},
                is_error=True,
            )
        except Exception:
            # Telling the owner is never a reason for the Run to fail (ADR 0042).
            logger.warning("Could not mark the run %s for its owner", host.run_id, exc_info=True)
            return ToolResult.text(SCHEDULES_CANNOT_FLAG + ".", details=details)
        host.flagged = True
        return ToolResult.text(FLAGGED, details=details)

    return [flag_for_owner_declaration().bind(flag)]


__all__ = [
    "FIRE_GOAL_PREFIX",
    "FLAGGED",
    "FLAG_TOOL_NAME",
    "MESSAGE_MAX_CHARS",
    "SCHEDULES_CANNOT_FLAG",
    "SCHEDULE_FLAG_PIN",
    "FlagForOwnerArgs",
    "FlagHost",
    "RunFlags",
    "UnavailableFlags",
    "bends_text",
    "fire_goal_id",
    "fire_of_goal",
    "fire_of_round",
    "flag_for_owner_declaration",
    "flag_offered",
    "flag_pinned",
    "flag_tools",
    "one_line",
    "plain_script",
]
