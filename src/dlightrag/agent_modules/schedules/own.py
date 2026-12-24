# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""``update_schedule``, in a run a Fire started: the run decides when its own Schedule looks next (ADR 0007).

Watching something needs one Schedule, not a Schedule and a chain of one-off ones: each run ends
by deciding, from what it is waiting for, when it should be woken again, and says why. This is the
tool for it. It is a different declaration from the one a person's turn holds (which names a
Schedule by id and edits whatever its owner may), under the same name, because it is a different
act: it takes no Schedule at all, since it can only be the one that started this run, and no field
of the owner's (the prompt, the workspaces, the goal, the spend ceiling).

What it does to that Schedule is the least that lets a run pace itself: look next at an instant
(the recurrence, if there is one, carries on after it, so a run that forgets leaves a sparse
fallback), replace the recurrence, pause the Schedule, or end it. Every cadence rule of an owner's
binds it (the minimum interval, a valid recurrence), and each change carries a line of the run's own
words saying why, kept on the Schedule and on the Fire, so the owner can read the pacing the Agent
chose in the Schedules dialog. Like the line of ``flag_for_owner``, it is plain text on one line.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Protocol

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from dlightrag.agent_modules.schedules.flag import MESSAGE_MAX_CHARS, one_line
from dlightrag.agent_modules.schedules.tools import (
    CHECK_COMMAND_MAX_CHARS,
    SCHEDULE_STATE,
    SCHEDULE_UNAVAILABLE,
    SCHEDULES_UNAVAILABLE,
    ScheduleRecord,
    ScheduleRefusal,
    describe_cadence,
    next_run_words,
    read_instant,
    refusal_result,
)
from dlightrag.engine.agent.run.protected_files import ProtectedFileError, refuse_reproduction
from dlightrag.engine.agent.skill_protection import MIN_MASK_CHARS, ProtectedTextIndex
from dlightrag.engine.agent.tools.contracts import (
    AgentTool,
    ToolDeclaration,
    ToolResult,
    ToolRuntime,
)

#: The name is the person's tool's: a run holds one or the other, never both.
OWN_TOOL_NAME = "update_schedule"


# The two argument models carry no docstring and few words: a model's schema carries every one of
# them, and every Run a Fire started pays for the tool.
class NextLook(BaseModel):
    model_config = ConfigDict(extra="forbid")

    at: str | None = Field(
        default=None,
        description="The next look: a future ISO 8601 time, read on the Schedule's clock without an "
        "offset. A recurrence carries on after it.",
    )
    cron: str | None = Field(
        default=None, description="A new recurrence, five fields. Give `at` or `cron`."
    )
    zone: str | None = Field(
        default=None, description="An IANA zone, to read them on another clock."
    )

    @model_validator(mode="after")
    def _one_change(self) -> NextLook:
        if (self.at is None) == (self.cron is None):
            raise ValueError("give `at` or `cron`, one of them")
        return self


class OwnUpdateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: Annotated[str, AfterValidator(one_line)] = Field(
        min_length=1,
        max_length=MESSAGE_MAX_CHARS,
        description="Why, in one line of plain text: what you are waiting for.",
    )
    when: NextLook | None = None
    pause: bool = Field(default=False, description="Stop it until the user resumes it.")
    end: bool = Field(default=False, description="Finish it: what it watched is settled.")
    check: str | None = Field(
        default=None,
        max_length=CHECK_COMMAND_MAX_CHARS,
        description="The shell command each slot runs instead of a run, or an empty string to "
        "remove it. It prints only what needs a run, failures too, and keeps state in workspace "
        "files.",
    )

    @model_validator(mode="after")
    def _one_change(self) -> OwnUpdateArgs:
        looks = self.when is not None or self.check is not None
        if sum([looks, self.pause, self.end]) != 1:
            raise ValueError("name one change: `pause`, `end`, or `when` and/or `check`")
        if self.check is not None and self.when is not None and self.when.at is not None:
            raise ValueError(
                "a Schedule that checks looks at every slot: set `when.cron`, not `when.at`, "
                "beside `check`"
            )
        return self


@dataclass(frozen=True, slots=True)
class OwnChange:
    """What a run did to its Schedule: the Schedule as it now stands, and the plan the Fire keeps."""

    record: ScheduleRecord
    kind: str
    at: datetime | None


class RunOwn(Protocol):
    """A Fire's run's way to its own Schedule, as one Run reaches it. It names no Schedule: the
    Application finds the Fire this Run belongs to (``fire_id`` when the Run is a round of a Fire's
    goal, which says whose it is, else by the Run), and refuses a Run no Fire started."""

    async def change(
        self,
        *,
        owner_id: str,
        run_id: str,
        fire_id: str | None,
        at: datetime | None,
        cron: str | None,
        zone: str | None,
        pause: bool,
        end: bool,
        check: str | None,
        reason: str,
    ) -> OwnChange: ...


class UnavailableOwn:
    """The port of a process composed with no Schedule service: every call is refused."""

    async def change(self, **_: object) -> OwnChange:
        raise ScheduleRefusal(SCHEDULE_UNAVAILABLE, SCHEDULES_UNAVAILABLE)


@dataclass(slots=True)
class OwnHost:
    """One Run's identity, bound before the tool composes."""

    own: RunOwn
    owner_id: str
    run_id: str
    #: The Fire this Run is a round of the goal of, when it is one.
    fire_id: str | None = None
    #: The index of protected Skill text, which what a reader is shown (the reason, the command) is
    #: held to, as a message to another conversation is.
    protected_index: Callable[[], ProtectedTextIndex] | None = None
    #: Whether this Run has ended its Schedule: nothing it does after that changes it again.
    ended: bool = False


_OWN_DESCRIPTION = (
    "Change this Schedule, the one that started this run, and say why: set when it looks next by "
    "what you are waiting for (`when.at` is the next look, `when.cron` a new recurrence), pause it, "
    "end it once what it watched is settled, or set its `check` command (with a new recurrence in "
    "the same call if you like), which a run starts from only when it prints. A Schedule that checks "
    "looks at every slot, so `when.at` is refused beside it. The minimum interval applies; its "
    "prompt, goal and spend ceiling are the owner's."
)


def own_update_declaration() -> ToolDeclaration:
    return ToolDeclaration(
        name=OWN_TOOL_NAME,
        description=_OWN_DESCRIPTION,
        input_model=OwnUpdateArgs,
        replay_policy="never",
        contract_version=1,
    )


def _said(change: OwnChange, reason: str) -> str:
    record = change.record
    if change.kind == "ended":
        what = f'Ended the Schedule "{record.name}": it will not run again.'
    elif change.kind == "paused":
        what = f'Paused the Schedule "{record.name}" until the user resumes it.'
    elif change.kind == "watch":
        what = (
            f'Set the check command of the Schedule "{record.name}" and its recurrence: each slot '
            f"runs the command, and a run starts only when it prints. Runs: "
            f"{describe_cadence(record)}. Next check: {next_run_words(record)}."
        )
    elif change.kind == "check":
        what = (
            f'Set the check command of the Schedule "{record.name}": each slot runs it, and a run '
            "starts only when it prints. Runs: "
            f"{describe_cadence(record)}. Next check: {next_run_words(record)}."
            if record.check is not None
            else f'Removed the check command of the Schedule "{record.name}": each slot starts '
            f"a run again. Runs: {describe_cadence(record)}. Next run: {next_run_words(record)}."
        )
    else:
        what = (
            f'Moved the Schedule "{record.name}". Runs: {describe_cadence(record)}. '
            f"Next run: {next_run_words(record)}."
        )
    return f"{what} The user will read your reason: {reason}"


def own_tools(*, host: OwnHost) -> list[AgentTool]:
    """Bind the run's `update_schedule` to one Run's identity."""

    async def update(raw: BaseModel, runtime: ToolRuntime) -> ToolResult:
        args = OwnUpdateArgs.model_validate(raw)
        del runtime
        if host.ended:
            return refusal_result(
                SCHEDULE_STATE, "this run already ended its Schedule; it is not changed again"
            )
        when = args.when
        try:
            for subject, text in (("The reason", args.reason), ("The command", args.check or "")):
                refuse_reproduction(
                    host.protected_index() if host.protected_index is not None else None,
                    subject,
                    text.encode("utf-8"),
                    minimum=MIN_MASK_CHARS,
                )
        except ProtectedFileError as exc:
            return ToolResult.text(f"Nothing changed: {exc}", is_error=True)
        try:
            at = None if when is None or when.at is None else read_instant(when.at, when.zone)
            change = await host.own.change(
                owner_id=host.owner_id,
                run_id=host.run_id,
                fire_id=host.fire_id,
                at=at,
                cron=None if when is None else when.cron,
                zone=None if when is None else when.zone,
                pause=args.pause,
                end=args.end,
                check=args.check,
                reason=args.reason,
            )
        except ScheduleRefusal as error:
            return refusal_result(error.code, str(error))
        host.ended = change.kind == "ended"
        return ToolResult.text(
            _said(change, args.reason),
            subject=f"schedule {change.record.schedule_id}",
            details={"schedule_id": change.record.schedule_id, "schedule_action": change.kind},
        )

    return [own_update_declaration().bind(update)]


__all__ = [
    "OWN_TOOL_NAME",
    "NextLook",
    "OwnChange",
    "OwnHost",
    "OwnUpdateArgs",
    "RunOwn",
    "UnavailableOwn",
    "own_tools",
    "own_update_declaration",
]
