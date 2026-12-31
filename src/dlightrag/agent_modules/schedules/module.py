# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Schedules: what the owner has the Agent do again on a clock, and what a run it starts can tell them."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from dlightrag.agent_modules.schedules.flag import (
    SCHEDULE_FLAG_PIN,
    FlagHost,
    RunFlags,
    UnavailableFlags,
    fire_of_round,
    flag_for_owner_declaration,
    flag_offered,
    flag_pinned,
    flag_tools,
)
from dlightrag.agent_modules.schedules.own import (
    OwnHost,
    RunOwn,
    UnavailableOwn,
    own_tools,
    own_update_declaration,
)
from dlightrag.agent_modules.schedules.tools import (
    SCHEDULE_TOOL_NAMES,
    SCHEDULE_TOOLS_PIN,
    RunSchedules,
    ScheduleHost,
    UnavailableSchedules,
    schedule_tool_declarations,
    schedule_tools,
    schedule_tools_pinned,
)
from dlightrag.engine.agent.run.contract import (
    EVERY_REQUEST,
    Accepted,
    Admission,
    Bound,
    ChildExclusion,
    Declared,
    DeclaredTool,
    Door,
    RunServices,
    Shape,
    ToolGroup,
)
from dlightrag.engine.agent.tools.contracts import AgentTool

logger = logging.getLogger(__name__)

#: The line the Schedule tools of a person's turn are listed under where they are loaded when wanted
#: (ADR 0137). A run a Fire started paces or ends itself with its own, which stays declared.
_SCHEDULE_GROUP = ToolGroup(
    "Scheduled tasks (do something later or regularly, see what is scheduled, change it, stop it)"
)


@dataclass(frozen=True, slots=True)
class SchedulePin:
    """What a Run holds of this Module: the owner's Schedules (a turn a person started), the tools of
    a run a Fire started (tell its owner something, and change its own Schedule's clock), or neither.
    Never both: no Run is started by a person and by a clock."""

    manage: bool = False
    flag: bool = False
    #: The Fire whose goal this Run is a round of, when that is how it was started.
    fire_id: str | None = None
    #: The Run was accepted independent of the owner's other conversations: a Schedule it makes is too.
    independent: bool = False


class SchedulesModule:
    key = "schedules"
    # ``flag_for_owner`` is not listed: no Child is ever declared it (``declare``), so it does not
    # change what a Child's parent is told, and the sentence is paid for by every Run.
    child_exclusions = (
        ChildExclusion(
            "schedules", SCHEDULE_TOOL_NAMES, "keeping the user's Schedules ({tools}), "
        ),
    )

    def __init__(
        self,
        service: RunSchedules | None,
        keep_caller: Callable[..., Awaitable[None]] | None = None,
        flags: RunFlags | None = None,
        own: RunOwn | None = None,
    ) -> None:
        self._service = service
        self._keep_caller = keep_caller
        self._flags = flags
        self._own = own

    async def admit(self, door: Door) -> Admission[SchedulePin]:
        """Offered the owner's Schedules on a turn a person started, and the flag on a run a Fire
        started; both pinned with the Run like its tools.

        Whoever sent a person's turn is kept first, as the owner's one record of the latest human
        turn (ADR 0007 §3): the Run's own input never holds it. A turn with no caller, a
        queued message delivered later, leaves the record as it was, and one that cannot be kept
        never fails the turn: the tools then refuse as unavailable.
        """
        manage = door.person_started
        flag = flag_offered(door.continuation_kind, door.goal_id)
        if manage and self._keep_caller is not None and door.caller is not None:
            try:
                await self._keep_caller(owner_id=door.owner_id, caller=door.caller)
            except Exception:
                logger.warning("Could not keep the caller of a turn for Schedules", exc_info=True)
        fire_id = fire_of_round(door.continuation_kind, door.goal_id) if flag else None
        return Admission(
            SchedulePin(manage=manage, flag=flag, fire_id=fire_id, independent=door.independent)
            if manage or flag
            else None,
            {SCHEDULE_TOOLS_PIN: manage, SCHEDULE_FLAG_PIN: flag},
        )

    def restore(self, accepted: Accepted, run: RunServices) -> SchedulePin | None:
        """What the Run was accepted with, whichever process executes it."""
        manage = schedule_tools_pinned(accepted.prepared)
        flag = flag_pinned(accepted.prepared)
        fire_id = (
            fire_of_round(
                accepted.prepared.get("continuation_kind"), accepted.prepared.get("goal_id")
            )
            if flag
            else None
        )
        # What the Run was asked is part of its accepted request, so it is the same in every process.
        independent = accepted.prepared.get("independent") is True
        return (
            SchedulePin(manage=manage, flag=flag, fire_id=fire_id, independent=independent)
            if manage or flag
            else None
        )

    def declare(self, pin: SchedulePin, shape: Shape) -> Declared:
        # Only the turn a person started keeps the owner's Schedules, only a run a Fire started
        # marks its result for the owner, and a Child never does either.
        if shape.child:
            return Declared()
        managing = tuple(
            DeclaredTool(tool, _SCHEDULE_GROUP)
            for tool in (schedule_tool_declarations() if pin.manage else ())
        )
        fired = tuple(
            DeclaredTool(tool, EVERY_REQUEST)
            for tool in (
                (flag_for_owner_declaration(), own_update_declaration()) if pin.flag else ()
            )
        )
        return Declared((*managing, *fired))

    def bind(self, pin: SchedulePin, shape: Shape, run: RunServices) -> Bound:
        if shape.child:
            return Bound({})
        # A process with no service answers the tools as unavailable: the Run asked for them, and
        # no process need have them.
        tools: dict[str, Callable[[], AgentTool]] = {}
        if pin.manage:
            host = ScheduleHost(
                service=self._service or UnavailableSchedules(),
                owner_id=run.facts.owner_id,
                run_id=run.facts.run_id,
                workspaces=run.facts.workspaces,
                independent=pin.independent,
                protected_index=run.protected_index,
            )
            tools.update({tool.name: lambda tool=tool: tool for tool in schedule_tools(host=host)})
        if pin.flag:
            flagger = FlagHost(
                flags=self._flags or UnavailableFlags(),
                owner_id=run.facts.owner_id,
                run_id=run.facts.run_id,
                fire_id=pin.fire_id,
                protected_index=run.protected_index,
            )
            tools.update({tool.name: lambda tool=tool: tool for tool in flag_tools(host=flagger)})
            pacer = OwnHost(
                own=self._own or UnavailableOwn(),
                owner_id=run.facts.owner_id,
                run_id=run.facts.run_id,
                fire_id=pin.fire_id,
                protected_index=run.protected_index,
            )
            tools.update({tool.name: lambda tool=tool: tool for tool in own_tools(host=pacer)})
        return Bound(tools)
