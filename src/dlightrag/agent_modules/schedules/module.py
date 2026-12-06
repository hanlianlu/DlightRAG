# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Schedules: what the owner has the Agent do again, on a clock."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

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
    NO_FACTS,
    Accepted,
    Admission,
    Bound,
    ChildExclusion,
    Declared,
    DeclaredTool,
    Door,
    NoFacts,
    RunServices,
    Shape,
)

logger = logging.getLogger(__name__)


class SchedulesModule:
    key = "schedules"
    child_exclusions = (
        ChildExclusion(
            "schedules", SCHEDULE_TOOL_NAMES, "keeping the user's Schedules ({tools}), "
        ),
    )

    def __init__(
        self,
        service: RunSchedules | None,
        keep_caller: Callable[..., Awaitable[None]] | None = None,
    ) -> None:
        self._service = service
        self._keep_caller = keep_caller

    async def admit(self, door: Door) -> Admission[NoFacts]:
        """Offered to a turn a person started, and pinned with the Run like its tools.

        Whoever sent it is kept first, as the owner's one record of the latest human turn
        (ADR 0103 Decision 12): the Run's own input never holds it. A turn with no caller, a
        queued message delivered later, leaves the record as it was, and one that cannot be kept
        never fails the turn: the tools then refuse as unavailable.
        """
        offered = door.research and door.person_started
        if offered and self._keep_caller is not None and door.caller is not None:
            try:
                await self._keep_caller(owner_id=door.owner_id, caller=door.caller)
            except Exception:
                logger.warning("Could not keep the caller of a turn for Schedules", exc_info=True)
        return Admission(NO_FACTS if offered else None, {SCHEDULE_TOOLS_PIN: offered})

    def restore(self, accepted: Accepted, run: RunServices) -> NoFacts | None:
        """What the Run was accepted with, whichever process executes it."""
        return NO_FACTS if schedule_tools_pinned(accepted.prepared) else None

    def declare(self, pin: NoFacts, shape: Shape) -> Declared:
        # Only the turn a person started keeps the owner's Schedules, and a Child never does.
        if shape.child:
            return Declared()
        return Declared(tuple(DeclaredTool(tool) for tool in schedule_tool_declarations()))

    def bind(self, pin: NoFacts, shape: Shape, run: RunServices) -> Bound:
        if shape.child:
            return Bound({})
        # A process with no Schedule service answers the tools as unavailable: the Run asked for
        # them, and no process need have them.
        host = ScheduleHost(
            service=self._service or UnavailableSchedules(),
            owner_id=run.facts.owner_id,
            run_id=run.facts.run_id,
            workspaces=run.facts.workspaces,
        )
        return Bound({tool.name: lambda tool=tool: tool for tool in schedule_tools(host=host)})
