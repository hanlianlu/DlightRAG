# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Human-wait Module: admits `ask_user` strictly on person-started Parent Runs (ADR 0136)."""

from __future__ import annotations

from dataclasses import dataclass

from dlightrag.agent_modules.human_wait.tools import (
    ASK_USER_PIN,
    ASK_USER_TOOL,
    ask_user_declaration,
    ask_user_tool,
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
)


@dataclass(frozen=True, slots=True)
class HumanWaitPin:
    """Whether this Run holds the durable `ask_user` clarification tool."""

    ask_user: bool = True


class HumanWaitModule:
    """Admits `ask_user` strictly when `door.person_started` is true and `not shape.child`."""

    key = "human_wait"
    child_exclusions: tuple[ChildExclusion, ...] = ()

    async def admit(self, door: Door) -> Admission[HumanWaitPin]:
        offered = bool(door.person_started)
        return Admission(
            HumanWaitPin(ask_user=True) if offered else None,
            {ASK_USER_PIN: offered},
        )

    def restore(self, accepted: Accepted, run: RunServices) -> HumanWaitPin | None:
        del run
        raw = accepted.prepared.get(ASK_USER_PIN)
        if isinstance(raw, bool):
            offered = raw
        else:
            offered = any(tool.name == ASK_USER_TOOL for tool in accepted.plan.tools)
        return HumanWaitPin(ask_user=True) if offered else None

    def declare(self, pin: HumanWaitPin, shape: Shape) -> Declared:
        if shape.child or not pin.ask_user:
            return Declared()
        return Declared((DeclaredTool(ask_user_declaration(), EVERY_REQUEST),))

    def bind(self, pin: HumanWaitPin, shape: Shape, run: RunServices) -> Bound:
        if shape.child or not pin.ask_user:
            return Bound({})
        return Bound({ASK_USER_TOOL: lambda: ask_user_tool(protected_index=run.protected_index)})


__all__ = ["HumanWaitModule", "HumanWaitPin"]
