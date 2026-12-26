# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Child Sessions: the harness's tools, standing where they stand among the Modules'.

Not a capability a Run holds but how it runs, so this Module has no switch of its own; it is in
the registry for its place, between Artifacts' tools and Profile Memory's.
"""

from __future__ import annotations

from dataclasses import dataclass

from dlightrag.engine.agent.run.children.subagents import (
    child_guidance_declarations,
    child_guidance_tools,
    subagent_declarations,
    subagent_tools,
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

#: The tools that start, read and steer Children, which only the Run that owns their shape holds.
CONTROL_TOOLS = tuple(declaration.name for declaration in subagent_declarations(forbidden=""))


@dataclass(frozen=True, slots=True)
class ChildSessionsPin:
    #: The accepted endpoint facts a parent's ``spawn_agent`` states; a Child has none to give.
    model_guidance: str | None


class ChildSessionsModule:
    key = "child_sessions"
    child_exclusions = (ChildExclusion("children", CONTROL_TOOLS, "controlling children, "),)

    async def admit(self, door: Door) -> Admission[ChildSessionsPin]:
        return Admission(ChildSessionsPin(model_guidance=door.model_guidance))

    def restore(self, accepted: Accepted, run: RunServices) -> ChildSessionsPin | None:
        host = run.subagent_host
        return None if host is None else ChildSessionsPin(model_guidance=host.model_guidance)

    def declare(self, pin: ChildSessionsPin, shape: Shape) -> Declared:
        declarations = (
            child_guidance_declarations()
            if shape.child
            else subagent_declarations(
                forbidden=shape.child_sentence, model_guidance=pin.model_guidance
            )
        )
        return Declared(tuple(DeclaredTool(tool, EVERY_REQUEST) for tool in declarations))

    def bind(self, pin: ChildSessionsPin, shape: Shape, run: RunServices) -> Bound:
        host = run.subagent_host
        if host is None:
            return Bound({})
        declarations = tuple(tool.declaration for tool in self.declare(pin, shape).tools)
        tools = (
            child_guidance_tools(host=host)
            if shape.child
            else subagent_tools(host=host, declarations=declarations)
        )
        return Bound({tool.name: lambda tool=tool: tool for tool in tools})
