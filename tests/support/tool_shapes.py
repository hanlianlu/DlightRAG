# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The shapes a Run is composed in, and what each one declares and binds.

A shape is one combination of capabilities. ``declared`` and ``bound`` compose it through the
registry's Modules, and the tool-order record, made before the Modules existed, is what they
must reproduce (ADR 0001). The flags are the ones a Run is accepted with: a Run always holds
Resources and Child Sessions, and the sandbox gives it the environment's tools and Artifacts
together.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from dlightrag.engine.agent.run.bindings import ConnectionSurface
from dlightrag.engine.agent.skills import SkillsBundleFactory
from dlightrag.engine.agent.tools.contracts import ToolDeclaration

#: The Child guidance every parent shape's ``spawn_agent`` carries.
MODEL_GUIDANCE = "Configured model roles."

type BrowserKind = Literal["plain", "register", "mailbox", "both"]


class _Arguments(BaseModel):
    query: str


@dataclass(frozen=True, slots=True)
class ToolShape:
    """One combination of capabilities, and the Session (parent or Child) that holds them."""

    resources: bool = True
    subagents: bool = True
    web: bool = False
    browser: BrowserKind | None = None
    connections: bool = False
    mcp_resources: bool = False
    environment: bool = False
    memory: bool = False
    goals: bool = False
    schedules: bool = False
    #: A Run a Schedule's Fire started: it holds the tool that marks its result for the owner, and
    #: never the Schedules, which only a turn a person started holds.
    fire: bool = False
    skills: Literal["none", "load", "publish"] = "none"
    child: bool = False
    narrow: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.fire and self.schedules:
            raise ValueError("no Run is started by a person and by a clock")

    @property
    def at_the_door(self) -> bool:
        """A person's turn can be accepted with this shape.

        A Child has no door, a Run without Resources or Child Sessions is not one a person's turn
        is accepted as, and the vertical's research tools are only ever offered with the
        Schedules, to a turn a person started. A Run a Fire started comes through the same door, as ``scheduled``.
        """
        reachable = not self.child and self.resources and self.subagents
        return reachable

    @property
    def may_register(self) -> bool:
        return self.browser in ("register", "both")

    @property
    def mailbox(self) -> bool:
        return self.browser in ("mailbox", "both")

    @property
    def surface(self) -> tuple[ConnectionSurface, ...]:
        """The enabled Connections a Run pins: present whenever either of their tools is."""
        if not (self.connections or self.mcp_resources):
            return ()
        return (
            ConnectionSurface(
                connection_id="a" * 32,
                token="Notion",
                label="Notion",
                instructions="Use page bodies for evidence.",
            ),
        )

    def connection_declarations(self) -> list[ToolDeclaration]:
        """The enabled Connections' tools as acceptance sees them."""
        if not self.connections:
            return []
        return [
            ToolDeclaration(name, "Remote tool.", _Arguments)
            for name in ("mcp__notion__search", "mcp__notion__fetch")
        ]

    def skills_factory(self, root: Path) -> SkillsBundleFactory | None:
        if self.skills == "none":
            return None
        return SkillsBundleFactory(
            global_root=root / "global",
            owner_root=root / "owners" if self.skills == "publish" else None,
        )


EVERYTHING = ToolShape(
    web=True,
    browser="both",
    connections=True,
    mcp_resources=True,
    environment=True,
    memory=True,
    goals=True,
    schedules=True,
    skills="publish",
)

#: The Run shapes the core's tool-order record and the Module composer are held to. None of them
#: names the vertical, so the record of each is the same in every tree.
SHAPES: dict[str, ToolShape] = {
    "bare": ToolShape(resources=False, subagents=False),
    "minimum": ToolShape(),
    "web": ToolShape(web=True),
    "environment": ToolShape(environment=True),
    "web_and_environment": ToolShape(web=True, environment=True),
    "browser": ToolShape(browser="plain"),
    "browser_registering_with_mail_beside_a_workspace": ToolShape(browser="both", environment=True),
    "connections": ToolShape(connections=True),
    "connections_with_resources": ToolShape(connections=True, mcp_resources=True),
    "memory": ToolShape(memory=True),
    "goals": ToolShape(goals=True),
    "schedules": ToolShape(schedules=True),
    "fire_started": replace(EVERYTHING, schedules=False, fire=True),
    "skills_to_load": ToolShape(skills="load"),
    "skills_to_publish": ToolShape(schedules=True, skills="publish"),
    "everything": EVERYTHING,
    "child_with_everything": replace(EVERYTHING, child=True),
    "child_narrowed": replace(EVERYTHING, child=True, narrow=("read", "search_web", "bash")),
    "child_asking_for_what_it_may_not_hold": replace(
        EVERYTHING,
        child=True,
        narrow=("create_goal", "attach_artifact", "spawn_agent", "no_such_tool", "search_web"),
    ),
    "child_with_connections_narrowed_away": ToolShape(
        child=True, connections=True, mcp_resources=True, narrow=("search_knowledge_base",)
    ),
    "child_without_a_workspace": ToolShape(
        child=True, web=True, connections=True, mcp_resources=True, skills="load"
    ),
}


__all__ = [
    "EVERYTHING",
    "MODEL_GUIDANCE",
    "SHAPES",
    "ToolShape",
]
