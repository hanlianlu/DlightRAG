# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Skills: the procedures the Agent may load, and the owner's way to publish them."""

from __future__ import annotations

from dataclasses import dataclass

from dlightrag.engine.agent.run.contract import (
    EVERY_REQUEST,
    SKILLS,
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
    ToolTraits,
)
from dlightrag.engine.agent.skill_reads import LOAD_SKILL_TOOL
from dlightrag.engine.agent.skills import (
    SkillsBundleFactory,
    delete_skill_declaration,
    publish_skill_declaration,
    set_skill_enabled_declaration,
    skill_declarations,
)

#: Prepared-input pin recording whether skill publishing tools were admitted at the door.
SKILL_PUBLISH_PIN = "skill_publish_offered"

_PUBLISH_TOOL_TUPLE = tuple(
    declaration().name
    for declaration in (
        publish_skill_declaration,
        delete_skill_declaration,
        set_skill_enabled_declaration,
    )
)
_PUBLISH_TOOL_NAMES = frozenset(_PUBLISH_TOOL_TUPLE)
_SKILL_PUBLISH_GROUP = ToolGroup(
    "Personal Skills (publish, enable or disable, or delete the user's own skills)"
)


@dataclass(frozen=True, slots=True)
class SkillsPin:
    #: Skills may be loaded: some root is configured.
    load: bool
    #: The owner may publish Skills of their own.
    publish: bool


class SkillsModule:
    """What the process has configured: the roots Skills are read from and published to."""

    key = SKILLS
    #: Publishing is the Run's, whether it attaches a file or publishes a Skill. This Module
    #: words the group; Artifacts put attach_artifact in it.
    child_exclusions = (
        ChildExclusion(
            "publishing",
            _PUBLISH_TOOL_TUPLE,
            "and publishing ({tools})",
            closes=True,
        ),
    )

    def __init__(self, factory: SkillsBundleFactory | None) -> None:
        self._factory = factory

    async def admit(self, door: Door) -> Admission[SkillsPin]:
        if self._factory is None:
            return Admission()
        load, publish = self._factory.offers()
        # Skill publishing mutates the owner's standing procedure library; gate it to
        # person-started Runs so unattended Schedule/Goal Runs can load but never publish.
        admitted_publish = publish and door.person_started
        return Admission(
            SkillsPin(load=load, publish=admitted_publish),
            {SKILL_PUBLISH_PIN: admitted_publish},
        )

    def restore(self, accepted: Accepted, run: RunServices) -> SkillsPin | None:
        """What the Run was accepted with: load from process config, publish from the accepted pin."""
        if run.skills is None:
            return None
        load, configured_publish = run.skills.offers()
        pinned = accepted.prepared.get(SKILL_PUBLISH_PIN)
        if isinstance(pinned, bool):
            publish = configured_publish and pinned
        else:
            # Legacy or fixture Accepted records without the explicit pin follow the accepted plan.
            publish = configured_publish and any(
                tool.name in _PUBLISH_TOOL_NAMES for tool in accepted.plan.tools
            )
        return SkillsPin(load=load, publish=publish)

    def declare(self, pin: SkillsPin, shape: Shape) -> Declared:
        return Declared(
            tuple(
                # What an activation recorded is what a document's reading is judged against.
                DeclaredTool(
                    tool,
                    _SKILL_PUBLISH_GROUP if tool.name in _PUBLISH_TOOL_NAMES else EVERY_REQUEST,
                    ToolTraits(records_delivery=tool.name == LOAD_SKILL_TOOL),
                )
                for tool in skill_declarations(
                    load=pin.load, publish=pin.publish, child=shape.child
                )
            )
        )

    def bind(self, pin: SkillsPin, shape: Shape, run: RunServices) -> Bound:
        if run.skills is None:
            return Bound({})
        tools = run.skills.tools(
            child=shape.child,
            delivery_ledger=run.delivery_ledger,
            # What the Session's own model was handed of SKILL.md: a Child, which has its own context,
            # is handed it afresh.
            shown_bodies=(
                run.delivery_ledger.record.shown
                if run.delivery_ledger is not None and not shape.child
                else None
            ),
            # The workspace surface a Skill's files are laid down through: the environment and
            # scheduler the file tools are bound to, so the writes are accounted as ``write`` is.
            environment=run.environment,
            scheduler=run.access,
            # Only the parent's kit tool holds the preparations; a Child has no such tool.
            subject_preparers=None if shape.child else dict(run.subject_preparers),
            recall_skill=run.recall_skill,
        )
        if not pin.publish:
            tools = tuple(tool for tool in tools if tool.name not in _PUBLISH_TOOL_NAMES)
        return Bound({tool.name: lambda tool=tool: tool for tool in tools})
