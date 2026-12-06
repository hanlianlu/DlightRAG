# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Skills: the procedures the Agent may load, and the owner's way to publish them."""

from __future__ import annotations

from dataclasses import dataclass

from dlightrag.engine.agent.run.contract import (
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
from dlightrag.engine.agent.skills import (
    SkillsBundleFactory,
    delete_skill_declaration,
    publish_skill_declaration,
    set_skill_enabled_declaration,
    skill_declarations,
)


@dataclass(frozen=True, slots=True)
class SkillsPin:
    #: Skills may be loaded: some root is configured.
    load: bool
    #: The owner may publish Skills of their own.
    publish: bool


class SkillsModule:
    """What the process has configured: the roots Skills are read from and published to."""

    key = "skills"
    #: Publishing is the Run's, whether it attaches a file or publishes a Skill. This Module
    #: words the group; Artifacts put attach_artifact in it.
    child_exclusions = (
        ChildExclusion(
            "publishing",
            tuple(
                declaration().name
                for declaration in (
                    publish_skill_declaration,
                    delete_skill_declaration,
                    set_skill_enabled_declaration,
                )
            ),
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
        return Admission(SkillsPin(load=load, publish=publish))

    def restore(self, accepted: Accepted, run: RunServices) -> SkillsPin | None:
        """What the Run's own bundle offers, which is what the process was configured with."""
        if run.skills is None:
            return None
        load, publish = run.skills.offers()
        return SkillsPin(load=load, publish=publish)

    def declare(self, pin: SkillsPin, shape: Shape) -> Declared:
        return Declared(
            tuple(
                DeclaredTool(tool)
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
            # The model whose window a result is, and the workspace surface ``write_to`` copies
            # through: the environment and scheduler the file tools are bound to, so a Skill's
            # write is accounted exactly as ``write`` is.
            model_profile=run.model_profile,
            environment=run.environment,
            scheduler=run.access,
            # Only the parent's kit tool holds the preparations; a Child has no such tool.
            subject_preparers=None if shape.child else dict(run.subject_preparers),
        )
        return Bound({tool.name: lambda tool=tool: tool for tool in tools})
