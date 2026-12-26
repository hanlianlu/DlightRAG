# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Resources: reading and viewing what the Run has registered."""

from __future__ import annotations

from typing import cast

from dlightrag.engine.agent.run.contract import (
    ARTIFACTS,
    BROWSER,
    EVERY_REQUEST,
    NO_FACTS,
    RESOURCES,
    Accepted,
    Admission,
    Bound,
    ChildExclusion,
    Declared,
    DeclaredTool,
    Door,
    EvidenceBacking,
    NoFacts,
    RunServices,
    Shape,
    ToolTraits,
    stating,
)
from dlightrag.engine.agent.run.resources.models import PUBLISHED_ARTIFACT_HANDLE_PREFIX
from dlightrag.engine.agent.tools.contracts import ToolDeclaration
from dlightrag.engine.agent.tools.files import (
    ResourceReader,
    read_resource_declaration,
    read_resource_tool,
    view_declaration,
    view_tool,
)

#: A later Run of the Session adopts a published Artifact by the handle its link carries.
EARLIER_ARTIFACT_FACT = (
    "An Artifact an earlier Run published is reopened by its resource_id, the "
    f"`{PUBLISHED_ARTIFACT_HANDLE_PREFIX}…` id in its `artifact:` link."
)


def reading[T: ToolDeclaration](read: T, *, earlier_artifacts: bool) -> T:
    """Only ``read_resource`` in a Run that publishes can reopen an Artifact."""
    return stating(read, EARLIER_ARTIFACT_FACT) if earlier_artifacts else read


class ResourcesModule:
    """What a Resource says is cited as read, and the schema and text follow who else is held:
    a rendered read exists beside the browser, an earlier Artifact is reopened where Runs publish."""

    key = RESOURCES
    child_exclusions: tuple[ChildExclusion, ...] = ()

    async def admit(self, door: Door) -> Admission[NoFacts]:
        return Admission(NO_FACTS)

    def restore(self, accepted: Accepted, run: RunServices) -> NoFacts | None:
        return NO_FACTS if run.resource_reader is not None else None

    def declare(self, pin: NoFacts, shape: Shape) -> Declared:
        read = reading(
            read_resource_declaration(rendered=BROWSER in shape.held),
            earlier_artifacts=ARTIFACTS in shape.held,
        )
        return Declared(
            (
                # Kept under the ``read`` label it had before the split (ADR 0016), so an item
                # an earlier round recorded and the same text read again are one identity.
                DeclaredTool(read, EVERY_REQUEST, ToolTraits(evidence=EvidenceBacking("read"))),
                DeclaredTool(
                    view_declaration(),
                    EVERY_REQUEST,
                    ToolTraits(evidence=EvidenceBacking("view", visual=True)),
                ),
            )
        )

    def bind(self, pin: NoFacts, shape: Shape, run: RunServices) -> Bound:
        return Bound(
            {
                read_resource_declaration().name: lambda: reading(
                    read_resource_tool(
                        run.access,
                        resource_reader=cast(ResourceReader, run.resource_reader),
                        rendered=run.browser_available,
                    ),
                    earlier_artifacts=run.artifacts_root is not None,
                ),
                view_declaration().name: lambda: view_tool(
                    run.environment,
                    run.access,
                    resource_viewer=run.resource_viewer,
                    image_preparer=run.image_preparer,
                ),
            }
        )
