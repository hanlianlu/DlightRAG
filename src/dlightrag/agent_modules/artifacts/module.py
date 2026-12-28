# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Artifacts: what the Run hands the reader as a file."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import cast

from dlightrag.agent_modules.artifacts.reading import PageReading, SecondReader
from dlightrag.agent_modules.artifacts.tools import (
    attach_artifact_declaration,
    attach_artifact_tool,
)
from dlightrag.engine.agent.run.contract import (
    ARTIFACTS,
    ENVIRONMENT,
    EVERY_REQUEST,
    NO_FACTS,
    Accepted,
    Admission,
    Bound,
    ChildExclusion,
    Declared,
    DeclaredTool,
    Door,
    NoFacts,
    PromptSection,
    RunServices,
    Shape,
    bill_tool_usage,
)

ARTIFACT_PUBLICATION_GUIDANCE = """\
The final Answer is the default deliverable. Do not create an Artifact merely because \
a workspace or `attach_artifact` is available, or because the research was extensive. \
Create one only when the user explicitly requests a file, report, export, or separate \
presentation; the complete deliverable is too long or structurally rich for one \
practical Answer; or a separate visual, interactive, or downloadable surface materially \
improves use. When an Artifact carries the complete deliverable, keep the final Answer \
to a concise orientation, key takeaways, and its link. Do not reproduce substantial \
portions of the Artifact unless the user explicitly requests both inline and file versions.

User-facing workspace files belong under `artifacts/`; attaching a root deliverable \
with `attach_artifact`, not answer text, authorizes its publication, and an \
`artifacts/...` workspace path is not a user-openable link. In each Markdown Artifact, \
apply the Citation Contract independently of the final Answer and of every other \
Artifact: put the citations inline beside the evidence-backed factual claims they \
support, add none when it has no such claims, and do not duplicate prose to do so. Only \
Markdown Artifacts have their citation markers resolved; in any other file type, name \
the source document and page in words. Keep active HTML self-contained. Do not invent \
resource ids.\
"""


class ArtifactsModule:
    key = ARTIFACTS
    #: Publication belongs to the Run that owns the answer. The sentence is worded by Skills,
    #: whose tools join it.
    child_exclusions = (ChildExclusion("publishing", ("attach_artifact",)),)

    def __init__(self, *, available: bool) -> None:
        self._available = available

    async def admit(self, door: Door) -> Admission[NoFacts]:
        return Admission(NO_FACTS if self._available else None)

    def restore(self, accepted: Accepted, run: RunServices) -> NoFacts | None:
        return NO_FACTS if run.artifacts_root is not None else None

    def declare(self, pin: NoFacts, shape: Shape) -> Declared:
        declaration = attach_artifact_declaration()
        # A published file is the workspace's, so there is nothing to attach without one.
        tools = (
            (DeclaredTool(declaration, EVERY_REQUEST),)
            if ENVIRONMENT in shape.held and not shape.child
            else ()
        )
        return Declared(
            tools,
            (
                PromptSection(
                    ARTIFACT_PUBLICATION_GUIDANCE, frozenset({declaration.name}), order=40
                ),
            ),
        )

    def bind(self, pin: NoFacts, shape: Shape, run: RunServices) -> Bound:
        return Bound(
            {
                attach_artifact_declaration().name: lambda: attach_artifact_tool(
                    cast(Path, run.artifacts_root),
                    scheduler=run.access,
                    limits=run.publication_limits,
                    environment=run.environment,
                    # An earlier Artifact is reached the way materialize reaches it.
                    admitted_bytes_reader=(
                        run.admitted_bytes_reader if run.resource_reader is not None else None
                    ),
                    # A Skill's own documents are its author's, never this Run's deliverable.
                    protected_digests=run.protected_digests,
                    # And a deliverable that reproduces their words is refused too (ADR 0046).
                    protected_index=run.protected_index,
                    # The record the reader will see, previewed while the Agent can still correct it.
                    delivery_ledger=run.delivery_ledger,
                    # The one Artifact name a built-in Skill lets claim sealed, and the gate run on it.
                    sealed_artifacts=run.sealed_artifacts,
                    page_reading=_page_reading(run),
                )
            }
        )


def _page_reading(run: RunServices) -> PageReading | None:
    """The readings of the Run's sealed pages, which are kept in its workspace."""
    if run.environment is None:
        return None
    return PageReading(
        reader=run.hosts.get(SecondReader),
        run_id=run.facts.run_id,
        artifacts_root=cast(Path, run.artifacts_root),
        environment=run.environment,
        scheduler=run.access,
        bill=partial(bill_tool_usage, run.trace),
    )
