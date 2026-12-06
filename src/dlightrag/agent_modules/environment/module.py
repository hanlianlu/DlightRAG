# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The environment's tools: the Run's workspace and the shell that works in it."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, cast

from dlightrag.engine.agent.environment.execution import ExecutionEnvironment
from dlightrag.engine.agent.environment.sandbox import EGRESS_PROFILE_PIN, EgressProfile
from dlightrag.engine.agent.run.continuation_handles import RUN_NOTES_TOOL, SESSION_NOTE_DIRECTORY
from dlightrag.engine.agent.run.contract import (
    ENVIRONMENT,
    NO_FACTS,
    RESOURCES,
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
    ToolTraits,
    stating,
)
from dlightrag.engine.agent.tools.contracts import AdmittedBytesReader
from dlightrag.engine.agent.tools.files import (
    bash_declaration,
    bash_tool,
    edit_declaration,
    edit_tool,
    find_declaration,
    find_tool,
    grep_declaration,
    grep_tool,
    ls_declaration,
    ls_tool,
    materialize_declaration,
    materialize_tool,
    read_declaration,
    read_tool,
    write_declaration,
    write_tool,
)

# What `notes/` and `tmp/` carry is stated on the workspace tools; this is the habit.
RUN_NOTE_GUIDANCE = """\
Before a step that uses a value you established earlier — a number, a path, an id, \
a page or table number — write that value into `notes/` inside your workspace, with \
where it came from and any choice you made where sources disagree. Do the same before \
you look something up a second time. A compaction names each note with the call that \
reads it again. Write conclusions, not a running log.\
"""

#: What a Run's workspace holds, stated once on the shell and once on the listing tool.
#: The Session owns one workspace that each Run of this conversation continues (S1.1); a
#: Resource becomes a file only when the Agent asks for a copy (ADR 0033), and a
#: knowledge-base document is reached by search instead.
WORKSPACE_FACT = (
    "Each Run's workspace is the Session's workspace: the files earlier Runs of this "
    f"conversation left are already there, `{SESSION_NOTE_DIRECTORY}/` is its memory, and "
    "`tmp/` is scratch that is not carried to the next Run. Knowledge-base documents "
    "are never files in it; a Resource becomes one only when materialize copies its resource_id."
)

#: What materialize copies and what the copy is; the tool itself stays product-neutral. The
#: shell and the listing tool say only that a copy is the way in, so this is the one list.
MATERIALIZE_FACT = (
    "Uploads, fetched pages and files, Agent Browser downloads and captures, and an earlier "
    "turn's Resources and Artifacts all copy. The Resource stays the source: cite what "
    "read_resource returns from it, never the copy."
)


class EnvironmentModule:
    key = ENVIRONMENT
    child_exclusions: tuple[ChildExclusion, ...] = ()

    def __init__(
        self, *, available: bool, egress: Callable[[Any], Awaitable[EgressProfile]]
    ) -> None:
        self._available = available
        self._egress = egress

    async def admit(self, door: Door) -> Admission[NoFacts]:
        # What the sandbox's processes may reach is the Runtime Policy the Run was accepted under,
        # read once for whoever submits it.
        profile = await self._egress(door.caller)
        return Admission(NO_FACTS if self._available else None, {EGRESS_PROFILE_PIN: profile})

    def restore(self, accepted: Accepted, run: RunServices) -> NoFacts | None:
        return NO_FACTS if run.environment is not None else None

    def declare(self, pin: NoFacts, shape: Shape) -> Declared:
        write = write_declaration()
        tools = [
            DeclaredTool(read_declaration()),
            # The shell's command line is what a delivery preview can state about a verifier.
            DeclaredTool(
                stating(bash_declaration(), WORKSPACE_FACT), ToolTraits(records_execution=True)
            ),
            DeclaredTool(edit_declaration()),
            DeclaredTool(write),
            # Only a Run that can read Resources has any to copy.
            *(
                (DeclaredTool(stating(materialize_declaration(), MATERIALIZE_FACT)),)
                if RESOURCES in shape.held
                else ()
            ),
            DeclaredTool(grep_declaration()),
            DeclaredTool(find_declaration()),
            DeclaredTool(stating(ls_declaration(), WORKSPACE_FACT)),
        ]
        # Writing notes needs a workspace, and a Child, which does not keep the Run's notes, is
        # told nothing about them.
        sections = (
            PromptSection(
                RUN_NOTE_GUIDANCE, frozenset({RUN_NOTES_TOOL}), order=50, parent_only=True
            ),
        )
        return Declared(tuple(tools), sections)

    def bind(self, pin: NoFacts, shape: Shape, run: RunServices) -> Bound:
        environment = cast(ExecutionEnvironment, run.environment)
        access = run.access
        return Bound(
            {
                read_declaration().name: lambda: read_tool(environment, access, spill=run.spill),
                bash_declaration().name: lambda: stating(
                    bash_tool(environment, access, output_stage_factory=run.output_stage_factory),
                    WORKSPACE_FACT,
                ),
                edit_declaration().name: lambda: edit_tool(environment, access, spill=run.spill),
                write_declaration().name: lambda: write_tool(environment, access),
                materialize_declaration().name: lambda: stating(
                    materialize_tool(
                        environment,
                        access,
                        admitted_bytes_reader=cast(AdmittedBytesReader, run.admitted_bytes_reader),
                    ),
                    MATERIALIZE_FACT,
                ),
                grep_declaration().name: lambda: grep_tool(
                    environment, access, output_stage_factory=run.output_stage_factory
                ),
                find_declaration().name: lambda: find_tool(environment, access, spill=run.spill),
                ls_declaration().name: lambda: stating(
                    ls_tool(environment, access), WORKSPACE_FACT
                ),
            }
        )
