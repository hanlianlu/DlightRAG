# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The environment's tools: the Run's workspace and the shell that works in it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from dlightrag.engine.agent.environment.execution import ExecutionEnvironment
from dlightrag.engine.agent.environment.layers import DeclaredLayers
from dlightrag.engine.agent.environment.sandbox import (
    EGRESS_PROFILE_PIN,
    EgressProfile,
    pinned_egress,
)
from dlightrag.engine.agent.run.continuation_handles import RUN_NOTES_TOOL, SESSION_NOTE_DIRECTORY
from dlightrag.engine.agent.run.contract import (
    ENVIRONMENT,
    EVERY_REQUEST,
    RESOURCES,
    SKILLS,
    Accepted,
    Admission,
    Bound,
    ChildExclusion,
    Declared,
    DeclaredTool,
    Door,
    PromptSection,
    RunServices,
    Shape,
    ToolTraits,
    stating,
)
from dlightrag.engine.agent.tools.contracts import AdmittedBytesReader, ToolDeclaration
from dlightrag.engine.agent.tools.files import (
    bash_declaration,
    bash_tool,
    edit_declaration,
    edit_tool,
    find_declaration,
    find_tool,
    grep_declaration,
    grep_tool,
    materialize_declaration,
    materialize_tool,
    read_declaration,
    read_tool,
    write_declaration,
    write_tool,
)

# The date and time the request states are those of the Run's start; a shell can read them now.
CLOCK_GUIDANCE = (
    "The date and time stated in `<run_context>` on your request are those of the Run's start; "
    "`date -u` in the shell reads them now, when a long Run needs the exact time."
)

# What `notes/` and `tmp/` carry is stated on the workspace tools; this is the habit.
RUN_NOTE_GUIDANCE = """\
Before a step that uses a value you established earlier — a number, a path, an id, \
a page or table number — write that value into `notes/` inside your workspace, with \
where it came from and any choice you made where sources disagree. Do the same before \
you look something up a second time. A compaction names each note with the call that \
reads it again. Write conclusions, not a running log.\
"""

#: What a Run's workspace holds, stated once, on the shell.
#: The Session owns one workspace that each Run of this conversation continues (S1.1); a
#: Resource becomes a file only when the Agent asks for a copy (ADR 0016), and a
#: knowledge-base document is reached by search instead.
WORKSPACE_FACT = (
    "Each Run's workspace is the Session's workspace: the files earlier Runs of this "
    f"conversation left are already there, `{SESSION_NOTE_DIRECTORY}/` is its memory, and "
    "`tmp/` is scratch that is not carried to the next Run. Knowledge-base documents "
    "are never files in it"
)
#: What a Session that holds ``materialize`` adds to it.
_MATERIALIZE_CLAUSE = "; a Resource becomes one only when materialize copies its resource_id"

#: What a Run that holds Skills is told of the directory their files are laid down in, on the tools
#: that read, search and run what is in it (ADR 0122).
SKILLS_FACT = (
    "`skills/` is a read-only copy of the activated Skills' files; the Session does not carry it."
)
#: What a search adds to it: from the root it leaves that copy out, which would fill the limit with text
#: that is not the workspace's own.
SKILLS_SEARCH_FACT = (
    f"{SKILLS_FACT} A search of `.` leaves it out; name a path under `skills/` to search it."
)

#: What materialize copies and what the copy is; the tool itself stays product-neutral. The
#: shell says only that a copy is the way in, so this is the one list.
MATERIALIZE_FACT = (
    "Uploads, fetched pages and files, Agent Browser downloads and captures, and an earlier "
    "turn's Resources and Artifacts all copy. The Resource stays the source: cite what "
    "read_resource returns from it, never the copy. To compute on JSON, CSV or other data, copy "
    "the resource_id or url with format='original' and process the file with bash."
)

#: How far the sandbox's network reaches under each egress profile the Run may be pinned to
#: (``adapters/opensandbox/egress.py``): both deny every non-public range.
_EGRESS_FACTS: dict[EgressProfile, str] = {
    "open": "The network reaches public hosts and no private address.",
    "allowlist": "The network reaches only the domains the operator allows.",
}

#: What a command's own fetch is worth, and what the sandbox image holds. The packages are the
#: image's locked dependencies (``pyproject.toml``) and the commands are what the Dockerfile
#: installs on its PATH; a test holds both lists against them. ``uv`` is how a Run adds a package
#: the image lacks, into its own workspace.
_FETCH_FACT = (
    "What a command fetches itself is not evidence you can cite and carries none of the "
    "request headers the operator declares for a domain"
)
IMAGE_PACKAGES = ("numpy", "Pillow", "openpyxl", "python-docx", "httpx")
IMAGE_COMMANDS = ("node", "rg", "fd", "markitdown", "uv")
_IMAGE_FACT = (
    f"The image includes Python with packages such as {', '.join(IMAGE_PACKAGES)}, and commands "
    f"such as {', '.join(IMAGE_COMMANDS)}. For a Python library it lacks, run "
    "`uv run --with <package> python ...`, or `uv pip install --target <directory in the "
    "workspace> <package>` and set PYTHONPATH; it stays in this Session's workspace, never in the "
    "image, and the install needs the network to reach pypi.org and files.pythonhosted.org."
)


def _skills_fact(shape: Shape, *, search: bool = False) -> str:
    """What the file tools say of ``skills/``: only a Run that holds Skills has any."""
    if not shape.has("load_skill", unnarrowed=SKILLS in shape.held):
        return ""
    return SKILLS_SEARCH_FACT if search else SKILLS_FACT


def _stated[T: ToolDeclaration](tool: T, *facts: str) -> T:
    """The tool with the facts it is told appended, none when there are none."""
    text = " ".join(fact for fact in facts if fact)
    return stating(tool, text) if text else tool


@dataclass(frozen=True, slots=True)
class EnvironmentFacts:
    """What a Run was accepted with that its shell is told: how far the sandbox's network reaches."""

    egress: EgressProfile


class EnvironmentModule:
    key = ENVIRONMENT
    child_exclusions: tuple[ChildExclusion, ...] = ()

    def __init__(self, *, available: bool, layers: DeclaredLayers) -> None:
        self._available = available
        self._layers = layers

    async def admit(self, door: Door) -> Admission[EnvironmentFacts]:
        # What the sandbox's processes may reach is the Runtime Policy the Run was accepted under: the
        # door states it, read for whoever submits the Run or taken from the Run it continues.
        profile = door.egress
        return Admission(
            EnvironmentFacts(profile) if self._available else None, {EGRESS_PROFILE_PIN: profile}
        )

    def restore(self, accepted: Accepted, run: RunServices) -> EnvironmentFacts | None:
        if run.environment is None:
            return None
        return EnvironmentFacts(pinned_egress(accepted.prepared))

    def _shell_facts(self, pin: EnvironmentFacts, shape: Shape) -> str:
        """What the shell's description says of its environment: this Run's own sandbox."""
        cite = (
            "; cite a source with read_resource"
            if shape.has("read_resource", unnarrowed=RESOURCES in shape.held)
            else ""
        )
        workspace = WORKSPACE_FACT + (
            _MATERIALIZE_CLAUSE
            if shape.has("materialize", unnarrowed=RESOURCES in shape.held)
            else ""
        )
        # The host's own read-only layers, each named by the variable every command is given.
        named = [
            f"${name} is {layer.capability}"
            for layer in self._layers.declared
            for name, _ in layer.environment
        ]
        layers = (
            (f"Read-only layers, each named by an environment variable: {'; '.join(named)}.",)
            if named
            else ()
        )
        return " ".join(
            (
                f"{workspace}.",
                _EGRESS_FACTS[pin.egress],
                f"{_FETCH_FACT}{cite}.",
                _IMAGE_FACT,
                *layers,
            )
        )

    def declare(self, pin: EnvironmentFacts, shape: Shape) -> Declared:
        write = write_declaration()
        skills = _skills_fact(shape)
        tools = [
            # What a read returns of a Skill's document is what a delivery preview can state about
            # a required read.
            DeclaredTool(
                _stated(read_declaration(), skills),
                EVERY_REQUEST,
                ToolTraits(records_delivery=True),
            ),
            # The shell's command line is what a delivery preview can state about a verifier.
            DeclaredTool(
                _stated(bash_declaration(), self._shell_facts(pin, shape), skills),
                EVERY_REQUEST,
                ToolTraits(records_delivery=True),
            ),
            DeclaredTool(edit_declaration(), EVERY_REQUEST),
            DeclaredTool(write, EVERY_REQUEST),
            # Only a Run that can read Resources has any to copy.
            *(
                (DeclaredTool(stating(materialize_declaration(), MATERIALIZE_FACT), EVERY_REQUEST),)
                if RESOURCES in shape.held
                else ()
            ),
            DeclaredTool(
                _stated(grep_declaration(), _skills_fact(shape, search=True)), EVERY_REQUEST
            ),
            DeclaredTool(find_declaration(), EVERY_REQUEST),
        ]
        # Writing notes needs a workspace, and a Child, which does not keep the Run's notes, is
        # told nothing about them.
        sections = (
            PromptSection(CLOCK_GUIDANCE, frozenset({bash_declaration().name}), order=45),
            PromptSection(
                RUN_NOTE_GUIDANCE, frozenset({RUN_NOTES_TOOL}), order=50, parent_only=True
            ),
        )
        return Declared(tuple(tools), sections)

    def bind(self, pin: EnvironmentFacts, shape: Shape, run: RunServices) -> Bound:
        environment = cast(ExecutionEnvironment, run.environment)
        access = run.access
        # The tools are told which paths hold a protected Skill's text, and mark what they read there.
        withholding = None if run.skills is None else run.skills.withholding()
        skills = _skills_fact(shape)
        return Bound(
            {
                read_declaration().name: lambda: _stated(
                    read_tool(environment, access, spill=run.spill, withholding=withholding),
                    skills,
                ),
                bash_declaration().name: lambda: _stated(
                    bash_tool(
                        environment,
                        access,
                        output_stage_factory=run.output_stage_factory,
                        withholding=withholding,
                    ),
                    self._shell_facts(pin, shape),
                    skills,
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
                grep_declaration().name: lambda: _stated(
                    grep_tool(
                        environment,
                        access,
                        output_stage_factory=run.output_stage_factory,
                        withholding=withholding,
                    ),
                    _skills_fact(shape, search=True),
                ),
                find_declaration().name: lambda: find_tool(environment, access, spill=run.spill),
            }
        )
