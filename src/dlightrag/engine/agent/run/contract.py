# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What an Agent Module is to the Run that holds it (ADR 0001 §4).

A Module is one capability a Run may hold. This is the shape of what it declares: its
tools in the order it gives them, the system sections its tools switch on, and the sentence about
what a Child may not hold that it takes part in. The registry's order is the tools' order, every
Module's tools being contiguous, so nothing here ranks a tool.

A Module is held when its key is among the Run's pins. ``declare`` is pure: it reads its own pin,
whether the Run is a Child, and which other Modules are held, because declarations depend on one
another in a cycle (``read_resource``'s schema on the browser, the browser's on the environment,
``materialize`` on Resources, ``read_resource``'s text on Artifacts, the file tools' text on
Skills), so the held set is computed first. ``admit`` decides at the door whether the Run holds the Module, ``restore`` reads the pin
back at execution, and ``bind`` builds the tools. ``bind`` is pure and repeatable and acquires no
resource, because a Run's tools are prepared more than once (the pin probe, validation, every
Child spawn): whatever a Module must let go of when the Run ends is not something ``bind`` took
but something the Run's execution did with it, so it is ``close``'s, which belongs to the Run and
not to a Session: it runs once, for the Run's own Session, from the pin and the substrate alone.

What every Run is built on is not a Module: the Resource registry, the Run's Web chains and
browsing session, the workspace, spill, the ledgers and the Skills catalog facts. They are the
Run's substrate, and ``RunServices`` is what a Module reads of it. A Module builds its own tool host
from the substrate in ``bind``. What only the product can build, because it closes over the
Run's request, travels in ``RunServices.hosts`` under the class its Module defines for it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final, Protocol, runtime_checkable

from dlightrag.engine.agent.environment.access import AccessScheduler
from dlightrag.engine.agent.environment.execution import ExecutionEnvironment
from dlightrag.engine.agent.environment.sandbox import EgressProfile
from dlightrag.engine.agent.run.agent_browser.run import RunBrowsing
from dlightrag.engine.agent.run.bindings import (
    ConnectionSurface,
    RunConnectionBinding,
    RunToolClaim,
)
from dlightrag.engine.agent.run.children.subagents import SubagentHost
from dlightrag.engine.agent.run.published_artifacts import PublicationLimits
from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
from dlightrag.engine.agent.sealed_artifact import SealedArtifact
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.skill_delivery import DeliveryLedger
from dlightrag.engine.agent.skill_protection import ProtectedTextIndex
from dlightrag.engine.agent.skill_subject import SubjectPreparer
from dlightrag.engine.agent.skills import SkillsBundle
from dlightrag.engine.agent.tools.contracts import AdmittedBytesReader, AgentTool, ToolDeclaration
from dlightrag.engine.agent.tools.files import (
    ImagePreparer,
    ResourceReader,
    ResourceViewer,
    SpillWriter,
)
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.providers.base import usage_counters
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.web_sources.service import WebChains

#: The Modules whose declarations read one another's presence, in the cycle the module docstring
#: names. Every other Module is read by none, so none has a key here.
RESOURCES = "resources"
BROWSER = "browser"
ENVIRONMENT = "environment"
ARTIFACTS = "artifacts"
SKILLS = "skills"


#: The key of a Run's trace under which stands what its tools billed on model calls of their own.
TOOL_USAGE: Final = "tool_usage"


def bill_tool_usage(trace: dict[str, Any], usage: object) -> None:
    """Add what a tool's own model call billed to the Run's trace, which the Run's usage takes in:
    the Session records only the turns of its agents."""
    total = trace.setdefault(TOOL_USAGE, {})
    for key, value in (usage_counters(usage) or {}).items():
        total[key] = total.get(key, 0) + value


def stating[T: ToolDeclaration](tool: T, fact: str) -> T:
    """Append one product fact to a product-neutral tool's description."""
    return replace(tool, description=f"{tool.description} {fact}")


@dataclass(frozen=True, slots=True)
class NoFacts:
    """The pin of a Module that is held or not and has nothing else to say."""


NO_FACTS = NoFacts()


@dataclass(frozen=True, slots=True)
class Accepted:
    """What a Run was accepted with, as the door pinned it."""

    #: The Plan the Run was accepted with.
    plan: AgentRunPlan
    prepared: Mapping[str, Any] = field(default_factory=lambda: {})


@dataclass(frozen=True, slots=True)
class Door:
    """What acceptance knows when it asks each Module whether the Run holds it."""

    owner_id: str
    #: Whoever submits, as the Runtime Policies name them; ``None`` for a turn nobody submitted.
    caller: object | None
    #: A person started this turn, so it may keep what the owner has the Agent do again.
    person_started: bool
    #: The Run's Web chains can search.
    web_search: bool
    #: What a parent's ``spawn_agent`` states of the models the Run was accepted with.
    model_guidance: str
    #: How far the sandbox's network reaches for this Run: the Runtime Policy for whoever submitted it, or
    #: the value the Run it continues was accepted under when nobody did.
    egress: EgressProfile
    #: The Agent Session the Run continues and what the turn continues, for a Module that pins
    #: something of the Session as the Run begins.
    agent_session_id: str = ""
    continuation_kind: str | None = None
    #: The goal a goal round serves, so a Module can tell whose goal it is.
    goal_id: str | None = None
    #: The caller asked for a Run that reads nothing of the owner's other conversations, so a Module
    #: that reaches them does not hold it.
    independent: bool = False


@dataclass(frozen=True, slots=True)
class Admission[P]:
    """One Module's answer at the door.

    ``stored`` is written under the prepared-input keys the Module owns whether or not the Module is
    held, since a Run is executed by whichever process claims it and reads its pins there.
    """

    pin: P | None = None
    stored: Mapping[str, Any] = field(default_factory=lambda: {})
    #: Connections alone: the bindings written in the acceptance transaction, and the enabled
    #: Connections' secret-free surface the Run pins for guidance and resources.
    connection_bindings: tuple[RunConnectionBinding, ...] = ()
    connection_surface: tuple[ConnectionSurface, ...] = ()


@dataclass(frozen=True, slots=True)
class EvidenceBacking:
    """A tool whose result is itself Evidence the Run may cite: what it is called, and its shape."""

    #: The name the admitted passage carries for the tool that read it.
    label: str
    #: One passage per attached image rather than one for the text.
    visual: bool = False


@dataclass(frozen=True, slots=True)
class ToolTraits:
    """What a wrapper would otherwise be applied to a tool by its name for."""

    evidence: EvidenceBacking | None = None
    #: A long result is spilled to the workspace and continued by handle.
    spill_bounded: bool = False
    #: What the call did is reported to the delivery ledger: a command line, the lines of a file read.
    records_delivery: bool = False


@dataclass(frozen=True, slots=True)
class ToolGroup:
    """What the list says of a tool that is loaded when wanted (ADR 0137)."""

    #: The line or block the tool is listed under.
    label: str
    #: A server the user connected: its words are data from outside the product.
    external: bool = False


#: A tool whose definition is in every request of a Run that holds it: most Runs call it, or one that
#: had to ask for it first would do worse. It takes room in each of those requests.
EVERY_REQUEST: Final = None


@dataclass(frozen=True, slots=True)
class DeclaredTool:
    declaration: ToolDeclaration
    #: Has no default, so whoever adds a tool decides: ``EVERY_REQUEST``, or, for one most Runs
    #: never call, the group it is listed under until a task wants it (ADR 0137).
    group: ToolGroup | None
    traits: ToolTraits = ToolTraits()


@dataclass(frozen=True, slots=True)
class PromptSection:
    """Guidance a Session's system prompt carries when it holds one of ``when_held``."""

    text: str
    when_held: frozenset[str]
    #: Where the section stands among the others; equal orders keep the registry's.
    order: int
    #: The Run's own habit, which a Child holding the same tool is not told.
    parent_only: bool = False


@dataclass(frozen=True, slots=True)
class ReferenceSection:
    """Data a Session's request carries after its transcript, in a message of its own, when the
    Session holds one of ``when_held``: text from outside the product, never the system prompt."""

    text: str
    when_held: frozenset[str]
    #: Where the section stands among the others; equal orders keep the registry's.
    order: int


@dataclass(frozen=True, slots=True)
class ChildExclusion:
    """Tools a Child never holds, and how the Child guidance's sentence says so.

    The sentence is part of every provider request, so a group's ``text`` is verbatim, with
    ``{tools}`` where the group's names go. A group names its text once, however many Modules
    contribute tools to it. The sentence is a list, and the one group that ends it says so
    (``closes``) and stands last in the registry: a Module placed after it would otherwise
    produce a sentence that does not parse.
    """

    group: str
    tools: tuple[str, ...]
    text: str = ""
    #: This group's text is the list's last item: it carries the list's "and".
    closes: bool = False


@dataclass(frozen=True, slots=True)
class Shape:
    """What a declaration may read besides its own pin."""

    held: frozenset[str]
    child: bool = False
    #: The sentence about what a Child may not hold that ``spawn_agent`` carries: the same for
    #: every Run of the process, whatever it holds.
    child_sentence: str = ""
    #: The tools the Session finally holds, once a caller narrowed them; ``None`` while the Run's
    #: whole set stands. A description that names another tool says so only of one the Session has.
    tools: frozenset[str] | None = None
    #: The tools the Session holds and does not declare: set by the composer for ``bind``, so a text
    #: that sends the model to such a tool can say to load it first.
    on_demand: frozenset[str] = frozenset()

    def has(self, tool: str, *, unnarrowed: bool) -> bool:
        """Whether the Session holds *tool*: by name when its tools were narrowed, otherwise as the
        Run's own set says (*unnarrowed*)."""
        return unnarrowed if self.tools is None else tool in self.tools


@dataclass(frozen=True, slots=True)
class Declared:
    tools: tuple[DeclaredTool, ...] = ()
    sections: tuple[PromptSection, ...] = ()
    references: tuple[ReferenceSection, ...] = ()


@dataclass(frozen=True, slots=True)
class RunFacts:
    """What the executor knows of a Run before it composes, and what its Modules resolved of it."""

    owner_id: str = ""
    run_id: str = ""
    #: The Agent Session the Run continues, and the lane of it that is this conversation.
    session_id: str = ""
    lane_id: str = ""
    workspaces: tuple[str, ...] = ()
    #: What each ``ResolvingModule`` read asynchronously before the Run composed, under its key.
    resolved: Mapping[str, object] = field(default_factory=lambda: {})


@dataclass(frozen=True, slots=True)
class Hosts:
    """What only the product can build for a Module, each held under the class its Module defines.

    A host is a closure over the Run's request, which the harness cannot name, so the Module
    declares the class it reads and the product fills it. Read with a typed ``get``; this is a
    typed dictionary, not a service locator, and a second entry needs the same reason the first has.
    """

    held: Mapping[type[object], object] = field(default_factory=lambda: {})

    @classmethod
    def of(cls, *hosts: object) -> Hosts:
        return cls({type(host): host for host in hosts})

    def get[H](self, kind: type[H]) -> H | None:
        host = self.held.get(kind)
        return host if isinstance(host, kind) else None


@dataclass(frozen=True, slots=True)
class RunServices:
    """What a Module reads of the Run it is bound into: the substrate, for one Session of it."""

    facts: RunFacts
    evidence: EvidenceLedger
    trace: dict[str, Any]
    #: The Child Session this is, or empty for the Run's own.
    child_session_id: str
    #: The model that reads this Session's tool results.
    model_profile: ModelProfile
    access: AccessScheduler
    #: What only the product can build for a Module (``CorpusHost``).
    hosts: Hosts
    delivery_ledger: DeliveryLedger | None
    skills: SkillsBundle | None
    subagent_host: SubagentHost | None
    #: The Run's Web chains, and what they can do is the process's.
    web: WebChains | None
    #: The Resource registry every Resource the Run admits is held in.
    registry: ResourceRegistry | None
    #: The Run's browsing session: its Agent Browser and the Agent Accounts it signs in with.
    browsing: RunBrowsing | None
    #: The Run's reader of its registry alone, which the browser reads a capture through as
    #: ``read_resource`` would, and which ``resource_reader`` routes a spilled output's handle ahead of.
    registry_reader: ResourceReader | None
    resource_reader: ResourceReader | None
    resource_viewer: ResourceViewer | None
    admitted_bytes_reader: AdmittedBytesReader | None
    image_preparer: ImagePreparer
    environment: ExecutionEnvironment | None
    spill: SpillWriter | None
    output_stage_factory: Callable[[str], Any] | None
    artifacts_root: Path | None
    publication_limits: PublicationLimits
    #: The Skill documents the Run may not publish, and the one artifact name a Skill lets claim
    #: sealed: the Skills catalog's facts, which Artifacts read.
    protected_digests: Collection[str]
    protected_index: Callable[[], ProtectedTextIndex] | None
    sealed_artifacts: Sequence[SealedArtifact]
    #: What the Modules bound before this one gave it: the preparations a Skill's subject names.
    subject_preparers: Mapping[str, SubjectPreparer] = field(default_factory=lambda: {})
    #: Why the Run may not mark its goal complete, from the attempt's own delivery evidence.
    completion_refusal: Callable[[], str | None] | None = None
    #: Append-only Profile Memory recalled when ``load_skill`` activates a Skill mid-Run.
    recall_skill: Callable[[str], Awaitable[str]] | None = None
    #: Optional callback invoked when a browser call starts (True) and ends (False) waiting on human takeover.
    on_browser_takeover_wait: Callable[[bool], Awaitable[None]] | None = None

    @property
    def browser_available(self) -> bool:
        """The Run can drive a browser: it has a browsing session, and a registry and a reader to
        admit and read what a page gives it."""
        return (
            self.browsing is not None
            and self.registry is not None
            and self.registry_reader is not None
        )


@dataclass(frozen=True, slots=True)
class RunEnd:
    """How a Run ended, for what a Module closes."""

    #: The worker lost its lease, so the Run is another worker's to finish.
    lease_lost: bool


@dataclass(frozen=True, slots=True)
class Bound:
    """What a Module builds for one Session: its tools, built when the Session composes them."""

    #: A tool's builder, by name; only the names the Session composed are built.
    tools: Mapping[str, Callable[[], AgentTool]]
    #: Preparations it gives the Modules bound after it, for a Skill's subject.
    subject_preparers: Mapping[str, SubjectPreparer] = field(default_factory=lambda: {})


class Module[P](Protocol):
    """One capability. ``P`` is the pin a Run holds it with."""

    @property
    def key(self) -> str: ...

    @property
    def child_exclusions(self) -> tuple[ChildExclusion, ...]:
        """Static to the process: what the Module keeps from a Child, held or not."""
        ...

    async def admit(self, door: Door) -> Admission[P]: ...

    def restore(self, accepted: Accepted, run: RunServices) -> P | None:
        """The pin this process executes the Run with, or ``None`` where it holds no such Module.

        Total over pins: a Module whose capability is gone from this process says what the Run
        then holds. A stand-in that answers every call as unavailable is for a capability the Run
        asked for and no process need have; a Run whose Module cannot be held is refused as
        incompatible, because its accepted plan names tools it cannot compose.
        """
        ...

    def declare(self, pin: P, shape: Shape) -> Declared: ...

    def bind(self, pin: P, shape: Shape, run: RunServices) -> Bound:
        """Build the Session's tools. Acquires nothing and may run any number of times."""
        ...


@runtime_checkable
class ClosingModule(Protocol):
    """A Module that does something when the Run ends, once its stream and registry are closed.

    The Run's Modules close in the reverse of registry order, each from the pin it held and the
    substrate of the Run's own Session. Closing is the Run's: a Child or a probe never closes
    anything, because ``bind`` took nothing.
    """

    async def close(self, pin: Any, run: RunServices, end: RunEnd) -> None: ...


@runtime_checkable
class ResolvingModule(Protocol):
    """A Module that reads something of the world before the Run composes it, once per attempt.

    A Connection's tools are restored under the claim of the worker that runs the Run, and whether
    an owner's memory or goal may be used is what the owner's settings say now, not at the door.
    ``resolve`` answers for the Run's own attempt; what it returns is the Module's to read back
    through ``RunFacts.resolved`` when the Run restores and binds, and ``None`` is its answer for
    a Run it has nothing to say of. A Run the Module's pin cannot be held for is refused here as
    incompatible, before it costs a model call.
    """

    async def resolve(self, accepted: Accepted, claim: RunToolClaim) -> object | None: ...


@runtime_checkable
class RereadingModule(Protocol):
    """A Module whose admission reads what can change between two attempts to accept a Run.

    The Connections an owner has enabled are the case: acceptance that finds the bindings it
    read stale asks these Modules again, and every other Module keeps the answer it gave.
    """

    rereads_when_stale: bool


__all__ = [
    "ARTIFACTS",
    "BROWSER",
    "ENVIRONMENT",
    "EVERY_REQUEST",
    "RESOURCES",
    "NO_FACTS",
    "TOOL_USAGE",
    "Accepted",
    "Admission",
    "Bound",
    "ChildExclusion",
    "ClosingModule",
    "Declared",
    "DeclaredTool",
    "Door",
    "EvidenceBacking",
    "Hosts",
    "Module",
    "NoFacts",
    "PromptSection",
    "ReferenceSection",
    "RereadingModule",
    "RunEnd",
    "RunFacts",
    "RunServices",
    "Shape",
    "ResolvingModule",
    "ToolGroup",
    "ToolTraits",
    "bill_tool_usage",
    "stating",
]
