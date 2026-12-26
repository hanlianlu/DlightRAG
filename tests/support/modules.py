# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Run shape through the Module registry: the Modules a process holds for it, what the Run was
accepted with, and the substrate it executes on (ADR 0001)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from dlightrag.agent_modules.agent_browser.module import BrowserModule, BrowserPin
from dlightrag.agent_modules.artifacts.module import ArtifactsModule
from dlightrag.agent_modules.child_sessions.module import ChildSessionsModule, ChildSessionsPin
from dlightrag.agent_modules.connections.mcp_resource_host import RunMcpResourceHost
from dlightrag.agent_modules.connections.module import (
    ConnectionsModule,
    ConnectionsPin,
    ConnectionsResolved,
)
from dlightrag.agent_modules.conversations.messages import MessageLimits, ReceivedBatch
from dlightrag.agent_modules.conversations.module import (
    CONVERSATIONS_PIN,
    MESSAGE_LIMITS_PIN,
    ConversationsModule,
    ConversationsPin,
)
from dlightrag.agent_modules.corpus.module import CorpusHost, CorpusModule
from dlightrag.agent_modules.environment.module import EnvironmentFacts, EnvironmentModule
from dlightrag.agent_modules.goals.goal_service import GoalService
from dlightrag.agent_modules.goals.module import GoalsModule
from dlightrag.agent_modules.human_wait.module import HumanWaitModule, HumanWaitPin
from dlightrag.agent_modules.human_wait.tools import ASK_USER_PIN
from dlightrag.agent_modules.profile_memory.module import (
    MemoryAccess,
    ProfileMemoryModule,
    ProfileMemoryPin,
)
from dlightrag.agent_modules.resources.module import ResourcesModule
from dlightrag.agent_modules.schedules.flag import SCHEDULE_FLAG_PIN
from dlightrag.agent_modules.schedules.module import SchedulePin, SchedulesModule
from dlightrag.agent_modules.schedules.tools import SCHEDULE_TOOLS_PIN
from dlightrag.agent_modules.skills.module import SKILL_PUBLISH_PIN, SkillsModule, SkillsPin
from dlightrag.agent_modules.web_search.module import WebSearchModule
from dlightrag.application.answer.prompts.agent import agent_control_prompt
from dlightrag.engine.agent.environment.access import AccessScheduler
from dlightrag.engine.agent.environment.layers import DeclaredLayers
from dlightrag.engine.agent.run.bindings import (
    ConnectionResourceOperations,
    RunToolClaim,
)
from dlightrag.engine.agent.run.children.subagents import (
    SubagentHost,
    subagent_declarations,
    subagent_tools,
)
from dlightrag.engine.agent.run.composer import (
    Registry,
    admit,
    bind,
    child_guidance_sentence,
    close_session,
    compose,
    restore_pins,
)
from dlightrag.engine.agent.run.contract import (
    ARTIFACTS,
    BROWSER,
    ENVIRONMENT,
    NO_FACTS,
    RESOURCES,
    Accepted,
    Door,
    Hosts,
    Module,
    RunEnd,
    RunFacts,
    RunServices,
)
from dlightrag.engine.agent.run.published_artifacts import PublicationLimits
from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.tools.contracts import AgentTool, ToolDeclaration
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.web_sources.service import WebChains
from tests.support.agent_browser import StubMailbox, inert_browsing
from tests.support.host_sandbox import HostEnvironment
from tests.support.tool_shapes import EVERYTHING, MODEL_GUIDANCE, ToolShape

PROFILE = ModelProfile(context_window_tokens=80_000)


def quiet_inbox() -> AsyncMock:
    """An inbox to which no conversation has sent anything: a Run takes in no message."""
    inbox = AsyncMock()
    inbox.take.return_value = ReceivedBatch(())
    return inbox


async def message_limits() -> MessageLimits:
    """The Runtime Policy of a deployment that keeps the message limits it ships with."""
    return MessageLimits(chain=20, per_hour=60, per_conversation=12)


def registry_of(shape: ToolShape, root: Path) -> Registry:
    """The registry in the order of the tools, over the ports the shape's process has.

    A shape that names none of the vertical holds none of its Module, in every tree, so the core's
    records are the same in all of them.
    """
    modules: tuple[Module[Any], ...] = (
        CorpusModule(),
        WebSearchModule(),
        ResourcesModule(),
        BrowserModule(available=shape.browser is not None, mailbox=shape.mailbox),
        ConnectionsModule(),
        EnvironmentModule(available=shape.environment, layers=DeclaredLayers()),
        ConversationsModule(
            conversations=AsyncMock() if shape.environment else None,
            workspace_root=root if shape.environment else None,
            messenger=AsyncMock() if shape.environment else None,
            inbox=quiet_inbox() if shape.environment else None,
            limits=message_limits,
        ),
        ArtifactsModule(available=shape.environment),
        ChildSessionsModule(),
        ProfileMemoryModule(MagicMock() if shape.memory else None),
        GoalsModule(AsyncMock(spec=GoalService) if shape.goals else None),
        SchedulesModule(
            AsyncMock() if shape.schedules else None,
            flags=AsyncMock() if shape.fire else None,
            own=AsyncMock() if shape.fire else None,
        ),
        HumanWaitModule(),
    )
    return (*modules, SkillsModule(shape.skills_factory(root)))


def door_registry_of(shape: ToolShape, root: Path) -> Registry:
    """The registry as a process that accepts Runs builds it: the ports of the shape's deployment.

    Each Module is given what the shape's capability needs to say yes at the door, so the pins it
    admits can be held against ``pins_of`` and the Run's execution restores the same Modules.
    """

    async def may_register(*, owner_id: str) -> bool:
        return shape.may_register

    async def bind_run(*, owner_id: str) -> Any:
        return SimpleNamespace(
            tools=shape.connection_declarations(),
            bindings=(),
            surface=shape.surface,
            resource_tools_available=shape.mcp_resources,
        )

    keep = {
        "browser": BrowserModule(
            available=shape.browser is not None, mailbox=shape.mailbox, may_register=may_register
        ),
        "connections": ConnectionsModule(bind_run),
    }
    return replacing(registry_of(shape, root), *keep.values())


def replacing(registry: Registry, *modules: Module[Any]) -> Registry:
    """The registry with each given Module standing where the one of its key stood."""
    by_key = {module.key: module for module in modules}
    return tuple(by_key.get(module.key, module) for module in registry)


def pins_of(shape: ToolShape) -> dict[str, object]:
    """The Modules a Run of the shape is accepted with, each with its pin."""
    pins: dict[str, object] = {"corpus": NO_FACTS}
    if shape.web:
        pins["web_search"] = NO_FACTS
    if shape.resources:
        pins[RESOURCES] = NO_FACTS
    if shape.browser is not None:
        pins[BROWSER] = BrowserPin(may_register=shape.may_register, mailbox=shape.mailbox)
    if shape.connections or shape.mcp_resources:
        pins["connections"] = ConnectionsPin(
            tools=tuple(shape.connection_declarations()),
            resources=shape.mcp_resources,
            surface=shape.surface,
        )
    if shape.environment:
        pins[ENVIRONMENT] = EnvironmentFacts("allowlist")
        pins["conversations"] = ConversationsPin(
            MessageLimits(chain=20, per_hour=60, per_conversation=12)
        )
        pins[ARTIFACTS] = NO_FACTS
    if shape.subagents:
        pins["child_sessions"] = ChildSessionsPin(
            model_guidance=None if shape.child else MODEL_GUIDANCE
        )
    if shape.memory:
        pins["profile_memory"] = ProfileMemoryPin(epoch=0)
    if shape.goals:
        pins["goals"] = NO_FACTS
    if shape.schedules:
        pins["schedules"] = SchedulePin(manage=True)
        pins["human_wait"] = HumanWaitPin(ask_user=True)
    if shape.fire:
        pins["schedules"] = SchedulePin(flag=True)
    if shape.skills != "none":
        pins["skills"] = SkillsPin(
            load=True, publish=(shape.skills == "publish" and shape.schedules)
        )
    return pins


#: The Plan a Run is accepted with when the tools it holds are not what a test is about.
PLAN = AgentRunPlan.from_tools((), model_role="query", context_policy_revision="x")
#: What such a Run was accepted with.
ACCEPTED = Accepted(plan=PLAN, prepared={CONVERSATIONS_PIN: False})


def accepted_of(shape: ToolShape, root: Path) -> Accepted:
    """What the door pinned: the Schedule tools or the flag in the input, and the tools in the plan."""
    prepared: dict[str, Any] = {}
    if shape.schedules:
        prepared = {SCHEDULE_TOOLS_PIN: True}
    if shape.fire:
        prepared = {SCHEDULE_FLAG_PIN: True, "continuation_kind": "scheduled"}
    prepared[CONVERSATIONS_PIN] = shape.environment
    prepared[ASK_USER_PIN] = shape.schedules
    prepared[MESSAGE_LIMITS_PIN] = (
        {"chain": 20, "per_hour": 60, "per_conversation": 12} if shape.environment else None
    )
    if shape.skills != "none":
        prepared[SKILL_PUBLISH_PIN] = shape.skills == "publish" and shape.schedules
    return Accepted(
        prepared=prepared,
        plan=AgentRunPlan.from_tools(
            declared(replace(shape, child=False, narrow=None), root),
            model_role="query",
            context_policy_revision="x",
        ),
    )


def declared(shape: ToolShape, root: Path) -> tuple[ToolDeclaration, ...]:
    """What acceptance declares for the shape: the registry composed over the Modules it holds."""
    composition = compose(
        registry_of(shape, root), pins_of(shape), child=shape.child, tool_names=shape.narrow
    )
    return composition.declarations


def prompt_of(shape: ToolShape, root: Path) -> str:
    """The system prompt a Session of the shape sends, from the sections its Modules offer."""
    composition = compose(
        registry_of(shape, root), pins_of(shape), child=shape.child, tool_names=shape.narrow
    )
    return agent_control_prompt(composition.system_sections(child=shape.child))


def references_of(shape: ToolShape, root: Path) -> str:
    """The reference message a Session of the shape sends after its transcript, or none."""
    composition = compose(
        registry_of(shape, root), pins_of(shape), child=shape.child, tool_names=shape.narrow
    )
    return "\n\n".join(composition.reference_texts())


def bound(shape: ToolShape, root: Path) -> list[AgentTool]:
    """What a Run executes with: the Modules restored from what it was accepted with, and bound."""
    registry = registry_of(shape, root)
    run = services_of(shape, root)
    pins = restore_pins(registry, accepted_of(shape, root), run)
    composition = compose(registry, pins, child=shape.child, tool_names=shape.narrow)
    return bind(registry, pins, composition, run)


def spawn_sentence() -> str:
    """The sentence about what a Child may not hold that ``spawn_agent`` carries in a deployment."""
    return child_guidance_sentence(registry_of(EVERYTHING, Path()))


def subagent_declarations_of(model_guidance: str | None = None) -> tuple[ToolDeclaration, ...]:
    """The Child Session tools as a parent is declared them in a deployment."""
    return subagent_declarations(forbidden=spawn_sentence(), model_guidance=model_guidance)


def subagent_tools_of(host: SubagentHost) -> tuple[AgentTool, ...]:
    """The Child Session tools of a parent, bound to its host."""
    return subagent_tools(
        host=host, declarations=subagent_declarations_of(model_guidance=host.model_guidance)
    )


def composed_tools(
    run: RunServices,
    *,
    registry: Registry | None = None,
    accepted: Accepted | None = None,
    child: bool = False,
    tool_names: tuple[str, ...] | None = None,
) -> list[AgentTool]:
    """What a Session holding ``run`` composes, over a registry of every Module that has no port."""
    modules = registry if registry is not None else registry_of(ToolShape(), Path())
    pins = restore_pins(modules, accepted or ACCEPTED, run)
    composition = compose(modules, pins, child=child, tool_names=tool_names)
    return bind(modules, pins, composition, run)


def corpus_hosts(retrieve: Any = None) -> Hosts:
    """The hosts of a Run that searches its knowledge base with ``retrieve``, or with nothing."""
    return Hosts.of(CorpusHost(retrieve if retrieve is not None else AsyncMock()))


def web_chains() -> WebChains:
    """The Web chains of a Run whose search is enabled, and answers nothing."""
    chains = MagicMock(spec=WebChains)
    chains.search_enabled = True
    chains.search = AsyncMock()
    return chains


def run_services(**overrides: Any) -> RunServices:
    """The substrate one Session is bound into, with nothing held unless a test gives it."""
    base = RunServices(
        facts=RunFacts(owner_id="owner", run_id="run", session_id="session"),
        evidence=EvidenceLedger(),
        trace={},
        child_session_id="",
        model_profile=PROFILE,
        access=AccessScheduler(),
        hosts=corpus_hosts(),
        delivery_ledger=None,
        skills=None,
        subagent_host=None,
        web=None,
        registry=None,
        browsing=None,
        registry_reader=None,
        resource_reader=None,
        resource_viewer=None,
        admitted_bytes_reader=None,
        image_preparer=lambda _data, _label: None,
        environment=None,
        spill=None,
        output_stage_factory=None,
        artifacts_root=None,
        publication_limits=PublicationLimits(),
        protected_digests=frozenset(),
        protected_index=None,
        sealed_artifacts=(),
    )
    return replace(base, **overrides)


def services_of(shape: ToolShape, root: Path) -> RunServices:
    """The substrate one Session of a Run of the shape is bound into."""
    factory = shape.skills_factory(root)
    return run_services(
        facts=RunFacts(
            owner_id="owner",
            run_id="run",
            session_id="session",
            workspaces=("alpha",),
            resolved={
                ProfileMemoryModule.key: MemoryAccess(shape.memory),
                **(
                    {
                        ConnectionsModule.key: ConnectionsResolved(
                            tools=tuple(
                                declaration.bind(AsyncMock())
                                for declaration in shape.connection_declarations()
                            ),
                            host=(
                                RunMcpResourceHost(
                                    surface=shape.surface,
                                    operations=AsyncMock(spec=ConnectionResourceOperations),
                                    claim=RunToolClaim("owner", "run", "worker", 1, AsyncMock()),
                                )
                                if shape.mcp_resources
                                else None
                            ),
                            surface=shape.surface,
                        )
                    }
                    if shape.connections or shape.mcp_resources
                    else {}
                ),
            },
        ),
        child_session_id="child" if shape.child else "",
        skills=factory("owner") if factory is not None else None,
        subagent_host=SubagentHost(model_guidance=MODEL_GUIDANCE) if shape.subagents else None,
        web=web_chains() if shape.web else None,
        resource_reader=AsyncMock() if shape.resources else None,
        resource_viewer=AsyncMock() if shape.resources else None,
        admitted_bytes_reader=AsyncMock() if shape.resources else None,
        **(
            {
                "browsing": inert_browsing(
                    may_register=shape.may_register,
                    mailbox=StubMailbox() if shape.mailbox else None,
                ),
                "registry": ResourceRegistry(),
                "registry_reader": AsyncMock(),
            }
            if shape.browser is not None
            else {}
        ),
        environment=HostEnvironment(root) if shape.environment else None,
        artifacts_root=root / "artifacts" if shape.environment else None,
    )


#: Every Module, over no port: what a test composes tools with that gives the Run its own services.
PORTLESS_MODULES: Registry = registry_of(ToolShape(), Path())


async def end_the_run(
    modules: Registry,
    run: RunServices,
    *,
    accepted: Accepted | None = None,
    lease_lost: bool = False,
) -> None:
    """A Run's Modules from its restored pins to its end, as a process holds and closes them."""
    pins = restore_pins(modules, accepted or ACCEPTED, run)
    bind(modules, pins, compose(modules, pins), run)
    await close_session(modules, pins, run, RunEnd(lease_lost=lease_lost))


async def door_declarations(
    modules: Registry, *, web_search: bool = False, model_guidance: str = ""
) -> tuple[ToolDeclaration, ...]:
    """What acceptance declares for a Run of a person's turn, whatever the Modules say."""
    door = Door(
        owner_id="owner",
        caller=None,
        person_started=True,
        web_search=web_search,
        model_guidance=model_guidance,
        egress="allowlist",
    )
    return compose(modules, (await admit(modules, door)).pins).declarations


def door_modules(
    *,
    policies: Any,
    memory_capability: Any = None,
    agent_may_register: Any = None,
    record_caller: Any = None,
    bind_run: Any = None,
    web_search: bool = True,
) -> Registry:
    """The Modules that decide at the door what an Answer Run is accepted with, over fake ports.

    Not what a Run executes with: no environment, Resources or Child Sessions, so a plan holds
    the knowledge base, the Web, the Connections' tools and the Schedules, and a Run is pinned
    to what these say.
    """
    return (
        CorpusModule(),
        WebSearchModule(),
        BrowserModule(available=False, mailbox=False, may_register=agent_may_register),
        ConnectionsModule(bind_run),
        EnvironmentModule(available=False, layers=DeclaredLayers()),
        ProfileMemoryModule(None, capability=memory_capability),
        SchedulesModule(None, keep_caller=record_caller),
    )


__all__ = [
    "PORTLESS_MODULES",
    "PROFILE",
    "ACCEPTED",
    "PLAN",
    "door_declarations",
    "door_modules",
    "accepted_of",
    "bound",
    "composed_tools",
    "corpus_hosts",
    "declared",
    "door_registry_of",
    "pins_of",
    "prompt_of",
    "registry_of",
    "replacing",
    "run_services",
    "spawn_sentence",
    "subagent_declarations_of",
    "subagent_tools_of",
    "services_of",
    "web_chains",
]
