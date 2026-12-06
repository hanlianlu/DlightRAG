# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""How a Run is assembled: what it resolves its Resources and models to, what it browses with, the
orchestrator and the Fast answer it is handed, and, at its end, what it closes.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, cast

from dlightrag.agent_modules.corpus.module import CorpusHost
from dlightrag.agent_modules.resources.tools import (
    make_admitted_bytes_reader,
    make_resource_reader,
    make_resource_viewer,
)
from dlightrag.application.answer.capabilities import AnswerCapabilityCoordinator
from dlightrag.application.answer.client_contracts import AnswerEffort
from dlightrag.application.answer.execution.acceptance import (
    AnswerHistoryBudget,
    RetrievalPlanning,
)
from dlightrag.application.answer.execution.contracts import (
    AnswerExecutorSettings,
    RawRetrieval,
    WorkspaceWarmer,
)
from dlightrag.application.answer.execution.input import (
    PinnedModelProfile,
    child_model_guidance,
    pinned_model_selectors,
)
from dlightrag.application.answer.fast.effects import FastAnswer
from dlightrag.application.answer.model_runtime import AnswerModelRuntime
from dlightrag.application.answer.research.context import ContextAssembler
from dlightrag.application.answer.resources.resolver import AnswerResourceResolver
from dlightrag.engine.agent.run.agent_browser.accounts import run_agent_accounts
from dlightrag.engine.agent.run.agent_browser.contracts import AgentBrowserBinding, BrowserHolder
from dlightrag.engine.agent.run.agent_browser.run import RunAgentBrowser, RunBrowsing
from dlightrag.engine.agent.run.children.subagents import SubagentHost
from dlightrag.engine.agent.run.composer import Registry
from dlightrag.engine.agent.run.contract import Accepted, Hosts, RunFacts
from dlightrag.engine.agent.run.images import RunImageBudget
from dlightrag.engine.agent.run.orchestrator import RunOrchestrator
from dlightrag.engine.agent.run.resources.lineage import LineageResourceLoader
from dlightrag.engine.agent.run.resources.models import ResourceInput
from dlightrag.engine.agent.run.resources.registry import FetchedBytesSink, ResourceRegistry
from dlightrag.engine.agent.session.fold import PriorTurns
from dlightrag.engine.agent.skill_protection import ProtectedTextIndex
from dlightrag.engine.agent.skills import SkillsBundle
from dlightrag.engine.ai.bindings import Bindings
from dlightrag.engine.ai.capacity import CONTEXT_POLICY, ModelProfile
from dlightrag.engine.ai.reasoning import ReasoningLevel, request_under_ceiling
from dlightrag.engine.ai.settings import CHAT_MODEL_SELECTORS, ChatModelSelector
from dlightrag.engine.ai.telemetry import Telemetry
from dlightrag.engine.rag.retrieval.models import MetadataFilter, RetrievalOptions
from dlightrag.engine.rag.retrieval.results import RetrievalResult
from dlightrag.engine.runtime.coordinator import RunSession


@dataclass
class OrchestratorRun:
    """One durable request resolved into what composes it and its exact inputs."""

    #: What composes a Research Run's tools and context; ``None`` for a Fast Run, which holds none.
    orchestrator: RunOrchestrator | None
    #: The Run's image budget, shared by everything that admits an image to its request.
    image_budget: RunImageBudget | None
    image_descriptions: list[str]
    query_images: list[dict[str, Any]] | None
    history: PriorTurns
    #: What a Run resolved to Fast answers with; ``None`` for a Research Run.
    fast: FastAnswer | None
    current_image_count: int
    workspaces: list[str]
    registry: ResourceRegistry | None


def run_browsing(
    browser: AgentBrowserBinding | None, session: RunSession, accepted: Accepted
) -> RunBrowsing | None:
    """What this Research Run browses with, if the deployment has an Agent Browser: the
    browser it leases from the pool on first need, and the Agent Accounts it logs in with,
    and registers with when it may. Fast has no tools and gains no hidden rendering
    (ADR 0020), so it gets none. The Run's Child-scoped accounts live in this object, so they
    go with the Run, and only its browser has anything to close.
    """
    if not accepted.research or browser is None:
        return None
    return RunBrowsing(
        RunAgentBrowser(
            browser.provider,
            BrowserHolder(
                owner_id=session.owner_id,
                run_id=session.run_id,
                worker_id=session.worker_id,
                fencing_epoch=session.fencing_epoch,
            ),
            browser.settings,
        ),
        run_agent_accounts(
            browser.accounts,
            owner_id=session.owner_id,
            prepared_input=session.prepared_input or {},
        ),
    )


async def prepare_orchestrated_run(
    *,
    retrieve_result: RawRetrieval,
    warm: WorkspaceWarmer,
    planning: RetrievalPlanning,
    models_runtime: AnswerModelRuntime,
    capabilities: AnswerCapabilityCoordinator,
    resource_resolver: AnswerResourceResolver,
    settings: AnswerExecutorSettings,
    telemetry: Telemetry,
    protected_index: Callable[[], ProtectedTextIndex] | None,
    modules: Registry,
    bindings: Bindings,
    query: str,
    workspaces: list[str],
    retrieval: RetrievalOptions,
    filters: MetadataFilter | None,
    resources: list[ResourceInput] | None,
    fetched_bytes_sink: FetchedBytesSink | None = None,
    pinned_image_descriptions: tuple[str, ...],
    #: A worst case, not the injected text: the capability check that can disable
    #: recall runs later, and reserving a block recall does not use is the safe
    #: direction, while under-reserving spends the difference on chunks.
    worst_case_memory: str = "",
    projected_history: PriorTurns,
    model_profiles: Mapping[ChatModelSelector, ModelProfile],
    resource_identity: str,
    skills: SkillsBundle | None = None,
    pinned_models: tuple[PinnedModelProfile, ...],
    agent_effort: ReasoningLevel | None = None,
    #: The highest effort any agent of this Run may run at, pinned at acceptance.
    effort_ceiling: AnswerEffort = "max",
    facts: RunFacts = RunFacts(),
    accepted: Accepted,
    lineage_loader: LineageResourceLoader | None = None,
    browsing: RunBrowsing | None = None,
) -> OrchestratorRun:
    pinned_model_selectors(pinned_models)
    child_pins = {pin.role: pin for pin in pinned_models}
    history = projected_history
    models = capabilities.request_model_context(bindings, model_profiles)
    query_profile = models.query
    if not workspaces:
        raise ValueError("an Answer run requires at least one workspace")
    warm(workspaces)
    resolved = await resource_resolver.resolve(
        resources,
        bindings=bindings,
        models=models,
        confirm_image_context=partial(capabilities.pinned_answer_context, bindings),
        fetched_bytes_sink=fetched_bytes_sink,
        holds_tools=accepted.research,
        resource_identity=resource_identity,
        page_renderer=browsing.browser.render if browsing is not None else None,
    )
    try:
        models = resolved.models
        query_profile = models.query
        image_descriptions = list(pinned_image_descriptions)
        orchestrated_run: OrchestratorRun | None = None

        async def retrieve(
            search_query: str,
            conversation_history: Sequence[Mapping[str, Any]],
            *,
            preserve_query: bool | None,
        ) -> RetrievalResult:
            return await retrieve_result(
                search_query,
                bindings=bindings,
                workspaces=workspaces,
                conversation_history=conversation_history,
                retrieval=retrieval,
                filters=filters,
                query_images=resolved.current_images,
                image_descriptions=image_descriptions,
                preserve_query=preserve_query,
                model_profile=models.extract,
            )

        async def retrieve_knowledge_base(search_query: str) -> RetrievalResult:
            active_history = orchestrated_run.history if orchestrated_run is not None else history
            # Research states its question and plans it as it was stated.
            return await retrieve(search_query, active_history.messages, preserve_query=True)

        fast: FastAnswer | None = None
        if not accepted.research:
            fast = FastAnswer(
                composer=models_runtime.fast_composer(query_profile),
                complete=models_runtime.answer_completion(bindings),
                # Fast's question is rewritten against the conversation, so retrieval
                # decides whether to keep it as stated.
                retrieve=partial(retrieve, preserve_query=None),
                # The calls acceptance fitted, measured again over the durable Session
                # history this Run actually continues.
                targets=AnswerHistoryBudget(
                    query=query,
                    profiles=model_profiles,
                    planner_for=partial(planning.planner_for, bindings),
                    schema=await planning.schema_for(workspaces),
                    answer_image_policy=capabilities.answer_image_policy,
                    image_descriptions=image_descriptions,
                    current_images=resolved.current_images,
                    memory_text=worst_case_memory,
                ).fast_targets(),
                model_profile=query_profile,
                query_images=resolved.query_images,
                image_budget=resolved.image_budget,
            )

        orchestrator: RunOrchestrator | None = None
        if accepted.research:
            tool_model = models_runtime.live_tool_model(
                bindings,
                "query",
                agentic_reasoning=_agent_reasoning_request(
                    child_pins["query"],
                    chosen=agent_effort,
                    ceiling=effort_ceiling,
                    owns_reasoning=bool(bindings.options("query").raw_agentic_reasoning_keys),
                ),
            )

            def resolve_child_model(
                role: str,
            ) -> tuple[Callable[..., Any], Callable[..., AsyncIterator[str]], ModelProfile]:
                if role not in CHAT_MODEL_SELECTORS:
                    raise ValueError(f"unknown child model role: {role}")
                selected_role = cast(ChatModelSelector, role)
                pin = child_pins[role]
                profile = pin.profile
                # A child runs on its parent's pin, at the level its role was configured with,
                # under the same ceiling as the Run's own agent.
                selected = models_runtime.live_tool_model(
                    bindings,
                    selected_role,
                    agentic_reasoning=_agent_reasoning_request(
                        pin,
                        chosen=None,
                        ceiling=effort_ceiling,
                        owns_reasoning=bool(
                            bindings.options(selected_role).raw_agentic_reasoning_keys
                        ),
                    ),
                )
                return selected, selected.stream_text, profile

            resource_reader = None
            admitted_bytes_reader = None
            if resolved.registry is not None:
                resource_reader = make_resource_reader(
                    resolved.registry,
                    CONTEXT_POLICY.read_window_tokens(query_profile),
                    lineage=lineage_loader,
                )
                admitted_bytes_reader = make_admitted_bytes_reader(
                    resolved.registry, lineage=lineage_loader
                )
            orchestrator = RunOrchestrator(
                context_factory=ContextAssembler,
                hosts=Hosts.of(CorpusHost(retrieve_knowledge_base)),
                web=resolved.web_sources,
                registry=resolved.registry,
                browsing=browsing,
                model_func=tool_model,
                stream_model_func=tool_model.stream_text,
                resource_manifest=resolved.resource_manifest,
                image_budget=resolved.image_budget,
                model_profile=query_profile,
                context_policy=CONTEXT_POLICY,
                publication_limits=settings.publication,
                telemetry=telemetry,
                subagent_host=SubagentHost(
                    max_concurrency=settings.child_concurrency,
                    guidance_timeout_seconds=settings.child_guidance_timeout_seconds,
                    model_guidance=child_model_guidance(
                        pinned_models, effort_ceiling=effort_ceiling
                    ),
                ),
                resource_viewer=(
                    make_resource_viewer(resolved.registry, lineage=lineage_loader)
                    if resolved.registry
                    else None
                ),
                resource_reader=resource_reader,
                admitted_bytes_reader=admitted_bytes_reader,
                child_model_resolver=resolve_child_model,
                child_model_identities={
                    pin.role: {
                        **pin.as_json()["fingerprint"],
                        "reasoning_settings": pin.reasoning_settings,
                    }
                    for pin in pinned_models
                },
                skills=skills,
                protected_index=protected_index,
                modules=modules,
                accepted=accepted,
                facts=facts,
            )
        orchestrated_run = OrchestratorRun(
            orchestrator=orchestrator,
            image_budget=resolved.image_budget,
            image_descriptions=image_descriptions,
            query_images=resolved.query_images,
            history=history,
            fast=fast,
            current_image_count=resolved.current_image_count,
            workspaces=workspaces,
            registry=resolved.registry,
        )
        return orchestrated_run
    except BaseException:
        if resolved.registry is not None:
            await resolved.registry.aclose()
        raise


def _agent_reasoning_request(
    pin: PinnedModelProfile,
    *,
    chosen: ReasoningLevel | None,
    ceiling: AnswerEffort,
    owns_reasoning: bool,
) -> ReasoningLevel | None:
    """The level to override one role's model with, or None to leave it at its own.

    An agent runs at the level its caller chose, else at the one its role was configured with,
    and never above the ceiling pinned with its Run. A role that owns its reasoning through raw
    model kwargs takes no typed level at all, so neither a choice nor a ceiling reaches it.
    """
    if owns_reasoning:
        return None
    configured = pin.agentic_reasoning
    level = request_under_ceiling(pin.profile.reasoning, chosen or configured, ceiling)
    return level if chosen is not None or level != configured else None


__all__ = [
    "OrchestratorRun",
    "prepare_orchestrated_run",
    "run_browsing",
]
