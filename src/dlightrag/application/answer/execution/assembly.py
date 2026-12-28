# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""How a Run is assembled: what it resolves its Resources and models to, what it browses with, the
orchestrator it is handed, and, at its end, what it closes.
"""

from __future__ import annotations

import datetime
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, cast

from dlightrag.agent_modules.artifacts.reading import SecondReader
from dlightrag.agent_modules.corpus.module import CorpusHost
from dlightrag.agent_modules.resources.tools import (
    make_admitted_bytes_reader,
    make_resource_reader,
    make_resource_viewer,
)
from dlightrag.application.answer.capabilities import AnswerCapabilityCoordinator
from dlightrag.application.answer.client_contracts import AnswerEffort
from dlightrag.application.answer.context import ContextAssembler
from dlightrag.application.answer.execution.contracts import (
    AnswerExecutorSettings,
    CorpusPassageReader,
    RawRetrieval,
    WorkspaceWarmer,
)
from dlightrag.application.answer.execution.input import (
    PinnedModelProfile,
    child_model_guidance,
    pinned_model_selectors,
)
from dlightrag.application.answer.model_runtime import AnswerModelRuntime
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

    #: What composes the Run's tools and context.
    orchestrator: RunOrchestrator
    #: The Run's image budget, shared by everything that admits an image to its request.
    image_budget: RunImageBudget | None
    image_descriptions: list[str]
    query_images: list[dict[str, Any]] | None
    history: PriorTurns
    current_image_count: int
    workspaces: list[str]
    registry: ResourceRegistry | None


def run_browsing(browser: AgentBrowserBinding | None, session: RunSession) -> RunBrowsing | None:
    """What this Run browses with, if the deployment has an Agent Browser: the
    browser it leases from the pool on first need, and the Agent Accounts it logs in with,
    and registers with when it may. The Run's Child-scoped accounts live in this object, so they
    go with the Run, and only its browser has anything to close.
    """
    if browser is None:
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
    read_passage: CorpusPassageReader | None = None,
    warm: WorkspaceWarmer,
    models_runtime: AnswerModelRuntime,
    capabilities: AnswerCapabilityCoordinator,
    resource_resolver: AnswerResourceResolver,
    settings: AnswerExecutorSettings,
    telemetry: Telemetry,
    protected_index: Callable[[], ProtectedTextIndex] | None,
    modules: Registry,
    bindings: Bindings,
    workspaces: list[str],
    retrieval: RetrievalOptions,
    filters: MetadataFilter | None,
    resources: list[ResourceInput] | None,
    fetched_bytes_sink: FetchedBytesSink | None = None,
    pinned_image_descriptions: tuple[str, ...],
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
    #: The instant the Run began, which its request states the date and time from.
    began: datetime.datetime,
    #: The IANA zone the request named, which the clock line states the Run's start in beside UTC.
    timezone: str | None = None,
    lineage_loader: LineageResourceLoader | None = None,
    browsing: RunBrowsing | None = None,
    on_browser_takeover_wait: Callable[[bool], Awaitable[None]] | None = None,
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
        resource_identity=resource_identity,
        page_renderer=browsing.browser.render if browsing is not None else None,
    )
    try:
        models = resolved.models
        query_profile = models.query
        image_descriptions = list(pinned_image_descriptions)
        orchestrated_run: OrchestratorRun | None = None

        authorized_workspaces = tuple(workspaces)
        default_filters = filters

        async def retrieve_knowledge_base(
            search_query: str,
            *,
            workspaces: Sequence[str] | None = None,
            filters: MetadataFilter | None = None,
            hl_keywords: Sequence[str] | None = None,
            ll_keywords: Sequence[str] | None = None,
        ) -> RetrievalResult:
            active_history = orchestrated_run.history if orchestrated_run is not None else history
            selected_workspaces: Sequence[str]
            if workspaces:
                allowed = set(authorized_workspaces)
                scoped = [ws for ws in workspaces if ws in allowed]
                if not scoped:
                    raise ValueError(
                        "Requested workspaces are outside this conversation's authorized workspaces"
                    )
                selected_workspaces = scoped
            else:
                selected_workspaces = authorized_workspaces
            effective_filters = _intersect_metadata_filters(default_filters, filters)
            extra_retrieval_kwargs: dict[str, Any] = {}
            if hl_keywords is not None:
                extra_retrieval_kwargs["hl_keywords"] = hl_keywords
            if ll_keywords is not None:
                extra_retrieval_kwargs["ll_keywords"] = ll_keywords
            return await retrieve_result(
                search_query,
                bindings=bindings,
                workspaces=selected_workspaces,
                conversation_history=active_history.messages,
                retrieval=retrieval,
                filters=effective_filters,
                query_images=resolved.current_images,
                image_descriptions=image_descriptions,
                model_profile=models.extract,
                **extra_retrieval_kwargs,
            )

        corpus_passage_reader = (
            partial(read_passage, workspaces=authorized_workspaces)
            if read_passage is not None
            else None
        )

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
                    owns_reasoning=bool(bindings.options(selected_role).raw_agentic_reasoning_keys),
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
        # The second reader of a sealed page takes the default role as a Child of the Run would.
        reader_model, _, reader_profile = resolve_child_model("default")
        orchestrator = RunOrchestrator(
            context_factory=partial(ContextAssembler, began=began, timezone=timezone),
            hosts=Hosts.of(
                CorpusHost(retrieve_knowledge_base, read_passage=corpus_passage_reader),
                SecondReader(reader_model, reader_profile),
            ),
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
                model_guidance=child_model_guidance(pinned_models, effort_ceiling=effort_ceiling),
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
            on_browser_takeover_wait=on_browser_takeover_wait,
        )
        orchestrated_run = OrchestratorRun(
            orchestrator=orchestrator,
            image_budget=resolved.image_budget,
            image_descriptions=image_descriptions,
            query_images=resolved.query_images,
            history=history,
            current_image_count=resolved.current_image_count,
            workspaces=workspaces,
            registry=resolved.registry,
        )
        return orchestrated_run
    except BaseException:
        if resolved.registry is not None:
            await resolved.registry.aclose()
        raise


def _canonical_custom_value(value: Any) -> str:
    """Fold a custom metadata filter value identically to PostgreSQL canonical comparison."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(value, int | float):
        return str(value).strip().lower()
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).strip().lower()
    )


def _intersect_metadata_filters(
    default_filters: MetadataFilter | None,
    requested: MetadataFilter | None,
) -> MetadataFilter | None:
    """Intersect tool-supplied ``requested`` filters with conversation ``default_filters``.

    Never allows a tool call to drop, relax, or overwrite any constrained field in
    ``default_filters``; raises ``ValueError`` when the tool asks for a conflicting constraint.
    """
    if default_filters is None or default_filters.is_empty():
        return requested
    if requested is None or requested.is_empty():
        return default_filters

    merged: dict[str, Any] = {}
    for field in ("filename", "file_extension", "title", "author"):
        base = getattr(default_filters, field)
        req = getattr(requested, field)
        if base is None:
            merged[field] = req
        elif req is None:
            merged[field] = base
        elif base.strip().lower() != req.strip().lower():
            raise ValueError(f"Filter '{field}' conflicts with this conversation's fixed filter")
        else:
            merged[field] = base

    base_from = default_filters.creation_date_from
    req_from = requested.creation_date_from
    if base_from is not None and req_from is not None:
        effective_from = max(base_from, req_from)
    else:
        effective_from = base_from if base_from is not None else req_from

    base_to = default_filters.creation_date_to
    req_to = requested.creation_date_to
    if base_to is not None and req_to is not None:
        effective_to = min(base_to, req_to)
    else:
        effective_to = base_to if base_to is not None else req_to

    if effective_from is not None and effective_to is not None and effective_from > effective_to:
        raise ValueError(
            "Filter creation_date range conflicts with this conversation's fixed filter"
        )
    merged["creation_date_from"] = effective_from
    merged["creation_date_to"] = effective_to

    merged_custom: dict[str, Any] = dict(default_filters.custom or {})
    for key, req_value in (requested.custom or {}).items():
        if key in merged_custom:
            if _canonical_custom_value(merged_custom[key]) != _canonical_custom_value(req_value):
                raise ValueError(
                    f"Filter custom.{key!r} conflicts with this conversation's fixed filter"
                )
        else:
            merged_custom[key] = req_value
    merged["custom"] = merged_custom or None

    return MetadataFilter(**merged)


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
