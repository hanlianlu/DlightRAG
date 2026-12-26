# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Capability-driven Agent orchestrator.

A Run enters the agent loop: the model selects from the tools its Modules gave the Run and
writes the answer when it stops calling tools.
"""

import base64
import json
import logging
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from dlightrag.engine.agent.environment.access import AccessScheduler
from dlightrag.engine.agent.run.agent_browser.run import RunBrowsing
from dlightrag.engine.agent.run.agentspace import (
    RunAgentspace,
    output_stage_factory,
    read_committed_spill,
    spill_writer,
)
from dlightrag.engine.agent.run.attachment_replay import (
    admit_durable_attachment_messages,
    admit_durable_attachments,
    hydrate_attachment_messages,
)
from dlightrag.engine.agent.run.children.persistence import ChildStore
from dlightrag.engine.agent.run.children.subagents import (
    ChildContextSnapshot,
    ChildOutcome,
    ChildRequest,
    SubagentHost,
)
from dlightrag.engine.agent.run.compaction import (
    CompactionCoordinator,
    CompactionUnavailable,
    RetainedTailHoldsEverything,
)
from dlightrag.engine.agent.run.composer import (
    Composition,
    Registry,
    bind,
    close_session,
    compose,
    restore_pins,
)
from dlightrag.engine.agent.run.continuation_handles import (
    MAX_SPILL_HANDLES,
    compose_durable_handles,
    compose_session_notes,
    writes_run_notes,
)
from dlightrag.engine.agent.run.contract import (
    Accepted,
    Hosts,
    RunEnd,
    RunFacts,
    RunServices,
)
from dlightrag.engine.agent.run.errors import RunInputOverflowError
from dlightrag.engine.agent.run.images import RunImageBudget
from dlightrag.engine.agent.run.published_artifacts import PublicationLimits
from dlightrag.engine.agent.run.request_context import (
    RequestContext,
    RequestContextFactory,
)
from dlightrag.engine.agent.run.resources.models import (
    RenderedReadTargetError,
    ResourceManifestEntry,
)
from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
from dlightrag.engine.agent.run.session_notes import SESSION_NOTES_DEGRADED_KEY
from dlightrag.engine.agent.run.tool_loading import OnDemandTools, put_back
from dlightrag.engine.agent.session.entries import (
    AssistantMessageEntry,
    CompactionEntry,
    DeliveryWarningEntry,
    SessionEntry,
)
from dlightrag.engine.agent.session.fold import (
    PriorTurns,
    WorkingContextProjection,
    project_session_messages,
)
from dlightrag.engine.agent.session.ids import EntryId, SessionId
from dlightrag.engine.agent.session.operation import (
    OperationCompleted,
    OperationMeta,
    RunOperationState,
)
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.session.projection import (
    AgentInputOverflowError,
    ContextProjection,
    require_compactable,
    should_compact,
)
from dlightrag.engine.agent.session.registers import (
    RequestSnapshot,
)
from dlightrag.engine.agent.session.runtime import (
    CompactionRequired,
    CompactionResult,
    RuntimeContext,
)
from dlightrag.engine.agent.skill_delivery import DeliveryFindings, DeliveryLedger
from dlightrag.engine.agent.skill_protection import ProtectedTextIndex
from dlightrag.engine.agent.skill_reads import (
    attached_files_from_events,
    skill_loads_from_events,
)
from dlightrag.engine.agent.skills import SkillsBundle
from dlightrag.engine.agent.tools.contracts import (
    AdmittedBytesReader,
    AgentTool,
    ExecutedTurn,
    ToolModelFunc,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.agent.tools.files import (
    PreparedImageAttachment,
    ResourceReader,
    ResourceReadRequest,
    ResourceViewer,
)
from dlightrag.engine.ai.capacity import (
    CONTEXT_POLICY,
    ContextPolicy,
    ModelProfile,
)
from dlightrag.engine.ai.media import decode_image_base64, detect_image_mime
from dlightrag.engine.ai.messages import LOAD_TOOLS, AssistantTurn, ToolDefinition
from dlightrag.engine.ai.providers.base import provider_input_tokens, usage_counters
from dlightrag.engine.ai.replay import strip_message_thinking_blocks
from dlightrag.engine.ai.telemetry import Telemetry
from dlightrag.engine.ai.tokens import declaration_tokens, estimate_messages_tokens
from dlightrag.engine.evidence.ledger import ChildMerge, EvidenceLedger
from dlightrag.engine.evidence.model import EvidenceItem
from dlightrag.engine.runtime.agentspace import AgentspaceStore, SessionNoteRecord
from dlightrag.engine.web_sources.service import WebChains

logger = logging.getLogger(__name__)

ToolModel = ToolModelFunc
StreamModel = Callable[..., AsyncIterator[str]]
ProviderTextSink = Callable[[str], Awaitable[None]]
#: Append-only Profile Memory recalled when ``load_skill`` activates one Skill mid-Run.
type SkillRecall = Callable[[str], Awaitable[str]]


@dataclass(slots=True)
class PreparedRun:
    """One run's live memory plus the wiring that executes it here.

    The working and evidence are request-local materializers rebuilt from the
    durable Session on recovery; they carry no export/restore interface.
    """

    context: RequestContext
    tools: list[AgentTool]
    evidence: EvidenceLedger
    working: WorkingContextProjection
    trace: dict[str, Any]
    model_func: ToolModelFunc
    stream_model_func: StreamModel | None
    model_profile: ModelProfile
    #: The tools the Session holds and no request declares, loaded when wanted (ADR 0137).
    on_demand: OnDemandTools = OnDemandTools()
    attachment_snapshots: dict[str, bytes] = field(default_factory=dict)
    attachment_admissions: dict[str, int] = field(default_factory=dict)
    inherited_attachment_admissions: dict[str, int] = field(default_factory=dict)
    model_role: str = "query"
    model_identity: Mapping[str, Any] | None = None
    #: The model calls this Run made; its Session's Assistant Entries span every Run.
    agent_turn_count: int = 0
    stop_reason: str = "model_stop"
    last_turn: ExecutedTurn | None = None
    streamed_terminal_text: str | None = None

    @property
    def declared(self) -> list[ToolDefinition]:
        """The definitions every request states: the Session's tools but those loaded when wanted."""
        late = set(self.on_demand.names)
        return [tool.definition for tool in self.tools if tool.name not in late]


@dataclass(slots=True)
class ChildAttachmentAdmissions:
    """One child session's attachment admission record.

    ``inherited`` holds the parent-context occurrences admitted for this
    child; ``cumulative`` adds the occurrences the child admitted while
    working. The same record and dicts are handed back on retry/continuation,
    so already-admitted occurrences are never reserved twice.
    """

    inherited: dict[str, int]
    cumulative: dict[str, int]


def _pending_repair(context: RuntimeContext) -> tuple[str, ...]:
    """The newest delivery warning that belongs to this Operation and still follows its draft."""
    graph = context.snapshot.graph
    if graph is None:
        return ()
    entries = graph.ancestry()
    assistant_sequence = max(
        (entry.sequence for entry in entries if isinstance(entry, AssistantMessageEntry)),
        default=0,
    )
    for entry in reversed(entries):
        if (
            isinstance(entry, DeliveryWarningEntry)
            and entry.operation_id == context.operation_id.value
            and entry.sequence > assistant_sequence
        ):
            return entry.findings
    return ()


class RunOrchestrator:
    """The live wiring of one Run over the Modules it holds.

    It composes the session's tools and context, answers the Agent Runtime's calls to assemble,
    send and compact a request, and spawns Child Sessions. Every Run admits its durable
    attachments to the image budget through it and has its Modules closed by it.
    """

    def __init__(
        self,
        *,
        context_factory: RequestContextFactory,
        hosts: Hosts,
        web: WebChains | None = None,
        registry: ResourceRegistry | None = None,
        browsing: RunBrowsing | None = None,
        model_func: ToolModel | None = None,
        stream_model_func: StreamModel | None = None,
        resource_manifest: tuple[ResourceManifestEntry, ...] = (),
        image_budget: RunImageBudget | None = None,
        model_profile: ModelProfile,
        context_policy: ContextPolicy = CONTEXT_POLICY,
        publication_limits: PublicationLimits | None = None,
        telemetry: Telemetry,
        resource_reader: ResourceReader | None = None,
        resource_viewer: ResourceViewer | None = None,
        admitted_bytes_reader: AdmittedBytesReader | None = None,
        subagent_host: SubagentHost | None = None,
        skills: SkillsBundle | None = None,
        protected_index: Callable[[], ProtectedTextIndex] | None = None,
        child_model_resolver: Callable[[str], tuple[ToolModelFunc, StreamModel, ModelProfile]]
        | None = None,
        child_model_identities: Mapping[str, Mapping[str, Any]] | None = None,
        modules: Registry,
        accepted: Accepted,
        facts: RunFacts = RunFacts(),
        on_browser_takeover_wait: Callable[[bool], Awaitable[None]] | None = None,
    ) -> None:
        self._context_factory = context_factory
        self._hosts = hosts
        self._web = web
        self._registry = registry
        self._browsing = browsing
        self._model_func = model_func
        self._stream_model_func = stream_model_func
        #: The capabilities this process may hold a Run with, what this Run was accepted with,
        #: and what the executor knows of it before it composes.
        self._modules = modules
        self._accepted = accepted
        self._facts = facts
        self._on_browser_takeover_wait = on_browser_takeover_wait
        #: What the Run's Modules close at its end: the Session the Run itself composed last.
        #: The Modules the Run's own Session holds and what they close from at its end.
        self._held: tuple[dict[str, object], RunServices] | None = None
        self._resource_manifest = tuple(resource_manifest)
        self._image_budget = image_budget
        self._attachment_snapshots: dict[str, bytes] = {}
        self._child_attachment_admissions: dict[str, ChildAttachmentAdmissions] = {}
        self._model_profile = model_profile
        self._context_policy = context_policy
        self._publication_limits = publication_limits or PublicationLimits()
        self._telemetry = telemetry
        self._resource_reader = resource_reader
        self._resource_viewer = resource_viewer
        self._admitted_bytes_reader = admitted_bytes_reader
        self._workspace: RunAgentspace | None = None
        #: The Run's durable spill rows, read when a summary must name the handles
        #: the covered prefix is about to take with it.
        self._workspace_store: AgentspaceStore | None = None
        #: The Session notes materialized into this Run's working copy at bind. Empty
        #: means the Session holds no memory and the first request says nothing about it.
        self._session_notes: tuple[SessionNoteRecord, ...] = ()
        #: Why materializing memory degraded, when it did: stated on the Run's trace
        #: rather than failing a Run that could still answer without its notes.
        self._memory_degradation: str | None = None
        self._subagent_host = subagent_host
        #: Run-start non-citable Profile Memory (frozen onto this Run's user turn), plus an
        #: append-only callback invoked by ``load_skill`` for newly unlocked Skill-scoped records.
        self._memory_text = ""
        self._recall_skill: SkillRecall | None = None
        self._skill_memories: dict[str, str] = {}
        self._skills = skills
        self._skill_digests: frozenset[str] | None = None
        # The reader's content gate for a published deliverable (ADR 0046); asked for the
        # process index only when an attach actually validates a file.
        self._protected_index = protected_index
        # One Run's attempt: the in-loop record the attach preview reads (ADR 0057).
        self._delivery_ledger: DeliveryLedger | None = None
        self._child_model_resolver = child_model_resolver
        self._child_model_identities = child_model_identities
        self._access = AccessScheduler()
        self._compaction: dict[tuple[str, frozenset[str]], CompactionCoordinator] = {}

    def bind_subagents(
        self,
        *,
        parent_session_id: SessionId,
        run_id: str,
        owner_id: str,
        store: ChildStore,
        prepare_dispatch: Callable[
            [SessionId, ChildRequest, ChildContextSnapshot], Mapping[str, Any]
        ],
        run_child: Callable[
            [SessionId, ChildRequest, str, ChildContextSnapshot], Awaitable[ChildOutcome]
        ],
        check_cancelled: Callable[[], Awaitable[None]],
    ) -> None:
        if self._subagent_host is None:
            return
        self._subagent_host.parent_session_id = parent_session_id
        self._subagent_host.run_id = run_id
        self._subagent_host.owner_id = owner_id
        self._subagent_host.store = store
        self._subagent_host.prepare_dispatch = prepare_dispatch
        self._subagent_host.run_child = run_child
        self._subagent_host.check_cancelled = check_cancelled

    def bind_child_context(
        self,
        run: PreparedRun,
        runtime_context: RuntimeContext,
        *,
        include_parent_context: bool = True,
    ) -> None:
        """Capture the exact parent ancestry handed to a spawned Child.

        When ``include_parent_context`` is False (every spawned child is ``isolated``),
        skips projecting parent messages and serializing parent evidence so spawns remain O(1).
        """
        if (
            self._subagent_host is None
            or runtime_context.session_id != self._subagent_host.parent_session_id
        ):
            return
        lane = runtime_context.snapshot.tree.lane(runtime_context.lane_id)
        parent_entry_id = lane.head_entry_id
        if parent_entry_id is None:
            raise RuntimeError("Child ContextSnapshot requires a parent Entry")
        if not include_parent_context:
            self._subagent_host.context_snapshot = ChildContextSnapshot.from_values(
                parent_session_id=runtime_context.session_id,
                parent_entry_id=parent_entry_id,
                depth=self._subagent_host.depth,
                messages=[],
                evidence_state=None,
                attachment_occurrences=(),
            )
            return
        selected = runtime_context.snapshot.with_selected_lane(runtime_context.lane_id)
        # The turn that is spawning has Tool Calls without outputs yet, and a provider
        # refuses a request that holds one, so a Child inherits what the parent has settled.
        settled = selected.tree.settled_ancestry(runtime_context.lane_id)
        messages = project_session_messages(settled, selected.active_projection)
        from dlightrag.engine.agent.run.attachment_replay import AttachmentReplaySelection

        settled_entries = {entry.entry_id.value for entry in settled}
        self._subagent_host.context_snapshot = ChildContextSnapshot.from_values(
            parent_session_id=runtime_context.session_id,
            parent_entry_id=parent_entry_id,
            depth=self._subagent_host.depth,
            messages=messages,
            evidence_state=run.evidence.durable_state(),
            attachment_occurrences=tuple(
                occurrence
                for occurrence in AttachmentReplaySelection.from_snapshot(selected).occurrences
                if occurrence.entry_id in settled_entries
            ),
        )

    def admit_child_history(self, run: PreparedRun, messages: list[dict[str, Any]]) -> None:
        """Charge only child occurrences not already admitted in this live Host."""
        admissions = admit_durable_attachment_messages(
            messages,
            run.attachment_snapshots,
            self._image_budget,
            already_admitted=run.attachment_admissions,
            initial_counts=run.inherited_attachment_admissions,
        )
        for resource_id, count in admissions.items():
            run.attachment_admissions[resource_id] = max(
                count, run.attachment_admissions.get(resource_id, 0)
            )
        hydrate_attachment_messages(
            messages, run.attachment_snapshots, admissions=run.attachment_admissions
        )

    def goal_completion_refusal(self) -> str | None:
        """Why this Run may not mark its goal complete, from the attempt's own delivery evidence.

        A goal that loaded a Skill declaring a sealed artifact may not call complete while that
        delivery is unattested: a refused seal, or none attested at all, is evidence the objective
        is not finished (the gate reads the seal's state, not the reads or the verifier behind it). The refusal leaves the goal active so the
        next round can finish it; ``blocked`` remains the honest early exit. No Skill was loaded,
        or no sealed claim is implicated: completion is the model's call as before.
        """
        ledger = self._delivery_ledger
        if ledger is None:
            return None
        preview = ledger.preview()
        if preview is None:
            return None
        unattested = sorted(set(preview.sealed_skills) - set(preview.sealed_attested))
        if not unattested and not preview.sealed_refused:
            return None
        lines: list[str] = []
        for artifact, skill, reason in preview.sealed_refused:
            lines.append(f"- {skill}'s sealed gate refused {artifact}: {reason}")
        for skill in unattested:
            lines.append(
                f"- {skill} declares a sealed artifact, but no sealed artifact was attested "
                "in this Run"
            )
        rendered = "\n".join(lines)
        return (
            "this Run loaded a Skill that declares a sealed artifact, but that delivery is "
            "not attested in this Run, so the objective is not established as finished:\n"
            f"{rendered}\n"
            "Attach the sealed artifact and let its declared gate attest it, then complete; "
            "if the sealed deliverable cannot be finished in this Run, mark the goal blocked "
            "with the concrete condition."
        )

    def delivery_findings(self) -> DeliveryFindings:
        """What the current attempt's ledger would have the reader's record say, before delivery.

        Evidence only: the pre-delivery checkpoint injects these lines as a warning entry and lets
        the model correct the record; they are the preview's own, as an attach result carries them.
        An attempt that attached nothing has no delivery to warn about, but the labels follow the
        ledger regardless, so a sealed claim made without an attached artifact is still labelled.
        """
        ledger = self._delivery_ledger
        if ledger is None:
            return DeliveryFindings()
        preview = ledger.preview()
        labels = () if preview is None else preview.unsealed_labels
        if not ledger.has_attachment:
            return DeliveryFindings(unsealed_labels=labels)
        # An Artifact this Run attached with no Skill loaded is still delivered with a reader
        # record -- ``unattested``, "the Run loaded no Agent Skill at all". The checkpoint says
        # that while the model can still load the Skill and re-attach.
        lines = ledger.no_skill_delivery() if preview is None else preview.lines()
        return DeliveryFindings(lines=lines, unsealed_labels=labels)

    def withdraw_attestations(self, refused: Collection[str]) -> tuple[str, ...]:
        """The labels an answer must open with because the delivery refused an attested file."""
        ledger = self._delivery_ledger
        return () if ledger is None else ledger.withdraw_attestations(refused)

    def bind_recall(
        self,
        *,
        initial_memory: str = "",
        recall_skill: SkillRecall | None = None,
    ) -> None:
        """Attach this Run's frozen Run-start memory and append-only Skill-load recall."""
        self._memory_text = initial_memory
        self._recall_skill = recall_skill
        self._skill_memories.clear()

    def set_initial_memory(self, initial_memory: str) -> None:
        """Install Run-start recalled memory after composing tools once."""
        self._memory_text = initial_memory

    async def _recall_for_skill(self, skill: str) -> str:
        """Recall Skill-scoped memories once when ``load_skill`` activates ``skill``."""
        if self._recall_skill is None:
            return ""
        text = (await self._recall_skill(skill)).strip()
        if text:
            self._skill_memories[skill] = text
        return text

    def _child_memory_snapshot(self) -> str:
        """Run-start memory plus any Skill-scoped memory already unlocked before Child spawn."""
        return "\n\n".join(
            part for part in (self._memory_text, *self._skill_memories.values()) if part
        )

    def bind_agentspace(
        self,
        workspace: RunAgentspace,
        store: AgentspaceStore | None = None,
        *,
        session_notes: Sequence[SessionNoteRecord] = (),
        memory_degradation: str | None = None,
    ) -> None:
        """Attach the claimed run workspace used for tools, spill, and publication."""
        self._workspace = workspace
        self._workspace_store = store
        self._session_notes = tuple(session_notes)
        self._memory_degradation = memory_degradation

    def artifact_root(self) -> Path | None:
        """Return this run's request-local Artifact root, when execution owns one."""
        return None if self._workspace is None else self._workspace.workspace / "artifacts"

    @property
    def subagent_host(self) -> SubagentHost | None:
        """Return the parent-owned child lifecycle bound to this orchestrator."""
        return self._subagent_host

    # ------------------------------------------------------------------
    # Agent path
    # ------------------------------------------------------------------

    def runtime_answer(self, run: PreparedRun) -> tuple[tuple[EvidenceItem, ...], str, bool]:
        """Return a completed answer and whether it is already visible."""
        run.trace["agent_stop_reason"] = run.stop_reason
        text = run.last_turn.assistant.text if run.last_turn is not None else ""
        return run.evidence.items, text, run.streamed_terminal_text == text

    async def assemble_runtime_request(
        self,
        run: PreparedRun,
        runtime_context: RuntimeContext,
        *,
        compaction_declined: bool = False,
    ) -> RequestSnapshot | CompactionRequired:
        """Build one exact provider request without executing an external effect.

        ``compaction_declined`` states that this turn already asked to compact and was
        told the projection cannot advance: the request is built against the projection
        the Run holds instead of asking for the same compaction again.
        """
        self._record_working_fold(run, runtime_context.snapshot)
        declared = run.declared
        tool_schema_tokens = declaration_tokens(declared)
        # Anchor on what the provider billed for the previous request before
        # measuring this one: the estimator's undercount is the only input error
        # nothing else absorbs.
        run.context.observe_provider_input(
            _last_provider_input_tokens(runtime_context.snapshot),
            tool_schema_tokens=tool_schema_tokens,
        )
        composed = await run.context.control_turn(
            evidence=run.evidence,
            working=run.working,
        )
        if composed.measured_tokens is not None:
            accounted = run.context.accounted_tokens_for(composed) + tool_schema_tokens
        else:
            accounted = (
                run.context.accounted_input_tokens(evidence=run.evidence, working=run.working)
                + tool_schema_tokens
            )
        if not compaction_declined and should_compact(
            run.model_profile,
            input_tokens=accounted,
            context_policy=self._context_policy,
        ):
            self._require_compactable_floor(run, tool_schema_tokens)
            return CompactionRequired()
        messages = composed.messages
        measured_tokens = composed.measured_tokens
        repair = _pending_repair(runtime_context)
        if repair:
            # The repair envelope is this request's alone, after the stable prefix: it is no
            # part of the prefix the next request repeats, and stable_prefix < len(messages)
            # tells the runtime to strip thinking_blocks from any turn generated over it.
            repair_msgs = run.context.repair_messages(repair)
            messages = [*messages, *repair_msgs]
            if measured_tokens is not None:
                measured_tokens = measured_tokens + estimate_messages_tokens(repair_msgs)
        try:
            max_tokens = run.context.output_allowance(
                messages,
                additional_input_tokens=tool_schema_tokens,
                measured_tokens=measured_tokens,
            )
        except TypeError:
            max_tokens = run.context.output_allowance(
                messages,
                additional_input_tokens=tool_schema_tokens,
            )
        wrap_up = getattr(runtime_context.state, "wrap_up", None) is not None
        return RequestSnapshot.from_values(
            operation_id=runtime_context.operation_id,
            turn_number=getattr(runtime_context.state, "turn_count", 0) + 1,
            plan_digest=runtime_context.meta.plan_digest,
            model_role=run.model_role,
            messages=messages,
            tools=[asdict(definition) for definition in declared],
            tool_choice="none" if wrap_up else "auto",
            max_tokens=max_tokens,
            stable_prefix=composed.stable_prefix,
        )

    async def call_runtime_provider(
        self,
        request: RequestSnapshot,
        *,
        model_profile: ModelProfile | None = None,
        model_func: ToolModelFunc | None = None,
        emit_text: ProviderTextSink | None = None,
        emit_reasoning: ProviderTextSink | None = None,
        prompt_cache_key: str | None = None,
    ) -> AssistantTurn:
        """Execute one already-persisted exact provider Request Snapshot."""
        definitions = [ToolDefinition(**definition) for definition in request.tools]
        kwargs: dict[str, Any] = {
            "messages": request.messages,
            "tools": definitions,
            "tool_choice": request.tool_choice,
        }
        if request.max_tokens is not None:
            kwargs["max_tokens"] = request.max_tokens
        if request.stable_prefix is not None:
            kwargs["stable_prefix"] = request.stable_prefix
        kwargs["model_profile"] = model_profile or self._model_profile
        selected_model = model_func if model_func is not None else self._model_func
        if prompt_cache_key and getattr(selected_model, "supports_prompt_cache_key", False) is True:
            kwargs["prompt_cache_key"] = prompt_cache_key
        stream_turn = getattr(selected_model, "stream_turn", None)
        if emit_text is not None and callable(stream_turn):
            kwargs["emit_text"] = emit_text
            if emit_reasoning is not None:
                kwargs["emit_reasoning"] = emit_reasoning
            return await cast(Callable[..., Awaitable[AssistantTurn]], stream_turn)(**kwargs)
        return await cast(ToolModelFunc, selected_model)(**kwargs)

    async def compact_runtime_context(
        self,
        run: PreparedRun,
        runtime_context: RuntimeContext,
        attempt: int,
    ) -> CompactionResult:
        """Prepare one automatic checkpoint compaction for Runtime settlement."""
        snapshot = runtime_context.snapshot
        protected_tools = _pinned_protected_tools(runtime_context)
        coordinator = self._compaction_coordinator(run, protected_tools=protected_tools)
        tail = self._context_policy.retained_tail_target(run.model_profile) // (
            2 ** max(0, attempt - 1)
        )
        try:
            projection, outcome = await coordinator.prepare(
                snapshot,
                tail_target_tokens=tail,
                accounted_before=(
                    run.context.corrected_input_tokens(evidence=run.evidence, working=run.working)
                    + declaration_tokens(run.declared)
                ),
                durable_handles=await self._continuation_handles(run),
                run_notes=await self._session_note_names(),
                trace=run.trace,
            )
        except CompactionUnavailable as unavailable:
            # A Run over the trigger whose uncovered prefix holds no complete
            # exchange cannot compact, and failing it would kill a Run that is
            # within its hard limit for no reason a reader could act on.
            run.trace["compaction_declined"] = str(unavailable)
            return CompactionResult(declined=str(unavailable))
        except RetainedTailHoldsEverything as kept:
            if attempt < _compaction_attempt_limit(runtime_context):
                raise
            # The shortest tail the policy asks for still keeps all of it: as for a history that
            # cannot shrink, the Run goes on with what it has.
            run.trace["compaction_declined"] = str(kept)
            return CompactionResult(declined=str(kept))
        if self._delivery_ledger is not None and not outcome.micro:
            # The turns before the boundary become a summary: a SKILL.md handed over there is no
            # longer in front of the model, and a load after this one hands it over again.
            # Tier-1 micro-compaction keeps ``compactable=False`` tools (including ``load_skill``)
            # verbatim, so active skills remain visible.
            self._delivery_ledger.record.void_shown()
        return CompactionResult(
            projection=projection,
            entry=CompactionEntry(
                entry_id=EntryId.new(),
                session_id=runtime_context.session_id,
                timestamp=datetime.now(UTC),
                projection_id=projection.projection_id,
                summary=projection.summary,
                covered_through_sequence=projection.covered_through_sequence,
                first_retained_sequence=projection.first_retained_sequence,
                covered_through_entry_id=projection.covered_through_entry_id,
                first_retained_entry_id=projection.first_retained_entry_id,
                source_digest=projection.source_digest,
                call=(
                    outcome.call.payload(
                        role=run.model_role,
                        plan_digest=runtime_context.meta.plan_digest,
                    )
                    if outcome.call is not None
                    else None
                ),
            ),
        )

    async def _continuation_handles(self, run: PreparedRun) -> list[str]:
        """Return every re-readable identity this Run holds for the next turn.

        Evidence alone left a spilled Tool output unreachable by identity once the
        prefix carrying its handle was covered, although its bytes and its row
        survived. The spill read is bounded here so a Run with hundreds of them
        never turns one summary into a spill listing.
        """
        spills = (
            await self._workspace_store.load_recent_spills(limit=MAX_SPILL_HANDLES)
            if self._workspace_store is not None
            else ()
        )
        artifacts = (
            await self._workspace_store.load_run_artifacts()
            if self._workspace_store is not None
            else ()
        )
        return compose_durable_handles(
            spills=spills,
            evidence_handles=run.evidence.citation_handles(),
            artifacts=artifacts,
        )

    async def _session_note_names(self) -> list[str]:
        """Return the Session Notes the next summary may name, by path.

        The next turn reads the working copy, so the names come from what this Run's
        working copy holds rather than from the plane: a `bash` call re-observes the
        whole workspace, and a note composed from the plane could name a file this Run
        cannot open.
        """
        if self._workspace_store is None:
            return []
        return compose_session_notes(await self._workspace_store.load_inventory())

    def restore_runtime_snapshot(
        self, run: PreparedRun, snapshot: Any, *, ended: RunOperationState | None = None
    ) -> None:
        """Project a terminal Runtime snapshot into the product's live result cache.

        The snapshot is the whole Session, earlier Runs included, so it names the last
        answer but not this Run's turn count: the provider effect counts the Run's own
        calls as it makes them. ``ended`` is the state the Operation just driven ended in,
        which says whether its answer was forced. One that ended by itself leaves an
        earlier cause in place: a publication correction repairs only the files of the
        answer and hands the same answer in again.
        """
        self._record_working_fold(run, snapshot)
        if isinstance(ended, OperationCompleted) and ended.wrap_up is not None:
            run.trace["wrap_up"] = {"cause": ended.wrap_up.cause, "detail": ended.wrap_up.detail}
        assistants = [
            entry for entry in snapshot.graph.ancestry() if isinstance(entry, AssistantMessageEntry)
        ]
        if assistants:
            entry = assistants[-1]
            run.last_turn = ExecutedTurn(
                assistant=AssistantTurn(
                    text=entry.content,
                    tool_calls=entry.tool_calls,
                    stop_reason=entry.stop_reason,
                    reasoning=entry.reasoning,
                    usage_details=(dict(entry.usage) if isinstance(entry.usage, Mapping) else None),
                    cost_details=(dict(entry.cost) if isinstance(entry.cost, Mapping) else None),
                    provider_state=(
                        dict(entry.provider_state)
                        if isinstance(entry.provider_state, Mapping)
                        else None
                    ),
                ),
            )
        # The provider's own last-turn stop reason is what the settlement must see: a Run
        # cut off at the output token limit reports "length", and the goal driver blocks the
        # goal instead of treating the truncated round as success. A settled snapshot with no
        # assistant turn states no provider reason and keeps the model's stop.
        provider_stop_reason = (
            run.last_turn.assistant.stop_reason if run.last_turn is not None else None
        )
        run.stop_reason = provider_stop_reason or "model_stop"

    def record_settlement(
        self,
        tool_name: str,
        *,
        facts: Mapping[str, Any] | None,
        failed: bool,
        truncated: bool,
        child: bool,
    ) -> None:
        """One Tool call settled: the delivery ledger records what it states of Skills and reads.

        This is the settlement of a result the Runtime already fitted to the model's residual
        capacity, so ``truncated`` says whether the model saw a prefix of the page the facts state,
        which makes it neither a read nor a SKILL.md handed over, as the durable event says. ``child``
        is a call of a Child Session, whose reads count in the Session and whose SKILL.md is not the
        Session's own model's.
        """
        if self._delivery_ledger is not None:
            self._delivery_ledger.record_call(
                tool_name=tool_name, facts=facts, failed=failed, truncated=truncated, child=child
            )

    def restore_delivery_record(
        self,
        events: Iterable[tuple[str, Mapping[str, Any]]],
        *,
        session_runs: Iterable[Iterable[tuple[str, Mapping[str, Any]]]] = (),
        retained_from: int | None = None,
        snapshot: Any = None,
    ) -> None:
        """Give a new attempt's fresh ledger what the Session's earlier records hold.

        ``events`` are the Run's own durable ``(event_type, payload)`` pairs: the Skill loads, the
        activations and the Skill documents read, and the sealed artifacts a Skill's gate attested. A
        Run that loaded a Skill and was deferred must still label its answer after the resume, and one
        whose sealed artifact the gate already attested must not be labelled unsealed, so all are read
        back from the one record that outlives an attempt, the way the reader's derivation reads them.
        ``session_runs`` are the same events of the Session's earlier Runs, oldest first: a required
        read counts in the Session (ADR 0057), and a SKILL.md the Session was handed is not handed
        again, so both are restored here and before the Run's own. ``retained_from`` is the first
        entry of the Session the branch the Run continues still holds verbatim after a compaction, or
        ``None`` where it was never compacted: a body given before it is summarized away, so the model
        is handed the SKILL.md again if it loads the Skill again, and one given from it on is still in
        front of the model and is not repeated. ``snapshot`` supplies the Session graph ancestry so
        durable bash verifier commands survive worker restarts and deferrals without truncation.
        """
        if self._delivery_ledger is not None and self._skills is not None:
            recorded = tuple(events)
            earlier = tuple(tuple(run) for run in session_runs)
            graph = getattr(snapshot, "graph", None) if snapshot is not None else None
            ancestry: Sequence[SessionEntry] = graph.ancestry() if graph is not None else ()
            self._delivery_ledger.restore_session(earlier)
            # The file a Skill keeps the Session's source access in is the Session's, so a Skill an
            # earlier Run activated has it kept here without a second load.
            self._skills.restore_session_source_access(
                self._delivery_ledger,
                (call for run in earlier for call in skill_loads_from_events(run)),
            )
            self._skills.restore_loads(self._delivery_ledger, skill_loads_from_events(recorded))
            self._delivery_ledger.restore_run(recorded, ancestry=ancestry)
            for file in attached_files_from_events(recorded):
                if file.sealed_skill:
                    self._delivery_ledger.record_sealed_attestation(
                        file.sealed_skill, file.resource_id
                    )
            if retained_from is not None:
                self._delivery_ledger.record.void_shown(retained_from=retained_from)

    # ------------------------------------------------------------------
    # Agent helpers
    # ------------------------------------------------------------------

    def prepare_run(
        self,
        query: str,
        *,
        conversation_history: PriorTurns | None = None,
        query_images: list[dict[str, Any]] | None = None,
        attachment_snapshots: Mapping[str, bytes] | None = None,
        attachment_admissions: Mapping[str, int] | None = None,
        agent_turn_count: int = 0,
    ) -> PreparedRun:
        """Build one run's memory and the tools bound to it, before any restore."""
        if self._model_func is None:
            raise RuntimeError("Agent answer requires a tool-capable model")
        self._attachment_snapshots = dict(attachment_snapshots or {})
        evidence = EvidenceLedger(image_budget=self._image_budget)
        trace = _fresh_trace()
        if self._memory_degradation is not None:
            # The Run proceeds without its notes; the trace is what says so.
            trace[SESSION_NOTES_DEGRADED_KEY] = self._memory_degradation
        skills = self._skills
        self._delivery_ledger = None if skills is None else DeliveryLedger()
        tools, composition = self._compose_tools(evidence, trace, child=False)
        on_demand = OnDemandTools.among(
            (tool.definition for tool in tools), composition.shape.on_demand
        )
        return PreparedRun(
            context=self._context_factory(
                model_profile=self._model_profile,
                context_policy=self._context_policy,
                query=query,
                history=conversation_history or PriorTurns(),
                query_images=query_images,
                resource_manifest=self._resource_manifest,
                memory_text=lambda: self._memory_text,
                contributions=()
                if skills is None
                else skills.context_contributions(
                    child=False, workspace=self._workspace is not None
                ),
                system_sections=composition.system_sections(),
                # Writing notes needs a workspace, so the habit rides the same composed-tool
                # fact the guidance does: a read-only Child Session is told nothing about a
                # path it cannot write.
                run_notes=writes_run_notes(tool.name for tool in tools),
                references=composition.reference_texts(),
                session_notes=self._session_notes,
                on_demand=on_demand,
            ),
            tools=tools,
            on_demand=on_demand,
            evidence=evidence,
            working=WorkingContextProjection(),
            trace=trace,
            attachment_snapshots=self._attachment_snapshots,
            attachment_admissions=dict(attachment_admissions or {}),
            model_func=self._model_func,
            stream_model_func=self._stream_model_func,
            model_profile=self._model_profile,
            agent_turn_count=agent_turn_count,
        )

    def restore_child_attachment_snapshots(self, snapshots: Mapping[str, bytes]) -> None:
        """Install only Host-authorized pinned occurrence bytes, never registry handles."""
        for resource_id, content in snapshots.items():
            existing = self._attachment_snapshots.get(resource_id)
            if existing is not None and existing != content:
                raise ValueError("Child attachment conflicts with current Run snapshot")
            self._attachment_snapshots[resource_id] = content

    def prepare_child_session(
        self,
        request: ChildRequest,
        *,
        context_snapshot: ChildContextSnapshot,
        child_session_id: str = "",
        admit_images: bool = True,
    ) -> PreparedRun:
        """Build a bounded child with selected context and inherited tool subset."""
        if self._child_model_resolver is None:
            if request.model_role != "query" or self._model_func is None:
                raise ValueError(f"child model role is not tool-capable: {request.model_role}")
            child_model = self._model_func
            child_stream = self._stream_model_func
            child_profile = self._model_profile
        else:
            child_model, child_stream, child_profile = self._child_model_resolver(
                request.model_role
            )
        # Children run with child_instructions and a narrowed tool list, so parent Anthropic
        # thinking_blocks can never satisfy block binding against the child's prefix.
        inherited_messages = (
            [strip_message_thinking_blocks(message) for message in context_snapshot.messages]
            if request.context == "parent"
            else []
        )
        if not child_profile.supports_images:
            if any(message.get("attachments") for message in inherited_messages) or any(
                isinstance(block, dict) and block.get("type") == "image_url"
                for message in inherited_messages
                for block in (
                    message["content"] if isinstance(message.get("content"), list) else []
                )
            ):
                raise ValueError(
                    f"child model {request.model_role} does not support inherited images"
                )
        inherited_admissions: dict[str, int] = {}
        admissions: dict[str, int] = {}
        if admit_images:
            if child_session_id and (
                record := self._child_attachment_admissions.get(child_session_id)
            ):
                inherited_admissions = record.inherited
                admissions = record.cumulative
                hydrate_attachment_messages(
                    inherited_messages, self._attachment_snapshots, admissions=inherited_admissions
                )
            else:
                inherited_admissions = admit_durable_attachments(
                    inherited_messages, self._attachment_snapshots, self._image_budget
                )
                admissions = dict(inherited_admissions)
                if child_session_id:
                    self._child_attachment_admissions[child_session_id] = ChildAttachmentAdmissions(
                        inherited=inherited_admissions,
                        cumulative=admissions,
                    )
        evidence = EvidenceLedger(image_budget=self._image_budget)
        if request.context == "parent" and context_snapshot.evidence_state:
            evidence.restore_ledger_state(context_snapshot.evidence_state)
        trace = _fresh_trace()
        trace["child_context"] = request.context
        trace["child_model_role"] = request.model_role
        skills = self._skills
        tools, composition = self._compose_tools(
            evidence,
            trace,
            child=True,
            tool_names=request.tools,
            child_session_id=child_session_id,
            model_profile=child_profile,
            model=child_model,
        )
        on_demand = OnDemandTools.among(
            (tool.definition for tool in tools), composition.shape.on_demand
        )
        history = PriorTurns()
        if request.context == "parent":
            history = PriorTurns(inherited_messages)
        trace["child_depth"] = context_snapshot.depth + 1
        trace["parent_entry_id"] = context_snapshot.parent_entry_id.value
        child_memory = self._child_memory_snapshot()
        return PreparedRun(
            context=self._context_factory(
                model_profile=child_profile,
                context_policy=self._context_policy,
                # The objective is what the Child's own User Entry records, so its
                # transcript states it once and a later steer still follows it.
                query=request.objective,
                history=history,
                query_images=None,
                resource_manifest=self._resource_manifest,
                memory_text=lambda text=child_memory: text,
                # The catalog is guidance for load_skill, so a Child narrowed away from
                # it is not shown Skills it cannot load.
                contributions=(
                    skills.context_contributions(child=True, workspace=self._workspace is not None)
                    if skills is not None and any(tool.name == "load_skill" for tool in tools)
                    else ()
                ),
                # What the Modules say of the tools a Child holds, the Run's own habits left out.
                system_sections=composition.system_sections(child=True),
                # What the Modules say, after the transcript, of the tools a Child holds: a
                # narrowing that removes every Connection fact carries no external guidance, so
                # the request never names a tool the Child does not hold.
                references=composition.reference_texts(),
                instructions=(
                    child_instructions(child_session_id)
                    + (
                        f"\nTurn budget: you have at most {request.max_turns} model turns for this "
                        "task — synthesize and return your final report before running out."
                        if request.max_turns is not None
                        else ""
                    )
                ),
                on_demand=on_demand,
            ),
            tools=tools,
            on_demand=on_demand,
            evidence=evidence,
            working=WorkingContextProjection(),
            trace=trace,
            attachment_snapshots=self._attachment_snapshots,
            attachment_admissions=admissions,
            inherited_attachment_admissions=inherited_admissions,
            model_func=child_model,
            stream_model_func=child_stream,
            model_profile=child_profile,
            model_role=request.model_role,
            model_identity=(
                self._child_model_identities[request.model_role]
                if self._child_model_identities is not None
                else None
            ),
        )

    def _record_working_fold(self, run: PreparedRun, snapshot: Any) -> None:
        """Replace the working with the projection-retained fold plus its summary."""
        graph = getattr(snapshot, "graph", None)
        run.working = working_fold(
            graph.ancestry() if graph is not None else snapshot.entries,
            snapshot.active_projection,
            run.on_demand,
            attachment_snapshots=run.attachment_snapshots,
            attachment_admissions=run.attachment_admissions,
        )

    def sealed_artifact_names(self) -> frozenset[str]:
        """The built-in Skills' declared sealed artifact names, as machine-artifact exemptions.

        Terminal publication revalidates the attached closure after the Tool that wrote the
        attachment is gone. The declared sealed file is machine data, not reader-facing prose;
        the exact-byte digest gate still protects it, and this name set keeps the text gate from
        refusing the engine/verifier prose the sealed case legitimately carries. An empty set on a
        Child or a Run without Skills means no file is exempt.
        """
        if self._skills is None:
            return frozenset()
        return frozenset(
            contract.name.casefold() for contract in self._skills.sealed_artifact_contracts()
        )

    def _compose_tools(
        self,
        evidence: EvidenceLedger,
        trace: dict[str, Any],
        *,
        child: bool,
        tool_names: tuple[str, ...] | None = None,
        child_session_id: str = "",
        model_profile: ModelProfile | None = None,
        model: ToolModelFunc | None = None,
    ) -> tuple[list[AgentTool], Composition]:
        """Compose one Session's tools from the Modules the Run holds, and bind them."""
        subagent_host = self._subagent_host
        if subagent_host is not None and not child:

            def merge_child(state: Any, child_id: str, call_id: str) -> ChildMerge:
                # Replay must describe all admitted outcome sources, not only
                # the chunks newly added in this process.
                return evidence.merge_child_state(
                    state,
                    child_session_id=child_id,
                    parent_call_id=call_id,
                )

            subagent_host.merge_evidence = merge_child
        profile = model_profile or self._model_profile
        run = RunServices(
            facts=self._facts,
            evidence=evidence,
            trace=trace,
            child_session_id=child_session_id,
            model_profile=profile,
            access=self._access,
            hosts=self._hosts,
            delivery_ledger=self._delivery_ledger,
            skills=self._skills,
            subagent_host=subagent_host,
            web=self._web,
            registry=self._registry,
            browsing=self._browsing,
            registry_reader=self._resource_reader,
            resource_reader=self._resource_reader_for_run(),
            resource_viewer=self._resource_viewer,
            admitted_bytes_reader=self._admitted_bytes_reader,
            image_preparer=(
                self._prepare_local_image if profile.supports_images else lambda _data, _label: None
            ),
            environment=None if self._workspace is None else self._workspace.environment,
            spill=None if self._workspace is None else spill_writer(self._workspace),
            output_stage_factory=None
            if self._workspace is None
            else output_stage_factory(self._workspace),
            artifacts_root=self.artifact_root(),
            publication_limits=self._publication_limits,
            protected_digests=self._protected_digests(),
            protected_index=self._protected_index,
            sealed_artifacts=(
                () if child or self._skills is None else self._skills.sealed_artifact_contracts()
            ),
            completion_refusal=self.goal_completion_refusal,
            recall_skill=self._recall_for_skill if self._recall_skill is not None else None,
            on_browser_takeover_wait=(None if child else self._on_browser_takeover_wait),
        )
        # Membership is composition's, and exactly one place decides it: a Child's default and
        # the ceiling an explicit request narrows within (ADR 0019).
        pins = restore_pins(self._modules, self._accepted, run)
        if not child:
            # Held before anything composes, so a Session that fails to compose still closes what
            # the Run's Modules did; the last of the Run's own Sessions is the one that closes.
            self._held = (pins, run)
        # A Run loads its tools when it was accepted with the loader, whatever the policy says now; a
        # Child of it does where its own model can.
        loading = any(tool.name == LOAD_TOOLS for tool in self._accepted.plan.tools) and (
            not child or getattr(model, "loads_tools", False) is True
        )
        composition = compose(
            self._modules, pins, child=child, tool_names=tool_names, loading=loading
        )
        return bind(self._modules, pins, composition, run), composition

    def _protected_digests(self) -> frozenset[str]:
        """The Skill documents the Run may not hand over, read once per Run: a Child, which never
        attaches but may upload, is held to them too."""
        if self._skill_digests is None:
            catalog = None if self._skills is None else self._skills.catalog()
            self._skill_digests = frozenset() if catalog is None else catalog.protected_digests()
        return self._skill_digests

    async def close_modules(self, end: RunEnd) -> None:
        """Close what the Run's Modules did, in the reverse of registry order."""
        held, self._held = self._held, None
        if held is not None:
            await close_session(self._modules, *held, end)

    def _prepare_local_image(
        self,
        data: bytes,
        path: str,
    ) -> PreparedImageAttachment | None:
        budget = self._image_budget
        if budget is None:
            return None
        block = budget.add_base64(base64.b64encode(data).decode("ascii"), label=path)
        if block is None:
            return None
        value = block.get("image_url")
        if not isinstance(value, dict) or not isinstance(value.get("url"), str):
            return None
        prepared, declared_media_type = decode_image_base64(value["url"])
        return PreparedImageAttachment(
            data=prepared,
            media_type=detect_image_mime(prepared, fallback=declared_media_type),
            transformed=prepared != data,
        )

    def _resource_reader_for_run(self) -> ResourceReader | None:
        base_reader = self._resource_reader
        if base_reader is None and self._workspace is None:
            return None

        async def read(
            request: ResourceReadRequest,
            runtime: ToolRuntime,
        ) -> ToolResult:
            workspace = self._workspace
            resource_id = request.resource_id or ""
            if workspace is not None and resource_id.startswith("spill_"):
                if request.rendered:
                    return ToolResult.text(str(RenderedReadTargetError(resource_id)), is_error=True)
                if (
                    request.find is not None
                    or request.offset is not None
                    or request.limit is not None
                ):
                    return ToolResult.text(
                        "a spilled output is read in order: continue it with its cursor",
                        is_error=True,
                    )
                return read_committed_spill(workspace.spill_dir, resource_id, request.cursor)
            if base_reader is None:
                return ToolResult.text("resource read is not available", is_error=True)
            return await base_reader(request, runtime)

        return read

    def _compaction_coordinator(
        self,
        run: PreparedRun,
        *,
        protected_tools: frozenset[str] = frozenset(),
    ) -> CompactionCoordinator:
        key = (run.model_role, protected_tools)
        if key not in self._compaction:
            if run.stream_model_func is None:
                raise RuntimeError("Agent compaction requires a streaming model")
            self._compaction[key] = CompactionCoordinator(
                model_profile=run.model_profile,
                context_policy=self._context_policy,
                stream_model=run.stream_model_func,
                protected_tools=protected_tools,
            )
        return self._compaction[key]

    def _require_compactable_floor(self, run: PreparedRun, tool_schema_tokens: int) -> None:
        """Fail before any compaction or model call when the fixed envelope alone
        cannot fit the hard limit — shrinking branch ancestry can never help."""
        fixed = (
            run.context.measure_control_input(
                evidence=EvidenceLedger(),
                working=WorkingContextProjection(),
            )
            + tool_schema_tokens
        )
        try:
            require_compactable(
                run.model_profile,
                input_tokens=fixed,
                fixed_input_tokens=fixed,
                context_policy=self._context_policy,
            )
        except AgentInputOverflowError as exc:
            raise RunInputOverflowError(str(exc)) from exc


def working_fold(
    entries: Sequence[SessionEntry],
    projection: object | None,
    on_demand: OnDemandTools,
    *,
    attachment_snapshots: Mapping[str, bytes] | None = None,
    attachment_admissions: Mapping[str, int] | None = None,
) -> WorkingContextProjection:
    """The transcript of a Session's entries under its active projection, as a Run's next request
    holds it: the summary that replaced the covered prefix, what the harness puts back after it
    (ADR 0137), and the retained exchanges."""
    messages = project_session_messages(entries, projection)
    hydrate_attachment_messages(
        messages, attachment_snapshots or {}, admissions=attachment_admissions
    )
    working = WorkingContextProjection()
    if isinstance(projection, ContextProjection) and projection.summary is not None:
        # The fold opens with the summary that replaced the covered prefix; kept
        # apart, with what the harness puts back after it, it tells the request
        # where that prefix ended.
        working.summarize(messages.pop(0), *put_back(entries, projection, on_demand))
    exchange: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls") and exchange:
            working.record(exchange)
            exchange = []
        exchange.append(message)
    if exchange:
        working.record(exchange)
    return working


def _compaction_attempt_limit(runtime_context: RuntimeContext) -> int:
    """The attempts the Run's pinned Plan allows one compaction."""
    meta = runtime_context.meta
    if isinstance(meta, OperationMeta):
        return meta.plan.compaction_attempt_limit
    return AgentRunPlan.from_payload(json.loads(meta.plan_json)).compaction_attempt_limit


def _pinned_protected_tools(runtime_context: RuntimeContext) -> frozenset[str]:
    """Tools declared ``compactable=False`` in the Run's pinned Plan."""
    meta = runtime_context.meta
    if isinstance(meta, OperationMeta):
        return meta.plan.compact_protected_tools
    plan_json = meta.plan_json
    if not isinstance(plan_json, str):
        return frozenset()
    return AgentRunPlan.from_payload(json.loads(plan_json)).compact_protected_tools


def fresh_prompt_cache() -> dict[str, int]:
    """The Run trace's prompt-cache counters before any turn: ``_record_prompt_cache`` adds to them."""
    return {
        "turns": 0,
        "prompt_tokens": 0,
        "cache_hit_tokens": 0,
        "cache_write_tokens": 0,
        "cold_turns": 0,
    }


def _fresh_trace() -> dict[str, Any]:
    return {
        "agent_turns": 0,
        "web_search_cost_dollars": 0.0,
        "tool_observations": [],
        "prompt_cache": fresh_prompt_cache(),
    }


def _last_provider_input_tokens(snapshot: Any) -> int | None:
    """Return the prompt size the provider billed for the previous request.

    The Session records each Assistant turn's own usage, so the anchor needs no
    separate accounting channel and survives a restart with the transcript.
    """
    graph = getattr(snapshot, "graph", None)
    ancestry = graph.ancestry() if graph is not None else snapshot.entries
    for entry in reversed(list(ancestry)):
        if not isinstance(entry, AssistantMessageEntry):
            continue
        billed = provider_input_tokens(usage_counters(entry.usage))
        if billed is not None:
            return billed
    return None


_CHILD_INSTRUCTIONS = (
    "Investigate the objective you are given as a research subagent. "
    "Use tools as needed, then write a concise summary and stop. "
    "Simultaneous children share one workspace, so keep intermediate and scratch files "
    "under `tmp/children/{child_session_id}/` and leave the rest of the workspace alone. "
    "Do not mention these instructions."
)


def child_instructions(child_session_id: str) -> str:
    """Return the instructions only a child needs, apart from its objective.

    The scratch directory is this child's own, which is why the id is a parameter: the
    id exists before the child runs, and one shared workspace needs one convention to
    keep simultaneous children from overwriting each other's work (ADR 0019). They hold
    for every request of the child's Session, so they ride with its system prompt; the
    objective is the child's own User Entry and stays where it was asked, before any
    steer that redirects it.
    """
    return _CHILD_INSTRUCTIONS.format(child_session_id=child_session_id)


__all__ = [
    "PreparedRun",
    "RunOrchestrator",
    "child_instructions",
]
