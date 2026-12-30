# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""How an Answer Run reaches its answer: an agent with the tools its Modules gave the Run, driven on
the shared Agent runtime until it stops calling tools and the Run has nothing left to take up.

``AgentRunDriver.run`` is the whole of the work, inside the Run's generation span: it binds the
Child Sessions and the Agentspace, composes the tools and compares them with the Plan the door
pinned, restores what an earlier attempt left, takes Operations to their end, one after another, as
follow-ups, Child results and steers arrive, and reads the answer out and shows it.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, cast

from dlightrag_memory import Memory

from dlightrag.agent_modules.profile_memory.memory import (
    render_auto_recall,
    render_skill_recall,
)
from dlightrag.application.answer.execution.assembly import OrchestratorRun
from dlightrag.application.answer.execution.contracts import AnswerExecutionStore
from dlightrag.application.answer.execution.input import AnswerRunInput
from dlightrag.engine.agent.run.agent_browser.run import RunAgentBrowser
from dlightrag.engine.agent.run.children.persistence import FencedChildStore
from dlightrag.engine.agent.run.children.runner import (
    bound_child_dispatch_preparer,
    bound_child_runner,
    durable_child_usage,
)
from dlightrag.engine.agent.run.contract import TOOL_USAGE
from dlightrag.engine.agent.run.effects import (
    FetchedResourceBuffer,
    RunRuntimeEffects,
)
from dlightrag.engine.agent.run.execution.agentspace_claim import ClaimedAgentspace
from dlightrag.engine.agent.run.execution.lineage import RunBlobReader
from dlightrag.engine.agent.run.execution.operations import (
    RunRuntimeControls,
    accepted_operation_keys,
    drive_run_operation,
    fenced_control_ack,
    fenced_control_reader,
    held_operation,
    incomplete_operation_error,
    oldest_pending_input,
    restore_durable_evidence,
    run_tool_event_sink,
    usage_from_snapshot_entries,
)
from dlightrag.engine.agent.run.execution.restore import (
    RestoredAttachments,
    restore_child_attachments,
)
from dlightrag.engine.agent.run.lanes import lane_projection
from dlightrag.engine.agent.run.orchestrator import PreparedRun
from dlightrag.engine.agent.run.phases import GENERATING, WORKING
from dlightrag.engine.agent.run.resources.lineage import LineageResourceLoader
from dlightrag.engine.agent.session.ids import LaneId, SessionId
from dlightrag.engine.agent.session.operation import (
    HumanWaitKind,
    OperationCompleted,
    WaitingForHuman,
)
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.session.repository import (
    AgentSessionRepository,
    AgentSessionSnapshot,
    validate_snapshot_refresh,
)
from dlightrag.engine.agent.session.runtime import (
    AgentSessionEvent,
    AgentSessionRuntime,
    AgentSessionSnapshotSeed,
    FollowUpCommand,
)
from dlightrag.engine.agent.tools.contracts import AgentTool
from dlightrag.engine.ai.bindings import Bindings
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.settings import ChatModelSelector
from dlightrag.engine.ai.telemetry import Telemetry
from dlightrag.engine.evidence.access import SourceAccess
from dlightrag.engine.evidence.model import EvidenceItem
from dlightrag.engine.runtime.coordinator import (
    LeaseLostError,
    RunCancellationObserved,
    RunSession,
)
from dlightrag.engine.runtime.errors import IncompatibleActiveRunError, RunExecutionError
from dlightrag.engine.runtime.settlements import EffectHostUpdate
from dlightrag.engine.runtime.subscription import EventReader

logger = logging.getLogger(__name__)
#: Maximum DB/worker clock skew absorbed locally before settling a human-wait expiry
#: instead of re-deferring on a next_attempt_at that PostgreSQL already considers due.
_HUMAN_WAIT_CLOCK_SKEW_GRACE_SECONDS = 5.0


@dataclass(frozen=True, slots=True)
class RunContext:
    """What a Run holds once it is assembled and its attachments are restored: the driver and
    the finish are built from it."""

    session: RunSession
    request: AnswerRunInput
    #: The Plan the Run was accepted with.
    plan: AgentRunPlan
    bindings: Bindings
    run: OrchestratorRun
    repository: AgentSessionRepository[EffectHostUpdate]
    session_id: SessionId
    lane_id: LaneId
    #: The Session as this Run reserved its boundary, before it takes its Lane.
    canonical_snapshot: AgentSessionSnapshot
    attachments: RestoredAttachments
    #: What an earlier turn of the Session held, for this Run to adopt; None where it adopts nothing.
    lineage: LineageResourceLoader | None
    store: AnswerExecutionStore
    blob_store: RunBlobReader
    telemetry: Telemetry
    #: The owner's memory, and whether it may still be recalled from by this Run.
    memory: Memory | None
    may_recall: bool


@dataclass(frozen=True, slots=True)
class Recalled:
    """What recalling the owner's Profile Memory for a question gave: the text a request carries,
    and what the trace says of it."""

    text: str = ""
    records: int = 0
    chars: int = 0


async def session_scopes(context: RunContext) -> tuple[str, ...]:
    """The Skills the Runs before the Run, on the branch of its Session it continues, have loaded,
    latest last.

    A memory scoped to a Skill is in effect for a Run once its conversation has loaded that Skill,
    so a follow-up Run keeps what its predecessor's procedure brought in; a Run on a fork does not
    keep what the branch it left went on to load. Nothing is read where the owner's memory is off.
    """
    if context.memory is None or not context.may_recall:
        return ()
    return await context.store.branch_loaded_skills(
        owner_id=context.session.owner_id,
        session_id=context.session_id.value,
        run_id=context.session.run_id,
    )


async def recall_memory(context: RunContext, scopes: Sequence[str] = ()) -> Recalled:
    """Recall from the owner's memory for the Run's question, where it may still be used.

    ``scopes`` are the Skills in effect: records with no scope are recalled either way, and a
    scoped one only when its Skill is among them.
    """
    if context.memory is None or not context.may_recall:
        return Recalled()
    recalled = await context.memory.recall(
        owner_id=context.session.owner_id,
        query=context.request.query,
        scopes=scopes,
    )
    return Recalled(
        text=render_auto_recall(recalled),
        records=len(recalled.records),
        chars=recalled.content_chars,
    )


async def recall_skill_memory(context: RunContext, skill: str) -> Recalled:
    """Recall only owner memories scoped to ``skill``, for append-only delivery in ``load_skill``."""
    if context.memory is None or not context.may_recall:
        return Recalled()
    recalled = await context.memory.recall(
        owner_id=context.session.owner_id,
        query=context.request.query,
        scopes=(skill,),
    )
    scoped_records = tuple(record for record in recalled.records if record.scope == skill)
    return Recalled(
        text=render_skill_recall(recalled, skill=skill),
        records=len(scoped_records),
        chars=sum(len(record.body) for record in scoped_records),
    )


@dataclass(slots=True)
class ProducedAnswer:
    """The answer a Run's agent produced, and what the Run needs to read of where it was produced."""

    evidence: Sequence[EvidenceItem]
    answer_text: str
    #: How far each public source of the Run's evidence was reached, for the result to keep.
    source_access: tuple[SourceAccess, ...] = ()
    #: Where the Run's products are, if it has an Agentspace to publish from.
    artifact_root: Path | None = None
    sealed_artifact_names: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class HumanWaitPause:
    """Durable pause returned when an Operation transitions into ``WaitingForHuman`` (ADR 0136)."""

    operation_id: str
    wait_id: str
    wait_kind: HumanWaitKind
    prompt_payload: Mapping[str, Any]
    expires_at: datetime
    call_id: str
    tool_name: str


async def run_tool_events(
    store: EventReader, *, owner_id: str, run_id: str
) -> list[tuple[str, Mapping[str, Any]]]:
    """The Run's durable Tool events so far: what its earlier attempts did, empty for a first one."""
    events: list[tuple[str, Mapping[str, Any]]] = []
    cursor = 0
    while page := await store.read_event_page(
        owner_id=owner_id, run_id=run_id, after_sequence=cursor
    ):
        cursor = page[-1].sequence
        events.extend(
            (event.event_type, event.payload) for event in page if "call_id" in event.payload
        )
    return events


def validate_pinned_agent_run_plan(
    request: AnswerRunInput,
    tools: Sequence[AgentTool],
) -> None:
    """Reject execution when runtime tools differ from acceptance."""
    pinned = request.agent_run_plan
    actual = AgentRunPlan.from_tools(
        tools,
        model_role="query",
        context_policy_revision=request.context_policy_revision,
    )
    if (
        actual.model_role != pinned.model_role
        or actual.context_policy_revision != pinned.context_policy_revision
        or actual.tools != pinned.tools
    ):
        raise IncompatibleActiveRunError(
            "answer run Agent Plan differs from its accepted tool contracts"
        )


def _require_connection(bindings: Bindings, role: str) -> None:
    """Fail unless the Connection of one role still holds keys the process can open: a revoked one
    raises its kind, and keys the key ring cannot open raise the outage that defers the Run."""
    bindings.chat(cast(ChatModelSelector, role))


class AgentRunDriver:
    """Drive one Run's agent: its tools, its Operations and the Children that report to it."""

    def __init__(
        self,
        context: RunContext,
        *,
        agent_browser: RunAgentBrowser | None,
        fetched_buffer: FetchedResourceBuffer,
        on_human_wait_started: Callable[[HumanWaitKind], Awaitable[None]] | None = None,
        on_human_wait_resolved: Callable[[str], Awaitable[None]] | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._context = context
        self._agent_browser = agent_browser
        self._fetched_buffer = fetched_buffer
        self._on_human_wait_started = on_human_wait_started
        self._on_human_wait_resolved = on_human_wait_resolved
        self._now = now or (lambda: datetime.now(UTC))
        orchestrator = context.run.orchestrator
        self._orchestrator = orchestrator
        self._subagent_host = orchestrator.subagent_host
        self._operations: list[dict[str, Any]] = []
        self._correction: dict[str, Any] | None = None
        #: What the Run's last recall gave: its request carries the text, its trace the counts.
        self._recalled = Recalled()
        #: The Skills the Session's earlier Runs loaded, read once when this Run begins.
        self._session_skills: tuple[str, ...] = ()
        #: Skills whose scoped memories have already been injected in this Run (either at Run
        #: start via ``session_scopes`` or inside an earlier ``load_skill`` result).
        self._recalled_skills: set[str] = set()
        self._runtime: AgentSessionRuntime[EffectHostUpdate] | None = None
        self._prepared: PreparedRun | None = None
        self._settled: AgentSessionSnapshot | None = None
        self._validated_plan_key: tuple[int, tuple[int, ...]] | None = None
        #: Entry sequence floor of an in-flight Operation, so partial usage can be summed if it
        #: fails or is cancelled before completing.
        self._active_usage_floor: int | None = None

    @property
    def model_profile(self) -> ModelProfile | None:
        return None if self._prepared is None else self._prepared.model_profile

    def _require_prepared(self) -> PreparedRun:
        if self._prepared is None:
            raise RunExecutionError(
                "run_execution_failed",
                "Agent Runtime lost its prepared Host state.",
            )
        return self._prepared

    @property
    def settled_snapshot(self) -> AgentSessionSnapshot | None:
        return self._settled

    async def run(self, claimed: ClaimedAgentspace) -> ProducedAnswer | HumanWaitPause:
        """Open the Run's runtime, take its Operations to their end, and read the answer out."""
        controls = await self._open(claimed)
        paused = await self._take_operations_to_their_end(controls)
        if paused is not None:
            return paused
        return await self._answer(self._require_prepared())

    async def _open(self, claimed: ClaimedAgentspace) -> RunRuntimeControls:
        """Bind what the Run holds, restore what an earlier attempt left, and open its runtime."""
        context = self._context
        run = context.run
        session = context.session
        request = context.request
        repository = context.repository
        session_id = context.session_id
        if claimed.bound is not None:
            self._orchestrator.bind_agentspace(
                claimed.bound,
                session.execution.workspace_store,
                session_notes=claimed.notes.records,
                memory_degradation=claimed.notes.degraded_reason,
            )
        persist_child_runtime = self._bind_children(claimed)
        # Bind the recall hook and compose once before any Session mutation, then validate the
        # pinned Agent Plan immediately. Initial recalled memory is installed lazily via
        # ``set_initial_memory`` once recall finishes so tools are never composed twice.
        self._orchestrator.bind_recall(
            initial_memory="",
            recall_skill=self._recall_for_skill,
        )
        prepared = self._orchestrator.prepare_run(
            request.query,
            conversation_history=run.history,
            query_images=run.query_images,
            attachment_snapshots=context.attachments.snapshots,
            attachment_admissions=context.attachments.admissions,
        )
        self._validate_plan_pin(prepared.tools)
        self._prepared = prepared
        snapshot = await repository.refresh(
            session_id,
            previous=context.canonical_snapshot,
        )
        validate_snapshot_refresh(
            session_id,
            previous=context.canonical_snapshot,
            snapshot=snapshot,
        )
        is_new_session = snapshot.commit_sequence == 0
        # Run-start recall (global + session-scoped Skills) is frozen into this Run's own
        # `<run_context>` before acceptance so follow-up Runs never invalidate earlier turns'
        # prefix cache; any newly loaded Skill appends its scoped memories inside `load_skill`.
        self._session_skills = await session_scopes(context)
        self._recalled_skills = set(self._session_skills)
        self._recalled = await recall_memory(context, self._session_skills)
        self._orchestrator.set_initial_memory(self._recalled.text)
        # A new attempt starts a new ledger. What the Run's earlier attempts loaded is in its durable
        # events, and the answer's label follows it; what the Session's earlier Runs activated and
        # read is in theirs, since a required read counts in the Session and a SKILL.md it was handed
        # is not handed again.
        projection = lane_projection(snapshot, context.lane_id)
        self._orchestrator.restore_delivery_record(
            await run_tool_events(context.store, owner_id=session.owner_id, run_id=session.run_id),
            session_runs=await context.store.session_skill_records(
                owner_id=session.owner_id,
                run_id=session.run_id,
                session_id=context.session_id.value,
            ),
            retained_from=None if projection is None else projection.first_retained_sequence,
            snapshot=snapshot,
        )
        if not is_new_session:
            await restore_durable_evidence(prepared, repository, session_id)
            if run.registry is not None:
                run.registry.restore_discovered_resources(prepared.evidence.items)
        effects = RunRuntimeEffects(
            orchestrator=self._orchestrator,
            telemetry=context.telemetry,
            prepared=prepared,
            session=session,
            session_id=session_id,
            fetched_buffer=self._fetched_buffer,
            persist_child_intent=persist_child_runtime,
            validate_pins=self._validate_pins,
            publish_provider_text=True,
            session_notes=claimed.plane,
        )
        controls = RunRuntimeControls(
            reader=fenced_control_reader(context.store, session),
            acknowledge=fenced_control_ack(context.store, session),
            run_id=session.run_id,
        )
        base_event_sink = run_tool_event_sink(
            session,
            on_human_wait_resolved=self._on_human_wait_resolved,
        )

        async def _event_sink(event: AgentSessionEvent) -> None:
            if event.kind == "human_wait_started" and self._on_human_wait_started is not None:
                raw_kind = str(event.data.get("wait_kind") or "ask_user")
                wait_kind: HumanWaitKind = (
                    "browser_takeover" if raw_kind == "browser_takeover" else "ask_user"
                )
                await self._on_human_wait_started(wait_kind)
            await base_event_sink(event)

        self._runtime = AgentSessionRuntime(
            repository=repository,
            effects=effects,
            tools=prepared.tools,
            fencing_epoch=session.execution.fencing_epoch,
            holder=session.run_id,
            provider_attempt_limit=context.plan.provider_attempt_limit,
            event_sink=_event_sink,
            controls=controls,
            completion_gate=effects.completion_gate(),
            clock=self._now,
            initial_snapshot=AgentSessionSnapshotSeed(
                repository=repository,
                session_id=session_id,
                snapshot=snapshot,
            ),
        )
        if self._subagent_host is not None:
            register_wake = getattr(session, "register_wake_callback", None)
            if callable(register_wake):
                register_wake(self._subagent_host.notify_parent)
            register_child_cancel = getattr(session, "register_child_cancel_callback", None)
            if callable(register_child_cancel):
                register_child_cancel(self._subagent_host.cancel_local_task)
            await self._subagent_host.restore_pending()
        return controls

    async def _recall_for_skill(self, skill: str) -> str:
        """Append-only recall for memories scoped to ``skill`` when ``load_skill`` runs."""
        if skill in self._recalled_skills:
            return ""
        self._recalled_skills.add(skill)
        extra = await recall_skill_memory(self._context, skill)
        if extra.records:
            self._recalled = Recalled(
                text=self._recalled.text,
                records=self._recalled.records + extra.records,
                chars=self._recalled.chars + extra.chars,
            )
        return extra.text

    def _validate_plan_pin(self, tools: Sequence[AgentTool]) -> None:
        """Validate the accepted AgentRunPlan once per (plan, tool tuple) identity."""
        key = (id(self._context.request.agent_run_plan), tuple(id(tool) for tool in tools))
        if self._validated_plan_key == key:
            return
        validate_pinned_agent_run_plan(self._context.request, tools)
        self._validated_plan_key = key

    def _validate_pins(self) -> None:
        """Before each effect: a Connection revoked since the last turn fails the Run here, with
        its kind, rather than as an anonymous provider failure."""
        _require_connection(self._context.bindings, "query")
        self._validate_plan_pin(self._require_prepared().tools)

    def _bind_children(self, claimed: ClaimedAgentspace) -> Any:
        """Give the Run's Child host a typed lease-fenced ChildStore and runner, and return
        how a Child's spawn intent is persisted."""
        context = self._context
        session = context.session
        store = context.store
        subagent_host = self._subagent_host
        child_store = FencedChildStore(
            store,
            worker_id=session.worker_id,
            fencing_epoch=session.fencing_epoch,
        )
        self._orchestrator.bind_subagents(
            parent_session_id=context.session_id,
            run_id=session.run_id,
            owner_id=session.owner_id,
            store=child_store,
            prepare_dispatch=bound_child_dispatch_preparer(self._orchestrator),
            run_child=bound_child_runner(
                close_agent_page=(
                    self._agent_browser.close_page if self._agent_browser is not None else None
                ),
                orchestrator=self._orchestrator,
                telemetry=context.telemetry,
                repository=context.repository,
                session=session,
                fetched_buffer=self._fetched_buffer,
                parent_session_id=context.session_id,
                session_notes=claimed.plane,
                restore_child_attachments=lambda child_id, child_context: restore_child_attachments(
                    store, context.blob_store, session, child_id, child_context
                ),
                child_store=child_store,
                control_reader=fenced_control_reader(store, session),
                control_ack=fenced_control_ack(store, session),
                is_detaching=(
                    (lambda: subagent_host.detaching) if subagent_host is not None else None
                ),
                validate_child_pins=partial(_require_connection, context.bindings),
            ),
            check_cancelled=session.check_cancelled,
        )
        return child_store.persist_child

    async def _take_operations_to_their_end(
        self, controls: RunRuntimeControls
    ) -> HumanWaitPause | None:
        context = self._context
        session = context.session
        session_id = context.session_id
        lane_id = context.lane_id
        runtime = self._runtime
        subagent_host = self._subagent_host
        if runtime is None:
            raise RunExecutionError("run_execution_failed", "Agent Runtime lost its runtime.")
        accepted = await runtime.accept(
            session_id=session_id,
            lane_id=lane_id,
            idempotency_key=f"answer-run:{session.run_id}",
            content=context.request.query,
            plan=context.plan,
            origin=(
                "system_turn"
                if context.request.continuation_kind in {"goal_round", "scheduled", "message_wake"}
                else None
            ),
            run_context=(
                self._prepared.context.run_context_block() if self._prepared is not None else ""
            ),
            has_ephemeral_images=bool(context.run.query_images),
        )
        accepted_purpose = "question"
        skew_waited_id: str | None = None
        await session.enter_phase(WORKING)
        while True:
            usage_floor = accepted.cursor.last_entry_sequence
            self._active_usage_floor = usage_floor
            # A previous operation's settled view is not this operation's
            # state: if this one fails, nothing here has settled to record.
            self._settled = None
            operation = await drive_run_operation(
                runtime,
                session=session,
                session_id=session_id,
                operation_id=accepted.operation_id,
            )
            if isinstance(operation.state, WaitingForHuman):
                wait_state = operation.state
                remaining = (wait_state.expires_at - self._now()).total_seconds()
                if (
                    remaining <= _HUMAN_WAIT_CLOCK_SKEW_GRACE_SECONDS
                    and wait_state.wait_id != skew_waited_id
                ):
                    # Absorb small DB/worker clock skew locally and re-drive so expiry settles
                    # cleanly instead of spinning in a claim/defer loop on a past DB deadline.
                    skew_waited_id = wait_state.wait_id
                    if remaining > 0:
                        try:
                            await asyncio.sleep(remaining + 0.05)
                        except asyncio.CancelledError:
                            if not session.cancel_requested:
                                raise
                            await runtime.cancel(
                                session_id=session_id,
                                operation_id=accepted.operation_id,
                            )
                            await runtime.close(
                                session_id=session_id,
                                operation_id=accepted.operation_id,
                            )
                            raise RunCancellationObserved from None
                    continue
                item = wait_state.batch.items[wait_state.source_index]
                self._active_usage_floor = None
                return HumanWaitPause(
                    operation_id=wait_state.operation_id.value,
                    wait_id=wait_state.wait_id,
                    wait_kind=wait_state.wait_kind,
                    prompt_payload=dict(wait_state.prompt_payload),
                    expires_at=wait_state.expires_at,
                    call_id=item.call_id,
                    tool_name=item.tool_name,
                )
            if not isinstance(operation.state, OperationCompleted):
                raise incomplete_operation_error(
                    operation,
                    message=f"Agent operation ended as {operation.state.state_type}.",
                )
            snapshot = operation.context.snapshot
            # The run's settled state is already in hand here, so the exit
            # hook records from it rather than loading the whole Session
            # again at the one moment a long Run is finishing.
            self._settled = snapshot
            operation_usage = (
                usage_from_snapshot_entries(
                    snapshot_entries=(
                        entry for entry in snapshot.entries if entry.sequence > usage_floor
                    )
                )
                or {}
            )
            self._operations.append(
                {
                    "operation_id": accepted.operation_id.value,
                    "purpose": accepted_purpose,
                    "status": "completed",
                    "usage": operation_usage,
                }
            )
            self._active_usage_floor = None
            held = held_operation(snapshot, lane_id, holder=session.run_id)
            if held is not None:
                # An earlier attempt accepted the Operation that still holds
                # the Lane. It is this Run's program counter and its input may
                # be gone, so it resumes before any new input is taken.
                accepted = replace(accepted, operation_id=held, cursor=snapshot.cursor)
                accepted_purpose = "resumed"
                continue
            accepted_keys = accepted_operation_keys(snapshot)
            next_input = oldest_pending_input(snapshot, lane_id)
            next_purpose = "follow_up"
            command_ids: tuple[str, ...] = ()
            if next_input is None:
                commands = await controls.poll(operation.context)
                if commands:
                    command = commands[0]
                    command_ids = (command.command_id,)
                    if isinstance(command, FollowUpCommand):
                        next_input = (
                            command.idempotency_key,
                            command.content,
                        )
                    else:
                        next_input = (command.command_id, command.content)
            while next_input is None and subagent_host is not None:
                commands = await controls.poll(operation.context)
                if commands:
                    command = commands[0]
                    command_ids = (command.command_id,)
                    if isinstance(command, FollowUpCommand):
                        next_input = (
                            command.idempotency_key,
                            command.content,
                        )
                    else:
                        next_input = (command.command_id, command.content)
                    next_purpose = "follow_up"
                    break
                notifications = await subagent_host.completed_dispatch_notifications(
                    seen=accepted_keys
                )
                if notifications:
                    next_input = notifications[0]
                    next_purpose = "child_result"
                    break
                if not await subagent_host.has_running_children():
                    # A Child can settle between the notification scan
                    # and the running-row check. Re-scan before breaking
                    # so that durable completion cannot be lost in that
                    # subscribe/park window.
                    notifications = await subagent_host.completed_dispatch_notifications(
                        seen=accepted_keys
                    )
                    if notifications:
                        next_input = notifications[0]
                        next_purpose = "child_result"
                    else:
                        commands = await controls.poll(operation.context)
                        if commands:
                            command = commands[0]
                            command_ids = (command.command_id,)
                            if isinstance(command, FollowUpCommand):
                                next_input = (
                                    command.idempotency_key,
                                    command.content,
                                )
                            else:
                                next_input = (command.command_id, command.content)
                            next_purpose = "follow_up"
                    break
                # Parent completion parks on child lifecycle activity,
                # not on an all-child gather. A steer or durable question
                # wakes this same seam while its Child remains parked.
                await subagent_host.wait_for_activity()
            if next_input is None:
                break
            self._validate_pins()
            accepted = await runtime.accept(
                session_id=session_id,
                lane_id=lane_id,
                idempotency_key=next_input[0],
                content=next_input[1],
                plan=context.plan,
                origin="child_notification" if next_purpose == "child_result" else None,
            )
            accepted_purpose = next_purpose
            if subagent_host is not None and next_purpose == "child_result":
                subagent_host.note_notification_accepted(next_input[0])
            if command_ids:
                if not await controls.acknowledge(command_ids):
                    raise LeaseLostError
        self._orchestrator.restore_runtime_snapshot(
            self._require_prepared(), snapshot, ended=operation.state
        )
        return None

    async def _answer(self, prepared: PreparedRun) -> ProducedAnswer:
        """The answer the settled Operation ended on, shown to the client unless it already was."""
        session = self._context.session
        orchestrator = self._orchestrator
        evidence, answer_text, already_streamed = orchestrator.runtime_answer(prepared)
        if not already_streamed:
            await session.enter_phase(GENERATING)
            await session.emit_token(answer_text)
            prepared.streamed_terminal_text = answer_text
        return ProducedAnswer(
            evidence=evidence,
            answer_text=answer_text,
            source_access=prepared.evidence.source_accesses(),
            artifact_root=orchestrator.artifact_root(),
            sealed_artifact_names=orchestrator.sealed_artifact_names(),
        )

    async def correct(self, feedback: str) -> ProducedAnswer | None:
        context = self._context
        session = context.session
        runtime = self._runtime
        prepared = self._prepared
        if runtime is None or prepared is None:
            return None
        correction = await runtime.accept(
            session_id=context.session_id,
            lane_id=context.lane_id,
            idempotency_key=f"publication-correction:{session.run_id}",
            content=feedback,
            plan=context.plan,
        )
        correction_usage_floor = correction.cursor.last_entry_sequence
        self._active_usage_floor = correction_usage_floor
        corrected = await drive_run_operation(
            runtime,
            session=session,
            session_id=context.session_id,
            operation_id=correction.operation_id,
        )
        if isinstance(corrected.state, WaitingForHuman):
            # Publication correction cannot suspend for human input; cancel and close the
            # operation so no unpaired tool call or held lane is left behind.
            wait_id = corrected.state.wait_id
            await runtime.cancel(
                session_id=context.session_id,
                operation_id=correction.operation_id,
            )
            await runtime.close(
                session_id=context.session_id,
                operation_id=correction.operation_id,
            )
            if self._on_human_wait_resolved is not None:
                await self._on_human_wait_resolved(wait_id)
            raise incomplete_operation_error(
                corrected,
                message="Publication correction Agent operation cannot suspend for human input.",
            )
        if not isinstance(corrected.state, OperationCompleted):
            raise incomplete_operation_error(
                corrected,
                message="Publication correction Agent operation did not complete.",
            )
        corrected_snapshot = corrected.context.snapshot
        # The correction is the Operation the Run settles on, so a Fork continues after it.
        self._settled = corrected_snapshot
        correction_usage = (
            usage_from_snapshot_entries(
                snapshot_entries=(
                    entry
                    for entry in corrected_snapshot.entries
                    if entry.sequence > correction_usage_floor
                )
            )
            or {}
        )
        self._correction = {
            "operation_id": correction.operation_id.value,
            "purpose": "publication_correction",
            "status": "completed",
            "usage": correction_usage,
        }
        self._operations.append(self._correction)
        self._active_usage_floor = None
        self._orchestrator.restore_runtime_snapshot(
            prepared, corrected_snapshot, ended=corrected.state
        )
        return await self._answer(prepared)

    def withdraw_attestations(self, refused: Collection[str]) -> tuple[str, ...]:
        return self._orchestrator.withdraw_attestations(refused)

    def record_correction_outcome(self, outcome: Mapping[str, object]) -> None:
        if self._correction is not None:
            self._correction["publication_outcome"] = outcome

    async def reconcile(self, *, shown: str, final: str) -> None:
        if final == shown:
            return
        session = self._context.session
        await session.reset_output()
        if self._prepared is not None:
            self._prepared.streamed_terminal_text = None
        await session.enter_phase(GENERATING)
        await session.emit_token(final)
        await session.flush_tokens()

    def _settled_usage(self) -> dict[str, int]:
        """What the Run's own Operations billed, with what its tools billed on calls of their own."""
        usages = [item["usage"] for item in self._operations]
        if self._prepared is not None:
            usages.append(self._prepared.trace.get(TOOL_USAGE, {}))
        total: dict[str, int] = {}
        for usage in usages:
            for key, value in usage.items():
                total[key] = total.get(key, 0) + int(value)
        return total

    async def partial_usage(self) -> dict[str, dict[str, int]] | None:
        """Cumulative token usage accrued so far, including any in-flight Operation and Children.

        Used on failed or cancelled Runs so cost accounting and Schedule spend ceilings still see
        every billed provider call. Returns ``None`` when no usage was recorded yet.
        """
        context = self._context
        session = context.session
        root_usage = self._settled_usage()
        if self._active_usage_floor is not None:
            snapshot = await context.repository.load(context.session_id)
            in_flight = (
                usage_from_snapshot_entries(
                    snapshot_entries=(
                        entry
                        for entry in snapshot.entries
                        if entry.sequence > self._active_usage_floor
                    )
                )
                or {}
            )
            for key, value in in_flight.items():
                root_usage[key] = root_usage.get(key, 0) + int(value)
        child_usage = await durable_child_usage(
            context.store.list_child_sessions,
            owner_id=session.owner_id,
            run_id=session.run_id,
        )
        inclusive = dict(root_usage)
        for key, value in child_usage.items():
            inclusive[key] = inclusive.get(key, 0) + value
        if not inclusive:
            return None
        return {
            "usage_details": root_usage,
            "child_usage_details": child_usage,
            "inclusive_usage_details": inclusive,
        }

    async def trace(self) -> dict[str, Any]:
        context = self._context
        session = context.session
        trace = dict(self._require_prepared().trace)
        root_usage = self._settled_usage()
        child_usage = await durable_child_usage(
            context.store.list_child_sessions,
            owner_id=session.owner_id,
            run_id=session.run_id,
        )
        inclusive = dict(root_usage)
        for key, value in child_usage.items():
            inclusive[key] = inclusive.get(key, 0) + value
        trace["usage"] = {
            "usage_details": root_usage,
            "child_usage_details": child_usage,
            "inclusive_usage_details": inclusive,
        }
        trace["agent_operations"] = list(self._operations)
        trace["memory_recall_record_count"] = self._recalled.records
        trace["memory_recall_chars"] = self._recalled.chars
        return trace

    async def settle(self, *, cancel_children: bool, lease_lost: bool = False) -> None:
        register_wake = getattr(self._context.session, "register_wake_callback", None)
        if callable(register_wake):
            register_wake(None)
        register_child_cancel = getattr(
            self._context.session, "register_child_cancel_callback", None
        )
        if callable(register_child_cancel):
            register_child_cancel(None)
        if self._subagent_host is not None:
            try:
                await self._subagent_host.stop(
                    cancel=cancel_children,
                    lease_lost=lease_lost,
                )
            except LeaseLostError:
                observe_lease_loss = getattr(self._context.session, "observe_lease_loss", None)
                if callable(observe_lease_loss):
                    observe_lease_loss()
                logger.info(
                    "Run %s lost its lease while settling local Child Session tasks",
                    self._context.session.run_id,
                )
            except Exception:
                logger.exception("Failed to settle local Child Session tasks")


__all__ = [
    "AgentRunDriver",
    "ProducedAnswer",
    "Recalled",
    "RunContext",
    "recall_memory",
    "recall_skill_memory",
    "run_tool_events",
    "session_scopes",
    "validate_pinned_agent_run_plan",
]
