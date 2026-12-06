# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Research shape of an Answer: an agent with the tools its Modules gave the Run, driven on the
shared Agent runtime until it stops calling tools and the Run has nothing left to take up.

What it does before the Run's answer span is the whole of the work: it binds the Child Sessions
and the Agentspace, composes the tools and compares them with the Plan the door pinned, restores
what an earlier attempt left, and takes Operations to their end, one after another, as follow-ups,
Child results and steers arrive. The span only reads the answer out and shows it.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Any, cast

from dlightrag.application.answer.execution.input import AnswerRunInput
from dlightrag.application.answer.execution.shape import (
    Recalled,
    RunContext,
    recall_memory,
)
from dlightrag.engine.agent.run.agent_browser.run import RunAgentBrowser
from dlightrag.engine.agent.run.children.runner import (
    bound_child_dispatch_preparer,
    bound_child_runner,
    check_child_write,
    durable_child_usage,
)
from dlightrag.engine.agent.run.effects import (
    FetchedResourceBuffer,
    ResearchRuntimeEffects,
)
from dlightrag.engine.agent.run.execution.agentspace_claim import ClaimedAgentspace
from dlightrag.engine.agent.run.execution.driver import ShapeResult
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
from dlightrag.engine.agent.run.execution.restore import restore_child_attachments
from dlightrag.engine.agent.run.orchestrator import PreparedRun
from dlightrag.engine.agent.session.operation import OperationCompleted
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.session.repository import (
    AgentSessionSnapshot,
    validate_snapshot_refresh,
)
from dlightrag.engine.agent.session.runtime import (
    AgentSessionRuntime,
    AgentSessionSnapshotSeed,
    FollowUpCommand,
)
from dlightrag.engine.agent.tools.contracts import AgentTool
from dlightrag.engine.ai.bindings import Bindings
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.settings import ChatModelSelector
from dlightrag.engine.ai.telemetry import Observation
from dlightrag.engine.runtime.coordinator import LeaseLostError
from dlightrag.engine.runtime.errors import IncompatibleActiveRunError, RunExecutionError
from dlightrag.engine.runtime.settlements import EffectHostUpdate
from dlightrag.engine.runtime.subscription import EventReader

logger = logging.getLogger(__name__)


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
    if pinned is None:
        raise IncompatibleActiveRunError("Research answer run is missing its accepted Agent Plan")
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


class ResearchDriver:
    """Drive one Research Run: its tools, its Operations and the Children that report to it."""

    carries_workspace = True

    def __init__(
        self,
        context: RunContext,
        *,
        agent_browser: RunAgentBrowser | None,
        fetched_buffer: FetchedResourceBuffer,
    ) -> None:
        self._context = context
        self._agent_browser = agent_browser
        self._fetched_buffer = fetched_buffer
        orchestrator = context.run.orchestrator
        if orchestrator is None:
            raise RunExecutionError(
                "run_execution_failed", "A Research Run lost the orchestrator it composes with."
            )
        self._orchestrator = orchestrator
        self._subagent_host = orchestrator.subagent_host
        self._operations: list[dict[str, Any]] = []
        self._correction: dict[str, Any] | None = None
        self._recalled = Recalled()
        self._runtime: AgentSessionRuntime[EffectHostUpdate] | None = None
        self._prepared: PreparedRun | None = None
        self._settled: AgentSessionSnapshot | None = None

    @property
    def model_profile(self) -> ModelProfile | None:
        return None if self._prepared is None else self._prepared.model_profile

    def _require_prepared(self) -> PreparedRun:
        if self._prepared is None:
            raise RunExecutionError(
                "run_execution_failed",
                "Research Runtime lost its prepared Host state.",
            )
        return self._prepared

    @property
    def settled_snapshot(self) -> AgentSessionSnapshot | None:
        return self._settled

    async def begin(self, claimed: ClaimedAgentspace) -> None:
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
        # Resolve and compare every accepted execution pin before the
        # first Session mutation. The later post-recall comparison is
        # a second guard immediately before provider/tool effects.
        pin_probe = self._orchestrator.prepare_run(
            request.query,
            conversation_history=run.history,
            query_images=run.query_images,
        )
        validate_pinned_agent_run_plan(request, pin_probe.tools)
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
        self._recalled = await recall_memory(context)
        self._orchestrator.bind_recall(self._recalled.text)
        prepared = self._orchestrator.prepare_run(
            request.query,
            conversation_history=run.history,
            query_images=run.query_images,
            attachment_snapshots=context.attachments.snapshots,
            attachment_admissions=context.attachments.admissions,
        )
        validate_pinned_agent_run_plan(request, prepared.tools)
        self._prepared = prepared
        # A continued attempt starts a new ledger; what the Run's earlier attempts loaded
        # is in its durable events, and the answer's label follows it.
        self._orchestrator.restore_delivery_record(
            await run_tool_events(context.store, owner_id=session.owner_id, run_id=session.run_id)
        )
        if not is_new_session:
            await restore_durable_evidence(prepared, repository, session_id)
            if run.registry is not None:
                run.registry.restore_discovered_resources(prepared.evidence.items)
        effects = ResearchRuntimeEffects(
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
        self._runtime = AgentSessionRuntime(
            repository=repository,
            effects=effects,
            tools=prepared.tools,
            fencing_epoch=session.execution.fencing_epoch,
            holder=session.run_id,
            provider_attempt_limit=context.plan.provider_attempt_limit,
            event_sink=run_tool_event_sink(session),
            controls=controls,
            delivery_check=effects.delivery_findings,
            initial_snapshot=AgentSessionSnapshotSeed(
                repository=repository,
                session_id=session_id,
                snapshot=snapshot,
            ),
        )
        if self._subagent_host is not None:
            await self._subagent_host.restore_pending()
        await self._take_operations_to_their_end(controls)

    def _validate_pins(self) -> None:
        """Before each effect: a Connection revoked since the last turn fails the Run here, with
        its kind, rather than as an anonymous provider failure."""
        _require_connection(self._context.bindings, "query")
        validate_pinned_agent_run_plan(self._context.request, self._require_prepared().tools)

    def _bind_children(self, claimed: ClaimedAgentspace) -> Any:
        """Give the Run's Child host what it needs to persist, claim and drive Children under this
        worker's claim, and return how a Child's intent is persisted."""
        context = self._context
        session = context.session
        store = context.store
        subagent_host = self._subagent_host
        # Keep partial's fence keywords explicit: expanding a dict here
        # makes Pyright erase the remaining callback parameters.
        persist_child_runtime = check_child_write(
            partial(
                store.upsert_child_session,
                worker_id=session.worker_id,
                fencing_epoch=session.fencing_epoch,
            )
        )
        claim_child = check_child_write(
            partial(
                store.claim_child_session,
                worker_id=session.worker_id,
                fencing_epoch=session.fencing_epoch,
            )
        )
        renew_child = check_child_write(
            partial(
                store.heartbeat_child_session,
                worker_id=session.worker_id,
                fencing_epoch=session.fencing_epoch,
            )
        )
        self._orchestrator.bind_subagents(
            parent_session_id=context.session_id,
            run_id=session.run_id,
            owner_id=session.owner_id,
            persist=persist_child_runtime,
            load_child=store.load_child_session,
            list_children=store.list_child_sessions,
            load_transcript=store.load_agent_transcript,
            finish_child=check_child_write(
                partial(
                    store.finish_child_session,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                ),
                false_is_lease_loss=False,
            ),
            request_cancel=check_child_write(
                partial(
                    store.request_child_cancellation,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                )
            ),
            release_children=check_child_write(
                partial(
                    store.release_child_sessions,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                )
            ),
            steer_child=check_child_write(
                partial(
                    store.enqueue_child_control,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                )
            ),
            continue_child=check_child_write(
                partial(
                    store.continue_child_session,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                )
            ),
            reply_guidance=check_child_write(
                partial(
                    store.reply_child_guidance,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                )
            ),
            create_guidance=check_child_write(
                partial(
                    store.create_child_guidance,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                )
            ),
            load_guidance=store.load_child_guidance,
            wait_guidance=store.wait_for_child_guidance,
            expire_guidance=check_child_write(
                partial(
                    store.expire_child_guidance,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                ),
                false_is_lease_loss=False,
            ),
            list_guidance=store.list_pending_child_guidance,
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
                persist_child_runtime=persist_child_runtime,
                claim_child=claim_child,
                renew_child=renew_child,
                load_child=store.load_child_session,
                control_reader=fenced_control_reader(store, session),
                control_ack=fenced_control_ack(store, session),
                is_detaching=(
                    (lambda: subagent_host.detaching) if subagent_host is not None else None
                ),
                validate_child_pins=partial(_require_connection, context.bindings),
            ),
            check_cancelled=session.check_cancelled,
        )
        return persist_child_runtime

    async def _take_operations_to_their_end(self, controls: RunRuntimeControls) -> None:
        context = self._context
        session = context.session
        session_id = context.session_id
        lane_id = context.lane_id
        runtime = self._runtime
        subagent_host = self._subagent_host
        if runtime is None:
            raise RunExecutionError("run_execution_failed", "Research Runtime lost its runtime.")
        accepted = await runtime.accept(
            session_id=session_id,
            lane_id=lane_id,
            idempotency_key=f"answer-run:{session.run_id}",
            content=context.request.query,
            plan=context.plan,
        )
        accepted_purpose = "research"
        await session.enter_phase("researching")
        while True:
            usage_floor = accepted.cursor.last_entry_sequence
            # A previous operation's settled view is not this operation's
            # state: if this one fails, nothing here has settled to record.
            self._settled = None
            operation = await drive_run_operation(
                runtime,
                session=session,
                session_id=session_id,
                operation_id=accepted.operation_id,
            )
            if not isinstance(operation.state, OperationCompleted):
                raise incomplete_operation_error(
                    operation,
                    message=f"Research Agent operation ended as {operation.state.state_type}.",
                )
            snapshot = operation.context.snapshot
            # The run's settled state is already in hand here, so the exit
            # hook records from it rather than loading the whole Session
            # again at the one moment a long research run is finishing.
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
                    break
                # Parent completion parks on child lifecycle activity,
                # not on an all-child gather. A future durable question
                # can wake this same seam while its Child remains parked.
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
        self._orchestrator.restore_runtime_snapshot(self._require_prepared(), snapshot)

    async def drive(self, generation_trace: Observation) -> ShapeResult:
        del generation_trace
        return await self._answer(self._require_prepared())

    async def _answer(self, prepared: PreparedRun) -> ShapeResult:
        """The answer the settled Operation ended on, shown to the client unless it already was."""
        session = self._context.session
        orchestrator = self._orchestrator
        evidence, answer_text, already_streamed = orchestrator.runtime_answer(prepared)
        if not already_streamed:
            await session.enter_phase("generating")
            await session.emit_token(answer_text)
            prepared.streamed_terminal_text = answer_text
        return ShapeResult(
            evidence=evidence,
            answer_text=answer_text,
            artifact_root=orchestrator.artifact_root(),
            sealed_artifact_names=orchestrator.sealed_artifact_names(),
        )

    async def correct(self, feedback: str) -> ShapeResult | None:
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
        corrected = await drive_run_operation(
            runtime,
            session=session,
            session_id=context.session_id,
            operation_id=correction.operation_id,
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
        self._orchestrator.restore_runtime_snapshot(prepared, corrected_snapshot)
        return await self._answer(prepared)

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
        await session.enter_phase("generating")
        await session.emit_token(final)
        await session.flush_tokens()

    async def trace(self) -> dict[str, Any]:
        context = self._context
        session = context.session
        trace = dict(self._require_prepared().trace)
        root_usage: dict[str, int] = {}
        for item in self._operations:
            for key, value in item["usage"].items():
                root_usage[key] = root_usage.get(key, 0) + int(value)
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

    async def settle(self, *, cancel_children: bool) -> None:
        if self._subagent_host is not None:
            try:
                await self._subagent_host.stop(cancel=cancel_children)
            except Exception:
                logger.exception("Failed to settle local Child Session tasks")


__all__ = [
    "ResearchDriver",
    "run_tool_events",
    "validate_pinned_agent_run_plan",
]
