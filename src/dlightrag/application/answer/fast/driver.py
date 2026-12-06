# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Fast shape of an Answer: no tools, and one model call over the Evidence retrieval found.

Fast is one Operation on the shared Agent runtime. Retrieval is part of assembling its one request,
so what the answer span measures is the Operation itself: its retrieval and its model call.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from dlightrag.application.answer.execution.shape import (
    Recalled,
    RunContext,
    recall_memory,
)
from dlightrag.application.answer.fast.effects import EvidenceReader, FastRuntimeEffects
from dlightrag.application.answer.model_runtime import AnswerModelRuntime
from dlightrag.engine.agent.run.attachment_replay import hydrate_attachment_messages
from dlightrag.engine.agent.run.compaction import CompactionCoordinator
from dlightrag.engine.agent.run.execution.agentspace_claim import ClaimedAgentspace
from dlightrag.engine.agent.run.execution.driver import ShapeResult
from dlightrag.engine.agent.run.execution.operations import (
    drive_run_operation,
    incomplete_operation_error,
    usage_from_snapshot_entries,
)
from dlightrag.engine.agent.session.entries import AssistantMessageEntry
from dlightrag.engine.agent.session.fold import host_turn_starts
from dlightrag.engine.agent.session.ids import EntryId
from dlightrag.engine.agent.session.operation import OperationCompleted
from dlightrag.engine.agent.session.repository import (
    AgentSessionSnapshot,
    validate_snapshot_refresh,
)
from dlightrag.engine.agent.session.runtime import (
    AcceptedOperation,
    AgentSessionRuntime,
    AgentSessionSnapshotSeed,
)
from dlightrag.engine.ai.capacity import CONTEXT_POLICY, ModelProfile
from dlightrag.engine.ai.telemetry import Observation
from dlightrag.engine.runtime.errors import RunExecutionError
from dlightrag.engine.runtime.settlements import EffectHostUpdate


def _completed_answer(snapshot: AgentSessionSnapshot, entry_id: EntryId) -> AssistantMessageEntry:
    """The Assistant Entry a completed Fast Operation ended on: the answer the Session holds."""
    entry = next((item for item in snapshot.entries if item.entry_id == entry_id), None)
    if not isinstance(entry, AssistantMessageEntry):
        raise RunExecutionError(
            "run_execution_failed", "A completed Fast Operation lost its answer."
        )
    return entry


def _fast_usage(entry: AssistantMessageEntry) -> dict[str, Any]:
    """The usage the provider stated for Fast's one call, as the Answer's trace carries it."""
    usage: dict[str, Any] = {}
    if entry.usage:
        usage["usage_details"] = dict(entry.usage)
    if entry.cost:
        usage["cost_details"] = dict(entry.cost)
    return usage


class FastDriver:
    """Drive one Fast Run: compose its request, accept its Operation, and take it to its end."""

    carries_workspace = False

    def __init__(self, context: RunContext, *, models: AnswerModelRuntime) -> None:
        self._context = context
        self._models = models
        self._operations: list[dict[str, Any]] = []
        self._recalled = Recalled()
        self._effects: FastRuntimeEffects | None = None
        self._runtime: AgentSessionRuntime[EffectHostUpdate] | None = None
        self._accepted: AcceptedOperation | None = None
        self._entry: AssistantMessageEntry | None = None
        self._packed_trace: dict[str, Any] = {}
        self._settled: AgentSessionSnapshot | None = None

    @property
    def model_profile(self) -> ModelProfile | None:
        return None

    @property
    def settled_snapshot(self) -> AgentSessionSnapshot | None:
        return self._settled

    async def begin(self, claimed: ClaimedAgentspace) -> None:
        del claimed
        context = self._context
        session = context.session
        self._recalled = await recall_memory(context)
        fast = context.run.fast
        if fast is None:
            raise RunExecutionError(
                "run_execution_failed", "A Fast Run lost the model it answers with."
            )
        attachments = context.attachments
        effects = FastRuntimeEffects(
            query=context.request.query,
            session=session,
            answer=fast,
            lane_id=context.lane_id,
            evidence=cast(EvidenceReader, context.repository),
            # A Session with no history yet is answered from the history the Run was
            # accepted with; one that has it is answered from what it holds.
            caller_history=None if context.has_agent_history else context.history,
            memory_text=self._recalled.text,
            # Fast rebuilds its history from the Session's durable entries, so the
            # transport pixels already budgeted for it are restored on that copy.
            hydrate=lambda messages: hydrate_attachment_messages(
                messages, attachments.retained, admissions=attachments.admissions
            ),
            compaction=CompactionCoordinator(
                model_profile=context.model_profiles["query"],
                context_policy=CONTEXT_POLICY,
                # Fast summarizes on the query role, as it answers on it.
                stream_model=self._models.live_tool_model(context.bindings, "query").stream_text,
                exchange_starts_func=host_turn_starts,
                count_open_question=False,
            ),
            workspace_store=session.execution.workspace_store,
            compaction_profile=context.model_profiles["query"],
        )
        snapshot = await context.repository.refresh(
            context.session_id, previous=context.canonical_snapshot
        )
        validate_snapshot_refresh(
            context.session_id, previous=context.canonical_snapshot, snapshot=snapshot
        )
        runtime = AgentSessionRuntime(
            repository=context.repository,
            effects=effects,
            tools=(),
            fencing_epoch=session.execution.fencing_epoch,
            holder=session.run_id,
            provider_attempt_limit=context.plan.provider_attempt_limit,
            initial_snapshot=AgentSessionSnapshotSeed(
                repository=context.repository, session_id=context.session_id, snapshot=snapshot
            ),
        )
        self._effects = effects
        self._runtime = runtime
        self._accepted = await runtime.accept(
            session_id=context.session_id,
            lane_id=context.lane_id,
            idempotency_key=f"answer-run:{session.run_id}",
            content=context.request.query,
            plan=context.plan,
        )

    async def drive(self, generation_trace: Observation) -> ShapeResult:
        context = self._context
        session = context.session
        effects = self._effects
        accepted = self._accepted
        runtime = self._runtime
        if effects is None or accepted is None or runtime is None:
            raise RunExecutionError("run_execution_failed", "Fast Runtime lost its accepted turn.")
        # Retrieval and the model call are what this span measures of a Fast Run.
        operation = await drive_run_operation(
            runtime,
            session=session,
            session_id=context.session_id,
            operation_id=accepted.operation_id,
        )
        if not isinstance(operation.state, OperationCompleted):
            raise incomplete_operation_error(
                operation,
                message=f"Fast Agent operation ended as {operation.state.state_type}.",
                shape="fast",
            )
        settled = operation.context.snapshot
        self._settled = settled
        self._entry = _completed_answer(settled, operation.state.assistant_entry_id)
        self._operations.append(
            {
                "operation_id": accepted.operation_id.value,
                "purpose": "fast",
                "status": "completed",
                "usage": usage_from_snapshot_entries(
                    snapshot_entries=(
                        entry
                        for entry in settled.entries
                        if entry.sequence > accepted.cursor.last_entry_sequence
                    )
                )
                or {},
            }
        )
        packed = await effects.packed_evidence(context.session_id)
        self._packed_trace = packed.trace
        generation_trace.update(
            metadata={"history_turns": packed.trace.get("answer_history_messages", 0)}
        )
        return ShapeResult(evidence=packed.ledger.items, answer_text=self._entry.content)

    async def correct(self, feedback: str) -> ShapeResult | None:
        del feedback
        return None

    def record_correction_outcome(self, outcome: Mapping[str, object]) -> None:
        del outcome

    async def reconcile(self, *, shown: str, final: str) -> None:
        del shown, final

    async def trace(self) -> dict[str, Any]:
        trace = dict(self._packed_trace)
        if self._effects is not None and self._entry is not None:
            trace.update(self._effects.compaction_trace)
            trace["usage"] = _fast_usage(self._entry)
        trace.setdefault("agent_operations", list(self._operations))
        trace["memory_recall_record_count"] = self._recalled.records
        trace["memory_recall_chars"] = self._recalled.chars
        return trace

    async def settle(self, *, cancel_children: bool) -> None:
        del cancel_children


__all__ = ["FastDriver"]
