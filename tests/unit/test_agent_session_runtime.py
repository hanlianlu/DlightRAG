# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Interface-level live, recovery, control, and crash tests for the Runtime."""

import asyncio
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, Literal, cast

import pytest
from pydantic import BaseModel

from dlightrag.engine.agent.run.effects import RunRuntimeEffects
from dlightrag.engine.agent.session.effects import ToolResultEntry
from dlightrag.engine.agent.session.entries import (
    AssistantMessageEntry,
    CompactionEntry,
    ControlMessageEntry,
    DeliveryWarningEntry,
    ToolResultMessageEntry,
    UserMessageEntry,
)
from dlightrag.engine.agent.session.fold import project_session_messages
from dlightrag.engine.agent.session.ids import (
    AttemptId,
    EntryId,
    IntentId,
    LaneId,
    OperationId,
    SessionId,
)
from dlightrag.engine.agent.session.interpreter import (
    MAX_CONCURRENT_TOOL_CALLS,
    BeginToolEffect,
    CommitSyntheticToolResult,
    next_action,
)
from dlightrag.engine.agent.session.memory import MemoryAgentSessionRepository
from dlightrag.engine.agent.session.operation import (
    Cancelling,
    CompletionReady,
    OperationCancelled,
    OperationCompleted,
    OperationFailed,
    ProviderRequestPending,
    ToolBatchItem,
    ToolBatchPlan,
    ToolBatchReady,
    ToolEffectPending,
    WrapUp,
    decode_operation_state,
    operation_state_payload,
)
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.session.registers import (
    DeleteRegister,
    LaneHead,
    LaneState,
    OperationStateRegister,
    PendingInput,
    RegisterRecord,
    RegisterRef,
    RequestSnapshot,
    SetRegister,
)
from dlightrag.engine.agent.session.repository import (
    AgentSessionSnapshot,
    UnrepresentablePayloadError,
    project_transaction_commit,
)
from dlightrag.engine.agent.session.runtime import (
    AgentSessionEvent,
    AgentSessionRuntime,
    AgentSessionSnapshotSeed,
    AssembledRequest,
    CompactionRequired,
    OperationConflictError,
    OperationEffectFailed,
    ProviderAttemptFailed,
    RuntimeContext,
    SessionLeaseLostError,
    SteerCommand,
    ToolEffectResult,
)
from dlightrag.engine.agent.session.transactions import (
    RegisterConflict,
    RegisterExpectation,
    SessionTransaction,
    TransactionCommit,
    TransactionLeaseLost,
    TransactionOutcome,
)
from dlightrag.engine.agent.skill_delivery import DeliveryFindings
from dlightrag.engine.agent.tool_content import tool_content_text
from dlightrag.engine.agent.tools.contracts import (
    AgentTool,
    RepeatGuard,
    SourceOrder,
    ToolResult,
)
from dlightrag.engine.ai.fingerprints import ModelInvocationFingerprint
from dlightrag.engine.ai.messages import AssistantTurn, ToolCall
from dlightrag.engine.ai.providers.openai_response import response_input
from dlightrag.engine.ai.replay import bind_provider_replay, messages_for_model
from dlightrag.engine.dependencies import ProviderUnavailableError
from dlightrag.engine.evidence.ledger import has_unrepresentable_text
from tests.support.in_memory_session_repository import RecordingAgentSessionRepository


class _Args(BaseModel):
    value: str


async def _tool(_args: BaseModel, _runtime: Any) -> ToolResult:
    return ToolResult.text("unused")


def _agent_tool(*, replayable: bool = False) -> AgentTool:
    return AgentTool(
        name="lookup",
        description="lookup",
        input_model=_Args,
        execute=_tool,
        replay_policy="replayable" if replayable else "never",
    )


def _plan(*tools: AgentTool) -> AgentRunPlan:
    return AgentRunPlan.from_tools(
        list(tools),
        model_role="query",
        context_policy_revision="context-v1",
    )


@dataclass
class _Effects:
    provider_turns: list[AssistantTurn]
    crash_provider: bool = False
    crash_tool: bool = False
    compaction_required: bool = False
    tool_duration_ms: int | None = None
    tool_details: dict[str, Any] | None = None
    tool_outcome: str = "succeeded"
    tool_raises: Exception | None = None

    def __post_init__(self) -> None:
        self.provider_attempts: list[AttemptId] = []
        self.tool_attempts: list[AttemptId] = []
        self.executed_sources: list[int] = []
        self._compacted = False

    async def assemble_request(
        self, context: RuntimeContext, *, compaction_declined: bool = False
    ) -> AssembledRequest | CompactionRequired:
        # The Runtime states that this turn already declined a compaction, so the Run
        # proceeds instead of asking for the same one again.
        if not compaction_declined and self.compaction_required and not self._compacted:
            return CompactionRequired()
        return AssembledRequest(
            RequestSnapshot.from_values(
                operation_id=context.operation_id,
                turn_number=getattr(context.state, "turn_count", 0) + 1,
                plan_digest=context.meta.plan_digest,
                model_role="query",
                messages=[{"role": "user", "content": "exact"}],
                tools=[],
                tool_choice="auto",
                max_tokens=256,
            )
        )

    async def call_provider(
        self,
        context: RuntimeContext,
        request: RequestSnapshot,
        attempt_id: AttemptId,
        emit_ephemeral: Any,
    ) -> AssistantTurn:
        del context
        self.provider_attempts.append(attempt_id)
        await emit_ephemeral(
            AgentSessionEvent(
                kind="provider_delta",
                session_id=SessionId.new(),
                lane_id=LaneId.main(),
                operation_id=request.operation_id,
                commit_sequence=None,
                data={"text": "partial"},
                ephemeral=True,
            )
        )
        if self.crash_provider:
            raise __import__("asyncio").CancelledError
        return self.provider_turns.pop(0)

    async def execute_tool(
        self,
        context: RuntimeContext,
        item: Any,
        arguments: Mapping[str, Any],
        attempt_id: AttemptId,
        emit_ephemeral: Any,
        in_source_order: SourceOrder,
    ) -> ToolEffectResult[dict[str, Any]]:
        del context, emit_ephemeral, in_source_order
        self.tool_attempts.append(attempt_id)
        self.executed_sources.append(item.source_index)
        if self.crash_tool:
            raise __import__("asyncio").CancelledError
        if self.tool_raises is not None:
            raise self.tool_raises
        return ToolEffectResult(
            result=ToolResultEntry.text(
                tool_name=item.tool_name,
                call_id=item.call_id,
                outcome=self.tool_outcome,  # type: ignore[arg-type]
                text=f"result:{arguments['value']}",
                details=self.tool_details,
            ),
            host_delta={"source_index": item.source_index},
            duration_ms=self.tool_duration_ms,
        )

    async def compact(self, context: RuntimeContext, attempt: int) -> Any:
        from dlightrag.engine.agent.session.entries import CompactionEntry
        from dlightrag.engine.agent.session.ids import EntryId, ProjectionId
        from dlightrag.engine.agent.session.projection import ContextProjection

        del attempt
        self._compacted = True
        projection = ContextProjection(
            projection_id=ProjectionId.new(),
            first_retained_sequence=1,
            covered_through_sequence=0,
            summary=None,
        )
        return __import__(
            "dlightrag.engine.agent.session.runtime", fromlist=["CompactionResult"]
        ).CompactionResult(
            entry=CompactionEntry(
                entry_id=EntryId.new(),
                session_id=context.session_id,
                timestamp=__import__("datetime").datetime.now(__import__("datetime").UTC),
                projection_id=projection.projection_id,
                summary=None,
                covered_through_sequence=0,
                first_retained_sequence=1,
            ),
            projection=projection,
        )


def _assistant(
    *calls: ToolCall,
    text: str = "",
    stop: str | None = None,
    provider_state: dict[str, Any] | None = None,
) -> AssistantTurn:
    return AssistantTurn(
        text=text,
        tool_calls=tuple(calls),
        stop_reason=stop or ("tool_use" if calls else "stop"),  # type: ignore[arg-type]
        provider_state=provider_state,
    )


_LABEL = "Unsealed research memo / 未封存研究备忘"


def _runtime(
    store: MemoryAgentSessionRepository[dict[str, Any]],
    effects: _Effects,
    *tools: AgentTool,
    events: list[AgentSessionEvent] | None = None,
    controls: Any = None,
    delivery_check: Any = None,
    completion_gate: Any = None,
) -> AgentSessionRuntime[dict[str, Any]]:
    from dlightrag.engine.agent.run.effects import _DeliveryCompletionGate

    async def collect(event: AgentSessionEvent) -> None:
        if events is not None:
            events.append(event)

    gate = (
        completion_gate
        if completion_gate is not None
        else (_DeliveryCompletionGate(delivery_check) if delivery_check is not None else None)
    )
    return AgentSessionRuntime(
        repository=store,
        effects=effects,
        tools=tools,
        fencing_epoch=1,
        holder="run",
        event_sink=collect,
        controls=controls,
        completion_gate=gate,
    )


@pytest.mark.asyncio
async def test_tool_settlement_publishes_call_identity_and_measured_elapsed() -> None:
    """A settlement is the only event that says a call finished.

    Identity must ride it, because a reader has nothing else to close the row
    with; elapsed time must ride it too, because the adapter that awaited the
    effect is the only place it can be measured. Synthetic settlements (a tool
    that was never executed) publish identity and no invented duration.
    """
    tool = _agent_tool()
    effects = _Effects(
        [
            _assistant(
                ToolCall("bad", "missing", {}),
                ToolCall("ok", "lookup", {"value": "x"}),
            ),
            _assistant(text="done"),
        ],
        tool_duration_ms=1234,
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    events: list[AgentSessionEvent] = []
    runtime = _runtime(store, effects, tool, events=events)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="run-1",
        content="question",
        plan=_plan(tool),
    )

    await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    settlements = [event for event in events if event.kind == "tool_result_committed"]
    assert [(event.data["call_id"], event.data["outcome"]) for event in settlements] == [
        ("bad", "unknown_tool"),
        ("ok", "succeeded"),
    ]
    assert [event.data["tool_name"] for event in settlements] == ["missing", "lookup"]
    assert [event.data["source_index"] for event in settlements] == [0, 1]
    assert [event.data.get("duration_ms") for event in settlements] == [None, 1234]
    assert all(event.commit_sequence is not None for event in settlements)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("details", "published"),
    [
        (None, False),
        ({"observed_truncated": False}, False),
        ({"cached_from": "elsewhere"}, False),
        ({"observed_truncated": True, "cached_from": "elsewhere"}, True),
    ],
)
async def test_a_settlement_says_so_only_when_the_runtime_cut_the_result(
    details: dict[str, Any] | None, published: bool
) -> None:
    """The model was given less than the Tool returned, and only the settlement can say so.

    The fact is the Runtime's metadata bool, read from the result before the durable entry strips
    its ``details``; no other key of ``details`` rides the event.
    """
    tool = _agent_tool()
    effects = _Effects(
        [_assistant(ToolCall("ok", "lookup", {"value": "x"})), _assistant(text="done")],
        tool_details=details,
    )
    events: list[AgentSessionEvent] = []
    runtime = _runtime(MemoryAgentSessionRepository[dict[str, Any]](), effects, tool, events=events)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="run-cut",
        content="question",
        plan=_plan(tool),
    )

    await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    (settlement,) = [event for event in events if event.kind == "tool_result_committed"]
    assert ("observed_truncated" in settlement.data) is published
    if published:
        assert settlement.data["observed_truncated"] is True
    assert "cached_from" not in settlement.data


@pytest.mark.asyncio
async def test_a_settlement_names_the_entry_of_the_session_its_result_was_committed_as() -> None:
    """A compaction's boundary is an entry, so what a record says of a result is judged by it."""
    tool = _agent_tool()
    effects = _Effects(
        [_assistant(ToolCall("ok", "lookup", {"value": "x"})), _assistant(text="done")]
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    events: list[AgentSessionEvent] = []
    runtime = _runtime(store, effects, tool, events=events)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="run-entry",
        content="question",
        plan=_plan(tool),
    )

    await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    (settlement,) = [event for event in events if event.kind == "tool_result_committed"]
    snapshot = await store.load(session_id)
    (result,) = [entry for entry in snapshot.entries if isinstance(entry, ToolResultMessageEntry)]
    assert settlement.data["entry_id"] == result.entry_id.value
    assert settlement.data["entry_sequence"] == result.sequence


@pytest.mark.asyncio
async def test_duplicate_provider_call_ids_fail_before_any_tool_executes() -> None:
    tool = _agent_tool()
    effects = _Effects(
        [
            _assistant(
                ToolCall("duplicate", "lookup", {"value": "one"}),
                ToolCall("duplicate", "lookup", {"value": "two"}),
            )
        ]
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="duplicate-calls",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationFailed)
    assert final.state.kind == "provider_invalid"
    assert effects.executed_sources == []
    snapshot = await store.load(session_id)
    assert not any(isinstance(entry, ToolResultMessageEntry) for entry in snapshot.entries)


@pytest.mark.asyncio
async def test_live_runtime_commits_exact_request_ordered_batch_host_delta_and_terminal() -> None:
    tool = _agent_tool()
    effects = _Effects(
        [
            _assistant(
                ToolCall("bad", "missing", {}),
                ToolCall("ok", "lookup", {"value": "x"}),
            ),
            _assistant(text="done"),
        ]
    )
    store = RecordingAgentSessionRepository[dict[str, Any]]()
    events: list[AgentSessionEvent] = []
    runtime = _runtime(store, effects, tool, events=events)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="run-1",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(
        session_id=session_id,
        operation_id=accepted.operation_id,
    )

    assert isinstance(final.state, OperationCompleted)
    snapshot = await store.load(session_id)
    assert [type(entry) for entry in snapshot.tree.ancestry()] == [
        UserMessageEntry,
        AssistantMessageEntry,
        ToolResultMessageEntry,
        ToolResultMessageEntry,
        AssistantMessageEntry,
    ]
    results = [entry for entry in snapshot.entries if isinstance(entry, ToolResultMessageEntry)]
    assert [entry.source_index for entry in results] == [0, 1]
    assert [entry.result.outcome for entry in results] == ["unknown_tool", "succeeded"]
    assert effects.executed_sources == [1]
    assert len(store.applied_host_deltas(session_id)) == 1
    assert all(event.commit_sequence is not None or event.ephemeral for event in events)
    assert not any(record.ref.kind == "request_snapshot" for record in snapshot.registers)
    assert not any(record.ref.kind == "tool_arguments" for record in snapshot.registers)


@pytest.mark.asyncio
async def test_settled_response_tool_batch_survives_restart_without_reexecution() -> None:
    class ProjectingEffects(_Effects):
        def __post_init__(self) -> None:
            super().__post_init__()
            self.requests: list[RequestSnapshot] = []

        async def assemble_request(
            self,
            context: RuntimeContext,
            *,
            compaction_declined: bool = False,
        ) -> AssembledRequest:
            del compaction_declined
            return AssembledRequest(
                RequestSnapshot.from_values(
                    operation_id=context.operation_id,
                    turn_number=getattr(context.state, "turn_count", 0) + 1,
                    plan_digest=context.meta.plan_digest,
                    model_role="query",
                    messages=project_session_messages(
                        context.snapshot.tree.ancestry(context.lane_id),
                        context.snapshot.active_projection,
                    ),
                    tools=[],
                    tool_choice="auto",
                    max_tokens=256,
                )
            )

        async def call_provider(
            self,
            context: RuntimeContext,
            request: RequestSnapshot,
            attempt_id: AttemptId,
            emit_ephemeral: Any,
        ) -> AssistantTurn:
            del context, attempt_id, emit_ephemeral
            self.requests.append(request)
            if not self.provider_turns:
                raise asyncio.CancelledError
            return self.provider_turns.pop(0)

    native_call = {
        "id": "fc-item-1",
        "type": "function_call",
        "status": "completed",
        "call_id": "call-1",
        "name": "lookup",
        "arguments": '{"value":"x"}',
    }
    fingerprint = ModelInvocationFingerprint("openai", "gpt-test", None, "response")
    first_turn = bind_provider_replay(
        AssistantTurn(
            text="",
            tool_calls=(ToolCall("call-1", "lookup", {"value": "x"}),),
            stop_reason="tool_use",
            usage_details={"input_tokens": 17, "output_tokens": 4},
            provider_state={"response_replay": {"v": 1, "items": [native_call]}},
        ),
        fingerprint,
    )
    tool = _agent_tool(replayable=False)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    first_effects = ProjectingEffects([first_turn])
    runtime = _runtime(store, first_effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="response-restart",
        content="question",
        plan=_plan(tool),
    )

    with pytest.raises(asyncio.CancelledError):
        await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    crashed = await runtime.restore(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(crashed.state, ProviderRequestPending)
    assert first_effects.executed_sources == [0]

    recovered_effects = ProjectingEffects([_assistant(text="done")])
    final = await _runtime(store, recovered_effects, tool).drive(
        session_id=session_id,
        operation_id=accepted.operation_id,
    )

    assert isinstance(final.state, OperationCompleted)
    assert recovered_effects.executed_sources == []
    assert len(recovered_effects.requests) == 1
    recovered_request = recovered_effects.requests[0]
    assert recovered_request.messages[1]["provider_state"] == first_turn.provider_state
    prepared = messages_for_model(recovered_request.messages, fingerprint)
    assert response_input(prepared) == [
        {"role": "user", "content": "question"},
        native_call,
        {
            "type": "function_call_output",
            "call_id": "call-1",
            "output": "result:x",
        },
    ]


@pytest.mark.asyncio
async def test_never_tool_crash_recovers_as_outcome_unknown_without_reexecution() -> None:
    tool = _agent_tool(replayable=False)
    first_effects = _Effects(
        [_assistant(ToolCall("c1", "lookup", {"value": "x"}))],
        crash_tool=True,
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, first_effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="never-crash",
        content="question",
        plan=_plan(tool),
    )
    with pytest.raises(__import__("asyncio").CancelledError):
        await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    crashed = await runtime.restore(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(crashed.state, ToolEffectPending)

    recovered_effects = _Effects([_assistant(text="done")])
    final = await _runtime(store, recovered_effects, tool).drive(
        session_id=session_id,
        operation_id=accepted.operation_id,
    )
    assert isinstance(final.state, OperationCompleted)
    assert recovered_effects.executed_sources == []
    results = [
        entry
        for entry in (await store.load(session_id)).entries
        if isinstance(entry, ToolResultMessageEntry)
    ]
    assert results[0].result.outcome == "outcome_unknown"


@pytest.mark.asyncio
async def test_replayable_tool_recovery_uses_fresh_attempt_and_settles_once() -> None:
    tool = _agent_tool(replayable=True)
    first_effects = _Effects(
        [_assistant(ToolCall("c1", "lookup", {"value": "x"}))],
        crash_tool=True,
    )
    store = RecordingAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, first_effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="replay-crash",
        content="question",
        plan=_plan(tool),
    )
    with pytest.raises(__import__("asyncio").CancelledError):
        await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    recovered_effects = _Effects([_assistant(text="done")])
    final = await _runtime(store, recovered_effects, tool).drive(
        session_id=session_id,
        operation_id=accepted.operation_id,
    )
    assert isinstance(final.state, OperationCompleted)
    assert first_effects.tool_attempts[0] != recovered_effects.tool_attempts[0]
    assert recovered_effects.executed_sources == [0]
    assert len(store.applied_host_deltas(session_id)) == 1


@pytest.mark.asyncio
async def test_provider_crash_reuses_exact_snapshot_with_fresh_attempt() -> None:
    tool = _agent_tool()
    first_effects = _Effects([_assistant(text="unused")], crash_provider=True)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, first_effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="provider-crash",
        content="question",
        plan=_plan(tool),
    )
    with pytest.raises(__import__("asyncio").CancelledError):
        await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    snapshot = await store.load(session_id)
    request = next(
        record.value for record in snapshot.registers if isinstance(record.value, RequestSnapshot)
    )

    recovered_effects = _Effects([_assistant(text="done")])
    final = await _runtime(store, recovered_effects, tool).drive(
        session_id=session_id,
        operation_id=accepted.operation_id,
    )
    assert isinstance(final.state, OperationCompleted)
    assert first_effects.provider_attempts[0] != recovered_effects.provider_attempts[0]
    assert request.messages == [{"content": "exact", "role": "user"}]


@pytest.mark.asyncio
async def test_steer_is_consumed_at_terminal_checkpoint_and_cancel_closes_batch() -> None:
    tool = _agent_tool()
    effects = _Effects([_assistant(text="first"), _assistant(text="after steer")])
    store = MemoryAgentSessionRepository[dict[str, Any]]()

    class Controls:
        issued = False
        acknowledged: tuple[str, ...] = ()

        async def poll(self, context: RuntimeContext):
            if isinstance(context.state, CompletionReady) and not self.issued:
                self.issued = True
                return (SteerCommand("s1", "correct this"),)
            return ()

        async def acknowledge(self, command_ids: tuple[str, ...]) -> bool:
            self.acknowledged = command_ids
            return True

    controls = Controls()
    runtime = _runtime(store, effects, tool, controls=controls)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="steer",
        content="question",
        plan=_plan(tool),
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assert any(
        isinstance(entry, ControlMessageEntry) for entry in (await store.load(session_id)).entries
    )
    assert controls.acknowledged == ("s1",)

    cancel_effects = _Effects(
        [_assistant(ToolCall("c1", "lookup", {"value": "x"}))],
        crash_tool=True,
    )
    second = await _runtime(store, cancel_effects, tool).accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="cancel",
        content="second",
        plan=_plan(tool),
    )
    with pytest.raises(__import__("asyncio").CancelledError):
        await _runtime(store, cancel_effects, tool).drive(
            session_id=session_id,
            operation_id=second.operation_id,
        )
    cancel_runtime = _runtime(store, _Effects([]), tool)
    await cancel_runtime.cancel(session_id=session_id, operation_id=second.operation_id)
    cancelled = await cancel_runtime.close(
        session_id=session_id,
        operation_id=second.operation_id,
    )
    assert isinstance(cancelled.state, OperationCancelled)


@pytest.mark.asyncio
async def test_follow_up_is_bounded_unaccepted_fifo_and_compaction_is_automatic() -> None:
    tool = _agent_tool()
    effects = _Effects([_assistant(text="done")], compaction_required=True)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="compact",
        content="question",
        plan=_plan(tool),
    )
    await runtime.follow_up(
        session_id=session_id,
        lane_id=LaneId.main(),
        input_id="f1",
        idempotency_key="next",
        content="later",
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    snapshot = await store.load(session_id)
    pending = next(
        record.value for record in snapshot.registers if record.ref.kind == "pending_input"
    )
    assert pending.items[0].content == "later"  # type: ignore[union-attr]
    assert any(entry.entry_type == "compaction" for entry in snapshot.entries)
    assert snapshot.active_projection is not None
    assert any(record.ref.kind == "context_projection" for record in snapshot.registers)

    accepted_follow_up = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="next",
        content="later",
        plan=_plan(tool),
    )
    assert accepted_follow_up.created
    accepted_snapshot = await store.load(session_id)
    assert not any(record.ref.kind == "pending_input" for record in accepted_snapshot.registers)


@pytest.mark.asyncio
async def test_runtime_event_sink_failure_is_observe_only() -> None:
    tool = _agent_tool()
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    effects = _Effects([_assistant(text="done")])

    async def broken(_event: AgentSessionEvent) -> None:
        raise RuntimeError("telemetry unavailable")

    runtime = AgentSessionRuntime(
        repository=store,
        effects=effects,
        tools=[tool],
        fencing_epoch=1,
        holder="run",
        event_sink=broken,
    )
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="broken-events",
        content="question",
        plan=_plan(tool),
    )
    final = await runtime.drive(
        session_id=session_id,
        operation_id=accepted.operation_id,
    )
    assert isinstance(final.state, OperationCompleted)


def _payload_holds_unrepresentable_text(transaction: SessionTransaction[Any]) -> bool:
    payloads = [entry.canonical_payload() for entry in transaction.entries]
    payloads.extend(
        write.value.canonical_payload()
        for write in transaction.register_writes
        if isinstance(write, SetRegister)
    )
    return any(has_unrepresentable_text(payload) for payload in payloads)


class _RefusingStore(MemoryAgentSessionRepository[dict[str, Any]]):
    """Memory Session Store that refuses what PostgreSQL cannot represent."""

    async def transact(
        self,
        *,
        session_id: SessionId,
        fencing_epoch: int,
        transaction: SessionTransaction[Any],
    ) -> TransactionOutcome:
        if _payload_holds_unrepresentable_text(transaction):
            raise UnrepresentablePayloadError(
                "Session Register holds a character PostgreSQL cannot store."
            )
        return await super().transact(
            session_id=session_id,
            fencing_epoch=fencing_epoch,
            transaction=transaction,
        )


@pytest.mark.asyncio
async def test_runtime_invariant_faults_session_and_rejects_new_work() -> None:
    from dlightrag.engine.agent.session.operation import OperationFailed
    from dlightrag.engine.agent.session.runtime import AgentSessionRuntimeError

    tool = _agent_tool()

    class BrokenEffects(_Effects):
        async def assemble_request(
            self, context: RuntimeContext, *, compaction_declined: bool = False
        ) -> AssembledRequest:
            return AssembledRequest(
                RequestSnapshot.from_values(
                    operation_id=context.operation_id,
                    turn_number=1,
                    plan_digest="f" * 64,
                    model_role="query",
                    messages=[],
                    tools=[],
                    tool_choice="auto",
                    max_tokens=10,
                )
            )

    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, BrokenEffects([]), tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="fault",
        content="question",
        plan=_plan(tool),
    )
    final = await runtime.drive(
        session_id=session_id,
        operation_id=accepted.operation_id,
    )
    assert isinstance(final.state, OperationFailed)
    assert final.state.kind == "runtime_fault"
    assert any(
        record.ref.kind == "session_fault" for record in (await store.load(session_id)).registers
    )
    with pytest.raises(AgentSessionRuntimeError, match="faulted"):
        await runtime.accept(
            session_id=session_id,
            lane_id=LaneId.main(),
            idempotency_key="after-fault",
            content="new",
            plan=_plan(tool),
        )


@pytest.mark.asyncio
async def test_recovery_contract_change_is_source_index_synthetic_result() -> None:
    original = _agent_tool(replayable=True)
    first_effects = _Effects(
        [_assistant(ToolCall("c1", "lookup", {"value": "x"}))],
        crash_tool=True,
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    first = _runtime(store, first_effects, original)
    session_id = SessionId.new()
    accepted = await first.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="contract-change",
        content="question",
        plan=_plan(original),
    )
    with pytest.raises(__import__("asyncio").CancelledError):
        await first.drive(session_id=session_id, operation_id=accepted.operation_id)

    changed = AgentTool(
        name="lookup",
        description="lookup",
        input_model=_Args,
        execute=_tool,
        replay_policy="replayable",
        contract_version=original.contract_version + 1,
    )
    recovered_effects = _Effects([_assistant(text="done")])
    final = await _runtime(store, recovered_effects, changed).drive(
        session_id=session_id,
        operation_id=accepted.operation_id,
    )
    assert isinstance(final.state, OperationCompleted)
    result = next(
        entry
        for entry in (await store.load(session_id)).entries
        if isinstance(entry, ToolResultMessageEntry)
    )
    assert result.result.outcome == "tool_contract_changed"
    assert recovered_effects.executed_sources == []


@pytest.mark.asyncio
async def test_steer_while_cancelling_is_rejected_without_faulting_session() -> None:
    tool = _agent_tool()
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, _Effects([]), tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="cancel-steer",
        content="question",
        plan=_plan(tool),
    )
    await runtime.cancel(session_id=session_id, operation_id=accepted.operation_id)
    cancelling = await runtime.restore(
        session_id=session_id,
        operation_id=accepted.operation_id,
    )
    assert isinstance(cancelling.state, Cancelling)
    with pytest.raises(OperationConflictError, match="cancelling"):
        await runtime.steer(
            session_id=session_id,
            operation_id=accepted.operation_id,
            control_id="late-steer",
            content="change direction",
        )
    final = await runtime.close(
        session_id=session_id,
        operation_id=accepted.operation_id,
    )
    assert isinstance(final.state, OperationCancelled)
    assert not any(
        record.ref.kind == "session_fault" for record in (await store.load(session_id)).registers
    )


@pytest.mark.asyncio
async def test_compaction_retries_exactly_the_plan_attempt_limit() -> None:
    tool = _agent_tool()

    class FailedCompaction(_Effects):
        def __post_init__(self) -> None:
            super().__post_init__()
            self.compaction_attempts: list[int] = []

        async def compact(self, context: RuntimeContext, attempt: int) -> Any:
            del context
            self.compaction_attempts.append(attempt)
            raise RuntimeError("summary invalid")

    effects = FailedCompaction([_assistant(text="unreachable")], compaction_required=True)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    plan = replace(_plan(tool), compaction_attempt_limit=3)
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="compact-limit",
        content="question",
        plan=plan,
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationFailed)
    assert final.state.kind == "compaction_failed"
    assert effects.compaction_attempts == [1, 2, 3]


@pytest.mark.asyncio
async def test_a_compaction_the_host_ended_with_its_own_outcome_is_not_retried() -> None:
    tool = _agent_tool()

    class HostEndsIt(_Effects):
        def __post_init__(self) -> None:
            super().__post_init__()
            self.compaction_attempts: list[int] = []

        async def compact(self, context: RuntimeContext, attempt: int) -> Any:
            del context
            self.compaction_attempts.append(attempt)
            raise OperationEffectFailed("context_overflow", "the Host's own outcome")

    effects = HostEndsIt([_assistant(text="unreachable")], compaction_required=True)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="compact-host-outcome",
        content="question",
        plan=replace(_plan(tool), compaction_attempt_limit=3),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationFailed)
    assert (final.state.kind, final.state.detail) == ("context_overflow", "the Host's own outcome")
    assert effects.compaction_attempts == [1]
    assert not any(
        record.ref.kind == "session_fault" for record in (await store.load(session_id)).registers
    )


@pytest.mark.asyncio
async def test_provider_retry_exhaustion_yields_to_owning_durable_run() -> None:
    tool = _agent_tool()

    class UnavailableProvider(_Effects):
        async def call_provider(
            self,
            context: RuntimeContext,
            request: RequestSnapshot,
            attempt_id: AttemptId,
            emit_ephemeral: Any,
        ) -> AssistantTurn:
            del context, request, emit_ephemeral
            self.provider_attempts.append(attempt_id)
            raise ProviderAttemptFailed("provider unavailable", retryable=True)

    effects = UnavailableProvider([])
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = AgentSessionRuntime(
        repository=store,
        effects=effects,
        tools=[tool],
        fencing_epoch=1,
        holder="run",
        provider_attempt_limit=2,
    )
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="provider-exhausted",
        content="question",
        plan=replace(_plan(tool), provider_attempt_limit=2),
    )
    with pytest.raises(ProviderUnavailableError):
        await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    interrupted = await runtime.restore(
        session_id=session_id,
        operation_id=accepted.operation_id,
    )
    assert isinstance(interrupted.state, ProviderRequestPending)
    assert interrupted.state.provider_attempts == 2
    assert len(effects.provider_attempts) == 2
    assert not any(
        record.ref.kind == "session_fault" for record in (await store.load(session_id)).registers
    )

    runtime._effects = _Effects([_assistant(text="recovered")])
    recovered = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(recovered.state, OperationCompleted)


@pytest.mark.asyncio
async def test_steer_inbox_limit_and_invalid_arguments_are_typed() -> None:
    tool = _agent_tool()
    effects = _Effects(
        [
            _assistant(ToolCall("invalid", "lookup", {"other": "x"})),
            _assistant(text="done"),
        ]
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="steer-full",
        content="question",
        plan=replace(_plan(tool), max_pending_steers=1),
    )
    await runtime.steer(
        session_id=session_id,
        operation_id=accepted.operation_id,
        control_id="first",
        content="first steer",
    )
    with pytest.raises(OperationConflictError, match="inbox is full"):
        await runtime.steer(
            session_id=session_id,
            operation_id=accepted.operation_id,
            control_id="second",
            content="second steer",
        )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    result = next(
        entry
        for entry in (await store.load(session_id)).entries
        if isinstance(entry, ToolResultMessageEntry)
    )
    assert result.result.outcome == "invalid_arguments"
    assert effects.executed_sources == []


@pytest.mark.asyncio
async def test_plan_denied_tool_is_synthetic_even_when_runtime_can_resolve_it() -> None:
    allowed = _agent_tool()
    denied = AgentTool(
        name="restricted",
        description="restricted",
        input_model=_Args,
        execute=_tool,
    )
    effects = _Effects(
        [
            _assistant(ToolCall("denied", "restricted", {"value": "x"})),
            _assistant(text="done"),
        ]
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = AgentSessionRuntime(
        repository=store,
        effects=effects,
        tools=[allowed, denied],
        fencing_epoch=1,
        holder="run",
    )
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="plan-denied",
        content="question",
        plan=_plan(allowed),
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    result = next(
        entry
        for entry in (await store.load(session_id)).entries
        if isinstance(entry, ToolResultMessageEntry)
    )
    assert result.result.outcome == "plan_denied"
    assert effects.executed_sources == []


@pytest.mark.asyncio
async def test_length_stopped_tool_call_is_never_executed() -> None:
    tool = _agent_tool()
    effects = _Effects(
        [
            _assistant(
                ToolCall("truncated", "lookup", {"value": "x"}),
                stop="length",
            ),
            _assistant(text="done"),
        ]
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="truncated",
        content="question",
        plan=_plan(tool),
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    result = next(
        entry
        for entry in (await store.load(session_id)).entries
        if isinstance(entry, ToolResultMessageEntry)
    )
    assert result.result.outcome == "truncated_arguments"
    assert effects.executed_sources == []


class _CountingSnapshotRepository(MemoryAgentSessionRepository[dict[str, Any]]):
    def __init__(self) -> None:
        super().__init__()
        self.load_calls = 0
        self.refresh_calls = 0
        self.decoded_rows = 0
        self.refresh_allocations = 0
        self.loaded_snapshots: list[AgentSessionSnapshot] = []

    async def load(self, session_id: SessionId) -> AgentSessionSnapshot:
        self.load_calls += 1
        snapshot = await super().load(session_id)
        self.decoded_rows += len(snapshot.entries)
        self.loaded_snapshots.append(snapshot)
        return snapshot

    async def refresh(
        self,
        session_id: SessionId,
        *,
        previous: AgentSessionSnapshot,
    ) -> AgentSessionSnapshot:
        self.refresh_calls += 1
        snapshot = await super().refresh(session_id, previous=previous)
        self.refresh_allocations += int(snapshot is not previous)
        self.decoded_rows += snapshot.last_entry_sequence - previous.last_entry_sequence
        return snapshot

    async def authoritative(self, session_id: SessionId) -> AgentSessionSnapshot:
        return await super().load(session_id)


async def _seed_counted_history(
    repository: _CountingSnapshotRepository,
    session_id: SessionId,
    *,
    count: int,
) -> None:
    entries: list[UserMessageEntry] = []
    parent: EntryId | None = None
    for index in range(count):
        entry = UserMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=datetime.now(UTC),
            parent_entry_id=parent,
            content=f"seed history {index}",
        )
        entries.append(entry)
        parent = entry.entry_id
    assert parent is not None
    head = LaneHead(LaneId.main(), parent)
    lane = LaneState(LaneId.main())
    await repository.transact(
        session_id=session_id,
        fencing_epoch=1,
        transaction=SessionTransaction.from_parts(
            entries=entries,
            register_writes=[SetRegister(head), SetRegister(lane)],
            expectations=[
                RegisterExpectation(head.ref, None),
                RegisterExpectation(lane.ref, None),
            ],
        ),
    )


async def test_seeded_runtime_first_accept_refreshes_lane_fork_from_canonical_boundary() -> None:
    from dlightrag.engine.agent.run.lanes import ensure_session_lane

    tool = _agent_tool()
    repository = _CountingSnapshotRepository()
    session_id = SessionId.new()
    await _seed_counted_history(repository, session_id, count=2)
    canonical = await repository.load(session_id)
    lane_id = LaneId.new()
    await ensure_session_lane(
        repository=repository,
        snapshot=canonical,
        fencing_epoch=1,
        session_id=session_id,
        lane_id=lane_id,
        source_lane_id=LaneId.main(),
    )
    startup = await repository.refresh(session_id, previous=canonical)
    runtime = AgentSessionRuntime(
        repository=repository,
        effects=_Effects([]),
        tools=[tool],
        fencing_epoch=1,
        holder="run",
        initial_snapshot=AgentSessionSnapshotSeed(
            repository=repository,
            session_id=session_id,
            snapshot=startup,
        ),
    )

    assert runtime._snapshots[session_id].tree.lane(lane_id).lane_id == lane_id  # pyright: ignore[reportPrivateUsage]
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=lane_id,
        idempotency_key="seeded-fork",
        content="branch question",
        plan=_plan(tool),
    )

    assert accepted.created is True
    assert repository.load_calls == 1
    assert repository.refresh_calls == 2
    assert repository.decoded_rows == 2


async def test_seeded_runtime_observes_two_concurrent_deltas_without_prefix_redecode() -> None:
    tool = _agent_tool()
    repository = _CountingSnapshotRepository()
    session_id = SessionId.new()
    await _seed_counted_history(repository, session_id, count=1000)
    canonical = await repository.load(session_id)

    async def append_external(
        previous: AgentSessionSnapshot,
        content: str,
    ) -> UserMessageEntry:
        lane = previous.tree.lane()
        entry = UserMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=datetime.now(UTC),
            parent_entry_id=lane.head_entry_id,
            content=content,
        )
        await repository.transact(
            session_id=session_id,
            fencing_epoch=1,
            transaction=SessionTransaction.from_parts(
                entries=[entry],
                register_writes=[SetRegister(LaneHead(LaneId.main(), entry.entry_id))],
                expectations=[RegisterExpectation(lane.head.ref, lane.head.sequence)],
            ),
        )
        return entry

    first = await append_external(canonical, "between canonical and startup refresh")
    startup = await repository.refresh(session_id, previous=canonical)
    second = await append_external(startup, "between startup refresh and accept")
    runtime = AgentSessionRuntime(
        repository=repository,
        effects=_Effects([]),
        tools=[tool],
        fencing_epoch=1,
        holder="run",
        initial_snapshot=AgentSessionSnapshotSeed(repository, session_id, startup),
    )
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="concurrent-deltas",
        content="current question",
        plan=_plan(tool),
    )
    boundary = runtime._snapshots[session_id]  # pyright: ignore[reportPrivateUsage]

    assert boundary.entries[1000].entry_id == first.entry_id
    assert boundary.entries[1001].entry_id == second.entry_id
    assert boundary.entries[-1].parent_entry_id == second.entry_id
    assert accepted.cursor.last_entry_sequence == 1003
    assert repository.load_calls == 1
    assert repository.refresh_calls == 2
    assert repository.decoded_rows == 1002
    assert all(boundary.entries[index] is canonical.entries[index] for index in range(1000))


class _MalformedSeedRefreshRepository(_CountingSnapshotRepository):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode

    async def refresh(
        self,
        session_id: SessionId,
        *,
        previous: AgentSessionSnapshot,
    ) -> AgentSessionSnapshot:
        self.refresh_calls += 1
        if self.mode == "failed":
            raise RuntimeError("seed refresh failed")
        if self.mode == "regressed":
            return AgentSessionSnapshot(session_id, 0, 0, ())
        if self.mode == "wrong-session":
            return replace(previous, session_id=SessionId.new())
        if self.mode == "changed-without-commit":
            return replace(previous, registers=())
        raise AssertionError(self.mode)


@pytest.mark.parametrize(
    ("mode", "error", "message"),
    [
        ("failed", RuntimeError, "seed refresh failed"),
        ("regressed", ValueError, "cursor regressed"),
        ("wrong-session", ValueError, "another Session"),
        ("changed-without-commit", ValueError, "without commit advancement"),
    ],
)
async def test_seeded_runtime_rejects_non_authoritative_first_refresh(
    mode: str,
    error: type[Exception],
    message: str,
) -> None:
    tool = _agent_tool()
    repository = _MalformedSeedRefreshRepository(mode)
    session_id = SessionId.new()
    await _seed_counted_history(repository, session_id, count=1)
    seed = await repository.load(session_id)
    repository.load_calls = 0
    runtime = AgentSessionRuntime(
        repository=repository,
        effects=_Effects([]),
        tools=[tool],
        fencing_epoch=1,
        holder="run",
        initial_snapshot=AgentSessionSnapshotSeed(repository, session_id, seed),
    )

    with pytest.raises(error, match=message):
        await runtime.accept(
            session_id=session_id,
            lane_id=LaneId.main(),
            idempotency_key=f"malformed-{mode}",
            content="must not be accepted",
            plan=_plan(tool),
        )

    assert session_id not in runtime._snapshots  # pyright: ignore[reportPrivateUsage]
    assert repository.load_calls == 0
    assert repository.refresh_calls == 1
    assert (await repository.authoritative(session_id)).commit_sequence == seed.commit_sequence


async def test_runtime_seed_validates_repository_and_session_identity() -> None:
    tool = _agent_tool()
    repository = _CountingSnapshotRepository()
    other_repository = _CountingSnapshotRepository()
    session_id = SessionId.new()
    snapshot = await repository.load(session_id)

    with pytest.raises(ValueError, match="another Session"):
        AgentSessionSnapshotSeed(repository, SessionId.new(), snapshot)
    with pytest.raises(ValueError, match="another repository"):
        AgentSessionRuntime(
            repository=other_repository,
            effects=_Effects([]),
            tools=[tool],
            fencing_epoch=1,
            holder="run",
            initial_snapshot=AgentSessionSnapshotSeed(repository, session_id, snapshot),
        )


async def test_runtime_cache_decodes_thousand_entry_history_once_across_many_register_actions() -> (
    None
):
    tool = _agent_tool()
    session_id = SessionId.new()
    repository = _CountingSnapshotRepository()
    entries: list[UserMessageEntry] = []
    parent: EntryId | None = None
    for index in range(1000):
        entry = UserMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=datetime.now(UTC),
            parent_entry_id=parent,
            content=f"history {index}",
        )
        entries.append(entry)
        parent = entry.entry_id
    assert parent is not None
    head = LaneHead(LaneId.main(), parent)
    lane = LaneState(LaneId.main())
    await repository.transact(
        session_id=session_id,
        fencing_epoch=1,
        transaction=SessionTransaction.from_parts(
            entries=entries,
            register_writes=[SetRegister(head), SetRegister(lane)],
            expectations=[
                RegisterExpectation(head.ref, None),
                RegisterExpectation(lane.ref, None),
            ],
        ),
    )

    class UnavailableHistory(_Effects):
        async def call_provider(
            self,
            context: RuntimeContext,
            request: RequestSnapshot,
            attempt_id: AttemptId,
            emit_ephemeral: Any,
        ) -> AssistantTurn:
            del context, request, attempt_id, emit_ephemeral
            raise ProviderAttemptFailed("provider unavailable", retryable=True)

    attempts = 50
    runtime = AgentSessionRuntime(
        repository=repository,
        effects=UnavailableHistory([]),
        tools=[tool],
        fencing_epoch=1,
        holder="run",
        provider_attempt_limit=attempts,
        provider_retry_backoff_seconds=0.0,
    )
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="long-history",
        content="new question",
        plan=replace(_plan(tool), provider_attempt_limit=attempts),
    )
    with pytest.raises(ProviderUnavailableError):
        await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    final = await runtime.restore(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, ProviderRequestPending)
    assert repository.load_calls == 1
    # One refresh on drive() entry plus the explicit final restore(); locally projected
    # commits inside drive() eliminate the 100 redundant per-attempt refreshes.
    assert repository.refresh_calls == 2
    assert repository.decoded_rows == 1000
    assert repository.refresh_allocations == 0
    initial = repository.loaded_snapshots[0]
    assert all(
        final.context.snapshot.entries[index] is initial.entries[index] for index in range(1000)
    )
    assert final.context.snapshot.entries[1000].sequence == 1001
    assert any(record.ref.kind == "request_snapshot" for record in final.context.snapshot.registers)
    authoritative = await repository.authoritative(session_id)
    assert final.context.snapshot.entries == authoritative.entries
    assert final.context.snapshot.registers == authoritative.registers

    # The former full-load callback would have decoded all 1,001 rows per refresh.
    legacy_decoded_rows = 1000 + repository.refresh_calls * 1001
    assert legacy_decoded_rows == 3_002


async def test_acceptance_cursors_bound_three_linked_operations_without_history_reloads() -> None:
    tool = _agent_tool()
    session_id = SessionId.new()
    repository = _CountingSnapshotRepository()
    entries: list[UserMessageEntry] = []
    parent: EntryId | None = None
    for index in range(1000):
        entry = UserMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=datetime.now(UTC),
            parent_entry_id=parent,
            content=f"history {index}",
        )
        entries.append(entry)
        parent = entry.entry_id
    assert parent is not None
    head = LaneHead(LaneId.main(), parent)
    lane = LaneState(LaneId.main())
    await repository.transact(
        session_id=session_id,
        fencing_epoch=1,
        transaction=SessionTransaction.from_parts(
            entries=entries,
            register_writes=[SetRegister(head), SetRegister(lane)],
            expectations=[
                RegisterExpectation(head.ref, None),
                RegisterExpectation(lane.ref, None),
            ],
        ),
    )
    expected_usage = [
        {"input_tokens": 3, "output_tokens": 1},
        {"input_tokens": 5, "output_tokens": 2},
        {"input_tokens": 7, "output_tokens": 3},
    ]
    effects = _Effects(
        [
            AssistantTurn(
                text=f"answer {index}",
                tool_calls=(),
                stop_reason="stop",
                usage_details=usage,
            )
            for index, usage in enumerate(expected_usage)
        ]
    )
    runtime = _runtime(repository, effects, tool)
    floors: list[int] = []
    final_entry_counts: list[int] = []
    observed_usage: list[dict[str, int]] = []
    final = None

    for index in range(3):
        accepted = await runtime.accept(
            session_id=session_id,
            lane_id=LaneId.main(),
            idempotency_key=f"linked-{index}",
            content=f"question {index}",
            plan=_plan(tool),
        )
        floor = accepted.cursor.last_entry_sequence
        floors.append(floor)
        loads_before_drive = repository.load_calls
        final = await runtime.drive(
            session_id=session_id,
            operation_id=accepted.operation_id,
        )
        assert isinstance(final.state, OperationCompleted)
        assert repository.load_calls == loads_before_drive
        final_entry_counts.append(len(final.context.snapshot.entries))
        usage: dict[str, int] = {}
        for entry in final.context.snapshot.entries:
            if entry.sequence <= floor or not isinstance(entry, AssistantMessageEntry):
                continue
            for key, value in (entry.usage or {}).items():
                usage[key] = usage.get(key, 0) + value
        observed_usage.append(usage)

    assert final is not None
    replayed = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="linked-0",
        content="question 0",
        plan=_plan(tool),
    )

    assert replayed.created is False
    assert replayed.cursor == final.context.snapshot.cursor
    assert floors == [1001, 1003, 1005]
    assert final_entry_counts == [1002, 1004, 1006]
    assert observed_usage == expected_usage
    assert repository.load_calls == 1
    # 1 refresh per subsequent accept() (2 + 1 replay) + 1 refresh on each drive() entry (3);
    # locally projected commits eliminate the 12 redundant intra-drive refreshes.
    assert repository.refresh_calls == 6
    assert repository.decoded_rows == 1000
    assert repository.refresh_allocations == 0
    initial = repository.loaded_snapshots[0]
    assert all(
        final.context.snapshot.entries[index] is initial.entries[index] for index in range(1000)
    )

    # The replaced executor boundary performed two full loads per operation.
    assert sum(floors) + sum(final_entry_counts) == 6021


class _RefreshFailureRepository(_CountingSnapshotRepository):
    fail_refresh = False

    async def refresh(
        self,
        session_id: SessionId,
        *,
        previous: AgentSessionSnapshot,
    ) -> AgentSessionSnapshot:
        if self.fail_refresh:
            self.refresh_calls += 1
            raise RuntimeError("refresh failed")
        return await super().refresh(session_id, previous=previous)


async def test_idempotent_accept_refresh_failure_does_not_return_stale_cursor() -> None:
    tool = _agent_tool()
    repository = _RefreshFailureRepository()
    runtime = _runtime(repository, _Effects([]), tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="refresh-boundary",
        content="question",
        plan=_plan(tool),
    )
    assert accepted.cursor.last_entry_sequence == 1
    repository.fail_refresh = True

    with pytest.raises(RuntimeError, match="refresh failed"):
        await runtime.accept(
            session_id=session_id,
            lane_id=LaneId.main(),
            idempotency_key="refresh-boundary",
            content="question",
            plan=_plan(tool),
        )

    assert session_id not in runtime._snapshots  # pyright: ignore[reportPrivateUsage]
    assert repository.load_calls == 1
    assert repository.refresh_calls == 1


class _ForcedOutcomeRepository(MemoryAgentSessionRepository[dict[str, Any]]):
    forced: str | None = None

    async def transact(self, **kwargs: Any):
        if self.forced == "conflict":
            return RegisterConflict(RegisterRef("operation_state", "forced"), 1, 2)
        if self.forced == "lease":
            return TransactionLeaseLost()
        return await super().transact(**kwargs)


async def test_acceptance_conflict_does_not_publish_a_cursor() -> None:
    tool = _agent_tool()
    repository = _ForcedOutcomeRepository()
    runtime = _runtime(repository, _Effects([_assistant(text="done")]), tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="accepted",
        content="question",
        plan=_plan(tool),
    )
    await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    repository.forced = "conflict"

    with pytest.raises(OperationConflictError):
        await runtime.accept(
            session_id=session_id,
            lane_id=LaneId.main(),
            idempotency_key="conflicted",
            content="another question",
            plan=_plan(tool),
        )

    assert session_id not in runtime._snapshots  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("forced", "error"),
    [("conflict", OperationConflictError), ("lease", SessionLeaseLostError)],
)
async def test_conflict_or_lease_loss_invalidates_without_speculative_cache_publish(
    forced: str,
    error: type[Exception],
) -> None:
    tool = _agent_tool()
    repository = _ForcedOutcomeRepository()
    runtime = _runtime(repository, _Effects([]), tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key=f"forced-{forced}",
        content="question",
        plan=_plan(tool),
    )
    cached = runtime._snapshots[session_id]  # pyright: ignore[reportPrivateUsage]
    repository.forced = forced

    with pytest.raises(error):
        await runtime.steer(
            session_id=session_id,
            operation_id=accepted.operation_id,
            control_id="not-committed",
            content="speculative",
        )

    assert session_id not in runtime._snapshots  # pyright: ignore[reportPrivateUsage]
    durable = await repository.load(session_id)
    state_record = next(
        record for record in durable.registers if record.ref.kind == "operation_state"
    )
    assert isinstance(state_record.value, OperationStateRegister)
    assert getattr(state_record.value.state, "steers", ()) == ()
    assert durable.commit_sequence == cached.commit_sequence


class _SlowTransactionRepository(MemoryAgentSessionRepository[dict[str, Any]]):
    slow = False
    active_transactions = 0
    max_active_transactions = 0

    async def transact(self, **kwargs: Any):
        if not self.slow:
            return await super().transact(**kwargs)
        self.active_transactions += 1
        self.max_active_transactions = max(
            self.max_active_transactions,
            self.active_transactions,
        )
        try:
            await asyncio.sleep(0.01)
            return await super().transact(**kwargs)
        finally:
            self.active_transactions -= 1


async def test_concurrent_controls_are_serialized_without_cache_regression() -> None:
    tool = _agent_tool()
    repository = _SlowTransactionRepository()
    runtime = _runtime(repository, _Effects([]), tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="concurrent-controls",
        content="question",
        plan=_plan(tool),
    )
    repository.slow = True

    await asyncio.gather(
        runtime.steer(
            session_id=session_id,
            operation_id=accepted.operation_id,
            control_id="control-a",
            content="a",
        ),
        runtime.steer(
            session_id=session_id,
            operation_id=accepted.operation_id,
            control_id="control-b",
            content="b",
        ),
    )

    view = await runtime.restore(session_id=session_id, operation_id=accepted.operation_id)
    authoritative = await repository.load(session_id)
    assert repository.max_active_transactions == 1
    assert {steer.control_id for steer in getattr(view.state, "steers", ())} == {
        "control-a",
        "control-b",
    }
    assert view.context.snapshot.commit_sequence == authoritative.commit_sequence
    assert view.context.snapshot.registers == authoritative.registers


@pytest.mark.asyncio
async def test_truncated_empty_turn_recovers_instead_of_completing_with_nothing() -> None:
    """A turn cut off before any text or tool call is not an answer."""
    tool = _agent_tool()
    effects = _Effects([_assistant(text="", stop="length"), _assistant(text="done")])
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="truncated-empty",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationCompleted)
    snapshot = await store.load(session_id)
    # The truncated turn stays in the transcript, recovery is recorded, and the
    # operation completes on the re-asked turn rather than on nothing.
    assert [type(entry) for entry in snapshot.tree.ancestry()] == [
        UserMessageEntry,
        AssistantMessageEntry,
        CompactionEntry,
        AssistantMessageEntry,
    ]
    assert snapshot.tree.ancestry()[-1].content == "done"  # type: ignore[union-attr]


class _PoisonToolEffects(_Effects):
    """Effects whose Tool returns text PostgreSQL cannot keep."""

    async def execute_tool(
        self,
        context: RuntimeContext,
        item: Any,
        arguments: Mapping[str, Any],
        attempt_id: AttemptId,
        emit_ephemeral: Any,
        in_source_order: SourceOrder,
    ) -> ToolEffectResult[dict[str, Any]]:
        execution = await super().execute_tool(
            context, item, arguments, attempt_id, emit_ephemeral, in_source_order
        )
        return replace(
            execution,
            result=ToolResultEntry.text(
                tool_name=item.tool_name,
                call_id=item.call_id,
                outcome="succeeded",
                text="poison\x00passage",
            ),
        )


class _PoisonSnapshotEffects(_Effects):
    """Effects whose provider request holds a character PostgreSQL rejects."""

    async def assemble_request(
        self, context: RuntimeContext, *, compaction_declined: bool = False
    ) -> AssembledRequest | CompactionRequired:
        return AssembledRequest(
            RequestSnapshot.from_values(
                operation_id=context.operation_id,
                turn_number=1,
                plan_digest=context.meta.plan_digest,
                model_role="query",
                messages=[{"role": "user", "content": "poison\x00context"}],
                tools=[],
                tool_choice="auto",
                max_tokens=256,
            )
        )


@pytest.mark.asyncio
async def test_unrepresentable_tool_result_settles_a_synthetic_failure_and_continues() -> None:
    """A Tool result no store can keep must not end the Run."""
    tool = _agent_tool()
    effects = _PoisonToolEffects(
        [
            _assistant(ToolCall("c1", "lookup", {"value": "x"})),
            _assistant(text="done"),
        ]
    )
    store = _RefusingStore()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="unrepresentable-tool",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationCompleted)
    snapshot = await store.load(session_id)
    results = [entry for entry in snapshot.entries if isinstance(entry, ToolResultMessageEntry)]
    assert [entry.result.outcome for entry in results] == ["failed"]
    assert "durable store cannot keep" in tool_content_text(results[0].result.parts)
    assert not any(record.ref.kind == "session_fault" for record in snapshot.registers)


@pytest.mark.asyncio
async def test_unrepresentable_request_snapshot_fails_the_operation_but_not_the_session() -> None:
    """A refused payload describes the value: the Session keeps accepting work."""
    tool = _agent_tool()
    store = _RefusingStore()
    runtime = _runtime(store, _PoisonSnapshotEffects([]), tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="unrepresentable-snapshot",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationFailed)
    assert final.state.kind == "payload_unrepresentable"
    snapshot = await store.load(session_id)
    assert not any(record.ref.kind == "session_fault" for record in snapshot.registers)
    resumed = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="after-unrepresentable-payload",
        content="new question",
        plan=_plan(tool),
    )
    assert resumed.operation_id is not None


def test_a_declined_turn_never_asks_for_the_same_compaction_again() -> None:
    """The latch that keeps the decline from spinning.

    The Runtime refuses to ask twice in one turn; without that, an over-trigger turn
    whose projection cannot advance reassembles, declines, and reassembles without ever
    reaching the provider — a worse outcome than the failure it replaced.
    """
    from dlightrag.engine.agent.session.ids import OperationId
    from dlightrag.engine.agent.session.interpreter import (
        AssembleProviderRequest,
        next_action,
    )
    from dlightrag.engine.agent.session.operation import ReadyForProvider

    declined = next_action(
        ReadyForProvider(OperationId.new(), turn_count=3, compaction_declined=True)
    )
    fresh = next_action(ReadyForProvider(OperationId.new(), turn_count=3))

    assert isinstance(declined, AssembleProviderRequest)
    assert declined.compaction_declined is True
    assert declined.turn_number == 4
    assert isinstance(fresh, AssembleProviderRequest)
    assert fresh.compaction_declined is False


@pytest.mark.asyncio
async def test_a_declined_compaction_continues_the_run_instead_of_failing_it() -> None:
    """A projection that cannot advance is not a Run failure.

    Measured live before this contract existed: a Run whose retained tail was one
    oversized exchange reassembled over the trigger, asked to compact again, found no
    complete exchange outside the projection, and died as `compaction_failed` — after
    three attempts, each of which could not have helped, with its request inside the
    hard input limit the whole time.
    """
    from dlightrag.engine.agent.session.entries import CompactionEntry
    from dlightrag.engine.agent.session.runtime import CompactionResult

    tool = _agent_tool()

    class DecliningCompaction(_Effects):
        def __post_init__(self) -> None:
            super().__post_init__()
            self.compaction_attempts: list[int] = []
            self.declined_assemblies = 0

        async def assemble_request(
            self, context: RuntimeContext, *, compaction_declined: bool = False
        ) -> AssembledRequest | CompactionRequired:
            if compaction_declined:
                self.declined_assemblies += 1
                # The Run proceeds only if THIS state's flag reaches the effect.
                return AssembledRequest(
                    RequestSnapshot.from_values(
                        operation_id=context.operation_id,
                        turn_number=getattr(context.state, "turn_count", 0) + 1,
                        plan_digest=context.meta.plan_digest,
                        model_role="query",
                        messages=[{"role": "user", "content": "exact"}],
                        tools=[],
                        tool_choice="auto",
                        max_tokens=256,
                    )
                )
            return CompactionRequired()

        async def compact(self, context: RuntimeContext, attempt: int) -> Any:
            del context
            self.compaction_attempts.append(attempt)
            return CompactionResult(declined="no complete exchanges to summarize")

    effects = DecliningCompaction([_assistant(text="answered anyway")])
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="declined-compaction",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationCompleted)
    # Declined once, never retried, and the turn ran anyway: no entry, no failure.
    assert effects.compaction_attempts == [1]
    assert effects.declined_assemblies == 1
    snapshot = await store.load(session_id)
    assert not any(isinstance(entry, CompactionEntry) for entry in snapshot.entries)


@dataclass
class _RefusedByTheProvider(_Effects):
    """A provider that refuses the first ``refusals`` requests as over its context window, and a
    history that can be compacted ``compactions_possible`` times before nothing is left."""

    refusals: int = 1
    compactions_possible: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        self.provider_calls = 0
        self.compaction_attempts: list[int] = []

    async def call_provider(
        self,
        context: RuntimeContext,
        request: RequestSnapshot,
        attempt_id: AttemptId,
        emit_ephemeral: Any,
    ) -> AssistantTurn:
        from dlightrag.engine.agent.session.runtime import ProviderContextOverflow

        self.provider_calls += 1
        if self.provider_calls <= self.refusals:
            raise ProviderContextOverflow
        return await super().call_provider(context, request, attempt_id, emit_ephemeral)

    async def compact(self, context: RuntimeContext, attempt: int) -> Any:
        from dlightrag.engine.agent.session.runtime import CompactionResult

        self.compaction_attempts.append(attempt)
        if len(self.compaction_attempts) <= self.compactions_possible:
            return await super().compact(context, attempt)
        return CompactionResult(declined="no complete exchanges to summarize")


@pytest.mark.asyncio
async def test_a_provider_overflow_with_nothing_to_summarize_ends_the_run_and_does_not_ask_again() -> (
    None
):
    """The trigger's decline goes on; the provider's refusal would be refused again."""
    tool = _agent_tool()
    effects = _RefusedByTheProvider([_assistant(text="unreachable")])
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="overflow-first-turn",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationFailed)
    assert final.state.kind == "provider_context_overflow"
    assert "no complete exchanges to summarize" in final.state.detail
    # Refused once, asked to compact once, and never sent the same request again.
    assert (effects.provider_calls, effects.compaction_attempts) == (1, [1])
    assert not any(
        record.ref.kind == "session_fault" for record in (await store.load(session_id)).registers
    )


@pytest.mark.asyncio
async def test_a_provider_overflow_that_a_compaction_fixes_asks_again_and_completes() -> None:
    tool = _agent_tool()
    effects = _RefusedByTheProvider([_assistant(text="answered")], compactions_possible=1)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="overflow-compacted",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationCompleted)
    assert (effects.provider_calls, effects.compaction_attempts) == (2, [1])


@pytest.mark.asyncio
async def test_a_provider_that_refuses_again_after_a_compaction_ends_once_nothing_is_left() -> None:
    tool = _agent_tool()
    effects = _RefusedByTheProvider(
        [_assistant(text="unreachable")], refusals=10, compactions_possible=1
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="overflow-twice",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationFailed)
    assert final.state.kind == "provider_context_overflow"
    # Refused, summarized, refused again, and then there was nothing left to summarize.
    assert (effects.provider_calls, effects.compaction_attempts) == (2, [1, 1])


@pytest.mark.asyncio
async def test_a_provider_overflow_that_every_compaction_attempt_fails_is_a_failed_compaction() -> (
    None
):
    tool = _agent_tool()

    @dataclass
    class NeverSummarizes(_RefusedByTheProvider):
        async def compact(self, context: RuntimeContext, attempt: int) -> Any:
            self.compaction_attempts.append(attempt)
            raise RuntimeError(f"attempt {attempt}: the summary was not valid")

    effects = NeverSummarizes([_assistant(text="unreachable")])
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="overflow-uncompactable",
        content="question",
        plan=replace(_plan(tool), compaction_attempt_limit=2),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationFailed)
    assert final.state.kind == "compaction_failed"
    assert (effects.provider_calls, effects.compaction_attempts) == (1, [1, 2])


def test_a_request_snapshot_remembers_where_its_stable_prefix_ends() -> None:
    """The boundary is part of the exact request persisted before an attempt, and a request that
    states none (one a Session persisted before it existed) is read as stating none."""
    from dlightrag.engine.agent.session.registers import RequestSnapshot, decode_register

    messages = [{"role": "user", "content": "q"}, {"role": "user", "content": "tail"}]
    request = RequestSnapshot.from_values(
        operation_id=OperationId.new(),
        turn_number=1,
        plan_digest="a" * 64,
        model_role="query",
        messages=messages,
        tools=[],
        tool_choice="auto",
        max_tokens=None,
        stable_prefix=1,
    )

    assert decode_register(kind="request_snapshot", payload=request.canonical_payload()) == request
    older = {k: v for k, v in request.canonical_payload().items() if k != "stable_prefix"}
    decoded = decode_register(kind="request_snapshot", payload=older)
    assert isinstance(decoded, RequestSnapshot) and decoded.stable_prefix is None
    with pytest.raises(ValueError, match="stable prefix"):
        replace(request, stable_prefix=3)


@pytest.mark.parametrize("cause", ["trigger", "provider_context_overflow", "empty_output"])
def test_a_pending_compaction_remembers_why_it_was_asked_for(cause: Any) -> None:
    from dlightrag.engine.agent.session.operation import (
        CompactionPending,
        decode_operation_state,
        operation_state_payload,
    )

    state = CompactionPending(
        OperationId.new(), turn_count=2, attempt=1, max_attempts=3, cause=cause
    )
    payload = operation_state_payload(state)

    # The trigger, which asks of any growing history, is the default and is not written down.
    assert ("cause" in payload) is (cause != "trigger")
    assert decode_operation_state(payload) == state


@pytest.mark.asyncio
async def test_a_turn_cut_off_before_any_text_that_no_compaction_can_help_ends_and_is_not_asked_again() -> (
    None
):
    """The model's own output limit ended the turn: another request would end the same way."""
    tool = _agent_tool()
    effects = _RefusedByTheProvider(
        [_assistant(text="", stop="length"), _assistant(text="unreachable")], refusals=0
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="cut-off-nothing-to-summarize",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationFailed)
    assert final.state.kind == "output_truncated"
    assert (effects.provider_calls, effects.compaction_attempts) == (1, [1])
    assert not any(
        record.ref.kind == "session_fault" for record in (await store.load(session_id)).registers
    )


@pytest.mark.asyncio
async def test_a_turn_cut_off_again_after_a_compaction_ends_once_nothing_is_left_to_summarize() -> (
    None
):
    tool = _agent_tool()
    effects = _RefusedByTheProvider(
        [_assistant(text="", stop="length"), _assistant(text="", stop="length")],
        refusals=0,
        compactions_possible=1,
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="cut-off-twice",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationFailed)
    assert final.state.kind == "output_truncated"
    # Cut off, summarized, asked again (the one time a compaction that worked earns), cut off again.
    assert (effects.provider_calls, effects.compaction_attempts) == (2, [1, 1])


# -- Read-only calls of one Tool Batch ---------------------------------------


def _batch_tool(name: str, *, read_only: bool, replayable: bool = False) -> AgentTool:
    return AgentTool(
        name=name,
        description=name,
        input_model=_Args,
        execute=_tool,
        replay_policy="replayable" if replayable else "never",
        read_only=read_only,
    )


def _call(index: int, name: str) -> ToolCall:
    return ToolCall(f"c{index}", name, {"value": str(index)})


def _batch_item(index: int, name: str, *, read_only: bool) -> ToolBatchItem:
    return ToolBatchItem(
        index,
        f"c{index}",
        name,
        "executable",
        EntryId.new(),
        IntentId.new(),
        input_schema_digest="a" * 64,
        effective_input_digest="b" * 64,
        read_only=read_only,
    )


class _TimelineEffects(_Effects):
    """Effects that record when each call starts and when it reaches source order."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.timeline: list[tuple[str, int]] = []
        self.cancelled_sources: list[int] = []

    async def io(self, source_index: int) -> None:
        """One call's own work, which may run beside the other calls of its group."""
        del source_index
        await asyncio.sleep(0)

    async def execute_tool(
        self,
        context: RuntimeContext,
        item: Any,
        arguments: Mapping[str, Any],
        attempt_id: AttemptId,
        emit_ephemeral: Any,
        in_source_order: SourceOrder,
    ) -> ToolEffectResult[dict[str, Any]]:
        del context, emit_ephemeral
        self.tool_attempts.append(attempt_id)
        self.executed_sources.append(item.source_index)
        self.timeline.append(("start", item.source_index))
        try:
            await self.io(item.source_index)
            await in_source_order()
        except asyncio.CancelledError:
            self.cancelled_sources.append(item.source_index)
            raise
        self.timeline.append(("ordered", item.source_index))
        return ToolEffectResult(
            result=ToolResultEntry.text(
                tool_name=item.tool_name,
                call_id=item.call_id,
                outcome="succeeded",
                text=f"result:{arguments['value']}",
            ),
            host_delta={"source_index": item.source_index},
        )


def _results(snapshot: AgentSessionSnapshot) -> list[ToolResultMessageEntry]:
    return [entry for entry in snapshot.entries if isinstance(entry, ToolResultMessageEntry)]


def test_adjacent_read_only_calls_begin_together_between_barriers() -> None:
    def begun(names: list[str], position: int) -> tuple[int, ...]:
        items = tuple(
            ToolBatchItem(
                index,
                f"c{index}",
                "lookup",
                "invalid_arguments",
                EntryId.new(),
                synthetic_message="invalid",
            )
            if name == "invalid"
            else _batch_item(index, name, read_only=name == "lookup")
            for index, name in enumerate(names)
        )
        action = next_action(
            ToolBatchReady(OperationId.new(), 1, ToolBatchPlan(EntryId.new(), items), position)
        )
        if isinstance(action, CommitSyntheticToolResult):
            return ()
        assert isinstance(action, BeginToolEffect)
        return (action.item.source_index, *(call.source_index for call in action.concurrent))

    mixed = ["lookup", "lookup", "write", "lookup", "lookup", "invalid", "lookup"]
    assert begun(mixed, 0) == (0, 1)
    assert begun(mixed, 2) == (2,)
    assert begun(mixed, 3) == (3, 4)
    assert begun(mixed, 5) == ()
    assert begun(mixed, 6) == (6,)
    # A write between read-only calls keeps the call after it out of their group.
    assert begun(["lookup", "write", "lookup"], 0) == (0,)
    # The bound splits a longer run of read-only calls into rounds.
    bound = MAX_CONCURRENT_TOOL_CALLS
    assert begun(["lookup"] * (bound + 2), 0) == tuple(range(bound))
    assert begun(["lookup"] * (bound + 2), bound) == (bound, bound + 1)


def test_pending_read_only_calls_round_trip_and_only_they_may_pend_together() -> None:
    batch = ToolBatchPlan(
        EntryId.new(),
        (
            _batch_item(0, "lookup", read_only=True),
            _batch_item(1, "lookup", read_only=True),
            _batch_item(2, "write", read_only=False),
        ),
    )
    pending = ToolEffectPending(
        OperationId.new(),
        1,
        batch,
        0,
        AttemptId.new(),
        concurrent_attempt_ids=(AttemptId.new(),),
    )
    cancelling = Cancelling(
        pending.operation_id,
        1,
        batch,
        next_source_index=0,
        uncertain_source_index=0,
        uncertain_attempt_id=pending.attempt_id,
        concurrent_attempt_ids=pending.concurrent_attempt_ids,
    )
    for state in (pending, cancelling):
        assert decode_operation_state(operation_state_payload(state)) == state

    with pytest.raises(ValueError, match="read-only"):
        ToolEffectPending(
            OperationId.new(),
            1,
            batch,
            1,
            AttemptId.new(),
            concurrent_attempt_ids=(AttemptId.new(),),
        )
    with pytest.raises(ValueError, match="outside"):
        ToolEffectPending(
            OperationId.new(),
            1,
            batch,
            0,
            AttemptId.new(),
            concurrent_attempt_ids=(AttemptId.new(), AttemptId.new(), AttemptId.new()),
        )


@pytest.mark.asyncio
async def test_read_only_calls_run_beside_each_other_and_side_effects_run_alone() -> None:
    lookup = _batch_tool("lookup", read_only=True)
    write = _batch_tool("write", read_only=False)
    names = ["lookup", "lookup", "write", "lookup", "lookup"]
    effects = _TimelineEffects(
        [
            _assistant(*(_call(index, name) for index, name in enumerate(names))),
            _assistant(text="done"),
        ]
    )
    store = RecordingAgentSessionRepository[dict[str, Any]]()
    events: list[AgentSessionEvent] = []
    runtime = _runtime(store, effects, lookup, write, events=events)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="mixed-batch",
        content="question",
        plan=_plan(lookup, write),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationCompleted)
    # Each read-only pair starts together; the write starts only after both returned,
    # and returns before the next pair starts.
    assert effects.timeline == [
        ("start", 0),
        ("start", 1),
        ("ordered", 0),
        ("ordered", 1),
        ("start", 2),
        ("ordered", 2),
        ("start", 3),
        ("start", 4),
        ("ordered", 3),
        ("ordered", 4),
    ]
    # One durable intent record per group or barrier, one settlement per call.
    assert [event.kind for event in events].count("tool_intent_committed") == 3
    settled = [event for event in events if event.kind == "tool_result_committed"]
    assert [event.data["source_index"] for event in settled] == [0, 1, 2, 3, 4]
    results = _results(await store.load(session_id))
    assert [entry.source_index for entry in results] == [0, 1, 2, 3, 4]
    assert [entry.attempt_id for entry in results] == effects.tool_attempts
    assert {entry.result.outcome for entry in results} == {"succeeded"}
    assert len(store.applied_host_deltas(session_id)) == 5


@pytest.mark.asyncio
async def test_concurrent_calls_overlap_in_time_yet_settle_in_source_order() -> None:
    """The first call can only finish its work after the second finished its own.

    Run one at a time, the first call would wait forever. Run at once, the second
    finishes first, yet the first still reaches source order, settles, and stands in
    the transcript before it.
    """

    class SecondFinishesFirst(_TimelineEffects):
        def __post_init__(self) -> None:
            super().__post_init__()
            self.second_finished = asyncio.Event()

        async def io(self, source_index: int) -> None:
            if source_index == 0:
                await self.second_finished.wait()
            else:
                await asyncio.sleep(0.01)
                self.second_finished.set()
            self.timeline.append(("finished", source_index))

    lookup = _batch_tool("lookup", read_only=True)
    effects = SecondFinishesFirst(
        [_assistant(_call(0, "lookup"), _call(1, "lookup")), _assistant(text="done")]
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    events: list[AgentSessionEvent] = []
    runtime = _runtime(store, effects, lookup, events=events)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="overlap",
        content="question",
        plan=_plan(lookup),
    )

    final = await asyncio.wait_for(
        runtime.drive(session_id=session_id, operation_id=accepted.operation_id), timeout=5
    )

    assert isinstance(final.state, OperationCompleted)
    assert effects.timeline == [
        ("start", 0),
        ("start", 1),
        ("finished", 1),
        ("finished", 0),
        ("ordered", 0),
        ("ordered", 1),
    ]
    settled = [event for event in events if event.kind == "tool_result_committed"]
    assert [event.data["call_id"] for event in settled] == ["c0", "c1"]
    snapshot = await store.load(session_id)
    assert [entry.result.call_id for entry in _results(snapshot)] == ["c0", "c1"]
    transcript = project_session_messages(snapshot.tree.ancestry(), None)
    assert [message["tool_call_id"] for message in transcript if message["role"] == "tool"] == [
        "c0",
        "c1",
    ]


@pytest.mark.asyncio
async def test_crash_recovers_each_pending_call_by_its_own_rule_and_keeps_settled_ones() -> None:
    """Recovery closes the pending calls in source order, each by its own rule.

    The first call settled before the crash and keeps its result. The second never
    replays, so it settles as an unknown outcome under the attempt that was pending.
    The third replays under a fresh attempt.
    """

    class CrashBesideNeighbour(_TimelineEffects):
        def __post_init__(self) -> None:
            super().__post_init__()
            self.third_finished = asyncio.Event()

        async def io(self, source_index: int) -> None:
            if source_index == 1:
                await self.third_finished.wait()
                raise asyncio.CancelledError  # the process dies mid-effect
            if source_index == 2:
                self.third_finished.set()
            await asyncio.sleep(0)

    lookup = _batch_tool("lookup", read_only=True)
    fetch = _batch_tool("fetch", read_only=True, replayable=True)
    calls = (_call(0, "lookup"), _call(1, "lookup"), _call(2, "fetch"))
    first_effects = CrashBesideNeighbour([_assistant(*calls)])
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, first_effects, lookup, fetch)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="group-crash",
        content="question",
        plan=_plan(lookup, fetch),
    )
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(
            runtime.drive(session_id=session_id, operation_id=accepted.operation_id), timeout=5
        )

    crashed = await runtime.restore(session_id=session_id, operation_id=accepted.operation_id)
    first, second, third = first_effects.tool_attempts
    assert isinstance(crashed.state, ToolEffectPending)
    assert crashed.state.source_index == 1
    assert crashed.state.attempt_id == second
    assert crashed.state.concurrent_attempt_ids == (third,)
    # The second call died; the third, done with its own work, was cancelled with it.
    assert first_effects.cancelled_sources == [1, 2]
    assert [entry.source_index for entry in _results(await store.load(session_id))] == [0]

    recovered_effects = _TimelineEffects([_assistant(text="done")])
    final = await _runtime(store, recovered_effects, lookup, fetch).drive(
        session_id=session_id,
        operation_id=accepted.operation_id,
    )

    assert isinstance(final.state, OperationCompleted)
    assert recovered_effects.executed_sources == [2]
    results = _results(await store.load(session_id))
    assert [(entry.source_index, entry.result.outcome) for entry in results] == [
        (0, "succeeded"),
        (1, "outcome_unknown"),
        (2, "succeeded"),
    ]
    assert [entry.attempt_id for entry in results] == [
        first,
        second,
        recovered_effects.tool_attempts[0],
    ]
    assert recovered_effects.tool_attempts[0] != third


@pytest.mark.asyncio
async def test_cancellation_mid_group_closes_every_pending_call_as_unknown() -> None:
    class SecondNeverReturns(_TimelineEffects):
        async def io(self, source_index: int) -> None:
            if source_index == 1:
                await asyncio.Event().wait()
            await asyncio.sleep(0)

    lookup = _batch_tool("lookup", read_only=True)
    write = _batch_tool("write", read_only=False)
    calls = (_call(0, "lookup"), _call(1, "lookup"), _call(2, "lookup"), _call(3, "write"))
    effects = SecondNeverReturns([_assistant(*calls)])
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    first_settled = asyncio.Event()

    async def observe(event: AgentSessionEvent) -> None:
        if event.kind == "tool_result_committed" and event.data["source_index"] == 0:
            first_settled.set()

    runtime = AgentSessionRuntime(
        repository=store,
        effects=effects,
        tools=[lookup, write],
        fencing_epoch=1,
        holder="run",
        event_sink=observe,
    )
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="group-cancel",
        content="question",
        plan=_plan(lookup, write),
    )
    drive = asyncio.create_task(
        runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    )
    await asyncio.wait_for(first_settled.wait(), timeout=5)
    drive.cancel()
    with pytest.raises(asyncio.CancelledError):
        await drive

    # Cancelling the drive cancels the whole group: nothing is left running.
    assert sorted(effects.cancelled_sources) == [1, 2]
    await runtime.cancel(session_id=session_id, operation_id=accepted.operation_id)
    final = await runtime.close(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationCancelled)
    assert effects.executed_sources == [0, 1, 2]
    results = _results(await store.load(session_id))
    assert [(entry.source_index, entry.result.outcome) for entry in results] == [
        (0, "succeeded"),
        (1, "outcome_unknown"),
        (2, "outcome_unknown"),
        (3, "interrupted"),
    ]
    assert [entry.attempt_id for entry in results] == [*effects.tool_attempts, None]


@pytest.mark.asyncio
async def test_calls_with_side_effects_still_run_one_at_a_time() -> None:
    write = _batch_tool("write", read_only=False)
    effects = _TimelineEffects(
        [_assistant(_call(0, "write"), _call(1, "write")), _assistant(text="done")]
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    events: list[AgentSessionEvent] = []
    runtime = _runtime(store, effects, write, events=events)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="sequential",
        content="question",
        plan=_plan(write),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationCompleted)
    assert effects.timeline == [("start", 0), ("ordered", 0), ("start", 1), ("ordered", 1)]
    assert [event.kind for event in events].count("tool_intent_committed") == 2
    assert [entry.source_index for entry in _results(await store.load(session_id))] == [0, 1]


@pytest.mark.asyncio
async def test_a_stale_group_worker_reports_its_lost_lease_and_writes_nothing() -> None:
    """A worker whose group outlived its lease says so instead of faulting the Session.

    A successor reclaims the Operation and completes it while the stale worker's second
    call still runs. When that call returns, the stale worker finds the Operation moved
    on and stops with a lost lease rather than an invariant failure.
    """

    class SecondOutlivesTheLease(_TimelineEffects):
        def __post_init__(self) -> None:
            super().__post_init__()
            self.release = asyncio.Event()

        async def io(self, source_index: int) -> None:
            if source_index == 1:
                await self.release.wait()
            await asyncio.sleep(0)

    lookup = _batch_tool("lookup", read_only=True)
    stale_effects = SecondOutlivesTheLease([_assistant(_call(0, "lookup"), _call(1, "lookup"))])
    store = RecordingAgentSessionRepository[dict[str, Any]]()
    first_settled = asyncio.Event()

    async def observe(event: AgentSessionEvent) -> None:
        if event.kind == "tool_result_committed" and event.data["source_index"] == 0:
            first_settled.set()

    stale = AgentSessionRuntime(
        repository=store,
        effects=stale_effects,
        tools=[lookup],
        fencing_epoch=1,
        holder="run",
        event_sink=observe,
    )
    session_id = SessionId.new()
    accepted = await stale.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="stale-group",
        content="question",
        plan=_plan(lookup),
    )
    drive = asyncio.create_task(
        stale.drive(session_id=session_id, operation_id=accepted.operation_id)
    )
    await asyncio.wait_for(first_settled.wait(), timeout=5)

    store.transfer_lease(2)
    successor = AgentSessionRuntime(
        repository=store,
        effects=_TimelineEffects([_assistant(text="done")]),
        tools=[lookup],
        fencing_epoch=2,
        holder="run",
    )
    recovered = await successor.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(recovered.state, OperationCompleted)
    settled = await store.load(session_id)

    stale_effects.release.set()
    with pytest.raises(SessionLeaseLostError):
        await asyncio.wait_for(drive, timeout=5)

    after = await store.load(session_id)
    assert after.commit_sequence == settled.commit_sequence
    assert [(entry.source_index, entry.result.outcome) for entry in _results(after)] == [
        (0, "succeeded"),
        (1, "outcome_unknown"),
    ]
    assert not any(record.ref.kind == "session_fault" for record in after.registers)


async def test_a_child_notification_is_stored_as_a_marked_user_message() -> None:
    tool = _agent_tool()
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, _Effects([_assistant(text="spawned"), _assistant(text="done")]), tool)
    session_id = SessionId.new()
    asked = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="answer-run:run-1",
        content="question",
        plan=_plan(tool),
    )
    await runtime.drive(session_id=session_id, operation_id=asked.operation_id)
    notified = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="child-results:intent-1:abc",
        content="Child 0190a1b2-0000-7000-8000-000000000001 [succeeded]: found it",
        plan=_plan(tool),
        origin="child_notification",
    )
    await runtime.drive(session_id=session_id, operation_id=notified.operation_id)

    users = [
        entry
        for entry in (await store.load(session_id)).entries
        if isinstance(entry, UserMessageEntry)
    ]

    assert [entry.origin for entry in users] == [None, "child_notification"]
    assert "origin" not in users[0].canonical_payload()
    assert users[1].canonical_payload() == {
        "content": "Child 0190a1b2-0000-7000-8000-000000000001 [succeeded]: found it",
        "origin": "child_notification",
    }


async def test_the_origin_of_an_input_is_not_part_of_what_a_recovery_must_match() -> None:
    """An Operation accepted before the origin existed is accepted again by a recovered attempt."""
    tool = _agent_tool()
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, _Effects([]), tool)
    session_id = SessionId.new()
    first = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="child-results:intent-1:abc",
        content="Child 0190a1b2-0000-7000-8000-000000000001 [succeeded]: found it",
        plan=_plan(tool),
    )

    again = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="child-results:intent-1:abc",
        content="Child 0190a1b2-0000-7000-8000-000000000001 [succeeded]: found it",
        plan=_plan(tool),
        origin="child_notification",
    )

    assert again.created is False
    assert again.operation_id == first.operation_id
    entries = (await store.load(session_id)).entries
    assert [entry.origin for entry in entries if isinstance(entry, UserMessageEntry)] == [None]


@pytest.mark.asyncio
async def test_a_delivery_warning_reopens_the_turn_and_the_model_can_revise() -> None:
    tool = _agent_tool()
    effects = _Effects([_assistant(text="first answer"), _assistant(text="revised answer")])
    checks: list[int] = []

    async def delivery_check(_context: RuntimeContext) -> DeliveryFindings:
        checks.append(1)
        # The record is unchanged by the revision, so the label stays; the evidence line does not.
        return DeliveryFindings(
            lines=("not read: references/gate-audit.md (before delivery)",)
            if len(checks) == 1
            else (),
            unsealed_labels=(_LABEL,),
        )

    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool, delivery_check=delivery_check)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="delivery-revise",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationCompleted)
    snapshot = await store.load(session_id)
    warnings = [entry for entry in snapshot.entries if isinstance(entry, DeliveryWarningEntry)]
    assert len(warnings) == 1
    assert warnings[0].operation_id == accepted.operation_id.value
    assert warnings[0].attempt == 1
    assert [turn.text for turn in effects.provider_turns] == []  # both consumed
    revised = [
        getattr(entry, "content", "")
        for entry in snapshot.entries
        if entry.entry_type == "assistant_message"
        and "revised answer" in getattr(entry, "content", "")
    ]
    assert revised and revised[-1] == f"**{_LABEL}**\n\nrevised answer"


@pytest.mark.asyncio
async def test_a_warning_without_a_label_does_not_stamp_the_answer() -> None:
    """A missing reference read or an unsigned page warns the model, not the reader.

    Ordinary answers were once labelled "Unsealed research memo" because a Skill that declares no
    sealed artifact had a warned delivery record. The label follows the declared sealed artifact,
    so a warning that carries none leaves the reader's answer as the model wrote it.
    """
    tool = _agent_tool()
    effects = _Effects([_assistant(text="first answer"), _assistant(text="revised answer")])
    checks: list[int] = []

    async def delivery_check(_context: RuntimeContext) -> DeliveryFindings:
        checks.append(1)
        return (
            DeliveryFindings(lines=("not read: references/gate-audit.md (before delivery)",))
            if len(checks) == 1
            else DeliveryFindings()
        )

    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool, delivery_check=delivery_check)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="delivery-ordinary",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationCompleted)
    snapshot = await store.load(session_id)
    warnings = [entry for entry in snapshot.entries if isinstance(entry, DeliveryWarningEntry)]
    assert len(warnings) == 1
    answers = [
        entry.content
        for entry in snapshot.entries
        if isinstance(entry, AssistantMessageEntry) and entry.content == "revised answer"
    ]
    assert answers == ["revised answer"]


@pytest.mark.asyncio
async def test_a_relabelled_answer_drops_replay_state_its_rewrite_invalidated() -> None:
    """A delivery warning rewrites the answer; the provider's replay state must not outlive it.

    The Responses transport replays a turn only while its native output text equals the
    canonical content. Keeping the state on a relabelled entry made the Run's own repair
    request unsendable: the provider rejected it before transmission and the Operation failed
    after its answer had already streamed (live Run 01a16ce8-6124-76a0-afc0-03721f1b8fd6).
    """
    native = "The case is sealed."
    replay = {
        "response_replay": {
            "v": 1,
            "items": [
                {
                    "id": "01a16d04-056e-7625-ad45-37b59ee41eb4",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": native}],
                }
            ],
        }
    }
    tool = _agent_tool()
    effects = _Effects(
        [
            _assistant(text=native, provider_state=replay),
            _assistant(text="revised answer"),
        ]
    )

    async def delivery_check(_context: RuntimeContext) -> DeliveryFindings:
        return DeliveryFindings(unsealed_labels=(_LABEL,))

    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool, delivery_check=delivery_check)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="delivery-replay",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationCompleted)
    snapshot = await store.load(session_id)
    relabelled = [
        entry
        for entry in snapshot.entries
        if isinstance(entry, AssistantMessageEntry) and _LABEL in entry.content
    ]
    assert relabelled and relabelled[0].content != native
    assert relabelled[0].provider_state is None
    # The repair request the Run folds after the rewrite is one the transport can send.
    folded = project_session_messages(snapshot.tree.ancestry(), snapshot.active_projection)
    assert response_input(folded)


@pytest.mark.asyncio
async def test_two_delivery_warnings_deliver_with_the_record_instead_of_a_third_retry() -> None:
    tool = _agent_tool()
    effects = _Effects(
        [
            _assistant(text="answer one"),
            _assistant(text="answer two"),
            _assistant(text="answer three"),
        ]
    )

    async def delivery_check(_context: RuntimeContext) -> DeliveryFindings:
        return DeliveryFindings(lines=("not read: references/gate-audit.md (before delivery)",))

    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool, delivery_check=delivery_check)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="delivery-cap",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationCompleted)
    snapshot = await store.load(session_id)
    warnings = [entry for entry in snapshot.entries if isinstance(entry, DeliveryWarningEntry)]
    assert [entry.attempt for entry in warnings] == [1, 2]
    assert final.state.assistant_entry_id == snapshot.entries[-1].entry_id


@pytest.mark.asyncio
async def test_an_earlier_turns_delivery_warning_does_not_label_a_later_clean_answer() -> None:
    """A delivery warning belongs to the operation that produced it, never to the whole session.

    The live Volvo conversation reported this: turn 1 warned about its delivery record, and every
    later turn was then labelled an unsealed memo -- including turn 7, whose validator reported
    ``blocking 0`` and sealed its case. Each turn is a new Run with its own ledger; a clean ledger
    carries no label, so the answer keeps the claim it made.
    """
    tool = _agent_tool()
    effects = _Effects(
        [
            _assistant(text="first answer"),
            _assistant(text="revised answer"),
            _assistant(text="The case is sealed."),
        ]
    )
    checks: list[str] = []

    async def delivery_check(context: RuntimeContext) -> DeliveryFindings:
        checks.append(context.operation_id.value)
        # Only the first turn's first attempt warns; every later check finds a clean record.
        return (
            DeliveryFindings(
                lines=("not read: references/gate-audit.md (before delivery)",),
                unsealed_labels=(_LABEL,),
            )
            if len(checks) == 1
            else DeliveryFindings()
        )

    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool, delivery_check=delivery_check)
    session_id = SessionId.new()
    first = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="warned-turn",
        content="question",
        plan=_plan(tool),
    )
    completed = await runtime.drive(session_id=session_id, operation_id=first.operation_id)
    assert isinstance(completed.state, OperationCompleted)

    second = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="clean-turn",
        content="follow-up",
        plan=_plan(tool),
    )
    final = await runtime.drive(session_id=session_id, operation_id=second.operation_id)

    assert isinstance(final.state, OperationCompleted)
    snapshot = await store.load(session_id)
    answers = [
        entry.content for entry in snapshot.entries if isinstance(entry, AssistantMessageEntry)
    ]
    assert answers[0].startswith(f"**{_LABEL}**")  # the warned turn is labelled
    assert answers[-1] == "The case is sealed."  # the clean turn keeps its claim


class _ReasoningThenFailingOrchestrator:
    """A provider call that streams reasoning, then dies before any answer text."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, Any]] = []

    async def call_runtime_provider(
        self,
        request: Any,
        *,
        model_profile: Any = None,
        model_func: Any = None,
        emit_text: Any = None,
        emit_reasoning: Any = None,
    ) -> Any:
        del request, model_profile, model_func
        self.calls.append((emit_text, emit_reasoning))
        if emit_reasoning is not None:
            await emit_reasoning("thinking about the page")
        raise RuntimeError("provider connection lost")


class _ReasoningRecordingSession:
    """The RunSession surface ``call_provider`` reaches, recording the control calls."""

    fencing_epoch = 0

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def check_cancelled(self) -> None:
        return None

    async def enter_phase(self, phase: str) -> None:
        self.calls.append(("phase", phase))

    async def emit_token(self, text: str) -> None:
        self.calls.append(("token", text))

    async def emit_reasoning(self, text: str) -> None:
        self.calls.append(("reasoning", text))

    async def reset_output(self) -> None:
        self.calls.append(("reset", ""))


@pytest.mark.asyncio
@pytest.mark.parametrize("publish_provider_text", [True, False])
async def test_a_failed_attempt_that_streamed_reasoning_resets_the_streamed_draft(
    publish_provider_text: bool,
) -> None:
    """Reasoning-only output is still a draft: a failed attempt must clear it before a retry."""
    session = _ReasoningRecordingSession()
    orchestrator = _ReasoningThenFailingOrchestrator()
    prepared = SimpleNamespace(
        streamed_terminal_text=None,
        model_profile=None,
        model_func=None,
        tools=[],
        agent_turn_count=0,
        trace={},
    )
    effects = RunRuntimeEffects(
        orchestrator=cast(Any, orchestrator),
        telemetry=cast(Any, object()),
        prepared=cast(Any, prepared),
        session=cast(Any, session),
        session_id=SessionId.new(),
        fetched_buffer=cast(Any, object()),
        persist_child_intent=None,
        publish_provider_text=publish_provider_text,
    )
    context = cast(
        Any,
        SimpleNamespace(
            session_id=SessionId.new(),
            lane_id=LaneId.main(),
            operation_id=OperationId.new(),
        ),
    )

    async def emit_ephemeral(_event: Any) -> None:
        return None

    with pytest.raises(ProviderAttemptFailed):
        await effects.call_provider(context, cast(Any, object()), AttemptId.new(), emit_ephemeral)

    if publish_provider_text:
        # The committed reasoning stays durable, then the reset clears the reader's draft.
        assert session.calls == [
            ("reasoning", "thinking about the page"),
            ("reset", ""),
        ]
    else:
        # A child agent never publishes provider text, so there is nothing to reset.
        assert session.calls == []
        assert orchestrator.calls == [(None, None)]


@pytest.mark.asyncio
async def test_call_runtime_provider_forwards_a_reasoning_callback_to_a_streaming_model() -> None:
    """The orchestrator seam routes both callbacks through ``stream_turn`` when provided."""
    from tests.support.answer_service import build_orchestrator

    class _StreamingModel:
        def __init__(self) -> None:
            self.kwargs: dict[str, Any] | None = None

        async def stream_turn(self, **kwargs: Any) -> AssistantTurn:
            self.kwargs = kwargs
            await kwargs["emit_text"]("answer")
            await kwargs["emit_reasoning"]("thinking")
            return _assistant(text="answer")

    model = _StreamingModel()
    emitted: list[str] = []
    reasoned: list[str] = []

    async def emit_text(text: str) -> None:
        emitted.append(text)

    async def emit_reasoning(text: str) -> None:
        reasoned.append(text)

    request = RequestSnapshot.from_values(
        operation_id=OperationId.new(),
        turn_number=1,
        plan_digest="a" * 64,
        model_role="query",
        messages=[{"role": "user", "content": "q"}],
        tools=[],
        tool_choice="auto",
        max_tokens=None,
    )
    turn = await build_orchestrator().call_runtime_provider(
        request,
        model_func=cast(Any, model),
        emit_text=emit_text,
        emit_reasoning=emit_reasoning,
    )

    assert turn.text == "answer"
    assert emitted == ["answer"]
    assert reasoned == ["thinking"]
    assert model.kwargs is not None
    assert model.kwargs["emit_text"] is emit_text
    assert model.kwargs["emit_reasoning"] is emit_reasoning


def test_the_label_is_prefixed_once_and_the_body_is_never_rewritten() -> None:
    from dlightrag.engine.agent.session.runtime import label_unsealed

    body = "The case is not sealed. Appendix: this is sealed-bid data. 已封存?"
    labelled = label_unsealed(body, (_LABEL,))

    assert labelled == f"**{_LABEL}**\n\n{body}"
    assert label_unsealed(labelled, (_LABEL,)) == labelled  # a revised answer adds nothing
    own = f"{_LABEL}\n\n{body}"  # a model that opened with the label itself is left alone
    assert label_unsealed(own, (_LABEL,)) == own
    heading = f"\n## > **{_LABEL}**\n\n{body}"  # whatever markup it wore
    assert label_unsealed(heading, (_LABEL,)) == heading
    assert label_unsealed(body, ()) == body
    assert label_unsealed("  \n", (_LABEL,)) == "  \n"  # an empty answer is still empty
    deeper = f"Summary first.\n\n{_LABEL}\n\n{body}"  # the label further down is prose
    assert label_unsealed(deeper, (_LABEL,)) == f"**{_LABEL}**\n\n{deeper}"


@pytest.mark.asyncio
async def test_the_label_opens_the_answer_when_no_evidence_line_is_raised() -> None:
    """A sealed claim with nothing attached has no delivery to warn about; the label still follows."""
    tool = _agent_tool()
    effects = _Effects([_assistant(text="The case is sealed.")])

    async def delivery_check(_context: RuntimeContext) -> DeliveryFindings:
        return DeliveryFindings(unsealed_labels=(_LABEL,))

    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool, delivery_check=delivery_check)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="label-no-warning",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationCompleted)
    snapshot = await store.load(session_id)
    assert not [entry for entry in snapshot.entries if isinstance(entry, DeliveryWarningEntry)]
    answers = [e.content for e in snapshot.entries if isinstance(e, AssistantMessageEntry)]
    assert answers == [f"**{_LABEL}**\n\nThe case is sealed."]


# ---- the repeated-call guard: refuse the duplicate, then stop the Run that keeps repeating ----


def _bash_tool() -> AgentTool:
    return AgentTool(
        name="bash",
        description="bash",
        input_model=_Args,
        repeat_guard="until_mutation",
        execute=_tool,
    )


async def _drive_bash_turns(
    turns: list[AssistantTurn],
) -> tuple[Any, _Effects, list[Any]]:
    return await _drive_turns(turns, _bash_tool())


async def _drive_turns(
    turns: list[AssistantTurn],
    tool: AgentTool,
    *,
    effects: _Effects | None = None,
    controls: Any = None,
) -> tuple[Any, _Effects, list[Any]]:
    effects = effects or _Effects(turns)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool, controls=controls)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="repeated-call",
        content="question",
        plan=_plan(tool),
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    entries = list((await store.load(session_id)).entries)
    return final, effects, entries


@pytest.mark.asyncio
async def test_an_identical_bash_call_after_one_that_returned_is_refused_not_executed() -> None:
    call = ToolCall("first", "bash", {"value": "git status"})
    second = ToolCall("second", "bash", {"value": "git status"})
    final, effects, entries = await _drive_bash_turns(
        [_assistant(call), _assistant(second), _assistant(text="done")]
    )
    assert isinstance(final.state, OperationCompleted)
    assert len(effects.tool_attempts) == 1
    results = [e for e in entries if isinstance(e, ToolResultMessageEntry)]
    assert results[0].result.outcome == "succeeded"
    assert results[1].result.outcome == "repeated_call"
    assert "identical call" in tool_content_text(results[1].result.parts)


@pytest.mark.asyncio
async def test_a_command_changed_after_the_refusal_still_executes() -> None:
    first = ToolCall("first", "bash", {"value": "git status"})
    duplicate = ToolCall("second", "bash", {"value": "git status"})
    changed = ToolCall("third", "bash", {"value": "git log --oneline -3"})
    final, effects, entries = await _drive_bash_turns(
        [_assistant(first), _assistant(duplicate), _assistant(changed), _assistant(text="done")]
    )
    assert isinstance(final.state, OperationCompleted)
    assert len(effects.tool_attempts) == 2
    results = [e for e in entries if isinstance(e, ToolResultMessageEntry)]
    assert [result.result.outcome for result in results] == [
        "succeeded",
        "repeated_call",
        "succeeded",
    ]


@pytest.mark.asyncio
async def test_identical_refusals_past_the_limit_stop_the_run_instead_of_flooding_it() -> None:
    """The guard enters graceful wrap-up after _LOOP_GUARD_BLOCK_LIMIT refusals, and fails as
    repeated_call_loop if the model still requests tools on the wrap-up turn."""
    calls = [ToolCall(f"call-{index}", "bash", {"value": "same command"}) for index in range(6)]
    final, effects, entries = await _drive_bash_turns(
        [_assistant(call) for call in calls] + [_assistant(text="done")]
    )
    assert isinstance(final.state, OperationFailed)
    assert final.state.kind == "repeated_call_loop"
    assert "refused" in final.state.detail
    # One execution, 3 regular refusals, then 1 wrap-up refusal; wrap-up turn calling a tool fails.
    assert len(effects.tool_attempts) == 1
    outcomes = [
        entry.result.outcome for entry in entries if isinstance(entry, ToolResultMessageEntry)
    ]
    assert outcomes[0] == "succeeded"
    assert outcomes.count("repeated_call") == 4


@pytest.mark.asyncio
async def test_refusals_alternating_between_two_calls_stop_the_run() -> None:
    """A, B, A, B on a window-guarded tool: enters graceful wrap-up after 3 refusals and
    completes cleanly when the model synthesizes an answer on the wrap-up turn."""
    search = AgentTool(
        name="search_web",
        description="search",
        input_model=_Args,
        read_only=True,
        repeat_guard="window",
        execute=_tool,
    )
    a, b = "query a", "query b"
    seen_wrap_up: list[bool] = []

    class CaptureWrapUp(_Effects):
        async def assemble_request(
            self, context: RuntimeContext, *, compaction_declined: bool = False
        ) -> AssembledRequest | CompactionRequired:
            seen_wrap_up.append(bool(getattr(context.state, "wrap_up", False)))
            return await super().assemble_request(context, compaction_declined=compaction_declined)

    calls = [ToolCall(f"call-{i}", "search_web", {"value": (a, b)[i % 2]}) for i in range(6)]
    effects = CaptureWrapUp([_assistant(call) for call in calls] + [_assistant(text="done")])
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, search)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="alternating-window",
        content="question",
        plan=_plan(search),
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    entries = list((await store.load(session_id)).entries)
    assert isinstance(final.state, OperationCompleted)
    assert seen_wrap_up[-1] is True
    assert len(effects.tool_attempts) == 2
    outcomes = [
        entry.result.outcome for entry in entries if isinstance(entry, ToolResultMessageEntry)
    ]
    assert outcomes.count("repeated_call") == 4


@pytest.mark.asyncio
async def test_workspace_mutation_resets_local_repeat_guard_but_not_window_guard() -> None:
    """Editing a file lets the agent re-run a previously failing/succeeded bash check and
    re-read a previously missing file, while an external window-guarded search still dedupes."""
    bash = _bash_tool()
    edit = AgentTool(name="edit", description="edit", input_model=_Args, execute=_tool)
    search = AgentTool(
        name="search_web",
        description="search",
        input_model=_Args,
        read_only=True,
        repeat_guard="window",
        execute=_tool,
    )

    class FailFirstBash(_Effects):
        def __init__(self, turns: list[AssistantTurn]) -> None:
            super().__init__(turns)
            self.bash_runs = 0

        async def execute_tool(
            self,
            context: RuntimeContext,
            item: ToolBatchItem,
            arguments: Mapping[str, Any],
            attempt_id: AttemptId,
            emit_ephemeral: Any,
            in_source_order: Any = None,
        ) -> ToolEffectResult[dict[str, Any]]:
            self.tool_attempts.append(attempt_id)
            failed = False
            if item.tool_name == "bash":
                self.bash_runs += 1
                failed = self.bash_runs == 1
            return ToolEffectResult(
                ToolResultEntry.text(
                    tool_name=item.tool_name,
                    call_id=item.call_id,
                    outcome="failed" if failed else "succeeded",
                    text=f"{item.tool_name}:{'failed' if failed else 'succeeded'}",
                ),
                host_delta=None,
            )

    effects = FailFirstBash(
        [
            _assistant(ToolCall("s1", "search_web", {"value": "onc 10-k"})),
            _assistant(ToolCall("b1", "bash", {"value": "pytest"})),
            _assistant(ToolCall("e1", "edit", {"value": "fix.py"})),
            _assistant(ToolCall("b2", "bash", {"value": "pytest"})),
            _assistant(ToolCall("s2", "search_web", {"value": "onc 10-k"})),
            _assistant(text="all verified"),
        ]
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, bash, edit, search)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="mutation-reset",
        content="question",
        plan=_plan(bash, edit, search),
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    results = [
        (e.result.call_id, e.result.outcome)
        for e in (await store.load(session_id)).entries
        if isinstance(e, ToolResultMessageEntry)
    ]
    assert results == [
        ("s1", "succeeded"),
        ("b1", "failed"),
        ("e1", "succeeded"),
        ("b2", "succeeded"),
        ("s2", "repeated_call"),
    ]


def _by_value(calls: str) -> list[ToolCall]:
    """One call of ``do`` for each word of ``calls``; ``_OutcomeByValue`` fails those named so."""
    return [
        ToolCall(f"{index}-{value}", "do", {"value": value})
        for index, value in enumerate(calls.split())
    ]


class _OutcomeByValue(_Effects):
    async def execute_tool(
        self,
        context: RuntimeContext,
        item: ToolBatchItem,
        arguments: Mapping[str, Any],
        attempt_id: AttemptId,
        emit_ephemeral: Any,
        in_source_order: Any = None,
    ) -> ToolEffectResult[dict[str, Any]]:
        self.tool_attempts.append(attempt_id)
        return ToolEffectResult(
            ToolResultEntry.text(
                tool_name=item.tool_name,
                call_id=item.call_id,
                outcome="failed" if arguments["value"].startswith("fails") else "succeeded",
                text=arguments["value"],
            ),
            host_delta=None,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("guard", "turn", "again", "carried_out"),
    [
        ("failed_until_mutation", "fails-read write", "fails-read", True),
        ("until_mutation", "look write", "look", True),
        ("until_mutation", "look fails-write", "look", False),
        ("failed_until_mutation", "fails-read fails-write", "fails-read", False),
        ("failed_until_mutation", "write fails-read", "fails-read", False),
        ("until_mutation", "a b c", "a b c", False),
    ],
)
async def test_a_repeat_is_carried_out_where_a_mutating_call_succeeded_after_it_in_its_turn(
    guard: RepeatGuard, turn: str, again: str, carried_out: bool
) -> None:
    tool = AgentTool(
        name="do", description="do", input_model=_Args, execute=_tool, repeat_guard=guard
    )
    effects = _OutcomeByValue(
        [_assistant(*_by_value(turn)), _assistant(*_by_value(again)), _assistant(text="done")]
    )
    final, _, _ = await _drive_turns([], tool, effects=effects)

    assert isinstance(final.state, OperationCompleted)
    ran_again = len(effects.tool_attempts) - len(turn.split())
    assert ran_again == (len(again.split()) if carried_out else 0)


@pytest.mark.asyncio
async def test_turn_ceiling_grants_graceful_tool_free_wrap_up_turn() -> None:
    """Reaching max_turns while requesting tools does not hard-kill: paired synthetic refusals
    settle and one wrap-up turn synthesizes the gathered work cleanly."""
    tool = _agent_tool()
    seen_wrap_up: list[bool] = []

    class CaptureWrapUp(_Effects):
        async def assemble_request(
            self, context: RuntimeContext, *, compaction_declined: bool = False
        ) -> AssembledRequest | CompactionRequired:
            seen_wrap_up.append(bool(getattr(context.state, "wrap_up", False)))
            return await super().assemble_request(context, compaction_declined=compaction_declined)

    effects = CaptureWrapUp(
        [
            _assistant(ToolCall("c1", tool.name, {"value": "first"})),
            _assistant(ToolCall("c2", tool.name, {"value": "second"})),
            _assistant(text="Final synthesized report from gathered evidence."),
        ]
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = AgentSessionRuntime(
        repository=store,
        effects=effects,
        tools=[tool],
        fencing_epoch=1,
        holder="run",
        max_turns=2,
        provider_retry_backoff_seconds=0.0,
    )
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="graceful-wrap-up",
        content="research",
        plan=_plan(tool),
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assert seen_wrap_up == [False, False, True]
    assert len(effects.tool_attempts) == 1
    results = [
        (e.result.call_id, e.result.outcome)
        for e in (await store.load(session_id)).entries
        if isinstance(e, ToolResultMessageEntry)
    ]
    assert results == [("c1", "succeeded"), ("c2", "turn_budget_reached")]


@pytest.mark.asyncio
async def test_wrap_up_turn_still_requesting_tools_fails_as_turn_budget_exhausted() -> None:
    """If the model ignores the wrap-up synthesis instruction and calls tools again, fail."""
    tool = _agent_tool()
    effects = _Effects(
        [
            _assistant(ToolCall("c1", tool.name, {"value": "first"})),
            _assistant(ToolCall("c2", tool.name, {"value": "still calling"})),
        ]
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = AgentSessionRuntime(
        repository=store,
        effects=effects,
        tools=[tool],
        fencing_epoch=1,
        holder="run",
        max_turns=1,
        provider_retry_backoff_seconds=0.0,
    )
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="wrap-up-exhausted",
        content="research",
        plan=_plan(tool),
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationFailed)
    assert final.state.kind == "turn_budget_exhausted"


@pytest.mark.asyncio
async def test_concurrent_read_only_calls_coalesce_into_single_transaction() -> None:
    """When adjacent read-only calls finish together, they commit in one atomic transaction
    and jump straight to ReadyForProvider without a separate batch-completion commit."""
    lookup = _batch_tool("lookup", read_only=True)
    effects = _TimelineEffects(
        [
            _assistant(_call(0, "lookup"), _call(1, "lookup"), _call(2, "lookup")),
            _assistant(text="done"),
        ]
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    events: list[AgentSessionEvent] = []
    runtime = _runtime(store, effects, lookup, events=events)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="coalesce-read-only",
        content="question",
        plan=_plan(lookup),
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    settled = [event for event in events if event.kind == "tool_result_committed"]
    assert [event.data["call_id"] for event in settled] == ["c0", "c1", "c2"]
    assert len({event.commit_sequence for event in settled}) == 1
    assert not any(event.kind == "tool_batch_completed" for event in events)


@pytest.mark.asyncio
async def test_retryable_provider_failure_backs_off_and_honors_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient provider retries sleep with bounded backoff and respect Retry-After."""
    tool = _agent_tool()
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr("dlightrag.engine.agent.session.runtime.asyncio.sleep", fake_sleep)

    class FlakyProvider(_Effects):
        def __init__(self) -> None:
            super().__init__([_assistant(text="recovered")])
            self.failures = [
                ProviderAttemptFailed("rate limited", retryable=True, retry_after_seconds=4.5),
                ProviderAttemptFailed("temporarily unavailable", retryable=True),
            ]

        async def call_provider(
            self,
            context: RuntimeContext,
            request: RequestSnapshot,
            attempt_id: AttemptId,
            emit_ephemeral: Any,
        ) -> AssistantTurn:
            if self.failures:
                raise self.failures.pop(0)
            return await super().call_provider(context, request, attempt_id, emit_ephemeral)

    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = AgentSessionRuntime(
        repository=store,
        effects=FlakyProvider(),
        tools=[tool],
        fencing_epoch=1,
        holder="run",
        provider_attempt_limit=3,
        provider_retry_backoff_seconds=1.0,
    )
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="retry-backoff",
        content="question",
        plan=replace(_plan(tool), provider_attempt_limit=3),
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assert len(slept) == 2
    assert slept[0] == 4.5
    assert 1.6 <= slept[1] <= 2.4


@pytest.mark.asyncio
async def test_a_call_that_executes_in_a_refused_turn_resets_the_count() -> None:
    same = {"value": "same command"}
    first, second, third = (ToolCall(f"call-{i}", "bash", same) for i in range(3))
    mixed = (ToolCall("dup", "bash", same), ToolCall("new", "bash", {"value": "something new"}))
    last = ToolCall("last", "bash", same)
    final, _, _ = await _drive_bash_turns(
        [_assistant(first), _assistant(second), _assistant(third), _assistant(*mixed)]
        + [_assistant(last), _assistant(text="done")]
    )
    assert isinstance(final.state, OperationCompleted)


@pytest.mark.asyncio
async def test_an_identical_call_that_failed_is_refused_whatever_the_tool() -> None:
    """A Tool outside the shell/search guard that fails the same way every turn must not loop.

    Observed live: an extract child re-issued the same two failing ``read`` calls 265 turns in a
    row for over two hours (each failed with ``no such group``), because only ``bash`` and
    ``search_web`` were guarded and nothing else bounded the repetition.
    """
    tool = AgentTool(name="read", description="read", input_model=_Args, execute=_tool)
    pair = [
        _assistant(
            ToolCall(f"a-{turn}", "read", {"value": "https://example.com/a"}),
            ToolCall(f"b-{turn}", "read", {"value": "https://example.com/b"}),
        )
        for turn in range(20)
    ]
    effects = _Effects([*pair, _assistant(text="done")], tool_outcome="failed")
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="repeated-failure",
        content="question",
        plan=_plan(tool),
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationFailed)
    assert final.state.kind == "repeated_call_loop"
    # The first failure of each call executed; every identical retry after it was refused.
    assert len(effects.tool_attempts) == 2
    entries = (await store.load(session_id)).entries
    refused = [
        e.result
        for e in entries
        if isinstance(e, ToolResultMessageEntry) and e.result.outcome == "repeated_call"
    ]
    assert refused and "failed" in tool_content_text(refused[0].parts)


@pytest.mark.asyncio
async def test_a_read_that_succeeded_may_be_repeated() -> None:
    """Only a failure is guarded outside shell/search: re-reading a file after an edit is work."""
    tool = AgentTool(name="read", description="read", input_model=_Args, execute=_tool)
    turns = [_assistant(ToolCall(f"r-{i}", "read", {"value": "notes.md"})) for i in range(3)]
    effects = _Effects([*turns, _assistant(text="done")])
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="repeated-read",
        content="question",
        plan=_plan(tool),
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assert len(effects.tool_attempts) == 3


def _read_tool() -> AgentTool:
    return AgentTool(
        name="read", description="read", input_model=_Args, execute=_tool, read_only=True
    )


def _cycling_reads(count: int) -> list[AssistantTurn]:
    cycle = ("doc-a.md", "doc-b.md", "doc-c.md")
    return [_assistant(ToolCall(f"r-{i}", "read", {"value": cycle[i % 3]})) for i in range(count)]


@pytest.mark.asyncio
async def test_a_cycle_is_refused_with_its_reason_and_goes_on_when_the_model_changes_course() -> (
    None
):
    """The ninth call of A -> B -> C would complete a third unchanged round: it is refused.

    The refusal says nothing about the call itself, so reading that file again later runs it.
    """
    changed = _assistant(ToolCall("other", "read", {"value": "doc-d.md"}))
    again = _assistant(ToolCall("again", "read", {"value": "doc-c.md"}))
    final, effects, entries = await _drive_turns(
        [*_cycling_reads(9), changed, again, _assistant(text="done")], _read_tool()
    )

    assert isinstance(final.state, OperationCompleted)
    assert final.state.wrap_up is None
    assert len(effects.tool_attempts) == 10
    results = [e.result for e in entries if isinstance(e, ToolResultMessageEntry)]
    assert [result.outcome for result in results[-4:]] == [
        "succeeded",
        "repeated_call",
        "succeeded",
        "succeeded",
    ]
    refusal = tool_content_text(results[-3].parts)
    assert "a repeating 3-turn tool cycle (read)" in refusal
    assert "at least 3 times with identical arguments and unchanged results" in refusal
    assert "Change the arguments or the source" in refusal


@pytest.mark.asyncio
async def test_three_refused_turns_in_a_row_end_in_a_wrap_up() -> None:
    """A model that keeps going round is refused every time; the fourth such turn answers."""
    final, effects, entries = await _drive_turns(
        [*_cycling_reads(12), _assistant(text="done")], _read_tool()
    )

    assert isinstance(final.state, OperationCompleted)
    assert final.state.wrap_up is not None
    assert final.state.wrap_up.cause == "repeated_call_loop"
    assert final.state.wrap_up.detail.startswith(
        "3 turns in a row were refused as repeats: a repeating 3-turn tool cycle (read)"
    )
    assert len(effects.tool_attempts) == 8
    refused = [
        tool_content_text(e.result.parts)
        for e in entries
        if isinstance(e, ToolResultMessageEntry) and e.result.outcome == "repeated_call"
    ]
    assert len(refused) == 4
    assert all("3-turn tool cycle" in text for text in refused)
    assert ["immediately synthesize" in text for text in refused] == [False, False, False, True]


@pytest.mark.asyncio
async def test_a_steer_after_a_forced_answer_gives_the_run_a_normal_turn_again() -> None:
    class Controls:
        issued = False

        async def poll(self, context: RuntimeContext):
            if isinstance(context.state, CompletionReady) and not self.issued:
                self.issued = True
                return (SteerCommand("s1", "now read the other document"),)
            return ()

        async def acknowledge(self, command_ids: tuple[str, ...]) -> bool:
            del command_ids
            return True

    after = _assistant(ToolCall("after", "read", {"value": "doc-d.md"}))
    final, effects, _ = await _drive_turns(
        [*_cycling_reads(12), _assistant(text="forced"), after, _assistant(text="done")],
        _read_tool(),
        controls=Controls(),
    )

    assert isinstance(final.state, OperationCompleted)
    assert final.state.wrap_up is None
    assert len(effects.tool_attempts) == 9


@pytest.mark.asyncio
async def test_parallel_refusals_in_one_turn_count_as_one() -> None:
    def batch(turn: int) -> AssistantTurn:
        return _assistant(
            *(ToolCall(f"c-{turn}-{name}", "bash", {"value": name}) for name in "abc")
        )

    final, effects, _ = await _drive_bash_turns(
        [batch(turn) for turn in range(4)] + [_assistant(text="done")]
    )

    assert isinstance(final.state, OperationCompleted)
    assert final.state.wrap_up is None
    assert len(effects.tool_attempts) == 3


@pytest.mark.asyncio
async def test_read_after_edit_is_never_flagged_as_cycle_or_stagnation() -> None:
    """Interleaving mutating edits with re-reads of the same file is genuine work."""
    read_tool = AgentTool(
        name="read", description="read", input_model=_Args, execute=_tool, read_only=True
    )
    edit_tool = AgentTool(
        name="edit", description="edit", input_model=_Args, execute=_tool, read_only=False
    )
    turns: list[AssistantTurn] = []
    for step in range(10):
        turns.append(_assistant(ToolCall(f"r-{step}", "read", {"value": "notes.md"})))
        turns.append(_assistant(ToolCall(f"e-{step}", "edit", {"value": f"notes.md:v{step}"})))
    turns.append(_assistant(text="done"))
    effects = _Effects(turns)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, read_tool, edit_tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="read-after-edit",
        content="question",
        plan=_plan(read_tool, edit_tool),
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assert len(effects.tool_attempts) == 20


@pytest.mark.asyncio
async def test_distinct_deep_research_reads_are_never_flagged_as_stagnation() -> None:
    """Long read-only research across distinct sources must not trigger stagnation."""
    read_tool = AgentTool(
        name="read", description="read", input_model=_Args, execute=_tool, read_only=True
    )
    turns = [_assistant(ToolCall(f"r-{i}", "read", {"value": f"filing-{i}.md"})) for i in range(20)]
    effects = _Effects([*turns, _assistant(text="done")])
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, read_tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="deep-research",
        content="question",
        plan=_plan(read_tool),
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assert len(effects.tool_attempts) == 20


@pytest.mark.asyncio
async def test_stagnated_low_entropy_read_only_loop_is_steered_and_stopped() -> None:
    """Non-periodic cycling over the same few read-only calls for 16+ turns with zero mutations
    is refused as stagnated and eventually trips repeated_call_loop if the model ignores it."""
    read_tool = AgentTool(
        name="read", description="read", input_model=_Args, execute=_tool, read_only=True
    )
    # Non-periodic sequence over 4 files (avoids period 1..4 exact cycle, hits distinct_ratio=4/16=0.25).
    pattern = [
        "a",
        "b",
        "c",
        "d",
        "a",
        "c",
        "b",
        "d",
        "b",
        "a",
        "d",
        "c",
        "c",
        "a",
        "b",
        "d",
        "a",
        "d",
        "c",
        "b",
        "a",
        "b",
    ]
    turns = [
        _assistant(ToolCall(f"r-{i}", "read", {"value": f"doc-{name}.md"}))
        for i, name in enumerate(pattern)
    ]
    effects = _Effects([*turns, _assistant(text="done")])
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, read_tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="stagnation-loop",
        content="question",
        plan=_plan(read_tool),
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationFailed)
    assert final.state.kind == "repeated_call_loop"
    entries = (await store.load(session_id)).entries
    refused = [
        e.result
        for e in entries
        if isinstance(e, ToolResultMessageEntry) and e.result.outcome == "repeated_call"
    ]
    assert len(refused) == 4
    assert "without making progress" in tool_content_text(refused[0].parts)
    # Only the first 15 turns executed before the stagnation guard intervened on turn 16.
    assert len(effects.tool_attempts) == 15


async def _drive_one_raising_call(exc: Exception) -> str:
    tool = AgentTool(name="read", description="read", input_model=_Args, execute=_tool)
    effects = _Effects(
        [
            _assistant(ToolCall("r", "read", {"value": "https://example.com"})),
            _assistant(text="ok"),
        ],
        tool_raises=exc,
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="raising-tool",
        content="question",
        plan=_plan(tool),
    )
    await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    entries = (await store.load(session_id)).entries
    (result,) = [e.result for e in entries if isinstance(e, ToolResultMessageEntry)]
    assert result.outcome == "failed"
    return tool_content_text(result.parts)


@pytest.mark.asyncio
async def test_a_lease_lost_inside_a_tool_is_not_that_calls_failure() -> None:
    with pytest.raises(SessionLeaseLostError):
        await _drive_one_raising_call(SessionLeaseLostError("session"))


@pytest.mark.asyncio
async def test_a_platform_defect_in_a_tool_is_named_as_one_not_passed_through() -> None:
    """Observed live: ``read`` hit an ``IndexError`` in the block detector and the model read only
    ``Tool "read" failed: no such group``: nothing it could act on, so it re-issued the call."""
    text = await _drive_one_raising_call(IndexError("no such group"))
    assert "no such group" not in text
    assert "internal error" in text
    assert "not caused by your arguments" in text


@pytest.mark.asyncio
async def test_a_tool_failure_meant_for_the_model_keeps_its_words() -> None:
    text = await _drive_one_raising_call(ValueError("the page answered 404 Not Found"))
    assert "the page answered 404 Not Found" in text


@pytest.mark.asyncio
async def test_a_tool_failure_in_transit_is_the_models_and_an_outage_of_the_sandbox_is_the_runs() -> (
    None
):
    """A process call that broke is that call's failure; the sandbox service being out defers the Run.

    The command is not replayable, so the Run recovers it as unknown on its next attempt rather
    than telling the model its tool failed (ADR 0122).
    """
    from dlightrag.engine.agent.environment.sandbox import SandboxCommandError, SandboxUnavailable

    text = await _drive_one_raising_call(SandboxCommandError("The output ended early."))
    assert "The output ended early." in text

    with pytest.raises(SandboxUnavailable):
        await _drive_one_raising_call(SandboxUnavailable())


class _KeylessConnectionOrchestrator:
    """The Answer's orchestrator for a Run whose Connection has lost its keys: it assembles the
    exact request, and the model call fails as the registry fails it."""

    def __init__(self, at_call: BaseException | None) -> None:
        self.at_call = at_call

    async def assemble_runtime_request(
        self, run: Any, runtime_context: Any, *, compaction_declined: bool = False
    ) -> RequestSnapshot:
        del run, compaction_declined
        return RequestSnapshot.from_values(
            operation_id=runtime_context.operation_id,
            turn_number=getattr(runtime_context.state, "turn_count", 0) + 1,
            plan_digest=runtime_context.meta.plan_digest,
            model_role="query",
            messages=[{"role": "user", "content": "exact"}],
            tools=[],
            tool_choice="auto",
            max_tokens=256,
        )

    async def call_runtime_provider(self, request: Any, **_: Any) -> AssistantTurn:
        del request
        if self.at_call is not None:
            raise self.at_call
        return _assistant(text="answered")


@pytest.mark.asyncio
@pytest.mark.parametrize("keyless", ["revoked", "unreadable"])
@pytest.mark.parametrize("found", ["at the check before the effect", "at the model call"])
async def test_a_connection_without_keys_keeps_its_kind_through_the_whole_runtime_path(
    keyless: str, found: str
) -> None:
    """A revoked Connection ends the Operation under its own kind, and one whose keys the ring
    cannot open leaves it resumable and defers the owning Run, whichever place finds out first;
    neither becomes an anonymous provider failure."""
    from dlightrag.application.model_connections.registry import (
        ModelConnectionRevoked,
        ModelSecretsUnreadable,
    )
    from dlightrag.engine.dependencies import TransientDependencyError

    error: Exception = (
        ModelConnectionRevoked("c1") if keyless == "revoked" else ModelSecretsUnreadable()
    )
    checks = 0

    def validate_pins() -> None:
        # The first check is before the request is assembled; the second is before the call.
        nonlocal checks
        checks += 1
        if found == "at the check before the effect" and checks == 2:
            raise error

    tool = _agent_tool()
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    effects = RunRuntimeEffects(
        orchestrator=cast(
            Any,
            _KeylessConnectionOrchestrator(error if found == "at the model call" else None),
        ),
        telemetry=cast(Any, object()),
        prepared=cast(
            Any,
            SimpleNamespace(
                streamed_terminal_text=None,
                model_profile=None,
                model_func=None,
                tools=[tool],
                agent_turn_count=0,
                trace={},
            ),
        ),
        session=cast(Any, _ReasoningRecordingSession()),
        session_id=SessionId.new(),
        fetched_buffer=cast(Any, object()),
        persist_child_intent=None,
        validate_pins=validate_pins,
    )
    runtime = AgentSessionRuntime(
        repository=store,
        effects=cast(Any, effects),
        tools=[tool],
        fencing_epoch=1,
        holder="run",
        provider_attempt_limit=2,
    )
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="keyless",
        content="question",
        plan=replace(_plan(tool), provider_attempt_limit=2),
    )

    if keyless == "revoked":
        final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
        assert isinstance(final.state, OperationFailed)
        assert final.state.kind == "model_connection_revoked"
    else:
        with pytest.raises(TransientDependencyError):
            await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
        resumable = await runtime.restore(session_id=session_id, operation_id=accepted.operation_id)
        assert isinstance(resumable.state, ProviderRequestPending)
    assert not any(
        record.ref.kind == "session_fault" for record in (await store.load(session_id)).registers
    )


def test_a_contiguous_commit_is_projected_onto_the_snapshot_it_followed() -> None:
    """Entries are stamped with the sequences the commit gave them, register writes and deletes
    are applied, and a commit that skipped a sequence is refused so the caller reloads."""
    session_id = SessionId.new()
    lane_id = LaneId.new()
    user = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        sequence=1,
        content="question",
    )
    pending = PendingInput(lane_id, ())
    snapshot = AgentSessionSnapshot(
        session_id=session_id,
        commit_sequence=1,
        last_entry_sequence=1,
        entries=(user,),
        registers=(
            RegisterRecord(LaneHead(lane_id, user.entry_id), 1),
            RegisterRecord(LaneState(lane_id), 1),
            RegisterRecord(pending, 1),
        ),
        selected_lane_id=lane_id,
    )
    assistant = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        parent_entry_id=user.entry_id,
        content="answer",
        stop_reason="stop",
    )
    transaction = SessionTransaction.from_parts(
        entries=[assistant],
        register_writes=[
            SetRegister(LaneHead(lane_id, assistant.entry_id)),
            DeleteRegister(pending.ref),
        ],
        expectations=[
            RegisterExpectation(LaneHead(lane_id, None).ref, 1),
            RegisterExpectation(pending.ref, 1),
        ],
    )
    commit = TransactionCommit(
        commit_sequence=2,
        appended_sequences=(2,),
        register_sequences=((LaneHead(lane_id, None).ref, 2), (pending.ref, 2)),
    )

    projected = project_transaction_commit(snapshot, transaction, commit)

    assert projected is not None
    assert projected.selected_lane_id == lane_id
    assert projected.entries[0] is user
    assert projected.entries[1].sequence == 2
    assert projected.entries[1].entry_id == assistant.entry_id
    assert next(
        record for record in projected.registers if record.ref == LaneHead(lane_id, None).ref
    ) == RegisterRecord(LaneHead(lane_id, assistant.entry_id), 2)
    assert all(record.ref != pending.ref for record in projected.registers)
    skipped = TransactionCommit(
        commit_sequence=3,
        appended_sequences=(2,),
        register_sequences=commit.register_sequences,
    )
    assert project_transaction_commit(snapshot, transaction, skipped) is None


# ---- Result-aware loop guard, graceful loop wrap-up, and volatile-suffix thinking strip ----


@pytest.mark.asyncio
async def test_volatile_request_suffix_strips_anthropic_thinking_blocks_at_commit() -> None:
    """Turns generated over a volatile suffix (stable_prefix < len(messages): the
    trailing run-local visual lane) strip Anthropic thinking_blocks at commit
    time so subsequent turns never replay broken signatures, while keeping non-volatile turns and
    non-Anthropic provider_state intact."""
    tool = _agent_tool()
    anthropic_state = {
        "_dlightrag_replay": {
            "v": 2,
            "provider": "anthropic",
            "model": "claude-sonnet-5-6",
            "endpoint_fingerprint": None,
            "api_family": "chat_completion",
        },
        "payload": {"thinking_blocks": [{"type": "thinking", "thinking": "t", "signature": "sig"}]},
    }
    deepseek_state = {
        "_dlightrag_replay": {
            "v": 2,
            "provider": "openai",
            "model": "deepseek-flash",
            "endpoint_fingerprint": None,
            "api_family": "chat_completion",
        },
        "payload": {"reasoning_content": "step by step"},
    }
    claude4_state = {
        "_dlightrag_replay": {
            "v": 2,
            "provider": "anthropic",
            "model": "claude-opus-4-6",
            "endpoint_fingerprint": None,
            "api_family": "chat_completion",
        },
        "payload": {
            "thinking_blocks": [{"type": "thinking", "thinking": "c4", "signature": "sig-c4"}]
        },
    }
    openrouter_claude5_state = {
        "_dlightrag_replay": {
            "v": 2,
            "provider": "openai",
            "model": "anthropic/claude-fable-5.2",
            "endpoint_fingerprint": "https://openrouter.ai/api/v1",
            "api_family": "chat_completion",
        },
        "payload": {
            "reasoning_details": [{"type": "reasoning.text", "text": "t", "signature": "sig"}]
        },
    }

    class VolatileEffects(_Effects):
        def __init__(self, turns: list[AssistantTurn], prefixes: list[tuple[int, int]]) -> None:
            super().__init__(turns)
            self._prefixes = list(prefixes)

        async def assemble_request(
            self, context: RuntimeContext, *, compaction_declined: bool = False
        ) -> AssembledRequest | CompactionRequired:
            del compaction_declined
            msg_count, stable = self._prefixes.pop(0)
            return AssembledRequest(
                RequestSnapshot.from_values(
                    operation_id=context.operation_id,
                    turn_number=getattr(context.state, "turn_count", 0) + 1,
                    plan_digest=context.meta.plan_digest,
                    model_role="query",
                    messages=[{"role": "user", "content": f"m{i}"} for i in range(msg_count)],
                    tools=[],
                    tool_choice="auto",
                    max_tokens=256,
                    stable_prefix=stable,
                )
            )

    effects = VolatileEffects(
        turns=[
            # Turn 1: stable_prefix == len(messages) -> Claude 5+ thinking_blocks KEPT.
            _assistant(ToolCall("c1", "lookup", {"value": "1"}), provider_state=anthropic_state),
            # Turn 2: stable_prefix < len(messages) -> Claude 5+ thinking_blocks STRIPPED.
            _assistant(ToolCall("c2", "lookup", {"value": "2"}), provider_state=anthropic_state),
            # Turn 3: stable_prefix < len(messages) -> OpenRouter Claude 5+ reasoning_details STRIPPED.
            _assistant(
                ToolCall("c3", "lookup", {"value": "3"}),
                provider_state=openrouter_claude5_state,
            ),
            # Turn 4: stable_prefix < len(messages) -> Claude 4.x thinking_blocks PRESERVED.
            _assistant(ToolCall("c4", "lookup", {"value": "4"}), provider_state=claude4_state),
            # Turn 5: stable_prefix < len(messages) -> DeepSeek reasoning_content PRESERVED.
            _assistant(text="done", provider_state=deepseek_state),
        ],
        prefixes=[(2, 2), (3, 2), (3, 2), (3, 2), (3, 2)],
    )
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="volatile-thinking-strip",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assistants = [
        entry
        for entry in (await store.load(session_id)).entries
        if isinstance(entry, AssistantMessageEntry)
    ]
    assert assistants[0].provider_state == anthropic_state
    assert assistants[1].provider_state is None
    assert assistants[2].provider_state is None
    assert assistants[3].provider_state == claude4_state
    assert assistants[4].provider_state == deepseek_state


@pytest.mark.asyncio
async def test_browser_scroll_with_changing_viewport_never_trips_loop_guard() -> None:
    """Repeating identical browser scroll calls 8+ times while viewport text or screenshot
    attachments advance each turn is genuine progress and must never trip the loop guard."""
    from dlightrag.engine.agent.tool_content import ToolResourceAttachmentPart, ToolTextPart

    browser = AgentTool(
        name="agent_browser",
        description="browser",
        input_model=_Args,
        read_only=False,
        execute=_tool,
    )

    class AdvancingBrowserEffects(_Effects):
        def __init__(self, turns: list[AssistantTurn]) -> None:
            super().__init__(turns)
            self._step = 0

        async def execute_tool(
            self,
            context: RuntimeContext,
            item: ToolBatchItem,
            arguments: Mapping[str, Any],
            attempt_id: AttemptId,
            emit_ephemeral: Any,
            in_source_order: Any = None,
        ) -> ToolEffectResult[dict[str, Any]]:
            del context, arguments, emit_ephemeral, in_source_order
            self.tool_attempts.append(attempt_id)
            self._step += 1
            digest = f"{self._step:064x}"
            return ToolEffectResult(
                result=ToolResultEntry(
                    tool_name=item.tool_name,
                    call_id=item.call_id,
                    outcome="succeeded",
                    parts=(
                        ToolTextPart("Scrolled down 800px"),
                        ToolResourceAttachmentPart(
                            resource_id=f"res-{self._step}",
                            safe_name="viewport.png",
                            media_type="image/png",
                            content_digest=digest,
                            size_bytes=1024 + self._step,
                        ),
                    ),
                ),
                host_delta=None,
            )

    turns = [
        *(
            _assistant(ToolCall(f"s-{i}", "agent_browser", {"value": "scroll_down"}))
            for i in range(9)
        ),
        _assistant(text="Read all 9 sections of the page."),
    ]
    effects = AdvancingBrowserEffects(turns)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, browser)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="browser-scroll-progress",
        content="scroll page",
        plan=_plan(browser),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assert len(effects.tool_attempts) == 9


@pytest.mark.asyncio
async def test_browser_scroll_stuck_at_bottom_trips_and_gracefully_wraps_up() -> None:
    """When scroll returns identical text AND identical screenshot content_digest (even with
    freshly allocated resource_ids), the sixth scroll is refused, and the run wraps up once
    three refused turns have not moved the model on."""
    from dlightrag.engine.agent.tool_content import ToolResourceAttachmentPart, ToolTextPart

    browser = AgentTool(
        name="agent_browser",
        description="browser",
        input_model=_Args,
        read_only=False,
        execute=_tool,
    )
    seen_wrap_up: list[bool] = []

    class StuckBrowserEffects(_Effects):
        def __init__(self, turns: list[AssistantTurn]) -> None:
            super().__init__(turns)
            self._step = 0

        async def assemble_request(
            self, context: RuntimeContext, *, compaction_declined: bool = False
        ) -> AssembledRequest | CompactionRequired:
            seen_wrap_up.append(bool(getattr(context.state, "wrap_up", False)))
            return await super().assemble_request(context, compaction_declined=compaction_declined)

        async def execute_tool(
            self,
            context: RuntimeContext,
            item: ToolBatchItem,
            arguments: Mapping[str, Any],
            attempt_id: AttemptId,
            emit_ephemeral: Any,
            in_source_order: Any = None,
        ) -> ToolEffectResult[dict[str, Any]]:
            del context, arguments, emit_ephemeral, in_source_order
            self.tool_attempts.append(attempt_id)
            self._step += 1
            return ToolEffectResult(
                result=ToolResultEntry(
                    tool_name=item.tool_name,
                    call_id=item.call_id,
                    outcome="succeeded",
                    parts=(
                        ToolTextPart("Scrolled down (at bottom)"),
                        ToolResourceAttachmentPart(
                            resource_id=f"res-{self._step}",
                            safe_name=f"shot-{self._step}.png",
                            media_type="image/png",
                            content_digest="a" * 64,
                            size_bytes=2048,
                        ),
                    ),
                ),
                host_delta=None,
            )

    turns = [
        *(
            _assistant(ToolCall(f"s-{i}", "agent_browser", {"value": "scroll_down"}))
            for i in range(9)
        ),
        _assistant(text="Reached bottom of page; here is the summary."),
    ]
    effects = StuckBrowserEffects(turns)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, browser)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="browser-scroll-stuck",
        content="scroll page",
        plan=_plan(browser),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assert len(effects.tool_attempts) == 5
    assert seen_wrap_up == [False] * 9 + [True]
    entries = list((await store.load(session_id)).entries)
    last_tool_result = [e for e in entries if isinstance(e, ToolResultMessageEntry)][-1]
    assert last_tool_result.result.outcome == "repeated_call"
    assert "immediately synthesize" in tool_content_text(last_tool_result.result.parts)


@pytest.mark.asyncio
async def test_browser_next_page_clicking_with_changing_pages_never_trips() -> None:
    """Clicking 'next page' 8+ times while each click renders a new page never trips."""
    browser = AgentTool(
        name="agent_browser",
        description="browser",
        input_model=_Args,
        read_only=False,
        execute=_tool,
    )

    class PaginatingEffects(_Effects):
        def __init__(self, turns: list[AssistantTurn]) -> None:
            super().__init__(turns)
            self._page = 0

        async def execute_tool(
            self,
            context: RuntimeContext,
            item: ToolBatchItem,
            arguments: Mapping[str, Any],
            attempt_id: AttemptId,
            emit_ephemeral: Any,
            in_source_order: Any = None,
        ) -> ToolEffectResult[dict[str, Any]]:
            del context, arguments, emit_ephemeral, in_source_order
            self.tool_attempts.append(attempt_id)
            self._page += 1
            return ToolEffectResult(
                result=ToolResultEntry.text(
                    tool_name=item.tool_name,
                    call_id=item.call_id,
                    outcome="succeeded",
                    text=f"Page {self._page} of 8: items {(self._page - 1) * 10 + 1}..{self._page * 10}",
                ),
                host_delta=None,
            )

    turns = [
        *(
            _assistant(ToolCall(f"p-{i}", "agent_browser", {"value": "click:next page"}))
            for i in range(8)
        ),
        _assistant(text="Collected all 8 pages."),
    ]
    effects = PaginatingEffects(turns)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, browser)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="browser-next-page",
        content="paginate",
        plan=_plan(browser),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assert len(effects.tool_attempts) == 8


@pytest.mark.asyncio
async def test_polling_sleep_and_status_with_advancing_output_never_trips() -> None:
    """Polling `sleep 60` -> `./status` across 5 cycles while `./status` advances each cycle
    must never trip the period-2 cycle guard."""
    bash = _bash_tool()

    class PollingEffects(_Effects):
        def __init__(self, turns: list[AssistantTurn]) -> None:
            super().__init__(turns)
            self._checks = 0

        async def execute_tool(
            self,
            context: RuntimeContext,
            item: ToolBatchItem,
            arguments: Mapping[str, Any],
            attempt_id: AttemptId,
            emit_ephemeral: Any,
            in_source_order: Any = None,
        ) -> ToolEffectResult[dict[str, Any]]:
            del context, emit_ephemeral, in_source_order
            self.tool_attempts.append(attempt_id)
            if arguments["value"] == "./status":
                self._checks += 1
                text = f"job progress: {self._checks * 20}%"
            else:
                text = "slept 60s"
            return ToolEffectResult(
                result=ToolResultEntry.text(
                    tool_name=item.tool_name,
                    call_id=item.call_id,
                    outcome="succeeded",
                    text=text,
                ),
                host_delta=None,
            )

    turns: list[AssistantTurn] = []
    for cycle in range(5):
        turns.append(_assistant(ToolCall(f"sl-{cycle}", "bash", {"value": "sleep 60"})))
        turns.append(_assistant(ToolCall(f"st-{cycle}", "bash", {"value": "./status"})))
    turns.append(_assistant(text="Job reached 100% and finished."))
    effects = PollingEffects(turns)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, bash)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="polling-progress",
        content="wait for job",
        plan=_plan(bash),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assert len(effects.tool_attempts) == 10


class _TimedEffects(_Effects):
    """Tools that take the time their command sleeps, on the clock entries are stamped by."""

    def __init__(
        self,
        turns: list[AssistantTurn],
        monkeypatch: pytest.MonkeyPatch,
        *,
        tool_outcome: Literal["succeeded", "failed"] = "succeeded",
    ) -> None:
        super().__init__(turns, tool_outcome=tool_outcome)
        self._clock = datetime(2026, 1, 1, tzinfo=UTC)
        monkeypatch.setattr("dlightrag.engine.agent.session.runtime._now", lambda: self._clock)

    async def execute_tool(
        self,
        context: RuntimeContext,
        item: ToolBatchItem,
        arguments: Mapping[str, Any],
        attempt_id: AttemptId,
        emit_ephemeral: Any,
        in_source_order: Any = None,
    ) -> ToolEffectResult[dict[str, Any]]:
        slept = re.match(r"sleep (\d+)", arguments["value"])
        self._clock += timedelta(seconds=int(slept.group(1)) if slept else 0)
        return await super().execute_tool(
            context, item, arguments, attempt_id, emit_ephemeral, in_source_order
        )


def _polls(commands: Sequence[str], rounds: int) -> list[AssistantTurn]:
    return [
        _assistant(ToolCall(f"p-{turn}-{step}", "bash", {"value": command}))
        for turn in range(rounds)
        for step, command in enumerate(commands)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("commands", "outcome"),
    [
        (("sleep 60; ./status",), "succeeded"),
        (("sleep 60", "./status"), "succeeded"),
        # A health check fails until the server is up.
        (("sleep 30; curl -f localhost/health",), "failed"),
    ],
)
async def test_polling_with_a_pause_runs_on_while_nothing_changes(
    commands: tuple[str, ...],
    outcome: Literal["succeeded", "failed"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    effects = _TimedEffects(
        [*_polls(commands, 10), _assistant(text="done")], monkeypatch, tool_outcome=outcome
    )

    final, _, entries = await _drive_turns([], _bash_tool(), effects=effects)

    assert isinstance(final.state, OperationCompleted)
    assert final.state.wrap_up is None
    assert len(effects.tool_attempts) == 10 * len(commands)
    assert not [
        e
        for e in entries
        if isinstance(e, ToolResultMessageEntry) and e.result.outcome == "repeated_call"
    ]


@pytest.mark.asyncio
async def test_a_wait_that_never_changes_anything_is_still_refused_in_the_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    effects = _TimedEffects(
        [*_polls(("sleep 60; ./status",), 12), _assistant(text="done")], monkeypatch
    )

    final, _, entries = await _drive_turns([], _bash_tool(), effects=effects)

    assert isinstance(final.state, OperationCompleted)
    assert len(effects.tool_attempts) == 11
    last = [e for e in entries if isinstance(e, ToolResultMessageEntry)][-1]
    assert last.result.outcome == "repeated_call"
    assert "at least 12 times" in tool_content_text(last.result.parts)


@pytest.mark.asyncio
async def test_polling_without_a_pause_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two commands that alternate without any time passing: the sixth is refused."""
    effects = _TimedEffects(
        [*_polls(("./queue", "./status"), 3), _assistant(text="done")], monkeypatch
    )

    final, _, entries = await _drive_turns([], _bash_tool(), effects=effects)

    assert isinstance(final.state, OperationCompleted)
    assert len(effects.tool_attempts) == 5
    last = [e for e in entries if isinstance(e, ToolResultMessageEntry)][-1]
    assert "a repeating 2-turn tool cycle (bash)" in tool_content_text(last.result.parts)


@pytest.mark.asyncio
async def test_read_only_stagnation_guard_allows_advancing_results() -> None:
    """Non-periodic read-only polling over 4 targets for 18 turns never triggers stagnation when
    the returned results advance on each turn."""
    read_tool = AgentTool(
        name="read", description="read", input_model=_Args, execute=_tool, read_only=True
    )

    class AdvancingReadEffects(_Effects):
        def __init__(self, turns: list[AssistantTurn]) -> None:
            super().__init__(turns)
            self._tick = 0

        async def execute_tool(
            self,
            context: RuntimeContext,
            item: ToolBatchItem,
            arguments: Mapping[str, Any],
            attempt_id: AttemptId,
            emit_ephemeral: Any,
            in_source_order: Any = None,
        ) -> ToolEffectResult[dict[str, Any]]:
            del context, emit_ephemeral, in_source_order
            self.tool_attempts.append(attempt_id)
            self._tick += 1
            return ToolEffectResult(
                result=ToolResultEntry.text(
                    tool_name=item.tool_name,
                    call_id=item.call_id,
                    outcome="succeeded",
                    text=f"{arguments['value']}:tick={self._tick}",
                ),
                host_delta=None,
            )

    pattern = [
        "a",
        "b",
        "c",
        "d",
        "a",
        "c",
        "b",
        "d",
        "b",
        "a",
        "d",
        "c",
        "c",
        "a",
        "b",
        "d",
        "a",
        "b",
    ]
    turns = [
        *(
            _assistant(ToolCall(f"r-{i}", "read", {"value": f"feed-{name}"}))
            for i, name in enumerate(pattern)
        ),
        _assistant(text="All ticks observed."),
    ]
    effects = AdvancingReadEffects(turns)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, read_tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="read-only-advancing",
        content="poll feeds",
        plan=_plan(read_tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assert len(effects.tool_attempts) == len(pattern)


@pytest.mark.asyncio
async def test_loop_wrap_up_empty_text_fails_as_repeated_call_loop() -> None:
    """If the model returns empty text on a loop-triggered wrap-up turn, fail cleanly as
    repeated_call_loop (never misreporting as turn_budget_exhausted)."""
    tool = AgentTool(
        name="read", description="read", input_model=_Args, execute=_tool, read_only=True
    )
    effects = _Effects([*_cycling_reads(12), _assistant(text="   ")])
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="loop-wrap-up-empty",
        content="question",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationFailed)
    assert final.state.kind == "repeated_call_loop"
    assert "3-turn tool cycle" in final.state.detail


def test_wrap_up_cause_and_detail_round_trip_through_operation_state_payload() -> None:
    from dlightrag.engine.agent.session.operation import (
        CompactionPending,
        CompletionReady,
        ReadyForProvider,
    )

    op_id = OperationId.new()
    wrap_up = WrapUp("repeated_call_loop", "cycle detected")
    states = [
        ReadyForProvider(op_id, turn_count=4, wrap_up=wrap_up),
        ProviderRequestPending(
            op_id,
            turn_number=5,
            provider_attempts=1,
            attempt_ids=(AttemptId.new(),),
            wrap_up=wrap_up,
        ),
        CompactionPending(op_id, turn_count=4, attempt=1, max_attempts=2, wrap_up=wrap_up),
        ToolBatchReady(
            op_id,
            turn_number=4,
            batch=ToolBatchPlan(
                EntryId.new(),
                (
                    ToolBatchItem(
                        source_index=0,
                        call_id="c1",
                        tool_name="read",
                        disposition="repeated_call",
                        result_entry_id=EntryId.new(),
                        synthetic_message="stopped",
                    ),
                ),
            ),
            wrap_up=wrap_up,
        ),
        CompletionReady(op_id, turn_count=5, assistant_entry_id=EntryId.new(), wrap_up=wrap_up),
        OperationCompleted(op_id, turn_count=5, assistant_entry_id=EntryId.new(), wrap_up=wrap_up),
        OperationCompleted(op_id, turn_count=5, assistant_entry_id=EntryId.new()),
    ]
    for state in states:
        assert decode_operation_state(operation_state_payload(state)) == state

    # The turn ceiling stores the flag alone.
    ceiling = ReadyForProvider(op_id, turn_count=4, wrap_up=WrapUp("turn_budget_exhausted"))
    payload = operation_state_payload(ceiling)
    assert payload["wrap_up"] is True
    assert "wrap_up_cause" not in payload and "wrap_up_detail" not in payload
    assert decode_operation_state(payload) == ceiling


@pytest.mark.asyncio
async def test_mixed_batch_with_single_repeated_call_and_stagnant_cycle_still_trips_wrap_up() -> (
    None
):
    """A turn that repeats one guarded call beside an unguarded one is only partly refused, so it
    never counts toward the limit: the unchanged cycle is what catches it."""
    read_tool = AgentTool(
        name="read", description="read", input_model=_Args, execute=_tool, read_only=True
    )
    search_tool = AgentTool(
        name="search_web",
        description="search",
        input_model=_Args,
        execute=_tool,
        read_only=True,
        repeat_guard="window",
    )
    seen_wrap_up: list[bool] = []

    class CaptureWrapUp(_Effects):
        async def assemble_request(
            self, context: RuntimeContext, *, compaction_declined: bool = False
        ) -> AssembledRequest | CompactionRequired:
            seen_wrap_up.append(bool(getattr(context.state, "wrap_up", False)))
            return await super().assemble_request(context, compaction_declined=compaction_declined)

    # search_web is refused from the second turn on while read keeps executing. The fifth turn
    # completes the unchanged cycle, so both calls are refused from there on.
    turns = [
        *(
            _assistant(
                ToolCall(f"s-{i}", "search_web", {"value": "same query"}),
                ToolCall(f"r-{i}", "read", {"value": "same.md"}),
            )
            for i in range(8)
        ),
        _assistant(text="Synthesized answer after mixed-batch cycle wrap-up."),
    ]
    effects = CaptureWrapUp(turns)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, read_tool, search_tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="mixed-batch-cycle",
        content="question",
        plan=_plan(read_tool, search_tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assert seen_wrap_up[-1] is True


@pytest.mark.asyncio
async def test_same_turn_edit_before_bash_allows_retrying_failed_or_succeeded_command() -> None:
    """Editing a file and immediately re-running the same compile/test command in one turn must
    not be blocked by `repeated_call`, for both failed and succeeded (`until_mutation`) commands."""
    edit_tool = AgentTool(
        name="edit", description="edit", input_model=_Args, execute=_tool, read_only=False
    )
    bash_tool = AgentTool(
        name="bash",
        description="bash",
        input_model=_Args,
        execute=_tool,
        read_only=False,
        repeat_guard="until_mutation",
    )

    class ScriptedEffects(_Effects):
        def __post_init__(self) -> None:
            super().__post_init__()
            self.executed_ids: list[str] = []

        async def execute_tool(
            self,
            context: RuntimeContext,
            item: Any,
            arguments: Mapping[str, Any],
            attempt_id: AttemptId,
            emit_ephemeral: Any,
            in_source_order: SourceOrder,
        ) -> ToolEffectResult[dict[str, Any]]:
            self.executed_ids.append(item.call_id)
            self.tool_outcome = "failed" if item.call_id == "b-1" else "succeeded"
            return await super().execute_tool(
                context, item, arguments, attempt_id, emit_ephemeral, in_source_order
            )

    turns = [
        _assistant(
            ToolCall("e-1", "edit", {"value": "v1"}),
            ToolCall("b-1", "bash", {"value": "compile"}),
        ),
        # Previous bash failed; new edit precedes identical bash in the same turn -> allowed.
        _assistant(
            ToolCall("e-2", "edit", {"value": "v2"}),
            ToolCall("b-2", "bash", {"value": "compile"}),
        ),
        # Previous bash succeeded (`until_mutation`); another new edit precedes identical bash -> allowed.
        _assistant(
            ToolCall("e-3", "edit", {"value": "v3"}),
            ToolCall("b-3", "bash", {"value": "compile"}),
        ),
        _assistant(text="done"),
    ]
    effects = ScriptedEffects(turns)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, edit_tool, bash_tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="same-turn-edit-bash",
        content="fix and compile",
        plan=_plan(edit_tool, bash_tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assert effects.executed_ids == ["e-1", "b-1", "e-2", "b-2", "e-3", "b-3"]
    entries = list((await store.load(session_id)).entries)
    assert not [
        e
        for e in entries
        if isinstance(e, ToolResultMessageEntry) and e.result.outcome == "repeated_call"
    ]


@pytest.mark.asyncio
async def test_same_turn_guard_still_refuses_verbatim_replay_reversed_order_and_window_tool() -> (
    None
):
    """A verbatim batch replay `[edit(v1), bash(same)]`, a reversed batch `[bash(same), edit(v2)]`,
    and a `window`-guarded external call after an edit must all still be refused."""
    edit_tool = AgentTool(
        name="edit", description="edit", input_model=_Args, execute=_tool, read_only=False
    )
    bash_tool = AgentTool(
        name="bash",
        description="bash",
        input_model=_Args,
        execute=_tool,
        read_only=False,
        repeat_guard="until_mutation",
    )
    search_tool = AgentTool(
        name="search_web",
        description="search",
        input_model=_Args,
        execute=_tool,
        read_only=True,
        repeat_guard="window",
    )

    class FailBashEffects(_Effects):
        async def execute_tool(
            self,
            context: RuntimeContext,
            item: Any,
            arguments: Mapping[str, Any],
            attempt_id: AttemptId,
            emit_ephemeral: Any,
            in_source_order: SourceOrder,
        ) -> ToolEffectResult[dict[str, Any]]:
            self.tool_outcome = "failed" if item.tool_name == "bash" else "succeeded"
            return await super().execute_tool(
                context, item, arguments, attempt_id, emit_ephemeral, in_source_order
            )

    turns = [
        _assistant(
            ToolCall("e-1", "edit", {"value": "v1"}),
            ToolCall("b-1", "bash", {"value": "compile"}),
            ToolCall("s-1", "search_web", {"value": "q"}),
        ),
        # 1) Verbatim batch replay TWICE (Turns 2 & 3): b-2 AND b-3 must BOTH stay refused (no odd-turn bypass).
        _assistant(
            ToolCall("e-2", "edit", {"value": "v1"}),
            ToolCall("b-2", "bash", {"value": "compile"}),
        ),
        _assistant(
            ToolCall("e-3", "edit", {"value": "v1"}),
            ToolCall("b-3", "bash", {"value": "compile"}),
        ),
        # Turn 4: standalone bash after succeeded e-3 executes and fails again with no later mutation.
        _assistant(ToolCall("b-4", "bash", {"value": "compile"})),
        # 2) Reversed order right after failed b-4: bash runs BEFORE the new edit -> b-5 still refused.
        _assistant(
            ToolCall("b-5", "bash", {"value": "compile"}),
            ToolCall("e-5", "edit", {"value": "v2"}),
        ),
        # 3) Window tool ignores local mutations -> s-2 still refused despite new edit e-6.
        _assistant(
            ToolCall("e-6", "edit", {"value": "v3"}),
            ToolCall("s-2", "search_web", {"value": "q"}),
        ),
        # 4) Duplicate identical calls after a single same-turn edit: first executes (and fails), second is refused.
        _assistant(
            ToolCall("e-7", "edit", {"value": "v4"}),
            ToolCall("b-6", "bash", {"value": "compile"}),
            ToolCall("b-7", "bash", {"value": "compile"}),
        ),
        # 5) Invalid-argument / unknown preceding call never counts as a mutation -> b-8 still refused.
        _assistant(
            ToolCall("u-1", "unknown_tool", {"value": "x"}),
            ToolCall("e-bad", "edit", {"wrong_field": "v5"}),
            ToolCall("b-8", "bash", {"value": "compile"}),
        ),
        _assistant(text="done"),
    ]
    effects = FailBashEffects(turns)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, edit_tool, bash_tool, search_tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="same-turn-guard-edges",
        content="edges",
        plan=_plan(edit_tool, bash_tool, search_tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    entries = list((await store.load(session_id)).entries)
    refused_ids = [
        e.result.call_id
        for e in entries
        if isinstance(e, ToolResultMessageEntry) and e.result.outcome == "repeated_call"
    ]
    assert refused_ids == ["b-2", "b-3", "b-5", "s-2", "b-7", "b-8"]


async def test_loop_guard_allows_reattach_after_structured_review_return_without_mutation() -> None:
    """A reader review return (`facts.review_returned=True`) must not block the follow-up attach."""

    class _Args(BaseModel):
        path: str

    async def _attach(args: BaseModel, ctx: Any) -> ToolResult:
        del args, ctx
        return ToolResult.text("published")

    attach_tool = AgentTool(
        name="attach_artifact",
        description="attach",
        input_model=_Args,
        execute=_attach,
        read_only=False,
        repeat_guard="failed_until_mutation",
    )

    class _ReviewThenPublishEffects(_Effects):
        def __init__(self, turns: list[Any]) -> None:
            super().__init__(turns)
            self.calls = 0

        async def execute_tool(
            self,
            context: RuntimeContext,
            item: Any,
            arguments: Mapping[str, Any],
            attempt_id: AttemptId,
            emit_ephemeral: Any,
            in_source_order: SourceOrder,
        ) -> ToolEffectResult[dict[str, Any]]:
            del context, arguments, attempt_id, emit_ephemeral, in_source_order
            self.calls += 1
            if self.calls == 1:
                return ToolEffectResult(
                    result=ToolResultEntry.text(
                        tool_name=item.tool_name,
                        call_id=item.call_id,
                        outcome="failed",
                        text="attach_artifact published nothing. Readers found issues.",
                        facts={"review_returned": True},
                    ),
                    host_delta=None,
                )
            return ToolEffectResult(
                result=ToolResultEntry.text(
                    tool_name=item.tool_name,
                    call_id=item.call_id,
                    outcome="succeeded",
                    text="attached",
                ),
                host_delta=None,
            )

    turns = [
        _assistant(ToolCall("a-1", "attach_artifact", {"path": "report.html"})),
        _assistant(ToolCall("a-2", "attach_artifact", {"path": "report.html"})),
        _assistant(text="published"),
    ]
    effects = _ReviewThenPublishEffects(turns)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    runtime = _runtime(store, effects, attach_tool)
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="review-return-reattach",
        content="publish",
        plan=_plan(attach_tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assert effects.calls == 2
    outcomes = [
        (e.result.call_id, e.result.outcome)
        for e in (await store.load(session_id)).entries
        if isinstance(e, ToolResultMessageEntry)
    ]
    assert outcomes == [("a-1", "failed"), ("a-2", "succeeded")]
