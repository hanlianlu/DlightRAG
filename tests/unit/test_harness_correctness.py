# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Harness correctness: mid-batch failure closure, compaction_declined persistence, and compact() exceptions."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import BaseModel

from dlightrag.engine.agent.run.effects import FetchedResourceBuffer, RunRuntimeEffects
from dlightrag.engine.agent.session.effects import ToolResultEntry
from dlightrag.engine.agent.session.entries import AssistantMessageEntry, ToolResultMessageEntry
from dlightrag.engine.agent.session.fold import fold_assistant_message, fold_tool_message
from dlightrag.engine.agent.session.ids import AttemptId, LaneId, OperationId, SessionId
from dlightrag.engine.agent.session.memory import MemoryAgentSessionRepository
from dlightrag.engine.agent.session.operation import (
    OperationCompleted,
    OperationFailed,
    ReadyForProvider,
    ToolBatchItem,
    decode_operation_state,
    operation_state_payload,
)
from dlightrag.engine.agent.session.plan import AgentRunPlan, AgentToolPlan
from dlightrag.engine.agent.session.registers import (
    LaneState,
    OperationStateRegister,
    RegisterRef,
    RequestSnapshot,
    decode_register,
)
from dlightrag.engine.agent.session.runtime import (
    AgentOperationCancelled,
    AgentSessionEvent,
    AgentSessionRuntime,
    AssembledRequest,
    CompactionRequired,
    CompactionResult,
    OperationConflictError,
    OperationEffectFailed,
    RuntimeContext,
    SessionLeaseLostError,
    ToolEffectResult,
)
from dlightrag.engine.agent.tools.contracts import AgentTool, SourceOrder, ToolResult
from dlightrag.engine.ai.bindings import MODEL_CONNECTION_REVOKED, ConnectionRevokedError
from dlightrag.engine.ai.messages import AssistantTurn, ToolCall
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.dependencies import TransientDependencyError
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.runtime.coordinator import LeaseLostError, RunCancellationObserved
from tests.unit.conftest import answer_model_profile


class _ToolInput(BaseModel):
    value: str


async def _ok_tool(args: BaseModel, _runtime: Any) -> ToolResult:
    assert isinstance(args, _ToolInput)
    return ToolResult.text(f"ok:{args.value}")


def _make_tool(name: str = "lookup", *, read_only: bool = False) -> AgentTool:
    return AgentTool(
        name=name,
        description="lookup",
        input_model=_ToolInput,
        execute=_ok_tool,
        read_only=read_only,
    )


def _plan(*tools: AgentTool) -> AgentRunPlan:
    return AgentRunPlan(
        model_role="query",
        context_policy_revision="v1",
        tools=tuple(AgentToolPlan.from_tool(tool) for tool in tools),
    )


def _request(context: RuntimeContext) -> RequestSnapshot:
    return RequestSnapshot.from_values(
        operation_id=context.operation_id,
        turn_number=getattr(context.state, "turn_count", 0) + 1,
        plan_digest=context.meta.plan_digest,
        model_role="query",
        messages=[{"role": "user", "content": "q"}],
        tools=[],
        tool_choice="auto",
        max_tokens=256,
    )


async def test_mid_batch_fail_closes_open_tool_calls_and_allows_subsequent_turn() -> None:
    """When _fail() ends an operation mid-batch, every open call settles and Lane stays usable."""
    tool = _make_tool("lookup")
    events: list[AgentSessionEvent] = []

    class _Effects:
        def __init__(self, turns: list[AssistantTurn], *, fail_call_id: str | None = None) -> None:
            self._turns = list(turns)
            self._fail_call_id = fail_call_id

        async def assemble_request(
            self, context: RuntimeContext, *, compaction_declined: bool = False
        ) -> AssembledRequest:
            del compaction_declined
            return AssembledRequest(_request(context))

        async def call_provider(
            self,
            context: RuntimeContext,
            request: RequestSnapshot,
            attempt_id: AttemptId,
            emit_ephemeral: Any,
        ) -> AssistantTurn:
            del context, request, attempt_id, emit_ephemeral
            return self._turns.pop(0)

        async def execute_tool(
            self,
            context: RuntimeContext,
            item: ToolBatchItem,
            arguments: Mapping[str, Any],
            attempt_id: AttemptId,
            emit_ephemeral: Any,
            in_source_order: SourceOrder,
        ) -> ToolEffectResult[None]:
            del context, arguments, attempt_id, emit_ephemeral, in_source_order
            if item.call_id == self._fail_call_id:
                raise OperationEffectFailed(MODEL_CONNECTION_REVOKED, "key revoked")
            return ToolEffectResult(
                result=ToolResultEntry.text(
                    tool_name=item.tool_name,
                    call_id=item.call_id,
                    outcome="succeeded",
                    text="done",
                ),
                host_delta=None,
            )

        async def compact(self, context: RuntimeContext, attempt: int) -> CompactionResult:
            del context, attempt
            raise AssertionError("not expected")

    async def record_event(event: AgentSessionEvent) -> None:
        events.append(event)

    store = MemoryAgentSessionRepository[None]()
    first_turn = AssistantTurn(
        text="",
        stop_reason="tool_use",
        tool_calls=(
            ToolCall("c0", "lookup", {"value": "first"}),
            ToolCall("c1", "lookup", {"value": "second"}),
            ToolCall("c2", "lookup", {"value": "third"}),
        ),
    )
    runtime = AgentSessionRuntime(
        repository=store,
        effects=_Effects([first_turn], fail_call_id="c1"),
        tools=(tool,),
        fencing_epoch=1,
        holder="run-1",
        event_sink=record_event,
    )
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="op-1",
        content="first turn",
        plan=_plan(tool),
    )

    failed = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(failed.state, OperationFailed)
    assert failed.state.kind == MODEL_CONNECTION_REVOKED

    snapshot = await store.load(session_id)
    # No orphaned tool_arguments registers and no SessionFault.
    assert not any(r.ref.kind == "tool_arguments" for r in snapshot.registers)
    assert not any(r.ref.kind == "session_fault" for r in snapshot.registers)

    lane = snapshot.tree.lane(LaneId.main())
    assert isinstance(lane.state.value, LaneState)
    assert lane.state.value.active_operation_id is None
    assert snapshot.tree.is_stable_checkpoint(lane.head_entry_id)

    tool_results = [
        entry for entry in snapshot.entries if isinstance(entry, ToolResultMessageEntry)
    ]
    assert [(entry.result.call_id, entry.result.outcome) for entry in tool_results] == [
        ("c0", "succeeded"),
        ("c1", "outcome_unknown"),
        ("c2", "interrupted"),
    ]
    assert tool_results[1].attempt_id is not None
    assert tool_results[2].attempt_id is None

    # Folded transcript pairs every assistant tool_call with a tool message (no HTTP 400).
    assistant_entry = next(
        entry for entry in snapshot.entries if isinstance(entry, AssistantMessageEntry)
    )
    assistant_msg = fold_assistant_message(assistant_entry)
    tool_msgs = [fold_tool_message(entry) for entry in tool_results]
    assert [tc["id"] for tc in assistant_msg["tool_calls"]] == [
        msg["tool_call_id"] for msg in tool_msgs
    ]

    # Subsequent user turn on the same Lane executes and completes cleanly.
    second_runtime = AgentSessionRuntime(
        repository=store,
        effects=_Effects(
            [AssistantTurn(text="recovered answer", stop_reason="stop", tool_calls=())]
        ),
        tools=(tool,),
        fencing_epoch=1,
        holder="run-2",
    )
    next_op = await second_runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="op-2",
        content="follow up",
        plan=_plan(tool),
    )
    completed = await second_runtime.drive(session_id=session_id, operation_id=next_op.operation_id)
    assert isinstance(completed.state, OperationCompleted)


async def test_mid_batch_fail_closes_concurrent_pending_and_remaining_tool_calls() -> None:
    """Concurrent read-only siblings pending together both close as outcome_unknown."""
    read_tool = _make_tool("lookup", read_only=True)
    write_tool = _make_tool("mutate", read_only=False)
    both_started = asyncio.Event()
    started_calls: set[str] = set()

    class _ConcurrentFailEffects:
        async def assemble_request(
            self, context: RuntimeContext, *, compaction_declined: bool = False
        ) -> AssembledRequest:
            del compaction_declined
            return AssembledRequest(_request(context))

        async def call_provider(
            self,
            context: RuntimeContext,
            request: RequestSnapshot,
            attempt_id: AttemptId,
            emit_ephemeral: Any,
        ) -> AssistantTurn:
            del context, request, attempt_id, emit_ephemeral
            return AssistantTurn(
                text="",
                stop_reason="tool_use",
                tool_calls=(
                    ToolCall("r0", "lookup", {"value": "a"}),
                    ToolCall("r1", "lookup", {"value": "b"}),
                    ToolCall("w2", "mutate", {"value": "c"}),
                ),
            )

        async def execute_tool(
            self,
            context: RuntimeContext,
            item: ToolBatchItem,
            arguments: Mapping[str, Any],
            attempt_id: AttemptId,
            emit_ephemeral: Any,
            in_source_order: SourceOrder,
        ) -> ToolEffectResult[None]:
            del context, arguments, attempt_id, emit_ephemeral, in_source_order
            started_calls.add(item.call_id)
            if len(started_calls) == 2:
                both_started.set()
            await both_started.wait()
            if item.call_id == "r0":
                raise OperationEffectFailed(MODEL_CONNECTION_REVOKED, "revoked mid-concurrent")
            await asyncio.sleep(10)
            raise AssertionError("should be cancelled")

        async def compact(self, context: RuntimeContext, attempt: int) -> CompactionResult:
            del context, attempt
            raise AssertionError("not expected")

    store = MemoryAgentSessionRepository[None]()
    runtime = AgentSessionRuntime(
        repository=store,
        effects=_ConcurrentFailEffects(),
        tools=(read_tool, write_tool),
        fencing_epoch=1,
        holder="run-1",
    )
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="concurrent-fail",
        content="run concurrent",
        plan=_plan(read_tool, write_tool),
    )

    failed = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(failed.state, OperationFailed)

    snapshot = await store.load(session_id)
    assert not any(r.ref.kind == "tool_arguments" for r in snapshot.registers)
    tool_results = [
        entry for entry in snapshot.entries if isinstance(entry, ToolResultMessageEntry)
    ]
    assert [(entry.result.call_id, entry.result.outcome) for entry in tool_results] == [
        ("r0", "outcome_unknown"),
        ("r1", "outcome_unknown"),
        ("w2", "interrupted"),
    ]
    assert tool_results[0].attempt_id is not None
    assert tool_results[1].attempt_id is not None
    assert tool_results[2].attempt_id is None


async def test_mid_batch_fail_from_tool_batch_ready_closes_synthetic_and_executable_items() -> None:
    """A failure while in ToolBatchReady settles remaining non-executable and executable calls."""
    tool = _make_tool("lookup")
    store = MemoryAgentSessionRepository[None]()

    class _FailOnToolBatchReadyEffects:
        async def assemble_request(
            self, context: RuntimeContext, *, compaction_declined: bool = False
        ) -> AssembledRequest:
            del compaction_declined
            return AssembledRequest(_request(context))

        async def call_provider(
            self,
            context: RuntimeContext,
            request: RequestSnapshot,
            attempt_id: AttemptId,
            emit_ephemeral: Any,
        ) -> AssistantTurn:
            del context, request, attempt_id, emit_ephemeral
            return AssistantTurn(
                text="",
                stop_reason="tool_use",
                tool_calls=(
                    ToolCall("bad", "lookup", {}),  # missing required `value` -> invalid_arguments
                    ToolCall("exec", "lookup", {"value": "ok"}),
                ),
            )

        async def execute_tool(self, *args: Any, **kwargs: Any) -> ToolEffectResult[None]:
            del args, kwargs
            raise AssertionError("not expected")

        async def compact(self, context: RuntimeContext, attempt: int) -> CompactionResult:
            del context, attempt
            raise AssertionError("not expected")

    runtime = AgentSessionRuntime(
        repository=store,
        effects=_FailOnToolBatchReadyEffects(),
        tools=(tool,),
        fencing_epoch=1,
        holder="run-1",
    )
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="batch-ready-fail",
        content="q",
        plan=_plan(tool),
    )

    # Drive to ToolBatchReady manually (assemble -> call_provider), then invoke _fail directly.
    for _ in range(2):
        view = await runtime.restore(session_id=session_id, operation_id=accepted.operation_id)
        from dlightrag.engine.agent.session.interpreter import next_action

        await runtime._execute_action(view, next_action(view.state))  # pyright: ignore[reportPrivateUsage]

    batch_view = await runtime.restore(session_id=session_id, operation_id=accepted.operation_id)
    assert batch_view.state.state_type == "tool_batch_ready"

    await runtime._fail(batch_view, kind="plan_unavailable", detail="plan changed")  # pyright: ignore[reportPrivateUsage]

    snapshot = await store.load(session_id)
    assert not any(r.ref.kind == "tool_arguments" for r in snapshot.registers)
    assert snapshot.tree.is_stable_checkpoint(snapshot.tree.lane(LaneId.main()).head_entry_id)
    tool_results = [
        entry for entry in snapshot.entries if isinstance(entry, ToolResultMessageEntry)
    ]
    assert [(entry.result.call_id, entry.result.outcome) for entry in tool_results] == [
        ("bad", "invalid_arguments"),
        ("exec", "interrupted"),
    ]


def test_ready_for_provider_compaction_declined_roundtrips_through_serialization() -> None:
    op_id = OperationId.new()

    declined = ReadyForProvider(op_id, turn_count=3, compaction_declined=True)
    declined_payload = operation_state_payload(declined)
    assert declined_payload["compaction_declined"] is True
    assert decode_operation_state(declined_payload) == declined

    fresh = ReadyForProvider(op_id, turn_count=3, compaction_declined=False)
    fresh_payload = operation_state_payload(fresh)
    assert "compaction_declined" not in fresh_payload
    assert decode_operation_state(fresh_payload) == fresh


async def test_compaction_declined_survives_serialized_repository_roundtrip() -> None:
    """When OperationStateRegister roundtrips through JSON on every commit, decline does not spin."""
    tool = _make_tool("lookup")
    backing = MemoryAgentSessionRepository[None]()

    class _SerializingRepo:
        async def load(self, session_id: SessionId) -> Any:
            return self._roundtrip(await backing.load(session_id))

        async def refresh(self, session_id: SessionId, *, previous: Any) -> Any:
            return self._roundtrip(await backing.refresh(session_id, previous=previous))

        async def transact(self, **kwargs: Any) -> Any:
            return await backing.transact(**kwargs)

        @staticmethod
        def _roundtrip(snapshot: Any) -> Any:
            rebuilt = []
            for record in snapshot.registers:
                if isinstance(record.value, OperationStateRegister):
                    decoded = decode_register(
                        kind=record.ref.kind,
                        payload=record.value.canonical_payload(),
                    )
                    rebuilt.append(replace(record, value=decoded))
                else:
                    rebuilt.append(record)
            return replace(snapshot, registers=tuple(rebuilt))

    class _DecliningEffects:
        def __init__(self) -> None:
            self.compactions = 0
            self.declined_assemblies = 0

        async def assemble_request(
            self, context: RuntimeContext, *, compaction_declined: bool = False
        ) -> AssembledRequest | CompactionRequired:
            if compaction_declined:
                self.declined_assemblies += 1
                return AssembledRequest(_request(context))
            return CompactionRequired()

        async def call_provider(
            self,
            context: RuntimeContext,
            request: RequestSnapshot,
            attempt_id: AttemptId,
            emit_ephemeral: Any,
        ) -> AssistantTurn:
            del context, request, attempt_id, emit_ephemeral
            return AssistantTurn(text="answered", stop_reason="stop", tool_calls=())

        async def execute_tool(self, *args: Any, **kwargs: Any) -> ToolEffectResult[None]:
            del args, kwargs
            raise AssertionError("not expected")

        async def compact(self, context: RuntimeContext, attempt: int) -> CompactionResult:
            del context, attempt
            self.compactions += 1
            return CompactionResult(declined="nothing to summarize")

    effects = _DecliningEffects()
    runtime = AgentSessionRuntime(
        repository=_SerializingRepo(),  # type: ignore[arg-type]
        effects=effects,
        tools=(tool,),
        fencing_epoch=1,
        holder="run-1",
    )
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="declined-roundtrip",
        content="q",
        plan=_plan(tool),
    )

    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assert effects.compactions == 1
    assert effects.declined_assemblies == 1


@pytest.mark.parametrize(
    "exc",
    [
        asyncio.CancelledError(),
        AgentOperationCancelled(RuntimeError("cancelled")),
        SessionLeaseLostError("session-1"),
        TransientDependencyError("providers", "upstream down"),
        OperationConflictError("state changed"),
    ],
)
async def test_runtime_compact_propagates_control_and_transient_exceptions(
    exc: BaseException,
) -> None:
    """_compact() never retries or converts cancellation, lease-loss, conflict, or outage."""
    tool = _make_tool("lookup")
    attempts: list[int] = []

    class _RaisingCompactEffects:
        async def assemble_request(
            self, context: RuntimeContext, *, compaction_declined: bool = False
        ) -> CompactionRequired:
            del context, compaction_declined
            return CompactionRequired()

        async def call_provider(self, *args: Any, **kwargs: Any) -> AssistantTurn:
            del args, kwargs
            raise AssertionError("not expected")

        async def execute_tool(self, *args: Any, **kwargs: Any) -> ToolEffectResult[None]:
            del args, kwargs
            raise AssertionError("not expected")

        async def compact(self, context: RuntimeContext, attempt: int) -> CompactionResult:
            del context
            attempts.append(attempt)
            raise exc

    store = MemoryAgentSessionRepository[None]()
    runtime = AgentSessionRuntime(
        repository=store,
        effects=_RaisingCompactEffects(),
        tools=(tool,),
        fencing_epoch=1,
        holder="run-1",
    )
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key=f"compact-prop-{type(exc).__name__}",
        content="q",
        plan=replace(_plan(tool), compaction_attempt_limit=3),
    )

    with pytest.raises(type(exc)):
        await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert attempts == [1]
    snapshot = await store.load(session_id)
    assert not any(r.ref == RegisterRef("session_fault", "session") for r in snapshot.registers)
    state_reg = next(
        r.value
        for r in snapshot.registers
        if r.ref == RegisterRef("operation_state", accepted.operation_id.value)
    )
    assert isinstance(state_reg, OperationStateRegister)
    assert state_reg.state.state_type == "compaction_pending"


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (asyncio.CancelledError(), asyncio.CancelledError),
        (AgentOperationCancelled(RuntimeError("stop")), AgentOperationCancelled),
        (SessionLeaseLostError("s1"), SessionLeaseLostError),
        (TransientDependencyError("database", "pg down"), TransientDependencyError),
        (OperationConflictError("conflict"), OperationConflictError),
        (OperationEffectFailed("context_overflow", "too big"), OperationEffectFailed),
        (RunCancellationObserved("user cancelled"), AgentOperationCancelled),
        (LeaseLostError("lost"), SessionLeaseLostError),
        (ConnectionRevokedError("revoked"), OperationEffectFailed),
    ],
)
async def test_run_effects_compact_never_swallows_control_lease_or_transient_errors(
    raised: BaseException,
    expected: type[BaseException],
) -> None:
    """RunRuntimeEffects.compact() preserves or translates control/lease/outage exceptions."""

    async def failing_compact(*_args: Any, **_kwargs: Any) -> Any:
        raise raised

    orchestrator = SimpleNamespace(compact_runtime_context=failing_compact)
    session = SimpleNamespace(fencing_epoch=1, owner_id="owner", run_id="run")
    prepared = SimpleNamespace(
        tools=(),
        model_profile=answer_model_profile(),
        trace={},
        evidence=EvidenceLedger(),
    )
    effects = RunRuntimeEffects(
        orchestrator=cast(Any, orchestrator),
        telemetry=NOOP_TELEMETRY,
        prepared=prepared,
        session=cast(Any, session),
        session_id=SessionId.new(),
        fetched_buffer=FetchedResourceBuffer(),
        persist_child_intent=None,
    )
    context = cast(Any, SimpleNamespace())

    with pytest.raises(expected):
        await effects.compact(context, attempt=1)
    assert effects._compaction_failures == []  # pyright: ignore[reportPrivateUsage]
