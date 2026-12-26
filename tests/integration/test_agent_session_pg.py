# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""PostgreSQL parity tests for the canonical AgentSessionRuntime."""

import asyncio
import hashlib
import json
import uuid
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast

import asyncpg
import pytest
from pydantic import BaseModel

from dlightrag.adapters.postgres.answer.session_repository import (
    PGAgentSessionRepository,
)
from dlightrag.adapters.postgres.runtime.run_blob_store import PGRunBlobStore
from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
from dlightrag.application.answer.service import build_answers
from dlightrag.engine.agent.run.execution.restore import hold_placed_images
from dlightrag.engine.agent.run.lanes import ensure_session_lane, reclaim_lane
from dlightrag.engine.agent.run.resource_settlement import attached_resource_update
from dlightrag.engine.agent.session.effects import ToolResultEntry
from dlightrag.engine.agent.session.entries import (
    AssistantMessageEntry,
    SessionEntry,
    ToolResultMessageEntry,
    UserMessageEntry,
)
from dlightrag.engine.agent.session.ids import (
    AttemptId,
    EntryId,
    IntentId,
    LaneId,
    OperationId,
    SessionId,
)
from dlightrag.engine.agent.session.memory import MemoryAgentSessionRepository
from dlightrag.engine.agent.session.operation import (
    OperationCancelled,
    OperationCompleted,
    OperationMeta,
    ProviderRequestPending,
    ToolBatchItem,
    ToolBatchReady,
    ToolEffectPending,
)
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.session.registers import (
    DeleteRegister,
    LaneHead,
    LaneState,
    OperationMetaRegister,
    OperationStateRegister,
    RegisterRecord,
    RequestSnapshot,
    SetRegister,
    ToolArguments,
)
from dlightrag.engine.agent.session.repository import UnrepresentablePayloadError
from dlightrag.engine.agent.session.runtime import (
    AgentSessionRuntime,
    AssembledRequest,
    OperationEffectFailed,
    RuntimeContext,
    ToolEffectResult,
)
from dlightrag.engine.agent.session.transactions import (
    HostDeltaSettlement,
    RegisterConflict,
    RegisterExpectation,
    SessionTransaction,
    TransactionCommit,
)
from dlightrag.engine.agent.tool_content import ToolResourceAttachmentPart, ToolTextPart
from dlightrag.engine.agent.tools.contracts import (
    AgentTool,
    ResourceAttachmentBytes,
    ToolResult,
)
from dlightrag.engine.ai.messages import AssistantTurn, ToolCall
from dlightrag.engine.runtime.blob_chunks import BLOB_CHUNK_BYTES, plan_blob
from dlightrag.engine.runtime.coordinator import RunSession
from dlightrag.engine.runtime.policy import (
    MAX_RECLAIMS_WITHOUT_PROGRESS,
    RUN_ABANDONED_ERROR_KIND,
)
from dlightrag.engine.runtime.records import (
    ClaimedRun,
    PendingArtifact,
    PendingArtifactReference,
    PreparedRunEnvelope,
    RunAccessScope,
)
from dlightrag.engine.runtime.settlements import (
    AgentspaceInventoryUpdate,
    ArtifactAttachmentUpdate,
    CommittedSpillUpdate,
    CompleteBlobDescriptor,
    EffectHostUpdate,
    FetchedResourceSettlementUpdate,
    InventoryPathRecord,
    MemoryOperationSettlement,
    OpaqueEvidenceWrite,
    OpaqueFetchedResourceWrite,
)
from tests.support.in_memory_session_repository import RecordingAgentSessionRepository
from tests.support.pg import PG_CONN_KWARGS, drop_database, skip_without_postgres
from tests.support.reader_gate import reader_of
from tests.support.session_turns import commit_turn

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


_ADMIN: dict[str, Any] = PG_CONN_KWARGS
_TEST_DATABASE = "dlightrag_agent_session_test"
_OWNER = "owner-alpha"
_WORKER = "worker-1"


def _run_envelope(prepared_input: Mapping[str, Any], *, submission_key: str) -> PreparedRunEnvelope:
    return PreparedRunEnvelope(
        run_kind="answer",
        lane="query",
        submitted_by=_OWNER,
        access_scope=RunAccessScope(kind="owner", scope_id=_OWNER),
        submission_key=submission_key,
        request_fingerprint="f" * 64,
        payload=prepared_input,
        accepted_input=prepared_input,
        retention_seconds=365 * 24 * 60 * 60,
    )


class _CountingConnection:
    def __init__(self, connection: Any, calls: list[tuple[str, str, int]]) -> None:
        self._connection = connection
        self._calls = calls

    def transaction(self, **kwargs: Any):
        return self._connection.transaction(**kwargs)

    async def execute(self, query: str, *args: Any) -> str:
        result = await self._connection.execute(query, *args)
        self._calls.append(("execute", query, 0))
        return result

    async def fetch(self, query: str, *args: Any):
        rows = await self._connection.fetch(query, *args)
        self._calls.append(("fetch", query, len(rows)))
        return rows

    async def fetchrow(self, query: str, *args: Any):
        row = await self._connection.fetchrow(query, *args)
        self._calls.append(("fetchrow", query, int(row is not None)))
        return row

    async def fetchval(self, query: str, *args: Any):
        value = await self._connection.fetchval(query, *args)
        self._calls.append(("fetchval", query, int(value is not None)))
        return value


class _CountingPool:
    def __init__(self, pool: Any, calls: list[tuple[str, str, int]]) -> None:
        self._pool = pool
        self._calls = calls

    @asynccontextmanager
    async def acquire(self):
        async with self._pool.acquire() as connection:
            yield _CountingConnection(connection, self._calls)


@pytest.fixture(autouse=True)
async def pool():
    await skip_without_postgres()
    admin = await asyncpg.connect(**_ADMIN)
    try:
        await admin.execute(f'CREATE DATABASE "{_TEST_DATABASE}"')
    except asyncpg.DuplicateDatabaseError:
        pass
    finally:
        await admin.close()
    created = await asyncpg.create_pool(
        **{**_ADMIN, "database": _TEST_DATABASE}, min_size=1, max_size=8
    )
    try:
        yield created
    finally:
        await created.close()
        await drop_database(_TEST_DATABASE)


async def _store(pool) -> PGRunStore:
    store = PGRunStore(pool=pool)
    await store.initialize()
    return store


async def _accept(
    pool,
    *,
    session_id: SessionId | None = None,
    lane_id: LaneId = LaneId.main(),
    source_lane_id: LaneId | None = None,
) -> str:
    """Accept one Run, which stays queued, and return its id."""
    store = await _store(pool)
    run_id = str(uuid.uuid7())
    prepared_input = {
        "agent_session_id": (session_id or SessionId.new()).value,
        "agent_lane_id": lane_id.value,
        "source_lane_id": source_lane_id.value if source_lane_id else None,
        "fingerprint": "f" * 64,
        "query": "question?",
        "workspaces": ["default"],
        "schema_version": 1,
    }
    await store.accept_run(
        envelope=_run_envelope(prepared_input, submission_key=run_id),
        run_id=run_id,
    )
    return run_id


async def _claim(
    pool,
    *,
    session_id: SessionId | None = None,
    lane_id: LaneId = LaneId.main(),
    source_lane_id: LaneId | None = None,
) -> ClaimedRun:
    await _accept(pool, session_id=session_id, lane_id=lane_id, source_lane_id=source_lane_id)
    claimed = await (await _store(pool)).claim_next(worker_id=_WORKER)
    assert claimed is not None
    return claimed


class Args(BaseModel):
    value: str


async def _unused(_args, _runtime) -> ToolResult:
    return ToolResult.text("unused")


_TOOL = AgentTool(
    name="lookup",
    description="lookup",
    input_model=Args,
    execute=_unused,
    replay_policy="never",
)
_PLAN = AgentRunPlan.from_tools([_TOOL], model_role="query", context_policy_revision="context-v1")


class Effects:
    def __init__(self, *, session_id: SessionId) -> None:
        self._session_id = session_id
        self.turns = [
            AssistantTurn(
                text="",
                tool_calls=(ToolCall("c1", "lookup", {"value": "x"}),),
                stop_reason="tool_use",
            ),
            AssistantTurn(text="done", tool_calls=(), stop_reason="stop"),
        ]

    async def assemble_request(
        self, context: RuntimeContext, *, compaction_declined: bool = False
    ) -> AssembledRequest:
        return AssembledRequest(
            RequestSnapshot.from_values(
                operation_id=context.operation_id,
                turn_number=getattr(context.state, "turn_count", 0) + 1,
                plan_digest=context.meta.plan_digest,
                model_role="query",
                messages=[{"role": "user", "content": "exact"}],
                tools=[],
                tool_choice="auto",
                max_tokens=100,
            )
        )

    async def call_provider(
        self,
        context: RuntimeContext,
        request: RequestSnapshot,
        attempt_id: AttemptId,
        emit_ephemeral,
    ) -> AssistantTurn:
        del context, request, attempt_id, emit_ephemeral
        return self.turns.pop(0)

    async def execute_tool(
        self,
        context: RuntimeContext,
        item: ToolBatchItem,
        arguments: Mapping[str, Any],
        attempt_id: AttemptId,
        emit_ephemeral,
        in_source_order,
    ) -> ToolEffectResult[EffectHostUpdate]:
        del context, arguments, attempt_id, emit_ephemeral, in_source_order
        assert item.intent_id is not None
        content = b"evidence"
        evidence = OpaqueEvidenceWrite(
            session_id=self._session_id.value,
            intent_id=item.intent_id.value,
            result_ordinal=0,
            content_digest=hashlib.sha256(content).hexdigest(),
            locator_digest=hashlib.sha256(b"locator").hexdigest(),
            content=content,
            locator=b"locator",
        )
        return ToolEffectResult(
            ToolResultEntry.text(
                tool_name=item.tool_name,
                call_id=item.call_id,
                outcome="succeeded",
                text="found",
            ),
            EffectHostUpdate(evidence=(evidence,)),
        )

    async def compact(self, context: RuntimeContext, attempt: int):
        del context, attempt
        raise AssertionError("compaction not expected")


async def _drive(adapter, *, session_id: SessionId, fencing_epoch: int):
    runtime = AgentSessionRuntime(
        repository=adapter,
        effects=Effects(session_id=session_id),
        tools=[_TOOL],
        fencing_epoch=fencing_epoch,
        holder="run",
    )
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key=f"parity:{session_id.value}",
        content="question",
        plan=_PLAN,
    )
    final = await runtime.drive(
        session_id=session_id,
        operation_id=accepted.operation_id,
    )
    assert isinstance(final.state, OperationCompleted)
    return await adapter.load(session_id)


async def _seed_transaction_session(
    store, session_id: SessionId, fencing_epoch: int
) -> TransactionCommit:
    root = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        content="question",
    )
    head = LaneHead(LaneId.main(), root.entry_id)
    state = LaneState(LaneId.main())
    outcome = await store.transact(
        session_id=session_id,
        fencing_epoch=fencing_epoch,
        transaction=SessionTransaction.from_parts(
            entries=[root],
            register_writes=[SetRegister(head), SetRegister(state)],
            expectations=[
                RegisterExpectation(head.ref, None),
                RegisterExpectation(state.ref, None),
            ],
        ),
    )
    assert isinstance(outcome, TransactionCommit)
    return outcome


async def _append_lane_entry(
    store,
    session_id: SessionId,
    lane_id: LaneId,
    expected_head: RegisterRecord,
    entry: SessionEntry,
    *,
    fencing_epoch: int,
):
    assert isinstance(expected_head.value, LaneHead)
    placed = replace(entry, parent_entry_id=expected_head.value.entry_id)
    return await store.transact(
        session_id=session_id,
        fencing_epoch=fencing_epoch,
        transaction=SessionTransaction.from_parts(
            entries=[placed],
            register_writes=[SetRegister(LaneHead(lane_id, placed.entry_id))],
            expectations=[RegisterExpectation(expected_head.ref, expected_head.sequence)],
        ),
    )


async def _append_transaction_entry(
    store,
    session_id: SessionId,
    entry: SessionEntry,
    *,
    fencing_epoch: int,
    intent_id: IntentId | None = None,
    host_delta: EffectHostUpdate | None = None,
):
    snapshot = await store.load(session_id)
    head = snapshot.tree.lane().head
    placed = replace(entry, parent_entry_id=head.value.entry_id)
    outcome = await store.transact(
        session_id=session_id,
        fencing_epoch=fencing_epoch,
        transaction=SessionTransaction.from_parts(
            entries=[placed],
            register_writes=[SetRegister(LaneHead(LaneId.main(), placed.entry_id))],
            expectations=[RegisterExpectation(head.ref, head.sequence)],
            host_delta=(
                HostDeltaSettlement(intent_id, host_delta)
                if intent_id is not None and host_delta is not None
                else None
            ),
        ),
    )
    return outcome


def _tool_result(
    session_id: SessionId,
    intent_id: IntentId,
    *,
    parts=None,
    entry_id: EntryId | None = None,
    tool_name: str = "lookup",
) -> ToolResultMessageEntry:
    return ToolResultMessageEntry(
        entry_id=entry_id or EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        result=ToolResultEntry(
            tool_name=tool_name,
            call_id="c1",
            outcome="succeeded",
            parts=parts or (ToolTextPart("found"),),
        ),
        intent_id=intent_id,
        source_index=0,
        contract_version=1,
        input_schema_digest="a" * 64,
        replay_policy="never",
        attempt_id=AttemptId.new(),
        effective_input_digest="b" * 64,
    )


def _claimed_session(claimed: ClaimedRun) -> SessionId:
    assert claimed.run.prepared_input is not None
    return SessionId(str(claimed.run.prepared_input["agent_session_id"]))


async def _progress(pool, run_id: str) -> int:
    async with pool.acquire() as conn:
        value = await conn.fetchval(
            "SELECT durable_progress_version FROM dlightrag_runs"
            " WHERE owner_id = $1 AND run_id = $2",
            _OWNER,
            uuid.UUID(run_id),
        )
    return int(value)


async def test_agent_session_runtime_memory_and_pg_have_atomic_state_parity(pool) -> None:
    claimed = await _claim(pool)
    pg = claimed.execution.session_repository
    memory = RecordingAgentSessionRepository[EffectHostUpdate](
        fencing_epoch=claimed.execution.fencing_epoch
    )
    memory_id = SessionId.new()
    pg_id = _claimed_session(claimed)
    memory_snapshot = await _drive(
        memory,
        session_id=memory_id,
        fencing_epoch=claimed.execution.fencing_epoch,
    )
    pg_snapshot = await _drive(
        pg,
        session_id=pg_id,
        fencing_epoch=claimed.execution.fencing_epoch,
    )
    assert (
        [entry.entry_type for entry in memory_snapshot.entries]
        == [entry.entry_type for entry in pg_snapshot.entries]
        == ["user_message", "assistant_message", "tool_result", "assistant_message"]
    )
    assert [record.ref.kind for record in memory_snapshot.registers] == [
        record.ref.kind for record in pg_snapshot.registers
    ]
    assert memory_snapshot.commit_sequence == pg_snapshot.commit_sequence
    assert len(memory.applied_host_deltas(memory_id)) == 1
    async with pool.acquire() as conn:
        assert await conn.fetchval("SELECT count(*) FROM dlightrag_answer_evidence") == 1


async def test_a_read_only_group_pends_and_recovers_through_postgres(pool) -> None:
    """A group's one pending record decodes from PostgreSQL and recovers call by call."""
    read_only = AgentTool(
        name="lookup",
        description="lookup",
        input_model=Args,
        execute=_unused,
        replay_policy="replayable",
        read_only=True,
    )
    plan = AgentRunPlan.from_tools([read_only], model_role="query", context_policy_revision="v1")

    class CrashBesideNeighbour(Effects):
        def __init__(self, *, session_id: SessionId, turns: list[AssistantTurn]) -> None:
            super().__init__(session_id=session_id)
            self.turns = turns
            self.attempts: list[AttemptId] = []
            self.third_finished = asyncio.Event()
            self.crash = True

        async def execute_tool(
            self,
            context: RuntimeContext,
            item: ToolBatchItem,
            arguments: Mapping[str, Any],
            attempt_id: AttemptId,
            emit_ephemeral,
            in_source_order,
        ) -> ToolEffectResult[EffectHostUpdate]:
            self.attempts.append(attempt_id)
            if self.crash and item.source_index == 1:
                await self.third_finished.wait()
                raise asyncio.CancelledError  # the worker dies mid-effect
            if item.source_index == 2:
                self.third_finished.set()
            await in_source_order()
            assert item.intent_id is not None
            # Each settlement persists the ledger as its call left it.
            content = f"evidence through call {item.source_index}".encode()
            return ToolEffectResult(
                ToolResultEntry.text(
                    tool_name=item.tool_name,
                    call_id=item.call_id,
                    outcome="succeeded",
                    text=f"found {arguments['value']}",
                ),
                EffectHostUpdate(
                    evidence=(
                        OpaqueEvidenceWrite(
                            session_id=session_id.value,
                            intent_id=item.intent_id.value,
                            result_ordinal=0,
                            content_digest=hashlib.sha256(content).hexdigest(),
                            locator_digest=hashlib.sha256(b"locator").hexdigest(),
                            content=content,
                            locator=b"locator",
                        ),
                    )
                ),
            )

    claimed = await _claim(pool)
    repository = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    calls = tuple(ToolCall(f"c{index}", "lookup", {"value": str(index)}) for index in range(3))
    first = CrashBesideNeighbour(
        session_id=session_id,
        turns=[AssistantTurn(text="", tool_calls=calls, stop_reason="tool_use")],
    )
    runtime = AgentSessionRuntime(
        repository=repository, effects=first, tools=[read_only], fencing_epoch=epoch, holder="run"
    )
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="read-only-group",
        content="question",
        plan=plan,
    )
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(
            runtime.drive(session_id=session_id, operation_id=accepted.operation_id), timeout=10
        )

    recovered = CrashBesideNeighbour(
        session_id=session_id,
        turns=[AssistantTurn(text="done", tool_calls=(), stop_reason="stop")],
    )
    recovered.crash = False
    fresh = AgentSessionRuntime(
        repository=repository,
        effects=recovered,
        tools=[read_only],
        fencing_epoch=epoch,
        holder="run",
    )
    pending = (await fresh.restore(session_id=session_id, operation_id=accepted.operation_id)).state
    # Purely read-only + replayable batches skip the pre-call ToolEffectPending barrier and
    # recover cleanly from ToolBatchReady at the first unsettled source index.
    assert isinstance(pending, ToolBatchReady)
    assert pending.next_source_index == 1

    final = await fresh.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert isinstance(final.state, OperationCompleted)
    results = [
        entry
        for entry in (await repository.load(session_id)).entries
        if isinstance(entry, ToolResultMessageEntry)
    ]
    assert [entry.source_index for entry in results] == [0, 1, 2]
    assert {entry.result.outcome for entry in results} == {"succeeded"}
    assert results[0].attempt_id == first.attempts[0]
    assert [entry.attempt_id for entry in results[1:]] == recovered.attempts
    async with pool.acquire() as conn:
        stored = await conn.fetch(
            "SELECT content FROM dlightrag_answer_evidence WHERE session_id = $1"
            " ORDER BY created_at",
            uuid.UUID(session_id.value),
        )
    # Call 0 persisted before the crash; calls 1 & 2 recover concurrently and coalesce their
    # cumulative evidence snapshot into one atomic group-commit row ("evidence through call 2").
    assert [bytes(row["content"]) for row in stored] == [
        b"evidence through call 0",
        b"evidence through call 2",
    ]
    assert isinstance(repository, PGAgentSessionRepository)
    latest = await repository.load_latest_evidence(session_id)
    assert latest is not None and latest.content == b"evidence through call 2"


async def test_a_read_only_never_group_pends_and_recovers_through_postgres(pool) -> None:
    """A read-only group with ``replay_policy='never'`` still commits ToolEffectPending before
    execution and settles interrupted positions as ``outcome_unknown`` on recovery."""
    read_only_never = AgentTool(
        name="lookup",
        description="lookup",
        input_model=Args,
        execute=_unused,
        replay_policy="never",
        read_only=True,
    )
    plan = AgentRunPlan.from_tools(
        [read_only_never], model_role="query", context_policy_revision="v1"
    )

    class CrashBesideNeighbour(Effects):
        def __init__(self, *, session_id: SessionId, turns: list[AssistantTurn]) -> None:
            super().__init__(session_id=session_id)
            self.turns = turns
            self.attempts: list[AttemptId] = []
            self.third_finished = asyncio.Event()
            self.crash = True

        async def execute_tool(
            self,
            context: RuntimeContext,
            item: ToolBatchItem,
            arguments: Mapping[str, Any],
            attempt_id: AttemptId,
            emit_ephemeral,
            in_source_order,
        ) -> ToolEffectResult[EffectHostUpdate]:
            self.attempts.append(attempt_id)
            if self.crash and item.source_index == 1:
                await self.third_finished.wait()
                raise asyncio.CancelledError
            if item.source_index == 2:
                self.third_finished.set()
            await in_source_order()
            return ToolEffectResult(
                ToolResultEntry.text(
                    tool_name=item.tool_name,
                    call_id=item.call_id,
                    outcome="succeeded",
                    text=f"found {arguments['value']}",
                ),
                None,
            )

    claimed = await _claim(pool)
    repository = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    calls = tuple(ToolCall(f"c{index}", "lookup", {"value": str(index)}) for index in range(3))
    first = CrashBesideNeighbour(
        session_id=session_id,
        turns=[AssistantTurn(text="", tool_calls=calls, stop_reason="tool_use")],
    )
    runtime = AgentSessionRuntime(
        repository=repository,
        effects=first,
        tools=[read_only_never],
        fencing_epoch=epoch,
        holder="run",
    )
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="read-only-never-group",
        content="question",
        plan=plan,
    )
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(
            runtime.drive(session_id=session_id, operation_id=accepted.operation_id), timeout=10
        )

    recovered = CrashBesideNeighbour(
        session_id=session_id,
        turns=[AssistantTurn(text="done", tool_calls=(), stop_reason="stop")],
    )
    recovered.crash = False
    fresh = AgentSessionRuntime(
        repository=repository,
        effects=recovered,
        tools=[read_only_never],
        fencing_epoch=epoch,
        holder="run",
    )
    pending = (await fresh.restore(session_id=session_id, operation_id=accepted.operation_id)).state
    assert isinstance(pending, ToolEffectPending)
    assert (pending.source_index, pending.attempt_id) == (1, first.attempts[1])
    assert pending.concurrent_attempt_ids == (first.attempts[2],)

    final = await fresh.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    results = [
        entry
        for entry in (await repository.load(session_id)).entries
        if isinstance(entry, ToolResultMessageEntry)
    ]
    assert [(entry.source_index, entry.result.outcome) for entry in results] == [
        (0, "succeeded"),
        (1, "outcome_unknown"),
        (2, "outcome_unknown"),
    ]
    assert recovered.attempts == []


async def test_transact_query_work_is_constant_with_large_retained_session(pool) -> None:
    claimed = await _claim(pool)
    epoch = claimed.execution.fencing_epoch
    run_id = uuid.UUID(claimed.run.run_id)

    def repository(operation_pool: Any) -> PGAgentSessionRepository:
        return PGAgentSessionRepository(
            pool=operation_pool,
            owner_id=_OWNER,
            run_id=run_id,
            worker_id=_WORKER,
            lease_owner=_WORKER,
            fencing_epoch=epoch,
        )

    store = repository(pool)
    small_id = SessionId.new()
    large_id = SessionId.new()
    small_root = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=small_id,
        timestamp=datetime.now(UTC),
        content="small root",
    )
    small_head = LaneHead(LaneId.main(), small_root.entry_id)
    small_seed = await store.transact(
        session_id=small_id,
        fencing_epoch=epoch,
        transaction=SessionTransaction.from_parts(
            entries=[small_root],
            register_writes=[SetRegister(small_head), SetRegister(LaneState(LaneId.main()))],
            expectations=[
                RegisterExpectation(small_head.ref, None),
                RegisterExpectation(LaneState(LaneId.main()).ref, None),
            ],
        ),
    )
    assert isinstance(small_seed, TransactionCommit)

    large_entries: list[UserMessageEntry] = []
    parent_id: EntryId | None = None
    for index in range(1000):
        entry = UserMessageEntry(
            entry_id=EntryId.new(),
            session_id=large_id,
            timestamp=datetime.now(UTC),
            content=f"retained {index}",
            parent_entry_id=parent_id,
        )
        large_entries.append(entry)
        parent_id = entry.entry_id
    assert parent_id is not None
    large_head = LaneHead(LaneId.main(), parent_id)
    large_seed = await store.transact(
        session_id=large_id,
        fencing_epoch=epoch,
        transaction=SessionTransaction.from_parts(
            entries=large_entries,
            register_writes=[SetRegister(large_head), SetRegister(LaneState(LaneId.main()))],
            expectations=[
                RegisterExpectation(large_head.ref, None),
                RegisterExpectation(LaneState(LaneId.main()).ref, None),
            ],
        ),
    )
    assert isinstance(large_seed, TransactionCommit)
    assert large_seed.appended_sequences == tuple(range(1, 1001))

    large_payload = "x" * 250_000
    operation_id = OperationId.new()
    operation = OperationMetaRegister(
        OperationMeta(
            operation_id=operation_id,
            lane_id=LaneId.main(),
            idempotency_key="large-operation",
            acceptance_digest="a" * 64,
            plan_json=json.dumps({"payload": large_payload}),
            plan_digest="b" * 64,
        )
    )
    request = RequestSnapshot.from_values(
        operation_id=operation_id,
        turn_number=1,
        plan_digest="b" * 64,
        model_role="query",
        messages=[{"role": "user", "content": large_payload}],
        tools=[{"name": "large", "description": large_payload}],
        tool_choice="auto",
        max_tokens=1,
    )
    tool_arguments = ToolArguments(
        intent_id=IntentId.new(),
        canonical_input=json.dumps(
            {"payload": large_payload}, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ),
    )
    unrelated = await store.transact(
        session_id=large_id,
        fencing_epoch=epoch,
        transaction=SessionTransaction.from_parts(
            register_writes=[
                SetRegister(operation),
                SetRegister(request),
                SetRegister(tool_arguments),
            ],
            expectations=[
                RegisterExpectation(operation.ref, None),
                RegisterExpectation(request.ref, None),
                RegisterExpectation(tool_arguments.ref, None),
            ],
        ),
    )
    assert isinstance(unrelated, TransactionCommit)

    async def measured_append(
        session_id: SessionId, parent: EntryId, expected_head_sequence: int
    ) -> tuple[list[tuple[str, str, int]], TransactionCommit]:
        calls: list[tuple[str, str, int]] = []
        measured = repository(cast(Any, _CountingPool(pool, calls)))
        entry = UserMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=datetime.now(UTC),
            content="one delta",
            parent_entry_id=parent,
        )
        outcome = await measured.transact(
            session_id=session_id,
            fencing_epoch=epoch,
            transaction=SessionTransaction.from_parts(
                entries=[entry],
                register_writes=[SetRegister(LaneHead(LaneId.main(), entry.entry_id))],
                expectations=[RegisterExpectation(small_head.ref, expected_head_sequence)],
            ),
        )
        assert isinstance(outcome, TransactionCommit)
        return calls, outcome

    small_calls, small_commit = await measured_append(small_id, small_root.entry_id, 1)
    large_calls, large_commit = await measured_append(large_id, parent_id, 1)

    # Skipping redundant _CREATE_SESSION on existing sessions keeps per-txn queries at 9.
    assert len(small_calls) == len(large_calls) == 9
    assert sum(rows for _method, _query, rows in small_calls) == 6
    assert sum(rows for _method, _query, rows in large_calls) == 6
    assert small_commit.appended_sequences == (2,)
    assert large_commit.appended_sequences == (1001,)
    for method, query, _rows in large_calls:
        if method == "fetch" and "dlightrag_agent_session_entries" in query:
            assert "entry_id = ANY($3::uuid[])" in query
        if method == "fetch" and "dlightrag_agent_session_registers" in query:
            assert "register_key = ANY($3::text[])" in query or "WITH expected" in query


async def test_pg_refresh_is_bounded_gap_free_and_metadata_only_when_unchanged(pool) -> None:
    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)
    seeded = await store.load(session_id)
    root = seeded.entries[0]

    branch_id = LaneId.new()
    branch_head = LaneHead(branch_id, root.entry_id)
    branch_state = LaneState(branch_id)
    branch_commit = await store.transact(
        session_id=session_id,
        fencing_epoch=epoch,
        transaction=SessionTransaction.from_parts(
            register_writes=[SetRegister(branch_head), SetRegister(branch_state)],
            expectations=[
                RegisterExpectation(branch_head.ref, None),
                RegisterExpectation(branch_state.ref, None),
            ],
        ),
    )
    assert isinstance(branch_commit, TransactionCommit)
    previous = await store.load(session_id)

    second = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        content="second",
        parent_entry_id=root.entry_id,
    )
    third = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        content="third",
        parent_entry_id=second.entry_id,
    )
    appended = await store.transact(
        session_id=session_id,
        fencing_epoch=epoch,
        transaction=SessionTransaction.from_parts(
            entries=[second, third],
            register_writes=[SetRegister(LaneHead(LaneId.main(), third.entry_id))],
            expectations=[
                RegisterExpectation(
                    LaneHead(LaneId.main(), root.entry_id).ref,
                    seeded.tree.lane().head.sequence,
                )
            ],
        ),
    )
    assert isinstance(appended, TransactionCommit)
    assert appended.appended_sequences == (2, 3)
    deleted = await store.transact(
        session_id=session_id,
        fencing_epoch=epoch,
        transaction=SessionTransaction.from_parts(
            register_writes=[
                DeleteRegister(branch_head.ref),
                DeleteRegister(branch_state.ref),
            ],
            expectations=[
                RegisterExpectation(branch_head.ref, branch_commit.commit_sequence),
                RegisterExpectation(branch_state.ref, branch_commit.commit_sequence),
            ],
        ),
    )
    assert isinstance(deleted, TransactionCommit)

    calls: list[tuple[str, str, int]] = []
    measured = PGAgentSessionRepository(
        pool=cast(Any, _CountingPool(pool, calls)),
        owner_id=_OWNER,
        run_id=uuid.UUID(claimed.run.run_id),
        worker_id=_WORKER,
        lease_owner=_WORKER,
        fencing_epoch=epoch,
    )
    refreshed = await measured.refresh(session_id, previous=previous)

    assert [entry.sequence for entry in refreshed.entries] == [1, 2, 3]
    assert len({entry.entry_id for entry in refreshed.entries}) == 3
    assert refreshed.entries[0] is previous.entries[0]
    assert not any(record.ref.key == branch_id.value for record in refreshed.registers)
    delta_calls = [
        call
        for call in calls
        if call[0] == "fetch" and "dlightrag_agent_session_entries" in call[1]
    ]
    assert len(delta_calls) == 1
    assert "sequence > $3 AND sequence <= $4" in delta_calls[0][1]
    assert delta_calls[0][2] == 2
    assert (
        sum(
            1
            for method, query, _rows in calls
            if method == "fetch" and "dlightrag_agent_session_registers" in query
        )
        == 1
    )

    calls.clear()
    unchanged = await measured.refresh(session_id, previous=refreshed)
    assert unchanged is refreshed
    assert [(method, rows) for method, _query, rows in calls] == [("fetchrow", 1)]

    with pytest.raises(ValueError, match="another Session"):
        await measured.refresh(SessionId.new(), previous=refreshed)
    ahead = replace(refreshed, commit_sequence=refreshed.commit_sequence + 1)
    with pytest.raises(ValueError, match="regressed"):
        await measured.refresh(session_id, previous=ahead)


@pytest.mark.parametrize(
    ("corruption", "match"),
    [
        pytest.param(
            "DELETE FROM dlightrag_agent_session_entries"
            " WHERE owner_id = $1 AND session_id = $2 AND sequence = 3",
            "not gap-free",
            id="missing-entry",
        ),
        pytest.param(
            "UPDATE dlightrag_agent_sessions SET commit_sequence = 0"
            " WHERE owner_id = $1 AND session_id = $2",
            "regressed",
            id="regressed-cursor",
        ),
    ],
)
async def test_pg_refresh_refuses_a_gapped_or_regressed_session(
    pool, corruption: str, match: str
) -> None:
    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)
    previous = await store.load(session_id)
    for content in ("second", "third"):
        appended = await _append_transaction_entry(
            store,
            session_id,
            UserMessageEntry(
                entry_id=EntryId.new(),
                session_id=session_id,
                timestamp=datetime.now(UTC),
                content=content,
            ),
            fencing_epoch=epoch,
        )
        assert isinstance(appended, TransactionCommit)
    async with pool.acquire() as conn:
        await conn.execute(corruption, _OWNER, uuid.UUID(session_id.value))

    with pytest.raises(ValueError, match=match):
        await store.refresh(session_id, previous=previous)


class _PausedAfterFirstRead:
    """One connection that parks its reader after the first statement until released."""

    def __init__(self, connection: Any, first_read: asyncio.Event, release: asyncio.Event) -> None:
        self._connection = connection
        self._first_read = first_read
        self._release = release

    def transaction(self, **kwargs: Any):
        return self._connection.transaction(**kwargs)

    async def _read(self, method: str, query: str, *args: Any) -> Any:
        result = await getattr(self._connection, method)(query, *args)
        if not self._first_read.is_set():
            self._first_read.set()
            await self._release.wait()
        return result

    async def fetch(self, query: str, *args: Any):
        return await self._read("fetch", query, *args)

    async def fetchrow(self, query: str, *args: Any):
        return await self._read("fetchrow", query, *args)

    async def fetchval(self, query: str, *args: Any):
        return await self._read("fetchval", query, *args)


class _PausedPool:
    def __init__(self, pool: Any, first_read: asyncio.Event, release: asyncio.Event) -> None:
        self._pool = pool
        self._first_read = first_read
        self._release = release

    @asynccontextmanager
    async def acquire(self):
        async with self._pool.acquire() as connection:
            yield _PausedAfterFirstRead(connection, self._first_read, self._release)


@pytest.mark.parametrize("read", ["load", "refresh"])
async def test_pg_a_session_read_sees_one_commit_while_another_lands(pool, read: str) -> None:
    """Metadata, Entries and registers come from one snapshot, whatever commits between."""
    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)
    previous = await store.load(session_id)

    def entry(content: str) -> UserMessageEntry:
        return UserMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=datetime.now(UTC),
            content=content,
        )

    second = await _append_transaction_entry(
        store, session_id, entry("second"), fencing_epoch=epoch
    )
    assert isinstance(second, TransactionCommit)

    first_read = asyncio.Event()
    release = asyncio.Event()
    reader = PGAgentSessionRepository(
        pool=cast(Any, _PausedPool(pool, first_read, release)),
        owner_id=_OWNER,
        run_id=uuid.UUID(claimed.run.run_id),
        worker_id=_WORKER,
        lease_owner=_WORKER,
        fencing_epoch=epoch,
    )
    reading = asyncio.create_task(
        reader.load(session_id) if read == "load" else reader.refresh(session_id, previous=previous)
    )
    # The reader has read the Session's metadata; a third Entry and its LaneHead
    # commit before it reads anything else.
    await asyncio.wait_for(first_read.wait(), timeout=10)
    third = await _append_transaction_entry(store, session_id, entry("third"), fencing_epoch=epoch)
    assert isinstance(third, TransactionCommit)
    release.set()
    snapshot = await asyncio.wait_for(reading, timeout=10)

    assert snapshot.commit_sequence == second.commit_sequence
    assert [item.sequence for item in snapshot.entries] == [1, 2]
    entry_ids = {item.entry_id for item in snapshot.entries}
    heads = [record.value for record in snapshot.registers if isinstance(record.value, LaneHead)]
    assert heads
    assert all(head.entry_id in entry_ids for head in heads)


class _MergeJoinPool:
    def __init__(self, pool: Any) -> None:
        self._pool = pool

    @asynccontextmanager
    async def acquire(self):
        async with self._pool.acquire() as connection:
            await connection.execute("SET enable_nestloop = off; SET enable_hashjoin = off")
            yield connection


async def test_pg_register_conflict_names_the_first_stale_expectation(pool) -> None:
    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    seeded = await _seed_transaction_session(store, session_id, epoch)
    state = LaneState(LaneId.main())
    head = LaneHead(LaneId.main(), None)
    # Advance the main state alone, so the two main registers hold different sequences.
    moved = await store.transact(
        session_id=session_id,
        fencing_epoch=epoch,
        transaction=SessionTransaction.from_parts(
            register_writes=[SetRegister(state)],
            expectations=[RegisterExpectation(state.ref, seeded.commit_sequence)],
        ),
    )
    assert isinstance(moved, TransactionCommit)
    missing_branch = LaneHead(LaneId.new(), None)
    # A planner that may neither nest loops nor hash joins merges on the register
    # keys, so rows come back in key order unless the product asks for list order.
    merging = PGAgentSessionRepository(
        pool=cast(Any, _MergeJoinPool(pool)),
        owner_id=_OWNER,
        run_id=uuid.UUID(claimed.run.run_id),
        worker_id=_WORKER,
        lease_owner=_WORKER,
        fencing_epoch=epoch,
    )

    # The state expectation holds; the head one is the first stale one. They are listed
    # against the registers' own order, so judging an expectation by another
    # register's row blames the wrong register or reads the wrong sequence.
    outcome = await merging.transact(
        session_id=session_id,
        fencing_epoch=epoch,
        transaction=SessionTransaction.from_parts(
            register_writes=[SetRegister(state)],
            expectations=[
                RegisterExpectation(state.ref, moved.commit_sequence),
                RegisterExpectation(head.ref, moved.commit_sequence),
                RegisterExpectation(missing_branch.ref, moved.commit_sequence),
            ],
        ),
    )

    assert outcome == RegisterConflict(
        ref=head.ref,
        expected_sequence=moved.commit_sequence,
        current_sequence=seeded.commit_sequence,
    )


async def test_pg_an_unchanged_ledger_snapshot_is_stored_once(pool) -> None:
    """A Tool that adds no Evidence must not store another copy of the whole ledger."""
    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)

    # The last snapshot repeats an earlier one but not the latest, so it is stored again.
    for ledger in (b'{"ledger": 1}', b'{"ledger": 1}', b'{"ledger": 2}', b'{"ledger": 1}'):
        intent_id = IntentId.new()
        snapshot = OpaqueEvidenceWrite(
            session_id=session_id.value,
            intent_id=intent_id.value,
            result_ordinal=0,
            content_digest=hashlib.sha256(ledger).hexdigest(),
            locator_digest=hashlib.sha256(b"{}").hexdigest(),
            content=ledger,
            locator=b"{}",
        )
        settled = await _append_transaction_entry(
            store,
            session_id,
            _tool_result(session_id, intent_id),
            fencing_epoch=epoch,
            intent_id=intent_id,
            host_delta=EffectHostUpdate(evidence=(snapshot,)),
        )
        assert isinstance(settled, TransactionCommit)

    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT content FROM dlightrag_answer_evidence"
            " WHERE owner_id = $1 AND run_id = $2 ORDER BY created_at",
            _OWNER,
            uuid.UUID(claimed.run.run_id),
        )
    assert [bytes(row["content"]) for row in rows] == [
        b'{"ledger": 1}',
        b'{"ledger": 2}',
        b'{"ledger": 1}',
    ]


async def test_pg_entry_delta_validation_regressions(pool) -> None:
    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)
    snapshot = await store.load(session_id)
    root = snapshot.entries[0]
    main = snapshot.tree.lane().head

    first = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        content="first",
        parent_entry_id=root.entry_id,
    )
    second = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        content="second",
        parent_entry_id=first.entry_id,
    )
    chain = await store.transact(
        session_id=session_id,
        fencing_epoch=epoch,
        transaction=SessionTransaction.from_parts(
            entries=[first, second],
            register_writes=[SetRegister(LaneHead(LaneId.main(), second.entry_id))],
            expectations=[RegisterExpectation(main.ref, main.sequence)],
        ),
    )
    assert isinstance(chain, TransactionCommit)
    assert chain.appended_sequences == (2, 3)
    pg_snapshot = await store.load(session_id)
    current_head = pg_snapshot.tree.lane().head

    memory = MemoryAgentSessionRepository[EffectHostUpdate](fencing_epoch=epoch)
    memory_seed = await memory.transact(
        session_id=session_id,
        fencing_epoch=epoch,
        transaction=SessionTransaction.from_parts(
            entries=[root],
            register_writes=[
                SetRegister(LaneHead(LaneId.main(), root.entry_id)),
                SetRegister(LaneState(LaneId.main())),
            ],
            expectations=[
                RegisterExpectation(LaneHead(LaneId.main(), root.entry_id).ref, None),
                RegisterExpectation(LaneState(LaneId.main()).ref, None),
            ],
        ),
    )
    assert isinstance(memory_seed, TransactionCommit)
    memory_chain = await memory.transact(
        session_id=session_id,
        fencing_epoch=epoch,
        transaction=SessionTransaction.from_parts(
            entries=[first, second],
            register_writes=[SetRegister(LaneHead(LaneId.main(), second.entry_id))],
            expectations=[RegisterExpectation(main.ref, main.sequence)],
        ),
    )
    assert isinstance(memory_chain, TransactionCommit)
    assert await memory.load(session_id) == pg_snapshot

    missing = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        content="missing",
        parent_entry_id=EntryId.new(),
    )
    with pytest.raises(ValueError, match="parent is missing"):
        await store.transact(
            session_id=session_id,
            fencing_epoch=epoch,
            transaction=SessionTransaction.from_parts(
                entries=[missing],
                register_writes=[SetRegister(LaneHead(LaneId.main(), missing.entry_id))],
                expectations=[RegisterExpectation(current_head.ref, current_head.sequence)],
            ),
        )

    later_root = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        content="second root",
    )
    with pytest.raises(ValueError, match="only the first Session Entry can be a root"):
        await store.transact(
            session_id=session_id,
            fencing_epoch=epoch,
            transaction=SessionTransaction.from_parts(
                entries=[later_root],
                register_writes=[SetRegister(LaneHead(LaneId.main(), later_root.entry_id))],
                expectations=[RegisterExpectation(current_head.ref, current_head.sequence)],
            ),
        )

    duplicate_id = EntryId.new()
    duplicate_first = replace(first, entry_id=duplicate_id, parent_entry_id=second.entry_id)
    duplicate_second = replace(second, entry_id=duplicate_id, parent_entry_id=duplicate_id)
    with pytest.raises(ValueError, match="identity already exists"):
        await store.transact(
            session_id=session_id,
            fencing_epoch=epoch,
            transaction=SessionTransaction.from_parts(
                entries=[duplicate_first, duplicate_second],
                register_writes=[SetRegister(LaneHead(LaneId.main(), duplicate_id))],
                expectations=[RegisterExpectation(current_head.ref, current_head.sequence)],
            ),
        )

    existing = replace(first, entry_id=root.entry_id, parent_entry_id=second.entry_id)
    with pytest.raises(ValueError, match="identity already exists"):
        await store.transact(
            session_id=session_id,
            fencing_epoch=epoch,
            transaction=SessionTransaction.from_parts(
                entries=[existing],
                register_writes=[SetRegister(LaneHead(LaneId.main(), existing.entry_id))],
                expectations=[RegisterExpectation(current_head.ref, current_head.sequence)],
            ),
        )


async def test_pg_lane_pair_create_delete_and_archived_advance(pool) -> None:
    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)
    snapshot = await store.load(session_id)
    root_id = snapshot.entries[0].entry_id
    branch_id = LaneId.new()
    branch_head = LaneHead(branch_id, root_id)
    branch_state = LaneState(branch_id, archived=True)
    with pytest.raises(ValueError, match="complete main and Lane pairs"):
        await store.transact(
            session_id=session_id,
            fencing_epoch=epoch,
            transaction=SessionTransaction.from_parts(
                register_writes=[SetRegister(branch_head)],
                expectations=[RegisterExpectation(branch_head.ref, None)],
            ),
        )

    created = await store.transact(
        session_id=session_id,
        fencing_epoch=epoch,
        transaction=SessionTransaction.from_parts(
            register_writes=[SetRegister(branch_head), SetRegister(branch_state)],
            expectations=[
                RegisterExpectation(branch_head.ref, None),
                RegisterExpectation(branch_state.ref, None),
            ],
        ),
    )
    assert isinstance(created, TransactionCommit)

    branch_entry = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        content="archived write",
        parent_entry_id=root_id,
    )
    with pytest.raises(ValueError, match="archived Lane"):
        await store.transact(
            session_id=session_id,
            fencing_epoch=epoch,
            transaction=SessionTransaction.from_parts(
                entries=[branch_entry],
                register_writes=[SetRegister(LaneHead(branch_id, branch_entry.entry_id))],
                expectations=[RegisterExpectation(branch_head.ref, created.commit_sequence)],
            ),
        )

    deleted = await store.transact(
        session_id=session_id,
        fencing_epoch=epoch,
        transaction=SessionTransaction.from_parts(
            register_writes=[DeleteRegister(branch_head.ref), DeleteRegister(branch_state.ref)],
            expectations=[
                RegisterExpectation(branch_head.ref, created.commit_sequence),
                RegisterExpectation(branch_state.ref, created.commit_sequence),
            ],
        ),
    )
    assert isinstance(deleted, TransactionCommit)
    after = await store.load(session_id)
    assert all(record.ref.key != branch_id.value for record in after.registers)


# A Session whose stored main pair lost a half, or both halves, refuses every
# transaction, even one that touches no Lane, and the refusal writes nothing.
@pytest.mark.parametrize(
    "missing",
    [
        pytest.param(("lane_state",), id="one-sided-main"),
        pytest.param(("lane_head", "lane_state"), id="no-main"),
    ],
)
async def test_pg_every_transaction_needs_the_complete_main_lane_pair(
    pool, missing: tuple[str, ...]
) -> None:
    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)
    async with pool.acquire() as conn:
        await conn.execute(
            "DELETE FROM dlightrag_agent_session_registers"
            " WHERE owner_id = $1 AND session_id = $2 AND register_kind = ANY($3::text[])",
            _OWNER,
            uuid.UUID(session_id.value),
            list(missing),
        )
    arguments = ToolArguments(intent_id=IntentId.new(), canonical_input='{"value":"x"}')

    with pytest.raises(ValueError, match="complete main and Lane pairs"):
        await store.transact(
            session_id=session_id,
            fencing_epoch=epoch,
            transaction=SessionTransaction.from_parts(
                register_writes=[SetRegister(arguments)],
                expectations=[RegisterExpectation(arguments.ref, None)],
            ),
        )

    async with pool.acquire() as conn:
        stored = await conn.fetch(
            "SELECT register_kind FROM dlightrag_agent_session_registers"
            " WHERE owner_id = $1 AND session_id = $2",
            _OWNER,
            uuid.UUID(session_id.value),
        )
    assert [row["register_kind"] for row in stored] == [
        kind for kind in ("lane_head",) if kind not in missing
    ]


async def test_host_delta_identity_conflict_rolls_back_entry_and_register(pool) -> None:

    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)
    intent_id = IntentId.new()
    identity_session = SessionId.new()
    content = b"first"
    write = OpaqueEvidenceWrite(
        session_id=identity_session.value,
        intent_id=intent_id.value,
        result_ordinal=3,
        content_digest=hashlib.sha256(content).hexdigest(),
        locator_digest=hashlib.sha256(b"locator").hexdigest(),
        content=content,
        locator=b"locator",
    )
    first = await _append_transaction_entry(
        store,
        session_id,
        _tool_result(session_id, intent_id),
        fencing_epoch=epoch,
        intent_id=intent_id,
        host_delta=EffectHostUpdate(evidence=(write,)),
    )
    assert isinstance(first, TransactionCommit)
    before = await store.load(session_id)

    prefix = replace(write, result_ordinal=4)
    changed_content = b"changed"
    different = replace(
        write,
        content=changed_content,
        content_digest=hashlib.sha256(changed_content).hexdigest(),
    )
    rolled_back_body = b"rolled back fetched host effect"
    rolled_back_blob = plan_blob(rolled_back_body)
    fetched = FetchedResourceSettlementUpdate(
        resource=OpaqueFetchedResourceWrite(
            resource_id="rolled-back-fetched",
            ordinal=0,
            safe_name="rolled-back.txt",
            media_type="text/plain",
            capabilities={},
            blob_digest=rolled_back_blob.digest,
            source_locator_digest=hashlib.sha256(b"https://example.test/rollback").hexdigest(),
            source_locator=b"https://example.test/rollback",
            session_id=session_id.value,
            intent_id=intent_id.value,
        ),
        complete_blob=CompleteBlobDescriptor(
            digest=rolled_back_blob.digest,
            total_bytes=rolled_back_blob.total_bytes,
            chunks=(rolled_back_body,),
        ),
        evidence=(different,),
    )
    second_intent = IntentId.new()
    with pytest.raises(OperationEffectFailed) as conflict:
        await _append_transaction_entry(
            store,
            session_id,
            _tool_result(session_id, second_intent),
            fencing_epoch=epoch,
            intent_id=second_intent,
            host_delta=EffectHostUpdate(evidence=(prefix,), fetched=(fetched,)),
        )
    assert conflict.value.kind == "evidence_conflict"
    after = await store.load(session_id)
    assert after.commit_sequence == before.commit_sequence
    assert after.entries == before.entries
    assert after.tree.lane().head == before.tree.lane().head
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT result_ordinal, content_digest, content"
            " FROM dlightrag_answer_evidence"
            " WHERE owner_id = $1 AND run_id = $2",
            _OWNER,
            uuid.UUID(claimed.run.run_id),
        )
    assert len(rows) == 1
    row = rows[0]
    assert int(row["result_ordinal"]) == write.result_ordinal
    assert row["content_digest"] == write.content_digest
    assert bytes(row["content"]) == content
    async with pool.acquire() as conn:
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM dlightrag_blobs WHERE owner_id = $1 AND digest = $2",
                _OWNER,
                rolled_back_blob.digest,
            )
            == 0
        )
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM dlightrag_blob_chunks WHERE owner_id = $1 AND digest = $2",
                _OWNER,
                rolled_back_blob.digest,
            )
            == 0
        )
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM dlightrag_answer_resources"
                " WHERE owner_id = $1 AND run_id = $2"
                " AND resource_id = 'rolled-back-fetched'",
                _OWNER,
                uuid.UUID(claimed.run.run_id),
            )
            == 0
        )


async def test_fetched_resource_host_delta_writes_complete_blob(pool) -> None:
    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)
    intent_id = IntentId.new()
    body = b"z" * (BLOB_CHUNK_BYTES + 7)
    blob = plan_blob(body)
    fetched = FetchedResourceSettlementUpdate(
        resource=OpaqueFetchedResourceWrite(
            resource_id="fetched-1",
            ordinal=0,
            safe_name="page.html",
            media_type="text/html",
            capabilities={
                "resource_kind": "web",
                "admission_origin": "agent",
                "acquisition": "direct_http",
                "resource_aliases": [],
            },
            blob_digest=blob.digest,
            source_locator_digest=hashlib.sha256(b"https://example.test/page").hexdigest(),
            source_locator=b"https://example.test/page",
            session_id=session_id.value,
            intent_id=intent_id.value,
        ),
        complete_blob=CompleteBlobDescriptor(
            digest=blob.digest,
            total_bytes=blob.total_bytes,
            chunks=tuple(blob.chunk(body, index) for index in range(blob.chunk_count)),
        ),
    )
    outcome = await _append_transaction_entry(
        store,
        session_id,
        _tool_result(session_id, intent_id),
        fencing_epoch=epoch,
        intent_id=intent_id,
        host_delta=EffectHostUpdate(fetched=(fetched,)),
    )
    assert isinstance(outcome, TransactionCommit)
    async with pool.acquire() as conn:
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM dlightrag_blob_chunks WHERE owner_id = $1 AND digest = $2",
                _OWNER,
                blob.digest,
            )
            == 2
        )
        assert await conn.fetchval(
            "SELECT byte_size FROM dlightrag_blobs WHERE owner_id = $1 AND digest = $2",
            _OWNER,
            blob.digest,
        ) == len(body)
        chunk_rows = await conn.fetch(
            "SELECT chunk_index, content FROM dlightrag_blob_chunks"
            " WHERE owner_id = $1 AND digest = $2 ORDER BY chunk_index",
            _OWNER,
            blob.digest,
        )
        assert [int(row["chunk_index"]) for row in chunk_rows] == [0, 1]
        assert b"".join(bytes(row["content"]) for row in chunk_rows) == body
        resource = await conn.fetchrow(
            "SELECT kind, blob_digest FROM dlightrag_answer_resources"
            " WHERE owner_id = $1 AND run_id = $2 AND resource_id = 'fetched-1'",
            _OWNER,
            uuid.UUID(claimed.run.run_id),
        )
    assert resource is not None
    assert (resource["kind"], resource["blob_digest"]) == ("fetched_blob", blob.digest)
    catalog = await (await _store(pool)).list_fetched_resources(
        owner_id=_OWNER,
        run_id=claimed.run.run_id,
    )
    assert len(catalog) == 1
    assert catalog[0].resource_id == "fetched-1"
    assert catalog[0].ordinal == 0
    assert catalog[0].source_locator == b"https://example.test/page"
    assert catalog[0].capabilities == {
        "resource_kind": "web",
        "admission_origin": "agent",
        "acquisition": "direct_http",
        "resource_aliases": [],
    }


async def test_the_images_a_run_attached_are_the_rows_its_answer_may_place(pool) -> None:
    """What a tool attached as an image settles as a row an Answer's held-image check admits.

    A fetched page's image settles beside it and is not admitted; the reader that serves the
    run-resource route finds the admitted row, so an admitted id is one a reader can open.
    """
    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)
    intent_id = IntentId.new()
    picture = b"\x89PNG viewed picture"
    attached = attached_resource_update(
        ResourceAttachmentBytes(
            resource_id="res-view-held",
            filename="chart",
            mime_type="image/png",
            source_locator="res-document",
            content=picture,
        ),
        session_id=session_id.value,
        intent_id=intent_id.value,
    )
    fetched_image = b"\x89PNG fetched with a page"
    plan = plan_blob(fetched_image)
    page_image = FetchedResourceSettlementUpdate(
        resource=OpaqueFetchedResourceWrite(
            resource_id="res-web-image",
            ordinal=1,
            safe_name="logo.png",
            media_type="image/png",
            capabilities={
                "resource_kind": "web",
                "admission_origin": "agent",
                "acquisition": "direct_http",
                "resource_aliases": [],
            },
            blob_digest=plan.digest,
            source_locator_digest=hashlib.sha256(b"https://example.test/logo.png").hexdigest(),
            source_locator=b"https://example.test/logo.png",
            session_id=session_id.value,
            intent_id=intent_id.value,
        ),
        complete_blob=CompleteBlobDescriptor(
            digest=plan.digest,
            total_bytes=plan.total_bytes,
            chunks=tuple(plan.chunk(fetched_image, index) for index in range(plan.chunk_count)),
        ),
    )
    outcome = await _append_transaction_entry(
        store,
        session_id,
        _tool_result(session_id, intent_id),
        fencing_epoch=epoch,
        intent_id=intent_id,
        host_delta=EffectHostUpdate(fetched=(attached, page_image)),
    )
    assert isinstance(outcome, TransactionCommit)
    runs = await _store(pool)
    run = SimpleNamespace(owner_id=_OWNER, run_id=claimed.run.run_id)

    held = await hold_placed_images(
        runs, cast(RunSession, run), {"res-view-held", "res-web-image"}, lineage=None
    )

    assert held == {"res-view-held"}
    served = await runs.read_run_resource_row(
        owner_id=_OWNER, run_id=claimed.run.run_id, resource_id="res-view-held"
    )
    assert served is not None
    assert served.mime_type == "image/png"


async def test_fetched_evidence_is_written_in_two_statements_whatever_its_size(pool) -> None:
    """A fetched Resource brings the passages it was read into: one batch, not one write each."""
    statements: list[int] = []
    for rows in (1, 1000):
        claimed = await _claim(pool)
        epoch = claimed.execution.fencing_epoch
        session_id = _claimed_session(claimed)
        await _seed_transaction_session(claimed.execution.session_repository, session_id, epoch)
        calls: list[tuple[str, str, int]] = []
        measured = PGAgentSessionRepository(
            pool=cast(Any, _CountingPool(pool, calls)),
            owner_id=_OWNER,
            run_id=uuid.UUID(claimed.run.run_id),
            worker_id=_WORKER,
            lease_owner=_WORKER,
            fencing_epoch=epoch,
        )
        intent_id = IntentId.new()
        body = f"fetched {rows}".encode()
        blob = plan_blob(body)
        content, locator = b"counted evidence", b"counted locator"
        fetched = FetchedResourceSettlementUpdate(
            resource=OpaqueFetchedResourceWrite(
                resource_id=f"fetched-{rows}",
                ordinal=0,
                safe_name="counted.txt",
                media_type="text/plain",
                capabilities={},
                blob_digest=blob.digest,
                source_locator_digest=hashlib.sha256(locator).hexdigest(),
                source_locator=locator,
                session_id=session_id.value,
                intent_id=intent_id.value,
            ),
            complete_blob=CompleteBlobDescriptor(
                digest=blob.digest, total_bytes=blob.total_bytes, chunks=(body,)
            ),
            evidence=tuple(
                OpaqueEvidenceWrite(
                    session_id=session_id.value,
                    intent_id=intent_id.value,
                    result_ordinal=ordinal,
                    content_digest=hashlib.sha256(content).hexdigest(),
                    locator_digest=hashlib.sha256(locator).hexdigest(),
                    content=content,
                    locator=locator,
                )
                for ordinal in range(rows)
            ),
        )

        outcome = await _append_transaction_entry(
            measured,
            session_id,
            _tool_result(session_id, intent_id),
            fencing_epoch=epoch,
            intent_id=intent_id,
            host_delta=EffectHostUpdate(fetched=(fetched,)),
        )

        assert isinstance(outcome, TransactionCommit)
        evidence_calls = [call for call in calls if "dlightrag_answer_evidence" in call[1]]
        assert [method for method, _query, _rows in evidence_calls] == ["execute", "fetchval"]
        statements.append(len(evidence_calls))
        async with pool.acquire() as conn:
            assert (
                await conn.fetchval(
                    "SELECT count(*) FROM dlightrag_answer_evidence"
                    " WHERE owner_id = $1 AND run_id = $2",
                    _OWNER,
                    uuid.UUID(claimed.run.run_id),
                )
                == rows
            )

    assert statements == [2, 2]


async def test_fetched_blob_size_collision_is_an_evidence_identity_conflict(pool) -> None:

    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)
    before = await store.load(session_id)
    intent_id = IntentId.new()
    body = b"fetched collision"
    blob = plan_blob(body)
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO dlightrag_blobs (owner_id, digest, byte_size) VALUES ($1, $2, $3)",
            _OWNER,
            blob.digest,
            blob.total_bytes + 1,
        )
    fetched = FetchedResourceSettlementUpdate(
        resource=OpaqueFetchedResourceWrite(
            resource_id="fetched-collision",
            ordinal=0,
            safe_name="collision.txt",
            media_type="text/plain",
            capabilities={},
            blob_digest=blob.digest,
            source_locator_digest=hashlib.sha256(b"https://example.test/collision").hexdigest(),
            source_locator=b"https://example.test/collision",
            session_id=session_id.value,
            intent_id=intent_id.value,
        ),
        complete_blob=CompleteBlobDescriptor(
            digest=blob.digest,
            total_bytes=blob.total_bytes,
            chunks=(body,),
        ),
    )

    with pytest.raises(OperationEffectFailed) as conflict:
        await _append_transaction_entry(
            store,
            session_id,
            _tool_result(session_id, intent_id),
            fencing_epoch=epoch,
            intent_id=intent_id,
            host_delta=EffectHostUpdate(fetched=(fetched,)),
        )

    assert conflict.value.kind == "evidence_conflict"
    after = await store.load(session_id)
    assert after.commit_sequence == before.commit_sequence
    assert after.entries == before.entries
    async with pool.acquire() as conn:
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM dlightrag_blob_chunks WHERE owner_id = $1 AND digest = $2",
                _OWNER,
                blob.digest,
            )
            == 0
        )
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM dlightrag_answer_resources"
                " WHERE owner_id = $1 AND resource_id = 'fetched-collision'",
                _OWNER,
            )
            == 0
        )


async def test_acceptance_stores_an_attachment_as_its_blob_and_reference_alone(pool) -> None:
    """An accepted upload is its Run's artifact reference; no resource row repeats it."""
    store = await _store(pool)
    content = b"%PDF-accepted"
    digest = hashlib.sha256(content).hexdigest()
    run_id = str(uuid.uuid7())
    prepared_input = {
        "agent_session_id": SessionId.new().value,
        "agent_lane_id": "main",
        "fingerprint": "f" * 64,
        "query": "question?",
        "workspaces": ["default"],
        "schema_version": 1,
    }
    creation = await store.accept_run(
        envelope=_run_envelope(prepared_input, submission_key="attachment-acceptance"),
        run_id=run_id,
        artifacts=(PendingArtifact(content=content),),
        references=(
            PendingArtifactReference(
                resource_id="attachment-0",
                reference_kind="current_attachment",
                ordinal=0,
                digest=digest,
                filename="report.pdf",
                mime_type="application/pdf",
            ),
        ),
    )
    assert not creation.replayed
    run_uuid = uuid.UUID(creation.run.run_id)
    async with pool.acquire() as conn:
        assert await conn.fetchval(
            "SELECT byte_size FROM dlightrag_blobs WHERE owner_id = $1 AND digest = $2",
            _OWNER,
            digest,
        ) == len(content)
        assert (
            await conn.fetchval(
                "SELECT digest FROM dlightrag_answer_run_artifacts"
                " WHERE owner_id = $1 AND run_id = $2 AND resource_id = 'attachment-0'",
                _OWNER,
                run_uuid,
            )
            == digest
        )
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM dlightrag_answer_resources"
                " WHERE owner_id = $1 AND run_id = $2",
                _OWNER,
                run_uuid,
            )
            == 0
        )


async def test_host_delta_commits_workspace_inventory_and_spill(pool) -> None:
    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)
    intent_id = IntentId.new()
    spill_ids = ("spill-3", "spill-1", "spill-5", "spill-2", "spill-4")
    update = EffectHostUpdate(
        committed_outputs=tuple(
            CommittedSpillUpdate(
                resource_id=resource_id,
                content_digest="c" * 64,
                size_bytes=12,
                session_id=session_id.value,
                intent_id=intent_id.value,
            )
            for resource_id in spill_ids
        ),
        workspace_inventory=AgentspaceInventoryUpdate(
            upserts=(
                InventoryPathRecord(
                    relative_path="notes/a.md",
                    entry_type="file",
                    size_bytes=4,
                    mode=0o644,
                    content_digest="d" * 64,
                ),
            ),
        ),
    )
    outcome = await _append_transaction_entry(
        store,
        session_id,
        _tool_result(session_id, intent_id),
        fencing_epoch=epoch,
        intent_id=intent_id,
        host_delta=update,
    )
    assert isinstance(outcome, TransactionCommit)
    workspace = claimed.execution.workspace_store
    assert workspace is not None
    inventory = await workspace.load_inventory()
    first = await workspace.load_spills_page(after_resource_id=None, limit=2)
    second = await workspace.load_spills_page(after_resource_id=first[-1].resource_id, limit=2)
    third = await workspace.load_spills_page(after_resource_id=second[-1].resource_id, limit=2)
    spills = (*first, *second, *third)
    assert [(item.relative_path, item.content_digest) for item in inventory] == [
        ("notes/a.md", "d" * 64)
    ]
    assert [item.resource_id for item in spills] == [
        "spill-1",
        "spill-2",
        "spill-3",
        "spill-4",
        "spill-5",
    ]
    assert len({item.resource_id for item in spills}) == len(spills)
    assert all(item.content_digest == "c" * 64 for item in spills)


def _files(*files: tuple[str, int]) -> tuple[InventoryPathRecord, ...]:
    return tuple(
        InventoryPathRecord(relative_path=path, entry_type="file", size_bytes=size, mode=0o100644)
        for path, size in files
    )


async def _settle_inventory(
    store: Any, session_id: SessionId, epoch: int, update: AgentspaceInventoryUpdate
) -> None:
    """Settle one tool result whose Host update carries ``update``."""
    intent_id = IntentId.new()
    outcome = await _append_transaction_entry(
        store,
        session_id,
        _tool_result(session_id, intent_id),
        fencing_epoch=epoch,
        intent_id=intent_id,
        host_delta=EffectHostUpdate(workspace_inventory=update),
    )
    assert isinstance(outcome, TransactionCommit)


async def _inventory_rows(pool: Any, run_id: str) -> dict[str, tuple[int, str]]:
    """Each inventory path's size and row version (xmin)."""
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT relative_path, size_bytes, xmin::text AS row_version"
            " FROM dlightrag_answer_workspace_inventory"
            " WHERE owner_id = $1 AND run_id = $2",
            _OWNER,
            uuid.UUID(run_id),
        )
    return {
        str(row["relative_path"]): (int(row["size_bytes"]), str(row["row_version"])) for row in rows
    }


async def test_a_workspace_rescan_rewrites_only_what_changed(pool) -> None:
    """A bash rescan replaces the inventory by difference under the Run lock.

    Unchanged files keep their row version, so a rescan of a large workspace does not
    rewrite it; removed files go, changed files are updated, and new files appear.
    """
    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)

    rescan = _files(("kept.md", 1), ("grown.md", 2), ("removed.md", 3))
    await _settle_inventory(
        store, session_id, epoch, AgentspaceInventoryUpdate(upserts=rescan, replace_all=True)
    )
    before = await _inventory_rows(pool, claimed.run.run_id)
    rescan = _files(("kept.md", 1), ("grown.md", 20), ("added.md", 4))
    await _settle_inventory(
        store, session_id, epoch, AgentspaceInventoryUpdate(upserts=rescan, replace_all=True)
    )
    after = await _inventory_rows(pool, claimed.run.run_id)

    assert set(after) == {"kept.md", "grown.md", "added.md"}
    assert after["kept.md"] == before["kept.md"]
    assert after["grown.md"][0] == 20
    assert after["grown.md"][1] != before["grown.md"][1]
    assert after["added.md"][0] == 4


async def test_an_inventory_delta_deletes_its_paths_before_its_observations(pool) -> None:
    """A delta removes only the paths it names; a path it also observes stays, as observed."""
    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)
    initial = _files(("gone.md", 1), ("moved.md", 2), ("kept.md", 3))
    await _settle_inventory(
        store, session_id, epoch, AgentspaceInventoryUpdate(upserts=initial, replace_all=True)
    )
    before = await _inventory_rows(pool, claimed.run.run_id)

    await _settle_inventory(
        store,
        session_id,
        epoch,
        AgentspaceInventoryUpdate(
            # A path observed twice in one delta keeps its last observation.
            upserts=_files(("moved.md", 5), ("moved.md", 9), ("new.md", 4)),
            deletes=("gone.md", "moved.md", "never-there.md"),
        ),
    )
    after = await _inventory_rows(pool, claimed.run.run_id)

    assert set(after) == {"moved.md", "kept.md", "new.md"}
    assert after["kept.md"] == before["kept.md"]
    assert after["moved.md"][0] == 9
    assert after["new.md"][0] == 4


async def test_session_notes_are_owned_by_the_session_and_outlive_the_run(pool) -> None:
    """The notes plane: attributed to its writer, updated in place, and kept.

    A note's row references the Session, never the Run that wrote it, so per-Run
    reclamation cannot take memory with it — which is the whole reason the plane
    exists (ADR 0019).
    """
    from dlightrag.engine.runtime.agentspace import SessionNoteRecord as Note

    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)
    workspace = claimed.execution.workspace_store
    assert workspace is not None

    first = await workspace.promote_session_notes(
        session_id=session_id.value,
        upserts=(Note(relative_path="notes/plan.md", content=b"first"),),
    )
    assert (first.promoted, first.deleted, first.degraded_reason) == (1, 0, None)
    assert await workspace.load_session_notes(session_id=session_id.value) == (
        Note(relative_path="notes/plan.md", content=b"first"),
    )
    async with pool.acquire() as conn:
        writer, revision = await conn.fetchrow(
            "SELECT written_by_run_id, revision FROM dlightrag_answer_session_notes"
            " WHERE owner_id = $1 AND session_id = $2::uuid",
            _OWNER,
            uuid.UUID(session_id.value),
        )
    assert str(writer) == str(claimed.run.run_id)
    assert int(revision) == 1

    second = await workspace.promote_session_notes(
        session_id=session_id.value,
        upserts=(
            Note(relative_path="notes/plan.md", content=b"second"),
            Note(relative_path="notes/findings.md", content=b"found"),
        ),
    )
    assert (second.promoted, second.deleted) == (2, 0)
    third = await workspace.promote_session_notes(
        session_id=session_id.value,
        upserts=(),
        deletes=("notes/plan.md",),
    )
    assert (third.promoted, third.deleted) == (0, 1)
    assert await workspace.load_session_notes(session_id=session_id.value) == (
        Note(relative_path="notes/findings.md", content=b"found"),
    )

    # The Run's own rows go away; the Session's memory does not.
    await _delete_run_row(pool, str(claimed.run.run_id))
    assert await workspace.load_session_notes(session_id=session_id.value) == (
        Note(relative_path="notes/findings.md", content=b"found"),
    )

    # The Session's rows go away with the Session.
    async with pool.acquire() as conn:
        await conn.execute(
            "DELETE FROM dlightrag_agent_sessions WHERE owner_id = $1 AND session_id = $2::uuid",
            _OWNER,
            uuid.UUID(session_id.value),
        )
        remaining = await conn.fetchval(
            "SELECT count(*) FROM dlightrag_answer_session_notes"
            " WHERE owner_id = $1 AND session_id = $2::uuid",
            _OWNER,
            uuid.UUID(session_id.value),
        )
    assert int(remaining) == 0


async def test_session_notes_refuse_an_over_budget_note_without_evicting_one(pool) -> None:
    from dlightrag.engine.runtime.agentspace import (
        SESSION_NOTES_BUDGET_REFUSED,
        SESSION_NOTES_MAX_BYTES,
    )
    from dlightrag.engine.runtime.agentspace import SessionNoteRecord as Note

    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)
    workspace = claimed.execution.workspace_store
    assert workspace is not None
    await workspace.promote_session_notes(
        session_id=session_id.value,
        upserts=(Note(relative_path="notes/kept.md", content=b"k" * 64),),
    )

    outcome = await workspace.promote_session_notes(
        session_id=session_id.value,
        upserts=(Note(relative_path="notes/huge.md", content=b"x" * SESSION_NOTES_MAX_BYTES),),
    )

    assert outcome.promoted == 0
    assert outcome.refused_paths == ("notes/huge.md",)
    assert outcome.degraded_reason == SESSION_NOTES_BUDGET_REFUSED
    assert await workspace.load_session_notes(session_id=session_id.value) == (
        Note(relative_path="notes/kept.md", content=b"k" * 64),
    )


async def _delete_run_row(pool, run_id: str) -> None:
    async with pool.acquire() as conn:
        await conn.execute(
            "DELETE FROM dlightrag_runs WHERE owner_id = $1 AND run_id = $2",
            _OWNER,
            uuid.UUID(run_id),
        )


async def test_host_delta_upserts_artifact_attachment_by_root_path(pool) -> None:
    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    run_store = await _store(pool)
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)

    first_intent = IntentId.new()
    first = ArtifactAttachmentUpdate(
        relative_path="analysis.md",
        label="Open analysis",
        content_digest="a" * 64,
        size_bytes=10,
        presentation="markdown",
        session_id=session_id.value,
        intent_id=first_intent.value,
        sources=("analysis.build.py", "data.csv"),
    )
    outcome = await _append_transaction_entry(
        store,
        session_id,
        _tool_result(session_id, first_intent),
        fencing_epoch=epoch,
        intent_id=first_intent,
        host_delta=EffectHostUpdate(artifact_attachment=first),
    )
    assert isinstance(outcome, TransactionCommit)

    second_intent = IntentId.new()
    second = replace(
        first,
        label="Read analysis",
        content_digest="b" * 64,
        size_bytes=11,
        intent_id=second_intent.value,
    )
    outcome = await _append_transaction_entry(
        store,
        session_id,
        _tool_result(session_id, second_intent),
        fencing_epoch=epoch,
        intent_id=second_intent,
        host_delta=EffectHostUpdate(artifact_attachment=second),
    )
    assert isinstance(outcome, TransactionCommit)

    third_intent = IntentId.new()
    third = replace(
        second,
        relative_path="appendix.md",
        label="Open appendix",
        content_digest="c" * 64,
        intent_id=third_intent.value,
    )
    outcome = await _append_transaction_entry(
        store,
        session_id,
        _tool_result(session_id, third_intent),
        fencing_epoch=epoch,
        intent_id=third_intent,
        host_delta=EffectHostUpdate(artifact_attachment=third),
    )
    assert isinstance(outcome, TransactionCommit)

    mutation_intent = IntentId.new()
    outcome = await _append_transaction_entry(
        store,
        session_id,
        _tool_result(session_id, mutation_intent),
        fencing_epoch=epoch,
        intent_id=mutation_intent,
        host_delta=EffectHostUpdate(
            workspace_inventory=AgentspaceInventoryUpdate(
                upserts=(
                    InventoryPathRecord(
                        relative_path="analysis.md",
                        entry_type="file",
                        size_bytes=12,
                        mode=0o644,
                        content_digest="d" * 64,
                    ),
                )
            )
        ),
    )
    assert isinstance(outcome, TransactionCommit)

    rows = await run_store.list_artifact_attachments(
        owner_id=_OWNER,
        run_id=claimed.run.run_id,
    )
    assert [row.relative_path for row in rows] == ["analysis.md", "appendix.md"]
    assert rows[0].relative_path == "analysis.md"
    assert rows[0].label == "Read analysis"
    assert rows[0].content_digest == "b" * 64
    assert rows[0].size_bytes == 11
    assert rows[0].intent_id == second_intent.value
    # The sources ride on the row and come back through the reader the terminal stage
    # publishes from, which is the only reason reinstating the row is enough (ADR 0038).
    assert rows[0].sources == ("analysis.build.py", "data.csv")


async def test_memory_operation_event_is_exactly_once_with_transaction(pool) -> None:
    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)
    snapshot = await store.load(session_id)
    head = snapshot.tree.lane().head
    assert isinstance(head.value, LaneHead)
    intent_id = IntentId.new()
    entry = replace(
        _tool_result(session_id, intent_id),
        parent_entry_id=head.value.entry_id,
    )
    update = EffectHostUpdate(
        memory_operation=MemoryOperationSettlement(
            operation="remember",
            outcome="changed",
            change_id=str(uuid.uuid7()),
            memory_ids=(str(uuid.uuid7()),),
            kind="preference",
            body="Use Chinese.",
        )
    )
    transaction = SessionTransaction.from_parts(
        entries=[entry],
        register_writes=[SetRegister(LaneHead(LaneId.main(), entry.entry_id))],
        expectations=[RegisterExpectation(head.ref, head.sequence)],
        host_delta=HostDeltaSettlement(intent_id, update),
    )
    first = await store.transact(
        session_id=session_id,
        fencing_epoch=epoch,
        transaction=transaction,
    )
    replay = await store.transact(
        session_id=session_id,
        fencing_epoch=epoch,
        transaction=transaction,
    )
    assert isinstance(first, TransactionCommit)
    assert isinstance(replay, RegisterConflict)
    # The replay's expected head is stale, so it wrote nothing: no Entry, no event.
    assert len((await store.load(session_id)).entries) == len(snapshot.entries) + 1
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT payload FROM dlightrag_run_events"
            " WHERE owner_id = $1 AND run_id = $2"
            " AND event_type = 'memory_operation_settled'",
            _OWNER,
            uuid.UUID(claimed.run.run_id),
        )
    assert len(rows) == 1
    payload = json.loads(rows[0]["payload"])
    assert payload["intent_id"] == intent_id.value
    assert payload["body"] == "Use Chinese."


async def test_live_session_progress_and_passive_events_are_distinct(pool) -> None:
    claimed = await _claim(pool)
    run_store = await _store(pool)
    assert await _progress(pool, claimed.run.run_id) == 0
    await run_store.append_event(
        owner_id=_OWNER,
        run_id=claimed.run.run_id,
        worker_id=_WORKER,
        fencing_epoch=claimed.execution.fencing_epoch,
        phase=None,
        event_type="token",
        payload={"text": "ephemeral progress"},
    )
    assert await _progress(pool, claimed.run.run_id) == 0
    register_only_session = _claimed_session(claimed)
    head = LaneHead(LaneId.main(), None)
    state = LaneState(LaneId.main())
    register_commit = await claimed.execution.session_repository.transact(
        session_id=register_only_session,
        fencing_epoch=claimed.execution.fencing_epoch,
        transaction=SessionTransaction.from_parts(
            register_writes=[SetRegister(head), SetRegister(state)],
            expectations=[
                RegisterExpectation(head.ref, None),
                RegisterExpectation(state.ref, None),
            ],
        ),
    )
    assert isinstance(register_commit, TransactionCommit)
    assert await _progress(pool, claimed.run.run_id) == 0
    session_id = register_only_session
    root = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        content="question",
    )
    root_commit = await _append_transaction_entry(
        claimed.execution.session_repository,
        session_id,
        root,
        fencing_epoch=claimed.execution.fencing_epoch,
    )
    assert isinstance(root_commit, TransactionCommit)
    assert await _progress(pool, claimed.run.run_id) == 1
    snapshot = await claimed.execution.session_repository.load(session_id)
    head = snapshot.tree.lane().head
    assert isinstance(head.value, LaneHead)
    recovery_intent = IntentId.new()
    recovery_entry = replace(
        _tool_result(session_id, recovery_intent),
        parent_entry_id=head.value.entry_id,
    )
    recovery = await claimed.execution.session_repository.transact(
        session_id=session_id,
        fencing_epoch=claimed.execution.fencing_epoch,
        transaction=SessionTransaction.from_parts(
            entries=[recovery_entry],
            register_writes=[SetRegister(LaneHead(LaneId.main(), recovery_entry.entry_id))],
            expectations=[RegisterExpectation(head.ref, head.sequence)],
            advances_durable_progress=False,
        ),
    )
    assert isinstance(recovery, TransactionCommit)
    assert await _progress(pool, claimed.run.run_id) == 1
    live_intent = IntentId.new()
    await _append_transaction_entry(
        claimed.execution.session_repository,
        session_id,
        _tool_result(session_id, live_intent),
        fencing_epoch=claimed.execution.fencing_epoch,
        intent_id=live_intent,
        host_delta=EffectHostUpdate(),
    )
    assert await _progress(pool, claimed.run.run_id) == 2


async def test_postgres_and_service_transcript_project_typed_tool_result_parts(pool) -> None:
    session_id = SessionId.new()
    claimed = await _claim(pool, session_id=session_id)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    await _seed_transaction_session(store, session_id, epoch)
    assistant = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        content="checking",
        stop_reason="tool_use",
        tool_calls=(ToolCall("c1", "lookup", {"value": "x"}),),
    )
    assistant_commit = await _append_transaction_entry(
        store,
        session_id,
        assistant,
        fencing_epoch=epoch,
    )
    assert isinstance(assistant_commit, TransactionCommit)
    intent_id = IntentId.new()
    digest = hashlib.sha256(b"resource").hexdigest()
    result = _tool_result(
        session_id,
        intent_id,
        parts=(
            ToolTextPart("found"),
            ToolResourceAttachmentPart(
                resource_id="resource-1",
                safe_name="report.txt",
                media_type="text/plain",
                content_digest=digest,
                size_bytes=8,
            ),
        ),
    )
    fetched = FetchedResourceSettlementUpdate(
        resource=OpaqueFetchedResourceWrite(
            resource_id="resource-1",
            ordinal=0,
            safe_name="report.txt",
            media_type="text/plain",
            capabilities={"resource_kind": "tool_attachment"},
            blob_digest=digest,
            source_locator_digest=hashlib.sha256(b"resource-1").hexdigest(),
            source_locator=b"resource-1",
            session_id=session_id.value,
            intent_id=intent_id.value,
        ),
        complete_blob=CompleteBlobDescriptor(
            digest=digest,
            total_bytes=8,
            chunks=(b"resource",),
        ),
    )
    result_commit = await _append_transaction_entry(
        store,
        session_id,
        result,
        fencing_epoch=epoch,
        intent_id=intent_id,
        host_delta=EffectHostUpdate(fetched=(fetched,)),
    )
    assert isinstance(result_commit, TransactionCommit)

    run_store = await _store(pool)
    projected = await run_store.load_agent_transcript(
        owner_id=_OWNER,
        run_id=claimed.run.run_id,
        session_id=session_id.value,
        limit=20,
        scope="lane",
    )
    assert [message["role"] for message in projected] == ["user", "assistant", "tool"]
    # Every message states when its entry was written, in the form every public record carries.
    written_at = projected[-1]["at"]
    assert isinstance(written_at, str) and written_at.endswith("Z")
    assert {key: value for key, value in projected[-1].items() if key != "at"} == {
        "sequence": projected[-1]["sequence"],
        "role": "tool",
        "tool_call_id": "c1",
        "name": "lookup",
        "content": "found",
        "attachments": [
            {
                "resource_id": "resource-1",
                "safe_name": "report.txt",
                "media_type": "text/plain",
                "content_digest": digest,
                "size_bytes": 8,
            }
        ],
        "is_error": False,
    }
    service = build_answers(
        store=run_store,
        blob_store=PGRunBlobStore(pool=pool),
        coordinator=cast(Any, None),
        retrieval=cast(Any, None),
        capabilities=cast(Any, None),
        capability_view=cast(Any, None),
        models=cast(Any, None),
        resources=cast(Any, None),
        bindings=cast(Any, None),
        policies=cast(Any, None),
        modules=(),
        child_roster_cursor_secret=b"agent-session-child-roster-test",
    )
    transcript = await service.observation.transcript_tail(
        owner_id=_OWNER, run_id=claimed.run.run_id, reader=reader_of()
    )
    assert transcript is not None
    assert transcript.messages[-1] == projected[-1]


async def test_product_session_spans_answer_runs_and_projects_selected_lane(pool) -> None:
    session_id = SessionId.new()
    first = await _claim(pool, session_id=session_id)
    await commit_turn(
        first.execution.session_repository,
        session_id,
        "first question",
        "first answer",
        fencing_epoch=first.execution.fencing_epoch,
    )
    run_store = await _store(pool)
    await run_store.finish_success(
        owner_id=_OWNER,
        run_id=first.run.run_id,
        worker_id=_WORKER,
        fencing_epoch=first.execution.fencing_epoch,
        result={"answer": "first answer"},
    )

    second = await _claim(pool, session_id=session_id)
    await commit_turn(
        second.execution.session_repository,
        session_id,
        "second question",
        "second answer",
        fencing_epoch=second.execution.fencing_epoch,
    )
    await run_store.finish_success(
        owner_id=_OWNER,
        run_id=second.run.run_id,
        worker_id=_WORKER,
        fencing_epoch=second.execution.fencing_epoch,
        result={"answer": "second answer"},
    )

    branch_id = LaneId.new()
    branch = await _claim(
        pool,
        session_id=session_id,
        lane_id=branch_id,
        source_lane_id=LaneId.main(),
    )
    branch_snapshot = await branch.execution.session_repository.load(session_id)
    await ensure_session_lane(
        repository=branch.execution.session_repository,
        snapshot=branch_snapshot,
        fencing_epoch=branch.execution.fencing_epoch,
        session_id=session_id,
        source_lane_id=LaneId.main(),
        lane_id=branch_id,
    )
    await commit_turn(
        branch.execution.session_repository,
        session_id,
        "branch question",
        "branch answer",
        lane_id=branch_id,
        fencing_epoch=branch.execution.fencing_epoch,
    )
    snapshot = await branch.execution.session_repository.load(session_id)
    assert [
        entry.content
        for entry in snapshot.tree.ancestry(LaneId.main())
        if isinstance(entry, UserMessageEntry | AssistantMessageEntry)
    ] == [
        "first question",
        "first answer",
        "second question",
        "second answer",
    ]
    assert [
        entry.content
        for entry in snapshot.tree.ancestry(branch_id)
        if isinstance(entry, UserMessageEntry | AssistantMessageEntry)
    ] == [
        "first question",
        "first answer",
        "second question",
        "second answer",
        "branch question",
        "branch answer",
    ]
    transcript = await run_store.load_agent_transcript(
        owner_id=_OWNER,
        run_id=branch.run.run_id,
        session_id=session_id.value,
        limit=20,
        scope="lane",
    )
    assert [message["content"] for message in transcript] == [
        "first question",
        "first answer",
        "second question",
        "second answer",
        "branch question",
        "branch answer",
    ]
    across = await run_store.search_run_transcript(
        owner_id=_OWNER,
        run_id=branch.run.run_id,
        terms=["branch"],
        require_all=True,
        limit=20,
    )
    assert all("branch" in message["snippet"] for message in across)

    assert {message["agent"] for message in across} == {"main"}, "a Run's own agent is named main"
    capped = await run_store.search_run_transcript(
        owner_id=_OWNER,
        run_id=branch.run.run_id,
        terms=["branch"],
        require_all=True,
        limit=1,
    )
    assert len(capped) == 1 and "branch answer" in capped[0]["snippet"], (
        "the ceiling is a guard, and the newest match is the one that answers"
    )
    assert len(capped) == 1, "the bound is how many one agent contributes"
    assert capped[0]["total"] > len(capped), (
        "the answer states how many matches the Run holds, before the bound shortened it"
    )
    # The words are literal: a wildcard is a character, and no words searches for nothing.
    wildcard = await run_store.search_run_transcript(
        owner_id=_OWNER,
        run_id=branch.run.run_id,
        terms=["%"],
        require_all=True,
        limit=20,
    )
    assert all("%" in message["snippet"] for message in wildcard)
    assert (
        await run_store.search_run_transcript(
            owner_id=_OWNER, run_id=branch.run.run_id, terms=[], require_all=True, limit=20
        )
        == ()
    )


async def _append_results(claimed: ClaimedRun, *results: tuple[str, str, str | None]) -> SessionId:
    """Append one result per ``(tool, text, reader_text)`` to the claimed Session."""
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)
    for tool_name, text, reader_text in results:
        entry = _tool_result(
            session_id, IntentId.new(), tool_name=tool_name, parts=(ToolTextPart(text),)
        )
        appended = await _append_transaction_entry(
            store,
            session_id,
            replace(entry, result=replace(entry.result, reader_text=reader_text)),
            fencing_epoch=epoch,
        )
        assert isinstance(appended, TransactionCommit)
    return session_id


async def test_a_search_finds_a_withheld_result_by_what_the_reader_is_shown_never_by_its_text(
    pool,
) -> None:
    """A phrase search cannot try the words of a result read from a protected Skill's file."""
    claimed = await _claim(pool)
    await _append_results(
        claimed,
        ("read", "The product's own words.", "[...]"),
        ("read", "A page's own words.", None),
    )
    run_store = await _store(pool)

    async def found(*terms: str) -> list[str]:
        hits = await run_store.search_run_transcript(
            owner_id=_OWNER,
            run_id=claimed.run.run_id,
            terms=list(terms),
            require_all=True,
            limit=20,
        )
        return [hit["snippet"] for hit in hits]

    assert await found("own words") == ["A page's own words."]
    assert await found("product's") == []
    assert await found("[...]") == ["[...]"]


async def test_lane_register_cas_does_not_conflict_across_branches(pool) -> None:
    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    session_id = _claimed_session(claimed)
    await _drive(
        store,
        session_id=session_id,
        fencing_epoch=claimed.execution.fencing_epoch,
    )
    initial = await store.load(session_id)
    main = initial.tree.lane()
    branch_id = LaneId.new()
    await ensure_session_lane(
        repository=store,
        snapshot=initial,
        fencing_epoch=claimed.execution.fencing_epoch,
        session_id=session_id,
        source_lane_id=LaneId.main(),
        lane_id=branch_id,
    )
    branch = (await store.load(session_id)).tree.lane(branch_id)
    user_main = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        content="main future",
    )
    user_branch = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        content="branch future",
    )
    assert isinstance(
        await _append_lane_entry(
            store,
            session_id,
            LaneId.main(),
            main.head,
            user_main,
            fencing_epoch=claimed.execution.fencing_epoch,
        ),
        TransactionCommit,
    )
    assert isinstance(
        await _append_lane_entry(
            store,
            session_id,
            branch_id,
            branch.head,
            user_branch,
            fencing_epoch=claimed.execution.fencing_epoch,
        ),
        TransactionCommit,
    )


async def test_stale_epoch_writes_zero_rows(pool) -> None:
    claimed = await _claim(pool)
    stale = PGAgentSessionRepository(
        pool=pool,
        owner_id=_OWNER,
        run_id=uuid.UUID(claimed.run.run_id),
        worker_id=_WORKER,
        lease_owner=_WORKER,
        fencing_epoch=claimed.execution.fencing_epoch + 99,
    )
    session_id = SessionId.new()
    from dlightrag.engine.agent.session.registers import LaneHead, LaneState, SetRegister
    from dlightrag.engine.agent.session.transactions import (
        RegisterExpectation,
        SessionTransaction,
    )

    head = LaneHead(LaneId.main(), None)
    state = LaneState(LaneId.main())
    outcome = await stale.transact(
        session_id=session_id,
        fencing_epoch=claimed.execution.fencing_epoch + 99,
        transaction=SessionTransaction.from_parts(
            register_writes=[SetRegister(head), SetRegister(state)],
            expectations=[
                RegisterExpectation(head.ref, None),
                RegisterExpectation(state.ref, None),
            ],
        ),
    )
    assert outcome.__class__.__name__ == "TransactionLeaseLost"
    async with pool.acquire() as conn:
        assert await conn.fetchval("SELECT count(*) FROM dlightrag_agent_sessions") == 0


async def test_pg_unrepresentable_payload_is_classified_and_rolled_back(pool) -> None:
    """PostgreSQL's own U+0000 refusal arrives named, and the Session survives it."""
    claimed = await _claim(pool)
    store = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    await _seed_transaction_session(store, session_id, epoch)

    poison = RequestSnapshot.from_values(
        operation_id=OperationId.new(),
        turn_number=1,
        plan_digest="f" * 64,
        model_role="query",
        messages=[{"role": "user", "content": "poison\x00context"}],
        tools=[],
        tool_choice="auto",
        max_tokens=10,
    )
    with pytest.raises(UnrepresentablePayloadError) as failure:
        await store.transact(
            session_id=session_id,
            fencing_epoch=epoch,
            transaction=SessionTransaction.from_parts(
                register_writes=[SetRegister(poison)],
                expectations=[RegisterExpectation(poison.ref, None)],
            ),
        )
    assert "Session Register" in failure.value.detail

    # The refused transaction rolled back whole, so the Session is unharmed and
    # still accepts the next write on the same connection.
    loaded = await store.load(session_id)
    assert not any(record.ref.kind == "request_snapshot" for record in loaded.registers)
    clean = RequestSnapshot.from_values(
        operation_id=OperationId.new(),
        turn_number=1,
        plan_digest="f" * 64,
        model_role="query",
        messages=[{"role": "user", "content": "clean context"}],
        tools=[],
        tool_choice="auto",
        max_tokens=10,
    )
    recovered = await store.transact(
        session_id=session_id,
        fencing_epoch=epoch,
        transaction=SessionTransaction.from_parts(
            register_writes=[SetRegister(clean)],
            expectations=[RegisterExpectation(clean.ref, None)],
        ),
    )
    assert isinstance(recovered, TransactionCommit)


# -- A request whose worker keeps dying is recovered a bounded number of times ----------------


class _Process(Effects):
    """One worker process: it answers ``lives`` provider calls from the shared script, and the
    worker dies at the next one, after the attempt was recorded and before anything is committed."""

    def __init__(self, *, session_id: SessionId, script: list[AssistantTurn], lives: int) -> None:
        super().__init__(session_id=session_id)
        self.turns = script
        self.lives = lives

    async def call_provider(
        self,
        context: RuntimeContext,
        request: RequestSnapshot,
        attempt_id: AttemptId,
        emit_ephemeral,
    ) -> AssistantTurn:
        if self.lives == 0:
            raise asyncio.CancelledError  # the worker dies mid-request
        self.lives -= 1
        return await super().call_provider(context, request, attempt_id, emit_ephemeral)


def _a_tool_turn(call_id: str) -> AssistantTurn:
    return AssistantTurn(
        text="",
        tool_calls=(ToolCall(call_id, "lookup", {"value": call_id}),),
        stop_reason="tool_use",
    )


async def _worker_dies_and_its_lease_lapses(pool, run_id: str) -> None:
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_runs SET lease_expires_at = NOW() - INTERVAL '1 second'"
            " WHERE owner_id = $1 AND run_id = $2",
            _OWNER,
            uuid.UUID(run_id),
        )


async def _process_over(
    claimed: ClaimedRun, *, script: list[AssistantTurn], lives: int
) -> tuple[AgentSessionRuntime[Any], SessionId]:
    session_id = _claimed_session(claimed)
    runtime = AgentSessionRuntime(
        repository=claimed.execution.session_repository,
        effects=_Process(session_id=session_id, script=script, lives=lives),
        tools=[_TOOL],
        fencing_epoch=claimed.execution.fencing_epoch,
        holder=claimed.run.run_id,
    )
    return runtime, session_id


def _operation_states(snapshot: Any) -> list[Any]:
    return [
        record.value.state
        for record in snapshot.registers
        if isinstance(record.value, OperationStateRegister)
    ]


async def test_a_request_every_attempt_of_which_dies_before_it_commits_is_abandoned_within_the_bound(
    pool,
) -> None:
    """The kernel counts provider attempts and recovers whatever it is given; what stops a request
    that kills its worker each time is the Run's reclaim bound, which only a committed entry resets."""
    store = await _store(pool)
    claimed = await _claim(pool)
    runtime, session_id = await _process_over(claimed, script=[], lives=0)
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="dies",
        content="question",
        plan=_PLAN,
    )
    processes = 0
    current: ClaimedRun | None = claimed
    while current is not None:
        runtime, _ = await _process_over(current, script=[], lives=0)
        with pytest.raises(asyncio.CancelledError):
            await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
        processes += 1
        await _worker_dies_and_its_lease_lapses(pool, claimed.run.run_id)
        current = await store.claim_next(worker_id=f"worker-{processes}")
        assert processes <= 2 * MAX_RECLAIMS_WITHOUT_PROGRESS, "the recovery has no bound"

    # The accepted question committed once; every later attempt recorded itself and nothing else.
    assert processes == MAX_RECLAIMS_WITHOUT_PROGRESS
    run = await store.get_run(owner_id=_OWNER, run_id=claimed.run.run_id)
    assert run is not None
    assert (run.status, run.error_kind) == ("failed", RUN_ABANDONED_ERROR_KIND)
    snapshot = await claimed.execution.session_repository.load(session_id)
    (pending,) = _operation_states(snapshot)
    assert isinstance(pending, ProviderRequestPending)
    assert pending.provider_attempts == processes == len(pending.attempt_ids)

    # The Lane it left held is taken back by the next Run on it, through the typed close.
    successor = await _accept(pool, session_id=session_id)
    taken = await store.claim_next(worker_id="successor")
    assert taken is not None and taken.run.run_id == successor
    lane = await reclaim_lane(
        store,
        cast(Any, SimpleNamespace(owner_id=_OWNER, run_id=successor, execution=taken.execution)),
        await taken.execution.session_repository.load(session_id),
        LaneId.main(),
    )
    state = lane.tree.lane(LaneId.main()).state.value
    assert isinstance(state, LaneState) and state.active_operation_id is None
    assert [type(state) for state in _operation_states(lane)] == [OperationCancelled]


async def test_recoveries_that_commit_something_new_are_not_counted_against_the_bound(pool) -> None:
    """Each worker here gets one turn through (its answer and its Tool result are committed) before it
    dies: more recoveries than the bound allows, and the Run is neither abandoned nor held back."""
    store = await _store(pool)
    claimed = await _claim(pool)
    turns = 2 * MAX_RECLAIMS_WITHOUT_PROGRESS
    script = [_a_tool_turn(f"c{n}") for n in range(turns)] + [
        AssistantTurn(text="done", tool_calls=(), stop_reason="stop")
    ]
    runtime, session_id = await _process_over(claimed, script=script, lives=1)
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="progresses",
        content="question",
        plan=_PLAN,
    )
    current: ClaimedRun | None = claimed
    recoveries = 0
    while True:
        assert current is not None, "a Run that made progress was abandoned"
        runtime, _ = await _process_over(current, script=script, lives=1)
        try:
            final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
        except asyncio.CancelledError:
            await _worker_dies_and_its_lease_lapses(pool, claimed.run.run_id)
            current = await store.claim_next(worker_id=f"worker-{recoveries}")
            recoveries += 1
            assert current is not None
            assert current.run.reclaims_without_progress == 1
            continue
        assert isinstance(final.state, OperationCompleted)
        break

    assert recoveries == turns > MAX_RECLAIMS_WITHOUT_PROGRESS
    run = await store.get_run(owner_id=_OWNER, run_id=claimed.run.run_id)
    assert run is not None and run.status == "running"


async def test_terminal_operation_meta_plan_json_is_slimmed_in_postgres(pool) -> None:
    """Terminalizing an Operation slims its stored ``operation_meta.plan_json`` to ``{}`` while
    preserving ``idempotency_key``, ``acceptance_digest``, and ``plan_digest``."""
    claimed = await _claim(pool)
    repository = claimed.execution.session_repository
    epoch = claimed.execution.fencing_epoch
    session_id = _claimed_session(claimed)
    tool = AgentTool(name="lookup", description="lookup", input_model=Args, execute=_unused)
    plan = AgentRunPlan.from_tools([tool], model_role="query", context_policy_revision="v1")
    effects = Effects(session_id=session_id)
    effects.turns = [AssistantTurn(text="final answer", tool_calls=(), stop_reason="stop")]
    runtime = AgentSessionRuntime(
        repository=repository, effects=effects, tools=[tool], fencing_epoch=epoch, holder="run"
    )
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="slim-meta-op",
        content="hello",
        plan=plan,
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)

    # Verify the underlying Postgres JSONB row itself was slimmed on terminal commit.
    async with pool.acquire() as conn:
        raw_plan = await conn.fetchval(
            "SELECT payload_json->>'plan_json' FROM dlightrag_agent_session_registers "
            "WHERE owner_id = $1 AND session_id = $2 "
            "  AND register_kind = 'operation_meta' AND register_key = $3",
            _OWNER,
            uuid.UUID(session_id.value),
            accepted.operation_id.value,
        )
    assert raw_plan == "{}"

    # Idempotent replay still matches the preserved acceptance_digest and plan_digest.
    replayed = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="slim-meta-op",
        content="hello",
        plan=plan,
    )
    assert replayed.created is False
    assert replayed.operation_id == accepted.operation_id


async def test_sixteen_parallel_children_commit_without_parent_row_for_update_contention(
    pool,
) -> None:
    """16 concurrent Child Session transactions share-lock ``dlightrag_runs`` (FOR SHARE) so
    they commit in parallel without serializing on an exclusive FOR UPDATE parent-row lock,
    while parent reclaim/terminalization still fences them."""
    store = await _store(pool)
    claimed = await _claim(pool)
    run_id = claimed.run.run_id
    parent_session_id = _claimed_session(claimed)
    parent_epoch = claimed.run.fencing_epoch

    child_ids = [SessionId.new() for _ in range(16)]
    child_epochs: list[int] = []
    for idx, child_id in enumerate(child_ids):
        assert await store.upsert_child_session(
            owner_id=_OWNER,
            run_id=run_id,
            child_session_id=child_id.value,
            parent_session_id=parent_session_id.value,
            parent_call_id=f"call-{idx}",
            worker_id=_WORKER,
            fencing_epoch=parent_epoch,
            objective=f"child-{idx}",
            context_mode="isolated",
            model_role="query",
            context_snapshot={
                "parent_session_id": parent_session_id.value,
                "parent_entry_id": EntryId.new().value,
                "depth": 0,
                "messages": [],
            },
            plan={"schema_version": 4, "tools": []},
        )
        epoch = await store.claim_child_session(
            owner_id=_OWNER,
            run_id=run_id,
            child_session_id=child_id.value,
            worker_id=_WORKER,
            fencing_epoch=parent_epoch,
        )
        assert isinstance(epoch, int)
        child_epochs.append(epoch)

    # Hold a FOR SHARE lock on the parent run row on a separate connection; if any child txn
    # tried to take FOR UPDATE on dlightrag_runs or UPDATE dlightrag_runs, it would block
    # and time out! With FOR SHARE + skipped parent progress update, all 16 commit cleanly.
    async with pool.acquire() as holder_conn:
        async with holder_conn.transaction():
            locked = await holder_conn.fetchval(
                "SELECT 1 FROM dlightrag_runs WHERE owner_id = $1 AND run_id = $2 FOR SHARE",
                _OWNER,
                uuid.UUID(run_id),
            )
            assert locked == 1

            async def commit_child(child_id: SessionId, child_epoch: int, idx: int) -> None:
                parent_repo = claimed.execution.session_repository
                assert isinstance(parent_repo, PGAgentSessionRepository)
                child_repo = parent_repo.for_child(child_id, fencing_epoch=child_epoch)
                entry = UserMessageEntry(
                    entry_id=EntryId.new(),
                    session_id=child_id,
                    timestamp=datetime.now(UTC),
                    content=f"child work {idx}",
                )
                head = LaneHead(LaneId.main(), entry.entry_id)
                state = LaneState(LaneId.main())
                outcome = await child_repo.transact(
                    session_id=child_id,
                    fencing_epoch=child_epoch,
                    transaction=SessionTransaction.from_parts(
                        entries=[entry],
                        register_writes=[SetRegister(head), SetRegister(state)],
                        expectations=[
                            RegisterExpectation(head.ref, None),
                            RegisterExpectation(state.ref, None),
                        ],
                    ),
                )
                assert isinstance(outcome, TransactionCommit)
                assert await store.heartbeat_child_session(
                    owner_id=_OWNER,
                    run_id=run_id,
                    child_session_id=child_id.value,
                    worker_id=_WORKER,
                    fencing_epoch=parent_epoch,
                    child_fencing_epoch=child_epoch,
                )

            await asyncio.wait_for(
                asyncio.gather(
                    *(
                        commit_child(cid, ep, i)
                        for i, (cid, ep) in enumerate(zip(child_ids, child_epochs, strict=True))
                    )
                ),
                timeout=10.0,
            )


async def test_slim_child_status_projection_excludes_large_jsonb_columns(pool) -> None:
    """``load_child_status`` and ``list_child_statuses`` return lightweight scalar columns and
    dispatch flags without fetching or deserializing ``context_snapshot_json`` or ``plan_json``."""
    store = await _store(pool)
    claimed = await _claim(pool)
    run_id = claimed.run.run_id
    parent_session_id = _claimed_session(claimed)
    child_id = SessionId.new()
    heavy = "x" * 200_000
    assert await store.upsert_child_session(
        owner_id=_OWNER,
        run_id=run_id,
        child_session_id=child_id.value,
        parent_session_id=parent_session_id.value,
        parent_call_id="call-heavy",
        parent_intent_id=IntentId.new().value,
        worker_id=_WORKER,
        fencing_epoch=claimed.run.fencing_epoch,
        objective="heavy child",
        context_mode="parent",
        model_role="query",
        context_snapshot={
            "parent_session_id": parent_session_id.value,
            "parent_entry_id": EntryId.new().value,
            "depth": 0,
            "messages": [{"role": "user", "content": heavy}],
        },
        plan={"schema_version": 4, "tools": [{"name": "t", "blob": heavy}]},
        budget={"provider_attempt_limit": 2},
        host_state={"wake": "each", "title": "Heavy Child"},
    )

    slim = await store.load_child_status(
        owner_id=_OWNER, run_id=run_id, child_session_id=child_id.value
    )
    assert slim is not None
    assert slim["child_session_id"] == child_id.value
    assert slim["status"] == "running"
    assert slim["has_dispatch_envelope"] is True
    assert slim["envelope_parent_session_id"] == parent_session_id.value
    assert slim["host_state"] == {"wake": "each", "title": "Heavy Child"}
    for heavy_key in ("context_snapshot", "plan", "budget", "tools", "operation_usage"):
        assert heavy_key not in slim

    statuses = await store.list_child_statuses(owner_id=_OWNER, run_id=run_id)
    assert len(statuses) == 1
    assert statuses[0]["child_session_id"] == child_id.value
    assert "context_snapshot" not in statuses[0]
    assert "plan" not in statuses[0]


async def test_pg_child_memory_operation_event_uses_parent_fencing_epoch(pool) -> None:
    """A child session whose fencing_epoch differs from its parent Run's epoch still writes
    memory_operation_settled events using the parent Run's fencing_epoch."""
    from dlightrag.engine.agent.session.transactions import HostDeltaSettlement
    from dlightrag.engine.runtime.settlements import (
        EffectHostUpdate,
        MemoryOperationSettlement,
    )

    store = await _store(pool)
    first_claim = await _claim(pool)
    run_id = first_claim.run.run_id
    # Expire lease and reclaim so parent fencing_epoch becomes 2 (distinct from child epoch 1!).
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_runs SET lease_expires_at = NOW() - INTERVAL '1 minute'"
            " WHERE owner_id = $1 AND run_id = $2",
            _OWNER,
            uuid.UUID(run_id),
        )
    reclaimed = await store.claim_next(worker_id=_WORKER, run_kinds=("answer",))
    assert reclaimed is not None
    assert reclaimed.run.run_id == run_id
    assert reclaimed.run.fencing_epoch == 2

    parent_session_id = _claimed_session(reclaimed)
    child_id = SessionId.new()
    assert await store.upsert_child_session(
        owner_id=_OWNER,
        run_id=run_id,
        child_session_id=child_id.value,
        parent_session_id=parent_session_id.value,
        parent_call_id="call-mem",
        parent_intent_id=IntentId.new().value,
        worker_id=_WORKER,
        fencing_epoch=reclaimed.run.fencing_epoch,
        objective="child memory write",
        context_mode="isolated",
        model_role="query",
        context_snapshot={},
        plan={"schema_version": 4},
        budget={},
        host_state={},
    )
    child_epoch = await store.claim_child_session(
        owner_id=_OWNER,
        run_id=run_id,
        child_session_id=child_id.value,
        worker_id=_WORKER,
        fencing_epoch=reclaimed.run.fencing_epoch,
    )
    assert child_epoch == 1
    assert child_epoch != reclaimed.run.fencing_epoch

    parent_repo = reclaimed.execution.session_repository
    assert isinstance(parent_repo, PGAgentSessionRepository)
    child_repo = parent_repo.for_child(child_id, fencing_epoch=child_epoch)
    entry = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=child_id,
        timestamp=datetime.now(UTC),
        content="remember preference",
    )
    head = LaneHead(LaneId.main(), entry.entry_id)
    state = LaneState(LaneId.main())
    outcome = await child_repo.transact(
        session_id=child_id,
        fencing_epoch=child_epoch,
        transaction=SessionTransaction.from_parts(
            entries=[entry],
            register_writes=[SetRegister(head), SetRegister(state)],
            expectations=[
                RegisterExpectation(head.ref, None),
                RegisterExpectation(state.ref, None),
            ],
            host_deltas=[
                HostDeltaSettlement(
                    intent_id=IntentId.new(),
                    value=EffectHostUpdate(
                        memory_operation=MemoryOperationSettlement(
                            operation="remember",
                            outcome="changed",
                            kind="preference",
                            body="Prefer concise tables.",
                            memory_ids=("mem-1",),
                            change_id="chg-1",
                        )
                    ),
                )
            ],
        ),
    )
    assert isinstance(outcome, TransactionCommit)
    events = await store.read_event_page(owner_id=_OWNER, run_id=run_id, after_sequence=0)
    mem_events = [ev for ev in events if ev.event_type == "memory_operation_settled"]
    assert len(mem_events) == 1
    assert mem_events[0].payload["operation"] == "remember"
    assert mem_events[0].payload["session_id"] == child_id.value
