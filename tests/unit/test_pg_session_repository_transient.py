# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Transient PostgreSQL failures on Session reads defer the Run instead of faulting the Session."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import asyncpg
import pytest
from pydantic import BaseModel

from dlightrag.adapters.postgres.answer.session_repository import PGAgentSessionRepository
from dlightrag.engine.agent.session.ids import AttemptId, LaneId, SessionId
from dlightrag.engine.agent.session.memory import MemoryAgentSessionRepository
from dlightrag.engine.agent.session.plan import AgentRunPlan, AgentToolPlan
from dlightrag.engine.agent.session.registers import RegisterRef, RequestSnapshot
from dlightrag.engine.agent.session.repository import AgentSessionSnapshot
from dlightrag.engine.agent.session.runtime import (
    AgentSessionRuntime,
    AssembledRequest,
    CompactionResult,
    RuntimeContext,
    ToolEffectResult,
)
from dlightrag.engine.agent.tools.contracts import AgentTool, SourceOrder, ToolResult
from dlightrag.engine.ai.messages import AssistantTurn
from dlightrag.engine.dependencies import TransientDependencyError


class _FailingConn:
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    @asynccontextmanager
    async def transaction(self, **_kwargs: Any) -> AsyncIterator[None]:
        yield

    async def fetchrow(self, *_args: Any, **_kwargs: Any) -> Any:
        raise self._exc

    async def fetch(self, *_args: Any, **_kwargs: Any) -> Any:
        raise self._exc


class _FailingPool:
    def __init__(self, exc: Exception, *, on_acquire: bool = False) -> None:
        self._exc = exc
        self._on_acquire = on_acquire

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[Any]:
        if self._on_acquire:
            raise self._exc
        yield _FailingConn(self._exc)


def _repo(pool: Any) -> PGAgentSessionRepository:
    return PGAgentSessionRepository(
        pool=pool,
        owner_id="owner-1",
        run_id=uuid.uuid4(),
        worker_id="worker-1",
        lease_owner="lease-1",
        fencing_epoch=1,
    )


@pytest.mark.parametrize(
    "exc",
    [
        asyncpg.exceptions.ConnectionDoesNotExistError("connection was closed"),
        asyncpg.exceptions.TooManyConnectionsError("too many connections"),
        asyncpg.exceptions.SerializationError("could not serialize access"),
        ConnectionResetError("peer reset"),
        TimeoutError("db read timeout"),
    ],
)
async def test_pg_session_reads_translate_transient_failures_to_dependency_errors(
    exc: Exception,
) -> None:
    session_id = SessionId.new()
    previous = AgentSessionSnapshot(
        session_id=session_id,
        commit_sequence=0,
        last_entry_sequence=0,
        entries=(),
        registers=(),
    )
    repo = _repo(_FailingPool(exc))

    for call in (
        lambda: repo.load(session_id),
        lambda: repo.refresh(session_id, previous=previous),
        lambda: repo.load_latest_evidence(session_id),
        lambda: repo.load_branch_evidence(session_id),
    ):
        with pytest.raises(TransientDependencyError) as raised:
            await call()
        assert raised.value.component == "database"


async def test_pg_session_read_translates_pool_acquire_outage() -> None:
    repo = _repo(
        _FailingPool(asyncpg.exceptions.CannotConnectNowError("starting up"), on_acquire=True)
    )
    with pytest.raises(TransientDependencyError) as raised:
        await repo.load(SessionId.new())
    assert raised.value.component == "database"


async def test_pg_session_read_preserves_non_transient_errors() -> None:
    repo = _repo(_FailingPool(ValueError("corrupt payload")))
    with pytest.raises(ValueError, match="corrupt payload"):
        await repo.load(SessionId.new())


class _EmptyArgs(BaseModel):
    pass


async def _noop_tool(_args: BaseModel, _runtime: Any) -> ToolResult:
    return ToolResult.text("ok")


class _StubEffects:
    async def assemble_request(
        self, context: RuntimeContext, *, compaction_declined: bool = False
    ) -> AssembledRequest:
        del compaction_declined
        return AssembledRequest(
            RequestSnapshot.from_values(
                operation_id=context.operation_id,
                turn_number=getattr(context.state, "turn_count", 0) + 1,
                plan_digest=context.meta.plan_digest,
                model_role="query",
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
                tool_choice="auto",
                max_tokens=128,
            )
        )

    async def call_provider(
        self,
        context: RuntimeContext,
        request: RequestSnapshot,
        attempt_id: AttemptId,
        emit_ephemeral: Any,
    ) -> AssistantTurn:
        del context, request, attempt_id, emit_ephemeral
        return AssistantTurn(text="done", stop_reason="stop", tool_calls=())

    async def execute_tool(
        self,
        context: RuntimeContext,
        item: Any,
        arguments: Any,
        attempt_id: AttemptId,
        emit_ephemeral: Any,
        in_source_order: SourceOrder,
    ) -> ToolEffectResult[Any]:
        del context, item, arguments, attempt_id, emit_ephemeral, in_source_order
        raise AssertionError("not expected")

    async def compact(self, context: RuntimeContext, attempt: int) -> CompactionResult:
        del context, attempt
        raise AssertionError("not expected")


async def test_transient_db_read_during_drive_defers_without_writing_session_fault() -> None:
    """A transient PG read error inside drive() raises TransientDependencyError and never faults."""
    backing = MemoryAgentSessionRepository[None]()
    pg_failure = _repo(_FailingPool(asyncpg.exceptions.ConnectionDoesNotExistError("gone")))
    fail_next_refresh = False

    class _FlakyRefreshRepo:
        async def load(self, session_id: SessionId) -> AgentSessionSnapshot:
            return await backing.load(session_id)

        async def refresh(
            self, session_id: SessionId, *, previous: AgentSessionSnapshot
        ) -> AgentSessionSnapshot:
            nonlocal fail_next_refresh
            if fail_next_refresh:
                fail_next_refresh = False
                return await pg_failure.refresh(session_id, previous=previous)
            return await backing.refresh(session_id, previous=previous)

        async def transact(self, **kwargs: Any) -> Any:
            nonlocal fail_next_refresh
            outcome = await backing.transact(**kwargs)
            # Trigger a transient PG read failure on the refresh inside _call_provider().
            if any(
                write.ref.kind == "operation_state"
                and getattr(getattr(write, "value", None), "state", None) is not None
                and getattr(write.value.state, "state_type", None) == "provider_request_pending"
                and getattr(write.value.state, "provider_attempts", 0) == 1
                for write in kwargs["transaction"].register_writes
            ):
                fail_next_refresh = True
            return outcome

    tool = AgentTool("noop", "noop", _EmptyArgs, execute=_noop_tool)
    plan = AgentRunPlan(
        model_role="query",
        context_policy_revision="v1",
        tools=(AgentToolPlan.from_tool(tool),),
    )
    runtime = AgentSessionRuntime(
        repository=_FlakyRefreshRepo(),  # type: ignore[arg-type]
        effects=_StubEffects(),
        tools=(tool,),
        fencing_epoch=1,
        holder="run-1",
    )
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="transient-db-read",
        content="question",
        plan=plan,
    )

    with pytest.raises(TransientDependencyError) as raised:
        await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)

    assert raised.value.component == "database"
    snapshot = await backing.load(session_id)
    assert not any(
        record.ref == RegisterRef("session_fault", "session") for record in snapshot.registers
    )

    # A subsequent drive resumes cleanly and finishes without Session corruption.
    resumed = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert resumed.state.state_type == "completed"
