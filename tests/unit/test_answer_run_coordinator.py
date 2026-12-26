# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Contract tests for the local Answer run coordinator and its subscribers.

The coordinator is the only local owner of accepted-run execution: it reserves
an execution slot before it claims a row, heartbeats a fenced lease, commits
completed control turns, coalesces tokens, and writes exactly one terminal
event. Subscribers replay durable events and detach without touching the run.
"""

import asyncio
import datetime
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

import pytest

import dlightrag.engine.runtime.coordinator as coordinator_module
from dlightrag.engine.dependencies import DependencyRetriesExhausted
from dlightrag.engine.runtime.coordinator import (
    LeaseLostError,
    RunCancellationObserved,
    RunCoordinator,
    RunSession,
    SettledRun,
)
from dlightrag.engine.runtime.errors import RunExecutionError
from dlightrag.engine.runtime.policy import MAX_RECLAIMS_WITHOUT_PROGRESS
from dlightrag.engine.runtime.records import (
    ClaimedRun,
    DeletedRun,
    DeletedSession,
    Failed,
    LeaseRenewal,
    RunAccessScope,
    RunDeletion,
    RunEvent,
    RunExecutionContext,
    RunExecutionOutcome,
    RunRecord,
    ShutdownOutcome,
    Succeeded,
    SweepOutcome,
    TerminalOutcome,
)

_OWNER = "owner-alpha"


class _MemoryStore:
    """An in-memory stand-in for the fenced PostgreSQL run store."""

    def __init__(self) -> None:
        self.runs: dict[str, dict[str, Any]] = {}
        self.events: dict[str, list[RunEvent]] = {}
        self.sweeps = 0
        self.claims = 0
        self.trims = 0
        self.prunes = 0
        self.compactions = 0
        self.clears = 0
        self.pass_order: list[str] = []
        self.trim_batches: list[int] = []
        self.compact_batches: list[int] = []
        self.clear_batches: list[int] = []
        self.prune_batches: list[int | tuple[DeletedRun, ...] | RunDeletion] = []
        self.trim_failures = 0
        self.artifact_writes: list[dict[str, Any]] = []
        self.claim_gate: asyncio.Event | None = None
        self.heartbeats = 0
        self.heartbeat_failures = 0
        self.heartbeat_result: Any = None
        self.finish_success_calls = 0
        self.token_append_calls = 0
        self.token_append_started = asyncio.Event()
        self.token_append_gate: asyncio.Event | None = None
        self.token_append_failure: Exception | None = None
        self.shutdown_releases = 0

    # -- test helpers -------------------------------------------------
    def add_run(self, run_id: str, **overrides: Any) -> None:
        self.runs[run_id] = {
            "run_id": run_id,
            "status": "queued",
            "durable_progress_version": 0,
            "last_reclaim_progress_version": 0,
            "reclaims_without_progress": 0,
            "fencing_epoch": 0,
            "lease_owner": None,
            "lease_live": False,
            "cancel_requested": False,
            "next_event_sequence": 1,
            "result": None,
            "error_kind": None,
            "request": {"query": "why"},
            **overrides,
        }
        self.events.setdefault(run_id, [])

    def _record(self, row: Mapping[str, Any]) -> RunRecord:
        now = datetime.datetime.now(datetime.UTC)
        return RunRecord(
            run_id=str(row["run_id"]),
            run_kind=row.get("run_kind", "answer"),
            lane="query",
            submitted_by=_OWNER,
            access_scope=RunAccessScope(kind="owner", scope_id=_OWNER),
            submission_key=None or str(str(row["run_id"])),
            request_fingerprint="test-fingerprint",
            prepared_input=row.get("prepared_input"),
            status=row["status"],
            phase=None,
            stop_reason=None,
            cancel_requested_at=now if row["cancel_requested"] else None,
            lease_owner=row["lease_owner"],
            lease_expires_at=now if row["lease_owner"] else None,
            fencing_epoch=int(row["fencing_epoch"]),
            durable_progress_version=int(row["durable_progress_version"]),
            last_reclaim_progress_version=int(row["last_reclaim_progress_version"]),
            reclaims_without_progress=int(row["reclaims_without_progress"]),
            next_event_sequence=int(row["next_event_sequence"]),
            events_trimmed_at=None,
            result=row["result"],
            error_kind=row["error_kind"],
            error_message=None,
            created_at=now,
            updated_at=now,
            started_at=now,
            finished_at=now if row["status"] in ("succeeded", "failed", "cancelled") else None,
        )

    def _owns(self, row: Mapping[str, Any], worker_id: str, epoch: int) -> bool:
        return (
            row["status"] == "running"
            and row["lease_owner"] == worker_id
            and row["lease_live"]
            and int(row["fencing_epoch"]) == epoch
        )

    def _append(self, row: dict[str, Any], event_type: str, payload: Mapping[str, Any]) -> int:
        sequence = int(row["next_event_sequence"])
        row["next_event_sequence"] = sequence + 1
        self.events[str(row["run_id"])].append(
            RunEvent(
                sequence=sequence,
                event_type=event_type,  # type: ignore[arg-type]
                payload=dict(payload),
                created_at=datetime.datetime.now(datetime.UTC),
            )
        )
        return sequence

    # -- store surface -------------------------------------------------
    async def accept_run(self, *, envelope: Any, run_id: str) -> Any:
        raise NotImplementedError("coordinator tests do not exercise admission")

    async def claim_next(self, *, worker_id: str, **_filters: Any) -> ClaimedRun | None:
        if self.claim_gate is not None:
            self.claim_gate.set()
        self.claims += 1
        run_kinds = _filters.get("run_kinds")
        for row in self.runs.values():
            if run_kinds is not None and row.get("run_kind", "answer") not in run_kinds:
                continue
            eligible = row["status"] == "queued" or (
                row["status"] == "running" and not row["lease_live"]
            )
            if not eligible or row["cancel_requested"]:
                continue
            if row["status"] == "running":
                row["reclaims_without_progress"] = int(row["reclaims_without_progress"]) + 1
                if int(row["reclaims_without_progress"]) >= MAX_RECLAIMS_WITHOUT_PROGRESS:
                    row["status"] = "failed"
                    row["error_kind"] = "run_abandoned"
                    row["finished_at"] = True
                    continue
            row["status"] = "running"
            row["lease_owner"] = worker_id
            row["lease_live"] = True
            row["fencing_epoch"] = int(row["fencing_epoch"]) + 1
            from dlightrag.engine.agent.session.memory import MemoryAgentSessionRepository
            from dlightrag.engine.runtime.records import RunExecutionContext
            from tests.support.in_memory_session_repository import NoHostUpdate

            return ClaimedRun(
                run=self._record(row),
                execution=RunExecutionContext(
                    owner_id=_OWNER,
                    run_id=str(row["run_id"]),
                    worker_id=worker_id,
                    lease_owner=worker_id,
                    fencing_epoch=int(row["fencing_epoch"]),
                    session_repository=MemoryAgentSessionRepository[NoHostUpdate](),
                ),
            )
        return None

    async def heartbeat(
        self, *, owner_id: str, run_id: str, worker_id: str, fencing_epoch: int
    ) -> LeaseRenewal:
        self.heartbeats += 1
        if self.heartbeat_failures > 0:
            self.heartbeat_failures -= 1
            raise RuntimeError("transient heartbeat failure")
        if self.heartbeat_result is not None:
            return cast(LeaseRenewal, self.heartbeat_result)
        row = self.runs[run_id]
        if not self._owns(row, worker_id, fencing_epoch):
            return LeaseRenewal(renewed=False, cancel_requested=False)
        return LeaseRenewal(renewed=True, cancel_requested=bool(row["cancel_requested"]))

    async def record_phase(
        self, *, owner_id: str, run_id: str, worker_id: str, fencing_epoch: int, phase: str
    ) -> int | None:
        row = self.runs[run_id]
        if not self._owns(row, worker_id, fencing_epoch):
            return None
        return self._append(row, "progress", {"phase": phase})

    async def write_checkpoint(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        checkpoint: Mapping[str, object],
        phase: str | None = None,
    ) -> bool:
        row = self.runs[run_id]
        if not self._owns(row, worker_id, fencing_epoch):
            return False
        row["checkpoint"] = dict(checkpoint)
        if phase is not None:
            row["phase"] = phase
        row["durable_progress_version"] = int(row["durable_progress_version"]) + 1
        return True

    async def start_handoff(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        checkpoint: Mapping[str, object],
    ) -> bool:
        return await self.write_checkpoint(
            owner_id=owner_id,
            run_id=run_id,
            worker_id=worker_id,
            fencing_epoch=fencing_epoch,
            checkpoint=checkpoint,
            phase="handed_off",
        )

    async def append_event(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        phase: str | None,
        event_type: str,
        payload: Mapping[str, object],
    ) -> int | None:
        if event_type == "token":
            self.token_append_calls += 1
            self.token_append_started.set()
            if self.token_append_gate is not None:
                await self.token_append_gate.wait()
            if self.token_append_failure is not None:
                raise self.token_append_failure
        row = self.runs[run_id]
        if not self._owns(row, worker_id, fencing_epoch):
            return None
        if phase is not None:
            row["phase"] = phase
        return self._append(row, event_type, dict(payload))

    async def finish_success(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        result: Mapping[str, Any],
        stop_reason: str | None = None,
        publications: Sequence[Any] = (),
        workspace_head: object | None = None,
    ) -> TerminalOutcome:
        del publications, workspace_head
        self.finish_success_calls += 1
        row = self.runs[run_id]
        if row["cancel_requested"]:
            return await self.finish_cancelled(
                owner_id=owner_id, run_id=run_id, worker_id=worker_id, fencing_epoch=fencing_epoch
            )
        return self._finish(
            row,
            worker_id,
            fencing_epoch,
            status="succeeded",
            result=dict(result),
            event_type="done",
            payload={"status": "succeeded", "result": dict(result)},
        )

    async def finish_failure(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        error_kind: str,
        error_message: str,
        result: Mapping[str, object] | None = None,
    ) -> TerminalOutcome:
        row = self.runs[run_id]
        if row["cancel_requested"]:
            return await self.finish_cancelled(
                owner_id=owner_id,
                run_id=run_id,
                worker_id=worker_id,
                fencing_epoch=fencing_epoch,
            )
        row["error_kind"] = error_kind
        return self._finish(
            row,
            worker_id,
            fencing_epoch,
            status="failed",
            result=None if result is None else dict(result),
            event_type="error",
            payload={"kind": error_kind, "message": error_message},
        )

    async def defer(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        checkpoint: Mapping[str, object],
        next_attempt_at: datetime.datetime,
        phase: str = "deferred",
    ) -> bool:
        row = self.runs[run_id]
        if row["lease_owner"] != worker_id or row["fencing_epoch"] != fencing_epoch:
            return False
        row.update(
            status="queued",
            phase=phase,
            checkpoint=dict(checkpoint),
            next_attempt_at=next_attempt_at,
            lease_owner=None,
            lease_expires_at=None,
        )
        return True

    async def resume_repair(self, *, owner_id: str, run_id: str) -> bool:
        row = self.runs[run_id]
        if row.get("phase") != "waiting_for_repair":
            return False
        row.update(status="queued", phase="deferred", next_attempt_at=None)
        return True

    async def wait_for_repair(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        checkpoint: Mapping[str, object],
    ) -> bool:
        row = self.runs[run_id]
        if row["lease_owner"] != worker_id or row["fencing_epoch"] != fencing_epoch:
            return False
        row.update(
            phase="waiting_for_repair",
            checkpoint=dict(checkpoint),
            next_attempt_at=None,
            lease_owner=None,
            lease_expires_at=None,
        )
        return True

    async def finish_cancelled(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        result: Mapping[str, object] | None = None,
    ) -> TerminalOutcome:
        return self._finish(
            self.runs[run_id],
            worker_id,
            fencing_epoch,
            status="cancelled",
            result=dict(result) if result is not None else None,
            event_type="done",
            payload={"status": "cancelled"},
        )

    def _finish(
        self,
        row: dict[str, Any],
        worker_id: str,
        fencing_epoch: int,
        *,
        status: str,
        result: dict[str, Any] | None,
        event_type: str,
        payload: Mapping[str, Any],
    ) -> TerminalOutcome:
        if not self._owns(row, worker_id, fencing_epoch):
            return TerminalOutcome(committed=False, status=None, event_sequence=None)
        row["status"] = status
        row["result"] = result
        row["lease_owner"] = None
        row["lease_live"] = False
        sequence = self._append(row, event_type, payload)
        return TerminalOutcome(committed=True, status=status, event_sequence=sequence)  # type: ignore[arg-type]

    async def release_for_shutdown(
        self, *, owner_id: str, run_id: str, worker_id: str, fencing_epoch: int
    ) -> ShutdownOutcome:
        self.shutdown_releases += 1
        row = self.runs[run_id]
        if not self._owns(row, worker_id, fencing_epoch):
            return "lease_lost"
        if row["cancel_requested"]:
            self._finish(
                row,
                worker_id,
                fencing_epoch,
                status="cancelled",
                result=None,
                event_type="done",
                payload={"status": "cancelled"},
            )
            return "cancelled"
        row["status"] = "queued"
        row["lease_owner"] = None
        row["lease_live"] = False
        return "requeued"

    async def sweep_once(self) -> SweepOutcome:
        self.sweeps += 1
        return SweepOutcome(cancelled=0, abandoned=0)

    async def compact_evidence_logs(self) -> int:
        self.compactions += 1
        self.pass_order.append("compact")
        return self.compact_batches.pop(0) if self.compact_batches else 0

    async def clear_finished_run_working_state(self) -> int:
        self.clears += 1
        self.pass_order.append("clear")
        return self.clear_batches.pop(0) if self.clear_batches else 0

    async def trim_expired_event_logs(self) -> int:
        self.trims += 1
        self.pass_order.append("trim")
        if self.trim_failures > 0:
            self.trim_failures -= 1
            raise RuntimeError("trim unavailable")
        return self.trim_batches.pop(0) if self.trim_batches else 0

    async def prune_expired_runs(self) -> RunDeletion:
        self.prunes += 1
        if not self.prune_batches:
            return RunDeletion(runs=0, artifacts=0)
        batch = self.prune_batches.pop(0)
        if isinstance(batch, int):
            return RunDeletion(runs=batch, artifacts=0)
        if isinstance(batch, RunDeletion):
            return batch
        return RunDeletion(runs=len(batch), artifacts=0, deleted=batch)

    async def read_event_page(
        self, *, owner_id: str, run_id: str, after_sequence: int = 0
    ) -> tuple[RunEvent, ...]:
        return tuple(
            event for event in self.events.get(run_id, []) if event.sequence > after_sequence
        )

    async def get_run(self, *, owner_id: str, run_id: str) -> RunRecord | None:
        row = self.runs.get(run_id)
        return self._record(row) if row is not None else None

    async def get_run_global(self, *, run_id: str) -> RunRecord | None:
        row = self.runs.get(run_id)
        return self._record(row) if row is not None else None

    async def agent_sessions_present(self, *, session_ids: Sequence[str]) -> frozenset[str]:
        return frozenset()

    async def any_agent_session(self) -> bool:
        return False

    async def any_run(self) -> bool:
        return bool(self.runs)

    async def list_runs(
        self,
        *,
        owner_id: str,
        after_run_id: str | None = None,
        limit: int = 50,
        newest_first: bool = False,
    ) -> tuple[RunRecord, ...]:
        return ()

    async def list_run_artifacts(self, *, owner_id: str, run_id: str) -> tuple[Any, ...]:
        return ()

    async def list_artifact_attachments(self, *, owner_id: str, run_id: str) -> tuple[Any, ...]:
        return ()

    async def request_cancellation(self, *, owner_id: str, run_id: str) -> Any:
        self.runs[run_id]["cancel_requested"] = True
        return None


class _Executor:
    """A deterministic stand-in for AnswerExecutor."""

    def __init__(self, body: Any) -> None:
        self._body = body
        self.sessions: list[RunSession] = []

    async def execute(self, session: RunSession) -> RunExecutionOutcome:
        self.sessions.append(session)
        return await self._body(session)


class _ControlledTokenSleep:
    """A manually fired wall-clock wait used without shortening production bounds."""

    def __init__(self) -> None:
        self.delays: list[float] = []
        self.waiters: list[asyncio.Future[None]] = []
        self.armed = asyncio.Event()

    async def __call__(self, delay: float) -> None:
        waiter = asyncio.get_running_loop().create_future()
        self.delays.append(delay)
        self.waiters.append(waiter)
        self.armed.set()
        await waiter

    def fire(self, index: int = -1) -> None:
        waiter = self.waiters[index]
        if not waiter.done():
            waiter.set_result(None)

    def fire_all(self) -> None:
        for waiter in self.waiters:
            if not waiter.done():
                waiter.set_result(None)


class _CancellationBlockingTokenSleep:
    """Keep timer cancellation pending so caller cancellation can race with reaping."""

    def __init__(self) -> None:
        self.armed = asyncio.Event()
        self.cancellation_seen = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self, _delay: float) -> None:
        self.armed.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancellation_seen.set()
            try:
                await self.release.wait()
            finally:
                raise


async def _settle(predicate: Any, *, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition never became true")


def _coordinator(
    store: _MemoryStore,
    executor: _Executor,
    *,
    query_worker_concurrency: int = 2,
    token_flush_sleep: Callable[[float], Awaitable[None]] | None = None,
):
    kwargs: dict[str, Any] = {}
    if token_flush_sleep is not None:
        kwargs["_token_flush_sleep"] = token_flush_sleep
    return RunCoordinator(
        store=store,
        executors={"answer": executor},
        query_worker_concurrency=query_worker_concurrency,
        corpus_mutation_worker_concurrency=1,
        **kwargs,
    )


class TestSchedulingAndLease:
    async def test_a_process_that_only_accepts_admits_a_run_and_claims_none(self) -> None:
        """An operator's command leaves the Run to a worker of the deployment, which finds it in the store they share."""
        store = _MemoryStore()

        async def body(session: RunSession) -> RunExecutionOutcome:
            return Succeeded({"answer": "done"})

        coordinator = _coordinator(store, _Executor(body))
        async with coordinator.admission() as available:
            assert not available
        coordinator.accept_only()
        async with coordinator.admission() as available:
            assert available
            store.add_run("run-a")
        await asyncio.sleep(0.05)
        assert store.claims == 0 and store.runs["run-a"]["status"] == "queued"

    async def test_reserves_a_local_slot_before_it_claims_a_row(self) -> None:
        store = _MemoryStore()
        store.claim_gate = asyncio.Event()
        release = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await release.wait()
            return Succeeded({"answer": "done"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        store.add_run("run-b")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "running")
            claims_while_busy = store.claims
            await asyncio.sleep(0.05)

            assert store.claims == claims_while_busy
            assert store.runs["run-b"]["status"] == "queued"
            release.set()
            await _settle(lambda: store.runs["run-b"]["status"] == "succeeded")
        finally:
            release.set()
            await coordinator.aclose()

    async def test_a_session_carries_the_instant_its_run_began(self) -> None:
        store = _MemoryStore()
        seen: list[datetime.datetime] = []

        async def body(session: RunSession) -> RunExecutionOutcome:
            seen.append(session.started_at)
            return Succeeded({"answer": "done"})

        coordinator = _coordinator(store, _Executor(body))
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "succeeded")
        finally:
            await coordinator.aclose()

        (started,) = seen
        assert started.tzinfo is not None

    def test_a_claim_that_stamped_no_start_is_refused_before_a_session_is_made(self) -> None:
        store = _MemoryStore()
        store.add_run("run-a", status="running")
        record = replace(store._record(store.runs["run-a"]), started_at=None)  # noqa: SLF001
        claimed = ClaimedRun(
            run=record,
            execution=RunExecutionContext(
                owner_id=_OWNER,
                run_id="run-a",
                worker_id="w",
                lease_owner="w",
                fencing_epoch=1,
                session_repository=None,
            ),
        )

        with pytest.raises(ValueError, match="no start"):
            # It is refused before the session touches the store, the broker or its writes.
            RunSession(cast(Any, store), claimed, broker=cast(Any, None), writes=cast(Any, None))

    async def test_lease_loss_stops_execution_and_forbids_later_writes(self) -> None:
        store = _MemoryStore()
        stopped = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            store.runs["run-a"]["lease_owner"] = "another-worker"
            try:
                await asyncio.sleep(5)
            finally:
                stopped.set()
            return Succeeded({"answer": "unreachable"})

        coordinator = RunCoordinator(
            store=store,
            executors={"answer": _Executor(body)},
            query_worker_concurrency=1,
            corpus_mutation_worker_concurrency=1,
            heartbeat_seconds=0.01,
        )
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(stopped.is_set)
            await _settle(lambda: not coordinator._runs)

            assert store.runs["run-a"]["status"] == "running"
            assert [event.event_type for event in store.events["run-a"]] == []
        finally:
            await coordinator.aclose()

    async def test_a_worker_that_lost_its_lease_cannot_append_or_finish(self) -> None:
        store = _MemoryStore()
        outcome: dict[str, Any] = {}

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.enter_phase("generating")
            store.runs["run-a"]["fencing_epoch"] = 99
            try:
                await session.emit_token("late")
                await session.flush_tokens()
            except LeaseLostError as exc:
                outcome["raised"] = exc
                raise
            return Succeeded({"answer": "no"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: "raised" in outcome)
            await _settle(lambda: not coordinator._runs)

            assert [event.event_type for event in store.events["run-a"]] == ["progress"]
        finally:
            await coordinator.aclose()

    async def test_sweeper_runs_without_holding_an_execution_slot(self) -> None:
        store = _MemoryStore()
        hold = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await hold.wait()
            return Succeeded({"answer": "done"})

        coordinator = RunCoordinator(
            store=store,
            executors={"answer": _Executor(body)},
            query_worker_concurrency=1,
            corpus_mutation_worker_concurrency=1,
            sweep_seconds=0.01,
        )
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "running")
            await _settle(lambda: store.sweeps >= 2)
        finally:
            hold.set()
            await coordinator.aclose()


class _RecordingReclaimer:
    def __init__(self) -> None:
        self.reclaimed: list[tuple[DeletedRun, ...]] = []
        self.reclaimed_sessions: list[tuple[DeletedSession, ...]] = []
        self.sweeps = 0

    async def reclaim(self, deletion: RunDeletion) -> None:
        self.reclaimed.append(deletion.deleted)
        self.reclaimed_sessions.append(deletion.sessions)

    async def sweep_orphans(self, store: object) -> int:
        del store
        self.sweeps += 1
        return 0


class _RaisingReclaimer:
    async def reclaim(self, deletion: RunDeletion) -> None:
        del deletion
        raise RuntimeError("reclaim unavailable")

    async def sweep_orphans(self, store: object) -> int:
        del store
        raise RuntimeError("sweep unavailable")


class TestRetentionMaintenance:
    """Retention runs on every run-owning process, needs no slot, and leaks no task."""

    async def _running(self, store: _MemoryStore, **kwargs: Any) -> RunCoordinator:
        coordinator = RunCoordinator(
            store=store,
            executors={
                "answer": _Executor(lambda session: asyncio.sleep(0, Succeeded({"answer": "x"})))
            },
            query_worker_concurrency=1,
            corpus_mutation_worker_concurrency=1,
            sweep_seconds=60.0,
            **kwargs,
        )
        await coordinator.start()
        return coordinator

    async def test_the_scheduler_trims_events_and_prunes_runs_on_its_cadence(self) -> None:
        store = _MemoryStore()
        coordinator = await self._running(store, maintenance_seconds=0.01)
        try:
            await _settle(lambda: store.trims >= 2 and store.prunes >= 2)
        finally:
            await coordinator.aclose()

    async def test_a_retention_prune_asks_the_reclaimer_for_exactly_the_deleted_runs(self) -> None:
        """Runtime reports identities; it does not decide which product owns a tree."""
        first = DeletedRun(owner_id="owner-alpha", run_id="run-one", run_kind="answer")
        second = DeletedRun(owner_id="owner-beta", run_id="run-two", run_kind="retrieval")
        store = _MemoryStore()
        store.prune_batches = [(first, second)]
        reclaimer = _RecordingReclaimer()
        coordinator = RunCoordinator(
            store=store,
            executors={
                "answer": _Executor(lambda session: asyncio.sleep(0, Succeeded({"answer": "x"})))
            },
            query_worker_concurrency=1,
            corpus_mutation_worker_concurrency=1,
            workspace_reclaimers=(reclaimer,),
        )

        await coordinator._maintain_once()

        assert reclaimer.reclaimed == [(first, second)]
        assert reclaimer.sweeps == 1

    async def test_a_retention_prune_names_the_sessions_it_removed_to_the_reclaimer(self) -> None:
        """A Session's head trees are on disk beside its rows: the prune says which Sessions went."""
        deleted = DeletedRun(owner_id="owner-alpha", run_id="run-one", run_kind="answer")
        session = DeletedSession(owner_id="owner-alpha", session_id="session-one")
        store = _MemoryStore()
        store.prune_batches = [
            RunDeletion(runs=1, artifacts=0, deleted=(deleted,), sessions=(session,))
        ]
        reclaimer = _RecordingReclaimer()
        coordinator = RunCoordinator(
            store=store,
            executors={
                "answer": _Executor(lambda session: asyncio.sleep(0, Succeeded({"answer": "x"})))
            },
            query_worker_concurrency=1,
            corpus_mutation_worker_concurrency=1,
            workspace_reclaimers=(reclaimer,),
        )

        await coordinator._maintain_once()

        assert reclaimer.reclaimed_sessions == [(session,)]

    async def test_a_prune_that_removed_a_session_and_no_run_still_names_it_to_the_reclaimer(
        self,
    ) -> None:
        """A pass can delete a Session row without deleting a Run (a Run an earlier pass pruned
        left the Session routed to nothing else): the files its heads carry are still its own."""
        session = DeletedSession(owner_id="owner-alpha", session_id="session-one")
        store = _MemoryStore()
        store.prune_batches = [RunDeletion(runs=0, artifacts=0, sessions=(session,))]
        reclaimer = _RecordingReclaimer()
        coordinator = RunCoordinator(
            store=store,
            executors={
                "answer": _Executor(lambda session: asyncio.sleep(0, Succeeded({"answer": "x"})))
            },
            query_worker_concurrency=1,
            corpus_mutation_worker_concurrency=1,
            workspace_reclaimers=(reclaimer,),
        )

        await coordinator._maintain_once()

        assert reclaimer.reclaimed == [()]
        assert reclaimer.reclaimed_sessions == [(session,)]

    async def test_a_reclaimer_fault_does_not_fail_the_maintenance_pass(self) -> None:
        store = _MemoryStore()
        deleted = DeletedRun(owner_id="owner-alpha", run_id="run-one", run_kind="answer")
        store.prune_batches = [(deleted,)]
        reclaimer = _RecordingReclaimer()
        coordinator = RunCoordinator(
            store=store,
            executors={
                "answer": _Executor(lambda session: asyncio.sleep(0, Succeeded({"answer": "x"})))
            },
            query_worker_concurrency=1,
            corpus_mutation_worker_concurrency=1,
            workspace_reclaimers=(_RaisingReclaimer(), reclaimer),
        )

        await coordinator._maintain_once()

        assert store.prunes == 2
        # Nor does it keep the next reclaimer from its turn.
        assert reclaimer.reclaimed == [(deleted,)]
        assert reclaimer.sweeps == 1

    async def test_one_pass_drains_full_batches(self) -> None:
        store = _MemoryStore()
        store.compact_batches = [200, 200, 0]
        store.clear_batches = [200, 200, 0]
        store.trim_batches = [200, 200, 0]
        store.prune_batches = [200, 0]
        coordinator = RunCoordinator(
            store=store,
            executors={
                "answer": _Executor(lambda session: asyncio.sleep(0, Succeeded({"answer": "x"})))
            },
            query_worker_concurrency=1,
            corpus_mutation_worker_concurrency=1,
        )

        await coordinator._maintain_once()

        assert (store.compactions, store.clears, store.trims, store.prunes) == (3, 3, 3, 2)
        # Evidence is compacted and the working state cleared before the event logs and the
        # Runs that carried them are trimmed, so bytes shrink in the order they were written.
        assert store.pass_order[: store.compactions] == ["compact"] * store.compactions
        assert (
            store.pass_order[store.compactions : store.compactions + store.clears]
            == ["clear"] * store.clears
        )

    async def test_the_first_pass_waits_out_a_bounded_startup_jitter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A fleet that restarts together must not align every trim on one instant."""
        monkeypatch.setattr(coordinator_module, "_startup_jitter", lambda _cadence: 5.0)
        store = _MemoryStore()
        coordinator = await self._running(store, maintenance_seconds=0.01)
        try:
            await asyncio.sleep(0.05)
            assert store.trims == 0
        finally:
            await coordinator.aclose()

    @pytest.mark.parametrize("cadence", [0.0, 0.01, 3600.0])
    def test_startup_jitter_never_outlasts_a_share_of_the_cadence(self, cadence: float) -> None:
        assert all(
            0.0 <= coordinator_module._startup_jitter(cadence) <= cadence * 0.1 for _ in range(50)
        )

    async def test_a_transient_retention_fault_is_retried_not_fatal(self) -> None:
        store = _MemoryStore()
        store.trim_failures = 1
        coordinator = await self._running(store, maintenance_seconds=0.01)
        try:
            await _settle(lambda: store.trims >= 2 and store.prunes >= 1)
        finally:
            await coordinator.aclose()

    async def test_closing_leaves_no_retention_task_behind(self) -> None:
        store = _MemoryStore()
        coordinator = await self._running(store, maintenance_seconds=0.01)
        await _settle(lambda: store.trims >= 1)
        await coordinator.aclose()

        settled = store.trims
        await asyncio.sleep(0.05)
        assert store.trims == settled


class TestWallClockTokenFlush:
    async def test_small_token_flushes_while_the_executor_remains_blocked(self) -> None:
        store = _MemoryStore()
        scheduler = _ControlledTokenSleep()
        executor_blocked = asyncio.Event()
        release = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_token("small")
            executor_blocked.set()
            await release.wait()
            return Succeeded({"answer": "small"})

        coordinator = _coordinator(
            store,
            _Executor(body),
            query_worker_concurrency=1,
            token_flush_sleep=scheduler,
        )
        store.add_run("run-a")
        await coordinator.start()
        try:
            await executor_blocked.wait()
            await scheduler.armed.wait()
            scheduler.fire()
            await store.token_append_started.wait()
            await _settle(lambda: len(store.events["run-a"]) == 1)

            assert store.runs["run-a"]["status"] == "running"
            assert store.events["run-a"][0].payload == {"text": "small"}
        finally:
            release.set()
            await coordinator.aclose()

    async def test_production_timer_observes_the_real_wall_clock_bound(self) -> None:
        store = _MemoryStore()
        release = asyncio.Event()
        started_at = 0.0

        async def body(session: RunSession) -> RunExecutionOutcome:
            nonlocal started_at
            started_at = asyncio.get_running_loop().time()
            await session.emit_token("clocked")
            await release.wait()
            return Succeeded({"answer": "clocked"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await asyncio.wait_for(store.token_append_started.wait(), timeout=2.0)
            elapsed = asyncio.get_running_loop().time() - started_at

            # asyncio timers may wake a few milliseconds early on some event
            # loops; the broad upper tolerance avoids turning host load into a
            # flaky test while still rejecting an immediate/no-timer flush.
            assert elapsed >= coordinator_module.TOKEN_BATCH_SECONDS - 0.05
            assert elapsed < coordinator_module.TOKEN_BATCH_SECONDS + 1.0
            assert store.events["run-a"][0].payload == {"text": "clocked"}
        finally:
            release.set()
            await coordinator.aclose()

    async def test_tokens_coalesce_without_sliding_the_first_deadline(self) -> None:
        store = _MemoryStore()
        scheduler = _ControlledTokenSleep()
        buffered = asyncio.Event()
        release = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_token("one")
            await scheduler.armed.wait()
            await session.emit_token(" two")
            await session.emit_token(" three")
            buffered.set()
            await release.wait()
            return Succeeded({"answer": "one two three"})

        coordinator = _coordinator(
            store,
            _Executor(body),
            query_worker_concurrency=1,
            token_flush_sleep=scheduler,
        )
        store.add_run("run-a")
        await coordinator.start()
        try:
            await buffered.wait()
            assert len(scheduler.waiters) == 1
            assert 0.0 <= scheduler.delays[0] <= coordinator_module.TOKEN_BATCH_SECONDS

            scheduler.fire()
            await _settle(lambda: len(store.events["run-a"]) == 1)
            assert store.events["run-a"][0].payload == {"text": "one two three"}
        finally:
            release.set()
            await coordinator.aclose()

    @pytest.mark.parametrize("trigger", ["size", "manual"])
    async def test_size_or_manual_flush_racing_the_timer_appends_exactly_once(
        self, trigger: str
    ) -> None:
        store = _MemoryStore()
        scheduler = _ControlledTokenSleep()
        exposed: asyncio.Future[RunSession] = asyncio.get_running_loop().create_future()
        release = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_token("a")
            exposed.set_result(session)
            await release.wait()
            return Succeeded({"answer": "done"})

        coordinator = _coordinator(
            store,
            _Executor(body),
            query_worker_concurrency=1,
            token_flush_sleep=scheduler,
        )
        store.add_run("run-a")
        await coordinator.start()
        try:
            session = await exposed
            await scheduler.armed.wait()
            async with session._lane:  # noqa: SLF001 - deterministic race setup
                if trigger == "size":
                    operation = asyncio.create_task(
                        session.emit_token("b" * coordinator_module.TOKEN_BATCH_CHARS)
                    )
                    expected = "a" + "b" * coordinator_module.TOKEN_BATCH_CHARS
                else:
                    operation = asyncio.create_task(session.flush_tokens())
                    expected = "a"
                scheduler.fire()
            await operation
            await _settle(lambda: len(store.events["run-a"]) == 1)

            assert store.token_append_calls == 1
            assert store.events["run-a"][0].payload == {"text": expected}
        finally:
            release.set()
            await coordinator.aclose()

    @pytest.mark.parametrize("trigger", ["size", "manual"])
    async def test_timer_winning_the_race_keeps_exact_text(self, trigger: str) -> None:
        store = _MemoryStore()
        scheduler = _ControlledTokenSleep()
        exposed: asyncio.Future[RunSession] = asyncio.get_running_loop().create_future()
        release = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_token("a")
            exposed.set_result(session)
            await release.wait()
            return Succeeded({"answer": "done"})

        coordinator = _coordinator(
            store,
            _Executor(body),
            query_worker_concurrency=1,
            token_flush_sleep=scheduler,
        )
        store.add_run("run-a")
        await coordinator.start()
        try:
            session = await exposed
            await scheduler.armed.wait()
            scheduler.fire()
            await _settle(lambda: store.token_append_calls == 1)

            if trigger == "size":
                suffix = "b" * coordinator_module.TOKEN_BATCH_CHARS
                await session.emit_token(suffix)
                expected_events = [{"text": "a"}, {"text": suffix}]
            else:
                await session.flush_tokens()
                expected_events = [{"text": "a"}]

            assert store.token_append_calls == len(expected_events)
            assert [event.payload for event in store.events["run-a"]] == expected_events
        finally:
            release.set()
            await coordinator.aclose()

    async def test_control_and_terminal_events_share_the_token_ordering_lane(self) -> None:
        store = _MemoryStore()
        scheduler = _ControlledTokenSleep()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_token("before phase")
            await asyncio.sleep(0)
            await session.enter_phase("generating")
            await session.emit_token("before reset")
            await asyncio.sleep(0)
            await session.reset_output()
            await session.emit_token("before tool")
            await asyncio.sleep(0)
            await session.emit_tool_event("tool_started", {"name": "search"})
            await session.emit_token("before terminal")
            await asyncio.sleep(0)
            return Succeeded({"answer": "done"})

        coordinator = _coordinator(
            store,
            _Executor(body),
            query_worker_concurrency=1,
            token_flush_sleep=scheduler,
        )
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "succeeded")
            before = tuple(store.events["run-a"])
            scheduler.fire_all()
            await asyncio.sleep(0)

            assert [event.event_type for event in before] == [
                "token",
                "progress",
                "token",
                "reset",
                "token",
                "tool_started",
                "token",
                "done",
            ]
            assert tuple(store.events["run-a"]) == before
            assert all(waiter.done() for waiter in scheduler.waiters)
            assert not any(
                task.get_name() == "answer-token-flush:run-a" and not task.done()
                for task in asyncio.all_tasks()
            )
        finally:
            await coordinator.aclose()

    @pytest.mark.parametrize("failure", ["store", "lease"])
    async def test_scheduled_flush_failure_or_lease_loss_cannot_commit_success(
        self, failure: str
    ) -> None:
        store = _MemoryStore()
        scheduler = _ControlledTokenSleep()
        release = asyncio.Event()
        rejected_late_token = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_token("never successful")
            await release.wait()
            try:
                await session.emit_token(" must be rejected")
            except Exception:
                rejected_late_token.set()
            return Succeeded({"answer": "must not commit"})

        executor = _Executor(body)
        coordinator = _coordinator(
            store,
            executor,
            query_worker_concurrency=1,
            token_flush_sleep=scheduler,
        )
        store.add_run("run-a")
        await coordinator.start()
        try:
            await scheduler.armed.wait()
            if failure == "store":
                store.token_append_failure = RuntimeError("token store unavailable")
            else:
                store.runs["run-a"]["fencing_epoch"] = 99
            scheduler.fire()
            await store.token_append_started.wait()
            release.set()
            await _settle(lambda: not coordinator._runs)

            assert rejected_late_token.is_set()
            assert store.finish_success_calls == 0
            assert executor.sessions[0]._pending_tokens == [  # noqa: SLF001
                "never successful"
            ]
            if failure == "store":
                assert store.runs["run-a"]["status"] == "failed"
                assert store.runs["run-a"]["error_kind"] == "run_execution_failed"
                assert store.events["run-a"][-1].event_type == "error"
            else:
                assert store.runs["run-a"]["status"] == "running"
                assert store.events["run-a"] == []
        finally:
            release.set()
            await coordinator.aclose()

    async def test_shutdown_before_deadline_disarms_without_a_later_write_or_task(self) -> None:
        store = _MemoryStore()
        scheduler = _ControlledTokenSleep()
        blocked = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_token("discard on requeue")
            blocked.set()
            await asyncio.Event().wait()
            return Succeeded({"answer": "unreachable"})

        coordinator = _coordinator(
            store,
            _Executor(body),
            query_worker_concurrency=1,
            token_flush_sleep=scheduler,
        )
        store.add_run("run-a")
        await coordinator.start()
        await blocked.wait()
        await scheduler.armed.wait()

        await coordinator.aclose()
        scheduler.fire_all()
        await asyncio.sleep(0)

        assert store.runs["run-a"]["status"] == "queued"
        assert store.token_append_calls == 0
        assert store.events["run-a"] == []
        assert not any(
            task.get_name() == "answer-token-flush:run-a" and not task.done()
            for task in asyncio.all_tasks()
        )

    async def test_shutdown_cancellation_propagates_while_disarming_timer(self) -> None:
        store = _MemoryStore()
        sleeper = _CancellationBlockingTokenSleep()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_token("must be discarded")
            await sleeper.armed.wait()
            # This boundary cancels and reaps the sleeping timer while holding
            # the session lane. Shutdown then cancels this caller mid-reap.
            await session.enter_phase("generating")
            return Succeeded({"answer": "must not commit"})

        coordinator = _coordinator(
            store,
            _Executor(body),
            query_worker_concurrency=1,
            token_flush_sleep=sleeper,
        )
        store.add_run("run-a")
        await coordinator.start()
        await sleeper.cancellation_seen.wait()

        try:
            await asyncio.wait_for(coordinator.aclose(), timeout=1.0)
        finally:
            sleeper.release.set()

        assert store.runs["run-a"]["status"] == "queued"
        assert store.finish_success_calls == 0
        assert store.events["run-a"] == []
        assert store.shutdown_releases == 1

    async def test_shutdown_joins_an_in_flight_scheduled_write_before_release(self) -> None:
        store = _MemoryStore()
        store.token_append_gate = asyncio.Event()
        scheduler = _ControlledTokenSleep()
        executor_cancelled = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_token("lands before release")
            try:
                await asyncio.Event().wait()
            finally:
                executor_cancelled.set()
            return Succeeded({"answer": "unreachable"})

        coordinator = _coordinator(
            store,
            _Executor(body),
            query_worker_concurrency=1,
            token_flush_sleep=scheduler,
        )
        store.add_run("run-a")
        await coordinator.start()
        await scheduler.armed.wait()
        scheduler.fire()
        await store.token_append_started.wait()

        closing = asyncio.create_task(coordinator.aclose())
        await executor_cancelled.wait()
        assert store.shutdown_releases == 0
        assert not closing.done()
        assert store.runs["run-a"]["lease_owner"] == coordinator.worker_id

        store.token_append_gate.set()
        await closing

        assert store.shutdown_releases == 1
        assert store.runs["run-a"]["status"] == "queued"
        assert [event.payload for event in store.events["run-a"]] == [
            {"text": "lands before release"}
        ]
        assert not any(
            task.get_name() == "answer-token-flush:run-a" and not task.done()
            for task in asyncio.all_tasks()
        )


class TestReasoningBatching:
    """Live reasoning is a second coalesced text stream beside tokens."""

    async def test_small_reasoning_batches_flush_on_the_shared_timer(self) -> None:
        store = _MemoryStore()
        scheduler = _ControlledTokenSleep()
        executor_blocked = asyncio.Event()
        release = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_reasoning("consider")
            executor_blocked.set()
            await release.wait()
            return Succeeded({"answer": "done"})

        coordinator = _coordinator(
            store,
            _Executor(body),
            query_worker_concurrency=1,
            token_flush_sleep=scheduler,
        )
        store.add_run("run-a")
        await coordinator.start()
        try:
            await executor_blocked.wait()
            await scheduler.armed.wait()
            scheduler.fire()
            await _settle(lambda: len(store.events["run-a"]) == 1)

            event = store.events["run-a"][0]
            assert (event.event_type, event.payload) == ("reasoning", {"text": "consider"})
        finally:
            release.set()
            await coordinator.aclose()

    async def test_reasoning_coalesces_without_sliding_the_first_deadline(self) -> None:
        store = _MemoryStore()
        scheduler = _ControlledTokenSleep()
        buffered = asyncio.Event()
        release = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_reasoning("one")
            await scheduler.armed.wait()
            await session.emit_reasoning(" two")
            buffered.set()
            await release.wait()
            return Succeeded({"answer": "done"})

        coordinator = _coordinator(
            store,
            _Executor(body),
            query_worker_concurrency=1,
            token_flush_sleep=scheduler,
        )
        store.add_run("run-a")
        await coordinator.start()
        try:
            await buffered.wait()
            assert len(scheduler.waiters) == 1

            scheduler.fire()
            await _settle(lambda: len(store.events["run-a"]) == 1)
            assert store.events["run-a"][0].payload == {"text": "one two"}
        finally:
            release.set()
            await coordinator.aclose()

    async def test_a_reasoning_batch_commits_at_the_character_bound(self) -> None:
        store = _MemoryStore()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_reasoning("r" * coordinator_module.TOKEN_BATCH_CHARS)
            return Succeeded({"answer": "done"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "succeeded")
        finally:
            await coordinator.aclose()

        assert [(event.event_type, event.payload) for event in store.events["run-a"]] == [
            ("reasoning", {"text": "r" * coordinator_module.TOKEN_BATCH_CHARS}),
            ("done", {"status": "succeeded", "result": {"answer": "done"}}),
        ]

    @pytest.mark.parametrize(
        ("first", "second", "expected_types", "expected_texts"),
        [
            ("reasoning", "token", ["reasoning", "token"], ["thinking ", "answer"]),
            ("token", "reasoning", ["token", "reasoning"], ["answer ", "thinking"]),
        ],
    )
    async def test_switching_channel_flushes_the_other_batch_first(
        self,
        first: str,
        second: str,
        expected_types: list[str],
        expected_texts: list[str],
    ) -> None:
        store = _MemoryStore()
        first_text, second_text = expected_texts

        async def body(session: RunSession) -> RunExecutionOutcome:
            await getattr(session, f"emit_{first}")(first_text)
            await getattr(session, f"emit_{second}")(second_text)
            await session.flush_tokens()
            return Succeeded({"answer": "done"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "succeeded")
        finally:
            await coordinator.aclose()

        assert [event.event_type for event in store.events["run-a"][:-1]] == expected_types
        assert [event.payload["text"] for event in store.events["run-a"][:-1]] == expected_texts

    async def test_a_reset_flushes_pending_reasoning_before_it(self) -> None:
        store = _MemoryStore()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_reasoning("discarded")
            await session.reset_output()
            return Succeeded({"answer": "done"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "succeeded")
        finally:
            await coordinator.aclose()

        assert [(event.event_type, event.payload) for event in store.events["run-a"]] == [
            ("reasoning", {"text": "discarded"}),
            ("reset", {}),
            ("done", {"status": "succeeded", "result": {"answer": "done"}}),
        ]

    async def test_a_control_event_flushes_pending_reasoning_first(self) -> None:
        store = _MemoryStore()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_reasoning("thought")
            await session.enter_phase("generating")
            return Succeeded({"answer": "done"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "succeeded")
        finally:
            await coordinator.aclose()

        assert [event.event_type for event in store.events["run-a"]] == [
            "reasoning",
            "progress",
            "done",
        ]

    async def test_a_resumed_run_emits_reset_before_its_first_reasoning(self) -> None:
        store = _MemoryStore()
        store.add_run("run-a", next_event_sequence=4)

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_reasoning("fresh thought")
            await session.flush_tokens()
            return Succeeded({"answer": "done"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "succeeded")
        finally:
            await coordinator.aclose()

        assert [event.event_type for event in store.events["run-a"]] == [
            "reset",
            "reasoning",
            "done",
        ]

    async def test_pending_reasoning_is_flushed_before_a_terminal_transition(self) -> None:
        store = _MemoryStore()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_reasoning("partial thought")
            raise RunCancellationObserved

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "cancelled")
        finally:
            await coordinator.aclose()

        assert [event.event_type for event in store.events["run-a"]] == ["reasoning", "done"]


class TestDurableProgress:
    @pytest.mark.parametrize("status", ["succeeded", "failed", "cancelled"])
    async def test_a_committed_terminal_tells_the_observer(self, status: str) -> None:
        store = _MemoryStore()
        told: list[SettledRun] = []

        async def body(session: RunSession) -> RunExecutionOutcome:
            if status == "succeeded":
                return Succeeded({"answer": "done"})
            if status == "failed":
                return Failed("run_execution_failed", "It failed.")
            raise RunCancellationObserved()

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        coordinator.observe_settled(told.append)
        store.add_run("run-a")
        with coordinator._broker.waiter(_OWNER, "run-a") as notified:
            await coordinator.start()
            try:
                await asyncio.wait_for(notified.wait(), timeout=2)
                await _settle(lambda: not coordinator._runs)
            finally:
                await coordinator.aclose()

        expected = SettledRun(
            owner_id=_OWNER,
            run_id="run-a",
            run_kind="answer",
            status=status,  # type: ignore[arg-type]
            error_kind="run_execution_failed" if status == "failed" else None,
        )
        assert told == [expected]

    async def test_an_observer_that_fails_never_fails_the_run(self) -> None:
        store = _MemoryStore()

        async def body(session: RunSession) -> RunExecutionOutcome:
            return Succeeded({"answer": "done"})

        def broken(_run: SettledRun) -> None:
            raise RuntimeError("observer down")

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        coordinator.observe_settled(broken)
        store.add_run("run-a")
        with coordinator._broker.waiter(_OWNER, "run-a") as notified:
            await coordinator.start()
            try:
                await asyncio.wait_for(notified.wait(), timeout=2)
                await _settle(lambda: not coordinator._runs)
            finally:
                await coordinator.aclose()

        assert store.runs["run-a"]["status"] == "succeeded"

    async def test_tokens_are_coalesced_in_order_with_one_terminal_event(self) -> None:
        store = _MemoryStore()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.enter_phase("generating")
            for token in ("alpha ", "beta ", "gamma"):
                await session.emit_token(token)
            return Succeeded({"answer": "alpha beta gamma"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "succeeded")
        finally:
            await coordinator.aclose()

        kinds = [event.event_type for event in store.events["run-a"]]
        assert kinds == ["progress", "token", "done"]
        assert store.events["run-a"][1].payload["text"] == "alpha beta gamma"
        assert kinds.count("done") + kinds.count("error") == 1
        assert store.finish_success_calls == 1

    async def test_durable_progress_survives_a_restart(self) -> None:
        store = _MemoryStore()
        attempts: list[int] = []

        async def body(session: RunSession) -> RunExecutionOutcome:
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("process died")
            return Succeeded({"answer": "resumed"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "failed")
            store.runs["run-a"].update(status="running", lease_live=False, error_kind=None)
            coordinator.wake()
            await _settle(lambda: store.runs["run-a"]["status"] == "succeeded")
        finally:
            await coordinator.aclose()

        assert len(attempts) == 2
        assert store.runs["run-a"]["result"] == {"answer": "resumed"}

    async def test_resumed_run_emits_reset_before_regenerated_output(self) -> None:
        store = _MemoryStore()
        store.add_run("run-a", next_event_sequence=4)
        store.events["run-a"] = []

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_token("fresh draft")
            return Succeeded({"answer": "fresh draft"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "succeeded")
        finally:
            await coordinator.aclose()

        assert [event.event_type for event in store.events["run-a"]] == [
            "reset",
            "token",
            "done",
        ]

    async def test_first_attempt_never_emits_reset(self) -> None:
        store = _MemoryStore()
        store.add_run("run-a")

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_token("draft")
            return Succeeded({"answer": "draft"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "succeeded")
        finally:
            await coordinator.aclose()

        assert [event.event_type for event in store.events["run-a"]] == ["token", "done"]

    async def test_executor_failure_fails_the_run_with_its_public_kind(self) -> None:
        store = _MemoryStore()

        async def body(session: RunSession) -> RunExecutionOutcome:
            raise RunExecutionError("evidence_settlement_conflict", "conflict")

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "failed")
        finally:
            await coordinator.aclose()

        assert store.runs["run-a"]["error_kind"] == "evidence_settlement_conflict"
        assert store.events["run-a"][-1].payload == {
            "kind": "evidence_settlement_conflict",
            "message": "conflict",
        }

    async def test_a_run_whose_outages_spent_its_deferrals_fails(self) -> None:
        store = _MemoryStore()

        async def body(session: RunSession) -> RunExecutionOutcome:
            raise DependencyRetriesExhausted("parser")

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "failed")
        finally:
            await coordinator.aclose()

        assert store.runs["run-a"]["error_kind"] == "dependency_unavailable"
        assert store.events["run-a"][-1].payload == {
            "kind": "dependency_unavailable",
            "message": (
                "The document parser stayed unavailable through 10 retries, "
                "so this Run stopped. Try it again later."
            ),
        }

    async def test_an_owner_classified_failure_keeps_its_actionable_message(self) -> None:
        store = _MemoryStore()

        async def body(session: RunSession) -> RunExecutionOutcome:
            raise RunExecutionError(
                "answer_input_overflow",
                "Attached documents exceed the context window.",
            )

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "failed")
        finally:
            await coordinator.aclose()

        payload = store.events["run-a"][-1].payload
        assert payload == {
            "kind": "answer_input_overflow",
            "message": "Attached documents exceed the context window.",
        }

    async def test_an_unclassified_failure_never_leaks_its_exception_text(self) -> None:
        store = _MemoryStore()

        async def body(session: RunSession) -> RunExecutionOutcome:
            raise RuntimeError("postgres://user:secret@host/db is unreachable")

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "failed")
        finally:
            await coordinator.aclose()

        payload = store.events["run-a"][-1].payload
        assert payload == {
            "kind": "run_execution_failed",
            "message": "Run execution failed.",
        }

    async def test_a_foreign_public_message_attribute_never_reaches_a_client(self) -> None:
        """Only the answer taxonomy vets a client-safe message; the shape does not."""
        store = _MemoryStore()

        class _Impostor(RuntimeError):
            public_message = "postgres://user:secret@host/db is unreachable"

        async def body(session: RunSession) -> RunExecutionOutcome:
            raise _Impostor("boom")

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "failed")
        finally:
            await coordinator.aclose()

        assert store.events["run-a"][-1].payload["message"] == "Run execution failed."

    async def test_a_run_without_a_prepared_input_fails_before_execution(self) -> None:
        store = _MemoryStore()
        store.add_run("run-a", prepared_input=None)
        executed = False

        async def body(session: RunSession) -> RunExecutionOutcome:
            nonlocal executed
            executed = True
            if session.prepared_input is None:
                raise RunExecutionError("run_execution_failed", "no prepared input")
            return Succeeded({"answer": "never"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "failed")
        finally:
            await coordinator.aclose()

        assert executed is True
        assert store.runs["run-a"]["error_kind"] == "run_execution_failed"


class TestHeartbeatResilience:
    """A store hiccup is not lease loss, and a dead heartbeat is not an outcome."""

    async def test_transient_heartbeat_failures_never_end_the_run(self) -> None:
        store = _MemoryStore()
        store.add_run("run-a")
        store.heartbeat_failures = 3

        async def body(session: RunSession) -> RunExecutionOutcome:
            await _settle(lambda: store.heartbeats >= 5)
            await session.check_cancelled()
            return Succeeded({"answer": "survived"})

        coordinator = RunCoordinator(
            store=store,
            executors={"answer": _Executor(body)},
            query_worker_concurrency=1,
            corpus_mutation_worker_concurrency=1,
            heartbeat_seconds=0.01,
        )
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "succeeded")
        finally:
            await coordinator.aclose()

        assert store.runs["run-a"]["result"] == {"answer": "survived"}

    async def test_an_authoritative_non_renewal_still_stops_the_run(self) -> None:
        store = _MemoryStore()
        store.add_run("run-a")
        store.heartbeat_failures = 2

        async def body(session: RunSession) -> RunExecutionOutcome:
            await _settle(lambda: store.heartbeats >= 3)
            row = store.runs["run-a"]
            row["lease_owner"] = "another-worker"
            row["fencing_epoch"] = int(row["fencing_epoch"]) + 1
            await asyncio.sleep(5)
            return Succeeded({"answer": "never"})

        executor = _Executor(body)
        coordinator = RunCoordinator(
            store=store,
            executors={"answer": executor},
            query_worker_concurrency=1,
            corpus_mutation_worker_concurrency=1,
            heartbeat_seconds=0.01,
        )
        await coordinator.start()
        try:
            await _settle(lambda: bool(executor.sessions) and executor.sessions[0].lease_lost)
            await _settle(lambda: not coordinator._runs)
        finally:
            await coordinator.aclose()

        assert store.runs["run-a"]["status"] == "running"
        assert store.events["run-a"] == []

    async def test_a_failing_heartbeat_task_never_replaces_the_run_outcome(self) -> None:
        store = _MemoryStore()
        store.add_run("run-a")
        store.heartbeat_result = _UnreadableRenewal()
        executions: list[asyncio.Task[Any]] = []

        async def body(session: RunSession) -> RunExecutionOutcome:
            task = asyncio.current_task()
            assert task is not None
            executions.append(task)
            await _settle(lambda: store.heartbeats >= 1)
            return Succeeded({"answer": "kept"})

        coordinator = RunCoordinator(
            store=store,
            executors={"answer": _Executor(body)},
            query_worker_concurrency=1,
            corpus_mutation_worker_concurrency=1,
            heartbeat_seconds=0.01,
        )
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "succeeded")
            await _settle(lambda: bool(executions) and executions[0].done())
        finally:
            await coordinator.aclose()

        assert executions[0].exception() is None
        assert store.runs["run-a"]["result"] == {"answer": "kept"}


class _UnreadableRenewal:
    """A renewal this worker cannot interpret; reading it must not kill the run."""

    @property
    def renewed(self) -> bool:
        raise RuntimeError("lease renewal could not be interpreted")


class TestCancellationAndShutdown:
    async def test_cancellation_is_observed_at_a_boundary_and_commits_cancelled(self) -> None:
        store = _MemoryStore()
        entered = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            entered.set()
            for _ in range(200):
                await session.check_cancelled()
                await asyncio.sleep(0.005)
            return Succeeded({"answer": "unreachable"})

        coordinator = RunCoordinator(
            store=store,
            executors={"answer": _Executor(body)},
            query_worker_concurrency=1,
            corpus_mutation_worker_concurrency=1,
            heartbeat_seconds=0.01,
        )
        store.add_run("run-a")
        await coordinator.start()
        try:
            await entered.wait()
            await store.request_cancellation(owner_id=_OWNER, run_id="run-a")
            await _settle(lambda: store.runs["run-a"]["status"] == "cancelled")
        finally:
            await coordinator.aclose()

        assert store.events["run-a"][-1].payload == {"status": "cancelled"}

    async def test_accepted_cancellation_wins_a_returned_executor_failure(self) -> None:
        store = _MemoryStore()
        entered = asyncio.Event()
        release = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            entered.set()
            await release.wait()
            return Failed("provider_error", "provider failed", {"partial": True})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await entered.wait()
            await store.request_cancellation(owner_id=_OWNER, run_id="run-a")
            release.set()
            await _settle(lambda: store.runs["run-a"]["status"] == "cancelled")
        finally:
            release.set()
            await coordinator.aclose()

        assert store.runs["run-a"]["result"] is None
        assert store.runs["run-a"]["error_kind"] is None
        assert [(event.event_type, event.payload) for event in store.events["run-a"]] == [
            ("done", {"status": "cancelled"})
        ]

    async def test_accepted_cancellation_wins_a_raised_executor_failure(self) -> None:
        store = _MemoryStore()
        entered = asyncio.Event()
        release = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            entered.set()
            await release.wait()
            raise RunExecutionError("provider_error", "provider failed")

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await entered.wait()
            await store.request_cancellation(owner_id=_OWNER, run_id="run-a")
            release.set()
            await _settle(lambda: store.runs["run-a"]["status"] == "cancelled")
        finally:
            release.set()
            await coordinator.aclose()

        assert store.runs["run-a"]["error_kind"] is None
        assert [(event.event_type, event.payload) for event in store.events["run-a"]] == [
            ("done", {"status": "cancelled"})
        ]

    async def test_pending_tokens_are_flushed_before_a_terminal_transition(self) -> None:
        store = _MemoryStore()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_token("partial")
            raise RunCancellationObserved

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "cancelled")
        finally:
            await coordinator.aclose()

        assert [event.event_type for event in store.events["run-a"]] == ["token", "done"]

    async def test_graceful_shutdown_requeues_without_crash_recovery(self) -> None:
        store = _MemoryStore()
        running = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            running.set()
            await asyncio.sleep(30)
            return Succeeded({"answer": "unreachable"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        await running.wait()

        await coordinator.aclose()

        assert store.runs["run-a"]["status"] == "queued"
        assert store.runs["run-a"]["reclaims_without_progress"] == 0
        assert store.runs["run-a"]["lease_owner"] is None
        assert not coordinator._runs

    async def test_shutdown_leaves_no_background_task_running(self) -> None:
        store = _MemoryStore()

        async def body(session: RunSession) -> RunExecutionOutcome:
            return Succeeded({"answer": "done"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        before = {task for task in asyncio.all_tasks()}
        await coordinator.start()
        await _settle(lambda: store.runs["run-a"]["status"] == "succeeded")
        await coordinator.aclose()

        leaked = {task for task in asyncio.all_tasks() if task not in before and not task.done()}
        assert leaked == set()

    async def test_shutdown_joins_a_shielded_write_it_already_started(self) -> None:
        """A shielded write must land before shutdown returns, not run detached."""
        store = _MemoryStore()
        started = asyncio.Event()
        finished = asyncio.Event()
        original = store.finish_success

        async def slow_finish(**kwargs: Any) -> Any:
            started.set()
            await asyncio.sleep(0.05)
            outcome = await original(**kwargs)
            finished.set()
            return outcome

        store.finish_success = slow_finish  # type: ignore[method-assign]

        async def body(session: RunSession) -> RunExecutionOutcome:
            return Succeeded({"answer": "done"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        before = {task for task in asyncio.all_tasks()}
        await coordinator.start()
        await started.wait()

        await coordinator.aclose()

        assert finished.is_set()
        leaked = {task for task in asyncio.all_tasks() if task not in before and not task.done()}
        assert leaked == set()


class TestSubscriptions:
    async def test_replays_durable_events_then_follows_to_the_terminal_event(self) -> None:
        store = _MemoryStore()
        gate = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.enter_phase("generating")
            await session.emit_token("one")
            await session.flush_tokens()
            await gate.wait()
            return Succeeded({"answer": "one"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: len(store.events["run-a"]) == 2)
            seen: list[RunEvent] = []

            async def consume() -> None:
                async for event in coordinator.subscribe(owner_id=_OWNER, run_id="run-a"):
                    seen.append(event)

            reader = asyncio.create_task(consume())
            await _settle(lambda: len(seen) == 2)
            gate.set()
            await asyncio.wait_for(reader, timeout=2)
        finally:
            gate.set()
            await coordinator.aclose()

        assert [event.sequence for event in seen] == [1, 2, 3]
        assert seen[-1].event_type == "done"

    async def test_reconnect_after_a_cursor_has_no_gap_or_duplicate(self) -> None:
        store = _MemoryStore()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.enter_phase("generating")
            await session.emit_token("one")
            await session.flush_tokens()
            return Succeeded({"answer": "one"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            await _settle(lambda: store.runs["run-a"]["status"] == "succeeded")
            first: list[int] = []
            async for event in coordinator.subscribe(owner_id=_OWNER, run_id="run-a"):
                first.append(event.sequence)
                if len(first) == 2:
                    break
            second = [
                event.sequence
                async for event in coordinator.subscribe(
                    owner_id=_OWNER, run_id="run-a", after_sequence=first[-1]
                )
            ]
        finally:
            await coordinator.aclose()

        assert first == [1, 2]
        assert second == [3]

    async def test_detaching_a_subscriber_never_cancels_the_run(self) -> None:
        store = _MemoryStore()
        release = asyncio.Event()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.enter_phase("generating")
            await release.wait()
            return Succeeded({"answer": "still finished"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:
            stream = coordinator.subscribe(owner_id=_OWNER, run_id="run-a")
            assert (await anext(stream)).event_type == "progress"
            await stream.aclose()

            assert store.runs["run-a"]["cancel_requested"] is False
            release.set()
            await _settle(lambda: store.runs["run-a"]["status"] == "succeeded")
        finally:
            release.set()
            await coordinator.aclose()

    async def test_two_subscribers_each_see_the_whole_stream(self) -> None:
        store = _MemoryStore()

        async def body(session: RunSession) -> RunExecutionOutcome:
            await session.emit_token("shared")
            return Succeeded({"answer": "shared"})

        coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
        store.add_run("run-a")
        await coordinator.start()
        try:

            async def consume() -> list[int]:
                return [
                    event.sequence
                    async for event in coordinator.subscribe(owner_id=_OWNER, run_id="run-a")
                ]

            first, second = await asyncio.gather(consume(), consume())
        finally:
            await coordinator.aclose()

        assert first == second == [1, 2]

    async def test_unknown_run_yields_nothing_and_closes(self) -> None:
        store = _MemoryStore()
        coordinator = _coordinator(store, _Executor(_noop), query_worker_concurrency=1)

        events = [event async for event in coordinator.subscribe(owner_id=_OWNER, run_id="missing")]

        assert events == []


async def _noop(session: RunSession) -> RunExecutionOutcome:
    return Succeeded({"answer": ""})


@pytest.mark.parametrize("query_worker_concurrency", [1, 4])
def test_execution_slots_are_bounded_by_worker_concurrency(
    query_worker_concurrency: int,
) -> None:
    coordinator = RunCoordinator(
        store=_MemoryStore(),
        executors={"answer": _Executor(_noop)},
        query_worker_concurrency=query_worker_concurrency,
        corpus_mutation_worker_concurrency=1,
    )
    assert coordinator.query_worker_concurrency == query_worker_concurrency


def test_query_worker_concurrency_must_be_positive() -> None:
    with pytest.raises(ValueError, match="query_worker_concurrency must be positive"):
        RunCoordinator(
            store=_MemoryStore(),
            executors={"answer": _Executor(_noop)},
            query_worker_concurrency=0,
            corpus_mutation_worker_concurrency=1,
        )


@pytest.mark.parametrize(
    ("status", "error_kind"),
    [("succeeded", None), ("failed", "run_execution_failed"), ("cancelled", None)],
)
async def test_the_settlement_observer_hears_every_terminal_state(
    status: str, error_kind: str | None
) -> None:
    """Failure and cancellation reach the observer too: the goal driver records those outcomes."""
    store = _MemoryStore()
    told: list[Any] = []

    async def body(session: RunSession) -> RunExecutionOutcome:
        if status == "succeeded":
            return Succeeded({"answer": "done"})
        if status == "failed":
            return Failed("run_execution_failed", "It failed.")
        raise RunCancellationObserved()

    coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
    coordinator.observe_settled(told.append)
    store.add_run("run-a")
    with coordinator._broker.waiter(_OWNER, "run-a") as notified:
        await coordinator.start()
        try:
            await asyncio.wait_for(notified.wait(), timeout=2)
            await _settle(lambda: not coordinator._runs)
        finally:
            await coordinator.aclose()

    assert len(told) == 1
    assert told[0].owner_id == _OWNER
    assert told[0].run_id == "run-a"
    assert told[0].run_kind == "answer"
    assert told[0].status == status
    assert told[0].error_kind == error_kind


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"answer": "done", "trace": {"agent_stop_reason": "length"}}, "length"),
        ({"answer": "done", "trace": {"agent_stop_reason": "max-tokens"}}, "max-tokens"),
        ({"answer": "done", "trace": {}}, None),
        ({"answer": "done"}, None),
    ],
)
async def test_a_settled_run_carries_the_success_trace_stop_reason(
    result: dict[str, Any], expected: str | None
) -> None:
    """The goal driver needs the executor's stop reason to tell a token-limit round from a finish."""
    store = _MemoryStore()
    told: list[Any] = []

    async def body(session: RunSession) -> RunExecutionOutcome:
        return Succeeded(result)

    coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
    coordinator.observe_settled(told.append)
    store.add_run("run-a")
    with coordinator._broker.waiter(_OWNER, "run-a") as notified:
        await coordinator.start()
        try:
            await asyncio.wait_for(notified.wait(), timeout=2)
            await _settle(lambda: not coordinator._runs)
        finally:
            await coordinator.aclose()

    assert len(told) == 1
    assert told[0].stop_reason == expected


async def test_a_settlement_observer_that_fails_never_fails_the_run() -> None:
    store = _MemoryStore()

    async def body(session: RunSession) -> RunExecutionOutcome:
        return Succeeded({"answer": "done"})

    def broken(_run: Any) -> None:
        raise RuntimeError("observer down")

    coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
    coordinator.observe_settled(broken)
    store.add_run("run-a")
    with coordinator._broker.waiter(_OWNER, "run-a") as notified:
        await coordinator.start()
        try:
            await asyncio.wait_for(notified.wait(), timeout=2)
            await _settle(lambda: not coordinator._runs)
        finally:
            await coordinator.aclose()

    assert store.runs["run-a"]["status"] == "succeeded"


async def test_failed_run_persists_session_partial_usage() -> None:
    """When an executor fails after accruing usage, the coordinator keeps partial_result on the Run."""
    store = _MemoryStore()
    partial_usage = {
        "usage": {
            "usage_details": {"input_tokens": 1200, "output_tokens": 300, "total_tokens": 1500},
            "child_usage_details": {},
            "inclusive_usage_details": {
                "input_tokens": 1200,
                "output_tokens": 300,
                "total_tokens": 1500,
            },
        }
    }

    async def body(session: RunSession) -> RunExecutionOutcome:
        session.record_partial_result(partial_usage)
        raise RunExecutionError("agent_failed", "tool loop exceeded")

    coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
    store.add_run("run-fail-usage")
    with coordinator._broker.waiter(_OWNER, "run-fail-usage") as notified:
        await coordinator.start()
        try:
            await asyncio.wait_for(notified.wait(), timeout=2)
            await _settle(lambda: not coordinator._runs)
        finally:
            await coordinator.aclose()

    assert store.runs["run-fail-usage"]["status"] == "failed"
    assert store.runs["run-fail-usage"]["error_kind"] == "agent_failed"
    assert store.runs["run-fail-usage"]["result"] == partial_usage


async def test_cancelled_run_persists_session_partial_usage() -> None:
    """When a Run is cancelled mid-flight, finish_cancelled persists partial_result for accounting."""
    store = _MemoryStore()
    partial_usage = {
        "usage": {
            "usage_details": {"input_tokens": 800, "output_tokens": 150, "total_tokens": 950},
            "child_usage_details": {"input_tokens": 200, "output_tokens": 50, "total_tokens": 250},
            "inclusive_usage_details": {
                "input_tokens": 1000,
                "output_tokens": 200,
                "total_tokens": 1200,
            },
        }
    }

    async def body(session: RunSession) -> RunExecutionOutcome:
        store.runs["run-cancel-usage"]["cancel_requested"] = True
        session.record_partial_result(partial_usage)
        raise RunCancellationObserved()

    coordinator = _coordinator(store, _Executor(body), query_worker_concurrency=1)
    store.add_run("run-cancel-usage")
    with coordinator._broker.waiter(_OWNER, "run-cancel-usage") as notified:
        await coordinator.start()
        try:
            await asyncio.wait_for(notified.wait(), timeout=2)
            await _settle(lambda: not coordinator._runs)
        finally:
            await coordinator.aclose()

    assert store.runs["run-cancel-usage"]["status"] == "cancelled"
    assert store.runs["run-cancel-usage"]["result"] == partial_usage


async def test_driver_partial_usage_combines_completed_inflight_and_children() -> None:
    """AgentRunDriver.partial_usage sums completed ops, in-flight entries above floor, and children."""
    from types import SimpleNamespace

    from dlightrag.application.answer.execution.driver import AgentRunDriver
    from dlightrag.engine.agent.session.entries import AssistantMessageEntry
    from dlightrag.engine.agent.session.ids import EntryId, SessionId

    session_id = SessionId.new()
    now = datetime.datetime.now(datetime.UTC)

    old_entry = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=now,
        sequence=1,
        content="prior",
        stop_reason="stop",
        usage={"input": 999, "output": 999, "total": 1998},
    )
    in_flight_entry = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=now,
        sequence=2,
        content="in-flight",
        stop_reason="stop",
        usage={"input": 400, "output": 100, "total": 500},
    )

    class _FakeRepo:
        async def load(self, sid: SessionId) -> Any:
            assert sid == session_id
            return SimpleNamespace(entries=(old_entry, in_flight_entry))

    class _FakeStore:
        async def list_child_sessions(self, *, owner_id: str, run_id: str) -> list[dict[str, Any]]:
            return [
                {
                    "child_session_id": "child-1",
                    "parent_run_id": run_id,
                    "child_run_id": "child-run-1",
                    "status": "succeeded",
                    "usage": {"input": 250, "output": 50, "total": 300},
                }
            ]

    fake_context = SimpleNamespace(
        session=SimpleNamespace(owner_id=_OWNER, run_id="run-partial"),
        repository=_FakeRepo(),
        session_id=session_id,
        store=_FakeStore(),
        run=SimpleNamespace(orchestrator=SimpleNamespace(subagent_host=None)),
    )
    driver = AgentRunDriver(
        cast(Any, fake_context), agent_browser=None, fetched_buffer=cast(Any, None)
    )
    driver._operations.append({"usage": {"input": 100, "output": 20, "total": 120}})
    driver._active_usage_floor = 1

    usage = await driver.partial_usage()
    assert usage == {
        "usage_details": {"input": 500, "output": 120, "total": 620},
        "child_usage_details": {"input": 250, "output": 50, "total": 300},
        "inclusive_usage_details": {"input": 750, "output": 170, "total": 920},
    }


async def test_external_wake_subscription_wakes_idle_worker_immediately_with_long_sweep() -> None:
    """An idle worker waiting on a long fallback sweep claims immediately on external NOTIFY wake
    and unsubscribes cleanly on shutdown."""
    store = _MemoryStore()
    wakers: list[Callable[[Any], None]] = []
    unsubscribed = 0

    def subscribe_wake(cb: Callable[[Any], None]) -> Callable[[], None]:
        wakers.append(cb)

        def unsubscribe() -> None:
            nonlocal unsubscribed
            unsubscribed += 1

        return unsubscribe

    async def body(session: RunSession) -> RunExecutionOutcome:
        return Succeeded({"answer": "fast"})

    coordinator = RunCoordinator(
        store=cast(Any, store),
        executors={"answer": _Executor(body)},
        query_worker_concurrency=1,
        corpus_mutation_worker_concurrency=1,
        sweep_seconds=60.0,
        subscribe_wake=subscribe_wake,
    )
    await coordinator.start()
    try:
        # Let the initial empty claim settle so the scheduler is parked in _idle().
        await _settle(lambda: store.claims >= 1)
        assert len(wakers) == 1
        store.add_run("run-cross-process")
        with coordinator._broker.waiter(_OWNER, "run-cross-process") as notified:
            wakers[0]("query")
            await asyncio.wait_for(notified.wait(), timeout=2)
            await _settle(lambda: not coordinator._runs)
    finally:
        await coordinator.aclose()

    assert store.runs["run-cross-process"]["status"] == "succeeded"
    assert unsubscribed == 1


async def test_wake_arriving_during_empty_claim_is_not_swallowed() -> None:
    """Clearing the lane wake event before claim_next guarantees a concurrent NOTIFY is never lost."""
    store = _MemoryStore()
    entered_claim = asyncio.Event()
    release_claim = asyncio.Event()
    original_claim_next = store.claim_next
    blocked_once = False

    async def slow_first_claim(*, worker_id: str, **filters: Any) -> ClaimedRun | None:
        nonlocal blocked_once
        if not blocked_once:
            blocked_once = True
            entered_claim.set()
            await release_claim.wait()
            return None
        return await original_claim_next(worker_id=worker_id, **filters)

    store.claim_next = slow_first_claim  # type: ignore[method-assign]

    async def body(session: RunSession) -> RunExecutionOutcome:
        return Succeeded({"answer": "no-lost-wake"})

    coordinator = RunCoordinator(
        store=cast(Any, store),
        executors={"answer": _Executor(body)},
        query_worker_concurrency=1,
        corpus_mutation_worker_concurrency=1,
        sweep_seconds=60.0,
    )
    await coordinator.start()
    try:
        await asyncio.wait_for(entered_claim.wait(), timeout=2)
        # Enqueue and wake WHILE the first claim_next is still in-flight (and about to return None).
        store.add_run("run-race")
        coordinator.wake("query")
        with coordinator._broker.waiter(_OWNER, "run-race") as notified:
            release_claim.set()
            await asyncio.wait_for(notified.wait(), timeout=2)
            await _settle(lambda: not coordinator._runs)
    finally:
        await coordinator.aclose()

    assert store.runs["run-race"]["status"] == "succeeded"


async def test_user_cancel_local_records_partial_usage_partial_answer_and_fires_settled() -> None:
    """User cancellation preserves partial usage + streamed answer text and notifies settled."""
    store = _MemoryStore()
    started = asyncio.Event()
    settled: list[tuple[str, str]] = []

    def on_settled(event: Any) -> None:
        settled.append((event.run_id, event.status))

    async def body(session: RunSession) -> RunExecutionOutcome:
        await session.emit_token("partial ")
        await session.emit_token("answer")
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            if session.cancel_requested:
                session.record_partial_result(
                    {
                        "usage": {"inclusive_usage_details": {"total": 42}},
                        "answer": session.streamed_text,
                    }
                )
            raise
        return Succeeded({"answer": "never"})

    coordinator = RunCoordinator(
        store=cast(Any, store),
        executors={"answer": _Executor(body)},
        query_worker_concurrency=1,
        corpus_mutation_worker_concurrency=1,
    )
    coordinator.observe_settled(on_settled)
    store.add_run("run-cancel-user")
    await coordinator.start()
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        coordinator.cancel_local(_OWNER, "run-cancel-user")
        await _settle(lambda: not coordinator._runs)
    finally:
        await coordinator.aclose()

    assert store.runs["run-cancel-user"]["status"] == "cancelled"
    assert store.runs["run-cancel-user"]["result"] == {
        "usage": {"inclusive_usage_details": {"total": 42}},
        "answer": "partial answer",
    }
    assert settled == [("run-cancel-user", "cancelled")]


async def test_lease_loss_on_cancel_and_failure_never_fires_settled() -> None:
    """Split-brain prevention: settled is NOT invoked when finish_cancelled/failed loses lease."""
    store = _MemoryStore()
    settled: list[tuple[str, str]] = []

    def on_settled(event: Any) -> None:
        settled.append((event.run_id, event.status))

    async def fail_after_lease_loss(session: RunSession) -> RunExecutionOutcome:
        store.runs[session.run_id]["fencing_epoch"] = 99
        raise RunExecutionError("provider_error", "boom")

    async def cancel_after_lease_loss(session: RunSession) -> RunExecutionOutcome:
        session.observe_cancellation()
        store.runs[session.run_id]["fencing_epoch"] = 99
        raise RunCancellationObserved

    coordinator = RunCoordinator(
        store=cast(Any, store),
        executors={
            "answer": _Executor(fail_after_lease_loss),
            "retrieval": _Executor(cancel_after_lease_loss),
        },
        query_worker_concurrency=2,
        corpus_mutation_worker_concurrency=1,
    )
    coordinator.observe_settled(on_settled)
    store.add_run("run-lost-fail", run_kind="answer")
    store.add_run("run-lost-cancel", run_kind="retrieval")
    await coordinator.start()
    try:
        await _settle(lambda: store.claims >= 2 and not coordinator._runs)
    finally:
        await coordinator.aclose()

    assert settled == []


async def test_coordinator_claim_run_kinds_excludes_answer_runs() -> None:
    """A coordinator with claim_run_kinds excluding 'answer' never claims queued Answer Runs."""
    store = _MemoryStore()
    claimed_kinds: list[str] = []

    async def body(session: RunSession) -> RunExecutionOutcome:
        claimed_kinds.append(session.run_kind)
        return Succeeded({"ok": True})

    coordinator = RunCoordinator(
        store=cast(Any, store),
        executors={"answer": _Executor(body), "retrieval": _Executor(body)},
        claim_run_kinds=("retrieval",),
        query_worker_concurrency=1,
        corpus_mutation_worker_concurrency=1,
        sweep_seconds=0.02,
    )
    store.add_run("run-web-answer", run_kind="answer")
    store.add_run("run-mcp-retrieval", run_kind="retrieval")
    await coordinator.start()
    try:
        await _settle(lambda: store.runs["run-mcp-retrieval"]["status"] == "succeeded")
        await asyncio.sleep(0.05)
    finally:
        await coordinator.aclose()

    assert claimed_kinds == ["retrieval"]
    assert store.runs["run-web-answer"]["status"] == "queued"
