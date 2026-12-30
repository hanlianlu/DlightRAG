# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The in-memory run store of the tests: the fenced writes of a claim, and the events they commit."""

from __future__ import annotations

import asyncio
import datetime
from collections.abc import Mapping, Sequence
from typing import Any, cast

from dlightrag.engine.agent.session.memory import MemoryAgentSessionRepository
from dlightrag.engine.runtime.agentspace import AgentspaceStore
from dlightrag.engine.runtime.policy import MAX_RECLAIMS_WITHOUT_PROGRESS
from dlightrag.engine.runtime.records import (
    ClaimedRun,
    DeletedRun,
    LeaseRenewal,
    RunAccessScope,
    RunDeletion,
    RunEvent,
    RunExecutionContext,
    RunRecord,
    SessionRepository,
    ShutdownOutcome,
    SweepOutcome,
    TerminalOutcome,
)
from tests.support.in_memory_session_repository import NoHostUpdate

DEFAULT_OWNER = "owner-alpha"


class MemoryRunStore:
    """An in-memory stand-in for the fenced PostgreSQL run store: each row holds one Run, its
    lease and its fence, and every write of a claim is refused once the claim is not in force."""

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
            "owner_id": DEFAULT_OWNER,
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
            submitted_by=str(row["owner_id"]),
            access_scope=RunAccessScope(kind="owner", scope_id=str(row["owner_id"])),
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
            started_at=row.get("started_at") or now,
            checkpoint=row.get("checkpoint"),
            agent_workspace_epoch=row.get("workspace_epoch"),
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

    def claim(
        self,
        run_id: str,
        *,
        worker_id: str,
        fencing_epoch: int,
        session_repository: SessionRepository | None = None,
        workspace_store: AgentspaceStore | None = None,
    ) -> ClaimedRun:
        """Lease the row to ``worker_id`` under ``fencing_epoch``, and return what that worker
        holds. Without a ``session_repository`` the claim has an empty in-memory one."""
        row = self.runs[run_id]
        row["status"] = "running"
        row["lease_owner"] = worker_id
        row["lease_live"] = True
        row["fencing_epoch"] = fencing_epoch
        return ClaimedRun(
            run=self._record(row),
            execution=RunExecutionContext(
                owner_id=str(row["owner_id"]),
                run_id=run_id,
                worker_id=worker_id,
                lease_owner=worker_id,
                fencing_epoch=fencing_epoch,
                session_repository=session_repository
                or MemoryAgentSessionRepository[NoHostUpdate](),
                workspace_store=workspace_store,
            ),
        )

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
            return self.claim(
                str(row["run_id"]), worker_id=worker_id, fencing_epoch=int(row["fencing_epoch"]) + 1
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
