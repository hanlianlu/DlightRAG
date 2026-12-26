# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Deferral, human-wait resolution, repair, and shutdown requeue mixin for PGRunStore."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Literal

from dlightrag.adapters.postgres.answer.session_repository import resolve_human_wait_in_session
from dlightrag.adapters.postgres.runtime._records import (
    _CLEAR_FORK_POINT,
    _SELECT_ROUTING,
    _SELECT_RUN,
    _SELECT_RUN_FOR_UPDATE,
    _notify_run_event,
    _notify_run_queued,
    _require_owner,
    run_record,
)
from dlightrag.adapters.postgres.runtime._terminal import finish_fenced_run
from dlightrag.engine.runtime.contracts import RunPhase
from dlightrag.engine.runtime.records import ShutdownOutcome, parse_run_id

_REQUEUE_RUN = """
UPDATE dlightrag_runs
SET status = 'queued',
    next_attempt_at = NULL,
    lease_owner = NULL,
    lease_expires_at = NULL,
    updated_at = NOW()
WHERE owner_id = $1 AND run_id = $2
  AND lease_owner = $3 AND fencing_epoch = $4
  AND status = 'running'
  AND cancel_requested_at IS NULL
RETURNING lane
"""

_DEFER_RUN = """
UPDATE dlightrag_runs
SET status = 'queued', phase = $7, checkpoint_json = $5::jsonb,
    next_attempt_at = $6, lease_owner = NULL, lease_expires_at = NULL,
    updated_at = NOW()
WHERE owner_id = $1 AND run_id = $2 AND lease_owner = $3
  AND fencing_epoch = $4 AND status = 'running'
  AND cancel_requested_at IS NULL
RETURNING lane, (next_attempt_at IS NULL OR next_attempt_at <= NOW()) AS claimable_now
"""

_SELECT_HUMAN_WAIT_RESOLVED_EVENT = """
SELECT 1
FROM dlightrag_run_events
WHERE owner_id = $1 AND run_id = $2
  AND event_type = 'human_wait_resolved'
  AND payload->>'wait_id' = $3
LIMIT 1
"""

_BUMP_EVENT_SEQUENCE_FOR_HUMAN_WAIT = """
UPDATE dlightrag_runs
SET next_event_sequence = next_event_sequence + 2,
    updated_at = NOW()
WHERE owner_id = $1 AND run_id = $2
RETURNING next_event_sequence - 2 AS base_sequence
"""

_WAKE_RUN_AFTER_HUMAN_WAIT = """
UPDATE dlightrag_runs
SET phase = 'working',
    checkpoint_json = NULL,
    durable_progress_version = durable_progress_version + 1,
    next_attempt_at = CASE WHEN status = 'queued' THEN NOW() ELSE next_attempt_at END,
    updated_at = NOW()
WHERE owner_id = $1 AND run_id = $2
"""

_RESUME_REPAIR = """
UPDATE dlightrag_runs
SET status = 'queued', phase = 'repair_resumed', next_attempt_at = NOW(),
    checkpoint_json = jsonb_set(
        COALESCE(checkpoint_json, '{}'::jsonb),
        '{repair_resume_confirmed}',
        'true'::jsonb,
        TRUE
    ),
    updated_at = NOW()
WHERE owner_id = $1 AND run_id = $2 AND phase = 'waiting_for_repair'
RETURNING lane
"""

_WAIT_FOR_REPAIR = """
UPDATE dlightrag_runs
SET phase = 'waiting_for_repair', checkpoint_json = $5::jsonb,
    next_attempt_at = NULL, lease_owner = NULL, lease_expires_at = NULL,
    updated_at = NOW()
WHERE owner_id = $1 AND run_id = $2 AND lease_owner = $3
  AND fencing_epoch = $4 AND status = 'running'
RETURNING 1
"""


class HumanWaitRunStoreMixin:
    """Deferral, human-wait resolution, repair, and graceful shutdown requeue methods."""

    _run_write: Callable[[Callable[[Any], Awaitable[Any]]], Awaitable[Any]]

    async def defer(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        checkpoint: Mapping[str, object],
        next_attempt_at: Any,
        phase: RunPhase = "deferred",
    ) -> bool:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return False

        async def _operation(conn: Any) -> bool:
            async with conn.transaction():
                # Lock the Run row first (same lock order as resolve_human_wait and
                # request_cancellation) so a concurrent human reply or cancellation
                # cannot race between checking events and writing the deferral.
                locked = await conn.fetchrow(_SELECT_RUN_FOR_UPDATE, owner, run_uuid)
                if (
                    locked is None
                    or str(locked["status"]) != "running"
                    or str(locked["lease_owner"] or "") != worker_id
                    or int(locked["fencing_epoch"]) != fencing_epoch
                    or locked["cancel_requested_at"] is not None
                ):
                    return False
                effective_phase: str = phase
                effective_checkpoint: Mapping[str, object] | None = checkpoint
                effective_next_attempt = next_attempt_at
                if phase == "waiting_for_human":
                    raw_wait = checkpoint.get("human_wait")
                    wait_id = (
                        str(raw_wait.get("wait_id") or "") if isinstance(raw_wait, Mapping) else ""
                    )
                    if wait_id and (
                        await conn.fetchval(
                            _SELECT_HUMAN_WAIT_RESOLVED_EVENT,
                            owner,
                            run_uuid,
                            wait_id,
                        )
                        is not None
                    ):
                        # Owner already responded before this worker finished yielding its slot;
                        # requeue immediately so the resumed Operation claims without waiting for TTL.
                        effective_phase = "working"
                        effective_checkpoint = None
                        effective_next_attempt = None
                row = await conn.fetchrow(
                    _DEFER_RUN,
                    owner,
                    run_uuid,
                    worker_id,
                    fencing_epoch,
                    (
                        json.dumps(dict(effective_checkpoint), ensure_ascii=False)
                        if effective_checkpoint is not None
                        else None
                    ),
                    effective_next_attempt,
                    effective_phase,
                )
                if row is None:
                    return False
                await conn.execute(_CLEAR_FORK_POINT, owner, run_uuid)
                if row["claimable_now"]:
                    await _notify_run_queued(conn, str(row["lane"]))
                # Future-scheduled deferrals (next_attempt_at > NOW()) intentionally do not emit
                # an immediate NOTIFY because no worker can claim the row until next_attempt_at;
                # the coordinator's fallback poll sweep claims them once due.
                return True

        return await self._run_write(_operation)

    async def resolve_human_wait(
        self,
        *,
        owner_id: str,
        run_id: str,
        wait_id: str,
        action: Literal["reply", "hand_back"],
        selected_option: str | None = None,
        text: str | None = None,
        observation_text: str | None = None,
    ) -> dict[str, Any]:
        """Atomically settle an active ``WaitingForHuman`` pause and wake the Run (ADR 0136)."""
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return {"status": "not_found"}

        async def _operation(conn: Any) -> dict[str, Any]:
            async with conn.transaction():
                row = await conn.fetchrow(_SELECT_RUN_FOR_UPDATE, owner, run_uuid)
                if row is None:
                    return {"status": "not_found"}
                run = run_record(row)
                if not run.terminal and run.cancel_requested_at is None:
                    routing_row = await conn.fetchrow(_SELECT_ROUTING, owner, run_uuid)
                    session_id_str = (
                        str(routing_row["agent_session_id"])
                        if routing_row is not None
                        else str(run.request_input().get("agent_session_id") or "")
                    )
                    lane_id_str = (
                        str(routing_row["agent_lane_id"])
                        if routing_row is not None
                        else str(run.request_input().get("agent_lane_id") or "")
                    )
                    if session_id_str and lane_id_str:
                        outcome = await resolve_human_wait_in_session(
                            conn,
                            owner_id=owner,
                            run_id=run_uuid,
                            session_id_str=session_id_str,
                            lane_id_str=lane_id_str,
                            wait_id=wait_id,
                            action=action,
                            selected_option=selected_option,
                            text=text,
                            observation_text=observation_text,
                        )
                        status = outcome["status"]
                        if status in {"invalid_action", "invalid_reply"}:
                            return outcome
                        if status == "resumed":
                            base_seq = int(
                                await conn.fetchval(
                                    _BUMP_EVENT_SEQUENCE_FOR_HUMAN_WAIT, owner, run_uuid
                                )
                            )
                            await conn.execute(
                                "INSERT INTO dlightrag_run_events"
                                " (owner_id, run_id, event_sequence, event_type, payload)"
                                " VALUES ($1, $2, $3, 'tool_end', $4::jsonb),"
                                "        ($1, $2, $5, 'human_wait_resolved', $6::jsonb)",
                                owner,
                                run_uuid,
                                base_seq,
                                json.dumps(outcome["tool_end_payload"], ensure_ascii=False),
                                base_seq + 1,
                                json.dumps(outcome["resolved_payload"], ensure_ascii=False),
                            )
                            await _notify_run_event(conn, run_uuid)
                            await conn.execute(_WAKE_RUN_AFTER_HUMAN_WAIT, owner, run_uuid)
                            if run.status == "queued":
                                await _notify_run_queued(conn, str(run.lane))
                            return {
                                "status": "resumed",
                                "run_id": run.run_id,
                                "wait_id": str(outcome["wait_id"]),
                                "wait_kind": str(outcome["wait_kind"]),
                            }
                already = await conn.fetchval(
                    _SELECT_HUMAN_WAIT_RESOLVED_EVENT, owner, run_uuid, wait_id
                )
                if already is not None:
                    return {
                        "status": "already_resolved",
                        "run_id": run.run_id,
                        "wait_id": wait_id,
                    }
                return {
                    "status": "conflict",
                    "run_id": run.run_id,
                    "wait_id": wait_id,
                }

        return await self._run_write(_operation)

    async def resume_repair(self, *, owner_id: str, run_id: str) -> bool:
        """Explicitly make one waiting mutation claimable again without a new Run."""
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return False

        async def _operation(conn: Any) -> bool:
            async with conn.transaction():
                row = await conn.fetchrow(_RESUME_REPAIR, owner, run_uuid)
                if row is None:
                    return False
                await _notify_run_queued(conn, str(row["lane"]))
                return True

        return await self._run_write(_operation)

    async def wait_for_repair(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        checkpoint: Mapping[str, object],
    ) -> bool:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return False

        async def _operation(conn: Any) -> bool:
            value = await conn.fetchval(
                _WAIT_FOR_REPAIR,
                owner,
                run_uuid,
                worker_id,
                fencing_epoch,
                json.dumps(dict(checkpoint), ensure_ascii=False),
            )
            return value is not None

        return await self._run_write(_operation)

    async def release_for_shutdown(
        self, *, owner_id: str, run_id: str, worker_id: str, fencing_epoch: int
    ) -> ShutdownOutcome:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return "lease_lost"

        async def _operation(conn: Any) -> ShutdownOutcome:
            async with conn.transaction():
                row = await conn.fetchrow(_REQUEUE_RUN, owner, run_uuid, worker_id, fencing_epoch)
                if row is not None:
                    await conn.execute(_CLEAR_FORK_POINT, owner, run_uuid)
                    await _notify_run_queued(conn, str(row["lane"]))
                    return "requeued"
                current = await conn.fetchrow(_SELECT_RUN, owner, run_uuid)
                if current is not None and current["cancel_requested_at"] is not None:
                    outcome = await finish_fenced_run(
                        conn,
                        owner_id=owner,
                        run_id=run_uuid,
                        lease_owner=worker_id,
                        fencing_epoch=fencing_epoch,
                        status="cancelled",
                        stop_reason=None,
                        result=None,
                        error_kind=None,
                        error_message=None,
                        event_type="done",
                        payload={"status": "cancelled"},
                        withhold_on_cancel=False,
                        cancel_requested=True,
                    )
                    if outcome.committed:
                        await _notify_run_event(conn, run_uuid)
                    return "cancelled" if outcome.committed else "lease_lost"
                return "lease_lost"

        return await self._run_write(_operation)
