# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Run event streaming, cross-replica push multiplexing, and cancellation mixin for PGRunStore."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any

from dlightrag.adapters.postgres.core._channels import (
    RUN_CANCEL_CHANNEL,
    RUN_EVENTS_CHANNEL,
    RUN_QUEUED_CHANNEL,
)
from dlightrag.adapters.postgres.core._notifications import ChannelWatcher, PGNotificationHub
from dlightrag.adapters.postgres.runtime._child import cancellation_notify_key
from dlightrag.adapters.postgres.runtime._records import (
    _BATCH_LIMIT,
    _EVENT_PAGE_LIMIT,
    _FINALIZE_UNLEASED,
    _SELECT_RUN,
    _SELECT_RUN_FOR_UPDATE,
    _event_record,
    _require_owner,
    run_record,
)
from dlightrag.engine.runtime.contracts import RunLane, RunPhase
from dlightrag.engine.runtime.policy import RUN_LEASE_SECONDS
from dlightrag.engine.runtime.records import CancellationOutcome, RunEvent, parse_run_id

_SELECT_EVENTS = """
SELECT event_sequence, event_type, payload, created_at
FROM dlightrag_run_events
WHERE owner_id = $1 AND run_id = $2 AND event_sequence > $3
ORDER BY event_sequence
LIMIT $4
"""

_APPEND_EVENT = """
WITH bumped AS (
    UPDATE dlightrag_runs
    SET next_event_sequence = next_event_sequence + 1,
        phase = COALESCE($5::text, phase),
        lease_expires_at = NOW() + ($8 * INTERVAL '1 second'),
        updated_at = NOW()
    WHERE owner_id = $1 AND run_id = $2
      AND lease_owner = $3 AND fencing_epoch = $4
      AND status = 'running'
    RETURNING next_event_sequence - 1 AS event_sequence
), inserted AS (
    INSERT INTO dlightrag_run_events (
        owner_id, run_id, event_sequence, event_type, payload
    )
    SELECT $1, $2, event_sequence, $6::text, $7::jsonb FROM bumped
    RETURNING event_sequence
), notified AS (
    SELECT pg_notify($9, $2::text) FROM inserted
)
SELECT inserted.event_sequence
FROM inserted
CROSS JOIN notified
"""

# The cancel-pending listings keep their clock on purpose: they answer "which Run currently holds a
# lease and has a cancellation waiting", and a lapsed lease means nobody is holding it. Cancellation
# itself travels on the heartbeat, which is fenced by ownership and reaches a busy worker.
_CANCEL_PENDING_FRONTIER = """
SELECT created_at, run_id
FROM dlightrag_runs
WHERE cancel_requested_at IS NOT NULL
  AND status = 'running'
  AND lease_owner = $1
  AND lease_expires_at > NOW()
ORDER BY created_at DESC, run_id DESC
LIMIT 1
"""
_CANCEL_PENDING_FIRST_PAGE = """
SELECT owner_id, run_id, created_at
FROM dlightrag_runs
WHERE cancel_requested_at IS NOT NULL
  AND status = 'running'
  AND lease_owner = $1
  AND lease_expires_at > NOW()
  AND (created_at, run_id) <= ($2::timestamptz, $3::uuid)
ORDER BY created_at, run_id
LIMIT $4
"""
_CANCEL_PENDING_AFTER = """
SELECT owner_id, run_id, created_at
FROM dlightrag_runs
WHERE cancel_requested_at IS NOT NULL
  AND status = 'running'
  AND lease_owner = $1
  AND lease_expires_at > NOW()
  AND (created_at, run_id) <= ($2::timestamptz, $3::uuid)
  AND (created_at, run_id) > ($4::timestamptz, $5::uuid)
ORDER BY created_at, run_id
LIMIT $6
"""

_REQUEST_CANCELLATION = """
WITH updated AS (
    UPDATE dlightrag_runs
    SET cancel_requested_at = COALESCE(cancel_requested_at, NOW()),
        updated_at = NOW()
    WHERE owner_id = $1 AND run_id = $2
      AND status = 'running'
      AND handoff_started_at IS NULL
    RETURNING 1
), notified AS (
    SELECT pg_notify($3, $4) FROM updated
)
SELECT count(*)::int FROM notified
"""


class EventRunStoreMixin:
    """Event reads/appends, cross-replica push wakes, and cancellation methods mixed into PGRunStore."""

    _operation_pool: Any
    _notifications: PGNotificationHub | None
    _notification_hub: Callable[[], PGNotificationHub]
    _run_read: Callable[[Callable[[Any], Awaitable[Any]]], Awaitable[Any]]
    _run_write: Callable[[Callable[[Any], Awaitable[Any]]], Awaitable[Any]]
    _event_subscribers: dict[str, set[Callable[[], None]]]
    _event_mux_hub: PGNotificationHub | None

    async def read_event_page(
        self, *, owner_id: str, run_id: str, after_sequence: int = 0
    ) -> tuple[RunEvent, ...]:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return ()

        async def _operation(conn: Any) -> tuple[RunEvent, ...]:
            rows = await conn.fetch(
                _SELECT_EVENTS,
                owner,
                run_uuid,
                max(0, int(after_sequence)),
                _EVENT_PAGE_LIMIT,
            )
            return tuple(_event_record(row) for row in rows)

        return await self._run_read(_operation)

    async def record_phase(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        phase: RunPhase,
    ) -> int | None:
        return await self.append_event(
            owner_id=owner_id,
            run_id=run_id,
            worker_id=worker_id,
            fencing_epoch=fencing_epoch,
            phase=phase,
            event_type="progress",
            payload={"phase": phase},
        )

    async def append_event(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        phase: RunPhase | None,
        event_type: str,
        payload: Mapping[str, Any],
    ) -> int | None:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return None

        async def _operation(conn: Any) -> int | None:
            sequence = await conn.fetchval(
                _APPEND_EVENT,
                owner,
                run_uuid,
                worker_id,
                fencing_epoch,
                phase,
                event_type,
                json.dumps(dict(payload), ensure_ascii=False),
                RUN_LEASE_SECONDS,
                RUN_EVENTS_CHANNEL,
            )
            return int(sequence) if sequence is not None else None

        return await self._run_write(_operation)

    def _dispatch_run_event_notify(self, payload: str | None) -> None:
        """Fan out one ``RUN_EVENTS_CHANNEL`` signal in O(1) per run_id (or all on resync)."""
        subscribers = getattr(self, "_event_subscribers", None)
        if not subscribers:
            return
        if payload is None:
            for callbacks in tuple(subscribers.values()):
                for callback in tuple(callbacks):
                    callback()
            return
        targets = subscribers.get(payload.lower())
        if targets:
            for callback in tuple(targets):
                callback()

    def subscribe_run_events(
        self,
        *,
        owner_id: str,
        run_id: str,
        on_event: Callable[[], None],
    ) -> Callable[[], None] | None:
        """Wake an SSE follower when any replica commits an event for ``run_id``.

        Multiplexes every active SSE stream on this store over a single
        ``PGNotificationHub`` subscription on ``RUN_EVENTS_CHANNEL``, giving O(1)
        dispatch per notification. Returns ``None`` when this store uses an
        injected pool with no notification hub or when the hub is closed, letting
        the caller fall back cleanly to polling.
        """
        del owner_id
        if self._operation_pool is not None and self._notifications is None:
            return None
        try:
            hub = self._notification_hub()
        except RuntimeError:
            return None
        key = str(parse_run_id(run_id) or run_id).lower()
        subscribers: dict[str, set[Callable[[], None]]] | None = getattr(
            self, "_event_subscribers", None
        )
        if subscribers is None:
            subscribers = {}
            self._event_subscribers = subscribers
        need_attach = getattr(self, "_event_mux_hub", None) is None
        subscribers.setdefault(key, set()).add(on_event)
        if need_attach:
            try:
                hub.subscribe(RUN_EVENTS_CHANNEL, self._dispatch_run_event_notify)
            except RuntimeError:
                bucket = subscribers.get(key)
                if bucket is not None:
                    bucket.discard(on_event)
                    if not bucket:
                        del subscribers[key]
                return None
            self._event_mux_hub = hub

        def _unsubscribe() -> None:
            bucket = subscribers.get(key)
            if bucket is not None:
                bucket.discard(on_event)
                if not bucket:
                    del subscribers[key]
            if not subscribers:
                attached = getattr(self, "_event_mux_hub", None)
                if attached is not None:
                    self._event_mux_hub = None
                    attached.unsubscribe(RUN_EVENTS_CHANNEL, self._dispatch_run_event_notify)

        return _unsubscribe

    # -- cancellation -------------------------------------------------
    async def iter_cancel_pending(
        self,
        *,
        worker_id: str,
        page_size: int = _BATCH_LIMIT,
    ) -> AsyncIterator[tuple[str, str]]:
        """Stream this worker's live cancel-pending leases in bounded pages."""
        cap = max(1, min(int(page_size), _BATCH_LIMIT))

        async def _frontier(conn: Any) -> Any:
            return await conn.fetchrow(_CANCEL_PENDING_FRONTIER, worker_id)

        upper = await self._run_read(_frontier)
        if upper is None:
            return
        upper_position = (upper["created_at"], upper["run_id"])
        position: tuple[Any, Any] | None = None
        while True:

            async def _page(
                conn: Any,
                after: tuple[Any, Any] | None = position,
            ) -> list[Any]:
                if after is None:
                    return await conn.fetch(
                        _CANCEL_PENDING_FIRST_PAGE,
                        worker_id,
                        *upper_position,
                        cap,
                    )
                return await conn.fetch(
                    _CANCEL_PENDING_AFTER,
                    worker_id,
                    *upper_position,
                    *after,
                    cap,
                )

            rows = await self._run_read(_page)
            if not rows:
                return
            for row in rows:
                yield str(row["owner_id"]), str(row["run_id"])
            if len(rows) < cap:
                return
            next_position = (rows[-1]["created_at"], rows[-1]["run_id"])
            if position is not None and next_position <= position:
                raise RuntimeError("cancel-pending cursor did not advance")
            position = next_position

    def subscribe_queued_runs(
        self,
        on_queued: Callable[[RunLane | None], None],
    ) -> Callable[[], None]:
        """Wake an idle worker whenever any process queues a Run (or after a hub reconnect)."""

        def _on_notify(payload: str | None) -> None:
            if payload == "query" or payload == "corpus_mutation":
                on_queued(payload)
            else:
                on_queued(None)

        hub = self._notification_hub()
        hub.subscribe(RUN_QUEUED_CHANNEL, _on_notify)
        return lambda: hub.unsubscribe(RUN_QUEUED_CHANNEL, _on_notify)

    def build_cancellation_listener(
        self,
        *,
        worker_id: str,
        on_cancel: Callable[[str, str], Awaitable[None]],
    ) -> ChannelWatcher:
        """Signal this worker's cancel-pending Runs whenever the cancel channel wakes.

        A wake digest names a Run but never authorizes: every wake rescans this
        worker's live cancel-pending leases and signals each one. The listener is
        ``ready`` once a rescan after the channel went live, and every signal it
        sent, succeeded.
        """

        async def rescan() -> None:
            async for owner_id, run_id in self.iter_cancel_pending(worker_id=worker_id):
                await on_cancel(owner_id, run_id)

        return ChannelWatcher(
            self._notification_hub,
            RUN_CANCEL_CHANNEL,
            rescan,
            name="Run cancellation rescan",
        )

    async def request_cancellation(self, *, owner_id: str, run_id: str) -> CancellationOutcome:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return CancellationOutcome(outcome="unknown", run=None)

        async def _operation(conn: Any) -> CancellationOutcome:
            async with conn.transaction():
                row = await conn.fetchrow(_SELECT_RUN_FOR_UPDATE, owner, run_uuid)
                if row is None:
                    return CancellationOutcome(outcome="unknown", run=None)
                run = run_record(row)
                if run.terminal:
                    return CancellationOutcome(outcome="already_terminal", run=run)
                if run.handoff_started_at is not None:
                    return CancellationOutcome(outcome="rejected", run=run)
                if run.status == "queued":
                    finalized = await self._finalize_cancelled_queued(conn, owner, run_uuid)
                    if not finalized:
                        raise RuntimeError("locked queued run could not be cancelled")
                    return CancellationOutcome(
                        outcome="cancelled",
                        run=run_record(await conn.fetchrow(_SELECT_RUN, owner, run_uuid)),
                    )
                updated = await conn.fetchval(
                    _REQUEST_CANCELLATION,
                    owner,
                    run_uuid,
                    RUN_CANCEL_CHANNEL,
                    cancellation_notify_key(owner_id=owner, run_id=str(run_uuid)),
                )
                if int(updated or 0) != 1:
                    current = run_record(await conn.fetchrow(_SELECT_RUN, owner, run_uuid))
                    return CancellationOutcome(outcome="rejected", run=current)
                return CancellationOutcome(
                    outcome="pending",
                    run=run_record(await conn.fetchrow(_SELECT_RUN, owner, run_uuid)),
                )

        return await self._run_write(_operation)

    async def _finalize_cancelled_queued(self, conn: Any, owner: str, run_uuid: uuid.UUID) -> bool:
        finalized = await conn.fetchval(
            _FINALIZE_UNLEASED,
            [owner],
            [run_uuid],
            "cancelled",
            None,
            None,
            "done",
            json.dumps({"status": "cancelled"}),
        )
        return int(finalized or 0) == 1
