# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Unit tests for cross-replica SSE push wakes via RunEventNotifier and PGNotificationHub."""

from __future__ import annotations

import asyncio
import datetime
from collections.abc import Callable
from typing import Any

import pytest

from dlightrag.adapters.postgres.core._channels import RUN_EVENTS_CHANNEL
from dlightrag.adapters.postgres.core._notifications import PGNotificationHub
from dlightrag.adapters.postgres.runtime._events import _APPEND_EVENT
from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
from dlightrag.engine.runtime.records import RunEvent
from dlightrag.engine.runtime.subscription import (
    EVENT_POLL_SECONDS,
    PUSH_EVENT_POLL_SECONDS,
    RunEventBroker,
    follow_run_events,
)
from tests.unit.test_pg_notifications import ListenEndpoint


class _PushEventStore:
    """In-memory event store implementing RunEventNotifier for deterministic wake tests."""

    def __init__(self) -> None:
        self.events: list[RunEvent] = []
        self.listeners: dict[str, list[Callable[[], None]]] = {}
        self.unsubscribed = 0
        self.reads = 0

    async def read_event_page(
        self, *, owner_id: str, run_id: str, after_sequence: int = 0
    ) -> tuple[RunEvent, ...]:
        del owner_id, run_id
        self.reads += 1
        return tuple(event for event in self.events if event.sequence > after_sequence)

    def subscribe_run_events(
        self,
        *,
        owner_id: str,
        run_id: str,
        on_event: Callable[[], None],
    ) -> Callable[[], None]:
        del owner_id
        self.listeners.setdefault(run_id, []).append(on_event)

        def _unsub() -> None:
            self.unsubscribed += 1
            bucket = self.listeners.get(run_id)
            if bucket and on_event in bucket:
                bucket.remove(on_event)

        return _unsub

    def emit_remote(self, run_id: str, event: RunEvent) -> None:
        self.events.append(event)
        for callback in list(self.listeners.get(run_id, ())):
            callback()


async def test_follow_run_events_wakes_immediately_on_cross_replica_push() -> None:
    """A cross-replica commit wakes follow_run_events without waiting for PUSH_EVENT_POLL_SECONDS."""
    assert PUSH_EVENT_POLL_SECONDS >= 5.0
    assert EVENT_POLL_SECONDS == 1.0

    store = _PushEventStore()
    broker = RunEventBroker()
    now = datetime.datetime.now(datetime.UTC)
    finished = False

    async def is_finished() -> bool:
        return finished

    received: list[RunEvent] = []

    async def consume() -> None:
        async for event in follow_run_events(
            store,
            broker,
            owner_id="owner-1",
            run_id="run-1",
            is_finished=is_finished,
        ):
            received.append(event)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.02)
    assert store.reads == 1

    # Emit from a remote replica (no broker.notify call); wake must be immediate.
    start = asyncio.get_running_loop().time()
    store.emit_remote(
        "run-1",
        RunEvent(sequence=1, event_type="token", payload={"text": "hi"}, created_at=now),
    )
    await asyncio.sleep(0.02)
    assert [e.sequence for e in received] == [1]

    finished = True
    store.emit_remote(
        "run-1",
        RunEvent(
            sequence=2,
            event_type="done",
            payload={"status": "succeeded", "result": {}},
            created_at=now,
        ),
    )
    await asyncio.wait_for(task, timeout=1.0)
    elapsed = asyncio.get_running_loop().time() - start

    assert elapsed < 1.0
    assert [e.sequence for e in received] == [1, 2]
    assert store.unsubscribed == 1


async def test_pg_run_store_multiplexes_run_event_subscribers_over_one_hub_listener() -> None:
    """Multiple SSE streams share one PGNotificationHub listener with O(1) run_id routing."""
    endpoint = ListenEndpoint()
    hub = PGNotificationHub(connect=endpoint.connect)
    store = PGRunStore(pool=object(), notifications=hub)  # type: ignore[arg-type]

    wakes_a: list[str] = []
    wakes_b: list[str] = []
    run_a = "01960000-0000-7000-8000-00000000000a"
    run_b = "01960000-0000-7000-8000-00000000000b"

    unsub_a = store.subscribe_run_events(
        owner_id="o", run_id=run_a, on_event=lambda: wakes_a.append("a")
    )
    unsub_b = store.subscribe_run_events(
        owner_id="o", run_id=run_b, on_event=lambda: wakes_b.append("b")
    )
    assert unsub_a is not None
    assert unsub_b is not None

    try:
        # Exactly one callback registered on PGNotificationHub regardless of subscriber count.
        assert len(hub._subscribers[RUN_EVENTS_CHANNEL]) == 1  # noqa: SLF001

        await asyncio.sleep(0.02)
        # Initial live welcome (None) wakes active subscribers once; clear before targeted checks.
        wakes_a.clear()
        wakes_b.clear()

        endpoint.opened[0].notify(RUN_EVENTS_CHANNEL, run_a)
        assert wakes_a == ["a"]
        assert wakes_b == []

        endpoint.opened[0].notify(RUN_EVENTS_CHANNEL, run_b)
        assert wakes_a == ["a"]
        assert wakes_b == ["b"]

        # Unrelated run_id wakes neither subscriber.
        endpoint.opened[0].notify(RUN_EVENTS_CHANNEL, "01960000-0000-7000-8000-0000000000ff")
        assert wakes_a == ["a"]
        assert wakes_b == ["b"]

        # Detaching one leaves the hub listener attached for the other.
        unsub_a()
        assert len(hub._subscribers[RUN_EVENTS_CHANNEL]) == 1  # noqa: SLF001

        # Detaching the last subscriber removes the multiplexer callback from the hub.
        unsub_b()
        assert len(hub._subscribers[RUN_EVENTS_CHANNEL]) == 0  # noqa: SLF001
    finally:
        await hub.aclose()


def test_pg_run_store_subscribe_run_events_returns_none_without_injected_hub() -> None:
    """An injected pool without an injected hub falls back cleanly to polling."""
    store = PGRunStore(pool=object())  # type: ignore[arg-type]
    assert (
        store.subscribe_run_events(
            owner_id="owner",
            run_id="01960000-0000-7000-8000-000000000001",
            on_event=lambda: None,
        )
        is None
    )


async def test_append_event_sql_emits_run_events_pg_notify(monkeypatch: pytest.MonkeyPatch) -> None:
    """_APPEND_EVENT emits pg_notify(RUN_EVENTS_CHANNEL, run_id) in the same CTE statement."""
    del monkeypatch
    captured: list[tuple[str, tuple[Any, ...]]] = []

    class _Conn:
        async def fetchval(self, sql: str, *args: Any) -> int:
            captured.append((sql, args))
            return 7

    class _Acquire:
        async def __aenter__(self) -> _Conn:
            return _Conn()

        async def __aexit__(self, *args: object) -> None:
            return None

    class _Pool:
        def acquire(self) -> _Acquire:
            return _Acquire()

    store = PGRunStore(pool=_Pool())  # type: ignore[arg-type]
    seq = await store.append_event(
        owner_id="owner-1",
        run_id="01960000-0000-7000-8000-000000000001",
        worker_id="worker-1",
        fencing_epoch=1,
        phase="working",
        event_type="token",
        payload={"text": "hello"},
    )
    assert seq == 7
    assert len(captured) == 1
    sql, args = captured[0]
    assert sql == _APPEND_EVENT
    assert "pg_notify($9, $2::text)" in sql
    assert args[-1] == RUN_EVENTS_CHANNEL
