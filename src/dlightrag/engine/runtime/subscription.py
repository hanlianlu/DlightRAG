# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Durable run event subscriptions.

A subscriber replays every committed event from its cursor and then follows the
run until its terminal event. PostgreSQL is authoritative: local notification
only shortens the wait between polls, so a subscriber in another process sees
exactly the same gap-free sequence. Detaching closes one subscriber and never
touches run state.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from typing import Protocol, runtime_checkable

from dlightrag.engine.runtime.records import RunEvent

#: Poll cadence for a quiet run when no cross-replica push channel is attached.
EVENT_POLL_SECONDS = 1.0
#: Fallback safety poll cadence when cross-replica push notifications wake subscribers immediately.
PUSH_EVENT_POLL_SECONDS = 8.0

_TERMINAL_EVENTS = ("done", "error")


class EventReader(Protocol):
    """The owner-scoped, bounded event replay a subscriber may use."""

    async def read_event_page(
        self, *, owner_id: str, run_id: str, after_sequence: int = 0
    ) -> tuple[RunEvent, ...]: ...


@runtime_checkable
class RunEventNotifier(Protocol):
    """Optional cross-replica wake subscription supported by durable event stores."""

    def subscribe_run_events(
        self,
        *,
        owner_id: str,
        run_id: str,
        on_event: Callable[[], None],
    ) -> Callable[[], None] | None: ...


class RunEventBroker:
    """Wake local subscribers as soon as this process commits an event."""

    def __init__(self) -> None:
        self._waiters: dict[tuple[str, str], set[asyncio.Event]] = {}

    def notify(self, owner_id: str, run_id: str) -> None:
        for waiter in self._waiters.get((owner_id, run_id), ()):
            waiter.set()

    @contextlib.contextmanager
    def waiter(self, owner_id: str, run_id: str) -> Generator[asyncio.Event]:
        key = (owner_id, run_id)
        event = asyncio.Event()
        self._waiters.setdefault(key, set()).add(event)
        try:
            yield event
        finally:
            waiters = self._waiters.get(key)
            if waiters is not None:
                waiters.discard(event)
                if not waiters:
                    del self._waiters[key]


def _subscribe_store_events(
    store: EventReader,
    *,
    owner_id: str,
    run_id: str,
    on_event: Callable[[], None],
) -> Callable[[], None] | None:
    """Attach a cross-replica wake listener when the store offers one."""
    if not isinstance(store, RunEventNotifier):
        return None
    return store.subscribe_run_events(owner_id=owner_id, run_id=run_id, on_event=on_event)


async def follow_run_events(
    store: EventReader,
    broker: RunEventBroker,
    *,
    owner_id: str,
    run_id: str,
    after_sequence: int = 0,
    is_finished: Callable[[], Awaitable[bool]],
) -> AsyncGenerator[RunEvent]:
    """Replay committed events after ``after_sequence``, then follow the run.

    The waiter is armed before every read (both for local commits via ``broker``
    and for cross-replica commits via ``store.subscribe_run_events`` when
    supported), so an event committed while a page is being read wakes the next
    wait instead of being missed, and a page is always drained completely before
    waiting again. A run that reports finished is re-read once, which closes the
    race between the last page read and the terminal transition; an unknown run
    therefore ends immediately.
    """
    cursor = max(0, int(after_sequence))
    closing = False
    with broker.waiter(owner_id, run_id) as woken:
        unsubscribe = _subscribe_store_events(
            store,
            owner_id=owner_id,
            run_id=run_id,
            on_event=woken.set,
        )
        poll_seconds = PUSH_EVENT_POLL_SECONDS if unsubscribe is not None else EVENT_POLL_SECONDS
        try:
            while True:
                woken.clear()
                page = await store.read_event_page(
                    owner_id=owner_id, run_id=run_id, after_sequence=cursor
                )
                for event in page:
                    cursor = event.sequence
                    yield event
                    if event.event_type in _TERMINAL_EVENTS:
                        return
                if page:
                    closing = False
                    continue
                if closing:
                    return
                if await is_finished():
                    closing = True
                    continue
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(woken.wait(), timeout=poll_seconds)
        finally:
            if unsubscribe is not None:
                unsubscribe()


__all__ = [
    "EVENT_POLL_SECONDS",
    "PUSH_EVENT_POLL_SECONDS",
    "EventReader",
    "RunEventBroker",
    "RunEventNotifier",
    "follow_run_events",
]
