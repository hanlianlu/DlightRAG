# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Run cancellation wakes through the notification hub; authority stays in the rescan."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable

import pytest

from dlightrag.adapters.postgres.core import _notifications
from dlightrag.adapters.postgres.core._channels import RUN_CANCEL_CHANNEL, RUN_QUEUED_CHANNEL
from dlightrag.adapters.postgres.core._notifications import ChannelWatcher, PGNotificationHub
from dlightrag.adapters.postgres.runtime._child import cancellation_notify_key
from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
from tests.unit.test_pg_notifications import ListenEndpoint, until


class _Store(PGRunStore):
    """A run store whose authoritative cancel-pending read is a list this test controls."""

    def __init__(self, hub: PGNotificationHub) -> None:
        super().__init__(notifications=hub)
        self.pending: dict[str, list[tuple[str, str]]] = {}
        self.failures = 0  # how many rescans, first to last, fail before reading
        self.rescans = 0

    async def iter_cancel_pending(
        self, *, worker_id: str, page_size: int = 200
    ) -> AsyncIterator[tuple[str, str]]:
        self.rescans += 1
        if self.failures:
            self.failures -= 1
            raise ConnectionResetError("cancel-pending read failed")
        for item in list(self.pending.get(worker_id, ())):
            yield item


def _listener(store: _Store, on_cancel: Callable[[str, str], Awaitable[None]]) -> ChannelWatcher:
    return store.build_cancellation_listener(worker_id="worker-1", on_cancel=on_cancel)


@pytest.fixture(autouse=True)
def _fast_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_notifications, "_RECONNECT_BASE_SECONDS", 0.01)


async def test_a_wake_digest_alone_signals_nothing_without_the_authoritative_rescan() -> None:
    endpoint = ListenEndpoint()
    hub = PGNotificationHub(connect=endpoint.connect)
    store = _Store(hub)
    cancelled: list[tuple[str, str]] = []

    async def on_cancel(owner_id: str, run_id: str) -> None:
        cancelled.append((owner_id, run_id))

    listener = _listener(store, on_cancel)
    await listener.start()
    await asyncio.wait_for(listener.ready.wait(), timeout=2)
    endpoint.opened[0].notify(RUN_CANCEL_CHANNEL, cancellation_notify_key("o", "r1"))
    await until(lambda: store.rescans == 2)
    assert cancelled == []

    store.pending["worker-1"] = [("o", "r1")]
    store.pending["worker-2"] = [("o", "r2")]
    endpoint.opened[0].notify(RUN_CANCEL_CHANNEL, cancellation_notify_key("o", "r1"))
    await until(lambda: cancelled == [("o", "r1")])

    await listener.aclose()
    await hub.aclose()


async def test_readiness_waits_for_a_rescan_and_every_signal_it_sends_to_succeed() -> None:
    endpoint = ListenEndpoint()
    hub = PGNotificationHub(connect=endpoint.connect)
    store = _Store(hub)
    store.failures = 1
    store.pending["worker-1"] = [("o", "r1")]
    attempts: list[tuple[str, str]] = []

    async def on_cancel(owner_id: str, run_id: str) -> None:
        attempts.append((owner_id, run_id))
        if len(attempts) == 1:
            raise RuntimeError("local signal unavailable")

    listener = _listener(store, on_cancel)
    await listener.start()
    await until(lambda: len(attempts) == 1)

    assert not listener.ready.is_set()
    await asyncio.wait_for(listener.ready.wait(), timeout=2)
    assert store.rescans == 3  # the failed read, the failed signal, and the one that held
    assert attempts == [("o", "r1"), ("o", "r1")]
    await listener.aclose()
    await hub.aclose()


async def test_a_cancel_requested_while_disconnected_is_found_once_listening_again() -> None:
    endpoint = ListenEndpoint()
    hub = PGNotificationHub(connect=endpoint.connect)
    store = _Store(hub)
    cancelled: list[tuple[str, str]] = []

    async def on_cancel(owner_id: str, run_id: str) -> None:
        cancelled.append((owner_id, run_id))

    listener = _listener(store, on_cancel)
    await listener.start()
    await asyncio.wait_for(listener.ready.wait(), timeout=2)
    endpoint.opened[0].terminate()
    store.pending["worker-1"] = [("o", "missed")]  # its NOTIFY reached no connection

    await until(lambda: cancelled == [("o", "missed")])
    assert len(endpoint.opened) == 2
    await listener.aclose()
    await hub.aclose()


def test_the_wake_digest_names_one_run_of_one_owner() -> None:
    digest = cancellation_notify_key("owner", "run")

    assert digest == cancellation_notify_key("owner", "run")
    assert len(digest) == 64
    assert digest != cancellation_notify_key("owner", "other-run")
    assert cancellation_notify_key("ab", "c") != cancellation_notify_key("a", "bc")


async def test_queued_run_subscription_routes_lanes_and_reconnect_resyncs() -> None:
    """RUN_QUEUED_CHANNEL delivers lane hints on NOTIFY and None on reconnect/welcome."""
    endpoint = ListenEndpoint()
    hub = PGNotificationHub(connect=endpoint.connect)
    store = _Store(hub)
    wakes: list[str | None] = []

    unsubscribe = store.subscribe_queued_runs(wakes.append)
    # Initial LISTEN connects and delivers a welcome resync (None).
    await until(lambda: wakes == [None])

    endpoint.opened[0].notify(RUN_QUEUED_CHANNEL, "query")
    endpoint.opened[0].notify(RUN_QUEUED_CHANNEL, "corpus_mutation")
    await until(lambda: wakes == [None, "query", "corpus_mutation"])

    # Drop the LISTEN socket; reconnecting delivers another None resync wake.
    endpoint.opened[0].terminate()
    await until(lambda: len(endpoint.opened) == 2 and len(wakes) == 4 and wakes[-1] is None)

    unsubscribe()
    endpoint.opened[1].notify(RUN_QUEUED_CHANNEL, "query")
    await asyncio.sleep(0.02)
    assert len(wakes) == 4
    await hub.aclose()


class _FakeTx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


class _RecordingConn:
    def __init__(self, *, fetchrow_result: dict[str, object] | None = None) -> None:
        self.fetchrow_result = fetchrow_result
        self.executed: list[tuple[str, tuple[object, ...]]] = []
        self.fetchrows: list[tuple[str, tuple[object, ...]]] = []

    def transaction(self) -> _FakeTx:
        return _FakeTx()

    async def fetchrow(self, query: str, *args: object) -> dict[str, object] | None:
        self.fetchrows.append((query, args))
        return self.fetchrow_result

    async def execute(self, query: str, *args: object) -> str:
        self.executed.append((query, args))
        return "OK"


class _FakePool:
    def __init__(self, conn: _RecordingConn) -> None:
        self._conn = conn

    def acquire(self) -> _FakeAcquire:
        return _FakeAcquire(self._conn)


class _FakeAcquire:
    def __init__(self, conn: _RecordingConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> _RecordingConn:
        return self._conn

    async def __aexit__(self, *_exc: object) -> None:
        return None


async def test_pg_run_store_emits_unified_notify_on_all_immediate_queued_transitions() -> None:
    """Every immediate transition to status='queued' (release_for_shutdown, resume_repair,
    and immediate defer) emits pg_notify(RUN_QUEUED_CHANNEL, lane); future deferrals do not."""
    import uuid
    from datetime import UTC, datetime, timedelta

    run_id = str(uuid.uuid4())

    # 1) release_for_shutdown -> requeued emits RUN_QUEUED_CHANNEL with the row's lane.
    conn_requeue = _RecordingConn(fetchrow_result={"lane": "query"})
    store_requeue = PGRunStore(pool=_FakePool(conn_requeue))  # type: ignore[arg-type]
    outcome = await store_requeue.release_for_shutdown(
        owner_id="owner-1", run_id=run_id, worker_id="w1", fencing_epoch=1
    )
    assert outcome == "requeued"
    assert ("SELECT pg_notify($1, $2)", (RUN_QUEUED_CHANNEL, "query")) in conn_requeue.executed

    # 2) resume_repair -> resumed emits RUN_QUEUED_CHANNEL with the row's lane.
    conn_resume = _RecordingConn(fetchrow_result={"lane": "corpus_mutation"})
    store_resume = PGRunStore(pool=_FakePool(conn_resume))  # type: ignore[arg-type]
    resumed = await store_resume.resume_repair(owner_id="owner-1", run_id=run_id)
    assert resumed is True
    assert (
        "SELECT pg_notify($1, $2)",
        (RUN_QUEUED_CHANNEL, "corpus_mutation"),
    ) in conn_resume.executed

    # 3) resume_repair when no waiting row matched -> no NOTIFY.
    conn_resume_none = _RecordingConn(fetchrow_result=None)
    store_resume_none = PGRunStore(pool=_FakePool(conn_resume_none))  # type: ignore[arg-type]
    assert await store_resume_none.resume_repair(owner_id="owner-1", run_id=run_id) is False
    assert conn_resume_none.executed == []

    # 4) defer with claimable_now=True (next_attempt_at <= NOW()) -> emits NOTIFY.
    conn_defer_now = _RecordingConn(
        fetchrow_result={
            "status": "running",
            "lease_owner": "w1",
            "fencing_epoch": 1,
            "cancel_requested_at": None,
            "lane": "corpus_mutation",
            "claimable_now": True,
        }
    )
    store_defer_now = PGRunStore(pool=_FakePool(conn_defer_now))  # type: ignore[arg-type]
    assert (
        await store_defer_now.defer(
            owner_id="owner-1",
            run_id=run_id,
            worker_id="w1",
            fencing_epoch=1,
            checkpoint={"step": 1},
            next_attempt_at=datetime.now(UTC),
        )
        is True
    )
    assert (
        "SELECT pg_notify($1, $2)",
        (RUN_QUEUED_CHANNEL, "corpus_mutation"),
    ) in conn_defer_now.executed

    # 5) defer with claimable_now=False (future next_attempt_at > NOW()) -> relies on sweep, no NOTIFY.
    conn_defer_future = _RecordingConn(
        fetchrow_result={
            "status": "running",
            "lease_owner": "w1",
            "fencing_epoch": 1,
            "cancel_requested_at": None,
            "lane": "corpus_mutation",
            "claimable_now": False,
        }
    )
    store_defer_future = PGRunStore(pool=_FakePool(conn_defer_future))  # type: ignore[arg-type]
    assert (
        await store_defer_future.defer(
            owner_id="owner-1",
            run_id=run_id,
            worker_id="w1",
            fencing_epoch=1,
            checkpoint={"step": 1},
            next_attempt_at=datetime.now(UTC) + timedelta(seconds=60),
        )
        is True
    )
    assert not any("pg_notify" in sql for sql, _ in conn_defer_future.executed)


async def test_finish_fenced_run_preserves_answer_only_on_explicit_cancel_not_cancel_beaten_success() -> (
    None
):
    """Cancel-beaten finish_success yields with result=None (or usage-only), while explicit
    finish_cancelled commits the Run's partial_result (answer + usage) intact."""
    import json
    import uuid

    from dlightrag.adapters.postgres.runtime._terminal import finish_fenced_run

    class _FakeTerminalConn:
        def __init__(self, responses: list[object]) -> None:
            self._responses = list(responses)
            self.calls: list[tuple[str, tuple[object, ...]]] = []

        async def fetchval(self, sql: str, *args: object) -> object:
            self.calls.append((sql, args))
            return self._responses.pop(0)

    run_id = uuid.uuid4()

    # 1) finish_success beaten by an already-recorded cancellation -> result_json is NULL.
    conn_beaten = _FakeTerminalConn([1, None, True, 2])
    outcome_beaten = await finish_fenced_run(
        conn_beaten,
        owner_id="owner-1",
        run_id=run_id,
        lease_owner="w1",
        fencing_epoch=1,
        status="succeeded",
        stop_reason="stop",
        result={"answer": "hello"},
        error_kind=None,
        error_message=None,
        event_type="done",
        payload={"status": "succeeded"},
        withhold_on_cancel=True,
    )
    assert outcome_beaten.committed is True
    assert outcome_beaten.status == "cancelled"
    assert conn_beaten.calls[-1][1][6] is None

    # 2) finish_success beaten by cancellation with usage -> preserves only usage, not answer.
    conn_usage = _FakeTerminalConn([1, None, True, 3])
    outcome_usage = await finish_fenced_run(
        conn_usage,
        owner_id="owner-1",
        run_id=run_id,
        lease_owner="w1",
        fencing_epoch=1,
        status="succeeded",
        stop_reason="stop",
        result={"answer": "hello", "usage": {"total_tokens": 42}},
        error_kind=None,
        error_message=None,
        event_type="done",
        payload={"status": "succeeded"},
        withhold_on_cancel=True,
    )
    assert outcome_usage.committed is True
    assert outcome_usage.status == "cancelled"
    assert json.loads(str(conn_usage.calls[-1][1][6])) == {"usage": {"total_tokens": 42}}

    # 3) Explicit finish_cancelled (withhold_on_cancel=False) preserves partial answer + usage.
    conn_cancel = _FakeTerminalConn([1, 4])
    outcome_cancel = await finish_fenced_run(
        conn_cancel,
        owner_id="owner-1",
        run_id=run_id,
        lease_owner="w1",
        fencing_epoch=1,
        status="cancelled",
        stop_reason=None,
        result={"answer": "partial stream", "usage": {"total_tokens": 17}},
        error_kind=None,
        error_message=None,
        event_type="done",
        payload={"status": "cancelled"},
        withhold_on_cancel=False,
    )
    assert outcome_cancel.committed is True
    assert outcome_cancel.status == "cancelled"
    assert json.loads(str(conn_cancel.calls[-1][1][6])) == {
        "answer": "partial stream",
        "usage": {"total_tokens": 17},
    }
