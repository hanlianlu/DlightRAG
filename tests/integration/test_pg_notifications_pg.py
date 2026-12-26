# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The notification hub against a real PostgreSQL: delivery, and a lost backend replaced."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

import asyncpg
import pytest

from dlightrag.adapters.postgres.core import _notifications
from dlightrag.adapters.postgres.core._channels import MODEL_CATALOGUE_CHANNEL, RUN_CANCEL_CHANNEL
from tests.support.pg import PG_CONN_KWARGS, drop_database, notification_hub, skip_without_postgres

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

# The hub's backend, other than one already terminated: the last thing it ran was a LISTEN.
_HUB_BACKENDS = """SELECT pid FROM pg_stat_activity
WHERE datname = current_database() AND pid NOT IN (pg_backend_pid(), $1)
  AND query LIKE 'LISTEN %'"""


@pytest.fixture
async def pool() -> AsyncIterator[Any]:
    await skip_without_postgres()
    database = f"dlightrag_notifications_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(**PG_CONN_KWARGS)
    try:
        await admin.execute(f'CREATE DATABASE "{database}"')
    finally:
        await admin.close()
    created = await asyncpg.create_pool(
        **{**PG_CONN_KWARGS, "database": database}, min_size=1, max_size=2
    )
    try:
        yield created
    finally:
        await created.close()
        await drop_database(database)


async def _until(predicate: Callable[[], bool], *, timeout: float = 5.0) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.01)


async def test_a_notify_reaches_the_subscribers_of_its_channel_only(pool: Any) -> None:
    cancels: list[str | None] = []
    catalogue: list[str | None] = []
    async with notification_hub(pool) as hub:
        hub.subscribe(RUN_CANCEL_CHANNEL, cancels.append)
        hub.subscribe(MODEL_CATALOGUE_CHANNEL, catalogue.append)
        await _until(lambda: cancels == [None] and catalogue == [None])

        async with pool.acquire() as connection, connection.transaction():
            await connection.execute("SELECT pg_notify($1, $2)", RUN_CANCEL_CHANNEL, "wake")
        await _until(lambda: cancels == [None, "wake"])

    assert catalogue == [None]


async def test_a_terminated_backend_is_replaced_listened_again_and_resynchronized(
    pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_notifications, "_RECONNECT_BASE_SECONDS", 0.05)
    received: list[str | None] = []
    async with notification_hub(pool) as hub, pool.acquire() as connection:
        hub.subscribe(RUN_CANCEL_CHANNEL, received.append)
        await _until(lambda: received == [None])
        (backend,) = [row["pid"] for row in await connection.fetch(_HUB_BACKENDS, 0)]

        assert await connection.fetchval("SELECT pg_terminate_backend($1)", backend)
        await _until(lambda: received == [None, None])
        assert len(await connection.fetch(_HUB_BACKENDS, backend)) == 1
        await connection.execute("SELECT pg_notify($1, $2)", RUN_CANCEL_CHANNEL, "after")
        await _until(lambda: received == [None, None, "after"])


async def test_cross_replica_sse_follower_wakes_immediately_on_run_event_commit(
    pool: Any,
) -> None:
    """Two separate PGRunStore replicas: writer commits trigger instant SSE delivery on reader."""
    from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
    from dlightrag.engine.runtime.records import PreparedRunEnvelope, RunAccessScope
    from dlightrag.engine.runtime.subscription import (
        PUSH_EVENT_POLL_SECONDS,
        RunEventBroker,
        follow_run_events,
    )

    writer = PGRunStore(pool=pool)
    await writer.initialize()
    run_id = str(uuid.uuid7())
    owner = "owner-sse-push"
    await writer.accept_run(
        envelope=PreparedRunEnvelope(
            run_kind="retrieval",
            lane="query",
            submitted_by=owner,
            access_scope=RunAccessScope(kind="owner", scope_id=owner),
            submission_key=f"sse-push-{run_id}",
            request_fingerprint="a" * 64,
            payload={"query": "hello", "workspaces": ["alpha"]},
            accepted_input={"query": "hello", "workspaces": ["alpha"]},
            retention_seconds=3600,
        ),
        run_id=run_id,
    )
    claimed = await writer.claim_next(
        worker_id="replica-writer", run_kinds=("retrieval",), lanes=("query",)
    )
    assert claimed is not None

    async with notification_hub(pool) as reader_hub:
        reader = PGRunStore(pool=pool, notifications=reader_hub)
        reader_broker = RunEventBroker()  # Never notified locally; wakes solely via PG NOTIFY.
        seen: list[tuple[int, str]] = []

        async def _is_finished() -> bool:
            record = await reader.get_run(owner_id=owner, run_id=run_id)
            return record is None or record.terminal

        async def _consume() -> None:
            async for event in follow_run_events(
                reader,
                reader_broker,
                owner_id=owner,
                run_id=run_id,
                is_finished=_is_finished,
            ):
                seen.append((event.sequence, event.event_type))

        task = asyncio.create_task(_consume())
        # Let reader's LISTEN connection become live and enter its wait state.
        await asyncio.sleep(0.15)

        start = asyncio.get_running_loop().time()
        seq = await writer.append_event(
            owner_id=owner,
            run_id=run_id,
            worker_id="replica-writer",
            fencing_epoch=claimed.run.fencing_epoch,
            phase="searching",
            event_type="progress",
            payload={"phase": "searching"},
        )
        assert seq == 1
        await _until(lambda: seen == [(1, "progress")], timeout=2.0)

        outcome = await writer.finish_success(
            owner_id=owner,
            run_id=run_id,
            worker_id="replica-writer",
            fencing_epoch=claimed.run.fencing_epoch,
            result={"hits": []},
        )
        assert outcome.committed
        await asyncio.wait_for(task, timeout=2.0)
        elapsed = asyncio.get_running_loop().time() - start

        assert seen == [(1, "progress"), (2, "done")]
        assert elapsed < PUSH_EVENT_POLL_SECONDS / 2
