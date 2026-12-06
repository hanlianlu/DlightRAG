# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The vector-rebuild lock's order and its messages, against a PostgreSQL that is only a fake.

What PostgreSQL does with the lock is proved against a real server in
``tests/integration/test_vector_rebuild_lock_pg.py``.
"""

import asyncio
import logging

import pytest

from dlightrag.adapters.postgres.vector_rebuild_lock import (
    WRITER_LOCK_WAIT_SECONDS,
    VectorRebuildLockHeldError,
    WriterLock,
    exclusive_rebuild,
    writer_sessions,
)
from dlightrag.application.errors import ApplicationUnavailableError
from tests.support.pg_fakes import FakeLockServer


def _writer(server: FakeLockServer) -> WriterLock:
    return WriterLock(server.connect, wait_seconds=0.05, poll_seconds=0.01)


def test_a_starting_writer_waits_half_a_minute_for_a_rebuild() -> None:
    assert WRITER_LOCK_WAIT_SECONDS == 30.0


async def test_a_writer_takes_the_lock_shared_on_a_connection_it_keeps_until_it_closes() -> None:
    server = FakeLockServer()
    writer = _writer(server)

    await writer.start()

    assert server.events == ["open", "shared"]
    await writer.aclose()
    assert server.events == ["open", "shared", "close"]


async def test_a_writer_that_never_started_closes_nothing() -> None:
    server = FakeLockServer()

    await _writer(server).aclose()

    assert server.events == []


async def test_a_writer_waits_for_a_rebuild_and_says_so_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    server = FakeLockServer([False, False, True])
    writer = _writer(server)

    with caplog.at_level(logging.WARNING):
        await writer.start()

    assert server.events == ["open", "shared", "close", "open", "shared", "close", "open", "shared"]
    said = [record.getMessage() for record in caplog.records]
    assert (
        sum(message.startswith("A vector rebuild holds the writer lock") for message in said) == 1
    )
    await writer.aclose()


async def test_a_writer_whose_wait_ends_fails_its_start_and_leaves_no_connection() -> None:
    server = FakeLockServer([False])
    writer = _writer(server)

    with pytest.raises(ApplicationUnavailableError) as failed:
        await writer.start()

    assert "dlightrag-rebuild-vdb" in str(failed.value)
    assert "did not start" in str(failed.value)
    assert server.events[-1] == "close"
    assert server.events.count("open") == server.events.count("close")
    assert server.listeners == []
    await writer.aclose()
    assert server.events.count("open") == server.events.count("close")


async def test_a_writer_whose_connection_ends_takes_the_lock_again_on_a_new_one(
    caplog: pytest.LogCaptureFixture,
) -> None:
    server = FakeLockServer()
    writer = _writer(server)
    await writer.start()

    with caplog.at_level(logging.ERROR):
        server.listeners[0](object())
        # The ended connection is closed once the new one holds the lock.
        await server.seen("close")

    assert server.events == ["open", "shared", "open", "shared", "close"]
    assert "ended; reconnecting" in caplog.text
    assert len(server.listeners) == 1
    await writer.aclose()
    assert server.events[-1] == "close"
    assert server.listeners == []


async def test_a_writer_that_cannot_reconnect_says_so_each_time_and_keeps_trying(
    caplog: pytest.LogCaptureFixture,
) -> None:
    server = FakeLockServer()
    writer = _writer(server)
    await writer.start()
    server.refuse(2)

    with caplog.at_level(logging.ERROR):
        server.listeners[0](object())
        await server.seen("close")

    assert server.events == ["open", "shared", "refused", "refused", "open", "shared", "close"]
    assert caplog.text.count("could not be opened again") == 2
    await writer.aclose()


async def test_a_writer_that_reconnects_to_a_running_rebuild_says_so_and_waits_for_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    server = FakeLockServer([True, False, False, True])
    writer = _writer(server)
    await writer.start()

    with caplog.at_level(logging.ERROR):
        server.listeners[0](object())
        # Two tries find the rebuild holding the lock; the third shares it, and the ended
        # connection is closed last.
        await server.seen("close", 3)

    assert server.events.count("shared") == 4
    assert caplog.text.count("A vector rebuild started while this service was disconnected") == 2
    await writer.aclose()


async def test_a_connection_that_ends_twice_before_the_reconnect_runs_starts_one() -> None:
    server = FakeLockServer()
    writer = _writer(server)
    await writer.start()
    ended = server.listeners[0]

    ended(object())
    ended(object())
    await server.seen("close")

    assert server.events.count("open") == 2
    await writer.aclose()


async def test_closing_a_writer_that_is_retrying_cancels_the_retry_and_closes_every_connection() -> (
    None
):
    server = FakeLockServer([True, False])
    writer = _writer(server)
    await writer.start()
    server.listeners[0](object())
    await server.seen("shared", 3)

    await writer.aclose()

    assert server.events.count("open") == server.events.count("close")
    assert server.listeners == []
    assert asyncio.all_tasks() == {asyncio.current_task()}
    await writer.aclose()


async def test_a_rebuild_holds_the_lock_exclusively_only_while_it_runs() -> None:
    server = FakeLockServer()

    async with exclusive_rebuild(server.connect):
        assert server.events == ["open", "exclusive"]

    assert server.events == ["open", "exclusive", "close"]


async def test_a_rebuild_is_refused_when_the_lock_is_held_and_runs_nothing() -> None:
    server = FakeLockServer([False])
    ran = False

    with pytest.raises(VectorRebuildLockHeldError):
        async with exclusive_rebuild(server.connect):
            ran = True

    assert not ran
    assert server.events == ["open", "exclusive", "close"]


async def test_counting_the_writers_takes_no_lock() -> None:
    server = FakeLockServer(sessions=2)

    assert await writer_sessions(server.connect) == 2
    assert server.events == ["open", "count", "close"]
