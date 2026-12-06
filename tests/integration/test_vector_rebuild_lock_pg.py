# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A vector rebuild and a writer never run at once, enforced by PostgreSQL's advisory lock.

A writer holds the lock shared on a connection of its own, the rebuild holds it exclusively, and
what each does when it meets the other is what these prove against a real server: a running writer
makes the rebuild refuse before it reads anything, a running rebuild makes a starting writer fail
its start after the bound, and with no holder the rebuild proceeds and gives the lock back.
"""

import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import asyncpg
import pytest

from dlightrag.adapters.postgres import rebuild_vdb
from dlightrag.adapters.postgres.core._locks import VECTOR_REBUILD_LOCK_KEY
from dlightrag.adapters.postgres.vector_rebuild_lock import (
    VectorRebuildLockHeldError,
    WriterLock,
    exclusive_rebuild,
    lock_connection,
    writer_sessions,
)
from dlightrag.application.errors import ApplicationUnavailableError
from tests.support.pg import PG_CONN_KWARGS, drop_database, skip_without_postgres

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

_HELD = (
    "SELECT pid, mode FROM pg_locks WHERE locktype = 'advisory' AND granted AND objsubid = 1 "
    "AND database = (SELECT oid FROM pg_database WHERE datname = current_database()) "
    "AND classid = $1::oid AND objid = $2::oid"
)


@pytest.fixture
async def config(tmp_path: Path) -> AsyncIterator[Any]:
    """The configuration of a deployment whose database is a scratch one of its own."""
    from dlightrag.application.config.sections import DlightragConfig

    await skip_without_postgres()
    database = f"dlightrag_vector_lock_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(**PG_CONN_KWARGS)
    try:
        await admin.execute(f'CREATE DATABASE "{database}"')
    finally:
        await admin.close()
    try:
        yield DlightragConfig(  # pyright: ignore[reportCallIssue, reportArgumentType]
            deployment={"workspace": "lock_ws", "working_dir": str(tmp_path / "working")},
            storage={
                "postgres": {
                    "host": str(PG_CONN_KWARGS["host"]),
                    "port": int(PG_CONN_KWARGS["port"]),
                    "user": str(PG_CONN_KWARGS["user"]),
                    "password": str(PG_CONN_KWARGS["password"]),
                    "database": database,
                    "pool_min_size": 1,
                    "pool_max_size": 3,
                }
            },
        )
    finally:
        await drop_database(database)


@asynccontextmanager
async def _writer(config: Any, *, wait_seconds: float = 0.3) -> AsyncIterator[WriterLock]:
    writer = WriterLock(lock_connection(config), wait_seconds=wait_seconds, poll_seconds=0.05)
    await writer.start()
    try:
        yield writer
    finally:
        await writer.aclose()


async def _holders(config: Any) -> list[Any]:
    """Who PostgreSQL says holds the lock (backend and mode), read from a session that holds
    nothing."""
    high, low = (VECTOR_REBUILD_LOCK_KEY >> 32) & 0xFFFFFFFF, VECTOR_REBUILD_LOCK_KEY & 0xFFFFFFFF
    async with lock_connection(config)() as probe:
        return await probe.fetch(_HELD, high, low)


async def _held_modes(config: Any) -> list[str]:
    return [row["mode"] for row in await _holders(config)]


@pytest.fixture
def command(monkeypatch: pytest.MonkeyPatch, config: Any) -> list[str]:
    """The command's steps, other than its lock, stood in for; what each saw of the lock is the
    list this returns, so a test can read it after the command ends."""
    seen: list[str] = []

    async def bindings(*_args: Any, **_kwargs: Any) -> Any:
        from dlightrag.engine.ai.settings import EmbeddingSettings

        return EmbeddingSettings(
            provider="voyage", model="new", api_key="k", dim=16, startup_probe=False
        )

    async def rebuild(*_args: Any, **_kwargs: Any) -> int:
        seen.extend(await _held_modes(config))
        return 0

    class _Held:
        async def memory_dimension(self) -> None:
            return None

        async def corpus(self) -> tuple[()]:
            return ()

    @asynccontextmanager
    async def held_embeddings(_config: Any) -> AsyncIterator[_Held]:
        yield _Held()

    monkeypatch.setattr(rebuild_vdb, "bindings_embedding", bindings)
    monkeypatch.setattr(rebuild_vdb, "run_rebuild", rebuild)
    monkeypatch.setattr(rebuild_vdb, "_held_embeddings", held_embeddings)
    return seen


async def test_a_running_writer_makes_the_rebuild_refuse_before_it_does_anything(
    config: Any, command: list[str]
) -> None:
    async with _writer(config), _writer(config):
        assert await _held_modes(config) == ["ShareLock", "ShareLock"]
        assert await writer_sessions(lock_connection(config)) == 2

        with pytest.raises(VectorRebuildLockHeldError):
            async with exclusive_rebuild(lock_connection(config)):
                pytest.fail("a rebuild ran beside a writer")
        args = rebuild_vdb.build_parser().parse_args(["--target", "all", "--yes"])
        with pytest.raises(SystemExit, match="docker compose stop dlightrag-api dlightrag-mcp"):
            await rebuild_vdb._run(config, args)

        # The refused command read no bindings and rebuilt nothing, and holds nothing now.
        assert command == []
        assert await _held_modes(config) == ["ShareLock", "ShareLock"]


async def test_a_check_runs_beside_writers_and_reports_them_without_taking_the_lock(
    config: Any, command: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    async with _writer(config):
        args = rebuild_vdb.build_parser().parse_args(["--target", "check"])

        assert await rebuild_vdb._run(config, args) == 0

        assert command == ["ShareLock"]
        assert "Writer sessions holding the vector-rebuild lock: 1" in capsys.readouterr().out


async def test_a_writer_that_stops_gives_the_lock_back(config: Any) -> None:
    async with _writer(config):
        assert await writer_sessions(lock_connection(config)) == 1

    assert await writer_sessions(lock_connection(config)) == 0
    async with exclusive_rebuild(lock_connection(config)):
        assert await _held_modes(config) == ["ExclusiveLock"]


async def test_a_writer_whose_connection_is_terminated_holds_the_lock_again(config: Any) -> None:
    async with _writer(config):
        (before,) = [row["pid"] for row in await _holders(config)]
        async with lock_connection(config)() as admin:
            assert await admin.fetchval("SELECT pg_terminate_backend($1)", before)

        async with asyncio.timeout(5):
            while (holders := await _holders(config)) == [] or holders[0]["pid"] == before:
                await asyncio.sleep(0.05)

        assert [row["mode"] for row in holders] == ["ShareLock"]
        # A rebuild is refused again, as it was before the connection was lost.
        with pytest.raises(VectorRebuildLockHeldError):
            async with exclusive_rebuild(lock_connection(config)):
                pytest.fail("a rebuild ran beside a writer")


async def test_a_running_rebuild_makes_a_writers_start_fail_after_the_bound(config: Any) -> None:
    async with exclusive_rebuild(lock_connection(config)):
        started = time.monotonic()
        with pytest.raises(ApplicationUnavailableError, match="did not start"):
            await WriterLock(lock_connection(config), wait_seconds=0.3, poll_seconds=0.05).start()

        assert time.monotonic() - started >= 0.3
        # The failed start left no session behind, so it holds nothing and the rebuild still does.
        assert await _held_modes(config) == ["ExclusiveLock"]


async def test_a_writer_that_starts_as_a_rebuild_ends_waits_it_out(config: Any) -> None:
    async def rebuild_for_a_moment() -> None:
        async with exclusive_rebuild(lock_connection(config)):
            await asyncio.sleep(0.2)

    rebuild = asyncio.create_task(rebuild_for_a_moment())
    while not await _held_modes(config):
        await asyncio.sleep(0.01)

    async with _writer(config, wait_seconds=5.0):
        assert await _held_modes(config) == ["ShareLock"]

    await rebuild


async def test_with_no_holder_the_rebuild_proceeds_holds_the_lock_and_gives_it_back(
    config: Any, command: list[str]
) -> None:
    args = rebuild_vdb.build_parser().parse_args(["--target", "all", "--yes"])

    assert await rebuild_vdb._run(config, args) == 0

    assert command == ["ExclusiveLock"]
    assert await _held_modes(config) == []
