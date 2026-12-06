# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Stand-ins for the asyncpg pool a PostgreSQL store takes in its constructor, and for the server
the vector-rebuild lock keeps a connection to."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any


class FakeAcquire:
    """``async with pool.acquire() as conn`` yielding the one connection a test supplies."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    async def __aenter__(self) -> Any:
        return self._conn

    async def __aexit__(self, *_exc: object) -> None:
        return None


class FakePool:
    """A pool whose every ``acquire()`` hands out the same connection."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def acquire(self) -> FakeAcquire:
        return FakeAcquire(self._conn)


class RecordingConnection:
    """Records every read, so a refusal can show it reached no storage."""

    def __init__(self) -> None:
        self.fetches: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.fetches.append((query, args))
        return []


class FakeLockServer:
    """A PostgreSQL that answers the vector-rebuild lock's attempts and counts its sessions.

    ``answers`` is what each lock attempt returns, in order, the last one repeating; ``events`` is
    every connection opened (or refused) and closed and every statement run, in order, and
    ``seen`` waits for one to happen, so a test never has to guess how long a background task takes.
    """

    def __init__(self, answers: Sequence[bool] = (True,), *, sessions: int = 0) -> None:
        self.events: list[str] = []
        self.listeners: list[Any] = []
        self._answers = list(answers)
        self._sessions = sessions
        self._refusals = 0
        self._changed = asyncio.Event()

    def refuse(self, connections: int) -> None:
        """Refuse the next ``connections`` connections, as a database that is down does."""
        self._refusals = connections

    async def seen(self, event: str, count: int = 1) -> None:
        """Wait until ``event`` has happened ``count`` times."""
        async with asyncio.timeout(5):
            while self.events.count(event) < count:
                self._changed.clear()
                await self._changed.wait()

    def connect(self) -> AbstractAsyncContextManager[Any]:
        return self._connection()

    @asynccontextmanager
    async def _connection(self) -> AsyncIterator[Any]:
        if self._refusals:
            self._refusals -= 1
            self._record("refused")
            raise OSError("connection refused")
        self._record("open")
        try:
            yield _FakeLockConnection(self)
        finally:
            self._record("close")

    def attempt(self, statement: str) -> Any:
        if "pg_locks" in statement:
            self._record("count")
            return self._sessions
        self._record("shared" if "lock_shared" in statement else "exclusive")
        return self._answers.pop(0) if len(self._answers) > 1 else self._answers[0]

    def _record(self, event: str) -> None:
        self.events.append(event)
        self._changed.set()


class _FakeLockConnection:
    def __init__(self, server: FakeLockServer) -> None:
        self._server = server

    async def fetchval(self, statement: str, *_args: Any) -> Any:
        return self._server.attempt(statement)

    def add_termination_listener(self, listener: Any) -> None:
        self._server.listeners.append(listener)

    def remove_termination_listener(self, listener: Any) -> None:
        self._server.listeners.remove(listener)
