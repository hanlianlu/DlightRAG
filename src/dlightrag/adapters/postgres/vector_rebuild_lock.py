# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The lock that keeps `dlightrag-rebuild-vdb` and a writer from running at once.

A rebuild re-embeds the corpus and rewrites the vectors and baselines it is compared with. A
writer that ingested or drained meanwhile would put vectors of the old embedding space into the
new one. So every writer process holds one session advisory lock *shared* on a connection of its
own for as long as it lives, and the rebuild takes the same lock *exclusively* for as long as it
runs: a rebuild is refused while any writer is up, and a writer that starts during a rebuild waits
a bounded time and then fails its start rather than write. PostgreSQL releases a session's locks
when its connection ends, so a crashed writer or rebuild cannot leave the lock held; a writer
whose connection ends takes the lock again on a new one.
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    asynccontextmanager,
    suppress,
)
from functools import partial
from typing import TYPE_CHECKING, Any

from dlightrag.adapters.postgres.core._locks import VECTOR_REBUILD_LOCK_KEY
from dlightrag.adapters.postgres.core._notifications import dedicated_connection
from dlightrag.adapters.postgres.core._pool import dedicated_connection_kwargs
from dlightrag.application.errors import ApplicationUnavailableError

if TYPE_CHECKING:
    from dlightrag.application.config.sections import DlightragConfig

logger = logging.getLogger(__name__)

#: How long a starting writer waits for a rebuild to finish before its start fails, and how often
#: it asks again meanwhile.
WRITER_LOCK_WAIT_SECONDS = 30.0
WRITER_LOCK_POLL_SECONDS = 1.0
#: The most a writer whose connection was lost waits between two tries to take the lock again.
WRITER_LOCK_BACKOFF_CAP_SECONDS = 30.0

type Connect = Callable[[], AbstractAsyncContextManager[Any]]

_TRY_SHARED = "SELECT pg_try_advisory_lock_shared($1)"
_TRY_EXCLUSIVE = "SELECT pg_try_advisory_lock($1)"
# pg_locks shows a bigint key as its two 32-bit halves (classid, objid) with objsubid 1.
_WRITER_SESSIONS = """
SELECT count(DISTINCT pid) FROM pg_locks
WHERE locktype = 'advisory' AND mode = 'ShareLock' AND granted AND objsubid = 1
  AND database = (SELECT oid FROM pg_database WHERE datname = current_database())
  AND classid = $1::oid AND objid = $2::oid
"""
_KEY_HALVES = ((VECTOR_REBUILD_LOCK_KEY >> 32) & 0xFFFFFFFF, VECTOR_REBUILD_LOCK_KEY & 0xFFFFFFFF)


class VectorRebuildLockHeldError(RuntimeError):
    """The lock is held: by a writer that is running, or by another rebuild."""


def lock_connection(config: DlightragConfig) -> Connect:
    """Open, per call, one connection outside the pool for the lock to live on."""
    return partial(dedicated_connection, dedicated_connection_kwargs(config))


class WriterLock:
    """A writer process's shared hold on the lock, for as long as it lives.

    A session lock ends with its connection. When the connection is lost (a database restart, a
    terminated backend) one background task opens another and takes the lock again, with a delay
    that doubles up to ``WRITER_LOCK_BACKOFF_CAP_SECONDS``, and keeps at it: a service that is
    already writing is never stopped for it, so what it can do is say so, at error level each time.
    """

    def __init__(
        self,
        connect: Connect,
        *,
        wait_seconds: float = WRITER_LOCK_WAIT_SECONDS,
        poll_seconds: float = WRITER_LOCK_POLL_SECONDS,
    ) -> None:
        self._connect = connect
        self._wait_seconds = wait_seconds
        self._poll_seconds = poll_seconds
        self._held: AsyncExitStack | None = None
        self._reacquiring: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Take the lock shared before this process writes anything, waiting up to
        ``wait_seconds`` for a rebuild that holds it; then the start fails."""
        deadline = time.monotonic() + self._wait_seconds
        waiting = False
        while (held := await self._attempt()) is None:
            if not waiting:
                waiting = True
                logger.warning(
                    "A vector rebuild holds the writer lock; waiting up to %.0f seconds for "
                    "it to finish before this service starts",
                    self._wait_seconds,
                )
            if time.monotonic() >= deadline:
                raise ApplicationUnavailableError(
                    f"A vector rebuild (dlightrag-rebuild-vdb) has held the writer lock "
                    f"for {self._wait_seconds:.0f} seconds, so this service did not start "
                    "rather than write beside it; start it again once the rebuild is done"
                )
            await asyncio.sleep(self._poll_seconds)
        self._held = held

    async def aclose(self) -> None:
        """Stop taking the lock again, then release it by closing its connection. Safe where the
        lock was never taken."""
        task, self._reacquiring = self._reacquiring, None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        held, self._held = self._held, None
        if held is not None:
            await held.aclose()

    async def _attempt(self) -> AsyncExitStack | None:
        """One connection of its own and one try at the lock on it: the stack that keeps the
        connection where the lock was taken, None (the connection closed) where it was not."""
        held = AsyncExitStack()
        try:
            conn = await held.enter_async_context(self._connect())
            if not await conn.fetchval(_TRY_SHARED, VECTOR_REBUILD_LOCK_KEY):
                await held.aclose()
                return None
            conn.add_termination_listener(self._lost)
            held.callback(conn.remove_termination_listener, self._lost)
            return held
        except BaseException:
            await held.aclose()
            raise

    def _lost(self, _connection: Any) -> None:
        """The connection ended: start the one task that takes the lock again."""
        logger.error(
            "The connection that holds this service's vector-rebuild lock ended; reconnecting "
            "to take it again, and until then a rebuild can run beside this service"
        )
        if self._reacquiring is None or self._reacquiring.done():
            self._reacquiring = asyncio.get_running_loop().create_task(
                self._reacquire(), name="dlightrag-vector-rebuild-lock"
            )

    async def _reacquire(self) -> None:
        delay = self._poll_seconds
        while True:
            try:
                held = await self._attempt()
            except Exception:
                logger.error(
                    "The vector-rebuild lock's connection could not be opened again; trying "
                    "again in %.0f seconds",
                    delay,
                    exc_info=True,
                )
            else:
                if held is not None:
                    lost, self._held = self._held, held
                    logger.warning("This service holds the vector-rebuild lock again")
                    if lost is not None:
                        await lost.aclose()
                    return
                logger.error(
                    "A vector rebuild started while this service was disconnected from the lock; "
                    "trying again in %.0f seconds until the lock can be shared",
                    delay,
                )
            await asyncio.sleep(delay)
            delay = min(delay * 2, WRITER_LOCK_BACKOFF_CAP_SECONDS)


@asynccontextmanager
async def exclusive_rebuild(connect: Connect) -> AsyncIterator[None]:
    """Hold the lock exclusively, on a connection of its own, while the block runs.

    Raises ``VectorRebuildLockHeldError`` at once if anything holds it, shared or exclusive.
    """
    async with connect() as conn:
        if not await conn.fetchval(_TRY_EXCLUSIVE, VECTOR_REBUILD_LOCK_KEY):
            raise VectorRebuildLockHeldError
        yield


async def writer_sessions(connect: Connect) -> int:
    """How many sessions hold the lock shared right now: information only, it takes nothing."""
    async with connect() as conn:
        return int(await conn.fetchval(_WRITER_SESSIONS, *_KEY_HALVES))


__all__ = [
    "WRITER_LOCK_BACKOFF_CAP_SECONDS",
    "WRITER_LOCK_POLL_SECONDS",
    "WRITER_LOCK_WAIT_SECONDS",
    "VectorRebuildLockHeldError",
    "WriterLock",
    "exclusive_rebuild",
    "lock_connection",
    "writer_sessions",
]
