# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Process-wide asyncpg connection pool for DlightRAG domain stores.

Independent from LightRAG's internal ClientManager pool to avoid contention
under concurrent ingestion/retrieval workloads.

Usage::

    from dlightrag.adapters.postgres.core._pool import pg_pool

    pool = await pg_pool.get()           # lazily creates the pool
    async with pool.acquire() as conn:
        await conn.execute(...)

    await pg_pool.close()                # call once at shutdown
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from typing import Any, TypeVar

import asyncpg

from dlightrag.adapters.postgres.core._connection import pg_connection_kwargs
from dlightrag.adapters.postgres.core._errors import is_postgres_unavailable
from dlightrag.adapters.postgres.core._notifications import (
    PGNotificationHub,
    dedicated_connection,
)
from dlightrag.adapters.postgres.core._retry import retry_transient
from dlightrag.adapters.postgres.core._session_settings import domain_pool_server_settings

logger = logging.getLogger(__name__)

T = TypeVar("T")


def dedicated_connection_kwargs(config: Any) -> dict[str, Any]:
    """What asyncpg connects with for a connection the process keeps outside the pool.

    The pool's session settings too: among them may be the idle-session timeout a deployment
    relaxes for DlightRAG, and no connection idles more than one that is only kept.
    """
    return {
        **pg_connection_kwargs(config.storage.postgres),
        "server_settings": domain_pool_server_settings(config),
    }


class PGPool:
    """Lazy-created asyncpg pool for DlightRAG domain stores."""

    def __init__(self) -> None:
        self._pool: asyncpg.Pool | None = None
        self._lock: asyncio.Lock | None = None
        self._config: Any = None
        self._notifications: PGNotificationHub | None = None

    @staticmethod
    def _binding_signature(config: Any) -> tuple[Any, ...]:
        """Connection-identity fields that must not change under one process."""
        return (
            config.storage.postgres.host,
            config.storage.postgres.port,
            config.storage.postgres.user,
            config.storage.postgres.database,
            config.deployment.service_role,
            config.storage.postgres.ssl_mode,
            tuple(sorted(domain_pool_server_settings(config).items())),
        )

    def bind(self, config: Any) -> None:
        """Bind the pool to an explicit config during Application startup.

        Prevents the domain pool from silently diverging from the process's
        service config -- notably the reader read-only invariant -- when a
        caller constructs a config without ``set_config()``. A second,
        connection-incompatible config in the same process fails fast.
        """
        if self._config is not None and self._binding_signature(
            self._config
        ) != self._binding_signature(config):
            raise RuntimeError(
                "DlightRAG domain pool is already bound to a different PostgreSQL "
                "endpoint/role; one process supports a single service config."
            )
        self._config = config

    def _active_config(self) -> Any:
        if self._config is not None:
            return self._config
        from dlightrag.application.config.loading import get_config

        return get_config()

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def get(self) -> asyncpg.Pool:
        """Return a shared pool, creating it on first call."""
        config = self._active_config()
        if self._pool is not None:
            return self._pool
        async with self._get_lock():
            if self._pool is not None:
                return self._pool

            postgres = config.storage.postgres
            min_size = postgres.pool_min_size
            max_size = postgres.pool_max_size
            pool_kwargs = pg_connection_kwargs(postgres)
            pool_kwargs["min_size"] = min_size
            pool_kwargs["max_size"] = max_size
            if postgres.statement_cache_size is not None:
                pool_kwargs["statement_cache_size"] = postgres.statement_cache_size
            if postgres.command_timeout is not None:
                pool_kwargs["command_timeout"] = postgres.command_timeout
            server_settings = domain_pool_server_settings(config)
            if server_settings:
                pool_kwargs["server_settings"] = server_settings
            pool = await asyncpg.create_pool(**pool_kwargs)
            self._pool = pool
            logger.info(
                "DlightRAG domain store pool created (min=%d, max=%d)",
                min_size,
                max_size,
            )
            return pool

    @property
    def notifications(self) -> PGNotificationHub:
        """The process's notification hub, on one connection of its own outside the pool."""
        if self._notifications is None:
            self._notifications = PGNotificationHub(connect=self._listener_connection)
        return self._notifications

    def _listener_connection(self) -> AbstractAsyncContextManager[Any]:
        return dedicated_connection(dedicated_connection_kwargs(self._active_config()))

    async def run(
        self,
        operation: Callable[[Any], Awaitable[T]],
    ) -> T:
        """Execute an operation through the shared pool with transient retry.

        Retries the *operation* on transient errors — never destroys the pool.
        asyncpg's built-in connection health checks handle bad connections;
        destroying the pool amplifies one transient failure into a cascading
        disruption for all concurrent callers.
        """
        config = self._active_config()
        postgres = config.storage.postgres
        attempts = postgres.connection_retries
        backoff = postgres.connection_retry_backoff
        backoff_max = max(backoff, postgres.connection_retry_backoff_max)

        async def attempt() -> T:
            pool = await self.get()
            async with pool.acquire(timeout=postgres.acquire_timeout) as conn:
                return await operation(conn)

        return await retry_transient(
            attempt,
            is_transient=is_postgres_unavailable,
            attempts=attempts,
            backoff=backoff,
            backoff_max=backoff_max,
            subject="DlightRAG domain store",
        )

    async def run_once(
        self,
        operation: Callable[[Any], Awaitable[T]],
    ) -> T:
        """Execute an operation once without replaying ambiguous outcomes.

        Use this for outcome-sensitive mutations whose transaction may have
        committed before a connection error reaches the client.
        """
        config = self._active_config()
        pool = await self.get()
        async with pool.acquire(timeout=config.storage.postgres.acquire_timeout) as conn:
            return await operation(conn)

    async def stream(
        self,
        operation: Callable[[Any], AsyncIterator[T]],
    ) -> AsyncIterator[T]:
        """Stream a read through one pooled connection without retry.

        The transaction wrapper exists because asyncpg server-side cursors
        require one; ordinary reads are unaffected.
        """
        config = self._active_config()
        pool = await self.get()
        async with pool.acquire(timeout=config.storage.postgres.acquire_timeout) as conn:
            async with conn.transaction():
                async for piece in operation(conn):
                    yield piece

    async def close(
        self,
        *,
        timeout: float | None = None,
    ) -> None:
        """Close the notification hub and the shared pool. Safe to call multiple times."""
        notifications, self._notifications = self._notifications, None
        if notifications is not None:
            await notifications.aclose()
        pool = self._pool
        if pool is None:
            self._config = None
            return
        try:
            if timeout is None:
                await pool.close()
            else:
                await asyncio.wait_for(pool.close(), timeout=timeout)
            logger.info("DlightRAG domain store pool closed")
        except TimeoutError:
            logger.error(
                "DlightRAG domain store pool close timed out after %.2fs; terminating", timeout
            )
            pool.terminate()
        except Exception:
            logger.warning("DlightRAG domain store pool close failed", exc_info=True)
        finally:
            self._pool = None
            self._config = None


pg_pool = PGPool()
