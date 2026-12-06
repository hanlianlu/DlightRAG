# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Singleton head row moved by compare-and-set, with NOTIFY wake on every move."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from dlightrag.adapters.postgres.core._locks import MODEL_CONFIGURATION_LOCK_KEY
from dlightrag.adapters.postgres.core._notifications import PGNotificationHub
from dlightrag.adapters.postgres.core._operations import ConnectionPool, PostgresOperationRunner
from dlightrag.adapters.postgres.core.identifiers import pg_identifier

_BOOTSTRAP_ACTOR = "system:bootstrap"


@dataclass(frozen=True, slots=True)
class StoredHead:
    """The head row: the active revision and, when the table has one, its payload as JSON text."""

    revision: str
    payload_json: str | None


class _StaleHead(Exception):
    """The head had moved past the expected revision; roll the publication back."""


class RevisionedHeadStore(PostgresOperationRunner):
    """One singleton row naming the active revision, moved only by compare-and-set.

    The table has ``singleton BOOLEAN PRIMARY KEY``, ``revision``, ``updated_at`` and
    ``updated_by``, plus a JSONB payload column when ``payload_column`` names one. The
    caller owns the table's migration.

    A publication runs in one transaction: it takes the model-configuration advisory
    lock, runs the caller's ``in_transaction`` statements, moves the head with
    ``UPDATE ... WHERE revision = expected``, and NOTIFYs the new revision on ``channel``.
    A stale publication changes nothing, including what ``in_transaction`` wrote. A head
    that has never been written is created by a publication that expects none.
    """

    def __init__(
        self,
        *,
        table: str,
        channel: str,
        listener_name: str,
        payload_column: str | None = None,
        pool: ConnectionPool | None = None,
        notifications: PGNotificationHub | None = None,
    ) -> None:
        super().__init__(pool=pool, notifications=notifications)
        self._channel = channel
        self._listener_name = listener_name
        table = pg_identifier(table)
        payload = pg_identifier(payload_column) if payload_column is not None else None
        self._has_payload = payload is not None
        self._seed_sql = (
            f"INSERT INTO {table} (singleton, revision, updated_by{f', {payload}' if payload else ''}) "  # noqa: S608 - validated identifiers
            f"VALUES (TRUE, $1, '{_BOOTSTRAP_ACTOR}'{', $2::jsonb' if payload else ''}) "
            "ON CONFLICT (singleton) DO NOTHING"
        )
        self._load_sql = (
            f"SELECT revision{f', {payload}::text AS payload' if payload else ''} "  # noqa: S608 - validated identifiers
            f"FROM {table} WHERE singleton = TRUE"
        )
        self._move_sql = (
            f"UPDATE {table} SET revision = $2, updated_at = NOW(), updated_by = $3"  # noqa: S608 - validated identifiers
            f"{f', {payload} = $4::jsonb' if payload else ''} "
            "WHERE singleton = TRUE AND revision = $1 RETURNING revision"
        )
        self._create_sql = (
            f"INSERT INTO {table} (singleton, revision, updated_by{f', {payload}' if payload else ''}) "  # noqa: S608 - validated identifiers
            f"VALUES (TRUE, $1, $2{', $3::jsonb' if payload else ''}) "
            "ON CONFLICT (singleton) DO NOTHING RETURNING revision"
        )

    async def seed(self, *, revision: str, payload_json: str | None = None) -> None:
        """Insert the head row if the table has none; an existing head is left alone."""
        args = (revision,) if payload_json is None else (revision, payload_json)
        await self._run(lambda conn: conn.execute(self._seed_sql, *args))

    async def load(self) -> StoredHead | None:
        """The head row, or ``None`` when no writer has seeded it yet."""

        async def operation(conn: Any) -> StoredHead | None:
            row = await conn.fetchrow(self._load_sql)
            if row is None:
                return None
            return StoredHead(
                revision=str(row["revision"]),
                payload_json=str(row["payload"]) if self._has_payload else None,
            )

        return await self._run(operation)

    async def publish(
        self,
        *,
        expected_revision: str | None,
        revision: str,
        actor: str,
        payload_json: str | None = None,
        in_transaction: Callable[[Any], Awaitable[None]] | None = None,
    ) -> bool:
        """Move the head to ``revision`` if it is still at ``expected_revision``.

        ``None`` expects a table that has no head yet, and creates it. ``in_transaction``
        receives the transaction's connection after the lock is held and before the head
        moves. Returns ``False``, with nothing written, when the head is no longer where the
        caller read it.
        """
        payload_args = () if payload_json is None else (payload_json,)
        if expected_revision is None:
            sql, args = self._create_sql, (revision, actor, *payload_args)
        else:
            sql, args = self._move_sql, (expected_revision, revision, actor, *payload_args)

        async def operation(conn: Any) -> bool:
            try:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT pg_advisory_xact_lock($1)", MODEL_CONFIGURATION_LOCK_KEY
                    )
                    if in_transaction is not None:
                        await in_transaction(conn)
                    if await conn.fetchrow(sql, *args) is None:
                        raise _StaleHead
                    await conn.execute("SELECT pg_notify($1, $2)", self._channel, revision)
            except _StaleHead:
                return False
            return True

        return await self._run_once(operation)

    async def start_listener(self, on_change: Callable[[], Awaitable[None]]) -> None:
        """Run ``on_change`` after every move, and whenever the hub resynchronizes."""
        await self._listen(self._channel, on_change, name=self._listener_name)

    async def aclose(self) -> None:
        await self._stop_listening()


__all__ = ["RevisionedHeadStore", "StoredHead"]
