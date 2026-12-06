# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Model Connections in PostgreSQL, their secrets sealed, and the audit of every change to them.

One scope holds the Connections and the audit (ADR 0127, Decisions 1 and 6). A Connection's
envelope is bound to its ``connection_id`` and ``secret_version``, so every change to a secret
moves the version, and every change that is compared with what the administrator read is a
compare-and-set on it. Each change writes its audit row in its own transaction, and a change to a
secret wakes every process in the same one.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from typing import Any

from dlightrag.adapters.postgres.core._channels import MODEL_CONNECTIONS_CHANNEL
from dlightrag.adapters.postgres.core._locks import MODEL_CONFIGURATION_LOCK_KEY
from dlightrag.adapters.postgres.core._migrations import (
    Migration,
    TableRequirement,
    apply_migrations,
    verify_migrations,
)
from dlightrag.adapters.postgres.core._notifications import PGNotificationHub
from dlightrag.adapters.postgres.core._operations import ConnectionPool, PostgresOperationRunner
from dlightrag.adapters.postgres.model_configuration import head_calls_connection, record_audit
from dlightrag.application.model_connections.audit import AuditEntry
from dlightrag.application.model_connections.models import (
    ConnectionAccess,
    LastCheck,
    ModelConnectionInUseError,
    ModelConnectionsSchemaError,
    SealedModelConnection,
    StoredModelConnection,
)
from dlightrag.application.model_connections.secret import SealedSecret

MODEL_CONNECTIONS_MIGRATION_SCOPE = "model_connections"

_CREATE_MODEL_CONNECTIONS = """
CREATE TABLE IF NOT EXISTS dlightrag_model_connections (
    connection_id  UUID        NOT NULL,
    name           TEXT        NOT NULL,
    base_url       TEXT,
    key_id         TEXT,
    envelope       TEXT,
    secret_version BIGINT      NOT NULL DEFAULT 1,
    key_tag        TEXT,
    state          TEXT        NOT NULL DEFAULT 'active',
    last_check     JSONB,
    created_at     TIMESTAMPTZ NOT NULL,
    created_by     TEXT        NOT NULL,
    updated_at     TIMESTAMPTZ NOT NULL,
    updated_by     TEXT        NOT NULL,
    PRIMARY KEY (connection_id),
    CONSTRAINT dlightrag_model_connections_state_check
        CHECK (state IN ('active', 'retired', 'revoked')),
    CONSTRAINT dlightrag_model_connections_version_check CHECK (secret_version >= 1),
    -- The secret is one fact in three columns, and a revoked Connection has none.
    CONSTRAINT dlightrag_model_connections_secret_check CHECK (
        (envelope IS NULL) = (key_id IS NULL)
        AND (envelope IS NULL) = (key_tag IS NULL)
        AND (state <> 'revoked' OR envelope IS NULL)
        AND (state <> 'active' OR envelope IS NOT NULL)
    ),
    CONSTRAINT dlightrag_model_connections_key_tag_check
        CHECK (key_tag IS NULL OR key_tag ~ '^[0-9a-f]{6}$'),
    CONSTRAINT dlightrag_model_connections_last_check_check
        CHECK (last_check IS NULL OR jsonb_typeof(last_check) = 'object')
)
"""

# Who changed the deployment's model configuration, and when. It never holds a secret, a key tag
# or a response body.
_CREATE_MODEL_CONFIG_AUDIT = """
CREATE TABLE IF NOT EXISTS dlightrag_model_config_audit (
    audit_id       BIGINT      GENERATED ALWAYS AS IDENTITY,
    at             TIMESTAMPTZ NOT NULL,
    actor          TEXT        NOT NULL,
    action         TEXT        NOT NULL,
    subject        TEXT        NOT NULL,
    from_revision  TEXT,
    to_revision    TEXT,
    secret_version BIGINT,
    check_result   JSONB,
    PRIMARY KEY (audit_id)
)
"""

MODEL_CONNECTIONS_MIGRATIONS = (
    Migration(
        "baseline",
        "Create Model Connections and the audit of the model configuration",
        (_CREATE_MODEL_CONNECTIONS, _CREATE_MODEL_CONFIG_AUDIT),
    ),
)

MODEL_CONNECTIONS_SCHEMA_TABLES = (
    TableRequirement(
        name="dlightrag_model_connections",
        columns=(
            "connection_id",
            "name",
            "base_url",
            "key_id",
            "envelope",
            "secret_version",
            "key_tag",
            "state",
            "last_check",
            "created_at",
            "created_by",
            "updated_at",
            "updated_by",
        ),
        primary_key=("connection_id",),
        checks=(
            "dlightrag_model_connections_state_check",
            "dlightrag_model_connections_version_check",
            "dlightrag_model_connections_secret_check",
            "dlightrag_model_connections_key_tag_check",
            "dlightrag_model_connections_last_check_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_model_config_audit",
        columns=(
            "audit_id",
            "at",
            "actor",
            "action",
            "subject",
            "from_revision",
            "to_revision",
            "secret_version",
            "check_result",
        ),
        primary_key=("audit_id",),
    ),
)

# A Connection as it is shown: everything but its secret.
_COLUMNS = """connection_id, name, base_url, state, secret_version, key_tag,
    last_check::text AS last_check, created_at, created_by, updated_at, updated_by"""


def _selecting(tail: str) -> str:
    """A read of a Connection as it is shown."""
    return f"SELECT {_COLUMNS} FROM dlightrag_model_connections {tail}"  # noqa: S608 - only the constant column list is spliced in


def _returning(change: str) -> str:
    """A change that answers with the Connection as it is shown."""
    return f"{change}\nRETURNING {_COLUMNS}"  # noqa: S608 - only the constant column list is appended


_SELECT_ALL = _selecting("ORDER BY created_at, connection_id")

_SELECT_ONE = _selecting("WHERE connection_id = $1::uuid")

_SELECT_SEALED = """
SELECT connection_id, secret_version, key_id, envelope
FROM dlightrag_model_connections
WHERE connection_id = $1::uuid AND envelope IS NOT NULL
"""

# What a call needs and nothing it does not: the display fields (and so ``last_check``, which an
# older release may not parse) are left unread, and the version is the one of the envelope.
_SELECT_ACCESS = """
SELECT connection_id, base_url, state, secret_version, envelope
FROM dlightrag_model_connections
WHERE connection_id = ANY($1::uuid[])
"""

_INSERT = """
INSERT INTO dlightrag_model_connections (
    connection_id, name, base_url, key_id, envelope, secret_version, key_tag, state,
    created_at, created_by, updated_at, updated_by)
VALUES ($1::uuid, $2, $3, $4, $5, $6, $7, $8, $9, $10, $9, $10)
"""

_RENAME = _returning(
    """
UPDATE dlightrag_model_connections
SET name = $2, updated_at = $3, updated_by = $4
WHERE connection_id = $1::uuid
"""
)

_ROTATE = _returning(
    """
UPDATE dlightrag_model_connections
SET key_id = $3, envelope = $4, key_tag = $5, secret_version = secret_version + 1,
    last_check = NULL, updated_at = $6, updated_by = $7
WHERE connection_id = $1::uuid AND state = 'active' AND secret_version = $2
"""
)

_RETIRE = _returning(
    """
UPDATE dlightrag_model_connections
SET state = 'retired', updated_at = $2, updated_by = $3
WHERE connection_id = $1::uuid AND state = 'active'
"""
)

# The version moves on with the erasure, so a secret opened before it is never taken for current.
_REVOKE = _returning(
    """
UPDATE dlightrag_model_connections
SET state = 'revoked', key_id = NULL, envelope = NULL, key_tag = NULL,
    secret_version = secret_version + 1, last_check = NULL, updated_at = $3, updated_by = $4
WHERE connection_id = $1::uuid AND state IN ('active', 'retired') AND secret_version = $2
"""
)

# A check says nothing about who changed the Connection, so the times it shows stay as they were.
_RECORD_CHECK = _returning(
    """
UPDATE dlightrag_model_connections
SET last_check = $3::jsonb
WHERE connection_id = $1::uuid AND state = 'active' AND secret_version = $2
"""
)

_SELECT_SEALED_UNDER = """
SELECT connection_id, secret_version, key_id, envelope
FROM dlightrag_model_connections
WHERE key_id = ANY($1::text[]) AND envelope IS NOT NULL
  AND ($2::uuid IS NULL OR connection_id > $2::uuid)
ORDER BY connection_id
LIMIT $3
"""

# A re-seal changes no secret, so the version, the times and the check stay, and it loses to
# anything that replaced or erased the envelope after it was read.
_RESEAL = """
UPDATE dlightrag_model_connections
SET key_id = $4, envelope = $5
WHERE connection_id = $1::uuid AND secret_version = $2 AND envelope = $3
RETURNING 1
"""


def _stored(row: Any) -> StoredModelConnection:
    return StoredModelConnection(
        connection_id=str(row["connection_id"]),
        name=row["name"],
        base_url=row["base_url"],
        state=row["state"],
        secret_version=row["secret_version"],
        key_tag=row["key_tag"],
        last_check=None
        if row["last_check"] is None
        else LastCheck.model_validate_json(row["last_check"]),
        created_at=row["created_at"],
        created_by=row["created_by"],
        updated_at=row["updated_at"],
        updated_by=row["updated_by"],
    )


def _access(row: Any) -> ConnectionAccess:
    return ConnectionAccess(
        connection_id=str(row["connection_id"]),
        base_url=row["base_url"],
        state=row["state"],
        secret_version=row["secret_version"],
        envelope=row["envelope"],
    )


def _sealed(row: Any) -> SealedModelConnection:
    return SealedModelConnection(
        connection_id=str(row["connection_id"]),
        secret_version=row["secret_version"],
        key_id=row["key_id"],
        envelope=row["envelope"],
    )


class PGModelConnectionsStore(PostgresOperationRunner):
    """Model Connections and the audit of the model configuration, in one scope."""

    def __init__(
        self,
        *,
        pool: ConnectionPool | None = None,
        notifications: PGNotificationHub | None = None,
    ) -> None:
        super().__init__(pool=pool, notifications=notifications)

    async def initialize(self, *, validate_only: bool) -> None:
        async def operation(conn: Any) -> None:
            await (verify_migrations if validate_only else apply_migrations)(
                conn,
                scope=MODEL_CONNECTIONS_MIGRATION_SCOPE,
                migrations=MODEL_CONNECTIONS_MIGRATIONS,
                tables=MODEL_CONNECTIONS_SCHEMA_TABLES,
                schema_error=ModelConnectionsSchemaError,
            )

        await self._run(operation)

    async def connections(self) -> tuple[StoredModelConnection, ...]:
        async def operation(conn: Any) -> tuple[StoredModelConnection, ...]:
            return tuple(_stored(row) for row in await conn.fetch(_SELECT_ALL))

        return await self._run(operation)

    async def connection(self, connection_id: str) -> StoredModelConnection | None:
        async def operation(conn: Any) -> StoredModelConnection | None:
            row = await conn.fetchrow(_SELECT_ONE, connection_id)
            return None if row is None else _stored(row)

        return await self._run(operation)

    async def sealed(self, connection_id: str) -> SealedModelConnection | None:
        async def operation(conn: Any) -> SealedModelConnection | None:
            row = await conn.fetchrow(_SELECT_SEALED, connection_id)
            return None if row is None else _sealed(row)

        return await self._run(operation)

    async def access(self, connection_ids: Sequence[str]) -> Mapping[str, ConnectionAccess]:
        async def operation(conn: Any) -> Mapping[str, ConnectionAccess]:
            rows = await conn.fetch(_SELECT_ACCESS, list(connection_ids))
            return {str(row["connection_id"]): _access(row) for row in rows}

        return await self._run(operation)

    async def create(
        self, connection: StoredModelConnection, secret: SealedSecret, *, audit: AuditEntry
    ) -> None:
        async def operation(conn: Any) -> None:
            async with conn.transaction():
                await conn.execute(
                    _INSERT,
                    connection.connection_id,
                    connection.name,
                    connection.base_url,
                    secret.key_id,
                    secret.envelope,
                    connection.secret_version,
                    connection.key_tag,
                    connection.state,
                    connection.created_at,
                    connection.created_by,
                )
                await record_audit(conn, audit)
                await _notify(conn, connection.connection_id)

        await self._run_once(operation)

    async def rename(
        self, connection_id: str, *, name: str, actor: str, at: datetime, audit: AuditEntry
    ) -> StoredModelConnection | None:
        return await self._change(_RENAME, (connection_id, name, at, actor), audit, notify=True)

    async def rotate(
        self,
        connection_id: str,
        *,
        expected_version: int,
        secret: SealedSecret,
        key_tag: str,
        actor: str,
        at: datetime,
        audit: AuditEntry,
    ) -> StoredModelConnection | None:
        arguments = (
            connection_id,
            expected_version,
            secret.key_id,
            secret.envelope,
            key_tag,
            at,
            actor,
        )
        return await self._change(_ROTATE, arguments, audit, notify=True)

    async def retire(
        self, connection_id: str, *, actor: str, at: datetime, audit: AuditEntry
    ) -> StoredModelConnection | None:
        async def refuse_while_called(conn: Any) -> None:
            # Under the lock a publication takes, so one that names this Connection and this retire
            # are never both let through.
            await conn.execute("SELECT pg_advisory_xact_lock($1)", MODEL_CONFIGURATION_LOCK_KEY)
            if await head_calls_connection(conn, connection_id):
                raise ModelConnectionInUseError

        return await self._change(
            _RETIRE, (connection_id, at, actor), audit, notify=True, first=refuse_while_called
        )

    async def revoke(
        self,
        connection_id: str,
        *,
        expected_version: int,
        actor: str,
        at: datetime,
        audit: AuditEntry,
    ) -> StoredModelConnection | None:
        arguments = (connection_id, expected_version, at, actor)
        return await self._change(_REVOKE, arguments, audit, notify=True)

    async def record_check(
        self, connection_id: str, *, secret_version: int, check: LastCheck, audit: AuditEntry
    ) -> StoredModelConnection | None:
        arguments = (connection_id, secret_version, check.model_dump_json())
        return await self._change(_RECORD_CHECK, arguments, audit)

    async def start_listener(self, on_change: Callable[[], Awaitable[None]]) -> None:
        """Run ``on_change`` after every change to a Connection, and whenever the hub resynchronizes."""
        await self._listen(MODEL_CONNECTIONS_CHANNEL, on_change, name="Model Connections reload")

    async def aclose(self) -> None:
        await self._stop_listening()

    async def sealed_under(
        self, *, key_ids: Sequence[str], after: tuple[str, ...] | None, limit: int
    ) -> tuple[SealedModelConnection, ...]:
        cursor = None if after is None else after[0]

        async def operation(conn: Any) -> tuple[SealedModelConnection, ...]:
            rows = await conn.fetch(_SELECT_SEALED_UNDER, list(key_ids), cursor, limit)
            return tuple(_sealed(row) for row in rows)

        return await self._run(operation)

    async def reseal(self, record: SealedModelConnection, *, key_id: str, envelope: str) -> bool:
        async def operation(conn: Any) -> bool:
            return bool(
                await conn.fetchval(
                    _RESEAL,
                    record.connection_id,
                    record.secret_version,
                    record.envelope,
                    key_id,
                    envelope,
                )
            )

        return await self._run(operation)

    async def _change(
        self,
        statement: str,
        arguments: tuple[Any, ...],
        audit: AuditEntry,
        *,
        notify: bool = False,
        first: Callable[[Any], Awaitable[None]] | None = None,
    ) -> StoredModelConnection | None:
        """One change and its audit row, or nothing: ``None`` when no Connection matched. ``first``
        runs in the same transaction before the change, and what it raises stops it."""

        async def operation(conn: Any) -> StoredModelConnection | None:
            async with conn.transaction():
                if first is not None:
                    await first(conn)
                row = await conn.fetchrow(statement, *arguments)
                if row is None:
                    return None
                await record_audit(conn, audit)
                if notify:
                    await _notify(conn, str(row["connection_id"]))
                return _stored(row)

        return await self._run_once(operation)


async def _notify(conn: Any, connection_id: str) -> None:
    await conn.execute("SELECT pg_notify($1, $2)", MODEL_CONNECTIONS_CHANNEL, connection_id)


__all__ = [
    "MODEL_CONNECTIONS_MIGRATIONS",
    "MODEL_CONNECTIONS_MIGRATION_SCOPE",
    "MODEL_CONNECTIONS_SCHEMA_TABLES",
    "PGModelConnectionsStore",
]
