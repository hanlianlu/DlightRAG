# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Model Bindings revisions and their head in PostgreSQL (ADR 0127, Decision 2).

A revision is a row that is written once and never changed, kept for good. The head is a
singleton row that names one of them and moves by compare-and-set, through the same store the
catalogue's head uses. A fresh deployment has no head row, and the first publication creates it.
A publication writes the revision, moves the head, and writes its audit row in one transaction,
under the lock the catalogue's publication takes too.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from dlightrag.adapters.postgres.core._channels import MODEL_BINDINGS_CHANNEL
from dlightrag.adapters.postgres.core._locks import MODEL_SEED_LOCK_KEY
from dlightrag.adapters.postgres.core._migrations import (
    ForeignKeyRequirement,
    Migration,
    TableRequirement,
    apply_migrations,
    verify_migrations,
)
from dlightrag.adapters.postgres.core._notifications import PGNotificationHub
from dlightrag.adapters.postgres.core._operations import ConnectionPool, PostgresOperationRunner
from dlightrag.adapters.postgres.model_configuration import (
    committed_catalogue_overlay,
    locked_connection_states,
    record_audit,
)
from dlightrag.adapters.postgres.revisioned_head import RevisionedHeadStore
from dlightrag.application.errors import ApplicationUnavailableError
from dlightrag.application.model_connections.audit import AuditEntry
from dlightrag.application.model_connections.bindings import (
    ModelBindings,
    ModelBindingsSchemaError,
)
from dlightrag.application.model_connections.bindings_store import (
    CommittedState,
    PublishedBindings,
    RevisionSummary,
)

logger = logging.getLogger(__name__)

MODEL_BINDINGS_MIGRATION_SCOPE = "model_bindings"
#: How long a writer waits for another's seed to finish, polling for the lock: a wait is not one
#: statement, so the pool's command timeout does not bound it.
SEED_LOCK_WAIT_SECONDS = 300.0
SEED_LOCK_POLL_SECONDS = 0.5

_CREATE_REVISIONS = """
CREATE TABLE IF NOT EXISTS dlightrag_model_bindings_revisions (
    revision        TEXT        NOT NULL,
    document        JSONB       NOT NULL,
    parent_revision TEXT,
    published_at    TIMESTAMPTZ NOT NULL,
    published_by    TEXT        NOT NULL,
    PRIMARY KEY (revision),
    CONSTRAINT dlightrag_model_bindings_revisions_revision_check
        CHECK (revision ~ '^sha256:[0-9a-f]{64}$'),
    CONSTRAINT dlightrag_model_bindings_revisions_document_check
        CHECK (jsonb_typeof(document) = 'object')
)
"""

# No payload column: the head names a revision, and the revision holds the document. A fresh
# deployment has no row until its first publication.
_CREATE_HEAD = """
CREATE TABLE IF NOT EXISTS dlightrag_model_bindings_head (
    singleton  BOOLEAN     NOT NULL DEFAULT TRUE,
    revision   TEXT        NOT NULL REFERENCES dlightrag_model_bindings_revisions (revision),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_by TEXT        NOT NULL,
    PRIMARY KEY (singleton),
    CONSTRAINT dlightrag_model_bindings_head_singleton_check CHECK (singleton)
)
"""

MODEL_BINDINGS_MIGRATIONS = (
    Migration(
        "baseline",
        "Create the Model Bindings revisions and their head",
        (_CREATE_REVISIONS, _CREATE_HEAD),
    ),
)

MODEL_BINDINGS_SCHEMA_TABLES = (
    TableRequirement(
        name="dlightrag_model_bindings_revisions",
        columns=("revision", "document", "parent_revision", "published_at", "published_by"),
        primary_key=("revision",),
        checks=(
            "dlightrag_model_bindings_revisions_revision_check",
            "dlightrag_model_bindings_revisions_document_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_model_bindings_head",
        columns=("singleton", "revision", "updated_at", "updated_by"),
        primary_key=("singleton",),
        foreign_keys=(
            ForeignKeyRequirement(
                columns=("revision",), references="dlightrag_model_bindings_revisions"
            ),
        ),
        checks=("dlightrag_model_bindings_head_singleton_check",),
    ),
)

_SELECT_HEAD = "SELECT revision FROM dlightrag_model_bindings_head WHERE singleton"

_COLUMNS = "revision, document::text AS document, parent_revision, published_at, published_by"

_SELECT_REVISION = f"SELECT {_COLUMNS} FROM dlightrag_model_bindings_revisions WHERE revision = $1"  # noqa: S608 - only the constant column list is spliced in

_SELECT_SUMMARIES = """
SELECT revision, parent_revision, published_at, published_by
FROM dlightrag_model_bindings_revisions
ORDER BY published_at DESC, revision
LIMIT $1
"""

_SELECT_DOCUMENT_TEXT = (
    "SELECT document::text FROM dlightrag_model_bindings_revisions WHERE revision = $1"
)

# A restore publishes a revision that already exists: it stays as it was written.
_INSERT_REVISION = """
INSERT INTO dlightrag_model_bindings_revisions
    (revision, document, parent_revision, published_at, published_by)
VALUES ($1, $2::jsonb, $3, $4, $5)
ON CONFLICT (revision) DO NOTHING
"""


class PGModelBindingsStore(PostgresOperationRunner):
    """The Model Bindings revisions, and the head that names the one in force."""

    def __init__(
        self,
        *,
        pool: ConnectionPool | None = None,
        notifications: PGNotificationHub | None = None,
    ) -> None:
        super().__init__(pool=pool, notifications=notifications)
        self._head = RevisionedHeadStore(
            table="dlightrag_model_bindings_head",
            channel=MODEL_BINDINGS_CHANNEL,
            listener_name="Model Bindings reload",
            pool=pool,
            notifications=notifications,
        )

    async def initialize(self, *, validate_only: bool) -> None:
        async def operation(conn: Any) -> None:
            await (verify_migrations if validate_only else apply_migrations)(
                conn,
                scope=MODEL_BINDINGS_MIGRATION_SCOPE,
                migrations=MODEL_BINDINGS_MIGRATIONS,
                tables=MODEL_BINDINGS_SCHEMA_TABLES,
                schema_error=ModelBindingsSchemaError,
            )

        await self._run(operation)

    async def head_revision(self) -> str | None:
        """The revision in force, or ``None`` where nothing was ever published."""
        head = await self._head.load()
        return None if head is None else head.revision

    async def revision(self, revision: str) -> PublishedBindings | None:
        async def operation(conn: Any) -> PublishedBindings | None:
            row = await conn.fetchrow(_SELECT_REVISION, revision)
            if row is None:
                return None
            return PublishedBindings(
                revision=row["revision"],
                document=ModelBindings.from_stored(row["revision"], row["document"]),
                parent_revision=row["parent_revision"],
                published_at=row["published_at"],
                published_by=row["published_by"],
            )

        return await self._run(operation)

    async def revisions(self, *, limit: int) -> tuple[RevisionSummary, ...]:
        """The newest revisions first."""

        async def operation(conn: Any) -> tuple[RevisionSummary, ...]:
            return tuple(
                RevisionSummary(
                    revision=row["revision"],
                    parent_revision=row["parent_revision"],
                    published_at=row["published_at"],
                    published_by=row["published_by"],
                )
                for row in await conn.fetch(_SELECT_SUMMARIES, limit)
            )

        return await self._run(operation)

    async def publish(
        self,
        *,
        expected_revision: str | None,
        document: ModelBindings,
        audit: AuditEntry,
        check_committed: Callable[[CommittedState], None],
    ) -> bool:
        """Publish ``document`` if the head is still at ``expected_revision`` (``None``: no head).

        ``check_committed`` judges the catalogue overlay and the Connections as committed, under
        the lock that a catalogue publication also takes; what it raises stops the publication.
        What is stored is read back and must be the revision written: PostgreSQL rewrites some
        numbers (``-0.0``, ``1e22``), and a revision that reads back as another is one no process
        could load once the head moves to it.
        """

        async def in_transaction(conn: Any) -> None:
            check_committed(
                CommittedState(
                    catalogue_overlay=await committed_catalogue_overlay(conn),
                    connection_states=await locked_connection_states(
                        conn, document.connection_ids()
                    ),
                )
            )
            await conn.execute(
                _INSERT_REVISION,
                document.revision,
                document.canonical_json(),
                expected_revision,
                audit.at,
                audit.actor,
            )
            ModelBindings.from_stored(
                document.revision, await conn.fetchval(_SELECT_DOCUMENT_TEXT, document.revision)
            )
            await record_audit(conn, audit)

        return await self._head.publish(
            expected_revision=expected_revision,
            revision=document.revision,
            actor=audit.actor,
            in_transaction=in_transaction,
        )

    async def exclusive_seed[T](self, apply: Callable[[], Awaitable[T]]) -> T:
        """Run ``apply`` while this session holds the seed's advisory lock, waiting up to
        ``SEED_LOCK_WAIT_SECONDS`` for another writer's. It is released when ``apply`` ends, and
        by PostgreSQL if the session does."""

        async def operation(conn: Any) -> T:
            deadline = time.monotonic() + SEED_LOCK_WAIT_SECONDS
            while not await conn.fetchval("SELECT pg_try_advisory_lock($1)", MODEL_SEED_LOCK_KEY):
                if time.monotonic() >= deadline:
                    raise ApplicationUnavailableError(
                        "Another writer has held the first-start seed lock for "
                        f"{SEED_LOCK_WAIT_SECONDS:.0f} seconds; find what it waits on, then restart"
                    )
                await asyncio.sleep(SEED_LOCK_POLL_SECONDS)
            try:
                return await apply()
            finally:
                try:
                    await conn.execute("SELECT pg_advisory_unlock($1)", MODEL_SEED_LOCK_KEY)
                except Exception:
                    # What was applied stands; closing the session releases the lock all the same.
                    logger.warning("The seed lock could not be released", exc_info=True)

        return await self._run_once(operation)

    async def start_listener(self, on_change: Callable[[], Awaitable[None]]) -> None:
        """Reload after every publication, and whenever the hub resynchronizes."""
        await self._head.start_listener(on_change)

    async def aclose(self) -> None:
        await self._head.aclose()


__all__ = [
    "MODEL_BINDINGS_MIGRATIONS",
    "MODEL_BINDINGS_MIGRATION_SCOPE",
    "MODEL_BINDINGS_SCHEMA_TABLES",
    "PGModelBindingsStore",
]
