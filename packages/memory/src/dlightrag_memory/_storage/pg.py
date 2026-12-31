# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""PostgreSQL adapter for the Memory facade.

Owns its own schema and namespace: the package never shares DlightRAG's
tables or migration ledger. Preferences and
experiences are read as a standing set; records of every kind are searched by
three legs behind the neutral ports, and each leg returns only records it has
evidence for:

- exact:  ``normalized_body`` equality (Python-side NFKC normalization) on a
  unique index: an owner holds one active record per normalized body
- sparse: pg_textsearch BM25 with the corpus-tuned k1/b over one stopword-aware
  config (``public.jiebacfg``, else ``english``); a fact must share a content
  word with the query. The extensions are created where the server allows and
  the leg serves whatever is installed, so their absence never blocks startup
- dense:  optional ``halfvec`` column + HNSW index when a TextEmbedder is bound;
  a fact must reach the embedder's calibrated relevance floor, and a query
  embedding that outlasts its deadline only skips this leg

Dense is opt-in: with the NullEmbedder, or an embedder without a relevance
floor, the adapter searches with exact + sparse only. It is also off while the
embedder has no space (``dim`` is 0) or its dimension is not the column's, which
is created once: the other legs serve alone until the embedder is back in it.
A row's fingerprint is the ``vector_space`` it was embedded in: the embedder's
model and dimension, and nothing of where it is served from. A fingerprint in any
other shape names no space this adapter knows, so its row is out of the dense leg until
the host that wrote it renames it with ``restate_fingerprints``. A changed space
(another model) leaves old rows out of the dense leg (exact and sparse still reach
them); rows are never re-embedded in bulk. A remember that restates an active record
gives it the current vector when the dense leg cannot read it: a row without a vector,
whatever fingerprint it claims, or a vector from a retired model. Undo copies
the restored record's vector and fingerprint from the row it restores inside
the settlement transaction, so a restored record is exactly as reachable by
the dense leg as the original was, without an embedding call.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Protocol, cast

import asyncpg  # pyright: ignore[reportMissingTypeStubs]

from dlightrag_memory._storage.pg_bm25 import (
    bm25_query_text,
    build_bm25_sql,
    ensure_bm25_indexes,
    install_text_search,
    served_bm25_languages,
)
from dlightrag_memory.errors import EmbeddingUnavailableError, MemoryWriteRejectedError
from dlightrag_memory.models import (
    MEMORY_KINDS,
    MEMORY_OPERATION_ACTIONS,
    MEMORY_ORIGIN_KINDS,
    STANDING_KINDS,
    MemoryKind,
    MemoryOperation,
    MemoryOperationAction,
    MemoryOperationOutcome,
    MemoryOperationReceipt,
    MemoryOriginKind,
    MemoryProvenance,
    MemoryRecord,
    MemoryRunChange,
    MemoryStatus,
)
from dlightrag_memory.normalize import normalized_body
from dlightrag_memory.ports import (
    BM25Languages,
    ChangingEmbedder,
    ChineseAndEnglish,
    NullEmbedder,
    SearchCandidate,
    TextEmbedder,
    Vector,
)
from dlightrag_memory.recall import recall_recency
from dlightrag_memory.store import (
    OperationGuard,
    operation_change_id,
    operation_fingerprint,
    operation_receipt,
    operation_record_id,
)

_logger = logging.getLogger(__name__)
# Recall waits this long for the query embedding before matching facts by words.
_QUERY_EMBEDDING_DEADLINE_SECONDS = 2.0
# Stored fingerprints one restating statement rewrites: a few thousand rows take seconds, since an
# HNSW entry is written for each.
_RESTATE_BATCH_ROWS = 2000
#: Default TTL for one owner's PostgreSQL profile-consolidation lease row.
DEFAULT_CONSOLIDATION_LEASE_SECONDS = 300.0
_DENSE_INDEX_NAME = "idx_dlightrag_memory_records_dense"
_DENSE_NEXT_INDEX_NAME = "idx_dlightrag_memory_records_dense_next"


class PGConnection(Protocol):
    """The duck-typed asyncpg surface the PostgreSQL adapter consumes."""

    async def fetch(self, query: str, *args: Any) -> list[Any]: ...

    async def fetchrow(self, query: str, *args: Any) -> Any: ...

    async def fetchval(self, query: str, *args: Any) -> Any: ...

    async def execute(self, query: str, *args: Any) -> Any: ...

    def transaction(self) -> Any: ...


class PGPool(Protocol):
    """A pool whose ``acquire()`` yields one connection context.

    Duck-typed: both a bound asyncpg pool and a lazy pool holder satisfy it.
    """

    def acquire(self) -> Any: ...


def _sql_values(values: tuple[str, ...]) -> str:
    """A check constraint's value list from a trusted closed tuple."""
    return ", ".join(f"'{value}'" for value in values)


_KIND_VALUES = _sql_values(MEMORY_KINDS)
_ORIGIN_VALUES = _sql_values(MEMORY_ORIGIN_KINDS)
_ACTION_VALUES = _sql_values(MEMORY_OPERATION_ACTIONS)

_RECORDS_TABLE = f"""
CREATE TABLE IF NOT EXISTS dlightrag_memory_records (
    owner_id             TEXT             NOT NULL,
    memory_id            UUID             NOT NULL,
    kind                 TEXT             NOT NULL,
    body                 TEXT             NOT NULL,
    normalized_body      TEXT             NOT NULL,
    origin_kind          TEXT             NOT NULL,
    origin_id            TEXT             NOT NULL,
    run_id               TEXT,
    session_id           TEXT,
    status               TEXT             NOT NULL,
    supersedes_id        UUID,
    embedding_fingerprint TEXT,
    bm25_language        TEXT             NOT NULL DEFAULT 'simple',
    created_at           TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
    updated_at           TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
    last_change_id       UUID,
    quote                TEXT,
    scope                TEXT,
    consolidated_at      TIMESTAMPTZ,
    PRIMARY KEY (owner_id, memory_id),
    CONSTRAINT dlightrag_memory_records_kind_check
        CHECK (kind IN ({_KIND_VALUES})),
    CONSTRAINT dlightrag_memory_records_origin_check
        CHECK (origin_kind IN ({_ORIGIN_VALUES})),
    CONSTRAINT dlightrag_memory_records_status_check
        CHECK (status IN ('active', 'superseded', 'forgotten')),
    CONSTRAINT dlightrag_memory_records_body_check
        CHECK (char_length(body) BETWEEN 1 AND 500)
)
"""  # interpolates only closed literal tuples

_OPERATIONS_TABLE = f"""
CREATE TABLE IF NOT EXISTS dlightrag_memory_operations (
    owner_id            TEXT        NOT NULL,
    change_id           UUID        NOT NULL,
    idempotency_key     TEXT        NOT NULL,
    request_fingerprint TEXT        NOT NULL,
    operation           TEXT        NOT NULL,
    outcome             TEXT        NOT NULL,
    mutation_scope      TEXT,
    receipt             JSONB       NOT NULL,
    before_records      JSONB       NOT NULL DEFAULT '[]'::jsonb,
    undone_by           UUID,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, change_id),
    UNIQUE (owner_id, idempotency_key),
    CONSTRAINT dlightrag_memory_operations_action_check
        CHECK (operation IN ({_ACTION_VALUES})),
    CONSTRAINT dlightrag_memory_operations_outcome_check
        CHECK (outcome IN ('changed', 'unchanged', 'conflict'))
)
"""  # interpolates only closed literal tuples

_RECORD_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_dlightrag_memory_records_recall "
    "ON dlightrag_memory_records (owner_id, status, updated_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_dlightrag_memory_records_list "
    "ON dlightrag_memory_records (owner_id, status, updated_at DESC, memory_id DESC)",
    # One active record per owner and normalized body: the database keeps the
    # invariant every remember, re-file and undo relies on.
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_dlightrag_memory_records_active_body "
    "ON dlightrag_memory_records (owner_id, normalized_body) WHERE status = 'active'",
    "CREATE INDEX IF NOT EXISTS idx_dlightrag_memory_records_purge "
    "ON dlightrag_memory_records (status, updated_at) "
    "WHERE status = 'superseded'",
    # Undo addressed by record resolves the change behind its current form.
    "CREATE INDEX IF NOT EXISTS idx_dlightrag_memory_records_last_change "
    "ON dlightrag_memory_records (owner_id, last_change_id)",
    # What one Run's writers left: only records a Run wrote carry the id, so the index holds those.
    "CREATE INDEX IF NOT EXISTS idx_dlightrag_memory_records_run "
    "ON dlightrag_memory_records (owner_id, run_id) WHERE run_id IS NOT NULL",
    # Unconsolidated active records for durable cross-process profile consolidation triggers.
    "CREATE INDEX IF NOT EXISTS idx_dlightrag_memory_records_unconsolidated "
    "ON dlightrag_memory_records (owner_id) "
    "WHERE status = 'active' AND consolidated_at IS NULL",
)

_RECORD_COLUMNS = """
owner_id, memory_id, kind, body, normalized_body, origin_kind, origin_id, run_id,
session_id, status, supersedes_id, embedding_fingerprint, created_at, updated_at, quote, scope
"""

_OPERATION_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_dlightrag_memory_operations_scope "
    "ON dlightrag_memory_operations (owner_id, mutation_scope, outcome)",
    "CREATE INDEX IF NOT EXISTS idx_dlightrag_memory_operations_retention "
    "ON dlightrag_memory_operations (created_at)",
)

_CONSOLIDATION_LEASES_TABLE = """
CREATE TABLE IF NOT EXISTS dlightrag_memory_consolidation_leases (
    owner_id         TEXT        PRIMARY KEY,
    holder           TEXT        NOT NULL,
    lease_expires_at TIMESTAMPTZ NOT NULL
)
"""


def _vector_text(vector: Vector) -> str:
    return "[" + ",".join(f"{float(value):g}" for value in vector) + "]"


def _in_scope(param: int) -> str:
    """The predicate that keeps a record with no scope, or one in the scopes bound at ``$param``.

    The parameter is a text array, or NULL for every scope: see ``_scope_param``.
    """
    return f"(${param}::text[] IS NULL OR scope IS NULL OR scope = ANY(${param}::text[]))"


def _scope_param(scopes: Collection[str] | None) -> list[str] | None:
    return None if scopes is None else sorted(set(scopes))


@dataclass(frozen=True, slots=True)
class _Embedded:
    """A vector, and the space the embedder was in when the call that made it started."""

    space: str
    vector: Vector


@dataclass(frozen=True, slots=True)
class EmbeddingRebuildStats:
    """Outcome of one offline Memory vector column migration and active-record backfill."""

    previous_dim: int | None
    current_dim: int
    embedding_fingerprint: str
    migrated: bool
    backfilled: int


class PostgresMemoryStore:
    """Owner-isolated Memory Records in one package-owned PostgreSQL schema."""

    def __init__(
        self,
        pool: PGPool | None = None,
        *,
        dsn: str | None = None,
        pool_factory: Callable[[], Awaitable[Any]] | None = None,
        embedder: TextEmbedder = NullEmbedder(),
        languages: BM25Languages = ChineseAndEnglish(),
    ) -> None:
        if pool is None and not dsn and pool_factory is None:
            raise ValueError("PostgresMemoryStore needs a pool, a dsn, or a pool factory")
        self._dsn = dsn
        self._pool = pool
        self._pool_factory = pool_factory
        self._owned_pool: Any = None
        self._pool_lock = asyncio.Lock()
        self._embedder = embedder
        self._languages = languages
        # The dimension of the column the dense leg lives in, once the schema says: it is created
        # once, and ``None`` where there is none.
        self._column_dim: int | None = None
        # Set where restating the stored fingerprints failed: rows still in the old shape are not
        # in the embedder's space, so the dense leg stays off until a start restates them.
        self._dense_suspended = False
        # A writer sets the schema up; a reader only follows it.
        self._writer = False
        self._following: set[asyncio.Task[None]] = set()
        self._follow_lock = asyncio.Lock()
        self._bm25_languages: frozenset[str] = frozenset()
        self._iterative_scan_supported: bool | None = None
        self._initialized = False
        if isinstance(embedder, ChangingEmbedder):
            embedder.on_change(self._embedder_changed)

    async def aclose(self) -> None:
        """Close the adapter-owned pool; safe to call more than once."""
        for task in tuple(self._following):
            task.cancel()
        owned = self._owned_pool
        self._owned_pool = None
        if owned is not None:
            await owned.close()

    async def _acquire_context(self) -> Any:
        """Return one pool acquire context, creating an owned pool when needed."""
        pool = self._pool
        if pool is None:
            async with self._pool_lock:
                pool = self._pool
                if pool is None:
                    if self._pool_factory is not None:
                        pool = await self._pool_factory()
                    else:
                        if self._owned_pool is None:
                            asyncpg_mod: Any = asyncpg
                            self._owned_pool = await asyncpg_mod.create_pool(self._dsn)
                        pool = self._owned_pool
                    self._pool = pool
        return pool.acquire()

    async def initialize(self) -> None:
        async def operation(conn: PGConnection) -> None:
            # Writers that start together set up the schema one at a time: the
            # later one finds every table and index in place and changes
            # nothing. Each statement still commits alone, so setup never holds
            # a table lock that a concurrent remember could deadlock against.
            await conn.execute(_LOCK_SCHEMA)
            try:
                await conn.execute(_RECORDS_TABLE)
                await conn.execute(_ALTER_CONSOLIDATED_AT)
                await conn.execute(_OPERATIONS_TABLE)
                await conn.execute(_CONSOLIDATION_LEASES_TABLE)
                for statement in (*_RECORD_INDEXES, *_OPERATION_INDEXES):
                    await conn.execute(statement)
                await install_text_search(conn)
                await ensure_bm25_indexes(conn, self._languages.text_configs)
                if (dim := int(self._embedder.dim)) > 0:
                    await _create_dense_schema(conn, dim)
                elif await embedding_column_dim(conn) is not None:
                    await _ensure_dense_index(conn)
            finally:
                await conn.execute(_UNLOCK_SCHEMA)

        self._writer = True
        acquire = await self._acquire_context()
        async with acquire as conn:
            await operation(conn)
        await self.verify()

    async def restate_fingerprints(
        self, rule: Callable[[str, int], str | None], *, batch_rows: int = _RESTATE_BATCH_ROWS
    ) -> None:
        """Rename the fingerprints of stored vectors that a host stamped in a shape of its own.

        ``rule`` is given each distinct fingerprint a stored vector carries, and the dimension of
        the vector column, which every vector in it has; it answers the ``vector_space`` that
        fingerprint names, or ``None`` to leave it. Rows are rewritten in primary-key batches, one
        statement each, outside the schema lock, so a rule that is idempotent makes this so.

        A writer runs it once after ``initialize``. It never takes the process down: where it
        fails, the dense leg is off until the next start, which is all that rows still in the old
        shape cost, since their words still find them.
        """
        try:
            acquire = await self._acquire_context()
            async with acquire as conn:
                if (dim := await embedding_column_dim(conn)) is None:
                    return
                for row in await conn.fetch(_DISTINCT_FINGERPRINTS):
                    stored = str(row["embedding_fingerprint"])
                    restated = rule(stored, dim)
                    if restated is not None and restated != stored:
                        await _restate_in_batches(conn, stored, restated, batch_rows)
        except Exception:
            self._dense_suspended = True
            _logger.warning(
                "Memory could not restate its stored embedding fingerprints; recall matches "
                "records by their words until a start restates them",
                exc_info=True,
            )

    def _embedder_changed(self) -> None:
        """The embedder's space moved or appeared: follow it, off the caller's path."""
        if not self._initialized:
            return
        task = asyncio.get_running_loop().create_task(self._follow_embedder())
        self._following.add(task)
        task.add_done_callback(self._following.discard)

    async def _follow_embedder(self) -> None:
        """A writer creates the vector column once the embedder has a dimension and the schema
        has none, so a head published after the start turns the dense leg on without a restart;
        every process then reads the column's dimension again."""
        async with self._follow_lock:
            try:
                acquire = await self._acquire_context()
                async with acquire as conn:
                    dim = int(self._embedder.dim)
                    if self._writer and dim > 0 and await embedding_column_dim(conn) is None:
                        await conn.execute(_LOCK_SCHEMA)
                        try:
                            await _create_dense_schema(conn, dim)
                        finally:
                            await conn.execute(_UNLOCK_SCHEMA)
                    self._column_dim = await embedding_column_dim(conn)
            except Exception:
                _logger.warning("Memory could not follow its embedder's space", exc_info=True)

    async def verify(self) -> None:
        """Validate the writer's schema and load search-index facts, no DDL."""

        async def operation(conn: PGConnection) -> None:
            expected_tables = [
                "dlightrag_memory_records",
                "dlightrag_memory_operations",
                "dlightrag_memory_consolidation_leases",
            ]
            rows = await conn.fetch(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = current_schema() AND table_name = ANY($1::text[])",
                expected_tables,
            )
            found = {str(row["table_name"]) for row in rows}
            missing = set(expected_tables) - found
            if missing:
                raise RuntimeError(
                    f"Memory schema is missing {', '.join(sorted(missing))}; "
                    "initialize it on the writer first"
                )
            columns = await conn.fetch(
                "SELECT table_name, column_name FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = ANY($1::text[])",
                expected_tables,
            )
            by_table: dict[str, set[str]] = {}
            for row in columns:
                by_table.setdefault(str(row["table_name"]), set()).add(str(row["column_name"]))
            required = {
                "dlightrag_memory_records": {
                    "origin_kind",
                    "origin_id",
                    "normalized_body",
                    "bm25_language",
                    "last_change_id",
                    "quote",
                    "scope",
                    "consolidated_at",
                },
                "dlightrag_memory_operations": {
                    "change_id",
                    "request_fingerprint",
                    "receipt",
                    "before_records",
                    "undone_by",
                },
                "dlightrag_memory_consolidation_leases": {
                    "owner_id",
                    "holder",
                    "lease_expires_at",
                },
            }
            for table, names in required.items():
                missing_columns = names - by_table.get(table, set())
                if missing_columns:
                    raise RuntimeError(f"{table} is missing {', '.join(sorted(missing_columns))}")
            self._bm25_languages = await served_bm25_languages(
                conn, self._languages.text_configs.keys()
            )
            self._column_dim = await embedding_column_dim(conn)
            dim = int(self._embedder.dim)
            if dim > 0 and self._column_dim is not None and dim != self._column_dim:
                _logger.warning(
                    "Memory's vector column holds %d dimensions and the embedding has %d: "
                    "recall matches records by their words until they agree",
                    self._column_dim,
                    dim,
                )

        acquire = await self._acquire_context()
        async with acquire as conn:
            await operation(conn)
        self._initialized = True

    @property
    def _dense(self) -> bool:
        """Whether the dense leg reads and writes now: the embedder has a space, and it has the
        dimension of the column. A head that is not there, or that moved to another dimension,
        only takes this leg away."""
        return (
            not self._dense_suspended
            and self._column_dim is not None
            and int(self._embedder.dim) == self._column_dim
        )

    def _stores_vectors(self) -> bool:
        """Whether the schema has the vector column: a restored record copies its vector from the
        record it restores, whether or not an embedder is there to make new ones."""
        return self._column_dim is not None

    async def apply_operation(
        self,
        operation: MemoryOperation,
        *,
        guard: OperationGuard | None = None,
    ) -> MemoryOperationReceipt:
        """Atomically settle one operation, its receipt, journal, and mutation cap."""
        change_id = operation_change_id(operation)
        change_uuid = _uuid(change_id, label="change_id")
        fingerprint = operation_fingerprint(operation)
        needs_embedding = operation.action in ("remember", "fuse") and self._dense

        if needs_embedding:
            # Check for an already-settled replay before calling the embedder so
            # idempotent retries return their journaled receipt immediately even
            # during an embedding outage (and without holding a DB connection
            # open across HTTP).
            async def check_replay(conn: PGConnection) -> MemoryOperationReceipt | None:
                replay = await conn.fetchrow(_SELECT_OPERATION, operation.owner_id, change_uuid)
                if replay is None:
                    return None
                if guard is not None:
                    async with conn.transaction():
                        await conn.fetchval(_LOCK_OWNER, operation.owner_id)
                        await guard(conn)
                if str(replay["request_fingerprint"]) != fingerprint:
                    raise MemoryWriteRejectedError(
                        "Memory idempotency key was reused with different input."
                    )
                return _receipt_row(replay)

            replayed = await self._read(check_replay)
            if replayed is not None:
                return replayed

        embedding = await self._embedding(operation.body.strip()) if needs_embedding else None

        async def settle(conn: PGConnection) -> MemoryOperationReceipt:
            async with conn.transaction():
                await conn.fetchval(_LOCK_OWNER, operation.owner_id)
                if guard is not None:
                    await guard(conn)
                replay = await conn.fetchrow(_SELECT_OPERATION, operation.owner_id, change_uuid)
                if replay is not None:
                    if str(replay["request_fingerprint"]) != fingerprint:
                        raise MemoryWriteRejectedError(
                            "Memory idempotency key was reused with different input."
                        )
                    return _receipt_row(replay)

                if operation.action == "remember":
                    receipt, before = await self._settle_remember(
                        conn,
                        operation=operation,
                        change_id=change_id,
                        embedding=embedding,
                    )
                elif operation.action == "forget":
                    receipt, before = await self._settle_forget(
                        conn, operation=operation, change_id=change_id
                    )
                elif operation.action == "fuse":
                    receipt, before = await self._settle_fuse(
                        conn,
                        operation=operation,
                        change_id=change_id,
                        embedding=embedding,
                    )
                else:
                    receipt, before = await self._settle_undo(
                        conn, operation=operation, change_id=change_id
                    )

                if receipt.changed and operation.mutation_scope is not None:
                    used = int(
                        await conn.fetchval(
                            _COUNT_SCOPE_MUTATIONS,
                            operation.owner_id,
                            operation.mutation_scope,
                        )
                        or 0
                    )
                    if used >= int(operation.mutation_limit or 0):
                        raise MemoryWriteRejectedError(
                            "This writer reached its Memory mutation limit."
                        )

                await conn.execute(
                    _INSERT_OPERATION,
                    operation.owner_id,
                    _uuid(change_id, label="change_id"),
                    operation.idempotency_key,
                    fingerprint,
                    receipt.action,
                    receipt.outcome,
                    operation.mutation_scope,
                    json.dumps(_receipt_json(receipt), ensure_ascii=False),
                    json.dumps([_record_json(record) for record in before], ensure_ascii=False),
                    receipt.created_at,
                )
                if receipt.action == "undo" and receipt.changed and receipt.target_change_id:
                    await conn.execute(
                        _MARK_OPERATION_UNDONE,
                        operation.owner_id,
                        _uuid(receipt.target_change_id, label="target_change_id"),
                        _uuid(change_id, label="change_id"),
                    )
                return receipt

        return await self._write(settle)

    async def _settle_remember(
        self,
        conn: PGConnection,
        *,
        operation: MemoryOperation,
        change_id: str,
        embedding: _Embedded | None,
    ) -> tuple[MemoryOperationReceipt, tuple[MemoryRecord, ...]]:
        now = datetime.now(UTC)
        body = operation.body.strip()
        duplicate_row = await conn.fetchrow(
            _SELECT_ACTIVE_NORMALIZED_FOR_UPDATE,
            operation.owner_id,
            normalized_body(body),
        )
        supersedes_id = operation.supersedes_id
        if duplicate_row is not None and _row(duplicate_row).kind != (operation.kind or "fact"):
            # The same words as another kind re-file the record: kind decides
            # whether it stands in every answer or needs evidence to be recalled.
            duplicate = _row(duplicate_row)
            if supersedes_id and duplicate.memory_id != supersedes_id:
                return (
                    operation_receipt(operation, change_id, "conflict", body=body, now=now),
                    (),
                )
            supersedes_id = duplicate.memory_id
        elif duplicate_row is not None:
            duplicate = _row(duplicate_row)
            outcome = (
                "conflict"
                if operation.supersedes_id and duplicate.memory_id != operation.supersedes_id
                else "unchanged"
            )
            if outcome == "unchanged" and embedding is not None:
                # The restatement's vector embeds the same normalized fact, so a
                # record the dense leg cannot read heals without an extra call.
                await conn.execute(
                    _REFRESH_UNREADABLE_EMBEDDING,
                    operation.owner_id,
                    _uuid(duplicate.memory_id, label="memory_id"),
                    embedding.space,
                    _vector_text(embedding.vector),
                )
            return (
                operation_receipt(
                    operation,
                    change_id,
                    outcome,
                    memory_ids=(duplicate.memory_id,),
                    kind=duplicate.kind,
                    body=duplicate.body,
                    now=now,
                ),
                (),
            )

        before: tuple[MemoryRecord, ...] = ()
        scope = operation.scope
        quote = operation.quote
        if supersedes_id:
            old_row = await conn.fetchrow(
                _SELECT_ONE_FOR_UPDATE,
                operation.owner_id,
                _uuid(supersedes_id, label="supersedes_id"),
            )
            if old_row is None or str(old_row["status"]) != "active":
                return (
                    operation_receipt(operation, change_id, "conflict", body=body, now=now),
                    (),
                )
            old = _row(old_row)
            before = (old,)
            # A correction is the same statement in better words, so it holds where it held and
            # preserves the owner's verified quote unless this update supplies a newer one.
            scope = old.scope
            if quote is None:
                quote = old.quote
            await conn.execute(
                _MARK_SUPERSEDED,
                operation.owner_id,
                _uuid(supersedes_id, label="supersedes_id"),
            )

        memory_id = operation_record_id(operation.owner_id, change_id)
        record = MemoryRecord(
            owner_id=operation.owner_id,
            memory_id=memory_id,
            kind=operation.kind or "fact",
            body=body,
            provenance=operation.provenance,
            status="active",
            supersedes_id=supersedes_id,
            created_at=now,
            updated_at=now,
            quote=quote,
            scope=scope,
        )
        await _insert_record(
            conn,
            record=record,
            embedding=embedding,
            change_id=change_id,
            language_of=self._languages.language_of,
        )
        return (
            operation_receipt(
                operation,
                change_id,
                "changed",
                memory_ids=(memory_id,),
                kind=record.kind,
                body=record.body,
                supersedes_id=supersedes_id,
                now=now,
            ),
            before,
        )

    async def _settle_forget(
        self,
        conn: PGConnection,
        *,
        operation: MemoryOperation,
        change_id: str,
    ) -> tuple[MemoryOperationReceipt, tuple[MemoryRecord, ...]]:
        now = datetime.now(UTC)
        if operation.memory_id:
            rows = await conn.fetch(
                _SELECT_ACTIVE_ID_FOR_UPDATE,
                operation.owner_id,
                _uuid(operation.memory_id, label="memory_id"),
            )
        else:
            rows = await conn.fetch(
                _SELECT_ACTIVE_NORMALIZED_FOR_UPDATE,
                operation.owner_id,
                normalized_body(operation.body),
            )
        matches = tuple(_row(row) for row in rows)
        if not matches:
            return (operation_receipt(operation, change_id, "unchanged", now=now), ())
        ids = [_uuid(record.memory_id, label="memory_id") for record in matches]
        await conn.execute(_MARK_FORGOTTEN_IDS, operation.owner_id, ids)
        first = matches[0]
        return (
            operation_receipt(
                operation,
                change_id,
                "changed",
                memory_ids=tuple(record.memory_id for record in matches),
                kind=first.kind,
                body=first.body,
                now=now,
            ),
            matches,
        )

    async def _settle_undo(
        self,
        conn: PGConnection,
        *,
        operation: MemoryOperation,
        change_id: str,
    ) -> tuple[MemoryOperationReceipt, tuple[MemoryRecord, ...]]:
        now = datetime.now(UTC)
        target_id = operation.target_change_id or ""
        if not target_id:
            # A caller holding a record rather than a change: the change to
            # compensate is the one behind the record's current active form.
            resolved = await _active_record_change(conn, operation)
            if resolved is None:
                return (operation_receipt(operation, change_id, "conflict", now=now), ())
            target_id = resolved
        target = await conn.fetchrow(
            _SELECT_OPERATION_FOR_UPDATE,
            operation.owner_id,
            _uuid(target_id, label="target_change_id"),
        )
        if target is None or target["undone_by"] is not None:
            return (
                operation_receipt(
                    operation,
                    change_id,
                    "conflict",
                    target_change_id=target_id,
                    now=now,
                ),
                (),
            )
        target_receipt = _receipt_row(target)
        before = _records_json(target["before_records"])
        if not target_receipt.changed or target_receipt.action == "undo":
            return (
                operation_receipt(
                    operation,
                    change_id,
                    "conflict",
                    target_change_id=target_id,
                    now=now,
                ),
                (),
            )

        if target_receipt.action == "fuse":
            return await self._undo_fuse(
                conn,
                operation=operation,
                change_id=change_id,
                target_id=target_id,
                target_receipt=target_receipt,
                before=before,
                now=now,
            )

        if target_receipt.action == "remember":
            current_id = target_receipt.memory_id or ""
            current_row = await conn.fetchrow(
                _SELECT_ONE_FOR_UPDATE,
                operation.owner_id,
                _uuid(current_id, label="memory_id"),
            )
            if current_row is None or str(current_row["status"]) != "active":
                return (
                    operation_receipt(
                        operation,
                        change_id,
                        "conflict",
                        target_change_id=target_id,
                        now=now,
                    ),
                    (),
                )
            current = _row(current_row)
            if target_receipt.supersedes_id and before:
                if await _restores_an_active_body(
                    conn, operation.owner_id, before, replacing=current.memory_id
                ):
                    return (
                        operation_receipt(
                            operation,
                            change_id,
                            "conflict",
                            target_change_id=target_id,
                            now=now,
                        ),
                        (),
                    )
                await conn.execute(
                    _MARK_SUPERSEDED,
                    operation.owner_id,
                    _uuid(current_id, label="memory_id"),
                )
                restored_id = operation_record_id(operation.owner_id, change_id)
                restored = replace(
                    before[0],
                    memory_id=restored_id,
                    provenance=operation.provenance,
                    status="active",
                    supersedes_id=current_id,
                    created_at=now,
                    updated_at=now,
                )
                await self._insert_restored(
                    conn,
                    operation=operation,
                    change_id=change_id,
                    restorations=((restored, before[0].memory_id),),
                    now=now,
                )
                return (
                    operation_receipt(
                        operation,
                        change_id,
                        "changed",
                        memory_ids=(restored_id,),
                        kind=restored.kind,
                        body=restored.body,
                        supersedes_id=current_id,
                        target_change_id=target_id,
                        now=now,
                    ),
                    (current,),
                )
            await conn.execute(
                _MARK_FORGOTTEN_IDS,
                operation.owner_id,
                [_uuid(current_id, label="memory_id")],
            )
            return (
                operation_receipt(
                    operation,
                    change_id,
                    "changed",
                    memory_ids=(current_id,),
                    kind=current.kind,
                    body=current.body,
                    target_change_id=target_id,
                    now=now,
                ),
                (current,),
            )

        # Forget target: preflight the full batch set-wise before mutating
        # anything. The persisted journal must be well formed (nonempty, every
        # before record belongs to this owner, memory ids are unique and, in
        # order, exactly the target receipt's memory_ids), every target id
        # must still exist for this owner as a forgotten row, and no active
        # record may share a restored normalized body.
        if (
            not before
            or any(old.owner_id != operation.owner_id for old in before)
            or len({old.memory_id for old in before}) != len(before)
            or tuple(old.memory_id for old in before) != target_receipt.memory_ids
        ):
            return (
                operation_receipt(
                    operation,
                    change_id,
                    "conflict",
                    target_change_id=target_id,
                    now=now,
                ),
                (),
            )
        target_ids = [_uuid(old.memory_id, label="memory_id") for old in before]
        current_rows = await conn.fetch(_SELECT_IDS_FOR_UPDATE, operation.owner_id, target_ids)
        current_by_id = {str(row["memory_id"]): row for row in current_rows}
        if any(
            current_by_id.get(old.memory_id) is None
            or str(current_by_id[old.memory_id]["status"]) != "forgotten"
            for old in before
        ):
            return (
                operation_receipt(
                    operation,
                    change_id,
                    "conflict",
                    target_change_id=target_id,
                    now=now,
                ),
                (),
            )
        if await _restores_an_active_body(conn, operation.owner_id, before):
            return (
                operation_receipt(
                    operation,
                    change_id,
                    "conflict",
                    target_change_id=target_id,
                    now=now,
                ),
                (),
            )

        restored_records: list[MemoryRecord] = []
        for index, old in enumerate(before):
            restored_records.append(
                replace(
                    old,
                    memory_id=operation_record_id(operation.owner_id, change_id, index=index),
                    provenance=operation.provenance,
                    status="active",
                    supersedes_id=old.memory_id,
                    created_at=now,
                    updated_at=now,
                )
            )
        await self._insert_restored(
            conn,
            operation=operation,
            change_id=change_id,
            restorations=tuple(
                (record, old.memory_id)
                for record, old in zip(restored_records, before, strict=True)
            ),
            now=now,
        )
        first = restored_records[0] if restored_records else None
        return (
            operation_receipt(
                operation,
                change_id,
                "changed",
                memory_ids=tuple(record.memory_id for record in restored_records),
                kind=None if first is None else first.kind,
                body="" if first is None else first.body,
                target_change_id=target_id,
                now=now,
            ),
            before,
        )

    async def _settle_fuse(
        self,
        conn: PGConnection,
        *,
        operation: MemoryOperation,
        change_id: str,
        embedding: _Embedded | None,
    ) -> tuple[MemoryOperationReceipt, tuple[MemoryRecord, ...]]:
        """Replace several active records with one, atomically.

        The text is the caller's: a pass's model or an owner worded it, and the
        store only settles it. A set that is not entirely active is a conflict
        rather than a partial merge, because a merge that silently drops a
        source is how a memory disappears without anyone asking.
        """
        now = datetime.now(UTC)
        body = operation.body.strip()
        source_ids = operation.source_ids
        rows = await conn.fetch(
            _SELECT_IDS_FOR_UPDATE,
            operation.owner_id,
            [_uuid(source_id, label="memory_id") for source_id in source_ids],
        )
        by_id = {str(row["memory_id"]): _row(row) for row in rows}
        sources = tuple(by_id.get(source_id) for source_id in source_ids)
        if any(source is None or source.status != "active" for source in sources):
            return (operation_receipt(operation, change_id, "conflict", body=body, now=now), ())
        active_sources = tuple(source for source in sources if source is not None)
        kinds: set[MemoryKind] = {source.kind for source in active_sources}
        if operation.kind is not None:
            kind: MemoryKind = operation.kind
        elif len(kinds) == 1:
            kind = next(iter(kinds))
        else:
            raise MemoryWriteRejectedError(
                "A fuse of records of different kinds must say which kind the result is."
            )
        scopes = {source.scope for source in active_sources}
        if len(scopes) != 1:
            # Merging records that hold in different work would widen one of them.
            raise MemoryWriteRejectedError("Fuse needs records of one scope.")
        duplicate = await conn.fetchrow(
            _SELECT_ACTIVE_NORMALIZED_FOR_UPDATE,
            operation.owner_id,
            normalized_body(body),
        )
        if duplicate is not None and str(duplicate["memory_id"]) not in set(source_ids):
            return (operation_receipt(operation, change_id, "conflict", body=body, now=now), ())

        # Sources retire first: the merged sentence may equal one of them, and
        # one owner holds one active record per normalized body.
        await conn.execute(
            _MARK_SUPERSEDED_IDS,
            operation.owner_id,
            [_uuid(source_id, label="memory_id") for source_id in source_ids],
            _uuid(change_id, label="change_id"),
        )
        memory_id = operation_record_id(operation.owner_id, change_id)
        inherited_quote = next(
            (
                source.quote
                for source in sorted(active_sources, key=recall_recency, reverse=True)
                if source.quote is not None
            ),
            None,
        )
        record = MemoryRecord(
            owner_id=operation.owner_id,
            memory_id=memory_id,
            kind=kind,
            body=body,
            provenance=operation.provenance,
            status="active",
            supersedes_id=None,
            created_at=now,
            updated_at=now,
            quote=operation.quote if operation.quote is not None else inherited_quote,
            scope=next(iter(scopes)),
        )
        await _insert_record(
            conn,
            record=record,
            embedding=embedding,
            change_id=change_id,
            language_of=self._languages.language_of,
        )
        return (
            operation_receipt(
                operation,
                change_id,
                "changed",
                memory_ids=(memory_id, *source_ids),
                kind=kind,
                body=body,
                now=now,
            ),
            active_sources,
        )

    async def _undo_fuse(
        self,
        conn: PGConnection,
        *,
        operation: MemoryOperation,
        change_id: str,
        target_id: str,
        target_receipt: MemoryOperationReceipt,
        before: tuple[MemoryRecord, ...],
        now: datetime,
    ) -> tuple[MemoryOperationReceipt, tuple[MemoryRecord, ...]]:
        """Retire a merged record and bring its sources back as new records."""

        def conflict() -> tuple[MemoryOperationReceipt, tuple[MemoryRecord, ...]]:
            return (
                operation_receipt(
                    operation, change_id, "conflict", target_change_id=target_id, now=now
                ),
                (),
            )

        merged_id = target_receipt.memory_id or ""
        if (
            not before
            or any(old.owner_id != operation.owner_id for old in before)
            or tuple(old.memory_id for old in before) != target_receipt.memory_ids[1:]
        ):
            return conflict()
        merged_row = await conn.fetchrow(
            _SELECT_ONE_FOR_UPDATE,
            operation.owner_id,
            _uuid(merged_id, label="memory_id"),
        )
        if merged_row is None or str(merged_row["status"]) != "active":
            return conflict()
        merged = _row(merged_row)
        if await _restores_an_active_body(
            conn, operation.owner_id, before, replacing=merged.memory_id
        ):
            return conflict()
        await conn.execute(
            _MARK_SUPERSEDED,
            operation.owner_id,
            _uuid(merged_id, label="memory_id"),
        )
        restored = tuple(
            replace(
                old,
                memory_id=operation_record_id(operation.owner_id, change_id, index=index),
                provenance=operation.provenance,
                status="active",
                supersedes_id=merged_id,
                created_at=now,
                updated_at=now,
            )
            for index, old in enumerate(before)
        )
        await self._insert_restored(
            conn,
            operation=operation,
            change_id=change_id,
            restorations=tuple(
                (record, old.memory_id) for record, old in zip(restored, before, strict=True)
            ),
            now=now,
        )
        first = restored[0]
        return (
            operation_receipt(
                operation,
                change_id,
                "changed",
                memory_ids=tuple(record.memory_id for record in restored),
                kind=first.kind,
                body=first.body,
                supersedes_id=merged_id,
                target_change_id=target_id,
                now=now,
            ),
            (merged,),
        )

    async def _insert_restored(
        self,
        conn: PGConnection,
        *,
        operation: MemoryOperation,
        change_id: str,
        restorations: tuple[tuple[MemoryRecord, str], ...],
        now: datetime,
    ) -> None:
        """Insert undo-restored records in one set-wise statement.

        Each restoration pairs the new record with the id of the row it
        restores; with the dense leg on, the new row inherits that row's
        vector and fingerprint so Undo needs no embedding call and a restored
        record is recalled through the same legs as the original.
        """
        if not restorations:
            return
        restored_rows = await conn.fetch(
            _INSERT_RESTORED_BATCH_WITH_EMBEDDING
            if self._stores_vectors()
            else _INSERT_RESTORED_BATCH,
            operation.owner_id,
            operation.provenance.origin_kind,
            operation.provenance.origin_id,
            now,
            _restore_batch_json(restorations, language_of=self._languages.language_of),
            _uuid(change_id, label="change_id"),
        )
        restored_ids = {str(row["memory_id"]) for row in restored_rows}
        if len(restored_rows) != len(restorations) or restored_ids != {
            record.memory_id for record, _source_id in restorations
        }:
            raise ValueError("memory id already exists with different content")

    async def clear_owner(
        self,
        *,
        owner_id: str,
        guard: OperationGuard | None = None,
    ) -> int:
        async def operation(conn: PGConnection) -> int:
            async with conn.transaction():
                await conn.fetchval(_LOCK_OWNER, owner_id)
                if guard is not None:
                    await guard(conn)
                await conn.execute(_CLEAR_CONSOLIDATION_LEASE, owner_id)
                await conn.execute(_CLEAR_OPERATIONS, owner_id)
                records = await conn.execute(_CLEAR_RECORDS, owner_id)
                return _command_count(records)

        return await self._write(operation)

    async def count_active(self, *, owner_id: str) -> int:
        async def operation(conn: PGConnection) -> int:
            return int(await conn.fetchval(_COUNT_ACTIVE, owner_id) or 0)

        return await self._read(operation)

    async def get(self, *, owner_id: str, memory_id: str) -> MemoryRecord | None:
        async def operation(conn: PGConnection) -> MemoryRecord | None:
            row = await conn.fetchrow(_SELECT_ONE, owner_id, _uuid(memory_id, label="memory_id"))
            return None if row is None else _row(row)

        return await self._read(operation)

    async def list_active_page(
        self,
        *,
        owner_id: str,
        after: tuple[datetime, str] | None = None,
        limit: int = 50,
    ) -> tuple[tuple[MemoryRecord, ...], tuple[datetime, str] | None]:
        """Keyset page over (updated_at DESC, memory_id) for owner browse."""
        cap = max(1, min(int(limit), 100))

        async def operation(
            conn: PGConnection,
        ) -> tuple[tuple[MemoryRecord, ...], tuple[datetime, str] | None]:
            if after is None:
                rows = await conn.fetch(_SELECT_ACTIVE_PAGE, owner_id, cap + 1)
            else:
                rows = await conn.fetch(
                    _SELECT_ACTIVE_PAGE_AFTER, owner_id, after[0], after[1], cap + 1
                )
            page = tuple(_row(row) for row in rows[:cap])
            if len(rows) <= cap:
                return page, None
            last = _row(rows[cap - 1])
            return page, (recall_recency(last), last.memory_id)

        return await self._read(operation)

    async def purge_superseded(self, *, older_than: datetime) -> int:
        async def operation(conn: PGConnection) -> int:
            async with conn.transaction():
                operations = await conn.execute(_PURGE_OPERATIONS, older_than)
                records = await conn.execute(_PURGE_RECORDS, older_than)
                return _command_count(operations) + _command_count(records)

        return await self._write(operation)

    async def rebuild_embeddings(self, *, batch_size: int = 64) -> EmbeddingRebuildStats:
        """Migrate the dense vector column if needed and backfill all active records.

        Intended for offline rebuilds (``dlightrag-rebuild-vdb``) when changing embedding
        dimensions or upgrading to a new model at the same dimension:

        - When ``embedding`` is absent, creates ``halfvec(dim)`` and the partial active HNSW index.
        - When ``embedding`` holds a different dimension, atomically drops the HNSW index, alters
          the column to ``halfvec(dim) USING NULL``, clears stale fingerprints, and recreates the
          partial active HNSW index ``WHERE status = 'active'``.
        - When ``embedding`` already holds ``dim``, ensures the partial active HNSW index is in
          place and backfills every active record whose vector is missing or carries another
          ``embedding_fingerprint``.
        """
        dim = int(self._embedder.dim)
        if dim < 1:
            raise ValueError("rebuild_embeddings requires an embedder with dim >= 1")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        space = self._embedder.embedding_fingerprint
        if not space or space == "none":
            raise ValueError("rebuild_embeddings requires a concrete embedding_fingerprint")

        async def migrate(conn: PGConnection) -> tuple[bool, int | None, bool]:
            if await conn.fetchval("SELECT to_regclass('dlightrag_memory_records')") is None:
                return False, None, False
            await conn.execute(_LOCK_SCHEMA)
            try:
                previous = await embedding_column_dim(conn)
                if previous is None:
                    await _create_dense_schema(conn, dim)
                    return True, None, True
                if previous != dim:
                    async with conn.transaction():
                        await conn.execute(
                            "DROP INDEX IF EXISTS idx_dlightrag_memory_records_dense"
                        )
                        await conn.execute(_alter_embedding_column_sql(dim))
                        await conn.execute(
                            "UPDATE dlightrag_memory_records "
                            "SET embedding_fingerprint = NULL "
                            "WHERE embedding_fingerprint IS NOT NULL"
                        )
                        await conn.execute(_embedding_index_sql())
                    return True, previous, True
                await _ensure_dense_index(conn)
                return True, previous, False
            finally:
                await conn.execute(_UNLOCK_SCHEMA)

        exists, previous_dim, migrated = await self._write(migrate)
        if not exists:
            return EmbeddingRebuildStats(
                previous_dim=None,
                current_dim=dim,
                embedding_fingerprint=space,
                migrated=False,
                backfilled=0,
            )
        self._column_dim = dim

        backfilled = 0
        last: tuple[str, uuid.UUID] = _FIRST_ROW
        while True:

            async def fetch_batch(
                conn: PGConnection, cursor: tuple[str, uuid.UUID] = last
            ) -> list[Any]:
                return await conn.fetch(_SELECT_BACKFILL_BATCH, *cursor, space, int(batch_size))

            rows = await self._read(fetch_batch)
            if not rows:
                break
            bodies = [str(row["body"]) for row in rows]
            vectors = await self._embedder.embed_documents(bodies)
            if len(vectors) != len(rows):
                raise RuntimeError(
                    f"Embedder returned {len(vectors)} vector(s) for {len(rows)} memory record(s)"
                )
            vector_texts: list[str] = []
            for vector in vectors:
                if len(vector) != dim:
                    raise ValueError(f"Embedder returned {len(vector)} dimensions, expected {dim}")
                vector_texts.append(_vector_text(vector))
            owner_ids = [str(row["owner_id"]) for row in rows]
            memory_ids = [row["memory_id"] for row in rows]

            async def write_batch(
                conn: PGConnection,
                owners: list[str] = owner_ids,
                ids: list[Any] = memory_ids,
                encoded: list[str] = vector_texts,
            ) -> None:
                async with conn.transaction():
                    await conn.execute(_UPDATE_BACKFILL_BATCH, space, owners, ids, encoded)

            await self._write(write_batch)
            backfilled += len(rows)
            last = (str(rows[-1]["owner_id"]), rows[-1]["memory_id"])

        return EmbeddingRebuildStats(
            previous_dim=previous_dim,
            current_dim=dim,
            embedding_fingerprint=space,
            migrated=migrated,
            backfilled=backfilled,
        )

    async def list_facts(self, *, owner_id: str, limit: int = 40) -> tuple[MemoryRecord, ...]:
        """The newest active ``fact`` records for ``owner_id``."""
        cap = max(1, min(int(limit), 100))

        async def operation(conn: PGConnection) -> tuple[MemoryRecord, ...]:
            rows = await conn.fetch(_SELECT_FACTS, owner_id, cap)
            return tuple(_row(row) for row in rows)

        return await self._read(operation)

    async def consolidation_counts(self, *, owner_id: str) -> tuple[int, int]:
        """Return ``(active_count, unconsolidated_count)`` for durable profile consolidation."""

        async def operation(conn: PGConnection) -> tuple[int, int]:
            row = await conn.fetchrow(_CONSOLIDATION_COUNTS, owner_id)
            if row is None:
                return 0, 0
            return int(row["active_count"] or 0), int(row["unconsolidated_count"] or 0)

        return await self._read(operation)

    async def mark_consolidated(self, *, owner_id: str, memory_ids: Collection[str]) -> int:
        """Mark active records as consolidated without altering ``updated_at``."""
        ids = [_uuid(memory_id, label="memory_id") for memory_id in dict.fromkeys(memory_ids)]
        if not ids:
            return 0

        async def operation(conn: PGConnection) -> int:
            tag = await conn.execute(_MARK_CONSOLIDATED, owner_id, ids)
            return _command_count(tag)

        return await self._write(operation)

    async def list_consolidation_records(
        self, *, owner_id: str, limit: int = 1000
    ) -> tuple[tuple[MemoryRecord, ...], frozenset[str]]:
        """Active records ordered unconsolidated-first, newest-first within each group.

        Prioritizing ``consolidated_at IS NULL`` rows first guarantees that tail unconsolidated
        records beyond the single-pass batch cap are always reached and stamped on subsequent
        passes rather than looping over already-consolidated newer records.
        """
        cap = max(1, min(int(limit), 1000))

        async def operation(
            conn: PGConnection,
        ) -> tuple[tuple[MemoryRecord, ...], frozenset[str]]:
            unconsolidated_rows = await conn.fetch(_SELECT_UNCONSOLIDATED_ACTIVE, owner_id, cap)
            unconsolidated = tuple(_row(row) for row in unconsolidated_rows)
            unconsolidated_ids = frozenset(record.memory_id for record in unconsolidated)
            remaining = cap - len(unconsolidated)
            if remaining <= 0:
                return unconsolidated, unconsolidated_ids
            consolidated_rows = await conn.fetch(_SELECT_CONSOLIDATED_ACTIVE, owner_id, remaining)
            consolidated = tuple(_row(row) for row in consolidated_rows)
            return (*unconsolidated, *consolidated), unconsolidated_ids

        return await self._read(operation)

    async def acquire_consolidation_lease(
        self,
        *,
        owner_id: str,
        holder: str,
        lease_seconds: float = DEFAULT_CONSOLIDATION_LEASE_SECONDS,
    ) -> bool:
        """Acquire or take over an expired PostgreSQL lease row in one brief transaction."""

        async def operation(conn: PGConnection) -> bool:
            async with conn.transaction():
                acquired = await conn.fetchval(
                    _ACQUIRE_CONSOLIDATION_LEASE, owner_id, holder, float(lease_seconds)
                )
            return acquired is not None

        return await self._write(operation)

    async def renew_consolidation_lease(
        self,
        *,
        owner_id: str,
        holder: str,
        lease_seconds: float = DEFAULT_CONSOLIDATION_LEASE_SECONDS,
    ) -> bool:
        """Extend a live consolidation lease owned by ``holder`` in one brief transaction."""

        async def operation(conn: PGConnection) -> bool:
            async with conn.transaction():
                tag = await conn.execute(
                    _RENEW_CONSOLIDATION_LEASE, owner_id, holder, float(lease_seconds)
                )
            return _command_count(tag) > 0

        return await self._write(operation)

    async def release_consolidation_lease(self, *, owner_id: str, holder: str) -> None:
        """Delete ``holder``'s consolidation lease row in one brief transaction."""

        async def operation(conn: PGConnection) -> None:
            async with conn.transaction():
                await conn.execute(_RELEASE_CONSOLIDATION_LEASE, owner_id, holder)

        await self._write(operation)

    @asynccontextmanager
    async def consolidation_lock(
        self,
        *,
        owner_id: str,
        holder: str | None = None,
        lease_seconds: float = DEFAULT_CONSOLIDATION_LEASE_SECONDS,
    ) -> AsyncGenerator[bool]:
        """Acquire a short-lived PostgreSQL lease row for profile consolidation.

        Acquires and releases the row in brief transactions so ZERO database connections are held
        open across long-running LLM calls, preventing operational pool starvation and self-deadlock.
        """
        lease_holder = holder or uuid.uuid4().hex
        acquired = await self.acquire_consolidation_lease(
            owner_id=owner_id,
            holder=lease_holder,
            lease_seconds=lease_seconds,
        )
        if not acquired:
            yield False
            return
        try:
            yield True
        finally:
            try:
                await asyncio.shield(
                    self.release_consolidation_lease(owner_id=owner_id, holder=lease_holder)
                )
            except Exception:
                _logger.warning(
                    "Profile Memory could not release consolidation lease row",
                    exc_info=True,
                )

    async def list_standing(
        self, *, owner_id: str, limit: int, scopes: Collection[str] | None = None
    ) -> tuple[tuple[MemoryRecord, ...], int]:
        """The newest active preferences and experiences in ``scopes``, and how many there are."""
        cap = max(1, min(int(limit), 100))
        in_scope = _scope_param(scopes)

        async def operation(conn: PGConnection) -> tuple[tuple[MemoryRecord, ...], int]:
            rows = await conn.fetch(_SELECT_STANDING, owner_id, list(STANDING_KINDS), cap, in_scope)
            if rows:
                return tuple(_row(row) for row in rows), int(rows[0]["standing_total"])
            return (), 0

        return await self._read(operation)

    async def list_session_records(
        self, *, owner_id: str, session_id: str, origin_kind: MemoryOriginKind
    ) -> tuple[MemoryRecord, ...]:
        """The active records one origin wrote for one Session, newest first."""

        async def operation(conn: PGConnection) -> tuple[MemoryRecord, ...]:
            rows = await conn.fetch(_SELECT_SESSION_RECORDS, owner_id, session_id, origin_kind)
            return tuple(_row(row) for row in rows)

        return await self._read(operation)

    async def list_run_changes(self, *, owner_id: str, run_id: str) -> tuple[MemoryRunChange, ...]:
        """The active records one Run's writers left, oldest first, each with its change."""

        async def operation(conn: PGConnection) -> tuple[MemoryRunChange, ...]:
            rows = await conn.fetch(_SELECT_RUN_CHANGES, owner_id, run_id, _RUN_CHANGES_LIMIT)
            return tuple(
                MemoryRunChange(
                    record=_row(row),
                    change_id=str(row["change_id"]),
                    # A fuse is its own operation; a remember that names a predecessor corrects it.
                    action=(
                        "fuse"
                        if str(row["change_operation"]) == "fuse"
                        else "update"
                        if row["supersedes_id"] is not None
                        else "add"
                    ),
                )
                for row in rows
            )

        return await self._read(operation)

    async def search(
        self, *, owner_id: str, query: str, limit: int, scopes: Collection[str] | None = None
    ) -> tuple[SearchCandidate, ...]:
        """Return the records of every kind each leg has evidence for, in per-leg rank order.

        Only records in ``scopes`` are candidates: every leg filters before its limit, so a
        record out of scope can neither be returned nor crowd one in scope out.

        Sparse keeps records sharing a content word with the query (BM25 score above zero),
        tagging each language's partial index as its own ranking leg so RRF never compares raw
        BM25 scores across separate language corpus scales. Dense keeps records at or above the
        embedder's relevance floor using ``SET LOCAL hnsw.iterative_scan = 'relaxed_order'`` so
        multi-owner/scope filtering never collapses recall. Query embedding runs concurrently with
        the sparse SQL leg without holding a database connection open across the HTTP call.
        """
        cap = max(1, min(int(limit), 100))
        floor = self._embedder.relevance_floor if self._dense else None
        in_scope = _scope_param(scopes)
        exact_key = normalized_body(query)
        text = bm25_query_text(query)

        async def lexical_operation(conn: PGConnection) -> list[SearchCandidate]:
            candidates: list[SearchCandidate] = []
            # Exact normalized-body match runs on the active-body unique index so
            # exact recall works even without pg_textsearch or embeddings.
            if exact_key:
                for hit in await conn.fetch(_SELECT_EXACT, owner_id, exact_key, cap, in_scope):
                    candidates.append(SearchCandidate(record=_row(hit), leg="exact", score=1.0))
            # Each language the owner writes in, under its own analyzer: a Chinese question
            # naming Python still meets an English fact. Each language keeps its own rank order
            # (ranking="sparse:<lang>") so RRF fuses ranks without mixing cross-index BM25 scales.
            for row in await conn.fetch(_OWNER_LANGUAGES, owner_id):
                language = str(row["bm25_language"])
                if language not in self._bm25_languages:
                    continue
                for hit in await conn.fetch(
                    build_bm25_sql(language=language, limit=cap), text, owner_id, in_scope
                ):
                    raw_score = hit["score"]
                    if raw_score is None:
                        continue
                    score = float(raw_score)
                    if not math.isfinite(score) or score <= 0.0:
                        continue
                    candidates.append(
                        SearchCandidate(
                            record=_row(hit),
                            leg="sparse",
                            score=score,
                            ranking=f"sparse:{language}",
                        )
                    )
            return candidates

        async def dense_operation(
            conn: PGConnection, embedded: _Embedded, min_score: float
        ) -> list[SearchCandidate]:
            async with conn.transaction():
                if self._iterative_scan_supported is not False:
                    try:
                        async with conn.transaction():
                            await conn.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
                        self._iterative_scan_supported = True
                    except asyncpg.UndefinedObjectError:
                        self._iterative_scan_supported = False
                        _logger.warning(
                            "pgvector does not support hnsw.iterative_scan; "
                            "falling back to default HNSW scan"
                        )
                dense_rows = await conn.fetch(
                    _SEARCH_DENSE,
                    owner_id,
                    embedded.space,
                    _vector_text(embedded.vector),
                    cap,
                    in_scope,
                )
            dense_candidates: list[SearchCandidate] = []
            for row in dense_rows:
                raw_score = row["score"]
                if raw_score is None:
                    continue
                score = float(raw_score)
                if not math.isfinite(score) or score < min_score:
                    continue
                dense_candidates.append(SearchCandidate(record=_row(row), leg="dense", score=score))
            # ``relaxed_order`` iterative scan can return results slightly out of exact distance
            # order; re-sorting the bounded candidate list restores strict rank order for RRF.
            dense_candidates.sort(key=lambda candidate: candidate.score, reverse=True)
            return dense_candidates

        if floor is None:
            return tuple(await self._read(lexical_operation))

        min_score = floor
        embed_task = asyncio.create_task(self._bounded_query_embedding(query))
        try:
            candidates = await self._read(lexical_operation)
            queried = await embed_task
        except BaseException:
            if not embed_task.done():
                embed_task.cancel()
                await asyncio.gather(embed_task, return_exceptions=True)
            raise

        if queried is not None:

            async def run_dense(conn: PGConnection) -> list[SearchCandidate]:
                return await dense_operation(conn, queried, min_score)

            candidates.extend(await self._read(run_dense))
        return tuple(candidates)

    async def _bounded_query_embedding(self, query: str) -> _Embedded | None:
        """The query vector, or None when the embedding call outlasts its deadline.

        The embedding endpoint queues behind chat and ingestion; a slow one only
        drops the dense leg, never the exact and sparse evidence.
        """
        try:
            async with asyncio.timeout(_QUERY_EMBEDDING_DEADLINE_SECONDS):
                return await self._query_embedding(query)
        except TimeoutError:
            _logger.warning(
                "Profile Memory query embedding exceeded %ss; records are matched by their words",
                _QUERY_EMBEDDING_DEADLINE_SECONDS,
            )
            return None
        except EmbeddingUnavailableError:
            _logger.warning(
                "Profile Memory query embedding is unavailable; records are matched by their words",
                exc_info=True,
            )
            return None

    async def _embedding(self, text: str) -> _Embedded:
        # The space is read as the call starts, with nothing between, as the port promises: the
        # vector is in the space it is stored under, whatever the embedder moves to meanwhile.
        space = self._embedder.embedding_fingerprint
        (vector,) = await self._embedder.embed_documents((text,))
        return _Embedded(space, vector)

    async def _query_embedding(self, text: str) -> _Embedded:
        """Embed one query with the port's query context (asymmetric-aware)."""
        space = self._embedder.embedding_fingerprint
        return _Embedded(space, await self._embedder.embed_query(text))

    async def _write(self, operation: Any) -> Any:
        async with await self._acquire_context() as conn:
            return await operation(conn)

    async def _read(self, operation: Any) -> Any:
        async with await self._acquire_context() as conn:
            return await operation(conn)


async def _active_record_change(conn: PGConnection, operation: MemoryOperation) -> str | None:
    """The change behind one active record's current form, named by id or exact body."""
    if operation.memory_id:
        row = await conn.fetchrow(
            _SELECT_ACTIVE_LAST_CHANGE_BY_ID,
            operation.owner_id,
            _uuid(operation.memory_id, label="memory_id"),
        )
    else:
        row = await conn.fetchrow(
            _SELECT_ACTIVE_LAST_CHANGE_BY_BODY,
            operation.owner_id,
            normalized_body(operation.body),
        )
    if row is None or row["last_change_id"] is None:
        return None
    return str(row["last_change_id"])


async def _restores_an_active_body(
    conn: PGConnection,
    owner_id: str,
    restoring: tuple[MemoryRecord, ...],
    *,
    replacing: str | None = None,
) -> bool:
    """Whether an undo would restore a body another active record already holds.

    ``replacing`` is the record the undo retires itself, never a conflict.
    """
    return bool(
        await conn.fetchval(
            _SELECT_ACTIVE_NORMALIZED_CONFLICT_EXISTS,
            owner_id,
            sorted({normalized_body(record.body) for record in restoring}),
            [] if replacing is None else [_uuid(replacing, label="memory_id")],
        )
    )


async def _insert_record(
    conn: PGConnection,
    *,
    record: MemoryRecord,
    embedding: _Embedded | None,
    change_id: str,
    language_of: Callable[[str], str],
) -> None:
    params = _insert_params(
        record=record,
        change_id=change_id,
        space=None if embedding is None else embedding.space,
        language_of=language_of,
    )
    if embedding is None:
        inserted = await conn.fetchval(_INSERT, *params)
    else:
        inserted = await conn.fetchval(
            _INSERT_WITH_EMBEDDING, *params, _vector_text(embedding.vector)
        )
    if inserted is None:
        # An idempotency key reused after its journal row aged out derives an
        # id another record already holds; never report its body as stored.
        raise ValueError("memory id already exists with different content")


def _decode_kind(value: object) -> MemoryKind:
    text = str(value)
    if text == "preference":
        return "preference"
    if text == "fact":
        return "fact"
    if text == "experience":
        return "experience"
    raise ValueError(f"unknown memory kind: {text!r}")


def _decode_status(value: object) -> MemoryStatus:
    text = str(value)
    if text == "active":
        return "active"
    if text == "superseded":
        return "superseded"
    if text == "forgotten":
        return "forgotten"
    raise ValueError(f"unknown memory status: {text!r}")


def _decode_origin_kind(value: object) -> MemoryOriginKind:
    text = str(value)
    if text == "answer_run":
        return "answer_run"
    if text == "management":
        return "management"
    if text == "mcp":
        return "mcp"
    if text == "undo":
        return "undo"
    if text == "session_pass":
        return "session_pass"
    raise ValueError(f"unknown memory origin_kind: {text!r}")


def _decode_action(value: object) -> MemoryOperationAction:
    text = str(value)
    if text == "remember":
        return "remember"
    if text == "forget":
        return "forget"
    if text == "undo":
        return "undo"
    if text == "fuse":
        return "fuse"
    raise ValueError(f"unknown memory action: {text!r}")


def _decode_outcome(value: object) -> MemoryOperationOutcome:
    text = str(value)
    if text == "changed":
        return "changed"
    if text == "unchanged":
        return "unchanged"
    if text == "conflict":
        return "conflict"
    raise ValueError(f"unknown memory outcome: {text!r}")


def _receipt_json(receipt: MemoryOperationReceipt) -> dict[str, Any]:
    return {
        "action": receipt.action,
        "body": receipt.body,
        "change_id": receipt.change_id,
        "created_at": None if receipt.created_at is None else receipt.created_at.isoformat(),
        "kind": receipt.kind,
        "memory_ids": list(receipt.memory_ids),
        "mutation_scope": receipt.mutation_scope,
        "outcome": receipt.outcome,
        "provenance": _provenance_json(receipt.provenance),
        "supersedes_id": receipt.supersedes_id,
        "target_change_id": receipt.target_change_id,
    }


def _receipt_row(row: Any) -> MemoryOperationReceipt:
    value = _json_object(row["receipt"])
    return MemoryOperationReceipt(
        change_id=str(value["change_id"]),
        action=_decode_action(value["action"]),
        outcome=_decode_outcome(value["outcome"]),
        memory_ids=tuple(str(item) for item in value.get("memory_ids", [])),
        provenance=_provenance_from_json(value["provenance"]),
        kind=_decode_kind(value["kind"]) if value.get("kind") is not None else None,
        body=str(value.get("body") or ""),
        supersedes_id=(
            str(value["supersedes_id"]) if value.get("supersedes_id") is not None else None
        ),
        target_change_id=(
            str(value["target_change_id"]) if value.get("target_change_id") is not None else None
        ),
        mutation_scope=(
            str(value["mutation_scope"]) if value.get("mutation_scope") is not None else None
        ),
        created_at=_datetime_value(value.get("created_at")),
    )


def _record_json(record: MemoryRecord) -> dict[str, Any]:
    return {
        "body": record.body,
        "created_at": None if record.created_at is None else record.created_at.isoformat(),
        "kind": record.kind,
        "memory_id": record.memory_id,
        "owner_id": record.owner_id,
        "provenance": _provenance_json(record.provenance),
        "quote": record.quote,
        "scope": record.scope,
        "status": record.status,
        "supersedes_id": record.supersedes_id,
        "updated_at": None if record.updated_at is None else record.updated_at.isoformat(),
    }


def _records_json(value: Any) -> tuple[MemoryRecord, ...]:
    rows = _json_array(value)
    return tuple(
        MemoryRecord(
            owner_id=str(row["owner_id"]),
            memory_id=str(row["memory_id"]),
            kind=_decode_kind(row["kind"]),
            body=str(row["body"]),
            provenance=_provenance_from_json(row["provenance"]),
            status=_decode_status(row["status"]),
            supersedes_id=(
                str(row["supersedes_id"]) if row.get("supersedes_id") is not None else None
            ),
            created_at=_datetime_value(row.get("created_at")),
            updated_at=_datetime_value(row.get("updated_at")),
            quote=str(row["quote"]) if row.get("quote") is not None else None,
            # A snapshot journaled before scopes existed has no key: its record held everywhere.
            scope=str(row["scope"]) if row.get("scope") is not None else None,
        )
        for row in rows
    )


def _provenance_json(provenance: MemoryProvenance) -> dict[str, Any]:
    return {
        "origin_kind": provenance.origin_kind,
        "origin_id": provenance.origin_id,
        "run_id": provenance.run_id,
        "session_id": provenance.session_id,
    }


def _provenance_from_json(value: Any) -> MemoryProvenance:
    row = _json_object(value)
    return MemoryProvenance(
        origin_kind=_decode_origin_kind(row["origin_kind"]),
        origin_id=str(row["origin_id"]),
        run_id=str(row["run_id"]) if row.get("run_id") is not None else None,
        session_id=str(row["session_id"]) if row.get("session_id") is not None else None,
    )


def _json_object(value: Any) -> dict[str, Any]:
    parsed: Any = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, dict):
        raise ValueError("Memory operation receipt is not an object")
    return cast(dict[str, Any], parsed)


def _json_array(value: Any) -> list[dict[str, Any]]:
    parsed: Any = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, list):
        raise ValueError("Memory operation before-records is not an array")
    items = cast(list[Any], parsed)
    if not all(isinstance(item, dict) for item in items):
        raise ValueError("Memory operation before-records is not an array")
    return cast(list[dict[str, Any]], items)


def _datetime_value(value: Any) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


def _command_count(tag: Any) -> int:
    return int(str(tag).rsplit(" ", 1)[-1])


def _insert_params(
    *,
    record: MemoryRecord,
    change_id: str,
    space: str | None,
    language_of: Callable[[str], str],
) -> tuple[Any, ...]:
    return (
        record.owner_id,
        _uuid(record.memory_id, label="memory_id"),
        record.kind,
        record.body,
        normalized_body(record.body),
        record.provenance.origin_kind,
        record.provenance.origin_id,
        record.provenance.run_id,
        record.provenance.session_id,
        record.status,
        _uuid(record.supersedes_id, label="supersedes_id") if record.supersedes_id else None,
        space,
        record.created_at,
        record.updated_at,
        language_of(record.body),
        _uuid(change_id, label="change_id"),
        record.quote,
        record.scope,
    )


def _restore_batch_json(
    restorations: tuple[tuple[MemoryRecord, str], ...], *, language_of: Callable[[str], str]
) -> str:
    """Encode one undo restoration batch as a single JSONB recordset parameter."""
    return json.dumps(
        [
            {
                "bm25_language": language_of(record.body),
                "body": record.body,
                "kind": record.kind,
                "memory_id": record.memory_id,
                "normalized_body": normalized_body(record.body),
                "quote": record.quote,
                "run_id": record.provenance.run_id,
                "scope": record.scope,
                "session_id": record.provenance.session_id,
                "source_id": source_id,
                "supersedes_id": record.supersedes_id,
            }
            for record, source_id in restorations
        ],
        ensure_ascii=False,
    )


def _embedding_column_sql(dim: int) -> str:  # dim is a validated int
    return f"ALTER TABLE dlightrag_memory_records ADD COLUMN IF NOT EXISTS embedding halfvec({dim})"


def _alter_embedding_column_sql(dim: int) -> str:  # dim is a validated int
    return (
        f"ALTER TABLE dlightrag_memory_records "
        f"ALTER COLUMN embedding TYPE halfvec({dim}) USING NULL"
    )


_ALTER_CONSOLIDATED_AT = (
    "ALTER TABLE dlightrag_memory_records ADD COLUMN IF NOT EXISTS consolidated_at TIMESTAMPTZ"
)

_DENSE_INDEX_DEF = """
SELECT indexdef FROM pg_indexes
WHERE schemaname = current_schema()
  AND tablename = 'dlightrag_memory_records'
  AND indexname = 'idx_dlightrag_memory_records_dense'
"""

_INDEX_STATUS = """
SELECT pg_get_indexdef(c.oid) AS indexdef, i.indisvalid AS is_valid
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
JOIN pg_index i ON i.indexrelid = c.oid
JOIN pg_class t ON t.oid = i.indrelid
WHERE n.nspname = current_schema()
  AND t.relname = 'dlightrag_memory_records'
  AND c.relname = $1
"""


_EMBEDDING_COLUMN_TYPE = """
SELECT format_type(atttypid, atttypmod) FROM pg_attribute
WHERE attrelid = to_regclass('dlightrag_memory_records')
  AND attname = 'embedding' AND NOT attisdropped
"""
_HALFVEC = re.compile(r"halfvec\((\d+)\)")
_DISTINCT_FINGERPRINTS = """
SELECT DISTINCT embedding_fingerprint FROM dlightrag_memory_records
WHERE embedding_fingerprint IS NOT NULL AND embedding IS NOT NULL
"""
# One batch, in primary-key order after the last one, so each statement settles alone and the
# walk is one pass of the key. It answers the last key it restated, or nothing when none is left.
_RESTATE_BATCH = """
WITH batch AS (
    SELECT owner_id, memory_id FROM dlightrag_memory_records
    WHERE (owner_id, memory_id) > ($1::text, $2::uuid)
      AND embedding_fingerprint = $3 AND embedding IS NOT NULL
    ORDER BY owner_id, memory_id
    LIMIT $5
), restated AS (
    UPDATE dlightrag_memory_records AS records SET embedding_fingerprint = $4
    FROM batch
    WHERE records.owner_id = batch.owner_id AND records.memory_id = batch.memory_id
    RETURNING records.owner_id, records.memory_id
)
SELECT owner_id, memory_id FROM restated ORDER BY owner_id DESC, memory_id DESC LIMIT 1
"""
_FIRST_ROW = ("", uuid.UUID(int=0))


async def embedding_column_dim(conn: PGConnection) -> int | None:
    """The dimension the vector column was created at, or ``None`` where it does not exist."""
    declared = await conn.fetchval(_EMBEDDING_COLUMN_TYPE)
    found = None if declared is None else _HALFVEC.fullmatch(str(declared))
    return None if found is None else int(found.group(1))


async def _restate_in_batches(conn: PGConnection, stored: str, restated: str, rows: int) -> None:
    last: tuple[str, uuid.UUID] | None = _FIRST_ROW
    while last is not None:
        done = await conn.fetchrow(_RESTATE_BATCH, *last, stored, restated, rows)
        last = None if done is None else (done["owner_id"], done["memory_id"])


def _dense_index_matches(indexdef: str | None) -> bool:
    if not indexdef:
        return False
    normalized = re.sub(r"[\s'\"()]+", "", indexdef.lower()).replace("::text", "")
    return (
        "usinghnswembeddinghalfvec_cosine_ops" in normalized and "wherestatus=active" in normalized
    )


async def _ensure_dense_index(conn: PGConnection) -> None:
    """Create or upgrade the partial HNSW index ``WHERE status = 'active'`` non-blockingly.

    Executes outside any transaction using ``CREATE INDEX CONCURRENTLY`` /
    ``DROP INDEX CONCURRENTLY`` + ``ALTER INDEX ... RENAME TO`` so live memory writes and
    searches never suffer an ``ACCESS EXCLUSIVE`` outage during HNSW index upgrades.
    """
    indexdef = await conn.fetchval(_DENSE_INDEX_DEF)
    main_row = await conn.fetchrow(_INDEX_STATUS, _DENSE_INDEX_NAME)
    next_row = await conn.fetchrow(_INDEX_STATUS, _DENSE_NEXT_INDEX_NAME)
    main_valid = bool(main_row["is_valid"]) if main_row is not None else False
    if indexdef is not None and main_valid and _dense_index_matches(str(indexdef)):
        if next_row is not None:
            await conn.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {_DENSE_NEXT_INDEX_NAME}")
        return

    next_usable = (
        next_row is not None
        and bool(next_row["is_valid"])
        and _dense_index_matches(
            None if next_row["indexdef"] is None else str(next_row["indexdef"])
        )
    )
    if next_row is not None and not next_usable:
        # Clean up any invalid or mismatched `_next` index left behind by an aborted prior attempt.
        await conn.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {_DENSE_NEXT_INDEX_NAME}")

    if indexdef is None:
        if next_usable:
            await conn.execute(
                f"ALTER INDEX {_DENSE_NEXT_INDEX_NAME} RENAME TO {_DENSE_INDEX_NAME}"
            )
            return
        await conn.execute(_embedding_index_sql(concurrently=True))
        return

    if not next_usable:
        await conn.execute(_embedding_index_sql(name=_DENSE_NEXT_INDEX_NAME, concurrently=True))
    await conn.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {_DENSE_INDEX_NAME}")
    await conn.execute(f"ALTER INDEX {_DENSE_NEXT_INDEX_NAME} RENAME TO {_DENSE_INDEX_NAME}")


async def _create_dense_schema(conn: PGConnection, dim: int) -> None:
    await conn.execute(_embedding_column_sql(dim))
    await _ensure_dense_index(conn)


def _embedding_index_sql(*, name: str = _DENSE_INDEX_NAME, concurrently: bool = False) -> str:
    mode = "CONCURRENTLY " if concurrently else ""
    return (
        f"CREATE INDEX {mode}IF NOT EXISTS {name} "
        "ON dlightrag_memory_records USING hnsw (embedding halfvec_cosine_ops) "
        "WHERE status = 'active'"
    )


_SELECT_BACKFILL_BATCH = """
SELECT owner_id, memory_id, body
FROM dlightrag_memory_records
WHERE (owner_id, memory_id) > ($1::text, $2::uuid)
  AND status = 'active'
  AND (embedding IS NULL OR embedding_fingerprint IS DISTINCT FROM $3)
ORDER BY owner_id, memory_id
LIMIT $4
"""

_UPDATE_BACKFILL_BATCH = """
UPDATE dlightrag_memory_records AS records
SET embedding_fingerprint = $1,
    embedding = batch.vec::halfvec
FROM unnest($2::text[], $3::uuid[], $4::text[]) AS batch(owner_id, memory_id, vec)
WHERE records.owner_id = batch.owner_id
  AND records.memory_id = batch.memory_id
  AND records.status = 'active'
"""


_OWNER_LANGUAGES = """
SELECT DISTINCT bm25_language
FROM dlightrag_memory_records
WHERE owner_id = $1 AND status = 'active'
"""

_INSERT = """
INSERT INTO dlightrag_memory_records (
    owner_id, memory_id, kind, body, normalized_body, origin_kind, origin_id, run_id,
    session_id, status, supersedes_id, embedding_fingerprint, created_at, updated_at,
    bm25_language, last_change_id, quote, scope
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18)
ON CONFLICT (owner_id, memory_id) DO NOTHING
RETURNING memory_id
"""

_INSERT_WITH_EMBEDDING = """
INSERT INTO dlightrag_memory_records (
    owner_id, memory_id, kind, body, normalized_body, origin_kind, origin_id, run_id,
    session_id, status, supersedes_id, embedding_fingerprint, embedding, created_at, updated_at,
    bm25_language, last_change_id, quote, scope
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $19::halfvec, $13, $14, $15, $16, $17,
        $18)
ON CONFLICT (owner_id, memory_id) DO NOTHING
RETURNING memory_id
"""

_LOCK_OWNER = "SELECT pg_advisory_xact_lock(hashtext($1))"
_LOCK_SCHEMA = "SELECT pg_advisory_lock(hashtext('dlightrag-memory-schema'))"
_UNLOCK_SCHEMA = "SELECT pg_advisory_unlock(hashtext('dlightrag-memory-schema'))"

_ACQUIRE_CONSOLIDATION_LEASE = """
INSERT INTO dlightrag_memory_consolidation_leases (owner_id, holder, lease_expires_at)
VALUES ($1, $2, NOW() + make_interval(secs => $3))
ON CONFLICT (owner_id) DO UPDATE
SET holder = EXCLUDED.holder,
    lease_expires_at = EXCLUDED.lease_expires_at
WHERE dlightrag_memory_consolidation_leases.lease_expires_at <= NOW()
RETURNING holder
"""

_RENEW_CONSOLIDATION_LEASE = """
UPDATE dlightrag_memory_consolidation_leases
SET lease_expires_at = NOW() + make_interval(secs => $3)
WHERE owner_id = $1 AND holder = $2 AND lease_expires_at > NOW()
"""

_RELEASE_CONSOLIDATION_LEASE = """
DELETE FROM dlightrag_memory_consolidation_leases
WHERE owner_id = $1 AND holder = $2
"""

_CLEAR_CONSOLIDATION_LEASE = "DELETE FROM dlightrag_memory_consolidation_leases WHERE owner_id = $1"

_SELECT_OPERATION = """
SELECT request_fingerprint, receipt, before_records, undone_by
FROM dlightrag_memory_operations
WHERE owner_id = $1 AND change_id = $2
"""

_SELECT_OPERATION_FOR_UPDATE = _SELECT_OPERATION + " FOR UPDATE"

_INSERT_OPERATION = """
INSERT INTO dlightrag_memory_operations (
    owner_id, change_id, idempotency_key, request_fingerprint, operation, outcome,
    mutation_scope, receipt, before_records, created_at
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9::jsonb, $10)
"""

_COUNT_SCOPE_MUTATIONS = """
SELECT COUNT(*)
FROM dlightrag_memory_operations
WHERE owner_id = $1 AND mutation_scope = $2 AND outcome = 'changed'
"""

_MARK_OPERATION_UNDONE = """
UPDATE dlightrag_memory_operations
SET undone_by = $3
WHERE owner_id = $1 AND change_id = $2 AND undone_by IS NULL
"""

# At most one row: the unique active-body index keeps it so.
_SELECT_ACTIVE_NORMALIZED_FOR_UPDATE = f"""
SELECT {_RECORD_COLUMNS}
FROM dlightrag_memory_records
WHERE owner_id = $1 AND status = 'active' AND normalized_body = $2
FOR UPDATE
"""  # noqa: S608

_SELECT_ACTIVE_ID_FOR_UPDATE = f"""
SELECT {_RECORD_COLUMNS}
FROM dlightrag_memory_records
WHERE owner_id = $1 AND memory_id = $2 AND status = 'active'
FOR UPDATE
"""  # noqa: S608

_SELECT_ONE_FOR_UPDATE = f"""
SELECT {_RECORD_COLUMNS}
FROM dlightrag_memory_records
WHERE owner_id = $1 AND memory_id = $2
FOR UPDATE
"""  # noqa: S608

_SELECT_IDS_FOR_UPDATE = f"""
SELECT {_RECORD_COLUMNS}
FROM dlightrag_memory_records
WHERE owner_id = $1 AND memory_id = ANY($2::uuid[])
FOR UPDATE
"""  # noqa: S608

_SELECT_ACTIVE_NORMALIZED_CONFLICT_EXISTS = """
SELECT EXISTS (
    SELECT 1
    FROM dlightrag_memory_records
    WHERE owner_id = $1 AND status = 'active' AND normalized_body = ANY($2::text[])
      AND memory_id <> ALL($3::uuid[])
)
"""

_INSERT_RESTORED_BATCH = """
INSERT INTO dlightrag_memory_records (
    owner_id, memory_id, kind, body, normalized_body, origin_kind, origin_id, run_id,
    session_id, status, supersedes_id, embedding_fingerprint, created_at, updated_at,
    bm25_language, last_change_id, quote, scope
)
SELECT
    $1,
    (record->>'memory_id')::uuid,
    record->>'kind',
    record->>'body',
    record->>'normalized_body',
    $2,
    $3,
    record->>'run_id',
    record->>'session_id',
    'active',
    NULLIF(record->>'supersedes_id', '')::uuid,
    NULL,
    $4,
    $4,
    record->>'bm25_language',
    $6::uuid,
    record->>'quote',
    record->>'scope'
FROM jsonb_array_elements($5::jsonb) AS record
ON CONFLICT (owner_id, memory_id) DO NOTHING
RETURNING memory_id
"""

# The dense variant inherits the restored row's vector with the fingerprint of
# the space it was embedded in; a source without a vector yields neither, so a
# fingerprint never claims a vector the row does not carry.
_INSERT_RESTORED_BATCH_WITH_EMBEDDING = """
INSERT INTO dlightrag_memory_records (
    owner_id, memory_id, kind, body, normalized_body, origin_kind, origin_id, run_id,
    session_id, status, supersedes_id, embedding_fingerprint, embedding, created_at, updated_at,
    bm25_language, last_change_id, quote, scope
)
SELECT
    $1,
    (record->>'memory_id')::uuid,
    record->>'kind',
    record->>'body',
    record->>'normalized_body',
    $2,
    $3,
    record->>'run_id',
    record->>'session_id',
    'active',
    NULLIF(record->>'supersedes_id', '')::uuid,
    CASE WHEN source.embedding IS NOT NULL THEN source.embedding_fingerprint END,
    source.embedding,
    $4,
    $4,
    record->>'bm25_language',
    $6::uuid,
    record->>'quote',
    record->>'scope'
FROM jsonb_array_elements($5::jsonb) AS record
LEFT JOIN dlightrag_memory_records AS source
    ON source.owner_id = $1 AND source.memory_id = (record->>'source_id')::uuid
ON CONFLICT (owner_id, memory_id) DO NOTHING
RETURNING memory_id
"""

_MARK_FORGOTTEN_IDS = """
UPDATE dlightrag_memory_records
SET status = 'forgotten', updated_at = NOW()
WHERE owner_id = $1 AND memory_id = ANY($2::uuid[]) AND status = 'active'
"""

_COUNT_ACTIVE = """
SELECT COUNT(*) FROM dlightrag_memory_records
WHERE owner_id = $1 AND status = 'active'
"""

_CLEAR_OPERATIONS = "DELETE FROM dlightrag_memory_operations WHERE owner_id = $1"
_CLEAR_RECORDS = "DELETE FROM dlightrag_memory_records WHERE owner_id = $1"

# A fuse's sources name the operation that retired them, as the merged record does.
_MARK_SUPERSEDED_IDS = """
UPDATE dlightrag_memory_records
SET status = 'superseded', updated_at = NOW(), last_change_id = $3
WHERE owner_id = $1 AND memory_id = ANY($2::uuid[]) AND status = 'active'
"""

_SELECT_ACTIVE_LAST_CHANGE_BY_ID = """
SELECT last_change_id FROM dlightrag_memory_records
WHERE owner_id = $1 AND memory_id = $2 AND status = 'active'
FOR UPDATE
"""

_SELECT_ACTIVE_LAST_CHANGE_BY_BODY = """
SELECT last_change_id FROM dlightrag_memory_records
WHERE owner_id = $1 AND normalized_body = $2 AND status = 'active'
FOR UPDATE
"""

_MARK_SUPERSEDED = """
UPDATE dlightrag_memory_records
SET status = 'superseded', updated_at = NOW()
WHERE owner_id = $1 AND memory_id = $2 AND status = 'active'
"""

# The exact negation of what the dense leg reads: a missing vector counts as
# unreadable whatever fingerprint the row claims. Content is unchanged, so
# updated_at is too.
_REFRESH_UNREADABLE_EMBEDDING = """
UPDATE dlightrag_memory_records
SET embedding_fingerprint = $3, embedding = $4::halfvec
WHERE owner_id = $1 AND memory_id = $2
  AND (embedding IS NULL OR embedding_fingerprint IS DISTINCT FROM $3)
"""

_SELECT_ONE = f"""
SELECT {_RECORD_COLUMNS}
FROM dlightrag_memory_records
WHERE owner_id = $1 AND memory_id = $2
"""  # noqa: S608 - interpolates only the trusted _RECORD_COLUMNS constant

_SELECT_ACTIVE_PAGE = f"""
SELECT {_RECORD_COLUMNS}
FROM dlightrag_memory_records
WHERE owner_id = $1 AND status = 'active'
ORDER BY updated_at DESC, memory_id DESC
LIMIT $2
"""  # noqa: S608 - interpolates only the trusted _RECORD_COLUMNS constant

_SELECT_ACTIVE_PAGE_AFTER = f"""
SELECT {_RECORD_COLUMNS}
FROM dlightrag_memory_records
WHERE owner_id = $1 AND status = 'active'
  AND (updated_at, memory_id) < ($2, $3)
ORDER BY updated_at DESC, memory_id DESC
LIMIT $4
"""  # noqa: S608 - interpolates only the trusted _RECORD_COLUMNS constant

_PURGE_RECORDS = """
DELETE FROM dlightrag_memory_records
WHERE status != 'active' AND updated_at < $1
"""

_PURGE_OPERATIONS = """
DELETE FROM dlightrag_memory_operations
WHERE created_at < $1
"""

# The window count runs before LIMIT, so one statement says how many stand.
_SELECT_STANDING = f"""
SELECT {_RECORD_COLUMNS}, COUNT(*) OVER () AS standing_total
FROM dlightrag_memory_records
WHERE owner_id = $1 AND status = 'active' AND kind = ANY($2::text[])
  AND {_in_scope(4)}
ORDER BY updated_at DESC, memory_id DESC
LIMIT $3
"""  # noqa: S608 - interpolates only the trusted _RECORD_COLUMNS constant

# A bound, not a page: one Run's writers leave a handful (the Agent's mutation limit is ten, a pass
# adds at most five), so the read stops here only if something upstream has gone wrong.
_RUN_CHANGES_LIMIT = 100

# The journal row behind each record's current form says what made it: records made by an undo are
# left out, because an undo of an undo is refused and the record is the owner's own restoring.
_SELECT_RUN_CHANGES = """
SELECT record.owner_id, record.memory_id, record.kind, record.body, record.origin_kind,
       record.origin_id, record.run_id, record.session_id, record.status, record.supersedes_id,
       record.created_at, record.updated_at, record.quote, record.scope,
       record.last_change_id AS change_id, change.operation AS change_operation
FROM dlightrag_memory_records AS record
JOIN dlightrag_memory_operations AS change
  ON change.owner_id = record.owner_id AND change.change_id = record.last_change_id
WHERE record.owner_id = $1 AND record.run_id = $2 AND record.status = 'active'
  AND record.origin_kind IN ('answer_run', 'session_pass')
  AND change.operation IN ('remember', 'fuse')
ORDER BY record.created_at, record.memory_id
LIMIT $3
"""

_SELECT_SESSION_RECORDS = f"""
SELECT {_RECORD_COLUMNS}
FROM dlightrag_memory_records
WHERE owner_id = $1 AND status = 'active' AND session_id = $2 AND origin_kind = $3
ORDER BY updated_at DESC, memory_id DESC
"""  # noqa: S608 - interpolates only the trusted _RECORD_COLUMNS constant

_SELECT_FACTS = f"""
SELECT {_RECORD_COLUMNS}
FROM dlightrag_memory_records
WHERE owner_id = $1 AND status = 'active' AND kind = 'fact'
ORDER BY updated_at DESC, memory_id DESC
LIMIT $2
"""  # noqa: S608 - interpolates only the trusted _RECORD_COLUMNS constant

_SELECT_UNCONSOLIDATED_ACTIVE = f"""
SELECT {_RECORD_COLUMNS}
FROM dlightrag_memory_records
WHERE owner_id = $1 AND status = 'active' AND consolidated_at IS NULL
ORDER BY updated_at DESC, memory_id DESC
LIMIT $2
"""  # noqa: S608 - interpolates only the trusted _RECORD_COLUMNS constant

_SELECT_CONSOLIDATED_ACTIVE = f"""
SELECT {_RECORD_COLUMNS}
FROM dlightrag_memory_records
WHERE owner_id = $1 AND status = 'active' AND consolidated_at IS NOT NULL
ORDER BY updated_at DESC, memory_id DESC
LIMIT $2
"""  # noqa: S608 - interpolates only the trusted _RECORD_COLUMNS constant

_CONSOLIDATION_COUNTS = """
SELECT
    COUNT(*) AS active_count,
    COUNT(*) FILTER (WHERE consolidated_at IS NULL) AS unconsolidated_count
FROM dlightrag_memory_records
WHERE owner_id = $1 AND status = 'active'
"""

_MARK_CONSOLIDATED = """
UPDATE dlightrag_memory_records
SET consolidated_at = NOW()
WHERE owner_id = $1
  AND status = 'active'
  AND memory_id = ANY($2::uuid[])
  AND consolidated_at IS NULL
"""

_SELECT_EXACT = f"""
SELECT {_RECORD_COLUMNS}
FROM dlightrag_memory_records
WHERE owner_id = $1 AND status = 'active'
  AND normalized_body = $2
  AND {_in_scope(4)}
LIMIT $3
"""  # noqa: S608 - interpolates only the trusted _RECORD_COLUMNS constant

_SEARCH_DENSE = f"""
SELECT {_RECORD_COLUMNS}, 1 - (embedding <=> $3::halfvec) AS score
FROM dlightrag_memory_records
WHERE owner_id = $1 AND status = 'active'
  AND embedding_fingerprint = $2
  AND embedding IS NOT NULL
  AND {_in_scope(5)}
ORDER BY embedding <=> $3::halfvec
LIMIT $4
"""  # noqa: S608 - interpolates only the trusted _RECORD_COLUMNS constant


def _uuid(value: str, *, label: str) -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except ValueError as exc:
        raise ValueError(f"{label} must be a canonical UUID") from exc


def _row(row: Any) -> MemoryRecord:
    return MemoryRecord(
        owner_id=str(row["owner_id"]),
        memory_id=str(row["memory_id"]),
        kind=_decode_kind(row["kind"]),
        body=str(row["body"]),
        provenance=MemoryProvenance(
            origin_kind=_decode_origin_kind(row["origin_kind"]),
            origin_id=str(row["origin_id"]),
            run_id=str(row["run_id"]) if row["run_id"] is not None else None,
            session_id=str(row["session_id"]) if row["session_id"] is not None else None,
        ),
        status=_decode_status(row["status"]),
        supersedes_id=str(row["supersedes_id"]) if row["supersedes_id"] is not None else None,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        quote=str(row["quote"]) if row["quote"] is not None else None,
        scope=str(row["scope"]) if row["scope"] is not None else None,
    )


__all__ = ["EmbeddingRebuildStats", "PostgresMemoryStore"]
