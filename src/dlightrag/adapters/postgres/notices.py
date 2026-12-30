# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Notices and their read receipts in PostgreSQL (ADR 0042 §4).

Operational State in a scope of its own, so a database an earlier revision created gains the two
tables when its writer starts, and nothing is reset. A Notice is one row: at most one is open for
an audience and key, which a partial unique index enforces (``NULLS NOT DISTINCT``, because the
deployment's Notices have no owner and a plain unique index would let two of them coexist), and
every opening takes the next value of one sequence, which delivery reads. A raise is one
transaction under a lock on its audience and key: it reads what stands, lets the service decide
what to write, and writes it. Rows carry ``owner_id``, so export and erasure find them without a
list; a reader's receipts name theirs ``reader_owner_id``, which erasure is told of.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Collection
from datetime import datetime, timedelta
from typing import Any

from dlightrag.adapters.postgres.core._migrations import (
    ForeignKeyRequirement,
    IndexRequirement,
    Migration,
    TableRequirement,
    apply_migrations,
    verify_migrations,
)
from dlightrag.adapters.postgres.core._operations import ConnectionPool, PostgresOperationRunner
from dlightrag.adapters.postgres.notices_push import PUSH_MIGRATION, PUSH_SCHEMA_TABLES
from dlightrag.application.notices.core_types import NOTICES_OVERFLOW
from dlightrag.application.notices.errors import NoticesSchemaError
from dlightrag.application.notices.model import (
    Audience,
    Listed,
    NoticeDraft,
    NoticeRecord,
    Reader,
    Severity,
    Target,
    TargetKind,
    Unread,
)
from dlightrag.application.notices.store import Refusal, Standing, Write

NOTICES_MIGRATION_SCOPE = "notices"

_CREATE_SEQUENCE = "CREATE SEQUENCE IF NOT EXISTS dlightrag_notices_opened_seq"

_CREATE_NOTICES = """
CREATE TABLE IF NOT EXISTS dlightrag_notices (
    notice_id       UUID        NOT NULL,
    audience        TEXT        NOT NULL,
    owner_id        TEXT,
    type            TEXT        NOT NULL,
    key             TEXT        NOT NULL,
    severity        TEXT        NOT NULL,
    params          JSONB       NOT NULL,
    target          JSONB,
    opened_seq      BIGINT      NOT NULL,
    opened_at       TIMESTAMPTZ NOT NULL,
    first_raised_at TIMESTAMPTZ NOT NULL,
    last_raised_at  TIMESTAMPTZ NOT NULL,
    occurrences     INTEGER     NOT NULL DEFAULT 1,
    resolved_at     TIMESTAMPTZ,
    resolved_by     TEXT,
    PRIMARY KEY (notice_id),
    CONSTRAINT dlightrag_notices_audience_check CHECK (audience IN ('owner', 'deployment')),
    -- An owner's Notice names its owner, and the deployment's names none.
    CONSTRAINT dlightrag_notices_owner_check CHECK ((audience = 'owner') = (owner_id IS NOT NULL)),
    CONSTRAINT dlightrag_notices_severity_check CHECK (severity IN ('info', 'action', 'alert')),
    CONSTRAINT dlightrag_notices_key_check CHECK (char_length(key) BETWEEN 1 AND 200),
    CONSTRAINT dlightrag_notices_params_check CHECK (jsonb_typeof(params) = 'object'),
    CONSTRAINT dlightrag_notices_occurrences_check CHECK (occurrences >= 1),
    CONSTRAINT dlightrag_notices_resolved_check CHECK (resolved_by IS NULL OR resolved_at IS NOT NULL)
)
"""

_CREATE_READS = """
CREATE TABLE IF NOT EXISTS dlightrag_notice_reads (
    notice_id       UUID        NOT NULL,
    reader_owner_id TEXT        NOT NULL,
    read_at         TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (notice_id, reader_owner_id),
    FOREIGN KEY (notice_id) REFERENCES dlightrag_notices (notice_id) ON DELETE CASCADE
)
"""

_OPEN_KEY_INDEX = IndexRequirement(
    # One open Notice per audience and key, whichever replica raises it.
    "idx_dlightrag_notices_open_key",
    "dlightrag_notices",
    "(audience, owner_id, key) NULLS NOT DISTINCT WHERE resolved_at IS NULL",
    unique=True,
)
_LISTING_INDEX = IndexRequirement(
    # A reader's inbox, newest opening first.
    "idx_dlightrag_notices_listing",
    "dlightrag_notices",
    "(audience, owner_id, opened_seq DESC)",
)
_READS_READER_INDEX = IndexRequirement(
    # Erasure finds an owner's receipts on anyone's Notices.
    "idx_dlightrag_notice_reads_reader",
    "dlightrag_notice_reads",
    "(reader_owner_id)",
)
_INDEXES = (_OPEN_KEY_INDEX, _LISTING_INDEX, _READS_READER_INDEX)

NOTICES_MIGRATIONS = (
    Migration(
        "baseline",
        "Create the Notices, their read receipts, and the Web Push key and subscription tables",
        (
            _CREATE_SEQUENCE,
            _CREATE_NOTICES,
            _CREATE_READS,
            *(index.ddl for index in _INDEXES),
            *PUSH_MIGRATION.statements,
        ),
    ),
)

NOTICES_SCHEMA_TABLES = (
    TableRequirement(
        name="dlightrag_notices",
        columns=(
            "notice_id",
            "audience",
            "owner_id",
            "type",
            "key",
            "severity",
            "params",
            "target",
            "opened_seq",
            "opened_at",
            "first_raised_at",
            "last_raised_at",
            "occurrences",
            "resolved_at",
            "resolved_by",
        ),
        primary_key=("notice_id",),
        checks=(
            "dlightrag_notices_audience_check",
            "dlightrag_notices_owner_check",
            "dlightrag_notices_severity_check",
            "dlightrag_notices_key_check",
            "dlightrag_notices_params_check",
            "dlightrag_notices_occurrences_check",
            "dlightrag_notices_resolved_check",
        ),
    ).with_indexes(_INDEXES),
    TableRequirement(
        name="dlightrag_notice_reads",
        columns=("notice_id", "reader_owner_id", "read_at"),
        primary_key=("notice_id", "reader_owner_id"),
        foreign_keys=(
            ForeignKeyRequirement(columns=("notice_id",), references="dlightrag_notices"),
        ),
    ).with_indexes(_INDEXES),
    *PUSH_SCHEMA_TABLES,
)

_COLUMNS = (
    "n.notice_id, n.audience, n.owner_id, n.type, n.key, n.severity, n.params, n.target, "
    "n.opened_seq, n.opened_at, n.first_raised_at, n.last_raised_at, n.occurrences, "
    "n.resolved_at, n.resolved_by"
)

#: One statement-level reader: a reader's own Notices, and the deployment's when they hold the
#: Action. ``$1`` is the reader's owner and ``$2`` whether they hold it.
_VISIBLE = (
    "((n.audience = 'owner' AND n.owner_id = $1) OR (n.audience = 'deployment' AND $2::boolean))"
)
#: Read since the latest opening: an occurrence does not unread a Notice, an opening does.
_READ = "(r.read_at IS NOT NULL AND r.read_at >= n.opened_at)"

_LOCK = "SELECT pg_advisory_xact_lock(hashtextextended('dlightrag_notices:' || $1, 0))"
_CLOCK = "SELECT clock_timestamp()"

_SELECT_OPEN = f"""
SELECT {_COLUMNS} FROM dlightrag_notices n
WHERE n.audience = $1 AND n.owner_id IS NOT DISTINCT FROM $2::text AND n.key = $3
  AND n.resolved_at IS NULL
"""  # noqa: S608 - only constants are spliced in

_SELECT_RESOLVED = f"""
SELECT {_COLUMNS} FROM dlightrag_notices n
WHERE n.audience = $1 AND n.owner_id IS NOT DISTINCT FROM $2::text AND n.key = $3
  AND n.resolved_at IS NOT NULL
ORDER BY n.resolved_at DESC
LIMIT 1
"""  # noqa: S608 - only constants are spliced in

_COUNT_OPEN = """
SELECT count(*) FROM dlightrag_notices n
WHERE n.audience = $1 AND n.owner_id IS NOT DISTINCT FROM $2::text
  AND n.resolved_at IS NULL AND n.type <> $3
"""

_INSERT = f"""
INSERT INTO dlightrag_notices AS n
    (notice_id, audience, owner_id, type, key, severity, params, target,
     opened_seq, opened_at, first_raised_at, last_raised_at)
VALUES ($1::uuid, $2, $3, $4, $5, $6, $7::jsonb, $8::jsonb,
        nextval('dlightrag_notices_opened_seq'), $9, $9, $9)
RETURNING {_COLUMNS}
"""  # noqa: S608 - only constants are spliced in

# An occurrence counts (unless a reconciliation restates it) and replaces what the Notice says; an opening also takes the next place in
# the sequence and the time, which is what makes it unread again. A reopening clears the
# resolution in the same statement.
_UPDATE = f"""
UPDATE dlightrag_notices AS n
SET severity = $2,
    params = $3::jsonb,
    target = $4::jsonb,
    occurrences = n.occurrences + CASE WHEN $7::boolean THEN 1 ELSE 0 END,
    last_raised_at = $5,
    resolved_at = NULL,
    resolved_by = NULL,
    opened_seq = CASE WHEN $6::boolean THEN nextval('dlightrag_notices_opened_seq') ELSE n.opened_seq END,
    opened_at = CASE WHEN $6::boolean THEN $5 ELSE n.opened_at END
WHERE n.notice_id = $1::uuid
RETURNING {_COLUMNS}
"""  # noqa: S608 - only constants are spliced in

_RESOLVE = """
UPDATE dlightrag_notices n
SET resolved_at = clock_timestamp()
WHERE n.audience = $1 AND n.owner_id IS NOT DISTINCT FROM $2::text AND n.key = $3
  AND n.resolved_at IS NULL
RETURNING 1
"""

_OPEN_FOR_TARGET = """
SELECT n.key FROM dlightrag_notices n
WHERE n.audience = $1 AND n.owner_id IS NOT DISTINCT FROM $2::text
  AND n.resolved_at IS NULL
  AND n.target->>'kind' = $3
  AND ($4::text[] IS NULL OR n.target->>'ref' = ANY($4::text[]))
ORDER BY n.key
"""

_RESOLVE_FOR_TARGET = """
UPDATE dlightrag_notices n
SET resolved_at = clock_timestamp(),
    target = NULL
WHERE n.audience = $1 AND n.owner_id IS NOT DISTINCT FROM $2::text AND n.key = $3
  AND n.resolved_at IS NULL
  AND n.target->>'kind' = $4
  AND ($5::text[] IS NULL OR n.target->>'ref' = ANY($5::text[]))
RETURNING 1
"""

_CLEAR_RESOLVED_TARGET = """
UPDATE dlightrag_notices n
SET target = NULL
WHERE n.notice_id IN (
    SELECT notice_id
    FROM dlightrag_notices
    WHERE audience = $1 AND owner_id IS NOT DISTINCT FROM $2::text
      AND resolved_at IS NOT NULL
      AND target->>'kind' = $3
      AND ($4::text[] IS NULL OR target->>'ref' = ANY($4::text[]))
    ORDER BY notice_id
    FOR NO KEY UPDATE SKIP LOCKED
)
"""

# What a reconciliation may close: the type's open Notices last raised before its fence.
_OPEN_BEFORE = """
SELECT n.audience, n.owner_id, n.key FROM dlightrag_notices n
WHERE n.type = $1 AND n.resolved_at IS NULL AND n.last_raised_at < $2
"""

# The same test again under the key's lock, since a raise may have landed since it was read.
_RESOLVE_STALE = """
UPDATE dlightrag_notices n
SET resolved_at = clock_timestamp()
WHERE n.audience = $1 AND n.owner_id IS NOT DISTINCT FROM $2::text AND n.key = $3
  AND n.resolved_at IS NULL AND n.last_raised_at < $4
RETURNING 1
"""

_SELECT_ONE = f"SELECT {_COLUMNS} FROM dlightrag_notices n WHERE n.notice_id = $1::uuid"  # noqa: S608 - only constants are spliced in

_RESOLVE_BY = """
UPDATE dlightrag_notices
SET resolved_at = clock_timestamp(), resolved_by = $2
WHERE notice_id = $1::uuid AND resolved_at IS NULL
RETURNING 1
"""

_LIST = f"""
SELECT {_COLUMNS}, {_READ} AS was_read
FROM dlightrag_notices n
LEFT JOIN dlightrag_notice_reads r ON r.notice_id = n.notice_id AND r.reader_owner_id = $1
WHERE {_VISIBLE} AND n.type = ANY($3::text[]) AND (n.resolved_at IS NOT NULL) = $4::boolean
  AND ($5::bigint IS NULL OR n.opened_seq < $5)
ORDER BY n.opened_seq DESC
LIMIT $6
"""  # noqa: S608 - only constants are spliced in

_UNREAD_BY_SEVERITY = f"""
SELECT n.severity, count(*) AS notices
FROM dlightrag_notices n
LEFT JOIN dlightrag_notice_reads r ON r.notice_id = n.notice_id AND r.reader_owner_id = $1
WHERE {_VISIBLE} AND n.type = ANY($3::text[]) AND n.resolved_at IS NULL AND NOT {_READ}
GROUP BY n.severity
"""  # noqa: S608 - only constants are spliced in

_MARK_READ = """
INSERT INTO dlightrag_notice_reads (notice_id, reader_owner_id, read_at)
VALUES ($1::uuid, $2, clock_timestamp())
ON CONFLICT (notice_id, reader_owner_id) DO UPDATE SET read_at = EXCLUDED.read_at
"""

_MARK_ALL_READ = f"""
INSERT INTO dlightrag_notice_reads (notice_id, reader_owner_id, read_at)
SELECT n.notice_id, $1, clock_timestamp()
FROM dlightrag_notices n
WHERE {_VISIBLE} AND n.type = ANY($3::text[]) AND n.resolved_at IS NULL AND n.opened_seq <= $4
ON CONFLICT (notice_id, reader_owner_id) DO UPDATE SET read_at = EXCLUDED.read_at
"""  # noqa: S608 - only constants are spliced in

_LOCK_TARGET_FOR_READ = f"""
SELECT n.notice_id, n.type, NOT {_READ} AS is_unread
FROM dlightrag_notices n
LEFT JOIN dlightrag_notice_reads r
  ON r.notice_id = n.notice_id AND r.reader_owner_id = $1
WHERE {_VISIBLE}
  AND n.type = ANY($3::text[])
  AND n.resolved_at IS NULL
  AND n.target->>'kind' = $4
  AND n.target->>'ref' = $5
ORDER BY n.notice_id
FOR NO KEY UPDATE OF n
"""  # noqa: S608 - only constants are spliced in

_INSERT_TARGET_READS = """
INSERT INTO dlightrag_notice_reads (notice_id, reader_owner_id, read_at)
SELECT notice_id, $1, clock_timestamp()
FROM unnest($2::uuid[]) AS u(notice_id)
ON CONFLICT (notice_id, reader_owner_id) DO UPDATE SET read_at = EXCLUDED.read_at
"""

_RESOLVE_BY_IDS = """
UPDATE dlightrag_notices
SET resolved_at = clock_timestamp(),
    resolved_by = $1
WHERE notice_id = ANY($2::uuid[])
  AND resolved_at IS NULL
"""

# An audience that is under its cap again no longer overflows.
_CLEAR_OVERFLOW = """
UPDATE dlightrag_notices o
SET resolved_at = clock_timestamp()
WHERE o.type = $1 AND o.resolved_at IS NULL
  AND (
      SELECT count(*) FROM dlightrag_notices n
      WHERE n.audience = o.audience AND n.owner_id IS NOT DISTINCT FROM o.owner_id
        AND n.resolved_at IS NULL AND n.type <> $1
  ) < $2
"""

_DELETE_SWEPT = """
DELETE FROM dlightrag_notices
WHERE (resolved_at IS NOT NULL AND resolved_at < clock_timestamp() - make_interval(secs => $1))
   OR type <> ALL($2::text[])
RETURNING 1
"""


def _json(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _record(row: Any) -> NoticeRecord:
    return NoticeRecord(
        notice_id=str(row["notice_id"]),
        type=row["type"],
        audience=Audience(row["owner_id"]),
        key=row["key"],
        severity=Severity(row["severity"]),
        params=_json(row["params"]),
        target=Target.from_stored(_json(row["target"])),
        opened_seq=row["opened_seq"],
        opened_at=row["opened_at"],
        first_raised_at=row["first_raised_at"],
        last_raised_at=row["last_raised_at"],
        occurrences=row["occurrences"],
        resolved_at=row["resolved_at"],
        resolved_by=row["resolved_by"],
    )


def _lock_name(audience: Audience, key: str) -> str:
    return f"{audience.kind}|{audience.owner_id or ''}|{key}"


class PGNoticeStore(PostgresOperationRunner):
    """The Notices service's durable storage."""

    def __init__(self, *, pool: ConnectionPool | None = None) -> None:
        super().__init__(pool=pool)

    async def initialize(self, *, validate_only: bool) -> None:
        async def operation(conn: Any) -> None:
            await (verify_migrations if validate_only else apply_migrations)(
                conn,
                scope=NOTICES_MIGRATION_SCOPE,
                migrations=NOTICES_MIGRATIONS,
                tables=NOTICES_SCHEMA_TABLES,
                schema_error=NoticesSchemaError,
            )

        await self._run(operation)

    async def clock(self) -> datetime:
        async def operation(conn: Any) -> datetime:
            return await conn.fetchval(_CLOCK)

        return await self._run(operation)

    async def apply(
        self, draft: NoticeDraft, decide: Callable[[Standing], Write | Refusal]
    ) -> NoticeRecord | Refusal:
        audience = draft.audience

        async def operation(conn: Any) -> NoticeRecord | Refusal:
            async with conn.transaction():
                await conn.execute(_LOCK, _lock_name(audience, draft.key))
                now = await conn.fetchval(_CLOCK)
                where = (str(audience.kind), audience.owner_id, draft.key)
                open_row = await conn.fetchrow(_SELECT_OPEN, *where)
                resolved_row = (
                    None if open_row is not None else await conn.fetchrow(_SELECT_RESOLVED, *where)
                )
                count = (
                    0
                    if open_row is not None
                    else await conn.fetchval(
                        _COUNT_OPEN, str(audience.kind), audience.owner_id, NOTICES_OVERFLOW.name
                    )
                )
                write = decide(
                    Standing(
                        now,
                        None if open_row is None else _record(open_row),
                        None if resolved_row is None else _record(resolved_row),
                        count,
                    )
                )
                if isinstance(write, Refusal):
                    return write
                params = json.dumps(write.draft.params.model_dump(mode="json"))
                target = None if draft.target is None else json.dumps(draft.target.to_json())
                if write.notice_id is None:
                    row = await conn.fetchrow(
                        _INSERT,
                        str(uuid.uuid4()),
                        str(audience.kind),
                        audience.owner_id,
                        draft.type,
                        draft.key,
                        str(write.draft.severity),
                        params,
                        target,
                        now,
                    )
                else:
                    row = await conn.fetchrow(
                        _UPDATE,
                        write.notice_id,
                        str(write.draft.severity),
                        params,
                        target,
                        now,
                        write.opening,
                        write.counted,
                    )
                return _record(row)

        return await self._run_once(operation)

    async def resolve(self, audience: Audience, key: str) -> bool:
        async def operation(conn: Any) -> bool:
            async with conn.transaction():
                await conn.execute(_LOCK, _lock_name(audience, key))
                return bool(
                    await conn.fetchval(_RESOLVE, str(audience.kind), audience.owner_id, key)
                )

        return await self._run(operation)

    async def resolve_target(
        self,
        audience: Audience,
        kind: TargetKind,
        refs: Collection[str] | None = None,
    ) -> int:
        if refs is not None and not refs:
            return 0
        ref_list = None if refs is None else sorted(set(refs))
        kind_text = str(kind)

        async def operation(conn: Any) -> int:
            resolved = 0
            keys = [
                str(row["key"])
                for row in await conn.fetch(
                    _OPEN_FOR_TARGET,
                    str(audience.kind),
                    audience.owner_id,
                    kind_text,
                    ref_list,
                )
            ]
            for key in keys:
                async with conn.transaction():
                    await conn.execute(_LOCK, _lock_name(audience, key))
                    resolved += bool(
                        await conn.fetchval(
                            _RESOLVE_FOR_TARGET,
                            str(audience.kind),
                            audience.owner_id,
                            key,
                            kind_text,
                            ref_list,
                        )
                    )
            await conn.execute(
                _CLEAR_RESOLVED_TARGET,
                str(audience.kind),
                audience.owner_id,
                kind_text,
                ref_list,
            )
            return resolved

        return await self._run(operation)

    async def resolve_absent(
        self,
        notice_type: str,
        keep: Collection[tuple[Audience, str]],
        *,
        raised_before: datetime,
    ) -> int:
        kept = {(audience.owner_id, key) for audience, key in keep}

        async def operation(conn: Any) -> int:
            resolved = 0
            for row in await conn.fetch(_OPEN_BEFORE, notice_type, raised_before):
                if (row["owner_id"], row["key"]) in kept:
                    continue
                # Each under its key's lock, so a raise in flight on it is waited for and its
                # stamp is the one that is read back: a straddling raise is never lost.
                async with conn.transaction():
                    await conn.execute(_LOCK, _lock_name(Audience(row["owner_id"]), row["key"]))
                    resolved += bool(
                        await conn.fetchval(
                            _RESOLVE_STALE,
                            row["audience"],
                            row["owner_id"],
                            row["key"],
                            raised_before,
                        )
                    )
            return resolved

        return await self._run(operation)

    async def get(self, notice_id: str) -> NoticeRecord | None:
        async def operation(conn: Any) -> NoticeRecord | None:
            row = await conn.fetchrow(_SELECT_ONE, notice_id)
            return None if row is None else _record(row)

        return await self._run(operation)

    async def resolve_by(self, notice_id: str, reader: Reader) -> bool:
        async def operation(conn: Any) -> bool:
            return bool(await conn.fetchval(_RESOLVE_BY, notice_id, reader.owner_id))

        return await self._run(operation)

    async def list(
        self,
        reader: Reader,
        *,
        types: Collection[str],
        resolved: bool,
        limit: int,
        before_seq: int | None,
    ) -> tuple[Listed, ...]:
        async def operation(conn: Any) -> tuple[Listed, ...]:
            rows = await conn.fetch(
                _LIST,
                reader.owner_id,
                reader.deployment,
                list(types),
                resolved,
                before_seq,
                limit,
            )
            return tuple(Listed(_record(row), row["was_read"]) for row in rows)

        return await self._run(operation)

    async def unread(self, reader: Reader, *, types: Collection[str]) -> Unread:
        async def operation(conn: Any) -> Unread:
            rows = await conn.fetch(
                _UNREAD_BY_SEVERITY, reader.owner_id, reader.deployment, list(types)
            )
            counts = {Severity(row["severity"]): row["notices"] for row in rows}
            return Unread(
                action=counts.get(Severity.ACTION, 0),
                alert=counts.get(Severity.ALERT, 0),
                info=counts.get(Severity.INFO, 0),
            )

        return await self._run(operation)

    async def mark_read(self, reader: Reader, notice_id: str) -> None:
        async def operation(conn: Any) -> None:
            await conn.execute(_MARK_READ, notice_id, reader.owner_id)

        await self._run(operation)

    async def mark_all_read(
        self, reader: Reader, *, types: Collection[str], up_to_seq: int
    ) -> None:
        async def operation(conn: Any) -> None:
            await conn.execute(
                _MARK_ALL_READ, reader.owner_id, reader.deployment, list(types), up_to_seq
            )

        await self._run(operation)

    async def mark_target_read(
        self,
        reader: Reader,
        *,
        types: Collection[str],
        ending_types: Collection[str],
        kind: TargetKind,
        ref: str,
    ) -> int:
        kind_text = str(kind)
        type_list = list(types)
        ending_set = set(ending_types)

        async def operation(conn: Any) -> int:
            async with conn.transaction():
                rows = await conn.fetch(
                    _LOCK_TARGET_FOR_READ,
                    reader.owner_id,
                    reader.deployment,
                    type_list,
                    kind_text,
                    ref,
                )
                unread_ids = [row["notice_id"] for row in rows if row["is_unread"]]
                ending_ids = [row["notice_id"] for row in rows if row["type"] in ending_set]
                if unread_ids:
                    await conn.execute(_INSERT_TARGET_READS, reader.owner_id, unread_ids)
                if ending_ids:
                    await conn.execute(_RESOLVE_BY_IDS, reader.owner_id, ending_ids)
                return len(unread_ids)

        return await self._run(operation)

    async def sweep(self, *, types: Collection[str], retention: timedelta, cap: int) -> int:
        async def operation(conn: Any) -> int:
            async with conn.transaction():
                await conn.execute(_CLEAR_OVERFLOW, NOTICES_OVERFLOW.name, cap)
                rows = await conn.fetch(_DELETE_SWEPT, retention.total_seconds(), list(types))
                return len(rows)

        return await self._run(operation)


__all__ = [
    "NOTICES_MIGRATIONS",
    "NOTICES_MIGRATION_SCOPE",
    "NOTICES_SCHEMA_TABLES",
    "PGNoticeStore",
]
