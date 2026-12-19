# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Runtime Policy persistence mixed into PGRunStore."""

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from dlightrag.adapters.postgres.core._locks import advisory_lock_key
from dlightrag.application.policies.service import (
    HISTORY_KEEP,
    HISTORY_KEEP_DAYS,
    UNWRITTEN,
    PolicyChange,
    PolicyVersionConflict,
    StoredPolicy,
    version_of,
)

_SELECT_POLICY = """
SELECT value::text AS value, updated_at, updated_by
FROM dlightrag_runtime_policies
WHERE key = $1
"""

# The document is replaced whole and the last write stands, whoever wrote the one before. A write is
# always later than the one it replaces, even within one microsecond of the clock, so the time names one
# state of the policy and a version read from it never names two.
_UPSERT_POLICY = """
INSERT INTO dlightrag_runtime_policies (key, value, updated_at, updated_by)
VALUES ($1, $2::jsonb, clock_timestamp(), $3)
ON CONFLICT (key) DO UPDATE
SET value = EXCLUDED.value,
    updated_at = GREATEST(
        EXCLUDED.updated_at, dlightrag_runtime_policies.updated_at + INTERVAL '1 microsecond'
    ),
    updated_by = EXCLUDED.updated_by
RETURNING value::text AS value, updated_at, updated_by
"""

_INSERT_CHANGE = """
INSERT INTO dlightrag_runtime_policy_changes (key, changed_at, changed_by, previous, value)
VALUES ($1, $2, $3, $4::jsonb, $5::jsonb)
"""

# A policy restored to what the code says holds no row: it follows the code from then on, so that a default the
# code changes later reaches it, which a stored copy of the old default would never.
_DELETE_POLICY = """
DELETE FROM dlightrag_runtime_policies WHERE key = $1
RETURNING value::text AS value
"""

_CLOCK = "SELECT clock_timestamp()"

# What a policy's history keeps: its newest ``$2`` changes and none older than ``$3`` days. Run in the write
# that adds a change, so a deployment that never writes a policy again keeps what it has until it does.
_PRUNE_CHANGES = """
DELETE FROM dlightrag_runtime_policy_changes
WHERE key = $1
  AND (
    changed_at < clock_timestamp() - make_interval(days => $3)
    OR change_id NOT IN (
        SELECT change_id FROM dlightrag_runtime_policy_changes
        WHERE key = $1 ORDER BY change_id DESC LIMIT $2
    )
  )
"""

_SELECT_CHANGES = """
SELECT change_id, changed_at, changed_by, previous::text AS previous, value::text AS value
FROM dlightrag_runtime_policy_changes
WHERE key = $1 AND ($3::bigint IS NULL OR change_id < $3)
ORDER BY change_id DESC
LIMIT $2
"""


def _stored_policy(row: Any) -> StoredPolicy:
    return StoredPolicy(
        value=json.loads(row["value"]),
        updated_at=row["updated_at"],
        updated_by=str(row["updated_by"]),
    )


def _change(row: Any) -> PolicyChange:
    return PolicyChange(
        change_id=int(row["change_id"]),
        changed_at=row["changed_at"],
        changed_by=str(row["changed_by"]),
        previous=None if row["previous"] is None else json.loads(row["previous"]),
        value=None if row["value"] is None else json.loads(row["value"]),
    )


class PolicyRunStoreMixin:
    """Runtime Policy operations on PGRunStore.

    A policy is one row read by its key whenever a request needs it. Nothing is cached and no
    process is told of a change, so every process reads what was last written.
    """

    _run_read: Callable[..., Awaitable[Any]]
    _run_write: Callable[..., Awaitable[Any]]

    async def read_runtime_policy(self, key: str) -> StoredPolicy | None:
        """The document last written under ``key``, or None when none ever was."""

        async def _operation(conn: Any) -> StoredPolicy | None:
            row = await conn.fetchrow(_SELECT_POLICY, key)
            return None if row is None else _stored_policy(row)

        return await self._run_read(_operation)

    async def write_runtime_policy(
        self,
        key: str,
        value: Mapping[str, Any],
        actor: str,
        *,
        expected_version: str | None = None,
        previous_if_unwritten: Mapping[str, Any] | None = None,
    ) -> StoredPolicy:
        """Replace the document under ``key`` whole, naming who wrote it, and keep the change in its history.

        Writers of one key take turns: the version is read, compared and replaced under a lock that is the
        key's own, so two writers that read the same version cannot both succeed, the first time a policy is
        written included (there is no row yet to lock then). The history row is written in the same
        transaction, so a document that is stored always has its change recorded and the reverse.
        """
        document = json.dumps(value, ensure_ascii=False)

        async def _operation(conn: Any) -> StoredPolicy:
            async with conn.transaction():
                await conn.execute(
                    "SELECT pg_advisory_xact_lock($1)",
                    advisory_lock_key("dlightrag_runtime_policy", key),
                )
                current = await conn.fetchrow(_SELECT_POLICY, key)
                if expected_version is not None:
                    held = UNWRITTEN if current is None else version_of(current["updated_at"])
                    if held != expected_version:
                        raise PolicyVersionConflict(
                            None if current is None else _stored_policy(current)
                        )
                row = await conn.fetchrow(_UPSERT_POLICY, key, document, actor)
                previous = (
                    current["value"]
                    if current is not None
                    else (
                        None
                        if previous_if_unwritten is None
                        else json.dumps(previous_if_unwritten, ensure_ascii=False)
                    )
                )
                await conn.execute(
                    _INSERT_CHANGE, key, row["updated_at"], actor, previous, row["value"]
                )
                await conn.execute(_PRUNE_CHANGES, key, HISTORY_KEEP, HISTORY_KEEP_DAYS)
                return _stored_policy(row)

        return await self._run_write(_operation)

    async def restore_runtime_policy_default(
        self, key: str, actor: str, *, expected_version: str | None = None
    ) -> bool:
        """Delete the document under ``key``, so the policy follows what the code says, and keep it in its history.

        Under the same lock, and with the same version check, as a write. The history row records the document
        that was replaced and no document after it. Returns whether there was a document to delete: a policy
        that holds none already follows the code, and nothing is recorded.
        """

        async def _operation(conn: Any) -> bool:
            async with conn.transaction():
                await conn.execute(
                    "SELECT pg_advisory_xact_lock($1)",
                    advisory_lock_key("dlightrag_runtime_policy", key),
                )
                current = await conn.fetchrow(_SELECT_POLICY, key)
                if expected_version is not None:
                    held = UNWRITTEN if current is None else version_of(current["updated_at"])
                    if held != expected_version:
                        raise PolicyVersionConflict(
                            None if current is None else _stored_policy(current)
                        )
                if current is None:
                    return False
                removed = await conn.fetchrow(_DELETE_POLICY, key)
                changed_at = await conn.fetchval(_CLOCK)
                await conn.execute(_INSERT_CHANGE, key, changed_at, actor, removed["value"], None)
                await conn.execute(_PRUNE_CHANGES, key, HISTORY_KEEP, HISTORY_KEEP_DAYS)
                return True

        return await self._run_write(_operation)

    async def read_runtime_policy_changes(
        self, key: str, limit: int, before: int | None = None
    ) -> Sequence[PolicyChange]:
        """The newest ``limit`` changes of ``key``, newest first; with ``before``, only those older than that one."""

        async def _operation(conn: Any) -> list[PolicyChange]:
            return [_change(row) for row in await conn.fetch(_SELECT_CHANGES, key, limit, before)]

        return await self._run_read(_operation)
