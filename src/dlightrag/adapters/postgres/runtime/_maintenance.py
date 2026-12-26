# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Sweep, compaction, retention pruning, deletion, and active-run scan mixin for PGRunStore."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from typing import Any, cast

import asyncpg

from dlightrag.adapters.postgres.runtime._records import (
    _ABANDONED_ERROR_MESSAGE,
    _BATCH_LIMIT,
    _FINALIZE_UNLEASED,
    FINISHED_RUN_GRACE_SECONDS,
    _json_value,
    _require_owner,
)
from dlightrag.engine.evidence.model import EVIDENCE_SCHEMA_REVISION
from dlightrag.engine.runtime.contracts import RunKind
from dlightrag.engine.runtime.policy import (
    MAX_RECLAIMS_WITHOUT_PROGRESS,
    RUN_ABANDONED_ERROR_KIND,
)
from dlightrag.engine.runtime.records import (
    DeletedRun,
    DeletedSession,
    RunDeletion,
    SweepOutcome,
    parse_run_id,
)

_ACTIVE_REQUIREMENTS_FRONTIER = """
SELECT created_at, run_id
FROM dlightrag_runs
WHERE run_kind IN ('answer', 'retrieval')
  AND status IN ('queued', 'running')
  AND cancel_requested_at IS NULL
  AND NOT (status = 'running' AND lease_expires_at < NOW()
           AND reclaims_without_progress >= $1)
ORDER BY created_at DESC, run_id DESC
LIMIT 1
"""
_ACTIVE_REQUIREMENTS_FIRST_PAGE = """
SELECT created_at, run_id, run_kind, prepared_input_json
FROM dlightrag_runs
WHERE run_kind IN ('answer', 'retrieval')
  AND status IN ('queued', 'running')
  AND cancel_requested_at IS NULL
  AND NOT (status = 'running' AND lease_expires_at < NOW()
           AND reclaims_without_progress >= $1)
  AND (created_at, run_id) <= ($2::timestamptz, $3::uuid)
ORDER BY created_at, run_id
LIMIT $4
"""
_ACTIVE_REQUIREMENTS_AFTER = """
SELECT created_at, run_id, run_kind, prepared_input_json
FROM dlightrag_runs
WHERE run_kind IN ('answer', 'retrieval')
  AND status IN ('queued', 'running')
  AND cancel_requested_at IS NULL
  AND NOT (status = 'running' AND lease_expires_at < NOW()
           AND reclaims_without_progress >= $1)
  AND (created_at, run_id) <= ($2::timestamptz, $3::uuid)
  AND (created_at, run_id) > ($4::timestamptz, $5::uuid)
ORDER BY created_at, run_id
LIMIT $6
"""

_SELECT_CANCEL_PENDING = """
SELECT owner_id, run_id
FROM dlightrag_runs
WHERE cancel_requested_at IS NOT NULL
  AND status IN ('queued', 'running')
  AND (lease_expires_at IS NULL OR lease_expires_at < NOW())
ORDER BY updated_at
LIMIT $1
FOR UPDATE SKIP LOCKED
"""

_SELECT_RUN_DIGESTS = """
SELECT owner_id, digest
FROM dlightrag_answer_run_artifacts
WHERE (owner_id, run_id) IN (SELECT * FROM unnest($1::text[], $2::uuid[]))
UNION
SELECT owner_id, blob_digest AS digest
FROM dlightrag_answer_resources
WHERE (owner_id, run_id) IN (SELECT * FROM unnest($1::text[], $2::uuid[]))
  AND blob_digest IS NOT NULL
"""

_DELETE_RUNS = """
DELETE FROM dlightrag_runs
WHERE (owner_id, run_id) IN (SELECT * FROM unnest($1::text[], $2::uuid[]))
RETURNING owner_id, run_id, run_kind
"""

_SELECT_RUN_AGENT_SESSIONS = """
SELECT owner_id, agent_session_id AS session_id
FROM dlightrag_answer_run_routing
WHERE (owner_id, run_id) IN (SELECT * FROM unnest($1::text[], $2::uuid[]))
UNION
SELECT owner_id, child_session_id AS session_id
FROM dlightrag_answer_child_sessions
WHERE (owner_id, run_id) IN (SELECT * FROM unnest($1::text[], $2::uuid[]))
"""

_LOCK_AGENT_SESSION_CANDIDATES = """
SELECT owner_id, session_id
FROM dlightrag_agent_sessions
WHERE (owner_id, session_id) IN (
    SELECT * FROM unnest($1::text[], $2::uuid[])
)
ORDER BY owner_id, session_id
FOR UPDATE
"""

_DELETE_UNREFERENCED_AGENT_SESSIONS = """
DELETE FROM dlightrag_agent_sessions AS sessions
WHERE (sessions.owner_id, sessions.session_id) IN (
    SELECT * FROM unnest($1::text[], $2::uuid[])
)
AND NOT EXISTS (
    SELECT 1 FROM dlightrag_answer_run_routing AS routing
    WHERE routing.owner_id = sessions.owner_id
      AND routing.agent_session_id = sessions.session_id
)
RETURNING sessions.owner_id, sessions.session_id::text AS session_id
"""

# Retention order: references first, then blob chunks/metadata only when no
# run/resource reference remains. Resources cascade with their run; orphan
# reference rows are gone with the run row too.
_DELETE_UNREFERENCED_BLOBS = """
WITH referenced AS (
    SELECT DISTINCT owner_id, digest FROM dlightrag_answer_run_artifacts
    UNION
    SELECT DISTINCT owner_id, blob_digest AS digest FROM dlightrag_answer_resources
        WHERE blob_digest IS NOT NULL
), candidates AS (
    SELECT b.owner_id, b.digest
    FROM dlightrag_blobs AS b
    WHERE (b.owner_id, b.digest) IN (SELECT * FROM unnest($1::text[], $2::text[]))
      AND NOT EXISTS (
          SELECT 1 FROM referenced AS r
          WHERE r.owner_id = b.owner_id AND r.digest = b.digest
      )
    FOR UPDATE SKIP LOCKED
), deleted AS (
    DELETE FROM dlightrag_blobs AS b
    USING candidates AS c
    WHERE b.owner_id = c.owner_id AND b.digest = c.digest
    RETURNING 1
)
SELECT count(*)::int FROM deleted
"""

_SELECT_EXPIRED_RUNS = """
SELECT runs.owner_id, runs.run_id
FROM dlightrag_runs AS runs
WHERE runs.status IN ('succeeded', 'failed', 'cancelled')
  AND runs.purge_after <= NOW()
ORDER BY runs.purge_after
LIMIT $1
FOR UPDATE OF runs SKIP LOCKED
"""

_SELECT_TRIMMABLE_RUNS = """
SELECT owner_id, run_id
FROM dlightrag_runs
WHERE status IN ('succeeded', 'failed', 'cancelled')
  AND purge_after <= NOW()
  AND events_trimmed_at IS NULL
ORDER BY purge_after
LIMIT $1
FOR UPDATE SKIP LOCKED
"""

# Driven by the two tiny partial indexes on non-empty working state rather than scanning
# every finished Run in the retention window: cleared rows leave both indexes immediately.
_SELECT_WORKING_STATE_RUNS = """
WITH candidate_runs AS (
    SELECT owner_id, run_id
    FROM dlightrag_answer_child_sessions
    WHERE host_state_json <> '{}'::jsonb
    UNION
    SELECT owner_id, run_id
    FROM dlightrag_answer_child_operations
    WHERE outcome_json <> '{}'::jsonb
)
SELECT runs.owner_id, runs.run_id
FROM candidate_runs AS c
JOIN dlightrag_runs AS runs
  ON runs.owner_id = c.owner_id AND runs.run_id = c.run_id
WHERE runs.status IN ('succeeded', 'failed', 'cancelled')
  AND runs.finished_at IS NOT NULL
  AND runs.finished_at <= NOW() - make_interval(secs => $1::double precision)
ORDER BY runs.finished_at
LIMIT $2
FOR UPDATE OF runs SKIP LOCKED
"""

# The host state a child ran on and the outcome each control returned belong to the live
# Run: steering, continuing and cancelling a child are refused once it is over, and no
# reader surfaces either. Clearing them leaves the columns a reader does surface.
_CLEAR_RUN_HOST_STATE = """
UPDATE dlightrag_answer_child_sessions
SET host_state_json = '{}'::jsonb
WHERE owner_id = $1 AND run_id = $2 AND host_state_json <> '{}'::jsonb
"""

_CLEAR_RUN_OPERATION_OUTCOMES = """
UPDATE dlightrag_answer_child_operations
SET outcome_json = '{}'::jsonb
WHERE owner_id = $1 AND run_id = $2 AND outcome_json <> '{}'::jsonb
"""

# A row the compaction can slim is one this code reads: Evidence of the current schema revision,
# whose passages are a list.
_COMPACTABLE_EVIDENCE = """(
    convert_from(evidence.content, 'UTF8')::jsonb ->> 'revision' = $3
    AND jsonb_typeof(convert_from(evidence.content, 'UTF8')::jsonb -> 'passages') = 'array'
)"""

# Driven by idx_dlightrag_runs_evidence_compaction (WHERE finished_at IS NOT NULL AND
# evidence_compacted_at IS NULL): once a finished Run past the grace period is checked and
# compacted, evidence_compacted_at is stamped so historical Runs are never re-scanned.
_SELECT_UNCHECKED_FINISHED_RUNS = """
SELECT owner_id, run_id
FROM dlightrag_runs
WHERE status IN ('succeeded', 'failed', 'cancelled')
  AND finished_at IS NOT NULL
  AND evidence_compacted_at IS NULL
  AND finished_at <= NOW() - make_interval(secs => $1::double precision)
ORDER BY finished_at
LIMIT $2
FOR UPDATE SKIP LOCKED
"""

# Compact a whole batch of finished Runs' evidence logs in place: every row but the newest of its
# session loses the passage text of chunks the answer did not cite, and keeps everything a
# citation is made of. Returns the distinct Runs that actually had at least one row slimmed.
_COMPACT_RUNS_EVIDENCE_BATCH = f"""
WITH target_runs AS (
    SELECT owner_id, run_id
    FROM unnest($1::text[], $2::uuid[]) AS t(owner_id, run_id)
),
cited AS (
    SELECT runs.owner_id,
           runs.run_id,
           COALESCE(
               array_agg(DISTINCT cited_chunk.id) FILTER (WHERE cited_chunk.id IS NOT NULL),
               ARRAY[]::text[]
           ) AS ids
    FROM target_runs
    JOIN dlightrag_runs AS runs
      ON runs.owner_id = target_runs.owner_id AND runs.run_id = target_runs.run_id
    LEFT JOIN LATERAL (
        SELECT jsonb_path_query(runs.result_json, '$.sources[*].cited_chunk_ids[*]') #>> '{{}}' AS id
        UNION ALL
        SELECT jsonb_path_query(
                   runs.result_json, '$.artifact_sources.*[*].cited_chunk_ids[*]'
               ) #>> '{{}}'
    ) AS cited_chunk ON cited_chunk.id IS NOT NULL
    GROUP BY runs.owner_id, runs.run_id
),
newest AS (
    SELECT DISTINCT ON (evidence.owner_id, evidence.run_id, evidence.session_id)
           evidence.owner_id, evidence.run_id, evidence.session_id,
           evidence.intent_id, evidence.result_ordinal
    FROM dlightrag_answer_evidence AS evidence
    JOIN target_runs
      ON target_runs.owner_id = evidence.owner_id AND target_runs.run_id = evidence.run_id
    ORDER BY evidence.owner_id, evidence.run_id, evidence.session_id,
             evidence.created_at DESC, evidence.result_ordinal DESC
),
compactable AS (
    SELECT evidence.owner_id, evidence.run_id, evidence.session_id,
           evidence.intent_id, evidence.result_ordinal,
           convert_from(evidence.content, 'UTF8')::jsonb AS document
    FROM dlightrag_answer_evidence AS evidence
    JOIN target_runs
      ON target_runs.owner_id = evidence.owner_id AND target_runs.run_id = evidence.run_id
    WHERE NOT evidence.content_slimmed
      AND CASE
          WHEN NOT EXISTS (
              SELECT 1
              FROM newest
              WHERE newest.owner_id = evidence.owner_id
                AND newest.run_id = evidence.run_id
                AND newest.session_id = evidence.session_id
                AND newest.intent_id = evidence.intent_id
                AND newest.result_ordinal = evidence.result_ordinal
          ) THEN {_COMPACTABLE_EVIDENCE}
          ELSE FALSE
      END
),
updated AS (
    UPDATE dlightrag_answer_evidence AS target
    SET content = convert_to(
            jsonb_set(
                compactable.document,
                '{{passages}}',
                (
                    SELECT COALESCE(
                               jsonb_agg(
                                   CASE
                                       WHEN NOT (chunk ->> 'chunk_id' = ANY (cited.ids))
                                       THEN jsonb_set(chunk, '{{text}}', '""')
                                       ELSE chunk
                                   END
                               ),
                               '[]'::jsonb
                           )
                    FROM jsonb_array_elements(compactable.document -> 'passages') AS chunk
                )
            )::text,
            'UTF8'
        ),
        content_slimmed = TRUE
    FROM compactable
    JOIN cited
      ON cited.owner_id = compactable.owner_id AND cited.run_id = compactable.run_id
    WHERE target.owner_id = compactable.owner_id
      AND target.run_id = compactable.run_id
      AND target.session_id = compactable.session_id
      AND target.intent_id = compactable.intent_id
      AND target.result_ordinal = compactable.result_ordinal
    RETURNING target.owner_id, target.run_id
)
SELECT DISTINCT owner_id, run_id FROM updated
"""  # noqa: S608 - joins only the constant _COMPACTABLE_EVIDENCE

_MARK_EVIDENCE_COMPACTED = """
UPDATE dlightrag_runs
SET evidence_compacted_at = NOW()
WHERE (owner_id, run_id) IN (SELECT * FROM unnest($1::text[], $2::uuid[]))
"""

_DELETE_EVENTS_FOR_RUNS = """
DELETE FROM dlightrag_run_events
WHERE (owner_id, run_id) IN (SELECT * FROM unnest($1::text[], $2::uuid[]))
"""

_NOTICES_TABLE_EXISTS = "SELECT to_regclass('dlightrag_notices') IS NOT NULL"

_RESOLVE_HUMAN_WAIT_NOTICES = """
UPDATE dlightrag_notices AS n
SET resolved_at = clock_timestamp()
FROM unnest($1::text[], $2::uuid[]) AS settled(owner_id, run_id)
WHERE n.audience = 'owner'
  AND n.owner_id = settled.owner_id
  AND n.key = 'run.waiting_for_human:' || settled.run_id::text
  AND n.resolved_at IS NULL
"""

_MARK_EVENTS_TRIMMED = """
UPDATE dlightrag_runs
SET events_trimmed_at = NOW(),
    updated_at = NOW()
WHERE (owner_id, run_id) IN (SELECT * FROM unnest($1::text[], $2::uuid[]))
"""


def _deleted_runs(rows: Sequence[Any]) -> tuple[DeletedRun, ...]:
    """Project RETURNING identities into the storage-neutral deletion record."""
    return tuple(
        DeletedRun(
            owner_id=str(row["owner_id"]),
            run_id=str(row["run_id"]),
            run_kind=cast(RunKind, str(row["run_kind"])),
        )
        for row in rows
    )


def _digest_pairs(rows: Sequence[Any]) -> tuple[list[str], list[str]]:
    """Split reference rows into parallel owner and digest lists."""
    owners: list[str] = []
    digests: list[str] = []
    for row in rows:
        owners.append(str(row["owner_id"]))
        digests.append(str(row["digest"]))
    return owners, digests


def _session_pairs(rows: Sequence[Any]) -> list[tuple[str, Any]]:
    """The ``(owner, Session)`` a run deletion's routing and child rows name."""
    return [(str(row["owner_id"]), row["session_id"]) for row in rows]


async def _delete_unreferenced_agent_sessions(
    conn: Any, sessions: Iterable[tuple[str, Any]]
) -> tuple[DeletedSession, ...]:
    """Delete the candidate Sessions no routed Run references, and name the ones that went.

    The one statement that deletes an Agent Session's row, which every path that can leave a
    Session unreferenced goes through (a run deletion, the retention prune, a conversation
    deletion), so none can remove a row and not say so. The caller reclaims the files the
    Session's heads held, so only a Session this statement removed is reported: one a surviving
    Run (a fork's) still routes to keeps its trees.
    """
    candidates = {(str(owner), uuid.UUID(str(session_id))) for owner, session_id in sessions}
    if not candidates:
        return ()
    ordered = sorted(candidates, key=lambda item: (item[0], str(item[1])))
    owners = [owner for owner, _session_id in ordered]
    session_ids = [session_id for _owner, session_id in ordered]
    await conn.fetch(_LOCK_AGENT_SESSION_CANDIDATES, owners, session_ids)
    deleted = await conn.fetch(_DELETE_UNREFERENCED_AGENT_SESSIONS, owners, session_ids)
    return tuple(
        sorted(
            (
                DeletedSession(owner_id=str(row["owner_id"]), session_id=str(row["session_id"]))
                for row in deleted
            ),
            key=lambda session: (session.owner_id, session.session_id),
        )
    )


async def _try_delete_unreferenced(
    conn: Any, owners: Sequence[str], digests: Sequence[str]
) -> int | None:
    """Delete one savepointed blob batch, or None when a concurrent reference wins."""
    try:
        async with conn.transaction():
            deleted = await conn.fetchval(_DELETE_UNREFERENCED_BLOBS, owners, digests)
    # Only RestrictViolationError (SQLSTATE 23001) is a lost race, and it is the PostgreSQL 19
    # report, the version this product requires, of deleting a row that an `ON DELETE RESTRICT`
    # reference still holds. PostgreSQL 17 reports the same event as ForeignKeyViolationError
    # (23503), which is not caught here: a server older than 19 is refused at start, so this keeps
    # no fallback for it, and the missing 23503 is no oversight. Any other PostgresError is a fault.
    except asyncpg.RestrictViolationError:
        return None
    except asyncpg.PostgresError:
        raise
    return int(deleted or 0)


async def _delete_unreferenced(conn: Any, owners: Sequence[str], digests: Sequence[str]) -> int:
    """Delete blobs no run or resource still references, yielding to concurrent links.

    Each delete runs inside its own savepoint. A RESTRICT raised by a reference
    that beat the reference check must not abort the caller's transaction, or the
    run deletion it already performed would silently roll back and retention would
    never advance past a contended batch. One contended blob must not shield the
    rest either, so a failed batch is retried digest by digest.
    """
    if not owners:
        return 0
    deleted = await _try_delete_unreferenced(conn, owners, digests)
    if deleted is not None:
        return deleted
    if len(owners) == 1:
        return 0
    survivors = 0
    for owner, digest in zip(owners, digests, strict=True):
        survivors += await _try_delete_unreferenced(conn, [owner], [digest]) or 0
    return survivors


class MaintenanceRunStoreMixin:
    """Sweep, compaction, pruning, deletion, and active-run scan methods mixed into PGRunStore."""

    _run_read: Callable[[Callable[[Any], Awaitable[Any]]], Awaitable[Any]]
    _run_write: Callable[[Callable[[Any], Awaitable[Any]]], Awaitable[Any]]

    async def delete_runs_in(
        self, conn: Any, *, owner_id: str, run_ids: Sequence[str]
    ) -> RunDeletion:
        """Delete owned runs and orphaned blobs inside a caller-owned transaction.

        The composition seam a linked table uses so deleting its own rows and the
        runs they referenced is one atomic act; a lease-fenced worker can no
        longer append to a run whose row disappeared.
        """
        owner = _require_owner(owner_id)
        run_uuids = [parsed for parsed in (parse_run_id(value) for value in run_ids) if parsed]
        if not run_uuids:
            return RunDeletion(runs=0, artifacts=0)
        owners = [owner] * len(run_uuids)
        pairs = await conn.fetch(_SELECT_RUN_DIGESTS, owners, run_uuids)
        session_rows = await conn.fetch(_SELECT_RUN_AGENT_SESSIONS, owners, run_uuids)
        deleted_rows = await conn.fetch(_DELETE_RUNS, owners, run_uuids)
        sessions = await _delete_unreferenced_agent_sessions(conn, _session_pairs(session_rows))
        artifacts = await _delete_unreferenced(conn, *_digest_pairs(pairs))
        deleted = _deleted_runs(deleted_rows)
        return RunDeletion(
            runs=len(deleted), artifacts=artifacts, deleted=deleted, sessions=sessions
        )

    async def delete_unreferenced_sessions_in(
        self, conn: Any, *, sessions: Iterable[tuple[str, str]]
    ) -> tuple[DeletedSession, ...]:
        """Delete the given ``(owner, Session)`` pairs no routed Run references any more.

        The composition seam for a caller whose own deletion (a conversation's, which routes a
        Session by its own row rather than through a Run) can leave a Session unreferenced: the
        same statement a run deletion uses, in the caller's transaction, naming the Sessions whose
        rows went so that their files are reclaimed.
        """
        return await _delete_unreferenced_agent_sessions(conn, sessions)

    async def iter_active_run_requirements(
        self,
        *,
        page_size: int = _BATCH_LIMIT,
    ) -> AsyncIterator[Mapping[str, Any]]:
        """Stream active-run compatibility facts in bounded keyset pages."""
        cap = max(1, min(int(page_size), _BATCH_LIMIT))

        async def _frontier(conn: Any) -> Any:
            return await conn.fetchrow(
                _ACTIVE_REQUIREMENTS_FRONTIER,
                MAX_RECLAIMS_WITHOUT_PROGRESS,
            )

        upper = await self._run_read(_frontier)
        if upper is None:
            return
        upper_position = (upper["created_at"], upper["run_id"])
        position: tuple[Any, Any] | None = None
        while True:

            async def _page(
                conn: Any,
                after: tuple[Any, Any] | None = position,
            ) -> list[Any]:
                if after is None:
                    return await conn.fetch(
                        _ACTIVE_REQUIREMENTS_FIRST_PAGE,
                        MAX_RECLAIMS_WITHOUT_PROGRESS,
                        *upper_position,
                        cap,
                    )
                return await conn.fetch(
                    _ACTIVE_REQUIREMENTS_AFTER,
                    MAX_RECLAIMS_WITHOUT_PROGRESS,
                    *upper_position,
                    *after,
                    cap,
                )

            rows = await self._run_read(_page)
            if not rows:
                return
            for row in rows:
                yield {
                    "run_kind": str(row["run_kind"]),
                    "prepared_input": _json_value(row["prepared_input_json"]),
                }
            if len(rows) < cap:
                return
            next_position = (rows[-1]["created_at"], rows[-1]["run_id"])
            if position is not None and next_position <= position:
                raise RuntimeError("active-run requirement cursor did not advance")
            position = next_position

    async def sweep_once(self) -> SweepOutcome:
        """Finalize cancel-pending and reclaim-poisoned rows without a slot."""

        async def _operation(conn: Any) -> SweepOutcome:
            async with conn.transaction():
                settled_owners: list[str] = []
                settled_run_ids: list[Any] = []
                pending = await conn.fetch(_SELECT_CANCEL_PENDING, _BATCH_LIMIT)
                cancelled = 0
                if pending:
                    owners = [row["owner_id"] for row in pending]
                    run_ids = [row["run_id"] for row in pending]
                    cancelled = await conn.fetchval(
                        _FINALIZE_UNLEASED,
                        owners,
                        run_ids,
                        "cancelled",
                        None,
                        None,
                        "done",
                        json.dumps({"status": "cancelled"}),
                    )
                    if cancelled:
                        settled_owners.extend(owners)
                        settled_run_ids.extend(run_ids)
                poisoned = await conn.fetch(
                    "SELECT owner_id, run_id FROM dlightrag_runs"
                    " WHERE status = 'running' AND lease_expires_at < NOW()"
                    " AND reclaims_without_progress >= $1"
                    " AND cancel_requested_at IS NULL"
                    " ORDER BY updated_at LIMIT $2"
                    " FOR UPDATE SKIP LOCKED",
                    MAX_RECLAIMS_WITHOUT_PROGRESS,
                    _BATCH_LIMIT,
                )
                abandoned = 0
                if poisoned:
                    owners = [row["owner_id"] for row in poisoned]
                    run_ids = [row["run_id"] for row in poisoned]
                    abandoned = await conn.fetchval(
                        _FINALIZE_UNLEASED,
                        owners,
                        run_ids,
                        "failed",
                        RUN_ABANDONED_ERROR_KIND,
                        _ABANDONED_ERROR_MESSAGE,
                        "error",
                        json.dumps(
                            {
                                "kind": RUN_ABANDONED_ERROR_KIND,
                                "message": _ABANDONED_ERROR_MESSAGE,
                            }
                        ),
                    )
                    if abandoned:
                        settled_owners.extend(owners)
                        settled_run_ids.extend(run_ids)
                if settled_run_ids and await conn.fetchval(_NOTICES_TABLE_EXISTS):
                    await conn.execute(
                        _RESOLVE_HUMAN_WAIT_NOTICES,
                        settled_owners,
                        settled_run_ids,
                    )
                return SweepOutcome(cancelled=int(cancelled), abandoned=int(abandoned))

        return await self._run_write(_operation)

    async def clear_finished_run_working_state(self) -> int:
        """Drop what a finished Run's children ran on, one batch of Runs at a time.

        Driven from partial indexes on non-empty working state so historical Runs
        whose children are already cleared are never re-scanned.
        """

        async def _operation(conn: Any) -> int:
            async with conn.transaction():
                runs = await conn.fetch(
                    _SELECT_WORKING_STATE_RUNS,
                    FINISHED_RUN_GRACE_SECONDS,
                    _BATCH_LIMIT,
                )
                for run in runs:
                    await conn.execute(_CLEAR_RUN_HOST_STATE, run["owner_id"], run["run_id"])
                    await conn.execute(
                        _CLEAR_RUN_OPERATION_OUTCOMES, run["owner_id"], run["run_id"]
                    )
                return len(runs)

        return await self._run_write(_operation)

    async def compact_evidence_logs(self) -> int:
        """Drop the passage text no answer cited, one batch of finished Runs at a time.

        Tracks ``evidence_compacted_at`` on ``dlightrag_runs`` via a partial index so
        already-checked terminal Runs (including single-row and non-current-revision Runs)
        are never re-scanned on subsequent hourly sweeps. Returns the count of Runs whose
        evidence rows were actually compacted in this call.
        """

        async def _operation(conn: Any) -> int:
            compacted = 0
            while True:
                async with conn.transaction():
                    runs = await conn.fetch(
                        _SELECT_UNCHECKED_FINISHED_RUNS,
                        FINISHED_RUN_GRACE_SECONDS,
                        _BATCH_LIMIT,
                    )
                    if not runs:
                        return compacted
                    owners = [row["owner_id"] for row in runs]
                    run_ids = [row["run_id"] for row in runs]
                    updated_runs = await conn.fetch(
                        _COMPACT_RUNS_EVIDENCE_BATCH,
                        owners,
                        run_ids,
                        EVIDENCE_SCHEMA_REVISION,
                    )
                    await conn.execute(_MARK_EVIDENCE_COMPACTED, owners, run_ids)
                    compacted += len(updated_runs)
                    if compacted > 0 or len(runs) < _BATCH_LIMIT:
                        return compacted

        return await self._run_write(_operation)

    async def trim_expired_event_logs(self) -> int:
        async def _operation(conn: Any) -> int:
            async with conn.transaction():
                rows = await conn.fetch(_SELECT_TRIMMABLE_RUNS, _BATCH_LIMIT)
                if not rows:
                    return 0
                owners = [row["owner_id"] for row in rows]
                run_ids = [row["run_id"] for row in rows]
                await conn.execute(_DELETE_EVENTS_FOR_RUNS, owners, run_ids)
                await conn.execute(_MARK_EVENTS_TRIMMED, owners, run_ids)
                return len(rows)

        return await self._run_write(_operation)

    async def prune_expired_runs(self) -> RunDeletion:
        """Retention order: delete runs (references cascade), then unreferenced blobs."""

        async def _operation(conn: Any) -> RunDeletion:
            async with conn.transaction():
                rows = await conn.fetch(_SELECT_EXPIRED_RUNS, _BATCH_LIMIT)
                if not rows:
                    return RunDeletion(runs=0, artifacts=0)
                owners = [row["owner_id"] for row in rows]
                run_ids = [row["run_id"] for row in rows]
                digest_rows = await conn.fetch(_SELECT_RUN_DIGESTS, owners, run_ids)
                session_rows = await conn.fetch(_SELECT_RUN_AGENT_SESSIONS, owners, run_ids)
                deleted_rows = await conn.fetch(_DELETE_RUNS, owners, run_ids)
                sessions = await _delete_unreferenced_agent_sessions(
                    conn, _session_pairs(session_rows)
                )
                artifacts = await _delete_unreferenced(conn, *_digest_pairs(digest_rows))
                deleted = _deleted_runs(deleted_rows)
                return RunDeletion(
                    runs=len(deleted), artifacts=artifacts, deleted=deleted, sessions=sessions
                )

        return await self._run_write(_operation)
