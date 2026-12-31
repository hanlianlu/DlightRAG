# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""PostgreSQL adapter family for the operation-neutral RunRuntime.

The generic run row, claim/lease lifecycle, and composition surface live here;
schema definitions, event streaming/cancellation, human-wait/repair, maintenance,
artifact/resource projections, and transcript reads live in sibling domain modules
under ``dlightrag.adapters.postgres.runtime``.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from typing import Any

from dlightrag.adapters.postgres.answer.agentspace import PGAgentspaceStore
from dlightrag.adapters.postgres.answer.session_repository import (
    PGAgentSessionRepository,
    write_fetched_resources,
)
from dlightrag.adapters.postgres.connections import PGConnectionPinWriter
from dlightrag.adapters.postgres.core._migrations import apply_migrations, verify_migrations
from dlightrag.adapters.postgres.core._notifications import PGNotificationHub
from dlightrag.adapters.postgres.core._operations import ConnectionPool, PostgresOperationRunner
from dlightrag.adapters.postgres.runtime._artifacts import (
    _INSERT_RESOURCE,
    _INSERT_RUN_ARTIFACT,
    _SELECT_RUN_FETCHED_RESOURCES,
    _WORKSPACE_SNAPSHOT_HISTORY,
    ArtifactRunStoreMixin,
)
from dlightrag.adapters.postgres.runtime._child import ChildRunStoreMixin
from dlightrag.adapters.postgres.runtime._events import EventRunStoreMixin
from dlightrag.adapters.postgres.runtime._feedback import FeedbackRunStoreMixin
from dlightrag.adapters.postgres.runtime._human_wait import HumanWaitRunStoreMixin
from dlightrag.adapters.postgres.runtime._maintenance import MaintenanceRunStoreMixin
from dlightrag.adapters.postgres.runtime._policies import PolicyRunStoreMixin
from dlightrag.adapters.postgres.runtime._privacy import PrivacyRunStoreMixin
from dlightrag.adapters.postgres.runtime._records import (
    _ABANDONED_ERROR_MESSAGE,
    _FINALIZE_UNLEASED,
    _RUN_COLUMNS,
    _SELECT_ROUTING,
    _SELECT_RUN,
    DEFAULT_CORPUS_MUTATION_MAX_NONTERMINAL_RUNS,
    DEFAULT_QUERY_MAX_NONTERMINAL_RUNS,
    FINISHED_RUN_GRACE_SECONDS,
    SEARCH_MATCHES_PER_AGENT,
    _AcceptedRun,
    _notify_run_event,
    _notify_run_queued,
    _owner_daily_tokens_spent,
    _replay,
    _replay_in,
    _require_owner,
    _transcript_message,
    _validate_acceptance,
    run_columns,
    run_record,
)
from dlightrag.adapters.postgres.runtime._schema import (
    _CREATE_ARTIFACT_ATTACHMENTS,
    _ENFORCE_RUN_EVENT_CONSTRAINTS,
    _RUN_INDEXES,
    RUN_MIGRATION_SCOPE,
    RUN_MIGRATIONS,
    RUN_SCHEMA_TABLES,
)
from dlightrag.adapters.postgres.runtime._session_memory import SessionMemoryRunStoreMixin
from dlightrag.adapters.postgres.runtime._terminal import TerminalStatus, finish_fenced_run
from dlightrag.adapters.postgres.runtime._transcript import TranscriptRunStoreMixin
from dlightrag.adapters.postgres.runtime.run_blob_store import (
    BlobSizeConflict,
    write_blob_content,
)
from dlightrag.application.answer.records.routing import RoutingAcceptance, RoutingRecord
from dlightrag.engine.agent.run.bindings import RunConnectionBinding
from dlightrag.engine.agent.run.resources.lineage import declared_sources_capability
from dlightrag.engine.agent.session.ids import SessionId
from dlightrag.engine.runtime.agentspace import AgentspaceHeadCommit
from dlightrag.engine.runtime.contracts import RunKind, RunLane, RunPhase
from dlightrag.engine.runtime.errors import RunSchemaError
from dlightrag.engine.runtime.policy import (
    MAX_RECLAIMS_WITHOUT_PROGRESS,
    RUN_ABANDONED_ERROR_KIND,
    RUN_LEASE_SECONDS,
)
from dlightrag.engine.runtime.records import (
    ActiveRunLimitExceededError,
    ClaimedRun,
    LeaseRenewal,
    OwnerDailyTokenLimitExceededError,
    PendingArtifact,
    PendingArtifactReference,
    PreparedRunEnvelope,
    RunAdmissionLimitExceededError,
    RunCreation,
    RunExecutionContext,
    RunRecord,
    TerminalOutcome,
    parse_run_id,
)

logger = logging.getLogger(__name__)

_LIST_RUNS = f"""
SELECT {_RUN_COLUMNS}
FROM dlightrag_runs
WHERE owner_id = $1 ORDER BY created_at, run_id LIMIT $2
"""  # noqa: S608 - interpolates only the trusted _RUN_COLUMNS constant

_LIST_RUNS_NEWEST = f"""
SELECT {_RUN_COLUMNS}
FROM dlightrag_runs
WHERE owner_id = $1 ORDER BY created_at DESC, run_id DESC LIMIT $2
"""  # noqa: S608 - interpolates only the trusted _RUN_COLUMNS constant

_LIST_RUNS_AFTER = f"""
SELECT {_RUN_COLUMNS}
FROM dlightrag_runs
WHERE owner_id = $1 AND (created_at, run_id) > (
 SELECT created_at, run_id FROM dlightrag_runs
 WHERE owner_id = $1 AND run_id = $2)
ORDER BY created_at, run_id LIMIT $3
"""  # noqa: S608 - interpolates only the trusted _RUN_COLUMNS constant

_INSERT_RUN = f"""
INSERT INTO dlightrag_runs (
    owner_id, run_id, run_kind, lane, submitted_by, access_scope_kind,
    submission_key, prepared_input_json, accepted_input_json,
    request_fingerprint, retention_seconds
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9::jsonb, $10, $11)
ON CONFLICT (run_kind, submitted_by, submission_key) DO NOTHING
RETURNING {_RUN_COLUMNS}
"""  # noqa: S608 - interpolates only the trusted _RUN_COLUMNS constant

_COUNT_NONTERMINAL_LANE = """
SELECT COUNT(*) FROM dlightrag_runs
WHERE lane = $1 AND status IN ('queued', 'running')
"""

# The predicate repeats the one of idx_dlightrag_runs_owner_active literally: a plan can use a
# partial index only for a query it can show to imply the index's predicate.
_COUNT_OWNER_ACTIVE_ANSWERS = """
SELECT COUNT(*) FROM dlightrag_runs
WHERE owner_id = $1 AND run_kind = 'answer' AND status IN ('queued', 'running')
"""

_SELECT_RUN_GLOBAL = f"""
SELECT {_RUN_COLUMNS}
FROM dlightrag_runs
WHERE run_id = $1
"""  # noqa: S608 - interpolates only the trusted _RUN_COLUMNS constant

_ANY_RUN = "SELECT EXISTS (SELECT 1 FROM dlightrag_runs)"

_ANY_AGENT_SESSION = "SELECT EXISTS (SELECT 1 FROM dlightrag_agent_sessions)"

_SELECT_PRESENT_AGENT_SESSIONS = """
SELECT DISTINCT session_id::text AS session_id
FROM dlightrag_agent_sessions
WHERE session_id = ANY($1::uuid[])
"""

_RECORD_CORPUS_WINDOW = """
WITH inserted AS (
    INSERT INTO dlightrag_corpus_mutation_windows (
        run_id, window_number, workspace, docs, chunks
    ) VALUES ($1, $2, $3, $4, $5)
    ON CONFLICT (run_id, window_number) DO NOTHING
    RETURNING 1
), updated AS (
    UPDATE dlightrag_workspace_meta
    SET ingested_docs_total = ingested_docs_total + $4,
        ingested_chunks_total = ingested_chunks_total + $5,
        promotion_state = CASE
            WHEN promotion_state = 'none' AND storage_tier = 'shared'
             AND (($6::bigint IS NOT NULL AND ingested_docs_total + $4 >= $6)
               OR ($7::bigint IS NOT NULL AND ingested_chunks_total + $5 >= $7))
            THEN 'pending' ELSE promotion_state END,
        updated_at = NOW()
    WHERE workspace = $3 AND EXISTS (SELECT 1 FROM inserted)
    RETURNING promotion_state
), promoted AS (
    INSERT INTO dlightrag_promotion_jobs (workspace, state)
    SELECT $3, 'pending' FROM updated WHERE promotion_state = 'pending'
    ON CONFLICT DO NOTHING
)
SELECT EXISTS (SELECT 1 FROM inserted)
"""

_LOCK_AGENT_SESSION_IF_PRESENT = """
SELECT 1
FROM dlightrag_agent_sessions
WHERE owner_id = $1 AND session_id = $2
FOR UPDATE
"""

_INSERT_ROUTING = """
INSERT INTO dlightrag_answer_run_routing (
    owner_id, run_id, model_fingerprints, context_policy_revision,
    agent_session_id, agent_lane_id, source_lane_id
)
VALUES ($1, $2, $3::jsonb, $4, $5, $6, $7)
"""

_RECORD_FORK_POINT = """
UPDATE dlightrag_answer_run_routing AS rt
SET fork_point_entry_id = $5,
    fork_point_projection_id = $6,
    updated_at = NOW()
FROM dlightrag_runs AS r
WHERE rt.owner_id = r.owner_id AND rt.run_id = r.run_id
  AND rt.owner_id = $1 AND rt.run_id = $2
  AND r.lease_owner = $3 AND r.fencing_epoch = $4
  AND r.status = 'running'
RETURNING TRUE
"""

# Single-RTT claim statement: selects & SKIP LOCKED-locks the oldest eligible Run, evaluates
# reclaim progression identically to advance_reclaim(), and atomically transitions non-abandoned
# candidates to 'running' in one SQL round trip.
_CLAIM_NEXT_RUN = f"""
WITH candidate AS (
    SELECT r.owner_id, r.run_id, r.status,
           r.durable_progress_version,
           r.last_reclaim_progress_version,
           r.reclaims_without_progress
    FROM dlightrag_runs AS r
    WHERE r.run_kind = ANY($2::text[])
      AND r.lane = ANY($3::text[])
      AND r.cancel_requested_at IS NULL
      AND (r.next_attempt_at IS NULL OR r.next_attempt_at <= NOW())
      AND (
          r.status = 'queued'
          OR (r.status = 'running' AND r.lease_expires_at < NOW()
              AND r.reclaims_without_progress < $1)
      )
      AND (
          r.lane <> 'corpus_mutation'
          OR NOT EXISTS (
              SELECT 1 FROM dlightrag_runs AS earlier
              WHERE earlier.lane = 'corpus_mutation'
                AND earlier.owner_id = r.owner_id
                AND earlier.status IN ('queued', 'running')
                AND (earlier.created_at, earlier.run_id) < (r.created_at, r.run_id)
          )
      )
    ORDER BY r.created_at, r.run_id
    LIMIT 1
    FOR UPDATE OF r SKIP LOCKED
), decided AS (
    SELECT owner_id, run_id,
           CASE
               WHEN status = 'queued' THEN FALSE
               WHEN durable_progress_version > last_reclaim_progress_version THEN FALSE
               ELSE (reclaims_without_progress + 1) >= $1
           END AS abandoned,
           CASE
               WHEN status = 'queued' THEN reclaims_without_progress
               WHEN durable_progress_version > last_reclaim_progress_version THEN 1
               ELSE reclaims_without_progress + 1
           END AS next_reclaims,
           CASE
               WHEN status = 'queued' THEN durable_progress_version
               WHEN durable_progress_version > last_reclaim_progress_version
                   THEN durable_progress_version
               ELSE last_reclaim_progress_version
           END AS next_last_reclaim_version
    FROM candidate
), claimed AS (
    UPDATE dlightrag_runs AS r
    SET status = 'running',
        lease_owner = $4,
        lease_expires_at = NOW() + ($5 * INTERVAL '1 second'),
        fencing_epoch = r.fencing_epoch + 1,
        reclaims_without_progress = decided.next_reclaims,
        last_reclaim_progress_version = decided.next_last_reclaim_version,
        started_at = COALESCE(r.started_at, NOW()),
        next_attempt_at = NULL,
        updated_at = NOW()
    FROM decided
    WHERE r.owner_id = decided.owner_id
      AND r.run_id = decided.run_id
      AND NOT decided.abandoned
      AND r.status IN ('queued', 'running')
    RETURNING {run_columns("r")}
)
SELECT decided.abandoned AS _claim_abandoned,
       decided.owner_id AS _candidate_owner_id,
       decided.run_id AS _candidate_run_id,
       claimed.*
FROM decided
LEFT JOIN claimed ON TRUE
"""  # noqa: S608 - interpolates only the trusted run_columns("r") constant

# Renewal is fenced by ownership, not by the clock: a worker that still holds the row -- same
# lease_owner, same fencing_epoch, still running -- may re-assert its lease even after the window
# lapsed, because the epoch, bumped only by a reclaim, is what decides who owns the Run.
_HEARTBEAT = """
UPDATE dlightrag_runs
SET lease_expires_at = NOW() + ($5 * INTERVAL '1 second'),
    updated_at = NOW()
WHERE owner_id = $1 AND run_id = $2
  AND lease_owner = $3 AND fencing_epoch = $4
  AND status = 'running'
RETURNING (cancel_requested_at IS NOT NULL) AS cancel_requested
"""

_WRITE_CHECKPOINT = """
UPDATE dlightrag_runs
SET checkpoint_json = $5::jsonb,
    phase = COALESCE($6::text, phase),
    durable_progress_version = durable_progress_version + 1,
    lease_expires_at = NOW() + ($7 * INTERVAL '1 second'),
    updated_at = NOW()
WHERE owner_id = $1 AND run_id = $2
  AND lease_owner = $3 AND fencing_epoch = $4
  AND status = 'running'
RETURNING 1
"""

_START_HANDOFF = """
UPDATE dlightrag_runs
SET handoff_started_at = COALESCE(handoff_started_at, NOW()),
    checkpoint_json = $5::jsonb,
    durable_progress_version = durable_progress_version + 1,
    lease_expires_at = NOW() + ($6 * INTERVAL '1 second'),
    updated_at = NOW()
WHERE owner_id = $1 AND run_id = $2
  AND lease_owner = $3 AND fencing_epoch = $4
  AND status = 'running'
  AND (handoff_started_at IS NOT NULL OR cancel_requested_at IS NULL)
RETURNING 1
"""

_SUPERSEDE_WAITING_MUTATION = """
WITH updated AS (
    UPDATE dlightrag_runs
    SET status = 'failed', phase = NULL,
        error_kind = 'repair_superseded',
        error_message = 'Waiting mutation was superseded by an authorized Corpus Reset.',
        result_json = jsonb_build_object(
            'action', COALESCE(accepted_input_json->>'action', 'unknown'),
            'superseded_by_run_id', $3::uuid,
            'repair_reason', 'Superseded by an authorized full Corpus Reset.'
        ),
        prepared_input_json = NULL,
        superseded_by_run_id = $3::uuid,
        lease_owner = NULL, lease_expires_at = NULL,
        finished_at = NOW(),
        purge_after = NOW() + make_interval(secs => retention_seconds::double precision),
        updated_at = NOW(), next_event_sequence = next_event_sequence + 1
    WHERE owner_id = $1 AND run_id = $2
      AND run_kind = 'corpus_mutation' AND status = 'running'
      AND phase = 'waiting_for_repair'
      AND lease_owner IS NULL AND lease_expires_at IS NULL
    RETURNING owner_id, run_id, next_event_sequence - 1 AS event_sequence,
              result_json
), inserted AS (
    INSERT INTO dlightrag_run_events (
        owner_id, run_id, event_sequence, event_type, payload
    )
    SELECT owner_id, run_id, event_sequence, 'error',
           jsonb_build_object(
               'kind', 'repair_superseded',
               'message', 'Waiting mutation was superseded by an authorized Corpus Reset.',
               'result', result_json
           )
    FROM updated
    RETURNING 1
)
SELECT count(*)::int FROM inserted
"""


class PGRunStore(
    EventRunStoreMixin,
    HumanWaitRunStoreMixin,
    MaintenanceRunStoreMixin,
    ArtifactRunStoreMixin,
    TranscriptRunStoreMixin,
    ChildRunStoreMixin,
    FeedbackRunStoreMixin,
    PolicyRunStoreMixin,
    PrivacyRunStoreMixin,
    SessionMemoryRunStoreMixin,
    PostgresOperationRunner,
):
    """Generic durable lifecycle plus Answer-owned PostgreSQL projections."""

    def __init__(
        self,
        *,
        pool: ConnectionPool | None = None,
        notifications: PGNotificationHub | None = None,
        query_max_nonterminal_runs: int = DEFAULT_QUERY_MAX_NONTERMINAL_RUNS,
        corpus_mutation_max_nonterminal_runs: int = DEFAULT_CORPUS_MUTATION_MAX_NONTERMINAL_RUNS,
        promotion_doc_threshold: int | None = None,
        promotion_chunk_threshold: int | None = None,
        agentspace_snapshot_history: Callable[[], Awaitable[int]] | None = None,
    ) -> None:
        super().__init__(pool=pool, notifications=notifications)
        self._query_max_nonterminal_runs = max(1, int(query_max_nonterminal_runs))
        self._corpus_mutation_max_nonterminal_runs = max(
            1, int(corpus_mutation_max_nonterminal_runs)
        )
        self._promotion_doc_threshold = promotion_doc_threshold
        self._promotion_chunk_threshold = promotion_chunk_threshold
        self._agentspace_snapshot_history = agentspace_snapshot_history
        self._event_subscribers = {}
        self._event_mux_hub = None
        self._initialized = False

    def set_agentspace_snapshot_history(
        self, provider: Callable[[], Awaitable[int]] | None
    ) -> None:
        """Install the live provider for how many committed snapshots each Session retains."""
        self._agentspace_snapshot_history = provider

    async def _resolve_agentspace_snapshot_history(self) -> int:
        provider = self._agentspace_snapshot_history
        if provider is None:
            return _WORKSPACE_SNAPSHOT_HISTORY
        try:
            limit = int(await provider())
        except Exception:
            logger.warning(
                "Failed to read Agentspace snapshot retention policy; using default %d",
                _WORKSPACE_SNAPSHOT_HISTORY,
                exc_info=True,
            )
            return _WORKSPACE_SNAPSHOT_HISTORY
        return max(1, limit)

    async def _run_read[T](self, operation: Callable[[Any], Awaitable[T]]) -> T:
        return await self._run(operation)

    async def _run_write[T](self, operation: Callable[[Any], Awaitable[T]]) -> T:
        return await self._run_once(operation)

    async def now(self) -> datetime:
        """The instant the database reads: the clock every process of the deployment shares."""

        async def _operation(conn: Any) -> datetime:
            return await conn.fetchval("SELECT clock_timestamp()")

        return await self._run(_operation)

    async def initialize(self, *, validate_only: bool = False) -> None:
        """Create the RunRuntime and Answer projection schema, or validate a reader."""
        if self._initialized:
            return

        async def _operation(conn: Any) -> None:
            if validate_only:
                await verify_migrations(
                    conn,
                    scope=RUN_MIGRATION_SCOPE,
                    migrations=RUN_MIGRATIONS,
                    tables=RUN_SCHEMA_TABLES,
                    schema_error=RunSchemaError,
                )
                return
            await apply_migrations(
                conn,
                scope=RUN_MIGRATION_SCOPE,
                migrations=RUN_MIGRATIONS,
                tables=RUN_SCHEMA_TABLES,
                schema_error=RunSchemaError,
            )
            # Stored code is code, not data: each writer reconciles the trigger function body
            # with this revision on startup.
            await conn.execute(_ENFORCE_RUN_EVENT_CONSTRAINTS)

        await self._run(_operation)
        self._initialized = True

    # -- acceptance ---------------------------------------------------
    async def replay_run(
        self,
        *,
        owner_id: str,
        idempotency_key: str,
        idempotency_fingerprint: str,
        run_kind: RunKind,
    ) -> RunCreation | None:
        """Replay a matching operation-scoped key before preparation happens."""
        submitter = _require_owner(owner_id)

        async def _operation(conn: Any) -> RunCreation | None:
            return await _replay(
                conn, run_kind, submitter, idempotency_key, idempotency_fingerprint
            )

        return await self._run_read(_operation)

    async def accept_run(
        self,
        *,
        envelope: PreparedRunEnvelope,
        run_id: str,
        artifacts: Sequence[PendingArtifact] = (),
        references: Sequence[PendingArtifactReference] = (),
        routing: RoutingAcceptance | None = None,
        connection_bindings: tuple[RunConnectionBinding, ...] = (),
    ) -> RunCreation:
        """Atomically accept one operation input and its generic run row."""
        accepted = _validate_acceptance(
            envelope,
            run_id,
            carries_answer_projections=bool(
                artifacts or references or routing or connection_bindings
            ),
            references=references,
        )

        async def _operation(conn: Any) -> RunCreation:
            async with conn.transaction():
                return await self._accept_in(
                    conn,
                    envelope,
                    accepted,
                    artifacts=artifacts,
                    references=references,
                    routing=routing,
                    connection_bindings=connection_bindings,
                )

        return await self._run_write(_operation)

    async def accept_run_in(
        self,
        conn: Any,
        *,
        envelope: PreparedRunEnvelope,
        run_id: str,
        artifacts: Sequence[PendingArtifact] = (),
        references: Sequence[PendingArtifactReference] = (),
        routing: RoutingAcceptance | None = None,
        connection_bindings: tuple[RunConnectionBinding, ...] = (),
    ) -> RunCreation:
        """Accept or replay one Web Answer run inside a transaction the caller already owns."""
        if envelope.run_kind != "answer" or envelope.lane != "query":
            raise ValueError("Web Answer acceptance requires answer kind on the query lane")
        if envelope.access_scope.kind != "owner":
            raise ValueError("Web Answer runs require owner access scope")
        if envelope.supersedes_run_id is not None:
            raise ValueError("Web Answer runs cannot supersede another run")
        accepted = _validate_acceptance(
            envelope,
            run_id,
            carries_answer_projections=bool(
                artifacts or references or routing or connection_bindings
            ),
            references=references,
        )
        return await self._accept_in(
            conn,
            envelope,
            accepted,
            artifacts=artifacts,
            references=references,
            routing=routing,
            connection_bindings=connection_bindings,
        )

    async def _accept_in(
        self,
        conn: Any,
        envelope: PreparedRunEnvelope,
        accepted: _AcceptedRun,
        *,
        artifacts: Sequence[PendingArtifact],
        references: Sequence[PendingArtifactReference],
        routing: RoutingAcceptance | None,
        connection_bindings: tuple[RunConnectionBinding, ...],
    ) -> RunCreation:
        """Replay or insert one validated run inside the caller's transaction."""
        owner, run_uuid = accepted.owner, accepted.run_uuid
        replayed = await _replay_in(conn, envelope)
        if replayed is not None:
            return replayed
        await conn.execute(
            "SELECT pg_advisory_xact_lock(hashtext($1))",
            f"dlightrag:run-accept:{envelope.lane}",
        )
        replayed = await _replay_in(conn, envelope)
        if replayed is not None:
            return replayed
        if accepted.superseded_uuid is not None:
            superseded = await conn.fetchval(
                _SUPERSEDE_WAITING_MUTATION,
                owner,
                accepted.superseded_uuid,
                run_uuid,
            )
            if int(superseded or 0) != 1:
                raise ValueError("supersedes_run_id is not this Workspace's waiting mutation")
        nonterminal = int(await conn.fetchval(_COUNT_NONTERMINAL_LANE, envelope.lane) or 0)
        max_nonterminal = (
            self._query_max_nonterminal_runs
            if envelope.lane == "query"
            else self._corpus_mutation_max_nonterminal_runs
        )
        if nonterminal >= max_nonterminal:
            raise RunAdmissionLimitExceededError(
                "Deployment-wide nonterminal admission limit reached"
            )
        if envelope.active_run_limit is not None:
            active = int(await conn.fetchval(_COUNT_OWNER_ACTIVE_ANSWERS, owner) or 0)
            if active >= envelope.active_run_limit:
                raise ActiveRunLimitExceededError(envelope.active_run_limit)
        if envelope.owner_daily_token_limit is not None:
            spent = await _owner_daily_tokens_spent(conn, owner)
            if spent >= envelope.owner_daily_token_limit:
                raise OwnerDailyTokenLimitExceededError(
                    envelope.owner_daily_token_limit, spent=spent
                )
        if envelope.run_kind == "answer":
            await PGConnectionPinWriter.validate_in(
                conn, owner_id=owner, payload=envelope.payload, bindings=connection_bindings
            )
        await self._write_blobs(conn, owner, artifacts)
        row = await conn.fetchrow(
            _INSERT_RUN,
            owner,
            run_uuid,
            envelope.run_kind,
            envelope.lane,
            envelope.submitted_by,
            envelope.access_scope.kind,
            envelope.submission_key,
            accepted.prepared_json,
            accepted.accepted_json,
            envelope.request_fingerprint,
            envelope.retention_seconds,
        )
        if row is None:
            replayed = await _replay_in(conn, envelope)
            if replayed is None:
                raise RuntimeError("run insert reported a vanished conflict")
            return replayed
        for reference in references:
            await conn.execute(
                _INSERT_RUN_ARTIFACT,
                owner,
                run_uuid,
                reference.resource_id,
                reference.reference_kind,
                reference.ordinal,
                reference.digest,
                reference.filename,
                reference.mime_type,
                json.dumps(dict(reference.transform_locator), ensure_ascii=False),
            )
        if envelope.run_kind == "answer":
            await PGConnectionPinWriter.insert_in(
                conn, owner_id=owner, run_id=run_uuid, bindings=connection_bindings
            )
            await self._insert_routing(
                conn, owner, run_uuid, routing, prepared_input=envelope.payload
            )
        await _notify_run_queued(conn, envelope.lane)
        return RunCreation(run=run_record(row), replayed=False)

    async def record_corpus_window(
        self,
        *,
        run_id: str,
        workspace: str,
        window_number: int,
        docs: int,
        chunks: int,
    ) -> bool:
        """Idempotently account one successful mutation window for promotion."""
        run_uuid = parse_run_id(run_id)
        if run_uuid is None or window_number < 1 or docs < 0 or chunks < 0:
            raise ValueError("invalid corpus mutation window")

        async def _operation(conn: Any) -> bool:
            async with conn.transaction():
                return bool(
                    await conn.fetchval(
                        _RECORD_CORPUS_WINDOW,
                        run_uuid,
                        window_number,
                        _require_owner(workspace),
                        docs,
                        chunks,
                        self._promotion_doc_threshold,
                        self._promotion_chunk_threshold,
                    )
                )

        return await self._run_write(_operation)

    async def _write_publications(
        self, conn: Any, owner: str, run_uuid: uuid.UUID, publications: Sequence[Any]
    ) -> None:
        planned = tuple((item, PendingArtifact(content=item.content)) for item in publications)
        views = tuple(
            update for item, _blob in planned if item.session_id is not None for update in item.view
        )
        await self._write_blobs(
            conn,
            owner,
            (
                *(blob for _item, blob in planned),
                *(
                    PendingArtifact(content=b"".join(update.complete_blob.chunks))
                    for update in views
                ),
            ),
        )
        for index, (item, blob) in enumerate(planned):
            await conn.execute(
                _INSERT_RUN_ARTIFACT,
                owner,
                run_uuid,
                item.resource_id,
                item.reference_kind,
                index,
                blob.digest,
                item.filename,
                item.mime_type,
                "{}",
            )
            if item.session_id is None:
                continue
            await conn.execute(
                _INSERT_RESOURCE,
                owner,
                run_uuid,
                item.resource_id,
                "published_artifact",
                item.filename,
                item.mime_type,
                json.dumps(
                    {
                        "resource_kind": "published_artifact",
                        "artifact_path": item.relative_path,
                        "presentation": item.presentation,
                        "label": item.label,
                        "sources": declared_sources_capability(item.declared_sources),
                    },
                    ensure_ascii=False,
                ),
                index,
                blob.digest,
                None,
                None,
                uuid.UUID(item.session_id),
                None,
                None,
            )
        if views:
            await write_fetched_resources(conn, owner_id=owner, run_id=run_uuid, updates=views)

    async def _write_blobs(self, conn: Any, owner: str, blobs: Sequence[PendingArtifact]) -> None:
        """Acquire new blob identities in one canonical order per transaction."""
        unique = {blob.digest: blob for blob in blobs}
        for digest in sorted(unique):
            await self._write_blob(conn, owner, unique[digest])

    async def _write_blob(self, conn: Any, owner: str, blob: PendingArtifact) -> None:
        try:
            await write_blob_content(
                conn,
                owner_id=owner,
                digest=blob.digest,
                content=blob.content,
            )
        except BlobSizeConflict as exc:
            raise ValueError("blob digest collision with a different byte size") from exc

    async def _insert_routing(
        self,
        conn: Any,
        owner: str,
        run_uuid: uuid.UUID,
        routing: RoutingAcceptance | None,
        *,
        prepared_input: Mapping[str, Any],
    ) -> None:
        record = routing or RoutingAcceptance.fallback(prepared_input)
        session_uuid = uuid.UUID(record.agent_session_id)
        await conn.fetchval(_LOCK_AGENT_SESSION_IF_PRESENT, owner, session_uuid)
        await conn.execute(
            _INSERT_ROUTING,
            owner,
            run_uuid,
            json.dumps(dict(record.model_fingerprints), ensure_ascii=False),
            record.context_policy_revision,
            uuid.UUID(record.agent_session_id),
            record.agent_lane_id,
            record.source_lane_id,
        )

    async def load_routing(self, *, owner_id: str, run_id: str) -> RoutingRecord | None:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return None

        async def _operation(conn: Any) -> RoutingRecord | None:
            row = await conn.fetchrow(_SELECT_ROUTING, owner, run_uuid)
            if row is None:
                return None
            return RoutingRecord(
                agent_session_id=str(row["agent_session_id"]),
                agent_lane_id=str(row["agent_lane_id"]),
                source_lane_id=(str(row["source_lane_id"]) if row["source_lane_id"] else None),
                fork_point_entry_id=(
                    str(row["fork_point_entry_id"]) if row["fork_point_entry_id"] else None
                ),
                fork_point_projection_id=(
                    str(row["fork_point_projection_id"])
                    if row["fork_point_projection_id"]
                    else None
                ),
            )

        return await self._run_read(_operation)

    async def record_fork_point(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        entry_id: str | None,
        projection_id: str | None,
    ) -> bool:
        """Record the state this Run settled at, under its live claim."""
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            raise ValueError("run_id must be a canonical UUID")

        async def _operation(conn: Any) -> bool:
            return bool(
                await conn.fetchval(
                    _RECORD_FORK_POINT,
                    owner,
                    run_uuid,
                    worker_id,
                    fencing_epoch,
                    entry_id,
                    projection_id,
                )
            )

        return await self._run_write(_operation)

    # -- reads --------------------------------------------------------
    async def get_run(self, *, owner_id: str, run_id: str) -> RunRecord | None:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return None

        async def _operation(conn: Any) -> RunRecord | None:
            row = await conn.fetchrow(_SELECT_RUN, owner, run_uuid)
            return run_record(row) if row is not None else None

        return await self._run_read(_operation)

    async def get_run_global(self, *, run_id: str) -> RunRecord | None:
        """Read by globally unique id for a later fail-closed authorization check."""
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return None

        async def _operation(conn: Any) -> RunRecord | None:
            row = await conn.fetchrow(_SELECT_RUN_GLOBAL, run_uuid)
            return run_record(row) if row is not None else None

        return await self._run_read(_operation)

    async def agent_sessions_present(self, *, session_ids: Sequence[str]) -> frozenset[str]:
        """Which of these Agent Session ids still have a row, for any owner."""
        parsed = {
            str(parsed)
            for parsed in (parse_run_id(value) for value in session_ids)
            if parsed is not None
        }
        if not parsed:
            return frozenset()

        async def _operation(conn: Any) -> frozenset[str]:
            rows = await conn.fetch(_SELECT_PRESENT_AGENT_SESSIONS, sorted(parsed))
            return frozenset(str(row["session_id"]) for row in rows)

        return await self._run_read(_operation)

    async def any_run(self) -> bool:
        """Whether this database holds any Run row, of any kind and owner."""

        async def _operation(conn: Any) -> bool:
            return bool(await conn.fetchval(_ANY_RUN))

        return await self._run_read(_operation)

    async def any_agent_session(self) -> bool:
        """Whether this database holds any Agent Session row, of any owner."""

        async def _operation(conn: Any) -> bool:
            return bool(await conn.fetchval(_ANY_AGENT_SESSION))

        return await self._run_read(_operation)

    async def list_runs(
        self,
        *,
        owner_id: str,
        after_run_id: str | None = None,
        limit: int = 50,
        newest_first: bool = False,
    ) -> tuple[RunRecord, ...]:
        owner = _require_owner(owner_id)
        cap = max(1, min(int(limit), 100))
        after = None
        if after_run_id:
            after = parse_run_id(after_run_id)
            if after is None:
                raise ValueError("after_run_id must be a valid run id")
        if newest_first and after is not None:
            raise ValueError("newest_first lists cannot be paged with after_run_id")

        async def _operation(conn: Any) -> tuple[RunRecord, ...]:
            if after is None:
                rows = await conn.fetch(
                    _LIST_RUNS_NEWEST if newest_first else _LIST_RUNS, owner, cap
                )
            else:
                rows = await conn.fetch(_LIST_RUNS_AFTER, owner, after, cap)
            return tuple(run_record(row) for row in rows)

        return await self._run_read(_operation)

    # -- claim and writes ---------------------------------------------
    async def claim_next(
        self,
        *,
        worker_id: str,
        run_kinds: Sequence[RunKind] = ("answer",),
        lanes: Sequence[RunLane] = ("query",),
    ) -> ClaimedRun | None:
        """Claim the oldest eligible registered kind without double-claiming."""
        worker = str(worker_id).strip()
        if not worker:
            raise ValueError("worker_id cannot be empty")
        requested_lanes = tuple(dict.fromkeys(lanes))
        if len(requested_lanes) != 1:
            raise ValueError("claim_next requires exactly one execution lane")
        lane = requested_lanes[0]

        async def _operation(conn: Any) -> ClaimedRun | None:
            while True:
                row = await conn.fetchrow(
                    _CLAIM_NEXT_RUN,
                    MAX_RECLAIMS_WITHOUT_PROGRESS,
                    list(run_kinds),
                    [lane],
                    worker,
                    RUN_LEASE_SECONDS,
                )
                if row is None:
                    return None
                if row["_claim_abandoned"]:
                    await conn.execute(
                        _FINALIZE_UNLEASED,
                        [row["_candidate_owner_id"]],
                        [row["_candidate_run_id"]],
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
                    continue
                if row["run_id"] is None:
                    continue
                return self._claim_from_row(row, worker)

        async def _wrapped(conn: Any) -> ClaimedRun | None:
            async with conn.transaction():
                return await _operation(conn)

        return await self._run_write(_wrapped)

    def _claim_from_row(self, row: Any, worker: str) -> ClaimedRun:
        run = run_record(row)
        owner = run.owner_id
        run_uuid = parse_run_id(run.run_id)
        if run_uuid is None:
            raise RuntimeError("claimed run id is not a canonical UUID")
        if run.run_kind != "answer":
            return ClaimedRun(
                run=run,
                execution=RunExecutionContext(
                    owner_id=owner,
                    run_id=run.run_id,
                    worker_id=worker,
                    lease_owner=worker,
                    fencing_epoch=run.fencing_epoch,
                ),
            )
        prepared = run.prepared_input or run.accepted_input or {}
        raw_session_id = prepared.get("agent_session_id")
        if not raw_session_id:
            raise RuntimeError("claimed Answer run has no canonical Agent Session mapping")
        primary_session_id = SessionId(str(raw_session_id))
        execution = RunExecutionContext(
            owner_id=owner,
            run_id=run.run_id,
            worker_id=worker,
            lease_owner=worker,
            fencing_epoch=run.fencing_epoch,
            session_repository=PGAgentSessionRepository(
                pool=self._operation_pool,
                owner_id=owner,
                run_id=run_uuid,
                worker_id=worker,
                lease_owner=worker,
                fencing_epoch=run.fencing_epoch,
                primary_session_id=primary_session_id,
            ),
            workspace_store=PGAgentspaceStore(
                pool=self._operation_pool,
                owner_id=owner,
                run_id=run_uuid,
                worker_id=worker,
                lease_owner=worker,
                fencing_epoch=run.fencing_epoch,
            ),
        )
        return ClaimedRun(run=run, execution=execution)

    async def heartbeat(
        self, *, owner_id: str, run_id: str, worker_id: str, fencing_epoch: int
    ) -> LeaseRenewal:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return LeaseRenewal(renewed=False, cancel_requested=False)

        async def _operation(conn: Any) -> LeaseRenewal:
            row = await conn.fetchrow(
                _HEARTBEAT,
                owner,
                run_uuid,
                worker_id,
                fencing_epoch,
                RUN_LEASE_SECONDS,
            )
            if row is None:
                return LeaseRenewal(renewed=False, cancel_requested=False)
            return LeaseRenewal(renewed=True, cancel_requested=bool(row["cancel_requested"]))

        return await self._run_write(_operation)

    async def write_checkpoint(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        checkpoint: Mapping[str, object],
        phase: RunPhase | None = None,
    ) -> bool:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return False

        async def _operation(conn: Any) -> bool:
            value = await conn.fetchval(
                _WRITE_CHECKPOINT,
                owner,
                run_uuid,
                worker_id,
                fencing_epoch,
                json.dumps(dict(checkpoint), ensure_ascii=False),
                phase,
                RUN_LEASE_SECONDS,
            )
            return value is not None

        return await self._run_write(_operation)

    async def start_handoff(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        checkpoint: Mapping[str, object],
    ) -> bool:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return False

        async def _operation(conn: Any) -> bool:
            value = await conn.fetchval(
                _START_HANDOFF,
                owner,
                run_uuid,
                worker_id,
                fencing_epoch,
                json.dumps(dict(checkpoint), ensure_ascii=False),
                RUN_LEASE_SECONDS,
            )
            return value is not None

        return await self._run_write(_operation)

    # -- terminal transitions -----------------------------------------
    async def finish_success(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        result: Mapping[str, object],
        stop_reason: str | None = None,
        publications: Sequence[Any] = (),
        workspace_head: AgentspaceHeadCommit | None = None,
    ) -> TerminalOutcome:
        return await self._finish_run(
            owner_id=owner_id,
            run_id=run_id,
            worker_id=worker_id,
            fencing_epoch=fencing_epoch,
            status="succeeded",
            stop_reason=stop_reason,
            result=result,
            error_kind=None,
            error_message=None,
            event_type="done",
            payload={"status": "succeeded", "result": result},
            withhold_on_cancel=True,
            publications=publications,
            workspace_head=workspace_head,
        )

    async def finish_failure(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        error_kind: str,
        error_message: str,
        result: Mapping[str, object] | None = None,
    ) -> TerminalOutcome:
        return await self._finish_run(
            owner_id=owner_id,
            run_id=run_id,
            worker_id=worker_id,
            fencing_epoch=fencing_epoch,
            status="failed",
            stop_reason=None,
            result=result,
            error_kind=error_kind,
            error_message=error_message,
            event_type="error",
            payload={"kind": error_kind, "message": error_message},
            withhold_on_cancel=True,
        )

    async def finish_cancelled(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        result: Mapping[str, object] | None = None,
    ) -> TerminalOutcome:
        return await self._finish_run(
            owner_id=owner_id,
            run_id=run_id,
            worker_id=worker_id,
            fencing_epoch=fencing_epoch,
            status="cancelled",
            stop_reason=None,
            result=result,
            error_kind=None,
            error_message=None,
            event_type="done",
            payload={"status": "cancelled"},
            withhold_on_cancel=False,
        )

    async def _finish_run(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        status: TerminalStatus,
        stop_reason: str | None,
        result: Mapping[str, object] | None,
        error_kind: str | None,
        error_message: str | None,
        event_type: str,
        payload: Mapping[str, Any],
        withhold_on_cancel: bool,
        publications: Sequence[Any] = (),
        workspace_head: AgentspaceHeadCommit | None = None,
    ) -> TerminalOutcome:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return TerminalOutcome(committed=False, status=None, event_sequence=None)

        snapshot_history = (
            await self._resolve_agentspace_snapshot_history()
            if status == "succeeded" and workspace_head is not None
            else _WORKSPACE_SNAPSHOT_HISTORY
        )

        async def _operation(conn: Any) -> TerminalOutcome:
            async with conn.transaction():
                outcome = await finish_fenced_run(
                    conn,
                    owner_id=owner,
                    run_id=run_uuid,
                    lease_owner=worker_id,
                    fencing_epoch=fencing_epoch,
                    status=status,
                    stop_reason=stop_reason,
                    result=result,
                    error_kind=error_kind,
                    error_message=error_message,
                    event_type=event_type,
                    payload=payload,
                    withhold_on_cancel=withhold_on_cancel,
                )
                if outcome.committed:
                    await _notify_run_event(conn, run_uuid)
                # Preserve publication and spill cleanup ownership for the
                # requested transition; a cancellation that beat it owns only
                # its terminal row and event.
                if outcome.committed and outcome.status == status:
                    if status == "succeeded" and publications:
                        await self._write_publications(conn, owner, run_uuid, publications)
                    if status == "succeeded" and workspace_head is not None:
                        await self._commit_agentspace_head(
                            conn, owner, workspace_head, snapshot_history=snapshot_history
                        )
                    await conn.execute(
                        "DELETE FROM dlightrag_answer_committed_spills"
                        " WHERE owner_id = $1 AND run_id = $2",
                        owner,
                        run_uuid,
                    )
                    await conn.execute(
                        "DELETE FROM dlightrag_answer_resources"
                        " WHERE owner_id = $1 AND run_id = $2 AND kind = 'committed_spill'",
                        owner,
                        run_uuid,
                    )
                return outcome

        return await self._run_write(_operation)


__all__ = [
    "DEFAULT_CORPUS_MUTATION_MAX_NONTERMINAL_RUNS",
    "DEFAULT_QUERY_MAX_NONTERMINAL_RUNS",
    "FINISHED_RUN_GRACE_SECONDS",
    "RUN_MIGRATIONS",
    "RUN_MIGRATION_SCOPE",
    "RUN_SCHEMA_TABLES",
    "SEARCH_MATCHES_PER_AGENT",
    "PGRunStore",
    "_COUNT_OWNER_ACTIVE_ANSWERS",
    "_CREATE_ARTIFACT_ATTACHMENTS",
    "_ENFORCE_RUN_EVENT_CONSTRAINTS",
    "_RUN_INDEXES",
    "_SELECT_RUN_FETCHED_RESOURCES",
    "_WORKSPACE_SNAPSHOT_HISTORY",
    "_transcript_message",
    "run_columns",
    "run_record",
    "write_blob_content",
    "write_fetched_resources",
]
