# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""PostgreSQL schema, indexes, and event-integrity trigger for RunRuntime."""

from __future__ import annotations

from dlightrag.adapters.postgres.answer.agent_accounts import (
    AGENT_ACCOUNT_SETTINGS_DDL,
    AGENT_ACCOUNT_SETTINGS_SCHEMA_TABLE,
    AGENT_ACCOUNTS_DDL,
    AGENT_ACCOUNTS_SCHEMA_TABLE,
)
from dlightrag.adapters.postgres.answer.goals import (
    ANSWER_GOALS_DDL,
    ANSWER_GOALS_INDEXES,
    ANSWER_GOALS_SCHEMA_TABLE,
)
from dlightrag.adapters.postgres.answer.memory_settings import (
    MEMORY_SETTINGS_DDL,
    MEMORY_SETTINGS_SCHEMA_TABLE,
)
from dlightrag.adapters.postgres.core._channels import RUN_EVENTS_CHANNEL
from dlightrag.adapters.postgres.core._migrations import (
    ForeignKeyRequirement,
    IndexRequirement,
    Migration,
    TableRequirement,
)
from dlightrag.adapters.postgres.runtime._session_memory import (
    SESSION_MEMORY_PROGRESS_DDL,
    SESSION_MEMORY_PROGRESS_SCHEMA_TABLE,
)
from dlightrag.adapters.postgres.runtime.browser_leases import (
    AGENT_BROWSER_LEASES_DDL,
    AGENT_BROWSER_LEASES_SCHEMA_TABLE,
)
from dlightrag.adapters.postgres.runtime.schedules import (
    SCHEDULE_INDEXES,
    SCHEDULES_DDL,
    SCHEDULES_SCHEMA_TABLES,
)

RUN_MIGRATION_SCOPE = "runs"

# Every index the runs scope owns, declared once: the baseline creates each one and readers
# verify every one by name.
_SESSION_ENTRIES_SEARCH_INDEX = IndexRequirement(
    # A search reads the words the writer stored; trigrams serve patterns of three characters or
    # more, which is every Latin word and phrase and no single Han character.
    "idx_dlightrag_agent_session_entries_search",
    "dlightrag_agent_session_entries",
    # The operator class is qualified: a migration must not depend on the session's search_path,
    # and every DlightRAG extension lives in `public`.
    "USING gin (search_text public.gin_trgm_ops)",
)
_RUNS_CLAIM_INDEX = IndexRequirement(
    # Claim and active-run queries walk nonterminal rows in exact (created_at, run_id) FIFO order
    # per lane without sorting by next_attempt_at first.
    "idx_dlightrag_runs_claim",
    "dlightrag_runs",
    "(lane, created_at, run_id) WHERE status IN ('queued', 'running')",
)
_RUNS_SUBMISSION_INDEX = IndexRequirement(
    "idx_dlightrag_runs_submission",
    "dlightrag_runs",
    "(run_kind, submitted_by, submission_key)",
    unique=True,
)
# The one uniqueness of a bare run id; the Corpus Mutation window table's foreign
# key to dlightrag_runs (run_id) relies on it.
_RUNS_GLOBAL_ID_INDEX = IndexRequirement(
    "idx_dlightrag_runs_global_id", "dlightrag_runs", "(run_id)", unique=True
)
_RUNS_RETENTION_INDEX = IndexRequirement(
    "idx_dlightrag_runs_retention",
    "dlightrag_runs",
    "(purge_after) WHERE purge_after IS NOT NULL",
)
_RUNS_EVIDENCE_COMPACTION_INDEX = IndexRequirement(
    # Finished Runs whose evidence logs have not yet been compacted or marked checked.
    "idx_dlightrag_runs_evidence_compaction",
    "dlightrag_runs",
    "(finished_at) WHERE finished_at IS NOT NULL AND evidence_compacted_at IS NULL",
)
_RUNS_CANCEL_PENDING_INDEX = IndexRequirement(
    # Covers both per-worker cancel rescans (status = 'running') and sweep_once
    # cancel-pending finalization (status IN ('queued', 'running')).
    "idx_dlightrag_runs_cancel_pending",
    "dlightrag_runs",
    "(lease_owner, created_at, run_id)"
    " WHERE status IN ('queued', 'running') AND cancel_requested_at IS NOT NULL",
)
_RUNS_MUTATION_FIFO_INDEX = IndexRequirement(
    # Workspace mutation eligibility walks each Workspace's queue oldest-first.
    "idx_dlightrag_runs_mutation_fifo",
    "dlightrag_runs",
    "(owner_id, created_at, run_id)"
    " WHERE lane = 'corpus_mutation' AND status IN ('queued', 'running')",
)
_RUNS_OWNER_ACTIVE_INDEX = IndexRequirement(
    # An owner's active-answer limit counts that owner's queued and running Answers under the
    # lane's acceptance lock. Without this the count walks every non-terminal row of the
    # deployment, or every Run the owner ever had; a deployment that tells no owners apart has
    # one owner for all of them.
    "idx_dlightrag_runs_owner_active",
    "dlightrag_runs",
    "(owner_id) WHERE run_kind = 'answer' AND status IN ('queued', 'running')",
)
_RUN_EVENTS_TERMINAL_INDEX = IndexRequirement(
    # Exactly one terminal event per run, enforced durably rather than by convention.
    "idx_dlightrag_run_events_terminal",
    "dlightrag_run_events",
    "(owner_id, run_id) WHERE event_type IN ('done', 'error')",
    unique=True,
)
_RUN_ARTIFACTS_DIGEST_INDEX = IndexRequirement(
    # Reverse lookup for ownership-safe blob cleanup and the RESTRICT foreign key.
    "idx_dlightrag_answer_run_artifacts_digest",
    "dlightrag_answer_run_artifacts",
    "(owner_id, digest)",
)
_EVIDENCE_RUN_INDEX = IndexRequirement(
    "idx_dlightrag_answer_evidence_run", "dlightrag_answer_evidence", "(owner_id, run_id)"
)
_RESOURCES_RUN_INDEX = IndexRequirement(
    "idx_dlightrag_answer_resources_run", "dlightrag_answer_resources", "(owner_id, run_id)"
)
_RESOURCES_BLOB_INDEX = IndexRequirement(
    "idx_dlightrag_answer_resources_blob",
    "dlightrag_answer_resources",
    "(owner_id, blob_digest) WHERE blob_digest IS NOT NULL",
)
_ATTACHMENT_OCCURRENCE_INDEX = IndexRequirement(
    # Retained exact Entry occurrences, found without scanning an owner's catalogue.
    "idx_answer_attachment_occurrence",
    "dlightrag_answer_resources",
    "(owner_id, resource_id)"
    " WHERE kind='fetched_blob' AND capabilities->>'resource_kind'='attachment_occurrence'",
)
_CHILD_ROSTER_INDEX = IndexRequirement(
    # Newest-first bounded child-roster keyset pages ride one exact order.
    "idx_answer_child_sessions_roster",
    "dlightrag_answer_child_sessions",
    "(owner_id, run_id, created_at DESC, child_session_id DESC)",
)
_CHILD_SESSIONS_CHILD_INDEX = IndexRequirement(
    # Anti-join lookup by (owner_id, child_session_id), e.g. excluding child sessions in sweeps.
    "idx_dlightrag_answer_child_sessions_child",
    "dlightrag_answer_child_sessions",
    "(owner_id, child_session_id)",
)
_CHILD_SESSIONS_WORKING_STATE_INDEX = IndexRequirement(
    # Tiny partial index of child sessions still holding non-empty live host state.
    "idx_dlightrag_answer_child_sessions_working_state",
    "dlightrag_answer_child_sessions",
    "(owner_id, run_id) WHERE host_state_json <> '{}'::jsonb",
)
_CHILD_OPERATIONS_STATUS_INDEX = IndexRequirement(
    "idx_answer_child_operations_status",
    "dlightrag_answer_child_operations",
    "(owner_id, run_id, child_session_id, status)",
)
_CHILD_OPERATIONS_WORKING_STATE_INDEX = IndexRequirement(
    # Tiny partial index of child operations still holding non-empty idempotency outcomes.
    "idx_dlightrag_answer_child_operations_working_state",
    "dlightrag_answer_child_operations",
    "(owner_id, run_id) WHERE outcome_json <> '{}'::jsonb",
)
_CHILD_CONTROLS_SUBMISSION_INDEX = IndexRequirement(
    "idx_agent_controls_submission",
    "dlightrag_agent_controls",
    "(owner_id, run_id, target_session_id, submission_key)"
    " WHERE target_session_id IS NOT NULL AND submission_key IS NOT NULL",
    unique=True,
)
_PARENT_CONTROLS_SUBMISSION_INDEX = IndexRequirement(
    "idx_agent_parent_controls_submission",
    "dlightrag_agent_controls",
    "(owner_id, run_id, submission_key)"
    " WHERE target_session_id IS NULL AND submission_key IS NOT NULL",
    unique=True,
)
_CHILD_GUIDANCE_PENDING_INDEX = IndexRequirement(
    "idx_child_guidance_pending",
    "dlightrag_answer_child_guidance",
    "(owner_id, run_id, status, expires_at)",
)
_SESSION_ENTRIES_RUN_INDEX = IndexRequirement(
    "idx_dlightrag_agent_session_entries_run",
    "dlightrag_agent_session_entries",
    "(owner_id, run_id, sequence)",
)
_ROUTING_SESSION_INDEX = IndexRequirement(
    # A Session's Answer Runs, found by the Session: the Session Memory sweep asks of each Session
    # that is behind for its newest succeeded Run and whether any of its Runs is still live.
    "idx_dlightrag_answer_run_routing_session",
    "dlightrag_answer_run_routing",
    "(owner_id, agent_session_id)",
)
_RUN_INDEXES = (
    *ANSWER_GOALS_INDEXES,
    *SCHEDULE_INDEXES,
    _ROUTING_SESSION_INDEX,
    _SESSION_ENTRIES_RUN_INDEX,
    _RUNS_CLAIM_INDEX,
    _SESSION_ENTRIES_SEARCH_INDEX,
    _RUNS_SUBMISSION_INDEX,
    _RUNS_GLOBAL_ID_INDEX,
    _RUNS_RETENTION_INDEX,
    _RUNS_EVIDENCE_COMPACTION_INDEX,
    _RUNS_CANCEL_PENDING_INDEX,
    _RUNS_MUTATION_FIFO_INDEX,
    _RUNS_OWNER_ACTIVE_INDEX,
    _RUN_EVENTS_TERMINAL_INDEX,
    _RUN_ARTIFACTS_DIGEST_INDEX,
    _EVIDENCE_RUN_INDEX,
    _RESOURCES_RUN_INDEX,
    _RESOURCES_BLOB_INDEX,
    _ATTACHMENT_OCCURRENCE_INDEX,
    _CHILD_ROSTER_INDEX,
    _CHILD_SESSIONS_CHILD_INDEX,
    _CHILD_SESSIONS_WORKING_STATE_INDEX,
    _CHILD_OPERATIONS_STATUS_INDEX,
    _CHILD_OPERATIONS_WORKING_STATE_INDEX,
    _CHILD_CONTROLS_SUBMISSION_INDEX,
    _PARENT_CONTROLS_SUBMISSION_INDEX,
    _CHILD_GUIDANCE_PENDING_INDEX,
)

# ─────────────────────────────────────────────────────────────────
# Baseline schema
# ─────────────────────────────────────────────────────────────────

_CREATE_RUNS = """
CREATE TABLE IF NOT EXISTS dlightrag_runs (
    owner_id            TEXT        NOT NULL,
    run_id              UUID        NOT NULL,
    run_kind            TEXT        NOT NULL,
    lane                TEXT        NOT NULL,
    submitted_by        TEXT        NOT NULL,
    access_scope_kind   TEXT        NOT NULL,
    submission_key      TEXT        NOT NULL,
    prepared_input_json JSONB,
    accepted_input_json JSONB       NOT NULL DEFAULT '{}'::jsonb,
    request_fingerprint TEXT        NOT NULL,
    status              TEXT        NOT NULL DEFAULT 'queued',
    phase               TEXT,
    stop_reason         TEXT,
    cancel_requested_at TIMESTAMPTZ,
    lease_owner         TEXT,
    lease_expires_at    TIMESTAMPTZ,
    fencing_epoch       BIGINT      NOT NULL DEFAULT 0,
    durable_progress_version       BIGINT  NOT NULL DEFAULT 0,
    last_reclaim_progress_version  BIGINT  NOT NULL DEFAULT 0,
    reclaims_without_progress      INTEGER NOT NULL DEFAULT 0,
    next_event_sequence BIGINT      NOT NULL DEFAULT 1,
    events_trimmed_at   TIMESTAMPTZ,
    evidence_compacted_at TIMESTAMPTZ,
    result_json         JSONB,
    error_kind          TEXT,
    error_message       TEXT,
    retention_seconds   BIGINT      NOT NULL,
    purge_after         TIMESTAMPTZ,
    next_attempt_at     TIMESTAMPTZ,
    checkpoint_json     JSONB,
    handoff_started_at  TIMESTAMPTZ,
    superseded_by_run_id UUID,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at          TIMESTAMPTZ,
    finished_at         TIMESTAMPTZ,
    agent_workspace_epoch BIGINT,
    PRIMARY KEY (owner_id, run_id),
    CONSTRAINT dlightrag_runs_kind_check
        CHECK (run_kind IN ('retrieval', 'answer', 'corpus_mutation')),
    CONSTRAINT dlightrag_runs_lane_check
        CHECK (lane IN ('query', 'corpus_mutation')),
    CONSTRAINT dlightrag_runs_scope_check
        CHECK (access_scope_kind IN ('owner', 'workspace')),
    CONSTRAINT dlightrag_runs_status_check
        CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
    CONSTRAINT dlightrag_runs_counter_check
        CHECK (fencing_epoch >= 0 AND next_event_sequence >= 1
               AND durable_progress_version >= 0
               AND last_reclaim_progress_version >= 0
               AND reclaims_without_progress >= 0 AND retention_seconds >= 1),
    CONSTRAINT dlightrag_runs_lease_check
        CHECK ((lease_owner IS NULL) = (lease_expires_at IS NULL)),
    CONSTRAINT dlightrag_runs_terminal_check
        CHECK ((status IN ('succeeded', 'failed', 'cancelled')) = (finished_at IS NOT NULL)),
    CONSTRAINT dlightrag_runs_result_check
        CHECK (status <> 'succeeded' OR result_json IS NOT NULL),
    CONSTRAINT dlightrag_runs_error_check
        CHECK ((status = 'failed') = (error_kind IS NOT NULL)),
    CONSTRAINT dlightrag_runs_prepared_input_check
        CHECK ((status IN ('queued', 'running')) = (prepared_input_json IS NOT NULL)),
    CONSTRAINT dlightrag_runs_workspace_epoch_check
        CHECK (agent_workspace_epoch IS NULL OR agent_workspace_epoch >= 1)
)
"""

_CREATE_EVENTS = """
CREATE TABLE IF NOT EXISTS dlightrag_run_events (
    owner_id       TEXT        NOT NULL,
    run_id         UUID        NOT NULL,
    event_sequence BIGINT      NOT NULL,
    event_type     TEXT        NOT NULL,
    payload        JSONB       NOT NULL DEFAULT '{}'::jsonb,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, run_id, event_sequence),
    FOREIGN KEY (owner_id, run_id)
        REFERENCES dlightrag_runs (owner_id, run_id) ON DELETE CASCADE,
    CONSTRAINT dlightrag_run_events_sequence_check
        CHECK (event_sequence >= 1)
)
"""

# The trigger guards integrity without re-locking the hot parent row: every valid event write
# already updates (and therefore row-locks) dlightrag_runs in the same statement/transaction,
# so a lock-free read sees the updated parent state without extra FOR UPDATE lock contention.
# Non-terminal events (the 99.9% hot path) avoid reading or detoasting result_json altogether.
# On INSERT, a lightweight pg_notify wakes cross-replica SSE followers (PostgreSQL deduplicates
# identical (channel, payload) signals within a transaction automatically).
_ENFORCE_RUN_EVENT_CONSTRAINTS = f"""
CREATE OR REPLACE FUNCTION public.dlightrag_enforce_run_event_constraints()
RETURNS TRIGGER
LANGUAGE plpgsql
SET search_path = pg_catalog, public
AS $$
DECLARE
    parent_status TEXT;
    parent_phase TEXT;
    parent_lease_owner TEXT;
    parent_lease_expires_at TIMESTAMPTZ;
    parent_next_event_sequence BIGINT;
    parent_result JSONB;
    parent_error_kind TEXT;
    parent_error_message TEXT;
BEGIN
    IF jsonb_typeof(NEW.payload) IS DISTINCT FROM 'object' THEN
        RAISE EXCEPTION 'run event payload must be a JSON object'
            USING ERRCODE = '23514';
    END IF;

    IF NEW.event_type IN ('done', 'error') THEN
        SELECT status, next_event_sequence, result_json, error_kind, error_message
        INTO parent_status, parent_next_event_sequence, parent_result,
             parent_error_kind, parent_error_message
        FROM public.dlightrag_runs
        WHERE owner_id = NEW.owner_id AND run_id = NEW.run_id;

        IF NOT FOUND THEN
            RAISE EXCEPTION 'run event parent does not exist'
                USING ERRCODE = '23503';
        END IF;
        IF NEW.event_sequence >= parent_next_event_sequence THEN
            RAISE EXCEPTION 'run event sequence must precede the parent next sequence'
                USING ERRCODE = '23514';
        END IF;

        IF NEW.event_type = 'done' THEN
            IF jsonb_typeof(NEW.payload->'status') IS DISTINCT FROM 'string'
               OR NEW.payload->>'status' IS DISTINCT FROM parent_status THEN
                RAISE EXCEPTION 'done event status does not match its parent'
                    USING ERRCODE = '23514';
            END IF;
            IF parent_status = 'succeeded' THEN
                IF NOT NEW.payload ? 'result'
                   OR NEW.payload->'result' IS DISTINCT FROM parent_result THEN
                    RAISE EXCEPTION 'succeeded run event payload does not match its parent'
                        USING ERRCODE = '23514';
                END IF;
            ELSIF parent_status = 'cancelled' THEN
                IF NEW.payload ? 'result' THEN
                    RAISE EXCEPTION 'cancelled run event payload cannot contain a result'
                        USING ERRCODE = '23514';
                END IF;
            ELSE
                RAISE EXCEPTION 'done event requires a succeeded or cancelled parent'
                    USING ERRCODE = '23514';
            END IF;
        ELSE
            IF parent_status IS DISTINCT FROM 'failed' THEN
                RAISE EXCEPTION 'error event requires a failed parent'
                    USING ERRCODE = '23514';
            END IF;
            IF jsonb_typeof(NEW.payload->'kind') IS DISTINCT FROM 'string'
               OR jsonb_typeof(NEW.payload->'message') IS DISTINCT FROM 'string'
               OR NEW.payload->>'kind' IS DISTINCT FROM parent_error_kind
               OR NEW.payload->>'message' IS DISTINCT FROM parent_error_message
               OR (NEW.payload ? 'result'
                   AND NEW.payload->'result' IS DISTINCT FROM parent_result) THEN
                RAISE EXCEPTION 'failed run event payload does not match its parent'
                    USING ERRCODE = '23514';
            END IF;
        END IF;
    ELSE
        SELECT status, phase, lease_owner, lease_expires_at, next_event_sequence
        INTO parent_status, parent_phase, parent_lease_owner, parent_lease_expires_at,
             parent_next_event_sequence
        FROM public.dlightrag_runs
        WHERE owner_id = NEW.owner_id AND run_id = NEW.run_id;

        IF NOT FOUND THEN
            RAISE EXCEPTION 'run event parent does not exist'
                USING ERRCODE = '23503';
        END IF;
        IF NEW.event_sequence >= parent_next_event_sequence THEN
            RAISE EXCEPTION 'run event sequence must precede the parent next sequence'
                USING ERRCODE = '23514';
        END IF;

        IF parent_status = 'queued'
           AND NEW.event_type IN ('human_wait_resolved', 'tool_end') THEN
            -- Owner human-wait resolution settles the open tool call and wakes a queued Run
            -- (both yielded waiting_for_human runs and runs requeued by graceful shutdown
            -- between suspend and defer).
            NULL;
        ELSIF parent_status IS DISTINCT FROM 'running'
              OR parent_lease_owner IS NULL
              OR parent_lease_expires_at IS NULL THEN
            RAISE EXCEPTION 'nonterminal event requires a leased parent'
                USING ERRCODE = '23514';
        END IF;
    END IF;

    IF TG_OP = 'INSERT' THEN
        PERFORM pg_notify('{RUN_EVENTS_CHANNEL}', NEW.run_id::text);
    END IF;

    RETURN NEW;
END
$$
"""  # noqa: S608 - interpolates only the trusted RUN_EVENTS_CHANNEL constant

_CREATE_RUN_EVENT_CONSTRAINT_TRIGGER = """
DROP TRIGGER IF EXISTS trg_dlightrag_run_events_enforce
    ON public.dlightrag_run_events;
CREATE TRIGGER trg_dlightrag_run_events_enforce
    BEFORE INSERT OR UPDATE ON public.dlightrag_run_events
    FOR EACH ROW
    EXECUTE FUNCTION public.dlightrag_enforce_run_event_constraints();
"""

_CREATE_SESSIONS = """
CREATE TABLE IF NOT EXISTS dlightrag_agent_sessions (
    owner_id             TEXT        NOT NULL,
    session_id           UUID        NOT NULL,
    lease_run_id         UUID        NOT NULL,
    commit_sequence      BIGINT      NOT NULL DEFAULT 0,
    fencing_epoch        BIGINT      NOT NULL,
    last_sequence        BIGINT      NOT NULL DEFAULT 0,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, session_id),
    CONSTRAINT dlightrag_agent_sessions_commit_sequence_check CHECK (commit_sequence >= 0),
    CONSTRAINT dlightrag_agent_sessions_fencing_check CHECK (fencing_epoch >= 1),
    CONSTRAINT dlightrag_agent_sessions_sequence_check CHECK (last_sequence >= 0)
)
"""

_CREATE_ENTRIES = """
CREATE TABLE IF NOT EXISTS dlightrag_agent_session_entries (
    owner_id       TEXT        NOT NULL,
    session_id     UUID        NOT NULL,
    sequence       BIGINT      NOT NULL,
    entry_id       UUID        NOT NULL,
    parent_entry_id UUID,
    entry_type     TEXT        NOT NULL,
    schema_version INTEGER     NOT NULL,
    timestamp      TIMESTAMPTZ NOT NULL,
    payload_json   JSONB       NOT NULL,
    search_text    TEXT,
    -- The Run that wrote this entry. A conversation's agent is one Session across all its Runs,
    -- so without this fact every reader of one Run has to infer where that Run began.
    run_id         UUID,
    PRIMARY KEY (owner_id, session_id, sequence),
    UNIQUE (entry_id),
    UNIQUE (owner_id, session_id, entry_id),
    FOREIGN KEY (owner_id, session_id)
        REFERENCES dlightrag_agent_sessions (owner_id, session_id) ON DELETE CASCADE,
    FOREIGN KEY (owner_id, session_id, parent_entry_id)
        REFERENCES dlightrag_agent_session_entries
            (owner_id, session_id, entry_id)
        DEFERRABLE INITIALLY DEFERRED,
    CONSTRAINT dlightrag_agent_session_entries_sequence_check CHECK (sequence >= 1),
    CONSTRAINT dlightrag_agent_session_entries_type_check CHECK (entry_type IN (
        'user_message', 'assistant_message', 'tool_result',
        'control_message', 'delivery_warning', 'compaction'
    )),
    CONSTRAINT dlightrag_agent_session_entries_version_check CHECK (schema_version >= 1)
)
"""

_CREATE_SESSION_REGISTERS = """
CREATE TABLE IF NOT EXISTS dlightrag_agent_session_registers (
    owner_id       TEXT        NOT NULL,
    session_id     UUID        NOT NULL,
    register_kind  TEXT        NOT NULL,
    register_key   TEXT        NOT NULL,
    sequence       BIGINT      NOT NULL,
    payload_json   JSONB       NOT NULL,
    PRIMARY KEY (owner_id, session_id, register_kind, register_key),
    FOREIGN KEY (owner_id, session_id)
        REFERENCES dlightrag_agent_sessions (owner_id, session_id) ON DELETE CASCADE,
    CONSTRAINT dlightrag_agent_session_registers_kind_check
        CHECK (register_kind IN (
            'lane_head', 'lane_state', 'operation_meta', 'operation_state',
            'request_snapshot', 'tool_arguments', 'pending_input', 'context_projection',
            'session_fault'
        )),
    CONSTRAINT dlightrag_agent_session_registers_sequence_check CHECK (sequence >= 1)
)
"""

_CREATE_EVIDENCE = """
CREATE TABLE IF NOT EXISTS dlightrag_answer_evidence (
    owner_id        TEXT        NOT NULL,
    run_id          UUID        NOT NULL,
    session_id      UUID        NOT NULL,
    intent_id       UUID        NOT NULL,
    result_ordinal  INTEGER     NOT NULL,
    content_digest  TEXT        NOT NULL,
    locator_digest  TEXT        NOT NULL,
    content         BYTEA       NOT NULL,
    locator         BYTEA       NOT NULL,
    content_slimmed BOOLEAN     NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, run_id, session_id, intent_id, result_ordinal),
    FOREIGN KEY (owner_id, run_id)
        REFERENCES dlightrag_runs (owner_id, run_id) ON DELETE CASCADE,
    CONSTRAINT dlightrag_answer_evidence_ordinal_check CHECK (result_ordinal >= 0),
    CONSTRAINT dlightrag_answer_evidence_digest_check
        CHECK (content_digest ~ '^[0-9a-f]{64}$' AND locator_digest ~ '^[0-9a-f]{64}$')
)
"""

_CREATE_RESOURCES = """
CREATE TABLE IF NOT EXISTS dlightrag_answer_resources (
    owner_id       TEXT        NOT NULL,
    run_id         UUID        NOT NULL,
    resource_id    TEXT        NOT NULL,
    kind           TEXT        NOT NULL,
    safe_name      TEXT        NOT NULL,
    media_type     TEXT        NOT NULL,
    capabilities   JSONB       NOT NULL DEFAULT '{}'::jsonb,
    ordinal        INTEGER,
    blob_digest    TEXT,
    locator_digest TEXT,
    source_locator BYTEA,
    session_id     UUID,
    intent_id      UUID,
    result_ordinal INTEGER,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, run_id, resource_id),
    FOREIGN KEY (owner_id, run_id)
        REFERENCES dlightrag_runs (owner_id, run_id) ON DELETE CASCADE,
    CONSTRAINT dlightrag_answer_resources_kind_check
        CHECK (kind IN ('evidence', 'fetched_blob', 'committed_spill', 'published_artifact')),
    CONSTRAINT dlightrag_answer_resources_blob_link_check
        CHECK ((kind = 'fetched_blob'
                   AND blob_digest IS NOT NULL AND locator_digest IS NOT NULL
                   AND (capabilities->>'resource_kind' IS DISTINCT FROM 'web'
                        OR source_locator IS NOT NULL))
               OR (kind = 'evidence' AND locator_digest IS NOT NULL)
               OR (kind = 'committed_spill'
                   AND blob_digest IS NULL AND locator_digest IS NULL)
               OR (kind = 'published_artifact' AND blob_digest IS NOT NULL))
)
"""

_CREATE_BLOBS = """
CREATE TABLE IF NOT EXISTS dlightrag_blobs (
    owner_id   TEXT        NOT NULL,
    digest     TEXT        NOT NULL,
    byte_size  BIGINT      NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, digest),
    CONSTRAINT dlightrag_blobs_digest_check CHECK (digest ~ '^[0-9a-f]{64}$'),
    CONSTRAINT dlightrag_blobs_size_check CHECK (byte_size >= 0)
)
"""

_CREATE_BLOB_CHUNKS = """
CREATE TABLE IF NOT EXISTS dlightrag_blob_chunks (
    owner_id    TEXT    NOT NULL,
    digest      TEXT    NOT NULL,
    chunk_index INTEGER NOT NULL,
    content     BYTEA   NOT NULL,
    PRIMARY KEY (owner_id, digest, chunk_index),
    FOREIGN KEY (owner_id, digest)
        REFERENCES dlightrag_blobs (owner_id, digest) ON DELETE CASCADE,
    CONSTRAINT dlightrag_blob_chunks_index_check CHECK (chunk_index >= 0)
)
"""

_CREATE_RUN_ARTIFACTS = """
CREATE TABLE IF NOT EXISTS dlightrag_answer_run_artifacts (
    owner_id          TEXT        NOT NULL,
    run_id            UUID        NOT NULL,
    resource_id       TEXT        NOT NULL,
    reference_kind    TEXT        NOT NULL,
    ordinal           INTEGER     NOT NULL,
    digest            TEXT        NOT NULL,
    filename          TEXT        NOT NULL,
    mime_type         TEXT        NOT NULL,
    transform_locator JSONB       NOT NULL DEFAULT '{}'::jsonb,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, run_id, resource_id),
    UNIQUE (owner_id, run_id, reference_kind, ordinal),
    FOREIGN KEY (owner_id, run_id)
        REFERENCES dlightrag_runs (owner_id, run_id) ON DELETE CASCADE,
    FOREIGN KEY (owner_id, digest)
        REFERENCES dlightrag_blobs (owner_id, digest) ON DELETE RESTRICT,
    CONSTRAINT dlightrag_answer_run_artifacts_kind_check
        CHECK (reference_kind IN
               ('current_attachment', 'history_attachment', 'fetched_resource',
                'published_artifact')),
    CONSTRAINT dlightrag_answer_run_artifacts_ordinal_check
        CHECK (ordinal >= 0)
)
"""

_CREATE_ROUTING = """
CREATE TABLE IF NOT EXISTS dlightrag_answer_run_routing (
    owner_id                 TEXT        NOT NULL,
    run_id                   UUID        NOT NULL,
    model_fingerprints       JSONB       NOT NULL DEFAULT '{}'::jsonb,
    context_policy_revision  TEXT        NOT NULL,
    agent_session_id         UUID        NOT NULL,
    agent_lane_id            TEXT        NOT NULL,
    source_lane_id           TEXT,
    fork_point_entry_id      TEXT,
    fork_point_projection_id TEXT,
    created_at               TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at               TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, run_id),
    FOREIGN KEY (owner_id, run_id)
        REFERENCES dlightrag_runs (owner_id, run_id) ON DELETE CASCADE
)
"""

_CREATE_CHILD_SESSIONS = """
CREATE TABLE IF NOT EXISTS dlightrag_answer_child_sessions (
    owner_id           TEXT        NOT NULL,
    run_id             UUID        NOT NULL,
    child_session_id   UUID        NOT NULL,
    parent_session_id  UUID        NOT NULL,
    parent_call_id     TEXT        NOT NULL,
    parent_intent_id   UUID,
    status             TEXT        NOT NULL,
    cancel_requested_at TIMESTAMPTZ,
    summary            TEXT,
    objective          TEXT,
    context_mode       TEXT,
    model_role         TEXT,
    tools_json         JSONB,
    usage_json         JSONB,
    depth              INTEGER     NOT NULL,
    context_snapshot_json JSONB    NOT NULL,
    plan_json          JSONB,
    budget_json        JSONB,
    host_state_json    JSONB       NOT NULL DEFAULT '{}'::jsonb,
    lease_owner        TEXT,
    lease_expires_at   TIMESTAMPTZ,
    fencing_epoch      BIGINT      NOT NULL DEFAULT 0,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, run_id, child_session_id),
    FOREIGN KEY (owner_id, run_id)
        REFERENCES dlightrag_runs (owner_id, run_id) ON DELETE CASCADE,
    CONSTRAINT dlightrag_answer_child_sessions_status_check
        CHECK (status IN ('running', 'succeeded', 'failed', 'cancelled')),
    CONSTRAINT dlightrag_answer_child_sessions_depth_check CHECK (depth >= 1),
    CONSTRAINT dlightrag_answer_child_sessions_fencing_check CHECK (fencing_epoch >= 0)
)
"""

_CREATE_AGENT_CONTROLS = """
CREATE TABLE IF NOT EXISTS dlightrag_agent_controls (
    owner_id           TEXT        NOT NULL,
    run_id             UUID        NOT NULL,
    control_sequence   BIGINT      NOT NULL,
    kind               TEXT        NOT NULL,
    content            TEXT        NOT NULL,
    target_session_id  UUID,
    target_operation_id UUID,
    origin             TEXT        NOT NULL DEFAULT 'user',
    submission_key     TEXT,
    request_fingerprint TEXT,
    consumed_at        TIMESTAMPTZ,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, run_id, control_sequence),
    FOREIGN KEY (owner_id, run_id)
        REFERENCES dlightrag_runs (owner_id, run_id) ON DELETE CASCADE,
    CONSTRAINT dlightrag_agent_controls_sequence_check CHECK (control_sequence >= 1),
    CONSTRAINT dlightrag_agent_controls_kind_check CHECK (kind IN ('steer', 'follow_up', 'cancel')),
    CONSTRAINT dlightrag_agent_controls_content_check CHECK (char_length(content) BETWEEN 1 AND 20000),
    CONSTRAINT dlightrag_agent_controls_target_check CHECK (
        (target_session_id IS NULL AND target_operation_id IS NULL)
        OR (target_session_id IS NOT NULL AND target_operation_id IS NOT NULL)
    ),
    CONSTRAINT dlightrag_agent_controls_origin_check CHECK (origin IN ('user', 'parent'))
)
"""

_CREATE_CHILD_OPERATIONS = """
CREATE TABLE IF NOT EXISTS dlightrag_answer_child_operations (
    owner_id           TEXT        NOT NULL,
    run_id             UUID        NOT NULL,
    child_session_id   UUID        NOT NULL,
    operation_sequence BIGINT      NOT NULL,
    operation_id       UUID        NOT NULL,
    idempotency_key    TEXT        NOT NULL,
    request_fingerprint TEXT       NOT NULL,
    content            TEXT        NOT NULL,
    origin             TEXT        NOT NULL,
    status             TEXT        NOT NULL,
    cancellation_origin TEXT,
    summary            TEXT,
    usage_json         JSONB,
    outcome_json       JSONB,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, run_id, child_session_id, operation_sequence),
    UNIQUE (owner_id, run_id, child_session_id, operation_id),
    UNIQUE (owner_id, run_id, child_session_id, idempotency_key),
    FOREIGN KEY (owner_id, run_id, child_session_id)
        REFERENCES dlightrag_answer_child_sessions (owner_id, run_id, child_session_id)
        ON DELETE CASCADE,
    CONSTRAINT dlightrag_answer_child_operations_sequence_check CHECK (operation_sequence >= 1),
    CONSTRAINT dlightrag_answer_child_operations_status_check
        CHECK (status IN ('running', 'succeeded', 'failed', 'cancelled')),
    CONSTRAINT dlightrag_answer_child_operations_origin_check CHECK (origin IN ('parent', 'user')),
    CONSTRAINT dlightrag_answer_child_operations_cancellation_origin_check CHECK (
        cancellation_origin IS NULL OR cancellation_origin IN ('parent', 'user', 'run')
    ),
    CONSTRAINT dlightrag_answer_child_operations_content_check
        CHECK (char_length(content) BETWEEN 1 AND 20000)
)
"""

_CREATE_CHILD_GUIDANCE = """
CREATE TABLE IF NOT EXISTS dlightrag_answer_child_guidance (
    owner_id           TEXT        NOT NULL,
    run_id             UUID        NOT NULL,
    request_id         UUID        NOT NULL,
    child_session_id   UUID        NOT NULL,
    child_operation_id UUID        NOT NULL,
    parent_session_id  UUID        NOT NULL,
    question           TEXT        NOT NULL,
    status             TEXT        NOT NULL DEFAULT 'pending',
    reply              TEXT,
    reply_origin       TEXT,
    reply_submission_key TEXT,
    reply_fingerprint  TEXT,
    expires_at         TIMESTAMPTZ NOT NULL,
    replied_at         TIMESTAMPTZ,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, run_id, request_id),
    FOREIGN KEY (owner_id, run_id, child_session_id)
        REFERENCES dlightrag_answer_child_sessions (owner_id, run_id, child_session_id)
        ON DELETE CASCADE,
    CONSTRAINT dlightrag_answer_child_guidance_status_check
        CHECK (status IN ('pending', 'replied', 'expired', 'cancelled')),
    CONSTRAINT dlightrag_answer_child_guidance_question_check
        CHECK (char_length(question) BETWEEN 1 AND 20000),
    CONSTRAINT dlightrag_answer_child_guidance_reply_check
        CHECK (reply IS NULL OR char_length(reply) BETWEEN 1 AND 20000),
    CONSTRAINT dlightrag_answer_child_guidance_reply_origin_check
        CHECK (reply_origin IS NULL OR reply_origin IN ('parent', 'user'))
)
"""

_CREATE_INDEXES = tuple(index.ddl for index in _RUN_INDEXES)

_CREATE_SESSION_WORKSPACE_HEADS = """
CREATE TABLE IF NOT EXISTS dlightrag_session_workspace_heads (
    owner_id        TEXT        NOT NULL,
    session_id      UUID        NOT NULL,
    lane_id         TEXT        NOT NULL DEFAULT 'main',
    head_run_id     UUID        NOT NULL,
    manifest_digest TEXT        NOT NULL,
    revision        BIGINT      NOT NULL DEFAULT 1,
    committed_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, session_id, lane_id),
    FOREIGN KEY (owner_id, session_id)
        REFERENCES dlightrag_agent_sessions (owner_id, session_id) ON DELETE CASCADE,
    CONSTRAINT dlightrag_session_workspace_heads_revision_check CHECK (revision >= 1),
    CONSTRAINT dlightrag_session_workspace_heads_digest_check
        CHECK (manifest_digest ~ '^[0-9a-f]{64}$')
)
"""

_CREATE_SESSION_WORK_HEADS = """
CREATE TABLE IF NOT EXISTS dlightrag_session_work_heads (
    owner_id      TEXT        NOT NULL,
    session_id    UUID        NOT NULL,
    active_run_id UUID,
    revision      BIGINT      NOT NULL DEFAULT 1,
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, session_id),
    CONSTRAINT dlightrag_session_work_heads_revision_check CHECK (revision >= 1)
)
"""

_CREATE_SESSION_WORKSPACE_SNAPSHOTS = """
CREATE TABLE IF NOT EXISTS dlightrag_session_workspace_snapshots (
    owner_id        TEXT        NOT NULL,
    session_id      UUID        NOT NULL,
    run_id          UUID        NOT NULL,
    parent_run_id   UUID,
    manifest_digest TEXT        NOT NULL,
    manifest_json   JSONB       NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, session_id, run_id),
    CONSTRAINT dlightrag_session_workspace_snapshots_session_fkey
        FOREIGN KEY (owner_id, session_id)
        REFERENCES dlightrag_agent_sessions (owner_id, session_id) ON DELETE CASCADE,
    CONSTRAINT dlightrag_session_workspace_snapshots_digest_check
        CHECK (manifest_digest ~ '^[0-9a-f]{64}$')
)
"""

_CREATE_WORKSPACE_INVENTORY = """
CREATE TABLE IF NOT EXISTS dlightrag_answer_workspace_inventory (
    owner_id        TEXT        NOT NULL,
    run_id          UUID        NOT NULL,
    relative_path   TEXT        NOT NULL,
    entry_type      TEXT        NOT NULL,
    mode            INTEGER,
    size_bytes      BIGINT      NOT NULL,
    content_digest  TEXT,
    PRIMARY KEY (owner_id, run_id, relative_path),
    FOREIGN KEY (owner_id, run_id)
        REFERENCES dlightrag_runs (owner_id, run_id) ON DELETE CASCADE
)
"""

_CREATE_ARTIFACT_ATTACHMENT_ORDER = """
CREATE SEQUENCE IF NOT EXISTS dlightrag_answer_artifact_attachment_order_seq
"""

_CREATE_ARTIFACT_ATTACHMENTS = """
CREATE TABLE IF NOT EXISTS dlightrag_answer_artifact_attachments (
    owner_id        TEXT        NOT NULL,
    run_id          UUID        NOT NULL,
    relative_path   TEXT        NOT NULL,
    label           TEXT        NOT NULL,
    content_digest  TEXT        NOT NULL,
    size_bytes      BIGINT      NOT NULL,
    presentation    TEXT        NOT NULL,
    session_id      UUID        NOT NULL,
    intent_id       UUID        NOT NULL,
    -- The Artifact-root-relative paths this root was built from, published with it so a
    -- later Run that reopens the product can re-run what produced it (ADR 0038).
    sources         TEXT[]      NOT NULL DEFAULT '{}',
    attachment_order BIGINT     NOT NULL DEFAULT nextval(
        'dlightrag_answer_artifact_attachment_order_seq'
    ),
    attached_at     TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (owner_id, run_id, relative_path),
    FOREIGN KEY (owner_id, run_id)
        REFERENCES dlightrag_runs (owner_id, run_id) ON DELETE CASCADE,
    CONSTRAINT dlightrag_answer_artifact_attachments_digest_check
        CHECK (content_digest ~ '^[0-9a-f]{64}$'),
    CONSTRAINT dlightrag_answer_artifact_attachments_size_check
        CHECK (size_bytes >= 0),
    CONSTRAINT dlightrag_answer_artifact_attachments_presentation_check
        CHECK (presentation IN
            ('image', 'video', 'markdown', 'html', 'pdf', 'text', 'download'))
)
"""

_CREATE_CORPUS_MUTATION_WINDOWS = """
CREATE TABLE IF NOT EXISTS dlightrag_corpus_mutation_windows (
    run_id          UUID        NOT NULL,
    window_number   INTEGER     NOT NULL,
    workspace       TEXT        NOT NULL,
    docs             BIGINT      NOT NULL,
    chunks           BIGINT      NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (run_id, window_number),
    FOREIGN KEY (run_id) REFERENCES dlightrag_runs (run_id) ON DELETE CASCADE,
    CONSTRAINT dlightrag_corpus_mutation_windows_nonnegative
        CHECK (window_number > 0 AND docs >= 0 AND chunks >= 0)
)
"""

_CREATE_COMMITTED_SPILLS = """
CREATE TABLE IF NOT EXISTS dlightrag_answer_committed_spills (
    owner_id        TEXT        NOT NULL,
    run_id          UUID        NOT NULL,
    resource_id     TEXT        NOT NULL,
    content_digest  TEXT        NOT NULL,
    size_bytes      BIGINT      NOT NULL,
    session_id      UUID        NOT NULL,
    intent_id       UUID        NOT NULL,
    PRIMARY KEY (owner_id, run_id, resource_id),
    FOREIGN KEY (owner_id, run_id)
        REFERENCES dlightrag_runs (owner_id, run_id) ON DELETE CASCADE
)
"""

# Agent Session memory: the notes a Session owns (ADR 0019). It cascades with its
# Session, which is deleted only when no routing row references it, and it holds no
# reference to the Run that wrote a note: memory outlives the Run that wrote it, so
# the writer is attribution rather than a dependency whose cleanup reaches it.
_CREATE_SESSION_NOTES = """
CREATE TABLE IF NOT EXISTS dlightrag_answer_session_notes (
    owner_id           TEXT        NOT NULL,
    session_id         UUID        NOT NULL,
    relative_path      TEXT        NOT NULL,
    size_bytes         BIGINT      NOT NULL,
    content_digest     TEXT        NOT NULL,
    content            BYTEA       NOT NULL,
    revision           BIGINT      NOT NULL,
    written_by_run_id  UUID        NOT NULL,
    updated_at         TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (owner_id, session_id, relative_path),
    FOREIGN KEY (owner_id, session_id)
        REFERENCES dlightrag_agent_sessions (owner_id, session_id) ON DELETE CASCADE,
    CONSTRAINT dlightrag_answer_session_notes_size_check
        CHECK (size_bytes = octet_length(content)),
    CONSTRAINT dlightrag_answer_session_notes_digest_check
        CHECK (length(content_digest) = 64),
    CONSTRAINT dlightrag_answer_session_notes_revision_check CHECK (revision >= 1)
)
"""

# What a thumb down has to say: one of the reasons the reader is offered, or words of their own. A
# thumb up says nothing and is held to that above.
_FEEDBACK_SAYS_WHY = "value = 'up' OR cardinality(reasons) >= 1 OR btrim(coalesce(note, '')) <> ''"

# One reader's judgement of one answered message: the vote, why, and any words of their own.
# It hangs off the Run, so deleting the Run takes the judgement with it, and it is keyed by the
# message's own place in its Session, which never moves.
_CREATE_ANSWER_FEEDBACK = f"""
CREATE TABLE IF NOT EXISTS dlightrag_answer_feedback (
    owner_id   TEXT        NOT NULL,
    run_id     UUID        NOT NULL,
    agent      TEXT        NOT NULL,
    sequence   BIGINT      NOT NULL,
    value      TEXT        NOT NULL,
    reasons    TEXT[]      NOT NULL DEFAULT '{{}}',
    note       TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, run_id, agent, sequence),
    FOREIGN KEY (owner_id, run_id)
        REFERENCES dlightrag_runs (owner_id, run_id) ON DELETE CASCADE,
    CONSTRAINT dlightrag_answer_feedback_value_check CHECK (value IN ('up', 'down')),
    CONSTRAINT dlightrag_answer_feedback_note_check CHECK (note IS NULL OR length(note) <= 2000),
    CONSTRAINT dlightrag_answer_feedback_says_why_check CHECK ({_FEEDBACK_SAYS_WHY}),
    CONSTRAINT dlightrag_answer_feedback_sequence_check CHECK (sequence >= 1)
)
"""

# The settings an administrator changes while the deployment runs: one document per policy,
# replaced whole, which every request that depends on a policy reads afresh. A key is one the
# application registers, so the table says only what a document is, and the application owns
# what each one must hold.
_CREATE_RUNTIME_POLICIES = """
CREATE TABLE IF NOT EXISTS dlightrag_runtime_policies (
    key        TEXT        NOT NULL,
    value      JSONB       NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_by TEXT        NOT NULL,
    PRIMARY KEY (key),
    CONSTRAINT dlightrag_runtime_policies_key_check CHECK (length(key) BETWEEN 1 AND 64),
    CONSTRAINT dlightrag_runtime_policies_value_check CHECK (jsonb_typeof(value) = 'object')
)
"""

# Every write of a Runtime Policy, so an administrator can see who changed what and when and read the value
# before. It is the deployment's record, not an owner's: no `owner_id`, and `changed_by` names the
# administrator who answers for the change. The write that adds a row removes what is older than a year or
# beyond a policy's newest hundred (`PolicyRunStoreMixin`), so it is bounded without a sweep of its own.
_CREATE_RUNTIME_POLICY_CHANGES = """
CREATE TABLE IF NOT EXISTS dlightrag_runtime_policy_changes (
    change_id  BIGINT      GENERATED ALWAYS AS IDENTITY,
    key        TEXT        NOT NULL,
    changed_at TIMESTAMPTZ NOT NULL,
    changed_by TEXT        NOT NULL,
    previous   JSONB,
    -- NULL is the policy restored to what the code says: nothing is stored then, and it follows the code.
    value      JSONB,
    PRIMARY KEY (change_id),
    CONSTRAINT dlightrag_runtime_policy_changes_key_check CHECK (length(key) BETWEEN 1 AND 64),
    CONSTRAINT dlightrag_runtime_policy_changes_previous_check
        CHECK (previous IS NULL OR jsonb_typeof(previous) = 'object'),
    CONSTRAINT dlightrag_runtime_policy_changes_value_check
        CHECK (value IS NULL OR jsonb_typeof(value) = 'object')
)
"""

# Each owner's Conversation Contribution: whether their conversations may be used to evaluate and
# train models, and any post-opt-out re-enable cutoff (ADR 0010). An owner with no row contributes
# by default (contribute = TRUE, contribute_since = NULL). Turning it off clears the cutoff, and
# the table refuses an off row that still carries a cutoff.
_CREATE_PRIVACY_SETTINGS = """
CREATE TABLE IF NOT EXISTS dlightrag_privacy_settings (
    owner_id         TEXT        NOT NULL,
    contribute       BOOLEAN     NOT NULL DEFAULT TRUE,
    contribute_since TIMESTAMPTZ,
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id),
    CONSTRAINT dlightrag_privacy_settings_since_check
        CHECK (contribute OR contribute_since IS NULL)
)
"""

_DROP_STALE_RUNS_CLAIM_INDEX = """
DO $$
DECLARE
    idx_def TEXT;
BEGIN
    SELECT pg_catalog.pg_get_indexdef(c.oid) INTO idx_def
    FROM pg_catalog.pg_class c
    WHERE c.oid = to_regclass('idx_dlightrag_runs_claim');
    IF idx_def IS NOT NULL AND idx_def NOT LIKE '%(lane, created_at, run_id)%' THEN
        DROP INDEX idx_dlightrag_runs_claim;
    END IF;
END
$$
"""

_DROP_STALE_RUNS_CANCEL_PENDING_INDEX = """
DO $$
DECLARE
    idx_def TEXT;
BEGIN
    SELECT pg_catalog.pg_get_indexdef(c.oid) INTO idx_def
    FROM pg_catalog.pg_class c
    WHERE c.oid = to_regclass('idx_dlightrag_runs_cancel_pending');
    IF idx_def IS NOT NULL AND idx_def NOT LIKE '%queued%' THEN
        DROP INDEX idx_dlightrag_runs_cancel_pending;
    END IF;
END
$$
"""

RUN_MIGRATIONS = (
    Migration(
        "baseline",
        "Create the RunRuntime and Answer projection schema",
        (
            # One of the current indexes is a trigram index, so the extension it needs is created
            # first: a fresh database is complete once this runs.
            "CREATE EXTENSION IF NOT EXISTS pg_trgm SCHEMA public",
            _CREATE_RUNS,
            _CREATE_EVENTS,
            _ENFORCE_RUN_EVENT_CONSTRAINTS,
            _CREATE_RUN_EVENT_CONSTRAINT_TRIGGER,
            _CREATE_SESSIONS,
            _CREATE_ENTRIES,
            _CREATE_SESSION_REGISTERS,
            _CREATE_EVIDENCE,
            _CREATE_ANSWER_FEEDBACK,
            _CREATE_RESOURCES,
            _CREATE_BLOBS,
            _CREATE_BLOB_CHUNKS,
            _CREATE_RUN_ARTIFACTS,
            _CREATE_ROUTING,
            _CREATE_CHILD_SESSIONS,
            _CREATE_AGENT_CONTROLS,
            _CREATE_CHILD_OPERATIONS,
            _CREATE_CHILD_GUIDANCE,
            # Before the indexes: goals, schedules, and data research tables carry declared indexes.
            *ANSWER_GOALS_DDL,
            *SCHEDULES_DDL,
            *_CREATE_INDEXES,
            _CREATE_CORPUS_MUTATION_WINDOWS,
            _CREATE_WORKSPACE_INVENTORY,
            _CREATE_SESSION_WORKSPACE_HEADS,
            _CREATE_SESSION_WORK_HEADS,
            _CREATE_SESSION_WORKSPACE_SNAPSHOTS,
            _CREATE_ARTIFACT_ATTACHMENT_ORDER,
            _CREATE_ARTIFACT_ATTACHMENTS,
            _CREATE_COMMITTED_SPILLS,
            _CREATE_SESSION_NOTES,
            *MEMORY_SETTINGS_DDL,
            *AGENT_BROWSER_LEASES_DDL,
            *AGENT_ACCOUNTS_DDL,
            *AGENT_ACCOUNT_SETTINGS_DDL,
            _CREATE_RUNTIME_POLICIES,
            _CREATE_RUNTIME_POLICY_CHANGES,
            _CREATE_PRIVACY_SETTINGS,
            *SESSION_MEMORY_PROGRESS_DDL,
        ),
    ),
    Migration(
        "20261227_control_plane_scaling_and_human_wait",
        "Add evidence compaction tracking, scaling indexes, and queued human-wait event trigger",
        (
            "ALTER TABLE dlightrag_runs ADD COLUMN IF NOT EXISTS evidence_compacted_at TIMESTAMPTZ",
            _RUNS_EVIDENCE_COMPACTION_INDEX.ddl,
            _CHILD_SESSIONS_CHILD_INDEX.ddl,
            _CHILD_SESSIONS_WORKING_STATE_INDEX.ddl,
            _CHILD_OPERATIONS_WORKING_STATE_INDEX.ddl,
            *(index.ddl for index in ANSWER_GOALS_INDEXES),
            _DROP_STALE_RUNS_CLAIM_INDEX,
            _RUNS_CLAIM_INDEX.ddl,
            _DROP_STALE_RUNS_CANCEL_PENDING_INDEX,
            _RUNS_CANCEL_PENDING_INDEX.ddl,
            _ENFORCE_RUN_EVENT_CONSTRAINTS,
        ),
    ),
)

_RUN_TABLES = (
    ANSWER_GOALS_SCHEMA_TABLE,
    *SCHEDULES_SCHEMA_TABLES,
    TableRequirement(
        name="dlightrag_answer_session_notes",
        columns=(
            "owner_id",
            "session_id",
            "relative_path",
            "size_bytes",
            "content_digest",
            "content",
            "revision",
            "written_by_run_id",
            "updated_at",
        ),
        primary_key=("owner_id", "session_id", "relative_path"),
        foreign_keys=(
            ForeignKeyRequirement(
                columns=("owner_id", "session_id"), references="dlightrag_agent_sessions"
            ),
        ),
        checks=(
            "dlightrag_answer_session_notes_size_check",
            "dlightrag_answer_session_notes_digest_check",
            "dlightrag_answer_session_notes_revision_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_runs",
        columns=(
            "owner_id",
            "run_id",
            "run_kind",
            "lane",
            "submitted_by",
            "access_scope_kind",
            "submission_key",
            "prepared_input_json",
            "accepted_input_json",
            "request_fingerprint",
            "status",
            "phase",
            "stop_reason",
            "cancel_requested_at",
            "lease_owner",
            "lease_expires_at",
            "fencing_epoch",
            "durable_progress_version",
            "last_reclaim_progress_version",
            "reclaims_without_progress",
            "next_event_sequence",
            "events_trimmed_at",
            "evidence_compacted_at",
            "result_json",
            "error_kind",
            "error_message",
            "retention_seconds",
            "purge_after",
            "next_attempt_at",
            "checkpoint_json",
            "handoff_started_at",
            "superseded_by_run_id",
            "created_at",
            "updated_at",
            "started_at",
            "finished_at",
            "agent_workspace_epoch",
        ),
        primary_key=("owner_id", "run_id"),
        checks=(
            "dlightrag_runs_kind_check",
            "dlightrag_runs_lane_check",
            "dlightrag_runs_scope_check",
            "dlightrag_runs_status_check",
            "dlightrag_runs_counter_check",
            "dlightrag_runs_lease_check",
            "dlightrag_runs_terminal_check",
            "dlightrag_runs_result_check",
            "dlightrag_runs_error_check",
            "dlightrag_runs_prepared_input_check",
            "dlightrag_runs_workspace_epoch_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_corpus_mutation_windows",
        columns=("run_id", "window_number", "workspace", "docs", "chunks", "created_at"),
        primary_key=("run_id", "window_number"),
        foreign_keys=(ForeignKeyRequirement(columns=("run_id",), references="dlightrag_runs"),),
        checks=("dlightrag_corpus_mutation_windows_nonnegative",),
    ),
    TableRequirement(
        name="dlightrag_run_events",
        columns=(
            "owner_id",
            "run_id",
            "event_sequence",
            "event_type",
            "payload",
            "created_at",
        ),
        primary_key=("owner_id", "run_id", "event_sequence"),
        foreign_keys=(
            ForeignKeyRequirement(columns=("owner_id", "run_id"), references="dlightrag_runs"),
        ),
        checks=("dlightrag_run_events_sequence_check",),
        triggers=("trg_dlightrag_run_events_enforce",),
    ),
    TableRequirement(
        name="dlightrag_agent_sessions",
        columns=(
            "owner_id",
            "session_id",
            "lease_run_id",
            "commit_sequence",
            "fencing_epoch",
            "last_sequence",
            "created_at",
            "updated_at",
        ),
        primary_key=("owner_id", "session_id"),
        checks=(
            "dlightrag_agent_sessions_commit_sequence_check",
            "dlightrag_agent_sessions_fencing_check",
            "dlightrag_agent_sessions_sequence_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_agent_session_entries",
        columns=(
            "owner_id",
            "session_id",
            "sequence",
            "entry_id",
            "parent_entry_id",
            "entry_type",
            "schema_version",
            "timestamp",
            "payload_json",
            "search_text",
            "run_id",
        ),
        primary_key=("owner_id", "session_id", "sequence"),
        unique=(
            ("entry_id",),
            ("owner_id", "session_id", "entry_id"),
        ),
        foreign_keys=(
            ForeignKeyRequirement(
                columns=("owner_id", "session_id"),
                references="dlightrag_agent_sessions",
            ),
            ForeignKeyRequirement(
                columns=("owner_id", "session_id", "parent_entry_id"),
                references="dlightrag_agent_session_entries",
            ),
        ),
        checks=(
            "dlightrag_agent_session_entries_sequence_check",
            "dlightrag_agent_session_entries_type_check",
            "dlightrag_agent_session_entries_version_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_agent_session_registers",
        columns=(
            "owner_id",
            "session_id",
            "register_kind",
            "register_key",
            "sequence",
            "payload_json",
        ),
        primary_key=(
            "owner_id",
            "session_id",
            "register_kind",
            "register_key",
        ),
        foreign_keys=(
            ForeignKeyRequirement(
                columns=("owner_id", "session_id"),
                references="dlightrag_agent_sessions",
            ),
        ),
        checks=(
            "dlightrag_agent_session_registers_kind_check",
            "dlightrag_agent_session_registers_sequence_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_answer_evidence",
        columns=(
            "owner_id",
            "run_id",
            "session_id",
            "intent_id",
            "result_ordinal",
            "content_digest",
            "locator_digest",
            "content",
            "locator",
            "content_slimmed",
            "created_at",
        ),
        primary_key=("owner_id", "run_id", "session_id", "intent_id", "result_ordinal"),
        foreign_keys=(
            ForeignKeyRequirement(columns=("owner_id", "run_id"), references="dlightrag_runs"),
        ),
        checks=(
            "dlightrag_answer_evidence_ordinal_check",
            "dlightrag_answer_evidence_digest_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_answer_resources",
        columns=(
            "owner_id",
            "run_id",
            "resource_id",
            "kind",
            "safe_name",
            "media_type",
            "capabilities",
            "ordinal",
            "blob_digest",
            "locator_digest",
            "source_locator",
            "session_id",
            "intent_id",
            "result_ordinal",
            "created_at",
        ),
        primary_key=("owner_id", "run_id", "resource_id"),
        foreign_keys=(
            ForeignKeyRequirement(columns=("owner_id", "run_id"), references="dlightrag_runs"),
        ),
        checks=(
            "dlightrag_answer_resources_kind_check",
            "dlightrag_answer_resources_blob_link_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_blobs",
        columns=("owner_id", "digest", "byte_size", "created_at"),
        primary_key=("owner_id", "digest"),
        checks=(
            "dlightrag_blobs_digest_check",
            "dlightrag_blobs_size_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_blob_chunks",
        columns=("owner_id", "digest", "chunk_index", "content"),
        primary_key=("owner_id", "digest", "chunk_index"),
        foreign_keys=(
            ForeignKeyRequirement(columns=("owner_id", "digest"), references="dlightrag_blobs"),
        ),
        checks=("dlightrag_blob_chunks_index_check",),
    ),
    TableRequirement(
        name="dlightrag_answer_run_artifacts",
        columns=(
            "owner_id",
            "run_id",
            "resource_id",
            "reference_kind",
            "ordinal",
            "digest",
            "filename",
            "mime_type",
            "transform_locator",
            "created_at",
        ),
        primary_key=("owner_id", "run_id", "resource_id"),
        unique=(("owner_id", "run_id", "reference_kind", "ordinal"),),
        foreign_keys=(
            ForeignKeyRequirement(columns=("owner_id", "run_id"), references="dlightrag_runs"),
            ForeignKeyRequirement(columns=("owner_id", "digest"), references="dlightrag_blobs"),
        ),
        checks=(
            "dlightrag_answer_run_artifacts_kind_check",
            "dlightrag_answer_run_artifacts_ordinal_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_answer_workspace_inventory",
        columns=(
            "owner_id",
            "run_id",
            "relative_path",
            "entry_type",
            "mode",
            "size_bytes",
            "content_digest",
        ),
        primary_key=("owner_id", "run_id", "relative_path"),
        foreign_keys=(
            ForeignKeyRequirement(columns=("owner_id", "run_id"), references="dlightrag_runs"),
        ),
    ),
    TableRequirement(
        name="dlightrag_session_workspace_heads",
        columns=(
            "owner_id",
            "session_id",
            "lane_id",
            "head_run_id",
            "manifest_digest",
            "revision",
            "committed_at",
        ),
        primary_key=("owner_id", "session_id", "lane_id"),
        foreign_keys=(
            ForeignKeyRequirement(
                columns=("owner_id", "session_id"),
                references="dlightrag_agent_sessions",
            ),
        ),
        checks=(
            "dlightrag_session_workspace_heads_revision_check",
            "dlightrag_session_workspace_heads_digest_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_session_workspace_snapshots",
        columns=(
            "owner_id",
            "session_id",
            "run_id",
            "parent_run_id",
            "manifest_digest",
            "manifest_json",
            "created_at",
        ),
        primary_key=("owner_id", "session_id", "run_id"),
        foreign_keys=(
            ForeignKeyRequirement(
                columns=("owner_id", "session_id"),
                references="dlightrag_agent_sessions",
            ),
        ),
        checks=("dlightrag_session_workspace_snapshots_digest_check",),
    ),
    TableRequirement(
        name="dlightrag_session_work_heads",
        columns=("owner_id", "session_id", "active_run_id", "revision", "updated_at"),
        primary_key=("owner_id", "session_id"),
        checks=("dlightrag_session_work_heads_revision_check",),
    ),
    TableRequirement(
        name="dlightrag_answer_artifact_attachments",
        columns=(
            "owner_id",
            "run_id",
            "relative_path",
            "label",
            "content_digest",
            "size_bytes",
            "presentation",
            "session_id",
            "intent_id",
            "sources",
            "attachment_order",
            "attached_at",
        ),
        primary_key=("owner_id", "run_id", "relative_path"),
        foreign_keys=(
            ForeignKeyRequirement(columns=("owner_id", "run_id"), references="dlightrag_runs"),
        ),
        checks=(
            "dlightrag_answer_artifact_attachments_digest_check",
            "dlightrag_answer_artifact_attachments_size_check",
            "dlightrag_answer_artifact_attachments_presentation_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_answer_run_routing",
        columns=(
            "owner_id",
            "run_id",
            "model_fingerprints",
            "context_policy_revision",
            "agent_session_id",
            "agent_lane_id",
            "source_lane_id",
            "fork_point_entry_id",
            "fork_point_projection_id",
            "created_at",
            "updated_at",
        ),
        primary_key=("owner_id", "run_id"),
        foreign_keys=(
            ForeignKeyRequirement(columns=("owner_id", "run_id"), references="dlightrag_runs"),
        ),
        checks=(),
    ),
    TableRequirement(
        name="dlightrag_answer_child_sessions",
        columns=(
            "owner_id",
            "run_id",
            "child_session_id",
            "parent_session_id",
            "parent_call_id",
            "parent_intent_id",
            "status",
            "cancel_requested_at",
            "summary",
            "objective",
            "context_mode",
            "model_role",
            "tools_json",
            "usage_json",
            "depth",
            "context_snapshot_json",
            "plan_json",
            "budget_json",
            "host_state_json",
            "lease_owner",
            "lease_expires_at",
            "fencing_epoch",
            "created_at",
            "updated_at",
        ),
        primary_key=("owner_id", "run_id", "child_session_id"),
        foreign_keys=(
            ForeignKeyRequirement(columns=("owner_id", "run_id"), references="dlightrag_runs"),
        ),
        checks=(
            "dlightrag_answer_child_sessions_status_check",
            "dlightrag_answer_child_sessions_depth_check",
            "dlightrag_answer_child_sessions_fencing_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_agent_controls",
        columns=(
            "owner_id",
            "run_id",
            "control_sequence",
            "kind",
            "content",
            "target_session_id",
            "target_operation_id",
            "origin",
            "submission_key",
            "request_fingerprint",
            "consumed_at",
            "created_at",
        ),
        primary_key=("owner_id", "run_id", "control_sequence"),
        foreign_keys=(
            ForeignKeyRequirement(columns=("owner_id", "run_id"), references="dlightrag_runs"),
        ),
        checks=(
            "dlightrag_agent_controls_sequence_check",
            "dlightrag_agent_controls_kind_check",
            "dlightrag_agent_controls_content_check",
            "dlightrag_agent_controls_target_check",
            "dlightrag_agent_controls_origin_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_answer_child_operations",
        columns=(
            "owner_id",
            "run_id",
            "child_session_id",
            "operation_sequence",
            "operation_id",
            "idempotency_key",
            "request_fingerprint",
            "content",
            "origin",
            "status",
            "cancellation_origin",
            "summary",
            "usage_json",
            "outcome_json",
            "created_at",
            "updated_at",
        ),
        primary_key=("owner_id", "run_id", "child_session_id", "operation_sequence"),
        unique=(
            ("owner_id", "run_id", "child_session_id", "operation_id"),
            ("owner_id", "run_id", "child_session_id", "idempotency_key"),
        ),
        foreign_keys=(
            ForeignKeyRequirement(
                columns=("owner_id", "run_id", "child_session_id"),
                references="dlightrag_answer_child_sessions",
            ),
        ),
        checks=(
            "dlightrag_answer_child_operations_sequence_check",
            "dlightrag_answer_child_operations_status_check",
            "dlightrag_answer_child_operations_origin_check",
            "dlightrag_answer_child_operations_cancellation_origin_check",
            "dlightrag_answer_child_operations_content_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_answer_child_guidance",
        columns=(
            "owner_id",
            "run_id",
            "request_id",
            "child_session_id",
            "child_operation_id",
            "parent_session_id",
            "question",
            "status",
            "reply",
            "reply_origin",
            "reply_submission_key",
            "reply_fingerprint",
            "expires_at",
            "replied_at",
            "created_at",
            "updated_at",
        ),
        primary_key=("owner_id", "run_id", "request_id"),
        foreign_keys=(
            ForeignKeyRequirement(
                columns=("owner_id", "run_id", "child_session_id"),
                references="dlightrag_answer_child_sessions",
            ),
        ),
        checks=(
            "dlightrag_answer_child_guidance_status_check",
            "dlightrag_answer_child_guidance_question_check",
            "dlightrag_answer_child_guidance_reply_check",
            "dlightrag_answer_child_guidance_reply_origin_check",
        ),
    ),
    MEMORY_SETTINGS_SCHEMA_TABLE,
    SESSION_MEMORY_PROGRESS_SCHEMA_TABLE,
    AGENT_BROWSER_LEASES_SCHEMA_TABLE,
    AGENT_ACCOUNTS_SCHEMA_TABLE,
    AGENT_ACCOUNT_SETTINGS_SCHEMA_TABLE,
    TableRequirement(
        name="dlightrag_answer_committed_spills",
        columns=(
            "owner_id",
            "run_id",
            "resource_id",
            "content_digest",
            "size_bytes",
            "session_id",
            "intent_id",
        ),
        primary_key=("owner_id", "run_id", "resource_id"),
        foreign_keys=(
            ForeignKeyRequirement(columns=("owner_id", "run_id"), references="dlightrag_runs"),
        ),
    ),
    TableRequirement(
        name="dlightrag_answer_feedback",
        columns=(
            "owner_id",
            "run_id",
            "agent",
            "sequence",
            "value",
            "reasons",
            "note",
            "created_at",
            "updated_at",
        ),
        primary_key=("owner_id", "run_id", "agent", "sequence"),
        foreign_keys=(
            ForeignKeyRequirement(columns=("owner_id", "run_id"), references="dlightrag_runs"),
        ),
        checks=(
            "dlightrag_answer_feedback_value_check",
            "dlightrag_answer_feedback_note_check",
            "dlightrag_answer_feedback_says_why_check",
            "dlightrag_answer_feedback_sequence_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_runtime_policies",
        columns=("key", "value", "updated_at", "updated_by"),
        primary_key=("key",),
        checks=(
            "dlightrag_runtime_policies_key_check",
            "dlightrag_runtime_policies_value_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_runtime_policy_changes",
        columns=("change_id", "key", "changed_at", "changed_by", "previous", "value"),
        primary_key=("change_id",),
        checks=(
            "dlightrag_runtime_policy_changes_key_check",
            "dlightrag_runtime_policy_changes_previous_check",
            "dlightrag_runtime_policy_changes_value_check",
        ),
    ),
    TableRequirement(
        name="dlightrag_privacy_settings",
        columns=("owner_id", "contribute", "contribute_since", "updated_at"),
        primary_key=("owner_id",),
        checks=("dlightrag_privacy_settings_since_check",),
    ),
)

# What a reader verifies: every table above, plus every index the scope declares.
RUN_SCHEMA_TABLES = tuple(table.with_indexes(_RUN_INDEXES) for table in _RUN_TABLES)

__all__ = [
    "RUN_MIGRATIONS",
    "RUN_MIGRATION_SCOPE",
    "RUN_SCHEMA_TABLES",
    "_CREATE_ARTIFACT_ATTACHMENTS",
    "_ENFORCE_RUN_EVENT_CONSTRAINTS",
    "_RUN_INDEXES",
    "_RUN_TABLES",
]
