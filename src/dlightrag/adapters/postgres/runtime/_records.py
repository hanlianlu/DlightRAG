# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Shared row projections, SQL constants, validation, and notify helpers for PGRunStore."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from dlightrag.adapters.postgres.core._channels import RUN_EVENTS_CHANNEL, RUN_QUEUED_CHANNEL
from dlightrag.adapters.postgres.runtime._terminal import TERMINAL_RUN_EFFECTS
from dlightrag.adapters.postgres.runtime.schedules import usage_tokens
from dlightrag.application.answer.views.child_roster import stamp
from dlightrag.engine.agent.run.execution.lineage import ADOPTABLE_LINEAGE_KINDS
from dlightrag.engine.agent.tool_content import decode_tool_content, tool_content_message_fields
from dlightrag.engine.runtime.contracts import RunKind, RunLane
from dlightrag.engine.runtime.records import (
    IdempotencyKeyConflict,
    PendingArtifactReference,
    PreparedRunEnvelope,
    RunAccessScope,
    RunArtifactReference,
    RunCreation,
    RunEvent,
    RunRecord,
    parse_run_id,
    require_prepared_input_bounds,
)

# Resource kinds a later Run may adopt from an earlier Run on the same Session.
_ADOPTABLE_LINEAGE_KINDS = ADOPTABLE_LINEAGE_KINDS

_ABANDONED_ERROR_MESSAGE = "Run exceeded its reclaim-without-progress bound."
_BATCH_LIMIT = 200
#: How long a finished Run keeps its evidence whole and the working state its children
#: ran on, before the maintenance passes may drop what no reader needs again.
FINISHED_RUN_GRACE_SECONDS = 900.0
_EVENT_PAGE_LIMIT = 500
DEFAULT_QUERY_MAX_NONTERMINAL_RUNS = 30_000
# Validated by the deterministic bounded-control-plane campaign; see
# docs/run-runtime.md#load-evidence.
DEFAULT_CORPUS_MUTATION_MAX_NONTERMINAL_RUNS = 1_000

# How many matches one agent contributes to a search answer. It guards a query like a single
# character that matches a whole Run's worth of messages; the answer also states how many the Run
# holds in total, so a shortened list is never silent.
SEARCH_MATCHES_PER_AGENT = 2000

#: ``(expression, output name)`` for every column :func:`run_record` reads.
_RUN_COLUMN_SPECS: tuple[tuple[str, str], ...] = (
    ("owner_id", "owner_id"),
    ("run_id::text", "run_id"),
    ("run_kind", "run_kind"),
    ("lane", "lane"),
    ("submitted_by", "submitted_by"),
    ("access_scope_kind", "access_scope_kind"),
    ("submission_key", "submission_key"),
    ("request_fingerprint", "request_fingerprint"),
    ("prepared_input_json", "prepared_input"),
    ("accepted_input_json", "accepted_input"),
    ("status", "status"),
    ("phase", "phase"),
    ("stop_reason", "stop_reason"),
    ("cancel_requested_at", "cancel_requested_at"),
    ("lease_owner", "lease_owner"),
    ("lease_expires_at", "lease_expires_at"),
    ("fencing_epoch", "fencing_epoch"),
    ("durable_progress_version", "durable_progress_version"),
    ("last_reclaim_progress_version", "last_reclaim_progress_version"),
    ("reclaims_without_progress", "reclaims_without_progress"),
    ("next_event_sequence", "next_event_sequence"),
    ("events_trimmed_at", "events_trimmed_at"),
    ("result_json", "result_json"),
    ("error_kind", "error_kind"),
    ("error_message", "error_message"),
    ("created_at", "created_at"),
    ("updated_at", "updated_at"),
    ("started_at", "started_at"),
    ("finished_at", "finished_at"),
    ("purge_after", "purge_after"),
    ("next_attempt_at", "next_attempt_at"),
    ("checkpoint_json", "checkpoint_json"),
    ("handoff_started_at", "handoff_started_at"),
    ("superseded_by_run_id::text", "superseded_by_run_id"),
    ("agent_workspace_epoch", "agent_workspace_epoch"),
)


def run_columns(alias: str = "") -> str:
    """Project one run row's columns, optionally through a join alias."""
    prefix = f"{alias}." if alias else ""
    return ",\n".join(f"{prefix}{expression} AS {name}" for expression, name in _RUN_COLUMN_SPECS)


_RUN_COLUMNS = run_columns()

_SELECT_RUN = f"""
SELECT {_RUN_COLUMNS}
FROM dlightrag_runs
WHERE owner_id = $1 AND run_id = $2
"""  # noqa: S608 - interpolates only the trusted _RUN_COLUMNS constant

_SELECT_RUN_FOR_UPDATE = f"""
SELECT {_RUN_COLUMNS}
FROM dlightrag_runs
WHERE owner_id = $1 AND run_id = $2
FOR UPDATE
"""  # noqa: S608 - interpolates only the trusted _RUN_COLUMNS constant

_SELECT_RUN_BY_KEY = f"""
SELECT {_RUN_COLUMNS}
FROM dlightrag_runs
WHERE run_kind = $1 AND submitted_by = $2 AND submission_key = $3
"""  # noqa: S608 - interpolates only the trusted _RUN_COLUMNS constant

_SELECT_ROUTING = """
SELECT agent_session_id::text, agent_lane_id, source_lane_id,
       fork_point_entry_id, fork_point_projection_id
FROM dlightrag_answer_run_routing
WHERE owner_id = $1 AND run_id = $2
"""

# A Run that is not settled has no state it ended at, and the two columns are written
# by whichever attempt does settle it. Clearing them with the requeue keeps that true
# structurally: a later attempt whose own write fails inherits a refusal, not a head
# some abandoned attempt left behind.
_CLEAR_FORK_POINT = """
UPDATE dlightrag_answer_run_routing
SET fork_point_entry_id = NULL, fork_point_projection_id = NULL, updated_at = NOW()
WHERE owner_id = $1 AND run_id = $2
"""

_FINALIZE_UNLEASED = f"""
WITH bumped AS (
    UPDATE dlightrag_runs AS r
    SET status = $3::text,
        cancel_requested_at = CASE
            WHEN $3::text = 'cancelled' THEN COALESCE(r.cancel_requested_at, NOW())
            ELSE r.cancel_requested_at
        END,
        stop_reason = NULL,
        error_kind = $4::text,
        error_message = $5::text,
        phase = NULL,
        prepared_input_json = NULL,
        lease_owner = NULL,
        lease_expires_at = NULL,
        finished_at = NOW(),
        purge_after = NOW() + make_interval(secs => retention_seconds::double precision),
        updated_at = NOW(),
        next_event_sequence = r.next_event_sequence + 1
    WHERE (r.owner_id, r.run_id) IN (SELECT * FROM unnest($1::text[], $2::uuid[]))
      AND r.status IN ('queued', 'running')
      AND (r.lease_expires_at IS NULL OR r.lease_expires_at < NOW())
    RETURNING r.owner_id, r.run_id, r.next_event_sequence - 1 AS event_sequence
), {TERMINAL_RUN_EFFECTS}, inserted AS (
    INSERT INTO dlightrag_run_events (
        owner_id, run_id, event_sequence, event_type, payload
    )
    SELECT owner_id, run_id, event_sequence, $6::text, $7::jsonb FROM bumped
    RETURNING event_sequence
)
SELECT count(*)::int FROM inserted
"""  # noqa: S608 - interpolates only the trusted TERMINAL_RUN_EFFECTS constant

# An owner's 24-hour Answer token spend mirrors schedule token accounting: settled Run totals
# when present, and otherwise the usage of assistant_message entries recorded so far.
_OWNER_DAILY_RUN_USAGE = """
SELECT run_id, result_json -> 'usage' AS usage
FROM dlightrag_runs
WHERE owner_id = $1 AND run_kind = 'answer' AND created_at >= NOW() - INTERVAL '24 hours'
"""

_OWNER_DAILY_CALL_USAGE = """
SELECT run_id, payload_json -> 'usage' AS usage
FROM dlightrag_agent_session_entries
WHERE owner_id = $1 AND run_id = ANY($2::uuid[]) AND entry_type = 'assistant_message'
  AND payload_json ? 'usage'
"""


def _parse_uuid(value: str) -> uuid.UUID | None:
    try:
        return uuid.UUID(str(value))
    except TypeError, ValueError:
        return None


def _require_owner(owner_id: str) -> str:
    owner = str(owner_id).strip()
    if not owner:
        raise ValueError("owner_id cannot be empty")
    return owner


async def _notify_run_queued(conn: Any, lane: str) -> None:
    """Emit a ``RUN_QUEUED_CHANNEL`` wake for ``lane`` inside the queuing write transaction.

    Every immediate transition to ``status = 'queued'`` with ``next_attempt_at IS NULL OR
    next_attempt_at <= NOW()`` calls this helper inside its transaction so PostgreSQL delivers
    the ``NOTIFY`` atomically upon commit and no queued-transition path can drift.
    """
    await conn.execute("SELECT pg_notify($1, $2)", RUN_QUEUED_CHANNEL, lane)


async def _notify_run_event(conn: Any, run_id: uuid.UUID | str) -> None:
    """Emit a ``RUN_EVENTS_CHANNEL`` wake for ``run_id`` inside the event write transaction."""
    await conn.execute("SELECT pg_notify($1, $2)", RUN_EVENTS_CHANNEL, str(run_id))


async def _owner_daily_tokens_spent(conn: Any, owner_id: str) -> int:
    total = 0
    unstated: list[Any] = []
    for row in await conn.fetch(_OWNER_DAILY_RUN_USAGE, owner_id):
        tokens = usage_tokens(row["usage"])
        if tokens is None:
            unstated.append(row["run_id"])
        else:
            total += tokens
    if unstated:
        for row in await conn.fetch(_OWNER_DAILY_CALL_USAGE, owner_id, unstated):
            total += usage_tokens(row["usage"]) or 0
    return total


@dataclass(frozen=True, slots=True)
class _AcceptedRun:
    """What validation derived from one envelope before a connection is taken."""

    owner: str
    run_uuid: uuid.UUID
    prepared_json: str
    accepted_json: str
    superseded_uuid: uuid.UUID | None


def _validate_envelope(
    envelope: PreparedRunEnvelope, run_id: str
) -> tuple[str, uuid.UUID, str, str]:
    submitter = _require_owner(envelope.submitted_by)
    owner = _require_owner(envelope.access_scope.scope_id)
    if envelope.access_scope.kind == "owner" and owner != submitter:
        raise ValueError("owner-scoped runs must be submitted by their owner")
    if not envelope.submission_key:
        raise ValueError("submission_key must be non-empty")
    if not envelope.request_fingerprint:
        raise ValueError("request_fingerprint must be non-empty")
    if envelope.retention_seconds < 1:
        raise ValueError("retention_seconds must be positive")
    run_uuid = parse_run_id(run_id)
    if run_uuid is None:
        raise ValueError("run_id must be a canonical UUID")
    require_prepared_input_bounds(envelope.payload)
    payload = json.dumps(dict(envelope.payload), ensure_ascii=False, sort_keys=True)
    accepted_input = json.dumps(dict(envelope.accepted_input), ensure_ascii=False, sort_keys=True)
    return owner, run_uuid, payload, accepted_input


def _validate_acceptance(
    envelope: PreparedRunEnvelope,
    run_id: str,
    *,
    carries_answer_projections: bool,
    references: Sequence[PendingArtifactReference],
) -> _AcceptedRun:
    if envelope.run_kind in {"answer", "retrieval"} and envelope.lane != "query":
        raise ValueError("Answer and Retrieval runs execute on the query lane")
    if envelope.run_kind == "corpus_mutation" and envelope.lane != "corpus_mutation":
        raise ValueError("Corpus Mutation runs execute on the corpus_mutation lane")
    if envelope.run_kind == "corpus_mutation" and envelope.access_scope.kind != "workspace":
        raise ValueError("Corpus Mutation runs require workspace access scope")
    if envelope.supersedes_run_id is not None and envelope.run_kind != "corpus_mutation":
        raise ValueError("only Corpus Mutation runs may supersede a waiting mutation")
    if envelope.active_run_limit is not None and (
        envelope.run_kind != "answer" or envelope.active_run_limit < 1
    ):
        raise ValueError("an active run limit is one or more Answer runs")
    if envelope.owner_daily_token_limit is not None and (
        envelope.run_kind != "answer" or envelope.owner_daily_token_limit < 1
    ):
        raise ValueError("an owner daily token limit is one or more tokens for Answer runs")
    superseded_uuid = (
        parse_run_id(envelope.supersedes_run_id) if envelope.supersedes_run_id is not None else None
    )
    if envelope.supersedes_run_id is not None and superseded_uuid is None:
        raise ValueError("supersedes_run_id is invalid")
    if envelope.run_kind != "answer" and carries_answer_projections:
        raise ValueError("non-Answer runs cannot carry Answer-owned projections")
    if any(reference.reference_kind == "fetched_resource" for reference in references):
        # A fetched resource is worker-fenced run state, never accepted input.
        raise ValueError("fetched_resource references cannot be run creation inputs")
    owner, run_uuid, prepared_json, accepted_json = _validate_envelope(envelope, run_id)
    return _AcceptedRun(
        owner=owner,
        run_uuid=run_uuid,
        prepared_json=prepared_json,
        accepted_json=accepted_json,
        superseded_uuid=superseded_uuid,
    )


async def _replay(
    conn: Any, run_kind: str, submitted_by: str, key: str, fingerprint: str
) -> RunCreation | None:
    """Return the run this submitter's key already accepted; changed input conflicts."""
    row = await conn.fetchrow(_SELECT_RUN_BY_KEY, run_kind, submitted_by, key)
    if row is None:
        return None
    if str(row["request_fingerprint"]) != fingerprint:
        raise IdempotencyKeyConflict(
            f"owner {submitted_by} reused idempotency key {key} with different normalized input"
        )
    return RunCreation(run=run_record(row), replayed=True)


async def _replay_in(conn: Any, envelope: PreparedRunEnvelope) -> RunCreation | None:
    return await _replay(
        conn,
        envelope.run_kind,
        envelope.submitted_by,
        envelope.submission_key,
        envelope.request_fingerprint,
    )


def _json_object(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        loaded = json.loads(value)
        return dict(loaded) if isinstance(loaded, dict) else {}
    return dict(value) if isinstance(value, Mapping) else {}


def _json_value(value: Any) -> Any:
    if isinstance(value, str):
        return json.loads(value)
    return value


def _transcript_message(
    *,
    payload_json: Any,
    entry_type: str,
    sequence: int,
    timestamp: Any,
) -> dict[str, Any] | None:
    """One stored entry as the reader-facing message the transcript surfaces state.

    The projection is the store's: the role, the words, the Tool's decoded text and facts are the
    fields every transcript reader draws, so a page read and a Run-level read cannot disagree
    about what one entry says.

    An assistant message's reasoning is projected raw, exactly as it was stored: the store is not
    a reader edge, so masking and bounding belong to the surface that hands the reasoning to a
    reader (the Inspector activity page).
    """
    payload = _json_object(payload_json)
    at = stamp(timestamp)
    if entry_type in {"user_message", "control_message"}:
        return {
            "sequence": sequence,
            "role": "user",
            "content": payload.get("content"),
            "at": at,
        }
    if entry_type == "delivery_warning":
        return {
            "sequence": sequence,
            "role": "delivery",
            "content": "\n".join(str(item) for item in payload.get("findings") or ()),
            "attempt": payload.get("attempt"),
            "at": at,
        }
    if entry_type == "assistant_message":
        assistant: dict[str, Any] = {
            "sequence": sequence,
            "role": "assistant",
            "content": payload.get("content") or "",
            "reasoning": str(payload.get("reasoning") or ""),
            "tool_calls": list(payload.get("tool_calls") or ()),
            "at": at,
        }
        if isinstance(payload.get("stop_reason"), str):
            assistant["stop_reason"] = payload["stop_reason"]
        if isinstance(payload.get("usage"), Mapping):
            assistant["usage"] = dict(payload["usage"])
        if payload.get("cost") is not None:
            assistant["cost"] = payload["cost"]
        return assistant
    if entry_type == "compaction":
        compaction: dict[str, Any] = {
            "sequence": sequence,
            "role": "compaction",
            "content": str(payload.get("summary") or ""),
            "at": at,
        }
        if isinstance(payload.get("covered_through_sequence"), int):
            compaction["covered_through_sequence"] = payload["covered_through_sequence"]
        if isinstance(payload.get("first_retained_sequence"), int):
            compaction["first_retained_sequence"] = payload["first_retained_sequence"]
        return compaction
    if entry_type == "tool_result":
        outcome = str(payload.get("outcome") or "failed")
        stored_facts = payload.get("facts")
        message: dict[str, Any] = {
            "sequence": sequence,
            "role": "tool",
            "tool_call_id": str(payload.get("call_id") or ""),
            "name": str(payload.get("tool_name") or ""),
            "at": at,
            **tool_content_message_fields(decode_tool_content(payload.get("content"))),
            "is_error": outcome != "succeeded",
        }
        if isinstance(stored_facts, Mapping):
            message["facts"] = dict(stored_facts)
        # What a reader is shown where a protected Skill's text stood (ADR 0046).
        if isinstance(payload.get("reader_text"), str):
            message["reader_text"] = payload["reader_text"]
        return message
    return None


def _optional_int(row: Any, name: str) -> int | None:
    try:
        value = row[name]
    except KeyError, TypeError:
        return None
    return int(value) if value is not None else None


def run_record(row: Any) -> RunRecord:
    """Project one stored run row into the storage-neutral Runtime record."""
    prepared = row["prepared_input"]
    return RunRecord(
        run_id=str(row["run_id"]),
        run_kind=cast(RunKind, str(row["run_kind"])),
        lane=cast(RunLane, str(row["lane"])),
        submitted_by=str(row["submitted_by"]),
        access_scope=RunAccessScope(
            kind=cast(Literal["owner", "workspace"], str(row["access_scope_kind"])),
            scope_id=str(row["owner_id"]),
        ),
        submission_key=str(row["submission_key"]),
        request_fingerprint=str(row["request_fingerprint"]),
        prepared_input=_json_object(prepared) if prepared is not None else None,
        accepted_input=_json_object(row["accepted_input"]),
        status=row["status"],
        phase=row["phase"],
        stop_reason=row["stop_reason"],
        cancel_requested_at=row["cancel_requested_at"],
        lease_owner=row["lease_owner"],
        lease_expires_at=row["lease_expires_at"],
        fencing_epoch=int(row["fencing_epoch"]),
        durable_progress_version=int(row["durable_progress_version"]),
        last_reclaim_progress_version=int(row["last_reclaim_progress_version"]),
        reclaims_without_progress=int(row["reclaims_without_progress"]),
        next_event_sequence=int(row["next_event_sequence"]),
        events_trimmed_at=row["events_trimmed_at"],
        result=_json_object(row["result_json"]) if row["result_json"] is not None else None,
        error_kind=row["error_kind"],
        error_message=row["error_message"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        purge_after=row["purge_after"],
        next_attempt_at=row["next_attempt_at"],
        checkpoint=(
            _json_object(row["checkpoint_json"]) if row["checkpoint_json"] is not None else None
        ),
        handoff_started_at=row["handoff_started_at"],
        superseded_by_run_id=(
            str(row["superseded_by_run_id"]) if row["superseded_by_run_id"] is not None else None
        ),
        agent_workspace_epoch=_optional_int(row, "agent_workspace_epoch"),
    )


def _event_record(row: Any) -> RunEvent:
    return RunEvent(
        sequence=int(row["event_sequence"]),
        event_type=row["event_type"],
        payload=_json_object(row["payload"]),
        created_at=row["created_at"],
    )


def _reference_record(row: Any) -> RunArtifactReference:
    return RunArtifactReference(
        resource_id=str(row["resource_id"]),
        reference_kind=row["reference_kind"],
        ordinal=int(row["ordinal"]),
        digest=str(row["digest"]),
        filename=str(row["filename"]),
        mime_type=str(row["mime_type"]),
        transform_locator=_json_object(row["transform_locator"]),
        created_at=row["created_at"],
    )


def _like_literal(term: str) -> str:
    """The characters a word holds, as the pattern a `LIKE`/`ILIKE` reads literally."""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _labelled(agent: str | None, objective: str | None) -> dict[str, str]:
    """The agent a message came from, named as its own row names it, for a reader searching a Run."""
    if agent is None:
        return {}
    if agent == "main" or not objective:
        return {"agent": agent}
    return {"agent": agent, "agent_label": objective}
