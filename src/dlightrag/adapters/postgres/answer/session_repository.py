# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Claim-bound PostgreSQL Session, progress, evidence, resource, and blob repositories.

Every bound store embeds owner, run, worker, lease owner, and fencing epoch at
claim time; its public methods carry no fencing parameters. Each mutating
transaction starts by locking the run row under the lease-owner/epoch predicate,
so a stale or lost lease changes zero rows.

Runtime transitions atomically commit HostDelta, ordered Entries, exact typed
registers, Session commit sequence, and durable run progress.

Session mutation is repository-exclusive and validated inductively: every
committed state was produced by this adapter while holding the Session row lock,
so a new transaction validates its delta plus the affected Lane pairs rather
than rescanning immutable history or unrelated register payloads. Out-of-band
row edits and pre-existing unrelated corruption are outside the transaction
interface; full snapshot loading still decodes every persisted Entry/register
and fails when a caller explicitly reads corrupt state.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any, Literal

from dlightrag.adapters.postgres.core._errors import guard_payload, is_transient_postgres_failure
from dlightrag.adapters.postgres.core._operations import ConnectionPool
from dlightrag.adapters.postgres.core._pool import pg_pool
from dlightrag.adapters.postgres.runtime._lease import hold_run_lease, share_run_lease
from dlightrag.adapters.postgres.runtime._session_memory import BRANCH_RUNS_CTE
from dlightrag.adapters.postgres.runtime.run_blob_store import (
    BlobSizeConflict,
    write_complete_blob,
)
from dlightrag.engine.agent.run.resources.lineage import LineageAdoptionConflict
from dlightrag.engine.agent.session.effects import ToolResultEntry
from dlightrag.engine.agent.session.entries import (
    SessionEntry,
    ToolResultMessageEntry,
)
from dlightrag.engine.agent.session.ids import (
    EntryId,
    IntentId,
    LaneId,
    SessionId,
)
from dlightrag.engine.agent.session.operation import (
    OperationCancelled,
    OperationCompleted,
    OperationFailed,
    WaitingForHuman,
    format_human_wait_reply,
    next_state_after_human_wait,
)
from dlightrag.engine.agent.session.registers import (
    DeleteRegister,
    LaneHead,
    LaneState,
    OperationStateRegister,
    RegisterRecord,
    RegisterRef,
    RegisterWrite,
    SetRegister,
    decode_register,
)
from dlightrag.engine.agent.session.repository import (
    AgentSessionSnapshot,
)
from dlightrag.engine.agent.session.runtime import OperationEffectFailed
from dlightrag.engine.agent.session.transactions import (
    RegisterConflict,
    SessionTransaction,
    TransactionCommit,
    TransactionLeaseLost,
    TransactionOutcome,
)
from dlightrag.engine.dependencies import TransientDependencyError
from dlightrag.engine.runtime.coordinator import LeaseLostError
from dlightrag.engine.runtime.settlements import (
    EffectHostUpdate,
    FetchedResourceSettlementUpdate,
    MemoryOperationSettlement,
    OpaqueEvidenceResourceWrite,
    OpaqueEvidenceWrite,
)

_CHILD_LEASE_PREDICATE = """
SELECT 1
FROM dlightrag_answer_child_sessions
WHERE owner_id = $1 AND run_id = $2 AND child_session_id = $3
  AND lease_owner = $4 AND fencing_epoch = $5
  AND status = 'running'
FOR UPDATE
"""

_LOCK_SESSION = """
SELECT lease_run_id::text, commit_sequence, fencing_epoch, last_sequence
FROM dlightrag_agent_sessions
WHERE owner_id = $1 AND session_id = $2
FOR UPDATE
"""

_CREATE_SESSION = """
INSERT INTO dlightrag_agent_sessions (
    owner_id, session_id, lease_run_id, commit_sequence, fencing_epoch
)
VALUES ($1, $2, $3, 0, $4)
ON CONFLICT (owner_id, session_id) DO NOTHING
"""


_SELECT_SINGLE_REGISTER = """
SELECT sequence, payload_json
FROM dlightrag_agent_session_registers
WHERE owner_id = $1 AND session_id = $2
  AND register_kind = $3 AND register_key = $4
"""


async def resolve_human_wait_in_session(
    conn: Any,
    *,
    owner_id: str,
    run_id: uuid.UUID,
    session_id_str: str,
    lane_id_str: str,
    wait_id: str,
    action: Literal["reply", "hand_back"],
    selected_option: str | None = None,
    text: str | None = None,
    observation_text: str | None = None,
) -> dict[str, Any]:
    """Atomically settle one ``WaitingForHuman`` Operation state inside a PG transaction.

    Caller must hold ``FOR UPDATE`` on ``dlightrag_runs`` for ``(owner_id, run_id)``.
    Returns one of:
    - ``{"status": "resumed", ...}`` with paired ``tool_end`` and ``human_wait_resolved`` payloads
    - ``{"status": "invalid_action", "detail": ...}``
    - ``{"status": "invalid_reply", "detail": ...}``
    - ``{"status": "not_waiting"}``
    """
    session_uuid = _uuid(session_id_str)
    session_row = await conn.fetchrow(_LOCK_SESSION, owner_id, session_uuid)
    if session_row is None:
        return {"status": "not_waiting"}

    lane_state_row = await conn.fetchrow(
        _SELECT_SINGLE_REGISTER, owner_id, session_uuid, "lane_state", lane_id_str
    )
    if lane_state_row is None:
        return {"status": "not_waiting"}
    lane_state = decode_register(
        kind="lane_state",
        payload=_json_payload(lane_state_row["payload_json"]),
    )
    if (
        not isinstance(lane_state, LaneState)
        or lane_state.holder != str(run_id)
        or lane_state.active_operation_id is None
    ):
        return {"status": "not_waiting"}

    op_state_row = await conn.fetchrow(
        _SELECT_SINGLE_REGISTER,
        owner_id,
        session_uuid,
        "operation_state",
        lane_state.active_operation_id,
    )
    if op_state_row is None:
        return {"status": "not_waiting"}
    op_reg = decode_register(
        kind="operation_state",
        payload=_json_payload(op_state_row["payload_json"]),
    )
    if not isinstance(op_reg, OperationStateRegister):
        return {"status": "not_waiting"}
    state = op_reg.state
    if not isinstance(state, WaitingForHuman) or state.wait_id != wait_id:
        return {"status": "not_waiting"}

    expected_action = "reply" if state.wait_kind == "ask_user" else "hand_back"
    if action != expected_action:
        return {
            "status": "invalid_action",
            "detail": f"wait_kind {state.wait_kind!r} requires action {expected_action!r}",
        }

    norm_option = selected_option.strip() if isinstance(selected_option, str) else None
    norm_option = norm_option or None
    norm_text = text.strip() if isinstance(text, str) else None
    norm_text = norm_text or None
    if state.wait_kind == "ask_user":
        if norm_option is None and norm_text is None:
            return {
                "status": "invalid_reply",
                "detail": "reply requires either selected_option or text",
            }
        raw_options = state.prompt_payload.get("options")
        options = [str(opt) for opt in raw_options] if isinstance(raw_options, list) else []
        if norm_option is not None and options and norm_option not in options:
            return {
                "status": "invalid_reply",
                "detail": "selected_option must match one of the offered options",
            }
        if state.prompt_payload.get("allow_free_text") is False and norm_option is None:
            return {
                "status": "invalid_reply",
                "detail": "free-text replies are disabled for this prompt; select one of the options",
            }

    lane_head_row = await conn.fetchrow(
        _SELECT_SINGLE_REGISTER, owner_id, session_uuid, "lane_head", lane_id_str
    )
    if lane_head_row is None:
        raise ValueError("WaitingForHuman lane is missing its lane_head register")
    lane_head = decode_register(
        kind="lane_head",
        payload=_json_payload(lane_head_row["payload_json"]),
    )
    if not isinstance(lane_head, LaneHead):
        raise ValueError("lane_head register has the wrong type")

    item = state.batch.items[state.source_index]
    result_text = format_human_wait_reply(
        action=action,
        selected_option=norm_option,
        text=norm_text,
        observation_text=observation_text,
    )
    facts: dict[str, Any] = {
        "wait_id": state.wait_id,
        "wait_kind": state.wait_kind,
        "action": action,
    }
    if norm_option is not None:
        facts["selected_option"] = norm_option
    if norm_text is not None:
        facts["text"] = norm_text
    durable_result = ToolResultEntry.text(
        tool_name=item.tool_name,
        call_id=item.call_id,
        outcome="succeeded",
        text=result_text,
        facts=facts,
    )
    session_id = SessionId(session_id_str)
    lane_id = LaneId(lane_id_str)
    entry = ToolResultMessageEntry(
        entry_id=item.result_entry_id,
        session_id=session_id,
        timestamp=datetime.now(UTC),
        parent_entry_id=lane_head.entry_id,
        result=durable_result,
        intent_id=item.intent_id,
        source_index=item.source_index,
        contract_version=item.contract_version,
        input_schema_digest=item.input_schema_digest,
        replay_policy=item.replay_policy,
        attempt_id=state.attempt_id,
        effective_input_digest=item.effective_input_digest,
    )
    next_state = next_state_after_human_wait(state)
    next_commit_seq = int(session_row["commit_sequence"]) + 1
    entry_sequence = int(session_row["last_sequence"]) + 1

    entry_payload = [
        {
            "sequence": entry_sequence,
            "entry_id": entry.entry_id.value,
            "parent_entry_id": (
                entry.parent_entry_id.value if entry.parent_entry_id is not None else None
            ),
            "entry_type": entry.entry_type,
            "schema_version": entry.schema_version,
            "entry_timestamp": entry.timestamp.isoformat(),
            "payload_json": entry.canonical_payload(),
        }
    ]
    await guard_payload(
        conn.execute(
            _INSERT_ENTRIES,
            owner_id,
            session_uuid,
            json.dumps(entry_payload, ensure_ascii=False),
            run_id,
        ),
        surface="Session Entry",
    )

    sets = [
        SetRegister(LaneHead(lane_id, entry.entry_id)),
        SetRegister(OperationStateRegister(next_state)),
    ]
    register_payload = [
        {
            "register_kind": write.ref.kind,
            "register_key": write.ref.key,
            "payload_json": write.value.canonical_payload(),
        }
        for write in sets
    ]
    await guard_payload(
        conn.execute(
            _SET_REGISTERS,
            owner_id,
            session_uuid,
            next_commit_seq,
            json.dumps(register_payload, ensure_ascii=False),
        ),
        surface="Session Register",
    )
    if item.intent_id is not None:
        await conn.execute(
            _DELETE_REGISTERS,
            owner_id,
            session_uuid,
            ["tool_arguments"],
            [item.intent_id.value],
        )
    await conn.execute(_ADVANCE_SESSION, owner_id, session_uuid, 1)

    return {
        "status": "resumed",
        "wait_id": state.wait_id,
        "wait_kind": state.wait_kind,
        "tool_end_payload": {
            "tool_name": item.tool_name,
            "call_id": item.call_id,
            "source_index": item.source_index,
            "outcome": "succeeded",
            "text_chars": len(result_text),
            "entry_sequence": entry_sequence,
            "facts": facts,
            "session_commit_sequence": next_commit_seq,
        },
        "resolved_payload": {
            "wait_id": state.wait_id,
            "wait_kind": state.wait_kind,
            "action": action,
            "call_id": item.call_id,
            "tool_name": item.tool_name,
            "session_commit_sequence": next_commit_seq,
        },
    }


async def ensure_agent_session(
    conn: Any, *, owner_id: str, session_id: str, lease_run_id: str
) -> None:
    """Materialise a Session's row before its first Run claims the Lane.

    A Web conversation is its Agent Session from creation, but the Session row otherwise appears only
    when a Run claims it. Session-owned state that can exist before any Run (a goal) needs the row to
    hang from, so the conversation materializes it with a placeholder lease the first real claim
    replaces, because that run is not active.
    """
    await conn.execute(_CREATE_SESSION, owner_id, _uuid(session_id), _uuid(lease_run_id), 1)


_ACTIVE_SESSION_RUN = """
SELECT 1
FROM dlightrag_runs
WHERE owner_id = $1 AND run_id = $2
  AND status = 'running'
"""

_INSERT_ENTRIES = """
INSERT INTO dlightrag_agent_session_entries (
    owner_id, session_id, sequence, entry_id, parent_entry_id,
    entry_type, schema_version, timestamp, payload_json, search_text, run_id
)
SELECT $1, $2, input.sequence, input.entry_id, input.parent_entry_id,
       input.entry_type, input.schema_version, input.entry_timestamp, input.payload_json,
       -- The words of one entry as a reader sees them: a message keeps its own text, and a Tool
       -- result keeps content parts, so its own text parts are what a search reads, or the text
       -- a reader is shown in their place where they are a protected Skill's (ADR 0046): an
       -- index over the words themselves would let a phrase search find them. It is stored
       -- rather than derived on every read, so a search can be served by an index.
       CASE WHEN input.entry_type = 'tool_result'
            THEN coalesce(input.payload_json->>'reader_text', (
                   SELECT string_agg(part->>'text', E'\n')
                   FROM jsonb_array_elements(input.payload_json->'content') AS part
                   WHERE part ? 'text'
                 ), '')
            WHEN jsonb_typeof(input.payload_json->'content') = 'string'
            THEN input.payload_json->>'content'
            ELSE ''
       END,
       -- This repository is the Run's: one writer, so no caller can forget to state it.
       $4
FROM jsonb_to_recordset($3::jsonb) AS input(
    sequence BIGINT,
    entry_id UUID,
    parent_entry_id UUID,
    entry_type TEXT,
    schema_version INTEGER,
    entry_timestamp TIMESTAMPTZ,
    payload_json JSONB
)
"""

_ADVANCE_SESSION = """
UPDATE dlightrag_agent_sessions
SET commit_sequence = commit_sequence + 1,
    last_sequence = last_sequence + $3,
    updated_at = NOW()
WHERE owner_id = $1 AND session_id = $2
RETURNING commit_sequence
"""

_ADVANCE_PROGRESS = """
UPDATE dlightrag_runs
SET durable_progress_version = durable_progress_version + 1,
    updated_at = NOW()
WHERE owner_id = $1 AND run_id = $2
"""

_INSERT_MEMORY_OPERATION_EVENT = """
WITH bumped AS (
    UPDATE dlightrag_runs
    SET next_event_sequence = next_event_sequence + 1,
        updated_at = NOW()
    WHERE owner_id = $1 AND run_id = $2
      AND lease_owner = $3 AND fencing_epoch = $4
      AND status = 'running'
    RETURNING next_event_sequence - 1 AS event_sequence
)
INSERT INTO dlightrag_run_events (
    owner_id, run_id, event_sequence, event_type, payload
)
SELECT $1, $2, event_sequence, 'memory_operation_settled', $5::jsonb
FROM bumped
"""

_SELECT_SESSION_SNAPSHOT = """
SELECT commit_sequence, last_sequence
FROM dlightrag_agent_sessions
WHERE owner_id = $1 AND session_id = $2
"""

_SELECT_ENTRIES = """
SELECT sequence, entry_id::text, parent_entry_id::text, entry_type,
       schema_version, timestamp, payload_json
FROM dlightrag_agent_session_entries
WHERE owner_id = $1 AND session_id = $2
ORDER BY sequence
"""

_SELECT_ENTRY_DELTA = """
SELECT sequence, entry_id::text, parent_entry_id::text, entry_type,
       schema_version, timestamp, payload_json
FROM dlightrag_agent_session_entries
WHERE owner_id = $1 AND session_id = $2
  AND sequence > $3 AND sequence <= $4
ORDER BY sequence
"""

_SELECT_REGISTERS = """
SELECT r.register_kind, r.register_key, r.sequence,
       CASE
           WHEN r.register_kind = 'operation_meta'
            AND op.payload_json->>'state_type' IN ('completed', 'cancelled', 'failed')
           THEN r.payload_json || '{"plan_json": "{}"}'::jsonb
           ELSE r.payload_json
       END AS payload_json
FROM dlightrag_agent_session_registers AS r
LEFT JOIN dlightrag_agent_session_registers AS op
  ON r.register_kind = 'operation_meta'
 AND op.owner_id = r.owner_id
 AND op.session_id = r.session_id
 AND op.register_kind = 'operation_state'
 AND op.register_key = r.register_key
WHERE r.owner_id = $1 AND r.session_id = $2
ORDER BY r.register_kind, r.register_key
"""

_SLIM_TERMINAL_OPERATION_META = """
UPDATE dlightrag_agent_session_registers
SET payload_json = payload_json || '{"plan_json": "{}"}'::jsonb
WHERE owner_id = $1 AND session_id = $2
  AND register_kind = 'operation_meta'
  AND register_key = ANY($3::text[])
  AND payload_json->>'plan_json' <> '{}'
"""

_SELECT_EXPECTED_REGISTERS = """
WITH expected(register_kind, register_key, ordinal) AS (
    SELECT *
    FROM unnest($3::text[], $4::text[]) WITH ORDINALITY
)
SELECT expected.ordinal, expected.register_kind, expected.register_key, stored.sequence
FROM expected
LEFT JOIN dlightrag_agent_session_registers AS stored
  ON stored.owner_id = $1 AND stored.session_id = $2
 AND stored.register_kind = expected.register_kind
 AND stored.register_key = expected.register_key
ORDER BY expected.ordinal
"""

_SELECT_ENTRY_IDENTITIES = """
SELECT entry_id::text
FROM dlightrag_agent_session_entries
WHERE owner_id = $1 AND session_id = $2
  AND entry_id = ANY($3::uuid[])
"""

_SELECT_AFFECTED_LANES = """
SELECT register_kind, register_key,
       CASE
           WHEN register_kind = 'lane_state' AND register_key = ANY($4::text[])
           THEN payload_json
           ELSE NULL
       END AS payload_json
FROM dlightrag_agent_session_registers
WHERE owner_id = $1 AND session_id = $2
  AND register_kind IN ('lane_head', 'lane_state')
  AND register_key = ANY($3::text[])
"""

_SET_REGISTERS = """
INSERT INTO dlightrag_agent_session_registers (
    owner_id, session_id, register_kind, register_key, sequence, payload_json
)
SELECT $1, $2, input.register_kind, input.register_key, $3, input.payload_json
FROM jsonb_to_recordset($4::jsonb) AS input(
    register_kind TEXT,
    register_key TEXT,
    payload_json JSONB
)
ON CONFLICT (owner_id, session_id, register_kind, register_key)
DO UPDATE SET sequence = EXCLUDED.sequence, payload_json = EXCLUDED.payload_json
"""

_DELETE_REGISTERS = """
DELETE FROM dlightrag_agent_session_registers AS stored
USING unnest($3::text[], $4::text[]) AS input(register_kind, register_key)
WHERE stored.owner_id = $1 AND stored.session_id = $2
  AND stored.register_kind = input.register_kind
  AND stored.register_key = input.register_key
"""

_INSERT_EVIDENCE = """
INSERT INTO dlightrag_answer_evidence (
    owner_id, run_id, session_id, intent_id, result_ordinal,
    content_digest, locator_digest, content, locator
)
SELECT $1, $2, input.session_id, input.intent_id, input.result_ordinal,
       input.content_digest, input.locator_digest, input.content, input.locator
FROM unnest(
    $3::uuid[], $4::uuid[], $5::integer[],
    $6::text[], $7::text[], $8::bytea[], $9::bytea[]
) WITH ORDINALITY AS input(
    session_id, intent_id, result_ordinal,
    content_digest, locator_digest, content, locator, ordinality
)
ORDER BY input.ordinality
ON CONFLICT (owner_id, run_id, session_id, intent_id, result_ordinal) DO NOTHING
"""

_SELECT_LATEST_EVIDENCE = """
SELECT session_id::text, intent_id::text, result_ordinal,
       content_digest, locator_digest, content, locator
FROM dlightrag_answer_evidence
WHERE owner_id = $1 AND run_id = $2 AND session_id = $3
ORDER BY created_at DESC, result_ordinal DESC
LIMIT 1
"""

_SELECT_BRANCH_LATEST_EVIDENCE = f"""
{BRANCH_RUNS_CTE}
SELECT evidence.session_id::text, evidence.intent_id::text, evidence.result_ordinal,
       evidence.content_digest, evidence.locator_digest, evidence.content, evidence.locator
FROM dlightrag_answer_evidence AS evidence
WHERE evidence.owner_id = $1
  AND evidence.session_id = $2
  AND evidence.run_id < $3::uuid
  AND evidence.run_id IN (SELECT run_id FROM ancestry WHERE run_id IS NOT NULL)
ORDER BY evidence.run_id DESC, evidence.created_at DESC, evidence.result_ordinal DESC
LIMIT 1
"""  # noqa: S608 - interpolates only the trusted BRANCH_RUNS_CTE constant

_SELECT_LATEST_EVIDENCE_DIGEST = """
SELECT content_digest
FROM dlightrag_answer_evidence
WHERE owner_id = $1 AND run_id = $2 AND session_id = $3
ORDER BY created_at DESC, result_ordinal DESC
LIMIT 1
"""

_SELECT_EVIDENCE_CONFLICT = """
SELECT 1
FROM unnest(
    $3::uuid[], $4::uuid[], $5::integer[], $6::text[], $7::text[]
) AS input(session_id, intent_id, result_ordinal, content_digest, locator_digest)
LEFT JOIN dlightrag_answer_evidence AS stored
  ON stored.owner_id = $1 AND stored.run_id = $2
 AND stored.session_id = input.session_id
 AND stored.intent_id = input.intent_id
 AND stored.result_ordinal = input.result_ordinal
WHERE stored.content_digest IS NULL
   OR stored.content_digest IS DISTINCT FROM input.content_digest
   OR stored.locator_digest IS DISTINCT FROM input.locator_digest
LIMIT 1
"""

_INSERT_RESOURCE = """
INSERT INTO dlightrag_answer_resources (
    owner_id, run_id, resource_id, kind, safe_name, media_type, capabilities,
    ordinal, blob_digest, locator_digest, source_locator,
    session_id, intent_id, result_ordinal
)
VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8, $9, $10, $11, $12, $13, $14)
ON CONFLICT (owner_id, run_id, resource_id) DO UPDATE
SET capabilities = EXCLUDED.capabilities
    || dlightrag_answer_resources.capabilities
    || jsonb_build_object(
    'resource_aliases',
    to_jsonb(ARRAY(
        SELECT DISTINCT alias
        FROM jsonb_array_elements_text(
            COALESCE(dlightrag_answer_resources.capabilities->'resource_aliases', '[]'::jsonb)
            || COALESCE(EXCLUDED.capabilities->'resource_aliases', '[]'::jsonb)
        ) AS merged(alias)
        ORDER BY alias
    ))
)
WHERE dlightrag_answer_resources.kind = 'fetched_blob'
  AND EXCLUDED.kind = 'fetched_blob'
  AND dlightrag_answer_resources.blob_digest = EXCLUDED.blob_digest
  AND dlightrag_answer_resources.locator_digest = EXCLUDED.locator_digest
"""

_SELECT_RESOURCE_DIGESTS = """
SELECT kind, blob_digest, locator_digest
FROM dlightrag_answer_resources
WHERE owner_id = $1 AND run_id = $2 AND resource_id = $3
"""

# Blob cleanup deletes only Blobs it can lock (FOR UPDATE SKIP LOCKED) and no committed
# row names; rows this transaction is writing are invisible to it until the commit.
_HOLD_BLOBS = """
SELECT 1
FROM dlightrag_blobs
WHERE owner_id = $1 AND digest = ANY($2::text[])
ORDER BY digest
FOR KEY SHARE
"""


class _EvidenceIdentityConflict(Exception):
    """Rolls back the current settlement transaction as an EvidenceConflict."""


def _uuid(value: Any) -> Any:
    """Coerce a canonical id value to a PostgreSQL UUID parameter."""
    return uuid.UUID(str(value))


async def _changed_ledger_snapshots(
    conn: Any,
    *,
    owner_id: str,
    run_id: Any,
    writes: Sequence[OpaqueEvidenceWrite],
) -> list[OpaqueEvidenceWrite]:
    """Drop a Tool settlement's Evidence ledger snapshot the Session already stores.

    A Tool settlement carries the Session's whole ledger, so rewriting it after
    every Tool (a bash or ls call adds no Evidence) grows storage quadratically.
    Comparing inside the settlement transaction keeps this exact: a rolled-back
    settlement changes nothing, and a settlement whose host update was refused
    leaves the stored ledger behind, so the next snapshot differs and is written.
    """
    latest: dict[str, str | None] = {}
    for write in writes:
        if write.session_id not in latest:
            latest[write.session_id] = await conn.fetchval(
                _SELECT_LATEST_EVIDENCE_DIGEST, owner_id, run_id, _uuid(write.session_id)
            )
    return [write for write in writes if write.content_digest != latest[write.session_id]]


async def _write_evidence_identities(
    conn: Any,
    *,
    owner_id: str,
    run_id: Any,
    writes: Sequence[OpaqueEvidenceWrite],
) -> None:
    """Insert and verify one ordered evidence identity batch in two statements."""
    if not writes:
        return
    session_ids = [_uuid(write.session_id) for write in writes]
    intent_ids = [_uuid(write.intent_id) for write in writes]
    ordinals = [write.result_ordinal for write in writes]
    content_digests = [write.content_digest for write in writes]
    locator_digests = [write.locator_digest for write in writes]
    await conn.execute(
        _INSERT_EVIDENCE,
        owner_id,
        run_id,
        session_ids,
        intent_ids,
        ordinals,
        content_digests,
        locator_digests,
        [write.content for write in writes],
        [write.locator for write in writes],
    )
    if (
        await conn.fetchval(
            _SELECT_EVIDENCE_CONFLICT,
            owner_id,
            run_id,
            session_ids,
            intent_ids,
            ordinals,
            content_digests,
            locator_digests,
        )
        is not None
    ):
        raise _EvidenceIdentityConflict()


async def write_fetched_resources(
    conn: Any,
    *,
    owner_id: str,
    run_id: Any,
    updates: Sequence[FetchedResourceSettlementUpdate],
) -> None:
    """Write fetched Resources and their complete Blobs as rows of one Run.

    The Blobs that already exist are held first, so a cleanup that sees no
    committed row naming one skips it instead of deleting it before these rows
    commit; one it deleted already is written again. New Blob identities take one
    canonical lock order across transactions; rows keep the caller's order. A row
    already stored under the same identity and bytes only merges its aliases, and
    one naming other bytes is an identity conflict that rolls the caller's
    transaction back.
    """
    digests = sorted({update.complete_blob.digest for update in updates})
    if digests:
        await conn.execute(_HOLD_BLOBS, owner_id, digests)
    for update in sorted(updates, key=lambda item: item.complete_blob.digest):
        blob = update.complete_blob
        try:
            await write_complete_blob(
                conn,
                owner_id=owner_id,
                digest=blob.digest,
                total_bytes=blob.total_bytes,
                chunks=blob.chunks,
            )
        except BlobSizeConflict as exc:
            raise _EvidenceIdentityConflict() from exc
    for update in updates:
        write = update.resource
        await guard_payload(
            conn.execute(
                _INSERT_RESOURCE,
                owner_id,
                run_id,
                write.resource_id,
                "fetched_blob",
                write.safe_name,
                write.media_type,
                json.dumps(write.capabilities, ensure_ascii=False),
                write.ordinal,
                write.blob_digest,
                write.source_locator_digest,
                write.source_locator,
                write.session_id,
                write.intent_id,
                None,
            ),
            surface="Fetched Resource",
        )
        row = await conn.fetchrow(_SELECT_RESOURCE_DIGESTS, owner_id, run_id, write.resource_id)
        if (
            row is None
            or row["kind"] != "fetched_blob"
            or row["blob_digest"] != write.blob_digest
            or row["locator_digest"] != write.source_locator_digest
        ):
            raise _EvidenceIdentityConflict()


async def record_lineage_adoption(
    conn: Any,
    *,
    owner_id: str,
    run_id: Any,
    worker_id: str,
    fencing_epoch: int,
    resources: Sequence[FetchedResourceSettlementUpdate],
) -> None:
    """Write one adoption's rows and Blobs in one transaction under the Run lease.

    The Run row is locked first, as every fenced write of more than one statement
    does, so a reclaimed Run refuses a stale worker and nothing is written. The rows
    are written the way settlement writes them: recording one adoption again, or
    settling its view again later, only merges aliases, and a row naming other
    bytes refuses the whole adoption.
    """
    async with conn.transaction():
        if not await hold_run_lease(conn, owner_id, run_id, worker_id, fencing_epoch):
            raise LeaseLostError
        try:
            await write_fetched_resources(conn, owner_id=owner_id, run_id=run_id, updates=resources)
        except _EvidenceIdentityConflict as exc:
            raise LineageAdoptionConflict(
                "this run already records other bytes or another view for that document"
            ) from exc


class PGAgentSessionRepository:
    """One claim-bound Agent Session Repository over PostgreSQL.

    All Session writes must cross :meth:`transact`. The locked Session row is
    the serialization point, and each successful transaction preserves the
    Entry-tree and Lane-pair invariants. Validation therefore probes only
    incoming Entry identities/external parents and main/touched Lane pairs;
    this hot path is deliberately not a scrubber for unrelated out-of-band
    database corruption.
    """

    def __init__(
        self,
        *,
        pool: ConnectionPool | None,
        owner_id: str,
        run_id: Any,
        worker_id: str,
        lease_owner: str,
        fencing_epoch: int,
        primary_session_id: SessionId | None = None,
        child_session_id: SessionId | None = None,
        parent_fencing_epoch: int | None = None,
    ) -> None:
        self._pool = pool
        self._owner_id = owner_id
        self._run_id = run_id
        self._worker_id = worker_id
        self._lease_owner = lease_owner
        self._fencing_epoch = fencing_epoch
        self._primary_session_id = primary_session_id
        self._child_session_id = child_session_id
        self._parent_fencing_epoch = parent_fencing_epoch

    def for_child(
        self, child_session_id: SessionId, *, fencing_epoch: int
    ) -> PGAgentSessionRepository:
        """Bind the same HostDelta owner to one independently leased Child Session."""
        return PGAgentSessionRepository(
            pool=self._pool,
            owner_id=self._owner_id,
            run_id=self._run_id,
            worker_id=self._worker_id,
            lease_owner=self._lease_owner,
            fencing_epoch=fencing_epoch,
            primary_session_id=self._primary_session_id,
            child_session_id=child_session_id,
            parent_fencing_epoch=self._fencing_epoch,
        )

    @asynccontextmanager
    async def _connection(self) -> AsyncIterator[Any]:
        try:
            pool = self._pool if self._pool is not None else await pg_pool.get()
            async with pool.acquire() as conn:
                yield conn
        except Exception as exc:
            if is_transient_postgres_failure(exc):
                raise TransientDependencyError(
                    "database", "The operational database is temporarily unavailable"
                ) from exc
            raise

    async def load(self, session_id: SessionId) -> AgentSessionSnapshot:
        """Fully decode and validate one coherent Session corruption-scrub snapshot."""
        async with self._connection() as conn:
            async with conn.transaction(isolation="repeatable_read", readonly=True):
                session_row = await conn.fetchrow(
                    _SELECT_SESSION_SNAPSHOT, self._owner_id, _uuid(session_id.value)
                )
                if session_row is None:
                    return AgentSessionSnapshot(
                        session_id=session_id,
                        commit_sequence=0,
                        last_entry_sequence=0,
                        entries=(),
                        registers=(),
                    )
                commit_sequence = int(session_row["commit_sequence"])
                last_entry_sequence = int(session_row["last_sequence"])
                entries = await self._load_entries(
                    conn,
                    session_id,
                    expected_last_sequence=last_entry_sequence,
                )
                registers = await self._load_registers(conn, session_id)
                return AgentSessionSnapshot(
                    session_id=session_id,
                    commit_sequence=commit_sequence,
                    last_entry_sequence=last_entry_sequence,
                    entries=tuple(entries),
                    registers=tuple(registers),
                )

    async def refresh(
        self,
        session_id: SessionId,
        *,
        previous: AgentSessionSnapshot,
    ) -> AgentSessionSnapshot:
        """Read only the immutable Entry suffix and exact registers after advancement."""
        if previous.session_id != session_id:
            raise ValueError("Agent Session refresh snapshot belongs to another Session")
        async with self._connection() as conn:
            # Metadata, Entry suffix, and current registers must describe one commit.
            async with conn.transaction(isolation="repeatable_read", readonly=True):
                session_row = await conn.fetchrow(
                    _SELECT_SESSION_SNAPSHOT, self._owner_id, _uuid(session_id.value)
                )
                commit_sequence = 0 if session_row is None else int(session_row["commit_sequence"])
                last_entry_sequence = (
                    0 if session_row is None else int(session_row["last_sequence"])
                )
                if (
                    commit_sequence < previous.commit_sequence
                    or last_entry_sequence < previous.last_entry_sequence
                ):
                    raise ValueError("Agent Session refresh cursor regressed")
                if commit_sequence == previous.commit_sequence:
                    if last_entry_sequence != previous.last_entry_sequence:
                        raise ValueError("Agent Session refresh metadata is inconsistent")
                    return previous
                if session_row is None:
                    raise ValueError("Agent Session refresh metadata is inconsistent")
                entries = await self._load_entry_delta(
                    conn,
                    session_id,
                    after_sequence=previous.last_entry_sequence,
                    through_sequence=last_entry_sequence,
                )
                registers = await self._load_registers(conn, session_id)
                delta = tuple(entries)
                # Tuple concatenation reuses every decoded immutable old Entry reference.
                refreshed = AgentSessionSnapshot(
                    session_id=session_id,
                    commit_sequence=commit_sequence,
                    last_entry_sequence=last_entry_sequence,
                    entries=previous.entries + delta,
                    registers=tuple(registers),
                    selected_lane_id=previous.selected_lane_id,
                )
                base_graph = previous._tree.graph if previous._tree is not None else previous._graph
                if base_graph is not None:
                    try:
                        next_graph = base_graph.append_entries(delta)
                    except KeyError, ValueError:
                        return refreshed
                    selected_graph = next_graph
                    for record in refreshed.registers:
                        if (
                            isinstance(record.value, LaneHead)
                            and record.value.lane_id == refreshed.selected_lane_id
                            and record.value.entry_id is not None
                        ):
                            try:
                                selected_graph = next_graph.select_head(record.value.entry_id)
                            except KeyError:
                                return refreshed
                            break
                    object.__setattr__(refreshed, "_graph", selected_graph)
                return refreshed

    async def _load_entries(
        self,
        conn: Any,
        session_id: SessionId,
        *,
        expected_last_sequence: int,
    ) -> list[SessionEntry]:
        rows = await conn.fetch(_SELECT_ENTRIES, self._owner_id, _uuid(session_id.value))
        if len(rows) != expected_last_sequence or any(
            int(row["sequence"]) != expected for expected, row in enumerate(rows, start=1)
        ):
            raise ValueError("Agent Session full Entry rows are not gap-free")
        entries = [_decode_entry(row, session_id=session_id) for row in rows]
        if len({entry.entry_id for entry in entries}) != len(entries) or any(
            entry.session_id != session_id for entry in entries
        ):
            raise ValueError("Agent Session full Entry identities are corrupt")
        return entries

    async def _load_entry_delta(
        self,
        conn: Any,
        session_id: SessionId,
        *,
        after_sequence: int,
        through_sequence: int,
    ) -> list[SessionEntry]:
        rows = await conn.fetch(
            _SELECT_ENTRY_DELTA,
            self._owner_id,
            _uuid(session_id.value),
            after_sequence,
            through_sequence,
        )
        expected_count = through_sequence - after_sequence
        if len(rows) != expected_count or any(
            int(row["sequence"]) != after_sequence + offset
            for offset, row in enumerate(rows, start=1)
        ):
            raise ValueError("Agent Session refresh Entry delta is not gap-free")
        return [_decode_entry(row, session_id=session_id) for row in rows]

    async def _load_registers(self, conn: Any, session_id: SessionId) -> list[RegisterRecord]:
        rows = await conn.fetch(
            _SELECT_REGISTERS,
            self._owner_id,
            _uuid(session_id.value),
        )
        records: list[RegisterRecord] = []
        for row in rows:
            ref = RegisterRef(
                kind=str(row["register_kind"]),  # type: ignore[arg-type]
                key=str(row["register_key"]),
            )
            value = decode_register(
                kind=ref.kind,
                payload=_json_payload(row["payload_json"]),
            )
            if value.ref != ref:
                raise ValueError("Agent Session register payload identity is corrupt")
            records.append(RegisterRecord(value=value, sequence=int(row["sequence"])))
        return records

    async def transact(
        self,
        *,
        session_id: SessionId,
        fencing_epoch: int,
        transaction: SessionTransaction[EffectHostUpdate],
    ) -> TransactionOutcome:
        """Apply one exact-register-CAS Session transaction.

        A failure of the connection or of the transaction's place beside another is the
        database being briefly out, which the owning Run defers on; it is not the Session being
        wrong, so it never reaches the Runtime as a fault. An identity conflict rolled the whole
        transaction back, so it ends the Operation that wrote it and leaves the Session usable.
        """
        try:
            return await self._transact(
                session_id=session_id, fencing_epoch=fencing_epoch, transaction=transaction
            )
        except _EvidenceIdentityConflict as exc:
            raise OperationEffectFailed(
                "evidence_conflict", "An Evidence write conflicted with what the Session stores."
            ) from exc
        except Exception as exc:
            if is_transient_postgres_failure(exc):
                raise TransientDependencyError(
                    "database", "The operational database is temporarily unavailable"
                ) from exc
            raise

    async def _transact(
        self,
        *,
        session_id: SessionId,
        fencing_epoch: int,
        transaction: SessionTransaction[EffectHostUpdate],
    ) -> TransactionOutcome:
        if fencing_epoch != self._fencing_epoch:
            return TransactionLeaseLost()
        if self._child_session_id is not None and session_id != self._child_session_id:
            return TransactionLeaseLost()
        if (
            self._child_session_id is None
            and self._primary_session_id is not None
            and session_id != self._primary_session_id
        ):
            return TransactionLeaseLost()
        has_parent_row_write = self._child_session_id is None or any(
            settlement.value.memory_operation is not None for settlement in transaction.settlements
        )
        async with self._connection() as conn:
            async with conn.transaction():
                if not await self._hold_lease(conn, exclusive_parent=has_parent_row_write):
                    return TransactionLeaseLost()
                session_row = await conn.fetchrow(
                    _LOCK_SESSION, self._owner_id, _uuid(session_id.value)
                )
                if session_row is None:
                    await conn.execute(
                        _CREATE_SESSION,
                        self._owner_id,
                        _uuid(session_id.value),
                        self._run_id,
                        fencing_epoch,
                    )
                    session_row = await conn.fetchrow(
                        _LOCK_SESSION, self._owner_id, _uuid(session_id.value)
                    )
                stored_epoch = int(session_row["fencing_epoch"])
                stored_run_id = str(session_row["lease_run_id"])
                current_run_id = str(self._run_id)
                if stored_run_id != current_run_id:
                    if (
                        await conn.fetchval(
                            _ACTIVE_SESSION_RUN,
                            self._owner_id,
                            _uuid(stored_run_id),
                        )
                        is not None
                    ):
                        return TransactionLeaseLost()
                    await conn.execute(
                        "UPDATE dlightrag_agent_sessions"
                        " SET lease_run_id = $3, fencing_epoch = $4"
                        " WHERE owner_id = $1 AND session_id = $2",
                        self._owner_id,
                        _uuid(session_id.value),
                        self._run_id,
                        fencing_epoch,
                    )
                elif stored_epoch > fencing_epoch:
                    return TransactionLeaseLost()
                elif stored_epoch < fencing_epoch:
                    await conn.execute(
                        "UPDATE dlightrag_agent_sessions SET fencing_epoch = $3"
                        " WHERE owner_id = $1 AND session_id = $2",
                        self._owner_id,
                        _uuid(session_id.value),
                        fencing_epoch,
                    )
                current_sequence = int(session_row["commit_sequence"])
                conflict = await self._check_register_expectations(conn, session_id, transaction)
                if conflict is not None:
                    return conflict
                await self._validate_transaction_entries(
                    conn,
                    session_id,
                    transaction.entries,
                    last_sequence=int(session_row["last_sequence"]),
                )
                await self._validate_transaction_registers(conn, session_id, transaction)
                next_sequence = current_sequence + 1
                last_entry_sequence = int(session_row["last_sequence"])
                entry_sequences = tuple(
                    range(
                        last_entry_sequence + 1,
                        last_entry_sequence + 1 + len(transaction.entries),
                    )
                )
                settlements = transaction.settlements
                last_evidence_index = max(
                    (idx for idx, item in enumerate(settlements) if item.value.evidence),
                    default=-1,
                )
                for idx, settlement in enumerate(settlements):
                    await self._write_host_update(
                        conn,
                        session_id,
                        settlement.intent_id,
                        settlement.value,
                        write_evidence=idx == last_evidence_index,
                    )
                    if settlement.value.memory_operation is not None:
                        run_fencing_epoch = (
                            self._parent_fencing_epoch
                            if self._child_session_id is not None
                            and self._parent_fencing_epoch is not None
                            else self._fencing_epoch
                        )
                        await guard_payload(
                            conn.execute(
                                _INSERT_MEMORY_OPERATION_EVENT,
                                self._owner_id,
                                self._run_id,
                                self._lease_owner,
                                run_fencing_epoch,
                                json.dumps(
                                    _memory_event_payload(
                                        session_id,
                                        settlement.intent_id,
                                        settlement.value.memory_operation,
                                    ),
                                    ensure_ascii=False,
                                ),
                            ),
                            surface="Memory Operation event",
                        )
                from dlightrag.adapters.postgres.answer.attachment_replay import (
                    write_attachment_occurrences,
                )

                await write_attachment_occurrences(
                    conn,
                    owner_id=self._owner_id,
                    run_id=self._run_id,
                    entries=transaction.entries,
                    updates=tuple(item.value for item in settlements),
                )
                await self._insert_entries(conn, session_id, transaction.entries, entry_sequences)
                await self._write_registers(
                    conn,
                    session_id,
                    transaction.register_writes,
                    sequence=next_sequence,
                )
                register_sequences = tuple(
                    (write.ref, next_sequence) for write in transaction.register_writes
                )
                await conn.execute(
                    _ADVANCE_SESSION,
                    self._owner_id,
                    _uuid(session_id.value),
                    len(transaction.entries),
                )
                if transaction.advances_durable_progress and self._child_session_id is None:
                    await conn.execute(_ADVANCE_PROGRESS, self._owner_id, self._run_id)
                return TransactionCommit(
                    commit_sequence=next_sequence,
                    appended_sequences=entry_sequences,
                    register_sequences=register_sequences,
                )

    async def _check_register_expectations(
        self,
        conn: Any,
        session_id: SessionId,
        transaction: SessionTransaction[EffectHostUpdate],
    ) -> RegisterConflict | None:
        if not transaction.expectations:
            return None
        rows = await conn.fetch(
            _SELECT_EXPECTED_REGISTERS,
            self._owner_id,
            _uuid(session_id.value),
            [expectation.ref.kind for expectation in transaction.expectations],
            [expectation.ref.key for expectation in transaction.expectations],
        )
        if len(rows) != len(transaction.expectations):
            raise ValueError("Agent Session register expectation query returned incomplete results")
        for expectation, row in zip(transaction.expectations, rows, strict=True):
            actual = int(row["sequence"]) if row["sequence"] is not None else None
            if actual != expectation.sequence:
                return RegisterConflict(
                    ref=expectation.ref,
                    expected_sequence=expectation.sequence,
                    current_sequence=actual,
                )
        return None

    async def _validate_transaction_registers(
        self,
        conn: Any,
        session_id: SessionId,
        transaction: SessionTransaction[EffectHostUpdate],
    ) -> None:
        main_lane = LaneId.main().value
        touched_lanes = {
            write.ref.key
            for write in transaction.register_writes
            if write.ref.kind in {"lane_head", "lane_state"}
        }
        affected_lanes = [main_lane, *sorted(touched_lanes - {main_lane})]
        advanced_lanes = {
            write.value.lane_id.value
            for write in transaction.register_writes
            if transaction.entries
            and isinstance(write, SetRegister)
            and isinstance(write.value, LaneHead)
            and write.value.entry_id == transaction.entries[-1].entry_id
        }
        rows = await conn.fetch(
            _SELECT_AFFECTED_LANES,
            self._owner_id,
            _uuid(session_id.value),
            affected_lanes,
            sorted(advanced_lanes),
        )
        refs: set[RegisterRef] = set()
        advanced_states: dict[str, LaneState] = {}
        for row in rows:
            ref = RegisterRef(
                kind=str(row["register_kind"]),  # type: ignore[arg-type]
                key=str(row["register_key"]),
            )
            refs.add(ref)
            if ref.kind == "lane_state" and ref.key in advanced_lanes:
                state = decode_register(
                    kind=ref.kind,
                    payload=_json_payload(row["payload_json"]),
                )
                if not isinstance(state, LaneState) or state.ref != ref:
                    raise ValueError("Agent Session Lane State payload identity is corrupt")
                advanced_states[ref.key] = state
        for write in transaction.register_writes:
            if write.ref.kind not in {"lane_head", "lane_state"}:
                continue
            if isinstance(write, SetRegister):
                refs.add(write.ref)
                if isinstance(write.value, LaneState) and write.ref.key in advanced_lanes:
                    advanced_states[write.ref.key] = write.value
            elif isinstance(write, DeleteRegister):
                refs.discard(write.ref)
                if write.ref.kind == "lane_state":
                    advanced_states.pop(write.ref.key, None)
        for lane_id in affected_lanes:
            has_head = RegisterRef("lane_head", lane_id) in refs
            has_state = RegisterRef("lane_state", lane_id) in refs
            if has_head != has_state or (lane_id == main_lane and not has_head):
                raise ValueError("Session registers require complete main and Lane pairs")
        for lane_id in advanced_lanes:
            state = advanced_states.get(lane_id)
            if state is not None and state.archived:
                raise ValueError("an archived Lane is not writable")

    async def _validate_transaction_entries(
        self,
        conn: Any,
        session_id: SessionId,
        entries: Sequence[SessionEntry],
        *,
        last_sequence: int,
    ) -> None:
        if not entries:
            return
        incoming: list[EntryId] = []
        incoming_set: set[EntryId] = set()
        roots = 1 if last_sequence > 0 else 0
        for entry in entries:
            if entry.session_id != session_id:
                raise ValueError("transaction Entry belongs to another Session")
            if entry.entry_id in incoming_set:
                raise ValueError("transaction Entry identity already exists")
            if entry.parent_entry_id is None:
                if incoming or roots:
                    raise ValueError("only the first Session Entry can be a root")
                roots += 1
            incoming.append(entry.entry_id)
            incoming_set.add(entry.entry_id)
        external_parents: list[EntryId] = []
        probed: set[EntryId] = set()
        known_local: set[EntryId] = set()
        for entry in entries:
            parent_id = entry.parent_entry_id
            if parent_id is not None:
                if parent_id in incoming_set and parent_id not in known_local:
                    raise ValueError("transaction Entry parent is missing")
                if parent_id not in incoming_set and parent_id not in probed:
                    external_parents.append(parent_id)
                    probed.add(parent_id)
            known_local.add(entry.entry_id)
        probe_ids = [*incoming, *external_parents]
        rows = await conn.fetch(
            _SELECT_ENTRY_IDENTITIES,
            self._owner_id,
            _uuid(session_id.value),
            [_uuid(entry_id.value) for entry_id in probe_ids],
        )
        stored = {EntryId(str(row["entry_id"])) for row in rows}
        known_local = set()
        for entry in entries:
            if entry.entry_id in stored:
                raise ValueError("transaction Entry identity already exists")
            if (
                entry.parent_entry_id is not None
                and entry.parent_entry_id not in known_local
                and entry.parent_entry_id not in stored
            ):
                raise ValueError("transaction Entry parent is missing")
            known_local.add(entry.entry_id)

    async def _insert_entries(
        self,
        conn: Any,
        session_id: SessionId,
        entries: Sequence[SessionEntry],
        sequences: Sequence[int],
    ) -> None:
        if not entries:
            return
        payload = [
            {
                "sequence": sequence,
                "entry_id": entry.entry_id.value,
                "parent_entry_id": (
                    entry.parent_entry_id.value if entry.parent_entry_id is not None else None
                ),
                "entry_type": entry.entry_type,
                "schema_version": entry.schema_version,
                "entry_timestamp": entry.timestamp.isoformat(),
                "payload_json": entry.canonical_payload(),
            }
            for entry, sequence in zip(entries, sequences, strict=True)
        ]
        await guard_payload(
            conn.execute(
                _INSERT_ENTRIES,
                self._owner_id,
                _uuid(session_id.value),
                json.dumps(payload, ensure_ascii=False),
                _uuid(str(self._run_id)),
            ),
            surface="Session Entry",
        )

    async def _write_registers(
        self,
        conn: Any,
        session_id: SessionId,
        writes: Sequence[RegisterWrite],
        *,
        sequence: int,
    ) -> None:
        sets = [write for write in writes if isinstance(write, SetRegister)]
        deletes = [write for write in writes if isinstance(write, DeleteRegister)]
        if sets:
            payload = [
                {
                    "register_kind": write.ref.kind,
                    "register_key": write.ref.key,
                    "payload_json": write.value.canonical_payload(),
                }
                for write in sets
            ]
            await guard_payload(
                conn.execute(
                    _SET_REGISTERS,
                    self._owner_id,
                    _uuid(session_id.value),
                    sequence,
                    json.dumps(payload, ensure_ascii=False),
                ),
                surface="Session Register",
            )
            terminal_op_keys = [
                write.value.state.operation_id.value
                for write in sets
                if isinstance(write.value, OperationStateRegister)
                and isinstance(
                    write.value.state,
                    (OperationCompleted, OperationCancelled, OperationFailed),
                )
            ]
            if terminal_op_keys:
                await conn.execute(
                    _SLIM_TERMINAL_OPERATION_META,
                    self._owner_id,
                    _uuid(session_id.value),
                    terminal_op_keys,
                )
        if deletes:
            await conn.execute(
                _DELETE_REGISTERS,
                self._owner_id,
                _uuid(session_id.value),
                [write.ref.kind for write in deletes],
                [write.ref.key for write in deletes],
            )

    async def _hold_lease(self, conn: Any, *, exclusive_parent: bool = True) -> bool:
        if self._child_session_id is not None:
            # Lock the parent Run before the Child row. Child settlements use FOR SHARE on
            # dlightrag_runs (unless writing a parent-row memory event) so up to 16 parallel
            # children commit to their own disjoint sessions without serializing on the single
            # parent run row, while still blocking any concurrent reclaim or terminalization.
            if self._parent_fencing_epoch is None:
                return False
            parent_locker = hold_run_lease if exclusive_parent else share_run_lease
            if not await parent_locker(
                conn,
                self._owner_id,
                self._run_id,
                self._lease_owner,
                self._parent_fencing_epoch,
            ):
                return False
            child_held = await conn.fetchval(
                _CHILD_LEASE_PREDICATE,
                self._owner_id,
                self._run_id,
                _uuid(self._child_session_id.value),
                self._lease_owner,
                self._fencing_epoch,
            )
            return child_held is not None
        return await hold_run_lease(
            conn, self._owner_id, self._run_id, self._lease_owner, self._fencing_epoch
        )

    async def load_latest_evidence(self, session_id: SessionId) -> OpaqueEvidenceWrite | None:
        """Return this Run's latest durable Evidence ledger snapshot (adapter read)."""
        async with self._connection() as conn:
            row = await conn.fetchrow(
                _SELECT_LATEST_EVIDENCE,
                self._owner_id,
                self._run_id,
                _uuid(session_id.value),
            )
        if row is None:
            return None
        return OpaqueEvidenceWrite(
            session_id=str(row["session_id"]),
            intent_id=str(row["intent_id"]),
            result_ordinal=int(row["result_ordinal"]),
            content_digest=str(row["content_digest"]),
            locator_digest=str(row["locator_digest"]),
            content=bytes(row["content"]),
            locator=bytes(row["locator"]),
        )

    async def load_branch_evidence(self, session_id: SessionId) -> OpaqueEvidenceWrite | None:
        """Return the latest durable Evidence snapshot from an ancestor Run on the same branch."""
        async with self._connection() as conn:
            row = await conn.fetchrow(
                _SELECT_BRANCH_LATEST_EVIDENCE,
                self._owner_id,
                _uuid(session_id.value),
                self._run_id,
            )
        if row is None:
            return None
        return OpaqueEvidenceWrite(
            session_id=str(row["session_id"]),
            intent_id=str(row["intent_id"]),
            result_ordinal=int(row["result_ordinal"]),
            content_digest=str(row["content_digest"]),
            locator_digest=str(row["locator_digest"]),
            content=bytes(row["content"]),
            locator=bytes(row["locator"]),
        )

    async def _write_host_update(
        self,
        conn: Any,
        session_id: SessionId,
        intent_id: IntentId,
        update: EffectHostUpdate,
        *,
        write_evidence: bool = True,
    ) -> str:
        if write_evidence and update.evidence:
            await _write_evidence_identities(
                conn,
                owner_id=self._owner_id,
                run_id=self._run_id,
                writes=await _changed_ledger_snapshots(
                    conn,
                    owner_id=self._owner_id,
                    run_id=self._run_id,
                    writes=update.evidence,
                ),
            )
        for resource in update.resources:
            await self._write_evidence_resource(conn, resource)
        await write_fetched_resources(
            conn, owner_id=self._owner_id, run_id=self._run_id, updates=update.fetched
        )
        await _write_evidence_identities(
            conn,
            owner_id=self._owner_id,
            run_id=self._run_id,
            writes=tuple(write for fetched in update.fetched for write in fetched.evidence),
        )

        from dlightrag.adapters.postgres.answer.agentspace import (
            write_committed_spill,
            write_inventory,
        )

        if update.committed_outputs:
            from dlightrag.engine.runtime.agentspace import CommittedSpillRecord

            for output in update.committed_outputs:
                await write_committed_spill(
                    conn,
                    self._owner_id,
                    self._run_id,
                    CommittedSpillRecord(
                        resource_id=output.resource_id,
                        content_digest=output.content_digest,
                        size_bytes=output.size_bytes,
                        session_id=output.session_id,
                        intent_id=output.intent_id,
                    ),
                )

        inventory = update.workspace_inventory
        if inventory is not None:
            await write_inventory(
                conn,
                self._owner_id,
                self._run_id,
                upserts=inventory.upserts,
                deletes=inventory.deletes,
                replace_all=inventory.replace_all,
            )

        attachment = update.artifact_attachment
        if attachment is not None:
            if attachment.session_id != session_id.value or attachment.intent_id != intent_id.value:
                raise ValueError("Artifact attachment provenance mismatches its settlement")
            await conn.execute(
                "INSERT INTO dlightrag_answer_artifact_attachments ("
                " owner_id, run_id, relative_path, label, content_digest, size_bytes,"
                " presentation, session_id, intent_id, sources)"
                " VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)"
                " ON CONFLICT (owner_id, run_id, relative_path) DO UPDATE SET"
                " label = EXCLUDED.label, content_digest = EXCLUDED.content_digest,"
                " size_bytes = EXCLUDED.size_bytes, presentation = EXCLUDED.presentation,"
                " session_id = EXCLUDED.session_id, intent_id = EXCLUDED.intent_id,"
                " sources = EXCLUDED.sources,"
                " attachment_order = EXCLUDED.attachment_order,"
                " attached_at = EXCLUDED.attached_at",
                self._owner_id,
                self._run_id,
                attachment.relative_path,
                attachment.label,
                attachment.content_digest,
                attachment.size_bytes,
                attachment.presentation,
                _uuid(attachment.session_id),
                _uuid(attachment.intent_id),
                list(attachment.sources),
            )
        return _host_update_digest(update)

    async def _write_evidence_resource(self, conn: Any, write: OpaqueEvidenceResourceWrite) -> None:
        await guard_payload(
            conn.execute(
                _INSERT_RESOURCE,
                self._owner_id,
                self._run_id,
                write.resource_id,
                "evidence",
                write.safe_name,
                write.media_type,
                json.dumps(write.capabilities, ensure_ascii=False),
                None,
                None,
                write.locator_digest,
                None,
                write.session_id,
                write.intent_id,
                write.result_ordinal,
            ),
            surface="Evidence Resource",
        )
        row = await conn.fetchrow(
            _SELECT_RESOURCE_DIGESTS, self._owner_id, self._run_id, write.resource_id
        )
        if (
            row is None
            or row["kind"] != "evidence"
            or row["locator_digest"] != write.locator_digest
        ):
            raise _EvidenceIdentityConflict()


def _sha256(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _memory_event_payload(
    session_id: SessionId,
    intent_id: IntentId,
    operation: MemoryOperationSettlement,
) -> dict[str, Any]:
    return {
        "body": operation.body,
        "change_id": operation.change_id,
        "intent_id": intent_id.value,
        "kind": operation.kind,
        "memory_ids": list(operation.memory_ids),
        "operation": operation.operation,
        "outcome": operation.outcome,
        "session_id": session_id.value,
        "supersedes_id": operation.supersedes_id,
        "target_change_id": operation.target_change_id,
    }


def _host_update_digest(update: EffectHostUpdate) -> str:
    payload = {
        "evidence": [
            {
                "session_id": write.session_id,
                "intent_id": write.intent_id,
                "result_ordinal": write.result_ordinal,
                "content_digest": write.content_digest,
                "locator_digest": write.locator_digest,
            }
            for write in update.evidence
        ],
        "resources": [
            {
                "resource_id": resource.resource_id,
                "locator_digest": resource.locator_digest,
            }
            for resource in update.resources
        ],
        "fetched": [
            {
                "resource_id": item.resource.resource_id,
                "blob_digest": item.resource.blob_digest,
                "source_locator_digest": item.resource.source_locator_digest,
            }
            for item in update.fetched
        ],
        "committed_outputs": [
            {
                "resource_id": output.resource_id,
                "content_digest": output.content_digest,
                "size_bytes": output.size_bytes,
            }
            for output in update.committed_outputs
        ],
        "workspace_inventory": (
            None
            if update.workspace_inventory is None
            else {
                "replace_all": update.workspace_inventory.replace_all,
                "upserts": [record.relative_path for record in update.workspace_inventory.upserts],
                "deletes": list(update.workspace_inventory.deletes),
            }
        ),
        "artifact_attachment": (
            None
            if update.artifact_attachment is None
            else {
                "relative_path": update.artifact_attachment.relative_path,
                "label": update.artifact_attachment.label,
                "content_digest": update.artifact_attachment.content_digest,
                "size_bytes": update.artifact_attachment.size_bytes,
                "presentation": update.artifact_attachment.presentation,
                "session_id": update.artifact_attachment.session_id,
                "intent_id": update.artifact_attachment.intent_id,
                "sources": list(update.artifact_attachment.sources),
            }
        ),
        "memory_operation": (
            None
            if update.memory_operation is None
            else {
                "operation": update.memory_operation.operation,
                "outcome": update.memory_operation.outcome,
                "change_id": update.memory_operation.change_id,
                "memory_ids": list(update.memory_operation.memory_ids),
                "kind": update.memory_operation.kind,
                "body": update.memory_operation.body,
                "supersedes_id": update.memory_operation.supersedes_id,
                "target_change_id": update.memory_operation.target_change_id,
            }
        ),
    }
    return _sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def _json_payload(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        loaded = json.loads(value)
        return dict(loaded) if isinstance(loaded, dict) else {}
    return dict(value) if isinstance(value, Mapping) else {}


def _decode_entry(row: Any, *, session_id: SessionId) -> SessionEntry:
    from dlightrag.engine.agent.session.entries import ENTRY_TYPE_TO_CLASS, decode_entry_payload
    from dlightrag.engine.agent.session.ids import EntryId

    entry_class = ENTRY_TYPE_TO_CLASS.get(str(row["entry_type"]))
    if entry_class is None:
        raise ValueError(f"unknown Session Entry type in storage: {row['entry_type']}")
    payload = _json_payload(row["payload_json"])
    return decode_entry_payload(
        entry_type=str(row["entry_type"]),
        entry_id=EntryId(str(row["entry_id"])),
        session_id=session_id,
        sequence=int(row["sequence"]),
        timestamp=row["timestamp"],
        payload=payload,
        parent_entry_id=(
            EntryId(str(row["parent_entry_id"])) if row["parent_entry_id"] is not None else None
        ),
    )


__all__ = [
    "PGAgentSessionRepository",
]
