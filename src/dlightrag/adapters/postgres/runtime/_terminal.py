# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Private cancellation-aware PostgreSQL terminal transition primitive."""

import json
from collections.abc import Mapping
from typing import Any, Literal

from dlightrag.engine.runtime.records import TerminalOutcome

type TerminalStatus = Literal["succeeded", "failed", "cancelled"]

# Settling a parent Run settles what it still owned: its running Child Sessions
# and their current Operations are cancelled with origin 'run', and its pending
# guidance asks retire. These CTEs follow a ``bumped`` CTE that returns the
# settled Runs' ``owner_id, run_id``.
# Every column read from a CTE is qualified by it: unqualified, a column the CTE
# stopped returning would resolve to the outer row, match every row, and settle
# every running Child Session in the table.
_SETTLE_TERMINATED_RUN_CHILDREN = """cancelled_children AS (
    UPDATE dlightrag_answer_child_sessions AS child
    SET status = 'cancelled',
        cancel_requested_at = COALESCE(child.cancel_requested_at, NOW()),
        summary = 'Child session cancelled because its parent Run terminated.',
        usage_json = NULL,
        host_state_json = jsonb_set(
            child.host_state_json,
            '{terminal_outcome}',
            jsonb_build_object(
                'status', 'cancelled',
                'summary', 'Child session cancelled because its parent Run terminated.',
                'handles', jsonb_build_array(),
                'usage', jsonb_build_object(),
                'child_session_id', child.child_session_id::text,
                'operation_id', COALESCE((
                    SELECT operation.operation_id::text
                    FROM dlightrag_answer_child_operations AS operation
                    WHERE operation.owner_id = child.owner_id
                      AND operation.run_id = child.run_id
                      AND operation.child_session_id = child.child_session_id
                    ORDER BY operation.operation_sequence DESC
                    LIMIT 1
                ), ''),
                'evidence_state', NULL
            ),
            true
        ),
        lease_owner = NULL,
        lease_expires_at = NULL,
        updated_at = NOW()
    WHERE (child.owner_id, child.run_id) IN (SELECT bumped.owner_id, bumped.run_id FROM bumped)
      AND child.status = 'running'
    RETURNING child.owner_id, child.run_id, child.child_session_id
), cancelled_operations AS (
    UPDATE dlightrag_answer_child_operations AS operation
    SET status = 'cancelled', cancellation_origin = 'run', updated_at = NOW()
    WHERE (operation.owner_id, operation.run_id, operation.child_session_id) IN (
        SELECT cancelled_children.owner_id, cancelled_children.run_id,
               cancelled_children.child_session_id
        FROM cancelled_children
    )
      AND operation.status = 'running'
    RETURNING operation.child_session_id
), retired_guidance AS (
    UPDATE dlightrag_answer_child_guidance AS guidance
    SET status = 'cancelled', updated_at = NOW()
    WHERE (guidance.owner_id, guidance.run_id) IN (
        SELECT bumped.owner_id, bumped.run_id FROM bumped
    )
      AND guidance.status = 'pending'
    RETURNING guidance.request_id
)"""

# A terminal Run releases the Session work slot it was admitted under. The Session is
# named by the Run's own routing row (the same record that fixed it at acceptance), so a
# Run with no routing releases nothing. Only this Run's claim is cleared: a slot already
# re-admitted to a successor is left alone.
_RELEASE_SESSION_WORK = """released_session_work AS (
    UPDATE dlightrag_session_work_heads AS heads
    SET active_run_id = NULL,
        revision = heads.revision + 1,
        updated_at = NOW()
    FROM bumped
    JOIN dlightrag_answer_run_routing AS routing
      ON routing.owner_id = bumped.owner_id AND routing.run_id = bumped.run_id
    WHERE heads.owner_id = routing.owner_id
      AND heads.session_id = routing.agent_session_id
      AND heads.active_run_id = bumped.run_id
    RETURNING heads.session_id
)"""

# What a terminal status carries, as the CTEs that follow ``bumped``. Every statement that
# can end a Run a Session admitted takes them from here, so such a status is never written
# without them. (Superseding a waiting Corpus Mutation is outside: it has neither.)
TERMINAL_RUN_EFFECTS = f"{_SETTLE_TERMINATED_RUN_CHILDREN}, {_RELEASE_SESSION_WORK}"

# One fenced terminal transition that also appends the run's single terminal
# event. Prepared input is cleared on every terminal transition.
_FINISH_RUN_SQL = f"""
WITH bumped AS (
    UPDATE dlightrag_runs
    SET status = $5::text,
        stop_reason = $6::text,
        result_json = $7::jsonb,
        error_kind = $8::text,
        error_message = $9::text,
        phase = NULL,
        prepared_input_json = NULL,
        lease_owner = NULL,
        lease_expires_at = NULL,
        finished_at = NOW(),
        purge_after = NOW() + make_interval(secs => retention_seconds::double precision),
        updated_at = NOW(),
        next_event_sequence = next_event_sequence + 1
    WHERE owner_id = $1 AND run_id = $2
      AND lease_owner = $3 AND fencing_epoch = $4
      AND status = 'running'
      AND (NOT $12::boolean OR cancel_requested_at IS NULL)
      AND (
          $5::text <> 'succeeded'
          OR NOT EXISTS (
              SELECT 1
              FROM dlightrag_answer_child_sessions AS child
              WHERE child.owner_id = $1 AND child.run_id = $2
                AND child.status = 'running'
          )
      )
    RETURNING owner_id, run_id, next_event_sequence - 1 AS event_sequence
), {TERMINAL_RUN_EFFECTS}, inserted AS (
    INSERT INTO dlightrag_run_events (
        owner_id, run_id, event_sequence, event_type, payload
    )
    SELECT $1, $2, event_sequence, $10::text, $11::jsonb FROM bumped
    RETURNING event_sequence
)
SELECT event_sequence FROM inserted
"""  # noqa: S608 - interpolates only the trusted TERMINAL_RUN_EFFECTS constant

_SELECT_CANCELLATION = """
SELECT cancel_requested_at IS NOT NULL
FROM dlightrag_runs
WHERE owner_id = $1 AND run_id = $2
"""


async def finish_fenced_run(
    conn: Any,
    *,
    owner_id: str,
    run_id: Any,
    lease_owner: str,
    fencing_epoch: int,
    status: TerminalStatus,
    stop_reason: str | None,
    result: Mapping[str, object] | None,
    error_kind: str | None,
    error_message: str | None,
    event_type: str,
    payload: Mapping[str, Any],
    withhold_on_cancel: bool,
    cancel_requested: bool | None = None,
) -> TerminalOutcome:
    """Commit one terminal, allowing an earlier cancellation to win.

    ``cancel_requested`` may be supplied by a caller that already holds the run
    row. A caller without that lock leaves it unknown; after any withheld
    terminal outcome, this helper re-reads cancellation and attempts the same
    fenced primitive for the exact cancelled terminal.
    """

    # READ COMMITTED snapshots are taken before a statement waits on a lock.
    # Acquire the Run row first so the child predicate sees a continuation that
    # committed while we waited. All callers own an enclosing transaction.
    await conn.fetchval(
        "SELECT 1 FROM dlightrag_runs WHERE owner_id = $1 AND run_id = $2 FOR UPDATE",
        owner_id,
        run_id,
    )

    async def commit(
        terminal_status: TerminalStatus,
        *,
        terminal_stop_reason: str | None,
        terminal_result: Mapping[str, object] | None,
        terminal_error_kind: str | None,
        terminal_error_message: str | None,
        terminal_event_type: str,
        terminal_payload: Mapping[str, Any],
        withhold: bool,
    ) -> TerminalOutcome:
        sequence = await conn.fetchval(
            _FINISH_RUN_SQL,
            owner_id,
            run_id,
            lease_owner,
            fencing_epoch,
            terminal_status,
            terminal_stop_reason,
            json.dumps(terminal_result, ensure_ascii=False)
            if terminal_result is not None
            else None,
            terminal_error_kind,
            terminal_error_message,
            terminal_event_type,
            json.dumps(dict(terminal_payload), ensure_ascii=False),
            withhold,
        )
        if sequence is None:
            return TerminalOutcome(committed=False, status=None, event_sequence=None)
        return TerminalOutcome(
            committed=True,
            status=terminal_status,
            event_sequence=int(sequence),
        )

    cancelled_result: dict[str, object] | None = None
    if isinstance(result, Mapping):
        preserved: dict[str, object] = {}
        usage = result.get("usage")
        if isinstance(usage, Mapping):
            preserved["usage"] = dict(usage)
        answer = result.get("answer")
        if isinstance(answer, str) and answer:
            preserved["answer"] = answer
        if preserved:
            cancelled_result = preserved

    if withhold_on_cancel and cancel_requested is True:
        return await commit(
            "cancelled",
            terminal_stop_reason=None,
            terminal_result=cancelled_result,
            terminal_error_kind=None,
            terminal_error_message=None,
            terminal_event_type="done",
            terminal_payload={"status": "cancelled"},
            withhold=False,
        )

    outcome = await commit(
        status,
        terminal_stop_reason=stop_reason,
        terminal_result=result,
        terminal_error_kind=error_kind,
        terminal_error_message=error_message,
        terminal_event_type=event_type,
        terminal_payload=payload,
        withhold=withhold_on_cancel,
    )
    if outcome.committed or not withhold_on_cancel:
        return outcome

    if cancel_requested is None:
        cancel_requested = bool(await conn.fetchval(_SELECT_CANCELLATION, owner_id, run_id))
    if not cancel_requested:
        return outcome
    return await commit(
        "cancelled",
        terminal_stop_reason=None,
        terminal_result=cancelled_result,
        terminal_error_kind=None,
        terminal_error_message=None,
        terminal_event_type="done",
        terminal_payload={"status": "cancelled"},
        withhold=False,
    )


__all__ = ["TERMINAL_RUN_EFFECTS", "TerminalStatus", "finish_fenced_run"]
