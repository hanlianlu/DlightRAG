# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Transcript reads, incremental timeline step reads, search, tool metadata, and control mixin."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from dlightrag.adapters.postgres.runtime._child import (
    _CONSUME_CHILD_CONTROLS,
    _CONSUME_PARENT_CONTROLS,
    _INSERT_CONTROL,
    _LOCK_CHILD_SESSION,
    _LOCK_CONTROL_RUN,
    _NEXT_CONTROL_SEQUENCE,
    _SELECT_AGENT_CALLERS_BY_CALL_IDS,
    _SELECT_AGENT_TOOL_RESULTS_BY_CALL_IDS,
    _SELECT_AGENT_TOOL_RESULTS_SINCE,
    _SELECT_AGENT_TRANSCRIPT_COMPACTION,
    _SELECT_AGENT_TRANSCRIPT_COUNTS,
    _SELECT_AGENT_TRANSCRIPT_ENTRY,
    _SELECT_AGENT_TRANSCRIPT_FAILED_RESULTS,
    _SELECT_AGENT_TRANSCRIPT_LANE,
    _SELECT_AGENT_TRANSCRIPT_RUN,
    _SELECT_AGENT_TRANSCRIPT_THINKING,
    _SELECT_AGENT_TRANSCRIPT_TOOL_CALLERS,
    _SELECT_PENDING_CHILD_CONTROLS,
    _SELECT_PENDING_PARENT_CONTROLS,
    _SELECT_RUN_TIMELINE_STEPS,
    _SELECT_RUN_TIMELINE_VERSION,
    _SELECT_TIMELINE_ENTRIES,
    PENDING_CONTROL_READ_LIMIT,
)
from dlightrag.adapters.postgres.runtime._lease import hold_run_lease
from dlightrag.adapters.postgres.runtime._records import (
    SEARCH_MATCHES_PER_AGENT,
    _json_value,
    _labelled,
    _like_literal,
    _require_owner,
    _transcript_message,
)
from dlightrag.application.answer.service.contracts import TranscriptScope
from dlightrag.application.answer.views.child_roster import stamp
from dlightrag.application.runs import RunToolCall
from dlightrag.engine.runtime.records import parse_run_id

#: The bounded subjects the live Tool Activity already showed, one row per call id.
#: Only the two text fields are read, and a streaming call that reported no subject yet is skipped:
#: a bash call can update one progress row a second, and none of those rows is a subject source.
_SELECT_TOOL_PROGRESS_SUBJECTS = """
SELECT DISTINCT ON (payload->>'call_id')
       payload->>'call_id' AS call_id,
       payload->>'object_label' AS subject
FROM dlightrag_run_events
WHERE owner_id = $1 AND run_id = $2
  AND event_type = 'tool_progress'
  AND payload->>'call_id' = ANY($3::text[])
  AND COALESCE(payload->>'object_label', '') <> ''
ORDER BY payload->>'call_id', event_sequence
"""

#: The full arguments each recorded Tool call was executed with, from the Session transcript.
#: The Assistant entry is the one durable record that holds them; the Run's event log holds only
#: the bounded subject, so an attestation reader joins these to the log by call id. Read in
#: sequence order: a later duplicate id (a retried turn) keeps the first, matching how the event
#: log names the call the runtime first admitted.
_SELECT_TOOL_CALL_ARGUMENTS = """
SELECT payload_json->'tool_calls' AS tool_calls
FROM dlightrag_agent_session_entries
WHERE owner_id = $1 AND run_id = $2 AND entry_type = 'assistant_message'
  AND jsonb_typeof(payload_json->'tool_calls') = 'array'
ORDER BY sequence
"""

#: Incremental delta step read for TimelineIndexCache: uses the PK (owner_id, session_id, sequence)
#: to fetch only entries in ``(after_sequence, through_sequence]`` for the Sessions whose sequences grew.
_SELECT_RUN_TIMELINE_STEPS_DELTA = """
SELECT e.session_id,
       (e.session_id = rt.agent_session_id) AS is_main,
       e.sequence, e.timestamp, e.entry_type,
       CASE WHEN e.entry_type = 'assistant_message'
             AND jsonb_typeof(e.payload_json->'tool_calls') = 'array'
            THEN jsonb_array_length(e.payload_json->'tool_calls') ELSE 0 END AS tool_calls,
       CASE WHEN e.entry_type = 'assistant_message'
             AND jsonb_typeof(e.payload_json->'content') = 'string'
            THEN btrim(e.payload_json->>'content', E' \t\n\r') <> '' ELSE FALSE END AS has_content,
       CASE WHEN e.entry_type = 'assistant_message'
             AND jsonb_typeof(e.payload_json->'reasoning') = 'string'
            THEN btrim(e.payload_json->>'reasoning', E' \t\n\r') <> '' ELSE FALSE END AS has_reasoning,
       e.payload_json->>'call_id' AS call_id,
       e.payload_json->>'tool_name' AS tool_name,
       coalesce(e.payload_json->>'outcome', 'failed') <> 'succeeded' AS failed,
       CASE WHEN jsonb_typeof(e.payload_json->'facts') = 'object'
            THEN coalesce(e.payload_json->'facts'->'degraded' = 'true'::jsonb, FALSE)
                 OR coalesce(e.payload_json->'facts'->>'provider' = '', FALSE)
            ELSE FALSE END AS degraded,
       CASE WHEN jsonb_typeof(e.payload_json->'facts') = 'object'
            THEN coalesce(e.payload_json->'facts'->'review_returned' = 'true'::jsonb, FALSE)
            ELSE FALSE END AS review_returned,
       CASE WHEN e.entry_type = 'assistant_message'
             AND jsonb_typeof(e.payload_json->'tool_calls') = 'array'
            THEN coalesce((
                     SELECT jsonb_agg(call->>'id')
                     FROM jsonb_array_elements(e.payload_json->'tool_calls') AS call
                     WHERE call ? 'id' AND coalesce(call->>'id', '') <> ''
                 ), '[]'::jsonb)
            ELSE '[]'::jsonb END AS tool_call_ids,
       CASE WHEN e.entry_type = 'assistant_message'
             AND jsonb_typeof(e.payload_json->'tool_calls') = 'array'
            THEN coalesce((
                     SELECT jsonb_object_agg(
                                call->>'id',
                                md5(
                                    length(coalesce(call->>'name', ''))::text
                                    || ':'
                                    || coalesce(call->>'name', '')
                                    || ':'
                                    || coalesce((call->'arguments')::text, '')
                                )
                            )
                     FROM jsonb_array_elements(e.payload_json->'tool_calls') AS call
                     WHERE call ? 'id' AND coalesce(call->>'id', '') <> ''
                 ), '{}'::jsonb)
            ELSE '{}'::jsonb END AS tool_call_fingerprints
FROM unnest($3::uuid[], $4::bigint[], $5::bigint[])
     AS cursor(session_id, after_sequence, through_sequence)
JOIN dlightrag_agent_session_entries AS e
  ON e.owner_id = $1
 AND e.run_id = $2
 AND e.session_id = cursor.session_id
 AND e.sequence > cursor.after_sequence
 AND e.sequence <= cursor.through_sequence
JOIN dlightrag_answer_run_routing AS rt
  ON rt.owner_id = $1 AND rt.run_id = $2
WHERE e.entry_type IN (
    'user_message', 'assistant_message', 'tool_result', 'control_message', 'delivery_warning'
)
ORDER BY e.session_id, e.sequence
"""


def _project_timeline_step_rows(rows: Sequence[Any]) -> tuple[dict[str, Any], ...]:
    steps: list[dict[str, Any]] = []
    for row in rows:
        raw_calls = _json_value(row["tool_call_ids"])
        call_ids = (
            tuple(str(call_id) for call_id in raw_calls if call_id)
            if isinstance(raw_calls, list)
            else ()
        )
        raw_fps = _json_value(row["tool_call_fingerprints"])
        call_fingerprints = (
            {str(k): str(v) for k, v in raw_fps.items() if k and v}
            if isinstance(raw_fps, Mapping)
            else {}
        )
        steps.append(
            {
                "session_id": str(row["session_id"]),
                "is_main": bool(row["is_main"]),
                "sequence": int(row["sequence"]),
                "at": stamp(row["timestamp"]),
                "entry_type": str(row["entry_type"]),
                "tool_calls": int(row["tool_calls"]),
                "has_content": bool(row["has_content"]),
                "has_reasoning": bool(row["has_reasoning"]),
                "call_id": str(row["call_id"]) if row["call_id"] else None,
                "tool_name": str(row["tool_name"]) if row["tool_name"] else None,
                "failed": bool(row["failed"]),
                "degraded": bool(row["degraded"]),
                "review_returned": bool(row["review_returned"]),
                "tool_call_ids": call_ids,
                "tool_call_fingerprints": call_fingerprints,
            }
        )
    return tuple(steps)


class TranscriptRunStoreMixin:
    """Transcript projection, timeline step/delta reads, search, tool metadata, and controls."""

    _run_read: Callable[[Callable[[Any], Awaitable[Any]]], Awaitable[Any]]
    _run_write: Callable[[Callable[[Any], Awaitable[Any]]], Awaitable[Any]]

    async def load_agent_transcript(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str | None,
        limit: int,
        before: int | None = None,
        scope: TranscriptScope = "run",
        since: int | None = None,
    ) -> tuple[dict[str, Any], ...]:
        """Project one page of Session ancestry, oldest first, or of a whole Run when session is None."""
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        session_uuid = parse_run_id(session_id) if session_id is not None else None
        if run_uuid is None or (session_id is not None and session_uuid is None):
            return ()

        async def _operation(conn: Any) -> tuple[dict[str, Any], ...]:
            query = (
                _SELECT_AGENT_TRANSCRIPT_LANE if scope == "lane" else _SELECT_AGENT_TRANSCRIPT_RUN
            )
            rows = await conn.fetch(
                query,
                owner,
                run_uuid,
                session_uuid,
                before,
                scope == "lane",
                since,
                max(1, min(int(limit), 100)),
                None,
                None,
                None,
            )
            messages: list[dict[str, Any]] = []
            for row in reversed(rows):
                message = _transcript_message(
                    payload_json=row["payload_json"],
                    entry_type=str(row["entry_type"]),
                    sequence=int(row["sequence"]),
                    timestamp=row["timestamp"],
                )
                if message is not None:
                    messages.append(message)
            return tuple(messages)

        return await self._run_read(_operation)

    async def load_agent_transcript_counts(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str,
    ) -> dict[str, int]:
        """Whole-agent step-category aggregates for one Session within a Run."""
        empty = {
            "tools": 0,
            "thinking": 0,
            "failed_results": 0,
            "tool_results": 0,
            "compaction": 0,
            "assistant_steps": 0,
            "other_steps": 0,
        }
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        session_uuid = parse_run_id(session_id)
        if run_uuid is None or session_uuid is None:
            return empty

        async def _operation(conn: Any) -> dict[str, int]:
            row = await conn.fetchrow(
                _SELECT_AGENT_TRANSCRIPT_COUNTS,
                owner,
                run_uuid,
                session_uuid,
            )
            if row is None:
                return dict(empty)
            return {key: int(row[key] or 0) for key in empty}

        return await self._run_read(_operation)

    async def load_agent_transcript_filtered(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str,
        activity_filter: str,
        limit: int,
        before: int | None = None,
        since: int | None = None,
    ) -> tuple[tuple[dict[str, Any], ...], int | None]:
        """Load one server-filtered transcript page plus its ``next_before`` cursor."""
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        session_uuid = parse_run_id(session_id)
        if run_uuid is None or session_uuid is None:
            return (), None
        cap = max(1, min(int(limit), 100))
        delta = since is not None

        def _row_to_message(row: Any) -> dict[str, Any] | None:
            return _transcript_message(
                payload_json=row["payload_json"],
                entry_type=str(row["entry_type"]),
                sequence=int(row["sequence"]),
                timestamp=row["timestamp"],
            )

        async def _operation(conn: Any) -> tuple[tuple[dict[str, Any], ...], int | None]:
            if activity_filter in ("thinking", "compaction"):
                query = (
                    _SELECT_AGENT_TRANSCRIPT_THINKING
                    if activity_filter == "thinking"
                    else _SELECT_AGENT_TRANSCRIPT_COMPACTION
                )
                rows = await conn.fetch(
                    query, owner, run_uuid, session_uuid, before, since, cap + 1
                )
                ordered = list(reversed(rows)) if not delta else list(rows)
                shortened = len(ordered) > cap
                kept = ordered[:cap] if delta else (ordered[1:] if shortened else ordered)
                messages: list[dict[str, Any]] = []
                for row in kept:
                    msg = _row_to_message(row)
                    if msg is None:
                        continue
                    if activity_filter == "thinking" and msg.get("tool_calls"):
                        msg = {**msg, "tool_calls": []}
                    messages.append(msg)
                next_before = (
                    None if delta or not shortened or not messages else int(messages[0]["sequence"])
                )
                return tuple(messages), next_before

            if activity_filter == "tools":
                caller_rows = await conn.fetch(
                    _SELECT_AGENT_TRANSCRIPT_TOOL_CALLERS,
                    owner,
                    run_uuid,
                    session_uuid,
                    before,
                    since,
                    cap + 1,
                )
                ordered_callers = list(reversed(caller_rows)) if not delta else list(caller_rows)
                shortened = len(ordered_callers) > cap
                kept_callers = (
                    ordered_callers[:cap]
                    if delta
                    else (ordered_callers[1:] if shortened else ordered_callers)
                )
                by_seq: dict[int, dict[str, Any]] = {}
                call_ids: list[str] = []
                for row in kept_callers:
                    msg = _row_to_message(row)
                    if msg is None:
                        continue
                    by_seq[int(msg["sequence"])] = msg
                    for tc in msg.get("tool_calls") or ():
                        cid = str(tc.get("id") or "") if isinstance(tc, Mapping) else ""
                        if cid:
                            call_ids.append(cid)
                if delta and since is not None:
                    new_results = await conn.fetch(
                        _SELECT_AGENT_TOOL_RESULTS_SINCE,
                        owner,
                        run_uuid,
                        session_uuid,
                        since,
                        cap * 4,
                    )
                    missing_caller_ids: list[str] = []
                    for row in new_results:
                        msg = _row_to_message(row)
                        if msg is None:
                            continue
                        by_seq[int(msg["sequence"])] = msg
                        cid = str(msg.get("tool_call_id") or "")
                        if cid and cid not in call_ids:
                            missing_caller_ids.append(cid)
                    if missing_caller_ids:
                        extra_callers = await conn.fetch(
                            _SELECT_AGENT_CALLERS_BY_CALL_IDS,
                            owner,
                            run_uuid,
                            session_uuid,
                            missing_caller_ids,
                        )
                        for row in extra_callers:
                            msg = _row_to_message(row)
                            if msg is not None:
                                by_seq.setdefault(int(msg["sequence"]), msg)
                if call_ids:
                    result_rows = await conn.fetch(
                        _SELECT_AGENT_TOOL_RESULTS_BY_CALL_IDS,
                        owner,
                        run_uuid,
                        session_uuid,
                        list(dict.fromkeys(call_ids)),
                    )
                    for row in result_rows:
                        msg = _row_to_message(row)
                        if msg is not None:
                            by_seq[int(msg["sequence"])] = msg
                messages = [by_seq[seq] for seq in sorted(by_seq)]
                oldest_caller_seq = int(kept_callers[0]["sequence"]) if kept_callers else None
                next_before = None if delta or not shortened else oldest_caller_seq
                return tuple(messages), next_before

            if activity_filter == "failed":
                failed_rows = await conn.fetch(
                    _SELECT_AGENT_TRANSCRIPT_FAILED_RESULTS,
                    owner,
                    run_uuid,
                    session_uuid,
                    before,
                    since,
                    cap + 1,
                )
                ordered_failed = list(reversed(failed_rows)) if not delta else list(failed_rows)
                shortened = len(ordered_failed) > cap
                kept_failed = (
                    ordered_failed[:cap]
                    if delta
                    else (ordered_failed[1:] if shortened else ordered_failed)
                )
                by_seq = {}
                failed_call_ids: set[str] = set()
                for row in kept_failed:
                    msg = _row_to_message(row)
                    if msg is None:
                        continue
                    by_seq[int(msg["sequence"])] = msg
                    cid = str(msg.get("tool_call_id") or "")
                    if cid:
                        failed_call_ids.add(cid)
                if failed_call_ids:
                    caller_rows = await conn.fetch(
                        _SELECT_AGENT_CALLERS_BY_CALL_IDS,
                        owner,
                        run_uuid,
                        session_uuid,
                        sorted(failed_call_ids),
                    )
                    for row in caller_rows:
                        msg = _row_to_message(row)
                        if msg is None:
                            continue
                        # Keep only the failed tool calls from this parallel turn so sibling
                        # succeeded calls without results here are not misrendered as failed.
                        raw_tcs = msg.get("tool_calls") or ()
                        trimmed_tcs = [
                            tc
                            for tc in raw_tcs
                            if isinstance(tc, Mapping)
                            and str(tc.get("id") or "") in failed_call_ids
                        ]
                        if trimmed_tcs:
                            cleaned = {k: v for k, v in msg.items() if k != "reasoning"}
                            by_seq[int(msg["sequence"])] = {
                                **cleaned,
                                "content": "",
                                "tool_calls": trimmed_tcs,
                            }
                messages = [by_seq[seq] for seq in sorted(by_seq)]
                oldest_failed_seq = int(kept_failed[0]["sequence"]) if kept_failed else None
                next_before = None if delta or not shortened else oldest_failed_seq
                return tuple(messages), next_before

            return (), None

        return await self._run_read(_operation)

    async def load_agent_transcript_entry(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str,
        sequence: int,
    ) -> dict[str, Any] | None:
        """Load one single stored transcript entry by ``(session_id, sequence)``."""
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        session_uuid = parse_run_id(session_id)
        if run_uuid is None or session_uuid is None or sequence < 1:
            return None

        async def _operation(conn: Any) -> dict[str, Any] | None:
            row = await conn.fetchrow(
                _SELECT_AGENT_TRANSCRIPT_ENTRY,
                owner,
                run_uuid,
                session_uuid,
                int(sequence),
            )
            if row is None:
                return None
            return _transcript_message(
                payload_json=row["payload_json"],
                entry_type=str(row["entry_type"]),
                sequence=int(row["sequence"]),
                timestamp=row["timestamp"],
            )

        return await self._run_read(_operation)

    async def load_run_timeline_steps(
        self, *, owner_id: str, run_id: str
    ) -> tuple[dict[str, Any], ...]:
        """One Run's stored steps, read once for the whole Run rather than a page at a time."""
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return ()

        async def _operation(conn: Any) -> tuple[dict[str, Any], ...]:
            rows = await conn.fetch(_SELECT_RUN_TIMELINE_STEPS, owner, run_uuid)
            return _project_timeline_step_rows(rows)

        return await self._run_read(_operation)

    async def load_run_timeline_steps_delta(
        self,
        *,
        owner_id: str,
        run_id: str,
        after_sequences: Mapping[str, int],
        through_sequences: Mapping[str, int],
    ) -> tuple[dict[str, Any], ...]:
        """Fetch newly appended timeline step rows in ``(after_seq, through_seq]`` per Session."""
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None or not after_sequences or not through_sequences:
            return ()
        through_by_key = {session.lower(): int(seq) for session, seq in through_sequences.items()}
        session_uuids: list[uuid.UUID] = []
        after_cursors: list[int] = []
        through_cursors: list[int] = []
        for session_id, after_seq in after_sequences.items():
            parsed = parse_run_id(session_id)
            if parsed is None:
                continue
            after = max(0, int(after_seq))
            through = through_by_key.get(session_id.lower())
            if through is None or through <= after:
                continue
            session_uuids.append(parsed)
            after_cursors.append(after)
            through_cursors.append(through)
        if not session_uuids:
            return ()

        async def _operation(conn: Any) -> tuple[dict[str, Any], ...]:
            rows = await conn.fetch(
                _SELECT_RUN_TIMELINE_STEPS_DELTA,
                owner,
                run_uuid,
                session_uuids,
                after_cursors,
                through_cursors,
            )
            return _project_timeline_step_rows(rows)

        return await self._run_read(_operation)

    async def load_run_timeline_token(self, *, owner_id: str, run_id: str) -> dict[str, Any] | None:
        """What a Run timeline index is valid for: the Run's version, status and roster."""
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return None

        async def _operation(conn: Any) -> dict[str, Any] | None:
            row = await conn.fetchrow(_SELECT_RUN_TIMELINE_VERSION, owner, run_uuid)
            if row is None:
                return None
            return {
                "run_version": int(row["durable_progress_version"]),
                "status": str(row["status"]),
                "roster": [
                    [str(pair[0]), str(pair[1])]
                    for pair in _json_value(row["roster"]) or ()
                    if isinstance(pair, list) and len(pair) == 2
                ],
                "sequences": [
                    [str(pair[0]), int(pair[1])]
                    for pair in _json_value(row["sequences"]) or ()
                    if isinstance(pair, list) and len(pair) == 2
                ],
            }

        return await self._run_read(_operation)

    async def load_timeline_entries(
        self,
        *,
        owner_id: str,
        run_id: str,
        keys: Sequence[tuple[str, int]],
    ) -> tuple[dict[str, Any], ...]:
        """The stored entries a Run timeline page names, as the reader-facing messages they hold."""
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        sessions: list[uuid.UUID] = []
        sequences: list[int] = []
        for session_id, sequence in dict.fromkeys(keys):
            session_uuid = parse_run_id(session_id)
            if session_uuid is None:
                continue
            sessions.append(session_uuid)
            sequences.append(int(sequence))
        if run_uuid is None or not sessions:
            return ()

        async def _operation(conn: Any) -> tuple[dict[str, Any], ...]:
            rows = await conn.fetch(
                _SELECT_TIMELINE_ENTRIES,
                owner,
                run_uuid,
                sessions,
                sequences,
            )
            messages: list[dict[str, Any]] = []
            for row in rows:
                message = _transcript_message(
                    payload_json=row["payload_json"],
                    entry_type=str(row["entry_type"]),
                    sequence=int(row["sequence"]),
                    timestamp=row["timestamp"],
                )
                if message is None:
                    continue
                message["session_id"] = str(row["session_id"])
                messages.append(message)
            return tuple(messages)

        return await self._run_read(_operation)

    async def search_run_transcript(
        self,
        *,
        owner_id: str,
        run_id: str,
        terms: Sequence[str],
        require_all: bool,
        limit: int = SEARCH_MATCHES_PER_AGENT,
    ) -> tuple[dict[str, Any], ...]:
        """Project the newest messages of every agent of one Run that hold ``terms``, oldest first."""
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        wanted = [term for term in terms if term][:8]
        if run_uuid is None or not wanted:
            return ()

        async def _operation(conn: Any) -> tuple[dict[str, Any], ...]:
            rows = await conn.fetch(
                _SELECT_AGENT_TRANSCRIPT_RUN,
                owner,
                run_uuid,
                None,
                None,
                False,
                None,
                max(1, min(int(limit), SEARCH_MATCHES_PER_AGENT)),
                [f"%{_like_literal(term)}%" for term in wanted],
                require_all,
                list(wanted),
            )
            hits: list[dict[str, Any]] = []
            for row in reversed(rows):
                entry_type = str(row["entry_type"])
                objective = row.get("child_objective")
                hit: dict[str, Any] = {
                    "sequence": int(row["sequence"]),
                    "role": "assistant"
                    if entry_type == "assistant_message"
                    else "tool"
                    if entry_type == "tool_result"
                    else "user",
                    "snippet": str(row["snippet"] or ""),
                    "total": int(row["total"]),
                    **_labelled(
                        "main" if row["is_main"] else str(row["session_id"]),
                        str(objective) if isinstance(objective, str) and objective else None,
                    ),
                }
                hits.append(hit)
            return tuple(hits)

        return await self._run_read(_operation)

    async def load_tool_subjects(
        self, *, owner_id: str, run_id: str, call_ids: Sequence[str]
    ) -> dict[str, str]:
        """The first bounded subject each named Tool call reported, from the Run's event log."""
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        wanted = [str(call_id) for call_id in call_ids if call_id]
        if run_uuid is None or not wanted:
            return {}

        async def _operation(conn: Any) -> dict[str, str]:
            rows = await conn.fetch(_SELECT_TOOL_PROGRESS_SUBJECTS, owner, run_uuid, wanted)
            return {
                str(row["call_id"]): str(row["subject"])
                for row in rows
                if row["call_id"] and row["subject"]
            }

        return await self._run_read(_operation)

    async def load_tool_call_arguments(
        self, *, owner_id: str, run_id: str
    ) -> tuple[RunToolCall, ...]:
        """The full arguments every Tool call in this Run's transcript recorded, in call order."""
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        if run_uuid is None:
            return ()

        async def _operation(conn: Any) -> tuple[RunToolCall, ...]:
            rows = await conn.fetch(_SELECT_TOOL_CALL_ARGUMENTS, owner, run_uuid)
            calls: dict[str, RunToolCall] = {}
            for row in rows:
                recorded = _json_value(row["tool_calls"])
                if not isinstance(recorded, list):
                    continue
                for item in recorded:
                    if not isinstance(item, Mapping):
                        continue
                    call_id = str(item.get("id") or "")
                    tool_name = str(item.get("name") or "")
                    arguments = item.get("arguments")
                    if not call_id or not tool_name or not isinstance(arguments, Mapping):
                        continue
                    calls.setdefault(
                        call_id,
                        RunToolCall(
                            call_id=call_id,
                            tool_name=tool_name,
                            arguments=dict(arguments),
                        ),
                    )
            return tuple(calls.values())

        return await self._run_read(_operation)

    async def enqueue_agent_control(
        self,
        *,
        owner_id: str,
        run_id: str,
        kind: str,
        content: str,
    ) -> dict[str, Any] | None:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        text = content.strip()
        if run_uuid is None or kind not in {"steer", "follow_up"} or not text:
            return None

        async def _operation(conn: Any) -> dict[str, Any] | None:
            async with conn.transaction():
                run = await conn.fetchrow(_LOCK_CONTROL_RUN, owner, run_uuid)
                if run is None or str(run["status"]) not in {"queued", "running"}:
                    return None
                sequence = int(await conn.fetchval(_NEXT_CONTROL_SEQUENCE, owner, run_uuid) or 1)
                await conn.execute(
                    _INSERT_CONTROL,
                    owner,
                    run_uuid,
                    sequence,
                    kind,
                    text,
                    None,
                    None,
                    "user",
                    None,
                    None,
                )
                return {
                    "run_id": run_id,
                    "control_sequence": sequence,
                    "kind": kind,
                    "content": text,
                }

        return await self._run_write(_operation)

    async def load_pending_agent_controls(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        target_session_id: str | None = None,
        target_operation_id: str | None = None,
        child_fencing_epoch: int | None = None,
    ) -> tuple[dict[str, Any], ...] | None:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        target_uuid = parse_run_id(target_session_id) if target_session_id is not None else None
        operation_uuid = (
            parse_run_id(target_operation_id) if target_operation_id is not None else None
        )
        if run_uuid is None or (target_uuid is None) != (operation_uuid is None):
            return None

        async def _operation(conn: Any) -> tuple[dict[str, Any], ...] | None:
            async with conn.transaction():
                if not await hold_run_lease(conn, owner, run_uuid, worker_id, fencing_epoch):
                    return None
                if target_uuid is None:
                    rows = await conn.fetch(
                        _SELECT_PENDING_PARENT_CONTROLS,
                        owner,
                        run_uuid,
                        PENDING_CONTROL_READ_LIMIT,
                    )
                else:
                    child = await conn.fetchrow(_LOCK_CHILD_SESSION, owner, run_uuid, target_uuid)
                    if (
                        child is None
                        or child_fencing_epoch is None
                        or str(child["lease_owner"] or "") != worker_id
                        or int(child["fencing_epoch"]) != child_fencing_epoch
                        or str(child["operation_id"] or "") != str(operation_uuid)
                    ):
                        return None
                    rows = await conn.fetch(
                        _SELECT_PENDING_CHILD_CONTROLS,
                        owner,
                        run_uuid,
                        target_uuid,
                        operation_uuid,
                        PENDING_CONTROL_READ_LIMIT,
                    )
                return tuple(
                    {
                        "control_sequence": int(row["control_sequence"]),
                        "kind": str(row["kind"]),
                        "content": str(row["content"]),
                        "origin": str(row["origin"]),
                        "created_at": row["created_at"],
                    }
                    for row in rows
                )

        return await self._run_write(_operation)

    async def acknowledge_agent_controls(
        self,
        *,
        owner_id: str,
        run_id: str,
        control_sequences: Sequence[int],
        worker_id: str,
        fencing_epoch: int,
        target_session_id: str | None = None,
        target_operation_id: str | None = None,
        child_fencing_epoch: int | None = None,
    ) -> bool:
        owner = _require_owner(owner_id)
        run_uuid = parse_run_id(run_id)
        target_uuid = parse_run_id(target_session_id) if target_session_id is not None else None
        operation_uuid = (
            parse_run_id(target_operation_id) if target_operation_id is not None else None
        )
        if run_uuid is None or (target_uuid is None) != (operation_uuid is None):
            return False

        async def _operation(conn: Any) -> bool:
            async with conn.transaction():
                if not await hold_run_lease(conn, owner, run_uuid, worker_id, fencing_epoch):
                    return False
                values = [int(value) for value in control_sequences]
                if target_uuid is None:
                    if values:
                        await conn.execute(_CONSUME_PARENT_CONTROLS, owner, run_uuid, values)
                    return True
                child = await conn.fetchrow(_LOCK_CHILD_SESSION, owner, run_uuid, target_uuid)
                if (
                    child is None
                    or child_fencing_epoch is None
                    or str(child["lease_owner"] or "") != worker_id
                    or int(child["fencing_epoch"]) != child_fencing_epoch
                    or str(child["operation_id"] or "") != str(operation_uuid)
                ):
                    return False
                if values:
                    await conn.execute(
                        _CONSUME_CHILD_CONTROLS,
                        owner,
                        run_uuid,
                        target_uuid,
                        operation_uuid,
                        values,
                    )
                return True

        return await self._run_write(_operation)
