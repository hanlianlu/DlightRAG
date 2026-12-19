# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""PostgreSQL read of an owner's conversations and the workspace each carries (ADR 0019).

Every statement names the owner and reads only rows that owner holds; nothing here writes. A
conversation is a Web conversation, which is its Session and its lane: the lane's head names the
snapshot whose manifest lists the files it carries. Deleting a conversation, resetting its
workspace or pruning a Run removes the rows read here, so what is gone is not found.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from dlightrag.adapters.postgres.core._operations import ConnectionPool, PostgresOperationRunner
from dlightrag.agent_modules.conversations.records import (
    ConversationEntry,
    ConversationGoal,
    ConversationHead,
    ConversationNote,
    ConversationPosition,
    ConversationPurpose,
    ConversationSchedule,
    HeadFile,
    OwnConversation,
)
from dlightrag.engine.agent.run.agentspace import HEAD_EXCLUDED_TOP_LEVEL, head_carries

# The files of a head are the entries of its snapshot's manifest, less the top-level names a head
# never carries: an older head still names them. ``$2`` is that set of names.
_SELECT_ENTRIES = """
SELECT c.conversation_id::text AS conversation_id,
       c.title,
       c.updated_at,
       (SELECT count(*) FROM web_conversation_turns AS t
         WHERE t.principal_id = c.principal_id AND t.conversation_id = c.conversation_id) AS turns,
       coalesce(f.files, 0) AS files,
       coalesce(f.bytes, 0) AS bytes,
       h.committed_at AS saved_at,
       (SELECT count(*) FROM dlightrag_answer_session_notes AS n
         WHERE n.owner_id = c.principal_id AND n.session_id = c.agent_session_id) AS notes,
       (
           EXISTS (SELECT 1 FROM dlightrag_answer_goals AS g
                    WHERE g.owner_id = c.principal_id AND g.session_id = c.agent_session_id)
           OR EXISTS (SELECT 1 FROM dlightrag_schedule_fires AS fire
                       WHERE fire.owner_id = c.principal_id
                         AND fire.conversation_id = c.conversation_id)
       ) AS purposeful
FROM web_conversations AS c
LEFT JOIN dlightrag_session_workspace_heads AS h
  ON h.owner_id = c.principal_id
 AND h.session_id = c.agent_session_id
 AND h.lane_id = c.agent_lane_id
LEFT JOIN LATERAL (
    SELECT count(*) AS files, sum((e.value ->> 'size')::bigint) AS bytes
    FROM dlightrag_session_workspace_snapshots AS s
    CROSS JOIN LATERAL jsonb_array_elements(s.manifest_json) AS e(value)
    WHERE s.owner_id = h.owner_id
      AND s.session_id = h.session_id
      AND s.run_id = h.head_run_id
      AND split_part(e.value ->> 'path', '/', 1) <> ALL($2::text[])
) AS f ON TRUE
WHERE c.principal_id = $1
"""

_SELECT_PAGE = (
    _SELECT_ENTRIES
    + """
  AND NOT (c.agent_session_id = $3::uuid AND c.agent_lane_id = $4)
  AND (
      $5::timestamptz IS NULL
      OR c.updated_at < $5
      OR (c.updated_at = $5 AND c.conversation_id < $6::uuid)
  )
ORDER BY c.updated_at DESC, c.conversation_id DESC
LIMIT $7
"""
)

# The Run's own conversation (its Session and its lane) is no other conversation: it is not found.
_SELECT_ONE = (
    _SELECT_ENTRIES
    + """  AND c.conversation_id = $3::uuid
  AND NOT (c.agent_session_id = $4::uuid AND c.agent_lane_id = $5)
"""
)

_SELECT_HEAD = """
SELECT h.session_id::text AS session_id,
       h.head_run_id::text AS head_run_id,
       h.committed_at AS saved_at,
       s.manifest_json
FROM web_conversations AS c
JOIN dlightrag_session_workspace_heads AS h
  ON h.owner_id = c.principal_id
 AND h.session_id = c.agent_session_id
 AND h.lane_id = c.agent_lane_id
JOIN dlightrag_session_workspace_snapshots AS s
  ON s.owner_id = h.owner_id AND s.session_id = h.session_id AND s.run_id = h.head_run_id
WHERE c.principal_id = $1 AND c.conversation_id = $2::uuid
"""

_SELECT_NOTES = """
SELECT n.relative_path, n.content
FROM web_conversations AS c
JOIN dlightrag_answer_session_notes AS n
  ON n.owner_id = c.principal_id AND n.session_id = c.agent_session_id
WHERE c.principal_id = $1 AND c.conversation_id = $2::uuid
ORDER BY n.relative_path
"""

_SELECT_GOAL = """
SELECT g.objective, g.phase, g.max_rounds, g.rounds_started, g.blocked_reason
FROM web_conversations AS c
JOIN dlightrag_answer_goals AS g
  ON g.owner_id = c.principal_id AND g.session_id = c.agent_session_id
WHERE c.principal_id = $1 AND c.conversation_id = $2::uuid
"""

# The Schedule whose Fire wrote the conversation, as the owner's list names it: the newest Fire's.
_SELECT_SCHEDULE = """
SELECT schedule.name, schedule.cron, schedule.run_at, schedule.zone, schedule.state,
       schedule.pause_reason, schedule.target
FROM web_conversations AS c
JOIN dlightrag_schedule_fires AS fire
  ON fire.owner_id = c.principal_id AND fire.conversation_id = c.conversation_id
JOIN dlightrag_schedules AS schedule
  ON schedule.owner_id = fire.owner_id AND schedule.schedule_id = fire.schedule_id
WHERE c.principal_id = $1 AND c.conversation_id = $2::uuid
ORDER BY fire.slot DESC
LIMIT 1
"""

#: How many rows one statement reads while it looks for conversations that hold something.
_BATCH = 100
_NIL = uuid.UUID(int=0)


def _canonical(value: str) -> uuid.UUID | None:
    """The UUID a canonical lowercase spelling names; anything else names nothing."""
    try:
        parsed = uuid.UUID(value)
    except ValueError:
        return None
    return parsed if str(parsed) == value else None


def _entry(row: Any) -> ConversationEntry:
    return ConversationEntry(
        conversation_id=str(row["conversation_id"]),
        title=None if row["title"] is None else str(row["title"]),
        updated_at=row["updated_at"],
        turns=int(row["turns"]),
        files=int(row["files"]),
        file_bytes=int(row["bytes"]),
        files_saved_at=row["saved_at"],
        notes=int(row["notes"]),
        purposeful=bool(row["purposeful"]),
    )


def _manifest(value: Any) -> list[Any]:
    entries = json.loads(value) if isinstance(value, str) else value
    return entries if isinstance(entries, list) else []


class PGOwnerConversations(PostgresOperationRunner):
    """The owner's conversations, read through the owner's own key and nothing else."""

    def __init__(self, *, pool: ConnectionPool | None = None) -> None:
        super().__init__(pool=pool)
        self._not_carried = sorted(HEAD_EXCLUDED_TOP_LEVEL)

    async def conversations(
        self,
        *,
        owner_id: str,
        excluding: OwnConversation | None,
        after: ConversationPosition | None,
        limit: int,
    ) -> tuple[ConversationEntry, ...]:
        if not owner_id or limit < 1:
            return ()
        session = _canonical(excluding.session_id) if excluding is not None else _NIL
        resume = _canonical(after.conversation_id) if after is not None else _NIL
        if session is None or resume is None:
            return ()
        lane = excluding.lane_id if excluding is not None else ""
        position = after

        async def _operation(conn: Any) -> tuple[ConversationEntry, ...]:
            found: list[ConversationEntry] = []
            last = position
            while len(found) < limit:
                rows = await conn.fetch(
                    _SELECT_PAGE,
                    owner_id,
                    self._not_carried,
                    session,
                    lane,
                    last.updated_at if last is not None else None,
                    uuid.UUID(last.conversation_id) if last is not None else _NIL,
                    _BATCH,
                )
                for row in rows:
                    entry = _entry(row)
                    last = entry.position
                    if entry.turns or entry.files:
                        found.append(entry)
                        if len(found) == limit:
                            return tuple(found)
                if len(rows) < _BATCH:
                    break
            return tuple(found)

        return await self._run(_operation)

    async def entry(
        self, *, owner_id: str, conversation_id: str, excluding: OwnConversation | None
    ) -> ConversationEntry | None:
        wanted = _canonical(conversation_id)
        own = _canonical(excluding.session_id) if excluding is not None else _NIL
        if not owner_id or wanted is None or own is None:
            return None
        lane = excluding.lane_id if excluding is not None else ""

        async def _operation(conn: Any) -> ConversationEntry | None:
            row = await conn.fetchrow(_SELECT_ONE, owner_id, self._not_carried, wanted, own, lane)
            if row is None:
                return None
            entry = _entry(row)
            return entry if entry.turns or entry.files else None

        return await self._run(_operation)

    async def head(self, *, owner_id: str, conversation_id: str) -> ConversationHead | None:
        wanted = _canonical(conversation_id)
        if not owner_id or wanted is None:
            return None

        async def _operation(conn: Any) -> ConversationHead | None:
            row = await conn.fetchrow(_SELECT_HEAD, owner_id, wanted)
            if row is None:
                return None
            files = tuple(
                sorted(
                    (
                        HeadFile(str(item["path"]), int(item["size"]), str(item["digest"]))
                        for item in _manifest(row["manifest_json"])
                        if isinstance(item, dict)
                        and {"path", "size", "digest"} <= set(item)
                        and head_carries(str(item["path"]))
                    ),
                    key=lambda file: file.path,
                )
            )
            if not files:
                return None
            return ConversationHead(
                conversation_id=conversation_id,
                session_id=str(row["session_id"]),
                head_run_id=str(row["head_run_id"]),
                saved_at=row["saved_at"],
                files=files,
            )

        return await self._run(_operation)

    async def notes(self, *, owner_id: str, conversation_id: str) -> tuple[ConversationNote, ...]:
        wanted = _canonical(conversation_id)
        if not owner_id or wanted is None:
            return ()

        async def _operation(conn: Any) -> tuple[ConversationNote, ...]:
            rows = await conn.fetch(_SELECT_NOTES, owner_id, wanted)
            return tuple(
                ConversationNote(str(row["relative_path"]), bytes(row["content"])) for row in rows
            )

        return await self._run(_operation)

    async def purpose(self, *, owner_id: str, conversation_id: str) -> ConversationPurpose | None:
        wanted = _canonical(conversation_id)
        if not owner_id or wanted is None:
            return None

        async def _operation(conn: Any) -> ConversationPurpose | None:
            goal_row = await conn.fetchrow(_SELECT_GOAL, owner_id, wanted)
            schedule_row = await conn.fetchrow(_SELECT_SCHEDULE, owner_id, wanted)
            if goal_row is None and schedule_row is None:
                return None
            return ConversationPurpose(
                goal=None
                if goal_row is None
                else ConversationGoal(
                    objective=str(goal_row["objective"]),
                    phase=str(goal_row["phase"]),
                    max_rounds=int(goal_row["max_rounds"]),
                    rounds_started=int(goal_row["rounds_started"]),
                    blocked_reason=None
                    if goal_row["blocked_reason"] is None
                    else str(goal_row["blocked_reason"]),
                ),
                schedule=None
                if schedule_row is None
                else ConversationSchedule(
                    name=str(schedule_row["name"]),
                    cron=None if schedule_row["cron"] is None else str(schedule_row["cron"]),
                    run_at=schedule_row["run_at"],
                    zone=str(schedule_row["zone"]),
                    state=str(schedule_row["state"]),
                    pause_reason=None
                    if schedule_row["pause_reason"] is None
                    else str(schedule_row["pause_reason"]),
                    target=str(schedule_row["target"]),
                ),
            )

        return await self._run(_operation)


__all__ = ["PGOwnerConversations"]
