# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Session Memory Pass progress mixed into PGRunStore (ADR 0045).

One row per Agent Session, cascading with it like the Session's notes. The row is a
pass's whole durable state: the entry sequence read through, a claim that lets one
pass at a time run across processes, and a plan awaiting application, so a pass that
dies halfway resumes the same writes instead of asking its model again. Every write
but the claim is fenced by its holder, so a pass whose claim was taken over can no
longer move the row; a pass that reads on through several batches renews its claim
between them, fenced the same way. The row also keeps a context floor: the entry
sequence at which the owner last turned Profile Memory back on, below which no earlier
turn is ever shown to a model as context. Turning it on restarts every Session of the
owner at once, in one statement that never moves a watermark or a floor back and leaves
a held claim and a stored plan as they are. The Session's entries are this store's own,
which is why the pass reads its conversation here rather than through a second adapter, and
why the Skills its Runs loaded, which scope what the pass writes and what a Run recalls
(ADR 0045), are read from the Runs' events here as well.

The database is also the queue of passes that were lost. A process restart cancels the
passes it had scheduled, and a failed model call leaves its text unread; either way the
Session's watermark stays behind its own text. ``pending_session_memory`` reads exactly
that off the tables, with no record of its own: a Session is pending when its latest entry
is past its watermark, an own turn lies past it, no Run of it is live, its owner's Profile
Memory is on, and it is neither claimed nor backing off. A pass that fails counts the
failure on the row and sets a time before which a sweep leaves the Session alone; one that
moves the watermark clears both.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from dlightrag_memory.consolidation import PlannedWrite

from dlightrag.adapters.postgres.core._migrations import ForeignKeyRequirement, TableRequirement
from dlightrag.agent_modules.profile_memory.memory import (
    PendingSession,
    SessionMemoryPlan,
    SessionMemoryProgress,
    SessionTurn,
)
from dlightrag.engine.agent.skill_reads import LOAD_SKILL_TOOL, READ_TOOL, skill_loads_from_events
from dlightrag.engine.runtime.records import parse_run_id

_CREATE_SESSION_MEMORY_PROGRESS = """
CREATE TABLE IF NOT EXISTS dlightrag_session_memory_progress (
    owner_id          TEXT        NOT NULL,
    session_id        UUID        NOT NULL,
    read_through      BIGINT      NOT NULL DEFAULT 0,
    holder            TEXT,
    claim_expires_at  TIMESTAMPTZ,
    plan_from         BIGINT,
    plan_through      BIGINT,
    plan_writes       JSONB,
    plan_run_id       TEXT,
    context_floor     BIGINT,
    failure_count     INTEGER     NOT NULL DEFAULT 0,
    retry_after       TIMESTAMPTZ,
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (owner_id, session_id),
    FOREIGN KEY (owner_id, session_id)
        REFERENCES dlightrag_agent_sessions (owner_id, session_id) ON DELETE CASCADE,
    CONSTRAINT dlightrag_session_memory_progress_claim_check
        CHECK ((holder IS NULL) = (claim_expires_at IS NULL)),
    CONSTRAINT dlightrag_session_memory_progress_plan_check
        CHECK ((plan_writes IS NULL) = (plan_through IS NULL)
               AND (plan_from IS NULL) = (plan_through IS NULL)
               AND (plan_run_id IS NULL) = (plan_through IS NULL)),
    CONSTRAINT dlightrag_session_memory_progress_backoff_check
        CHECK (failure_count >= 0 AND (failure_count > 0) = (retry_after IS NOT NULL))
)
"""

SESSION_MEMORY_PROGRESS_DDL = (_CREATE_SESSION_MEMORY_PROGRESS,)

SESSION_MEMORY_PROGRESS_SCHEMA_TABLE = TableRequirement(
    name="dlightrag_session_memory_progress",
    columns=(
        "owner_id",
        "session_id",
        "read_through",
        "holder",
        "claim_expires_at",
        "plan_from",
        "plan_through",
        "plan_writes",
        "plan_run_id",
        "context_floor",
        "failure_count",
        "retry_after",
        "updated_at",
    ),
    primary_key=("owner_id", "session_id"),
    foreign_keys=(
        ForeignKeyRequirement(
            columns=("owner_id", "session_id"), references="dlightrag_agent_sessions"
        ),
    ),
    checks=(
        "dlightrag_session_memory_progress_claim_check",
        "dlightrag_session_memory_progress_plan_check",
        "dlightrag_session_memory_progress_backoff_check",
    ),
)

# A Session already deleted gets no row: its pass has nothing left to read.
_ENSURE_ROW = """
INSERT INTO dlightrag_session_memory_progress (owner_id, session_id)
SELECT $1, $2
WHERE EXISTS (
    SELECT 1 FROM dlightrag_agent_sessions WHERE owner_id = $1 AND session_id = $2
)
ON CONFLICT (owner_id, session_id) DO NOTHING
"""

_CLAIM = """
UPDATE dlightrag_session_memory_progress
SET holder = $3,
    claim_expires_at = NOW() + make_interval(secs => $4),
    updated_at = NOW()
WHERE owner_id = $1 AND session_id = $2
  AND (holder IS NULL OR claim_expires_at < NOW())
RETURNING read_through, plan_from, plan_through, plan_writes, plan_run_id
"""

# A claim is extended only by the holder it names and only while it is live, so a pass whose
# claim lapsed or was taken over finds out here, before it asks its model for another batch.
_RENEW = """
UPDATE dlightrag_session_memory_progress
SET claim_expires_at = NOW() + make_interval(secs => $4),
    updated_at = NOW()
WHERE owner_id = $1 AND session_id = $2 AND holder = $3 AND claim_expires_at > NOW()
"""

_RELEASE = """
UPDATE dlightrag_session_memory_progress
SET holder = NULL, claim_expires_at = NULL, updated_at = NOW()
WHERE owner_id = $1 AND session_id = $2 AND holder = $3
"""

_STORE_PLAN = """
UPDATE dlightrag_session_memory_progress
SET plan_from = $4, plan_through = $5, plan_writes = $6::jsonb, plan_run_id = $7,
    updated_at = NOW()
WHERE owner_id = $1 AND session_id = $2 AND holder = $3 AND claim_expires_at > NOW()
"""

# The watermark it leaves is the greater of the one asked for and the one the row already held, which
# a restart may have moved past it while the pass was away; the pass reads on from what it is told.
# A pass that moves the watermark has made progress, so whatever it failed at before is forgiven.
_ADVANCE = """
UPDATE dlightrag_session_memory_progress
SET read_through = GREATEST(read_through, $4),
    plan_from = NULL, plan_through = NULL, plan_writes = NULL, plan_run_id = NULL,
    failure_count = 0, retry_after = NULL,
    updated_at = NOW()
WHERE owner_id = $1 AND session_id = $2 AND holder = $3
RETURNING read_through
"""

# A pass that failed leaves its Session unread, and a sweep must not hand it straight back: each
# failure doubles the wait before the next, from ``$4`` seconds up to ``$5``. The right-hand sides
# read the row as it was, so the first failure waits ``$4`` itself. The exponent is capped far past
# where the ceiling binds, so the arithmetic cannot overflow however long a Session keeps failing.
_BACK_OFF = """
UPDATE dlightrag_session_memory_progress
SET failure_count = failure_count + 1,
    retry_after = NOW() + make_interval(
        secs => LEAST($4::float8 * power(2.0::float8, LEAST(failure_count, 20)::float8), $5::float8)
    ),
    updated_at = NOW()
WHERE owner_id = $1 AND session_id = $2 AND holder = $3
"""

# The owner has turned Profile Memory back on: every one of their Sessions starts afresh from its
# latest entry, so that nothing written while it was off is read, nor shown as context, ever after.
# A Session with no progress row gets one; a row keeps its claim and its stored plan, and neither
# the watermark nor the floor moves back. A Child's Session has no pass of its own, so no row.
_RESTART = """
INSERT INTO dlightrag_session_memory_progress (owner_id, session_id, read_through, context_floor)
SELECT agent_session.owner_id, agent_session.session_id,
       agent_session.last_sequence, agent_session.last_sequence
FROM dlightrag_agent_sessions AS agent_session
WHERE agent_session.owner_id = $1
  AND agent_session.last_sequence > 0
  AND NOT EXISTS (
      SELECT 1 FROM dlightrag_answer_child_sessions AS child
      WHERE child.owner_id = agent_session.owner_id
        AND child.child_session_id = agent_session.session_id
  )
ON CONFLICT (owner_id, session_id) DO UPDATE
SET read_through = GREATEST(dlightrag_session_memory_progress.read_through,
                            EXCLUDED.read_through),
    context_floor = GREATEST(COALESCE(dlightrag_session_memory_progress.context_floor, 0),
                             EXCLUDED.context_floor),
    updated_at = NOW()
"""

# Only the Session's own conversation: its entries are the main Session's, never a
# Child's, which runs under a session id of its own. Non-owner user entries (a Child's
# notification, or a system-synthesized Goal round / scheduled trigger) carry a non-null
# ``origin`` and are skipped so system prompts are never mistaken for the owner's words. An
# assistant entry that only called tools has no text and is skipped as well; reading past either
# is free, and fetching them would let a window of them hold the watermark in place. The turns a
# batch judges and the turns before it that the model is shown as context are the same
# conversation, so both reads take exactly these.
_OWN_TURNS = """
  AND entry_type IN ('user_message', 'assistant_message')
  AND payload_json->>'content' ~ '[^[:space:]]'
  AND payload_json->>'origin' IS NULL
"""

# Walk the active branch's ``parent_entry_id`` ancestry from the newest unread own turn down to
# the watermark ``$3`` instead of scanning linearly by ``sequence > $3``: a forked Session
# interleaves entries from sibling branches into one sequence space, so a linear range scan would
# stitch two branches into one scrambled conversation. Starting ``tip`` at the newest own turn
# past ``$3`` keeps ``_TURNS_AFTER`` consistent with ``_SWEEP`` even when a non-own tool/control
# entry was appended on another branch; ``parent.sequence < child.sequence`` guarantees cycle-safe
# termination. Walking through every entry type along ``parent_entry_id`` preserves the parent
# chain across tool results and notifications, and filters to own turns last.
_TURNS_AFTER = f"""
WITH RECURSIVE tip AS (
    SELECT entry_id, parent_entry_id, sequence, entry_type, payload_json
    FROM dlightrag_agent_session_entries
    WHERE owner_id = $1 AND session_id = $2 AND sequence > $3
    {_OWN_TURNS}
    ORDER BY sequence DESC
    LIMIT 1
), branch AS (
    SELECT entry_id, parent_entry_id, sequence, entry_type, payload_json
    FROM tip
    UNION ALL
    SELECT parent.entry_id, parent.parent_entry_id, parent.sequence,
           parent.entry_type, parent.payload_json
    FROM dlightrag_agent_session_entries AS parent
    JOIN branch AS child ON child.parent_entry_id = parent.entry_id
    WHERE parent.owner_id = $1
      AND parent.session_id = $2
      AND parent.sequence > $3
      AND parent.sequence < child.sequence
)
SELECT sequence, entry_type, payload_json->>'content' AS content
FROM branch
WHERE TRUE
{_OWN_TURNS}
ORDER BY sequence
LIMIT $4
"""  # noqa: S608 - interpolates only the trusted _OWN_TURNS constant

# The last ``$4`` rounds before the point ``$3`` along the branch's ``parent_entry_id`` ancestry:
# when an entry exists at ``sequence = $3`` (the batch's first entry), walk backward from its
# parent so sibling fork entries interleaved below ``$3`` never leak into context; when ``$3`` is
# past the Session's last entry, fall back to the newest entry with ``sequence < $3``.
# ``parent.sequence < child.sequence`` guarantees cycle-safe termination, and stopping once ``$4``
# own user turns have been collected bounds the walk regardless of Session length. An assistant
# turn before the earliest of those user turns belongs to no round and is not returned; nothing at
# or below the Session's context floor is returned either.
_TURNS_BEFORE = f"""
WITH RECURSIVE floor AS (
    SELECT COALESCE(
        (SELECT context_floor FROM dlightrag_session_memory_progress
         WHERE owner_id = $1 AND session_id = $2), 0) AS sequence
), anchor AS (
    SELECT parent.entry_id, parent.parent_entry_id, parent.sequence,
           parent.entry_type, parent.payload_json
    FROM dlightrag_agent_session_entries AS batch_start
    JOIN dlightrag_agent_session_entries AS parent
      ON parent.owner_id = $1 AND parent.session_id = $2
     AND parent.entry_id = batch_start.parent_entry_id
     AND parent.sequence < batch_start.sequence
    WHERE $4 > 0
      AND batch_start.owner_id = $1 AND batch_start.session_id = $2
      AND batch_start.sequence = $3
      AND parent.sequence > (SELECT sequence FROM floor)
    UNION ALL
    SELECT fallback.entry_id, fallback.parent_entry_id, fallback.sequence,
           fallback.entry_type, fallback.payload_json
    FROM (
        SELECT entry_id, parent_entry_id, sequence, entry_type, payload_json
        FROM dlightrag_agent_session_entries
        WHERE $4 > 0
          AND owner_id = $1 AND session_id = $2
          AND sequence < $3
          AND sequence > (SELECT sequence FROM floor)
          AND NOT EXISTS (
              SELECT 1 FROM dlightrag_agent_session_entries
              WHERE owner_id = $1 AND session_id = $2 AND sequence = $3
          )
        ORDER BY sequence DESC
        LIMIT 1
    ) AS fallback
), walk AS (
    SELECT entry_id, parent_entry_id, sequence, entry_type, payload_json,
           CASE WHEN entry_type = 'user_message'
                     AND payload_json->>'content' ~ '[^[:space:]]'
                     AND payload_json->>'origin' IS NULL
                THEN 1 ELSE 0 END AS user_rounds
    FROM anchor
    UNION ALL
    SELECT parent.entry_id, parent.parent_entry_id, parent.sequence,
           parent.entry_type, parent.payload_json,
           child.user_rounds + CASE WHEN parent.entry_type = 'user_message'
                                         AND parent.payload_json->>'content' ~ '[^[:space:]]'
                                         AND parent.payload_json->>'origin' IS NULL
                                    THEN 1 ELSE 0 END
    FROM dlightrag_agent_session_entries AS parent
    JOIN walk AS child ON child.parent_entry_id = parent.entry_id
    WHERE parent.owner_id = $1
      AND parent.session_id = $2
      AND parent.sequence < child.sequence
      AND parent.sequence > (SELECT sequence FROM floor)
      AND child.user_rounds < $4
), earliest_user AS (
    SELECT MIN(sequence) AS sequence
    FROM walk
    WHERE entry_type = 'user_message'
    {_OWN_TURNS}
)
SELECT sequence, entry_type, payload_json->>'content' AS content
FROM walk
WHERE sequence >= (SELECT sequence FROM earliest_user)
{_OWN_TURNS}
ORDER BY sequence
"""  # noqa: S608 - interpolates only the trusted _OWN_TURNS constant

# The Skill loads of every Run that wrote an entry of the Session (through ``$3``, when given), as
# the durable Tool events that record them. Run ids are UUIDv7, so ordering by Run is
# chronological; the events of one Run are in the order they were written. The Runs' own events
# already hold their Children's loads. The key of the events table, (owner_id, run_id,
# event_sequence), serves the lookup, and the event types are a Tool call's own, so the reasoning
# and token events that are most of a Run's rows are passed over before their payload is read.
_SESSION_SKILL_EVENTS = """
SELECT event.run_id, event.event_type, event.payload
FROM dlightrag_run_events AS event
WHERE event.owner_id = $1
  AND event.event_type IN ('tool_start', 'tool_progress', 'tool_end')
  AND event.payload->>'tool_name' = $4
  AND event.run_id IN (
      SELECT run_id FROM dlightrag_agent_session_entries
      WHERE owner_id = $1 AND session_id = $2 AND run_id IS NOT NULL
        AND ($3::bigint IS NULL OR sequence <= $3)
  )
ORDER BY event.run_id, event.event_sequence
"""

# The Runs on the branch of its Session that one Run continues, as the common table expressions
# ``ancestry`` and ``began``: ``ancestry`` holds the entries on the walk from where the Run began up to
# the root, and its ``run_id`` is a Run that wrote one. A Session is a tree of entries and a fork opens
# a second branch of it, so "the Session's earlier Runs" would hand a fork the Skills its sibling
# branch loaded, which the model of this branch never saw. The Runs counted are the ones that wrote an
# entry on that walk: the parent of the first entry the Run wrote, and, before it has written one, the
# head of the Lane its routing row names (the Run advances that head alone, and a fork's Lane is seeded
# at its Fork Point). ``$1`` is the owner, ``$2`` the Session and ``$3`` the Run. Run ids are UUIDv7,
# so ``run_id < $3`` is the Runs before it. Every read of what the Runs before a Run did takes its
# Runs from here, so that what a Run is told, what it recalls and what it attests rest on one branch.
_BRANCH_RUNS = """
WITH RECURSIVE first_entry AS (
    SELECT parent_entry_id
    FROM dlightrag_agent_session_entries
    WHERE owner_id = $1 AND session_id = $2 AND run_id = $3::uuid
    ORDER BY sequence
    LIMIT 1
), began AS (
    SELECT parent_entry_id AS entry_id FROM first_entry
    UNION ALL
    SELECT NULLIF(register.payload_json->>'entry_id', '')::uuid
    FROM dlightrag_answer_run_routing AS routing
    JOIN dlightrag_agent_session_registers AS register
      ON register.owner_id = routing.owner_id AND register.session_id = routing.agent_session_id
     AND register.register_kind = 'lane_head' AND register.register_key = routing.agent_lane_id
    WHERE routing.owner_id = $1 AND routing.run_id = $3::uuid AND routing.agent_session_id = $2
      AND NOT EXISTS (SELECT 1 FROM first_entry)
), ancestry AS (
    SELECT entry.entry_id, entry.parent_entry_id, entry.sequence, entry.run_id
    FROM dlightrag_agent_session_entries AS entry
    WHERE entry.owner_id = $1 AND entry.session_id = $2
      AND entry.entry_id IN (SELECT entry_id FROM began)
    UNION ALL
    SELECT parent.entry_id, parent.parent_entry_id, parent.sequence, parent.run_id
    FROM dlightrag_agent_session_entries AS parent
    JOIN ancestry AS child ON child.parent_entry_id = parent.entry_id
    WHERE parent.owner_id = $1 AND parent.session_id = $2
      AND parent.sequence < child.sequence
)
"""

BRANCH_RUNS_CTE = _BRANCH_RUNS

# What the Runs before one Run recorded, on the branch it continues, of the Skills they activated and
# the documents they read (ADR 0057): the settlements of ``load_skill``, which state an activation, and
# of ``read`` calls on a file under ``skills/``, which state the lines they returned. Only the
# settlement carries what is judged (the facts and the Runtime's cut), so the call's other events,
# which are most of a Run's rows, are passed over.
_SESSION_SKILL_RECORDS = f"""
{_BRANCH_RUNS}
SELECT event.run_id, event.event_type, event.payload
FROM dlightrag_run_events AS event
WHERE event.owner_id = $1
  AND event.event_type = 'tool_end'
  AND (
      event.payload->>'tool_name' = $4
      OR (event.payload->>'tool_name' = $5 AND event.payload->'facts'->>'path' LIKE 'skills/%')
  )
  AND event.run_id < $3::uuid
  AND event.run_id IN (SELECT run_id FROM ancestry WHERE run_id IS NOT NULL)
ORDER BY event.run_id, event.event_sequence
"""  # noqa: S608 - interpolates only the trusted _BRANCH_RUNS constant

# The Skill loads of the Runs before one Run on the branch it continues, as the durable Tool events
# that record them: the same Runs ``_SESSION_SKILL_RECORDS`` reads, the events of a load, in the order
# each Run wrote them.
_BRANCH_SKILL_EVENTS = f"""
{_BRANCH_RUNS}
SELECT event.run_id, event.event_type, event.payload
FROM dlightrag_run_events AS event
WHERE event.owner_id = $1
  AND event.event_type IN ('tool_start', 'tool_progress', 'tool_end')
  AND event.payload->>'tool_name' = $4
  AND event.run_id < $3::uuid
  AND event.run_id IN (SELECT run_id FROM ancestry WHERE run_id IS NOT NULL)
ORDER BY event.run_id, event.event_sequence
"""  # noqa: S608 - interpolates only the trusted _BRANCH_RUNS constant

# The Sessions a sweep hands back to a pass. Every condition is read off the tables, because a
# restart that lost a pass left nothing to remember it by. A Session is pending when:
#   - its latest entry is past its watermark (none yet is a watermark of 0), and an own turn, one a
#     pass would read, lies past it: a tail of tool results alone has nothing for a pass to read, and
#     a pass that read nothing would not move the watermark, so it would be pending for ever;
#   - it is a main Session with a succeeded Answer Run (a Child's Session has no routing row), and the
#     newest of those Runs is the one a pass of it is attributed to;
#   - none of its Runs is live: a live Run schedules its own pass when it succeeds;
#   - its owner's Profile Memory is not off (a row of settings says so; none means on): a pass moves
#     nothing while it is off, so such a Session would be handed back at every sweep;
#   - no pass holds it, and it is not backing off after failures.
# The work is staged so it stays cheap as the tables grow. The first stage is one pass over the Session
# counters against their progress rows, narrow rows with no entries among them, and it keeps only the
# Sessions that are behind (the materialized fence is what makes the planner finish it before it
# probes anything). Everything after it is one index probe per such Session and no more: the routing
# index by Session finds its Runs, the Runs' and the entries' primary keys answer the rest. The
# newest conversations come first.
_SWEEP = f"""
WITH behind AS MATERIALIZED (
    SELECT agent_session.owner_id, agent_session.session_id, agent_session.updated_at,
           COALESCE(progress.read_through, 0) AS read_through
    FROM dlightrag_agent_sessions AS agent_session
    LEFT JOIN dlightrag_session_memory_progress AS progress
           ON progress.owner_id = agent_session.owner_id
          AND progress.session_id = agent_session.session_id
    WHERE agent_session.last_sequence > COALESCE(progress.read_through, 0)
      AND (progress.holder IS NULL OR progress.claim_expires_at < NOW())
      AND (progress.retry_after IS NULL OR progress.retry_after <= NOW())
      AND NOT EXISTS (
          SELECT 1 FROM dlightrag_answer_child_sessions AS child
          WHERE child.owner_id = agent_session.owner_id
            AND child.child_session_id = agent_session.session_id
      )
      AND NOT EXISTS (
          SELECT 1 FROM dlightrag_answer_memory_settings AS settings
          WHERE settings.owner_id = agent_session.owner_id AND NOT settings.enabled
      )
)
SELECT behind.owner_id, behind.session_id::text AS session_id, latest.run_id::text AS run_id
FROM behind
CROSS JOIN LATERAL (
    SELECT run.run_id
    FROM dlightrag_answer_run_routing AS routing
    JOIN dlightrag_runs AS run
      ON run.owner_id = routing.owner_id AND run.run_id = routing.run_id
    WHERE routing.owner_id = behind.owner_id AND routing.agent_session_id = behind.session_id
      AND run.run_kind = 'answer' AND run.status = 'succeeded'
    ORDER BY run.finished_at DESC, run.run_id DESC
    LIMIT 1
) AS latest
LEFT JOIN LATERAL (
    SELECT 1 AS live
    FROM dlightrag_answer_run_routing AS routing
    JOIN dlightrag_runs AS run
      ON run.owner_id = routing.owner_id AND run.run_id = routing.run_id
    WHERE routing.owner_id = behind.owner_id AND routing.agent_session_id = behind.session_id
      AND run.status IN ('queued', 'running')
    LIMIT 1
) AS live_run ON TRUE
CROSS JOIN LATERAL (
    SELECT 1 AS unread
    FROM dlightrag_agent_session_entries
    WHERE owner_id = behind.owner_id AND session_id = behind.session_id
      AND sequence > behind.read_through
    {_OWN_TURNS}
    LIMIT 1
) AS unread_text
WHERE live_run.live IS NULL
ORDER BY behind.updated_at DESC, behind.session_id
LIMIT $1
"""  # noqa: S608 - interpolates only the trusted _OWN_TURNS constant


class SessionMemoryRunStoreMixin:
    """Session Memory Pass progress and conversation reads on PGRunStore."""

    _run_read: Callable[..., Awaitable[Any]]
    _run_write: Callable[..., Awaitable[Any]]

    async def claim_session_memory(
        self, *, owner_id: str, session_id: str, holder: str, lease_seconds: float
    ) -> SessionMemoryProgress | None:
        """Take the Session's pass for a while, or None when another holds it."""

        async def operation(conn: Any) -> SessionMemoryProgress | None:
            async with conn.transaction():
                await conn.execute(_ENSURE_ROW, owner_id, uuid.UUID(session_id))
                row = await conn.fetchrow(
                    _CLAIM, owner_id, uuid.UUID(session_id), holder, float(lease_seconds)
                )
            return None if row is None else _progress(row)

        return await self._run_write(operation)

    async def renew_session_memory(
        self, *, owner_id: str, session_id: str, holder: str, lease_seconds: float
    ) -> bool:
        """Extend the holder's live claim; False once it lapsed or another took it over."""

        async def operation(conn: Any) -> bool:
            status = await conn.execute(
                _RENEW, owner_id, uuid.UUID(session_id), holder, float(lease_seconds)
            )
            return _updated(status)

        return await self._run_write(operation)

    async def release_session_memory(self, *, owner_id: str, session_id: str, holder: str) -> None:
        async def operation(conn: Any) -> None:
            await conn.execute(_RELEASE, owner_id, uuid.UUID(session_id), holder)

        await self._run_write(operation)

    async def store_session_memory_plan(
        self, *, owner_id: str, session_id: str, holder: str, plan: SessionMemoryPlan
    ) -> bool:
        """Keep a plan before any of it applies; False once the claim is gone."""
        writes = json.dumps([write.to_json() for write in plan.writes], ensure_ascii=False)

        async def operation(conn: Any) -> bool:
            status = await conn.execute(
                _STORE_PLAN,
                owner_id,
                uuid.UUID(session_id),
                holder,
                plan.read_from,
                plan.read_through,
                writes,
                plan.run_id,
            )
            return _updated(status)

        return await self._run_write(operation)

    async def advance_session_memory(
        self, *, owner_id: str, session_id: str, holder: str, through: int
    ) -> int | None:
        """Move the watermark and clear an applied plan; None once the claim is gone.

        Answers where the watermark stands, which is past ``through`` if a restart moved it there.
        """

        async def operation(conn: Any) -> int | None:
            value = await conn.fetchval(_ADVANCE, owner_id, uuid.UUID(session_id), holder, through)
            return None if value is None else int(value)

        return await self._run_write(operation)

    async def back_off_session_memory(
        self,
        *,
        owner_id: str,
        session_id: str,
        holder: str,
        first_seconds: float,
        max_seconds: float,
    ) -> None:
        """Count a failed pass on the Session's row and set when a sweep may offer it again.

        The wait is ``first_seconds`` after the first failure and doubles with each, to
        ``max_seconds``; fenced by the holder, so a pass whose claim was taken over records nothing.
        """

        async def operation(conn: Any) -> None:
            await conn.execute(
                _BACK_OFF,
                owner_id,
                uuid.UUID(session_id),
                holder,
                float(first_seconds),
                float(max_seconds),
            )

        await self._run_write(operation)

    async def pending_session_memory(self, *, limit: int) -> tuple[PendingSession, ...]:
        """At most ``limit`` Sessions whose pass was lost, newest first, each with its Run.

        A Session is pending when it is behind its own unread text and nothing is about to read
        it: see ``_SWEEP`` for each condition.
        """

        async def operation(conn: Any) -> tuple[PendingSession, ...]:
            rows = await conn.fetch(_SWEEP, int(limit))
            return tuple(
                PendingSession(
                    owner_id=str(row["owner_id"]),
                    session_id=str(row["session_id"]),
                    run_id=str(row["run_id"]),
                )
                for row in rows
            )

        return await self._run_read(operation)

    async def restart_session_memory(self, *, owner_id: str) -> None:
        """Start every one of the owner's Sessions afresh from its latest entry.

        The owner has turned Profile Memory back on. Each Session's watermark and context floor move
        to its latest entry sequence in one statement and never back; a held claim and a stored
        plan are left alone, so a pass in flight reads on from where the watermark now stands.
        """

        async def operation(conn: Any) -> None:
            await conn.execute(_RESTART, owner_id)

        await self._run_write(operation)

    async def session_turns_after(
        self, *, owner_id: str, session_id: str, after: int, limit: int
    ) -> tuple[SessionTurn, ...]:
        """The Session's own user and assistant turns with text, past ``after``."""

        async def operation(conn: Any) -> tuple[SessionTurn, ...]:
            rows = await conn.fetch(_TURNS_AFTER, owner_id, uuid.UUID(session_id), after, limit)
            return tuple(_turn(row) for row in rows)

        return await self._run_read(operation)

    async def session_turns_before(
        self, *, owner_id: str, session_id: str, before: int, rounds: int
    ) -> tuple[SessionTurn, ...]:
        """The Session's own turns with text in its last ``rounds`` rounds before ``before``.

        A round is a user turn and the assistant turns that follow it; oldest first.
        """

        async def operation(conn: Any) -> tuple[SessionTurn, ...]:
            rows = await conn.fetch(_TURNS_BEFORE, owner_id, uuid.UUID(session_id), before, rounds)
            return tuple(_turn(row) for row in rows)

        return await self._run_read(operation)

    async def session_loaded_skills(
        self, *, owner_id: str, session_id: str, through: int | None = None
    ) -> tuple[str, ...]:
        """The Skills the Session's Runs loaded, up to entry ``through``, latest loaded last.

        Every Run that wrote an entry of the Session counts, on whichever branch: this is what the
        Session Memory Pass reads, which judges the Session's entries by their sequence and not by
        branch. What a Run loaded is read from its durable events, one Run at a time (a call id is
        only unique inside its Run), and a load that failed counts for nothing. A Skill loaded
        again moves to the end.
        """

        async def operation(conn: Any) -> list[Any]:
            return await conn.fetch(
                _SESSION_SKILL_EVENTS, owner_id, uuid.UUID(session_id), through, LOAD_SKILL_TOOL
            )

        return _skills_loaded(_events_by_run(await self._run_read(operation)))

    async def branch_loaded_skills(
        self, *, owner_id: str, session_id: str, run_id: str
    ) -> tuple[str, ...]:
        """The Skills the Runs before a Run, on the branch of its Session it continues, loaded.

        The Runs are those ``session_skill_records`` reads, so a Run on a fork is not told of the
        Skills its sibling branch loaded. Latest loaded last; a load that failed counts for nothing.
        """
        run = parse_run_id(run_id)
        if run is None:
            return ()

        async def operation(conn: Any) -> list[Any]:
            return await conn.fetch(
                _BRANCH_SKILL_EVENTS, owner_id, uuid.UUID(session_id), run, LOAD_SKILL_TOOL
            )

        return _skills_loaded(_events_by_run(await self._run_read(operation)))

    async def session_skill_records(
        self, *, owner_id: str, run_id: str, session_id: str
    ) -> tuple[tuple[tuple[str, Mapping[str, Any]], ...], ...]:
        """What the Runs before a Run, on the branch of its Session it continues, recorded.

        One tuple of ``(event_type, payload)`` pairs per Run, oldest Run first, each in the order the
        events were written (a call id is only unique inside its Run, so Runs are not merged). The
        Runs are those that wrote an entry on the Run's own branch up to where it began, so a Run on
        a sibling branch of a fork is not one. A Session whose earlier Runs read no Skill answers
        empty.
        """
        run = parse_run_id(run_id)
        if run is None:
            return ()

        async def operation(conn: Any) -> list[Any]:
            return await conn.fetch(
                _SESSION_SKILL_RECORDS,
                owner_id,
                uuid.UUID(session_id),
                run,
                LOAD_SKILL_TOOL,
                READ_TOOL,
            )

        return tuple(
            tuple(events) for events in _events_by_run(await self._run_read(operation)).values()
        )


type _RunEvents = dict[Any, list[tuple[str, Mapping[str, Any]]]]


def _events_by_run(rows: list[Any]) -> _RunEvents:
    """The ``(event_type, payload)`` pairs of each Run in ``rows``, Runs in the order they appear."""
    by_run: _RunEvents = {}
    for row in rows:
        payload = json.loads(row["payload"]) if isinstance(row["payload"], str) else row["payload"]
        by_run.setdefault(row["run_id"], []).append((str(row["event_type"]), payload))
    return by_run


def _skills_loaded(by_run: _RunEvents) -> tuple[str, ...]:
    """The Skills a set of Runs loaded, latest loaded last; a load that failed counts for nothing."""
    loaded: dict[str, None] = {}
    for events in by_run.values():
        for call in skill_loads_from_events(events):
            if call.skill and call.outcome != "failed":
                loaded.pop(call.skill, None)
                loaded[call.skill] = None
    return tuple(loaded)


def _turn(row: Any) -> SessionTurn:
    return SessionTurn(
        sequence=int(row["sequence"]),
        role="user" if row["entry_type"] == "user_message" else "assistant",
        text=str(row["content"]),
    )


def _progress(row: Any) -> SessionMemoryProgress:
    plan = None
    if row["plan_writes"] is not None:
        raw = row["plan_writes"]
        writes = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(writes, list):
            raise ValueError("a stored Session Memory plan is a list of writes")
        plan = SessionMemoryPlan(
            read_from=int(row["plan_from"]),
            read_through=int(row["plan_through"]),
            writes=tuple(PlannedWrite.from_json(write) for write in writes),
            run_id=row["plan_run_id"],
        )
    return SessionMemoryProgress(read_through=int(row["read_through"]), plan=plan)


def _updated(status: Any) -> bool:
    return str(status).rsplit(" ", 1)[-1] != "0"


__all__ = [
    "SESSION_MEMORY_PROGRESS_DDL",
    "SESSION_MEMORY_PROGRESS_SCHEMA_TABLE",
    "SessionMemoryRunStoreMixin",
]
