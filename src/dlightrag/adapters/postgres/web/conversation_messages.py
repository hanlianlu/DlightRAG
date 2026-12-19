# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""PostgreSQL record of the messages one conversation sends to another of the same owner (ADR 0019).

A message is two rows: the one in the target's record (``received``) and the one in the sender's
(``sent``), each ordered by the conversation's own counter that turns and commands share, so the Web
shows it where it came and the next Run reads what arrived since the turn before it. Neither end is
a foreign key to the other: a conversation that is deleted takes only its own rows. Every statement
names the owner, and nothing here reads or writes another owner's rows.

A Run reads the messages that arrived before its turn and after the last Run of its conversation that
read any (``web_conversation_turns.messages_read_through``, noted on the Run's own turn and counted only
where that Run succeeded), so a message enters one Run's context and is not lost to a Run that did not
read it or did not finish.
"""

from __future__ import annotations

import uuid
from typing import Any

from dlightrag.adapters.postgres.core._migrations import ForeignKeyRequirement, TableRequirement
from dlightrag.adapters.postgres.core._operations import ConnectionPool, PostgresOperationRunner
from dlightrag.agent_modules.conversations.messages import (
    MAX_SHOWN_MESSAGES,
    MessageLimits,
    MessageRefused,
    ReceivedMessage,
    WakeNote,
)

CREATE_MESSAGES = """
CREATE TABLE IF NOT EXISTS web_conversation_messages (
    principal_id TEXT NOT NULL,
    conversation_id UUID NOT NULL,
    message_id UUID NOT NULL,
    sequence BIGINT NOT NULL,
    direction TEXT NOT NULL,
    other_conversation_id UUID,
    other_title TEXT,
    sender_run_id UUID,
    body TEXT NOT NULL,
    wake BOOLEAN NOT NULL,
    chain_step INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (principal_id, conversation_id, message_id),
    UNIQUE (principal_id, conversation_id, sequence),
    FOREIGN KEY (principal_id, conversation_id)
      REFERENCES web_conversations (principal_id, conversation_id)
      ON DELETE CASCADE,
    CONSTRAINT web_conversation_messages_direction_check
      CHECK (direction IN ('received', 'sent')),
    CONSTRAINT web_conversation_messages_body_check
      CHECK (char_length(body) BETWEEN 1 AND 20000),
    CONSTRAINT web_conversation_messages_step_check CHECK (chain_step >= 0)
)
"""

CREATE_MESSAGE_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_web_conversation_messages_wake "
    "ON web_conversation_messages (principal_id, created_at DESC) "
    "WHERE wake AND direction = 'received'",
)

MESSAGES_REQUIREMENT = TableRequirement(
    name="web_conversation_messages",
    columns=(
        "principal_id",
        "conversation_id",
        "message_id",
        "sequence",
        "direction",
        "other_conversation_id",
        "other_title",
        "sender_run_id",
        "body",
        "wake",
        "chain_step",
        "created_at",
    ),
    primary_key=("principal_id", "conversation_id", "message_id"),
    unique=(("principal_id", "conversation_id", "sequence"),),
    checks=(
        "web_conversation_messages_direction_check",
        "web_conversation_messages_body_check",
        "web_conversation_messages_step_check",
    ),
    foreign_keys=(
        ForeignKeyRequirement(
            columns=("principal_id", "conversation_id"), references="web_conversations"
        ),
    ),
    indexes=("idx_web_conversation_messages_wake",),
)

#: One page of the messages of one conversation, newest first, under the same ordering key turns and
#: commands use: those before ``$3`` (or the newest), at most ``$4``. The history page merges the three.
MESSAGES_PAGE = """
SELECT message_id::text AS message_id, sequence, direction,
       other_conversation_id::text AS other_conversation_id, other_title, body, wake, chain_step,
       created_at
FROM web_conversation_messages
WHERE principal_id = $1
  AND conversation_id = $2::text::uuid
  AND ($3::bigint IS NULL OR sequence < $3)
ORDER BY sequence DESC
LIMIT $4
"""

_SENDER = """
SELECT t.conversation_id::text AS conversation_id, c.title
FROM web_conversation_turns AS t
JOIN web_conversations AS c
  ON c.principal_id = t.principal_id AND c.conversation_id = t.conversation_id
WHERE t.principal_id = $1 AND t.answer_run_id = $2::uuid
"""

_TARGET = """
SELECT title FROM web_conversations WHERE principal_id = $1 AND conversation_id = $2::uuid
"""

# Both rows' conversations are locked in one order, so two conversations that write to each other
# at once wait their turn instead of each holding the other's counter.
_LOCK = """
SELECT conversation_id FROM web_conversations
WHERE principal_id = $1 AND conversation_id = ANY($2::uuid[])
ORDER BY conversation_id
FOR UPDATE
"""


def independence_sql(principal: str, conversation: str) -> str:
    """The SQL expression for whether a conversation was begun independent: its newest turn's Run was
    accepted so, and every later turn is too. ``principal`` and ``conversation`` are the column
    expressions that name it."""
    return f"""COALESCE((
        SELECT COALESCE(run.accepted_input_json, run.prepared_input_json) ->> 'independent' = 'true'
        FROM web_conversation_turns AS turn
        JOIN dlightrag_runs AS run
          ON run.owner_id = turn.principal_id AND run.run_id = turn.answer_run_id
        WHERE turn.principal_id = {principal}
          AND turn.conversation_id = {conversation}
        ORDER BY turn.turn_number DESC
        LIMIT 1
    ), FALSE)"""  # noqa: S608 - interpolates only trusted column expressions


# Where a Run's window starts: after the furthest message a Run before it read and finished. A Run
# that failed or was cancelled read nothing for this purpose, so what it was shown is shown again.
_READ_BEFORE = """COALESCE((
    SELECT max(p.messages_read_through)
    FROM web_conversation_turns AS p
    JOIN dlightrag_runs AS pr
      ON pr.owner_id = p.principal_id AND pr.run_id = p.answer_run_id AND pr.status = 'succeeded'
    WHERE p.principal_id = t.principal_id
      AND p.conversation_id = t.conversation_id
      AND p.turn_number < t.turn_number
), 0)"""

# The step a Run woken by a message is at: the furthest step of the wakes it read.
_STEP_OF_RUN = f"""
SELECT COALESCE(max(m.chain_step), 0)
FROM web_conversation_turns AS t
JOIN web_conversation_messages AS m
  ON m.principal_id = t.principal_id
 AND m.conversation_id = t.conversation_id
 AND m.direction = 'received'
 AND m.wake
WHERE t.principal_id = $1 AND t.answer_run_id = $2::uuid
  AND m.sequence <= COALESCE(t.messages_read_through, 0)
  AND m.sequence > {_READ_BEFORE}
"""  # noqa: S608 - interpolates only trusted SQL fragments

_SPENT_THIS_HOUR = """
SELECT count(*) FROM web_conversation_messages
WHERE principal_id = $1 AND direction = 'received' AND wake
  AND created_at > NOW() - INTERVAL '1 hour'
"""

_SPENT_THIS_HOUR_ON = """
SELECT count(*) FROM web_conversation_messages
WHERE principal_id = $1 AND conversation_id = $2::uuid AND direction = 'received' AND wake
  AND created_at > NOW() - INTERVAL '1 hour'
"""

# Waking is granted by counting what the hour has granted, so two sends that count at once would each see
# room that only one of them has: the count is taken under one lock for the owner, held to the commit.
_WAKE_LOCK = (
    "SELECT pg_advisory_xact_lock(hashtextextended('conversation-message-wakes:' || $1, 0))"
)

_TARGET_INDEPENDENT = f"SELECT {independence_sql('$1', '$2::uuid')}"

# The conversation's own counter allocates the sequence, as a command's and a turn's are, so one
# order holds all three, and the bump moves the conversation up the owner's list.
# A wake that arrives starts the conversation's wait (``wake_since``) and sets aside what was known of its turns: what
# the access rules refused of what waited here was judged without it. Only the target's own record (the ``received``
# row) does either; the sender's record of the same message waits for nothing.
_APPEND = """
WITH allocated AS (
    UPDATE web_conversations
    SET content_revision = content_revision + 1, updated_at = NOW(),
        wake_since = CASE
            WHEN $4::text = 'received' AND $9::boolean THEN COALESCE(wake_since, NOW())
            ELSE wake_since END,
        refused_under = CASE WHEN $4::text = 'received' AND $9::boolean THEN NULL ELSE refused_under END,
        refused_run_id = CASE WHEN $4::text = 'received' AND $9::boolean THEN NULL ELSE refused_run_id END
    WHERE principal_id = $1 AND conversation_id = $2::uuid
    RETURNING content_revision
)
INSERT INTO web_conversation_messages (
    message_id, principal_id, conversation_id, sequence, direction,
    other_conversation_id, other_title, sender_run_id, body, wake, chain_step
)
SELECT $3::uuid, $1, $2::uuid, allocated.content_revision, $4, $5::uuid, $6, $7::uuid, $8, $9, $10
FROM allocated
"""

# What a Run reads: the messages that arrived before its turn and after the last Run of the
# conversation that read any. The turn's number comes from the same counter, so this is a fixed set.
_WINDOW_OF_RUN = f"""
FROM web_conversation_turns AS t
JOIN web_conversation_messages AS m
  ON m.principal_id = t.principal_id
 AND m.conversation_id = t.conversation_id
 AND m.direction = 'received'
WHERE t.principal_id = $1 AND t.answer_run_id = $2::uuid
  AND m.sequence < t.turn_number
  AND m.sequence > {_READ_BEFORE}
"""  # noqa: S608 - interpolates only trusted SQL fragments

_RECEIVED_BY_RUN = f"""
SELECT m.message_id::text AS message_id, m.sequence,
       m.other_conversation_id::text AS other_conversation_id, m.other_title, m.body,
       m.created_at, m.wake
{_WINDOW_OF_RUN}
ORDER BY m.sequence
LIMIT $3
"""  # noqa: S608 - interpolates only trusted SQL fragments

_COUNT_RECEIVED_BY_RUN = f"SELECT count(*) {_WINDOW_OF_RUN}"  # noqa: S608

_NOTE_READ = """
UPDATE web_conversation_turns
SET messages_read_through = $3
WHERE principal_id = $1 AND answer_run_id = $2::uuid
"""

# The wakes no turn has been started for: those after the conversation's newest turn, unless the
# conversation was begun independent, which reads no message and is never woken by one.
_PENDING_WAKES = f"""
SELECT m.message_id::text AS message_id
FROM web_conversation_messages AS m
WHERE m.principal_id = $1 AND m.conversation_id = $2::uuid
  AND m.direction = 'received' AND m.wake
  AND m.sequence > COALESCE((
      SELECT max(turn_number) FROM web_conversation_turns
      WHERE principal_id = $1 AND conversation_id = $2::uuid
  ), 0)
  AND NOT {independence_sql("m.principal_id", "m.conversation_id")}
ORDER BY m.sequence
"""  # noqa: S608 - interpolates only trusted SQL fragments

# The Runs that sent the wakes no turn has been started for, so a turn that answers them is accepted no wider
# than the Runs that asked for it. The same wakes ``_PENDING_WAKES`` counts.
_PENDING_WAKE_SENDERS = f"""
SELECT DISTINCT m.sender_run_id::text AS sender_run_id
FROM web_conversation_messages AS m
WHERE m.principal_id = $1 AND m.conversation_id = $2::uuid
  AND m.direction = 'received' AND m.wake
  AND m.sequence > COALESCE((
      SELECT max(turn_number) FROM web_conversation_turns
      WHERE principal_id = $1 AND conversation_id = $2::uuid
  ), 0)
  AND NOT {independence_sql("m.principal_id", "m.conversation_id")}
"""  # noqa: S608 - interpolates only trusted column expressions

# The conversations of one Session that have a wake waiting, the one that waited longest first: a
# Session runs one turn at a time whichever of its conversations (its lanes) the turn belongs to, so
# the end of any Run of it is when a wake for any of them can start.
_PENDING_WAKE_CONVERSATIONS = f"""
SELECT c.conversation_id::text AS conversation_id
FROM web_conversations AS me
JOIN web_conversations AS c
  ON c.principal_id = me.principal_id AND c.agent_session_id = me.agent_session_id
CROSS JOIN LATERAL (
    SELECT min(m.created_at) AS oldest
    FROM web_conversation_messages AS m
    WHERE m.principal_id = c.principal_id AND m.conversation_id = c.conversation_id
      AND m.direction = 'received' AND m.wake
      AND m.sequence > COALESCE((
          SELECT max(t.turn_number) FROM web_conversation_turns AS t
          WHERE t.principal_id = c.principal_id AND t.conversation_id = c.conversation_id
      ), 0)
) AS pending
WHERE me.principal_id = $1 AND me.conversation_id = $2::uuid
  AND pending.oldest IS NOT NULL
  AND NOT {independence_sql("c.principal_id", "c.conversation_id")}
ORDER BY pending.oldest, c.conversation_id
"""  # noqa: S608 - interpolates only trusted SQL fragments


def _canonical(value: str) -> uuid.UUID | None:
    try:
        parsed = uuid.UUID(value)
    except ValueError:
        return None
    return parsed if str(parsed) == value else None


class PGConversationMessages(PostgresOperationRunner):
    """The messages between an owner's conversations, written and read through the owner's key."""

    def __init__(self, *, pool: ConnectionPool | None = None) -> None:
        super().__init__(pool=pool)

    async def append(
        self,
        *,
        owner_id: str,
        run_id: str,
        conversation_id: str,
        text: str,
        wake: bool,
        woken_run: bool,
        limits: MessageLimits,
    ) -> tuple[bool, WakeNote | None, str | None, str]:
        """Keep one message in both conversations' records.

        Returns whether it asks to be woken for after the limits (``wake``), the limit that refused
        a wake it was asked for, the target's title, and the new message's id. Raises
        ``MessageRefused`` where the Run is no turn of a conversation, the target is not one of the
        owner's, the target is the Run's own conversation, or the target was begun independent and
        reads no message. The refusal is decided in the transaction that keeps the message.
        """
        sender_run = _canonical(run_id)
        target = _canonical(conversation_id)
        if not owner_id or sender_run is None or target is None:
            raise MessageRefused("that conversation_id names no conversation of yours")
        message_id = uuid.uuid4()

        async def _operation(conn: Any) -> tuple[bool, WakeNote | None, str | None, str]:
            async with conn.transaction():
                sender = await conn.fetchrow(_SENDER, owner_id, sender_run)
                if sender is None:
                    raise MessageRefused("this Run is not a turn of a conversation, so it has none")
                sender_id = uuid.UUID(str(sender["conversation_id"]))
                if sender_id == target:
                    raise MessageRefused("that is this conversation: write a note or the answer")
                locked = await conn.fetch(_LOCK, owner_id, [sender_id, target])
                if len(locked) != 2:
                    raise MessageRefused("that conversation_id names no conversation of yours")
                if await conn.fetchval(_TARGET_INDEPENDENT, owner_id, target):
                    raise MessageRefused(
                        "that conversation was begun independent of the user's others: it reads no "
                        "message and is never woken by one"
                    )
                title = await conn.fetchval(_TARGET, owner_id, target)
                step = 0
                if woken_run:
                    step = int(await conn.fetchval(_STEP_OF_RUN, owner_id, sender_run))
                note: WakeNote | None = None
                woken = wake
                if wake and step + 1 > limits.chain:
                    woken, note = False, "chain"
                if woken:
                    await conn.execute(_WAKE_LOCK, owner_id)
                    if int(await conn.fetchval(_SPENT_THIS_HOUR_ON, owner_id, target)) >= (
                        limits.per_conversation
                    ):
                        woken, note = False, "conversation_hourly"
                    elif int(await conn.fetchval(_SPENT_THIS_HOUR, owner_id)) >= limits.per_hour:
                        woken, note = False, "hourly"
                sender_title = None if sender["title"] is None else str(sender["title"])
                target_title = None if title is None else str(title)
                await conn.execute(
                    _APPEND, owner_id, target, message_id, "received", sender_id,
                    sender_title, sender_run, text, woken, step + 1,
                )  # fmt: skip
                await conn.execute(
                    _APPEND, owner_id, sender_id, uuid.uuid4(), "sent", target,
                    target_title, sender_run, text, woken, step + 1,
                )  # fmt: skip
                return woken, note, target_title, str(message_id)

        return await self._run_once(_operation)

    async def window(
        self, *, owner_id: str, run_id: str
    ) -> tuple[tuple[ReceivedMessage, ...], int]:
        """The first messages of a Run's window, oldest first, and how many the window holds in all.

        The window is what arrived before the Run's turn and after the last Run of its conversation
        that read any and finished; no more than a block can hold are fetched.
        """
        run = _canonical(run_id)
        if not owner_id or run is None:
            return (), 0

        async def _operation(conn: Any) -> tuple[tuple[ReceivedMessage, ...], int]:
            rows = await conn.fetch(_RECEIVED_BY_RUN, owner_id, run, MAX_SHOWN_MESSAGES)
            total = int(await conn.fetchval(_COUNT_RECEIVED_BY_RUN, owner_id, run))
            return (
                tuple(
                    ReceivedMessage(
                        message_id=str(row["message_id"]),
                        sequence=int(row["sequence"]),
                        from_conversation_id=row["other_conversation_id"],
                        from_title=row["other_title"],
                        text=str(row["body"]),
                        sent_at=row["created_at"],
                        woke=bool(row["wake"]),
                    )
                    for row in rows
                ),
                total,
            )

        return await self._run(_operation)

    async def note_read(self, *, owner_id: str, run_id: str, through: int) -> None:
        """Note, on the Run's own turn, the furthest message it took into its context.

        The Run's conversation is the only one written, the value is the same whenever the Run asks,
        and a Run that does not finish does not count when the next one looks.
        """
        run = _canonical(run_id)
        if not owner_id or run is None:
            return

        async def _operation(conn: Any) -> None:
            await conn.execute(_NOTE_READ, owner_id, run, through)

        await self._run_once(_operation)

    async def pending_wakes(self, *, owner_id: str, conversation_id: str) -> tuple[str, ...]:
        """The ids of the wake messages no turn of the conversation was started after, oldest first;
        none for a conversation begun independent."""
        target = _canonical(conversation_id)
        if not owner_id or target is None:
            return ()

        async def _operation(conn: Any) -> tuple[str, ...]:
            rows = await conn.fetch(_PENDING_WAKES, owner_id, target)
            return tuple(str(row["message_id"]) for row in rows)

        return await self._run(_operation)

    async def pending_wake_senders(self, *, owner_id: str, conversation_id: str) -> tuple[str, ...]:
        """The ids of the Runs that sent the wakes ``pending_wakes`` names, each once."""
        target = _canonical(conversation_id)
        if not owner_id or target is None:
            return ()

        async def _operation(conn: Any) -> tuple[str, ...]:
            rows = await conn.fetch(_PENDING_WAKE_SENDERS, owner_id, target)
            return tuple(str(row["sender_run_id"]) for row in rows if row["sender_run_id"])

        return await self._run(_operation)

    async def pending_wake_conversations(
        self, *, owner_id: str, conversation_id: str
    ) -> tuple[str, ...]:
        """The conversations of the same Session as this one (itself too) that have a wake waiting,
        the one that waited longest first."""
        known = _canonical(conversation_id)
        if not owner_id or known is None:
            return ()

        async def _operation(conn: Any) -> tuple[str, ...]:
            rows = await conn.fetch(_PENDING_WAKE_CONVERSATIONS, owner_id, known)
            return tuple(str(row["conversation_id"]) for row in rows)

        return await self._run(_operation)


__all__ = [
    "CREATE_MESSAGES",
    "CREATE_MESSAGE_INDEXES",
    "MESSAGES_PAGE",
    "MESSAGES_REQUIREMENT",
    "PGConversationMessages",
    "independence_sql",
]
