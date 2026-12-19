# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Messages between an owner's conversations, against PostgreSQL (ADR 0019).

The rows are the ones the Web writes (a conversation, its turns, the shared counter) and the ones a
message adds beside them: two for each message, one in each record. What a Run reads is what arrived
since a Run of its conversation last read some and finished, an owner's own conversations are all it
reaches, a conversation begun independent takes none, and the limits on waking a conversation are held
where the rows are, under concurrency too.
"""

from __future__ import annotations

import asyncio
import re
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import asyncpg
import pytest

from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
from dlightrag.adapters.postgres.web.conversation_messages import PGConversationMessages
from dlightrag.adapters.postgres.web.owner_conversations import PGOwnerConversations
from dlightrag.adapters.postgres.web.web_conversations import PGWebConversationStore
from dlightrag.agent_modules.conversations.messages import (
    MAX_BLOCK_CHARS,
    MAX_SHOWN_MESSAGES,
    MessageLimits,
    MessageRefused,
    render_received,
)
from dlightrag.application.answer.records.envelope import accepted_input_envelope
from dlightrag.application.answer.service.observation import AnswerObservation
from dlightrag.application.web_conversations.messages import AgentConversationMessages
from dlightrag.application.web_conversations.models import (
    ConversationHistoryPageRequest,
)
from dlightrag.application.web_conversations.transcript import OwnerConversationRecords
from dlightrag.engine.agent.skill_protection import ProtectedTextIndex, ReaderView
from dlightrag.engine.runtime.records import (
    PreparedRunEnvelope,
    RunAccessScope,
    run_request_fingerprint,
)
from tests.support.conversations import NoArtifacts
from tests.support.pg import PG_CONN_KWARGS, drop_database, skip_without_postgres

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

OWNER = "principal-alpha"
OTHER = "principal-beta"
ROOMY = MessageLimits(chain=20, per_hour=100, per_conversation=100)
READER = ReaderView(mask=ProtectedTextIndex.empty().mask, index=ProtectedTextIndex.empty())


@pytest.fixture
async def pool() -> AsyncIterator[Any]:
    await skip_without_postgres()
    name = f"dlightrag_convmsg_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(**PG_CONN_KWARGS)
    try:
        await admin.execute(f'CREATE DATABASE "{name}"')
    finally:
        await admin.close()
    created = await asyncpg.create_pool(
        **{**PG_CONN_KWARGS, "database": name}, min_size=1, max_size=8
    )
    try:
        yield created
    finally:
        await created.close()
        await drop_database(name)


@pytest.fixture
async def store(pool: Any) -> PGWebConversationStore:
    runs = PGRunStore(pool=pool)
    await runs.initialize()
    created = PGWebConversationStore(pool=pool, run_store=runs)
    await created.initialize()
    return created


async def conversation(store: PGWebConversationStore, owner: str, title: str) -> str:
    row = await store.create_conversation(owner)
    conversation_id = str(row["conversation_id"])
    await store.rename_conversation(owner, conversation_id, title=title)
    return conversation_id


async def turn(
    store: PGWebConversationStore,
    pool: Any,
    owner: str,
    conversation_id: str,
    query: str,
    *,
    independent: bool = False,
) -> str:
    """One more turn of the conversation, taking the next number of its counter; its Run's id."""
    request: dict[str, Any] = {
        "query": query,
        "workspaces": ["alpha"],
        "history": [],
        "agent_session_id": conversation_id,
        "agent_lane_id": "main",
        **({"independent": True} if independent else {}),
    }
    submission_id = str(uuid.uuid4())
    created = await store.create_answer_turn(
        principal_id=owner,
        conversation_id=conversation_id,
        submission_id=submission_id,
        envelope=PreparedRunEnvelope(
            run_kind="answer",
            lane="query",
            submitted_by=owner,
            access_scope=RunAccessScope(kind="owner", scope_id=owner),
            submission_key=submission_id,
            request_fingerprint=run_request_fingerprint(request),
            payload=request,
            accepted_input=accepted_input_envelope(request),
            retention_seconds=365 * 24 * 60 * 60,
        ),
        run_id=str(uuid.uuid7()),
        title_hint=None,
    )
    assert created is not None
    async with pool.acquire() as conn:  # the Run is over, so the Session is at rest
        await conn.execute("UPDATE dlightrag_session_work_heads SET active_run_id = NULL")
    return created.turn.run.run_id


async def finish(pool: Any, run_id: str) -> None:
    """The Run ends well: what it read counts for the Runs after it."""
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_runs SET status = 'succeeded', prepared_input_json = NULL,"
            " finished_at = now(), result_json = '{}'::jsonb WHERE run_id = $1::uuid",
            run_id,
        )


async def fail(pool: Any, run_id: str) -> None:
    """The Run ends badly: nothing it read counts."""
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_runs SET status = 'failed', prepared_input_json = NULL,"
            " finished_at = now(), error_kind = 'execution_failed', error_message = 'failed'"
            " WHERE run_id = $1::uuid",
            run_id,
        )


def taking(pool: Any, store: PGWebConversationStore) -> AgentConversationMessages:
    """What a Run takes its messages through, over the real store and the masked view."""
    return AgentConversationMessages(store=PGConversationMessages(pool=pool), reader=lambda: READER)


async def rows(pool: Any, owner: str = OWNER) -> list[Any]:
    async with pool.acquire() as conn:
        return list(
            await conn.fetch(
                "SELECT * FROM web_conversation_messages WHERE principal_id = $1"
                " ORDER BY created_at, direction",
                owner,
            )
        )


async def test_a_message_is_kept_in_both_records_on_the_counter_turns_share(
    pool: Any, store: PGWebConversationStore
) -> None:
    sender = await conversation(store, OWNER, "Gold research")
    target = await conversation(store, OWNER, "Scheduled check")
    sender_run = await turn(store, pool, OWNER, sender, "research gold")
    first_target_run = await turn(store, pool, OWNER, target, "check at nine")
    messages = PGConversationMessages(pool=pool)

    woken, note, title, message_id = await messages.append(
        owner_id=OWNER, run_id=sender_run, conversation_id=target, text="Sealed.\nSee previous/case.json.",
        wake=False, woken_run=False, limits=ROOMY,
    )  # fmt: skip

    assert (woken, note, title) == (False, None, "Scheduled check")
    received, sent = sorted(await rows(pool), key=lambda row: row["direction"] == "sent")
    assert (received["conversation_id"], received["other_conversation_id"]) == (
        uuid.UUID(target),
        uuid.UUID(sender),
    )
    assert (sent["conversation_id"], sent["other_conversation_id"]) == (
        uuid.UUID(sender),
        uuid.UUID(target),
    )
    assert received["other_title"] == "Gold research" and sent["other_title"] == "Scheduled check"
    assert str(received["message_id"]) == message_id
    assert received["body"] == sent["body"] == "Sealed.\nSee previous/case.json."
    assert (received["wake"], received["chain_step"]) == (False, 1)
    # Its place in the target's record is after the turn that was there, from the one counter.
    page = await store.history_page(OWNER, target, page=ConversationHistoryPageRequest(limit=10))
    assert page is not None
    assert [turn_.run.run_id for turn_ in page.turns] == [first_target_run]
    (shown,) = page.messages
    assert (shown.direction, shown.other_title, shown.text, shown.wake) == (
        "received", "Gold research", "Sealed.\nSee previous/case.json.", False,
    )  # fmt: skip
    assert shown.sequence > page.turns[0].turn_number
    sender_page = await store.history_page(
        OWNER, sender, page=ConversationHistoryPageRequest(limit=10)
    )
    assert sender_page is not None and [m.direction for m in sender_page.messages] == ["sent"]
    # No Run was started for it, and the target's turns are the ones it had.
    assert len(page.turns) == 1


async def test_a_run_reads_what_arrived_since_a_run_last_read_some_and_finished(
    pool: Any, store: PGWebConversationStore
) -> None:
    sender = await conversation(store, OWNER, "Sender")
    target = await conversation(store, OWNER, "Target")
    sender_run = await turn(store, pool, OWNER, sender, "go")
    messages = PGConversationMessages(pool=pool)
    taker = taking(pool, store)

    async def say(text: str) -> None:
        await messages.append(
            owner_id=OWNER, run_id=sender_run, conversation_id=target, text=text,
            wake=False, woken_run=False, limits=ROOMY,
        )  # fmt: skip

    async def taken(run_id: str) -> list[str]:
        return [m.text for m in (await taker.take(owner_id=OWNER, run_id=run_id)).messages]

    early = await turn(store, pool, OWNER, target, "before")
    await say("first")
    await say("second")
    later = await turn(store, pool, OWNER, target, "after")
    assert await taken(early) == []
    # It is the same whenever it is asked, and a Run that has not finished is no one's lower bound.
    assert await taken(later) == ["first", "second"]
    assert await taken(later) == ["first", "second"]
    await say("third")
    after_later = await turn(store, pool, OWNER, target, "after that")
    assert await taken(after_later) == ["first", "second", "third"]
    # The Run that read them did not finish: what it was shown is shown again.
    await fail(pool, later)
    await finish(pool, early)
    still = await turn(store, pool, OWNER, target, "still unread")
    assert await taken(still) == ["first", "second", "third"]
    # Once a Run that read them finishes, the next one reads only what is newer.
    await finish(pool, still)
    await say("fourth")
    last = await turn(store, pool, OWNER, target, "last")
    assert await taken(last) == ["fourth"]
    assert await taken(sender_run) == []
    # What the sender kept of its own sends is a record, not a message to it: its next turn reads none.
    sender_again = await turn(store, pool, OWNER, sender, "again")
    assert await taken(sender_again) == []
    other_owner = await taker.take(owner_id=OTHER, run_id=last)
    assert other_owner.messages == ()
    # Only the Run's own turn is written: the sender's conversation and the message rows are as they were.
    async with pool.acquire() as conn:
        noted = {
            str(row["answer_run_id"]): row["messages_read_through"]
            for row in await conn.fetch(
                "SELECT answer_run_id, messages_read_through FROM web_conversation_turns"
            )
        }
    assert noted[sender_run] is None and noted[early] is None
    assert noted[last] is not None and noted[still] is not None


async def test_a_block_takes_the_oldest_and_what_does_not_fit_waits_for_the_next_run(
    pool: Any, store: PGWebConversationStore
) -> None:
    sender = await conversation(store, OWNER, "Sender")
    target = await conversation(store, OWNER, "Target")
    sender_run = await turn(store, pool, OWNER, sender, "go")
    messages = PGConversationMessages(pool=pool)
    for number in range(MAX_SHOWN_MESSAGES + 5):
        await messages.append(
            owner_id=OWNER, run_id=sender_run, conversation_id=target,
            text=f"m{number:02d}", wake=False, woken_run=False, limits=ROOMY,
        )  # fmt: skip
    taker = taking(pool, store)

    first = await turn(store, pool, OWNER, target, "first")
    batch = await taker.take(owner_id=OWNER, run_id=first)

    assert [m.text for m in batch.messages] == [f"m{n:02d}" for n in range(MAX_SHOWN_MESSAGES)]
    assert batch.waiting == 5
    await finish(pool, first)
    second = await turn(store, pool, OWNER, target, "second")
    rest = await taker.take(owner_id=OWNER, run_id=second)
    assert [m.text for m in rest.messages] == [f"m{n:02d}" for n in range(MAX_SHOWN_MESSAGES, 25)]
    assert rest.waiting == 0
    # Big messages: the block holds what a bound allows, the first always, the rest wait.
    big_sender = await turn(store, pool, OWNER, sender, "again")
    await finish(pool, second)
    for number in range(6):
        await messages.append(
            owner_id=OWNER, run_id=big_sender, conversation_id=target, text=f"{number}" + "y" * 15_000,
            wake=False, woken_run=False, limits=ROOMY,
        )  # fmt: skip
    third = await turn(store, pool, OWNER, target, "third")
    heavy = await taker.take(owner_id=OWNER, run_id=third)
    assert 1 <= len(heavy.messages) < 6
    assert heavy.waiting == 6 - len(heavy.messages)
    assert len(render_received(heavy.messages, waiting=heavy.waiting)) <= MAX_BLOCK_CHARS


async def test_only_the_owners_own_other_conversation_can_be_written_to(
    pool: Any, store: PGWebConversationStore
) -> None:
    mine = await conversation(store, OWNER, "Mine")
    other_mine = await conversation(store, OWNER, "Also mine")
    theirs = await conversation(store, OTHER, "Theirs")
    run = await turn(store, pool, OWNER, mine, "go")
    messages = PGConversationMessages(pool=pool)

    async def attempt(target: str, owner: str = OWNER, run_id: str = run) -> str:
        with pytest.raises(MessageRefused) as refused:
            await messages.append(
                owner_id=owner, run_id=run_id, conversation_id=target, text="hi",
                wake=True, woken_run=False, limits=ROOMY,
            )  # fmt: skip
        return str(refused.value)

    answers = {
        await attempt(theirs),
        await attempt(str(uuid.uuid4())),
        await attempt("not-a-uuid"),
        await attempt(other_mine.upper()),
    }
    assert answers == {"that conversation_id names no conversation of yours"}
    assert "this conversation" in await attempt(mine)
    # A Run of another owner's names nothing of mine, and a Run that is no turn has no conversation.
    assert (
        await attempt(other_mine, owner=OTHER)
        == "this Run is not a turn of a conversation, so it has none"
    )
    assert (
        await attempt(other_mine, run_id=str(uuid.uuid4()))
        == "this Run is not a turn of a conversation, so it has none"
    )
    assert await rows(pool) == [] and await rows(pool, OTHER) == []


async def test_a_chain_of_wakes_goes_on_to_its_limit_then_only_delivers_and_a_person_starts_it_over(
    pool: Any, store: PGWebConversationStore
) -> None:
    a = await conversation(store, OWNER, "A")
    b = await conversation(store, OWNER, "B")
    messages = PGConversationMessages(pool=pool)
    taker = taking(pool, store)
    limits = MessageLimits(chain=3, per_hour=100, per_conversation=100)
    human_run = await turn(store, pool, OWNER, a, "ask B to check")

    async def wake(from_run: str, to: str, *, woken_run: bool) -> tuple[bool, str | None, int]:
        woken, note, _title, _id = await messages.append(
            owner_id=OWNER, run_id=from_run, conversation_id=to, text="status",
            wake=True, woken_run=woken_run, limits=limits,
        )  # fmt: skip
        newest = (await rows(pool))[-2]
        return woken, note, int(newest["chain_step"])

    async def woken_turn(conversation_id: str, query: str) -> str:
        """The turn a wake started: it takes in the messages, which is what puts it a step along."""
        run = await turn(store, pool, OWNER, conversation_id, query)
        await taker.take(owner_id=OWNER, run_id=run)
        return run

    # A's turn (a person's) wakes B: step 1. B's woken turn reports back and wakes A: step 2. A's
    # woken turn answers and wakes B: step 3. The fourth is past the limit: delivered, not woken.
    assert await wake(human_run, b, woken_run=False) == (True, None, 1)
    b_run = await woken_turn(b, "woken by A")
    assert await wake(b_run, a, woken_run=True) == (True, None, 2)
    a_run = await woken_turn(a, "woken by B")
    assert await wake(a_run, b, woken_run=True) == (True, None, 3)
    b_run_again = await woken_turn(b, "woken by A again")
    assert await wake(b_run_again, a, woken_run=True) == (False, "chain", 4)
    # Only delivered: it is in A's record for its next turn, which nothing starts.
    assert await messages.pending_wakes(owner_id=OWNER, conversation_id=a) == ()
    # A person speaks in A: their turn takes in what waited, as no step, so what it sends is step 1 again.
    a_human_again = await turn(store, pool, OWNER, a, "the user says hello")
    assert await wake(a_human_again, b, woken_run=False) == (True, None, 1)
    # A message that only waits is no part of any chain and is never held to the limit.
    await messages.append(
        owner_id=OWNER, run_id=b_run_again, conversation_id=a, text="fyi",
        wake=False, woken_run=True, limits=MessageLimits(chain=1, per_hour=1, per_conversation=1),
    )  # fmt: skip


async def test_a_wake_is_held_to_an_hourly_limit_for_the_owner_and_one_for_the_conversation(
    pool: Any, store: PGWebConversationStore
) -> None:
    a = await conversation(store, OWNER, "A")
    b = await conversation(store, OWNER, "B")
    c = await conversation(store, OWNER, "C")
    theirs_a = await conversation(store, OTHER, "Their A")
    theirs_b = await conversation(store, OTHER, "Their B")
    run = await turn(store, pool, OWNER, a, "go")
    their_run = await turn(store, pool, OTHER, theirs_a, "go")
    messages = PGConversationMessages(pool=pool)
    limits = MessageLimits(chain=20, per_hour=3, per_conversation=2)

    async def wake(
        target: str, *, owner: str = OWNER, run_id: str = run
    ) -> tuple[bool, str | None]:
        woken, note, _title, _id = await messages.append(
            owner_id=owner, run_id=run_id, conversation_id=target, text="x",
            wake=True, woken_run=False, limits=limits,
        )  # fmt: skip
        return woken, note

    assert await wake(b) == (True, None)
    assert await wake(b) == (True, None)
    # B has been woken as often this hour as is allowed, and C and the rest of the owner's hour are not touched.
    assert await wake(b) == (False, "conversation_hourly")
    assert await wake(c) == (True, None)
    assert await wake(c) == (False, "hourly")
    # The counts are the owner's and the conversation's: another owner has their own, and a message
    # that only waits is not counted at all.
    assert await wake(theirs_b, owner=OTHER, run_id=their_run) == (True, None)
    await messages.append(
        owner_id=OWNER, run_id=run, conversation_id=c, text="quiet",
        wake=False, woken_run=False, limits=limits,
    )  # fmt: skip
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE web_conversation_messages SET created_at = NOW() - INTERVAL '2 hours'"
            " WHERE principal_id = $1",
            OWNER,
        )
    assert await wake(b) == (True, None)


async def test_the_hourly_limits_hold_when_senders_between_disjoint_pairs_wake_at_once(
    pool: Any, store: PGWebConversationStore
) -> None:
    pairs: list[tuple[str, str]] = []
    for index in range(8):
        sender = await conversation(store, OWNER, f"S{index}")
        target = await conversation(store, OWNER, f"T{index}")
        pairs.append((await turn(store, pool, OWNER, sender, "go"), target))
    shared_target = await conversation(store, OWNER, "Shared")
    senders = [(run, shared_target) for run, _target in pairs[:4]]
    messages = PGConversationMessages(pool=pool)

    async def wake(run: str, target: str, limits: MessageLimits) -> bool:
        woken, _note, _title, _id = await messages.append(
            owner_id=OWNER, run_id=run, conversation_id=target, text="x",
            wake=True, woken_run=False, limits=limits,
        )  # fmt: skip
        return woken

    # Eight sends at once, each between its own pair of conversations: the owner's hour holds three.
    owner_wide = MessageLimits(chain=20, per_hour=3, per_conversation=100)
    granted = await asyncio.gather(*(wake(run, target, owner_wide) for run, target in pairs))
    assert sum(granted) == 3
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE web_conversation_messages SET created_at = NOW() - INTERVAL '2 hours'"
        )
    # Four sends at once to one conversation: it takes two an hour, however many owners' hour is left.
    one_target = MessageLimits(chain=20, per_hour=100, per_conversation=2)
    granted = await asyncio.gather(*(wake(run, target, one_target) for run, target in senders))
    assert sum(granted) == 2


async def test_a_conversation_begun_independent_takes_no_message_and_is_never_woken(
    pool: Any, store: PGWebConversationStore
) -> None:
    sender = await conversation(store, OWNER, "Sender")
    alone = await conversation(store, OWNER, "On its own")
    sender_run = await turn(store, pool, OWNER, sender, "go")
    await turn(store, pool, OWNER, alone, "on my own", independent=True)
    messages = PGConversationMessages(pool=pool)

    for wake in (False, True):
        with pytest.raises(MessageRefused) as refused:
            await messages.append(
                owner_id=OWNER, run_id=sender_run, conversation_id=alone, text="please do X",
                wake=wake, woken_run=False, limits=ROOMY,
            )  # fmt: skip
        assert "independent" in str(refused.value) and "reads no message" in str(refused.value)
    assert await rows(pool) == []
    assert await messages.pending_wakes(owner_id=OWNER, conversation_id=alone) == ()
    # A message sent before it began that way is not woken for either: the conversation reads none.
    early = await conversation(store, OWNER, "Early")
    await messages.append(
        owner_id=OWNER, run_id=sender_run, conversation_id=early, text="hi",
        wake=True, woken_run=False, limits=ROOMY,
    )  # fmt: skip
    assert len(await messages.pending_wakes(owner_id=OWNER, conversation_id=early)) == 1
    await turn(store, pool, OWNER, early, "now on my own", independent=True)
    assert await messages.pending_wakes(owner_id=OWNER, conversation_id=early) == ()
    # What a Run of an independent conversation takes in is nothing, and a conversation that was
    # not begun that way is unaffected by the others being so.
    assert (
        await taking(pool, store).take(
            owner_id=OWNER, run_id=await turn(store, pool, OWNER, sender, "again")
        )
    ).messages == ()


async def test_a_wake_no_turn_was_started_after_is_pending_and_a_turn_takes_it(
    pool: Any, store: PGWebConversationStore
) -> None:
    a = await conversation(store, OWNER, "Sender title")
    b = await conversation(store, OWNER, "B")
    run = await turn(store, pool, OWNER, a, "go")
    await turn(store, pool, OWNER, b, "first")
    messages = PGConversationMessages(pool=pool)
    for wake in (False, True, True):
        await messages.append(
            owner_id=OWNER, run_id=run, conversation_id=b, text="m",
            wake=wake, woken_run=False, limits=ROOMY,
        )  # fmt: skip

    pending = await messages.pending_wakes(owner_id=OWNER, conversation_id=b)
    assert len(pending) == 2 and all(re.fullmatch(r"[0-9a-f-]{36}", item) for item in pending)
    assert await messages.pending_wakes(owner_id=OTHER, conversation_id=b) == ()
    assert await messages.pending_wakes(owner_id=OWNER, conversation_id="nonsense") == ()

    await turn(store, pool, OWNER, b, "a person typed in the meantime")

    assert await messages.pending_wakes(owner_id=OWNER, conversation_id=b) == ()


async def test_a_wake_waiting_in_a_fork_is_found_from_any_conversation_of_its_session(
    pool: Any, store: PGWebConversationStore
) -> None:
    parent = await conversation(store, OWNER, "Parent")
    fork = await conversation(store, OWNER, "Fork")
    sibling = await conversation(store, OWNER, "Sibling")
    elsewhere = await conversation(store, OWNER, "Elsewhere")
    theirs = await conversation(store, OTHER, "Theirs")
    their_sender = await conversation(store, OTHER, "Their sender")
    run = await turn(store, pool, OWNER, parent, "go")
    their_run = await turn(store, pool, OTHER, their_sender, "go")
    # A fork is a conversation of its own on a lane of its parent's Session.
    async with pool.acquire() as conn:
        session = await conn.fetchval(
            "SELECT agent_session_id FROM web_conversations WHERE conversation_id = $1::uuid",
            parent,
        )
        for lane, other in (("fork-a", fork), ("fork-b", sibling)):
            await conn.execute(
                "UPDATE web_conversations SET agent_session_id = $1, agent_lane_id = $2"
                " WHERE conversation_id = $3::uuid",
                session, lane, other,
            )  # fmt: skip
        # Another owner who happens to hold the same Session id is not of this Session.
        await conn.execute(
            "UPDATE web_conversations SET agent_session_id = $1 WHERE conversation_id = $2::uuid",
            session, theirs,
        )  # fmt: skip
    messages = PGConversationMessages(pool=pool)
    for target in (sibling, fork, elsewhere):
        await messages.append(
            owner_id=OWNER, run_id=run, conversation_id=target, text="x",
            wake=True, woken_run=False, limits=ROOMY,
        )  # fmt: skip
    await messages.append(
        owner_id=OTHER, run_id=their_run, conversation_id=theirs, text="x",
        wake=True, woken_run=False, limits=ROOMY,
    )  # fmt: skip

    for settled in (parent, fork, sibling):
        # Oldest first, and the Session's own conversations only: not another Session's, not another owner's.
        assert await messages.pending_wake_conversations(
            owner_id=OWNER, conversation_id=settled
        ) == (sibling, fork)
    assert await messages.pending_wake_conversations(owner_id=OWNER, conversation_id=elsewhere) == (
        elsewhere,
    )
    assert (
        await messages.pending_wake_conversations(owner_id=OWNER, conversation_id="nonsense") == ()
    )


async def test_both_records_read_the_message_through_the_reader_view_in_their_transcripts(
    pool: Any, store: PGWebConversationStore
) -> None:
    sender = await conversation(store, OWNER, "Gold research")
    target = await conversation(store, OWNER, "Scheduled check")
    run = await turn(store, pool, OWNER, sender, "research gold")
    messages = PGConversationMessages(pool=pool)
    await messages.append(
        owner_id=OWNER, run_id=run, conversation_id=target, text="The case is sealed.\nCopy it.",
        wake=True, woken_run=False, limits=ROOMY,
    )  # fmt: skip
    records = OwnerConversationRecords(
        directory=PGOwnerConversations(pool=pool),
        store=store,
        artifacts=NoArtifacts(),
        activity=AnswerObservation(
            store=PGRunStore(pool=pool), child_roster_cursor_secret=b"conversation-messages-test"
        ),
        reader=lambda: READER,
    )

    into = await records.transcript(owner_id=OWNER, conversation_id=target)
    out_of = await records.transcript(owner_id=OWNER, conversation_id=sender)

    assert into is not None and out_of is not None
    assert re.search(r"^## Message \d+ - ", into, re.MULTILINE)
    assert re.search(r"^## Message \d+ - ", out_of, re.MULTILINE)
    assert (
        'From the conversation "Gold research" (it asked for a turn here):\n\n'
        "> The case is sealed.\n> Copy it." in into
    )
    assert (
        'To the conversation "Scheduled check" (asked it to start a turn):\n\n> The case is sealed.'
        in out_of
    )
    assert await records.transcript(owner_id=OTHER, conversation_id=target) is None


async def test_a_deleted_conversation_takes_its_messages_and_leaves_the_other_ends_alone(
    pool: Any, store: PGWebConversationStore
) -> None:
    a = await conversation(store, OWNER, "A")
    b = await conversation(store, OWNER, "B")
    run = await turn(store, pool, OWNER, a, "go")
    messages = PGConversationMessages(pool=pool)
    await messages.append(
        owner_id=OWNER, run_id=run, conversation_id=b, text="hi",
        wake=False, woken_run=False, limits=ROOMY,
    )  # fmt: skip

    await store.delete_conversation(OWNER, b)

    left = await rows(pool)
    assert [(row["direction"], row["conversation_id"]) for row in left] == [("sent", uuid.UUID(a))]
    page = await store.history_page(OWNER, a, page=ConversationHistoryPageRequest(limit=10))
    assert page is not None and [m.other_title for m in page.messages] == ["B"]


async def test_an_owners_messages_are_exported_and_erased_with_them_and_no_other_owners(
    pool: Any, store: PGWebConversationStore, tmp_path: Path
) -> None:
    from dlightrag.adapters.postgres.owner_data import erase_owner, export_owner
    from tests.integration.test_owner_data_pg import independent_residue

    messages = PGConversationMessages(pool=pool)
    for owner in (OWNER, OTHER):
        a = await conversation(store, owner, f"A of {owner}")
        b = await conversation(store, owner, f"B of {owner}")
        run = await turn(store, pool, owner, a, "qa")
        await turn(store, pool, owner, b, "qb")
        await messages.append(
            owner_id=owner, run_id=run, conversation_id=b, text=f"secret message of {owner}",
            wake=False, woken_run=False, limits=ROOMY,
        )  # fmt: skip
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_runs SET status = 'succeeded', finished_at = now(),"
            ' prepared_input_json = NULL, result_json = \'{"answer": "x"}\'::jsonb'
        )
        exported = await export_owner(
            conn,
            owner_id=OWNER,
            out_dir=tmp_path / "package",
            owner_skills_root=tmp_path / "skills",
        )
        text = (exported.path / "web_conversation_messages.jsonl").read_text()

        assert exported.rows["web_conversation_messages"] == 2
        assert f"secret message of {OWNER}" in text and f"secret message of {OTHER}" not in text

        erased = await erase_owner(
            conn,
            owner_id=OWNER,
            telemetry=None,
            workspace_root=None,
            owner_skills_root=tmp_path / "skills",
            keep_corpora=True,
            line="b2c",
            region="eu",
        )

        # The rows go with their conversations, which the erase deletes before it counts these.
        assert erased.deleted["web_conversations"] == 2
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM web_conversation_messages WHERE principal_id = $1", OWNER
            )
            == 0
        )
        assert await independent_residue(conn, OWNER) == {}
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM web_conversation_messages WHERE principal_id = $1", OTHER
            )
            == 2
        )


async def test_a_message_that_only_waits_is_no_step_of_a_chain_when_a_run_reads_it(
    pool: Any, store: PGWebConversationStore
) -> None:
    a = await conversation(store, OWNER, "A")
    b = await conversation(store, OWNER, "B")
    a_run = await turn(store, pool, OWNER, a, "go")
    messages = PGConversationMessages(pool=pool)
    taker = taking(pool, store)
    limits = MessageLimits(chain=3, per_hour=100, per_conversation=100)

    async def step_of_what_b_sends_after(*, wake_in: bool) -> int:
        await messages.append(
            owner_id=OWNER, run_id=a_run, conversation_id=b, text="fyi",
            wake=wake_in, woken_run=False, limits=limits,
        )  # fmt: skip
        b_run = await turn(store, pool, OWNER, b, "reads and answers")
        await taker.take(owner_id=OWNER, run_id=b_run)
        await messages.append(
            owner_id=OWNER, run_id=b_run, conversation_id=a, text="status",
            wake=True, woken_run=True, limits=limits,
        )  # fmt: skip
        newest = [row for row in await rows(pool) if row["direction"] == "received"][-1]
        await finish(pool, b_run)
        return int(newest["chain_step"])

    # What B read only waited: the Run that read it is nobody's step, and what it sends is a first.
    assert await step_of_what_b_sends_after(wake_in=False) == 1
    # What B read was a wake: it is the step after, and what it sends goes on from there.
    assert await step_of_what_b_sends_after(wake_in=True) == 2


async def test_the_history_of_a_conversation_pages_its_turns_commands_and_messages_as_one_stream(
    pool: Any, store: PGWebConversationStore
) -> None:
    sender = await conversation(store, OWNER, "Sender")
    target = await conversation(store, OWNER, "Target")
    sender_run = await turn(store, pool, OWNER, sender, "go")
    messages = PGConversationMessages(pool=pool)
    for number in range(7):
        await turn(store, pool, OWNER, target, f"turn {number}")
        for note in range(3):
            await messages.append(
                owner_id=OWNER, run_id=sender_run, conversation_id=target,
                text=f"message {number}.{note}", wake=False, woken_run=False, limits=ROOMY,
            )  # fmt: skip

    seen: list[tuple[str, int]] = []
    cursor = None
    pages = 0
    while True:
        page = await store.history_page(
            OWNER, target, page=ConversationHistoryPageRequest(limit=5, cursor=cursor)
        )
        assert page is not None
        pages += 1
        rows = [
            *[("turn", t.turn_number) for t in page.turns],
            *[("command", c.sequence) for c in page.commands],
            *[("message", m.sequence) for m in page.messages],
        ]
        # A message counts in the size of a page like a turn does.
        assert len(rows) <= 5
        seen = sorted(rows, key=lambda row: row[1]) + seen
        if page.next_cursor is None:
            break
        cursor = page.next_cursor

    assert pages == 6  # twenty-eight rows, five to a page
    assert [kind for kind, _ in seen].count("turn") == 7
    assert [kind for kind, _ in seen].count("message") == 21
    ordered = [sequence for _, sequence in seen]
    assert ordered == sorted(ordered) and len(set(ordered)) == len(ordered) == 28


async def test_a_conversation_that_holds_only_messages_is_not_swept_as_empty(
    pool: Any, store: PGWebConversationStore
) -> None:
    sender = await conversation(store, OWNER, "Sender")
    only_messages = await conversation(store, OWNER, "Only messages")
    nothing = await conversation(store, OWNER, "Nothing")
    run = await turn(store, pool, OWNER, sender, "go")
    await PGConversationMessages(pool=pool).append(
        owner_id=OWNER, run_id=run, conversation_id=only_messages, text="a handoff",
        wake=False, woken_run=False, limits=ROOMY,
    )  # fmt: skip

    swept = await store.prune_empty_conversations()

    assert swept.conversations == 1
    async with pool.acquire() as conn:
        left = {
            str(row["conversation_id"])
            for row in await conn.fetch("SELECT conversation_id FROM web_conversations")
        }
    assert left == {sender, only_messages} and nothing not in left
