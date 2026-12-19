# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Run nobody submits is accepted under the policy values of the Run it continues, over PostgreSQL (ADR 0042).

The rules here tighten a group's effort ceiling, its limit of working Answers and its sandbox egress. A person's
Run is accepted under them and settles; what nobody submits afterwards (a message the reader queued, a goal's
next round, a turn a message woke at once or after the Session freed) is then accepted through the real path,
and what is read back is the accepted input, which is all a Run keeps once it is over. A rule written after the
person's Run changes the next person's Run, and none that continues the first.

A limit of working Answers holds such a turn back, and it starts once a place is free: when the Run that held
the place settles (whichever conversation it was in), and, where no process observed that, in the recovery sweep.
"""

from __future__ import annotations

import datetime
import json
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import asyncpg
import pytest

from dlightrag.adapters.postgres.answer.goals import PGAnswerGoalStore
from dlightrag.adapters.postgres.answer.session_repository import ensure_agent_session
from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
from dlightrag.adapters.postgres.web.conversation_messages import PGConversationMessages
from dlightrag.adapters.postgres.web.web_conversations import PGWebConversationStore
from dlightrag.agent_modules.conversations.messages import MessageLimits
from dlightrag.agent_modules.goals.goal import GoalPhase
from dlightrag.agent_modules.goals.goal_service import (
    ACCESS_LOST_REASON,
    STANDING_EXPIRED_REASON,
    GoalService,
)
from dlightrag.application.access.control import (
    AccessAction,
    AccessRule,
    AccessSettings,
    access_control_from_settings,
)
from dlightrag.application.access.principal import UserContext, owner_id_from_user
from dlightrag.application.access.standing import STANDING
from dlightrag.application.answer.accepted_policies import AcceptedPolicies
from dlightrag.application.answer.continuation.queued_turns import QueuedTurnDriver
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.policies.service import (
    ACTIVE_ANSWER_RUNS,
    AGENT_EFFORT_CEILING,
    SANDBOX_EGRESS,
    RuntimePolicies,
)
from dlightrag.application.web_conversations.models import ConversationHistoryPageRequest
from dlightrag.application.web_conversations.service import (
    WebAnswerSubmission,
    WebConversationService,
)
from dlightrag.engine.runtime.coordinator import SettledRun
from tests.integration.test_independent_acceptance_pg import build
from tests.support.pg import PG_CONN_KWARGS, drop_database, skip_without_postgres
from tests.support.standing import age_of, utc_now

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

ISSUER = "https://issuer.test"
RESTRICTED = UserContext(
    user_id="rita", auth_mode="jwt", claims={"iss": ISSUER, "group": "restricted"}
)
#: The same person on the same owner, under a claim no rule names: their Runs are accepted under the defaults.
FREE = UserContext(user_id="rita", auth_mode="jwt", claims={"iss": ISSUER, "group": "free"})
OWNER = owner_id_from_user(RESTRICTED)
TIGHT = AcceptedPolicies(effort_ceiling="low", active_run_limit=1, sandbox_egress="allowlist")
WIDE = AcceptedPolicies(effort_ceiling="max", active_run_limit=None, sandbox_egress="open")
ROOMY = MessageLimits(chain=20, per_hour=100, per_conversation=100)


@pytest.fixture
async def pool() -> AsyncIterator[Any]:
    await skip_without_postgres()
    name = f"dlightrag_inherited_{uuid.uuid4().hex[:12]}"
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


def serve(
    world: SimpleNamespace, *, access: Any = None, notices: Any = None
) -> tuple[WebConversationService, QueuedTurnDriver]:
    """One process of the deployment over the database: the Web conversations and the settlement driver,
    accepting Runs under these access rules. A rule is written in configuration, so a rule changed is
    another process, started over the same rows."""
    config = DlightragConfig(  # pyright: ignore[reportCallIssue, reportArgumentType]
        deployment={"working_dir": str(world.tmp_path / "storage")}
    )
    application = build(world.store, config, world.tmp_path, access=access)
    web = WebConversationService(
        store=PGWebConversationStore(pool=world.pool, run_store=world.store),
        answers=application.answers,
        max_attachments=8,
        cursor_secret=b"inherited-policies-cursor",
        goals=world.goals,
        message_wakes=PGConversationMessages(pool=world.pool),
        notices=notices,
    )
    return web, QueuedTurnDriver(turns=web, runs=application.runs)


@pytest.fixture
async def world(pool: Any, tmp_path: Path) -> SimpleNamespace:
    store = PGRunStore(pool=pool)
    await store.initialize()
    here = SimpleNamespace(
        store=store, pool=pool, tmp_path=tmp_path, policies=RuntimePolicies(store=store),
        messages=PGConversationMessages(pool=pool),
        goals=GoalService(store=PGAnswerGoalStore(pool=pool)),
    )  # fmt: skip
    here.web, here.driver = serve(here)
    return here


def rule(then: Any) -> dict[str, Any]:
    return {"claim": "group", "value": "restricted", "then": then}


async def tighten(policies: RuntimePolicies) -> None:
    await policies.write(AGENT_EFFORT_CEILING, {"default": "max", "rules": [rule("low")]}, "admin")
    await policies.write(ACTIVE_ANSWER_RUNS, {"default": None, "rules": [rule(1)]}, "admin")
    await policies.write(SANDBOX_EGRESS, {"default": "open", "rules": [rule("allowlist")]}, "admin")


async def relax(policies: RuntimePolicies) -> None:
    for key, default in (
        (AGENT_EFFORT_CEILING, "max"),
        (ACTIVE_ANSWER_RUNS, None),
        (SANDBOX_EGRESS, "open"),
    ):
        await policies.write(key, {"default": default, "rules": []}, "admin")


async def settle(store: PGRunStore, run_id: str, owner: str = OWNER) -> None:
    """The Run at the head of the queue finishes well, so what is left of it is its accepted input."""
    claimed = await store.claim_next(worker_id="worker-1")
    assert claimed is not None and claimed.run.run_id == run_id
    await store.finish_success(
        owner_id=owner,
        run_id=run_id,
        worker_id=str(claimed.run.lease_owner),
        fencing_epoch=int(claimed.run.fencing_epoch),
        result={"answer": "done", "contexts": {"chunks": []}, "sources": []},
    )


async def recorded(pool: Any, run_id: str) -> AcceptedPolicies | None:
    """The values a Run keeps of what it was accepted under: its accepted input outlives its execution."""
    async with pool.acquire() as conn:
        raw = await conn.fetchval(
            "SELECT accepted_input_json -> 'policies' FROM dlightrag_runs WHERE run_id = $1::uuid",
            run_id,
        )
    return AcceptedPolicies.from_json(json.loads(raw) if isinstance(raw, str) else raw)


async def executing_with(pool: Any, run_id: str) -> tuple[str, str]:
    """The effort ceiling and the egress a queued Run will execute with, as it was pinned at acceptance."""
    async with pool.acquire() as conn:
        prepared = await conn.fetchval(
            "SELECT prepared_input_json FROM dlightrag_runs WHERE run_id = $1::uuid", run_id
        )
    prepared = json.loads(prepared) if isinstance(prepared, str) else prepared
    return prepared["effort_ceiling"], prepared["sandbox_egress"]


async def person_turn(
    world: SimpleNamespace, user: UserContext, conversation: str | None = None
) -> tuple[str, str]:
    """A person's Run, settled: its conversation and its id."""
    accepted = await world.web.start_answer(
        user, conversation_id=conversation, submission_id=str(uuid.uuid7()), query="q",
        workspaces=("default",),
    )  # fmt: skip
    assert accepted is not None
    await settle(world.store, accepted.run.run_id)
    return accepted.conversation.conversation_id, accepted.run.run_id


async def next_run(world: SimpleNamespace, conversation: str) -> str:
    """The newest Run of the conversation: what the last thing started there was."""
    page = await world.web._store.history_page(  # noqa: SLF001
        OWNER, conversation, page=ConversationHistoryPageRequest(limit=3)
    )
    assert page is not None
    return page.turns[-1].run.run_id


async def test_what_nobody_submits_is_accepted_under_what_the_persons_run_was_through_every_path(
    world: SimpleNamespace,
) -> None:
    web, pool, store = world.web, world.pool, world.store
    await tighten(world.policies)
    conversation, person_run = await person_turn(world, RESTRICTED)
    assert await recorded(pool, person_run) == TIGHT
    # The sender is someone the rules do not name, in another conversation of the same owner.
    _, sender_run = await person_turn(world, FREE)
    assert await recorded(pool, sender_run) == WIDE

    # 1. Words the reader queued behind a Run, delivered when it settled.
    await web.enqueue(RESTRICTED, conversation, "and then?")
    assert await web.accept_queued_turn(OWNER, parent_run_id=person_run, workspaces=("default",))
    queued = await next_run(world, conversation)
    assert await recorded(pool, queued) == TIGHT
    assert await executing_with(pool, queued) == ("low", "allowlist")
    await settle(store, queued)

    # 2. A goal's next round.
    assert await web.accept_goal_round_now(
        owner_id=OWNER, conversation_id=conversation, prompt="Round 2", goal_id="g",
        goal_revision=1, goal_round=2, workspaces=("default",),
    )  # fmt: skip
    goal_round = await next_run(world, conversation)
    assert await recorded(pool, goal_round) == TIGHT
    assert await executing_with(pool, goal_round) == ("low", "allowlist")
    await settle(store, goal_round)

    # 3. A turn a message woke at once: the target's values, not the sender's.
    await world.messages.append(
        owner_id=OWNER, run_id=sender_run, conversation_id=conversation, text="done",
        wake=True, woken_run=False, limits=ROOMY,
    )  # fmt: skip
    assert await web.wake_for_messages(OWNER, conversation) == "woken"
    woken = await next_run(world, conversation)
    assert await recorded(pool, woken) == TIGHT
    await settle(store, woken)

    # 4. A turn a message woke after the Session freed: the settlement of the Run that held it starts it.
    holding = await web.start_answer(
        RESTRICTED, conversation_id=conversation, submission_id=str(uuid.uuid7()), query="busy",
        workspaces=("default",),
    )  # fmt: skip
    assert holding is not None
    await world.messages.append(
        owner_id=OWNER, run_id=sender_run, conversation_id=conversation, text="again",
        wake=True, woken_run=False, limits=ROOMY,
    )  # fmt: skip
    assert await web.wake_for_messages(OWNER, conversation) == "queued"
    await settle(store, holding.run.run_id)
    assert await web.wake_after_settlement(OWNER, parent_run_id=holding.run.run_id)
    deferred = await next_run(world, conversation)
    assert deferred != holding.run.run_id and await recorded(pool, deferred) == TIGHT
    assert await executing_with(pool, deferred) == ("low", "allowlist")


async def test_a_rule_written_after_the_persons_run_changes_the_next_person_and_no_run_that_continues_theirs(
    world: SimpleNamespace,
) -> None:
    web, pool, store = world.web, world.pool, world.store
    await tighten(world.policies)
    conversation, person_run = await person_turn(world, RESTRICTED)

    await relax(world.policies)
    await web.enqueue(RESTRICTED, conversation, "still tight")
    assert await web.accept_queued_turn(OWNER, parent_run_id=person_run, workspaces=("default",))
    queued = await next_run(world, conversation)
    assert await recorded(pool, queued) == TIGHT
    assert await executing_with(pool, queued) == ("low", "allowlist")
    await settle(store, queued)
    # What the chain carries is not widened at the next link either.
    assert await web.accept_goal_round_now(
        owner_id=OWNER, conversation_id=conversation, prompt="Round", goal_id="g",
        goal_revision=1, goal_round=2, workspaces=("default",),
    )  # fmt: skip
    assert await recorded(pool, await next_run(world, conversation)) == TIGHT
    await settle(store, await next_run(world, conversation))

    # The next person's turn is accepted under what the rules say now, and the Runs after it under that.
    _, person_again = await person_turn(world, RESTRICTED, conversation)
    assert await recorded(pool, person_again) == WIDE
    await web.enqueue(RESTRICTED, conversation, "now wide")
    assert await web.accept_queued_turn(OWNER, parent_run_id=person_again, workspaces=("default",))
    assert await recorded(pool, await next_run(world, conversation)) == WIDE


async def test_the_limit_a_persons_run_was_accepted_under_holds_for_what_follows_it(
    world: SimpleNamespace,
) -> None:
    web, store = world.web, world.store
    await tighten(world.policies)
    conversation, person_run = await person_turn(world, RESTRICTED)
    other = await web.start_answer(
        RESTRICTED, conversation_id=None, submission_id=str(uuid.uuid7()), query="elsewhere",
        workspaces=("default",),
    )  # fmt: skip
    assert other is not None  # the owner now has one Answer working: the limit of one is reached
    await web.enqueue(RESTRICTED, conversation, "and then?")

    full = await web.accept_queued_turn(OWNER, parent_run_id=person_run, workspaces=("default",))

    # Under the defaults it would have started: nothing limits a caller no rule names.
    assert full is False
    await settle(store, other.run.run_id)
    assert await web.accept_queued_turn(OWNER, parent_run_id=person_run, workspaces=("default",))


async def test_a_conversation_whose_newest_run_kept_no_record_starts_nothing_until_a_person_speaks(
    world: SimpleNamespace,
) -> None:
    web, pool = world.web, world.pool
    await tighten(world.policies)
    conversation, person_run = await person_turn(world, RESTRICTED)
    _, sender_run = await person_turn(world, FREE)
    async with pool.acquire() as conn:  # a Run accepted before the values were kept
        await conn.execute(
            "UPDATE dlightrag_runs SET accepted_input_json = accepted_input_json - 'policies'"
            " WHERE run_id = $1::uuid",
            person_run,
        )
    await world.messages.append(
        owner_id=OWNER, run_id=sender_run, conversation_id=conversation, text="done",
        wake=True, woken_run=False, limits=ROOMY,
    )  # fmt: skip

    assert not await web.accept_goal_round_now(
        owner_id=OWNER, conversation_id=conversation, prompt="Round", goal_id="g",
        goal_revision=1, goal_round=2, workspaces=("default",),
    )  # fmt: skip
    assert await web.wake_for_messages(OWNER, conversation) == "delivered"
    assert await world.store.claim_next(worker_id="worker-1") is None
    # A person's turn records them, and what they say while a Run works is delivered at its end.
    _, spoken = await person_turn(world, RESTRICTED, conversation)
    assert await recorded(pool, spoken) == TIGHT
    await web.enqueue(RESTRICTED, conversation, "and then?")
    assert await web.accept_queued_turn(OWNER, parent_run_id=spoken, workspaces=("default",))


async def test_a_conversation_a_schedule_opened_takes_the_values_its_fire_was_accepted_under(
    world: SimpleNamespace,
) -> None:
    web, pool, store = world.web, world.pool, world.store
    await tighten(world.policies)
    turn = await web.accept_scheduled_turn(
        caller=RESTRICTED, idempotency_key=str(uuid.uuid5(uuid.NAMESPACE_URL, "fire")),
        conversation_id=None, query="[Scheduled: x]\n\nLook.", workspaces=("default",),
        title="Look",
    )  # fmt: skip
    # The fire's authority is its Schedule's identity: its Run is accepted under what the rules say for it.
    assert await recorded(pool, turn.run_id) == TIGHT
    await settle(store, turn.run_id)
    await relax(world.policies)

    await web.enqueue(RESTRICTED, turn.conversation_id, "while it ran")
    assert await web.accept_queued_turn(OWNER, parent_run_id=turn.run_id, workspaces=("default",))
    assert await recorded(pool, await next_run(world, turn.conversation_id)) == TIGHT


# ---------------------------------------------------------------------------
# What the owner's limit held back starts once a place is free
# ---------------------------------------------------------------------------


async def hold_a_place(world: SimpleNamespace, user: UserContext = RESTRICTED) -> str:
    """An Answer of the owner's, in a conversation of its own, that has not settled: it holds a place."""
    accepted = await world.web.start_answer(
        user, conversation_id=None, submission_id=str(uuid.uuid7()), query="busy",
        workspaces=("default",),
    )  # fmt: skip
    assert accepted is not None
    return accepted.run.run_id


async def waiting_in(world: SimpleNamespace) -> tuple[str, ...]:
    """The conversations of the owner whose next turn nobody has started and something could start."""
    return tuple(w.conversation_id for w in await world.web._store.waiting_turns(OWNER, limit=10))  # noqa: SLF001


def settled(run_id: str) -> SettledRun:
    return SettledRun(owner_id=OWNER, run_id=run_id, run_kind="answer", status="succeeded")


async def held_back_behind_a_place(world: SimpleNamespace) -> tuple[str, str, str]:
    """A conversation of the owner's with words queued behind a Run that has settled, while another
    conversation's Answer holds the one place the limit allows: its conversation, its last Run and the
    Run that holds the place. Delivering the words is refused."""
    await tighten(world.policies)
    conversation, person_run = await person_turn(world, RESTRICTED)
    await world.web.enqueue(RESTRICTED, conversation, "and then?")
    holder = await hold_a_place(world)
    assert not await world.web.accept_queued_turn(
        OWNER, parent_run_id=person_run, workspaces=("default",)
    )
    assert await next_run(world, conversation) == person_run
    return conversation, person_run, holder


async def test_queued_words_the_limit_held_back_start_when_the_run_that_held_the_place_settles(
    world: SimpleNamespace,
) -> None:
    conversation, _person_run, holder = await held_back_behind_a_place(world)
    assert await waiting_in(world) == (conversation,)

    await settle(world.store, holder)
    await world.driver.settle(settled(holder))

    started = await next_run(world, conversation)
    assert started != holder
    assert await recorded(world.pool, started) == TIGHT
    assert await world.web._store.queue_messages(OWNER, conversation) == ()  # noqa: SLF001
    assert await waiting_in(world) == ()


async def test_the_sweep_starts_what_no_settlement_was_left_to_start_and_only_when_a_place_is_free(
    world: SimpleNamespace,
) -> None:
    conversation, person_run, holder = await held_back_behind_a_place(world)

    await world.driver.resume_after_restart()  # the place is still held: the limit refuses again
    assert await next_run(world, conversation) == person_run

    await settle(world.store, holder)  # the process that observed it is gone: nothing delivers it
    assert await next_run(world, conversation) == person_run
    await relax(
        world.policies
    )  # and a rule written meanwhile is not what the turn is accepted under
    await world.driver.resume_after_restart()

    started = await next_run(world, conversation)
    assert started != person_run
    assert await recorded(world.pool, started) == TIGHT
    assert await executing_with(world.pool, started) == ("low", "allowlist")


async def test_a_goals_next_round_the_limit_held_back_starts_when_a_place_is_free(
    world: SimpleNamespace,
) -> None:
    import hashlib

    await tighten(world.policies)
    conversation, person_run = await person_turn(world, RESTRICTED)
    seed = await world.web._store.submission_seed(OWNER, conversation, attachment_limit=0)  # noqa: SLF001
    assert seed is not None
    async with (
        world.pool.acquire() as conn
    ):  # the Session row a Run's executor makes when it claims it
        await ensure_agent_session(
            conn, owner_id=OWNER, session_id=seed.head.agent_session_id, lease_run_id=person_run
        )
    goal = await world.goals.create(
        owner_id=OWNER, session_id=seed.head.agent_session_id, run_id=person_run,
        objective="finish the model", max_rounds=4,
    )  # fmt: skip
    content = '<goal_round>Objective: "finish the model"</goal_round>'
    assert await world.web._store.enqueue_goal_round(  # noqa: SLF001
        OWNER, conversation, request_id=str(uuid.uuid7()), content=content,
        prompt_digest=hashlib.sha256(content.encode()).hexdigest(), goal_id=goal.id,
        goal_revision=goal.revision + 1, goal_round=1,
    )  # fmt: skip
    holder = await hold_a_place(world)
    assert not await world.web.accept_queued_turn(
        OWNER, parent_run_id=person_run, workspaces=("default",)
    )
    assert await world.web._store.pending_goal_round(OWNER, conversation) is not None  # noqa: SLF001
    assert await waiting_in(world) == (conversation,)

    await settle(world.store, holder)
    await world.driver.settle(settled(holder))

    started = await next_run(world, conversation)
    assert started not in (person_run, holder)
    assert await recorded(world.pool, started) == TIGHT
    assert await world.web._store.pending_goal_round(OWNER, conversation) is None  # noqa: SLF001


async def test_a_turn_a_message_asked_for_that_the_limit_held_back_starts_when_a_place_is_free(
    world: SimpleNamespace,
) -> None:
    await tighten(world.policies)
    conversation, person_run = await person_turn(world, RESTRICTED)
    _, sender_run = await person_turn(world, FREE)
    holder = await hold_a_place(world)
    await world.messages.append(
        owner_id=OWNER, run_id=sender_run, conversation_id=conversation, text="done",
        wake=True, woken_run=False, limits=ROOMY,
    )  # fmt: skip
    assert await world.web.wake_for_messages(OWNER, conversation) == "delivered"
    assert await next_run(world, conversation) == person_run
    assert await waiting_in(world) == (conversation,)

    await settle(world.store, holder)
    await world.driver.settle(settled(holder))

    started = await next_run(world, conversation)
    assert started != person_run
    assert await recorded(world.pool, started) == TIGHT  # the target's values, never the sender's
    async with world.pool.acquire() as conn:
        kind = await conn.fetchval(
            "SELECT accepted_input_json ->> 'continuation_kind' FROM dlightrag_runs"
            " WHERE run_id = $1::uuid",
            started,
        )
    assert kind == "message_wake"


async def test_one_place_starts_one_turn_and_the_one_that_waited_longest_first(
    world: SimpleNamespace,
) -> None:
    # A person's Run no rule limits, whose conversation holds words that wait for a place a shorter time.
    newer, newer_run = await person_turn(world, FREE)
    older, older_run, holder = await held_back_behind_a_place(world)
    await world.web.enqueue(FREE, newer, "me too")
    assert await waiting_in(world) == (older, newer)

    await settle(world.store, holder)
    await world.driver.settle(settled(holder))

    assert await next_run(world, older) != older_run, "the one that waited longest took the place"
    assert await next_run(world, newer) == newer_run, "a place is one turn"
    started = await next_run(world, older)
    await settle(world.store, started)
    await world.driver.settle(settled(started))
    assert await next_run(world, newer) != newer_run, "and the next place is the next one's"


async def test_a_turn_the_limit_still_refuses_is_not_passed_by_a_newer_one_and_is_looked_at_again(
    world: SimpleNamespace,
) -> None:
    newer, newer_run = await person_turn(world, FREE)
    older, older_run, holder = await held_back_behind_a_place(world)
    await world.web.enqueue(FREE, newer, "me too")
    other = await hold_a_place(world, FREE)  # the owner has two Answers working

    await settle(
        world.store, holder
    )  # one place is freed, and one Answer still works: the limit is one
    await world.driver.settle(settled(holder))

    assert await next_run(world, older) == older_run, "the older turn is refused again"
    assert await next_run(world, newer) == newer_run, (
        "and the newer one, which no limit refuses, waits"
    )

    await settle(world.store, other)
    await world.driver.settle(settled(other))

    assert await next_run(world, older) != older_run, "the next place that frees takes it"
    assert await next_run(world, newer) == newer_run


async def test_only_a_conversation_something_could_start_is_waited_for(
    world: SimpleNamespace,
) -> None:
    await tighten(world.policies)
    # A Run accepted before the values were kept: nothing can start what follows it, and the words queued
    # behind it were queued before they were kept as well.
    legacy, legacy_run = await person_turn(world, FREE)
    await world.web.enqueue(FREE, legacy, "after an old Run")
    async with world.pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_runs SET accepted_input_json = accepted_input_json - 'policies'"
            " WHERE run_id = $1::uuid",
            legacy_run,
        )
        await conn.execute("UPDATE web_conversation_queue SET policies = NULL")
    # A Run accepted after the values were kept and before what the access rules looked at was.
    unseen, unseen_run = await person_turn(world, FREE)
    await world.web.enqueue(FREE, unseen, "after a Run that kept no standing")
    async with world.pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_runs SET accepted_input_json = jsonb_set(accepted_input_json,"
            " '{policies}', (accepted_input_json -> 'policies') - 'standing') WHERE run_id = $1::uuid",
            unseen_run,
        )
        await conn.execute("UPDATE web_conversation_queue SET policies = NULL")
    # A conversation with nothing held back.
    await person_turn(world, FREE)
    # A conversation begun independent reads no message, so no message wakes it.
    alone = await world.web.start_answer(
        FREE, conversation_id=None, submission_id=str(uuid.uuid7()), query="alone",
        workspaces=("default",), independent=True,
    )  # fmt: skip
    assert alone is not None
    await settle(world.store, alone.run.run_id)
    async with (
        world.pool.acquire() as conn
    ):  # the store refuses the send; the rule is the SQL's too
        await conn.execute(
            "INSERT INTO web_conversation_messages (principal_id, conversation_id, message_id, sequence,"
            " direction, body, wake, chain_step) VALUES ($1, $2::uuid, $3::uuid, 99, 'received', 'hello',"
            " TRUE, 0)",
            OWNER, alone.conversation.conversation_id, str(uuid.uuid7()),
        )  # fmt: skip
    # A Run is working in a Session: its own settlement delivers what is held back there.
    working, _ = await person_turn(world, RESTRICTED)
    await world.web.enqueue(RESTRICTED, working, "behind a Run")
    live = await world.web.start_answer(
        RESTRICTED, conversation_id=working, submission_id=str(uuid.uuid7()), query="again",
        workspaces=("default",),
    )  # fmt: skip
    assert live is not None

    assert await waiting_in(world) == ()
    assert await world.web._store.owners_with_waiting_turns() == ()  # noqa: SLF001
    await settle(world.store, live.run.run_id)
    assert await waiting_in(world) == (working,)
    assert await world.web._store.owners_with_waiting_turns() == (OWNER,)  # noqa: SLF001


# ---------------------------------------------------------------------------
# A rule withdrawn reaches what nobody submits, as it reaches a person's next turn
# ---------------------------------------------------------------------------

TEAM = "https://team.test"
FINANCE = UserContext(user_id="fiona", auth_mode="jwt", claims={"iss": TEAM, "group": "finance"})
FINANCE_OWNER = owner_id_from_user(FINANCE)
QUERY = (AccessAction.WORKSPACE_QUERY,)


class Creators:
    """Which owner created which workspace."""

    def __init__(self, creators: dict[str, str] | None = None) -> None:
        self._creators = creators or {}

    async def workspace_creators(self, workspaces: Any) -> dict[str, str]:
        return {name: self._creators[name] for name in workspaces if name in self._creators}


class Clock:
    """The time of the deployment's processes, which a test moves."""

    def __init__(self) -> None:
        self.now = datetime.datetime(2026, 12, 1, 9, 0, tzinfo=datetime.UTC)

    async def __call__(self) -> datetime.datetime:
        return self.now

    def later(self, **delta: float) -> None:
        self.now += datetime.timedelta(**delta)


def rules_of(
    *grants: tuple[str, tuple[str, ...]],
    creators: dict[str, str] | None = None,
    clock: Any = None,
    age: Any = None,
) -> Any:
    """The access rules of one process: each grant says which workspaces a ``group`` claim may query.

    ``age`` is where the process asks how long an identity is trusted with no one present: the Runtime
    Policy, for a test that reads it from the database, and 30 days otherwise."""
    settings = AccessSettings(
        rules=tuple(
            AccessRule(claim="group", value=group, workspaces=workspaces, actions=QUERY)
            for group, workspaces in grants
        ),
    )
    return access_control_from_settings(
        settings,
        creators=Creators(creators),
        standing_age=age_of() if age is None else age,
        clock=utc_now if clock is None else clock,
    )


READS_BOTH = rules_of(("finance", ("finance", "legal")))
READS_FINANCE_ONLY = rules_of(("finance", ("finance",)))
READS_NOTHING_OF_FINANCES = rules_of(("legal", ("legal",)))


async def next_run_of(web: Any, owner: str, conversation: str) -> str:
    """The newest Run of a conversation of this owner."""
    page = await web._store.history_page(  # noqa: SLF001
        owner, conversation, page=ConversationHistoryPageRequest(limit=3)
    )
    assert page is not None
    return page.turns[-1].run.run_id


async def waiting_in_for(web: Any, owner: str) -> tuple[str, ...]:
    return tuple(w.conversation_id for w in await web._store.waiting_turns(owner, limit=10))  # noqa: SLF001


async def finance_turn(web: Any, store: Any, *, workspaces: tuple[str, ...]) -> tuple[str, str]:
    """A signed-in person's Run, accepted under the process's rules, settled: its conversation and its id."""
    accepted = await web.start_answer(
        FINANCE, conversation_id=None, submission_id=str(uuid.uuid7()), query="q",
        workspaces=workspaces,
    )  # fmt: skip
    assert accepted is not None
    await settle(store, accepted.run.run_id, FINANCE_OWNER)
    return accepted.conversation.conversation_id, accepted.run.run_id


async def workspaces_of(pool: Any, run_id: str) -> list[str]:
    async with pool.acquire() as conn:
        raw = await conn.fetchval(
            "SELECT accepted_input_json -> 'workspaces' FROM dlightrag_runs WHERE run_id = $1::uuid",
            run_id,
        )
    return json.loads(raw) if isinstance(raw, str) else raw


async def test_a_run_a_person_submits_keeps_what_the_rules_looked_at_and_no_more_of_them(
    world: SimpleNamespace,
) -> None:
    web, _ = serve(world, access=READS_BOTH)

    _, run = await finance_turn(web, world.store, workspaces=("finance", "legal"))

    kept = await recorded(world.pool, run)
    assert kept is not None
    # The claim the rule names, and nothing else of the identity (not the issuer, not the subject), and
    # when the person confirmed it.
    assert set(kept.standing) == {"auth_mode", "seen", "claims", "confirmed_at"}
    assert kept.standing["auth_mode"] == "jwt" and kept.standing["claims"] == {"group": "finance"}


async def test_what_nobody_submits_reads_the_workspaces_the_rules_now_give_its_owner(
    world: SimpleNamespace,
) -> None:
    first, _ = serve(world, access=READS_BOTH)
    conversation, person_run = await finance_turn(
        first, world.store, workspaces=("finance", "legal")
    )
    await first.enqueue(FINANCE, conversation, "and then?")
    # The deployment is started again under rules that no longer give the finance group legal.
    web, _ = serve(world, access=READS_FINANCE_ONLY)

    assert await web.accept_queued_turn(
        FINANCE_OWNER, parent_run_id=person_run, workspaces=("finance", "legal")
    )

    started = await next_run_of(web, FINANCE_OWNER, conversation)
    assert await workspaces_of(world.pool, started) == ["finance"]
    kept = await recorded(world.pool, started)
    assert kept is not None and kept.standing["claims"] == {"group": "finance"}


async def test_a_workspace_its_owner_created_is_still_theirs_when_every_rule_is_withdrawn(
    world: SimpleNamespace,
) -> None:
    first, _ = serve(world, access=rules_of(("finance", ("notes", "legal"))))
    conversation, person_run = await finance_turn(first, world.store, workspaces=("notes", "legal"))
    await first.enqueue(FINANCE, conversation, "and then?")
    web, _ = serve(world, access=rules_of(("legal", ("legal",)), creators={"notes": FINANCE_OWNER}))

    assert await web.accept_queued_turn(
        FINANCE_OWNER, parent_run_id=person_run, workspaces=("notes", "legal")
    )

    assert await workspaces_of(world.pool, await next_run_of(web, FINANCE_OWNER, conversation)) == [
        "notes"
    ]


async def test_nothing_nobody_submits_starts_for_an_owner_who_can_query_none_of_its_workspaces(
    world: SimpleNamespace,
) -> None:
    first, _ = serve(world, access=READS_BOTH)
    conversation, person_run = await finance_turn(
        first, world.store, workspaces=("finance", "legal")
    )
    _, sender_run = await finance_turn(first, world.store, workspaces=("finance",))
    await first.enqueue(FINANCE, conversation, "and then?")
    await world.messages.append(
        owner_id=FINANCE_OWNER, run_id=sender_run, conversation_id=conversation, text="done",
        wake=True, woken_run=False, limits=ROOMY,
    )  # fmt: skip
    told: list[Any] = []

    class Told:
        async def raise_notice(self, draft: Any) -> None:
            told.append(draft)

    web, driver = serve(world, access=READS_NOTHING_OF_FINANCES, notices=Told())

    assert not await web.accept_queued_turn(
        FINANCE_OWNER, parent_run_id=person_run, workspaces=("finance",)
    )
    assert await web.wake_for_messages(FINANCE_OWNER, conversation) == "delivered"
    await driver.resume_after_restart()  # and the sweep finds it as every pass does

    # Nothing started; the words are still queued, the wake still unanswered; the owner is told once.
    assert await next_run_of(web, FINANCE_OWNER, conversation) == person_run
    queued = await web._store.queue_messages(FINANCE_OWNER, conversation)  # noqa: SLF001
    assert [m.content for m in queued or ()] == ["and then?"]
    assert await waiting_in_for(web, FINANCE_OWNER) == (conversation,)
    assert [(d.type, d.key) for d in told] == [
        ("conversation.turn_refused", f"conversation.turn_refused:{conversation}")
    ]
    # The rules may give it back: the same words start once they do.
    back, _ = serve(world, access=READS_BOTH)
    assert await back.accept_queued_turn(
        FINANCE_OWNER, parent_run_id=person_run, workspaces=("finance",)
    )


async def test_rules_written_after_a_deployment_had_none_hold_what_nobody_submits_until_a_person_speaks(
    world: SimpleNamespace,
) -> None:
    conversation, person_run = await finance_turn(world.web, world.store, workspaces=("finance",))
    kept = await recorded(world.pool, person_run)
    assert kept is not None and kept.standing == {}  # nothing looked at anyone: there were no rules
    await world.web.enqueue(FINANCE, conversation, "and then?")
    web, _ = serve(world, access=READS_BOTH)

    # Nothing was seen of this person that a rule reads, so the rules cannot say they may read it.
    assert not await web.accept_queued_turn(
        FINANCE_OWNER, parent_run_id=person_run, workspaces=("finance",)
    )
    # Their next turn is read under the rules as they are and starts the chain again.
    _, spoken = await finance_turn(web, world.store, workspaces=("finance",))
    again = await recorded(world.pool, spoken)
    assert again is not None and again.standing["claims"] == {"group": "finance"}


async def test_a_goals_next_round_the_rules_refuse_is_dropped_and_its_goal_waits_blocked(
    world: SimpleNamespace,
) -> None:
    import hashlib

    first, _ = serve(world, access=READS_BOTH)
    conversation, person_run = await finance_turn(
        first, world.store, workspaces=("finance", "legal")
    )
    seed = await first._store.submission_seed(FINANCE_OWNER, conversation, attachment_limit=0)  # noqa: SLF001
    assert seed is not None
    async with world.pool.acquire() as conn:
        await ensure_agent_session(
            conn,
            owner_id=FINANCE_OWNER,
            session_id=seed.head.agent_session_id,
            lease_run_id=person_run,
        )
    goal = await world.goals.create(
        owner_id=FINANCE_OWNER, session_id=seed.head.agent_session_id, run_id=person_run,
        objective="finish the model", max_rounds=4,
    )  # fmt: skip
    content = '<goal_round>Objective: "finish the model"</goal_round>'
    assert await first._store.enqueue_goal_round(  # noqa: SLF001
        FINANCE_OWNER, conversation, request_id=str(uuid.uuid7()), content=content,
        prompt_digest=hashlib.sha256(content.encode()).hexdigest(), goal_id=goal.id,
        goal_revision=goal.revision + 1, goal_round=1,
    )  # fmt: skip
    web, driver = serve(world, access=READS_NOTHING_OF_FINANCES)

    await driver.resume_after_restart()

    assert await next_run_of(web, FINANCE_OWNER, conversation) == person_run
    assert await web._store.pending_goal_round(FINANCE_OWNER, conversation) is None  # noqa: SLF001
    blocked = await world.goals.get(owner_id=FINANCE_OWNER, session_id=seed.head.agent_session_id)
    assert blocked is not None
    assert blocked.phase is GoalPhase.BLOCKED and blocked.blocked_reason == ACCESS_LOST_REASON
    assert blocked.rounds_started == 0, "the admission the dropped round burned is given back"


# ---------------------------------------------------------------------------
# How long a Run nobody submits is trusted on what was seen of its person (the Runtime Policy standing)
# ---------------------------------------------------------------------------


class Told:
    """Where the Notices are raised."""

    def __init__(self) -> None:
        self.drafts: list[Any] = []

    async def raise_notice(self, draft: Any) -> None:
        self.drafts.append(draft)


async def confirmed_at_of(pool: Any, run_id: str) -> str:
    kept = await recorded(pool, run_id)
    assert kept is not None
    return str(kept.standing["confirmed_at"])


async def test_what_nobody_submits_waits_once_nobody_has_spoken_in_too_long_and_goes_on_when_they_do(
    world: SimpleNamespace,
) -> None:
    clock = Clock()
    rules = rules_of(("finance", ("finance",)), clock=clock, age=world.policies.standing_age)
    first, _ = serve(world, access=rules)
    conversation, person_run = await finance_turn(first, world.store, workspaces=("finance",))
    spoken_at = await confirmed_at_of(world.pool, person_run)
    _, sender_run = await finance_turn(first, world.store, workspaces=("finance",))
    await first.enqueue(FINANCE, conversation, "and then?")
    await world.messages.append(
        owner_id=FINANCE_OWNER, run_id=sender_run, conversation_id=conversation, text="done",
        wake=True, woken_run=False, limits=ROOMY,
    )  # fmt: skip
    told = Told()
    web, driver = serve(world, access=rules, notices=told)

    clock.later(days=30)  # as old as it may be: still trusted
    assert await web.accept_queued_turn(
        FINANCE_OWNER, parent_run_id=person_run, workspaces=("finance",)
    )
    queued_turn = await next_run_of(web, FINANCE_OWNER, conversation)
    assert await confirmed_at_of(world.pool, queued_turn) == spoken_at, (
        "the chain keeps the person's time"
    )
    await settle(world.store, queued_turn, FINANCE_OWNER)
    await first.enqueue(FINANCE, conversation, "and again?")

    clock.later(
        days=30, seconds=1
    )  # more than the age after they queued it: nobody is trusted to be there
    assert not await web.accept_queued_turn(
        FINANCE_OWNER, parent_run_id=queued_turn, workspaces=("finance",)
    )
    assert await web.wake_for_messages(FINANCE_OWNER, conversation) == "delivered"
    await driver.resume_after_restart()
    assert await next_run_of(web, FINANCE_OWNER, conversation) == queued_turn
    assert [d.type for d in told.drafts] == ["conversation.turn_refused"], "told once"

    # The person writes in the conversation: what they have seen of them is now, and what waited goes on.
    clock.later(days=1)
    spoken = await web.start_answer(
        FINANCE, conversation_id=conversation, submission_id=str(uuid.uuid7()), query="I am here",
        workspaces=("finance",),
    )  # fmt: skip
    assert isinstance(spoken, WebAnswerSubmission)
    await settle(world.store, spoken.run.run_id, FINANCE_OWNER)
    renewed_at = await confirmed_at_of(world.pool, spoken.run.run_id)
    assert renewed_at == clock.now.isoformat() != spoken_at
    assert await web.accept_queued_turn(
        FINANCE_OWNER, parent_run_id=spoken.run.run_id, workspaces=("finance",)
    )
    resumed = await next_run_of(web, FINANCE_OWNER, conversation)
    assert await confirmed_at_of(world.pool, resumed) == renewed_at


async def test_a_goal_round_nobody_has_confirmed_in_too_long_blocks_its_goal_and_says_what_renews(
    world: SimpleNamespace,
) -> None:
    import hashlib

    clock = Clock()
    rules = rules_of(("finance", ("finance",)), clock=clock, age=world.policies.standing_age)
    first, _ = serve(world, access=rules)
    conversation, person_run = await finance_turn(first, world.store, workspaces=("finance",))
    seed = await first._store.submission_seed(FINANCE_OWNER, conversation, attachment_limit=0)  # noqa: SLF001
    assert seed is not None
    async with world.pool.acquire() as conn:
        await ensure_agent_session(
            conn,
            owner_id=FINANCE_OWNER,
            session_id=seed.head.agent_session_id,
            lease_run_id=person_run,
        )
    goal = await world.goals.create(
        owner_id=FINANCE_OWNER, session_id=seed.head.agent_session_id, run_id=person_run,
        objective="finish the model", max_rounds=4,
    )  # fmt: skip
    content = '<goal_round>Objective: "finish the model"</goal_round>'
    assert await first._store.enqueue_goal_round(  # noqa: SLF001
        FINANCE_OWNER, conversation, request_id=str(uuid.uuid7()), content=content,
        prompt_digest=hashlib.sha256(content.encode()).hexdigest(), goal_id=goal.id,
        goal_revision=goal.revision + 1, goal_round=1,
    )  # fmt: skip
    clock.later(days=31)
    web, driver = serve(world, access=rules)

    await driver.resume_after_restart()

    assert await next_run_of(web, FINANCE_OWNER, conversation) == person_run
    assert await web._store.pending_goal_round(FINANCE_OWNER, conversation) is None  # noqa: SLF001
    blocked = await world.goals.get(owner_id=FINANCE_OWNER, session_id=seed.head.agent_session_id)
    assert blocked is not None and blocked.phase is GoalPhase.BLOCKED
    assert blocked.blocked_reason == STANDING_EXPIRED_REASON.format(days=30)
    assert blocked.rounds_started == 0


async def test_a_deployment_with_no_access_rules_trusts_what_nobody_submits_for_as_long_as_it_runs(
    world: SimpleNamespace,
) -> None:
    conversation, person_run = await finance_turn(world.web, world.store, workspaces=("finance",))
    await world.web.enqueue(FINANCE, conversation, "and then?")

    # Nothing was seen of the person that a rule reads, so there is no time on the record to be too old.
    kept = await recorded(world.pool, person_run)
    assert kept is not None and kept.standing == {}
    assert await world.web.accept_queued_turn(
        FINANCE_OWNER, parent_run_id=person_run, workspaces=("finance",)
    )


async def test_what_nobody_submits_is_judged_by_the_age_as_the_policy_is_set_when_it_is_accepted(
    world: SimpleNamespace,
) -> None:
    clock = Clock()
    rules = rules_of(("finance", ("finance",)), clock=clock, age=world.policies.standing_age)
    first, _ = serve(world, access=rules)
    conversation, person_run = await finance_turn(first, world.store, workspaces=("finance",))
    await first.enqueue(FINANCE, conversation, "and then?")
    told = Told()
    web, _ = serve(world, access=rules, notices=told)
    clock.later(days=10)

    # An administrator lowers the age while the conversation waits: what was recorded ten days ago, and
    # was trusted for 30, is no longer trusted for 7, though nothing about it changed.
    await world.policies.write(STANDING, {"max_age_days": 7}, "admin")
    assert not await web.accept_queued_turn(
        FINANCE_OWNER, parent_run_id=person_run, workspaces=("finance",)
    )
    assert [d.type for d in told.drafts] == ["conversation.turn_refused"]
    assert await next_run_of(web, FINANCE_OWNER, conversation) == person_run

    # And raises it again: the same words start, on the same record.
    await world.policies.write(STANDING, {"max_age_days": 30}, "admin")
    assert await web.accept_queued_turn(
        FINANCE_OWNER, parent_run_id=person_run, workspaces=("finance",)
    )


async def test_a_goal_blocked_for_the_age_names_the_age_as_it_is_set_now(
    world: SimpleNamespace,
) -> None:
    import hashlib

    clock = Clock()
    rules = rules_of(("finance", ("finance",)), clock=clock, age=world.policies.standing_age)
    first, _ = serve(world, access=rules)
    conversation, person_run = await finance_turn(first, world.store, workspaces=("finance",))
    seed = await first._store.submission_seed(FINANCE_OWNER, conversation, attachment_limit=0)  # noqa: SLF001
    assert seed is not None
    async with world.pool.acquire() as conn:
        await ensure_agent_session(
            conn,
            owner_id=FINANCE_OWNER,
            session_id=seed.head.agent_session_id,
            lease_run_id=person_run,
        )
    goal = await world.goals.create(
        owner_id=FINANCE_OWNER, session_id=seed.head.agent_session_id, run_id=person_run,
        objective="finish the model", max_rounds=4,
    )  # fmt: skip
    content = '<goal_round>Objective: "finish the model"</goal_round>'
    assert await first._store.enqueue_goal_round(  # noqa: SLF001
        FINANCE_OWNER, conversation, request_id=str(uuid.uuid7()), content=content,
        prompt_digest=hashlib.sha256(content.encode()).hexdigest(), goal_id=goal.id,
        goal_revision=goal.revision + 1, goal_round=1,
    )  # fmt: skip
    clock.later(days=10)
    await world.policies.write(STANDING, {"max_age_days": 7}, "admin")
    _web, driver = serve(world, access=rules)

    await driver.resume_after_restart()

    blocked = await world.goals.get(owner_id=FINANCE_OWNER, session_id=seed.head.agent_session_id)
    assert blocked is not None and blocked.phase is GoalPhase.BLOCKED
    assert blocked.blocked_reason == STANDING_EXPIRED_REASON.format(days=7)
