# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
# ruff: noqa: F811 - the pool and world fixtures are imported from the sibling module that defines them
"""An acceptance something triggers is no wider than what triggers it, over PostgreSQL (ADR 0042).

A conversation's record says what it was; whoever or whatever triggers an acceptance is the present. The rule is
that the Run is accepted under the narrower of the two (the lower effort, the smaller limit, the allowlist over
open egress, the standing confirmed last), and a continuation nothing triggers is accepted under the record. The
paths that someone triggers are the wake a Run's message asks for, a person's resume, and the words a person queued
while a Run worked; the first round of a goal a person's command makes asks the rules about the workspaces it reads
before the goal exists.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from dlightrag.adapters.postgres.answer.session_repository import ensure_agent_session
from dlightrag.adapters.postgres.web.conversation_messages import PGConversationMessages
from dlightrag.adapters.postgres.web.web_conversations import PGWebConversationStore
from dlightrag.agent_modules.goals.goal import GoalPhase
from dlightrag.agent_modules.goals.goal_service import STANDING_EXPIRED_REASON
from dlightrag.application.access.control import AccessDeniedError
from dlightrag.application.access.standing import STANDING
from dlightrag.application.answer.continuation.goal_rounds import GoalRoundDriver
from dlightrag.application.answer.continuation.queued_turns import QueuedTurnDriver
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.web_conversations.service import (
    WebAnswerSubmission,
    WebConversationService,
)
from tests.integration.test_independent_acceptance_pg import build
from tests.integration.test_inherited_policies_pg import (  # noqa: F401 - fixtures
    FINANCE,
    FINANCE_OWNER,
    FREE,
    OWNER,
    READS_BOTH,
    READS_FINANCE_ONLY,
    RESTRICTED,
    ROOMY,
    TIGHT,
    WIDE,
    Clock,
    confirmed_at_of,
    executing_with,
    finance_turn,
    hold_a_place,
    next_run,
    next_run_of,
    person_turn,
    pool,
    recorded,
    relax,
    rules_of,
    serve,
    settle,
    settled,
    tighten,
    workspaces_of,
    world,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


def serve_with_goals(
    world: SimpleNamespace, *, access: Any = None, notices: Any = None
) -> SimpleNamespace:
    """One process wired as ``_compose`` wires it: the Web conversations, the goal round driver bound both ways
    and the one settlement observer, accepting Runs under these access rules."""
    config = DlightragConfig(  # pyright: ignore[reportCallIssue, reportArgumentType]
        deployment={"working_dir": str(world.tmp_path / "storage")}
    )
    application = build(world.store, config, world.tmp_path, access=access)
    rounds = GoalRoundDriver(
        goals=world.goals, answers=application.answers.runs, runs=application.runs
    )
    web = WebConversationService(
        store=PGWebConversationStore(pool=world.pool, run_store=world.store),
        answers=application.answers,
        max_attachments=8,
        cursor_secret=b"policy-boundaries-cursor",
        goals=world.goals,
        goal_rounds=rounds,
        message_wakes=PGConversationMessages(pool=world.pool),
        notices=notices,
    )
    rounds.bind_round_turns(web)
    driver = QueuedTurnDriver(turns=web, runs=application.runs, goal_rounds=rounds)
    rounds.bind_pending_delivery(driver.deliver_pending_goal_round)
    return SimpleNamespace(web=web, driver=driver, rounds=rounds)


async def goal_in(
    world: SimpleNamespace, conversation: str, run_id: str, *, owner: str = OWNER
) -> str:
    """An active goal in the conversation's Session, which the Run that settled there left: its Session id."""
    seed = await world.web._store.submission_seed(owner, conversation, attachment_limit=0)  # noqa: SLF001
    assert seed is not None
    async with (
        world.pool.acquire() as conn
    ):  # the Session row a Run's executor makes when it claims it
        await ensure_agent_session(
            conn, owner_id=owner, session_id=seed.head.agent_session_id, lease_run_id=run_id
        )
    await world.goals.create(
        owner_id=owner, session_id=seed.head.agent_session_id, run_id=run_id,
        objective="finish the model", max_rounds=4,
    )  # fmt: skip
    return seed.head.agent_session_id


# ---------------------------------------------------------------------------
# A message's wake: no wider than the Run that asked for it
# ---------------------------------------------------------------------------


async def test_a_run_held_tight_wakes_an_older_wider_conversation_no_wider_than_itself(
    world: SimpleNamespace,
) -> None:
    # The person spoke in conversation A before the administrator wrote the rule.
    old_conversation, old_run = await person_turn(world, RESTRICTED)
    assert await recorded(world.pool, old_run) == WIDE
    await tighten(world.policies)
    _, tight_run = await person_turn(world, RESTRICTED)
    assert await recorded(world.pool, tight_run) == TIGHT
    await world.messages.append(
        owner_id=OWNER, run_id=tight_run, conversation_id=old_conversation, text="fetch it",
        wake=True, woken_run=False, limits=ROOMY,
    )  # fmt: skip

    assert await world.web.wake_for_messages(OWNER, old_conversation) == "woken"

    woken = await next_run(world, old_conversation)
    assert await recorded(world.pool, woken) == TIGHT
    assert await executing_with(world.pool, woken) == ("low", "allowlist")


async def test_a_run_nothing_holds_wakes_a_conversation_recorded_tight_no_wider_than_that_record(
    world: SimpleNamespace,
) -> None:
    await tighten(world.policies)
    conversation, person_run = await person_turn(world, RESTRICTED)
    _, sender_run = await person_turn(world, FREE)
    assert await recorded(world.pool, sender_run) == WIDE
    await world.messages.append(
        owner_id=OWNER, run_id=sender_run, conversation_id=conversation, text="done",
        wake=True, woken_run=False, limits=ROOMY,
    )  # fmt: skip

    assert await world.web.wake_for_messages(OWNER, conversation) == "woken"

    woken = await next_run(world, conversation)
    assert woken != person_run and await recorded(world.pool, woken) == TIGHT


async def test_the_narrowest_of_every_sender_of_the_wakes_it_answers_decides_the_turn(
    world: SimpleNamespace,
) -> None:
    conversation, _ = await person_turn(world, RESTRICTED)  # recorded wide
    _, wide_sender = await person_turn(world, FREE)
    await tighten(world.policies)
    _, tight_sender = await person_turn(world, RESTRICTED)
    for sender in (wide_sender, tight_sender):
        await world.messages.append(
            owner_id=OWNER, run_id=sender, conversation_id=conversation, text="ping",
            wake=True, woken_run=False, limits=ROOMY,
        )  # fmt: skip

    assert await world.web.wake_for_messages(OWNER, conversation) == "woken"

    assert await recorded(world.pool, await next_run(world, conversation)) == TIGHT


async def test_a_wake_whose_sender_kept_no_record_starts_nothing(world: SimpleNamespace) -> None:
    conversation, _ = await person_turn(world, RESTRICTED)
    _, sender_run = await person_turn(world, FREE)
    async with world.pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_runs SET accepted_input_json = accepted_input_json - 'policies'"
            " WHERE run_id = $1::uuid",
            sender_run,
        )
    await world.messages.append(
        owner_id=OWNER, run_id=sender_run, conversation_id=conversation, text="ping",
        wake=True, woken_run=False, limits=ROOMY,
    )  # fmt: skip

    assert await world.web.wake_for_messages(OWNER, conversation) == "delivered"
    assert await world.store.claim_next(worker_id="worker-1") is None


# ---------------------------------------------------------------------------
# A person's resume of a goal: no wider than the person is now
# ---------------------------------------------------------------------------


async def test_a_goal_the_person_resumes_runs_no_wider_than_they_are_now(
    world: SimpleNamespace,
) -> None:
    process = serve_with_goals(world)
    conversation, person_run = await person_turn(world, RESTRICTED)  # recorded wide
    await goal_in(world, conversation, person_run)
    await process.web.goal_command(RESTRICTED, conversation, action="pause")
    await tighten(world.policies)  # and the person is held tight from now on

    await process.web.goal_command(RESTRICTED, conversation, action="resume")

    round_run = await next_run(world, conversation)
    assert round_run != person_run
    assert await recorded(world.pool, round_run) == TIGHT
    assert await executing_with(world.pool, round_run) == ("low", "allowlist")


async def test_a_goal_the_person_resumes_stays_as_narrow_as_it_was_recorded_when_they_are_wider(
    world: SimpleNamespace,
) -> None:
    process = serve_with_goals(world)
    await tighten(world.policies)
    conversation, person_run = await person_turn(world, RESTRICTED)  # recorded tight
    await goal_in(world, conversation, person_run)
    await process.web.goal_command(RESTRICTED, conversation, action="pause")
    await relax(world.policies)  # the person is wide now

    await process.web.goal_command(RESTRICTED, conversation, action="resume")

    assert await recorded(world.pool, await next_run(world, conversation)) == TIGHT


async def test_a_resume_renews_what_nobody_had_confirmed_in_too_long_and_takes_the_workspaces_chosen(
    world: SimpleNamespace,
) -> None:
    clock = Clock()
    rules = rules_of(
        ("finance", ("finance", "legal")), clock=clock, age=world.policies.standing_age
    )
    process = serve_with_goals(world, access=rules)
    conversation, person_run = await finance_turn(
        process.web, world.store, workspaces=("finance", "legal")
    )
    session_id = await goal_in(world, conversation, person_run, owner=FINANCE_OWNER)
    clock.later(days=31)  # nobody has spoken for longer than an identity is trusted
    await process.driver.resume_after_restart()
    blocked = await world.goals.get(owner_id=FINANCE_OWNER, session_id=session_id)
    assert blocked is not None and blocked.phase is GoalPhase.BLOCKED
    assert blocked.blocked_reason == STANDING_EXPIRED_REASON.format(days=30)

    # The person is here: what they are now is what the round is read under, and the old time no longer counts.
    await process.web.goal_command(FINANCE, conversation, action="resume", workspaces=["finance"])

    round_run = await next_run_of(process.web, FINANCE_OWNER, conversation)
    assert round_run != person_run
    assert await confirmed_at_of(world.pool, round_run) == clock.now.isoformat()
    assert await workspaces_of(world.pool, round_run) == ["finance"]
    resumed = await world.goals.get(owner_id=FINANCE_OWNER, session_id=session_id)
    assert resumed is not None and resumed.phase is GoalPhase.ACTIVE


async def test_a_resume_over_workspaces_the_person_may_not_query_changes_nothing(
    world: SimpleNamespace,
) -> None:
    first = serve_with_goals(world, access=READS_BOTH)
    conversation, person_run = await finance_turn(
        first.web, world.store, workspaces=("finance", "legal")
    )
    session_id = await goal_in(world, conversation, person_run, owner=FINANCE_OWNER)
    await first.web.goal_command(FINANCE, conversation, action="pause")
    later = serve_with_goals(world, access=READS_FINANCE_ONLY)  # the rules no longer give legal

    # The conversation's own selection (finance and legal) is what a resume with none takes.
    with pytest.raises(AccessDeniedError):
        await later.web.goal_command(FINANCE, conversation, action="resume")

    paused = await world.goals.get(owner_id=FINANCE_OWNER, session_id=session_id)
    assert paused is not None and paused.phase is GoalPhase.PAUSED
    assert await next_run_of(later.web, FINANCE_OWNER, conversation) == person_run
    # And over a selection they may query it goes on.
    await later.web.goal_command(FINANCE, conversation, action="resume", workspaces=["finance"])
    assert await next_run_of(later.web, FINANCE_OWNER, conversation) != person_run


# ---------------------------------------------------------------------------
# A goal made with no workspaces chosen reads what the person may query
# ---------------------------------------------------------------------------


async def test_a_goal_made_with_no_selection_does_not_read_a_workspace_the_rules_withdrew(
    world: SimpleNamespace,
) -> None:
    first = serve_with_goals(world, access=READS_BOTH)
    conversation, person_run = await finance_turn(
        first.web, world.store, workspaces=("finance", "legal")
    )
    session_id = await first.web._goal_session(FINANCE_OWNER, conversation)  # noqa: SLF001
    assert session_id is not None
    later = serve_with_goals(world, access=READS_FINANCE_ONLY)

    # The route authorizes only the names the composer sent, and the service takes the conversation's own
    # for none: they are asked of the rules too, before the goal exists.
    with pytest.raises(AccessDeniedError):
        await later.web.goal_command(
            FINANCE, conversation, action="create", objective="read everything", max_rounds=2,
            workspaces=None,
        )  # fmt: skip
    assert await world.goals.get(owner_id=FINANCE_OWNER, session_id=session_id) is None
    assert await next_run_of(later.web, FINANCE_OWNER, conversation) == person_run


async def test_a_goal_made_in_a_conversation_with_no_turn_still_asks_the_rules(
    world: SimpleNamespace,
) -> None:
    process = serve_with_goals(world, access=READS_FINANCE_ONLY)
    fresh = await process.web.create(FINANCE)

    with pytest.raises(AccessDeniedError):
        await process.web.goal_command(
            FINANCE, fresh.conversation_id, action="create", objective="x", max_rounds=2,
            workspaces=["legal"],
        )  # fmt: skip


# ---------------------------------------------------------------------------
# Words the person queued while a Run worked
# ---------------------------------------------------------------------------


async def test_words_queued_by_a_person_held_tight_are_accepted_no_wider_than_they_were(
    world: SimpleNamespace,
) -> None:
    conversation, person_run = await person_turn(world, RESTRICTED)  # recorded wide
    await tighten(world.policies)
    await world.web.enqueue(
        RESTRICTED, conversation, "and then?"
    )  # the person is tight when they queue it

    assert await world.web.accept_queued_turn(
        OWNER, parent_run_id=person_run, workspaces=("default",)
    )

    queued = await next_run(world, conversation)
    assert await recorded(world.pool, queued) == TIGHT
    assert await executing_with(world.pool, queued) == ("low", "allowlist")


async def test_words_queued_by_a_person_nothing_holds_are_no_wider_than_the_conversation_was(
    world: SimpleNamespace,
) -> None:
    await tighten(world.policies)
    conversation, person_run = await person_turn(world, RESTRICTED)  # recorded tight
    await relax(world.policies)
    await world.web.enqueue(RESTRICTED, conversation, "and then?")  # wide when they queue it

    assert await world.web.accept_queued_turn(
        OWNER, parent_run_id=person_run, workspaces=("default",)
    )

    assert await recorded(world.pool, await next_run(world, conversation)) == TIGHT


async def test_words_a_person_queued_after_what_was_recorded_went_stale_are_not_refused_for_it(
    world: SimpleNamespace,
) -> None:
    clock = Clock()
    rules = rules_of(("finance", ("finance",)), clock=clock, age=world.policies.standing_age)
    web, _ = serve(world, access=rules)
    conversation, person_run = await finance_turn(web, world.store, workspaces=("finance",))
    clock.later(
        days=31
    )  # what the conversation recorded is older than an identity is trusted without them
    # The person is here, and says something while a Run works: they are who the turn is accepted for.
    await web.enqueue(FINANCE, conversation, "and then?")

    assert await web.accept_queued_turn(
        FINANCE_OWNER, parent_run_id=person_run, workspaces=("finance",)
    )

    started = await next_run_of(web, FINANCE_OWNER, conversation)
    assert await confirmed_at_of(world.pool, started) == clock.now.isoformat()


# ---------------------------------------------------------------------------
# A goal's first round held back by the owner's limit
# ---------------------------------------------------------------------------


async def test_a_first_round_the_limit_held_back_in_a_fresh_conversation_starts_when_a_place_frees(
    world: SimpleNamespace, caplog: pytest.LogCaptureFixture
) -> None:
    process = serve_with_goals(world)
    world.web = process.web  # hold_a_place submits through world.web
    await tighten(world.policies)  # the restricted group may have one Answer working
    holder = await hold_a_place(world)
    fresh = await process.web.create(RESTRICTED)
    goal = await process.web.goal_command(
        RESTRICTED, fresh.conversation_id, action="create", objective="draft the plan",
        max_rounds=3, workspaces=["default"],
    )  # fmt: skip
    assert goal is not None and goal.phase == str(GoalPhase.ACTIVE) and goal.rounds_started == 1
    pending = await process.web._store.pending_goal_round(OWNER, fresh.conversation_id)  # noqa: SLF001
    assert pending is not None and pending.policies == TIGHT, "held with what the person is under"

    # The look and the sweep find it waiting and say nothing misleading about it.
    waiting = await process.web._store.waiting_turns(OWNER, limit=10)  # noqa: SLF001
    assert [turn.conversation_id for turn in waiting] == [fresh.conversation_id]
    caplog.clear()
    await process.driver.resume_after_restart()
    await process.driver.resume_after_restart()
    assert "kept no record" not in caplog.text
    still = await world.goals.get(owner_id=OWNER, session_id=fresh.conversation_id)
    assert still is not None and still.rounds_started == 1, "no second round was admitted beside it"

    await settle(world.store, holder)
    await process.driver.settle(settled(holder))

    started = await next_run_of(process.web, OWNER, fresh.conversation_id)
    assert await recorded(world.pool, started) == TIGHT
    assert await process.web._store.pending_goal_round(OWNER, fresh.conversation_id) is None  # noqa: SLF001
    final = await world.goals.get(owner_id=OWNER, session_id=fresh.conversation_id)
    assert final is not None and final.rounds_started == 1


async def test_a_first_round_chosen_independent_is_not_held_for_a_place(
    world: SimpleNamespace,
) -> None:
    process = serve_with_goals(world)
    world.web = process.web
    await tighten(world.policies)
    await hold_a_place(world)
    fresh = await process.web.create(RESTRICTED)

    from dlightrag.agent_modules.goals.goal import GoalError

    with pytest.raises(GoalError):  # the choice cannot be given to a round that starts later
        await process.web.goal_command(
            RESTRICTED, fresh.conversation_id, action="create", objective="x", max_rounds=3,
            workspaces=["default"], independent=True,
        )  # fmt: skip
    assert await world.goals.get(owner_id=OWNER, session_id=fresh.conversation_id) is None


async def test_the_age_an_administrator_sets_is_what_a_resume_is_judged_by(
    world: SimpleNamespace,
) -> None:
    # A person's own confirmation is never older than the age: writing it small refuses nothing they start.
    clock = Clock()
    rules = rules_of(("finance", ("finance",)), clock=clock, age=world.policies.standing_age)
    web, _ = serve(world, access=rules)
    await world.policies.write(STANDING, {"max_age_days": 1}, "admin")
    conversation, _run = await finance_turn(web, world.store, workspaces=("finance",))
    clock.later(days=10)

    spoken = await web.start_answer(
        FINANCE, conversation_id=conversation, submission_id=str(uuid.uuid7()), query="here",
        workspaces=("finance",),
    )  # fmt: skip

    assert isinstance(spoken, WebAnswerSubmission)
    assert await confirmed_at_of(world.pool, spoken.run.run_id) == clock.now.isoformat()


# ---------------------------------------------------------------------------
# What waits: the look reads past what only waits, and a refusal is kept and told once
# ---------------------------------------------------------------------------


class Told:
    """Where the Notices are raised."""

    def __init__(self) -> None:
        self.drafts: list[Any] = []

    async def raise_notice(self, draft: Any) -> None:
        self.drafts.append(draft)


async def refused_wakes_then_a_startable_queue(
    world: SimpleNamespace, refused: int
) -> tuple[SimpleNamespace, str, str, list[str]]:
    """``refused`` conversations of the owner's that read only ``legal`` and wait on a wake, older than one that
    reads ``finance`` and holds queued words; then the rules stop giving the owner ``legal``."""
    first = serve_with_goals(world, access=READS_BOTH)
    _, sender_run = await finance_turn(first.web, world.store, workspaces=("finance",))
    legal: list[str] = []
    for _ in range(refused):
        legal_conversation, _ = await finance_turn(first.web, world.store, workspaces=("legal",))
        legal.append(legal_conversation)
        await world.messages.append(
            owner_id=FINANCE_OWNER, run_id=sender_run, conversation_id=legal_conversation,
            text="ping", wake=True, woken_run=False, limits=ROOMY,
        )  # fmt: skip
    startable, startable_run = await finance_turn(first.web, world.store, workspaces=("finance",))
    await first.web.enqueue(FINANCE, startable, "and then?")
    return serve_with_goals(world, access=READS_FINANCE_ONLY), startable, startable_run, legal


@pytest.mark.parametrize("refused", [49, 51])
async def test_conversations_the_rules_refuse_do_not_hide_a_turn_that_could_start_behind_them(
    world: SimpleNamespace, refused: int
) -> None:
    later, startable, startable_run, _ = await refused_wakes_then_a_startable_queue(world, refused)

    started = await later.web.start_waiting_turns(FINANCE_OWNER)

    # The page that held only refused conversations was read past, and the one behind them was found.
    assert started == 1
    assert await next_run_of(later.web, FINANCE_OWNER, startable) != startable_run


async def test_what_the_rules_refused_is_kept_and_skipped_until_the_rules_or_what_waits_change(
    world: SimpleNamespace,
) -> None:
    later, _startable, sender_run, legal = await refused_wakes_then_a_startable_queue(world, 3)
    fingerprint = await later.web._answers.runs.rules_fingerprint()  # noqa: SLF001
    still = (fingerprint, "unrecorded")

    async def waiting() -> set[str]:
        page = await later.web._store.waiting_turns(  # noqa: SLF001
            FINANCE_OWNER, limit=100, refused_under=still
        )
        return {turn.conversation_id for turn in page}

    assert set(legal) <= await waiting()
    await later.web.start_waiting_turns(FINANCE_OWNER)
    # Refused under these rules, with the Run each has now: not looked at again.
    assert not set(legal) & await waiting()
    assert await later.web._store.owners_with_waiting_turns(refused_under=still) == ()  # noqa: SLF001
    # Under other rules (written, or an age changed) they are looked at again.
    assert set(legal) <= {
        turn.conversation_id
        for turn in await later.web._store.waiting_turns(  # noqa: SLF001
            FINANCE_OWNER, limit=100, refused_under=("another-rules", "unrecorded")
        )
    }
    # And so is one that something new arrives in.
    await world.messages.append(
        owner_id=FINANCE_OWNER, run_id=sender_run, conversation_id=legal[0],
        text="again", wake=True, woken_run=False, limits=ROOMY,
    )  # fmt: skip
    assert legal[0] in await waiting()
    # The rules give it back, and what waited starts.
    back = serve_with_goals(world, access=READS_BOTH)
    assert await back.web.start_waiting_turns(FINANCE_OWNER) >= 1


async def test_the_owner_is_told_of_a_refusal_once_however_many_processes_look_and_restart(
    world: SimpleNamespace,
) -> None:
    first = serve_with_goals(world, access=READS_BOTH)
    _, sender_run = await finance_turn(first.web, world.store, workspaces=("finance",))
    conversation, _ = await finance_turn(first.web, world.store, workspaces=("legal",))
    await world.messages.append(
        owner_id=FINANCE_OWNER, run_id=sender_run, conversation_id=conversation, text="ping",
        wake=True, woken_run=False, limits=ROOMY,
    )  # fmt: skip
    told = Told()

    for _ in range(3):  # a process that is started again over the same rows, each time
        process = serve_with_goals(world, access=READS_FINANCE_ONLY, notices=told)
        assert await process.web.wake_for_messages(FINANCE_OWNER, conversation) == "delivered"
        await process.driver.resume_after_restart()

    assert [(draft.type, draft.audience.owner_id) for draft in told.drafts] == [
        ("conversation.turn_refused", FINANCE_OWNER)
    ]
    # What changes the conversation (a turn, a new message) makes the next refusal news again.
    await world.messages.append(
        owner_id=FINANCE_OWNER, run_id=sender_run, conversation_id=conversation, text="again",
        wake=True, woken_run=False, limits=ROOMY,
    )  # fmt: skip
    await serve_with_goals(world, access=READS_FINANCE_ONLY, notices=told).web.wake_for_messages(
        FINANCE_OWNER, conversation
    )
    assert len(told.drafts) == 2


async def test_a_wake_is_waiting_from_the_message_to_the_turn_that_follows_it_and_never_in_an_independent_conversation(
    world: SimpleNamespace,
) -> None:
    conversation, _ = await person_turn(world, RESTRICTED)
    _, sender_run = await person_turn(world, FREE)
    store = world.web._store  # noqa: SLF001

    async def waiting_wake() -> bool:
        async with world.pool.acquire() as conn:
            return bool(
                await conn.fetchval(
                    "SELECT wake_since IS NOT NULL FROM web_conversations WHERE conversation_id = $1::uuid",
                    conversation,
                )
            )

    assert not await waiting_wake()
    await world.messages.append(
        owner_id=OWNER, run_id=sender_run, conversation_id=conversation, text="ping",
        wake=True, woken_run=False, limits=ROOMY,
    )  # fmt: skip
    assert await waiting_wake()
    assert OWNER in await store.owners_with_waiting_turns()
    # A message that asks for no turn waits for none.
    quiet, _ = await person_turn(world, RESTRICTED)
    await world.messages.append(
        owner_id=OWNER, run_id=sender_run, conversation_id=quiet, text="fyi",
        wake=False, woken_run=False, limits=ROOMY,
    )  # fmt: skip
    async with world.pool.acquire() as conn:
        assert await conn.fetchval(
            "SELECT wake_since IS NULL FROM web_conversations WHERE conversation_id = $1::uuid",
            quiet,
        )
    # The turn that follows answers it.
    _, _ = await person_turn(world, RESTRICTED, conversation)
    assert not await waiting_wake()
    assert OWNER not in await store.owners_with_waiting_turns()
