# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Integration tests for Schedules and their Fires on PostgreSQL (ADR 0103).

The queue is the database, so the contract worth testing is the one only a database can keep: that
two processes claiming at the same moment write one Fire for a slot, that a Fire's ending and its
Schedule's pause are one transaction, that Fires trim and cascade, and that the spend the Run
Inspector states for a Run is the spend a Schedule is held to. Every test runs in a throwaway
database; skipped if PostgreSQL is unavailable.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import asyncpg
import pytest

from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
from dlightrag.adapters.postgres.runtime.schedules import PGScheduleStore, PGSessionWork
from dlightrag.application.access.principal import UserContext, owner_id_from_user
from dlightrag.application.schedules.cadence import Cadence, CronExpression
from dlightrag.application.schedules.errors import ScheduleLimitError, ScheduleTriggerLimitError
from dlightrag.application.schedules.model import (
    CheckResult,
    FireOrigin,
    FirePlan,
    FireState,
    Schedule,
    ScheduleState,
    Target,
    plan_check,
    plan_due,
)
from dlightrag.application.schedules.store import (
    OWNER_IDENTITY_FRESH_FOR,
    CheckEntry,
    TriggerRate,
)
from tests.support.pg import PG_CONN_KWARGS, drop_database, skip_without_postgres
from tests.support.schedules import manual_fire

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

NOW = datetime(2026, 12, 7, 12, 0, 20, tzinfo=UTC)

#: How long a claim holds a Schedule that carries a check command.
LEASE = timedelta(minutes=3)
USER = UserContext(
    user_id="dave", auth_mode="jwt", claims={"iss": "https://issuer", "groups": ["a"]}
)
OWNER = owner_id_from_user(USER)
OTHER = UserContext(user_id="erin", auth_mode="jwt", claims={"iss": "https://issuer"})


@pytest.fixture
async def db_name() -> AsyncIterator[str]:
    await skip_without_postgres()
    name = f"dlightrag_schedules_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(**PG_CONN_KWARGS)
    try:
        await admin.execute(f'CREATE DATABASE "{name}"')
    finally:
        await admin.close()
    try:
        yield name
    finally:
        await drop_database(name)


@pytest.fixture
async def pool(db_name: str) -> AsyncIterator[Any]:
    created = await asyncpg.create_pool(
        **{**PG_CONN_KWARGS, "database": db_name}, min_size=1, max_size=12
    )
    try:
        yield created
    finally:
        await created.close()


@pytest.fixture
async def store(pool: Any) -> PGScheduleStore:
    await PGRunStore(pool=pool).initialize()
    return PGScheduleStore(pool=pool)


def _schedule(
    *,
    cron: str = "0 * * * *",
    owner: str = OWNER,
    now: datetime = NOW - timedelta(hours=2),
    independent: bool = False,
) -> Schedule:
    return Schedule.create(
        owner_id=owner,
        principal=USER,
        name="Weekly review",
        prompt="Summarize.",
        workspaces=["alpha", "beta"],
        target=Target.NEW_CONVERSATION,
        cadence=Cadence("UTC", CronExpression.parse(cron), None),
        max_tokens_per_day=1_000,
        now=now,
        independent=independent,
    )


def _plan(now: datetime = NOW) -> Any:
    return lambda schedule: plan_due(schedule.cadence, schedule.next_fire_at or now, now)


async def _fires(pool: Any, schedule: Schedule) -> list[Any]:
    async with pool.acquire() as conn:
        return await conn.fetch(
            "SELECT * FROM dlightrag_schedule_fires WHERE schedule_id = $1::uuid ORDER BY slot",
            schedule.schedule_id,
        )


async def _user_of(store: PGScheduleStore, owner_id: str) -> UserContext | None:
    identity = await store.principal_of(owner_id)
    return None if identity is None else identity.user


async def test_an_owner_keeps_one_identity_that_the_next_human_turn_replaces(
    store: PGScheduleStore, pool: Any
) -> None:
    assert await store.principal_of(OWNER) is None

    await store.remember_principal(OWNER, USER)
    await store.remember_principal("someone-else", OTHER)
    assert await _user_of(store, OWNER) == USER

    later = UserContext(user_id="dave", auth_mode="jwt", claims={"iss": "https://issuer", "x": 2})
    await store.remember_principal(OWNER, later)

    assert await _user_of(store, OWNER) == later
    assert await _user_of(store, "someone-else") == OTHER

    # An identity no turn has refreshed for a day is no one's latest turn: the Agent acts under none.
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_owner_principals SET updated_at = NOW() - INTERVAL '2 days' "
            "WHERE owner_id = $1",
            OWNER,
        )
    assert await store.principal_of(OWNER) is None
    async with pool.acquire() as conn:
        rows = await conn.fetchval(
            "SELECT count(*) FROM dlightrag_owner_principals WHERE owner_id = $1", OWNER
        )
    assert rows == 1


async def test_the_identity_says_when_a_human_turn_presented_it_and_a_day_is_the_whole_of_its_life(
    store: PGScheduleStore, pool: Any
) -> None:
    await store.remember_principal(OWNER, USER)
    async with pool.acquire() as conn:
        written = await conn.fetchval(
            "SELECT updated_at FROM dlightrag_owner_principals WHERE owner_id = $1", OWNER
        )

    identity = await store.principal_of(OWNER)
    assert identity is not None and identity.confirmed_at == written

    # The same constant is how long it is read and how long it is kept: a minute inside the day it is
    # the latest turn; at the day, it is neither read nor kept when another owner's turn is written.
    inside = OWNER_IDENTITY_FRESH_FOR - timedelta(minutes=1)
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_owner_principals SET updated_at = NOW() - $2::interval "
            "WHERE owner_id = $1",
            OWNER,
            inside,
        )
    assert await _user_of(store, OWNER) == USER
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_owner_principals SET updated_at = NOW() - $2::interval "
            "WHERE owner_id = $1",
            OWNER,
            OWNER_IDENTITY_FRESH_FOR + timedelta(minutes=1),
        )
    assert await store.principal_of(OWNER) is None
    await store.remember_principal("someone-else", OTHER)
    async with pool.acquire() as conn:
        kept = await conn.fetch("SELECT owner_id FROM dlightrag_owner_principals")
    assert [row["owner_id"] for row in kept] == ["someone-else"]


async def test_keeping_an_identity_drops_the_records_nobody_can_use_any_more(
    store: PGScheduleStore, pool: Any
) -> None:
    other = owner_id_from_user(OTHER)
    await store.remember_principal(other, OTHER)
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_owner_principals SET updated_at = NOW() - INTERVAL '2 days'"
        )

    await store.remember_principal(OWNER, USER)

    async with pool.acquire() as conn:
        kept = await conn.fetch("SELECT owner_id FROM dlightrag_owner_principals")
    assert [row["owner_id"] for row in kept] == [OWNER]


async def test_a_schedule_says_who_last_wrote_it_and_only_three_values_hold(
    store: PGScheduleStore, pool: Any
) -> None:
    made = await store.create(replace(_schedule(), changed_by="agent"), max_active=20)
    assert made.changed_by == "agent"

    paused = await store.pause(OWNER, made.schedule_id, reason=None)
    assert paused is not None and paused.changed_by == "agent"
    edited = await store.edit(replace(paused, changed_by="owner"), reschedule=False)
    assert edited is not None and edited.changed_by == "owner"
    await store.pause(OWNER, made.schedule_id, reason=None)
    resumed = await store.resume(
        OWNER, made.schedule_id, principal=USER, max_active=20, changed_by="agent"
    )
    assert resumed is not None and resumed.changed_by == "agent"
    assert (await store.get(OWNER, made.schedule_id)) == resumed
    # The deployment's own one-off Schedules (ADR 0126) say so, and read back as such.
    deployed = await store.create(replace(_schedule(), changed_by="system"), max_active=20)
    assert deployed.changed_by == "system"
    assert (await store.get(OWNER, deployed.schedule_id)) == deployed

    async with pool.acquire() as conn:
        with pytest.raises(asyncpg.CheckViolationError, match="changed_by_check"):
            await conn.execute(
                "UPDATE dlightrag_schedules SET changed_by = 'script' WHERE schedule_id = $1::uuid",
                made.schedule_id,
            )


async def test_a_schedule_round_trips_with_the_identity_it_acts_as(store: PGScheduleStore) -> None:
    created = await store.create(_schedule(), max_active=20)

    loaded = await store.get(OWNER, created.schedule_id)

    assert loaded == created
    assert loaded is not None
    assert loaded.principal == USER
    assert loaded.workspaces == ("alpha", "beta")
    assert loaded.cadence.cron == "0 * * * *"
    assert await store.get(owner_id_from_user(OTHER), created.schedule_id) is None
    assert await store.list(OWNER) == (created,)
    assert await store.list(owner_id_from_user(OTHER)) == ()


async def test_a_schedule_is_independent_as_it_was_made_and_no_statement_changes_it(
    store: PGScheduleStore, pool: Any
) -> None:
    alone = await store.create(_schedule(independent=True), max_active=20)
    plain = await store.create(_schedule(cron="30 * * * *"), max_active=20)

    assert (await store.get(OWNER, alone.schedule_id)) == alone and alone.independent is True
    assert plain.independent is False
    # An edit that carries another value for it is not written: the row keeps what it was made as.
    for schedule, claimed in ((alone, False), (plain, True)):
        edited = replace(
            schedule.edit(principal=USER, now=NOW, name="Renamed"), independent=claimed
        )
        kept = await store.edit(edited, reschedule=False)
        assert kept is not None and kept.name == "Renamed"
        assert kept.independent is schedule.independent
    paused = await store.pause(OWNER, alone.schedule_id, reason="stop")
    resumed = await store.resume(OWNER, alone.schedule_id, principal=USER, max_active=20)
    assert paused is not None and paused.independent is True
    assert resumed is not None and resumed.independent is True
    async with pool.acquire() as conn:
        stored = await conn.fetchval(
            "SELECT independent FROM dlightrag_schedules WHERE schedule_id = $1::uuid",
            alone.schedule_id,
        )
    assert stored is True


async def test_the_stores_now_is_the_databases_clock_in_utc(
    pool: Any, store: PGScheduleStore
) -> None:
    async with pool.acquire() as conn:
        database_now = await conn.fetchval("SELECT now()")

    stored = await store.now()

    assert stored.utcoffset() == timedelta(0)
    assert abs(stored - database_now) < timedelta(seconds=5)


async def test_two_processes_claiming_at_once_write_one_fire_for_a_slot(
    store: PGScheduleStore, pool: Any
) -> None:
    created = await store.create(_schedule(), max_active=20)
    assert created.next_fire_at is not None and created.next_fire_at < NOW

    claims = await asyncio.gather(
        *(
            store.claim_due(
                NOW, limit=20, check_slots=10, fires_kept=200, check_lease=LEASE, plan=_plan()
            )
            for _ in range(8)
        )
    )

    started = [due for claim in claims for due in claim.due]
    rows = await _fires(pool, created)
    # Two slots were due (11:00 and 12:00): one gap, and the latest, claimed by one process only.
    assert sorted(str(row["state"]) for row in rows) == ["missed", "pending"]
    assert len(started) == 1
    assert started[0].fire.slot == datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
    assert started[0].schedule.next_fire_at == datetime(2026, 12, 7, 13, 0, tzinfo=UTC)
    reloaded = await store.get(OWNER, created.schedule_id)
    assert reloaded is not None
    assert reloaded.next_fire_at == datetime(2026, 12, 7, 13, 0, tzinfo=UTC)


async def test_the_same_slot_cannot_hold_two_fires(store: PGScheduleStore) -> None:
    created = await store.create(_schedule(), max_active=20)

    first = await manual_fire(store, created, NOW, fires_kept=200)
    second = await manual_fire(store, created, NOW, fires_kept=200)

    assert first is not None and first.fire.state is FireState.PENDING
    assert second is None


async def test_a_single_time_completes_only_when_its_fire_started_a_run(
    store: PGScheduleStore,
) -> None:
    at = NOW - timedelta(minutes=5)
    once = Schedule.create(
        owner_id=OWNER,
        principal=USER,
        name="Once",
        prompt="Just once.",
        workspaces=["alpha"],
        target=Target.SAME_CONVERSATION,
        cadence=Cadence("UTC", None, at),
        max_tokens_per_day=1_000,
        now=at - timedelta(hours=1),
    )
    created = await store.create(once, max_active=20)

    claim = await store.claim_due(
        NOW, limit=20, check_slots=10, fires_kept=200, check_lease=LEASE, plan=_plan()
    )

    assert [due.fire.slot for due in claim.due] == [at]
    in_flight = await store.get(OWNER, created.schedule_id)
    assert in_flight is not None
    assert (in_flight.state, in_flight.next_fire_at) == (ScheduleState.ACTIVE, None)
    assert (
        await store.claim_due(
            NOW, limit=20, check_slots=10, fires_kept=200, check_lease=LEASE, plan=_plan()
        )
    ).schedules == 0

    await store.finish_fire(
        OWNER,
        claim.due[0].fire.fire_id,
        expected=(FireState.PENDING,),
        state=FireState.STARTED,
        run_id=str(uuid.uuid4()),
        failure_streak=3,
    )
    done = await store.get(OWNER, created.schedule_id)
    assert done is not None
    assert (done.state, done.next_fire_at) == (ScheduleState.COMPLETED, None)


async def test_a_single_time_whose_fire_started_nothing_waits_paused_with_the_reason(
    store: PGScheduleStore,
) -> None:
    at = NOW - timedelta(minutes=5)
    once = Schedule.create(
        owner_id=OWNER,
        principal=USER,
        name="Once",
        prompt="Just once.",
        workspaces=["alpha"],
        target=Target.NEW_CONVERSATION,
        cadence=Cadence("UTC", None, at),
        max_tokens_per_day=1_000,
        now=at - timedelta(hours=1),
    )
    created = await store.create(once, max_active=20)
    claim = await store.claim_due(
        NOW, limit=20, check_slots=10, fires_kept=200, check_lease=LEASE, plan=_plan()
    )

    await store.finish_fire(
        OWNER,
        claim.due[0].fire.fire_id,
        expected=(FireState.PENDING,),
        state=FireState.SKIPPED_BUSY,
        reason="its conversation is already working on another run",
        failure_streak=3,
    )

    waiting = await store.get(OWNER, created.schedule_id)
    assert waiting is not None
    assert (waiting.state, waiting.next_fire_at) == (ScheduleState.PAUSED, None)
    assert waiting.pause_reason == "its conversation is already working on another run"


async def test_a_single_time_that_was_too_late_when_claimed_is_paused_at_once(
    store: PGScheduleStore,
) -> None:
    at = NOW - timedelta(hours=3)
    once = Schedule.create(
        owner_id=OWNER,
        principal=USER,
        name="Once",
        prompt="Just once.",
        workspaces=["alpha"],
        target=Target.NEW_CONVERSATION,
        cadence=Cadence("UTC", None, at),
        max_tokens_per_day=1_000,
        now=at - timedelta(hours=1),
    )
    created = await store.create(once, max_active=20)

    claim = await store.claim_due(
        NOW, limit=20, check_slots=10, fires_kept=200, check_lease=LEASE, plan=_plan()
    )

    assert claim.due == ()
    waiting = await store.get(OWNER, created.schedule_id)
    assert waiting is not None and waiting.state is ScheduleState.PAUSED
    assert "too late" in (waiting.pause_reason or "")


async def test_a_paused_schedule_is_not_claimed_and_resume_keeps_its_place(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_schedule(), max_active=20)
    paused = await store.pause(OWNER, created.schedule_id, reason="paused by its owner")
    assert paused is not None and paused.state is ScheduleState.PAUSED
    assert paused.next_fire_at == created.next_fire_at

    assert (
        await store.claim_due(
            NOW, limit=20, check_slots=10, fires_kept=200, check_lease=LEASE, plan=_plan()
        )
    ).schedules == 0
    assert await store.pause(OWNER, created.schedule_id, reason="again") is None

    resumed = await store.resume(OWNER, created.schedule_id, principal=OTHER, max_active=20)
    assert resumed is not None
    assert (resumed.state, resumed.pause_reason, resumed.principal) == (
        ScheduleState.ACTIVE,
        None,
        OTHER,
    )
    assert resumed.next_fire_at == created.next_fire_at
    assert (
        await store.claim_due(
            NOW, limit=20, check_slots=10, fires_kept=200, check_lease=LEASE, plan=_plan()
        )
    ).schedules == 1


async def test_the_schedules_the_platform_paused_are_every_owners_that_hold_a_reason(
    store: PGScheduleStore,
) -> None:
    by_platform = await store.create(_schedule(), max_active=20)
    by_owner = await store.create(_schedule(), max_active=20)
    other = await store.create(_schedule(owner=owner_id_from_user(OTHER)), max_active=20)
    still_active = await store.create(_schedule(), max_active=20)
    await store.pause(OWNER, by_platform.schedule_id, reason="it failed three times in a row")
    await store.pause(OWNER, by_owner.schedule_id, reason=None)
    await store.pause(other.owner_id, other.schedule_id, reason="over its ceiling")

    paused = await store.platform_paused()

    assert {item.schedule_id for item in paused} == {by_platform.schedule_id, other.schedule_id}
    assert still_active.schedule_id not in {item.schedule_id for item in paused}
    await store.resume(OWNER, by_platform.schedule_id, principal=USER, max_active=20)
    assert {item.schedule_id for item in await store.platform_paused()} == {other.schedule_id}


async def test_an_owner_holds_at_most_the_allowed_active_schedules(store: PGScheduleStore) -> None:
    first = await store.create(_schedule(), max_active=2)
    await store.create(_schedule(), max_active=2)
    with pytest.raises(ScheduleLimitError):
        await store.create(_schedule(), max_active=2)
    # Another owner is not counted, and a paused Schedule makes room that resume then needs back.
    await store.create(_schedule(owner=owner_id_from_user(OTHER)), max_active=2)
    await store.pause(OWNER, first.schedule_id, reason="paused by its owner")
    await store.create(_schedule(), max_active=2)
    with pytest.raises(ScheduleLimitError):
        await store.resume(OWNER, first.schedule_id, principal=USER, max_active=2)


async def test_an_edit_moves_the_next_slot_only_when_asked(store: PGScheduleStore) -> None:
    created = await store.create(_schedule(), max_active=20)
    renamed = created.edit(principal=OTHER, now=NOW, name="Renamed")

    kept = await store.edit(renamed, reschedule=False)

    assert kept is not None
    assert (kept.name, kept.principal, kept.next_fire_at) == (
        "Renamed",
        OTHER,
        created.next_fire_at,
    )
    moved = created.edit(
        principal=USER,
        now=NOW,
        cadence=Cadence("UTC", CronExpression.parse("30 9 * * *"), None),
    )
    rescheduled = await store.edit(moved, reschedule=True)
    assert rescheduled is not None
    assert rescheduled.next_fire_at == datetime(2026, 12, 8, 9, 30, tzinfo=UTC)


async def test_fires_beyond_the_kept_number_are_trimmed_and_a_delete_takes_them_all(
    store: PGScheduleStore, pool: Any
) -> None:
    created = await store.create(_schedule(), max_active=20)
    for hour in range(5):
        await manual_fire(store, created, NOW - timedelta(days=1, hours=hour), fires_kept=200)

    await store.claim_due(
        NOW, limit=20, check_slots=10, fires_kept=3, check_lease=LEASE, plan=_plan()
    )

    slots = [row["slot"] for row in await _fires(pool, created)]
    assert len(slots) == 3
    assert slots[-1] == datetime(2026, 12, 7, 12, 0, tzinfo=UTC)

    assert await store.delete(OWNER, created.schedule_id) is True
    assert await _fires(pool, created) == []
    assert await store.delete(OWNER, created.schedule_id) is False


async def _end(
    store: PGScheduleStore,
    schedule: Schedule,
    slot: datetime,
    state: FireState,
    *,
    pause_reason: str | None = None,
) -> None:
    """Write a manual Fire for ``slot`` and end it in ``state``, as the firing rules would."""
    due = await manual_fire(store, schedule, slot, fires_kept=200)
    assert due is not None
    if state is FireState.SUCCEEDED:
        await store.finish_fire(
            OWNER,
            due.fire.fire_id,
            expected=(FireState.PENDING,),
            state=FireState.STARTED,
            run_id=str(uuid.uuid4()),
            failure_streak=3,
        )
        expected = (FireState.STARTED,)
    else:
        expected = (FireState.PENDING,)
    ended = await store.finish_fire(
        OWNER,
        due.fire.fire_id,
        expected=expected,
        state=state,
        reason=f"{state} at {slot:%H:%M}",
        pause_reason=pause_reason,
        failure_streak=3,
    )
    assert ended is not None and ended.state is state


async def test_three_bad_endings_in_a_row_pause_the_schedule_and_a_success_resets_the_count(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_schedule(), max_active=20)
    base = NOW - timedelta(days=1)
    for step, state in enumerate((FireState.FAILED, FireState.FAILED, FireState.SUCCEEDED)):
        await _end(store, created, base + timedelta(minutes=step), state)
    after_success = await store.get(OWNER, created.schedule_id)
    assert after_success is not None and after_success.state is ScheduleState.ACTIVE

    # A skip is neither a bad ending nor a break in the streak.
    await _end(store, created, base + timedelta(minutes=3), FireState.FAILED)
    await _end(store, created, base + timedelta(minutes=4), FireState.SKIPPED_BUSY)
    await _end(store, created, base + timedelta(minutes=5), FireState.REFUSED)
    still = await store.get(OWNER, created.schedule_id)
    assert still is not None and still.state is ScheduleState.ACTIVE
    await _end(store, created, base + timedelta(minutes=6), FireState.FAILED)

    paused = await store.get(OWNER, created.schedule_id)
    assert paused is not None
    assert paused.state is ScheduleState.PAUSED
    assert paused.pause_reason is not None
    assert "last 3 fires failed or were refused" in paused.pause_reason
    assert "failed at" in paused.pause_reason


async def test_a_refusal_the_owner_must_fix_pauses_at_once_with_its_reason(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_schedule(), max_active=20)

    await _end(store, created, NOW, FireState.REFUSED, pause_reason="no readable workspace")

    paused = await store.get(OWNER, created.schedule_id)
    assert paused is not None
    assert (paused.state, paused.pause_reason) == (ScheduleState.PAUSED, "no readable workspace")


async def test_a_fire_moves_once_and_a_started_fire_keeps_its_schedules_conversation(
    store: PGScheduleStore,
) -> None:
    same = Schedule.create(
        owner_id=OWNER,
        principal=USER,
        name="Same",
        prompt="Again.",
        workspaces=["alpha"],
        target=Target.SAME_CONVERSATION,
        cadence=Cadence("UTC", CronExpression.parse("0 * * * *"), None),
        max_tokens_per_day=1_000,
        now=NOW,
    )
    created = await store.create(same, max_active=20)
    due = await manual_fire(store, created, NOW, fires_kept=200)
    assert due is not None
    run_id, conversation_id = str(uuid.uuid4()), str(uuid.uuid4())

    started = await store.finish_fire(
        OWNER,
        due.fire.fire_id,
        expected=(FireState.PENDING,),
        state=FireState.STARTED,
        run_id=run_id,
        conversation_id=conversation_id,
        failure_streak=3,
    )
    again = await store.finish_fire(
        OWNER,
        due.fire.fire_id,
        expected=(FireState.PENDING,),
        state=FireState.SKIPPED_BUSY,
        failure_streak=3,
    )

    assert started is not None and (started.run_id, started.conversation_id) == (
        run_id,
        conversation_id,
    )
    assert again is None
    kept = await store.get(OWNER, created.schedule_id)
    assert kept is not None and kept.conversation_id == conversation_id
    found = await store.fire_for_run(OWNER, run_id)
    assert found is not None and found.fire_id == due.fire.fire_id
    assert await store.fire_for_run(owner_id_from_user(OTHER), run_id) is None
    # A Fire is also found by its own id, which a goal round names it by, and only by its owner.
    by_id = await store.get_fire(OWNER, due.fire.fire_id)
    assert by_id is not None and by_id.run_id == run_id
    assert await store.get_fire(owner_id_from_user(OTHER), due.fire.fire_id) is None
    assert await store.get_fire(OWNER, str(uuid.uuid4())) is None
    # The line a Fire's Run told its owner is kept on the Fire, the newest over an older one, and a
    # Fire reads none until its Run says one.
    assert by_id.flag_message is None
    await store.record_flag(OWNER, due.fire.fire_id, "Results are now due 15 Feb.")
    await store.record_flag(OWNER, due.fire.fire_id, "Results moved again.")
    await store.record_flag(owner_id_from_user(OTHER), due.fire.fire_id, "not yours")
    flagged = await store.get_fire(OWNER, due.fire.fire_id)
    assert flagged is not None and flagged.flag_message == "Results moved again."
    previous = await store.previous_fire(OWNER, created.schedule_id, NOW + timedelta(hours=1))
    assert previous is not None and previous.fire_id == due.fire.fire_id
    assert await store.previous_fire(OWNER, created.schedule_id, NOW) is None


async def test_a_runs_own_changes_are_kept_on_the_schedule_and_the_fire(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_schedule(), max_active=20)
    due = await manual_fire(store, created, NOW, fires_kept=200)
    assert due is not None
    look = NOW + timedelta(days=30)

    moved = await store.edit(
        replace(
            created,
            next_fire_at=look,
            change_reason="Results are due on the 15th.",
            changed_by="agent",
        ),
        reschedule=True,
    )
    assert moved is not None
    assert (moved.next_fire_at, moved.change_reason, moved.changed_by) == (
        look,
        "Results are due on the 15th.",
        "agent",
    )
    assert moved.principal == USER and moved.principal_stamped_at == created.principal_stamped_at
    await store.record_plan(
        OWNER, due.fire.fire_id, FirePlan("next", look, "Results are due on the 15th.")
    )
    fire = await store.get_fire(OWNER, due.fire.fire_id)
    assert fire is not None and fire.plan == FirePlan("next", look, "Results are due on the 15th.")

    # The owner's own edit says nothing of the Run's reason any more.
    edited = await store.edit(replace(moved, name="Renamed", change_reason=None), reschedule=False)
    assert edited is not None and edited.change_reason is None

    paused = await store.pause(
        OWNER, created.schedule_id, reason=None, note="Waiting for the owner."
    )
    assert paused is not None
    assert (paused.state, paused.pause_reason, paused.change_reason) == (
        ScheduleState.PAUSED,
        None,
        "Waiting for the owner.",
    )
    assert [item.schedule_id for item in await store.platform_paused()] == []  # no platform notice
    ended = await store.end(OWNER, created.schedule_id, note="The results are out.")
    assert ended is not None
    assert (ended.state, ended.next_fire_at, ended.change_reason) == (
        ScheduleState.COMPLETED,
        None,
        "The results are out.",
    )
    assert await store.end(OWNER, created.schedule_id, note="again") is None
    assert await store.end(owner_id_from_user(OTHER), created.schedule_id, note="not yours") is None


async def test_pending_fires_are_retried_once_per_lease_and_started_ones_are_swept(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_schedule(), max_active=20)
    claim = await store.claim_due(
        NOW, limit=20, check_slots=10, fires_kept=200, check_lease=LEASE, plan=_plan()
    )
    (due,) = claim.due

    assert (
        await store.claim_pending(NOW + timedelta(seconds=30), lease=timedelta(minutes=1), limit=10)
        == ()
    )
    retried = await asyncio.gather(
        *(
            store.claim_pending(NOW + timedelta(minutes=2), lease=timedelta(minutes=1), limit=10)
            for _ in range(4)
        )
    )
    taken = [item for batch in retried for item in batch]
    assert [item.fire.fire_id for item in taken] == [due.fire.fire_id]
    assert taken[0].schedule.schedule_id == created.schedule_id

    await store.finish_fire(
        OWNER,
        due.fire.fire_id,
        expected=(FireState.PENDING,),
        state=FireState.STARTED,
        run_id=str(uuid.uuid4()),
        failure_streak=3,
    )
    swept = await store.unsettled_fires(
        older_than=datetime.now(UTC) + timedelta(minutes=1), limit=10
    )
    assert [fire.fire_id for fire in swept] == [due.fire.fire_id]
    assert (
        await store.unsettled_fires(older_than=datetime.now(UTC) - timedelta(days=1), limit=10)
        == ()
    )


async def test_fires_are_listed_newest_first_and_only_to_their_owner(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_schedule(), max_active=20)
    for hour in range(3):
        await manual_fire(store, created, NOW - timedelta(hours=hour), fires_kept=200)

    fires = await store.list_fires(OWNER, created.schedule_id, limit=2)

    assert fires is not None
    assert [fire.slot for fire in fires] == [NOW, NOW - timedelta(hours=1)]
    assert await store.list_fires(owner_id_from_user(OTHER), created.schedule_id, limit=2) is None
    older = await store.list_fires(
        OWNER, created.schedule_id, limit=2, before=NOW - timedelta(hours=1)
    )
    assert older is not None and [fire.slot for fire in older] == [NOW - timedelta(hours=2)]


_INSERT_RUN = """
INSERT INTO dlightrag_runs (
    owner_id, run_id, run_kind, lane, submitted_by, access_scope_kind, submission_key,
    accepted_input_json, request_fingerprint, status, result_json, retention_seconds,
    created_at, finished_at
)
VALUES ($1, $2::uuid, 'answer', 'query', $1, 'owner', $2, $3::jsonb, $2, 'succeeded', $4::jsonb,
        31536000, $5, $5)
"""

_INSERT_ROUTING = """
INSERT INTO dlightrag_answer_run_routing (
    owner_id, run_id, context_policy_revision, agent_session_id, agent_lane_id
)
VALUES ($1, $2::uuid, 'test', $3::uuid, 'main')
"""


async def _insert_run(
    pool: Any,
    *,
    session: str,
    at: datetime,
    usage: dict[str, Any],
    kind: str | None = None,
    owner: str = OWNER,
) -> str:
    run_id = str(uuid.uuid4())
    async with pool.acquire() as conn:
        await conn.execute(
            _INSERT_RUN,
            owner,
            run_id,
            json.dumps({"query": "q", "continuation_kind": kind} if kind else {"query": "q"}),
            json.dumps({"answer": "a", "usage": usage}),
            at,
        )
        await conn.execute(_INSERT_ROUTING, owner, run_id, session)
    return run_id


async def test_spend_is_what_the_inspector_states_for_the_fired_runs_and_their_goal_rounds(
    store: PGScheduleStore, pool: Any
) -> None:
    created = await store.create(_schedule(), max_active=20)
    session, other_session = str(uuid.uuid4()), str(uuid.uuid4())
    since = NOW - timedelta(hours=24)

    fired = await _insert_run(
        pool,
        session=session,
        at=NOW - timedelta(hours=5),
        usage={
            "usage_details": {"total_tokens": 100},
            "inclusive_usage_details": {"total_tokens": 400},
        },
    )
    flat = await _insert_run(
        pool, session=str(uuid.uuid4()), at=NOW - timedelta(hours=3), usage={"total_tokens": 7}
    )
    # Goal rounds the fired Run's Session ran afterwards are the Schedule's spend; a human turn in
    # the same Session, a round before the fire, another Session and another owner's are not.
    await _insert_run(
        pool,
        session=session,
        at=NOW - timedelta(hours=4),
        kind="goal_round",
        usage={"inclusive_usage_details": {"total_tokens": 1000}},
    )
    await _insert_run(
        pool,
        session=session,
        at=NOW - timedelta(hours=4),
        usage={"inclusive_usage_details": {"total_tokens": 5}},
    )
    await _insert_run(
        pool,
        session=session,
        at=NOW - timedelta(hours=6),
        kind="goal_round",
        usage={"inclusive_usage_details": {"total_tokens": 9}},
    )
    await _insert_run(
        pool,
        session=other_session,
        at=NOW - timedelta(hours=4),
        kind="goal_round",
        usage={"inclusive_usage_details": {"total_tokens": 9}},
    )
    await _insert_run(
        pool,
        session=session,
        at=NOW - timedelta(hours=4),
        kind="goal_round",
        usage={"inclusive_usage_details": {"total_tokens": 9}},
        owner=owner_id_from_user(OTHER),
    )
    for slot, run_id in ((NOW - timedelta(hours=5), fired), (NOW - timedelta(hours=3), flat)):
        due = await manual_fire(store, created, slot, fires_kept=200)
        assert due is not None
        await store.finish_fire(
            OWNER,
            due.fire.fire_id,
            expected=(FireState.PENDING,),
            state=FireState.STARTED,
            run_id=run_id,
            failure_streak=3,
        )

    assert await store.spent_tokens(OWNER, created.schedule_id, since=since) == 400 + 7 + 1000
    # A Run older than the window is out of it, and so is the round that followed only that Run.
    assert (
        await store.spent_tokens(OWNER, created.schedule_id, since=NOW - timedelta(hours=4))
        == 7 + 1000
    )
    assert await store.spent_tokens(OWNER, str(uuid.uuid4()), since=since) == 0


async def test_a_goal_schedule_keeps_its_round_cap_through_an_edit(store: PGScheduleStore) -> None:
    goal = Schedule.create(
        owner_id=OWNER,
        principal=USER,
        name="Goal review",
        prompt="Finish the review.",
        workspaces=["alpha"],
        target=Target.SAME_CONVERSATION,
        cadence=Cadence("UTC", CronExpression.parse("0 * * * *"), None),
        max_tokens_per_day=1_000,
        now=NOW,
        goal_max_rounds=4,
    )
    created = await store.create(goal, max_active=20)
    plain = await store.create(_schedule(), max_active=20)

    raised = await store.edit(
        created.edit(principal=USER, now=NOW, goal_max_rounds=9), reschedule=False
    )

    assert (await store.get(OWNER, created.schedule_id)) == raised
    assert raised is not None and raised.goal_max_rounds == 9
    assert (await store.get(OWNER, plain.schedule_id)) == plain
    assert plain.goal_max_rounds is None


async def test_the_store_refuses_a_goal_schedule_with_no_rounds(
    store: PGScheduleStore, pool: Any
) -> None:
    created = await store.create(_schedule(), max_active=20)

    with pytest.raises(asyncpg.CheckViolationError, match="dlightrag_schedules_goal_check"):
        async with pool.acquire() as conn:
            await conn.execute(
                "UPDATE dlightrag_schedules SET goal_max_rounds = 0 WHERE schedule_id = $1::uuid",
                created.schedule_id,
            )


async def test_anthropic_shaped_usage_without_a_total_is_counted(
    store: PGScheduleStore, pool: Any
) -> None:
    """A provider that states no ``total_tokens`` still spends: prompt (cache included) and output."""
    created = await store.create(_schedule(), max_active=20)
    usage = {
        "usage_details": {
            "input_tokens": 400_000,
            "output_tokens": 50_000,
            "cache_read_input_tokens": 1_000_000,
        },
        "inclusive_usage_details": {
            "input_tokens": 900_000,
            "output_tokens": 90_000,
            "cache_read_input_tokens": 2_000_000,
            "cache_creation_input_tokens": 10_000,
        },
    }
    run_id = await _insert_run(
        pool, session=str(uuid.uuid4()), at=NOW - timedelta(hours=1), usage=usage
    )
    due = await manual_fire(store, created, NOW - timedelta(hours=1), fires_kept=200)
    assert due is not None
    await store.finish_fire(
        OWNER,
        due.fire.fire_id,
        expected=(FireState.PENDING,),
        state=FireState.STARTED,
        run_id=run_id,
        failure_streak=3,
    )

    spent = await store.spent_tokens(OWNER, created.schedule_id, since=NOW - timedelta(hours=24))

    assert spent == 900_000 + 2_000_000 + 10_000 + 90_000


_INSERT_SESSION = """
INSERT INTO dlightrag_agent_sessions (owner_id, session_id, lease_run_id, commit_sequence,
                                        fencing_epoch)
VALUES ($1, $2::uuid, $3::uuid, 0, 1)
ON CONFLICT DO NOTHING
"""

_INSERT_CALL = """
INSERT INTO dlightrag_agent_session_entries (
    owner_id, session_id, sequence, entry_id, entry_type, schema_version, timestamp,
    payload_json, run_id
)
SELECT $1, $2::uuid, coalesce(max(sequence), 0) + 1, $3::uuid, 'assistant_message', 2, $4,
       $5::jsonb, $6::uuid
FROM dlightrag_agent_session_entries
WHERE owner_id = $1 AND session_id = $2::uuid
"""


async def test_a_failed_runs_model_calls_count_even_though_it_left_no_usage_record(
    store: PGScheduleStore, pool: Any
) -> None:
    created = await store.create(_schedule(), max_active=20)
    session = str(uuid.uuid4())
    run_id = str(uuid.uuid4())
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO dlightrag_runs (
                owner_id, run_id, run_kind, lane, submitted_by, access_scope_kind,
                submission_key, accepted_input_json, request_fingerprint, status, error_kind,
                retention_seconds, created_at, finished_at
            )
            VALUES ($1, $2::uuid, 'answer', 'query', $1, 'owner', $2, '{}'::jsonb, $2, 'failed',
                    'model_error', 31536000, $3, $3)
            """,
            OWNER,
            run_id,
            NOW - timedelta(hours=2),
        )
        await conn.execute(_INSERT_SESSION, OWNER, session, run_id)
        for number, usage in enumerate(
            (
                {"prompt_tokens": 1_000, "completion_tokens": 200, "total_tokens": 1_200},
                {"input_tokens": 3_000, "output_tokens": 300, "cache_read_input_tokens": 500},
            )
        ):
            await conn.execute(
                _INSERT_CALL,
                OWNER,
                session,
                str(uuid.uuid4()),
                NOW - timedelta(hours=2, minutes=-number),
                json.dumps({"content": "", "usage": usage}),
                run_id,
            )
    due = await manual_fire(store, created, NOW - timedelta(hours=2), fires_kept=200)
    assert due is not None
    await store.finish_fire(
        OWNER,
        due.fire.fire_id,
        expected=(FireState.PENDING,),
        state=FireState.STARTED,
        run_id=run_id,
        failure_streak=3,
    )

    spent = await store.spent_tokens(OWNER, created.schedule_id, since=NOW - timedelta(hours=24))

    assert spent == 1_200 + 3_000 + 500 + 300


async def test_claim_pending_hands_back_the_fires_of_a_paused_schedule_for_the_firer_to_judge(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_schedule(), max_active=20)
    claim = await store.claim_due(
        NOW, limit=20, check_slots=10, fires_kept=200, check_lease=LEASE, plan=_plan()
    )
    assert len(claim.due) == 1
    await store.pause(OWNER, created.schedule_id, reason="paused by its owner")

    retried = await store.claim_pending(
        NOW + timedelta(minutes=5), lease=timedelta(seconds=60), limit=50
    )

    assert [item.schedule.state for item in retried] == [ScheduleState.PAUSED]
    assert [item.fire.manual for item in retried] == [False]


async def test_a_manual_fire_is_marked_manual_and_trims_to_the_number_kept(
    store: PGScheduleStore, pool: Any
) -> None:
    created = await store.create(_schedule(), max_active=20)
    for hour in range(5):
        await manual_fire(store, created, NOW - timedelta(hours=hour + 1), fires_kept=3)

    due = await manual_fire(store, created, NOW, fires_kept=3)

    assert due is not None and due.fire.manual is True
    rows = await _fires(pool, created)
    assert len(rows) == 3
    assert rows[-1]["origin"] == "manual"


async def test_open_fires_are_the_pending_and_started_ones_and_an_earlier_pending_one_is_found(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_schedule(), max_active=20)
    assert await store.has_open_fire(OWNER, created.schedule_id) is False
    earlier = await manual_fire(store, created, NOW - timedelta(minutes=2), fires_kept=200)
    later = await manual_fire(store, created, NOW, fires_kept=200)
    assert earlier is not None and later is not None

    assert await store.has_open_fire(OWNER, created.schedule_id) is True
    found = await store.earlier_pending_fire(
        OWNER, created.schedule_id, later.fire.slot, exclude=later.fire.fire_id
    )
    assert found is not None and found.fire_id == earlier.fire.fire_id
    assert (
        await store.earlier_pending_fire(
            OWNER, created.schedule_id, earlier.fire.slot, exclude=earlier.fire.fire_id
        )
        is None
    )

    for item in (earlier, later):
        await store.finish_fire(
            OWNER,
            item.fire.fire_id,
            expected=(FireState.PENDING,),
            state=FireState.SKIPPED_LIMIT,
            failure_streak=3,
        )
    assert await store.has_open_fire(OWNER, created.schedule_id) is False


async def test_fires_skipped_for_a_stale_identity_are_kept_and_neither_count_as_failures_nor_pause(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_schedule(), max_active=20)
    for hour in range(5):  # more of them than any streak asks for
        due = await manual_fire(store, created, NOW - timedelta(hours=hour), fires_kept=200)
        assert due is not None
        ended = await store.finish_fire(
            OWNER,
            due.fire.fire_id,
            expected=(FireState.PENDING,),
            state=FireState.SKIPPED_STANDING,
            reason="the sign-in was last confirmed more than 30 days ago",
            failure_streak=3,
        )
        assert ended is not None and ended.state is FireState.SKIPPED_STANDING

    stored = await store.get(OWNER, created.schedule_id)
    assert stored is not None and stored.state is ScheduleState.ACTIVE
    assert stored.pause_reason is None


async def test_a_fire_missed_after_an_error_counts_toward_the_streak_and_a_plain_gap_does_not(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_schedule(), max_active=20)
    base = NOW - timedelta(days=1)
    for step in range(3):
        due = await manual_fire(store, created, base + timedelta(minutes=step), fires_kept=200)
        assert due is not None
        if step < 2:  # the third is missed with no error behind it: a gap, not a failure
            await store.record_error(OWNER, due.fire.fire_id, "RuntimeError: unreadable")
        await store.finish_fire(
            OWNER,
            due.fire.fire_id,
            expected=(FireState.PENDING,),
            state=FireState.MISSED,
            reason="it could not be started while it was still worth starting",
            failure_streak=3,
        )
    still = await store.get(OWNER, created.schedule_id)
    assert still is not None and still.state is ScheduleState.ACTIVE

    due = await manual_fire(store, created, base + timedelta(minutes=3), fires_kept=200)
    assert due is not None
    await store.record_error(OWNER, due.fire.fire_id, "RuntimeError: unreadable")
    await store.finish_fire(
        OWNER,
        due.fire.fire_id,
        expected=(FireState.PENDING,),
        state=FireState.MISSED,
        reason="it could not be started: RuntimeError: unreadable",
        failure_streak=3,
    )
    # Newest first: missed with an error, a plain miss, then two with errors. The plain miss is
    # not in the streak, so the three error misses are, and the Schedule pauses.
    again = await store.get(OWNER, created.schedule_id)
    assert again is not None and again.state is ScheduleState.PAUSED
    assert "RuntimeError: unreadable" in (again.pause_reason or "")


async def test_resuming_starts_the_failure_count_again(store: PGScheduleStore) -> None:
    created = await store.create(_schedule(), max_active=20)
    # Two failures from before the pause: with one more they would be three in a row.
    old = datetime(2020, 1, 1, tzinfo=UTC)
    for step in range(2):
        await _end(store, created, old + timedelta(minutes=step), FireState.FAILED)
    await store.pause(OWNER, created.schedule_id, reason="paused by its owner")
    resumed = await store.resume(OWNER, created.schedule_id, principal=USER, max_active=20)
    assert resumed is not None and resumed.resumed_at is not None

    after = datetime.now(UTC) + timedelta(seconds=5)
    for step in range(2):
        await _end(store, created, after + timedelta(minutes=step), FireState.FAILED)
        running = await store.get(OWNER, created.schedule_id)
        assert running is not None and running.state is ScheduleState.ACTIVE
    await _end(store, created, after + timedelta(minutes=2), FireState.FAILED)

    paused = await store.get(OWNER, created.schedule_id)
    assert paused is not None and paused.state is ScheduleState.PAUSED


async def test_resume_stamps_the_identity_the_schedule_acts_as_afresh(
    store: PGScheduleStore,
) -> None:
    created = await store.create(
        _schedule(now=datetime.now(UTC) - timedelta(hours=2)), max_active=20
    )
    await store.pause(OWNER, created.schedule_id, reason="paused by its owner")

    resumed = await store.resume(OWNER, created.schedule_id, principal=OTHER, max_active=20)

    assert resumed is not None
    assert resumed.principal == OTHER
    assert resumed.principal_stamped_at > created.principal_stamped_at
    assert resumed.resumed_at == resumed.principal_stamped_at


async def test_resume_stamps_an_identity_taken_from_an_earlier_turn_when_that_turn_presented_it(
    store: PGScheduleStore,
) -> None:
    created = await store.create(
        _schedule(now=datetime.now(UTC) - timedelta(hours=9)), max_active=20
    )
    await store.pause(OWNER, created.schedule_id, reason="paused by the Agent")
    presented = datetime.now(UTC) - timedelta(hours=5)

    resumed = await store.resume(
        OWNER, created.schedule_id, principal=OTHER, max_active=20, confirmed_at=presented
    )

    assert resumed is not None and resumed.principal == OTHER
    assert resumed.principal_stamped_at == presented
    assert resumed.resumed_at is not None and resumed.resumed_at > presented


async def test_a_started_fire_a_run_is_still_working_on_does_not_pin_the_sweep(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_schedule(), max_active=20)
    fires = []
    for step in range(3):
        due = await manual_fire(store, created, NOW - timedelta(hours=3 - step), fires_kept=200)
        assert due is not None
        await store.finish_fire(
            OWNER,
            due.fire.fire_id,
            expected=(FireState.PENDING,),
            state=FireState.STARTED,
            run_id=str(uuid.uuid4()),
            failure_streak=3,
        )
        fires.append(due.fire)
    later = datetime.now(UTC) + timedelta(minutes=1)
    first = await store.unsettled_fires(older_than=later, limit=2)
    assert len(first) == 2

    for fire in first:
        await store.touch_fire(OWNER, fire.fire_id)

    untouched = ({fire.fire_id for fire in fires} - {fire.fire_id for fire in first}).pop()
    after_touch = await store.unsettled_fires(older_than=later, limit=2)
    assert after_touch[0].fire_id == untouched
    assert len(await store.unsettled_fires(older_than=later, limit=10)) == 3
    assert (
        await store.unsettled_fires(older_than=datetime.now(UTC) - timedelta(hours=1), limit=10)
        == ()
    )


async def test_a_stored_cadence_that_no_longer_loads_pauses_that_schedule_and_not_the_batch(
    store: PGScheduleStore, pool: Any
) -> None:
    broken = await store.create(_schedule(), max_active=20)
    healthy = await store.create(_schedule(), max_active=20)
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_schedules SET cron = 'not a cron' WHERE schedule_id = $1::uuid",
            broken.schedule_id,
        )

    claim = await store.claim_due(
        NOW, limit=20, check_slots=10, fires_kept=200, check_lease=LEASE, plan=_plan()
    )

    assert [due.schedule.schedule_id for due in claim.due] == [healthy.schedule_id]
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT state, pause_reason FROM dlightrag_schedules WHERE schedule_id = $1::uuid",
            broken.schedule_id,
        )
    assert row is not None and row["state"] == "paused"
    assert "can no longer be read" in row["pause_reason"]


async def test_ending_a_fire_while_its_schedule_is_deleted_never_deadlocks(
    store: PGScheduleStore,
) -> None:
    """A delete takes the Schedule and then its Fires; ending a Fire takes them in that order too."""
    for _ in range(15):
        created = await store.create(_schedule(), max_active=20)
        due = await manual_fire(store, created, NOW, fires_kept=200)
        assert due is not None

        results = await asyncio.gather(
            store.delete(OWNER, created.schedule_id),
            store.finish_fire(
                OWNER,
                due.fire.fire_id,
                expected=(FireState.PENDING,),
                state=FireState.REFUSED,
                reason="no readable workspace",
                pause_reason="no readable workspace",
                failure_streak=3,
            ),
            return_exceptions=True,
        )

        assert not [item for item in results if isinstance(item, BaseException)], results


# -- a check command (ADR 0103 Decision 17) ---------------------------------------------------------

COMMAND = "python3 watch/check.py"


def _watch(*, cron: str = "*/5 * * * *", now: datetime = NOW - timedelta(hours=1)) -> Schedule:
    return Schedule.create(
        owner_id=OWNER,
        principal=USER,
        name="Watch the filings",
        prompt="Read what changed.",
        workspaces=["alpha"],
        target=Target.SAME_CONVERSATION,
        cadence=Cadence("UTC", CronExpression.parse(cron), None),
        max_tokens_per_day=1_000,
        now=now,
        check=COMMAND,
    )


def _check_plan() -> Any:
    return lambda schedule: (
        plan_check(schedule.cadence, NOW)
        if schedule.check is not None
        else plan_due(schedule.cadence, schedule.next_fire_at or NOW, NOW)
    )


def _entry(result: CheckResult = CheckResult.QUIET, **changes: Any) -> CheckEntry:
    fields: dict[str, Any] = {
        "command": COMMAND,
        "result": result,
        "at": NOW,
        "day": NOW.date(),
    }
    return CheckEntry(**{**fields, **changes})


async def test_a_schedule_with_a_command_round_trips_and_the_database_holds_the_rules_it_needs(
    store: PGScheduleStore, pool: Any
) -> None:
    created = await store.create(_watch(), max_active=20)

    read = await store.get(OWNER, created.schedule_id)

    assert read is not None and read.check == COMMAND and read.log.last_result is None
    for broken in (
        "target = 'new_conversation'",
        "check_command = ''",
        "cron = NULL, run_at = NOW()",
    ):
        with pytest.raises(asyncpg.CheckViolationError):
            async with pool.acquire() as conn:
                await conn.execute(
                    f"UPDATE dlightrag_schedules SET {broken} WHERE schedule_id = $1::uuid",
                    created.schedule_id,
                )


async def test_a_schedule_with_a_command_is_claimed_for_a_check_with_no_fire_and_is_held_for_its_lease(
    store: PGScheduleStore, pool: Any
) -> None:
    created = await store.create(_watch(), max_active=20)
    lease = timedelta(minutes=30)

    claim = await store.claim_due(
        NOW, limit=20, check_slots=10, fires_kept=200, check_lease=lease, plan=_check_plan()
    )

    assert (claim.schedules, claim.due) == (1, ())
    (checked,) = claim.checks
    assert checked.schedule_id == created.schedule_id
    assert checked.next_fire_at == datetime(2026, 12, 7, 12, 5, tzinfo=UTC)
    assert await _fires(pool, created) == []
    # While the check holds it, the next slot (12:05) is not claimed, however late the look comes.
    held = NOW + timedelta(minutes=10)
    assert (
        await store.claim_due(
            held, limit=20, check_slots=10, fires_kept=200, check_lease=lease, plan=_check_plan()
        )
    ).schedules == 0
    # Once the lease has run out, it is: a check that never reported does not hold the Schedule for ever.
    after = NOW + lease + timedelta(minutes=1)
    assert (
        await store.claim_due(
            after, limit=20, check_slots=10, fires_kept=200, check_lease=lease, plan=_check_plan()
        )
    ).schedules == 1


async def test_a_check_is_kept_with_its_schedule_and_lets_it_be_claimed_again(
    store: PGScheduleStore, pool: Any
) -> None:
    created = await store.create(_watch(), max_active=20)
    await store.claim_due(
        NOW, limit=20, check_slots=10, fires_kept=200, check_lease=LEASE, plan=_check_plan()
    )

    recorded = await store.record_check(
        OWNER,
        created.schedule_id,
        _entry(note="warning on stderr"),
        fires_kept=200,
        failure_streak=3,
    )

    assert recorded is not None and recorded.fire is None and not recorded.paused
    log = recorded.schedule.log
    assert (log.last_result, log.last_at, log.last_note) == (
        CheckResult.QUIET,
        NOW,
        "warning on stderr",
    )
    assert (log.count, log.day, log.failures) == (1, NOW.date(), 0)
    assert await _fires(pool, created) == []
    # The lease is let go: the next slot, five minutes on, is due and is claimed.
    claim = await store.claim_due(
        NOW + timedelta(minutes=6),
        limit=20,
        check_slots=10,
        fires_kept=200,
        check_lease=LEASE,
        plan=_check_plan(),
    )
    assert claim.schedules == 1


async def test_the_checks_of_a_day_are_counted_and_the_count_starts_again_on_the_next(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_watch(), max_active=20)

    counts = []
    for minute in range(3):
        recorded = await store.record_check(
            OWNER,
            created.schedule_id,
            _entry(at=NOW + timedelta(minutes=minute)),
            fires_kept=200,
            failure_streak=3,
        )
        assert recorded is not None
        counts.append(recorded.schedule.log.count)
    assert counts == [1, 2, 3]
    # A check that did not run is not counted.
    skipped = await store.record_check(
        OWNER,
        created.schedule_id,
        _entry(CheckResult.SKIPPED, counted=False),
        fires_kept=200,
        failure_streak=3,
    )
    assert skipped is not None and skipped.schedule.log.count == 3
    tomorrow = await store.record_check(
        OWNER,
        created.schedule_id,
        _entry(at=NOW + timedelta(days=1), day=(NOW + timedelta(days=1)).date()),
        fires_kept=200,
        failure_streak=3,
    )
    assert tomorrow is not None
    assert (tomorrow.schedule.log.count, tomorrow.schedule.log.day) == (
        1,
        (NOW + timedelta(days=1)).date(),
    )


async def test_output_writes_the_pending_fire_it_starts_a_run_from_in_the_same_transaction(
    store: PGScheduleStore, pool: Any
) -> None:
    created = await store.create(_watch(), max_active=20)
    await store.hold_event(OWNER, created.schedule_id, "[checked 11:55 UTC]\nearlier", at=NOW)

    recorded = await store.record_check(
        OWNER,
        created.schedule_id,
        _entry(CheckResult.STARTED, event="new filing"),
        fires_kept=200,
        failure_streak=3,
    )

    assert recorded is not None and recorded.fire is not None
    fire = recorded.fire
    assert (fire.state, fire.origin, fire.input_text) == (
        FireState.PENDING,
        FireOrigin.CHECK,
        "new filing",
    )
    assert fire.slot == NOW and fire.run_id is None
    # What waited was delivered with it, so nothing waits now.
    assert recorded.schedule.log.held is None and recorded.schedule.log.held_at is None
    assert [row["origin"] for row in await _fires(pool, created)] == ["check"]


async def test_held_output_waits_with_the_time_it_began_to_wait_and_more_joins_it(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_watch(), max_active=20)

    await store.hold_event(OWNER, created.schedule_id, "one", at=NOW)
    await store.hold_event(OWNER, created.schedule_id, "two", at=NOW + timedelta(minutes=5))

    read = await store.get(OWNER, created.schedule_id)
    assert read is not None
    assert (read.log.held, read.log.held_at, read.log.last_result) == (
        "one\n\ntwo",
        NOW,
        CheckResult.HELD,
    )


async def test_failed_checks_write_fires_of_their_own_and_the_streak_pauses_the_schedule(
    store: PGScheduleStore, pool: Any
) -> None:
    created = await store.create(_watch(), max_active=20)
    outcomes = []
    for minute in range(3):
        outcomes.append(
            await store.record_check(
                OWNER,
                created.schedule_id,
                _entry(
                    CheckResult.FAILED,
                    at=NOW + timedelta(minutes=minute),
                    note="it did not end within 120 seconds",
                ),
                fires_kept=200,
                failure_streak=3,
            )
        )

    assert [recorded is not None and recorded.paused for recorded in outcomes] == [
        False,
        False,
        True,
    ]
    rows = await _fires(pool, created)
    assert [(row["state"], row["origin"], row["run_id"]) for row in rows] == [
        ("check_failed", "check", None)
    ] * 3
    paused = await store.get(OWNER, created.schedule_id)
    assert paused is not None and paused.state is ScheduleState.PAUSED
    assert paused.log.failures == 3
    assert "failed 3 times in a row" in (paused.pause_reason or "")
    # Resuming starts the count again.
    resumed = await store.resume(OWNER, created.schedule_id, principal=USER, max_active=20)
    assert resumed is not None and resumed.log.failures == 0


async def test_a_check_that_does_not_fail_ends_the_streak_and_a_skipped_one_leaves_it(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_watch(), max_active=20)

    async def record(result: CheckResult, **changes: Any) -> int:
        recorded = await store.record_check(
            OWNER,
            created.schedule_id,
            _entry(result, **changes),
            fires_kept=200,
            failure_streak=3,
        )
        assert recorded is not None
        return recorded.schedule.log.failures

    assert await record(CheckResult.FAILED, note="x") == 1
    assert await record(CheckResult.SKIPPED, counted=False) == 1
    assert await record(CheckResult.FAILED, note="x") == 2
    assert await record(CheckResult.QUIET) == 0


async def test_the_result_of_a_command_the_owner_has_since_replaced_is_dropped(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_watch(), max_active=20)
    replaced = created.with_check("python3 watch/other.py")
    await store.edit(replaced, reschedule=False)

    recorded = await store.record_check(
        OWNER, created.schedule_id, _entry(), fires_kept=200, failure_streak=3
    )

    assert recorded is None
    read = await store.get(OWNER, created.schedule_id)
    assert read is not None and read.log.last_result is None


async def test_an_edit_keeps_the_record_of_the_checks_unless_it_changes_the_command(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_watch(), max_active=20)
    await store.record_check(
        OWNER,
        created.schedule_id,
        _entry(CheckResult.FAILED, note="boom"),
        fires_kept=200,
        failure_streak=3,
    )
    current = await store.get(OWNER, created.schedule_id)
    assert current is not None

    renamed = await store.edit(replace(current, name="Renamed"), reschedule=False)
    assert renamed is not None and renamed.log.failures == 1 and renamed.log.last_note == "boom"

    other = await store.edit(current.with_check("python3 watch/other.py"), reschedule=False)
    assert other is not None and other.check == "python3 watch/other.py"
    assert (other.log.failures, other.log.last_result, other.log.last_note) == (0, None, None)

    removed = await store.edit(other.with_check(""), reschedule=False)
    assert removed is not None and removed.check is None


async def test_a_session_work_read_says_who_works_in_a_session_and_what_a_lane_has_committed(
    pool: Any, store: PGScheduleStore
) -> None:
    session = str(uuid.uuid4())
    head = str(uuid.uuid4())
    work = PGSessionWork(pool=pool)
    assert await work.active_run(OWNER, session) is None
    assert await work.head(OWNER, session, "main") is None

    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO dlightrag_agent_sessions "
            "(owner_id, session_id, lease_run_id, fencing_epoch) VALUES ($1, $2::uuid, $3::uuid, 1)",
            OWNER,
            session,
            head,
        )
        await conn.execute(
            "INSERT INTO dlightrag_session_workspace_heads "
            "(owner_id, session_id, lane_id, head_run_id, manifest_digest) "
            "VALUES ($1, $2::uuid, 'main', $3::uuid, $4)",
            OWNER,
            session,
            head,
            "a" * 64,
        )
        await conn.execute(
            "INSERT INTO dlightrag_session_work_heads (owner_id, session_id, active_run_id) "
            "VALUES ($1, $2::uuid, $3::uuid)",
            OWNER,
            session,
            head,
        )

    assert await work.head(OWNER, session, "main") == (head, "a" * 64)
    assert await work.head(OWNER, session, "other-lane") is None
    assert await work.head("someone-else", session, "main") is None
    assert await work.active_run(OWNER, session) == head
    assert await work.active_run("someone-else", session) is None


# -- an external call that triggers a Schedule (ADR 0103 Decision 18) -----------------------------------

_HOURLY = TriggerRate(2, timedelta(hours=1))


async def _trigger(
    store: PGScheduleStore, schedule: Schedule, at: datetime, text: str | None = "go"
) -> Any:
    return await store.insert_fire(
        schedule,
        at,
        origin=FireOrigin.EXTERNAL,
        input_text=text,
        fires_kept=200,
        rate=_HOURLY,
    )


async def test_an_external_fire_keeps_its_origin_and_the_text_it_carried(
    store: PGScheduleStore, pool: Any
) -> None:
    created = await store.create(_schedule(), max_active=20)

    due = await _trigger(store, created, NOW, "Build 4471 failed.\nSecond line.")

    assert due is not None
    assert (due.fire.origin, due.fire.input_text, due.fire.manual) == (
        FireOrigin.EXTERNAL,
        "Build 4471 failed.\nSecond line.",
        True,
    )
    (row,) = await _fires(pool, created)
    assert (row["origin"], row["input_text"], row["state"]) == (
        "external",
        "Build 4471 failed.\nSecond line.",
        "pending",
    )


async def test_a_schedule_is_given_only_so_many_external_fires_an_hour_and_the_refusal_says_when(
    store: PGScheduleStore, pool: Any
) -> None:
    created = await store.create(_schedule(), max_active=20)
    await _trigger(store, created, NOW)
    await _trigger(store, created, NOW + timedelta(minutes=10))

    with pytest.raises(ScheduleTriggerLimitError) as refused:
        await _trigger(store, created, NOW + timedelta(minutes=20))

    # The oldest of the two is an hour old at 13:00:20: forty minutes on. Nothing was written.
    assert refused.value.limit == 2 and refused.value.retry_after == timedelta(minutes=40)
    assert len(await _fires(pool, created)) == 2
    # A place frees as the oldest ages out, and Fires of another origin never held one.
    assert await _trigger(store, created, NOW + timedelta(minutes=61)) is not None
    manual = await manual_fire(store, created, NOW + timedelta(minutes=62), fires_kept=200)
    assert manual is not None


async def test_two_external_calls_at_once_cannot_both_take_the_last_place(
    store: PGScheduleStore, pool: Any
) -> None:
    created = await store.create(_schedule(), max_active=20)
    one = TriggerRate(1, timedelta(hours=1))

    results = await asyncio.gather(
        *(
            store.insert_fire(
                created,
                NOW + timedelta(seconds=n),
                origin=FireOrigin.EXTERNAL,
                input_text=None,
                fires_kept=200,
                rate=one,
            )
            for n in range(6)
        ),
        return_exceptions=True,
    )

    assert sum(not isinstance(result, BaseException) for result in results) == 1
    assert sum(isinstance(result, ScheduleTriggerLimitError) for result in results) == 5
    assert len(await _fires(pool, created)) == 1


async def test_the_limit_on_external_calls_holds_when_the_schedule_keeps_fewer_fires_than_it_allows(
    store: PGScheduleStore, pool: Any
) -> None:
    created = await store.create(_schedule(), max_active=20)

    async def trigger(at: datetime) -> Any:
        return await store.insert_fire(
            created,
            at,
            origin=FireOrigin.EXTERNAL,
            input_text=None,
            fires_kept=1,
            rate=_HOURLY,
        )

    await trigger(NOW)
    await trigger(NOW + timedelta(minutes=1))

    # Only one Fire is kept, so a count of the Fires would see one call and allow a third.
    assert len(await _fires(pool, created)) == 1
    with pytest.raises(ScheduleTriggerLimitError):
        await trigger(NOW + timedelta(minutes=2))
    # The calls age out of the hour from the Schedule's own record of them.
    assert await trigger(NOW + timedelta(minutes=61)) is not None
    async with pool.acquire() as conn:
        kept = await conn.fetchval(
            "SELECT cardinality(external_triggers) FROM dlightrag_schedules WHERE schedule_id = $1::uuid",
            created.schedule_id,
        )
    assert kept == 1  # the two that aged out are no longer kept


async def test_a_call_from_outside_waits_for_the_schedules_row_before_it_counts(
    store: PGScheduleStore, pool: Any
) -> None:
    created = await store.create(_schedule(), max_active=20)
    one = TriggerRate(1, timedelta(hours=1))

    async def trigger(at: datetime) -> Any:
        return await store.insert_fire(
            created,
            at,
            origin=FireOrigin.EXTERNAL,
            input_text=None,
            fires_kept=200,
            rate=one,
        )

    # Something else holds the Schedule's row: a call must not count, or write, past it.
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute(
            "SELECT 1 FROM dlightrag_schedules WHERE schedule_id = $1::uuid FOR UPDATE",
            created.schedule_id,
        )
        waiting = asyncio.ensure_future(trigger(NOW))
        await asyncio.sleep(0.5)
        assert not waiting.done()
    assert await waiting is not None
    with pytest.raises(ScheduleTriggerLimitError):
        await trigger(NOW + timedelta(seconds=1))


async def test_only_as_many_schedules_are_claimed_for_a_check_as_there_is_room_for(
    store: PGScheduleStore,
) -> None:
    for number in range(5):
        await store.create(replace(_watch(), name=f"Watch {number}"), max_active=20)

    first = await store.claim_due(
        NOW, limit=20, check_slots=2, fires_kept=200, check_lease=LEASE, plan=_check_plan()
    )
    none = await store.claim_due(
        NOW, limit=20, check_slots=0, fires_kept=200, check_lease=LEASE, plan=_check_plan()
    )
    rest = await store.claim_due(
        NOW, limit=20, check_slots=10, fires_kept=200, check_lease=LEASE, plan=_check_plan()
    )

    # Those not claimed were left as they were, not held for a lease nobody is running under.
    assert (len(first.checks), len(none.checks), len(rest.checks)) == (2, 0, 3)
    assert {item.schedule_id for item in first.checks}.isdisjoint(
        item.schedule_id for item in rest.checks
    )


async def test_a_claim_is_renewed_once_by_the_check_it_was_handed_and_not_after_it_ran_out(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_watch(), max_active=20)
    claim = await store.claim_due(
        NOW, limit=20, check_slots=1, fires_kept=200, check_lease=LEASE, plan=_check_plan()
    )
    (claimed,) = claim.checks
    held = claimed.log.lease_until
    assert held is not None and held == NOW + LEASE

    renewed = await store.renew_check_lease(OWNER, created.schedule_id, held, NOW + 2 * LEASE)
    again = await store.renew_check_lease(OWNER, created.schedule_id, held, NOW + 3 * LEASE)

    # The lease the claim took is no longer what holds the Schedule once it has been renewed, so a
    # second check handed the same claim finds it taken and is not made.
    assert (renewed, again) == (True, False)
    read = await store.get(OWNER, created.schedule_id)
    assert read is not None and read.log.lease_until == NOW + 2 * LEASE


async def test_only_a_check_that_holds_or_hands_on_output_changes_what_waits_for_a_run(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_watch(), max_active=20)

    async def record(result: CheckResult, **changes: Any) -> Any:
        recorded = await store.record_check(
            OWNER, created.schedule_id, _entry(result, **changes), fires_kept=200, failure_streak=3
        )
        assert recorded is not None
        return recorded.schedule.log

    held = await record(CheckResult.HELD, held="[checked 11:55 UTC]\nfound")
    for result, changes in (
        (CheckResult.QUIET, {}),
        (CheckResult.SKIPPED, {"counted": False}),
        (CheckResult.FAILED, {"note": "boom"}),
    ):
        log = await record(result, **changes)
        assert (log.held, log.held_at) == (held.held, held.held_at), result
    handed = await record(CheckResult.STARTED, event="[checked 11:55 UTC]\nfound")
    assert (handed.held, handed.held_at) == (None, None)


async def test_the_sandbox_time_of_a_days_checks_is_kept_with_the_day_and_starts_again_the_next(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_watch(), max_active=20)

    async def record(at: datetime, seconds: int, **changes: Any) -> Any:
        recorded = await store.record_check(
            OWNER,
            created.schedule_id,
            _entry(at=at, day=at.date(), seconds=seconds, **changes),
            fires_kept=200,
            failure_streak=3,
        )
        assert recorded is not None
        return recorded.schedule.log

    assert (await record(NOW, 40)).seconds_on(NOW.date()) == 40
    assert (await record(NOW + timedelta(minutes=5), 25)).seconds_on(NOW.date()) == 65
    # A check that did not run took no sandbox time, and the day's limit being reached is told once.
    skipped = await record(NOW + timedelta(minutes=10), 0, counted=False, capped=True)
    assert skipped.seconds_on(NOW.date()) == 65 and skipped.capped_day == NOW.date()
    tomorrow = NOW + timedelta(days=1)
    assert (await record(tomorrow, 12)).seconds_on(tomorrow.date()) == 12


async def test_a_pause_reason_is_cut_to_what_a_row_holds_and_a_check_pause_is_told_apart(
    store: PGScheduleStore,
) -> None:
    created = await store.create(_watch(), max_active=20)

    for minute in range(3):
        await store.record_check(
            OWNER,
            created.schedule_id,
            _entry(CheckResult.FAILED, at=NOW + timedelta(minutes=minute), note="x" * 2_000),
            fires_kept=200,
            failure_streak=3,
        )

    paused = await store.get(OWNER, created.schedule_id)
    assert paused is not None and paused.state is ScheduleState.PAUSED
    assert paused.log.paused is True
    assert len(paused.pause_reason or "") == 500
    resumed = await store.resume(OWNER, created.schedule_id, principal=USER, max_active=20)
    assert resumed is not None and resumed.log.paused is False
    # A platform pause for any other reason is not a check pause.
    other = await store.create(replace(_schedule(), name="Another"), max_active=20)
    stopped = await store.pause(OWNER, other.schedule_id, reason="y" * 900)
    assert stopped is not None and stopped.log.paused is False
    assert len(stopped.pause_reason or "") == 500
