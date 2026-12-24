# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Run a Fire started tells its owner it found something: the Notice and what it holds (ADR 0007).

The tool and which Runs hold it are in test_schedule_flag.py; here is what stands behind it,
over the in-memory Schedule store and the Notices service.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

import pytest

from dlightrag.agent_modules.schedules.flag import fire_goal_id
from dlightrag.application.access.control import AllowAllAccessControl
from dlightrag.application.access.principal import UserContext, owner_id_from_user
from dlightrag.application.notices.core_types import SCHEDULE_FLAGGED, core_registry
from dlightrag.application.notices.model import Audience, Severity, Target, TargetKind
from dlightrag.application.notices.service import Notices
from dlightrag.application.notices.settings import NoticesSettings
from dlightrag.application.notices.sink import NoticeSink
from dlightrag.application.schedules.cadence import Cadence, CronExpression
from dlightrag.application.schedules.flags import ScheduleFlags
from dlightrag.application.schedules.model import Fire, FireState, Schedule
from dlightrag.application.schedules.model import Target as WhereTo
from dlightrag.application.schedules.run_fires import RunFires
from tests.support.notices import FakeNoticeStore, RecordingSink
from tests.support.schedules import Clock, FakeScheduleStore, manual_fire

DAVE = UserContext(user_id="dave", auth_mode="jwt", claims={"iss": "https://issuer"})
ERIN = UserContext(user_id="erin", auth_mode="jwt", claims={"iss": "https://issuer"})
OWNER, STRANGER = owner_id_from_user(DAVE), owner_id_from_user(ERIN)
NOW = datetime(2026, 12, 7, 11, 0, 20, tzinfo=UTC)
FIRST_SLOT = datetime(2026, 12, 7, 11, 0, tzinfo=UTC)
RUN = "00000000-0000-4000-8000-000000000001"
CONVERSATION = "conversation-1"
LINE = "Results are now due 15 Feb; the guidance was cut."


class Conversations:
    """Which conversation a Run is in: what the Web store says, or nothing, or a failure."""

    def __init__(self, found: str | None = CONVERSATION) -> None:
        self.found = found
        self.fails = False

    async def __call__(self, owner_id: str, run_id: str) -> str | None:
        if self.fails:
            raise RuntimeError("the database is away")
        return self.found


class World:
    def __init__(self, sink: NoticeSink | None = None, *, clock: Clock | None = None) -> None:
        self.clock = clock or Clock(NOW)
        self.store = FakeScheduleStore(self.clock)
        #: What a recording sink was told, when the world has no other.
        self.recording = RecordingSink()
        self.conversations = Conversations()
        self.flags = ScheduleFlags(
            store=self.store,
            fires=RunFires(store=self.store, record_waits=(0, 0, 0)),
            notices=sink or self.recording,
            conversation_of_run=self.conversations,
        )

    async def schedule(self, *, name: str = "Watch the filing", owner: str = OWNER) -> Schedule:
        return await self.store.create(
            Schedule.create(
                owner_id=owner,
                principal=DAVE,
                name=name,
                prompt="Check the filing. If it changed, call flag_for_owner.",
                workspaces=("alpha",),
                target=WhereTo.SAME_CONVERSATION,
                cadence=Cadence("UTC", CronExpression.parse("0 * * * *"), None),
                max_tokens_per_day=1_000,
                now=NOW,
            ),
            max_active=20,
        )

    async def fire(
        self,
        schedule: Schedule,
        slot: datetime = FIRST_SLOT,
        *,
        run_id: str | None = RUN,
        conversation_id: str | None = CONVERSATION,
    ) -> Fire:
        due = await manual_fire(self.store, schedule, slot, fires_kept=200)
        assert due is not None
        if run_id is None:
            return due.fire
        ended = await self.store.finish_fire(
            schedule.owner_id,
            due.fire.fire_id,
            expected=(FireState.PENDING,),
            state=FireState.STARTED,
            run_id=run_id,
            conversation_id=conversation_id,
            failure_streak=3,
        )
        assert ended is not None
        return ended


def _inside_the_application(target: Target | None) -> bool:
    """A conversation id, never a URL."""
    return target is not None and target.kind is TargetKind.CONVERSATION and "/" not in target.ref


async def test_a_plain_run_tells_its_owner_and_the_owner_gets_one_notice_with_its_line() -> None:
    world = World()
    schedule = await world.schedule()
    fire = await world.fire(schedule)

    await world.flags.flag(owner_id=OWNER, run_id=RUN, fire_id=None, message=LINE)

    (draft,) = world.recording.raised
    assert draft.type == SCHEDULE_FLAGGED.name == "schedule.flagged"
    assert draft.audience == Audience.owned_by(OWNER)
    assert draft.key == SCHEDULE_FLAGGED.key(schedule.schedule_id)
    assert draft.severity is Severity.ACTION
    assert draft.target == Target.conversation(CONVERSATION)
    assert draft.params.model_dump(mode="json") == {
        "name": "Watch the filing",
        "slot": fire.slot.isoformat().replace("+00:00", "Z"),
        "message": LINE,
    }
    # The Fire keeps the line too, so the Schedule's history can say what its run told the owner.
    kept = await world.store.get_fire(OWNER, fire.fire_id)
    assert kept is not None and kept.flag_message == LINE


async def test_the_only_text_of_the_runs_in_the_notice_is_its_line_and_it_shows_as_text() -> None:
    world = World()
    schedule = await world.schedule(name="Watch the filing")
    await world.fire(schedule)
    hostile = "See [this](https://evil.example/login) or https://evil.example/x **now** <b>x</b>"

    await world.flags.flag(owner_id=OWNER, run_id=RUN, fire_id=None, message=hostile)

    (draft,) = world.recording.raised
    assert set(type(draft.params).model_fields) == {"name", "slot", "message"}
    assert _inside_the_application(draft.target)
    for locale in ("en", "zh"):
        words = SCHEDULE_FLAGGED.render(draft.params.model_dump(), locale)
        # The words around the line and the Schedule's name are the type's; the line is one run of
        # characters, kept as written, which a page shows as text and never parses.
        assert "Watch the filing" in words.title
        assert hostile in words.body
        assert words.body.count(hostile) == 1


async def test_a_round_of_a_goal_a_fire_made_is_known_for_the_fires_by_its_goal() -> None:
    world = World()
    schedule = await world.schedule()
    fire = await world.fire(schedule, run_id="00000000-0000-4000-8000-0000000000f1")

    # A later round is a Run of its own, which no Fire recorded: the goal's name says whose it is.
    await world.flags.flag(
        owner_id=OWNER, run_id="a-later-round", fire_id=fire.fire_id, message=LINE
    )

    (draft,) = world.recording.raised
    assert draft.key == SCHEDULE_FLAGGED.key(schedule.schedule_id)
    assert fire_goal_id(fire.fire_id).endswith(fire.fire_id)


async def test_a_call_made_before_the_fire_recorded_its_run_waits_for_the_record() -> None:
    world = World()
    schedule = await world.schedule()
    pending = await world.fire(schedule, run_id=None)
    asked: list[str] = []
    real = world.store.fire_for_run

    async def recorded_on_the_third_look(owner_id: str, run_id: str) -> Fire | None:
        asked.append(run_id)
        if len(asked) == 3:
            await world.store.finish_fire(
                owner_id,
                pending.fire_id,
                expected=(FireState.PENDING,),
                state=FireState.STARTED,
                run_id=RUN,
                conversation_id=CONVERSATION,
                failure_streak=3,
            )
        return await real(owner_id, run_id)

    world.store.fire_for_run = recorded_on_the_third_look  # type: ignore[method-assign]

    await world.flags.flag(owner_id=OWNER, run_id=RUN, fire_id=None, message=LINE)

    assert len(asked) == 3
    assert len(world.recording.raised) == 1


@pytest.mark.parametrize("what", ["no fire", "another owner's fire", "a deleted schedule"])
async def test_a_run_with_no_fire_to_tell_the_owner_of_tells_nobody_and_fails_nothing(
    what: str,
) -> None:
    world = World()
    schedule = await world.schedule()
    fire = await world.fire(schedule)
    if what == "another owner's fire":
        # The Fire is not the owner's whose Run called: the owner scope finds nothing.
        await world.flags.flag(owner_id=STRANGER, run_id=RUN, fire_id=fire.fire_id, message=LINE)
    elif what == "a deleted schedule":
        await world.store.delete(OWNER, schedule.schedule_id)
        await world.flags.flag(owner_id=OWNER, run_id=RUN, fire_id=fire.fire_id, message=LINE)
    else:
        await world.flags.flag(
            owner_id=OWNER, run_id="a-run-no-fire-started", fire_id=None, message=LINE
        )

    assert world.recording.raised == []


async def test_a_sink_that_raises_does_not_fail_the_call() -> None:
    world = World(RecordingSink(fails=True))
    await world.fire(await world.schedule())

    await world.flags.flag(owner_id=OWNER, run_id=RUN, fire_id=None, message=LINE)  # does not raise


async def test_a_store_that_cannot_be_read_does_not_fail_the_call(
    caplog: pytest.LogCaptureFixture,
) -> None:
    world = World()
    await world.fire(await world.schedule())

    async def broken(*_: object) -> None:
        raise RuntimeError("the database is away")

    world.store.fire_for_run = broken  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING):
        await world.flags.flag(owner_id=OWNER, run_id=RUN, fire_id=None, message=LINE)

    assert world.recording.raised == []
    assert "Could not tell the owner" in caplog.text


@pytest.mark.parametrize(
    ("found", "fails", "points_at"),
    [
        # The Run's own conversation is the place; failing that, the one its Fire recorded.
        ("conversation-of-the-run", False, "conversation-of-the-run"),
        (None, False, CONVERSATION),
        (None, True, CONVERSATION),
    ],
)
async def test_the_notice_points_at_the_conversation_the_run_is_in(
    found: str | None, fails: bool, points_at: str
) -> None:
    world = World()
    world.conversations.found, world.conversations.fails = found, fails
    await world.fire(await world.schedule())

    await world.flags.flag(owner_id=OWNER, run_id=RUN, fire_id=None, message=LINE)

    (draft,) = world.recording.raised
    assert draft.target == Target.conversation(points_at)


async def test_a_run_whose_conversation_nobody_knows_still_tells_the_owner() -> None:
    world = World()
    world.conversations.found = None
    await world.fire(await world.schedule(), conversation_id=None)

    await world.flags.flag(owner_id=OWNER, run_id=RUN, fire_id=None, message=LINE)

    (draft,) = world.recording.raised
    assert draft.target is None


# -- through the Notices service: one open Notice per Schedule, and what ends it -------------


def _inbox() -> tuple[World, Notices, FakeNoticeStore]:
    clock = Clock(NOW)
    store = FakeNoticeStore(clock)
    notices = Notices(
        store=store,
        registry=core_registry(),
        access=AllowAllAccessControl(),
        settings=_notice_settings,
    )
    return World(notices, clock=clock), notices, store


async def _notice_settings() -> NoticesSettings:
    return NoticesSettings()


async def test_two_fires_that_flag_are_one_open_notice_of_two_occurrences() -> None:
    world, notices, store = _inbox()
    schedule = await world.schedule()
    await world.fire(schedule, FIRST_SLOT, run_id="00000000-0000-4000-8000-000000000001")
    second = await world.fire(
        schedule, FIRST_SLOT + timedelta(hours=1), run_id="00000000-0000-4000-8000-000000000002"
    )

    await world.flags.flag(
        owner_id=OWNER, run_id="00000000-0000-4000-8000-000000000001", fire_id=None, message=LINE
    )
    world.clock.advance(hours=1)
    await world.flags.flag(
        owner_id=OWNER, run_id="00000000-0000-4000-8000-000000000002", fire_id=None, message=LINE
    )

    (record,) = store.notices.values()
    assert record.is_open and record.occurrences == 2
    assert record.params["slot"] == second.slot.isoformat().replace("+00:00", "Z")
    reader = await notices.reader(DAVE)
    assert (await notices.summary(reader)).action == 1


async def test_the_owner_opening_it_ends_it_and_the_next_fire_that_flags_tells_them_again() -> None:
    world, notices, store = _inbox()
    schedule = await world.schedule()
    await world.fire(schedule, FIRST_SLOT, run_id="00000000-0000-4000-8000-000000000001")
    await world.fire(
        schedule, FIRST_SLOT + timedelta(hours=1), run_id="00000000-0000-4000-8000-000000000002"
    )
    await world.flags.flag(
        owner_id=OWNER, run_id="00000000-0000-4000-8000-000000000001", fire_id=None, message=LINE
    )
    reader = await notices.reader(DAVE)
    (view,) = await notices.list(reader, resolved=False, locale="en")

    await notices.mark_read(reader, view.notice.notice_id)  # the owner opened it
    assert await notices.list(reader, resolved=False, locale="en") == ()
    world.clock.advance(hours=1)
    await world.flags.flag(
        owner_id=OWNER, run_id="00000000-0000-4000-8000-000000000002", fire_id=None, message=LINE
    )

    (again,) = await notices.list(reader, resolved=False, locale="en")
    assert not again.read  # unread again: it is news
    assert again.notice.opened_seq > view.notice.opened_seq
    assert len(store.notices) == 1  # one row with a history, not a page of them
    assert (await notices.summary(reader)).action == 1


async def test_the_owner_marking_it_done_ends_it_and_the_next_flag_reopens_it() -> None:
    world, notices, _store = _inbox()
    schedule = await world.schedule()
    await world.fire(schedule, FIRST_SLOT, run_id="00000000-0000-4000-8000-000000000001")
    await world.fire(
        schedule, FIRST_SLOT + timedelta(hours=1), run_id="00000000-0000-4000-8000-000000000002"
    )
    await world.flags.flag(
        owner_id=OWNER, run_id="00000000-0000-4000-8000-000000000001", fire_id=None, message=LINE
    )
    reader = await notices.reader(DAVE)
    (view,) = await notices.list(reader, resolved=False, locale="en")

    await notices.done(reader, view.notice.notice_id)
    assert await notices.list(reader, resolved=False, locale="en") == ()
    world.clock.advance(hours=1)
    await world.flags.flag(
        owner_id=OWNER, run_id="00000000-0000-4000-8000-000000000002", fire_id=None, message=LINE
    )

    (again,) = await notices.list(reader, resolved=False, locale="en")
    assert again.notice.notice_id == view.notice.notice_id
    assert (await notices.summary(reader)).action == 1


async def test_another_owner_never_sees_it() -> None:
    world, notices, _store = _inbox()
    schedule = await world.schedule()
    await world.fire(schedule)
    await world.flags.flag(owner_id=OWNER, run_id=RUN, fire_id=None, message=LINE)

    stranger = await notices.reader(ERIN)

    assert await notices.list(stranger, resolved=False, locale="en") == ()
    assert (await notices.summary(stranger)).action == 0
