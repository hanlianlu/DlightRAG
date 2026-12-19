# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What an owner does with a Schedule, and that nobody else can (ADR 0103 Decision 12)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest

from dlightrag.application.access.principal import UserContext, owner_id_from_user
from dlightrag.application.config.sections import SchedulesSettings
from dlightrag.application.schedules.cadence import CadenceError
from dlightrag.application.schedules.errors import (
    ScheduleInputError,
    ScheduleLimitError,
    ScheduleStateError,
)
from dlightrag.application.schedules.model import FireState, ScheduleState, Target
from dlightrag.application.schedules.service import FIRES_PAGE_MAX, ScheduleService
from tests.support.schedules import Clock, FakeScheduleStore, manual_fire

NOW = datetime(2026, 12, 7, 10, 0, 20, tzinfo=UTC)
DAVE = UserContext(user_id="dave", auth_mode="jwt", claims={"iss": "https://issuer"})
ERIN = UserContext(user_id="erin", auth_mode="jwt", claims={"iss": "https://issuer"})
DAVE_AGAIN = UserContext(user_id="dave", auth_mode="jwt", claims={"iss": "https://issuer", "x": 1})


def _service(**settings: Any) -> tuple[ScheduleService, FakeScheduleStore, Clock]:
    clock = Clock(NOW)
    store = FakeScheduleStore(clock)
    service = ScheduleService(
        store=store,
        firer=cast(Any, None),
        settings=SchedulesSettings(**settings),
        clock=clock,
    )
    return service, store, clock


async def _create(service: ScheduleService, user: UserContext = DAVE, **changes: Any) -> Any:
    arguments: dict[str, Any] = {
        "name": "Weekly review",
        "prompt": "Summarize the week.",
        "workspaces": ["alpha"],
        "zone": "Europe/Stockholm",
        "cron": "0 8 * * 1",
    }
    return await service.create(user, **{**arguments, **changes})


async def test_a_new_schedule_acts_as_its_creator_with_the_default_ceiling() -> None:
    service, _store, _clock = _service(default_max_tokens_per_day=123_456)

    schedule = await _create(service)

    assert schedule.owner_id == owner_id_from_user(DAVE)
    assert schedule.principal == DAVE
    assert schedule.max_tokens_per_day == 123_456
    assert schedule.state is ScheduleState.ACTIVE
    assert schedule.target is Target.NEW_CONVERSATION
    assert schedule.next_fire_at == datetime(2026, 12, 14, 7, 0, tzinfo=UTC)

    capped = await _create(service, max_tokens_per_day=50)
    assert capped.max_tokens_per_day == 50


async def test_the_reason_a_run_gave_for_changing_its_schedule_is_cleared_by_anyone_elses_change() -> (
    None
):
    service, store, _clock = _service()
    schedule = await _create(service)
    await store.edit(
        replace(
            store.schedules[schedule.schedule_id], change_reason="Results are due on the 15th."
        ),
        reschedule=False,
    )

    edited = await service.update(DAVE, schedule.schedule_id, name="Renamed")
    assert edited is not None and edited.change_reason is None
    await store.edit(replace(edited, change_reason="Waiting for the filing."), reschedule=False)
    await service.pause(DAVE, schedule.schedule_id)  # the owner's own pause
    paused = await service.get(DAVE, schedule.schedule_id)
    assert paused is not None and paused.change_reason is None


async def test_a_recurrence_closer_than_the_minimum_interval_is_refused_and_the_minimum_is_configurable() -> (
    None
):
    service, store, _clock = _service()
    with pytest.raises(CadenceError, match="at least 60 minutes"):
        await _create(service, cron="*/30 * * * *")
    assert store.schedules == {}

    relaxed, _store, _clock = _service(min_interval_minutes=15)
    assert (await _create(relaxed, cron="*/30 * * * *")).cadence.cron == "*/30 * * * *"


async def test_a_single_time_is_a_schedule_that_completes() -> None:
    service, _store, _clock = _service()
    at = NOW + timedelta(days=2)

    schedule = await _create(service, cron=None, at=at)

    assert schedule.cadence.at == at
    assert schedule.next_fire_at == at
    with pytest.raises(CadenceError, match="in the future"):
        await _create(service, cron=None, at=NOW - timedelta(minutes=1))


async def test_an_owner_holds_at_most_the_configured_active_schedules() -> None:
    service, _store, _clock = _service(max_active_per_owner=2)
    first = await _create(service)
    await _create(service)
    with pytest.raises(ScheduleLimitError, match="at most 2"):
        await _create(service)
    await _create(service, user=ERIN)

    await service.pause(DAVE, first.schedule_id)
    await _create(service)
    with pytest.raises(ScheduleLimitError):
        await service.resume(DAVE, first.schedule_id)


async def test_nobody_but_the_owner_can_see_or_change_a_schedule() -> None:
    service, _store, _clock = _service()
    schedule = await _create(service)

    assert await service.get(ERIN, schedule.schedule_id) is None
    assert await service.list(ERIN) == ()
    assert await service.update(ERIN, schedule.schedule_id, name="mine now") is None
    assert await service.pause(ERIN, schedule.schedule_id) is None
    assert await service.resume(ERIN, schedule.schedule_id) is None
    assert await service.list_fires(ERIN, schedule.schedule_id) is None
    assert await service.run_now(ERIN, schedule.schedule_id) is None
    assert await service.delete(ERIN, schedule.schedule_id) is False

    assert await service.get(DAVE, schedule.schedule_id) == schedule
    assert await service.list(DAVE) == (schedule,)
    assert await service.delete(DAVE, schedule.schedule_id) is True
    assert await service.get(DAVE, schedule.schedule_id) is None


async def test_an_edit_that_leaves_the_cadence_alone_keeps_its_place_in_line() -> None:
    service, _store, clock = _service()
    schedule = await _create(service)
    clock.advance(minutes=30)

    edited = await service.update(
        DAVE_AGAIN, schedule.schedule_id, name="Monday review", workspaces=["alpha", "beta"]
    )

    assert edited is not None
    assert edited.name == "Monday review"
    assert edited.workspaces == ("alpha", "beta")
    assert edited.principal == DAVE_AGAIN
    assert edited.next_fire_at == schedule.next_fire_at


async def test_a_new_cadence_or_zone_recomputes_the_next_slot_from_now() -> None:
    service, _store, clock = _service()
    schedule = await _create(service)
    clock.advance(hours=1)

    moved = await service.update(DAVE, schedule.schedule_id, cron="30 9 * * *")
    assert moved is not None
    assert moved.cadence.cron == "30 9 * * *"
    assert moved.next_fire_at == datetime(2026, 12, 8, 8, 30, tzinfo=UTC)  # 09:30 Stockholm

    rezoned = await service.update(DAVE, schedule.schedule_id, zone="America/New_York")
    assert rezoned is not None
    assert rezoned.cadence.cron == "30 9 * * *"
    assert rezoned.next_fire_at == datetime(2026, 12, 7, 14, 30, tzinfo=UTC)  # 09:30 New York

    once = await service.update(DAVE, schedule.schedule_id, at=NOW + timedelta(days=3))
    assert once is not None
    assert (once.cadence.cron, once.next_fire_at) == (None, NOW + timedelta(days=3))

    with pytest.raises(ScheduleInputError):
        await service.update(DAVE, schedule.schedule_id, cron="*/5 * * * *")
    with pytest.raises(ScheduleInputError):
        await service.update(DAVE, schedule.schedule_id, prompt="   ")


async def test_pausing_stops_it_and_resuming_acts_as_whoever_resumes_it() -> None:
    service, _store, _clock = _service()
    schedule = await _create(service)

    paused = await service.pause(DAVE, schedule.schedule_id)
    assert paused is not None
    assert (paused.state, paused.pause_reason) == (ScheduleState.PAUSED, None)
    assert await service.pause(DAVE, schedule.schedule_id) == paused

    resumed = await service.resume(DAVE_AGAIN, schedule.schedule_id)
    assert resumed is not None
    assert (resumed.state, resumed.pause_reason, resumed.principal) == (
        ScheduleState.ACTIVE,
        None,
        DAVE_AGAIN,
    )
    assert resumed.next_fire_at == schedule.next_fire_at
    assert await service.resume(DAVE, schedule.schedule_id) == resumed


async def test_a_completed_schedule_cannot_be_paused_resumed_or_edited() -> None:
    service, store, _clock = _service()
    schedule = await _create(service, cron=None, at=NOW + timedelta(hours=1))
    store.schedules[schedule.schedule_id] = replace(
        schedule, state=ScheduleState.COMPLETED, next_fire_at=None
    )

    for action in (
        service.pause(DAVE, schedule.schedule_id),
        service.resume(DAVE, schedule.schedule_id),
        service.update(DAVE, schedule.schedule_id, name="again"),
    ):
        with pytest.raises(ScheduleStateError):
            await action


async def test_fires_are_listed_newest_first_within_a_bounded_page() -> None:
    service, store, clock = _service()
    schedule = await _create(service)
    for hour in range(3):
        await manual_fire(store, schedule, clock.now + timedelta(hours=hour), fires_kept=200)

    page = await service.list_fires(DAVE, schedule.schedule_id, limit=2)

    assert page is not None and page.more
    assert [fire.slot for fire in page.fires] == [
        clock.now + timedelta(hours=2),
        clock.now + timedelta(hours=1),
    ]
    assert all(fire.state is FireState.PENDING for fire in page.fires)
    everything = await service.list_fires(DAVE, schedule.schedule_id, limit=10_000)
    assert everything is not None and len(everything.fires) == 3 and not everything.more


async def test_fires_beyond_one_page_are_reached_by_asking_again_before_the_last_slot() -> None:
    service, store, clock = _service()
    schedule = await _create(service)
    for minute in range(FIRES_PAGE_MAX + 50):
        await manual_fire(
            store, schedule, clock.now + timedelta(minutes=minute), fires_kept=FIRES_PAGE_MAX + 50
        )

    first = await service.list_fires(DAVE, schedule.schedule_id, limit=FIRES_PAGE_MAX)
    assert first is not None and first.more and len(first.fires) == FIRES_PAGE_MAX
    older = await service.list_fires(
        DAVE, schedule.schedule_id, limit=FIRES_PAGE_MAX, before=first.fires[-1].slot
    )

    assert older is not None and not older.more and len(older.fires) == 50
    assert older.fires[0].slot == clock.now + timedelta(minutes=49)


async def test_a_goal_schedule_is_made_with_a_round_cap_and_edited_under_the_goals_rules() -> None:
    service, _store, _clock = _service()

    goal = await _create(service, goal_max_rounds=4, target=Target.SAME_CONVERSATION)
    assert goal.goal_max_rounds == 4
    assert (await _create(service)).goal_max_rounds is None

    raised = await service.update(DAVE, goal.schedule_id, goal_max_rounds=10)
    assert raised is not None and raised.goal_max_rounds == 10
    with pytest.raises(ScheduleInputError, match="positive integer"):
        await _create(service, goal_max_rounds=0)
    with pytest.raises(ScheduleInputError, match="at most 2000 characters"):
        await service.update(DAVE, goal.schedule_id, prompt="x" * 2_001)


async def test_a_completed_schedule_is_a_state_error_before_its_cadence_is_judged() -> None:
    service, store, _clock = _service()
    schedule = await _create(service, cron=None, at=NOW + timedelta(hours=1))
    store.schedules[schedule.schedule_id] = replace(
        schedule, state=ScheduleState.COMPLETED, next_fire_at=None
    )

    with pytest.raises(ScheduleStateError):
        await service.update(DAVE, schedule.schedule_id, at=NOW - timedelta(days=1))
    with pytest.raises(ScheduleStateError):
        await service.update(DAVE, schedule.schedule_id, zone="Asia/Tokyo")


async def test_a_zone_only_edit_of_a_single_time_that_has_passed_does_not_ask_for_the_future() -> (
    None
):
    service, store, clock = _service()
    schedule = await _create(service, cron=None, at=NOW + timedelta(hours=1))
    clock.advance(hours=3)  # the time passed, and the Schedule waits paused for a new one
    store.schedules[schedule.schedule_id] = replace(
        schedule, state=ScheduleState.PAUSED, pause_reason="missed", next_fire_at=None
    )

    moved = await service.update(DAVE, schedule.schedule_id, zone="Asia/Tokyo")

    assert moved is not None
    assert (moved.cadence.zone_name, moved.cadence.at) == ("Asia/Tokyo", schedule.cadence.at)
    assert moved.next_fire_at is None


async def test_an_edit_that_leaves_the_cadence_as_it_is_does_not_move_the_next_slot() -> None:
    service, _store, clock = _service()
    schedule = await _create(service)
    clock.advance(days=3)

    same = await service.update(DAVE, schedule.schedule_id, cron="0 8 * * 1")
    rezoned_to_the_same = await service.update(DAVE, schedule.schedule_id, zone="Europe/Stockholm")

    assert same is not None and rezoned_to_the_same is not None
    assert same.next_fire_at == rezoned_to_the_same.next_fire_at == schedule.next_fire_at


def test_the_default_ceiling_is_held_to_what_the_store_can_keep() -> None:
    from pydantic import ValidationError

    SchedulesSettings(default_max_tokens_per_day=2**63 - 1)
    with pytest.raises(ValidationError):
        SchedulesSettings(default_max_tokens_per_day=2**63)


def test_how_long_a_schedules_identity_is_trusted_is_no_setting_of_schedules() -> None:
    """The age is the Runtime Policy ``standing``, one for everything kept on trust, and no key of the configuration.

    The Schedules section refuses the key it had, as it refuses any key it does not know."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        SchedulesSettings(principal_max_age_days=30)  # type: ignore[call-arg]


# -- a check command (ADR 0103 Decision 17) ----------------------------------------------------------

_WATCH: dict[str, Any] = {
    "target": Target.SAME_CONVERSATION,
    "cron": "*/5 * * * *",
    "check": "python3 watch/check.py",
}


def _checking(**settings: Any) -> tuple[ScheduleService, FakeScheduleStore, Clock]:
    clock = Clock(NOW)
    store = FakeScheduleStore(clock)
    service = ScheduleService(
        store=store,
        firer=cast(Any, None),
        settings=SchedulesSettings(**settings),
        checks_available=True,
        clock=clock,
    )
    return service, store, clock


async def test_a_schedule_with_a_check_command_may_recur_as_often_as_a_check_may() -> None:
    service, _store, _clock = _checking()

    watch = await _create(service, **_WATCH)

    assert watch.check == "python3 watch/check.py"
    assert watch.cadence.cron == "*/5 * * * *"
    assert watch.next_fire_at == NOW.replace(minute=5, second=0)
    # The same recurrence with no command is a Run every five minutes, which the Run interval refuses.
    with pytest.raises(CadenceError, match="at least 60 minutes"):
        await _create(service, target=Target.SAME_CONVERSATION, cron="*/5 * * * *")
    # And a check is still held to its own minimum.
    with pytest.raises(CadenceError, match="at least 5 minutes"):
        await _create(service, **{**_WATCH, "cron": "* * * * *"})


async def test_the_check_interval_is_a_setting_and_so_is_the_run_interval_it_does_not_replace() -> (
    None
):
    service, _store, _clock = _checking(min_check_interval_minutes=15)

    with pytest.raises(CadenceError, match="at least 15 minutes"):
        await _create(service, **_WATCH)
    assert (await _create(service, **{**_WATCH, "cron": "*/20 * * * *"})).check is not None


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"target": Target.NEW_CONVERSATION}, "keeps its own conversation"),
        ({"cron": None, "at": NOW + timedelta(days=1)}, "recurs"),
        ({"goal_max_rounds": 3}, "does not start a goal"),
        ({"check": "   "}, "cannot be empty"),
        ({"check": "x" * 2_001}, "at most 2000 characters"),
        ({"check": "a\x00b"}, "NUL"),
    ],
)
async def test_only_a_recurring_schedule_with_its_own_conversation_may_carry_a_check(
    changes: dict[str, Any], fragment: str
) -> None:
    service, store, _clock = _checking()

    with pytest.raises(ScheduleInputError, match=fragment):
        await _create(service, **{**_WATCH, **changes})

    assert store.schedules == {}


async def test_a_deployment_with_no_execution_environment_refuses_a_check_at_creation() -> None:
    service, store, _clock = _service()

    with pytest.raises(ScheduleInputError, match="no execution environment"):
        await _create(service, **_WATCH)

    assert store.schedules == {}


async def test_a_check_command_is_set_replaced_and_removed_by_an_edit_and_each_starts_its_record_afresh() -> (
    None
):
    service, store, _clock = _checking()
    watch = await _create(service, **{**_WATCH, "cron": "0 * * * *"})
    assert watch.check == "python3 watch/check.py"

    kept = await service.update(DAVE, watch.schedule_id, check="python3 watch/other.py")
    assert kept is not None and kept.check == "python3 watch/other.py"
    assert kept.changed_by == "owner"

    store.schedules[watch.schedule_id] = replace(
        store.schedules[watch.schedule_id],
        log=replace(kept.log, failures=2, last_note="curl failed"),
    )
    same = await service.update(DAVE, watch.schedule_id, name="Renamed")
    assert same is not None and same.log.failures == 2  # an edit of something else keeps the record

    replaced = await service.update(DAVE, watch.schedule_id, check="python3 watch/third.py")
    assert replaced is not None and replaced.log.failures == 0 and replaced.log.last_note is None

    removed = await service.update(DAVE, watch.schedule_id, check="")
    assert removed is not None and removed.check is None


async def test_a_command_taken_off_a_schedule_that_recurs_faster_than_a_run_may_is_refused() -> (
    None
):
    service, store, _clock = _checking()
    watch = await _create(service, **_WATCH)

    with pytest.raises(CadenceError, match="at least 60 minutes"):
        await service.update(DAVE, watch.schedule_id, check="")
    assert store.schedules[watch.schedule_id].check == "python3 watch/check.py"

    # Moving the recurrence in the same edit is what lets it go.
    both = await service.update(DAVE, watch.schedule_id, check="", cron="0 * * * *")
    assert both is not None and both.check is None and both.cadence.cron == "0 * * * *"


async def test_a_schedule_with_a_command_cannot_be_edited_into_one_that_cannot_carry_it() -> None:
    service, _store, _clock = _checking()
    watch = await _create(service, **_WATCH)

    with pytest.raises(ScheduleInputError, match="recurs"):
        await service.update(
            DAVE, watch.schedule_id, cron=None, at=NOW + timedelta(days=1), zone="UTC"
        )


async def test_resuming_a_schedule_ends_the_streak_of_failed_checks() -> None:
    service, store, _clock = _checking()
    watch = await _create(service, **_WATCH)
    paused = replace(
        store.schedules[watch.schedule_id],
        state=ScheduleState.PAUSED,
        pause_reason="its check command failed 3 times in a row; the latest: boom",
        log=replace(watch.log, failures=3),
    )
    store.schedules[watch.schedule_id] = paused

    resumed = await service.resume(DAVE, watch.schedule_id)

    assert resumed is not None and resumed.state is ScheduleState.ACTIVE
    assert resumed.log.failures == 0


# -- review: what text an owner or their Agent may put where it is read ---------------------------------


@pytest.mark.parametrize(
    "command",
    [
        "python3 check.py \u202e # evil",  # a directional override
        "python3 check.py\u200e",  # a left-to-right mark
        "python3 check.py\u200b",  # a zero-width space
        "python3 check.py\U000e0041",  # a tag character
        "python3 check.py\x07",  # a control
        "python3 check.py\r --quiet",  # a carriage return
    ],
)
async def test_a_check_command_with_a_character_that_reads_other_than_it_runs_is_refused(
    command: str,
) -> None:
    service, _store, _clock = _checking()

    with pytest.raises(ScheduleInputError, match="plain text"):
        await _create(service, **{**_WATCH, "check": command})


async def test_a_check_command_may_run_over_several_lines_and_use_tabs() -> None:
    service, _store, _clock = _checking()

    watch = await _create(service, **{**_WATCH, "check": "set -e\n\tpython3 watch/check.py\n"})

    assert watch.check == "set -e\n\tpython3 watch/check.py"


async def test_a_name_is_one_line_with_no_character_that_bends_it() -> None:
    service, _store, _clock = _service()

    schedule = await _create(service, name="Weekly\u202e review\u200b\x07 of\n   the filings")

    assert schedule.name == "Weekly review of the filings"
    with pytest.raises(ScheduleInputError, match="needs a name"):
        await _create(service, name="\u202e\u200b \x07")


async def test_the_text_of_an_outside_call_is_refused_when_too_long_or_holding_a_nul() -> None:
    from dlightrag.application.schedules.model import EXTERNAL_TEXT_MAX_CHARS

    service, _store, _clock = _checking()
    schedule = await _create(service, **_WATCH)

    with pytest.raises(ScheduleInputError, match=str(EXTERNAL_TEXT_MAX_CHARS)):
        await service.run_now(
            DAVE, schedule.schedule_id, text="x" * (EXTERNAL_TEXT_MAX_CHARS + 1), external=True
        )
    with pytest.raises(ScheduleInputError, match="NUL"):
        await service.run_now(DAVE, schedule.schedule_id, text="a\x00b", external=True)
