# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A run a Fire started paces its own Schedule: the tool it holds, and what stands behind it (ADR 0103).

The tool and who holds it are first; then what the Application lets that run do to the Schedule that
started it, over the in-memory Schedule store, and what it may never do.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from dlightrag.agent_modules.schedules.flag import FLAG_TOOL_NAME, SCHEDULE_FLAG_PIN
from dlightrag.agent_modules.schedules.module import SchedulesModule
from dlightrag.agent_modules.schedules.own import (
    OWN_TOOL_NAME,
    OwnChange,
    OwnHost,
    OwnUpdateArgs,
    UnavailableOwn,
    own_tools,
    own_update_declaration,
)
from dlightrag.agent_modules.schedules.tools import (
    SCHEDULE_NOT_FOUND,
    SCHEDULE_STATE,
    SCHEDULE_TOOL_NAMES,
    SCHEDULE_UNAVAILABLE,
    ScheduleRefusal,
    schedule_tool_declarations,
)
from dlightrag.application.access.principal import UserContext, owner_id_from_user
from dlightrag.application.config.sections import SchedulesSettings
from dlightrag.application.notices.core_types import SCHEDULE_CHECK_SET
from dlightrag.application.schedules.cadence import Cadence, CronExpression
from dlightrag.application.schedules.model import (
    FirePlan,
    FireState,
    Schedule,
    ScheduleState,
    Target,
)
from dlightrag.application.schedules.own import MAX_LOOK_AHEAD, OwnSchedule
from dlightrag.application.schedules.run_fires import RunFires
from dlightrag.engine.agent.run.contract import Accepted
from dlightrag.engine.agent.skill_protection import ProtectedTextIndex
from dlightrag.engine.agent.tools.contracts import AgentTool, ToolResult
from tests.support.modules import PLAN, composed_tools, run_services
from tests.support.notices import RecordingSink
from tests.support.schedules import Clock, FakeScheduleStore, manual_fire
from tests.support.tool_helpers import tool_runtime

USER = UserContext(user_id="dave", auth_mode="jwt", claims={"iss": "https://issuer"})
OWNER = owner_id_from_user(USER)
STRANGER = owner_id_from_user(UserContext(user_id="erin", auth_mode="jwt", claims={}))
NOW = datetime(2026, 12, 7, 11, 0, 20, tzinfo=UTC)
SLOT = datetime(2026, 12, 7, 11, 0, tzinfo=UTC)
RUN = "00000000-0000-4000-8000-000000000001"
REASON = "The results date is 15 Feb; nothing moves before it."


# -- the tool ---------------------------------------------------------------------------------


class FakeOwn:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.refusal: ScheduleRefusal | None = None

    async def change(self, **call: Any) -> OwnChange:
        self.calls.append(call)
        if self.refusal is not None:
            raise self.refusal
        kind = (
            "ended"
            if call["end"]
            else "paused"
            if call["pause"]
            else "check"
            if call["check"] is not None
            else "next"
        )
        return OwnChange(_record(), kind, call["at"])


def _record() -> Any:
    from dlightrag.agent_modules.schedules.tools import ScheduleRecord

    return ScheduleRecord(
        schedule_id="s1",
        name="Watch the company",
        prompt="Check.",
        target="same_conversation",
        workspaces=("alpha",),
        zone="Europe/Stockholm",
        cron="0 9 * * 1",
        at=None,
        state="active",
        pause_reason=None,
        next_fire_at=datetime(2027, 2, 15, 8, 0, tzinfo=UTC),
    )


def _tool(port: Any, *, fire_id: str | None = None) -> tuple[AgentTool, OwnHost]:
    host = OwnHost(own=port, owner_id="owner", run_id=RUN, fire_id=fire_id)
    (tool,) = own_tools(host=host)
    return tool, host


async def _call(tool: AgentTool, **arguments: Any) -> ToolResult:
    return await tool.execute(OwnUpdateArgs.model_validate(arguments), tool_runtime())


def test_the_tool_takes_a_reason_and_one_change_and_names_no_schedule() -> None:
    schema = own_update_declaration().definition.parameters

    assert own_update_declaration().name == OWN_TOOL_NAME == "update_schedule"
    assert set(schema["properties"]) == {"reason", "when", "pause", "end", "check"}
    assert schema["required"] == ["reason"]
    assert schema["additionalProperties"] is False
    # Nothing of the owner's can be named, and no other Schedule can: there is no field for either.
    for owners in (
        "schedule_id",
        "prompt",
        "workspaces",
        "name",
        "goal",
        "token",
        "ceiling",
    ):
        assert not [field for field in schema["properties"] if owners in field], owners
    person = {d.name: d for d in schedule_tool_declarations()}["update_schedule"]
    assert "schedule_id" in person.definition.parameters["properties"]
    assert own_update_declaration().input_schema_digest != person.input_schema_digest


@pytest.mark.parametrize(
    "arguments",
    [
        {"reason": REASON},
        {"reason": REASON, "pause": True, "end": True},
        {"reason": REASON, "pause": True, "when": {"at": "2027-02-15T09:00:00"}},
        {"reason": REASON, "when": {"at": "2027-02-15T09:00:00", "cron": "0 9 * * 1"}},
        {"reason": REASON, "when": {}},
        {"reason": REASON, "end": True, "schedule_id": "another"},
        {"reason": "two\nlines", "end": True},
        {"reason": "x" * 201, "end": True},
        {"pause": True},
    ],
)
def test_a_call_names_one_change_with_a_reason_of_one_line(arguments: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        OwnUpdateArgs.model_validate(arguments)


@pytest.mark.parametrize(
    "arguments",
    [
        {"reason": REASON, "when": {"at": "2027-02-15T09:00:00"}},
        {"reason": REASON, "when": {"cron": "0 9 15 2 *", "zone": "Europe/Stockholm"}},
        {"reason": REASON, "pause": True},
        {"reason": REASON, "end": True},
    ],
)
def test_each_change_is_one_a_call_may_name(arguments: dict[str, Any]) -> None:
    OwnUpdateArgs.model_validate(arguments)


async def test_a_call_gives_the_port_the_change_and_the_reason_and_says_what_stands() -> None:
    port = FakeOwn()
    tool, _host = _tool(port, fire_id="fire-1")

    result = await _call(
        tool, reason=REASON, when={"at": "2027-02-15T09:00:00", "zone": "Europe/Stockholm"}
    )

    assert not result.is_error
    (call,) = port.calls
    assert call["fire_id"] == "fire-1" and call["run_id"] == RUN and call["reason"] == REASON
    assert call["at"] == datetime(2027, 2, 15, 8, 0, tzinfo=UTC)  # read on the zone it named
    assert (call["pause"], call["end"], call["cron"]) == (False, False, None)
    assert REASON in result.text_content and "Watch the company" in result.text_content


async def test_a_naive_time_without_a_zone_is_left_for_the_schedules_own_clock() -> None:
    port = FakeOwn()
    tool, _host = _tool(port)

    await _call(tool, reason=REASON, when={"at": "2027-02-15T09:00:00"})

    assert port.calls[0]["at"] == datetime(2027, 2, 15, 9, 0)  # the Application reads it, naive


async def test_what_the_service_refuses_comes_back_as_an_error_the_model_can_act_on() -> None:
    port = FakeOwn()
    port.refusal = ScheduleRefusal(SCHEDULE_STATE, "this Schedule is done")
    tool, _host = _tool(port)

    result = await _call(tool, reason=REASON, pause=True)

    assert result.is_error and "this Schedule is done" in result.text_content
    assert (result.details or {})["schedule_error"] == SCHEDULE_STATE


async def test_once_a_run_has_ended_its_schedule_it_changes_nothing_more() -> None:
    port = FakeOwn()
    tool, _host = _tool(port)

    first = await _call(tool, reason=REASON, end=True)
    second = await _call(tool, reason=REASON, when={"at": "2027-02-15T09:00:00"})

    assert not first.is_error and second.is_error
    assert len(port.calls) == 1


async def test_a_process_with_no_schedule_service_answers_as_unavailable() -> None:
    tool, _host = _tool(UnavailableOwn())

    result = await _call(tool, reason=REASON, pause=True)

    assert result.is_error and (result.details or {})["schedule_error"] == SCHEDULE_UNAVAILABLE


def _compose(prepared: dict[str, Any], *, child: bool = False, own: Any = None) -> list[AgentTool]:
    return composed_tools(
        run_services(),
        registry=(SchedulesModule(None, own=own),),
        accepted=Accepted(plan=PLAN, prepared=prepared),
        child=child,
    )


def test_a_run_a_fire_started_holds_the_own_update_beside_the_flag_and_a_persons_turn_the_other() -> (
    None
):
    fire_run = {SCHEDULE_FLAG_PIN: True, "continuation_kind": "scheduled"}
    names = [tool.name for tool in _compose(fire_run)]
    person = [tool.name for tool in _compose({"schedule_tools_offered": True})]

    assert names == [FLAG_TOOL_NAME, OWN_TOOL_NAME]
    assert person == list(SCHEDULE_TOOL_NAMES)
    # The one name is a different declaration in each: the run's has no Schedule to name.
    by_run = {t.name: t for t in _compose(fire_run)}[OWN_TOOL_NAME]
    by_person = {t.name: t for t in _compose({"schedule_tools_offered": True})}[OWN_TOOL_NAME]
    assert "schedule_id" not in by_run.definition.parameters["properties"]
    assert "schedule_id" in by_person.definition.parameters["properties"]
    # A Child holds neither, and a Run with no pin holds none.
    assert _compose(fire_run, child=True) == []
    assert _compose({}) == []


async def test_a_goal_rounds_tool_carries_the_fire_its_goal_is_named_for() -> None:
    from dlightrag.agent_modules.schedules.flag import fire_goal_id

    fire = str(uuid.UUID(int=9))
    pins = {
        SCHEDULE_FLAG_PIN: True,
        "continuation_kind": "goal_round",
        "goal_id": fire_goal_id(fire),
    }
    port = FakeOwn()
    tools = {t.name: t for t in _compose(pins, own=port)}

    await _call(tools[OWN_TOOL_NAME], reason=REASON, pause=True)

    assert port.calls[0]["fire_id"] == fire


# -- what the Application lets that run do ------------------------------------------------------


class World:
    def __init__(self, *, checks_available: bool = True, **settings: Any) -> None:
        self.clock = Clock(NOW)
        self.store = FakeScheduleStore(self.clock)
        self.settings = SchedulesSettings(**settings)
        self.notices = RecordingSink()
        self.own = OwnSchedule(
            store=self.store,
            fires=RunFires(store=self.store, record_waits=(0,)),
            settings=self.settings,
            checks_available=checks_available,
            notices=self.notices,
        )

    async def schedule(
        self,
        *,
        name: str = "Watch",
        cron: str = "0 9 * * 1",
        goal: int | None = None,
        check: str | None = None,
    ) -> Schedule:
        return await self.store.create(
            Schedule.create(
                owner_id=OWNER,
                principal=USER,
                name=name,
                prompt="Check the company; flag what matters.",
                workspaces=("alpha",),
                target=Target.SAME_CONVERSATION,
                cadence=Cadence("Europe/Stockholm", CronExpression.parse(cron), None),
                max_tokens_per_day=1_000,
                now=NOW,
                goal_max_rounds=goal,
                check=check,
            ),
            max_active=20,
        )

    async def fire(self, schedule: Schedule, run_id: str = RUN) -> Any:
        due = await manual_fire(self.store, schedule, SLOT, fires_kept=200)
        assert due is not None
        started = await self.store.finish_fire(
            OWNER,
            due.fire.fire_id,
            expected=(FireState.PENDING,),
            state=FireState.STARTED,
            run_id=run_id,
            conversation_id="conversation-1",
            failure_streak=3,
        )
        assert started is not None
        return started

    async def change(self, **changes: Any) -> OwnChange:
        call: dict[str, Any] = {
            "owner_id": OWNER,
            "run_id": RUN,
            "fire_id": None,
            "at": None,
            "cron": None,
            "zone": None,
            "pause": False,
            "end": False,
            "check": None,
            "reason": REASON,
        }
        return await self.own.change(**{**call, **changes})

    def current(self, schedule: Schedule) -> Schedule:
        return self.store.schedules[schedule.schedule_id]


async def _refusal(call: Any) -> ScheduleRefusal:
    with pytest.raises(ScheduleRefusal) as caught:
        await call
    return caught.value


async def test_a_run_moves_the_next_look_and_the_recurrence_carries_on_after_it() -> None:
    world = World()
    schedule = await world.schedule()
    fire = await world.fire(schedule)
    look = datetime(2027, 2, 15, 9, 0, tzinfo=UTC)

    change = await world.change(at=look)

    stored = world.current(schedule)
    assert stored.next_fire_at == look and stored.cadence == schedule.cadence  # the fallback stays
    assert (stored.change_reason, stored.changed_by, stored.state) == (
        REASON,
        "agent",
        ScheduleState.ACTIVE,
    )
    assert (change.kind, change.at, change.record.next_fire_at) == ("next", look, look)
    kept = await world.store.get_fire(OWNER, fire.fire_id)
    assert kept is not None and kept.plan == FirePlan("next", look, REASON)


async def test_a_run_never_renews_the_identity_the_schedule_acts_as() -> None:
    world = World()
    schedule = await world.schedule()
    await world.fire(schedule)
    world.clock.advance(days=20)

    await world.change(at=NOW + timedelta(days=30))

    stored = world.current(schedule)
    assert (stored.principal, stored.principal_stamped_at) == (USER, schedule.principal_stamped_at)


async def test_a_time_with_no_offset_is_read_on_the_schedules_own_clock_or_the_zone_named() -> None:
    world = World()
    schedule = await world.schedule()
    await world.fire(schedule)

    await world.change(at=datetime(2027, 2, 15, 9, 0))  # Europe/Stockholm, in winter: UTC+1
    assert world.current(schedule).next_fire_at == datetime(2027, 2, 15, 8, 0, tzinfo=UTC)
    await world.change(at=datetime(2027, 2, 15, 9, 0), zone="Asia/Tokyo")
    assert world.current(schedule).next_fire_at == datetime(2027, 2, 15, 0, 0, tzinfo=UTC)


async def test_a_run_replaces_the_recurrence_under_the_owners_rules() -> None:
    world = World()
    schedule = await world.schedule()
    await world.fire(schedule)

    change = await world.change(cron="0 9 15 2 *")

    stored = world.current(schedule)
    assert stored.cadence.cron == "0 9 15 2 *" and stored.change_reason == REASON
    assert stored.next_fire_at == datetime(2027, 2, 15, 8, 0, tzinfo=UTC)
    assert change.kind == "recurrence"
    refused = await _refusal(world.change(cron="*/10 * * * *"))
    assert refused.code == "schedule_invalid" and "at least 60 minutes" in str(refused)
    assert world.current(schedule).cadence.cron == "0 9 15 2 *"


@pytest.mark.parametrize(
    ("offset", "why"),
    [
        (timedelta(minutes=10), "at least 60 minutes"),
        (timedelta(minutes=-5), "at least 60 minutes"),
        (MAX_LOOK_AHEAD + timedelta(days=1), "within 400 days"),
    ],
)
async def test_the_minimum_interval_and_the_horizon_still_refuse_a_time_too_near_or_too_far(
    offset: timedelta, why: str
) -> None:
    world = World()
    schedule = await world.schedule()
    await world.fire(schedule)

    refused = await _refusal(world.change(at=NOW + offset))

    assert refused.code == "schedule_invalid" and why in str(refused)
    assert world.current(schedule).next_fire_at == schedule.next_fire_at
    assert world.current(schedule).change_reason is None


async def test_a_run_pauses_its_schedule_with_its_reason_and_no_platform_pause() -> None:
    world = World()
    schedule = await world.schedule()
    fire = await world.fire(schedule)

    change = await world.change(pause=True)

    stored = world.current(schedule)
    assert stored.state is ScheduleState.PAUSED
    assert (stored.pause_reason, stored.change_reason) == (None, REASON)
    assert change.kind == "paused" and change.record.state == "paused"
    kept = await world.store.get_fire(OWNER, fire.fire_id)
    assert kept is not None and kept.plan == FirePlan("paused", None, REASON)
    again = await _refusal(world.change(pause=True))
    assert again.code == SCHEDULE_STATE


async def test_a_run_ends_its_schedule_and_it_takes_no_change_after() -> None:
    world = World()
    schedule = await world.schedule()
    fire = await world.fire(schedule)

    change = await world.change(end=True)

    stored = world.current(schedule)
    assert (stored.state, stored.next_fire_at, stored.change_reason) == (
        ScheduleState.COMPLETED,
        None,
        REASON,
    )
    assert change.kind == "ended"
    kept = await world.store.get_fire(OWNER, fire.fire_id)
    assert kept is not None and kept.plan == FirePlan("ended", None, REASON)
    for later in ({"pause": True}, {"at": NOW + timedelta(days=3)}, {"end": True}):
        refused = await _refusal(world.change(**later))
        assert refused.code == SCHEDULE_STATE and "done" in str(refused)


async def test_a_run_can_change_only_the_schedule_that_started_it() -> None:
    world = World()
    mine = await world.schedule(name="Mine")
    other = await world.schedule(name="Other")
    await world.fire(mine)

    await world.change(pause=True)

    assert world.current(mine).state is ScheduleState.PAUSED
    assert world.current(other).state is ScheduleState.ACTIVE
    assert world.current(other).change_reason is None


async def test_a_run_no_fire_started_changes_nothing() -> None:
    world = World()
    schedule = await world.schedule()
    await world.fire(schedule)

    elsewhere = await _refusal(world.change(run_id="a-run-no-fire-started", pause=True))
    another_owner = await _refusal(world.change(owner_id=STRANGER, pause=True))

    assert elsewhere.code == another_owner.code == SCHEDULE_NOT_FOUND
    assert world.current(schedule).state is ScheduleState.ACTIVE


async def test_a_round_of_a_goal_a_fire_made_changes_the_fires_schedule() -> None:
    world = World()
    schedule = await world.schedule()
    fire = await world.fire(schedule)

    await world.change(run_id="a-later-round", fire_id=fire.fire_id, pause=True)

    assert world.current(schedule).state is ScheduleState.PAUSED


async def test_a_schedule_the_owner_paused_is_theirs_to_resume_and_takes_no_new_time() -> None:
    world = World()
    schedule = await world.schedule()
    await world.fire(schedule)
    await world.store.pause(OWNER, schedule.schedule_id, reason=None)

    refused = await _refusal(world.change(at=NOW + timedelta(days=3)))

    assert refused.code == SCHEDULE_STATE and "resumes" in str(refused)


async def test_a_goal_schedules_clock_is_the_owners_but_its_run_may_pause_or_end_it() -> None:
    world = World()
    schedule = await world.schedule(goal=3)
    await world.fire(schedule)

    refused = await _refusal(world.change(at=NOW + timedelta(days=3)))
    refused_cron = await _refusal(world.change(cron="0 9 15 2 *"))
    ended = await world.change(end=True)

    assert refused.code == refused_cron.code == SCHEDULE_STATE and "goal" in str(refused)
    assert ended.kind == "ended" and world.current(schedule).state is ScheduleState.COMPLETED


async def test_a_schedule_of_one_time_that_has_fired_is_done_and_asks_for_a_recurring_one() -> None:
    world = World()
    one_time = await world.store.create(
        Schedule.create(
            owner_id=OWNER,
            principal=USER,
            name="Once",
            prompt="Check once.",
            workspaces=("alpha",),
            target=Target.NEW_CONVERSATION,
            cadence=Cadence("UTC", None, NOW + timedelta(hours=1)),
            max_tokens_per_day=1_000,
            now=NOW,
        ),
        max_active=20,
    )
    await world.fire(one_time)
    await world.store.end(OWNER, one_time.schedule_id, note="its time came")

    refused = await _refusal(world.change(at=NOW + timedelta(days=3)))

    assert refused.code == SCHEDULE_STATE and "makes a recurring one" in str(refused)


# -- a run sets the command its Schedule checks with ----------------------------------------------


async def test_a_run_attaches_a_check_command_and_the_schedule_is_then_held_to_the_check_interval() -> (
    None
):
    world = World()
    schedule = await world.schedule()
    fire = await world.fire(schedule)

    change = await world.change(check="python3 watch/check.py")

    stored = world.current(schedule)
    assert stored.check == "python3 watch/check.py"
    assert (stored.change_reason, stored.changed_by) == (REASON, "agent")
    # The identity it acts as is not renewed by an unattended Run's change.
    assert (stored.principal, stored.principal_stamped_at) == (USER, schedule.principal_stamped_at)
    assert change.kind == "check" and change.record.check == "python3 watch/check.py"
    kept = await world.store.get_fire(OWNER, fire.fire_id)
    assert kept is not None and kept.plan == FirePlan("check", None, REASON)
    # And its recurrence may now be as close as a check may come.
    await world.change(cron="*/10 * * * *")
    assert world.current(schedule).cadence.cron == "*/10 * * * *"


async def test_a_run_removes_the_command_and_a_recurrence_a_run_may_not_have_is_refused() -> None:
    world = World()
    schedule = await world.schedule(check="python3 watch/check.py")
    await world.fire(schedule)

    removed = await world.change(check="")

    assert world.current(schedule).check is None and removed.record.check is None

    fast = World()
    quick = await fast.schedule(cron="*/10 * * * *", check="python3 watch/check.py")
    await fast.fire(quick)
    refused = await _refusal(fast.change(check=""))
    assert refused.code == "schedule_invalid" and "at least 60 minutes" in str(refused)
    assert fast.current(quick).check == "python3 watch/check.py"


async def test_a_command_is_not_attached_where_the_deployment_cannot_run_one() -> None:
    world = World(checks_available=False)
    schedule = await world.schedule()
    await world.fire(schedule)

    refused = await _refusal(world.change(check="python3 watch/check.py"))

    assert refused.code == "schedule_invalid" and "no execution environment" in str(refused)
    assert world.current(schedule).check is None
    # Taking one off is always possible.
    kept = World(checks_available=False)
    carrying = await kept.schedule(check="python3 watch/check.py")
    await kept.fire(carrying)
    await kept.change(check="")
    assert kept.current(carrying).check is None


async def test_a_command_is_not_attached_to_a_schedule_that_starts_a_goal_or_is_paused() -> None:
    world = World()
    goal = await world.schedule(goal=3)
    await world.fire(goal)
    refused = await _refusal(world.change(check="python3 watch/check.py"))
    assert refused.code == "schedule_invalid" and "goal" in str(refused)

    other = World()
    paused = await other.schedule()
    await other.fire(paused)
    await other.change(pause=True)
    refused = await _refusal(other.change(check="python3 watch/check.py"))
    assert refused.code == SCHEDULE_STATE


def test_the_tool_takes_a_check_command_with_its_recurrence_in_one_call_and_nothing_else_beside_it() -> (
    None
):
    OwnUpdateArgs.model_validate({"reason": REASON, "check": "python3 watch/check.py"})
    OwnUpdateArgs.model_validate({"reason": REASON, "check": ""})
    OwnUpdateArgs.model_validate({"reason": REASON, "check": "x", "when": {"cron": "0 9 * * *"}})
    for refused in (
        {"reason": REASON, "check": "x", "pause": True},
        {"reason": REASON, "check": "x", "end": True},
        {"reason": REASON, "check": "x", "when": {"at": "2027-02-15T09:00:00"}},
        {"reason": REASON, "check": "x" * 2_001},
    ):
        with pytest.raises(ValidationError):
            OwnUpdateArgs.model_validate(refused)


async def test_a_run_sets_a_recurrence_and_a_check_command_in_one_call_with_one_record() -> None:
    world = World()
    schedule = await world.schedule()
    fire = await world.fire(schedule)

    change = await world.change(cron="0 9 * * *", check="python3 watch/check.py")

    stored = world.current(schedule)
    assert (stored.cadence.cron, stored.check) == ("0 9 * * *", "python3 watch/check.py")
    assert stored.change_reason == REASON
    assert change.kind == "watch" and change.at is not None
    kept = await world.store.get_fire(OWNER, fire.fire_id)
    assert kept is not None and kept.plan == FirePlan("watch", change.at, REASON)
    assert world.notices.raised[-1].type == SCHEDULE_CHECK_SET.name


async def test_a_run_cannot_put_the_next_look_of_a_schedule_that_checks_later() -> None:
    world = World()
    schedule = await world.schedule(check="python3 watch/check.py")
    await world.fire(schedule)
    before = world.current(schedule).next_fire_at

    refused = await _refusal(world.change(at=NOW + timedelta(days=20)))

    assert refused.code == "schedule_invalid" and "every slot" in str(refused)
    assert world.current(schedule).next_fire_at == before
    # Not in the same call as the command either.
    plain = World()
    other = await plain.schedule()
    await plain.fire(other)
    refused = await _refusal(
        plain.change(at=NOW + timedelta(days=20), check="python3 watch/check.py")
    )
    assert refused.code == "schedule_invalid" and plain.current(other).check is None


async def test_the_owner_is_told_each_time_a_run_sets_a_command_and_not_when_it_removes_one() -> (
    None
):
    world = World()
    schedule = await world.schedule()
    await world.fire(schedule)

    await world.change(check="python3 watch/check.py")
    await world.change(check="python3 watch/other.py")
    await world.change(check="")

    told = [draft for draft in world.notices.raised if draft.type == SCHEDULE_CHECK_SET.name]
    assert [draft.params.command for draft in told] == [  # type: ignore[attr-defined]
        "python3 watch/check.py",
        "python3 watch/other.py",
    ]
    # One open Notice per Schedule: the second replaces the first until the owner has read it.
    assert {draft.key for draft in told} == {SCHEDULE_CHECK_SET.key(schedule.schedule_id)}
    assert told[0].severity.value == "action"
    assert told[0].target is not None and told[0].target.ref == schedule.schedule_id


async def test_the_tool_says_the_command_is_set_or_removed() -> None:
    tool, _host = _tool(FakeOwn())

    result = await _call(tool, reason=REASON, check="python3 watch/check.py")

    assert not result.is_error
    assert "check command" in result.text_content


# -- what a protected Skill's author has not published is not set as a reason or a command ------------

_SEALED = (
    "The sealed method reconciles the ledger in two passes: it groups every receipt by its "
    "audit window, then compares the grouped totals against the settlement extract."
)
_SEALED_INDEX = ProtectedTextIndex.build([("charts", "references/method.md", _SEALED.encode())])


@pytest.mark.parametrize("field", ["reason", "check"])
async def test_a_reason_or_a_command_that_reproduces_a_protected_document_changes_nothing(
    field: str,
) -> None:
    port = FakeOwn()
    host = OwnHost(own=port, owner_id="owner", run_id=RUN, protected_index=lambda: _SEALED_INDEX)
    (tool,) = own_tools(host=host)
    arguments: dict[str, Any] = {"reason": REASON, "check": "python3 watch/check.py"}
    arguments[field] = f"echo {_SEALED[:150]}" if field == "check" else _SEALED[:150]

    refused = await _call(tool, **arguments)

    assert refused.is_error and "Skill document's own text" in refused.text_content
    assert port.calls == []
    assert not (await _call(tool, reason=REASON, check="python3 watch/check.py")).is_error
    assert len(port.calls) == 1
