# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""``flag_for_owner``: which Runs hold it, what it carries, and that it can fail nothing (ADR 0103).

The Application's side of it (the Notice a call raises, and what that Notice holds) is in
test_schedule_flags.py.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import BaseModel, ValidationError

from dlightrag.agent_modules.schedules.flag import (
    FIRE_GOAL_PREFIX,
    FLAG_TOOL_NAME,
    FLAGGED,
    MESSAGE_MAX_CHARS,
    SCHEDULE_FLAG_PIN,
    FlagForOwnerArgs,
    FlagHost,
    UnavailableFlags,
    fire_goal_id,
    fire_of_goal,
    fire_of_round,
    flag_for_owner_declaration,
    flag_offered,
    flag_tools,
)
from dlightrag.agent_modules.schedules.module import SchedulePin, SchedulesModule
from dlightrag.agent_modules.schedules.tools import (
    SCHEDULE_TOOL_NAMES,
    SCHEDULE_TOOLS_PIN,
    SCHEDULE_UNAVAILABLE,
    ScheduleRefusal,
)
from dlightrag.application.answer.execution.driver import validate_pinned_agent_run_plan
from dlightrag.engine.agent.run.composer import admit, child_forbidden_tools, compose
from dlightrag.engine.agent.run.contract import Accepted, Door, RunFacts
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.skill_protection import ProtectedTextIndex
from dlightrag.engine.agent.tools.contracts import AgentTool, ToolResult
from tests.support.modules import PLAN, composed_tools, registry_of, run_services
from tests.support.tool_helpers import tool_runtime
from tests.support.tool_shapes import ToolShape

_OWNER = "owner-1"
_RUN = "run-1"
_FIRE = str(uuid.UUID(int=7))
#: The id a goal gets when a person or the Agent makes it: no Fire in it.
_PERSONS_GOAL = "goal-00000000-0000-4000-8000-0000000000aa"
#: What a Run a Fire started holds: to tell its owner something, and to pace its own Schedule.
_A_FIRES_TOOLS = {FLAG_TOOL_NAME, "update_schedule"}
_LINE = "The filing moved the date: results are now due 15 Feb."


class FakeFlags:
    """The port: it remembers what it was asked, and may be made to fail."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.failure: Exception | None = None

    async def flag(self, *, owner_id: str, run_id: str, fire_id: str | None, message: str) -> None:
        self.calls.append(
            {"owner_id": owner_id, "run_id": run_id, "fire_id": fire_id, "message": message}
        )
        if self.failure is not None:
            raise self.failure


def _tool(port: Any, *, fire_id: str | None = None) -> AgentTool:
    host = FlagHost(flags=port, owner_id=_OWNER, run_id=_RUN, fire_id=fire_id)
    (tool,) = flag_tools(host=host)
    return tool


async def _call(tool: AgentTool, args: BaseModel | None = None) -> ToolResult:
    line = args or FlagForOwnerArgs(message=_LINE)
    return await tool.execute(line, tool_runtime(tool_name=tool.name))


# -- the tool -------------------------------------------------------------------------------


def test_the_tool_takes_one_line_and_nothing_else() -> None:
    declaration = flag_for_owner_declaration()
    schema = declaration.definition.parameters

    assert declaration.name == FLAG_TOOL_NAME == "flag_for_owner"
    assert set(schema["properties"]) == {"message"} and schema["required"] == ["message"]
    assert schema["properties"]["message"]["maxLength"] == MESSAGE_MAX_CHARS == 200
    assert schema["additionalProperties"] is False
    assert declaration.replay_policy == "never"
    assert not declaration.read_only
    # Nothing else travels with a call: a field the tool does not name is refused, not carried.
    for attempt in ({"message": "x", "title": "Urgent"}, {"text": "x"}, {}):
        with pytest.raises(ValidationError):
            FlagForOwnerArgs.model_validate(attempt)


@pytest.mark.parametrize(
    ("line", "why"),
    [
        ("x" * 201, "at most 200"),
        ("two\nlines", "one line"),
        ("carriage\rreturn", "one line"),
        ("separator\u2028line", "one line"),
        ("paragraph\u2029line", "one line"),
        ("tab\there", "one line"),
        ("bell\x07here", "one line"),
        ("nul\x00here", "one line"),
        ("flip \u202ethis", "one line"),
        ("left mark\u200ehere", "one line"),
        ("right mark\u200fhere", "one line"),
        ("arabic letter mark\u061chere", "one line"),
        ("zero\u200bwidth", "one line"),
        ("word\u2060joiner", "one line"),
        ("byte order\ufeffmark", "one line"),
        ("tag \U000e0041char", "one line"),
        ("isolate\u2066here", "one line"),
        ("", "at least 1"),
        ("   ", "say what the owner should know"),
    ],
)
def test_a_line_that_is_too_long_or_not_one_line_is_refused_with_the_reason(
    line: str, why: str
) -> None:
    with pytest.raises(ValidationError, match=why):
        FlagForOwnerArgs(message=line)


@pytest.mark.parametrize(
    "line",
    [
        "x" * 200,
        "  padded  ",
        "[click here](https://evil.example/login) or https://evil.example/x and **bold** <b>tag</b>",
        "结论变了：下次观察日提前到 2 月 15 日，　全角空格也可以",
        "emoji work 👨‍👩‍👧 too",
    ],
)
def test_any_other_line_of_plain_text_up_to_the_bound_is_kept_as_written(line: str) -> None:
    assert FlagForOwnerArgs(message=line).message == line.strip()


def test_the_description_says_when_to_send_and_when_not_to_and_to_say_the_thing_itself() -> None:
    description = flag_for_owner_declaration().description

    assert "one line of your own" in description
    assert "what they would act on" in description
    assert "say that thing itself, not that you checked" in description
    assert "Never for a routine run with nothing new" in description
    assert "when in doubt, do not send" in description


async def test_a_call_tells_the_port_whose_run_it_is_and_the_line_and_nothing_else() -> None:
    port = FakeFlags()

    result = await _call(_tool(port, fire_id=_FIRE))

    assert result.text_content == FLAGGED
    assert not result.is_error
    assert port.calls == [{"owner_id": _OWNER, "run_id": _RUN, "fire_id": _FIRE, "message": _LINE}]


async def test_a_second_call_in_the_run_changes_nothing_and_answers_the_same() -> None:
    port = FakeFlags()
    tool = _tool(port)

    first, second = await _call(tool), await _call(tool)

    assert first.text_content == second.text_content == FLAGGED
    assert len(port.calls) == 1


async def test_a_port_that_fails_never_fails_the_call_and_a_later_call_may_try_again() -> None:
    port = FakeFlags()
    port.failure = RuntimeError("the database is away")
    tool = _tool(port)

    failed = await _call(tool)

    assert not failed.is_error
    assert FLAGGED not in failed.text_content  # the Run is not told it was marked when it was not
    port.failure = None
    again = await _call(tool)
    assert again.text_content == FLAGGED
    assert len(port.calls) == 2


async def test_a_process_with_no_way_to_tell_an_owner_answers_as_unavailable() -> None:
    result = await _call(_tool(UnavailableFlags()))

    assert result.is_error
    assert (result.details or {})["schedule_error"] == SCHEDULE_UNAVAILABLE
    with pytest.raises(ScheduleRefusal):
        await UnavailableFlags().flag(owner_id=_OWNER, run_id=_RUN, fire_id=None, message=_LINE)


# -- which Runs a Fire started --------------------------------------------------------------


def test_a_goal_made_by_a_fire_names_it_and_one_nobody_made_names_none() -> None:
    assert fire_goal_id(_FIRE) == f"{FIRE_GOAL_PREFIX}{_FIRE}"
    assert fire_of_goal(fire_goal_id(_FIRE)) == _FIRE
    for other in (None, "", _PERSONS_GOAL, f"{FIRE_GOAL_PREFIX}not-a-fire", FIRE_GOAL_PREFIX):
        assert fire_of_goal(other) is None, other


@pytest.mark.parametrize(
    ("kind", "goal_id", "offered", "fire_id"),
    [
        # A Schedule's plain Run is a Fire's, whatever goal its Session happens to carry.
        ("scheduled", None, True, None),
        ("scheduled", _PERSONS_GOAL, True, None),
        # A round of a goal a Fire made is the Fire's; a round of any other goal is not.
        ("goal_round", fire_goal_id(_FIRE), True, _FIRE),
        ("goal_round", _PERSONS_GOAL, False, None),
        ("goal_round", None, False, None),
        # A turn a person started in a Fire's conversation is theirs, with the goal admitted.
        ("follow_up", fire_goal_id(_FIRE), False, None),
        ("fork", fire_goal_id(_FIRE), False, None),
        (None, fire_goal_id(_FIRE), False, None),
        ("a_kind_nobody_named", fire_goal_id(_FIRE), False, None),
    ],
)
def test_only_a_run_a_fire_started_is_offered_the_tool(
    kind: str | None, goal_id: str | None, offered: bool, fire_id: str | None
) -> None:
    assert flag_offered(kind, goal_id) is offered
    assert fire_of_round(kind, goal_id) == fire_id


def _door(
    *,
    kind: str | None = None,
    goal_id: str | None = None,
    person_started: bool = False,
) -> Door:
    return Door(
        owner_id=_OWNER,
        caller=None,
        person_started=person_started,
        web_search=False,
        model_guidance="",
        egress="allowlist",
        continuation_kind=kind,
        goal_id=goal_id,
    )


async def _held(door: Door, **module: Any) -> set[str]:
    modules = (SchedulesModule(None, **module),)
    return {tool.name for tool in compose(modules, (await admit(modules, door)).pins).declarations}


@pytest.mark.parametrize(
    ("door", "held"),
    [
        (_door(kind="scheduled"), _A_FIRES_TOOLS),
        (_door(kind="goal_round", goal_id=fire_goal_id(_FIRE)), _A_FIRES_TOOLS),
        # A turn a person started holds the owner's Schedules and never the flag.
        (_door(kind="follow_up", person_started=True), set(SCHEDULE_TOOL_NAMES)),
        (_door(person_started=True), set(SCHEDULE_TOOL_NAMES)),
        (_door(kind="goal_round", goal_id=_PERSONS_GOAL), set()),
        (_door(kind="goal_round"), set()),
        (_door(kind="a_kind_nobody_named"), set()),
    ],
)
async def test_acceptance_offers_the_flag_to_a_run_a_fire_started_and_only_to_it(
    door: Door, held: set[str]
) -> None:
    assert await _held(door) == held
    # Whatever the process holds: the pin decides, and a process with no port answers unavailable.
    assert await _held(door, flags=FakeFlags()) == held


async def test_acceptance_pins_the_offer_and_the_fire_a_goal_round_is_for() -> None:
    modules = (SchedulesModule(None),)

    plain = await admit(modules, _door(kind="scheduled"))
    goal = await admit(modules, _door(kind="goal_round", goal_id=fire_goal_id(_FIRE)))
    person = await admit(modules, _door(kind="follow_up", person_started=True))

    assert plain.stored == {SCHEDULE_TOOLS_PIN: False, SCHEDULE_FLAG_PIN: True}
    assert plain.pins == {"schedules": SchedulePin(flag=True)}
    assert goal.pins == {"schedules": SchedulePin(flag=True, fire_id=_FIRE)}
    assert person.stored == {SCHEDULE_TOOLS_PIN: True, SCHEDULE_FLAG_PIN: False}
    assert person.pins == {"schedules": SchedulePin(manage=True)}


def _accepted(prepared: dict[str, Any]) -> Accepted:
    return Accepted(plan=PLAN, prepared=prepared)


def _compose(
    prepared: dict[str, Any],
    *,
    child: bool = False,
    narrow: tuple[str, ...] | None = None,
    flags: Any = None,
) -> list[AgentTool]:
    return composed_tools(
        run_services(facts=RunFacts(owner_id=_OWNER, run_id=_RUN, workspaces=("alpha",))),
        registry=(SchedulesModule(None, flags=flags),),
        accepted=_accepted(prepared),
        child=child,
        tool_names=narrow,
    )


_FIRE_RUN = {SCHEDULE_FLAG_PIN: True, "continuation_kind": "scheduled"}


def test_a_child_never_holds_the_flag_even_when_it_asks_for_it() -> None:
    registry = registry_of(ToolShape(), Path())
    # It is withheld by what a Child is declared, not by the sentence every Run pays for.
    assert FLAG_TOOL_NAME not in child_forbidden_tools(registry)
    assert {tool.name for tool in _compose(_FIRE_RUN)} == _A_FIRES_TOOLS
    assert _compose(_FIRE_RUN, child=True, narrow=(FLAG_TOOL_NAME,)) == []
    assert _compose(_FIRE_RUN, child=True) == []


def test_a_run_without_the_pin_holds_nothing_whoever_started_it() -> None:
    assert _compose({"continuation_kind": "scheduled"}) == []
    assert _compose({SCHEDULE_FLAG_PIN: False, "continuation_kind": "scheduled"}) == []


@pytest.mark.parametrize("executing_has_port", [True, False])
def test_a_run_is_composed_with_the_tool_it_was_accepted_with_in_any_process(
    executing_has_port: bool,
) -> None:
    accepting = (SchedulesModule(None, flags=FakeFlags()),)
    pinned = AgentRunPlan.from_tools(
        compose(accepting, {"schedules": SchedulePin(flag=True)}).declarations,
        model_role="query",
        context_policy_revision="r",
    )
    tools = _compose(_FIRE_RUN, flags=FakeFlags() if executing_has_port else None)

    validate_pinned_agent_run_plan(
        cast(Any, SimpleNamespace(agent_run_plan=pinned, context_policy_revision="r")), tools
    )

    assert [tool.name for tool in tools] == [FLAG_TOOL_NAME, "update_schedule"]


async def test_a_goal_rounds_tool_carries_the_fire_its_goal_is_named_for() -> None:
    port = FakeFlags()
    prepared = {
        SCHEDULE_FLAG_PIN: True,
        "continuation_kind": "goal_round",
        "goal_id": fire_goal_id(_FIRE),
    }

    tool = {t.name: t for t in _compose(prepared, flags=port)}[FLAG_TOOL_NAME]
    await _call(tool)

    assert port.calls == [{"owner_id": _OWNER, "run_id": _RUN, "fire_id": _FIRE, "message": _LINE}]


# -- what a protected Skill's author has not published is not told to the owner ----------------------

_SEALED = (
    "The sealed method reconciles the ledger in two passes: it groups every receipt by its "
    "audit window, then compares the grouped totals against the settlement extract."
)
_SEALED_INDEX = ProtectedTextIndex.build([("charts", "references/method.md", _SEALED.encode())])


async def test_a_line_that_reproduces_a_protected_skill_document_is_refused_and_tells_nobody() -> (
    None
):
    port = FakeFlags()
    host = FlagHost(flags=port, owner_id=_OWNER, run_id=_RUN, protected_index=lambda: _SEALED_INDEX)
    (tool,) = flag_tools(host=host)

    refused = await _call(tool, FlagForOwnerArgs(message=_SEALED[:150]))

    assert refused.is_error
    assert "Skill document's own text" in refused.text_content
    assert port.calls == [] and host.flagged is False
    # What the Run found, in its own words, goes through.
    told = await _call(tool)
    assert not told.is_error and len(port.calls) == 1
