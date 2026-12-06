# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Module composer over fake Modules: order, narrowing, sections and the Child sentence."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field

import pytest
from pydantic import BaseModel

from dlightrag.engine.agent.run.composer import (
    Admitted,
    admit,
    check_child_sentence,
    child_forbidden_tools,
    child_guidance_sentence,
    close_session,
    compose,
    readmit,
)
from dlightrag.engine.agent.run.contract import (
    NO_FACTS,
    Accepted,
    Admission,
    Bound,
    ChildExclusion,
    Declared,
    DeclaredTool,
    Door,
    PromptSection,
    RunEnd,
    RunServices,
    Shape,
)
from dlightrag.engine.agent.run.errors import InvalidToolConfigurationError
from dlightrag.engine.agent.tools.contracts import ToolDeclaration
from tests.support.modules import run_services


class _Arguments(BaseModel):
    query: str = ""


def _tool(name: str) -> DeclaredTool:
    return DeclaredTool(ToolDeclaration(name, f"The {name} tool.", _Arguments))


@dataclass
class _Fake:
    """A Module that declares fixed tools, and the sections and exclusions it is given."""

    key: str
    names: tuple[str, ...] = ()
    sections: tuple[PromptSection, ...] = ()
    child_exclusions: tuple[ChildExclusion, ...] = ()
    seen: list[Shape] = field(default_factory=lambda: [])

    async def admit(self, door: Door) -> Admission[object]:
        return Admission(NO_FACTS)

    def restore(self, accepted: Accepted, run: RunServices) -> object | None:
        return NO_FACTS

    def declare(self, pin: object, shape: Shape) -> Declared:
        self.seen.append(shape)
        return Declared(tuple(_tool(name) for name in self.names), self.sections)

    def bind(self, pin: object, shape: Shape, run: RunServices) -> Bound:
        return Bound({})


def _names(
    modules: list[_Fake],
    pins: Mapping[str, object],
    *,
    child: bool = False,
    tool_names: tuple[str, ...] | None = None,
) -> list[str]:
    composition = compose(modules, pins, child=child, tool_names=tool_names)
    return [declaration.name for declaration in composition.declarations]


def test_registry_order_is_tool_order_and_only_held_modules_declare() -> None:
    first, second, third = _Fake("a", ("a1", "a2")), _Fake("b", ("b1",)), _Fake("c", ("c1", "c2"))

    assert _names([first, second, third], {"c": None, "a": None}) == ["a1", "a2", "c1", "c2"]
    assert second.seen == []


def test_a_declaration_reads_which_other_modules_are_held_and_whether_it_is_a_child() -> None:
    first, second = _Fake("a", ("a1",)), _Fake("b", ("b1",))
    compose([first, second], {"a": None, "b": None}, child=True)

    assert first.seen == second.seen == [Shape(held=frozenset({"a", "b"}), child=True)]


def test_two_modules_declaring_one_name_is_a_composition_failure() -> None:
    with pytest.raises(InvalidToolConfigurationError):
        compose([_Fake("a", ("same",)), _Fake("b", ("same",))], {"a": None, "b": None})


def test_a_list_narrows_in_its_own_order_and_never_fails_for_a_name_not_offered() -> None:
    modules = [_Fake("a", ("read", "read_resource", "grep", "ask_parent", "web"))]
    pins = {"a": None}

    assert _names(modules, pins, tool_names=("web", "nope", "grep")) == ["web", "grep"]
    # ``read`` keeps what it read before ADR 0100, so ``read_resource`` follows it.
    assert _names(modules, pins, tool_names=("read",)) == ["read", "read_resource"]
    # A Child can always ask its parent, and only a Child.
    assert _names(modules, pins, child=True, tool_names=("web",)) == ["web", "ask_parent"]
    assert _names(modules, pins, tool_names=("web",)) == ["web"]


def test_a_child_never_holds_what_the_modules_keep_from_it_whatever_it_asks_for() -> None:
    modules = [
        _Fake(
            "a", ("spawn", "search"), child_exclusions=(ChildExclusion("a", ("spawn",), "{tools}"),)
        ),
        _Fake(
            "b",
            ("mutate",),
            child_exclusions=(ChildExclusion("b", ("mutate",), "{tools}", closes=True),),
        ),
    ]
    pins = {"a": None, "b": None}

    assert child_forbidden_tools(modules) == {"spawn", "mutate"}
    assert _names(modules, pins) == ["spawn", "search", "mutate"]
    assert _names(modules, pins, child=True) == ["search"]
    assert _names(modules, pins, child=True, tool_names=("mutate", "search")) == ["search"]


def test_a_section_is_shown_while_its_session_holds_a_tool_that_switches_it_on() -> None:
    web = PromptSection("Search first.", frozenset({"search_web"}), order=10)
    notes = PromptSection("Write notes.", frozenset({"write"}), order=50, parent_only=True)
    modules = [_Fake("web", ("search_web",), (web,)), _Fake("env", ("write",), (notes,))]
    pins = {"web": None, "env": None}

    parent = compose(modules, pins)
    assert parent.system_sections() == ("Search first.", "Write notes.")
    # A Child holds the same tools and is not told the Run's own habit.
    assert parent.system_sections(child=True) == ("Search first.",)
    # A Session narrowed away from the tool is not told what the tool was for.
    narrowed = compose(modules, pins, tool_names=("write",))
    assert narrowed.system_sections() == ("Write notes.",)


def test_sections_stand_in_their_order_and_equal_orders_keep_the_registry_s() -> None:
    def section(text: str, order: int) -> PromptSection:
        return PromptSection(text, frozenset({"t"}), order=order)

    modules = [
        _Fake("a", ("t",), (section("late", 50), section("first of the tie", 20))),
        _Fake("b", (), (section("early", 10), section("second of the tie", 20))),
    ]

    assert compose(modules, {"a": None, "b": None}).system_sections() == (
        "early",
        "first of the tie",
        "second of the tie",
        "late",
    )


def test_the_child_sentence_is_the_registry_s_whatever_a_run_holds() -> None:
    modules = [
        _Fake("artifacts", child_exclusions=(ChildExclusion("publishing", ("attach",)),)),
        _Fake("children", child_exclusions=(ChildExclusion("children", ("spawn",), "spawning, "),)),
        _Fake(
            "skills",
            child_exclusions=(
                ChildExclusion(
                    "publishing", ("publish", "delete"), "and publishing ({tools})", closes=True
                ),
            ),
        ),
    ]

    # A group stands where the Module that words it stands, over every Module's tools in it.
    assert child_guidance_sentence(modules) == "spawning, and publishing (attach, publish, delete)"


@pytest.mark.parametrize(
    ("exclusions", "problem"),
    [
        ((ChildExclusion("g", ("x",)),), "has no text"),
        ((ChildExclusion("g", ("x",), "one"), ChildExclusion("g", ("y",), "two")), "two texts"),
    ],
)
def test_a_group_with_no_text_or_two_is_refused(
    exclusions: tuple[ChildExclusion, ...], problem: str
) -> None:
    with pytest.raises(ValueError, match=problem):
        child_guidance_sentence([_Fake("a", child_exclusions=exclusions)])


def test_the_group_that_closes_the_sentence_must_stand_last_or_the_sentence_is_refused() -> None:
    closing = _Fake(
        "skills",
        child_exclusions=(
            ChildExclusion("publishing", ("publish",), "and publishing", closes=True),
        ),
    )
    later = _Fake("later", child_exclusions=(ChildExclusion("later", ("x",), "later, "),))

    assert child_guidance_sentence([later, closing]) == "later, and publishing"
    # A Module placed after the closing one would have produced a sentence that does not parse.
    with pytest.raises(ValueError, match="closes the sentence"):
        child_guidance_sentence([closing, later])
    # A process that composes its registry has to name the group that ends it.
    with pytest.raises(ValueError, match="closes the sentence"):
        check_child_sentence([later])
    assert check_child_sentence([later, closing]) == "later, and publishing"


@dataclass
class _Closing(_Fake):
    """A Module that closes when the Run ends, writing its key into a shared log."""

    log: list[str] = field(default_factory=lambda: [])
    error: BaseException | None = None

    async def close(self, pin: object, run: RunServices, end: RunEnd) -> None:
        self.log.append(self.key)
        if self.error is not None:
            raise self.error


async def test_the_modules_of_a_run_close_in_the_reverse_of_registry_order() -> None:
    log: list[str] = []
    first, second, third = (_Closing(key, log=log) for key in ("a", "b", "c"))
    plain = _Fake("plain")
    modules = [first, second, plain, third]

    # A Module the Run does not hold is not closed, and one that closes nothing is skipped.
    pins = {"a": None, "b": None, "plain": None}
    await close_session(modules, pins, run_services(), RunEnd(lease_lost=False))

    assert log == ["b", "a"]


async def test_one_module_failing_to_close_costs_the_others_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: list[str] = []
    modules = [
        _Closing("a", log=log),
        _Closing("b", log=log, error=ConnectionError("down")),
        _Closing("c", log=log),
    ]

    with caplog.at_level(logging.WARNING):
        await close_session(
            modules, {"a": None, "b": None, "c": None}, run_services(), RunEnd(lease_lost=False)
        )

    assert log == ["c", "b", "a"]
    assert "Failed to close a Module of the Run" in caplog.text


async def test_a_cancellation_while_closing_is_held_until_the_last_module_has_closed() -> None:
    log: list[str] = []
    modules = [
        _Closing("a", log=log),
        _Closing("b", log=log, error=asyncio.CancelledError()),
        _Closing("c", log=log),
    ]

    with pytest.raises(asyncio.CancelledError):
        await close_session(
            modules, {"a": None, "b": None, "c": None}, run_services(), RunEnd(lease_lost=False)
        )

    assert log == ["c", "b", "a"]


@dataclass
class _Rereading(_Fake):
    """A Module whose admission is what the owner has enabled now, counted per ask."""

    rereads_when_stale: bool = True
    asked: int = 0

    async def admit(self, door: Door) -> Admission[object]:
        self.asked += 1
        return Admission(NO_FACTS, {"asked": self.asked})


async def test_a_stale_binding_asks_again_only_the_modules_that_read_what_can_change() -> None:
    steady, reading = _Fake("steady"), _Rereading("reading")
    door = Door(
        owner_id="owner",
        caller=None,
        requested_mode="research",
        allowed_modes=frozenset({"research"}),
        person_started=True,
        web_search=False,
        model_guidance="",
    )
    first = await admit([steady, reading], door)

    again = await readmit([steady, reading], door, first)

    assert reading.asked == 2 and again.stored == {"asked": 2}
    assert again.admissions["steady"] is first.admissions["steady"]
    assert isinstance(again, Admitted) and again.pins.keys() == {"steady", "reading"}
