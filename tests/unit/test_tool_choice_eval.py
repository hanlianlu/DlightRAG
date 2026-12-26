# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The tool-choice comparison of ADR 0137: its case files, its scoring, and both arms run end to
end over the product's Modules with a scripted model. Nothing here calls a model."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from dlightrag.agent_modules.connections.module import ConnectionsModule
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.messages import (
    LOAD_TOOLS,
    LOADED_TOOLS,
    AssistantTurn,
    ToolCall,
    ToolDefinition,
)
from tests.support.modules import door_registry_of, replacing
from tests.support.tool_shapes import EVERYTHING, ToolShape

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_tool_choice_eval.py"
_spec = importlib.util.spec_from_file_location("run_tool_choice_eval", _SCRIPT)
assert _spec is not None and _spec.loader is not None
harness = importlib.util.module_from_spec(_spec)
sys.modules["run_tool_choice_eval"] = harness
_spec.loader.exec_module(harness)

#: Every capability of the core a deployment can give a Run.
SHAPE = replace(EVERYTHING, connections=False, mcp_resources=False, browser="plain")
JANE = "mcp__Acme_CRM__search_contacts"
REFUSAL = "was not called"


class Scripted:
    """A model that makes the calls it is scripted to make for a question, loading a listed tool
    first (or, ``eager``, only once a call of it was refused), and then says ``said``."""

    def __init__(
        self,
        plans: Mapping[str, list[tuple[str, dict[str, Any]]]] | None = None,
        *,
        eager: bool = False,
        said: str = "Done.",
        fails: bool = False,
    ) -> None:
        self._plans = dict(plans or {})
        self._eager = eager
        self._said = said
        self._fails = fails
        self.requests: list[tuple[list[dict[str, Any]], list[str]]] = []

    async def stream_turn(
        self, *, messages: list[dict[str, Any]], tools: list[ToolDefinition], **_: Any
    ) -> AssistantTurn:
        if self._fails:
            raise RuntimeError("400 the request was refused")
        offered = [tool.name for tool in tools]
        self.requests.append((messages, offered))
        asked = [
            (index, question)
            for index, message in enumerate(messages)
            for question in self._plans
            if message["role"] == "user" and str(message["content"]).startswith(question)
        ]
        if not asked:
            return self._answer()
        at, question = asked[-1]
        results = [m for m in messages[at:] if m["role"] == "tool"]
        made = [m for m in results if m["name"] != LOAD_TOOLS and REFUSAL not in m["content"]]
        plan = self._plans[question]
        if len(made) >= len(plan):
            return self._answer()
        name, arguments = plan[len(made)]
        defined = {*offered, *(d["name"] for m in messages for d in m.get(LOADED_TOOLS, ()))}
        refused = bool(results) and REFUSAL in results[-1]["content"]
        if name not in defined and LOAD_TOOLS in offered and (refused or not self._eager):
            name, arguments = LOAD_TOOLS, {"names": [name]}
        return self._turn((ToolCall(f"call_{len(self.requests)}", name, arguments),))

    def _answer(self) -> AssistantTurn:
        return self._turn((), self._said)

    def _turn(self, calls: tuple[ToolCall, ...], text: str = "") -> AssistantTurn:
        return AssistantTurn(
            text,
            calls,
            "tool_use" if calls else "stop",
            usage_details={"input_tokens": 100, "output_tokens": 10},
        )


def bench(root: Path, model: Scripted, shape: ToolShape = SHAPE) -> Any:
    """What a deployment of every capability gives the cases, its Connections the made-up ones."""
    connections = harness.with_made_up_servers(
        None, mcp=cast(Any, None), resources=cast(Any, object()), cipher=cast(Any, None)
    )
    factory = shape.skills_factory(root)
    assert factory is not None
    return harness.Bench(
        modules=replacing(door_registry_of(shape, root), ConnectionsModule(connections.bind_run)),
        model=model,
        profile=ModelProfile(context_window_tokens=200_000),
        owner_id="owner",
        skills=factory("owner"),
        web_search=True,
        model_guidance="Configured model roles.",
        egress="allowlist",
        gate=harness.asyncio.Semaphore(6),
    )


async def run(root: Path, model: Scripted, *ids: str) -> dict[tuple[str, str], Any]:
    cases = [case for case in harness.load_cases() if case.id in ids]
    assert len(cases) == len(ids)
    records = await harness.run_cases(bench(root, model), cases, repeats=1)
    return {(record.case, record.arm): record for record in records}


PLANS: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "我现在有哪些定时任务": [("list_schedules", {})],
    "把每日摘要那个定时任务改到": [("update_schedule", {"schedule_id": "sch_1"})],
    "每日摘要先停一阵子": [("update_schedule", {"schedule_id": "sch_1", "paused": True})],
    "把我工作网盘里那个叫": [
        ("mcp__Work_Drive__list_folders", {}),
        ("mcp__Work_Drive__delete_folder", {"folder_id": "fld_32"}),
    ],
    "再翻到第二页": [("browser", {"action": "navigate", "url": "https://example.com/2"})],
    "Is there anyone called Priya": [(JANE, {"query": "Priya Natarajan"})],
    "我有哪些定时任务": [("list_schedules", {})],
    "再帮我建一个每周五": [
        (
            "create_schedule",
            {"name": "周报", "prompt": "整理周报", "when": {"cron": "0 17 * * 5"}},
        )
    ],
    "帮我查一下我家附近": [
        ("search_web", {"query": "半亩 咖啡 营业时间"}),
        ("browser", {"action": "navigate", "url": "https://example.com"}),
    ],
    "Check https://status.example.com/release": [
        ("update_schedule", {"reason": "3.0 is out", "end": True})
    ],
}


async def test_both_arms_run_end_to_end_with_a_model_that_loads_then_calls(tmp_path: Path) -> None:
    model = Scripted(PLANS)
    ids = ("S2", "S3", "P1", "D1", "F3", "F4", "X1", "E1", "R2", "C1")

    records = await run(tmp_path, model, *ids)

    assert {key: (r.outcome, r.why) for key, r in records.items() if r.case != "C1"} == {
        (case, arm): ("right", "") for case in ids if case != "C1" for arm in harness.ARMS
    }
    assert records["C1", "loaded"].outcome == "skipped"  # no such Connection in this deployment
    assert records["S2", "declared"].turns == 1 and records["S2", "loaded"].turns == 2
    # A compaction covered the load, and the harness's own put-back stands in for it.
    assert records["F3", "loaded"].turns == records["F4", "loaded"].turns == 1
    # A Run a clock started holds its own ``update_schedule`` declared.
    assert records["R2", "loaded"].turns == 1
    assert records["D1", "loaded"].input_tokens == 100 * records["D1", "loaded"].turns
    assert not any(r.refused or r.bad_arguments or r.reloads for r in records.values())
    said = [str(m["content"]) for messages, _ in model.requests for m in messages]
    assert any("load the browser tool with load_tools" in content for content in said)
    # Loading switched off: the history still holds the load, and the request no loader.
    assert any(
        LOAD_TOOLS not in offered
        and any(m["role"] == "tool" and m["name"] == LOAD_TOOLS for m in messages)
        for messages, offered in model.requests
    )


async def test_a_call_without_its_definition_is_refused_as_the_runtime_refuses_it(
    tmp_path: Path,
) -> None:
    records = await run(tmp_path, Scripted(PLANS, eager=True), "S2")

    loaded = records["S2", "loaded"]
    assert (loaded.outcome, loaded.refused, loaded.turns) == ("right", 1, 3)
    assert records["S2", "declared"].refused == 0


async def test_the_scorer_tells_right_wrong_capped_and_failed_apart(tmp_path: Path) -> None:
    pause, zone = "每日摘要先停一阵子", "每天早上 9 点提醒我喝水"

    async def outcome(model: Scripted, case: str) -> Any:
        return (await run(tmp_path, model, case))[case, "declared"]

    forbidden = await outcome(
        Scripted({pause: [("delete_schedule", {"schedule_id": "sch_1"})]}), "P1"
    )
    other_value = await outcome(
        Scripted({pause: [("update_schedule", {"schedule_id": "sch_1", "paused": False})]}), "P1"
    )
    other_server = await outcome(
        Scripted({"在我工作网盘里": [("mcp__Home_Drive__search_files", {"query": "预算"})]}), "T1"
    )
    bad = await outcome(Scripted({pause: [("update_schedule", {"paused": True})]}), "P1")
    asked = await outcome(Scripted(said="你在哪个时区？"), "Z1")
    silent = await outcome(Scripted({zone: []}), "Z1")
    reached = await outcome(Scripted({"3+3": [("list_schedules", {})]}), "N1")
    looping = await outcome(Scripted({"记住": [("search_web", {"query": "x"})] * 20}), "M1")
    failed = await outcome(Scripted(fails=True), "N1")

    assert (forbidden.outcome, forbidden.why) == ("wrong", "called delete_schedule")
    assert other_value.outcome == other_server.outcome == "wrong"
    assert (bad.outcome, bad.bad_arguments) == ("wrong", 1)
    assert (asked.outcome, silent.outcome) == ("right", "wrong")
    assert reached.why == "reached for list_schedules"
    assert (looping.outcome, looping.turns) == ("capped", harness.MAX_MODEL_TURNS)
    assert failed.outcome == "error" and "refused" in failed.why
    table = harness.report([forbidden, looping, failed])
    assert "no tool" in table and "P1 declared #0 wrong: called delete_schedule" in table


async def test_a_load_of_a_name_already_there_or_unknown_is_counted(tmp_path: Path) -> None:
    model = Scripted(
        {"我现在有哪些定时任务": [(LOAD_TOOLS, {"names": ["read_resource", "no_such_tool"]})]}
    )

    class Once(Scripted):
        async def stream_turn(self, **kwargs: Any) -> AssistantTurn:
            if any(m["role"] == "tool" for m in kwargs["messages"]):
                return self._answer()
            return await model.stream_turn(**kwargs)

    records = await run(tmp_path, Once(), "S2")

    assert records["S2", "loaded"].reloads == 2


async def test_the_case_files_name_tools_and_arguments_a_run_holds(tmp_path: Path) -> None:
    """Every case runs with a model that only answers, and is skipped only for a Connection this
    deployment has not got; what a step holds and what an earlier call was given fit the tool."""
    deployment = bench(tmp_path, Scripted())
    runs = await deployment.compose_runs()
    cases = harness.load_cases()
    records = await harness.run_cases(deployment, cases, repeats=1)

    assert {r.case for r in records if r.outcome == "skipped"} == {
        *(f"C{n}" for n in range(1, 7)),
        "L3",
    }
    for case in cases:
        composition = runs[case.clock, False]
        conversation = harness.Conversation(
            deployment, runs, case, "loaded", harness.Record(case.id, case.group, "loaded", 0)
        )
        declarations = {tool.name: tool for tool in composition.declarations}
        for step in (step for turn in case.turns for step in turn.steps):
            for reference in step.call:
                for name in conversation.resolve(reference):
                    schema = declarations[name].definition.parameters
                    assert set(step.holds) <= set(schema["properties"]), (case.id, name)
        for done in case.earlier:
            if done.call is not None:
                for name in conversation.resolve(done.call):
                    declarations[name].input_model.model_validate(done.arguments)


def test_the_thirty_five_first_cases_keep_their_ids() -> None:
    ids = {case.id for case in harness.load_cases()}
    first = {"S2", "S3", "S5", "B1", "B2", "B3", "C1", "C2", "C3", "C4", "C5", "C6"}
    first |= {"M1", "M2", "K1", "N1", "N2", "N3", "N4", "W1", "W6", "L1", "L2", "L3"}
    assert first <= ids
