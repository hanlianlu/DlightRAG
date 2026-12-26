# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Run that loads its tools, through the orchestrator and the Agent Runtime (ADR 0137): what it
sends, what it refuses to call, and what a compaction puts back."""

from dataclasses import asdict
from functools import partial
from typing import Any

from pydantic import BaseModel, ConfigDict

from dlightrag.engine.agent.run.composer import compose
from dlightrag.engine.agent.run.contract import (
    EVERY_REQUEST,
    NO_FACTS,
    Accepted,
    Admission,
    Bound,
    Declared,
    DeclaredTool,
    NoFacts,
    ToolGroup,
)
from dlightrag.engine.agent.run.effects import FetchedResourceBuffer, RunRuntimeEffects
from dlightrag.engine.agent.run.orchestrator import PreparedRun
from dlightrag.engine.agent.session.entries import ToolResultMessageEntry
from dlightrag.engine.agent.session.ids import LaneId, SessionId
from dlightrag.engine.agent.session.memory import MemoryAgentSessionRepository
from dlightrag.engine.agent.session.operation import OperationCompleted
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.session.runtime import AgentSessionRuntime, undefined_call_message
from dlightrag.engine.agent.tool_content import tool_content_text
from dlightrag.engine.agent.tools.contracts import ToolDeclaration, ToolResult, ToolRuntime
from dlightrag.engine.ai.messages import LOADED_TOOLS
from dlightrag.engine.ai.providers.openai_response import response_input
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.ai.tokens import declaration_tokens
from tests.support.answer_service import build_orchestrator, prepared_child
from tests.support.scripted_model import Asked, ScriptedModel, call
from tests.unit.conftest import answer_model_profile

_OVERFLOW = RuntimeError("prompt is too long: 300000 tokens > 200000 maximum")
_SUMMARY = "## Goal\nAnswer the question.\n\n## Progress\nStarted.\n\n## Next Steps\nFinish."


class _Text(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str


def _declaration(name: str) -> ToolDeclaration:
    return ToolDeclaration(name, f"{name} says its text again.", _Text)


class _Tools:
    """``plain``, which every request declares, and ``alpha`` and ``beta``, loaded when wanted."""

    key = "echo"
    child_exclusions = ()

    def __init__(self) -> None:
        self.made: list[tuple[str, str]] = []

    async def admit(self, door: Any) -> Admission[NoFacts]:
        return Admission(NO_FACTS)

    def restore(self, accepted: Any, run: Any) -> NoFacts:
        return NO_FACTS

    def declare(self, pin: NoFacts, shape: Any) -> Declared:
        group = ToolGroup("Test tools")
        return Declared(
            (
                DeclaredTool(_declaration("plain"), EVERY_REQUEST),
                DeclaredTool(_declaration("alpha"), group),
                DeclaredTool(_declaration("beta"), group),
            )
        )

    def bind(self, pin: NoFacts, shape: Any, run: Any) -> Bound:
        return Bound({name: partial(self._tool, name) for name in ("plain", "alpha", "beta")})

    def _tool(self, name: str):
        async def execute(raw: BaseModel, runtime: ToolRuntime) -> ToolResult:
            text = _Text.model_validate(raw.model_dump()).text
            self.made.append((name, text[:8]))
            return ToolResult.text(text)

        return _declaration(name).bind(execute)


class _Session:
    fencing_epoch = 1
    owner_id = "owner"
    run_id = "run"

    async def check_cancelled(self) -> None:
        return None


class _Model:
    """A scripted model that takes what the orchestrator passes beyond the script's own."""

    def __init__(self, *replies: Any, loads_tools: bool = True) -> None:
        self.script = ScriptedModel(*replies)
        self.loads_tools = loads_tools

    async def __call__(self, **kwargs: Any):
        del kwargs["model_profile"]
        return await self.script(**kwargs)

    @property
    def asked(self) -> list[Asked]:
        return self.script.asked


def _summarize(**_kwargs: Any):
    async def stream():
        yield _SUMMARY

    return stream()


def _accepted(modules: tuple[_Tools], *, loading: bool) -> Accepted:
    declared = compose(modules, {"echo": NO_FACTS}, loading=loading).declarations
    return Accepted(
        plan=AgentRunPlan.from_tools(
            declared, model_role="query", context_policy_revision="context-v1"
        )
    )


async def _drive(
    tools: _Tools,
    model: _Model,
    *,
    child: bool = False,
    session: tuple[MemoryAgentSessionRepository[Any], SessionId] | None = None,
    key: str = "run",
):
    """Run one Operation of a loading Run, or of a Child of it, over ``session``'s history."""
    modules = (tools,)
    orchestrator = build_orchestrator(
        modules=modules,
        accepted=_accepted(modules, loading=True),
        model=model,
        child_model_resolver=lambda _role: (model, _summarize, answer_model_profile()),
    )
    orchestrator._stream_model_func = _summarize
    prepared = prepared_child(orchestrator) if child else orchestrator.prepare_run("What changed?")
    plan = AgentRunPlan.from_tools(
        prepared.tools, model_role="query", context_policy_revision="context-v1"
    )
    repository, session_id = session or (MemoryAgentSessionRepository[Any](), SessionId.new())
    runtime = AgentSessionRuntime(
        repository=repository,
        effects=RunRuntimeEffects(
            telemetry=NOOP_TELEMETRY,
            orchestrator=orchestrator,
            prepared=prepared,
            session=_Session(),  # type: ignore[arg-type]
            session_id=session_id,
            fetched_buffer=FetchedResourceBuffer(),
            persist_child_intent=None,
        ),
        tools=prepared.tools,
        fencing_epoch=1,
        holder="run",
        provider_attempt_limit=plan.provider_attempt_limit,
    )
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key=key,
        content="What changed?",
        plan=plan,
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)
    return prepared, await repository.load(session_id)


def _results(snapshot: Any) -> list[tuple[str, str, str]]:
    return [
        (entry.result.tool_name, entry.result.outcome, tool_content_text(entry.result.parts))
        for entry in snapshot.graph.ancestry()
        if isinstance(entry, ToolResultMessageEntry)
    ]


def _brought(asked: Asked) -> list[list[str]]:
    return [
        [definition["name"] for definition in message[LOADED_TOOLS]]
        for message in asked.messages
        if LOADED_TOOLS in message
    ]


async def test_a_tool_is_called_only_once_its_definition_was_in_the_request() -> None:
    tools = _Tools()
    model = _Model(
        call("alpha", text="x"),
        [call("load_tools", names=["alpha"]), call("alpha", text="x")],
        call("alpha", text="x"),
        "done",
    )

    prepared, snapshot = await _drive(tools, model)

    # The same call three times: refused twice, and the loop guard lets the third through.
    assert tools.made == [("alpha", "x")]
    refused = undefined_call_message("alpha")
    assert _results(snapshot) == [
        ("alpha", "invalid_arguments", refused),
        ("load_tools", "succeeded", "Loaded: alpha."),
        ("alpha", "invalid_arguments", refused),
        ("alpha", "succeeded", "x"),
    ]
    # Every request declares the same tools; a load appends the definition to the transcript.
    assert [[tool.name for tool in asked.tools] for asked in model.asked] == [
        ["plain", "load_tools"]
    ] * 4
    assert [_brought(asked) for asked in model.asked] == [[], [], [["alpha"]], [["alpha"]]]
    assert "- Test tools: alpha, beta" in model.asked[0].messages[1]["content"]
    assert model.asked[2].messages[: len(model.asked[1].messages)] == model.asked[1].messages
    assert prepared.on_demand.names == ("alpha", "beta")
    assert declaration_tokens(prepared.declared) < declaration_tokens(
        tool.definition for tool in prepared.tools
    )


async def test_a_call_without_its_definition_is_told_to_load_and_not_that_it_is_wrong() -> None:
    tools = _Tools()
    model = _Model(call("alpha", wrong=1), "done")

    _prepared, snapshot = await _drive(tools, model)

    assert _results(snapshot) == [("alpha", "invalid_arguments", undefined_call_message("alpha"))]
    assert tools.made == []


async def test_a_follow_up_run_calls_the_tool_its_predecessor_loaded() -> None:
    tools = _Tools()
    session = (MemoryAgentSessionRepository[Any](), SessionId.new())
    first = _Model(call("load_tools", names=["alpha"]), call("alpha", text="one"), "done")
    await _drive(tools, first, session=session, key="first")
    follow_up = _Model(call("alpha", text="two"), "done")

    await _drive(tools, follow_up, session=session, key="second")

    assert _brought(follow_up.asked[0]) == [["alpha"]]
    assert tools.made == [("alpha", "one"), ("alpha", "two")]


async def test_a_child_refuses_a_call_to_a_tool_it_has_not_loaded() -> None:
    tools = _Tools()
    model = _Model(
        call("alpha", text="x"),
        call("load_tools", names=["alpha"]),
        call("alpha", text="x"),
        "done",
    )

    prepared, snapshot = await _drive(tools, model, child=True)

    assert prepared.on_demand.names == ("alpha", "beta")
    assert _results(snapshot)[0] == (
        "alpha",
        "invalid_arguments",
        undefined_call_message("alpha"),
    )
    assert tools.made == [("alpha", "x")]


async def test_a_compaction_puts_every_loaded_tool_back_before_the_restated_question() -> None:
    tools = _Tools()
    model = _Model(
        call("load_tools", names=["alpha", "beta"]),
        call("plain", text="y" * 100_000),
        call("alpha", text="first"),
        _OVERFLOW,
        call("plain", text="z" * 100_000),
        call("alpha", text="second"),
        _OVERFLOW,
        "done",
    )

    _prepared, snapshot = await _drive(tools, model)

    # Loaded before the first compaction and first called after the load was covered: still called
    # after two compactions, without another load.
    assert [name for name, _ in tools.made] == ["plain", "alpha", "plain", "alpha"]
    assert snapshot.active_projection is not None and snapshot.active_projection.summary
    first, next_one, second = model.asked[4], model.asked[5], model.asked[7]
    opening = []
    for asked in (first, next_one, second):
        summary = next(
            index
            for index, message in enumerate(asked.messages)
            if "Answer the question." in str(message.get("content"))
        )
        load, brought, question = asked.messages[summary + 1 : summary + 4]
        assert load["tool_calls"][0]["function"] == {
            "name": "load_tools",
            "arguments": '{"names":["alpha","beta"]}',
        }
        assert brought["tool_call_id"] == load["tool_calls"][0]["id"]
        # ``beta`` was never called: a loaded tool stays loaded all the same.
        assert [definition["name"] for definition in brought[LOADED_TOOLS]] == ["alpha", "beta"]
        assert question["role"] == "user" and question["content"].startswith("What changed?")
        assert _brought(asked) == [["alpha", "beta"]]
        opening.append(asked.messages[summary : summary + 3])
    # The same bytes until the next summary, which names it anew.
    assert opening[0] == opening[1]
    assert opening[1][1] != opening[2][1]
    wire = [item["type"] for item in response_input(first.messages) if "type" in item]
    assert wire[:2] == ["tool_search_call", "tool_search_output"]


def _child(loading: bool, loads_tools: bool) -> PreparedRun:
    modules = (_Tools(),)
    model = _Model("done", loads_tools=loads_tools)
    orchestrator = build_orchestrator(
        modules=modules,
        accepted=_accepted(modules, loading=loading),
        model=model,
        child_model_resolver=lambda _role: (model, _summarize, answer_model_profile()),
    )
    return prepared_child(orchestrator)


def test_a_child_loads_only_where_its_run_does_and_its_own_model_can() -> None:
    loads = _child(loading=True, loads_tools=True)
    cannot = _child(loading=True, loads_tools=False)
    accepted_whole = _child(loading=False, loads_tools=True)

    assert [tool.name for tool in loads.tools] == ["plain", "alpha", "beta", "load_tools"]
    assert [definition.name for definition in loads.declared] == ["plain", "load_tools"]
    for whole in (cannot, accepted_whole):
        assert [tool.name for tool in whole.tools] == ["plain", "alpha", "beta"]
        assert whole.on_demand.definitions == ()


def test_a_run_accepted_without_the_loader_is_executed_whole() -> None:
    """Whatever the policy says now: the orchestrator reads only the accepted Plan."""
    modules = (_Tools(),)
    model = _Model("done")
    orchestrator = build_orchestrator(
        modules=modules, accepted=_accepted(modules, loading=False), model=model
    )

    prepared = orchestrator.prepare_run("question")

    assert [asdict(definition) for definition in prepared.declared] == [
        asdict(tool.definition) for tool in prepared.tools
    ]
    assert prepared.on_demand.definitions == () and len(prepared.tools) == 3
