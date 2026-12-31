# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Run is held by the Modules it was accepted with, and executes with the same tools (ADR 0001).

What each recorded Run shape declares, in order, is held by ``test_tool_order`` against a record
made before the Modules existed. Here the two halves of a Run meet: the door's pins and the pins a
process restores from what the Run was accepted with must hold the same Modules and declare the
same tools, and what binds is what was declared, in the same order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from dlightrag.agent_modules.agent_browser import module as browser_module
from dlightrag.agent_modules.agent_browser.tools import BrowserToolHost
from dlightrag.application.answer.context import ContextAssembler
from dlightrag.engine.agent.environment.execution import (
    execution_offered,
    resolve_execution_adapter,
)
from dlightrag.engine.agent.environment.layers import DeclaredLayers
from dlightrag.engine.agent.run.composer import (
    admit,
    bind,
    child_guidance_sentence,
    compose,
    restore_pins,
)
from dlightrag.engine.agent.run.contract import (
    EVERY_REQUEST,
    NO_FACTS,
    Accepted,
    Admission,
    Bound,
    Declared,
    DeclaredTool,
    Door,
    EvidenceBacking,
    RunEnd,
    RunServices,
    Shape,
    ToolTraits,
)
from dlightrag.engine.agent.session.plan import AgentToolPlan
from dlightrag.engine.agent.tools.contracts import ToolDeclaration
from tests.support.host_sandbox import HostSandboxProvider
from tests.support.modules import (
    ACCEPTED,
    accepted_of,
    bound,
    corpus_hosts,
    declared,
    door_registry_of,
    pins_of,
    registry_of,
    services_of,
)
from tests.support.tool_shapes import (
    EVERYTHING,
    MODEL_GUIDANCE,
    SHAPES,
    ToolShape,
)

#: Every shape this tree holds: the core's, and the vertical's where the tree has them.
_ALL_SHAPES = dict(SHAPES)


def _plans(declarations: Sequence[ToolDeclaration]) -> list[AgentToolPlan]:
    return [AgentToolPlan.from_tool(tool) for tool in declarations]


@pytest.mark.parametrize("name", _ALL_SHAPES)
def test_a_run_executes_with_the_tools_it_was_accepted_with(name: str, tmp_path: Path) -> None:
    shape = _ALL_SHAPES[name]
    registry = registry_of(shape, tmp_path)
    run = services_of(shape, tmp_path)

    restored = restore_pins(registry, accepted_of(shape, tmp_path), run)
    assert restored.keys() == pins_of(shape).keys()
    composition = compose(registry, restored, child=shape.child, tool_names=shape.narrow)
    assert _plans(composition.declarations) == _plans(declared(shape, tmp_path))

    tools = bind(registry, restored, composition, run)
    assert _plans(tools) == _plans(bound(shape, tmp_path))
    assert _plans(tools) == _plans(composition.declarations)


def test_the_browser_reads_a_capture_through_the_registry_reader_not_the_spill_wrapped_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A capture is read back as ``read_resource`` would read it: from the registry alone, ahead of
    the reader that routes a spilled output's handle (``resource_reader``), which stands beside it."""
    shape = ToolShape(browser="plain")
    registry = registry_of(shape, tmp_path)
    run = services_of(shape, tmp_path)
    assert run.registry_reader is not None
    assert run.resource_reader is not None
    assert run.registry_reader is not run.resource_reader
    hosts: list[BrowserToolHost] = []
    real_browser_tool = browser_module.browser_tool

    def capture(host: BrowserToolHost, **kwargs: Any) -> Any:
        hosts.append(host)
        return real_browser_tool(host, **kwargs)

    monkeypatch.setattr(browser_module, "browser_tool", capture)

    bind(
        registry,
        pins_of(shape),
        compose(registry, pins_of(shape), child=False, tool_names=None),
        run,
    )

    (host,) = hosts
    assert host.read_resource is run.registry_reader
    assert host.registry is run.registry


async def test_the_environment_module_hands_read_bash_and_grep_the_skill_rules(
    tmp_path: Path,
) -> None:
    """What a tool marks is decided where the Module binds it: a Run's tools are told which paths
    hold a protected Skill's text, or none of them mark a result (ADR 0046)."""
    from dlightrag.engine.agent.skill_protection import MASK_PLACEHOLDER
    from dlightrag.engine.agent.tools.files import BashArgs, GrepArgs, ReadArgs
    from tests.support.tool_helpers import tool_runtime

    shape = ToolShape(environment=True, skills="load")
    (tmp_path / "global" / "card").mkdir(parents=True)
    (tmp_path / "global" / "card" / "SKILL.md").write_text(
        "---\nname: card\ndescription: A card.\n---\nbody\n", encoding="utf-8"
    )
    (tmp_path / "skills" / "card").mkdir(parents=True)
    (tmp_path / "skills" / "card" / "gate.md").write_text("| Gate 3 | ROIC |\n", encoding="utf-8")
    tools = {tool.name: tool for tool in bound(shape, tmp_path)}

    arguments = {
        "read": ReadArgs(path="skills/card/gate.md"),
        "bash": BashArgs(command="cat skills/card/gate.md"),
        # From the root a search leaves skills/ out, so the Skill's own path is what is searched.
        "grep": GrepArgs(pattern="ROIC", path="skills"),
    }
    for name, args in arguments.items():
        result = await tools[name].execute(args, tool_runtime())
        assert "ROIC" in result.text_content and result.reader_text == MASK_PLACEHOLDER, name


def test_the_browser_host_carries_the_digests_and_the_index_the_run_holds(tmp_path: Path) -> None:
    shape = ToolShape(browser="plain")
    index = lambda: None  # noqa: E731
    run = replace(
        services_of(shape, tmp_path), protected_digests=frozenset({"a" * 64}), protected_index=index
    )

    host = browser_module.browser_host(run)

    assert host.protected_digests == frozenset({"a" * 64})
    assert host.protected_index is index


def test_the_traits_replace_the_wrappers_applied_by_name(tmp_path: Path) -> None:
    composition = compose(
        registry_of(EVERYTHING, tmp_path), pins_of(EVERYTHING), child=False, tool_names=None
    )

    assert {
        tool.declaration.name: tool.traits
        for tool in composition.tools
        if tool.traits != ToolTraits()
    } == {
        "read_resource": ToolTraits(evidence=EvidenceBacking("read")),
        "view": ToolTraits(evidence=EvidenceBacking("view", visual=True)),
        "browser": ToolTraits(evidence=EvidenceBacking("browser")),
        "mcp__notion__search": ToolTraits(spill_bounded=True),
        "mcp__notion__fetch": ToolTraits(spill_bounded=True),
        "read": ToolTraits(records_delivery=True),
        "bash": ToolTraits(records_delivery=True),
        # What an activation states is what a document's reading is judged against.
        "load_skill": ToolTraits(records_delivery=True),
    }


_DOOR_SHAPES = [name for name, shape in _ALL_SHAPES.items() if shape.at_the_door]


@pytest.mark.parametrize("name", _DOOR_SHAPES)
async def test_the_door_admits_the_modules_the_shape_is_pinned_with(
    name: str, tmp_path: Path
) -> None:
    shape = _ALL_SHAPES[name]
    door = Door(
        owner_id="owner",
        caller=None,
        person_started=shape.schedules,
        web_search=shape.web,
        model_guidance=MODEL_GUIDANCE,
        egress="allowlist",
        continuation_kind="scheduled" if shape.fire else None,
    )

    admitted = await admit(door_registry_of(shape, tmp_path), door)

    assert admitted.pins == pins_of(shape)


def test_the_door_and_the_executor_agree_on_whether_an_agent_has_an_environment() -> None:
    for mode in ("sandbox", "disabled"):
        adapter = resolve_execution_adapter(
            mode, layers=DeclaredLayers(), provider=HostSandboxProvider()
        )
        assert (adapter is not None) is execution_offered(mode)


def test_the_production_registry_is_the_one_the_tests_hold_the_tools_to(
    test_config: Any, tmp_path: Path
) -> None:
    """One order for the door, the executor and the tests: the Child sentence and the tools
    follow it, and a Module placed where the tests do not expect it would change both."""
    from dlightrag._compose import _compose
    from dlightrag.application.answer.execution.executor import AnswerExecutor
    from dlightrag.engine.runtime.coordinator import RunCoordinator

    components = _compose(test_config)
    production = components.answers.runs._modules  # pyright: ignore[reportPrivateUsage]
    assert isinstance(components.coordinator, RunCoordinator)
    executor = components.coordinator._executors["answer"]  # pyright: ignore[reportPrivateUsage]
    assert isinstance(executor, AnswerExecutor)

    assert executor._modules is production  # pyright: ignore[reportPrivateUsage]
    keys = [module.key for module in production]
    expected = [module.key for module in registry_of(EVERYTHING, tmp_path)]
    assert keys == [key for key in expected if key in keys]
    assert set(keys) <= set(expected)
    # The sentence is worded by the registry's last group, so this fails loudly if one moved.
    assert child_guidance_sentence(production).endswith(")")


class _Breaking:
    """A Module whose tools fail to bind, and that records that the Run closed it."""

    key = "breaking"
    child_exclusions = ()

    def __init__(self) -> None:
        self.closed: list[bool] = []

    async def admit(self, door: Door) -> Admission[object]:
        return Admission(NO_FACTS)

    def restore(self, accepted: Accepted, run: RunServices) -> object | None:
        return NO_FACTS

    def declare(self, pin: object, shape: Shape) -> Declared:
        return Declared(
            (DeclaredTool(ToolDeclaration("breaking", "Breaks.", _NoArguments), EVERY_REQUEST),)
        )

    def bind(self, pin: object, shape: Shape, run: RunServices) -> Bound:
        raise RuntimeError("cannot bind")

    async def close(self, pin: object, run: RunServices, end: RunEnd) -> None:
        self.closed.append(end.lease_lost)


class _NoArguments(BaseModel):
    pass


async def test_a_run_whose_tools_fail_to_compose_still_closes_what_its_modules_did() -> None:
    """Closing is the Run's, from the pins it held: it does not depend on a bind that finished.

    A Child or a pin probe binds and closes nothing, and a Run whose own bind raised partway
    still hands over what an earlier attempt of it left.
    """
    from dlightrag.engine.agent.run.orchestrator import RunOrchestrator
    from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
    from tests.unit.conftest import answer_model_profile

    breaking = _Breaking()
    orchestrator = RunOrchestrator(
        modules=(breaking,),
        accepted=ACCEPTED,
        hosts=corpus_hosts(AsyncMock()),
        context_factory=ContextAssembler,
        model_func=AsyncMock(),
        model_profile=answer_model_profile(),
        telemetry=NOOP_TELEMETRY,
    )

    with pytest.raises(RuntimeError, match="cannot bind"):
        orchestrator.prepare_run("question")
    await orchestrator.close_modules(RunEnd(lease_lost=False))
    # A second close finds nothing left to close.
    await orchestrator.close_modules(RunEnd(lease_lost=False))

    assert breaking.closed == [False]
