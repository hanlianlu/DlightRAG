# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""On-demand MCP resources: pinned declarations, measured guidance, one Run host."""

from typing import Any
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from dlightrag.agent_modules.connections.mcp_resource_host import RunMcpResourceHost
from dlightrag.agent_modules.connections.module import (
    ConnectionsModule,
    ConnectionsPin,
    ConnectionsResolved,
)
from dlightrag.application.answer.context import ContextAssembler
from dlightrag.application.answer.execution.acceptance import agent_history_input_measure
from dlightrag.application.answer.prompts.agent import agent_control_prompt
from dlightrag.engine.agent.run.bindings import (
    ConnectionResourceOperations,
    ConnectionSurface,
    RunToolClaim,
)
from dlightrag.engine.agent.run.composer import bind, compose, restore_pins
from dlightrag.engine.agent.run.contract import NO_FACTS, RunFacts
from dlightrag.engine.agent.session.fold import PriorTurns, WorkingContextProjection
from dlightrag.engine.agent.session.plan import AgentToolPlan
from dlightrag.engine.agent.tools.contracts import ToolDeclaration, ToolResult
from dlightrag.engine.ai.capacity import CONTEXT_POLICY, ModelProfile
from dlightrag.engine.ai.tokens import declaration_tokens
from dlightrag.engine.evidence.ledger import EvidenceLedger
from tests.support.modules import ACCEPTED, PORTLESS_MODULES, run_services
from tests.support.tool_helpers import tool_runtime

_RESOURCE_TOOLS = {"mcp_list_resources", "mcp_list_resource_templates", "mcp_read_resource"}
_QUERY_PROFILE = ModelProfile(context_window_tokens=200_000, max_output_tokens=16_000)


def _surface(*, instructions: str = "") -> tuple[ConnectionSurface, ...]:
    return (
        ConnectionSurface(
            connection_id="a" * 32,
            token="Notion",
            label="Notion",
            instructions=instructions,
        ),
    )


def _host(surface: tuple[ConnectionSurface, ...]) -> RunMcpResourceHost:
    return RunMcpResourceHost(
        surface=surface,
        operations=AsyncMock(spec=ConnectionResourceOperations),
        claim=RunToolClaim("owner", "run", "worker", 1, AsyncMock()),
    )


def _run(surface: tuple[ConnectionSurface, ...] | None) -> Any:
    """A Run's substrate that reads Resources, with the Connections' host when it has one."""
    return run_services(
        facts=RunFacts(
            resolved={}
            if surface is None
            else {ConnectionsModule.key: ConnectionsResolved(host=_host(surface))}
        ),
        resource_reader=AsyncMock(),
        resource_viewer=AsyncMock(),
        admitted_bytes_reader=AsyncMock(),
    )


def _accepted(
    *, connections: bool, surface: tuple[ConnectionSurface, ...] = ()
) -> dict[str, object]:
    pins: dict[str, object] = {"corpus": NO_FACTS, "resources": NO_FACTS}
    if connections:
        pins["connections"] = ConnectionsPin(resources=True, surface=surface)
    return pins


def test_resource_tools_are_pinned_only_for_a_run_with_connections() -> None:
    modules = PORTLESS_MODULES
    declared = compose(modules, _accepted(connections=True)).declarations
    run = _run(_surface())
    pins = restore_pins(modules, ACCEPTED, run)
    composition = compose(modules, pins)
    bound = bind(modules, pins, composition, run)

    assert _RESOURCE_TOOLS <= {tool.name for tool in declared}
    assert [AgentToolPlan.from_tool(tool) for tool in bound] == [
        AgentToolPlan.from_tool(tool) for tool in declared
    ]
    without = compose(modules, _accepted(connections=False)).declarations
    assert not (_RESOURCE_TOOLS & {tool.name for tool in without})
    # A Run with no enabled Connection composes none of the three, so the plan it pins
    # also declares none.
    none_run = _run(None)
    unbound = bind(
        modules,
        restore_pins(modules, ACCEPTED, none_run),
        compose(modules, restore_pins(modules, ACCEPTED, none_run)),
        none_run,
    )
    assert not (_RESOURCE_TOOLS & {tool.name for tool in unbound})


def test_acceptance_measure_counts_the_pinned_connection_guidance() -> None:
    surface = _surface(instructions="Use page bodies for evidence.")
    composition = compose(PORTLESS_MODULES, _accepted(connections=True, surface=surface))
    tools = composition.declarations
    kwargs: dict[str, Any] = {
        "model_profile": _QUERY_PROFILE,
        "context_policy": CONTEXT_POLICY,
        "query": "Summarize the page",
        "query_images": None,
        "resource_manifest": (),
        "image_budget": None,
        "tools": tools,
        "sections": composition.system_sections(),
    }
    without = agent_history_input_measure(**kwargs)
    references = composition.reference_texts()
    with_guidance = agent_history_input_measure(**kwargs, references=references)

    assert with_guidance([], "") > without([], "")
    resources, guidance = references
    assert resources == "Connections available for MCP resources: Notion."
    assert "Use page bodies for evidence." in guidance
    prompt = agent_control_prompt(composition.system_sections())
    assert "mcp_list_resources" in prompt and "mcp_read_resource" in prompt

    # Acceptance measures the exact request execution assembles, external block included.
    context = ContextAssembler(
        model_profile=_QUERY_PROFILE,
        context_policy=CONTEXT_POLICY,
        query="Summarize the page",
        history=PriorTurns([]),
        query_images=None,
        resource_manifest=(),
        system_sections=composition.system_sections(),
        references=references,
    )
    measured = context.measure_control_input(
        evidence=EvidenceLedger(), working=WorkingContextProjection()
    )
    assert measured + declaration_tokens(tool.definition for tool in tools) == with_guidance([], "")


async def test_what_the_model_is_told_of_the_connection_list_says_where_the_list_is() -> None:
    """The Connections' names are in a line after the conversation, not in the system prompt: the
    guidance and the refusal of a name that is not there both point at that line."""
    surface = _surface()
    composition = compose(PORTLESS_MODULES, _accepted(connections=True, surface=surface))
    context = ContextAssembler(
        model_profile=_QUERY_PROFILE,
        context_policy=CONTEXT_POLICY,
        query="Summarize the page",
        history=PriorTurns([]),
        query_images=None,
        resource_manifest=(),
        system_sections=composition.system_sections(),
        references=composition.reference_texts(),
    )
    messages = (
        await context.control_turn(evidence=EvidenceLedger(), working=WorkingContextProjection())
    ).messages
    line = "Connections available for MCP resources"
    system, *rest = (str(message["content"]) for message in messages)
    refusal = (
        await _host(surface).read_resource(
            connection="Elsewhere", uri="x", runtime=tool_runtime(tool_name="mcp_read_resource")
        )
    ).text_content

    # The list is not in the system prompt, and is in the static reference context before the conversation.
    assert f"{line}: Notion." not in system
    assert any(text == f"{line}: Notion." for text in rest[:-1])
    for what_is_told in (system, refusal):
        assert f'"{line}"' in what_is_told
        assert "in the reference context before the conversation" in what_is_told
    assert "system prompt" not in refusal and "named below" not in system


class _SearchArguments(BaseModel):
    query: str


def test_a_narrowed_child_is_not_told_about_resource_tools_it_lacks() -> None:
    surface = _surface(instructions="Use page bodies for evidence.")
    search = ToolDeclaration("mcp__notion__search", "Search the workspace.", _SearchArguments)
    pins = {
        **_accepted(connections=False),
        "connections": ConnectionsPin(tools=(search,), resources=True, surface=surface),
    }
    composition = compose(PORTLESS_MODULES, pins, child=True, tool_names=("mcp__notion__search",))
    without_tools = composition.declarations
    assert "mcp_read_resource" not in {tool.name for tool in without_tools}
    # The server's instructions still ride with the Connection tools the Session has.
    (external,) = composition.reference_texts()
    assert "Connections available for MCP resources" not in external
    assert "Use page bodies for evidence." in external and "Notion" in external

    kwargs: dict[str, Any] = {
        "model_profile": _QUERY_PROFILE,
        "context_policy": CONTEXT_POLICY,
        "query": "Summarize the page",
        "query_images": None,
        "resource_manifest": (),
        "image_budget": None,
        "tools": without_tools,
        "sections": composition.system_sections(),
    }
    measure = agent_history_input_measure(**kwargs, references=composition.reference_texts())
    context = ContextAssembler(
        model_profile=_QUERY_PROFILE,
        context_policy=CONTEXT_POLICY,
        query="Summarize the page",
        history=PriorTurns([]),
        query_images=None,
        resource_manifest=(),
        system_sections=composition.system_sections(),
        references=composition.reference_texts(),
    )
    measured = context.measure_control_input(
        evidence=EvidenceLedger(), working=WorkingContextProjection()
    )
    assert measured + declaration_tokens(tool.definition for tool in without_tools) == measure(
        [], ""
    )


async def test_run_resource_host_reads_only_pinned_connections_and_hides_failures() -> None:
    operations = AsyncMock(spec=ConnectionResourceOperations)
    operations.read_resource.return_value = ToolResult.text("page text")
    host = RunMcpResourceHost(
        surface=_surface(),
        operations=operations,
        claim=RunToolClaim("owner", "run", "worker", 1, AsyncMock()),
    )
    runtime = tool_runtime(tool_name="mcp_read_resource")

    result = await host.read_resource(connection="Notion", uri="notion://docs/a", runtime=runtime)
    assert (result.text_content, result.is_error) == ("page text", False)
    call = operations.read_resource.await_args
    assert call.kwargs["connection_id"] == "a" * 32
    assert call.kwargs["uri"] == "notion://docs/a"

    missing = await host.read_resource(connection="Notion ", uri="x", runtime=runtime)
    assert missing.is_error and "No enabled Connection" in missing.text_content

    operations.read_resource.side_effect = RuntimeError("carries a private token")
    failed = await host.read_resource(connection="Notion", uri="notion://docs/a", runtime=runtime)
    assert failed.is_error
    assert "private token" not in failed.text_content
    assert "do not retry automatically" not in failed.text_content
    assert "may retry" in failed.text_content


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__])
