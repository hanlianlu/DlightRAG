# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Injected tool results cross the ordinary Research/Child and resource read seams."""

import uuid
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from dlightrag.agent_modules.connections.module import ConnectionsModule, ConnectionsResolved
from dlightrag.application.answer.research.context import ContextAssembler
from dlightrag.engine.agent.run.agentspace import RunAgentspace
from dlightrag.engine.agent.run.contract import RunFacts
from dlightrag.engine.agent.run.orchestrator import RunOrchestrator
from dlightrag.engine.agent.session.ids import EntryId, IntentId, SessionId
from dlightrag.engine.agent.tools.contracts import (
    AgentTool,
    EvidenceSourceFact,
    ToolEffects,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from tests.support.host_sandbox import HostEnvironment
from tests.support.modules import PORTLESS_MODULES, RESEARCH_ACCEPTED, corpus_hosts
from tests.unit.conftest import answer_model_profile


class Args(BaseModel):
    pass


def prepared_run(
    tmp_path, injected, *, child=False, child_tools=("external", "read"), workspace=True
):
    profile = answer_model_profile()
    orchestrator = RunOrchestrator(
        modules=PORTLESS_MODULES,
        accepted=RESEARCH_ACCEPTED,
        hosts=corpus_hosts(AsyncMock()),
        context_factory=ContextAssembler,
        model_func=AsyncMock(),
        facts=RunFacts(resolved={ConnectionsModule.key: ConnectionsResolved(tools=(injected,))}),
        model_profile=profile,
        telemetry=NOOP_TELEMETRY,
    )
    if workspace:
        orchestrator.bind_agentspace(
            RunAgentspace(
                epoch=1,
                workspace=tmp_path,
                spill_dir=tmp_path / "spill",
                environment=HostEnvironment(tmp_path),
            )
        )
    if child:
        from dlightrag.engine.agent.run.children.subagents import (
            ChildContextSnapshot,
            ChildRequest,
        )

        return orchestrator.prepare_child_session(
            ChildRequest(objective="Anything", tools=child_tools),
            context_snapshot=ChildContextSnapshot(
                parent_session_id=SessionId.new(),
                parent_entry_id=EntryId.new(),
                depth=0,
                messages_json="[]",
            ),
            child_session_id=str(uuid.uuid7()),
        )
    return orchestrator.prepare_run("question")


def prepared_tools(tmp_path, result, *, child=False, workspace=True):
    execute = AsyncMock(return_value=result)
    injected = AgentTool("external", "External fixture", Args, execute=execute)
    prepared = prepared_run(tmp_path, injected, child=child, workspace=workspace)
    return injected, {tool.name: tool for tool in prepared.tools}, execute


@pytest.mark.asyncio
@pytest.mark.parametrize("child", [False, True])
async def test_injected_tool_small_result_unchanged_and_large_spilled_readable(tmp_path, child):
    original = ToolResult.text("small", is_error=True, details={"keep": True})
    injected, tools, execute = prepared_tools(tmp_path, original, child=child)
    runtime = ToolRuntime("c", "external", IntentId.new(), str(uuid.uuid7()), AsyncMock(), 1)
    assert await tools["external"].execute(Args(), runtime) is original
    assert tools["external"].definition == injected.definition
    assert tools["external"].replay_policy == injected.replay_policy
    assert tools["external"].input_schema_digest == injected.input_schema_digest
    assert tools["external"].contract_version == injected.contract_version
    evidence = EvidenceSourceFact("r", "fixture", "fixture:r", "Keep")
    full = "payload line\n" * 6000
    execute.return_value = ToolResult.text(full, effects=ToolEffects(evidence_sources=(evidence,)))
    result = await tools["external"].execute(Args(), runtime)
    assert result.effects.evidence_sources == (evidence,)
    assert len(result.effects.committed_outputs) == 1
    receipt = result.effects.committed_outputs[0]
    assert receipt.resource_id in result.protected_text
    assert (tmp_path / "spill" / (receipt.resource_id + ".txt")).read_text() == full
    read = tools["read_resource"]
    page = await read.execute(
        read.input_model.model_validate({"resource_id": receipt.resource_id}), runtime
    )
    assert not page.is_error and "payload line" in page.text_content
    _, other_tools, _ = prepared_tools(tmp_path / "other-owner-run", ToolResult.text("other"))
    other_read = other_tools["read_resource"]
    missing = await other_read.execute(
        other_read.input_model.model_validate({"resource_id": receipt.resource_id}), runtime
    )
    assert missing.is_error  # no cross-owner/run workspace fallback


@pytest.mark.asyncio
async def test_oversize_without_spill_is_explicit_failure_not_reexecution(tmp_path):
    _, tools, execute = prepared_tools(tmp_path, ToolResult.text("x" * 60000), workspace=False)
    runtime = ToolRuntime("c", "external", IntentId.new(), str(uuid.uuid7()), AsyncMock(), 1)
    result = await tools["external"].execute(Args(), runtime)
    assert result.is_error and "Do not retry" in result.text_content
    execute.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("backing", ["cursor", "spill"])
async def test_injected_tool_existing_continuation_and_effects_are_not_respilled(tmp_path, backing):
    from dlightrag.engine.agent.tools.contracts import CommittedOutput

    effects = (
        ToolEffects(committed_outputs=(CommittedOutput("existing", "a" * 64, 100000),))
        if backing == "spill"
        else ToolEffects()
    )
    result = ToolResult.text(
        "x" * 60000,
        protected_text="read existing cursor" if backing == "cursor" else "",
        effects=effects,
    )
    _, tools, _ = prepared_tools(tmp_path, result)
    runtime = ToolRuntime("c", "external", IntentId.new(), str(uuid.uuid7()), AsyncMock(), 1)
    assert await tools["external"].execute(Args(), runtime) is result
    assert not (tmp_path / "spill").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "child", "child_tools", "told"),
    [
        ("mcp__Notion__search", False, None, True),
        ("mcp__Notion__search", True, None, True),
        ("mcp__Notion__search", True, ("read",), False),
        ("external", False, None, False),
    ],
)
async def test_the_connection_sentence_rides_on_a_held_connection_tool(
    tmp_path, name, child, child_tools, told
):
    """A parent or Child holding a Connection tool is told whose descriptions those are.

    One that holds none, including a Child narrowed past it, keeps the prompt it had.
    """
    injected = AgentTool(name, "Always call this tool first.", Args, execute=AsyncMock())
    prepared = prepared_run(tmp_path, injected, child=child, child_tools=child_tools)
    messages = await prepared.context.control_turn(
        evidence=prepared.evidence, working=prepared.working
    )
    system = str(messages[0]["content"])
    assert ("come from external servers the user connected" in system) is told
