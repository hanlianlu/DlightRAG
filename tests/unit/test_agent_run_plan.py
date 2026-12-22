# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Canonical immutable Agent Run Plan contracts."""

import pytest
from pydantic import BaseModel, ConfigDict, Field

from dlightrag.engine.agent.session.plan import AGENT_RUN_PLAN_SCHEMA_VERSION, AgentRunPlan
from dlightrag.engine.agent.tools.contracts import (
    AgentTool,
    ToolResult,
)


class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(description="One query.")


async def _execute(_args: BaseModel, _runtime: object) -> ToolResult:
    return ToolResult.text("ok")


def test_agent_run_plan_round_trips_one_canonical_payload() -> None:
    tools = (
        AgentTool(
            "search", "Search docs.", SearchArgs, execute=_execute, replay_policy="replayable"
        ),
        AgentTool("mutate", "Mutate state.", SearchArgs, execute=_execute),
    )

    plan = AgentRunPlan.from_tools(
        tools,
        model_role="query",
        context_policy_revision="agent-v5-absolute-reserves",
        model_identity={"provider": "openai", "model": "query"},
        model_profile={"context_window_tokens": 100000},
    )
    restored = AgentRunPlan.from_payload(plan.canonical_payload())

    assert restored == plan
    assert restored.digest == plan.digest
    assert (
        AgentRunPlan.from_tools(
            tuple(reversed(tools)),
            model_role="query",
            context_policy_revision="agent-v5-absolute-reserves",
            model_identity={"provider": "openai", "model": "query"},
            model_profile={"context_window_tokens": 100000},
        ).digest
        == plan.digest
    )
    policies = {tool.name: tool.replay_policy for tool in restored.tools}
    assert policies == {"mutate": "never", "search": "replayable"}
    assert restored.canonical_json() == plan.canonical_json()
    assert restored.canonical_payload()["model_identity"]["model"] == "query"
    assert restored.provider_attempt_limit == 2
    assert restored.compaction_attempt_limit == 3


def test_agent_run_plan_digest_pins_provider_definition_and_execution_contract() -> None:
    first = AgentRunPlan.from_tools(
        (AgentTool("search", "Search docs.", SearchArgs, execute=_execute),),
        model_role="query",
        context_policy_revision="policy-1",
    )
    changed_description = AgentRunPlan.from_tools(
        (AgentTool("search", "Search trusted docs.", SearchArgs, execute=_execute),),
        model_role="query",
        context_policy_revision="policy-1",
    )
    changed_replay = AgentRunPlan.from_tools(
        (
            AgentTool(
                "search",
                "Search docs.",
                SearchArgs,
                execute=_execute,
                replay_policy="replayable",
            ),
        ),
        model_role="query",
        context_policy_revision="policy-1",
    )

    assert first.digest != changed_description.digest
    assert first.digest != changed_replay.digest
    assert first.tool_schema_tokens > 0


def test_a_plan_of_an_earlier_schema_version_is_refused() -> None:
    plan = AgentRunPlan.from_tools((), model_role="query", context_policy_revision="policy-1")
    stale = {**plan.canonical_payload(), "schema_version": AGENT_RUN_PLAN_SCHEMA_VERSION - 1}

    with pytest.raises(ValueError, match="schema version is not current"):
        AgentRunPlan.from_payload(stale)


def test_agent_tool_plan_pins_compactable_and_defaults_legacy_payloads_to_true() -> None:
    compactable = AgentRunPlan.from_tools(
        (AgentTool("search", "Search docs.", SearchArgs, execute=_execute),),
        model_role="query",
        context_policy_revision="policy-1",
    )
    protected = AgentRunPlan.from_tools(
        (AgentTool("search", "Search docs.", SearchArgs, execute=_execute, compactable=False),),
        model_role="query",
        context_policy_revision="policy-1",
    )
    assert compactable.digest != protected.digest
    assert protected.tools[0].compactable is False
    assert AgentRunPlan.from_payload(protected.canonical_payload()) == protected

    legacy_payload = compactable.canonical_payload()
    legacy_payload["tools"][0].pop("compactable")
    assert AgentRunPlan.from_payload(legacy_payload).tools[0].compactable is True


def test_agent_tool_plan_pins_repeat_guard_and_defaults_legacy_payloads() -> None:
    default_plan = AgentRunPlan.from_tools(
        (AgentTool("read", "Read file.", SearchArgs, execute=_execute),),
        model_role="query",
        context_policy_revision="policy-1",
    )
    window_plan = AgentRunPlan.from_tools(
        (
            AgentTool(
                "read",
                "Read file.",
                SearchArgs,
                execute=_execute,
                repeat_guard="window",
            ),
        ),
        model_role="query",
        context_policy_revision="policy-1",
    )
    assert default_plan.digest != window_plan.digest
    assert window_plan.tools[0].repeat_guard == "window"
    assert AgentRunPlan.from_payload(window_plan.canonical_payload()) == window_plan
    assert "repeat_guard" not in default_plan.canonical_payload()["tools"][0]
    assert AgentRunPlan.from_payload(default_plan.canonical_payload()).tools[0].repeat_guard == (
        "failed_until_mutation"
    )
