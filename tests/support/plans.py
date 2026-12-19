# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Plan acceptance pins a Run, for a test that builds an accepted Run's input by hand: the
tools given, none by default."""

from __future__ import annotations

from collections.abc import Sequence

from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.tools.contracts import ToolDeclaration
from dlightrag.engine.ai.capacity import CONTEXT_POLICY_REVISION


def agent_run_plan(tools: Sequence[ToolDeclaration] = ()) -> AgentRunPlan:
    return AgentRunPlan.from_tools(
        tools,
        model_role="query",
        context_policy_revision=CONTEXT_POLICY_REVISION,
    )
