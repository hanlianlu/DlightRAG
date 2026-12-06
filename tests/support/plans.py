# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Plan acceptance pins a Run for its Fast Answer (ADR 0124, step 3): no tools, and one call to
the model, so a failure defers the Run and does not ask the model again."""

from __future__ import annotations

from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.ai.capacity import CONTEXT_POLICY_REVISION


def fast_run_plan() -> AgentRunPlan:
    return AgentRunPlan.from_tools(
        (),
        model_role="query",
        context_policy_revision=CONTEXT_POLICY_REVISION,
        answer_shape="fast",
        provider_attempt_limit=1,
    )
