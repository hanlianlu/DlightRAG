# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a Run holds for its shape's driver (``research.driver``, ``fast.driver``): the context both are
built from, and the memory a request recalls."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from dlightrag_memory import Memory

from dlightrag.agent_modules.profile_memory.memory import render_auto_recall
from dlightrag.application.answer.execution.assembly import OrchestratorRun
from dlightrag.application.answer.execution.contracts import AnswerExecutionStore
from dlightrag.application.answer.execution.input import AnswerRunInput
from dlightrag.engine.agent.run.execution.lineage import RunBlobReader
from dlightrag.engine.agent.run.execution.restore import RestoredAttachments
from dlightrag.engine.agent.session.fold import PriorTurns
from dlightrag.engine.agent.session.ids import LaneId, SessionId
from dlightrag.engine.agent.session.plan import AgentRunPlan, RunShape
from dlightrag.engine.agent.session.repository import AgentSessionRepository, AgentSessionSnapshot
from dlightrag.engine.ai.bindings import Bindings
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.settings import ChatModelSelector
from dlightrag.engine.ai.telemetry import Telemetry
from dlightrag.engine.runtime.coordinator import RunSession
from dlightrag.engine.runtime.settlements import EffectHostUpdate


@dataclass(frozen=True, slots=True)
class RunContext:
    """What a Run holds once it is assembled and its attachments are restored: every driver is
    built from the same one. What only one shape reads is that driver's own constructor argument."""

    session: RunSession
    request: AnswerRunInput
    #: The mode the Run resolved to, and the Plan it was accepted with for it.
    mode: RunShape
    plan: AgentRunPlan
    bindings: Bindings
    model_profiles: Mapping[ChatModelSelector, ModelProfile]
    run: OrchestratorRun
    repository: AgentSessionRepository[EffectHostUpdate]
    session_id: SessionId
    lane_id: LaneId
    #: The Session as this Run reserved its boundary, before it takes its Lane.
    canonical_snapshot: AgentSessionSnapshot
    #: The history the Run was accepted with, which a Session with none of its own is answered from.
    history: PriorTurns
    has_agent_history: bool
    attachments: RestoredAttachments
    store: AnswerExecutionStore
    blob_store: RunBlobReader
    telemetry: Telemetry
    #: The owner's memory, and whether it may still be recalled from by this Run.
    memory: Memory | None
    may_recall: bool


@dataclass(frozen=True, slots=True)
class Recalled:
    """What recalling the owner's Profile Memory for a question gave: the text a request carries,
    and what the trace says of it."""

    text: str = ""
    records: int = 0
    chars: int = 0


async def recall_memory(context: RunContext) -> Recalled:
    """Recall from the owner's memory for the Run's question, where it may still be used."""
    if context.memory is None or not context.may_recall:
        return Recalled()
    recalled = await context.memory.recall(
        owner_id=context.session.owner_id,
        query=context.request.query,
    )
    return Recalled(
        text=render_auto_recall(recalled),
        records=len(recalled.records),
        chars=recalled.content_chars,
    )


__all__ = [
    "Recalled",
    "RunContext",
    "recall_memory",
]
