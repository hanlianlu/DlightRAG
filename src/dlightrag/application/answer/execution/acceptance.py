# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The history budget one Answer Run is accepted under.

Every model call an accepted Run can reach is one :class:`HistoryProjectionTarget`:
the model profile it runs on, the exact zero-evidence serializer of its request,
and whether it compacts proactively. Acceptance projects the caller's history
across those calls. The calls are built here, so which calls exist and how each
one is measured is stated once rather than remembered by each side.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from dlightrag.agent_modules.profile_memory.memory import reserved_auto_recall_text
from dlightrag.application.answer.context import ContextAssembler
from dlightrag.engine.agent.run.continuation_handles import writes_run_notes
from dlightrag.engine.agent.run.errors import RunInputOverflowError
from dlightrag.engine.agent.run.history import (
    HistoryInputMeasure,
    HistoryProjectionOverflowError,
    HistoryProjectionTarget,
    project_history,
)
from dlightrag.engine.agent.run.images import RunImageBudget
from dlightrag.engine.agent.run.resources.models import ResourceManifestEntry
from dlightrag.engine.agent.session.fold import PriorTurns, WorkingContextProjection
from dlightrag.engine.agent.tools.contracts import ToolDeclaration
from dlightrag.engine.ai.capacity import CONTEXT_POLICY, ContextPolicy, ModelProfile
from dlightrag.engine.ai.settings import ChatModelSelector
from dlightrag.engine.ai.tokens import declaration_tokens
from dlightrag.engine.evidence.ledger import EvidenceLedger

if TYPE_CHECKING:
    from dlightrag.engine.rag.retrieval.planner import RetrievalPlanner

#: The model calls a Run can reach, by the name a projection overflow reports them under.
PLANNER = "planner"
AGENT_SEED = "agent_seed"


def reserved_memory_text(*, enabled: bool) -> str:
    """The standing memory block a Run reserves room for before recall runs.

    Execution injects at most this block, so acceptance and execution measure with
    it: reserving room recall does not use is safe, under-reserving spends the
    difference on evidence the request can no longer hold.
    """
    return reserved_auto_recall_text() if enabled else ""


def agent_history_input_measure(
    *,
    model_profile: ModelProfile,
    context_policy: ContextPolicy,
    query: str,
    query_images: list[dict[str, Any]] | None,
    resource_manifest: tuple[ResourceManifestEntry, ...],
    image_budget: RunImageBudget | None,
    tools: Sequence[ToolDeclaration],
    sections: Sequence[str] = (),
    references: Sequence[str] = (),
    memory_text: str = "",
    episodic_summary: str = "",
    timezone: str | None = None,
) -> Callable[..., int]:
    """Return the exact zero-evidence seed serializer of the agent's first request."""
    tool_schema_tokens = declaration_tokens(tool.definition for tool in tools)

    def measure(
        history: list[dict[str, Any]],
        projected_summary: str = "",
    ) -> int:
        context = ContextAssembler(
            model_profile=model_profile,
            context_policy=context_policy,
            query=query,
            history=PriorTurns(
                history,
                episodic_summary="\n\n".join(
                    part for part in (episodic_summary, projected_summary) if part.strip()
                ),
            ),
            query_images=query_images,
            resource_manifest=resource_manifest,
            memory_text=lambda: memory_text,
            # What the Run's Modules say of the tools it holds, as its own request does.
            system_sections=sections,
            # The measurement must carry the same habit the run's own request does.
            run_notes=writes_run_notes(tool.name for tool in tools),
            references=references,
            # The clock line is the longer for a zone, and the measure holds the line its Run will.
            timezone=timezone,
        )
        return (
            context.measure_control_input(
                evidence=EvidenceLedger(image_budget=image_budget),
                working=WorkingContextProjection(),
            )
            + tool_schema_tokens
        )

    return measure


@dataclass(frozen=True, slots=True)
class AgentSeed:
    """What the agent's first request carries beyond the shared budget facts."""

    tools: Sequence[ToolDeclaration]
    #: The system sections the Modules' tools switch on, composed once for the Run.
    sections: Sequence[str]
    query_images: list[dict[str, Any]] | None
    resource_manifest: tuple[ResourceManifestEntry, ...]
    image_budget: RunImageBudget | None
    #: What the Run's Modules say after the transcript of the tools they gave it.
    references: Sequence[str] = ()


@dataclass(frozen=True, slots=True)
class AnswerHistoryBudget:
    """The facts every reachable model call of one Answer Run is measured with.

    ``profiles`` are the Run's resolved role profiles, so each call is measured
    against the model that serves it: retrieval planning against ``extract`` and the
    agent's first request against ``query``.
    """

    query: str
    profiles: Mapping[ChatModelSelector, ModelProfile]
    planner_for: Callable[[ModelProfile], RetrievalPlanner]
    schema: dict[str, Any] | None
    image_descriptions: Sequence[str] = ()
    memory_text: str = ""
    #: The caller's own continuation summary. A durable Session history carries its
    #: summary with its messages instead, so execution leaves this empty.
    episodic_summary: str = ""
    #: The IANA zone the Run's clock line states, when its request named one.
    timezone: str | None = None

    def targets(self, seed: AgentSeed) -> tuple[HistoryProjectionTarget, ...]:
        """The retrieval planning call and the agent's first request."""
        return (
            HistoryProjectionTarget(
                PLANNER,
                self.profiles["extract"],
                self._planner_measure(),
            ),
            HistoryProjectionTarget(
                AGENT_SEED,
                self.profiles["query"],
                agent_history_input_measure(
                    model_profile=self.profiles["query"],
                    context_policy=CONTEXT_POLICY,
                    query=self.query,
                    query_images=seed.query_images,
                    resource_manifest=seed.resource_manifest,
                    image_budget=seed.image_budget,
                    tools=seed.tools,
                    sections=seed.sections,
                    references=seed.references,
                    memory_text=self.memory_text,
                    episodic_summary=self.episodic_summary,
                    timezone=self.timezone,
                ),
                proactive_compaction=True,
            ),
        )

    def _planner_measure(self) -> HistoryInputMeasure:
        planner = self.planner_for(self.profiles["extract"])
        return planner.history_input_measure(
            self.query,
            schema=self.schema,
            current_image_descriptions=list(self.image_descriptions) or None,
        )


@dataclass(frozen=True, slots=True)
class AcceptedHistory:
    """The caller history an accepted Run keeps."""

    history: tuple[dict[str, Any], ...]
    episodic_summary: str


def accept_history(
    budget: AnswerHistoryBudget,
    *,
    history: Sequence[Mapping[str, Any]],
    seed: AgentSeed,
) -> AcceptedHistory:
    """Project the caller's history across every call the accepted Run can reach.

    The newest complete history pairs every call accepts are kept, older pairs become a
    bounded extractive summary, and a fixed request that overflows refuses the Run.
    """
    try:
        projected = project_history(
            [dict(message) for message in history], targets=budget.targets(seed)
        )
    except HistoryProjectionOverflowError as exc:
        raise RunInputOverflowError(str(exc)) from exc
    summaries = (
        part.strip()
        for part in (budget.episodic_summary, projected.episodic_summary)
        if part.strip()
    )
    return AcceptedHistory(
        history=tuple(dict(message) for message in projected.messages),
        episodic_summary="\n\n".join(dict.fromkeys(summaries)),
    )


__all__ = [
    "AGENT_SEED",
    "PLANNER",
    "AcceptedHistory",
    "AgentSeed",
    "AnswerHistoryBudget",
    "accept_history",
    "agent_history_input_measure",
    "reserved_memory_text",
]
