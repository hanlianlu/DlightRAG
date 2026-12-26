# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Answer services of one deployment, built from one set of ports (ADR 0001).

What a caller does with an Answer falls in five kinds, each its own service: ``runs`` accepts a Run,
continues it and follows it to its result; ``artifacts`` reads back what it holds; ``control`` steers
it and its Child Sessions; ``observation`` reads what its agents did; ``feedback`` keeps what a reader
thought of its messages. A caller names the one it needs, and a test of one builds that one alone.
"""

from dataclasses import dataclass

from dlightrag.application.answer.human_wait_notices import HumanWaitNotifier
from dlightrag.application.answer.service.artifacts import AnswerArtifacts
from dlightrag.application.answer.service.contracts import (
    AnswerCapabilityPlanner,
    AnswerCapabilityReader,
    AnswerResourcePreparer,
    AnswerRunRepository,
    QueryImageRuntime,
    RetrievalPlanning,
    RunAccess,
    RunPolicies,
    RunScheduler,
    SizedRunBlobReader,
)
from dlightrag.application.answer.service.control import AnswerControl
from dlightrag.application.answer.service.feedback import AnswerJudgements
from dlightrag.application.answer.service.observation import AnswerObservation
from dlightrag.application.answer.service.runs import AnswerRuns
from dlightrag.engine.agent.run.composer import Registry
from dlightrag.engine.ai.bindings import BindingsSource


@dataclass(frozen=True, slots=True)
class Answers:
    """The five Answer services of one deployment."""

    runs: AnswerRuns
    artifacts: AnswerArtifacts
    control: AnswerControl
    observation: AnswerObservation
    feedback: AnswerJudgements


def build_answers(
    *,
    store: AnswerRunRepository,
    blob_store: SizedRunBlobReader,
    coordinator: RunScheduler,
    retrieval: RetrievalPlanning,
    capabilities: AnswerCapabilityPlanner,
    capability_view: AnswerCapabilityReader,
    models: QueryImageRuntime,
    resources: AnswerResourcePreparer,
    bindings: BindingsSource,
    child_roster_cursor_secret: bytes,
    policies: RunPolicies,
    modules: Registry,
    access: RunAccess | None = None,
    run_retention_seconds: int = 365 * 24 * 3600,
    human_wait_notifier: HumanWaitNotifier | None = None,
) -> Answers:
    """Build every Answer service over the same store, blob store and scheduler."""
    return Answers(
        runs=AnswerRuns(
            store=store,
            blob_store=blob_store,
            coordinator=coordinator,
            retrieval=retrieval,
            capabilities=capabilities,
            capability_view=capability_view,
            models=models,
            resources=resources,
            bindings=bindings,
            policies=policies,
            modules=modules,
            access=access,
            run_retention_seconds=run_retention_seconds,
        ),
        artifacts=AnswerArtifacts(store=store, blob_store=blob_store),
        control=AnswerControl(
            store=store,
            coordinator=coordinator,
            human_wait_notifier=human_wait_notifier,
        ),
        observation=AnswerObservation(
            store=store,
            child_roster_cursor_secret=child_roster_cursor_secret,
        ),
        feedback=AnswerJudgements(store=store),
    )
