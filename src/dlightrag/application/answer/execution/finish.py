# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""From the model's answer text to what the Run stores: the publication plan and the products it
stages, the usage and effort a trace states, and the shape of what a pipeline observation reports.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from dlightrag.agent_modules.artifacts.publication import (
    ArtifactAttachment,
    PublicationPlan,
    StagedArtifact,
    is_empty_answer,
    run_artifact_check,
    validate_publication,
)
from dlightrag.application.answer.client_contracts import AnswerEffort
from dlightrag.application.answer.execution.contracts import AnswerExecutorSettings
from dlightrag.application.answer.execution.driver import (
    AgentRunDriver,
    ProducedAnswer,
    RunContext,
    run_tool_events,
)
from dlightrag.application.answer.execution.input import (
    AnswerRunInput,
    PinnedModelProfile,
)
from dlightrag.application.answer.highlights import enrich_semantic_highlights
from dlightrag.application.answer.links.cards import collect_link_cards
from dlightrag.application.answer.model_runtime import AnswerModelRuntime
from dlightrag.application.answer.results import store_answer_result
from dlightrag.engine.agent.run.execution.restore import hold_placed_images
from dlightrag.engine.agent.run.published_artifacts import PublicationLimits
from dlightrag.engine.agent.run.resource_settlement import attached_resource_update
from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
from dlightrag.engine.agent.run.resources.snapshots import ConversionSnapshot
from dlightrag.engine.agent.session.runtime import label_unsealed
from dlightrag.engine.agent.skill_protection import ProtectedTextIndex
from dlightrag.engine.agent.skill_reads import attached_files_from_events
from dlightrag.engine.agent.skills import SkillsBundleFactory
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.reasoning import (
    REASONING_LEVELS,
    ReasoningConfigurationError,
    ReasoningLevel,
    request_under_ceiling,
    resolve_reasoning,
)
from dlightrag.engine.ai.settings import ChatModelSelector
from dlightrag.engine.ai.telemetry import Observation
from dlightrag.engine.documents.converters import MAX_CONVERSION_SECONDS, is_convertible
from dlightrag.engine.evidence.citations.finalization import FinalizedAnswer, finalize_answer
from dlightrag.engine.evidence.citations.media import (
    evidence_images_from_sources,
    held_evidence_images,
    placed_image_ids,
)
from dlightrag.engine.evidence.model import EvidenceItem, PassageItem
from dlightrag.engine.evidence.public import public_contexts
from dlightrag.engine.runtime.coordinator import (
    RunSession,
)
from dlightrag.engine.runtime.errors import RunExecutionError
from dlightrag.engine.runtime.records import (
    PendingPublication,
)
from dlightrag.engine.runtime.settlements import ArtifactAttachmentUpdate

logger = logging.getLogger(__name__)


def publication_attachments(
    records: Sequence[ArtifactAttachmentUpdate],
) -> tuple[ArtifactAttachment, ...]:
    return tuple(
        ArtifactAttachment(
            relative_path=record.relative_path,
            label=record.label,
            content_digest=record.content_digest,
            size_bytes=record.size_bytes,
            presentation=record.presentation,  # type: ignore[arg-type]
            sources=record.sources,
        )
        for record in records
    )


async def publication_plan(
    root: Path | None,
    *,
    answer: str,
    attachments: Sequence[ArtifactAttachment],
    accepted: Mapping[str, str] | None = None,
    limits: PublicationLimits,
    evidence: Sequence[EvidenceItem],
    protected_digests: Collection[str] = frozenset(),
    protected_index: Callable[[], ProtectedTextIndex] | None = None,
    protected_text_exempt_names: Collection[str] = (),
) -> PublicationPlan:
    if not isinstance(root, Path):
        return PublicationPlan(answer=answer)
    # Validation scans the Agent Workspace and decodes every candidate file;
    # the writer's event loop keeps serving HTTP, SSE and Run leases meanwhile.
    return await run_artifact_check(
        validate_publication,
        root,
        answer=answer,
        attachments=attachments,
        accepted=accepted,
        limits=limits,
        evidence=evidence,
        protected_digests=protected_digests,
        protected_index=protected_index,
        protected_text_exempt_names=protected_text_exempt_names,
    )


async def publication_views(
    artifacts: Sequence[StagedArtifact], *, registry: ResourceRegistry | None
) -> dict[str, ConversionSnapshot]:
    """Convert each product a later turn reads through a view, as a read of it would.

    An adopting Run never converts what it adopts, so a convertible product is
    readable later only through a view stored with it. The products share one
    conversion's budget: once it is spent no further conversion starts or is
    adopted. A product whose conversion fails, is refused, or finds the budget
    spent is published without one, and a later read of it refuses as it does
    for any convertible document it holds no view for. Without a registry, as when
    lineage adoption is off, no view is built.
    """
    if registry is None:
        return {}
    deadline = time.monotonic() + MAX_CONVERSION_SECONDS
    views: dict[str, ConversionSnapshot] = {}
    for artifact in artifacts:
        if not is_convertible(artifact.filename, artifact.media_type):
            continue
        try:
            views[artifact.resource_id] = await registry.conversion_view(
                artifact.resource_id,
                artifact.content,
                filename=artifact.filename,
                declared_mime=artifact.media_type,
                deadline=deadline,
            )
        except Exception:  # noqa: BLE001 - a product without a view still publishes
            logger.warning(
                "A published product keeps no conversion view",
                extra={"resource_id": artifact.resource_id},
                exc_info=True,
            )
    return views


def stage_publications(
    *,
    plan: PublicationPlan,
    answer: str,
    session_id: str,
    views: Mapping[str, ConversionSnapshot] | None = None,
) -> tuple[list[PendingPublication], list[dict[str, Any]], dict[str, list[Any]]]:
    """Stage one accepted answer's publications, or reject an answer-less run."""
    if is_empty_answer(answer=answer, has_artifacts=bool(plan.artifacts)):
        raise RunExecutionError("empty_answer", "The run produced no answer.")
    publications: list[PendingPublication] = []
    artifact_sources = {
        resource_id: list(sources) for resource_id, sources in plan.artifact_sources.items()
    }
    descriptors = [dict(item) for item in plan.descriptors]
    labels = {
        str(descriptor.get("resource_id")): str(descriptor.get("label") or "")
        for descriptor in descriptors
    }
    for item in plan.artifacts:
        view = (views or {}).get(item.resource_id)
        publications.append(
            PendingPublication(
                resource_id=item.resource_id,
                reference_kind="published_artifact",
                filename=item.filename,
                mime_type=item.media_type,
                content=item.content,
                session_id=session_id,
                relative_path=item.relative_path,
                presentation=item.presentation,
                label=labels.get(item.resource_id) or item.filename,
                declared_sources=tuple(plan.sources_by_root.get(item.resource_id, ())),
                view=(
                    tuple(
                        attached_resource_update(effect, session_id=session_id, intent_id=None)
                        for effect in view.effects()
                    )
                    if view is not None
                    else ()
                ),
            )
        )
    return publications, descriptors, artifact_sources


def answer_trace_output(
    answer: str | None,
    sources: Sequence[Any] | None,
    evidence: Iterable[EvidenceItem],
) -> dict[str, Any]:
    """Shape what a pipeline observation reports for one Answer result."""
    return {
        "answer_len": len(answer or ""),
        "answer": answer or "",
        "source_count": len(sources or []),
        "context_chunk_count": sum(isinstance(item, PassageItem) for item in evidence),
    }


def agent_effort_trace(
    effort: AnswerEffort | None,
    ceiling: AnswerEffort,
    profile: ModelProfile | None,
    raw_reasoning_keys: tuple[str, ...] = (),
    configured: ReasoningLevel | None = None,
) -> dict[str, str | bool | None] | None:
    """Return the chosen agent effort, the ceiling over it, and what the model did with them.

    A chosen effort never fails a run: it is applied, clamped to the nearest level the
    model's ladder has, lowered to the ceiling, or ignored. Every ending is stated, because
    the stored effort alone misreports a clamped run and says nothing about a choice that
    never applied — a role that owns reasoning through raw model kwargs takes no typed level,
    and a model that names no level has nothing to clamp to. A model that offers nothing at or below the ceiling runs at its lowest level,
    which ``above_ceiling`` says. A Run that chose nothing and has no ceiling says nothing.
    """
    if effort is None and ceiling == "max":
        return None
    stated: dict[str, str | bool | None] = {"requested": effort, "ceiling": ceiling}
    if raw_reasoning_keys:
        return {**stated, "effective": None, "ignored": "raw_kwargs"}
    if profile is None:
        return {**stated, "effective": None}
    level = request_under_ceiling(profile.reasoning, effort or configured, ceiling)
    try:
        resolved = resolve_reasoning(profile.reasoning, level)
    except ReasoningConfigurationError:
        return {**stated, "effective": None, "ignored": "no_level"}
    if resolved is None:
        return {**stated, "effective": None, "ignored": "no_level"}
    stated["effective"] = resolved.effective
    if REASONING_LEVELS.index(resolved.effective) > REASONING_LEVELS.index(ceiling):
        stated["above_ceiling"] = True
    return stated


def protected_digests(
    skills_bundle_factory: SkillsBundleFactory | None, session: RunSession, request: AnswerRunInput
) -> frozenset[str]:
    """The Skill documents this Run may not publish, or none where no Skill is served.

    Read from the same catalog the Run's Skills come from, so a Skill the owner
    published a moment ago is protected with the rest.
    """
    if skills_bundle_factory is None:
        return frozenset()
    catalog = skills_bundle_factory(session.owner_id, request.requested_skill).catalog()
    return frozenset() if catalog is None else catalog.protected_digests()


def _pin_for(pins: tuple[PinnedModelProfile, ...], role: ChatModelSelector) -> PinnedModelProfile:
    """The pin a Run holds for one model role; an accepted Run holds one for every role."""
    return next(pin for pin in pins if pin.role == role)


async def _finalized_and_planned(
    produced: ProducedAnswer,
    *,
    context: RunContext,
    settings: AnswerExecutorSettings,
    skills_bundle_factory: SkillsBundleFactory | None,
    protected_index: Callable[[], ProtectedTextIndex] | None,
) -> tuple[FinalizedAnswer, PublicationPlan]:
    """The answer with its citations settled, and the publication its products add up to."""
    session = context.session
    finalized = finalize_answer(produced.answer_text, produced.evidence)
    artifact_root = produced.artifact_root
    artifact_attachments = (
        publication_attachments(
            await context.store.list_artifact_attachments(
                owner_id=session.owner_id,
                run_id=session.run_id,
            )
        )
        if artifact_root is not None
        else ()
    )
    # The rows name the roots; what each attach checked of their closures is in the Run's
    # events, so an attempt other than the one that attached holds the same files to it.
    accepted = (
        {
            file.resource_id: file.digest
            for file in attached_files_from_events(
                await run_tool_events(
                    context.store, owner_id=session.owner_id, run_id=session.run_id
                )
            )
        }
        if artifact_attachments
        else {}
    )
    publication = await publication_plan(
        artifact_root,
        answer=finalized.answer,
        attachments=artifact_attachments,
        accepted=accepted,
        limits=settings.publication,
        evidence=produced.evidence,
        # Read only where there is a root to publish into.
        protected_digests=(
            protected_digests(skills_bundle_factory, session, context.request)
            if artifact_root is not None
            else frozenset()
        ),
        protected_index=protected_index,
        protected_text_exempt_names=produced.sealed_artifact_names,
    )
    finalized.answer = publication.answer
    return finalized, publication


async def finish_answer(
    *,
    context: RunContext,
    driver: AgentRunDriver,
    produced: ProducedAnswer,
    generation_trace: Observation,
    run_trace: Observation,
    settings: AnswerExecutorSettings,
    models: AnswerModelRuntime,
    skills_bundle_factory: SkillsBundleFactory | None,
    protected_index: Callable[[], ProtectedTextIndex] | None,
    shell_confinement: str,
    query_reasoning_keys: tuple[str, ...],
) -> dict[str, Any]:
    """Take what the agent produced to the result the Run stores: the citations settled, the
    publication planned (and, once, corrected by the answering agent), the highlights, the images,
    the trace, the products staged for the terminal write, and the canonical result."""
    session = context.session
    run = context.run
    request = context.request
    await session.flush_tokens()
    finalized, publication = await _finalized_and_planned(
        produced,
        context=context,
        settings=settings,
        skills_bundle_factory=skills_bundle_factory,
        protected_index=protected_index,
    )
    if publication.issues or publication.withheld:
        # Before the correcting turn, so its answer is labelled unless it attaches again.
        driver.withdraw_attestations(publication.refused)
        corrected = await driver.correct(publication.correction_feedback())
        if corrected is not None:
            produced = corrected
            await session.flush_tokens()
            finalized, publication = await _finalized_and_planned(
                produced,
                context=context,
                settings=settings,
                skills_bundle_factory=skills_bundle_factory,
                protected_index=protected_index,
            )
            driver.record_correction_outcome(publication.outcome)
    finalized.answer = label_unsealed(
        finalized.answer, driver.withdraw_attestations(publication.refused)
    )
    for issue in publication.withheld:
        logger.warning("Artifact source withheld from publication: %s", issue.description)
    await driver.reconcile(shown=produced.answer_text, final=finalized.answer)
    evidence = produced.evidence
    if request.semantic_highlights:
        finalized.sources = await enrich_semantic_highlights(
            finalized.sources,
            answer_text=finalized.answer,
            settings=settings.semantic_highlights,
            model_factory=partial(models.new_highlight_model, context.bindings),
        )
    trace = await driver.trace()
    if publication.withheld:
        trace["artifact_sources_withheld"] = [issue.as_dict() for issue in publication.withheld]
    trace["agent_shell_confinement"] = shell_confinement
    trace["agent_effort"] = agent_effort_trace(
        request.effort,
        request.effort_ceiling,
        driver.model_profile,
        query_reasoning_keys,
        _pin_for(request.pinned_models, "query").agentic_reasoning,
    )
    trace["query_image_description_count"] = len(run.image_descriptions)
    cited_images = evidence_images_from_sources(finalized.sources)
    placed = placed_image_ids(finalized.answer, cited=cited_images)
    images = [
        *cited_images,
        # What the Agent looked at, on top of what retrieval selected. A Run on
        # an empty corpus still holds the screenshots and page images it read, and the
        # Answer can only place them if the projection carries them.
        *held_evidence_images(
            placed,
            held=await hold_placed_images(context.store, session, placed, lineage=context.lineage),
            run_id=session.run_id,
        ),
    ]
    answer_output = answer_trace_output(
        finalized.answer,
        finalized.sources,
        evidence,
    )
    generation_trace.update(output=answer_output)
    # The root drives the trace table, so the answer a reviewer sees
    # first is written where the answer exists, not derived later
    # from the outcome the coordinator commits.
    run_trace.update(output=answer_output)
    publications, artifact_descriptors, artifact_sources = stage_publications(
        plan=publication,
        answer=finalized.answer,
        session_id=context.session_id.value,
        # Only an adopting Run reads a stored view, so with adoption off no
        # product spends a conversion on one.
        views=await publication_views(
            publication.artifacts,
            registry=run.registry if settings.lineage_adoption else None,
        ),
    )
    session.pending_publications = publications
    return store_answer_result(
        answer=finalized.answer,
        link_cards=[card.as_dict() for card in await collect_link_cards(finalized.answer)],
        contexts=public_contexts(evidence),
        sources=finalized.sources,
        evidence_images=images,
        trace=trace,
        image_descriptions=run.image_descriptions,
        artifacts=artifact_descriptors,
        artifact_outcome=publication.outcome,
        artifact_bindings=publication.artifact_bindings,
        artifact_sources=artifact_sources,
        source_access=produced.source_access,
    )


__all__ = [
    "agent_effort_trace",
    "answer_trace_output",
    "finish_answer",
    "protected_digests",
    "publication_attachments",
    "publication_plan",
    "publication_views",
    "stage_publications",
]
