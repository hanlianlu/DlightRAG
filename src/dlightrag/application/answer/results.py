# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Canonical durable Answer Result and authenticated transport projection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import quote

from pydantic import BaseModel, Field, field_validator

from dlightrag.application.answer.links.cards import project_link_cards
from dlightrag.application.answer.records.snapshots import (
    dump_answer_snapshot,
    load_answer_snapshot,
)
from dlightrag.engine.agent.skill_protection import MASK_PLACEHOLDER, ReaderView
from dlightrag.engine.evidence.access import SourceAccess, access_by_address, access_record
from dlightrag.engine.evidence.citations.contracts import (
    ChunkSnippet,
    SourceReference,
    SourceReferencePayload,
)
from dlightrag.engine.evidence.citations.markdown import mask_markdown
from dlightrag.engine.evidence.citations.reference import (
    markdown_references,
    resolve_artifact_target,
)
from dlightrag.engine.evidence.citations.sources import (
    SourceDownloadLinkBuilder,
    can_project_workspace_visual,
    project_source_payloads,
    scope_stored_contexts,
)
from dlightrag.engine.evidence.citations.utils import context_chunk_key
from dlightrag.engine.evidence.public import PublicContexts

IMAGE_URL_PREFIX = "/images"


class Reference(BaseModel):
    """One document-level reference returned with an Answer result."""

    id: str = Field(description="Reference id matching the answer context")
    title: str = Field(description="Document title or filename")

    @field_validator("id", mode="before")
    @classmethod
    def _coerce_id(cls, value: object) -> str:
        return str(value)


@dataclass(frozen=True, slots=True)
class AnswerArtifactIssue:
    kind: str
    description: str
    resource_id: str | None = None


@dataclass(frozen=True, slots=True)
class ArtifactOutcome:
    status: Literal["complete", "partial", "failed"] = "complete"
    issues: tuple[AnswerArtifactIssue, ...] = ()


@dataclass(frozen=True, slots=True)
class AnswerArtifact:
    resource_id: str
    media_type: str
    label: str
    filename: str
    byte_size: int
    digest: str
    presentation: str
    status: Literal["available", "unavailable"]
    uri: str
    width: int | None = None
    height: int | None = None
    data_url: str | None = None
    download_url: str | None = None
    presentation_url: str | None = None
    issue: AnswerArtifactIssue | None = None
    artifact_bindings: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EvidenceImage:
    id: str
    chunk_id: str
    source_ref: str
    url: str
    thumbnail_url: str
    label: str
    #: Set only when this image is one of the Run's own held Resources rather than a corpus chunk.
    #: ``None`` is the corpus case, and which of the two is set is what tells a transport which
    #: route serves the bytes -- so an empty string would blur a real distinction.
    resource_id: str | None = None


@dataclass(frozen=True, slots=True)
class AnswerPart:
    type: Literal["markdown", "artifact", "evidence_image"]
    text: str = ""
    artifact: AnswerArtifact | None = None
    evidence_image: EvidenceImage | None = None
    inline: bool = False
    target: str = ""
    slot: int | None = None


@dataclass
class AnswerResult:
    """Typed in-process projection of the canonical Answer Result."""

    answer: str
    parts: list[AnswerPart] = field(default_factory=list)
    contexts: PublicContexts = field(default_factory=dict)
    references: list[Reference] = field(default_factory=list)
    sources: list[SourceReference] = field(default_factory=list)
    evidence_images: list[EvidenceImage] = field(default_factory=list)
    artifacts: list[AnswerArtifact] = field(default_factory=list)
    artifact_outcome: ArtifactOutcome = field(default_factory=ArtifactOutcome)
    artifact_bindings: dict[str, str] = field(default_factory=dict)
    trace: dict[str, Any] = field(default_factory=dict)
    image_descriptions: list[str] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)


def store_answer_result(
    *,
    answer: str,
    contexts: PublicContexts,
    sources: Sequence[SourceReference],
    evidence_images: Sequence[Mapping[str, Any]],
    trace: Mapping[str, Any],
    image_descriptions: Sequence[str],
    artifacts: Sequence[Mapping[str, Any]] = (),
    artifact_outcome: Mapping[str, Any] | None = None,
    artifact_sources: Mapping[str, Sequence[SourceReference]] | None = None,
    artifact_bindings: Mapping[str, str] | None = None,
    link_cards: Sequence[Mapping[str, Any]] = (),
    source_access: Sequence[SourceAccess] = (),
) -> dict[str, Any]:
    """Store one canonical Markdown Answer and transport-neutral identities.

    ``source_access`` is how far the Run reached each public source of its evidence (it read the
    original, copied it, or saw an excerpt of it); a result stored before the Run kept it has none.
    """
    workspaces = _image_workspaces(sources)
    usage = trace.get("usage")
    stored = {
        "answer": answer,
        "contexts": dict(contexts),
        "sources": dump_answer_snapshot(list(sources))["sources"],
        "evidence_images": [
            _store_evidence_image(image, workspaces=workspaces) for image in evidence_images
        ],
        "trace": dict(trace),
        "usage": dict(usage) if isinstance(usage, Mapping) else {},
        "evidence": _evidence_summary(contexts, source_count=len(sources)),
        "image_descriptions": list(image_descriptions),
        "artifacts": [dict(item) for item in artifacts],
        "artifact_outcome": dict(artifact_outcome or {"status": "complete", "issues": []}),
        "artifact_bindings": dict(artifact_bindings or {}),
        "artifact_sources": {
            str(resource_id): dump_answer_snapshot(list(source_values))["sources"]
            for resource_id, source_values in (artifact_sources or {}).items()
            if source_values
        },
        "link_cards": [dict(card) for card in link_cards],
        "source_access": access_record(source_access),
    }
    return stored


def restore_answer_result(stored: Mapping[str, Any]) -> AnswerResult:
    """Rebuild the typed internal result without authorization-sensitive URLs."""
    projected = project_answer_result(stored, reader=ReaderView.administrator())
    sources = load_answer_snapshot(
        {"sources": stored.get("sources") or []}, image_url_prefix=IMAGE_URL_PREFIX
    )
    artifacts = [_artifact_model(item) for item in projected["artifacts"]]
    images = [_evidence_model(item) for item in projected["evidence_images"]]
    return AnswerResult(
        answer=str(projected["answer"]),
        parts=_part_models(projected["parts"]),
        contexts=dict(projected["contexts"]),
        references=[Reference(id=source.id, title=source.title or "Source") for source in sources],
        sources=sources,
        evidence_images=images,
        artifacts=artifacts,
        artifact_outcome=_outcome_model(projected["artifact_outcome"]),
        artifact_bindings=dict(projected["artifact_bindings"]),
        trace=dict(projected["trace"]),
        image_descriptions=list(projected["image_descriptions"]),
        usage=dict(projected["usage"]),
        evidence=dict(projected["evidence"]),
    )


def _mask_retrieval_contexts(contexts: PublicContexts, mask: ReaderView) -> PublicContexts:
    """The contexts a reader may read, with protected passages replaced.

    A retrieval row carries the passage text an answer cited; when a Run copied a protected
    document into its workspace and read it back, that passage is the document (the evidence
    surface, ADR 0046). Only the text fields are touched: identities, scores and links are
    facts about the passage, not the passage.
    """
    masked: PublicContexts = {"chunks": [], "entities": [], "relationships": []}
    for collection in ("chunks", "entities", "relationships"):
        rows: list[dict[str, Any]] = []
        for row in contexts.get(collection, []):
            copied = dict(row)
            for key in ("content", "description", "text"):
                value = copied.get(key)
                if isinstance(value, str):
                    copied[key] = mask(value)
            phrases = copied.get("highlight_phrases")
            if isinstance(phrases, list):
                copied["highlight_phrases"] = [
                    mask(phrase) if isinstance(phrase, str) else phrase for phrase in phrases
                ]
            rows.append(copied)
        masked[collection] = rows
    return masked


def _mask_source_evidence(
    payloads: Sequence[SourceReferencePayload], mask: ReaderView
) -> list[SourceReferencePayload]:
    """The sources a reader may read, with protected passage text replaced.

    A source carries the chunk text the answer cited, and a client renders it beside the
    citation -- the same passage the contexts carry, reached by a second route. Only the
    chunk text is touched: ids, titles and addresses name the document rather than quote it.
    """

    def masked_chunk(chunk: ChunkSnippet) -> ChunkSnippet:
        update: dict[str, Any] = {"content": mask(chunk.content)}
        if chunk.highlight_phrases:
            update["highlight_phrases"] = [mask(phrase) for phrase in chunk.highlight_phrases]
        return chunk.model_copy(update=update)

    masked: list[SourceReferencePayload] = []
    for payload in payloads:
        chunks = (
            [masked_chunk(chunk) for chunk in payload.chunks]
            if payload.chunks is not None
            else None
        )
        masked.append(payload.model_copy(update={"chunks": chunks}))
    return masked


def project_answer_result(
    stored: Mapping[str, Any],
    *,
    source_link_builder: SourceDownloadLinkBuilder | None = None,
    downloadable_workspaces: set[str] | None = None,
    visual_workspaces: set[str] | None = None,
    image_url_prefix: str = IMAGE_URL_PREFIX,
    run_id: str | None = None,
    artifact_url_prefix: str | None = None,
    run_resource_prefix: str | None = None,
    reader: ReaderView,
    include_contexts: bool = True,
) -> dict[str, Any]:
    """Project a stored result for one authenticated reader.

    ``reader`` is the reader's view: its gate replaces a passage that is a
    protected Skill document's own text with ``[...]`` (ADR 0046). It is applied to the
    answer, to every context the reader is handed, and to every source chunk's evidence
    text, and it never reaches the model's own transcript — the bytes stay whole in the
    record, and only this projection is masked.

    ``include_contexts=False`` is for a reader projection that never renders the retrieval
    contexts (the conversation-history page draws only the answer, its parts and its sources).
    The contexts are the content gate's largest input, so a page that cannot show them does not
    pay to project or mask them.

    ``artifact_url_prefix=None`` deliberately omits browser-cookie URLs for MCP.
    REST/Web callers pass their owner-scoped route prefix and the owning run id, and
    ``run_resource_prefix`` names the route that serves a Run's own held bytes, so Evidence Images
    the Agent looked at are addressed the same way the Artifacts it published are.
    """
    sources = load_answer_snapshot(
        {"sources": stored.get("sources") or []}, image_url_prefix=image_url_prefix
    )
    source_payloads = _mask_source_evidence(
        project_source_payloads(
            sources,
            resolver=source_link_builder,
            downloadable_workspaces=downloadable_workspaces,
            visual_workspaces=visual_workspaces,
            access=access_by_address(stored.get("source_access")),
        ),
        reader,
    )
    answer = mask_markdown(str(stored.get("answer") or ""), reader, MASK_PLACEHOLDER)
    images = [
        _public_evidence_image(
            image,
            image_url_prefix=image_url_prefix,
            run_id=run_id,
            run_resource_prefix=run_resource_prefix,
        )
        for image in stored.get("evidence_images") or ()
        # A held image belongs to the Run and carries no workspace, so the workspace gate -- which
        # exists to keep one corpus out of another's answer -- has nothing to judge for it.
        if image
        and (
            image.get("resource_id")
            or can_project_workspace_visual(image.get("workspace"), visual_workspaces)
        )
    ]
    artifacts = [
        _public_artifact(
            item,
            run_id=run_id,
            artifact_url_prefix=artifact_url_prefix,
        )
        for item in stored.get("artifacts") or ()
        if isinstance(item, Mapping)
    ]
    outcome = _public_outcome(stored.get("artifact_outcome"))
    artifact_bindings = dict(stored.get("artifact_bindings") or {})
    link_cards = project_link_cards(stored.get("link_cards") or ())
    trace = dict(stored.get("trace") or {})
    projected = {
        "answer": answer,
        "link_cards": link_cards,
        "parts": answer_parts_from_markdown(
            answer,
            artifacts=artifacts,
            evidence_images=images,
            artifact_bindings=artifact_bindings,
        ),
        "contexts": (
            _mask_retrieval_contexts(
                scope_stored_contexts(
                    dict(stored.get("contexts") or {}),
                    visual_workspaces=visual_workspaces,
                ),
                reader,
            )
            if include_contexts
            else {}
        ),
        "references": [
            {"id": source.id, "title": source.title or "Source"} for source in source_payloads
        ],
        "sources": [source.model_dump() for source in source_payloads],
        "evidence_images": images,
        "trace": trace,
        # Why the Run was made to answer (the turn ceiling or the loop guard), or None when the
        # model ended by itself.
        "ended_early": (trace.get("wrap_up") or {}).get("cause"),
        "usage": dict(stored.get("usage") or {}),
        "evidence": dict(stored.get("evidence") or {}),
        "image_descriptions": list(stored.get("image_descriptions") or ()),
        "artifacts": artifacts,
        "artifact_outcome": outcome,
        "artifact_bindings": artifact_bindings,
    }
    return projected


def answer_parts_from_markdown(
    answer: str,
    *,
    artifacts: Sequence[Mapping[str, Any]],
    evidence_images: Sequence[Mapping[str, Any]],
    artifact_bindings: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Keep whole Markdown plus ordered resource placements from its actual grammar.

    ``target`` identifies the parsed destination and ``slot`` the placement order.
    Resources supplement the document; they are not additional trailing content.
    A renderer replaces the corresponding token without reparsing source slices.
    """
    artifacts_by_id = {str(item.get("resource_id") or ""): dict(item) for item in artifacts}
    images_by_id = {str(item.get("id") or ""): dict(item) for item in evidence_images}
    result: list[dict[str, Any]] = [{"type": "markdown", "text": answer}] if answer else []
    slot = 0
    for reference in markdown_references(answer):
        resource = resolve_artifact_target(reference.target, artifact_bindings or {})
        artifact = artifacts_by_id.get(resource or "")
        scheme, _, evidence_id = reference.target.partition(":")
        image = images_by_id.get(evidence_id) if scheme.lower() == "evidence" else None
        placement: dict[str, Any]
        if artifact is not None:
            placement = {
                "type": "artifact",
                "artifact": {**artifact, "label": reference.label or artifact.get("label")},
                "inline": reference.image,
            }
        elif reference.image and image is not None:
            placement = {
                "type": "evidence_image",
                "evidence_image": {**image, "label": reference.label or image.get("label")},
                "inline": True,
            }
        else:
            continue
        result.append({**placement, "target": reference.target, "slot": slot})
        slot += 1
    return result


def project_artifact_sources(
    stored: Mapping[str, Any],
    *,
    resource_id: str,
    source_link_builder: SourceDownloadLinkBuilder | None = None,
    downloadable_workspaces: set[str] | None = None,
    visual_workspaces: set[str] | None = None,
    image_url_prefix: str = IMAGE_URL_PREFIX,
    reader: ReaderView,
) -> list[SourceReferencePayload]:
    """Project citation sources belonging to one Markdown Artifact.

    ``reader`` is the same reader's view the Answer projection applies: the Artifact's citations
    carry their own copy of the evidence passages.
    """
    snapshots = stored.get("artifact_sources")
    source_values = snapshots.get(resource_id, []) if isinstance(snapshots, Mapping) else []
    return _mask_source_evidence(
        project_source_payloads(
            load_answer_snapshot(
                {"sources": source_values},
                image_url_prefix=image_url_prefix,
            ),
            resolver=source_link_builder,
            downloadable_workspaces=downloadable_workspaces,
            visual_workspaces=visual_workspaces,
            access=access_by_address(stored.get("source_access")),
        ),
        reader,
    )


def _public_artifact(
    item: Mapping[str, Any],
    *,
    run_id: str | None,
    artifact_url_prefix: str | None,
) -> dict[str, Any]:
    resource_id = str(item.get("resource_id") or "")
    issue = item.get("issue")
    value: dict[str, Any] = {
        "resource_id": resource_id,
        "media_type": str(item.get("media_type") or "application/octet-stream"),
        "label": str(item.get("label") or item.get("filename") or "Artifact"),
        "filename": str(item.get("filename") or "artifact"),
        "byte_size": int(item.get("byte_size") or 0),
        "digest": str(item.get("digest") or ""),
        "presentation": str(item.get("presentation") or "download"),
        "status": "available" if item.get("status") == "available" else "unavailable",
        "uri": f"dlightrag://answer/{run_id or 'run'}/artifacts/{resource_id}",
        "width": item.get("width"),
        "height": item.get("height"),
        "issue": dict(issue) if isinstance(issue, Mapping) else None,
        "artifact_bindings": dict(item.get("artifact_bindings") or {}),
    }
    if artifact_url_prefix is not None and run_id and value["status"] == "available":
        base = (
            f"{artifact_url_prefix.rstrip('/')}/{quote(run_id, safe='')}/artifacts/"
            f"{quote(resource_id, safe='')}"
        )
        value.update(
            data_url=base,
            download_url=f"{base}?download=1",
            presentation_url=(
                f"{base}/presentation" if value["presentation"] == "markdown" else None
            ),
        )
    else:
        value.update(data_url=None, download_url=None, presentation_url=None)
    return value


def _public_outcome(value: Any) -> dict[str, Any]:
    outcome = value if isinstance(value, Mapping) else {}
    status = outcome.get("status")
    return {
        "status": status if status in {"complete", "partial", "failed"} else "complete",
        "issues": [
            {
                "kind": str(issue.get("kind") or "publication_failed"),
                "description": str(issue.get("description") or "Artifact is unavailable."),
                "resource_id": (
                    str(issue["resource_id"]) if issue.get("resource_id") is not None else None
                ),
            }
            for issue in outcome.get("issues") or ()
            if isinstance(issue, Mapping)
        ],
    }


def _evidence_summary(
    contexts: Mapping[str, Sequence[Mapping[str, Any]]], *, source_count: int
) -> dict[str, int]:
    return {
        "chunks": len(contexts.get("chunks") or ()),
        "entities": len(contexts.get("entities") or ()),
        "relationships": len(contexts.get("relationships") or ()),
        "sources": source_count,
    }


def _image_workspaces(sources: Sequence[SourceReference]) -> dict[str, str]:
    workspaces: dict[str, str] = {}
    for source in sources:
        for chunk in source.chunks or []:
            workspaces.setdefault(chunk.chunk_id, source.workspace)
            workspaces[context_chunk_key(chunk.chunk_id, workspace=source.workspace)] = (
                source.workspace
            )
    return workspaces


def _store_evidence_image(
    image: Mapping[str, Any], *, workspaces: dict[str, str]
) -> dict[str, Any]:
    image_id = str(image.get("id") or "")
    chunk_id = str(image.get("chunk_id") or "")
    return {
        "id": image_id,
        "chunk_id": chunk_id,
        # A run-held image carries the id of the resource that holds its bytes; a corpus image
        # carries the workspace and chunk it came from. Both are stored, because which one is set is
        # exactly what tells a transport which route serves it.
        "resource_id": str(image.get("resource_id") or ""),
        "workspace": workspaces.get(image_id) or workspaces.get(chunk_id) or "",
        "source_ref": str(image.get("source_ref") or ""),
        "label": str(image.get("label") or ""),
    }


def _public_evidence_image(
    image: Mapping[str, Any],
    *,
    image_url_prefix: str = IMAGE_URL_PREFIX,
    run_id: str | None = None,
    run_resource_prefix: str | None = None,
) -> dict[str, Any]:
    """Project one Evidence Image to the address this transport serves its bytes on.

    Two provenances reach here, and they are addressed by two different routes because they are two
    different things. A corpus image is a chunk's visual asset, served under its own workspace and
    chunk, where one route answers both a full size and a thumbnail of it. A Run's held image is a
    Resource like any other the Run holds, served by the run-resource route -- and it asks for no
    thumbnail, because the Run prepared those pixels before it attached them: they are already the
    display-sized copy, so a second derivative would only spend work to redraw bytes the reader
    already has. A transport that publishes no run-resource route (MCP keeps its calls cookie-free)
    leaves both addresses unset rather than inventing one.
    """
    resource_id = str(image.get("resource_id") or "") or None
    if resource_id is not None:
        base = (
            ""
            if run_resource_prefix is None or run_id is None
            else f"{run_resource_prefix.rstrip('/')}/{quote(run_id, safe='')}/resources/"
            f"{quote(resource_id, safe='')}"
        )
        # No separate thumbnail: the Run prepared these pixels before attaching them, so they are
        # already the display-sized copy and a second derivative would redraw what the reader has.
        url, thumbnail_url = base, ""
    else:
        base = (
            f"{image_url_prefix.rstrip('/')}/"
            f"{quote(str(image.get('workspace') or ''), safe='')}/"
            f"{quote(str(image.get('chunk_id') or ''), safe='')}"
        )
        url, thumbnail_url = (f"{base}?size=full", f"{base}?size=thumb") if base else ("", "")
    return {
        "id": str(image.get("id") or ""),
        "chunk_id": str(image.get("chunk_id") or ""),
        # The address is what a client follows; the id is what the projector needed to compose it,
        # and it is dropped here rather than shipped as a second way to say the same thing.
        "source_ref": str(image.get("source_ref") or ""),
        "url": url,
        "thumbnail_url": thumbnail_url,
        "label": str(image.get("label") or ""),
    }


def _artifact_model(value: Mapping[str, Any]) -> AnswerArtifact:
    issue_value = value.get("issue")
    issue = (
        AnswerArtifactIssue(
            kind=str(issue_value.get("kind") or "publication_failed"),
            description=str(issue_value.get("description") or "Artifact is unavailable."),
            resource_id=(
                str(issue_value["resource_id"])
                if issue_value.get("resource_id") is not None
                else None
            ),
        )
        if isinstance(issue_value, Mapping)
        else None
    )
    return AnswerArtifact(
        resource_id=str(value["resource_id"]),
        media_type=str(value["media_type"]),
        label=str(value["label"]),
        filename=str(value["filename"]),
        byte_size=int(value["byte_size"]),
        digest=str(value["digest"]),
        presentation=str(value["presentation"]),
        status=value["status"],
        uri=str(value["uri"]),
        width=int(value["width"]) if value.get("width") is not None else None,
        height=int(value["height"]) if value.get("height") is not None else None,
        data_url=str(value["data_url"]) if value.get("data_url") else None,
        download_url=str(value["download_url"]) if value.get("download_url") else None,
        presentation_url=(
            str(value["presentation_url"]) if value.get("presentation_url") else None
        ),
        issue=issue,
        artifact_bindings=dict(value.get("artifact_bindings") or {}),
    )


def _evidence_model(value: Mapping[str, Any]) -> EvidenceImage:
    return EvidenceImage(
        id=str(value["id"]),
        chunk_id=str(value["chunk_id"]),
        source_ref=str(value["source_ref"]),
        url=str(value["url"]),
        thumbnail_url=str(value["thumbnail_url"]),
        label=str(value["label"]),
        resource_id=(str(value["resource_id"]) if value.get("resource_id") else None),
    )


def _part_models(values: Sequence[Mapping[str, Any]]) -> list[AnswerPart]:
    result: list[AnswerPart] = []
    for value in values:
        result.append(
            AnswerPart(
                type=value["type"],
                text=str(value.get("text") or ""),
                artifact=(
                    _artifact_model(value["artifact"])
                    if isinstance(value.get("artifact"), Mapping)
                    else None
                ),
                evidence_image=(
                    _evidence_model(value["evidence_image"])
                    if isinstance(value.get("evidence_image"), Mapping)
                    else None
                ),
                inline=bool(value.get("inline")),
                target=str(value.get("target") or ""),
                slot=int(value["slot"]) if value.get("slot") is not None else None,
            )
        )
    return result


def _outcome_model(value: Mapping[str, Any]) -> ArtifactOutcome:
    return ArtifactOutcome(
        status=value["status"],
        issues=tuple(
            AnswerArtifactIssue(
                kind=str(issue["kind"]),
                description=str(issue["description"]),
                resource_id=str(issue["resource_id"]) if issue.get("resource_id") else None,
            )
            for issue in value.get("issues") or ()
        ),
    )


__all__ = [
    "AnswerArtifact",
    "AnswerArtifactIssue",
    "AnswerPart",
    "AnswerResult",
    "ArtifactOutcome",
    "EvidenceImage",
    "IMAGE_URL_PREFIX",
    "Reference",
    "answer_parts_from_markdown",
    "project_answer_result",
    "project_artifact_sources",
    "restore_answer_result",
    "store_answer_result",
]
