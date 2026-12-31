# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Validate and settle attached Agent Workspace Artifacts.

Agent paths are request-local input. This module is the only publication boundary
that may read them: structured attachments authorize roots, safe links discover
dependencies and place outputs. Settlement records document-scoped bindings to
stable resource ids without rewriting model-authored Markdown or HTML.

What an attach accepted is what is published. The attach check binds every file of the
attached closure (the root, what it links to and the sources it declares) to the bytes it read,
and settlement refuses a file of that closure that no longer has them.

Validation scans the Agent Workspace and reads and decodes every candidate file,
so an event-loop caller runs ``validate_publication`` and
``prepare_artifact_attachment`` through ``run_artifact_check``, in a small thread
pool of their own. PDF checks take the process PDFium lock for that reason.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import hashlib
import json
import re
import stat
import threading
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import deque
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from urllib.parse import unquote

from defusedxml import ElementTree as DefusedElementTree
from PIL import Image

from dlightrag.engine.agent.environment.confined_fs import (
    ConfinedSpecialEntryError,
    parse_relative_parts,
    read_confined_file,
    stat_confined,
    walk_confined_files,
)
from dlightrag.engine.agent.environment.errors import PathRejected
from dlightrag.engine.agent.run.protected_files import (
    IMAGE_MEDIA,
    OOXML_MEDIA_BY_SUFFIX,
    VIDEO_MEDIA,
    ProtectedFileError,
    inspect_container,
    refuse_digest,
    refuse_reproduction,
)
from dlightrag.engine.agent.run.published_artifacts import PublicationLimits, artifact_resource_id
from dlightrag.engine.agent.run.resources.visual import ResourceViewError, pdf_page_count
from dlightrag.engine.agent.skill_protection import ProtectedTextIndex
from dlightrag.engine.evidence.citations.contracts import SourceReference
from dlightrag.engine.evidence.citations.finalization import finalize_answer
from dlightrag.engine.evidence.citations.projection import link_public_citations
from dlightrag.engine.evidence.citations.reference import (
    Reference,
    classify_target,
    html_references,
    inline_references,
    markdown_references,
)
from dlightrag.engine.evidence.citations.syntax import citation_markdown
from dlightrag.engine.evidence.model import EvidenceItem
from dlightrag.engine.sources import DeclaredSource

PresentationCapability = Literal["image", "video", "markdown", "html", "pdf", "text", "download"]
ArtifactIssueKind = Literal[
    "invalid_reference",
    "missing_file",
    "unsafe_file",
    "media_mismatch",
    "file_too_large",
    "answer_too_large",
    "too_many_artifacts",
    "image_too_large",
    "active_preview_too_large",
    "reference_cycle",
    "stale_attachment",
    "unattached_reference",
    "protected_content",
]

_HTML_LOADING_TAGS = frozenset({"script", "img", "audio", "video", "source", "iframe"})
# A url() that is not a data:, blob: or same-document (#id) reference, or an @import that is not
# data:. The whitespace is possessive so that giving it back cannot hide a data: or # behind it.
_CSS_EXTERNAL = re.compile(
    r"url\(\s*+(?![\"']?(?:data:|blob:|#))[^)]+\)|@import\s+(?!url\(\s*[\"']?data:)",
    re.IGNORECASE,
)
_SVG_RASTER_DATA_URL = re.compile(r"^data:image/(?:gif|jpeg|png|webp)(?:;[^,]*)?,", re.IGNORECASE)
_MEDIA_BY_EXTENSION: dict[str, tuple[str, PresentationCapability]] = {
    ".md": ("text/markdown", "markdown"),
    ".html": ("text/html", "html"),
    ".htm": ("text/html", "html"),
    ".xhtml": ("text/html", "html"),
    ".xht": ("text/html", "html"),
    ".pdf": ("application/pdf", "pdf"),
    # Video is presented by a native ``<video>`` element, never by a container
    # parser: the browser owns decoding, so the extension only has to name the
    # container the bytes actually are (see ``_identify_media_type``).
    ".mp4": ("video/mp4", "video"),
    ".m4v": ("video/mp4", "video"),
    ".mov": ("video/quicktime", "video"),
    ".webm": ("video/webm", "video"),
    ".png": ("image/png", "image"),
    ".jpg": ("image/jpeg", "image"),
    ".jpeg": ("image/jpeg", "image"),
    ".webp": ("image/webp", "image"),
    ".gif": ("image/gif", "image"),
    ".svg": ("image/svg+xml", "image"),
    ".csv": ("text/csv", "text"),
    ".json": ("application/json", "text"),
    ".txt": ("text/plain", "text"),
    ".js": ("text/javascript", "download"),
    ".mjs": ("text/javascript", "download"),
    **{suffix: (media, "download") for suffix, media in OOXML_MEDIA_BY_SUFFIX.items()},
    ".doc": ("application/msword", "download"),
    ".xls": ("application/vnd.ms-excel", "download"),
    ".ppt": ("application/vnd.ms-powerpoint", "download"),
    ".zip": ("application/zip", "download"),
}
# Content identification for video containers. The instance carries a model, so
# it is built once per process and only when a video Artifact is actually
# validated.
_media_identifier: Any = None
_MEDIA_IDENTIFIER_LOCK = threading.Lock()
#: The media types whose text links other Artifacts into a closure.
_LINKING_MEDIA = frozenset({"text/markdown", "text/html"})
_ANSWER_MARKDOWN = citation_markdown()
# A check can hold its thread through a whole Workspace scan, so checks queue
# on a pool of their own rather than take the event loop's default executor
# from short work such as DNS lookups and embedding request planning.
_CHECK_THREADS = 4
_CHECK_POOL = ThreadPoolExecutor(max_workers=_CHECK_THREADS, thread_name_prefix="artifact-check")


async def run_artifact_check[**P, T](
    check: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
) -> T:
    """Run one publication or attachment check in the bounded check pool."""
    context = contextvars.copy_context()
    return await asyncio.get_running_loop().run_in_executor(
        _CHECK_POOL, functools.partial(context.run, check, *args, **kwargs)
    )


def _identify_media_type(content: bytes) -> str:
    """Return the media type the bytes themselves look like.

    Video has no standard-library container parser and this deployment ships no
    ffmpeg, so identification is delegated to magika, which already arrives with
    the binary converter dependency. That is a weaker guarantee than the
    structural checks published images, Office documents, and PDFs pass: a
    truncated container whose header is still recognizable is admitted, and a
    viewer of bytes the browser cannot decode sees the element's own error path
    rather than a publication issue. Recorded in
    ``docs/adr/0016-one-run-resource-read-surface.md``.
    """
    global _media_identifier
    with _MEDIA_IDENTIFIER_LOCK:
        if _media_identifier is None:
            from dlightrag.engine.documents.converters import disable_model_telemetry

            disable_model_telemetry()
            import magika

            _media_identifier = magika.Magika()
    identified = _media_identifier.identify_bytes(content).output.mime_type
    return str(identified)


class PublicationScanError(ValueError):
    """The Artifact root contains a linked, special, or unreadable entry."""


@dataclass(frozen=True, slots=True)
class ArtifactIssue:
    kind: ArtifactIssueKind
    description: str
    resource_id: str | None = None

    def as_dict(self) -> dict[str, str]:
        value = {"kind": self.kind, "description": self.description}
        if self.resource_id:
            value["resource_id"] = self.resource_id
        return value


def _empty_str_map() -> dict[str, str]:
    return {}


def _empty_sources_map() -> dict[str, Sequence[SourceReference]]:
    return {}


def _empty_declared_sources_map() -> dict[str, tuple[DeclaredSource, ...]]:
    return {}


@dataclass(frozen=True, slots=True)
class ArtifactAttachment:
    """One durable root attachment authorized for terminal publication."""

    relative_path: str
    label: str
    content_digest: str
    size_bytes: int
    presentation: PresentationCapability
    #: The files the root was built from, as Artifact-root-relative paths. They are published
    #: with the root and never placed in the Answer: a generated deliverable that cannot link
    #: to what produced it would otherwise reach a later turn with nothing that rebuilds it.
    sources: tuple[str, ...] = ()
    #: The digest of every file of the closure the attach check accepted, by Artifact-root-relative
    #: path: the root, what it links to and its sources. An attachment read back from its durable
    #: row has none; the Run's events hold them (``validate_publication``'s ``accepted``).
    files: Mapping[str, str] = field(default_factory=_empty_str_map)


@dataclass(frozen=True, slots=True)
class StagedArtifact:
    """One validated attached root or dependency ready for publication."""

    relative_path: str
    media_type: str
    size_bytes: int
    resource_id: str = ""
    filename: str = ""
    digest: str = ""
    source_digest: str = ""
    source_size_bytes: int = 0
    presentation: PresentationCapability = "download"
    width: int | None = None
    height: int | None = None
    content: bytes = b""
    artifact_bindings: Mapping[str, str] = field(default_factory=_empty_str_map)

    def descriptor(self, *, label: str = "") -> dict[str, object]:
        value: dict[str, object] = {
            "resource_id": self.resource_id,
            "media_type": self.media_type,
            "label": label or self.filename,
            "filename": self.filename,
            "byte_size": self.size_bytes,
            "digest": self.digest,
            "presentation": self.presentation,
            "status": "available",
            "artifact_bindings": dict(self.artifact_bindings),
        }
        if self.width is not None and self.height is not None:
            value["width"] = self.width
            value["height"] = self.height
        return value


@dataclass(frozen=True, slots=True)
class PublicationPlan:
    answer: str
    artifact_bindings: Mapping[str, str] = field(default_factory=_empty_str_map)
    artifacts: tuple[StagedArtifact, ...] = ()
    descriptors: tuple[Mapping[str, object], ...] = ()
    issues: tuple[ArtifactIssue, ...] = ()
    artifact_sources: Mapping[str, Sequence[SourceReference]] = field(
        default_factory=_empty_sources_map
    )
    #: What each attached root was built from, by the root's resource id: the declared source's
    #: path and its resource id. Recorded on the published product, so reopening it returns the
    #: files that produce it again rather than only the bytes it received (ADR 0038).
    sources_by_root: Mapping[str, tuple[DeclaredSource, ...]] = field(
        default_factory=_empty_declared_sources_map
    )
    #: Sources that could not be published. The delivery never mentions a source, so these are
    #: no issue of the Answer's: its Artifacts and outcome are what they are without them.
    withheld: tuple[ArtifactIssue, ...] = ()
    #: The resource ids of every file settlement refused, delivered or carried.
    refused: frozenset[str] = frozenset()

    @property
    def outcome(self) -> dict[str, object]:
        if not self.issues:
            status = "complete"
        elif self.artifacts:
            status = "partial"
        else:
            status = "failed"
        return {"status": status, "issues": [issue.as_dict() for issue in self.issues]}

    def correction_feedback(self) -> str:
        lines = [
            "Artifact publication validation failed. This is the one correction pass.",
            "Repair each root Artifact, then call attach_artifact after its final modification before returning the complete final answer again.",
            "Artifact links only place successfully attached roots or their validated dependencies; attach_artifact returns the canonical link.",
            "Apply the same inline Citation Contract to evidence-backed factual claims; citations are validated independently for each Markdown Artifact.",
        ]
        lines.extend(
            f"- {issue.kind}: {issue.description}" for issue in (*self.issues, *self.withheld)
        )
        return "\n".join(lines)


def is_substantive_text(text: str) -> bool:
    """True when visible content remains after actual Artifact affordances."""
    punctuation = " \t\r\n.,;:!?，。；：！？"
    for block in _ANSWER_MARKDOWN.parse(text):
        if block.type in {"fence", "code_block", "html_block"}:
            if block.content.strip(punctuation):
                return True
        if block.type != "inline":
            continue
        children = block.children or ()
        excluded: set[int] = set()
        for reference in inline_references(children):
            if classify_target(reference.target, image=reference.image) == "artifact":
                excluded.update(range(reference.start, reference.end))
        for index, token in enumerate(children):
            if index not in excluded and (
                token.type == "image" or token.content.strip(punctuation)
            ):
                return True
    return False


def is_empty_answer(*, answer: str, has_artifacts: bool) -> bool:
    """Fail only when neither visible text nor an available Artifact exists."""
    return not has_artifacts and not is_substantive_text(answer)


def prepare_artifact_attachment(
    artifacts_root: Path,
    *,
    path: str,
    label: str = "",
    sources: Sequence[str] = (),
    limits: PublicationLimits | None = None,
    protected_digests: Collection[str] = frozenset(),
    protected_index: Callable[[], ProtectedTextIndex] | None = None,
    protected_text_exempt_digests: Collection[str] = (),
) -> ArtifactAttachment:
    """Validate one model-selected root and the files it declares, and bind its closure's digests.

    What the root declares is published with it, so it is checked against the same budget the
    closure is: a kit that cannot fit is refused here, where its author is, rather than left
    behind at settlement where the product would ship without it.

    ``protected_index`` is asked for the process's content fingerprints only when a file is
    actually read: a caller that never publishes never builds the index.
    ``protected_text_exempt_digests`` holds the SHA-256 hex digests of bytes that already passed
    a built-in Skill's sealed gate (``verdict.sealed is True``). Only those exact attested bytes
    — directly or as a direct member of a ``.zip`` archive — skip reader-prose scanning; the
    exact-byte digest gate still protects them, and every unattested file, non-zip container
    (``.tar``, ``.docx``, ``.xlsx``, ``.pptx``), and nested archive member stays text-scanned.
    """
    limits = limits or PublicationLimits()
    try:
        relative = _normalize_reference(path, parent=None)
    except ValueError as exc:
        raise ArtifactValidationError(
            "invalid_reference", "Artifact path must be relative to the Artifact root."
        ) from exc
    try:
        files = _inventory(artifacts_root, limits=limits)
    except PublicationScanError as exc:
        raise ArtifactValidationError("unsafe_file", _safe_issue_text(str(exc))) from exc
    target = files.get(relative)
    if target is None:
        raise ArtifactValidationError(
            "missing_file", f"Artifact {Path(relative).name or 'file'} is missing."
        )
    staged = _validate_file(
        relative,
        artifacts_root,
        limits=limits,
        protected_digests=protected_digests,
        protected_index=protected_index,
        protected_text_exempt_digests=protected_text_exempt_digests,
    )
    normalized_sources: list[str] = []
    accepted = {relative: staged.source_digest}
    total_bytes = staged.size_bytes
    for source in sources:
        try:
            normalized = _normalize_reference(source, parent=None)
        except ValueError as exc:
            raise ArtifactValidationError(
                "invalid_reference", "An Artifact source must be relative to the Artifact root."
            ) from exc
        if normalized == relative:
            raise ArtifactValidationError(
                "invalid_reference", f"Artifact {staged.filename} cannot be its own source."
            )
        if normalized in normalized_sources:
            continue
        if len(normalized_sources) + 1 >= limits.max_artifacts:
            raise ArtifactValidationError(
                "too_many_artifacts",
                f"At most {limits.max_artifacts - 1} sources publish with one Artifact, which "
                f"shares the {limits.max_artifacts}-file publication budget.",
            )
        source_path = files.get(normalized)
        if source_path is None:
            raise ArtifactValidationError(
                "missing_file",
                f"Artifact source {Path(normalized).name or 'file'} is missing from the "
                "Artifact root.",
            )
        staged_source = _validate_file(
            normalized,
            artifacts_root,
            limits=limits,
            protected_digests=protected_digests,
            protected_index=protected_index,
            protected_text_exempt_digests=protected_text_exempt_digests,
        )
        if total_bytes + staged_source.size_bytes > limits.max_total_bytes:
            raise ArtifactValidationError(
                "answer_too_large",
                f"{staged.filename} and the {len(normalized_sources) + 1} file(s) declared with "
                f"it exceed the {limits.max_total_bytes}-byte publication budget.",
            )
        total_bytes += staged_source.size_bytes
        normalized_sources.append(normalized)
        accepted[normalized] = staged_source.source_digest
    _bind_closure(
        artifacts_root,
        (relative, *normalized_sources),
        inventory=files,
        accepted=accepted,
        limits=limits,
    )
    normalized_label = " ".join(label.split())[:200]
    return ArtifactAttachment(
        relative_path=relative,
        label=normalized_label or staged.filename,
        content_digest=staged.source_digest,
        size_bytes=staged.source_size_bytes,
        presentation=staged.presentation,
        sources=tuple(normalized_sources),
        files=accepted,
    )


def _bind_closure(
    artifacts_root: Path,
    declared: Sequence[str],
    *,
    inventory: Mapping[str, Path],
    accepted: dict[str, str],
    limits: PublicationLimits,
) -> None:
    """Add to ``accepted`` the digest of every file linked from ``declared``, at any depth.

    It follows the links settlement follows, so what ships is what was bound. A linked file
    that is missing, unreadable or over the per-file limit is not bound, and so cannot publish.
    """
    paths_by_id = {artifact_resource_id(path): path for path in inventory}
    pending = deque(declared)
    seen: set[str] = set()
    while pending:
        relative = pending.popleft()
        if relative in seen or relative not in inventory:
            continue
        seen.add(relative)
        try:
            data, _st = read_confined_file(
                artifacts_root,
                parse_relative_parts(relative),
                max_bytes=limits.max_file_bytes,
            )
        except OSError, PathRejected:
            continue
        if len(data) > limits.max_file_bytes:
            continue
        accepted.setdefault(relative, hashlib.sha256(data).hexdigest())
        media_type, _capability = _declared_media(relative)
        if media_type not in _LINKING_MEDIA:
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        for reference in _references(text, html=media_type == "text/html"):
            if classify_target(reference.target, image=reference.image) != "artifact":
                continue
            try:
                child = _reference_path(reference.target, parent=relative, paths_by_id=paths_by_id)
            except ValueError:
                continue
            pending.append(child)


def _references(text: str, *, html: bool) -> Iterable[Reference]:
    return html_references(text) if html else markdown_references(text)


def _declared_media(relative: str) -> tuple[str, PresentationCapability]:
    suffix = PurePosixPath(relative).suffix.casefold()
    return _MEDIA_BY_EXTENSION.get(suffix, ("application/octet-stream", "download"))


def is_html_path(relative: str) -> bool:
    """Whether ``relative`` names an HTML Artifact under this module's single extension table."""
    return _declared_media(relative)[1] == "html"


@dataclass(slots=True)
class _NormalizedAttachments:
    roots: list[str]
    attached: dict[str, ArtifactAttachment]
    declared_sources: dict[str, tuple[str, ...]]
    withheld: list[ArtifactIssue]
    invalid_references: dict[tuple[str | None, str], tuple[str, ArtifactIssue]]
    bound: dict[str, str]


def _normalize_attachments(
    attachments: Sequence[ArtifactAttachment],
    accepted: Mapping[str, str] | None,
) -> _NormalizedAttachments:
    roots: list[str] = []
    attached: dict[str, ArtifactAttachment] = {}
    declared_sources: dict[str, tuple[str, ...]] = {}
    withheld: list[ArtifactIssue] = []
    invalid_references: dict[tuple[str | None, str], tuple[str, ArtifactIssue]] = {}
    for attachment in attachments:
        try:
            relative = _normalize_reference(attachment.relative_path, parent=None)
        except ValueError:
            invalid_references.setdefault(
                (None, attachment.relative_path),
                (
                    attachment.label,
                    ArtifactIssue("invalid_reference", "An attached Artifact path is not safe."),
                ),
            )
            continue
        sources: list[str] = []
        for source in attachment.sources:
            try:
                normalized = _normalize_reference(source, parent=None)
            except ValueError:
                withheld.append(
                    ArtifactIssue(
                        "invalid_reference",
                        "A declared Artifact source is not a safe relative path.",
                    )
                )
                continue
            if normalized == relative:
                withheld.append(
                    ArtifactIssue(
                        "invalid_reference", f"Artifact {relative} cannot be its own source."
                    )
                )
                continue
            if normalized not in sources:
                sources.append(normalized)
        if sources:
            declared_sources[relative] = tuple(sources)
        if relative in attached:
            roots.remove(relative)
        roots.append(relative)
        attached[relative] = attachment

    bound = dict(accepted or {})
    for attachment in attachments:
        bound.update(
            {artifact_resource_id(path): digest for path, digest in attachment.files.items()}
        )
    bound.update(
        {artifact_resource_id(path): item.content_digest for path, item in attached.items()}
    )
    return _NormalizedAttachments(
        roots=roots,
        attached=attached,
        declared_sources=declared_sources,
        withheld=withheld,
        invalid_references=invalid_references,
        bound=bound,
    )


def _ensure_root_affordances(
    answer: str,
    roots: Sequence[str],
    attached: Mapping[str, ArtifactAttachment],
    paths_by_id: Mapping[str, str],
) -> str:
    placed: set[str] = set()
    for reference in markdown_references(answer):
        if classify_target(reference.target, image=reference.image) != "artifact":
            continue
        try:
            placed.add(_reference_path(reference.target, parent=None, paths_by_id=paths_by_id))
        except ValueError:
            continue
    omitted = [attached[path] for path in roots if path not in placed]
    return _append_artifact_affordances(answer, omitted) if omitted else answer


def _plan_scan_failure(
    answer: str,
    exc: PublicationScanError,
    *,
    withheld: Sequence[ArtifactIssue],
    bound: Mapping[str, str],
) -> PublicationPlan:
    issue = ArtifactIssue("unsafe_file", _safe_issue_text(str(exc)))
    bindings: dict[str, str] = {}
    descriptors: list[Mapping[str, object]] = []
    for reference in markdown_references(answer):
        if (
            classify_target(reference.target, image=reference.image)
            not in {"artifact", "unsupported"}
            or reference.target in bindings
        ):
            continue
        resource_id = _invalid_reference_id(reference.target, parent=None)
        bindings[reference.target] = resource_id
        descriptors.append(_unavailable_descriptor(resource_id, reference.label, issue))
    return PublicationPlan(
        answer=answer,
        artifact_bindings=bindings,
        descriptors=tuple(descriptors),
        issues=(issue,),
        withheld=tuple(withheld),
        refused=frozenset(bound),
    )


def _collect_references(
    text: str,
    *,
    parent: str | None,
    html: bool,
    paths_by_id: Mapping[str, str],
    reference_paths: dict[str | None, dict[str, str]],
    labels: dict[str, str],
    referenced: set[str],
    invalid_references: dict[tuple[str | None, str], tuple[str, ArtifactIssue]],
) -> list[str]:
    children: list[str] = []
    targets = reference_paths.setdefault(parent, {})
    for reference in _references(text, html=html):
        kind = classify_target(reference.target, image=reference.image)
        if kind == "unsupported" and not html:
            invalid_references.setdefault(
                (parent, reference.target),
                (
                    reference.label,
                    ArtifactIssue(
                        "invalid_reference",
                        f"Link {reference.target!r} cannot be opened by the user. "
                        "Use an external HTTP(S) link, or call attach_artifact for the "
                        "completed file and use its returned artifact: URI.",
                    ),
                ),
            )
            continue
        if kind != "artifact":
            continue
        try:
            relative = _reference_path(reference.target, parent=parent, paths_by_id=paths_by_id)
        except ValueError:
            invalid_references.setdefault(
                (parent, reference.target),
                (
                    reference.label,
                    ArtifactIssue(
                        "invalid_reference",
                        "An Artifact reference is not a safe relative path.",
                    ),
                ),
            )
            continue
        targets[reference.target] = relative
        labels.setdefault(relative, reference.label)
        if relative not in children:
            children.append(relative)
    referenced.update(children)
    return children


@dataclass(slots=True)
class _DiscoveredClosure:
    candidates: dict[str, StagedArtifact]
    graph: dict[str, list[str]]
    issues_by_path: dict[str, ArtifactIssue]
    artifact_sources: dict[str, list[SourceReference]]


def _discover_closure(
    artifacts_root: Path,
    *,
    roots: Sequence[str],
    files: Mapping[str, Path],
    declared_sources: Mapping[str, tuple[str, ...]],
    bound: Mapping[str, str],
    limits: PublicationLimits,
    evidence: Sequence[EvidenceItem],
    protected_digests: Collection[str],
    protected_index: Callable[[], ProtectedTextIndex] | None,
    protected_text_exempt_digests: Collection[str],
    protected_text_exempt_names: Collection[str],
    paths_by_id: Mapping[str, str],
    reference_paths: dict[str | None, dict[str, str]],
    labels: dict[str, str],
    referenced: set[str],
    invalid_references: dict[tuple[str | None, str], tuple[str, ArtifactIssue]],
) -> _DiscoveredClosure:
    discovery: deque[str] = deque(roots)
    candidates: dict[str, StagedArtifact] = {}
    graph: dict[str, list[str]] = {}
    issues_by_path: dict[str, ArtifactIssue] = {}
    artifact_sources: dict[str, list[SourceReference]] = {}
    while discovery:
        relative = discovery.popleft()
        if relative in candidates or relative in issues_by_path:
            continue
        if relative not in files:
            issues_by_path[relative] = ArtifactIssue(
                "missing_file", f"Referenced Artifact {Path(relative).name or 'file'} is missing."
            )
            continue
        expected_digest = bound.get(artifact_resource_id(relative))
        try:
            staged = _validate_file(
                relative,
                artifacts_root,
                limits=limits,
                protected_digests=protected_digests,
                protected_index=protected_index,
                protected_text_exempt_digests=protected_text_exempt_digests,
                bound_digest=expected_digest,
                bound_exempt_names=protected_text_exempt_names,
            )
        except ArtifactValidationError as exc:
            issues_by_path[relative] = ArtifactIssue(exc.kind, exc.description)
            continue
        if expected_digest != staged.source_digest:
            issues_by_path[relative] = ArtifactIssue(
                "stale_attachment",
                f"Artifact {staged.filename} changed after it was attached; "
                "attach the root that ships it again.",
            )
            continue
        if staged.media_type == "text/markdown":
            try:
                original = staged.content.decode("utf-8")
                cleaned = finalize_answer(original, evidence)
                prepared = link_public_citations(cleaned.answer, cleaned.sources)
                content = prepared.encode("utf-8")
                if len(content) > limits.max_file_bytes:
                    raise ArtifactValidationError(
                        "file_too_large",
                        f"Artifact {staged.filename} exceeds {limits.max_file_bytes} bytes after citation preparation.",
                    )
            except ArtifactValidationError as exc:
                issues_by_path[relative] = ArtifactIssue(exc.kind, exc.description)
                continue
            artifact_sources[staged.resource_id] = list(cleaned.sources)
            staged = replace(
                staged,
                content=content,
                size_bytes=len(content),
                digest=hashlib.sha256(content).hexdigest(),
            )
        candidates[relative] = staged
        children: list[str] = []
        if staged.media_type in _LINKING_MEDIA:
            children = _collect_references(
                staged.content.decode("utf-8"),
                parent=relative,
                html=staged.media_type == "text/html",
                paths_by_id=paths_by_id,
                reference_paths=reference_paths,
                labels=labels,
                referenced=referenced,
                invalid_references=invalid_references,
            )
        # The files this root was built from enter its closure as if it had linked them: a
        # workbook or a Word file cannot link, so the author declares them instead. They are
        # validated, admitted and published exactly like a linked dependency (ADR 0038).
        for source in declared_sources.get(relative, ()):
            if source not in children:
                children.append(source)
        if children:
            graph[relative] = children
            discovery.extend(children)
    for relative in _cycle_nodes(graph):
        issues_by_path[relative] = ArtifactIssue(
            "reference_cycle", "Artifact references must not contain a cycle."
        )
    return _DiscoveredClosure(
        candidates=candidates,
        graph=graph,
        issues_by_path=issues_by_path,
        artifact_sources=artifact_sources,
    )


def _admit_closure(
    roots: Sequence[str],
    *,
    candidates: Mapping[str, StagedArtifact],
    graph: Mapping[str, Sequence[str]],
    issues_by_path: dict[str, ArtifactIssue],
    limits: PublicationLimits,
) -> dict[str, StagedArtifact]:
    admitted: dict[str, StagedArtifact] = {}
    pending = deque(roots)
    total = 0
    while pending:
        relative = pending.popleft()
        if relative in admitted or relative in issues_by_path:
            continue
        staged = candidates.get(relative)
        if staged is None:
            continue
        if len(admitted) >= limits.max_artifacts:
            issues_by_path[relative] = ArtifactIssue(
                "too_many_artifacts", f"At most {limits.max_artifacts} Artifacts may be published."
            )
            continue
        if total + staged.size_bytes > limits.max_total_bytes:
            issues_by_path[relative] = ArtifactIssue(
                "answer_too_large",
                f"Published Artifacts may total at most {limits.max_total_bytes} bytes.",
            )
            continue
        admitted[relative] = staged
        total += staged.size_bytes
        pending.extend(graph.get(relative, ()))
    return admitted


def validate_publication(
    artifacts_root: Path,
    *,
    answer: str,
    attachments: Sequence[ArtifactAttachment] = (),
    accepted: Mapping[str, str] | None = None,
    limits: PublicationLimits | None = None,
    evidence: Sequence[EvidenceItem] = (),
    protected_digests: Collection[str] = frozenset(),
    protected_index: Callable[[], ProtectedTextIndex] | None = None,
    protected_text_exempt_digests: Collection[str] = (),
    protected_text_exempt_names: Collection[str] = (),
) -> PublicationPlan:
    """Authorize roots, validate their closure, and bind actual document references.

    Each document keeps its own target-to-resource map and original source. Links
    place structured attachments or their dependencies; they cannot authorize an
    unattached root. Invalid targets bind to an unavailable descriptor in place.

    ``accepted`` is the digest the Run's attach checks accepted for each file, by resource id,
    beside what ``attachments`` carry; a file of the closure whose bytes are not those is refused.

    ``protected_digests`` names the Skill documents no Run may publish, so a root and
    every dependency it pulls in are refused the same way (ADR 0046). ``protected_index``
    adds the content gate beside it: a text deliverable that reproduces a protected
    document's own words is refused even though its bytes are the Run's own.
    ``protected_text_exempt_digests`` names the exact SHA-256 digests of attested sealed
    artifacts; ``protected_text_exempt_names`` is honored only for files already attested and
    bound in ``accepted`` (direct file or direct ``.zip`` member, never ``.tar``/Office/nested
    containers).
    """
    limits = limits or PublicationLimits()
    norm = _normalize_attachments(attachments, accepted)
    paths_by_id = {artifact_resource_id(path): path for path in norm.roots}
    answer = _ensure_root_affordances(answer, norm.roots, norm.attached, paths_by_id)
    try:
        files = _inventory(artifacts_root, limits=limits)
    except PublicationScanError as exc:
        return _plan_scan_failure(answer, exc, withheld=norm.withheld, bound=norm.bound)

    paths_by_id.update({artifact_resource_id(path): path for path in files})
    labels = {path: attachment.label for path, attachment in norm.attached.items()}
    reference_paths: dict[str | None, dict[str, str]] = {}
    referenced: set[str] = set(norm.roots)
    _collect_references(
        answer,
        parent=None,
        html=False,
        paths_by_id=paths_by_id,
        reference_paths=reference_paths,
        labels=labels,
        referenced=referenced,
        invalid_references=norm.invalid_references,
    )
    discovered = _discover_closure(
        artifacts_root,
        roots=norm.roots,
        files=files,
        declared_sources=norm.declared_sources,
        bound=norm.bound,
        limits=limits,
        evidence=evidence,
        protected_digests=protected_digests,
        protected_index=protected_index,
        protected_text_exempt_digests=protected_text_exempt_digests,
        protected_text_exempt_names=protected_text_exempt_names,
        paths_by_id=paths_by_id,
        reference_paths=reference_paths,
        labels=labels,
        referenced=referenced,
        invalid_references=norm.invalid_references,
    )
    admitted = _admit_closure(
        norm.roots,
        candidates=discovered.candidates,
        graph=discovered.graph,
        issues_by_path=discovered.issues_by_path,
        limits=limits,
    )
    return _assemble_plan(
        answer=answer,
        admitted=admitted,
        issues_by_path=discovered.issues_by_path,
        artifact_sources=discovered.artifact_sources,
        declared_sources=norm.declared_sources,
        withheld=norm.withheld,
        invalid_references=norm.invalid_references,
        reference_paths=reference_paths,
        referenced=referenced,
        labels=labels,
    )


def _assemble_plan(
    *,
    answer: str,
    admitted: Mapping[str, StagedArtifact],
    issues_by_path: dict[str, ArtifactIssue],
    artifact_sources: Mapping[str, Sequence[SourceReference]],
    declared_sources: Mapping[str, tuple[str, ...]],
    withheld: list[ArtifactIssue],
    invalid_references: Mapping[tuple[str | None, str], tuple[str, ArtifactIssue]],
    reference_paths: Mapping[str | None, Mapping[str, str]],
    referenced: set[str],
    labels: Mapping[str, str],
) -> PublicationPlan:
    # Every visible reference needs a disposition, including a dependency whose
    # root was rejected before the dependency could enter the admitted closure.
    visible_scopes: set[str | None] = {None, *admitted}
    for parent, targets in reference_paths.items():
        if parent not in visible_scopes:
            continue
        for relative in targets.values():
            if relative not in admitted and relative not in issues_by_path:
                issues_by_path[relative] = ArtifactIssue(
                    "unattached_reference",
                    f"Artifact {Path(relative).name or 'file'} is not in the published attachment closure.",
                )

    visible_invalid = {
        key: value for key, value in invalid_references.items() if key[0] in visible_scopes
    }
    resource_ids = {relative: item.resource_id for relative, item in admitted.items()}
    resource_ids.update({relative: _unavailable_id(relative) for relative in issues_by_path})
    bindings_by_scope: dict[str | None, dict[str, str]] = {
        parent: {
            target: resource_ids[path] for target, path in targets.items() if path in resource_ids
        }
        for parent, targets in reference_paths.items()
        if parent in visible_scopes
    }
    for parent, target in visible_invalid:
        bindings_by_scope.setdefault(parent, {})[target] = _invalid_reference_id(
            target, parent=parent
        )

    settled_artifacts = tuple(
        replace(item, artifact_bindings=bindings_by_scope.get(relative, {}))
        for relative, item in admitted.items()
    )
    # A source is carried, not delivered: nothing in the report points at it, so listing it
    # would hand the reader a file the deliverable never mentions. One that the delivery does
    # reference as well is a dependency like any other and stays listed.
    carried_only = {
        source for sources in declared_sources.values() for source in sources
    } - referenced
    descriptors: list[Mapping[str, object]] = [
        item.descriptor(label=labels.get(item.relative_path, ""))
        for item in settled_artifacts
        if item.relative_path not in carried_only
    ]
    issues: list[ArtifactIssue] = []
    for relative, issue in issues_by_path.items():
        if relative in carried_only:
            withheld.append(issue)
            continue
        resource_id = resource_ids[relative]
        issue = replace(issue, resource_id=resource_id)
        issues.append(issue)
        descriptors.append(
            _unavailable_descriptor(
                resource_id,
                labels.get(relative) or Path(relative).name,
                issue,
                filename=_safe_filename(relative),
            )
        )
    for (parent, target), (label, issue) in visible_invalid.items():
        resource_id = bindings_by_scope[parent][target]
        issue = replace(issue, resource_id=resource_id)
        issues.append(issue)
        descriptors.append(_unavailable_descriptor(resource_id, label, issue))

    return PublicationPlan(
        answer=answer,
        artifact_bindings=bindings_by_scope.get(None, {}),
        artifacts=settled_artifacts,
        descriptors=tuple(descriptors),
        issues=tuple(_dedupe_issues(issues)),
        withheld=tuple(_dedupe_issues(withheld)),
        refused=frozenset(artifact_resource_id(path) for path in issues_by_path),
        artifact_sources={
            item.resource_id: artifact_sources[item.resource_id]
            for item in settled_artifacts
            if item.resource_id in artifact_sources
        },
        sources_by_root={
            resource_ids[root]: tuple(
                DeclaredSource(path=source, resource_id=resource_ids[source])
                for source in sources
                # Only what was actually admitted: a source the closure refused keeps its own
                # issue, and recording it here would point the product at bytes nobody holds.
                if source in admitted and root in admitted
            )
            for root, sources in declared_sources.items()
            if root in admitted
        },
    )


@dataclass(frozen=True, slots=True)
class ArtifactValidationError(ValueError):
    kind: ArtifactIssueKind
    description: str


def _inventory(root: Path, *, limits: PublicationLimits) -> dict[str, Path]:
    try:
        root_st = stat_confined(root.parent, (root.name,))
    except (PathRejected, OSError) as exc:
        raise PublicationScanError("Artifact root must be a real directory") from exc
    if root_st is None:
        return {}
    if stat.S_ISLNK(root_st.st_mode) or not stat.S_ISDIR(root_st.st_mode):
        raise PublicationScanError("Artifact root must be a real directory")
    workspace_bytes = 0
    files: dict[str, Path] = {}
    workspace = root.parent
    artifacts_prefix = f"{root.name}/"
    try:
        for entry in walk_confined_files(workspace, strict=True, read_data=False):
            workspace_bytes += entry.size
            if entry.relative_path.startswith(artifacts_prefix):
                rel = entry.relative_path[len(artifacts_prefix) :]
                files[rel] = root / rel
    except ConfinedSpecialEntryError as exc:
        raise PublicationScanError("Artifact root contains a symlink or special file") from exc
    except OSError as exc:
        raise PublicationScanError("Artifact root contains an unreadable entry") from exc
    if workspace_bytes > limits.workspace_max_bytes:
        raise PublicationScanError(
            f"Agent Workspace exceeds the {limits.workspace_max_bytes}-byte working-set limit"
        )
    return files


class _ExternalLoads(HTMLParser):
    """Find what an HTML document loads from outside its own file.

    Markup and CSS can name a resource, and CSS can sit in a style element or in any attribute:
    an SVG presentation attribute such as ``clip-path`` or ``filter`` takes a ``url()``. A script's
    source is code, so a bundled library that mentions ``toDataURL(`` or builds an ``<img src=``
    string loads nothing.
    """

    def __init__(self) -> None:
        super().__init__()
        self.loads_external = False
        self.css: list[str] = []
        self._in_style = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values: dict[str, str] = {}
        for name, value in attrs:
            values.setdefault(name, value or "")  # a browser keeps the first copy of an attribute
        source = values.get("src")
        if (
            tag in _HTML_LOADING_TAGS
            and source is not None
            and not source.lower().startswith(("data:", "blob:", "artifact:"))
        ):
            self.loads_external = True
        href = values.get("href")
        if (
            tag == "link"
            and "stylesheet" in values.get("rel", "").lower()
            and href is not None
            and not href.lower().startswith("data:")
        ):
            self.loads_external = True
        self.css.extend(values.values())
        self._in_style = tag == "style"

    def handle_endtag(self, tag: str) -> None:
        if tag == "style":
            self._in_style = False

    def handle_data(self, data: str) -> None:
        if self._in_style:
            self.css.append(data)


def _loads_externally(text: str) -> bool:
    scan = _ExternalLoads()
    scan.feed(text)
    scan.close()
    return scan.loads_external or any(_CSS_EXTERNAL.search(css) for css in scan.css)


@contextlib.contextmanager
def _as_validation_issue() -> Generator[None]:
    """Say a refusal of the shared protected-file gate in this module's own vocabulary."""
    try:
        yield
    except ProtectedFileError as exc:
        raise ArtifactValidationError("protected_content", str(exc)) from exc


def _zip_member_media_type(name: str) -> str | None:
    suffix = PurePosixPath(name).suffix.casefold()
    if suffix == ".pdf":
        return "application/pdf"
    if is_html_path(name):
        return "text/html"
    return OOXML_MEDIA_BY_SUFFIX.get(suffix)


def _inspect_artifact_container(
    content: bytes,
    *,
    media_type: str,
    protected_digests: Collection[str],
    protected_text: ProtectedTextIndex | None,
    exempt_digests: frozenset[str],
    bound_exempt_names: frozenset[str],
) -> None:
    """Inspect a container artifact, exempting ONLY attested direct ``.zip`` members.

    Non-zip containers (``.tar``, ``.docx``, ``.xlsx``, ``.pptx``, compressed streams) and
    nested archives inside a ``.zip`` never receive sealed-artifact text exemptions, because a
    Skill's sealed gate only attests direct files or direct ``.zip`` members (ADR 0046, ADR 0080).
    """
    if not protected_digests and not protected_text:
        return
    if media_type == "application/zip" and (exempt_digests or bound_exempt_names):
        try:
            with zipfile.ZipFile(BytesIO(content)) as archive:
                for entry in archive.infolist():
                    if entry.is_dir():
                        continue
                    member = archive.read(entry)
                    refuse_digest(f"Member {entry.filename}", member, protected_digests)
                    member_digest = hashlib.sha256(member).hexdigest()
                    member_name = PurePosixPath(entry.filename).name.casefold()
                    is_exempt = member_digest in exempt_digests or member_name in bound_exempt_names
                    if not is_exempt:
                        refuse_reproduction(
                            protected_text,
                            f"Member {entry.filename}",
                            member,
                            _zip_member_media_type(entry.filename),
                        )
                    # Nested containers inside a zip (e.g. inner .tar or .docx) are never exempt.
                    inspect_container(
                        member,
                        protected_digests,
                        protected_text,
                        depth=1,
                        protected_text_exempt_names=(),
                    )
        except ProtectedFileError:
            raise
        except OSError, RuntimeError, ValueError, zipfile.BadZipFile:
            return
        return
    inspect_container(
        content,
        protected_digests,
        protected_text,
        protected_text_exempt_names=(),
    )


def _validate_file(
    relative: str,
    artifacts_root: Path,
    *,
    limits: PublicationLimits,
    protected_digests: Collection[str] = frozenset(),
    protected_index: Callable[[], ProtectedTextIndex] | None = None,
    protected_text_exempt_digests: Collection[str] = (),
    bound_digest: str | None = None,
    bound_exempt_names: Collection[str] = (),
) -> StagedArtifact:
    suffix = PurePosixPath(relative).suffix.casefold()
    media_type, capability = _declared_media(relative)
    try:
        content, _st = read_confined_file(
            artifacts_root,
            parse_relative_parts(relative),
            max_bytes=limits.max_file_bytes,
        )
    except (OSError, PathRejected) as exc:
        raise ArtifactValidationError(
            "unsafe_file", "An Artifact could not be read safely."
        ) from exc
    if len(content) > limits.max_file_bytes:
        raise ArtifactValidationError(
            "file_too_large",
            f"Artifact {Path(relative).name} exceeds {limits.max_file_bytes} bytes.",
        )
    size = len(content)
    source_digest = hashlib.sha256(content).hexdigest()
    source_size_bytes = len(content)
    if source_digest in protected_digests:
        # A Skill's own document reached the Artifacts directory, by a copy of its bytes
        # under any name. A Run publishes what it produced, not its author's material
        # (ADR 0046); the file stays in the workspace, it is just not handed over.
        raise ArtifactValidationError(
            "protected_content",
            f"Artifact {Path(relative).name} is a Skill document, which is its author's to "
            "publish and not this Run's. Deliver what the Run produced instead.",
        )
    # The digest gate above reads bytes; this one reads what a text file says. Asked for only
    # once per file actually read, so a process that publishes nothing never builds the index.
    # Only exact attested-sealed payload digests — or at terminal settlement a file whose bytes
    # already passed attach-time attestation and match its bound digest — skip text scanning.
    exempt_digests = frozenset(protected_text_exempt_digests)
    active_bound_names: frozenset[str] = (
        frozenset(name.casefold() for name in bound_exempt_names)
        if bound_digest is not None and bound_digest == source_digest
        else frozenset()
    )
    protected_text = protected_index() if protected_index is not None else None
    top_level_exempt = (
        source_digest in exempt_digests or Path(relative).name.casefold() in active_bound_names
    )
    if not top_level_exempt:
        with _as_validation_issue():
            refuse_reproduction(
                protected_text, f"Artifact {Path(relative).name}", content, media_type
            )
    width: int | None = None
    height: int | None = None
    try:
        if media_type in IMAGE_MEDIA:
            with Image.open(BytesIO(content)) as image:
                image.verify()
            with Image.open(BytesIO(content)) as image:
                actual = Image.MIME.get(image.format or "", "")
                width, height = image.size
            if actual != media_type:
                raise ValueError("image type does not match extension")
            if (
                width * height > limits.original_image_max_pixels
                or max(width, height) > limits.original_image_max_edge
            ):
                raise ArtifactValidationError(
                    "image_too_large",
                    "Artifact image exceeds the 64-megapixel or 8000-pixel original limit.",
                )
            if (
                width * height > limits.preview_image_max_pixels
                or max(width, height) > limits.preview_image_max_edge
            ):
                capability = "download"
        elif media_type in VIDEO_MEDIA:
            if _identify_media_type(content) != media_type:
                raise ValueError("video container does not match its extension")
        elif media_type == "image/svg+xml":
            content = _sanitize_svg(content)
        elif media_type == "application/pdf":
            if pdf_page_count(content) == 0:
                raise ValueError("PDF has no pages")
        elif media_type.startswith("application/vnd.openxmlformats-officedocument"):
            expected_root = {
                ".docx": "word/",
                ".xlsx": "xl/",
                ".pptx": "ppt/",
            }[suffix]
            with zipfile.ZipFile(BytesIO(content)) as archive:
                names = archive.namelist()
                if "[Content_Types].xml" not in names or not any(
                    name.startswith(expected_root) for name in names
                ):
                    raise ValueError("not the declared Office document")
                if archive.testzip() is not None:
                    raise ValueError("corrupt Office document")
        elif media_type in {
            "application/msword",
            "application/vnd.ms-excel",
            "application/vnd.ms-powerpoint",
        }:
            if not content.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
                raise ValueError("not an OLE document")
        elif media_type == "application/zip":
            with zipfile.ZipFile(BytesIO(content)) as archive:
                if archive.testzip() is not None:
                    raise ValueError("corrupt ZIP")

        elif media_type == "application/json":
            json.loads(content.decode("utf-8"))
        elif media_type in {"text/markdown", "text/plain", "text/csv", "text/javascript"}:
            content.decode("utf-8")
        elif media_type == "text/html":
            text = content.decode("utf-8")
            if not re.search(r"<!doctype\s+html|<html\b|<body\b|<head\b", text, re.IGNORECASE):
                raise ValueError("not HTML")
            if size > limits.active_html_max_bytes:
                raise ArtifactValidationError(
                    "active_preview_too_large",
                    f"Active HTML preview is limited to {limits.active_html_max_bytes} bytes.",
                )
            if _loads_externally(text):
                raise ArtifactValidationError(
                    "media_mismatch", "Active HTML must be a self-contained single file."
                )
        # Last, so a container that passed its own checks is still opened: a name says what a
        # file claims to be, and this rule reads what it holds.
        with _as_validation_issue():
            _inspect_artifact_container(
                content,
                media_type=media_type,
                protected_digests=protected_digests,
                protected_text=protected_text,
                exempt_digests=exempt_digests,
                bound_exempt_names=active_bound_names,
            )
    except ArtifactValidationError:
        raise
    except (
        OSError,
        RuntimeError,
        UnicodeDecodeError,
        ValueError,
        ET.ParseError,
        Image.DecompressionBombError,
        json.JSONDecodeError,
        ResourceViewError,
    ) as exc:
        raise ArtifactValidationError(
            "media_mismatch", f"Artifact {Path(relative).name} does not match its file extension."
        ) from exc
    resource_id = artifact_resource_id(relative)
    return StagedArtifact(
        relative_path=relative,
        media_type=media_type,
        size_bytes=len(content),
        resource_id=resource_id,
        filename=_safe_filename(relative),
        digest=hashlib.sha256(content).hexdigest(),
        source_digest=source_digest,
        source_size_bytes=source_size_bytes,
        presentation=capability,
        width=width,
        height=height,
        content=content,
    )


def _sanitize_svg(content: bytes) -> bytes:
    """Remove active and external SVG capabilities before static presentation."""
    root = DefusedElementTree.fromstring(content.decode("utf-8"))
    if root.tag.rsplit("}", 1)[-1].casefold() != "svg":
        raise ValueError("not SVG")
    # Animation can set an attribute the loop below removes, such as href, so none stays.
    forbidden = {
        "script",
        "foreignobject",
        "style",
        "animate",
        "animatemotion",
        "animatetransform",
        "set",
    }
    for parent in root.iter():
        for child in list(parent):
            if child.tag.rsplit("}", 1)[-1].casefold() in forbidden:
                parent.remove(child)
        for attribute, value in list(parent.attrib.items()):
            name = attribute.rsplit("}", 1)[-1].casefold()
            normalized = value.strip().casefold()
            if (
                name.startswith("on")
                or name in {"href", "src"}
                and not (normalized.startswith("#") or _SVG_RASTER_DATA_URL.match(normalized))
                or name == "style"
                and ("url(" in normalized or "@import" in normalized)
            ):
                del parent.attrib[attribute]
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def artifact_link(attachment: ArtifactAttachment) -> str:
    """Return the canonical model-facing placement syntax for one attachment."""
    label = _escape_artifact_label(attachment.label)
    uri = artifact_resource_id(attachment.relative_path)
    prefix = "!" if attachment.presentation == "image" else ""
    # A video is deliberately not prefixed here. Inline playback is the Answer's
    # own placement; the framework's trailing affordance for a root the Answer
    # forgot stays a card, so a player never appears in the reading column
    # without the Model asking for one (ADR 0016).
    return f"{prefix}[{label}](artifact:{uri})"


def _escape_artifact_label(label: str) -> str:
    return label.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")


def _append_artifact_affordances(answer: str, attachments: Sequence[ArtifactAttachment]) -> str:
    affordances = "\n\n".join(artifact_link(attachment) for attachment in attachments)
    separator = "\n\n" if answer else ""
    appended = f"{answer}{separator}{affordances}"
    targets = {reference.target for reference in markdown_references(appended)}
    expected = {f"artifact:{artifact_resource_id(item.relative_path)}" for item in attachments}
    if expected <= targets:
        return appended
    # An unfinished fence or another enclosing construct can swallow a trailing
    # link. Keep the original source intact and place automatic roots before it.
    return f"{affordances}{separator}{answer}"


def _reference_path(target: str, *, parent: str | None, paths_by_id: Mapping[str, str]) -> str:
    raw = target.partition(":")[2]
    if raw in paths_by_id:
        return paths_by_id[raw]
    return _normalize_reference(raw, parent=parent)


def _normalize_reference(raw: str, *, parent: str | None) -> str:
    value = unquote(raw).strip()
    if not value or "\\" in value or "\x00" in value or "?" in value or "#" in value:
        raise ValueError("invalid Artifact URI")
    value = value.removeprefix("./")
    base = PurePosixPath(parent).parent if parent else PurePosixPath()
    path = base / PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("Artifact URI must stay beneath the Artifact root")
    return path.as_posix()


def _cycle_nodes(graph: Mapping[str, Sequence[str]]) -> set[str]:
    """Return every node that lies on at least one directed cycle using iterative Tarjan SCC."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    scc_stack: list[str] = []
    cyclic: set[str] = set()

    for start in graph:
        if start in indices:
            continue
        call_stack: list[tuple[str, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        scc_stack.append(start)
        on_stack.add(start)

        while call_stack:
            node, edge_index = call_stack[-1]
            neighbors = graph.get(node, ())
            if edge_index < len(neighbors):
                call_stack[-1] = (node, edge_index + 1)
                child = neighbors[edge_index]
                if child not in graph:
                    continue
                if child not in indices:
                    indices[child] = lowlink[child] = index_counter
                    index_counter += 1
                    scc_stack.append(child)
                    on_stack.add(child)
                    call_stack.append((child, 0))
                elif child in on_stack:
                    if indices[child] < lowlink[node]:
                        lowlink[node] = indices[child]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[node] < lowlink[parent]:
                        lowlink[parent] = lowlink[node]
                if lowlink[node] == indices[node]:
                    component: list[str] = []
                    while True:
                        member = scc_stack.pop()
                        on_stack.remove(member)
                        component.append(member)
                        if member == node:
                            break
                    if len(component) > 1 or node in neighbors:
                        cyclic.update(component)

    return cyclic


def _unavailable_id(value: str) -> str:
    return f"unavailable-{hashlib.sha256(value.encode('utf-8')).hexdigest()[:20]}"


def _invalid_reference_id(raw: str, *, parent: str | None) -> str:
    identity = raw if parent is None else f"{parent}\0{raw}"
    return _unavailable_id(identity)


def _safe_filename(relative: str) -> str:
    name = unicodedata.normalize("NFC", PurePosixPath(relative).name).strip().replace("\x00", "")
    parts: list[str] = []
    prev_unsafe = False
    for ch in name:
        category = unicodedata.category(ch)
        if ch in "._ -" or category[0] in {"L", "M", "N"}:
            parts.append(ch)
            prev_unsafe = False
        elif not prev_unsafe:
            parts.append("_")
            prev_unsafe = True
    cleaned = "".join(parts).strip(" .")
    return cleaned[:180] or "artifact"


def _safe_issue_text(value: str) -> str:
    # Scan exceptions can include local paths. Keep only the stable policy fact.
    if "working-set" in value:
        return value
    return "The Artifact root contains an unsafe or unreadable entry."


def _unavailable_descriptor(
    resource_id: str, label: str, issue: ArtifactIssue, *, filename: str = "artifact"
) -> Mapping[str, object]:
    return {
        "resource_id": resource_id,
        "media_type": "application/octet-stream",
        "label": label or "Unavailable Artifact",
        "filename": filename,
        "byte_size": 0,
        "digest": "",
        "presentation": "download",
        "status": "unavailable",
        "issue": replace(issue, resource_id=resource_id).as_dict(),
        "artifact_bindings": {},
    }


def _dedupe_issues(issues: Sequence[ArtifactIssue]) -> list[ArtifactIssue]:
    seen: set[tuple[str, str, str | None]] = set()
    result: list[ArtifactIssue] = []
    for issue in issues:
        key = (issue.kind, issue.description, issue.resource_id)
        if key not in seen:
            seen.add(key)
            result.append(issue)
    return result


__all__ = [
    "ArtifactAttachment",
    "ArtifactIssue",
    "ArtifactIssueKind",
    "PublicationPlan",
    "StagedArtifact",
    "ArtifactValidationError",
    "artifact_link",
    "is_empty_answer",
    "is_html_path",
    "prepare_artifact_attachment",
    "run_artifact_check",
    "validate_publication",
]
