# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Adopt one earlier Run's Resource into this Run, keeping its earlier handle.

A later Run on the same Agent Session may re-materialize what it can still see.
The model asks with a handle it read in its own context, the host loads the
earlier Run's retained bytes, and this module turns them into a Resource of the
consuming Run: a fresh handle, the earlier handle as an alias, and the stored
conversion view adopted as that Resource's view. The loader records all of it
as the consuming Run's own Resources, under its fence, before any of it can be
reached, so an adoption is durable or absent whatever the call that asked for it
does next. An image the finished Answer places is recorded the same way, under the
id the Answer names it by.

Nothing here reads message text or grants authority. The loader decides what the
lineage rule admits, and a loader that returns nothing leaves the tool's ordinary
refusal in place.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from dlightrag.engine.agent.run.resources.models import ResourceInput
from dlightrag.engine.agent.run.resources.registry import (
    EXTRACT_ACQUISITIONS,
    ResourceEffectOwner,
    ResourceRegistry,
)
from dlightrag.engine.agent.run.resources.snapshots import ConversionSnapshot
from dlightrag.engine.agent.tools.contracts import ResourceAttachmentBytes
from dlightrag.engine.sources import DeclaredSource

LINEAGE_ADOPTION_KIND = "lineage_adoption"

#: The capability key a published product's declared sources ride under, and the attribute name
#: its adoption record repeats them in. One name, so reopening a product reads the same fact
#: whether the row is the publication's own or the adoption of it.
ARTIFACT_SOURCES_KEY = "sources"


def declared_sources(capabilities: Mapping[str, object]) -> tuple[DeclaredSource, ...]:
    """Read what a product was built from, or nothing when it declares no sources.

    A publication writes the sources as a list of objects in its Resource capabilities; an
    adoption record repeats them as a JSON string, because a row's own attributes are strings.
    How many there are is the writer's business — publication bounds the closure it admits — so
    this reads what is there. A malformed value is no sources rather than a failed Run: the
    product still opens, and only what rebuilds it is missing.
    """
    raw = capabilities.get(ARTIFACT_SOURCES_KEY)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return ()
    if not isinstance(raw, list):
        return ()
    sources: list[DeclaredSource] = []
    for item in raw:
        if not isinstance(item, Mapping):
            return ()
        path, resource_id = item.get("path"), item.get("resource_id")
        if not isinstance(path, str) or not isinstance(resource_id, str):
            return ()
        try:
            sources.append(DeclaredSource(path=path, resource_id=resource_id))
        except ValueError:
            return ()
    return tuple(sources)


def declared_sources_capability(
    sources: tuple[DeclaredSource, ...],
) -> list[dict[str, str]]:
    """What publication writes on the product's Resource row for these sources."""
    return [{"path": source.path, "resource_id": source.resource_id} for source in sources]


def declared_sources_attribute(
    sources: tuple[DeclaredSource, ...],
) -> tuple[tuple[str, str], ...]:
    """The row attribute that carries declared sources through an adoption, or nothing."""
    if not sources:
        return ()
    return (
        (
            ARTIFACT_SOURCES_KEY,
            json.dumps(declared_sources_capability(sources), ensure_ascii=False),
        ),
    )


def extract_acquisition(capabilities: Mapping[str, object]) -> str | None:
    """Return the hosted-extract acquisition when a row's bytes are already extracted text."""
    raw = capabilities.get("acquisition")
    if isinstance(raw, str) and raw in EXTRACT_ACQUISITIONS:
        return raw
    return None


def _extract_acquisition_attribute(acquisition: str | None) -> tuple[tuple[str, str], ...]:
    if acquisition in EXTRACT_ACQUISITIONS:
        return (("acquisition", acquisition),)
    return ()


SNAPSHOT_KIND = "conversion_snapshot"
ASSET_KIND = "conversion_asset"


@dataclass(frozen=True, slots=True)
class LineageResourceBytes:
    """One earlier Run's Resource, authorized for this Run by the loader.

    ``conversion_snapshot`` and ``assets`` are the stored conversion view. When the
    snapshot is present it is adopted verbatim: re-running parser selection would
    build a different history than the earlier Run recorded. ``resource_kind`` is what
    the earlier Run recorded the bytes as.
    """

    resource_id: str
    origin_run_id: str
    filename: str
    media_type: str
    content: bytes
    resource_kind: str = "tool_attachment"
    conversion_snapshot: bytes | None = None
    assets: Mapping[str, bytes] = field(default_factory=dict)
    source_url: str | None = None
    #: What the earlier product was built from, as (path, resource id) pairs, when it was
    #: published with declared sources. Adopting a deliverable adopts its provenance too, so
    #: the Run that reopens a report or a workbook can re-run what produced it (ADR 0038).
    sources: tuple[DeclaredSource, ...] = ()
    #: Set when the earlier Run obtained extracted text bytes directly from a hosted extract
    #: provider (e.g. ``exa_extract``), so adoption decodes them as text instead of treating
    #: the URL's original extension as an unconverted binary document.
    acquisition: str | None = None

    def __post_init__(self) -> None:
        if not self.resource_id.strip():
            raise ValueError("lineage resource id cannot be empty")
        if not self.filename.strip():
            raise ValueError("lineage resource filename cannot be empty")
        if not self.content:
            raise ValueError("lineage resource bytes cannot be empty")


class LineageResourceLoader(Protocol):
    """This Run's lineage authorization: one earlier Run's Resource, read and adopted.

    ``record`` makes an adoption durable as this Run's own Resources, fenced by
    this Run's lease, and raises when it could not. ``owner`` is the Tool effect that
    asked, or None for an image the finished Answer places.
    """

    async def load(self, resource_id: str) -> LineageResourceBytes | None: ...

    async def record(
        self, resources: tuple[ResourceAttachmentBytes, ...], owner: ResourceEffectOwner | None
    ) -> None: ...


class LineageSnapshotError(RuntimeError):
    """An authorized adoption whose stored conversion view cannot be trusted.

    Re-running parser selection instead would build a history the earlier Run never
    recorded, so the caller refuses with this reason rather than repairing quietly.
    """


class LineageAdoptionConflict(RuntimeError):
    """An adoption the store refused: this Run records other bytes or another view.

    The store keeps one view per Resource, so the whole adoption is refused and
    nothing of it is recorded or bound.
    """


def adopted_resource(loaded: LineageResourceBytes, resource_id: str) -> ResourceAttachmentBytes:
    """The earlier Run's Resource as this Run records it: under ``resource_id``, and still
    reachable by the handle it had."""
    return ResourceAttachmentBytes(
        resource_id=resource_id,
        filename=loaded.filename,
        mime_type=loaded.media_type,
        source_locator=resource_id,
        content=loaded.content,
        resource_kind=LINEAGE_ADOPTION_KIND,
        aliases=(loaded.resource_id,),
        attributes=(
            *declared_sources_attribute(loaded.sources),
            *_extract_acquisition_attribute(loaded.acquisition),
        ),
    )


async def adopt_lineage_resource(
    registry: ResourceRegistry,
    loaded: LineageResourceBytes,
    *,
    record: Callable[[tuple[ResourceAttachmentBytes, ...]], Awaitable[None]],
    needs_text: bool = False,
) -> str:
    """Register the earlier bytes as this Run's Resource under the earlier handle.

    The returned id is this Run's canonical handle, and the handle the model used
    stays readable as an alias, so a later call in the same Run needs no second read.

    The stored view is checked before anything is registered. Binding the alias
    first would let a refused adoption succeed on the next call by converting the
    bytes afresh; checking first means asking again refuses again. The bytes are
    registered as stored-view-only for the same reason: a ``view`` may adopt a
    document the earlier Run never converted, and a later ``read`` of it must
    refuse rather than build the view that Run never had.

    The adoption row and the view it brings are recorded in one write before the
    registry binds the earlier handle. The view is the earlier Run's, verbatim,
    recorded as the view of this Run's Resource under this Run's handle, so a
    recovery restores it like any view this Run made, and a later turn can adopt
    this Run's Resource by the handle this Run printed.
    """
    snapshot = _restore_snapshot(loaded)

    async def durable(canonical: str, view: ConversionSnapshot | None) -> None:
        await record(
            (
                adopted_resource(loaded, canonical),
                *(view.effects() if view is not None else ()),
            )
        )

    return await registry.adopt(
        ResourceInput(
            filename=loaded.filename,
            declared_mime=loaded.media_type,
            content=loaded.content,
        ),
        alias=loaded.resource_id,
        view=snapshot,
        record=durable,
        needs_text=needs_text,
        sources=loaded.sources,
        acquisition=loaded.acquisition,
    )


def _restore_snapshot(loaded: LineageResourceBytes) -> ConversionSnapshot | None:
    """Decode the stored view, refusing rather than repairing a broken one."""
    if loaded.conversion_snapshot is None:
        return None
    try:
        snapshot = ConversionSnapshot.restore(loaded.conversion_snapshot, dict(loaded.assets))
    except (KeyError, TypeError, ValueError) as exc:
        raise LineageSnapshotError("the earlier Run's stored conversion view is unusable") from exc
    if snapshot.resource_id != loaded.resource_id:
        raise LineageSnapshotError("conversion snapshot does not belong to this resource")
    if snapshot.input_digest != hashlib.sha256(loaded.content).hexdigest():
        raise LineageSnapshotError(
            "the earlier Run's stored conversion view does not belong to these bytes"
        )
    return snapshot


__all__ = [
    "ASSET_KIND",
    "LINEAGE_ADOPTION_KIND",
    "SNAPSHOT_KIND",
    "LineageAdoptionConflict",
    "LineageResourceBytes",
    "LineageResourceLoader",
    "LineageSnapshotError",
    "adopt_lineage_resource",
    "adopted_resource",
    "extract_acquisition",
]
