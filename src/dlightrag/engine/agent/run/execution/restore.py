# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a Run reads back from its durable records: before it works, the Resources and attachments an
earlier attempt or turn stored and the input's own attachments; when it finishes, the images its
Answer places. Every read checks the stored bytes against the digest the record names.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from dlightrag.engine.agent.run.attachment_replay import (
    AttachmentReplaySelection,
    admit_durable_attachments,
)
from dlightrag.engine.agent.run.children.subagents import ChildContextSnapshot
from dlightrag.engine.agent.run.execution.lineage import (
    LineageResourceStore,
    RetainedResourceLoader,
    RunBlobReader,
)
from dlightrag.engine.agent.run.images import RunImageBudget
from dlightrag.engine.agent.run.resources.lineage import (
    LINEAGE_ADOPTION_KIND,
    LineageResourceLoader,
    adopted_resource,
    declared_sources,
    extract_acquisition,
)
from dlightrag.engine.agent.run.resources.models import ResourceRegistryError
from dlightrag.engine.agent.run.resources.registry import (
    BROWSER_ACQUISITIONS,
    BROWSER_RENDER,
    EXTRACT_ACQUISITIONS,
    ResourceRegistry,
    ResourceStateMismatchError,
)
from dlightrag.engine.agent.run.resources.snapshots import ConversionSnapshot
from dlightrag.engine.agent.session.ids import SessionId
from dlightrag.engine.runtime.coordinator import RunSession
from dlightrag.engine.runtime.errors import RunExecutionError
from dlightrag.engine.runtime.records import RunFetchedResource

#: The rows whose image an Answer may place: what a tool attached for the model, and what a Run
#: adopted from an earlier turn. A fetched page's image or a document's is neither.
_PLACEABLE_KINDS = frozenset({"tool_attachment", LINEAGE_ADOPTION_KIND})


class RestoreStore(Protocol):
    """The durable rows a Run reads back: the Resources it fetched, and the attachment occurrences
    it and its Children retain."""

    async def list_fetched_resources(
        self, *, owner_id: str, run_id: str
    ) -> tuple[RunFetchedResource, ...]: ...

    async def load_child_attachment_occurrences(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        child_session_id: str,
        context_snapshot: dict[str, Any],
    ) -> tuple[RunFetchedResource, ...]: ...

    async def retain_attachment_occurrences(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        selection: AttachmentReplaySelection,
    ) -> tuple[RunFetchedResource, ...]: ...


@dataclass(frozen=True, slots=True)
class RestoredAttachments:
    """The bytes a Run's attachments are read back from: every durable snapshot it holds, the ones
    its Session's selected turn retained, and how often the image budget admitted each."""

    snapshots: dict[str, bytes]
    retained: dict[str, bytes]
    admissions: dict[str, int]


async def restore_run_attachments(
    store: RestoreStore,
    blob_store: RunBlobReader,
    session: RunSession,
    *,
    registry: ResourceRegistry | None,
    image_budget: RunImageBudget | None,
    selected_snapshot: Any,
    authoritative_messages: list[dict[str, Any]],
) -> RestoredAttachments:
    """Restore what the Run's registry fetched and its Session retained, and admit it."""
    attachment_snapshots: dict[str, bytes] = {}
    if registry is not None:
        attachment_snapshots = await restore_registry_fetches(
            store,
            blob_store,
            registry,
            owner_id=session.owner_id,
            run_id=str(session.run_id),
        )
    retained_snapshots = await restore_selected_attachments(
        store, blob_store, session, selected_snapshot
    )
    for resource_id, content in retained_snapshots.items():
        if resource_id in attachment_snapshots and attachment_snapshots[resource_id] != content:
            raise ValueError("retained attachment conflicts with current Run snapshot")
        attachment_snapshots[resource_id] = content
    attachment_admissions = admit_durable_attachments(
        authoritative_messages,
        retained_snapshots,
        image_budget,
    )
    return RestoredAttachments(
        snapshots=attachment_snapshots,
        retained=retained_snapshots,
        admissions=attachment_admissions,
    )


async def restore_child_attachments(
    store: RestoreStore,
    blob_store: RunBlobReader,
    session: RunSession,
    child_id: SessionId,
    context: ChildContextSnapshot,
) -> dict[str, bytes]:
    references = await store.load_child_attachment_occurrences(
        owner_id=session.owner_id,
        run_id=session.run_id,
        worker_id=session.worker_id,
        fencing_epoch=session.fencing_epoch,
        child_session_id=child_id.value,
        context_snapshot=context.canonical_payload(),
    )
    if len(references) != len(context.attachment_occurrences):
        raise ValueError("Child attachment hydration returned incomplete references")
    return await load_attachment_blobs(blob_store, session, references)


async def restore_selected_attachments(
    store: RestoreStore, blob_store: RunBlobReader, session: RunSession, snapshot: Any
) -> dict[str, bytes]:
    selection = AttachmentReplaySelection.from_snapshot(snapshot)
    if not selection.occurrences:
        return {}
    references = await store.retain_attachment_occurrences(
        owner_id=session.owner_id,
        run_id=session.run_id,
        worker_id=session.worker_id,
        fencing_epoch=session.fencing_epoch,
        selection=selection,
    )
    if len(references) != len(selection.occurrences):
        raise ValueError("selected attachment retention returned incomplete references")
    return await load_attachment_blobs(blob_store, session, references)


async def load_attachment_blobs(
    blob_store: RunBlobReader, session: RunSession, references: Sequence[RunFetchedResource]
) -> dict[str, bytes]:
    content_by_resource: dict[str, bytes] = {}
    for reference in references:
        content = b"".join(
            [
                chunk
                async for chunk in blob_store.stream(
                    owner_id=session.owner_id, digest=reference.digest
                )
            ]
        )
        if not content or hashlib.sha256(content).hexdigest() != reference.digest:
            raise ValueError("retained attachment Blob is missing or has a mismatched digest")
        if (
            reference.resource_id in content_by_resource
            and content_by_resource[reference.resource_id] != content
        ):
            raise ValueError("selected attachment resource identity conflict")
        content_by_resource[reference.resource_id] = content
    return content_by_resource


async def hold_placed_images(
    store: RestoreStore,
    session: RunSession,
    placed: Collection[str],
    *,
    lineage: LineageResourceLoader | None,
) -> frozenset[str]:
    """Which of the images its Answer places this Run holds, once it adopted an earlier turn's.

    Read from the Run's stored rows rather than any one tool's memory, so a screenshot, a viewed
    picture, a workspace image and a Child's attachment count alike. An Answer is kept as long as its
    Run, so what it shows is that Run's own: an image an earlier turn of the Session held is adopted,
    as it is where a tool reads or views it, under the id the Answer names it by.
    """
    if not placed:
        return frozenset()
    rows = await store.list_fetched_resources(owner_id=session.owner_id, run_id=session.run_id)
    held = set(placed) & {
        row.resource_id
        for row in rows
        if _is_placeable(row.capabilities.get("resource_kind"), row.mime_type)
    }
    if lineage is not None:
        for resource_id in sorted(set(placed) - held):
            earlier = await lineage.load(resource_id)
            if earlier is not None and _is_placeable(earlier.resource_kind, earlier.media_type):
                await lineage.record((adopted_resource(earlier, resource_id),), None)
                held.add(resource_id)
    return frozenset(held)


def _is_placeable(resource_kind: object, media_type: str) -> bool:
    return resource_kind in _PLACEABLE_KINDS and media_type.lower().startswith("image/")


async def restore_registry_fetches(
    store: RestoreStore,
    blob_store: RunBlobReader,
    registry: ResourceRegistry,
    *,
    owner_id: str,
    run_id: str,
) -> dict[str, bytes]:
    attachment_snapshots: dict[str, bytes] = {}
    conversions: list[tuple[str, bytes]] = []
    renderings: list[tuple[RunFetchedResource, bytes]] = []
    for resource in await store.list_fetched_resources(
        owner_id=owner_id,
        run_id=run_id,
    ):
        pieces: list[bytes] = []
        async for piece in blob_store.stream(
            owner_id=owner_id,
            digest=resource.digest,
        ):
            pieces.append(piece)
        if not pieces:
            raise RunExecutionError(
                "run_execution_failed",
                "A durable Web resource representation no longer exists.",
            )
        content = b"".join(pieces)
        if hashlib.sha256(content).hexdigest() != resource.digest:
            raise ValueError("durable resource blob digest mismatch")
        capabilities = resource.capabilities
        attachment_snapshots[resource.resource_id] = content
        kind = capabilities.get("resource_kind")
        if kind == "conversion_snapshot":
            conversions.append((resource.source_locator.decode(), content))
            continue
        if kind in {"tool_attachment", "conversion_asset"}:
            continue
        if kind == "web_render":
            # A rendering is restored beside the Web Resource it renders, which a row
            # of the same ordinal may come after.
            renderings.append((resource, content))
            continue
        raw_aliases = resource_aliases(capabilities)
        if kind == LINEAGE_ADOPTION_KIND:
            # An adopted Resource is durable Run state: it keeps the handle it was
            # recorded under and every earlier handle, is charged but never
            # refused, and its text still reads only through the view restored
            # with it.
            registry.restore_adopted(
                resource.resource_id,
                filename=resource.filename,
                mime_type=resource.mime_type,
                content=content,
                aliases=raw_aliases,
                sources=declared_sources(capabilities),
                acquisition=extract_acquisition(capabilities),
            )
            continue
        origin = str(capabilities.get("admission_origin") or "")
        if origin not in {"caller", "search", "agent"}:
            raise RunExecutionError(
                "run_execution_failed",
                "A durable Web resource catalog entry is invalid.",
            )
        acquisition = str(capabilities.get("acquisition") or "")
        if acquisition in BROWSER_ACQUISITIONS:
            # A capture or a download holds its own bytes, and only the Agent admits one.
            if origin != "agent":
                raise RunExecutionError(
                    "run_execution_failed",
                    "A durable Web resource catalog entry is invalid.",
                )
            try:
                registry.restore_browser_resource(
                    resource_id=resource.resource_id,
                    ordinal=resource.ordinal,
                    filename=resource.filename,
                    mime_type=resource.mime_type,
                    locator=resource.source_locator.decode("utf-8"),
                    content=content,
                    acquisition=acquisition,
                )
            except (
                UnicodeError,
                ValueError,
                ResourceRegistryError,
                ResourceStateMismatchError,
            ) as exc:
                raise RunExecutionError(
                    "run_execution_failed",
                    "A durable Web resource catalog entry is invalid.",
                ) from exc
            continue
        if acquisition not in {"direct_http", *EXTRACT_ACQUISITIONS}:
            raise RunExecutionError(
                "run_execution_failed",
                "A durable Web resource catalog entry is invalid.",
            )
        try:
            registry.restore_fetched_resource(
                resource_id=resource.resource_id,
                ordinal=resource.ordinal,
                filename=resource.filename,
                mime_type=resource.mime_type,
                url=resource.source_locator.decode("utf-8"),
                content=content,
                admission_origin=origin,  # type: ignore[arg-type]
                acquisition=acquisition,
                aliases=tuple(raw_aliases),
            )
        except (UnicodeError, ValueError, ResourceRegistryError) as exc:
            raise RunExecutionError(
                "run_execution_failed",
                "A durable Web resource catalog entry is invalid.",
            ) from exc
    for rendering, content in renderings:
        capabilities = rendering.capabilities
        origin = str(capabilities.get("admission_origin") or "")
        if origin not in {"caller", "search", "agent"} or (
            capabilities.get("acquisition") != BROWSER_RENDER
        ):
            raise RunExecutionError(
                "run_execution_failed",
                "A durable rendered representation is invalid.",
            )
        try:
            registry.restore_rendered(
                rendering.source_locator.decode("utf-8"),
                url=str(capabilities.get("url") or ""),
                admission_origin=origin,  # type: ignore[arg-type]
                final_url=str(capabilities.get("final_url") or ""),
                content=content,
            )
        except (UnicodeError, ValueError, ResourceRegistryError) as exc:
            raise RunExecutionError(
                "run_execution_failed",
                "A durable rendered representation is invalid.",
            ) from exc
    for parent_id, encoded in conversions:
        snapshot = ConversionSnapshot.restore(encoded, attachment_snapshots)
        if snapshot.resource_id != parent_id:
            raise ValueError("conversion snapshot parent mismatch")
        # A rendering is held already, with the bytes this view must match. Any other
        # recovery verifies durable source bytes, including lazy inputs; registry
        # adoption separately guards any already-materialized source.
        if not registry.holds_rendered(parent_id):
            original = await registry.materialize(parent_id)
            if hashlib.sha256(original).hexdigest() != snapshot.input_digest:
                raise ValueError("conversion snapshot input digest mismatch")
        registry.adopt_conversion_snapshot(snapshot)
    return attachment_snapshots


def lineage_loader(
    store: LineageResourceStore,
    blob_store: RunBlobReader,
    session: RunSession,
    agent_session_id: SessionId,
    *,
    adoption: bool,
) -> LineageResourceLoader | None:
    """Adopt an earlier Run's Resources when this deployment allows it.

    The loader carries this Run's owner and Agent Session, so a row from another
    Session or owner cannot be reached through it even by a forged handle, and
    this Run's claim, so an adoption is recorded only while this worker holds it.
    """
    if not adoption:
        return None
    return RetainedResourceLoader(
        store=store,
        blobs=blob_store,
        owner_id=session.owner_id,
        session_id=agent_session_id.value,
        run_id=str(session.run_id),
        worker_id=session.worker_id,
        fencing_epoch=session.fencing_epoch,
    )


def resource_aliases(capabilities: Mapping[str, Any]) -> tuple[str, ...]:
    """Validate the earlier durable handles one restored Resource carries."""
    raw = capabilities.get("resource_aliases", [])
    if (
        not isinstance(raw, list)
        or len(raw) > 64
        or not all(isinstance(alias, str) for alias in raw)
    ):
        raise RunExecutionError(
            "run_execution_failed",
            "A durable Web resource catalog entry is invalid.",
        )
    return tuple(raw)


__all__ = [
    "RestoreStore",
    "RestoredAttachments",
    "hold_placed_images",
    "lineage_loader",
    "load_attachment_blobs",
    "restore_child_attachments",
    "restore_registry_fetches",
    "restore_run_attachments",
    "restore_selected_attachments",
]
