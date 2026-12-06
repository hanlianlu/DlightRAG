# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The one projection from Evidence to the public row shape.

The canonical Answer result and ``/retrieve`` both state their contexts through
``public_contexts``. It writes the keys the public payload has always had, including those that
began as ledger bookkeeping (``_workspace``, the Web and attachment pseudo-workspaces,
``_child_lineage``, the metadata a source passed through); removing them is a versioned API
change of its own.
"""

from collections.abc import Iterable
from typing import Any
from urllib.parse import quote

from dlightrag.engine.evidence.citations.sources import (
    can_project_workspace_visual,
    display_file_name,
)
from dlightrag.engine.evidence.model import (
    CORPUS,
    EvidenceItem,
    GraphItem,
    PassageItem,
    request_workspace,
)

type PublicContexts = dict[str, list[dict[str, Any]]]

#: Where a document is stored, which a reader's payload never names.
_STORAGE_METADATA = frozenset({"source_uri", "source_download_locator"})


def public_contexts(
    items: Iterable[EvidenceItem],
    *,
    image_url_prefix: str | None = "/images",
    visual_workspaces: set[str] | None = None,
) -> PublicContexts:
    """The client-safe ``chunks``, ``entities`` and ``relationships`` of ``items``.

    A passage without a chunk id has no identity a client could use and is left out. A picture's
    URLs are written only when the reader may open its workspace.
    """
    contexts: PublicContexts = {"chunks": [], "entities": [], "relationships": []}
    for item in items:
        if isinstance(item, PassageItem):
            if item.chunk_id:
                contexts["chunks"].append(
                    _public_passage(
                        item,
                        image_url_prefix=image_url_prefix,
                        visual_workspaces=visual_workspaces,
                    )
                )
        else:
            contexts["entities" if item.kind == "entity" else "relationships"].append(
                public_graph_row(item)
            )
    return contexts


def public_graph_row(item: GraphItem) -> dict[str, Any]:
    """A graph row as its source returned it, plus the Child it came through, if any."""
    row = dict(item.row)
    child = item.provenance.child
    if child is not None:
        row["_child_lineage"] = {
            "child_session_id": child.child_session_id,
            "parent_call_id": child.parent_call_id,
        }
    return row


def _public_passage(
    item: PassageItem,
    *,
    image_url_prefix: str | None,
    visual_workspaces: set[str] | None,
) -> dict[str, Any]:
    workspace = item.provenance.workspace
    if workspace is None:
        workspace = request_workspace(item.source.kind)
    visual = item.visual
    can_read_visual = can_project_workspace_visual(workspace, visual_workspaces)

    payload: dict[str, Any] = {
        "chunk_id": item.chunk_id,
        "reference_id": item.reference_id,
        "file_path": display_file_name(item.source.name),
        "content": item.text,
    }
    if item.page is not None:
        payload["page_number"] = item.page
    if can_read_visual and visual is not None and visual.mime_type is not None:
        payload["image_mime_type"] = visual.mime_type
    if item.relevance is not None:
        payload["relevance_score"] = item.relevance
    payload["metadata"] = _public_metadata(item)
    if workspace is not None:
        payload["_workspace"] = workspace
    if (
        can_read_visual
        and image_url_prefix
        and workspace
        and visual is not None
        and visual.has_asset
    ):
        base_path = (
            f"{image_url_prefix.rstrip('/')}/"
            f"{quote(workspace, safe='')}/"
            f"{quote(item.chunk_id, safe='')}"
        )
        payload["image_url"] = f"{base_path}?size=full"
        payload["thumbnail_url"] = f"{base_path}?size=thumb"
    return payload


def _public_metadata(item: PassageItem) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    if item.source.kind != CORPUS:
        metadata["source_type"] = item.source.kind
    for name, value in item.source.metadata:
        if name not in _STORAGE_METADATA:
            metadata[name] = value
    return metadata


__all__ = ["PublicContexts", "public_contexts", "public_graph_row"]
