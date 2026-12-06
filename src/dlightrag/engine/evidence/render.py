# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Citation-labelled rendering of Evidence, as the model reads it."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dlightrag.engine.evidence.citations.indexer import CitationIndexer
from dlightrag.engine.evidence.model import GraphItem, PassageItem
from dlightrag.engine.network_admission import validate_public_web_url

#: Most entities, and most relationships, one rendering names.
_GRAPH_LINES = 20


def format_kg_context(
    entities: Sequence[GraphItem],
    relationships: Sequence[GraphItem],
    indexer: CitationIndexer,
) -> str:
    """Format entities and relationships with document-level citations."""
    parts: list[str] = []
    if entities:
        parts.append("## Entities")
        for entity in entities[:_GRAPH_LINES]:
            row = entity.row
            parts.append(
                f"- **{row.get('entity_name', '')}** "
                f"({row.get('entity_type', '')}): {row.get('description', '')}"
                f"{_source_tags(entity, indexer)}"
            )
    if relationships:
        parts.append("\n## Relationships")
        for relationship in relationships[:_GRAPH_LINES]:
            row = relationship.row
            parts.append(
                f"- {row.get('src_id', '')} -> {row.get('tgt_id', '')}: "
                f"{row.get('description', '')}{_source_tags(relationship, indexer)}"
            )
    return "\n".join(parts) if parts else "No knowledge graph context available."


def _source_tags(item: GraphItem, indexer: CitationIndexer) -> str:
    source_id = item.row.get("source_id")
    tags = indexer.get_doc_tags(str(source_id) if source_id else None, workspace=item.workspace)
    return f" (from {', '.join(tags)})" if tags else ""


def build_excerpt_lane_blocks(
    chunks: Sequence[PassageItem],
    *,
    indexer: CitationIndexer,
    image_blocks_by_key: Mapping[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Render one evidence lane without changing chunk order.

    A chunk's image is sent only as the block an image budget admitted for it, so a
    row's raw pixels never reach a request unbounded.
    """
    doc_groups: dict[str, list[PassageItem]] = {}
    doc_order: list[str] = []
    for chunk in chunks:
        ref_id = chunk.reference_id
        if ref_id not in doc_groups:
            doc_order.append(ref_id)
            doc_groups[ref_id] = [chunk]
        else:
            doc_groups[ref_id].append(chunk)

    blocks: list[dict[str, Any]] = []
    for ref_id in doc_order:
        doc_chunks = doc_groups[ref_id]
        heading, filename = _document_heading(ref_id, doc_chunks[0], indexer)
        blocks.append({"type": "text", "text": heading})

        for chunk in doc_chunks:
            content = chunk.text.strip()
            cite_tag = ""
            if ref_id and chunk.chunk_id:
                chunk_index = indexer.get_chunk_idx(ref_id, chunk.chunk_id)
                if chunk_index is not None:
                    cite_tag = f"[{ref_id}-{chunk_index}]"

            if chunk.pixels:
                image_block = image_blocks_by_key.get(chunk.key)
                if image_block is not None:
                    blocks.append(
                        {
                            "type": "text",
                            "text": build_image_label(
                                cite_tag=cite_tag,
                                chunk=chunk,
                                filename=filename,
                            ),
                        }
                    )
                    blocks.append(image_block)

            if content:
                label = chunk_label(cite_tag=cite_tag, chunk=chunk, filename=filename)
                blocks.append({"type": "text", "text": f"{label}\n{content}"})
    return blocks


#: Document metadata a heading leaves out: what citations and storage keep for
#: themselves — where a source is stored, the name it is stored under, how it was
#: acquired — and the resource handle, which the heading prints in its own form.
#: How a passage reached the ledger is its own fields, never metadata.
_UNLISTED_METADATA: frozenset[str] = frozenset(
    {
        "resource_id",
        "source_download_locator",
        "source_file_name",
        "source_type",
        "resource_kind",
        "admission_origin",
        "acquisition",
        "remote_image_url",
    }
)


def document_name(item: PassageItem) -> str:
    """The one name a document is shown, labelled and cited by.

    A corpus document is named by its file. A page or resource the request holds
    itself is named by its title, which is no path to cut at a slash.
    """
    name = item.source.name if item.source.request_owned else Path(item.source.name).name
    return name or f"Source {item.reference_id}".rstrip()


def source_handle(item: PassageItem) -> str:
    """A document's citation number, name and re-readable handle on one line."""
    resource_id = item.source.resource_id
    handle = f" [resource: {resource_id}]" if resource_id else ""
    return f"[{item.reference_id}] {document_name(item)}{handle}"


def _linkable(uri: object) -> bool:
    """Whether an answer may link this address, by the test its citation links pass."""
    try:
        validate_public_web_url(str(uri))
    except ValueError:
        return False
    return True


def _document_heading(ref_id: str, chunk: PassageItem, indexer: CitationIndexer) -> tuple[str, str]:
    """Return a document's heading and the name its passages are labelled with.

    A corpus document is also labelled with its workspace; a request's own pages and
    resources have none. The metadata describes the document: an address an answer
    may link stays, while any other source uri, such as a ``local://`` locator or a
    private host, is storage. A value the name already gives is not repeated.
    """
    name = document_name(chunk)
    workspace = None if chunk.source.request_owned else indexer.get_doc_workspace(ref_id)
    resource_id = chunk.source.resource_id
    described = [
        f"{key.removeprefix('doc_').replace('_', ' ')}: {value}"
        for key, value in chunk.source.metadata
        if key not in _UNLISTED_METADATA
        and (key != "source_uri" or _linkable(value))
        and value is not None
        and str(value).strip()
        and str(value) != name
    ]
    heading = f"### Document [{ref_id}]"
    if workspace:
        heading += f" [workspace: {workspace}]"
    heading += f": {name}"
    if resource_id:
        heading += f" [resource: {resource_id}]"
    if described:
        heading += f" ({', '.join(described)})"
    return heading, name


def chunk_label(*, cite_tag: str, chunk: PassageItem, filename: str) -> str:
    """Return one excerpt's label line: the marker a Citation Contract names.

    The label is rendered in exactly one place because a passage that a Tool result
    already carries is labelled where it stands instead of being rendered again.
    """
    page_number = chunk.page
    if cite_tag:
        return (
            f"{cite_tag} {filename}, Page {page_number}"
            if page_number
            else f"{cite_tag} {filename}"
        )
    return f"[{filename}, Page {page_number}]" if page_number else f"[{filename}]"


def build_image_label(*, cite_tag: str, chunk: PassageItem, filename: str) -> str:
    """Build an enriched image label with sidecar awareness."""
    title = chunk.source.title
    parts: list[str] = []
    if cite_tag:
        parts.append(cite_tag)
    if title:
        parts.append(f'"{title}"')
    if chunk.page is not None:
        parts.append(f"Page {chunk.page}")
    elif filename:
        parts.append(filename)
    else:
        parts.append("Page image")
    visual = chunk.visual
    if visual is not None and visual.sidecar_type is not None:
        if visual.sidecar_type == "drawing":
            sidecar_id = visual.sidecar_id or ""
            parts.append(
                f"(VLM drawing: {sidecar_id[:24]})" if sidecar_id else "(VLM-generated drawing)"
            )
        elif visual.sidecar_type:
            parts.append(f"(sidecar: {visual.sidecar_type})")
    return " ".join(parts)


__all__ = [
    "build_excerpt_lane_blocks",
    "build_image_label",
    "chunk_label",
    "document_name",
    "format_kg_context",
    "source_handle",
]
