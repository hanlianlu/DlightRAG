"""Shared utility for building document-level SourceReferences from Evidence.

Groups passages by reference_id into SourceReference objects with ChunkSnippets.
Called by both web routes and API server after retrieval.
"""

from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import quote

from dlightrag.engine.ai.telemetry import safe_log_text
from dlightrag.engine.evidence.citations.contracts import ChunkSnippet, SourceReference
from dlightrag.engine.evidence.model import WEB_ATTACHMENT, PassageItem, SourceRef

from .indexer import CitationIndexer
from .utils import filter_content_for_display


class SourceBuildInvariantError(RuntimeError):
    """Raised when retrieval contexts cannot form a durable source reference."""


def build_sources(
    passages: Iterable[PassageItem],
    *,
    indexer: CitationIndexer | None = None,
    cited_chunks: dict[str, list[str]] | None = None,
    source_catalog: list[SourceReference] | None = None,
    image_url_prefix: str | None = "/images",
    default_workspace: str | None = None,
) -> list[SourceReference]:
    """Project passages into document sources using citation index order.

    Returns the sources in order of their first passage (or in ``cited_chunks`` order when
    given), each holding its passages in citation-index order.
    """
    held = list(passages)
    if not held:
        return []

    if indexer is None:
        indexer = CitationIndexer()
        indexer.build_index(held)

    catalog_by_id = {source.id: source for source in source_catalog or []}
    catalog_chunks: dict[str, dict[str, ChunkSnippet]] = {}
    for source in source_catalog or []:
        if not source.chunks:
            continue
        catalog_chunks[source.id] = {chunk.chunk_id: chunk for chunk in source.chunks}
    allowed_by_ref = {ref_id: set(chunk_ids) for ref_id, chunk_ids in (cited_chunks or {}).items()}

    # Group by reference_id, preserving first-appearance order
    groups: defaultdict[str, list[PassageItem]] = defaultdict(list)
    for chunk in held:
        ref_id = chunk.reference_id
        if not ref_id:
            continue
        if cited_chunks is not None:
            allowed = allowed_by_ref.get(ref_id, set())
            if not allowed or chunk.chunk_id not in allowed:
                continue
        groups[ref_id].append(chunk)

    sources: list[SourceReference] = []
    ref_ids = list(cited_chunks) if cited_chunks is not None else list(groups)
    for ref_id in ref_ids:
        group = groups.get(ref_id, [])
        if not group:
            continue
        first = group[0]
        catalog = catalog_by_id.get(ref_id)
        source_uri = _required_source_metadata(first.source, "source_uri", ref_id=ref_id)
        download_locator = _required_source_metadata(
            first.source,
            "source_download_locator",
            ref_id=ref_id,
        )
        workspace = catalog.workspace if catalog else first.scope or default_workspace
        if not isinstance(workspace, str) or not workspace.strip():
            raise SourceBuildInvariantError(f"Source {safe_log_text(ref_id)} is missing workspace")
        document_id = catalog.document_id if catalog else first.source.document_id
        if document_id is not None and not document_id.strip():
            document_id = None
        file_path = first.source.name

        def _citation_order(chunk: PassageItem, indexer: CitationIndexer = indexer) -> int:
            resolved = indexer.chunk_index(chunk)
            return resolved if resolved is not None else 10**9

        ordered_chunks = sorted(group, key=_citation_order)

        snippets: list[ChunkSnippet] = []
        for c in ordered_chunks:
            catalog_chunk = catalog_chunks.get(ref_id, {}).get(c.chunk_id)
            if catalog_chunk and (catalog_chunk.image_url or catalog_chunk.thumbnail_url):
                image_url = catalog_chunk.image_url
                thumbnail_url = catalog_chunk.thumbnail_url
            else:
                image_url, thumbnail_url = _chunk_image_urls(
                    c,
                    image_url_prefix=image_url_prefix,
                    default_workspace=default_workspace,
                )
            page_number = c.page
            if page_number is None:
                page_number = _page_from_metadata(c.source)
            snippets.append(
                ChunkSnippet(
                    chunk_id=c.chunk_id,
                    chunk_idx=indexer.chunk_index(c),
                    page_number=page_number,
                    content=filter_content_for_display(c.text),
                    image_url=image_url,
                    thumbnail_url=thumbnail_url,
                )
            )

        cited_chunk_ids = None
        if cited_chunks is not None:
            present = {c.chunk_id for c in ordered_chunks}
            cited_chunk_ids = [cid for cid in cited_chunks.get(ref_id, []) if cid in present]

        sources.append(
            SourceReference(
                id=ref_id,
                title=(catalog.title if catalog else None)
                or _text(first.source.value("source_file_name"))
                or _text(first.source.value("file_name"))
                or (Path(file_path).name if file_path else None),
                type=(catalog.type if catalog else None) or _text(first.source.value("file_type")),
                source_uri=catalog.source_uri if catalog else source_uri,
                workspace=workspace,
                document_id=document_id,
                download_locator=catalog.download_locator if catalog else download_locator,
                cited_chunk_ids=cited_chunk_ids,
                chunks=snippets,
            )
        )

    return sources


def _required_source_metadata(source: SourceRef, key: str, *, ref_id: str) -> str:
    value = source.value(key)
    if not isinstance(value, str) or not value.strip():
        raise SourceBuildInvariantError(f"Source {safe_log_text(ref_id)} is missing {key}")
    return value


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _page_from_metadata(source: SourceRef) -> int | None:
    value = source.value("page_number")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _chunk_image_urls(
    chunk: PassageItem,
    *,
    image_url_prefix: str | None,
    default_workspace: str | None,
) -> tuple[str | None, str | None]:
    if chunk.source.kind == WEB_ATTACHMENT:
        # Web attachment documents are delivered inline as pixels in the answer
        # context; they have no workspace image route, so never build a
        # (non-existent) ``/images/__attachment__/{chunk_id}`` URL.
        return None, None
    if not image_url_prefix:
        return None, None
    workspace = chunk.scope or default_workspace
    if not workspace or not chunk.chunk_id:
        return None, None
    if chunk.visual is None or not chunk.visual.has_asset:
        return None, None
    base = image_url_prefix.rstrip("/")
    path = f"{base}/{quote(workspace, safe='')}/{quote(chunk.chunk_id, safe='')}"
    return f"{path}?size=full", f"{path}?size=thumb"
