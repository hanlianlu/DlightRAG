# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A corpus retrieval result as Evidence.

Retrieval is a library that knows nothing of answers, and Evidence knows nothing of retrieval;
this is where the corpus meets the Answer. Every Answer that reads the knowledge base, ``/retrieve``
beside them, maps a ``RetrievalResult`` here and nowhere else.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from dlightrag.engine.evidence.model import (
    CORPUS,
    Admission,
    EvidenceItem,
    GraphItem,
    PassageItem,
    Provenance,
    SourceRef,
    VisualRef,
)
from dlightrag.engine.rag.retrieval.results import RetrievalContexts


def corpus_evidence(contexts: RetrievalContexts) -> Admission:
    """Map retrieved chunks, entities and relationships to items, and the pixels of the chunks.

    A chunk with no id has no identity and is left out. Keys retrieval keeps for itself (scores,
    the BM25 profile, the sidecar's location) are not Evidence and are not carried.
    """
    items: list[EvidenceItem] = []
    pixels: dict[str, str] = {}
    for row in contexts.get("chunks", []):
        passage = _passage(row)
        if passage is None:
            continue
        items.append(passage)
        image = row.get("image_data")
        if image:
            pixels[passage.key] = str(image)
    items.extend(GraphItem.of("entity", row) for row in contexts.get("entities", []))
    items.extend(GraphItem.of("relationship", row) for row in contexts.get("relationships", []))
    return Admission(tuple(items), pixels)


def _passage(row: Mapping[str, Any]) -> PassageItem | None:
    chunk_id = row.get("chunk_id") or row.get("id")
    if not chunk_id:
        return None
    document_id = row.get("full_doc_id")
    raw_metadata = row.get("metadata")
    metadata: tuple[tuple[str, Any], ...] = ()
    if isinstance(raw_metadata, Mapping):
        metadata_map = cast(Mapping[object, Any], raw_metadata)
        metadata = tuple((str(name), value) for name, value in metadata_map.items())
    workspace = row.get("_workspace")
    return PassageItem(
        chunk_id=str(chunk_id),
        reference_id=str(row.get("reference_id") or ""),
        text=str(row.get("content") or ""),
        source=SourceRef(
            kind=CORPUS,
            name=str(row.get("file_path") or ""),
            document_id=document_id
            if isinstance(document_id, str) and document_id.strip()
            else None,
            metadata=metadata,
        ),
        page=_integer(row.get("page_number")),
        relevance=_number(row.get("relevance_score")),
        visual=_visual(row),
        provenance=Provenance(None if workspace is None else str(workspace)),
    )


def _visual(row: Mapping[str, Any]) -> VisualRef | None:
    mime_type = row.get("image_mime_type")
    raw_sidecar = row.get("sidecar")
    pixels = bool(row.get("image_data"))
    recorded = bool(row.get("_has_visual_asset"))
    sidecar = cast(Mapping[object, Any], raw_sidecar) if isinstance(raw_sidecar, Mapping) else None
    sidecar_type = sidecar.get("type") if sidecar is not None else None
    sidecar_id = sidecar.get("id") if sidecar is not None else None
    if not (pixels or recorded or mime_type is not None or sidecar is not None):
        return None
    return VisualRef(
        mime_type=None if mime_type is None else str(mime_type),
        pixels=pixels,
        recorded=recorded,
        sidecar_type=sidecar_type if isinstance(sidecar_type, str) else None,
        sidecar_id=sidecar_id if isinstance(sidecar_id, str) else None,
    )


def _integer(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _number(value: object) -> float | None:
    return value if isinstance(value, int | float) and not isinstance(value, bool) else None


__all__ = ["corpus_evidence"]
