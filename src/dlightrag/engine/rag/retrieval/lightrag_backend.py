# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""LightRAG dual-leg retrieval backend (separate KG hybrid + dense naive legs)."""

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from lightrag import QueryParam
from lightrag.constants import DEFAULT_CHUNK_TOP_K, DEFAULT_TOP_K

from dlightrag.engine.ai.bindings import MODEL_CALL_REFUSALS
from dlightrag.engine.rag.retrieval.fusion import rrf_fuse
from dlightrag.engine.rag.retrieval.models import ContextRow
from dlightrag.engine.rag.retrieval.references import canonicalize_reference_ids
from dlightrag.engine.rag.retrieval.results import (
    RetrievalResult,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LightRAGRetrievalLegs:
    """Separated LightRAG retrieval legs paired with their RetrievalResult."""

    result: RetrievalResult
    vector_chunks: list[ContextRow]
    kg_chunks: list[ContextRow]


class LightRAGMixBackend:
    """RetrievalBackend over a LightRAG instance with independent KG and vector legs.

    Calls LightRAG's public ``aquery_data`` twice in parallel:
    - ``mode="hybrid"`` for Knowledge Graph entities, relationships, references,
      and KG-linked chunks (forwarding pre-extracted ``hl_keywords`` / ``ll_keywords``
      so LightRAG's ``get_keywords_from_query`` skips its own keyword LLM call);
    - ``mode="naive"`` for pure dense-vector chunk retrieval.

    Returning both rankings separately on ``RetrievalResult.chunk_legs`` prevents
    LightRAG's internal ``mix`` round-robin collapse and pre-truncation before
    ``UnifiedRetriever`` runs RRF across all independent legs.
    """

    def __init__(
        self,
        *,
        lightrag: Any,
        stores: Any,
        max_entity_tokens: int = 6000,
        max_relation_tokens: int = 8000,
        max_total_tokens: int = 40000,
    ) -> None:
        self._lightrag = lightrag
        self._stores = stores
        self._max_entity_tokens = max_entity_tokens
        self._max_relation_tokens = max_relation_tokens
        self._max_total_tokens = max_total_tokens

    async def aretrieve(
        self,
        query: str,
        *,
        mode: str = "mix",
        top_k: int | None = None,
        chunk_top_k: int | None = None,
        hl_keywords: Sequence[str] = (),
        ll_keywords: Sequence[str] = (),
        **kwargs: Any,
    ) -> RetrievalResult:
        legs = await self.aretrieve_legs(
            query,
            mode=mode,
            top_k=top_k,
            chunk_top_k=chunk_top_k,
            hl_keywords=hl_keywords,
            ll_keywords=ll_keywords,
            **kwargs,
        )
        return legs.result

    async def aretrieve_legs(
        self,
        query: str,
        *,
        mode: str = "mix",
        top_k: int | None = None,
        chunk_top_k: int | None = None,
        hl_keywords: Sequence[str] = (),
        ll_keywords: Sequence[str] = (),
        **kwargs: Any,
    ) -> LightRAGRetrievalLegs:
        del mode, kwargs
        limit = chunk_top_k or top_k or DEFAULT_CHUNK_TOP_K
        effective_top_k = top_k or DEFAULT_TOP_K

        effective_hl = [str(kw).strip() for kw in hl_keywords if str(kw).strip()]
        effective_ll = [str(kw).strip() for kw in ll_keywords if str(kw).strip()]
        # LightRAG mode="hybrid" skips keyword extraction whenever either list is non-empty,
        # which would leave relationships_vdb or entities_vdb with an empty query if only one
        # side is supplied. Mirror the provided side so both KG indexes receive query terms.
        if effective_hl and not effective_ll:
            effective_ll = list(effective_hl)
        elif effective_ll and not effective_hl:
            effective_hl = list(effective_ll)

        kg_param = QueryParam(
            mode="hybrid",
            top_k=effective_top_k,
            chunk_top_k=limit,
            max_entity_tokens=self._max_entity_tokens,
            max_relation_tokens=self._max_relation_tokens,
            max_total_tokens=self._max_total_tokens,
            hl_keywords=effective_hl,
            ll_keywords=effective_ll,
            enable_rerank=False,
        )
        vector_param = QueryParam(
            mode="naive",
            top_k=effective_top_k,
            chunk_top_k=limit,
            max_entity_tokens=self._max_entity_tokens,
            max_relation_tokens=self._max_relation_tokens,
            max_total_tokens=self._max_total_tokens,
            enable_rerank=False,
        )

        kg_outcome, vector_outcome = await asyncio.gather(
            self._lightrag.aquery_data(query, param=kg_param),
            self._lightrag.aquery_data(query, param=vector_param),
            return_exceptions=True,
        )

        for outcome in (kg_outcome, vector_outcome):
            if isinstance(outcome, BaseException) and not isinstance(outcome, Exception):
                raise outcome
            if isinstance(outcome, MODEL_CALL_REFUSALS):
                raise outcome

        kg_error = kg_outcome if isinstance(kg_outcome, Exception) else None
        vector_error = vector_outcome if isinstance(vector_outcome, Exception) else None
        if kg_error is not None and vector_error is not None:
            raise kg_error from vector_error

        trace: dict[str, Any] = {}
        if kg_error is not None:
            logger.warning(
                "LightRAG hybrid KG leg failed; continuing with dense vector leg",
                exc_info=kg_error,
            )
            trace["lightrag_kg_error_type"] = type(kg_error).__name__
            kg_raw: dict[str, Any] = {}
        else:
            kg_raw = kg_outcome if isinstance(kg_outcome, dict) else {}

        if vector_error is not None:
            logger.warning(
                "LightRAG naive vector leg failed; continuing with KG hybrid leg",
                exc_info=vector_error,
            )
            trace["lightrag_vector_error_type"] = type(vector_error).__name__
            vector_raw: dict[str, Any] = {}
        else:
            vector_raw = vector_outcome if isinstance(vector_outcome, dict) else {}

        kg_data = kg_raw.get("data") or {}
        vector_data = vector_raw.get("data") or {}

        kg_chunks = self._chunks_from_lightrag(kg_data.get("chunks", []))[:limit]
        vector_chunks = self._chunks_from_lightrag(vector_data.get("chunks", []))[:limit]

        kg_references = kg_data.get("references") or []
        vector_references = vector_data.get("references") or []
        kg_chunks, vector_chunks = self._canonicalize_legs(
            kg_chunks,
            vector_chunks,
            kg_references=kg_references,
            vector_references=vector_references,
        )

        kg_context_chunks = [self._to_context_chunk(c) for c in kg_chunks]
        vector_context_chunks = [self._to_context_chunk(c) for c in vector_chunks]
        rankings = [leg for leg in (vector_context_chunks, kg_context_chunks) if leg]
        combined_chunks = (
            rrf_fuse(rankings) if len(rankings) > 1 else (rankings[0] if rankings else [])
        )

        entities = kg_data.get("entities", [])
        relationships = kg_data.get("relationships", [])

        kg_status = kg_raw.get("status")
        vector_status = vector_raw.get("status")
        overall_status = (
            "success"
            if kg_status == "success" or vector_status == "success"
            else (kg_status or vector_status)
        )
        trace.update(
            {
                "lightrag_status": overall_status,
                "lightrag_kg_status": kg_status,
                "lightrag_vector_status": vector_status,
                "lightrag_kg_chunk_count": len(kg_context_chunks),
                "lightrag_vector_chunk_count": len(vector_context_chunks),
                "lightrag_chunk_count": len(combined_chunks),
                "lightrag_entity_count": len(entities),
                "lightrag_relationship_count": len(relationships),
            }
        )

        result = RetrievalResult(
            contexts={
                "entities": entities,
                "relationships": relationships,
                "chunks": combined_chunks,
            },
            trace=trace,
        )
        return LightRAGRetrievalLegs(
            result=result,
            vector_chunks=vector_context_chunks,
            kg_chunks=kg_context_chunks,
        )

    @staticmethod
    def _canonicalize_legs(
        kg_chunks: list[ContextRow],
        vector_chunks: list[ContextRow],
        *,
        kg_references: list[dict[str, Any]],
        vector_references: list[dict[str, Any]],
    ) -> tuple[list[ContextRow], list[ContextRow]]:
        """Assign non-colliding document reference_ids across KG and vector legs.

        KG entities and relationships already cite ``kg_references``, so when KG
        returned references we seed with them and clear the vector leg's
        independent local numbering before canonicalization.
        """
        if kg_references or kg_chunks:
            seed = kg_references
            vector_for_canon = [{**chunk, "reference_id": ""} for chunk in vector_chunks]
        else:
            seed = vector_references
            vector_for_canon = list(vector_chunks)

        canonical = canonicalize_reference_ids(
            [*kg_chunks, *vector_for_canon],
            references=seed,
        )
        split = len(kg_chunks)
        return canonical[:split], canonical[split:]

    @staticmethod
    def _to_context_chunk(chunk: ContextRow) -> ContextRow:
        context_chunk: ContextRow = {
            "chunk_id": chunk["chunk_id"],
            "reference_id": chunk.get("reference_id", ""),
            "file_path": chunk.get("file_path", ""),
            "content": chunk.get("content", ""),
            "image_data": chunk.get("image_data"),
            "image_mime_type": chunk.get("image_mime_type"),
            "relevance_score": chunk.get("relevance_score"),
        }
        if chunk.get("full_doc_id"):
            context_chunk["full_doc_id"] = chunk["full_doc_id"]
        if chunk.get("page_number") is not None:
            context_chunk["page_number"] = chunk["page_number"]
        if chunk.get("sidecar") is not None:
            context_chunk["sidecar"] = chunk["sidecar"]
        if chunk.get("sidecar_location") is not None:
            context_chunk["sidecar_location"] = chunk["sidecar_location"]
        return context_chunk

    @staticmethod
    def _chunks_from_lightrag(rows: list[ContextRow]) -> list[ContextRow]:
        chunks: list[ContextRow] = []
        seen: set[str] = set()
        for raw in rows:
            cid = raw.get("chunk_id") or raw.get("id")
            if not cid or cid in seen:
                continue
            seen.add(cid)
            chunk = {
                "chunk_id": cid,
                "content": raw.get("content", ""),
                "reference_id": str(raw.get("reference_id", "")),
                "file_path": raw.get("file_path", ""),
                "relevance_score": (
                    raw.get("score") if raw.get("score") is not None else raw.get("distance")
                ),
            }
            for key in ("full_doc_id", "sidecar", "sidecar_location", "page_number"):
                if raw.get(key) is not None:
                    chunk[key] = raw[key]
            chunks.append(chunk)
        return chunks
