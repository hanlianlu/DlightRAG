# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Unified retrieval orchestration for LightRAG mix + DlightRAG BM25 and visual legs."""

import asyncio
import logging
from collections import Counter
from collections.abc import Sequence
from typing import Any

from dlightrag.engine.ai.bindings import MODEL_CALL_REFUSALS
from dlightrag.engine.rag.retrieval.filtering import (
    metadata_filter_scope,
    query_embedding_scope,
)
from dlightrag.engine.rag.retrieval.fusion import (
    format_bm25_top,
    rrf_fuse,
)
from dlightrag.engine.rag.retrieval.models import (
    ContextRow,
    MetadataFilter,
    MetadataScope,
)
from dlightrag.engine.rag.retrieval.ports import BM25Search, MetadataScopeStore, RetrievalBackend
from dlightrag.engine.rag.retrieval.results import (
    RetrievalResult,
)
from dlightrag.engine.rag.retrieval.visual import (
    DirectVisualRetriever,
    PreparedVisualQuery,
    VisualEmbeddingDomain,
)

logger = logging.getLogger(__name__)


def _chunk_ids(chunks: list[ContextRow]) -> set[str]:
    return {
        str(chunk_id) for chunk in chunks if (chunk_id := chunk.get("chunk_id") or chunk.get("id"))
    }


def _multi_source_count(rankings: list[list[ContextRow]]) -> int:
    """Chunks more than one leg retrieved — the agreement RRF rewards."""
    hits: Counter[str] = Counter()
    for ranking in rankings:
        hits.update(_chunk_ids(ranking))
    return sum(1 for count in hits.values() if count > 1)


def _scope_trace(scope: MetadataScope | None) -> dict[str, Any]:
    """The one trace vocabulary for a resolved metadata scope."""
    if scope is None:
        return {
            "metadata_match_exists": None,
            "metadata_candidate_count": None,
            "metadata_candidate_count_exact": None,
            "metadata_candidate_count_lower_bound": None,
        }
    return {
        "metadata_match_exists": scope.doc_exists,
        "metadata_candidate_count": scope.candidate_count,
        "metadata_candidate_count_exact": scope.candidate_count_exact,
        # A capped probe is a lower bound; it is never rendered as an exact total.
        "metadata_candidate_count_lower_bound": (
            scope.render_candidate_count() if not scope.candidate_count_exact else None
        ),
    }


class UnifiedRetriever:
    """Run retrieval-wide metadata filtering, the retrieval legs, and fusion.

    The legs stay independent until one RRF pass: pre-merging any pair would
    collapse its two votes into one and distort the ranks the survivors carry
    into fusion.
    """

    def __init__(
        self,
        *,
        backend: RetrievalBackend,
        bm25: BM25Search | None,
        stores: MetadataScopeStore,
        visual: DirectVisualRetriever | None = None,
        rrf_k: int = 60,
    ) -> None:
        self._backend = backend
        self._bm25 = bm25
        self._visual = visual
        self._stores = stores
        self._rrf_k = rrf_k

    @property
    def visual_embedding_domain(self) -> VisualEmbeddingDomain | None:
        """Expose the enabled direct-visual compatibility domain."""
        return self._visual.embedding_domain if self._visual is not None else None

    async def prepare_visual_query(
        self, query_image_blocks: list[dict[str, Any]]
    ) -> PreparedVisualQuery | None:
        """Prepare query images without touching this workspace's vector store."""
        if self._visual is None:
            return None
        return await self._visual.prepare(query_image_blocks)

    async def aretrieve(
        self,
        query: str,
        *,
        metadata_filter: MetadataFilter | None = None,
        metadata_filter_source: str | None = None,
        bm25_query: str | None = None,
        hl_keywords: Sequence[str] = (),
        ll_keywords: Sequence[str] = (),
        top_k: int | None = None,
        chunk_top_k: int | None = None,
        prepared_visual_query: PreparedVisualQuery | None = None,
        query_image_blocks: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> RetrievalResult:
        scope = await self._resolve_candidates(metadata_filter)
        trace: dict[str, Any] = {
            "metadata_filter_source": metadata_filter_source,
            **_scope_trace(scope),
            "metadata_filter_relaxed": False,
        }
        if scope is not None and not scope:
            if metadata_filter_source == "llm_inferred":
                scope = None
                trace["metadata_filter_relaxed"] = True
            else:
                trace["strict_filter_empty"] = True
                return RetrievalResult(trace=trace)

        chunk_candidate_limit = chunk_top_k or top_k
        lexical_query = bm25_query or query
        backend_kwargs = dict(kwargs)
        if hl_keywords:
            backend_kwargs["hl_keywords"] = tuple(hl_keywords)
        if ll_keywords:
            backend_kwargs["ll_keywords"] = tuple(ll_keywords)
        use_separated_legs = callable(getattr(type(self._backend), "aretrieve_legs", None))
        async with metadata_filter_scope(scope) as filter_stats, query_embedding_scope():
            if use_separated_legs:
                lightrag_task: asyncio.Task[Any] = asyncio.create_task(
                    self._backend.aretrieve_legs(  # type: ignore[attr-defined]
                        query,
                        mode="mix",
                        top_k=top_k,
                        chunk_top_k=chunk_top_k,
                        **backend_kwargs,
                    )
                )
            else:
                lightrag_task = asyncio.create_task(
                    self._backend.aretrieve(
                        query,
                        mode="mix",
                        top_k=top_k,
                        chunk_top_k=chunk_top_k,
                        **backend_kwargs,
                    )
                )
            bm25_task = (
                asyncio.create_task(
                    self._bm25.search(
                        lexical_query,
                        scope=scope,
                        top_k=chunk_candidate_limit,
                    )
                )
                if self._bm25 is not None
                else None
            )
            visual_task: asyncio.Task[list[ContextRow]] | None = None
            if self._visual is not None:
                if prepared_visual_query is not None:
                    visual_task = asyncio.create_task(
                        self._visual.search_prepared(prepared_visual_query)
                    )
                elif query_image_blocks:
                    # Convenience path below the typed prepared boundary for
                    # direct engine callers. Application retrieval never uses it.
                    visual_task = asyncio.create_task(self._visual.search(query_image_blocks))

            all_tasks: list[asyncio.Task[Any]] = [
                task for task in (lightrag_task, bm25_task, visual_task) if task is not None
            ]
            lightrag_error: Exception | None = None
            bm25_error: Exception | None = None
            visual_error: Exception | None = None
            separated_legs: tuple[list[ContextRow], list[ContextRow]] | None = None
            try:
                try:
                    raw_backend_output = await lightrag_task
                    if use_separated_legs:
                        lightrag_result = raw_backend_output.result
                        separated_legs = (
                            raw_backend_output.vector_chunks,
                            raw_backend_output.kg_chunks,
                        )
                    else:
                        lightrag_result = raw_backend_output
                except MODEL_CALL_REFUSALS:
                    # No degradation answers a model call that was refused: the Run ends or defers.
                    raise
                except Exception as exc:
                    lightrag_error = exc
                    if bm25_task is None:
                        logger.error(
                            "LightRAG retrieval failed and BM25 is disabled",
                            exc_info=True,
                        )
                        raise
                    logger.warning(
                        "LightRAG retrieval failed; falling back to BM25-only",
                        exc_info=True,
                    )
                    lightrag_result = RetrievalResult(
                        trace={
                            "lightrag_error": True,
                            "lightrag_error_type": type(exc).__name__,
                        },
                    )

                try:
                    bm25_chunks = await bm25_task if bm25_task is not None else []
                except MODEL_CALL_REFUSALS:
                    raise
                except Exception as exc:
                    bm25_error = exc
                    bm25_chunks = []
                    logger.warning("BM25 retrieval failed; continuing without BM25", exc_info=True)

                if lightrag_error is not None and bm25_error is not None:
                    raise lightrag_error from bm25_error

                try:
                    visual_chunks = await visual_task if visual_task is not None else []
                except MODEL_CALL_REFUSALS:
                    raise
                except Exception as exc:
                    visual_error = exc
                    visual_chunks = []
                    logger.warning(
                        "Direct visual retrieval failed; continuing without visual leg",
                        exc_info=True,
                    )
            finally:
                for task in all_tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*all_tasks, return_exceptions=True)

        trace.update(getattr(lightrag_result, "trace", {}) or {})
        trace["bm25_enabled"] = self._bm25 is not None
        trace["bm25_query"] = lexical_query if self._bm25 is not None else None
        trace["metadata_kg_chunks_dropped"] = filter_stats.kg_chunks_dropped
        trace["visibility_shortfall"] = filter_stats.visibility_shortfall
        strategies = [
            strategy
            for strategy in (
                filter_stats.vector_strategy,
                "bm25" if filter_stats.bm25_strategy else None,
                "scoped_graph" if filter_stats.graph_strategy else None,
            )
            if strategy
        ]
        trace["metadata_execution_strategy"] = "+".join(strategies) if strategies else None
        shortfall: dict[str, int] = {}
        if filter_stats.vector_candidate_shortfall is not None:
            shortfall["vector"] = filter_stats.vector_candidate_shortfall
        if filter_stats.bm25_candidate_shortfall is not None:
            shortfall["bm25"] = filter_stats.bm25_candidate_shortfall
        trace["metadata_candidate_shortfall"] = shortfall or None
        if bm25_error is not None:
            trace["bm25_error_type"] = type(bm25_error).__name__
        if visual_error is not None:
            trace["direct_visual_error_type"] = type(visual_error).__name__
        trace["bm25_chunk_count"] = len(bm25_chunks)
        trace["direct_visual_chunk_count"] = len(visual_chunks)
        lightrag_mix_chunks = lightrag_result.contexts.get("chunks", [])
        trace["lightrag_mix_chunk_count"] = len(lightrag_mix_chunks)
        if separated_legs is not None:
            vector_chunks, kg_chunks = separated_legs
            trace["lightrag_vector_chunk_count"] = len(vector_chunks)
            trace["lightrag_kg_chunk_count"] = len(kg_chunks)
            candidate_legs: tuple[list[ContextRow], ...] = (
                vector_chunks,
                kg_chunks,
                visual_chunks,
                bm25_chunks,
            )
        else:
            candidate_legs = (lightrag_mix_chunks, visual_chunks, bm25_chunks)
        rankings = [ranking for ranking in candidate_legs if ranking]
        fused = rrf_fuse(rankings, k=self._rrf_k)
        lightrag_result.contexts["chunks"] = fused
        trace["fused_chunk_count"] = len(fused)
        if scope is not None and metadata_filter_source == "llm_inferred" and not fused:
            relaxed = await self.aretrieve(
                query,
                metadata_filter=None,
                metadata_filter_source=None,
                bm25_query=bm25_query,
                hl_keywords=hl_keywords,
                ll_keywords=ll_keywords,
                top_k=top_k,
                chunk_top_k=chunk_top_k,
                prepared_visual_query=prepared_visual_query,
                query_image_blocks=query_image_blocks,
                **kwargs,
            )
            relaxed.trace["metadata_filter_source"] = metadata_filter_source
            relaxed.trace.update(_scope_trace(scope))
            relaxed.trace["metadata_filter_relaxed"] = True
            return relaxed
        trace["fused_multi_source_count"] = _multi_source_count(rankings)
        logger.info(
            "[Retriever] mix: bm25_enabled=%s bm25_query=%r filter_source=%s "
            "metadata_scope=%s filter_relaxed=%s kg_chunks_dropped=%d "
            "execution_strategy=%s candidate_shortfall=%s "
            "lightrag_mix_chunks=%d visual_chunks=%d bm25_chunks=%d fused_chunks=%d "
            "multi_source=%d bm25_top=%s",
            self._bm25 is not None,
            lexical_query if self._bm25 is not None else None,
            metadata_filter_source,
            f"{scope.render_candidate_count()}chunk" if scope is not None else "all",
            trace.get("metadata_filter_relaxed", False),
            filter_stats.kg_chunks_dropped,
            trace.get("metadata_execution_strategy"),
            trace.get("metadata_candidate_shortfall"),
            trace["lightrag_mix_chunk_count"],
            trace["direct_visual_chunk_count"],
            trace["bm25_chunk_count"],
            trace["fused_chunk_count"],
            trace["fused_multi_source_count"],
            format_bm25_top(bm25_chunks),
        )
        lightrag_result.trace = trace
        return lightrag_result

    async def _resolve_candidates(
        self, metadata_filter: MetadataFilter | None
    ) -> MetadataScope | None:
        """Resolve filter facts without materializing document ids across the store seam."""
        if metadata_filter is None or metadata_filter.is_empty():
            return None
        scope = await self._stores.resolve_scope(metadata_filter)
        logger.info(
            "[MetadataPath] filters matched_any=%s candidate_chunks=%s filename_mode=%s",
            scope.doc_exists,
            scope.render_candidate_count(),
            scope.filename_mode,
        )
        return scope
