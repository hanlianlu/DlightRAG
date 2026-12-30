# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Filtered storage wrappers for metadata-aware in-filtering.

Wraps the two LightRAG collaborators a document scope has to reach: ``chunks_vdb``
for the vector leg, and the ``text_chunks`` KV store for the knowledge-graph legs.
Uses contextvars for async-safe per-request state — concurrent requests don't
interfere, and ingest/delete paths run outside the retrieval scope so LightRAG's
mutation reads pass through unchanged.

Metadata filtering is a hard adapter-level in-filter constraint, not a
post-filter hint.
"""

import asyncio
import contextvars
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from dlightrag.engine.rag.retrieval.models import MetadataScope
from dlightrag.engine.rag.retrieval.ports import ChunkVectorStore, ScopedChunkReader

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class MetadataFilterStats:
    """Per-request facts the scoped legs report back to the retrieval trace."""

    kg_chunks_dropped: int = 0
    vector_strategy: str | None = None
    bm25_strategy: bool = False
    graph_strategy: bool = False
    vector_candidate_shortfall: int | None = None
    bm25_candidate_shortfall: int | None = None
    visibility_shortfall: int | None = None


# Per-request filter state (async-safe: each coroutine gets its own value)
_active_filter: contextvars.ContextVar[MetadataScope | None] = contextvars.ContextVar(
    "_active_filter", default=None
)
_active_stats: contextvars.ContextVar[MetadataFilterStats | None] = contextvars.ContextVar(
    "_active_stats", default=None
)


@dataclass(slots=True)
class _QueryEmbeddingFlight:
    """One shielded background embedding batch shared by zero or more waiters."""

    keys: tuple[tuple[Any, str], ...]
    owned: dict[tuple[Any, str], asyncio.Future[list[float]]]
    task: asyncio.Task[None] | None = None
    waiters: int = 0


@dataclass(frozen=True, slots=True)
class _QueryEmbeddingEntry:
    future: asyncio.Future[list[float]]
    flight: _QueryEmbeddingFlight


_active_query_embeddings: contextvars.ContextVar[
    dict[tuple[Any, str], _QueryEmbeddingEntry] | None
] = contextvars.ContextVar("_active_query_embeddings", default=None)


def current_filter_stats() -> MetadataFilterStats | None:
    """Stats sink for the active scope, or None outside a retrieval request."""
    return _active_stats.get()


def _consume_flight_task(task: asyncio.Task[None]) -> None:
    if not task.cancelled():
        task.exception()


@asynccontextmanager
async def query_embedding_scope() -> AsyncIterator[None]:
    """Share identical query embeddings across concurrent retrieval legs in one request.

    Parallel ``mode="hybrid"`` and ``mode="naive"`` LightRAG legs (and federated
    workspaces sharing one embedding space) request the same query string; this
    request-scoped singleflight cache lets them reuse one embedding API call
    without touching LightRAG internals.
    """
    if _active_query_embeddings.get() is not None:
        yield
        return
    cache: dict[tuple[Any, str], _QueryEmbeddingEntry] = {}
    token = _active_query_embeddings.set(cache)
    try:
        yield
    finally:
        seen_tasks: set[asyncio.Task[None]] = set()
        for entry in cache.values():
            task = entry.flight.task
            if task is not None and not task.done() and task not in seen_tasks:
                seen_tasks.add(task)
                task.cancel()
        _active_query_embeddings.reset(token)


async def deduplicated_query_embeddings(
    namespace: Any,
    texts: list[str],
    embed_batch: Callable[[list[str]], Awaitable[list[list[float]]]],
) -> list[list[float]]:
    """Resolve ``texts`` through the active request-scoped query-embedding cache if present.

    Each missing batch executes in a waiter-refcounted background task so cancelling one
    caller never aborts or poisons uncancelled sibling legs/workspaces sharing the same
    cached future. The background task is cancelled only when every active waiter cancels.
    """
    cache = _active_query_embeddings.get()
    if cache is None or not texts:
        return await embed_batch(texts)

    loop = asyncio.get_running_loop()
    keys = [(namespace, text) for text in texts]
    missing_texts: list[str] = []
    missing_keys: list[tuple[Any, str]] = []
    owned: dict[tuple[Any, str], asyncio.Future[list[float]]] = {}
    entries: list[_QueryEmbeddingEntry] = []
    new_flight: _QueryEmbeddingFlight | None = None

    for text, key in zip(texts, keys, strict=True):
        existing = cache.get(key)
        if existing is None:
            if new_flight is None:
                new_flight = _QueryEmbeddingFlight(keys=(), owned=owned)
            future: asyncio.Future[list[float]] = loop.create_future()
            entry = _QueryEmbeddingEntry(future=future, flight=new_flight)
            cache[key] = entry
            owned[key] = future
            missing_texts.append(text)
            missing_keys.append(key)
            entries.append(entry)
        else:
            entries.append(existing)

    if new_flight is not None:
        new_flight.keys = tuple(missing_keys)

        async def _run_flight(flight: _QueryEmbeddingFlight) -> None:
            try:
                computed = await embed_batch(missing_texts)
                if len(computed) != len(missing_keys):
                    raise RuntimeError(
                        f"Expected {len(missing_keys)} query embeddings, got {len(computed)}"
                    )
            except BaseException as exc:  # noqa: BLE001 - release every waiter
                for key, fut in flight.owned.items():
                    current = cache.get(key)
                    if current is not None and current.future is fut:
                        cache.pop(key, None)
                    if not fut.done():
                        fut.set_exception(exc)
                        # Retrieve exception on the owner side so an unawaited sibling
                        # never logs "Future exception was never retrieved".
                        fut.exception()
                return
            for key, vector in zip(missing_keys, computed, strict=True):
                fut = flight.owned[key]
                if not fut.done():
                    fut.set_result(list(vector))

        task = asyncio.create_task(_run_flight(new_flight), name="query-embedding-singleflight")
        task.add_done_callback(_consume_flight_task)
        new_flight.task = task

    awaited_flights: list[_QueryEmbeddingFlight] = []
    seen_flight_ids: set[int] = set()
    for entry in entries:
        if not entry.future.done() and id(entry.flight) not in seen_flight_ids:
            seen_flight_ids.add(id(entry.flight))
            entry.flight.waiters += 1
            awaited_flights.append(entry.flight)

    try:
        return [list(await asyncio.shield(entry.future)) for entry in entries]
    finally:
        for flight in awaited_flights:
            flight.waiters -= 1
            if flight.waiters == 0 and flight.task is not None and not flight.task.done():
                for key, fut in flight.owned.items():
                    current = cache.get(key)
                    if current is not None and current.future is fut:
                        cache.pop(key, None)
                flight.task.cancel()


@asynccontextmanager
async def metadata_filter_scope(
    scope: MetadataScope | None,
) -> AsyncIterator[MetadataFilterStats]:
    """Activate visibility and an optional metadata filter for one retrieval.

    Within this context, chunk queries enforce the publication barrier and, when
    ``scope`` is present, restrict results to that document scope. The yielded
    stats record the strategies used by retrieval legs that actually run.
    """
    stats = MetadataFilterStats()
    filter_token = _active_filter.set(scope)
    stats_token = _active_stats.set(stats)
    try:
        yield stats
    finally:
        _active_filter.reset(filter_token)
        _active_stats.reset(stats_token)


class FilteredVectorStorage:
    """Wrap LightRAG chunk queries with the always-on visibility barrier.

    Visibility (and an optional user metadata scope) is pushed into the vector
    search itself, so a hidden document never takes a place in the top ``k``.
    """

    def __init__(
        self,
        original: Any,
        embedding_func: Callable[..., Any],
        *,
        chunk_vectors: ChunkVectorStore,
    ) -> None:
        self._original = original
        self._embedding_func = embedding_func
        self._chunk_vectors = chunk_vectors

    async def query(
        self, query: str | Any, top_k: int, query_embedding: list[float] | None = None
    ) -> list[dict[str, Any]]:
        """Query under visibility plus the optional request metadata scope."""
        scope = _active_filter.get()
        if scope is not None and not scope:
            return []

        if query_embedding is None:
            if isinstance(query, str):
                embeddings = await self._embedding_func([query], context="query")
                emb = embeddings[0]
                query_embedding = emb.tolist() if hasattr(emb, "tolist") else list(emb)
            else:
                query_embedding = query
        if query_embedding is None:
            raise RuntimeError("Filtered vector search requires a query embedding")
        rows = await self._chunk_vectors.search(
            query_embedding,
            scope=scope,
            top_k=top_k,
        )
        stats = _active_stats.get()
        if stats is not None:
            shortfall = max(0, int(top_k) - len(rows))
            if shortfall:
                stats.visibility_shortfall = shortfall
        return rows

    def __getattr__(self, name: str) -> Any:
        """Proxy all other attributes to original (table_name, workspace, etc.)."""
        return getattr(self._original, name)


class FilteredChunkStore:
    """Wraps LightRAG's text_chunks KV store so a document scope reaches the KG legs.

    LightRAG's entity and relation legs never vector-search for their chunks: they
    read the chunk ids baked into graph nodes at ingest time and resolve them by
    primary key, so the chunks_vdb in-filter cannot see them. Under an active
    scope this wrapper replaces the KV ``get_by_ids`` round trip with one scoped
    chunk read that fuses the chunk fetch and the metadata guard in the database,
    returning the same positional list with ``None`` for missing or out-of-scope
    ids — the storage's own contract every caller already zips against.

    Filtering the vector lookup that *selects* those ids is not an option: LightRAG
    reads a short result from chunks_vdb.get_vectors_by_ids as storage corruption
    and falls back to an unfiltered ranking method.
    """

    def __init__(
        self,
        original: Any,
        *,
        scoped_reader: ScopedChunkReader,
    ) -> None:
        self._original = original
        self._scoped_reader = scoped_reader

    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any] | None]:
        stats = _active_stats.get()
        if stats is None:
            # This wrapper is installed on LightRAG's own KV collaborator. Its
            # ingest, rollback, and delete paths are outside product retrieval
            # and must retain the upstream storage contract unchanged.
            return await self._original.get_by_ids(ids)

        scope = _active_filter.get()
        rows: list[dict[str, Any] | None]
        if scope is not None and not scope:
            rows = [None] * len(ids)
        else:
            rows = await self._scoped_reader.read_scoped(scope, list(ids))
        dropped = sum(1 for row in rows if row is None)
        if dropped:
            stats.kg_chunks_dropped += dropped
            logger.info(
                "Visibility/metadata scope returned no chunk for %d of %d graph-referenced id(s)",
                dropped,
                len(ids),
            )
        stats.graph_strategy = True
        return rows

    def __getattr__(self, name: str) -> Any:
        """Proxy all other attributes to original (global_config, embedding_func, etc.)."""
        return getattr(self._original, name)
