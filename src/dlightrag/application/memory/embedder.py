# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Memory's embedder is the Model Bindings head's embedding, read at each call (ADR 0127).

What Memory needs to know of the embedding is the space its vectors are in, the model and
dimension (``vector_space``), and that is the head's assignment, read with no key: it is how the
schema is set up, and what a row is stored under. What a call needs is the Connection, and that
is opened for the call, so a rotation reaches the next one and a revoked Connection fails it. A
deployment with no head has no space: ``dim`` is 0, and Memory serves its exact and sparse legs
alone, as it does with no embedder at all.

Memory follows the head and not a Run's pin, because the embedding space is the data's. The client
behind a call is leased from the process's embedding clients, which LightRAG's workspaces lease
from too: it is keyed by the embedding's settings and the key its Connection holds, so a recall
does not build a client and open a connection of its own, a rotation is a new client for the next
call, and a revoked Connection lets go of its clients.
"""

from collections.abc import Callable, Sequence
from typing import Protocol

from dlightrag_memory.errors import EmbeddingUnavailableError
from dlightrag_memory.ports import Vector, vector_space

from dlightrag.application.model_connections.bindings import EmbeddingAssignment
from dlightrag.application.model_connections.registry import (
    HeadSubscriber,
    ModelSecretsUnreadable,
    ResolvedBindings,
)
from dlightrag.engine.ai.bindings import ConnectionRevokedError, NoModelConfiguredError
from dlightrag.engine.ai.client_cache import Lease
from dlightrag.engine.ai.embedding import MultimodalEmbedder
from dlightrag.engine.ai.embedding_clients import EmbeddingClients
from dlightrag.engine.ai.providers.embed_providers import get_embed_provider

#: The space a deployment with no embedding is in, which no row carries.
_NO_SPACE = "none"


class EmbeddingHead(Protocol):
    """Where the embedding is read from: the Model Bindings registry."""

    def head(self) -> ResolvedBindings | None: ...

    def on_head_change(self, subscriber: HeadSubscriber) -> None: ...


class HeadMemoryEmbedder:
    """Satisfies Memory's ``TextEmbedder`` with whatever embedding the head names now."""

    def __init__(self, bindings: EmbeddingHead, *, clients: EmbeddingClients) -> None:
        self._bindings = bindings
        self._clients = clients

    def _assignment(self) -> EmbeddingAssignment | None:
        head = self._bindings.head()
        return None if head is None else head.document.embedding

    @property
    def dim(self) -> int:
        """The head's dimension, or ``0`` where there is none."""
        assignment = self._assignment()
        return 0 if assignment is None else assignment.dim

    @property
    def embedding_fingerprint(self) -> str:
        """The space the head's embedding is in: its model and dimension, whichever Connection,
        gateway or account serves it."""
        assignment = self._assignment()
        return _NO_SPACE if assignment is None else vector_space(assignment.model, assignment.dim)

    @property
    def relevance_floor(self) -> float | None:
        assignment = self._assignment()
        if assignment is None:
            return None
        return (
            get_embed_provider(assignment.provider).capabilities(assignment.model).relevance_floor
        )

    def on_change(self, subscriber: Callable[[], None]) -> None:
        """Tell ``subscriber`` when the head moves, or the keys it needs open or close."""

        async def notify() -> None:
            subscriber()

        self._bindings.on_head_change(notify)

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Vector]:
        """What a write embeds with: a Connection that cannot be used fails the write as it is."""
        with self._lease() as embedder:
            return await embedder.embed_documents(texts)

    async def embed_query(self, text: str) -> Vector:
        """What recall embeds with: a Connection that was revoked, or whose keys cannot be
        opened, is not the query's fault, and recall serves without the dense leg."""
        try:
            lease = self._lease()
        except (ConnectionRevokedError, ModelSecretsUnreadable) as exc:
            raise EmbeddingUnavailableError(type(exc).__name__) from exc
        with lease as embedder:
            return await embedder.embed_query(text)

    def _lease(self) -> Lease[MultimodalEmbedder]:
        """The client for this call, from the head and the keys the process holds now. It reads
        the head in the same step as the call starts, so the space it reports is the one the call
        embeds in. Raises where there is no head, where its Connection was revoked, and where the
        key ring cannot open its keys."""
        head = self._bindings.head()
        if head is None:
            raise NoModelConfiguredError
        return self._clients.lease(self._clients.settings_of(head))


__all__ = ["EmbeddingHead", "HeadMemoryEmbedder"]
