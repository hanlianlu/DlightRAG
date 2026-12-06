# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The embedding clients one process leases, built one way (ADR 0127, Decision 4).

LightRAG's workspaces embed on the revision a Run is pinned to, and Memory embeds on the head's.
Both ask here for the client of an embedding's settings, so every revision that names the same
ones has one client, built one way, wherever it is called from. A client holds the key it was built
with, so it is named by those settings and a keyed digest of that key: a rotated key is a new entry
that the next call builds while the old one is retired, and a revoked Connection retires the
clients of its embedding, since no call is coming that would replace them.
"""

from collections.abc import Callable

from dlightrag.engine.ai.bindings import Bindings, ConnectionRevokedError
from dlightrag.engine.ai.client_cache import ClientCache, ClientKey, Lease
from dlightrag.engine.ai.embedding import MultimodalEmbedder
from dlightrag.engine.ai.settings import EmbeddingSettings


class EmbeddingClients:
    """The process's embedding clients, and the one way they are built from bindings."""

    def __init__(self, *, build: Callable[[EmbeddingSettings], MultimodalEmbedder]) -> None:
        self._build = build
        self._leased: ClientCache[MultimodalEmbedder] = ClientCache()

    def new(self, settings: EmbeddingSettings) -> MultimodalEmbedder:
        """A client its caller owns and closes, for what must be asked of the provider before a
        workspace exists (the image probe) and the space it embeds in."""
        return self._build(settings)

    def settings_of(self, bindings: Bindings) -> EmbeddingSettings:
        """The embedding with the key its Connection holds now. A Connection found revoked has its
        clients let go of, since no call is coming that would replace them."""
        try:
            return bindings.embedding()
        except ConnectionRevokedError:
            # The options name the embedding without a key, so what the Connection built is found.
            gone = ClientKey.of(bindings.embedding_options()).use
            self._leased.retire(lambda key: key.use == gone)
            raise

    def lease(self, settings: EmbeddingSettings) -> Lease[MultimodalEmbedder]:
        """The client for ``settings``, on loan until released, built if the cache has none for
        them and the key they hold."""
        return self._leased.lease(ClientKey.of(settings), lambda: self._build(settings))

    async def aclose(self) -> None:
        """Close every client, leased or not, once what calls them is closed."""
        await self._leased.aclose()


__all__ = ["EmbeddingClients"]
