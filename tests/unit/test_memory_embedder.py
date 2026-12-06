# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Memory's embedder: the Model Bindings head's embedding, read at each call (ADR 0127)."""

import asyncio
from collections.abc import Sequence
from types import SimpleNamespace
from typing import cast

import pytest
from dlightrag_memory.errors import EmbeddingUnavailableError
from dlightrag_memory.ports import vector_space

from dlightrag.application.memory.embedder import HeadMemoryEmbedder
from dlightrag.application.model_connections.registry import (
    ModelConnectionRevoked,
    ModelSecretsUnreadable,
)
from dlightrag.engine.ai.bindings import NoModelConfiguredError, pinned_to
from dlightrag.engine.ai.client_cache import ClientCacheClosedError
from dlightrag.engine.ai.embedding import MultimodalEmbedder
from dlightrag.engine.ai.settings import EmbeddingSettings
from tests.support.model_connections import (
    Deployment,
    embedding_clients,
    lightrag_models,
    ring,
    secret,
)


class _Calls:
    """The embedder a call was given: its settings, and whether it was closed after."""

    def __init__(self) -> None:
        self.settings: list[EmbeddingSettings] = []
        self.closed = 0
        self.fail: Exception | None = None
        self._closes: asyncio.Queue[None] = asyncio.Queue()

    async def next_close(self) -> None:
        """Wait for the next client the cache lets go of, which it closes from a task of its own."""
        async with asyncio.timeout(5):
            await self._closes.get()

    def build(self, settings: EmbeddingSettings) -> MultimodalEmbedder:
        self.settings.append(settings)
        return cast(MultimodalEmbedder, self)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self.fail is not None:
            raise self.fail
        return [[1.0, 0.0] for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [0.0, 1.0]

    async def embed_texts(
        self, texts: Sequence[str], *, context: str = "document"
    ) -> list[list[float]]:
        return await self.embed_documents(texts)

    async def aclose(self) -> None:
        self.closed += 1
        self._closes.put_nowait(None)


async def test_a_deployment_with_no_head_has_no_space_and_embeds_nothing() -> None:
    deployment = await Deployment().start()
    calls = _Calls()
    embedder = HeadMemoryEmbedder(deployment.registry, clients=embedding_clients(calls.build))

    assert (embedder.dim, embedder.embedding_fingerprint, embedder.relevance_floor) == (
        0,
        "none",
        None,
    )
    with pytest.raises(NoModelConfiguredError):
        await embedder.embed_documents(["a fact"])
    assert calls.settings == []


async def test_the_space_is_the_models_name_and_dimension_whoever_serves_it() -> None:
    deployment = await Deployment().start()
    await deployment.publish_embedding()
    embedder = HeadMemoryEmbedder(deployment.registry, clients=embedding_clients(_Calls().build))
    assert (embedder.dim, embedder.embedding_fingerprint) == (8, vector_space("embed-model", 8))

    # A second account for the same model is the same space.
    other = (
        await deployment.service.create(
            name="voyage-second", base_url=None, secret=secret("sk-second"), actor="admin"
        )
    ).connection_id
    await deployment.publish_embedding(connection=other)
    assert embedder.embedding_fingerprint == vector_space("embed-model", 8)

    # Another model, even at the dimension, is another space; so is the same model at another.
    await deployment.publish_embedding(model="embed-model-2")
    assert embedder.embedding_fingerprint == vector_space("embed-model-2", 8)
    await deployment.publish_embedding(dim=16)
    assert (embedder.dim, embedder.embedding_fingerprint) == (16, vector_space("embed-model", 16))


async def test_the_relevance_floor_is_the_models_calibration() -> None:
    deployment = await Deployment().start()
    embedder = HeadMemoryEmbedder(deployment.registry, clients=embedding_clients(_Calls().build))
    await deployment.publish_embedding(model="voyage-multimodal-3.5", dim=1024)
    assert embedder.relevance_floor == 0.35
    await deployment.publish_embedding(model="an-uncalibrated-model", dim=1024)
    assert embedder.relevance_floor is None


async def test_a_rotation_reaches_the_next_call_and_a_revoked_connection_fails_it() -> None:
    deployment = await Deployment().start()
    await deployment.publish_embedding()
    calls = _Calls()
    embedder = HeadMemoryEmbedder(deployment.registry, clients=embedding_clients(calls.build))
    voyage = deployment.ids["voyage"]
    assert deployment.connections_store.listener is not None

    assert await embedder.embed_documents(["a fact"]) == [[1.0, 0.0]]
    assert await embedder.embed_query("what") == [0.0, 1.0]
    await deployment.service.rotate(voyage, secret=secret("sk-new"), use=None, actor="admin")
    await deployment.connections_store.listener()
    await embedder.embed_documents(["a fact"])

    # A client per key, not per call; the one the rotation replaced is closed.
    assert [item.api_key for item in calls.settings] == ["sk-voyage", "sk-new"]
    await calls.next_close()
    assert calls.closed == 1
    await deployment.service.revoke(voyage, actor="admin")
    await deployment.connections_store.listener()
    with pytest.raises(ModelConnectionRevoked):
        await embedder.embed_documents(["a fact"])
    # The space does not need a key: a revoked Connection leaves what Memory is stored in.
    assert embedder.embedding_fingerprint == vector_space("embed-model", 8)
    assert len(calls.settings) == 2
    # Nothing is coming that would replace the revoked Connection's client: it is let go of.
    await calls.next_close()
    assert calls.closed == 2


async def test_a_call_leases_one_client_across_calls_and_a_failing_call_keeps_it() -> None:
    deployment = await Deployment().start()
    await deployment.publish_embedding()
    calls = _Calls()
    clients = embedding_clients(calls.build)
    embedder = HeadMemoryEmbedder(deployment.registry, clients=clients)

    await embedder.embed_documents(["a fact"])
    calls.fail = ConnectionError("the provider is down")
    with pytest.raises(ConnectionError):
        await embedder.embed_documents(["a fact"])
    calls.fail = None
    await embedder.embed_query("what")

    # Built once and never closed by a call, so a recall pays for no client and no new connection.
    assert (len(calls.settings), calls.closed) == (1, 0)
    await clients.aclose()
    assert calls.closed == 1
    with pytest.raises(ClientCacheClosedError):
        await embedder.embed_documents(["a fact"])


async def test_memory_and_a_workspace_lease_the_same_client_for_the_same_revision_and_key() -> None:
    deployment = await Deployment().start()
    await deployment.publish_embedding()
    calls = _Calls()
    clients = embedding_clients(calls.build)
    embedder = HeadMemoryEmbedder(deployment.registry, clients=clients)
    head = deployment.registry.head()
    assert head is not None

    await embedder.embed_documents(["a fact"])
    space = SimpleNamespace(
        model="embed-model",
        dim=8,
        input_modality="text",
        supports_images=False,
        supports_asymmetric=True,
        fingerprint=None,
    )
    pinned = lightrag_models(deployment.registry, embeddings=clients).pinned_embedder(
        cast(MultimodalEmbedder, space)
    )
    with pinned_to(head.revision):
        await pinned.embed_texts(["a fact"])

    assert [item.api_key for item in calls.settings] == ["sk-voyage"]


async def test_recall_degrades_where_the_connection_is_out_and_a_write_keeps_the_error() -> None:
    deployment = await Deployment().start()
    await deployment.publish_embedding()
    calls = _Calls()
    embedder = HeadMemoryEmbedder(deployment.registry, clients=embedding_clients(calls.build))
    await deployment.service.revoke(deployment.ids["voyage"], actor="admin")
    assert deployment.connections_store.listener is not None
    await deployment.connections_store.listener()

    with pytest.raises(EmbeddingUnavailableError) as unavailable:
        await embedder.embed_query("what")
    assert isinstance(unavailable.value.__cause__, ModelConnectionRevoked)
    with pytest.raises(ModelConnectionRevoked):
        await embedder.embed_documents(["a fact"])
    assert calls.settings == []


async def test_recall_degrades_where_the_keys_cannot_be_opened_and_a_write_defers() -> None:
    deployment = await Deployment(ring("gone", "gone")).start()
    await deployment.publish_embedding()
    embedder = HeadMemoryEmbedder(deployment.registry, clients=embedding_clients(_Calls().build))

    with pytest.raises(EmbeddingUnavailableError):
        await embedder.embed_query("what")
    with pytest.raises(ModelSecretsUnreadable):
        await embedder.embed_documents(["a fact"])


async def test_the_embedder_tells_a_subscriber_when_the_head_moves() -> None:
    deployment = await Deployment().start()
    embedder = HeadMemoryEmbedder(deployment.registry, clients=embedding_clients(_Calls().build))
    heard: list[int] = []
    embedder.on_change(lambda: heard.append(embedder.dim))

    await deployment.publish_embedding()
    await deployment.publish_embedding(dim=16)

    assert heard == [8, 16]
