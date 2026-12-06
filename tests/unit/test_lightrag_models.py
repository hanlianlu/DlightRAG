# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""LightRAG's model functions resolve the Model Bindings revision each call is pinned to."""

import asyncio
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, priority_limit_async_func_call

from dlightrag.engine.ai.bindings import (
    BindingsSource,
    ConnectionRevokedError,
    EmbeddingSpaceChangedError,
    UnpinnedModelCallError,
    pinned_to,
)
from dlightrag.engine.ai.client_cache import ClientCacheClosedError
from dlightrag.engine.ai.settings import EmbeddingSettings, ModelSettings
from dlightrag.engine.rag.lightrag import models as lightrag_models_module
from dlightrag.engine.rag.lightrag.models import LightRagModels, cache_identity
from tests.support.model_connections import (
    StaticBindings,
    StaticBindingsSource,
    embedding_clients,
    lightrag_models,
)

_ROLES = ("default", "extract", "keyword", "query", "vlm")


class _Completion:
    """A chat client that says which model and key it was built for, and whether it was closed."""

    built: list[_Completion] = []

    def __init__(self, settings: ModelSettings, **_: object) -> None:
        self.settings = settings
        self.closed = False
        self.was_closed = asyncio.Event()
        _Completion.built.append(self)

    async def __call__(self, messages: list[dict[str, Any]], **_: object) -> str:
        return f"{self.settings.model}:{self.settings.api_key}"

    async def aclose(self) -> None:
        self.closed = True
        self.was_closed.set()


class _Embedder:
    """An embedding client that says which key it was built with."""

    built: list[_Embedder] = []

    def __init__(self, settings: EmbeddingSettings) -> None:
        self.settings = settings
        self.model, self.dim = settings.model, settings.dim
        self.input_modality = "text"
        self.supports_images = False
        self.supports_asymmetric = True
        self.fingerprint = None
        self.closed = False
        self.was_closed = asyncio.Event()
        _Embedder.built.append(self)

    async def embed_texts(
        self, texts: list[str], *, context: str = "document"
    ) -> list[list[float]]:
        return [[float(len(self.settings.api_key or ""))] * self.dim for _ in texts]

    async def aclose(self) -> None:
        self.closed = True
        self.was_closed.set()


async def retired(client: _Completion | _Embedder) -> None:
    """Wait for the cache to close ``client``, which it does from a task of its own once the last
    lease is released: for the event the client sets, not for a number of loop turns."""
    async with asyncio.timeout(5):
        await client.was_closed.wait()


@pytest.fixture(autouse=True)
def fake_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    _Completion.built.clear()
    _Embedder.built.clear()
    monkeypatch.setattr(lightrag_models_module, "CompletionModel", _Completion)


def build_models(source: BindingsSource) -> LightRagModels:
    return lightrag_models(source, embeddings=embedding_clients(_Embedder))


def _revision(revision: str, model: str, key: str = "key") -> StaticBindings:
    return StaticBindings(
        ModelSettings(provider="openai", model=model, api_key=key), revision=revision
    )


def _source(*revisions: StaticBindings) -> StaticBindingsSource:
    source = StaticBindingsSource()
    for revision in revisions:
        source.publish(revision)
    return source


async def test_a_call_runs_on_the_revision_it_is_pinned_to_not_the_head() -> None:
    source = _source(_revision("sha256:a", "model-a"), _revision("sha256:b", "model-b"))
    models = build_models(source)
    complete = models.llm_func("extract")

    with pinned_to("sha256:a"):
        assert await complete("question") == "model-a:key"
    with pinned_to("sha256:b"):
        assert await complete("question") == "model-b:key"
    # b is the head; a Run that was pinned to a is still on a.
    with pinned_to("sha256:a"):
        assert await complete("question") == "model-a:key"


@pytest.mark.parametrize("role", _ROLES)
async def test_a_call_with_no_pin_raises_instead_of_following_the_head(role: str) -> None:
    models = build_models(_source(_revision("sha256:a", "model-a")))

    with pytest.raises(UnpinnedModelCallError):
        await models.llm_func(role)("question")  # type: ignore[arg-type]

    assert _Completion.built == []


async def test_an_embedding_with_no_pin_raises_for_every_way_it_is_asked() -> None:
    models = build_models(_source(_revision("sha256:a", "model-a")))
    embedder = models.pinned_embedder(_Embedder(EmbeddingSettings(model="embed", dim=3)))  # type: ignore[arg-type]

    for call in (
        embedder.embed_texts(["text"]),
        embedder.embed_index_fused([("text", None)]),  # type: ignore[list-item]
        embedder.embed_query_images([]),
    ):
        with pytest.raises(UnpinnedModelCallError):
            await call

    assert len(_Embedder.built) == 1  # only the reference the workspace was built from


async def test_the_pin_crosses_lightrags_worker_queue() -> None:
    """LightRAG copies the caller's context when it enqueues a call, so the dispatcher a worker
    runs finds the pin of whoever enqueued it, whichever calls share the queue."""
    source = _source(_revision("sha256:a", "model-a"), _revision("sha256:b", "model-b"))
    queued = priority_limit_async_func_call(2, llm_timeout=5, queue_name="test")(
        build_models(source).llm_func("extract")
    )

    async def ask(revision: str) -> str:
        with pinned_to(revision):
            return await queued("question")

    try:
        answers = await asyncio.gather(*(ask(r) for r in ("sha256:a", "sha256:b") * 3))
        with pytest.raises(UnpinnedModelCallError):
            await queued("question")
    finally:
        await cast(Any, queued).shutdown()

    assert answers == ["model-a:key", "model-b:key"] * 3


async def test_a_rotated_key_reaches_the_next_call_and_a_revoked_connection_fails_it() -> None:
    revision = _revision("sha256:a", "model-a", key="key-1")
    models = build_models(_source(revision))
    complete = models.llm_func("extract")

    with pinned_to("sha256:a"):
        assert await complete("question") == "model-a:key-1"
        revision.default = ModelSettings(provider="openai", model="model-a", api_key="key-2")
        assert await complete("question") == "model-a:key-2"
        # The client the rotation replaced is closed once nothing leases it.
        await retired(_Completion.built[0])
        assert [(c.settings.api_key, c.closed) for c in _Completion.built] == [
            ("key-1", True),
            ("key-2", False),
        ]
        revision.fail_with = ConnectionRevokedError("revoked")
        with pytest.raises(ConnectionRevokedError):
            await complete("question")
        # Nothing is coming that would replace the revoked Connection's client: it is let go of.
        await retired(_Completion.built[1])


async def test_revisions_over_two_connections_share_two_clients_whatever_the_use() -> None:
    """Eight revisions and five uses each are forty leases, more than the cache keeps if each
    revision and use were a client: they are two, one per Connection, built once and never closed."""
    revisions = [
        StaticBindings(
            ModelSettings(model="m", api_key=f"key-{n % 2}", connection_id=f"connection-{n % 2}"),
            revision=f"sha256:{n}",
        )
        for n in range(8)
    ]
    models = build_models(_source(*revisions))

    for revision in revisions:
        with pinned_to(revision.revision):
            for role in _ROLES:
                await models.llm_func(role)("question")  # type: ignore[arg-type]

    assert [client.settings.connection_id for client in _Completion.built] == [
        "connection-0",
        "connection-1",
    ]
    assert not any(client.closed for client in _Completion.built)


async def test_a_revoked_connection_lets_go_of_the_client_its_revisions_shared() -> None:
    first, second = _revision("sha256:a", "model-a"), _revision("sha256:b", "model-a")
    complete = build_models(_source(first, second)).llm_func("extract")
    for pin in ("sha256:a", "sha256:b"):
        with pinned_to(pin):
            await complete("question")
    assert len(_Completion.built) == 1

    second.fail_with = ConnectionRevokedError("revoked")
    with pinned_to("sha256:b"), pytest.raises(ConnectionRevokedError):
        await complete("question")

    # The first revision's calls ran on that client too, and nothing will replace it.
    await retired(_Completion.built[0])


async def test_a_revoked_embedding_connection_lets_go_of_its_client() -> None:
    revision = _revision("sha256:a", "m").with_uses(
        embedding=EmbeddingSettings(model="embed", dim=3, api_key="key-1")
    )
    embedder = build_models(_source(revision)).pinned_embedder(
        _Embedder(EmbeddingSettings(model="embed", dim=3))  # type: ignore[arg-type]
    )

    with pinned_to("sha256:a"):
        await embedder.embed_texts(["x"])
        revision.fail_embedding = ConnectionRevokedError("revoked")
        with pytest.raises(ConnectionRevokedError):
            await embedder.embed_texts(["x"])

    await retired(_Embedder.built[-1])
    assert _Embedder.built[-1].settings.api_key == "key-1"


async def test_closing_the_models_closes_every_client_even_one_in_use() -> None:
    revision = _revision("sha256:a", "model-a").with_uses(
        embedding=EmbeddingSettings(model="embed", dim=3, api_key="key-1")
    )
    models = build_models(_source(revision))
    embedding = models.pinned_embedder(_Embedder(EmbeddingSettings(model="embed", dim=3)))  # type: ignore[arg-type]

    with pinned_to("sha256:a"):
        await models.llm_func("extract")("question")
        await embedding.embed_texts(["x"])
    leased = models.embeddings.lease(EmbeddingSettings(model="embed", dim=3, api_key="k"))
    await models.aclose()

    # The chat clients are the models' to close; the embedding clients are the process's, which
    # it closes once Memory, the other one that leases them, is closed too.
    assert [client.closed for client in _Completion.built] == [True]
    assert [client.closed for client in _Embedder.built[1:]] == [False, False]
    await models.embeddings.aclose()
    # The reference the workspace was built from is its own to close; the leased ones are closed.
    assert [client.closed for client in _Embedder.built[1:]] == [True, True]
    leased.release()
    with pytest.raises(ClientCacheClosedError):
        models.embeddings.lease(EmbeddingSettings(model="embed", dim=3))


async def test_the_embedding_is_the_workspaces_but_its_connection_is_the_pinned_revisions() -> None:
    first = _revision("sha256:a", "m").with_uses(
        embedding=EmbeddingSettings(model="embed", dim=3, api_key="key-1")
    )
    second = _revision("sha256:b", "m").with_uses(
        embedding=EmbeddingSettings(model="embed", dim=3, api_key="key-22")
    )
    models = build_models(_source(first, second))
    embedder = models.pinned_embedder(_Embedder(EmbeddingSettings(model="embed", dim=3)))  # type: ignore[arg-type]

    with pinned_to("sha256:a"):
        assert await embedder.embed_texts(["x"]) == [[5.0] * 3]
        first._embedding = EmbeddingSettings(model="embed", dim=3, api_key="key-333")
        assert await embedder.embed_texts(["x"]) == [[7.0] * 3]
    with pinned_to("sha256:b"):
        assert await embedder.embed_texts(["x"]) == [[6.0] * 3]


@pytest.mark.parametrize("changed", [{"model": "another"}, {"dim": 4}])
async def test_a_revision_that_embeds_in_another_space_is_refused(changed: dict[str, Any]) -> None:
    """A query vector from another model of the same dimension raises no error anywhere, it
    just retrieves the wrong chunks: so the call is refused before it embeds anything."""
    other = _revision("sha256:b", "m").with_uses(
        embedding=EmbeddingSettings(**{"model": "embed", "dim": 3, **changed})
    )
    models = build_models(_source(other))
    embedder = models.pinned_embedder(_Embedder(EmbeddingSettings(model="embed", dim=3)))  # type: ignore[arg-type]

    with pinned_to("sha256:b"), pytest.raises(EmbeddingSpaceChangedError):
        await embedder.embed_texts(["x"])

    assert len(_Embedder.built) == 1  # only the reference the workspace was built from


class _Instance:
    """The part of a LightRAG instance whose cache identity follows the head."""

    def __init__(self, *, fail: bool = False) -> None:
        self.identities: dict[str, dict[str, str]] = {}
        self.fail = fail

    def set_role_llm_metadata(self, role: str, **metadata: str) -> None:
        if self.fail:
            raise RuntimeError("storage gone")
        self.identities[role] = metadata


async def test_a_workspace_follows_the_head_for_its_cache_identity() -> None:
    source = _source(_revision("sha256:a", "model-a"))
    models = build_models(source)
    broken, followed = _Instance(fail=True), _Instance()

    models.follow(broken)
    models.follow(followed)
    assert followed.identities["extract"] == {
        "binding": "openai",
        "model": "model-a",
        "host": "",
    }

    source.publish(_revision("sha256:b", "model-b"))
    await models.head_changed()
    # One workspace that cannot take the identity does not keep the others from it.
    assert {role: i["model"] for role, i in followed.identities.items()} == dict.fromkeys(
        ("extract", "keyword", "query", "vlm"), "model-b"
    )

    models.unfollow(followed)
    source.publish(_revision("sha256:c", "model-c"))
    await models.head_changed()
    assert followed.identities["extract"]["model"] == "model-b"


async def test_a_deployment_that_lost_its_head_leaves_every_identity_as_it_was() -> None:
    source = _source(_revision("sha256:a", "model-a"))
    models = build_models(source)
    followed = _Instance()
    models.follow(followed)

    source.unconfigure()
    await models.head_changed()

    assert followed.identities["extract"]["model"] == "model-a"


async def test_lightrags_cache_identity_is_the_heads_without_rebuilding_a_queue(
    tmp_path: Path,
) -> None:
    """The identity LightRAG partitions its LLM cache by is read from the roles' metadata when an
    operation starts. Setting only that leaves every role's queue as it is, so a call an
    operation in flight is yet to make still finds it open (``update_llm_role_config`` retires it)."""
    source = _source(_revision("sha256:a", "model-a"))
    models: LightRagModels = build_models(source)

    async def embed(texts: list[str], **_: object) -> Any:
        return np.zeros((len(texts), 4))

    lightrag = LightRAG(
        working_dir=str(tmp_path),
        llm_model_func=models.llm_func("default"),
        embedding_func=EmbeddingFunc(embedding_dim=4, max_token_size=8, func=embed, model_name="e"),
        role_llm_configs=models.role_configs(source.head()),  # type: ignore[arg-type]
    )
    models.follow(lightrag)
    queues = dict(lightrag.role_llm_funcs)

    def identity() -> dict[str, str]:
        found = lightrag._build_global_config()["llm_cache_identities"]["extract"]
        return {key: found[key] for key in ("binding", "model", "host")}

    assert identity() == cache_identity(ModelSettings(provider="openai", model="model-a"))
    source.publish(_revision("sha256:b", "model-b"))
    await models.head_changed()

    assert identity()["model"] == "model-b"
    assert lightrag.role_llm_funcs == queues
