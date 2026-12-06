# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A publication does not move the space the stored vectors live in (ADR 0127, Decision 4)."""

from types import SimpleNamespace
from typing import Any

import pytest
from lightrag.config_store import EmbeddingBaseline

from dlightrag.application.model_connections.bindings import ModelBindings
from dlightrag.application.model_connections.embedding import CorpusEmbedding, EmbeddingGuard
from dlightrag.application.model_connections.publication import ModelBindingsRejected
from tests.support.model_connections import (
    Deployment,
    MemoryHeldEmbeddings,
    ProviderCalls,
    fake_providers,
    secret,
)


@pytest.fixture(autouse=True)
def providers(monkeypatch: pytest.MonkeyPatch) -> ProviderCalls:
    return fake_providers(monkeypatch)


def embedding_of(document: ModelBindings, **changes: Any) -> ModelBindings:
    stated = document.model_dump(mode="json")
    stated["embedding"].update(changes)
    return ModelBindings.model_validate(stated)


async def test_a_corpus_that_holds_another_space_refuses_each_workspace_and_target_that_differs(
    providers: ProviderCalls,
) -> None:
    deployment = await Deployment().start()
    deployment.held.baselines = [
        CorpusEmbedding("sales", "entities", "old-model", 8),
        CorpusEmbedding("sales", "relationships", "embed-model", 8),
        CorpusEmbedding("sales", "chunks", "old-model", 8),
        CorpusEmbedding("ops", "chunks", "embed-model", 16),
    ]

    with pytest.raises(ModelBindingsRejected) as refused:
        await deployment.admin.publish(deployment.document(), expected_revision=None, actor="admin")

    assert {item.step for item in refused.value.items} == {"embedding"}
    reasons = [item.reason.split(":")[0] for item in refused.value.items]
    assert reasons == [
        "workspace 'sales', entities",
        "workspace 'sales', chunks",
        "workspace 'ops', chunks",
    ]
    assert "dlightrag-rebuild-vdb" in refused.value.items[0].reason
    # Refused before any call was made, and nothing was published.
    assert providers.embeddings == [] and deployment.registry.head_revision is None


async def test_what_does_not_change_the_space_is_published() -> None:
    deployment = await Deployment().start()
    # A record that states no dimension names only its model; the same model on another Connection
    # is the same space.
    deployment.held.baselines = [CorpusEmbedding("sales", "chunks", "embed-model", None)]
    gateway = await deployment.service.create(
        name="gateway", base_url=None, secret=secret("sk-gateway"), actor="admin"
    )
    document = embedding_of(deployment.document(), connection=gateway.connection_id)

    published = await deployment.admin.publish(document, expected_revision=None, actor="admin")

    assert published.revision == document.revision


async def test_memory_refuses_another_dimension_and_accepts_another_model_of_the_same() -> None:
    deployment = await Deployment().start()
    deployment.held.memory = 8
    document = deployment.document()

    with pytest.raises(ModelBindingsRejected) as refused:
        await deployment.admin.publish(
            embedding_of(document, dim=16), expected_revision=None, actor="admin"
        )
    (item,) = refused.value.items
    assert item.step == "embedding" and "Memory" in item.reason

    other_model = embedding_of(document, model="other-embed-model")
    published = await deployment.admin.publish(other_model, expected_revision=None, actor="admin")
    assert published.revision == other_model.revision


async def test_a_restore_is_guarded_as_a_publication_is() -> None:
    deployment = await Deployment().start()
    first = deployment.document()
    second = embedding_of(first, dim=16)
    await deployment.admin.publish(first, expected_revision=None, actor="admin")
    await deployment.admin.publish(second, expected_revision=first.revision, actor="admin")
    deployment.held.baselines = [CorpusEmbedding("sales", "chunks", "embed-model", 16)]

    with pytest.raises(ModelBindingsRejected) as refused:
        await deployment.admin.restore(
            first.revision, expected_revision=second.revision, actor="admin"
        )

    assert [item.step for item in refused.value.items] == ["embedding"]
    assert deployment.registry.head_revision == second.revision


@pytest.mark.parametrize(
    ("recorded", "model", "dim"),
    [
        (("embed-model", 8), "embed-model", 8),
        (("embed-model", 8), "embed-model", 16),
        (("embed-model", 8), "other-model", 8),
        (("embed-model", None), "embed-model", 16),
        (("embed-model", None), "other-model", 8),
    ],
)
async def test_the_guard_refuses_what_lightrag_refuses_at_a_workspaces_start(
    recorded: tuple[str, int | None], model: str, dim: int
) -> None:
    held = MemoryHeldEmbeddings()
    held.baselines = [CorpusEmbedding("w", "chunks", *recorded)]
    baseline = EmbeddingBaseline(model=recorded[0], dim=recorded[1], origin="probe")
    configured = SimpleNamespace(model_name=model, embedding_dim=dim)
    document = embedding_of((await Deployment().start()).document(), model=model, dim=dim)

    refused = await EmbeddingGuard(held).refusals(document.embedding)

    assert bool(refused) is baseline.differs_from(configured)
