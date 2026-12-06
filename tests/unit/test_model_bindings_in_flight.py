# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A publication while work is in flight moves new work and none that is under way (ADR 0127).

An Answer, a Retrieval and an ingestion each hold a revision they were accepted with. The head
moves while all three are between two model calls: each goes on to finish on its own revision,
whose Connection's current key it still reads, and the work accepted after the publication takes
the new head. The registry is the real one, over the in-memory stores; the model endpoints are
fakes that say which model and key they were built for.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest
from lightrag.utils import priority_limit_async_func_call

from dlightrag.application.answer.model_runtime import (
    AnswerModelRuntime,
    AnswerModelRuntimeSettings,
)
from dlightrag.application.corpus_admin.mutations import CorpusMutationExecutor
from dlightrag.application.model_connections.bindings import ModelBindings
from dlightrag.application.retrieval.service import (
    RetrievalService,
    RetrievalSettings,
)
from dlightrag.engine.ai.bindings import Bindings, pinned_bindings
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import EmbeddingSettings
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY, NoopTelemetry
from dlightrag.engine.rag.lightrag import models as lightrag_models
from dlightrag.engine.rag.lightrag.models import LightRagModels
from dlightrag.engine.rag.retrieval.models import RetrievalOptions
from dlightrag.engine.rag.retrieval.results import RetrievalResult
from dlightrag.engine.runtime.records import Succeeded
from tests.support.model_connections import (
    Deployment,
    StaticRerankers,
    bindings_document,
    embedding_clients,
    fake_providers,
    secret,
)
from tests.support.workspace_leases import leasing

_RUN_ID = "0199a0a0-0000-7000-8000-000000000001"
_NO_CORPUS = Path("/nonexistent/dlightrag-test/corpus")


class _Model:
    """A chat client that answers with the model and key it was built for."""

    def __init__(self, settings: Any, **_: object) -> None:
        self.settings = settings

    async def __call__(self, **_: object) -> str:
        return f"{self.settings.model}|{self.settings.api_key}"

    async def aclose(self) -> None:
        return None


class _Embedder:
    """An embedding client that answers with the key it was built for."""

    def __init__(self, settings: EmbeddingSettings, **_: object) -> None:
        self.settings = settings
        self.model, self.dim = settings.model, settings.dim
        self.input_modality, self.supports_images = "text", False
        self.supports_asymmetric, self.fingerprint = False, None

    async def embed_texts(self, texts: list[str], *, context: str = "document") -> list[Any]:
        return [self.settings.api_key]

    async def aclose(self) -> None:
        return None


class _Session:
    def __init__(self, revision: str) -> None:
        self.prepared_input = {
            "action": "ingest",
            "workspace": "default",
            "track_id": f"dlightrag-corpus-{_RUN_ID}",
            "source": {"source_type": "s3", "bucket": "documents", "replace": False},
            "staged_sources": [],
            "model_bindings_revision": revision,
        }
        self.owner_id, self.run_id = "default", _RUN_ID
        self.handoff_started, self.checkpoint = False, None

    async def checkpoint_state(self, checkpoint: Any, *, phase: str | None = None) -> None:
        self.checkpoint = dict(checkpoint)

    async def begin_handoff(self, checkpoint: Any) -> None:
        self.handoff_started = True

    async def enter_phase(self, phase: str) -> None:
        return None


class _Planner:
    async def plan(self, query: str, **_: object) -> Any:
        return SimpleNamespace(
            standalone_query=query,
            metadata_filter=None,
            metadata_filter_source=None,
            bm25_query=None,
            outcome="planned",
        )


class _Planners:
    def planner_for(self, bindings: object, model_profile: object | None = None) -> _Planner:
        return _Planner()

    async def aclose(self) -> None:
        return None


class _Instance:
    """The part of a workspace's LightRAG whose cache identity follows the head."""

    def __init__(self) -> None:
        self.models: dict[str, str] = {}

    def set_role_llm_metadata(self, role: str, **metadata: str) -> None:
        self.models[role] = metadata["model"]


def _second_revision(deployment: Deployment) -> ModelBindings:
    """The next publication: another chat model for the default and the extract role."""
    document = bindings_document(
        chat=deployment.ids["chat"], voyage=deployment.ids["voyage"], exa=deployment.ids["exa"]
    )
    document["chat"]["default"]["model"] = "chat-model-2"
    document["chat"]["roles"]["extract"]["model"] = "chat-model-2"
    return ModelBindings.model_validate(document)


async def test_a_publication_in_flight_moves_new_work_and_none_under_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_providers(monkeypatch)
    monkeypatch.setattr(lightrag_models, "CompletionModel", _Model)
    monkeypatch.setattr("dlightrag.application.answer.model_runtime.ToolModel", _Model)
    deployment = await Deployment().start()
    registry = deployment.registry
    first = deployment.document()
    await deployment.publish_directly(first)
    lightrag = LightRagModels(
        bindings=registry,
        scheduler=ModelScheduler(max_concurrency=4),
        telemetry=NOOP_TELEMETRY,
        embeddings=embedding_clients(_Embedder),
    )
    registry.on_head_change(lightrag.head_changed)
    instance = _Instance()
    lightrag.follow(instance)
    head = registry.head()
    assert head is not None
    space = lightrag.pinned_embedder(cast(Any, _Embedder(head.embedding())))

    under_way = {name: asyncio.Event() for name in ("answer", "retrieval", "ingestion")}
    published = asyncio.Event()

    async def hold(name: str) -> None:
        """Work that has made one call, and waits for the publication before its next."""
        under_way[name].set()
        await published.wait()

    # An Answer: the tool model a Run holds across its turns.
    answers = AnswerModelRuntime(
        settings=AnswerModelRuntimeSettings(query_image_limit=3),
        scheduler=ModelScheduler(max_concurrency=4),
        telemetry=NOOP_TELEMETRY,
        answer_image_policy=lambda _profile: Mock(),
        vlm_image_policy=lambda _profile: Mock(),
        vlm_profile=lambda _bindings: ModelProfile(context_window_tokens=10_000),
    )

    async def answer(pinned: Bindings) -> tuple[Any, Any]:
        turns = answers.live_tool_model(pinned, "query")
        first_turn = await turns(messages=[])
        await hold("answer")
        return first_turn, await turns(messages=[])

    # A Retrieval: LightRAG's keyword extraction and its query embedding, both made after the
    # publication, inside a search that began before it.
    class Workspace:
        async def aretrieve(self, query: str, **_: object) -> RetrievalResult:
            await hold("retrieval")
            keyword = await lightrag.llm_func("keyword")(query)
            (embedding_key,) = await space.embed_texts([query])
            return RetrievalResult(trace={"keyword": keyword, "embedding_key": embedding_key})

    pool = AsyncMock()
    pool.acquire.return_value = Workspace()
    retrieval = RetrievalService(
        rerankers=StaticRerankers(),
        pool=pool,
        planners=cast(Any, _Planners()),
        schema_lookup=AsyncMock(return_value={}),
        image_preparer=AsyncMock(return_value=[]),
        projector=Mock(),
        settings=RetrievalSettings(
            default_top_k=8, default_chunk_top_k=5, timeout_seconds=30, query_image_limit=4
        ),
        telemetry=NoopTelemetry(),
        bindings=registry,
        model_profile_for_role=lambda _bindings, _role: ModelProfile(context_window_tokens=1000),
    )

    async def search(pinned: Bindings) -> tuple[str, str]:
        result = await retrieval.retrieve_result(
            "q", bindings=pinned, workspaces=("default",), retrieval=RetrievalOptions()
        )
        return result.trace["keyword"], result.trace["embedding_key"]

    # An ingestion: the drain's extraction calls go through LightRAG's own worker queue.
    ingested: list[str] = []

    async def drain(*_args: object, **_kwargs: object) -> dict[str, Any]:
        extract = priority_limit_async_func_call(2, llm_timeout=5, queue_name="extract")(
            lightrag.llm_func("extract")
        )
        try:
            ingested.append(await extract("document"))
            await hold("ingestion")
            ingested.append(await extract("document"))
        finally:
            await cast(Any, extract).shutdown()
        return {"processed": 1, "errors": [], "results": [{"doc_id": "doc-1", "chunks": ["c"]}]}

    @asynccontextmanager
    async def write_gate(_workspace: str) -> AsyncIterator[None]:
        yield

    workspace = SimpleNamespace(
        aingest=drain,
        lightrag=SimpleNamespace(aget_docs_by_track_id=AsyncMock(return_value={})),
    )
    executor = CorpusMutationExecutor(
        pool=cast(Any, leasing(SimpleNamespace(acquire=AsyncMock(return_value=workspace)))),
        maintenance=cast(Any, SimpleNamespace(workspace_write_gate=write_gate)),
        store=cast(Any, SimpleNamespace(record_corpus_window=AsyncMock(return_value=True))),
        corpus_root=_NO_CORPUS,
        workspace_exists=AsyncMock(return_value=True),
        bindings=registry,
    )

    # Three kinds of work, each accepted on the first revision and each between two calls.
    work = [
        asyncio.create_task(answer(await pinned_bindings(registry, first.revision))),
        asyncio.create_task(search(await pinned_bindings(registry, first.revision))),
        asyncio.create_task(executor.execute(cast(Any, _Session(first.revision)))),
    ]
    await asyncio.gather(*(event.wait() for event in under_way.values()))

    # The administrator publishes a second revision and rotates the chat key and the embedding's.
    second = _second_revision(deployment)
    await deployment.publish_directly(second)
    await deployment.service.rotate(
        deployment.ids["chat"], secret=secret("sk-chat-2"), use=None, actor="admin"
    )
    await deployment.service.rotate(
        deployment.ids["voyage"], secret=secret("sk-voyage-2"), use=None, actor="admin"
    )
    assert deployment.connections_store.listener is not None
    await deployment.connections_store.listener()
    assert registry.head_revision == second.revision
    published.set()
    answered, searched, ingestion = await asyncio.gather(*work)

    # Each finished on its own revision's model. Credentials are not pinned: a call made after the
    # rotation carries the Connection's current key, whichever revision made it.
    assert answered == ("chat-model|sk-chat-1", "chat-model|sk-chat-2")
    assert searched == ("chat-model|sk-chat-2", "sk-voyage-2")
    assert isinstance(ingestion, Succeeded)
    assert ingested == ["chat-model|sk-chat-1", "chat-model|sk-chat-2"]

    # Work accepted on the first revision that only starts now, as a queued or a recovered Run
    # does, runs on the first revision all the same.
    ingested.clear()
    assert isinstance(await executor.execute(cast(Any, _Session(first.revision))), Succeeded)
    assert ingested == ["chat-model|sk-chat-2"] * 2
    late = await search(await pinned_bindings(registry, first.revision))
    assert late == ("chat-model|sk-chat-2", "sk-voyage-2")

    # What is accepted since takes the new head, in all three.
    head = await pinned_bindings(registry, None)
    assert head.revision == second.revision
    assert await answers.live_tool_model(head, "query")(messages=[]) == "chat-model-2|sk-chat-2"
    assert (await search(head))[0] == "chat-model-2|sk-chat-2"
    ingested.clear()
    assert isinstance(await executor.execute(cast(Any, _Session(second.revision))), Succeeded)
    assert ingested == ["chat-model-2|sk-chat-2"] * 2

    # LightRAG's cache identity follows the head for the entries written from now on.
    assert instance.models["extract"] == instance.models["keyword"] == "chat-model-2"
