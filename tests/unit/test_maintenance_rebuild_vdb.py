# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for DlightRAG's offline VDB rebuild wrapper."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from lightrag.config_store import resolve_configuration_storage

from dlightrag.engine.ai.settings import EmbeddingSettings
from dlightrag.engine.ai.telemetry import NoopTelemetry
from tests.support.config_helpers import mutate_config
from tests.support.model_connections import Deployment, ring
from tests.support.pg_fakes import FakeLockServer

#: The embedding these tests rebuild with: the one a real run reads from the Model Bindings head.
_EMBEDDING = EmbeddingSettings(
    provider="openai_compatible",
    model="text-embedding-3-small",
    api_key="key",
    base_url="https://api.example/v1",
    dim=1536,
    startup_probe=False,
    batch_size=7,
)


async def _rebuild(
    module: Any, *, config: Any, embedding: EmbeddingSettings = _EMBEDDING, **kwargs: Any
) -> int:
    """Run the rebuild with the embedding a test names, by default ``_EMBEDDING``."""
    return await module.run_rebuild(config=config, embedding=embedding, **kwargs)


def test_rebuild_targets_require_yes() -> None:
    from dlightrag.adapters.postgres.rebuild_vdb import build_parser, validate_args

    args = build_parser().parse_args(["--target", "chunks"])

    with pytest.raises(SystemExit):
        validate_args(args)


async def test_runner_uses_dlightrag_embedding_and_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    fake_embedding = object()
    fake_embedder = AsyncMock()
    config = _fake_config()
    calls: dict[str, Any] = {}

    async def fake_setup(self) -> bool:
        calls["workspace"] = self._workspace_override
        calls["storage_names"] = self.resolve_storage_names()
        calls["embedding_func"] = self.embedding_func
        calls["global_config"] = self.build_global_config()
        self.graph = AsyncMock()
        self.entities_vdb = AsyncMock()
        self.relationships_vdb = AsyncMock()
        self.chunks_vdb = AsyncMock()
        self.text_chunks = AsyncMock()
        self.full_docs = AsyncMock()
        self.doc_status = AsyncMock()
        return True

    def create_embedding_model(*_args: Any, **_kwargs: Any) -> Any:
        calls["embedder_built"] = True
        return fake_embedder

    monkeypatch.setattr(module, "create_embedding_model", create_embedding_model)
    monkeypatch.setattr(
        module,
        "build_lightrag_embedding",
        lambda _settings, _embedder: fake_embedding,
    )
    monkeypatch.setattr(module.DlightRAGRebuildTool, "setup_storages", fake_setup)
    monkeypatch.setattr(module.DlightRAGRebuildTool, "run_check", AsyncMock())

    exit_code = await _rebuild(module, config=cast(Any, config), target="check", assume_yes=False)

    assert exit_code == 0
    assert calls["workspace"] == "research"
    assert calls["storage_names"] == {
        "graph": "PGTableGraphStorage",
        "vector": "PGVectorStorage",
        "kv": "PGKVStorage",
        "doc_status": "PGDocStatusStorage",
        # Where the server records the baselines a finished rebuild records too.
        "config": resolve_configuration_storage("", kv_storage="PGKVStorage"),
    }
    assert calls["embedding_func"] is fake_embedding
    # A check embeds nothing, so it builds no client and opens no key.
    assert "embedder_built" not in calls
    assert calls["global_config"]["working_dir"] == str(Path("/tmp/dlightrag").resolve())
    assert calls["global_config"]["embedding_func"] is fake_embedding
    # What a search drops is the configured threshold, as the service's own storages read it.
    assert calls["global_config"]["vector_db_storage_cls_kwargs"] == {
        "cosine_better_than_threshold": 0.35
    }


async def test_chunks_rebuild_restores_sidecar_image_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    config = _fake_config()
    lightrag = SimpleNamespace(
        doc_status=AsyncMock(
            get_docs_by_status=AsyncMock(
                return_value={
                    "doc-1": SimpleNamespace(chunks_list=["chunk-a", "doc-1-mm-drawing-000"]),
                    "doc-2": SimpleNamespace(chunks_list=[]),
                }
            )
        )
    )
    stores = AsyncMock()

    async def _status_pages(*_args, **_kwargs):
        yield {"doc-1": object(), "doc-2": object()}

    stores.iter_doc_status_pages = _status_pages
    stores.get_full_doc_statuses.return_value = {
        "doc-1": SimpleNamespace(chunks_list=["chunk-a", "doc-1-mm-drawing-000"]),
        "doc-2": SimpleNamespace(chunks_list=[]),
    }
    stores.get_full_doc.side_effect = [
        {"sidecar_location": "file:///tmp/doc-1.parsed"},
        {"sidecar_location": "file:///tmp/doc-2.parsed"},
    ]
    embedder = object()
    settings = cast(
        Any,
        SimpleNamespace(
            embedding=SimpleNamespace(dim=8),
            parser_min_image_pixel=80,
            embedding_func_max_async=4,
            parser_rules="*:mineru-iteP",
            input_root=Path("/tmp/dlightrag-test/corpus"),
        ),
    )
    document_embedder = MagicMock()
    build_document_embedder = MagicMock(return_value=document_embedder)
    monkeypatch.setattr(module, "build_document_embedder", build_document_embedder)
    calls: list[dict[str, object]] = []

    async def fake_overwrite(self, **kwargs) -> None:
        assert self._document_embedder is document_embedder
        calls.append(kwargs)

    monkeypatch.setattr(
        module.UnifiedIngestionEngine,
        "_overwrite_sidecar_image_vectors",
        fake_overwrite,
    )

    stats = await module.restore_sidecar_image_vectors(
        workspace_id=config.deployment.workspace,
        settings=settings,
        lightrag=lightrag,
        stores=stores,
        multimodal_embedder=embedder,
        telemetry=NoopTelemetry(),
    )

    assert stats == {"processed_docs": 1, "skipped_docs": 1}
    stores.get_full_doc_statuses.assert_awaited_once_with(["doc-1", "doc-2"])
    build_document_embedder.assert_called_once_with(settings, embedder, image_enabled=True)
    assert calls == [
        {
            "doc_id": "doc-1",
            "sidecar_location": "file:///tmp/doc-1.parsed",
            "chunk_ids": {"chunk-a", "doc-1-mm-drawing-000"},
        }
    ]


async def test_chunks_rebuild_relabels_bm25_languages_after_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    config = _fake_config()
    mutate_config(config, "corpus.retrieval.bm25_enabled", True)
    embedder = AsyncMock()
    monkeypatch.setattr(
        module,
        "create_embedding_model",
        lambda *_args, **_kwargs: embedder,
    )
    monkeypatch.setattr(module, "build_lightrag_embedding", lambda *_args: object())
    rebuild_mock = AsyncMock(return_value={"processed_chunks": 2, "updated_chunks": 2})
    monkeypatch.setattr(module, "run_rebuild_bm25", rebuild_mock)

    async def fake_setup(self) -> bool:
        self.graph = AsyncMock()
        self.entities_vdb = AsyncMock()
        self.relationships_vdb = AsyncMock()
        self.chunks_vdb = AsyncMock()
        self.text_chunks = AsyncMock()
        self.full_docs = AsyncMock()
        self.doc_status = AsyncMock()
        return True

    monkeypatch.setattr(module.DlightRAGRebuildTool, "setup_storages", fake_setup)
    monkeypatch.setattr(
        module.DlightRAGRebuildTool,
        "run_rebuild_chunks",
        AsyncMock(return_value=[{"label": "chunks", "errors": []}]),
    )
    monkeypatch.setattr(module.DlightRAGRebuildTool, "report_rebuild", lambda self, stats: False)

    exit_code = await _rebuild(
        module,
        config=cast(Any, config),
        target="chunks",
        assume_yes=True,
        restore_sidecar_alignment=False,
    )

    assert exit_code == 0
    rebuild_mock.assert_awaited_once()
    await_args = rebuild_mock.await_args
    assert await_args is not None
    assert await_args.args == ()
    assert await_args.kwargs == {
        "config": config,
        "assume_yes": True,
        "batch_size": module.DEFAULT_BATCH_SIZE,
    }


async def test_graph_rebuild_does_not_restore_sidecar_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    config = _fake_config()
    embedder = AsyncMock()
    monkeypatch.setattr(
        module,
        "create_embedding_model",
        lambda *_args, **_kwargs: embedder,
    )
    monkeypatch.setattr(module, "build_lightrag_embedding", lambda *_args: object())
    restore_mock = AsyncMock()
    rebuild_mock = AsyncMock()
    monkeypatch.setattr(module, "restore_sidecar_image_vectors", restore_mock)
    monkeypatch.setattr(module, "run_rebuild_bm25", rebuild_mock)

    async def fake_setup(self) -> bool:
        self.graph = AsyncMock()
        self.entities_vdb = AsyncMock()
        self.relationships_vdb = AsyncMock()
        self.chunks_vdb = AsyncMock()
        self.text_chunks = AsyncMock()
        self.full_docs = AsyncMock()
        self.doc_status = AsyncMock()
        return True

    monkeypatch.setattr(module.DlightRAGRebuildTool, "setup_storages", fake_setup)
    monkeypatch.setattr(module.DlightRAGRebuildTool, "run_rebuild_entities_relations", AsyncMock())

    exit_code = await _rebuild(module, config=cast(Any, config), target="graph", assume_yes=True)

    assert exit_code == 0
    restore_mock.assert_not_awaited()
    rebuild_mock.assert_not_awaited()


async def test_failed_chunks_rebuild_skips_sidecar_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    config = _fake_config()
    embedder = AsyncMock()
    monkeypatch.setattr(module, "create_embedding_model", lambda *_args, **_kwargs: embedder)
    monkeypatch.setattr(module, "build_lightrag_embedding", lambda *_args: object())
    resolve_mock = AsyncMock(return_value=True)
    restore_mock = AsyncMock()
    rebuild_mock = AsyncMock()
    monkeypatch.setattr(module, "resolve_direct_image_embedding_enabled", resolve_mock)
    monkeypatch.setattr(module, "restore_sidecar_image_vectors", restore_mock)
    monkeypatch.setattr(module, "run_rebuild_bm25", rebuild_mock)

    async def fake_setup(self) -> bool:
        self.graph = AsyncMock()
        self.entities_vdb = AsyncMock()
        self.relationships_vdb = AsyncMock()
        self.chunks_vdb = AsyncMock()
        self.text_chunks = AsyncMock()
        self.full_docs = AsyncMock()
        self.doc_status = AsyncMock()
        return True

    monkeypatch.setattr(module.DlightRAGRebuildTool, "setup_storages", fake_setup)
    monkeypatch.setattr(
        module.DlightRAGRebuildTool,
        "run_rebuild_chunks",
        AsyncMock(return_value=[{"label": "chunks", "errors": [{"batch": 1}]}]),
    )
    monkeypatch.setattr(module.DlightRAGRebuildTool, "report_rebuild", lambda self, stats: True)

    exit_code = await _rebuild(module, config=cast(Any, config), target="chunks", assume_yes=True)

    assert exit_code == 1
    resolve_mock.assert_awaited_once()
    restore_mock.assert_not_awaited()
    rebuild_mock.assert_not_awaited()


async def test_chunks_rebuild_delegates_bm25_before_embedder_close_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    config = _fake_config()
    mutate_config(config, "corpus.retrieval.bm25_enabled", True)
    embedder = AsyncMock()
    embedder.aclose.side_effect = RuntimeError("embedder close failed")
    monkeypatch.setattr(module, "create_embedding_model", lambda *_args, **_kwargs: embedder)
    monkeypatch.setattr(module, "build_lightrag_embedding", lambda *_args: object())
    rebuild_bm25 = AsyncMock(return_value={"processed_chunks": 0, "updated_chunks": 0})
    monkeypatch.setattr(module, "run_rebuild_bm25", rebuild_bm25)
    monkeypatch.setattr(
        module,
        "resolve_direct_image_embedding_enabled",
        AsyncMock(return_value=False),
    )

    async def fake_setup(self) -> bool:
        self.graph = AsyncMock()
        self.entities_vdb = AsyncMock()
        self.relationships_vdb = AsyncMock()
        self.chunks_vdb = AsyncMock()
        self.text_chunks = AsyncMock()
        self.full_docs = AsyncMock()
        self.doc_status = AsyncMock()
        return True

    monkeypatch.setattr(module.DlightRAGRebuildTool, "setup_storages", fake_setup)
    monkeypatch.setattr(
        module.DlightRAGRebuildTool,
        "run_rebuild_chunks",
        AsyncMock(return_value=[{"label": "chunks", "errors": []}]),
    )
    monkeypatch.setattr(module.DlightRAGRebuildTool, "report_rebuild", lambda self, stats: False)

    with pytest.raises(RuntimeError, match="embedder close failed"):
        await _rebuild(
            module,
            config=cast(Any, config),
            target="chunks",
            assume_yes=True,
        )

    rebuild_bm25.assert_awaited_once_with(
        config=config,
        assume_yes=True,
        batch_size=module.DEFAULT_BATCH_SIZE,
    )


async def test_runner_addresses_the_workspace_by_its_canonical_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A display label addresses the id the service stored the workspace under."""
    from dlightrag.adapters.postgres import rebuild_vdb as module

    config = _fake_config()
    mutate_config(config, "deployment.workspace", "My Space")
    mutate_config(config, "corpus.retrieval.bm25_enabled", True)
    embedder = AsyncMock()
    monkeypatch.setattr(module, "create_embedding_model", lambda *_args, **_kwargs: embedder)
    monkeypatch.setattr(module, "build_lightrag_embedding", lambda *_args: object())
    rebuild_bm25 = AsyncMock(return_value={"processed_chunks": 0, "updated_chunks": 0})
    monkeypatch.setattr(module, "run_rebuild_bm25", rebuild_bm25)
    monkeypatch.setattr(
        module, "resolve_direct_image_embedding_enabled", AsyncMock(return_value=True)
    )
    restore = AsyncMock(return_value={"processed_docs": 0, "skipped_docs": 0})
    monkeypatch.setattr(module, "restore_sidecar_image_vectors", restore)
    setup_workspaces: list[str] = []

    async def fake_setup(self) -> bool:
        setup_workspaces.append(self._workspace_override)
        self.graph = AsyncMock()
        self.entities_vdb = AsyncMock()
        self.relationships_vdb = AsyncMock()
        self.chunks_vdb = AsyncMock()
        self.text_chunks = AsyncMock()
        self.full_docs = AsyncMock()
        self.doc_status = AsyncMock()
        return True

    monkeypatch.setattr(module.DlightRAGRebuildTool, "setup_storages", fake_setup)
    monkeypatch.setattr(
        module.DlightRAGRebuildTool,
        "run_rebuild_chunks",
        AsyncMock(return_value=[{"label": "chunks", "errors": []}]),
    )
    monkeypatch.setattr(module.DlightRAGRebuildTool, "report_rebuild", lambda self, stats: False)

    exit_code = await _rebuild(module, config=config, target="chunks", assume_yes=True)

    assert exit_code == 0
    assert setup_workspaces == ["my_space"]
    restore_args = restore.await_args
    assert restore_args is not None
    assert restore_args.kwargs["workspace_id"] == "my_space"
    bm25_args = rebuild_bm25.await_args
    assert bm25_args is not None
    assert bm25_args.kwargs["config"].deployment.workspace == "my_space"


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("chunks", ["probe", "chunks", "restore"]),
        ("all", ["probe", "graph", "chunks", "restore", "memory"]),
    ],
)
async def test_rebuild_settles_the_embedding_mode_before_rewriting_any_vector(
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    expected: list[str],
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    events: list[str] = []
    embedder = _stub_rebuild(monkeypatch, module, events)

    exit_code = await _rebuild(
        module, config=cast(Any, _fake_config()), target=cast(Any, target), assume_yes=True
    )

    assert exit_code == 0
    assert events == expected
    embedder.aclose.assert_awaited_once()


@pytest.mark.parametrize("target", ["chunks", "all"])
async def test_transient_embedding_probe_failure_rebuilds_nothing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    target: str,
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    config = _fake_config()
    events: list[str] = []
    embedder = _stub_rebuild(
        monkeypatch,
        module,
        events,
        probe=module.resolve_direct_image_embedding_enabled,
    )
    embedder.supports_images = True
    embedder.probe_image_embedding.side_effect = ConnectionError("provider refused")
    storages: list[Any] = []
    setup = module.DlightRAGRebuildTool.setup_storages

    async def recording_setup(self) -> bool:
        ready = await setup(self)
        storages.extend(self.all_storages())
        return ready

    monkeypatch.setattr(module.DlightRAGRebuildTool, "setup_storages", recording_setup)

    exit_code = await _rebuild(
        module,
        config=cast(Any, config),
        embedding=_EMBEDDING.model_copy(update={"startup_probe": True}),
        target=cast(Any, target),
        assume_yes=True,
    )

    assert exit_code == 1
    assert events == []
    embedder.probe_image_embedding.assert_awaited_once()
    error = capsys.readouterr().err
    assert "Nothing was rebuilt" in error
    assert "Run the same command again" in error
    assert "ConnectionError" not in error
    assert "provider refused" not in error
    assert storages and all(storage.finalize.await_count == 1 for storage in storages)
    embedder.aclose.assert_awaited_once()


async def test_definitive_embedding_probe_failure_rebuilds_nothing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    events: list[str] = []
    _stub_rebuild(
        monkeypatch,
        module,
        events,
        probe=AsyncMock(
            side_effect=ValueError(
                "embedding.input_modality='multimodal' requires working image-query and "
                "fused-document embeddings, but the startup probe failed"
            )
        ),
    )

    exit_code = await _rebuild(
        module, config=cast(Any, _fake_config()), target="chunks", assume_yes=True
    )

    assert exit_code == 1
    assert events == []
    assert capsys.readouterr().err.startswith(
        "Nothing was rebuilt: embedding.input_modality='multimodal' requires"
    )


async def test_non_transient_probe_error_is_not_reported_as_an_outage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    events: list[str] = []
    _stub_rebuild(
        monkeypatch,
        module,
        events,
        probe=AsyncMock(side_effect=RuntimeError("embedder bug")),
    )

    with pytest.raises(RuntimeError, match="embedder bug"):
        await _rebuild(module, config=cast(Any, _fake_config()), target="chunks", assume_yes=True)

    assert events == []


async def test_restoration_names_a_drifted_doc_status_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    events: list[str] = []
    _stub_rebuild(
        monkeypatch,
        module,
        events,
        doc_status=SimpleNamespace(get_full_docs_by_ids=AsyncMock(), finalize=AsyncMock()),
    )

    with pytest.raises(RuntimeError, match="'get_docs_by_statuses_page'"):
        await _rebuild(module, config=cast(Any, _fake_config()), target="chunks", assume_yes=True)

    assert events == ["probe"]


def _stub_rebuild(
    monkeypatch: pytest.MonkeyPatch,
    module: Any,
    events: list[str],
    *,
    doc_status: Any | None = None,
    probe: Any | None = None,
) -> AsyncMock:
    """Stub every rebuild step and record the order they run in."""
    embedder = AsyncMock()
    monkeypatch.setattr(module, "create_embedding_model", lambda *_args, **_kwargs: embedder)
    monkeypatch.setattr(module, "build_lightrag_embedding", lambda *_args: object())

    async def recording_probe(*_args: Any, **_kwargs: Any) -> bool:
        events.append("probe")
        return True

    async def restore(**_kwargs: Any) -> dict[str, int]:
        events.append("restore")
        return {"processed_docs": 1, "skipped_docs": 0}

    async def rebuild(label: str) -> list[dict[str, Any]]:
        events.append(label)
        return [{"label": label, "errors": []}]

    async def rebuild_memory(**_kwargs: Any) -> Any:
        from dlightrag_memory.postgres import EmbeddingRebuildStats

        events.append("memory")
        return EmbeddingRebuildStats(
            previous_dim=8,
            current_dim=1536,
            embedding_fingerprint="space:text-embedding-3-small@1536",
            migrated=True,
            backfilled=2,
        )

    async def fake_setup(self) -> bool:
        self.graph = AsyncMock()
        self.entities_vdb = AsyncMock()
        self.relationships_vdb = AsyncMock()
        self.chunks_vdb = AsyncMock()
        self.text_chunks = AsyncMock()
        self.full_docs = AsyncMock()
        self.doc_status = doc_status if doc_status is not None else AsyncMock()
        return True

    monkeypatch.setattr(module, "resolve_direct_image_embedding_enabled", probe or recording_probe)
    monkeypatch.setattr(module, "restore_sidecar_image_vectors", restore)
    monkeypatch.setattr(module, "rebuild_memory_vectors", rebuild_memory)
    monkeypatch.setattr(module.DlightRAGRebuildTool, "setup_storages", fake_setup)
    monkeypatch.setattr(
        module.DlightRAGRebuildTool,
        "run_rebuild_entities_relations",
        lambda self: rebuild("graph"),
    )
    monkeypatch.setattr(
        module.DlightRAGRebuildTool, "run_rebuild_chunks", lambda self: rebuild("chunks")
    )
    monkeypatch.setattr(module.DlightRAGRebuildTool, "report_rebuild", lambda self, stats: False)
    return embedder


def _fake_config():
    from dlightrag.application.config.sections import DlightragConfig

    return DlightragConfig.model_validate(
        {
            "deployment": {"workspace": "research", "working_dir": "/tmp/dlightrag"},
            "models": {"max_concurrency": 3},
            "corpus": {
                "retrieval": {
                    "metadata_filter_exact_vector_threshold": 8192,
                    "vector_cosine_threshold": 0.35,
                    "bm25_enabled": False,
                },
                "sidecars": {"vlm": {"min_image_pixel": 64}},
            },
        }
    )


@pytest.fixture
async def published(monkeypatch: pytest.MonkeyPatch) -> Deployment:
    """A deployment whose Model Bindings head names a Voyage embedding, which the command reads
    through the stores its process would open."""
    from dlightrag.adapters.postgres import standalone_registry as module

    deployment = await Deployment().start()
    monkeypatch.setattr(module, "PGModelBindingsStore", lambda: deployment.bindings_store)
    monkeypatch.setattr(module, "PGModelConnectionsStore", lambda: deployment.connections_store)
    monkeypatch.setattr(module, "deployment_cipher", lambda *_args, **_kwargs: ring("old", "old"))
    return deployment


async def test_the_rebuild_embeds_with_the_bindings_head(published: Deployment) -> None:
    from dlightrag.adapters.postgres.rebuild_vdb import bindings_embedding

    await published.publish_embedding()

    embedding = await bindings_embedding(_fake_config())

    assert (embedding.provider, embedding.model, embedding.dim) == ("voyage", "embed-model", 8)
    # The key is the Connection's, resolved as a call resolves it, never one the configuration has.
    assert embedding.api_key == "sk-voyage"


async def test_a_rebuild_to_another_model_keeps_the_heads_connection_and_options(
    published: Deployment,
) -> None:
    from dlightrag.adapters.postgres.rebuild_vdb import bindings_embedding

    await published.publish_embedding(batch_size=5)

    moved = await bindings_embedding(_fake_config(), model="embed-model-2", dim=16)

    assert (moved.model, moved.dim) == ("embed-model-2", 16)
    assert (moved.api_key, moved.batch_size, moved.provider) == ("sk-voyage", 5, "voyage")
    # One of the two alone changes only that: the dimension a model keeps is the head's.
    assert (await bindings_embedding(_fake_config(), model="embed-model-2")).dim == 8


async def test_a_rebuild_without_a_head_refuses(published: Deployment) -> None:
    from dlightrag.adapters.postgres.rebuild_vdb import bindings_embedding

    with pytest.raises(SystemExit, match="No Model Bindings are published"):
        await bindings_embedding(_fake_config())


async def test_a_rebuild_whose_heads_connection_was_revoked_refuses(published: Deployment) -> None:
    from dlightrag.adapters.postgres.rebuild_vdb import bindings_embedding

    await published.publish_embedding()
    await published.service.revoke(published.ids["voyage"], actor="admin")

    with pytest.raises(SystemExit, match="cannot be read.*revoked"):
        await bindings_embedding(_fake_config())


def _args(*flags: str) -> Any:
    from dlightrag.adapters.postgres.rebuild_vdb import build_parser

    return build_parser().parse_args(list(flags))


@pytest.mark.parametrize(
    "flags",
    [
        ("--target", "chunks", "--yes", "--embedding-model", "m"),
        ("--target", "graph", "--yes", "--embedding-dim", "8"),
        ("--target", "check", "--embedding-model", "m"),
        ("--target", "all", "--yes", "--embedding-dim", "0"),
        ("--target", "all", "--yes", "--embedding-model", " "),
    ],
)
def test_the_flags_that_move_the_corpus_need_the_whole_of_it_and_a_real_value(
    flags: tuple[str, ...],
) -> None:
    from dlightrag.adapters.postgres.rebuild_vdb import validate_args

    with pytest.raises(SystemExit):
        validate_args(_args(*flags))


def test_the_flags_pass_with_the_whole_corpus() -> None:
    from dlightrag.adapters.postgres.rebuild_vdb import validate_args

    validate_args(
        _args("--target", "all", "--yes", "--embedding-model", "m", "--embedding-dim", "8")
    )


@pytest.mark.parametrize(
    "broken",
    [
        pytest.param(ValueError("dimension 7 is not one of 256, 512, 1024"), id="not-the-models"),
        pytest.param(None, id="probe-fails"),
    ],
)
async def test_an_embedding_that_cannot_be_used_ends_the_command_before_any_storage(
    monkeypatch: pytest.MonkeyPatch, broken: ValueError | None
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    config = _fake_config()
    embedder = AsyncMock()
    embedder.embed_texts.side_effect = ConnectionError("secret endpoint detail")

    def create(*_args: Any, **_kwargs: Any) -> Any:
        if broken is not None:
            raise broken
        return embedder

    setup = AsyncMock()
    monkeypatch.setattr(module, "create_embedding_model", create)
    monkeypatch.setattr(module.DlightRAGRebuildTool, "setup_storages", setup)

    with pytest.raises(SystemExit) as ended:
        await _rebuild(module, config=cast(Any, config), target="all", assume_yes=True)

    assert str(ended.value).startswith("Nothing was rebuilt:")
    assert "secret endpoint detail" not in str(ended.value)
    setup.assert_not_awaited()
    if broken is None:
        embedder.aclose.assert_awaited_once()


async def test_a_check_builds_no_provider_client(monkeypatch: pytest.MonkeyPatch) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    built: list[object] = []
    monkeypatch.setattr(module, "create_embedding_model", lambda *_a, **_k: built.append(1))
    monkeypatch.setattr(module.DlightRAGRebuildTool, "setup_storages", AsyncMock(return_value=True))
    monkeypatch.setattr(module.DlightRAGRebuildTool, "run_check", AsyncMock())

    assert await _rebuild(module, config=cast(Any, _fake_config()), target="check") == 0
    assert built == []


async def test_every_close_runs_in_lightrags_order_even_when_one_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    events: list[str] = []
    embedder = _stub_rebuild(monkeypatch, module, events)
    embedder.aclose.side_effect = lambda: events.append("provider")
    monkeypatch.setattr(
        module.DlightRAGRebuildTool,
        "finalize_storages",
        lambda self: _record(events, "storages", fail=RuntimeError("storage close failed")),
    )
    monkeypatch.setattr(
        module.DlightRAGRebuildTool, "release_locks", lambda self: events.append("locks")
    )
    monkeypatch.setattr(module, "_finalize_share_data", lambda _finalize: events.append("share"))

    with pytest.raises(RuntimeError, match="storage close failed"):
        await _rebuild(module, config=cast(Any, _fake_config()), target="graph", assume_yes=True)

    assert events[-4:] == ["storages", "share", "locks", "provider"]


async def _record(events: list[str], event: str, *, fail: Exception | None = None) -> None:
    events.append(event)
    if fail is not None:
        raise fail


async def test_the_chunks_baseline_waits_for_the_fused_vectors_and_a_failure_leaves_none(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    events: list[str] = []
    _stub_rebuild(monkeypatch, module, events)

    async def baseline(self: Any, label: str, stats: dict[str, Any]) -> None:
        events.append(f"baseline:{label}")

    async def chunks(self: Any) -> list[dict[str, Any]]:
        stats: dict[str, Any] = {"label": "chunks", "errors": []}
        events.append("chunks")
        await self.commit_baseline("chunks", stats)
        return [stats]

    monkeypatch.setattr(module.RebuildTool, "commit_baseline", baseline)
    monkeypatch.setattr(module.DlightRAGRebuildTool, "run_rebuild_chunks", chunks)
    config = cast(Any, _fake_config())

    assert await _rebuild(module, config=config, target="chunks", assume_yes=True) == 0
    assert events == ["probe", "chunks", "restore", "baseline:chunks"]

    # Where the restoration fails the baseline is not recorded, and the message says to rerun.
    events.clear()

    async def failing_restore(**_kwargs: Any) -> dict[str, int]:
        raise RuntimeError("provider failed mid-restoration")

    monkeypatch.setattr(module, "restore_sidecar_image_vectors", failing_restore)
    with pytest.raises(RuntimeError, match="mid-restoration"):
        await _rebuild(module, config=config, target="chunks", assume_yes=True)
    assert events == ["probe", "chunks"]
    assert "Run the same command again" in capsys.readouterr().err


async def test_the_chunks_baseline_is_not_held_without_a_restoration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    events: list[str] = []
    _stub_rebuild(monkeypatch, module, events)
    monkeypatch.setattr(
        module, "resolve_direct_image_embedding_enabled", AsyncMock(return_value=False)
    )

    async def baseline(self: Any, label: str, stats: dict[str, Any]) -> None:
        events.append(f"baseline:{label}")

    async def chunks(self: Any) -> list[dict[str, Any]]:
        stats: dict[str, Any] = {"label": "chunks", "errors": []}
        await self.commit_baseline("chunks", stats)
        return [stats]

    monkeypatch.setattr(module.RebuildTool, "commit_baseline", baseline)
    monkeypatch.setattr(module.DlightRAGRebuildTool, "run_rebuild_chunks", chunks)

    await _rebuild(module, config=cast(Any, _fake_config()), target="chunks", assume_yes=True)

    assert events == ["baseline:chunks"]


class _Held:
    def __init__(self, *, column: int | None, recorded: tuple[Any, ...] = ()) -> None:
        self.column, self.recorded = column, recorded

    async def memory_dimension(self) -> int | None:
        return self.column

    async def corpus(self) -> tuple[Any, ...]:
        return self.recorded


def _run_harness(
    monkeypatch: pytest.MonkeyPatch,
    module: Any,
    *,
    held: _Held,
    server: FakeLockServer | None = None,
) -> tuple[AsyncMock, AsyncMock]:
    """The command's collaborators; ``server`` is the PostgreSQL its lock talks to, and records
    where the command's own steps fall among the lock's."""
    from contextlib import asynccontextmanager

    from dlightrag.engine.ai.settings import EmbeddingSettings

    lock_server = server or FakeLockServer()

    async def bindings(*_args: Any, **_kwargs: Any) -> EmbeddingSettings:
        lock_server.events.append("bindings")
        return EmbeddingSettings(
            provider="voyage", model="new", api_key="k", dim=16, startup_probe=False
        )

    async def rebuild(*_args: Any, **_kwargs: Any) -> int:
        lock_server.events.append("rebuild")
        return 0

    resolved = AsyncMock(side_effect=bindings)
    run = AsyncMock(side_effect=rebuild)

    @asynccontextmanager
    async def held_embeddings(_config: Any):
        yield held

    monkeypatch.setattr(module, "bindings_embedding", resolved)
    monkeypatch.setattr(module, "run_rebuild", run)
    monkeypatch.setattr(module, "_held_embeddings", held_embeddings)
    monkeypatch.setattr(module, "lock_connection", lambda _config: lock_server.connect)
    return resolved, run


async def test_the_command_hands_the_flags_on_and_names_the_workspaces_still_to_rebuild(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module
    from dlightrag.application.model_connections.embedding import CorpusEmbedding

    recorded = (
        CorpusEmbedding("research", "chunks", "new", 16),
        CorpusEmbedding("sales", "chunks", "old", 16),
        CorpusEmbedding("sales", "entities", "old", 16),
    )
    resolved, _run = _run_harness(monkeypatch, module, held=_Held(column=16, recorded=recorded))
    args = _args("--target", "all", "--yes", "--embedding-model", "new", "--embedding-dim", "16")

    assert await module._run(_fake_config(), args) == 0

    resolved.assert_awaited_once()
    assert resolved.await_args is not None
    assert resolved.await_args.kwargs == {"model": "new", "dim": 16, "open_key": True}
    said = capsys.readouterr().out
    assert "Every workspace must be rebuilt" in said
    assert "Still recorded under another embedding: sales." in said


async def test_the_command_allows_dimension_change_with_target_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    _resolved, run = _run_harness(monkeypatch, module, held=_Held(column=8))
    args = _args("--target", "all", "--yes", "--embedding-dim", "16")

    assert await module._run(_fake_config(), args) == 0

    run.assert_awaited_once()


async def test_the_command_reports_dimension_mismatch_on_check_without_aborting(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    _resolved, run = _run_harness(monkeypatch, module, held=_Held(column=8))
    args = _args("--target", "check")

    assert await module._run(_fake_config(), args) == 0

    run.assert_awaited_once()
    said = capsys.readouterr().out
    assert "Profile Memory's vector column holds 8 dimensions while the embedding has 16" in said
    assert "--target all --yes" in said


async def test_the_command_requires_target_all_when_memory_dimension_differs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    _resolved, run = _run_harness(monkeypatch, module, held=_Held(column=8))
    args = _args("--target", "chunks", "--yes")

    with pytest.raises(SystemExit, match="run --target all --yes"):
        await module._run(_fake_config(), args)

    run.assert_not_awaited()


async def test_a_rebuild_holds_the_lock_before_its_first_read_and_until_its_last_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    server = FakeLockServer()
    _run_harness(monkeypatch, module, held=_Held(column=None), server=server)

    assert await module._run(_fake_config(), _args("--target", "all", "--yes")) == 0

    assert server.events == ["open", "exclusive", "bindings", "rebuild", "close"]


async def test_a_rebuild_is_refused_while_a_writer_runs_and_names_what_to_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    server = FakeLockServer([False])
    resolved, run = _run_harness(monkeypatch, module, held=_Held(column=None), server=server)

    with pytest.raises(SystemExit) as refused:
        await module._run(_fake_config(), _args("--target", "graph", "--yes"))

    assert refused.value.code != 0
    said = str(refused.value.code)
    assert "Nothing was rebuilt" in said
    assert "docker compose stop dlightrag-api dlightrag-mcp" in said
    # It read nothing and wrote nothing, and its connection is closed.
    resolved.assert_not_awaited()
    run.assert_not_awaited()
    assert server.events == ["open", "exclusive", "close"]


async def test_a_check_beside_running_writers_takes_no_lock_and_reports_them(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    server = FakeLockServer([False], sessions=2)
    _run_harness(monkeypatch, module, held=_Held(column=None), server=server)

    assert await module._run(_fake_config(), _args("--target", "check")) == 0

    assert server.events == ["open", "count", "close", "bindings", "rebuild"]
    said = capsys.readouterr().out
    assert "Writer sessions holding the vector-rebuild lock: 2" in said
    assert "docker compose stop dlightrag-api dlightrag-mcp" in said


async def test_a_check_with_no_writers_says_a_rebuild_may_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    _run_harness(monkeypatch, module, held=_Held(column=None))

    await module._run(_fake_config(), _args("--target", "check"))

    assert "No writer holds the vector-rebuild lock" in capsys.readouterr().out


async def test_a_check_reads_the_embedding_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module

    resolved, _run = _run_harness(monkeypatch, module, held=_Held(column=None))

    await module._run(_fake_config(), _args("--target", "check"))

    assert resolved.await_args is not None
    assert resolved.await_args.kwargs["open_key"] is False


async def test_a_check_names_the_model_and_dimension_of_a_connection_it_does_not_open(
    published: Deployment,
) -> None:
    from dlightrag.adapters.postgres.rebuild_vdb import bindings_embedding

    await published.publish_embedding()
    await published.service.revoke(published.ids["voyage"], actor="admin")

    embedding = await bindings_embedding(_fake_config(), open_key=False)

    assert (embedding.model, embedding.dim, embedding.api_key) == ("embed-model", 8, None)


async def test_an_unreadable_head_is_not_reported_as_no_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb as module
    from dlightrag.adapters.postgres import standalone_registry

    class _Unreadable:
        head_state = "unreadable"

        def __init__(self, **_kwargs: Any) -> None: ...

        async def start(self, **_kwargs: Any) -> None: ...

        def head(self) -> None:
            return None

        async def aclose(self) -> None: ...

    monkeypatch.setattr(standalone_registry, "ModelBindingsRegistry", _Unreadable)
    monkeypatch.setattr(standalone_registry, "deployment_cipher", lambda *_a, **_k: None)

    with pytest.raises(SystemExit, match="cannot read"):
        await module.bindings_embedding(_fake_config())
