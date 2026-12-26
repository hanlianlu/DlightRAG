# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A rebuild that finishes leaves each target's baseline at the embedding it embedded with.

The publication check compares a candidate embedding with LightRAG's recorded baselines, and
LightRAG's start refuses a corpus whose baseline names another model. So a rebuild to a new model
is complete only when it has recorded the baselines, and this runs the real tool, through
LightRAG's own setup against PostgreSQL, to prove it does.
"""

import os
import uuid
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

import asyncpg
import pytest

from dlightrag.adapters.postgres.corpus.workspaces import PGWorkspaceRegistry
from dlightrag.adapters.postgres.held_embeddings import PGHeldEmbeddings
from dlightrag.application.model_connections.bindings import EmbeddingAssignment
from dlightrag.application.model_connections.embedding import CorpusEmbedding, EmbeddingGuard
from tests.integration.test_model_embedding_guard_pg import record_baselines
from tests.support.pg import PG_CONN_KWARGS, drop_database, skip_without_postgres

pytestmark = [
    pytest.mark.integration,
    # LightRAG's storages bind asyncpg pools to the loop they were first opened on.
    pytest.mark.asyncio(loop_scope="module"),
]

_WORKSPACE = "rebuild_it_ws"
_STARTED = "rebuild_it_started"
_RUN = "rebuild_it_run"
_LEFT = "rebuild_it_left"
_DIM = 8
_TARGETS = ("entities", "relationships", "chunks")


class _NewModel:
    """The provider behind the embedding the corpus is moved to."""

    supports_asymmetric = False

    def __init__(self) -> None:
        self.texts: list[str] = []

    async def embed_texts(self, texts: Sequence[str], *, context: str = "document") -> Any:
        import numpy as np

        self.texts.extend(texts)
        return np.array([[1.0] + [0.0] * (_DIM - 1) for _ in texts], dtype=np.float32)

    async def aclose(self) -> None:
        return None


@pytest.fixture(scope="module")
async def database() -> AsyncIterator[str]:
    """A scratch database with the extensions a corpus needs."""
    await skip_without_postgres()
    name = f"dlightrag_rebuild_baseline_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(**PG_CONN_KWARGS)
    try:
        await admin.execute(f'CREATE DATABASE "{name}"')
    finally:
        await admin.close()
    scratch = await asyncpg.connect(**{**PG_CONN_KWARGS, "database": name})
    try:
        for extension in ("vector", "pg_textsearch", "pg_trgm"):
            await scratch.execute(f"CREATE EXTENSION IF NOT EXISTS {extension}")
    finally:
        await scratch.close()
    try:
        yield name
    finally:
        await drop_database(name)


def _environment(database: str) -> dict[str, str]:
    return {
        "POSTGRES_HOST": str(PG_CONN_KWARGS["host"]),
        "POSTGRES_PORT": str(PG_CONN_KWARGS["port"]),
        "POSTGRES_USER": str(PG_CONN_KWARGS["user"]),
        "POSTGRES_PASSWORD": str(PG_CONN_KWARGS["password"]),
        "POSTGRES_DATABASE": database,
        "POSTGRES_WORKSPACE": "",
    }


_CHUNKS = ("Revenue grew in every quarter.", "Margins widened in the second half.")


async def _plant_chunks(config: Any) -> None:
    """Chunks in the corpus's source of truth, as a server that has since stopped left them."""
    from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data

    from dlightrag.adapters.postgres import rebuild_vdb
    from dlightrag.engine.ai.settings import EmbeddingSettings

    old = EmbeddingSettings(
        provider="voyage", model="old-model", api_key="key", dim=_DIM, startup_probe=False
    )
    tool = rebuild_vdb.DlightRAGRebuildTool(
        config, embedding=old, embedding_func=_lightrag_embedding("old-model")
    )
    initialize_share_data(workers=1)
    try:
        assert await tool.setup_storages()
        assert tool.text_chunks is not None
        await tool.text_chunks.upsert(
            {
                f"chunk-{number}": {
                    "content": text,
                    "tokens": 6,
                    "chunk_order_index": number,
                    "full_doc_id": "doc-1",
                    "file_path": "report.pdf",
                }
                for number, text in enumerate(_CHUNKS)
            }
        )
        await tool.text_chunks.index_done_callback()
    finally:
        await tool.finalize_storages()
        finalize_share_data()
        tool.release_locks()


def _config(database: str, working_dir: Path, workspace: str = _WORKSPACE) -> Any:
    from dlightrag.application.config.sections import DlightragConfig

    return DlightragConfig(  # pyright: ignore[reportCallIssue, reportArgumentType]
        deployment={"workspace": workspace, "working_dir": str(working_dir)},
        storage={
            "postgres": {
                "host": str(PG_CONN_KWARGS["host"]),
                "port": int(PG_CONN_KWARGS["port"]),
                "user": str(PG_CONN_KWARGS["user"]),
                "password": str(PG_CONN_KWARGS["password"]),
                "database": database,
                "pool_min_size": 1,
                "pool_max_size": 3,
            }
        },
        corpus={"retrieval": {"bm25_enabled": False}},
    )


def _assignment(model: str) -> EmbeddingAssignment:
    return EmbeddingAssignment.model_validate(
        {"connection": str(uuid.uuid4()), "provider": "voyage", "model": model, "dim": _DIM}
    )


def _lightrag_embedding(model: str) -> Any:
    from lightrag.utils import EmbeddingFunc

    async def embed(texts: list[str], **_: Any) -> Any:
        import numpy as np

        return np.array([[1.0] + [0.0] * (_DIM - 1) for _ in texts], dtype=np.float32)

    return EmbeddingFunc(embedding_dim=_DIM, max_token_size=512, func=embed, model_name=model)


async def test_the_start_of_a_corpus_recorded_under_another_model_names_the_rebuild_until_it_is_done(
    database: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The backstop behind the publication check: LightRAG refuses the workspace at its start,
    health names the state and tells the operator to rebuild, and the rebuild lets it start."""
    from lightrag.exceptions import EmbeddingBaselineMismatchError

    from dlightrag._compose import _workspace_build_failure
    from dlightrag.adapters.postgres import rebuild_vdb
    from dlightrag.adapters.postgres.core._pool import pg_pool
    from dlightrag.adapters.postgres.corpus.corpus import build_pg_corpus_backend
    from dlightrag.application.config.loading import set_config
    from dlightrag.application.health import ApplicationHealth
    from dlightrag.application.settings.projections import rag_settings
    from dlightrag.engine.ai.settings import EmbeddingSettings
    from dlightrag.engine.rag.workspace.ports import CorpusRuntimeModels

    monkeypatch.setattr(os, "environ", os.environ.copy())
    config = _config(database, tmp_path / "working", _STARTED)
    set_config(config)
    pg_pool.bind(config)
    await record_baselines(
        _environment(database),
        {(_STARTED, target): ("old-model", _DIM) for target in _TARGETS},
    )

    async def start() -> Any:
        backend = build_pg_corpus_backend(config)
        await backend.maintenance.initialize(validate_only=False)
        lightrag = backend.runtime.create(
            models=CorpusRuntimeModels(
                default_llm_func=lambda _prompt, **_kwargs: "{}",
                embedding_func=_lightrag_embedding("new-model"),
                role_llm_configs=None,
            ),
            settings=rag_settings(config),
        )
        try:
            await backend.runtime.attach(lightrag)
        finally:
            # A refused start leaves its storages half-open, and the rebuild is a second process.
            await lightrag.finalize_storages()

    try:
        with pytest.raises(EmbeddingBaselineMismatchError) as refused:
            await start()
        health = ApplicationHealth(readiness_probe=None)
        failure = _workspace_build_failure(refused.value, workspace_id=_STARTED, health=health)
        assert "dlightrag-rebuild-vdb" in str(failure)
        health.set_model_bindings_head("ready", "sha256:abc")
        assert health.models["state"] == "embedding_mismatch"

        provider = _NewModel()
        monkeypatch.setattr(rebuild_vdb, "create_embedding_model", lambda *_a, **_k: provider)
        exit_code = await rebuild_vdb.run_rebuild(
            config=config,
            embedding=EmbeddingSettings(
                provider="voyage", model="new-model", api_key="key", dim=_DIM, startup_probe=False
            ),
            target="all",
            assume_yes=True,
            restore_sidecar_alignment=False,
        )
        assert exit_code == 0

        await start()
    finally:
        await pg_pool.close()


async def test_a_rebuild_to_another_model_records_the_baselines_the_publication_check_reads(
    database: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlightrag.adapters.postgres import rebuild_vdb
    from dlightrag.application.config.loading import set_config
    from dlightrag.engine.ai.settings import EmbeddingSettings

    monkeypatch.setattr(os, "environ", os.environ.copy())
    config = _config(database, tmp_path / "working")
    set_config(config)
    # The corpus was filled under "old-model", which is what its baselines say.
    environment = _environment(database)
    await record_baselines(
        environment, {(_WORKSPACE, target): ("old-model", _DIM) for target in _TARGETS}
    )
    pool = await asyncpg.create_pool(
        **{**PG_CONN_KWARGS, "database": database}, min_size=1, max_size=2
    )
    try:
        registry = PGWorkspaceRegistry(pool=pool)
        await registry.initialize()
        await registry.upsert(workspace=_WORKSPACE, display_name=None, embedding_model="label")
        held = PGHeldEmbeddings(
            lightrag_environment=environment,
            pool=pool,
        )
        guard = EmbeddingGuard(held)
        assert {item.model for item in await held.corpus()} == {"old-model"}
        # Before the rebuild a head with the new model is refused, and says to rebuild.
        assert any("rebuild" in reason for reason in await guard.refusals(_assignment("new-model")))

        await _plant_chunks(config)
        provider = _NewModel()
        monkeypatch.setattr(rebuild_vdb, "create_embedding_model", lambda *_a, **_k: provider)
        embedding = EmbeddingSettings(
            provider="voyage",
            model="new-model",
            api_key="key",
            dim=_DIM,
            max_token_size=512,
            batch_size=2,
            startup_probe=False,
        )

        exit_code = await rebuild_vdb.run_rebuild(
            config=config,
            embedding=embedding,
            target="all",
            assume_yes=True,
            restore_sidecar_alignment=False,
        )

        assert exit_code == 0
        # The new model embedded what the corpus holds, and the baselines name it.
        assert set(_CHUNKS) <= set(provider.texts)
        assert set(await held.corpus()) == {
            CorpusEmbedding(_WORKSPACE, target, "new-model", _DIM) for target in _TARGETS
        }
        # What was refused before is what the publication check now accepts, and the old one is not.
        assert await guard.refusals(_assignment("new-model")) == []
        assert await guard.refusals(_assignment("old-model")) != []
    finally:
        await pool.close()


async def test_the_command_moves_a_corpus_to_another_model_and_names_what_is_left(
    database: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The command end to end, as an operator runs it: the head's Connection, the flags, the
    precheck against Memory, the rebuild, and what to do next, naming the workspaces left."""
    from dlightrag.adapters.postgres import rebuild_vdb, standalone_registry
    from dlightrag.application.config.loading import set_config
    from tests.support.model_connections import Deployment, ring

    monkeypatch.setattr(os, "environ", os.environ.copy())
    config = _config(database, tmp_path / "working", _RUN)
    set_config(config)
    deployment = await Deployment().start()
    await deployment.publish_embedding(model="old-model", dim=_DIM)
    monkeypatch.setattr(
        standalone_registry, "PGModelBindingsStore", lambda: deployment.bindings_store
    )
    monkeypatch.setattr(
        standalone_registry, "PGModelConnectionsStore", lambda: deployment.connections_store
    )
    monkeypatch.setattr(
        standalone_registry, "deployment_cipher", lambda *_a, **_k: ring("old", "old")
    )
    provider = _NewModel()
    monkeypatch.setattr(rebuild_vdb, "create_embedding_model", lambda *_a, **_k: provider)
    await record_baselines(
        _environment(database),
        {
            (workspace, target): ("old-model", _DIM)
            for workspace in (_RUN, _LEFT)
            for target in _TARGETS
        },
    )
    pool = await asyncpg.create_pool(
        **{**PG_CONN_KWARGS, "database": database}, min_size=1, max_size=2
    )
    try:
        registry = PGWorkspaceRegistry(pool=pool)
        await registry.initialize()
        for workspace in (_RUN, _LEFT):
            await registry.upsert(workspace=workspace, display_name=None, embedding_model="label")
        args = rebuild_vdb.build_parser().parse_args(
            [
                "--target",
                "all",
                "--yes",
                "--embedding-model",
                "new-model",
                "--no-restore-sidecar-alignment",
            ]
        )

        assert await rebuild_vdb._run(config, args) == 0

        assert provider.texts[0] == "probe"
        held = PGHeldEmbeddings(
            lightrag_environment=_environment(database),
            pool=pool,
        )
        recorded = {(item.workspace, item.model) for item in await held.corpus()}
        assert {(_RUN, "new-model"), (_LEFT, "old-model")} <= recorded
        said = capsys.readouterr().out
        assert "Every workspace must be rebuilt" in said
        assert f"Still recorded under another embedding: {_LEFT}." in said
    finally:
        await pool.close()


async def test_rebuild_memory_vectors_migrates_dimension_and_unblocks_embedding_guard(
    database: str, tmp_path: Path
) -> None:
    """Offline rebuild migrates Memory's halfvec column to a new dimension and backfills active
    records so EmbeddingGuard accepts the new Model Bindings publication."""
    from dlightrag_memory import Memory, MemoryProvenance
    from dlightrag_memory.ports import vector_space
    from dlightrag_memory.postgres import PostgresMemoryStore, embedding_column_dim

    from dlightrag.adapters.postgres import rebuild_vdb
    from dlightrag.engine.ai.settings import EmbeddingSettings

    class _OldEmbedder:
        dim = _DIM
        embedding_fingerprint = vector_space("old-model", _DIM)
        relevance_floor = 0.5

        async def embed_documents(self, texts: Sequence[str]) -> Sequence[list[float]]:
            return [[1.0] + [0.0] * (_DIM - 1) for _ in texts]

        async def embed_query(self, text: str) -> list[float]:
            return [1.0] + [0.0] * (_DIM - 1)

    class _Dim16Client:
        supports_asymmetric = False

        async def embed_texts(self, texts: Sequence[str], *, context: str = "document") -> Any:
            import numpy as np

            return np.array([[1.0] + [0.0] * 15 for _ in texts], dtype=np.float32)

    pool = await asyncpg.create_pool(
        **{**PG_CONN_KWARGS, "database": database}, min_size=1, max_size=3
    )
    try:
        store = PostgresMemoryStore(pool=pool, embedder=_OldEmbedder())
        await store.initialize()
        await Memory(store).remember(
            owner_id="alpha",
            kind="fact",
            body="Lives in Munich.",
            provenance=MemoryProvenance(origin_kind="management", origin_id="seed"),
            idempotency_key="seed-munich",
        )
        held = PGHeldEmbeddings(lightrag_environment=_environment(database), pool=pool)
        assert await held.memory_dimension() == _DIM

        config = _config(database, tmp_path / "working", _WORKSPACE)
        new_embedding = EmbeddingSettings(
            provider="voyage",
            model="new-dim-model",
            api_key="key",
            dim=16,
            startup_probe=False,
        )
        stats = await rebuild_vdb.rebuild_memory_vectors(
            config=config,
            embedding=new_embedding,
            multimodal_embedder=_Dim16Client(),
            batch_size=10,
        )

        assert stats.previous_dim == _DIM
        assert stats.current_dim == 16
        assert stats.migrated is True
        assert stats.backfilled == 1
        assert await held.memory_dimension() == 16
        async with pool.acquire() as conn:
            assert await embedding_column_dim(conn) == 16  # type: ignore[arg-type]
            fp = await conn.fetchval(
                "SELECT embedding_fingerprint FROM dlightrag_memory_records WHERE owner_id = 'alpha'"
            )
            assert fp == vector_space("new-dim-model", 16)
    finally:
        await pool.close()
