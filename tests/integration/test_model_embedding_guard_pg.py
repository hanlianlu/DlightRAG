# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The embedding guard against what PostgreSQL really holds: the baselines LightRAG records for
every registered workspace, and the declared dimension of Memory's column."""

import logging
import os
import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Any

import asyncpg
import pytest
from dlightrag_memory.ports import vector_space
from dlightrag_memory.postgres import PostgresMemoryStore
from lightrag.config_store import (
    create_configuration_storage,
    record_embedding_baseline,
    resolve_configuration_storage,
)
from lightrag.kg.factory import get_storage_class
from lightrag.kg.shared_storage import initialize_share_data
from lightrag.utils import EmbeddingFunc

from dlightrag.adapters.postgres.corpus.workspaces import PGWorkspaceRegistry
from dlightrag.adapters.postgres.held_embeddings import PGHeldEmbeddings
from dlightrag.application.errors import ApplicationUnavailableError
from dlightrag.application.model_connections.bindings import EmbeddingAssignment
from dlightrag.application.model_connections.embedding import CorpusEmbedding, EmbeddingGuard
from tests.support.pg import PG_CONN_KWARGS, drop_database, skip_without_postgres

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


class _Embedder:
    """The Memory dense leg's embedder, as far as its column is concerned."""

    dim = 8
    embedding_fingerprint = vector_space("embedder", 8)
    relevance_floor = None

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[list[float]]:
        return [[0.0] * self.dim for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [0.0] * self.dim


def assignment(model: str, dim: int) -> EmbeddingAssignment:
    return EmbeddingAssignment.model_validate(
        {"connection": str(uuid.uuid4()), "provider": "voyage", "model": model, "dim": dim}
    )


@pytest.fixture
async def database(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[dict[str, str]]:
    """A scratch database, and LightRAG's environment for it, which the process then restores."""
    await skip_without_postgres()
    name = f"dlightrag_embedding_guard_{uuid.uuid4().hex[:12]}"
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
    monkeypatch.setattr(os, "environ", os.environ.copy())
    try:
        yield {
            "POSTGRES_HOST": str(PG_CONN_KWARGS["host"]),
            "POSTGRES_PORT": str(PG_CONN_KWARGS["port"]),
            "POSTGRES_USER": str(PG_CONN_KWARGS["user"]),
            "POSTGRES_PASSWORD": str(PG_CONN_KWARGS["password"]),
            "POSTGRES_DATABASE": name,
            "POSTGRES_WORKSPACE": "",
        }
    finally:
        await drop_database(name)


async def record_baselines(
    environment: dict[str, str], baselines: dict[tuple[str, str], Any]
) -> None:
    """Record what LightRAG records when a workspace's target is first filled."""
    os.environ.update(environment)
    initialize_share_data(workers=1)
    storage = create_configuration_storage(
        get_storage_class(resolve_configuration_storage("", kv_storage="PGKVStorage")),
        global_config={"kv_storage": "PGKVStorage", "vector_storage": "PGVectorStorage"},
        embedding_func=None,
    )
    await storage.initialize()

    async def embed(texts: list[str], **_: Any) -> Any:
        raise AssertionError("recording a baseline embeds nothing")

    try:
        for (workspace, target), (model, dim) in baselines.items():
            func = EmbeddingFunc(embedding_dim=dim, func=embed, model_name=model)
            await record_embedding_baseline(
                storage, workspace=workspace, target=target, embedding_func=func
            )
    finally:
        await storage.finalize()


async def test_the_guard_reads_every_workspaces_baselines_and_memorys_column(
    database: dict[str, str],
) -> None:
    pool = await asyncpg.create_pool(
        **{**PG_CONN_KWARGS, "database": database["POSTGRES_DATABASE"]}, min_size=1, max_size=4
    )
    try:
        held = PGHeldEmbeddings(
            lightrag_environment=database,
            kv_storage="PGKVStorage",
            vector_storage="PGVectorStorage",
            pool=pool,
        )
        # A deployment that has registered no workspace and used no Memory holds nothing.
        assert await held.corpus() == () and await held.memory_dimension() is None

        registry = PGWorkspaceRegistry(pool=pool)
        await registry.initialize()
        for workspace in ("sales", "ops", "empty"):
            # The registry's own embedding label is display metadata, and is not consulted.
            await registry.upsert(workspace=workspace, display_name=None, embedding_model="label")
        await record_baselines(
            database,
            {
                ("sales", "chunks"): ("old-model", 8),
                ("sales", "entities"): ("old-model", 8),
                ("ops", "chunks"): ("new-model", 8),
            },
        )
        await PostgresMemoryStore(pool=pool, embedder=_Embedder()).initialize()

        assert set(await held.corpus()) == {
            CorpusEmbedding("sales", "chunks", "old-model", 8),
            CorpusEmbedding("sales", "entities", "old-model", 8),
            CorpusEmbedding("ops", "chunks", "new-model", 8),
        }
        assert await held.memory_dimension() == 8
        guard = EmbeddingGuard(held)
        # Another dimension differs everywhere a vector is held, Memory's column included.
        reasons = await guard.refusals(assignment("new-model", 16))
        assert [reason.split(":")[0] for reason in reasons] == [
            "workspace 'ops', chunks",
            "workspace 'sales', entities",
            "workspace 'sales', chunks",
            "Memory's vector column holds 8 dimensions, not 16",
        ]
        # Another model at Memory's dimension differs only where a corpus holds the old one.
        reasons = await guard.refusals(assignment("new-model", 8))
        assert [reason.split(":")[0] for reason in reasons] == [
            "workspace 'sales', entities",
            "workspace 'sales', chunks",
        ]
    finally:
        await pool.close()


async def test_baselines_that_cannot_be_read_refuse_the_publication_and_say_where_in_the_log(
    database: dict[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    pool = await asyncpg.create_pool(
        **{**PG_CONN_KWARGS, "database": database["POSTGRES_DATABASE"]}, min_size=1, max_size=4
    )
    held = PGHeldEmbeddings(
        lightrag_environment=database,
        kv_storage="PGKVStorage",
        vector_storage="PGVectorStorage",
        pool=pool,
    )
    caplog.set_level(logging.WARNING)
    try:
        registry = PGWorkspaceRegistry(pool=pool)
        await registry.initialize()
        await registry.upsert(workspace="sales", display_name=None, embedding_model="label")
        # A record in a shape this LightRAG cannot read is not an absent one.
        os.environ.update(database)
        storage = create_configuration_storage(
            get_storage_class(resolve_configuration_storage("", kv_storage="PGKVStorage")),
            global_config={"kv_storage": "PGKVStorage", "vector_storage": "PGVectorStorage"},
            embedding_func=None,
        )
        await storage.initialize()
        await storage.upsert(
            {"sales/embedding/chunks": {"schema_version": 999, "value": {"model": "m", "dim": 8}}}
        )
        await storage.index_done_callback()
        await storage.finalize()

        with pytest.raises(ApplicationUnavailableError):
            await held.corpus()
        (warning,) = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert "ConfigurationStorageError" in warning and "'sales'" in warning

        # So is a database that does not answer.
        await pool.close()
        with pytest.raises(ApplicationUnavailableError):
            await held.corpus()
    finally:
        await pool.close()
