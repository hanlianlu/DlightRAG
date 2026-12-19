# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What the stored vectors say they were made with, read from PostgreSQL (ADR 0127, Decision 4).

A corpus's answer is LightRAG's own: each registered workspace records, per vector target, the
embedding baseline it was filled under in LightRAG's configuration storage, which is opened as
LightRAG opens it, without building a workspace. ``dlightrag_workspace_meta.embedding_model``
is display metadata and is not consulted. Memory's answer is the declared dimension of its
``halfvec`` column, which it creates once.
"""

import logging
import os
from collections.abc import Mapping
from typing import Any

import asyncpg
from dlightrag_memory.postgres import embedding_column_dim
from lightrag.config_store import (
    create_configuration_storage,
    read_embedding_baselines,
    resolve_configuration_storage,
)
from lightrag.kg.factory import get_storage_class
from lightrag.kg.shared_storage import initialize_share_data

from dlightrag.adapters.postgres.core._operations import ConnectionPool, PostgresOperationRunner
from dlightrag.adapters.postgres.corpus.lightrag_storage import KV_STORAGE, VECTOR_STORAGE
from dlightrag.application.errors import ApplicationUnavailableError
from dlightrag.application.model_connections.embedding import CorpusEmbedding

_WORKSPACES = "SELECT workspace FROM dlightrag_workspace_meta ORDER BY workspace"
#: What a read of the baselines can fail with: the database (asyncpg, or the socket under it) and
#: LightRAG's own storage, whose ``ConfigurationStorageError`` (a record that does not parse, a
#: read that gave no definite answer) and the process-wide client's refusal of another vector
#: setup are both ``RuntimeError``.
_UNREADABLE = (RuntimeError, asyncpg.PostgresError, asyncpg.InterfaceError, OSError)

logger = logging.getLogger(__name__)


class PGHeldEmbeddings(PostgresOperationRunner):
    """``lightrag_environment`` is LightRAG's own PostgreSQL environment (it connects from
    environment variables). The storages are those the corpora run on: the process shares one
    LightRAG client, which refuses a different vector setup, and the configuration storage follows
    the KV storage as it does for a workspace."""

    def __init__(
        self,
        *,
        lightrag_environment: Mapping[str, str],
        pool: ConnectionPool | None = None,
    ) -> None:
        super().__init__(pool=pool)
        self._environment = lightrag_environment
        self._global_config = {"kv_storage": KV_STORAGE, "vector_storage": VECTOR_STORAGE}

    async def corpus(self) -> tuple[CorpusEmbedding, ...]:
        reading: list[str] = []  # the workspace being read, for the log
        try:
            return await self._read_corpus(reading)
        except _UNREADABLE as exc:
            # What could not be read is not absent: it is not known, and nothing is published on it.
            logger.warning(
                "The embedding baselines could not be read (%s), at workspace %r",
                type(exc).__name__,
                reading[-1] if reading else None,
            )
            raise ApplicationUnavailableError(
                "The embedding each corpus holds could not be read; try again"
            ) from None

    async def _read_corpus(self, reading: list[str]) -> tuple[CorpusEmbedding, ...]:
        async def workspaces(conn: Any) -> list[str]:
            if await conn.fetchval("SELECT to_regclass('dlightrag_workspace_meta')") is None:
                return []
            return [row["workspace"] for row in await conn.fetch(_WORKSPACES)]

        if not (registered := await self._run(workspaces)):
            return ()
        os.environ.update(self._environment)
        initialize_share_data(workers=1)
        backend = resolve_configuration_storage(
            os.environ.get("LIGHTRAG_CONFIG_STORAGE", ""),
            kv_storage=KV_STORAGE,
        )
        storage = create_configuration_storage(
            get_storage_class(backend), global_config=self._global_config, embedding_func=None
        )
        held: list[CorpusEmbedding] = []
        try:
            await storage.initialize()
            for workspace in registered:
                reading.append(workspace)
                for target, baseline in (
                    await read_embedding_baselines(storage, workspace)
                ).items():
                    if baseline is not None:
                        held.append(
                            CorpusEmbedding(workspace, target, baseline.model, baseline.dim)
                        )
        finally:
            await storage.finalize()
        return tuple(held)

    async def memory_dimension(self) -> int | None:
        return await self._run(embedding_column_dim)


__all__ = ["PGHeldEmbeddings"]
