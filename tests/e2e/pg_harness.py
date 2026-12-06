# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Helpers for the opt-in PostgreSQL + LightRAG smoke tests."""

import hashlib
import os
import re
from collections.abc import AsyncIterator, Awaitable, Mapping, MutableMapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from dlightrag.application.config.sections import DlightragConfig
from dlightrag.engine.ai.bindings import pinned_to
from dlightrag.engine.ai.fingerprints import ModelEndpointFingerprint
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import EmbeddingSettings
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.rag.lightrag.models import LightRagModels
from tests.support.model_connections import (
    StaticBindings,
    StaticBindingsSource,
    embedding_clients,
)
from tests.support.pg import drop_scratch_database

RUN_E2E_ENV = "RUN_E2E_PG"
REQUIRED_EXTENSIONS = ("vector", "pg_textsearch", "pg_jieba", "pg_trgm")
REQUIRED_PRELOAD_LIBRARIES = ("pg_textsearch", "pg_jieba")


def e2e_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return whether PostgreSQL E2E tests were explicitly enabled."""
    value = (os.environ if env is None else env).get(RUN_E2E_ENV, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def pg_conn_kwargs_from_env(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Build asyncpg kwargs from the E2E-only environment, never the app's settings."""
    source = os.environ if env is None else env

    def get(name: str, default: str) -> str:
        return source.get(f"E2E_PG_POSTGRES_{name}") or default

    return {
        "host": get("HOST", "localhost"),
        "port": int(get("PORT", "5432")),
        "user": get("USER", "dlightrag"),
        "password": get("PASSWORD", "dlightrag"),
        "database": get("DATABASE", "dlightrag"),
    }


def missing_preload_libraries(setting: str) -> list[str]:
    """Return required libraries missing from shared_preload_libraries."""
    loaded = {item.strip().strip('"').strip("'") for item in setting.split(",") if item.strip()}
    return [name for name in REQUIRED_PRELOAD_LIBRARIES if name not in loaded]


@dataclass(frozen=True)
class PgPrereqReport:
    server_version: str
    server_major: int
    installed_extensions: tuple[str, ...]
    shared_preload_libraries: str

    @property
    def missing_extensions(self) -> list[str]:
        installed = set(self.installed_extensions)
        return [name for name in REQUIRED_EXTENSIONS if name not in installed]

    @property
    def missing_preload_libraries(self) -> list[str]:
        return missing_preload_libraries(self.shared_preload_libraries)


async def fetch_pg_prereq_report(conn: Any) -> PgPrereqReport:
    """Read PG major version, installed extensions, and preload settings."""
    version_num = int(await conn.fetchval("SHOW server_version_num"))
    version = str(await conn.fetchval("SHOW server_version"))
    preload = str(await conn.fetchval("SHOW shared_preload_libraries"))
    rows = await conn.fetch(
        "SELECT extname FROM pg_extension WHERE extname = ANY($1::text[]) ORDER BY extname",
        list(REQUIRED_EXTENSIONS),
    )
    return PgPrereqReport(
        server_version=version,
        server_major=version_num // 10000,
        installed_extensions=tuple(row["extname"] for row in rows),
        shared_preload_libraries=preload,
    )


def make_workspace_name(prefix: str = "e2e_pg") -> str:
    """Build a PostgreSQL-safe workspace identifier."""
    token = hashlib.sha1(os.urandom(16)).hexdigest()[:10]
    return f"{prefix}_{token}"


@asynccontextmanager
async def isolated_pg_database(
    env: MutableMapping[str, str] | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Provision one disposable database without touching the configured database."""
    import asyncpg

    target_env = os.environ if env is None else env
    database_env = "E2E_PG_POSTGRES_DATABASE"
    configured_kwargs = pg_conn_kwargs_from_env(target_env)
    admin_kwargs = {**configured_kwargs, "database": "postgres"}
    database = make_workspace_name("dlightrag_e2e_pg")
    if database == str(configured_kwargs["database"]):
        raise RuntimeError("isolated E2E database must differ from the configured database")
    test_kwargs = {**configured_kwargs, "database": database}
    previous_database = target_env.get(database_env)
    created = False

    try:
        admin = await asyncpg.connect(**admin_kwargs)
        try:
            await admin.execute(f'CREATE DATABASE "{database}"')
            created = True
        finally:
            await admin.close()

        test_conn = await asyncpg.connect(**test_kwargs)
        try:
            for extension in REQUIRED_EXTENSIONS:
                await test_conn.execute(f'CREATE EXTENSION IF NOT EXISTS "{extension}"')
        finally:
            await test_conn.close()

        target_env[database_env] = database
        try:
            yield test_kwargs
        finally:
            if previous_database is None:
                target_env.pop(database_env, None)
            else:
                target_env[database_env] = previous_database
    finally:
        if created:
            admin = await asyncpg.connect(**admin_kwargs)
            try:
                await drop_scratch_database(admin, database)
            finally:
                await admin.close()


def make_e2e_config(
    *,
    working_dir: Path,
    workspace: str,
    conn_kwargs: Mapping[str, Any],
) -> DlightragConfig:
    """Create a compact config for the local fake-model E2E smoke."""
    return DlightragConfig(
        _env_file=None,
        deployment={"workspace": workspace, "working_dir": str(working_dir)},
        storage={
            "postgres": {
                "host": str(conn_kwargs["host"]),
                "port": int(conn_kwargs["port"]),
                "user": str(conn_kwargs["user"]),
                "password": str(conn_kwargs["password"]),
                "database": str(conn_kwargs["database"]),
                "pool_min_size": 1,
                "pool_max_size": 2,
            }
        },
        # What the models are comes from the Model Bindings revision the test runs on; the
        # config keeps the process's queue sizes.
        models={
            "max_concurrency": 1,
            "lightrag": {"embedding_concurrency": 1, "embedding_batch_size": 2},
        },
        corpus={
            "ingestion": {
                "chunk_token_size": 128,
                "pipeline": {"max_concurrency": 1},
            },
            "retrieval": {"bm25_enabled": True},
        },
    )


def stable_vector(seed: str | bytes, *, dim: int = 8) -> list[float]:
    """Return a deterministic non-zero embedding vector."""
    raw = seed if isinstance(seed, bytes) else seed.encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    values = [((digest[i] / 255.0) * 2.0) - 1.0 for i in range(dim)]
    norm = sum(v * v for v in values) ** 0.5 or 1.0
    return [v / norm for v in values]


def image_seed(image: Image.Image) -> bytes:
    """Build a deterministic seed for a PIL image."""
    normalized = image.convert("RGB")
    return b"|".join(
        [
            str(normalized.size).encode("ascii"),
            normalized.mode.encode("ascii"),
            normalized.tobytes(),
        ]
    )


class FakeMultimodalEmbedder:
    """Small deterministic multimodal embedder for local E2E runs."""

    supports_asymmetric = True
    supports_images = True
    input_modality = "multimodal"
    batch_size = 4

    def __init__(self, *, dim: int = 8) -> None:
        self.dim = dim
        self.model = "e2e-fake-multimodal"
        self.fingerprint = ModelEndpointFingerprint(
            provider="e2e-fake", model=self.model, endpoint_fingerprint=None
        )

    async def aclose(self) -> None:
        return None

    async def probe_image_embedding(self) -> None:
        return None

    async def embed_texts(
        self, texts: list[str], *, context: str = "document"
    ) -> list[list[float]]:
        return [stable_vector(f"{context}:{text}", dim=self.dim) for text in texts]

    async def embed_index_fused(self, items: list[tuple[str, Image.Image]]) -> list[list[float]]:
        return [
            stable_vector(f"{description}:{image_seed(image)}", dim=self.dim)
            for description, image in items
        ]

    async def embed_query_images(self, images: list[Image.Image]) -> list[list[float]]:
        return [stable_vector(f"query:{image_seed(image)}", dim=self.dim) for image in images]


async def fake_lightrag_llm(prompt: str, **_: Any) -> str:
    """Return deterministic local extraction and query-keyword payloads."""
    if re.search(r"keyword", prompt, re.IGNORECASE):
        return '{"high_level_keywords": ["image"], "low_level_keywords": ["native image"]}'
    return (
        '{"entities":['
        '{"name":"LightRAG","type":"Artifact",'
        '"description":"LightRAG provides the document graph path."},'
        '{"name":"PostgreSQL","type":"Artifact",'
        '"description":"PostgreSQL stores the document graph."}'
        '],"relationships":['
        '{"source":"LightRAG","target":"PostgreSQL","keywords":"storage",'
        '"description":"LightRAG uses PostgreSQL storage."}'
        "]}"
    )


#: The Model Bindings revision every E2E call runs on.
E2E_REVISION = "sha256:e2e"


def e2e_bindings(*, dim: int = 8) -> StaticBindingsSource:
    """The one revision the E2E tests run on, which embeds with the fake embedder's space."""
    return StaticBindingsSource(
        StaticBindings(revision=E2E_REVISION).with_uses(
            embedding=EmbeddingSettings(model="e2e-fake-multimodal", dim=dim)
        )
    )


async def as_run[T](call: Awaitable[T]) -> T:
    """Await ``call`` as a Run does, pinned to :data:`E2E_REVISION`: LightRAG's model functions
    raise for a call that has none, so a test that builds a workspace or runs an executor is not
    given one for free."""
    with pinned_to(E2E_REVISION):
        return await call


class _FakeCompletion:
    """The chat client LightRAG's dispatchers lease, answering with the deterministic payloads."""

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    async def __call__(self, messages: list[dict[str, Any]], **_: Any) -> str:
        return await fake_lightrag_llm(str(messages[-1]["content"]))

    async def aclose(self) -> None:
        return None


def install_fake_model_functions(monkeypatch: Any, *, dim: int = 8) -> LightRagModels:
    """Replace the clients LightRAG's model functions lease, so that no call leaves the machine,
    and return the models every WorkspaceRag of the test is built with."""
    import dlightrag.engine.rag.lightrag.models as lightrag_models

    embedder = FakeMultimodalEmbedder(dim=dim)
    monkeypatch.setattr(lightrag_models, "CompletionModel", _FakeCompletion)
    return LightRagModels(
        bindings=e2e_bindings(dim=dim),
        scheduler=ModelScheduler(max_concurrency=4),
        telemetry=NOOP_TELEMETRY,
        embeddings=embedding_clients(lambda _settings: embedder),
    )
