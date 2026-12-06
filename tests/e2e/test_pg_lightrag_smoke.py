# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Opt-in PostgreSQL + LightRAG main-path smoke tests.

Run with:
    RUN_E2E_PG=1 uv run pytest tests/e2e -m e2e_pg -q
"""

import asyncio
from pathlib import Path
from typing import Any, cast

import pytest

from dlightrag.adapters.postgres.core._version import REQUIRED_POSTGRES_MAJOR
from dlightrag.application.config.loading import set_config
from dlightrag.engine.rag.retrieval.filtering import metadata_filter_scope
from dlightrag.engine.rag.retrieval.models import (
    MetadataFilter,
    MetadataScope,
)
from tests.e2e.pg_harness import (
    E2E_REVISION,
    RUN_E2E_ENV,
    as_run,
    e2e_bindings,
    e2e_enabled,
    fetch_pg_prereq_report,
    install_fake_model_functions,
    isolated_pg_database,
    make_e2e_config,
    make_workspace_name,
    pg_conn_kwargs_from_env,
    stable_vector,
)
from tests.support.config_helpers import clone_config, mutate_config
from tests.support.pg import delete_runs
from tests.support.workspace_leases import leasing

pytestmark = [
    pytest.mark.e2e_pg,
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(
        not e2e_enabled(),
        reason=f"set {RUN_E2E_ENV}=1 to run PostgreSQL E2E smoke tests",
    ),
]


def _only_document(batch: dict) -> dict:
    """Return the single settled document of a one-file local ingest."""
    assert batch["errors"] == []
    (document,) = batch["results"]
    return document


@pytest.fixture(scope="module", autouse=True)
async def _isolated_pg_database():
    async with isolated_pg_database():
        yield


@pytest.fixture
async def pg_conn():
    import asyncpg

    conn = await asyncpg.connect(**pg_conn_kwargs_from_env())
    try:
        yield conn
    finally:
        await conn.close()


async def test_pg_extensions_and_preload_are_ready(pg_conn) -> None:
    report = await fetch_pg_prereq_report(pg_conn)

    assert report.server_major == REQUIRED_POSTGRES_MAJOR, report.server_version
    assert report.missing_extensions == []
    assert report.missing_preload_libraries == []


async def test_initialized_default_runtime_does_not_capture_tenant_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pg_conn,
) -> None:
    from dlightrag.adapters.postgres.core._pool import pg_pool
    from dlightrag.adapters.postgres.corpus.corpus import build_pg_corpus_backend
    from dlightrag.application.settings.projections import rag_settings
    from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
    from dlightrag.engine.rag.workspace.workspace_rag import WorkspaceRag

    conn_kwargs = pg_conn_kwargs_from_env()
    deployment_workspace = make_workspace_name("deployment")
    tenant_workspace = make_workspace_name("tenant")
    deployment_cfg = make_e2e_config(
        working_dir=tmp_path / "storage",
        workspace=deployment_workspace,
        conn_kwargs=conn_kwargs,
    )
    tenant_cfg = clone_config(deployment_cfg)
    mutate_config(tenant_cfg, "deployment.workspace", tenant_workspace)
    set_config(deployment_cfg)
    models = install_fake_model_functions(monkeypatch)

    deployment = await WorkspaceRag.acreate(
        workspace_id=deployment_workspace,
        settings=rag_settings(deployment_cfg),
        backend=build_pg_corpus_backend(deployment_cfg),
        models=models,
        telemetry=NOOP_TELEMETRY,
    )
    tenant = None
    try:
        tenant = await WorkspaceRag.acreate(
            workspace_id=tenant_workspace,
            settings=rag_settings(tenant_cfg),
            backend=build_pg_corpus_backend(tenant_cfg),
            models=models,
            telemetry=NOOP_TELEMETRY,
        )
        doc_path = tmp_path / "workspace-isolation.md"
        doc_path.write_text("Tenant workspace isolation marker.", encoding="utf-8")
        result = _only_document(
            await as_run(
                tenant.aingest(
                    source_type="local",
                    documents=[{"path": str(doc_path)}],
                    replace=True,
                    title="Workspace isolation",
                )
            )
        )

        assert (
            await pg_conn.fetchval(
                "SELECT COUNT(*) FROM lightrag_doc_full WHERE workspace = $1 AND id = $2",
                tenant_workspace,
                result["doc_id"],
            )
            == 1
        )
        assert (
            await pg_conn.fetchval(
                "SELECT COUNT(*) FROM lightrag_doc_full WHERE workspace = $1 AND id = $2",
                deployment_workspace,
                result["doc_id"],
            )
            == 0
        )
    finally:
        if tenant is not None:
            if tenant._initialized:
                await tenant.areset()
            await tenant.aclose()
        if deployment._initialized:
            await deployment.areset()
        await deployment.aclose()
        await pg_pool.close()


async def test_unified_text_ingest_replace_and_filtered_retrieval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.adapters.postgres.core._pool import pg_pool
    from dlightrag.adapters.postgres.corpus.corpus import build_pg_corpus_backend
    from dlightrag.adapters.postgres.corpus.file_panel import PGFilePanelStore
    from dlightrag.adapters.postgres.corpus.pg_metadata_index import PGMetadataIndex
    from dlightrag.application.corpus_admin.file_panel import FilePanelPageRequest
    from dlightrag.application.settings.projections import rag_settings
    from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
    from dlightrag.engine.rag.corpus.downloads import (
        LocalDownloadTarget,
        SourceDownloadNotFoundError,
        SourceDownloadService,
    )
    from dlightrag.engine.rag.workspace.workspace_rag import WorkspaceRag

    conn_kwargs = pg_conn_kwargs_from_env()
    workspace = make_workspace_name()
    cfg = make_e2e_config(
        working_dir=tmp_path / "storage",
        workspace=workspace,
        conn_kwargs=conn_kwargs,
    )
    set_config(cfg)
    models = install_fake_model_functions(monkeypatch)

    service = await WorkspaceRag.acreate(
        workspace_id=workspace,
        settings=rag_settings(cfg),
        backend=build_pg_corpus_backend(cfg),
        models=models,
        telemetry=NOOP_TELEMETRY,
    )
    doc_path = tmp_path / "pg-native-smoke.md"
    doc_text = (
        "# PG native smoke document\n\n"
        "This document proves metadata filtering, BM25 retrieval, vector storage, "
        "and replace semantics against the PostgreSQL LightRAG path.\n"
    )
    doc_path.write_text(doc_text, encoding="utf-8")

    try:
        first = _only_document(
            await as_run(
                service.aingest(
                    source_type="local",
                    documents=[{"path": str(doc_path)}],
                    replace=True,
                    title="PG E2E Document",
                    metadata={"e2e_case": " pg "},
                )
            )
        )
        second = _only_document(
            await as_run(
                service.aingest(
                    source_type="local",
                    documents=[{"path": str(doc_path)}],
                    replace=True,
                    title="PG E2E Document",
                    metadata={"e2e_case": " pg "},
                )
            )
        )

        doc_id = second["doc_id"]
        chunk_id = second["chunks"][0]
        assert first["doc_id"] == doc_id
        assert first["chunks"] == second["chunks"]

        metadata = await service.aget_metadata(doc_id)
        assert metadata["filename"] == doc_path.name
        assert metadata["title"] == "PG E2E Document"

        assert service._metadata_index is not None
        doc_ids = await service._metadata_index.query(MetadataFilter(custom={"e2e_case": "pg"}))
        assert doc_ids == [doc_id]

        assert service._lightrag_stores is not None
        scope = await service._lightrag_stores.resolve_scope(
            MetadataFilter(custom={"e2e_case": "pg"})
        )
        assert scope.doc_exists is True
        assert scope.candidate_count >= 1
        assert scope.candidate_count_exact is True

        assert service._bm25 is not None
        bm25_rows = await service._bm25.search(
            "PG native smoke document",
            scope=scope,
            top_k=5,
        )
        assert any(row["chunk_id"] == chunk_id for row in bm25_rows)

        assert service._lightrag_stores is not None
        raw_chunks = await service._lightrag_stores.get_text_chunks([chunk_id])
        indexed_text = str(raw_chunks[0]["content"])
        query_embedding = stable_vector(f"document:{indexed_text}")
        missing_scope = MetadataScope(
            filters=MetadataFilter(filename="missing-doc.pdf"),
            filename_mode="exact",
            doc_exists=True,
            candidate_count=1,
            candidate_count_exact=True,
        )
        async with metadata_filter_scope(missing_scope):
            assert (
                await service._lightrag.chunks_vdb.query(
                    "",
                    top_k=5,
                    query_embedding=query_embedding,
                )
            ) == []

        async with metadata_filter_scope(scope):
            vector_rows = await service._lightrag.chunks_vdb.query(
                "",
                top_k=5,
                query_embedding=query_embedding,
            )
        assert any(row["id"] == chunk_id for row in vector_rows)

        assert (await service.aget_metadata(doc_id))["filename"] == doc_path.name
        downloads = SourceDownloadService(
            settings=service.settings,
            metadata_index=service._metadata_index,
            workspace_id=workspace,
        )
        ready_download = await downloads.prepare(doc_id)
        assert isinstance(ready_download, LocalDownloadTarget)
        assert ready_download.path.read_bytes() == doc_path.read_bytes()
        # The replacement is kept under the document's own name, where its locator
        # points, and not beside the version it replaced; LightRAG's copy is gone.
        assert [path.name for path in ready_download.path.parent.iterdir() if path.is_file()] == [
            doc_path.name
        ]
        corpus = cfg.corpus_dir_path / workspace
        assert not (corpus / doc_path.name).exists()
        assert not (corpus / "__parsed__" / doc_path.name).exists()
        ready_files = await PGFilePanelStore().list_processed_files(
            workspace,
            page=FilePanelPageRequest(limit=10),
        )
        assert doc_id in {item.doc_id for item in ready_files.items}

        # Model a hard exit after LightRAG reaches PROCESSED but before the
        # application commit marker. Every direct surface must immediately
        # fail closed while the same durable artifacts remain in PostgreSQL.
        import asyncpg

        conn = await asyncpg.connect(**conn_kwargs)
        try:
            await conn.execute(
                "UPDATE dlightrag_doc_metadata "
                "SET _dlightrag_finalization_complete = FALSE "
                "WHERE workspace = $1 AND doc_id = $2",
                workspace,
                doc_id,
            )
        finally:
            await conn.close()

        assert await service.aget_metadata(doc_id) == {}
        assert await PGMetadataIndex(workspace).query(MetadataFilter()) == []
        assert (await PGMetadataIndex(workspace).get_field_schema())["filters"] == []
        with pytest.raises(SourceDownloadNotFoundError):
            await downloads.prepare(doc_id)
        with pytest.raises(KeyError):
            await service.aupdate_metadata(doc_id, {"team": "hidden"})
        assert service._visual_asset_resolver is not None
        assert await service._visual_asset_resolver.resolve(chunk_id) is None

        hidden_files = await PGFilePanelStore().list_processed_files(
            workspace,
            page=FilePanelPageRequest(limit=10),
        )
        assert doc_id not in {item.doc_id for item in hidden_files.items}
        assert not any(
            row.get("chunk_id") == chunk_id
            for row in await service._bm25.search(
                "PG native smoke document",
                scope=None,
                top_k=5,
            )
        )
        assert not any(
            row.get("id") == chunk_id
            for row in await service._lightrag.chunks_vdb.query(
                "",
                top_k=5,
                query_embedding=query_embedding,
            )
        )
        hidden_retrieval = await as_run(
            service.aretrieve(
                "PG native smoke document",
                rerank=None,
                top_k=5,
                chunk_top_k=5,
            )
        )
        assert chunk_id not in {
            row.get("chunk_id") for row in hidden_retrieval.contexts.get("chunks", [])
        }

        # Restore the simulated marker, then prove observable deletion through
        # every leg of the supported default LightRAG PostgreSQL composition.
        conn = await asyncpg.connect(**conn_kwargs)
        try:
            await conn.execute(
                "UPDATE dlightrag_doc_metadata "
                "SET _dlightrag_finalization_complete = TRUE "
                "WHERE workspace = $1 AND doc_id = $2",
                workspace,
                doc_id,
            )
        finally:
            await conn.close()
        assert type(service._lightrag.full_docs).__name__ == "PGKVStorage"
        assert type(service._lightrag.chunks_vdb).__name__ == "FilteredVectorStorage"
        assert type(service._lightrag.chunks_vdb._original).__name__ == "PGVectorStorage"
        assert type(service._lightrag.chunk_entity_relation_graph).__name__ == "PGTableGraphStorage"
        assert type(service._lightrag.doc_status).__name__ == "PGDocStatusStorage"

        graph_entity_ids = ("LightRAG", "PostgreSQL")
        graph_src_id, graph_tgt_id = sorted(graph_entity_ids)
        conn = await asyncpg.connect(**conn_kwargs)
        try:
            graph_nodes_before = await conn.fetch(
                "SELECT namespace, id FROM lightrag_graph_nodes "
                "WHERE workspace = $1 AND id = ANY($2::text[]) "
                "AND properties->>'source_id' = $3",
                workspace,
                list(graph_entity_ids),
                chunk_id,
            )
            graph_edges_before = await conn.fetch(
                "SELECT namespace, src_id, tgt_id FROM lightrag_graph_edges "
                "WHERE workspace = $1 AND src_id = $2 AND tgt_id = $3 "
                "AND properties->>'source_id' = $4",
                workspace,
                graph_src_id,
                graph_tgt_id,
                chunk_id,
            )
        finally:
            await conn.close()
        assert {str(row["id"]) for row in graph_nodes_before} == set(graph_entity_ids)
        assert len(graph_edges_before) == 1
        graph_node_keys = tuple(
            (str(row["namespace"]), str(row["id"])) for row in graph_nodes_before
        )
        graph_edge_keys = tuple(
            (str(row["namespace"]), str(row["src_id"]), str(row["tgt_id"]))
            for row in graph_edges_before
        )

        deleted = await as_run(service.adelete_files(file_paths=[doc_id], dry_run=False))
        assert deleted[0]["status"] == "deleted"
        assert deleted[0]["errors"] == []
        assert not ready_download.path.exists()

        async def delete_converged() -> bool:
            conn = await asyncpg.connect(**conn_kwargs)
            try:
                vector_tables = [
                    str(row["tablename"])
                    for row in await conn.fetch(
                        "SELECT tablename FROM pg_tables "
                        "WHERE schemaname = 'public' "
                        "AND tablename LIKE 'lightrag_vdb_chunks_%'"
                    )
                ]
                vector_count = 0
                for table in vector_tables:
                    assert table.replace("_", "").isalnum()
                    vector_count += int(
                        await conn.fetchval(
                            f'SELECT COUNT(*) FROM "{table}" '
                            "WHERE workspace = $1 AND (id = $2 OR full_doc_id = $3)",
                            workspace,
                            chunk_id,
                            doc_id,
                        )
                        or 0
                    )
                graph_count = 0
                for namespace, entity_id in graph_node_keys:
                    graph_count += int(
                        await conn.fetchval(
                            "SELECT COUNT(*) FROM lightrag_graph_nodes "
                            "WHERE workspace = $1 AND namespace = $2 AND id = $3",
                            workspace,
                            namespace,
                            entity_id,
                        )
                        or 0
                    )
                for namespace, src_id, tgt_id in graph_edge_keys:
                    graph_count += int(
                        await conn.fetchval(
                            "SELECT COUNT(*) FROM lightrag_graph_edges "
                            "WHERE workspace = $1 AND namespace = $2 "
                            "AND src_id = $3 AND tgt_id = $4",
                            workspace,
                            namespace,
                            src_id,
                            tgt_id,
                        )
                        or 0
                    )
                counts = {
                    "kv": int(
                        await conn.fetchval(
                            "SELECT COUNT(*) FROM lightrag_doc_full "
                            "WHERE workspace = $1 AND id = $2",
                            workspace,
                            doc_id,
                        )
                        or 0
                    )
                    + int(
                        await conn.fetchval(
                            "SELECT COUNT(*) FROM lightrag_doc_chunks "
                            "WHERE workspace = $1 AND (id = $2 OR full_doc_id = $3)",
                            workspace,
                            chunk_id,
                            doc_id,
                        )
                        or 0
                    ),
                    "vector": vector_count,
                    "graph": graph_count,
                    "doc_status": int(
                        await conn.fetchval(
                            "SELECT COUNT(*) FROM lightrag_doc_status "
                            "WHERE workspace = $1 AND id = $2",
                            workspace,
                            doc_id,
                        )
                        or 0
                    ),
                    "product_metadata": int(
                        await conn.fetchval(
                            "SELECT COUNT(*) FROM dlightrag_doc_metadata "
                            "WHERE workspace = $1 AND doc_id = $2",
                            workspace,
                            doc_id,
                        )
                        or 0
                    ),
                }
                return all(value == 0 for value in counts.values())
            finally:
                await conn.close()

        async with asyncio.timeout(10):
            while not await delete_converged():
                await asyncio.sleep(0.05)
        assert await service.aget_metadata(doc_id) == {}
        assert await service._lightrag_stores.get_text_chunks([chunk_id]) == [None]
        after_delete = await as_run(
            service.aretrieve(
                "native image",
                rerank=None,
                top_k=5,
                chunk_top_k=5,
            )
        )
        assert chunk_id not in {
            row.get("chunk_id") for row in after_delete.contexts.get("chunks", [])
        }
    finally:
        if service._initialized:
            await service.areset()
        await service.aclose()
        await pg_pool.close()


async def test_nested_local_sources_are_parsed_from_their_flat_inputs_never_a_decoy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A folder source staged by a Run reaches LightRAG's real parser file by file.

    LightRAG looks a document up by its basename alone; running in the working
    directory, its fallbacks include operators' ``inputs/<workspace>``. Decoys of
    the same names there and in the working directory are never parsed, and the
    operators' folder is left exactly as it was.
    """
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from dlightrag.adapters.postgres.core._pool import pg_pool
    from dlightrag.adapters.postgres.corpus.corpus import build_pg_corpus_backend
    from dlightrag.application.corpus_admin.mutations import CorpusMutationService, UploadLimits
    from dlightrag.application.corpus_admin.service import IngestSpec
    from dlightrag.application.settings.projections import rag_settings
    from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
    from dlightrag.engine.rag.workspace.workspace_rag import WorkspaceRag

    conn_kwargs = pg_conn_kwargs_from_env()
    workspace = make_workspace_name("nested")
    working_dir = tmp_path / "storage"
    cfg = make_e2e_config(working_dir=working_dir, workspace=workspace, conn_kwargs=conn_kwargs)
    set_config(cfg)
    models = install_fake_model_functions(monkeypatch)
    operators = cfg.input_dir_path / workspace
    sources = {
        operators / "reports" / "q1" / "alpha.md": "# Alpha\n\nThe alpha ledger balances.\n",
        operators / "reports" / "q2" / "deep" / "beta.md": "# Beta\n\nThe beta survey closes.\n",
    }
    for path, text in sources.items():
        path.parent.mkdir(parents=True)
        path.write_text(text, encoding="utf-8")
    decoys = (operators / "alpha.md", working_dir / "beta.md")
    for decoy in decoys:
        decoy.write_text("# Decoy\n\nA decoy must never be parsed.\n", encoding="utf-8")
    before = {path: path.read_bytes() for path in operators.rglob("*") if path.is_file()}
    monkeypatch.chdir(working_dir)

    async def listed(_workspace: str) -> bool:
        return True

    mutations = CorpusMutationService(
        source_root=cfg.input_dir_path,
        corpus_root=cfg.corpus_dir_path,
        store=AsyncMock(),
        coordinator=cast(Any, SimpleNamespace()),
        upload_limits=UploadLimits(file_bytes=1_000_000, request_bytes=1_000_000),
        workspace_exists=listed,
    )
    spec, manifest = mutations._snapshot_local_spec(
        "0199a0a0-0000-7000-8000-000000000001",
        workspace,
        IngestSpec(source_type="local", path=str(operators / "reports")),
    )
    service = await WorkspaceRag.acreate(
        workspace_id=workspace,
        settings=rag_settings(cfg),
        backend=build_pg_corpus_backend(cfg),
        models=models,
        telemetry=NOOP_TELEMETRY,
    )
    try:
        batch = await as_run(
            service.aingest(
                source_type="local",
                documents=[
                    document.model_dump(exclude_none=True) for document in spec.documents or ()
                ],
                replace=True,
            )
        )

        assert batch["errors"] == []
        assert len(batch["results"]) == len(manifest) == 2
        assert service._lightrag_stores is not None
        parsed = []
        for result in batch["results"]:
            chunks = await service._lightrag_stores.get_text_chunks(result["chunks"])
            parsed.append(" ".join(str(chunk["content"]) for chunk in chunks))
        assert "alpha ledger" in parsed[0]
        assert "beta survey" in parsed[1]
        assert not any("decoy" in text.lower() for text in parsed)
        assert {path: path.read_bytes() for path in operators.rglob("*") if path.is_file()} == (
            before
        )
        # Each document keeps its own copy; the flat input LightRAG parsed and
        # archived is gone.
        corpus = cfg.corpus_dir_path / workspace
        kept = corpus / "__local_sources__"
        assert sorted(path.name for path in kept.iterdir()) == ["alpha.md", "beta.md"]
        assert (kept / "alpha.md").read_text(encoding="utf-8") == sources[
            operators / "reports" / "q1" / "alpha.md"
        ]
        for name in ("alpha.md", "beta.md"):
            assert not (corpus / name).exists()
            assert not (corpus / "__parsed__" / name).exists()
    finally:
        if service._initialized:
            await service.areset()
        await service.aclose()
        await pg_pool.close()


async def test_a_document_is_listed_while_the_rest_of_its_batch_is_still_parsing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LightRAG's real pipeline settles one document of a batch long before the other.

    The Files panel lists the first as soon as DlightRAG finalized it, while the
    second is still with the parser: the second's parse waits, within a bound, for
    the first to be listed. The batch then completes both.
    """
    import lightrag.pipeline as lightrag_pipeline

    from dlightrag.adapters.postgres.core._pool import pg_pool
    from dlightrag.adapters.postgres.corpus.corpus import build_pg_corpus_backend
    from dlightrag.adapters.postgres.corpus.file_panel import PGFilePanelStore
    from dlightrag.application.corpus_admin.file_panel import FilePanelPageRequest
    from dlightrag.application.settings.projections import rag_settings
    from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
    from dlightrag.engine.rag.workspace.workspace_rag import WorkspaceRag

    conn_kwargs = pg_conn_kwargs_from_env()
    workspace = make_workspace_name("settled")
    cfg = make_e2e_config(
        working_dir=tmp_path / "storage", workspace=workspace, conn_kwargs=conn_kwargs
    )
    set_config(cfg)
    models = install_fake_model_functions(monkeypatch)
    sources = []
    for name, text in (
        ("alpha.md", "# Alpha\n\nThe alpha ledger balances.\n"),
        ("beta.md", "# Beta\n\nThe beta survey closes.\n"),
    ):
        path = tmp_path / "sources" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        sources.append(path)

    async def listed() -> set[str]:
        page = await PGFilePanelStore().list_processed_files(workspace, page=FilePanelPageRequest())
        return {Path(item.file_path).name for item in page.items}

    listed_while_beta_parsed: set[str] = set()
    real_get_parser = lightrag_pipeline.get_parser

    class _HeldParser:
        """The engine LightRAG picked; beta's parse first waits for alpha to be listed."""

        def __init__(self, parser: Any) -> None:
            self._parser = parser

        def __getattr__(self, name: str) -> Any:
            return getattr(self._parser, name)

        async def parse(self, context: Any) -> Any:
            if Path(context.file_path).name == "beta.md":
                loop = asyncio.get_running_loop()
                deadline = loop.time() + 30
                while "alpha.md" not in (names := await listed()) and loop.time() < deadline:
                    await asyncio.sleep(0.1)
                listed_while_beta_parsed.update(names)
            return await self._parser.parse(context)

    def get_parser(*args: Any, **kwargs: Any) -> Any:
        parser = real_get_parser(*args, **kwargs)
        return None if parser is None else _HeldParser(parser)

    monkeypatch.setattr(lightrag_pipeline, "get_parser", get_parser)
    service = await WorkspaceRag.acreate(
        workspace_id=workspace,
        settings=rag_settings(cfg),
        backend=build_pg_corpus_backend(cfg),
        models=models,
        telemetry=NOOP_TELEMETRY,
    )
    try:
        batch = await as_run(
            service.aingest(
                source_type="local",
                documents=[{"path": str(path)} for path in sources],
                replace=False,
            )
        )

        assert batch["errors"] == []
        assert len(batch["results"]) == 2
        assert listed_while_beta_parsed == {"alpha.md"}
        assert await listed() == {"alpha.md", "beta.md"}
    finally:
        if service._initialized:
            await service.areset()
        await service.aclose()
        await pg_pool.close()


async def test_a_document_ingested_with_no_pin_fails_and_one_with_a_pin_is_extracted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LightRAG turns the dispatcher's refusal into a failed document: no revision is guessed,
    so an ingestion that no Run pinned never extracts on whatever the head is. The same
    document, pinned, is extracted."""
    from dlightrag.adapters.postgres.core._pool import pg_pool
    from dlightrag.adapters.postgres.corpus.corpus import build_pg_corpus_backend
    from dlightrag.application.settings.projections import rag_settings
    from dlightrag.engine.ai.bindings import pinned_to
    from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
    from dlightrag.engine.rag.workspace.workspace_rag import WorkspaceRag

    workspace = make_workspace_name("unpinned")
    cfg = make_e2e_config(
        working_dir=tmp_path / "storage",
        workspace=workspace,
        conn_kwargs=pg_conn_kwargs_from_env(),
    )
    set_config(cfg)
    models = install_fake_model_functions(monkeypatch)
    document = tmp_path / "sources" / "ledger.md"
    document.parent.mkdir(parents=True)
    document.write_text("# Ledger\n\nThe ledger balances.\n", encoding="utf-8")
    service = await WorkspaceRag.acreate(
        workspace_id=workspace,
        settings=rag_settings(cfg),
        backend=build_pg_corpus_backend(cfg),
        models=models,
        telemetry=NOOP_TELEMETRY,
    )
    try:
        unpinned = await service.aingest(
            source_type="local", documents=[{"path": str(document)}], replace=False
        )
        assert unpinned["errors"] and not unpinned["results"]

        with pinned_to(E2E_REVISION):
            retried = await service.aingest(
                source_type="local", documents=[{"path": str(document)}], replace=True
            )
        assert _only_document(retried)["doc_id"]
    finally:
        if service._initialized:
            await service.areset()
        await service.aclose()
        await pg_pool.close()


async def test_a_parser_outage_defers_a_corpus_run_that_resumes_what_it_did_not_finish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A document the parser could not take defers its Run instead of failing.

    LightRAG's real pipeline records the outage for one document of a staged batch;
    the Run defers and reports the parser unavailable. Resumed, it settles each
    tracked document from its durable state: the one that parsed is not parsed
    again, and the one the outage stopped is.
    """
    import hashlib
    import uuid
    from collections import Counter
    from collections.abc import AsyncIterator
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import lightrag.pipeline as lightrag_pipeline

    from dlightrag.adapters.postgres.core._pool import pg_pool
    from dlightrag.adapters.postgres.corpus.corpus import build_pg_corpus_backend
    from dlightrag.application.corpus_admin.mutations import CorpusMutationExecutor
    from dlightrag.application.settings.projections import rag_settings
    from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
    from dlightrag.engine.dependencies import ParserUnavailableError
    from dlightrag.engine.rag.workspace.workspace_rag import WorkspaceRag
    from dlightrag.engine.runtime.records import Deferred, Succeeded

    conn_kwargs = pg_conn_kwargs_from_env()
    workspace = make_workspace_name("outage")
    cfg = make_e2e_config(
        working_dir=tmp_path / "storage", workspace=workspace, conn_kwargs=conn_kwargs
    )
    set_config(cfg)
    models = install_fake_model_functions(monkeypatch)

    parses: Counter[str] = Counter()
    unavailable_for = {"beta.md"}
    real_get_parser = lightrag_pipeline.get_parser

    class _CountingParser:
        """The engine LightRAG picked, with the parser down once for one document."""

        def __init__(self, parser: Any) -> None:
            self._parser = parser

        def __getattr__(self, name: str) -> Any:
            return getattr(self._parser, name)

        async def parse(self, context: Any) -> Any:
            name = Path(context.file_path).name
            parses[name] += 1
            if name in unavailable_for:
                unavailable_for.discard(name)
                raise ParserUnavailableError()
            return await self._parser.parse(context)

    def get_parser(*args: Any, **kwargs: Any) -> Any:
        parser = real_get_parser(*args, **kwargs)
        return None if parser is None else _CountingParser(parser)

    monkeypatch.setattr(lightrag_pipeline, "get_parser", get_parser)

    run_id = str(uuid.uuid7())
    stage = cfg.corpus_dir_path / workspace / ".runs" / run_id
    staged = []
    for ordinal, (name, text) in enumerate(
        (
            ("alpha.md", "# Alpha\n\nThe alpha ledger balances.\n"),
            ("beta.md", "# Beta\n\nThe beta survey closes.\n"),
        )
    ):
        path = stage / "sources" / str(ordinal) / name
        path.parent.mkdir(parents=True)
        path.write_text(text, encoding="utf-8")
        staged.append(path)
    payload = {
        "action": "ingest",
        "workspace": workspace,
        "track_id": f"dlightrag-corpus-{run_id}",
        "source": {
            "source_type": "local",
            "documents": [{"path": str(path)} for path in staged],
            "replace": False,
        },
        "staged_sources": [
            {
                "path": str(path),
                "content_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size_bytes": path.stat().st_size,
            }
            for path in staged
        ],
    }

    class _Session:
        def __init__(self, *, handoff_started: bool, checkpoint: Any = None) -> None:
            self.prepared_input = payload
            self.owner_id = workspace
            self.run_id = run_id
            self.handoff_started = handoff_started
            self.checkpoint = checkpoint

        async def checkpoint_state(self, checkpoint: Any, *, phase: Any = None) -> None:
            self.checkpoint = dict(checkpoint)

        async def begin_handoff(self, checkpoint: Any) -> None:
            self.handoff_started = True
            self.checkpoint = dict(checkpoint)

        async def enter_phase(self, _phase: str) -> None:
            return None

    class _Maintenance:
        @asynccontextmanager
        async def workspace_write_gate(self, _workspace: str) -> AsyncIterator[None]:
            yield

    async def listed(_workspace: str) -> bool:
        return True

    service = await WorkspaceRag.acreate(
        workspace_id=workspace,
        settings=rag_settings(cfg),
        backend=build_pg_corpus_backend(cfg),
        models=models,
        telemetry=NOOP_TELEMETRY,
    )
    degraded: list[str] = []
    recovered: list[str] = []
    executor = CorpusMutationExecutor(
        pool=cast(Any, leasing(SimpleNamespace(acquire=AsyncMock(return_value=service)))),
        maintenance=cast(Any, _Maintenance()),
        store=cast(Any, SimpleNamespace(record_corpus_window=AsyncMock(return_value=True))),
        corpus_root=cfg.corpus_dir_path,
        workspace_exists=listed,
        bindings=e2e_bindings(),
        on_dependency_unavailable=degraded.append,
        on_dependency_recovered=recovered.append,
    )
    try:
        deferred = await executor.execute(cast(Any, _Session(handoff_started=False)))

        assert isinstance(deferred, Deferred)
        assert deferred.checkpoint["parser_unavailable_attempt"] == 1
        assert degraded == ["parser"]
        assert parses == {"alpha.md": 1, "beta.md": 1}
        assert stage.is_dir()

        resumed = await executor.execute(
            cast(Any, _Session(handoff_started=True, checkpoint=dict(deferred.checkpoint)))
        )

        assert isinstance(resumed, Succeeded), resumed
        assert [item["status"] for item in resumed.result["documents"]] == ["ready", "ready"]
        # The document that parsed before the outage was not parsed again.
        assert parses == {"alpha.md": 1, "beta.md": 2}
        assert recovered == ["parser"]
        assert not stage.exists()
    finally:
        if service._initialized:
            await service.areset()
        await service.aclose()
        await pg_pool.close()


async def test_reader_role_attaches_read_only_and_rejects_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reader attaches read-only to the corpus, serves reads, and owns run state.

    Writer and reader run sequentially in one process (fully closing between
    phases resets the process-wide LightRAG client and domain pool). The reader
    reads the corpus through read-only sessions while its DlightRAG domain pool
    stays writable for durable Answer run state.
    """
    import uuid

    from dlightrag.adapters.postgres.core._pool import pg_pool
    from dlightrag.adapters.postgres.corpus.corpus import build_pg_corpus_backend
    from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
    from dlightrag.application.config.loading import set_config
    from dlightrag.application.settings.projections import rag_settings
    from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
    from dlightrag.engine.rag.workspace.workspace_rag import WorkspaceRag
    from dlightrag.engine.runtime.records import (
        PreparedRunEnvelope,
        RunAccessScope,
        run_request_fingerprint,
    )

    conn_kwargs = pg_conn_kwargs_from_env()
    workspace = make_workspace_name("reader")
    writer_cfg = make_e2e_config(
        working_dir=tmp_path / "storage",
        workspace=workspace,
        conn_kwargs=conn_kwargs,
    )
    set_config(writer_cfg)
    models = install_fake_model_functions(monkeypatch)

    # ── Writer: provision schema + ingest ──────────────────────────────
    writer = await WorkspaceRag.acreate(
        workspace_id=workspace,
        settings=rag_settings(writer_cfg),
        backend=build_pg_corpus_backend(writer_cfg),
        models=models,
        telemetry=NOOP_TELEMETRY,
    )
    try:
        doc_path = tmp_path / "reader-smoke.md"
        doc_path.write_text(
            "# Reader smoke\n\nA replica reader attaches to the existing schema "
            "and serves stateless reads.\n",
            encoding="utf-8",
        )
        result = _only_document(
            await as_run(
                writer.aingest(
                    source_type="local",
                    documents=[{"path": str(doc_path)}],
                    replace=True,
                    title="Reader Smoke",
                    metadata={"e2e_case": "reader"},
                )
            )
        )
        doc_id = result["doc_id"]
        chunk_id = result["chunks"][0]
        await PGRunStore().initialize()
    finally:
        await writer.aclose()
        await pg_pool.close()

    # ── Reader: read-only corpus, writable operational state ───────────
    reader_cfg = clone_config(writer_cfg)
    mutate_config(reader_cfg, "deployment.service_role", "reader")
    set_config(reader_cfg)
    pg_pool.bind(reader_cfg)
    reader = await WorkspaceRag.acreate(
        workspace_id=workspace,
        settings=rag_settings(reader_cfg),
        backend=build_pg_corpus_backend(reader_cfg),
        models=models,
        telemetry=NOOP_TELEMETRY,
    )
    store = PGRunStore()
    run_owner = "reader-owner"
    created_run_id: str | None = None
    try:
        assert reader.settings.read_only

        retrieval = await as_run(
            reader.aretrieve(
                "reader attaches to the existing schema", rerank=None, top_k=5, chunk_top_k=5
            )
        )
        chunk_ids = {c.get("chunk_id") for c in retrieval.contexts.get("chunks", [])}
        assert chunk_id in chunk_ids

        metadata = await reader.aget_metadata(doc_id)
        assert metadata["title"] == "Reader Smoke"

        # Corpus reads run read-only; the domain pool still accepts run state.
        await store.initialize(validate_only=True)
        run_request = {
            "query": "reader operational write",
            "workspaces": [workspace],
            "agent_session_id": "00000000-0000-7000-8000-000000000001",
            "agent_lane_id": "main",
        }
        run_id = str(uuid.uuid7())
        creation = await store.accept_run(
            envelope=PreparedRunEnvelope(
                run_kind="answer",
                lane="query",
                submitted_by=run_owner,
                access_scope=RunAccessScope(kind="owner", scope_id=run_owner),
                submission_key=run_id,
                request_fingerprint=run_request_fingerprint(run_request),
                payload=run_request,
                accepted_input=run_request,
                retention_seconds=365 * 24 * 60 * 60,
            ),
            run_id=run_id,
        )
        created_run_id = creation.run.run_id
        assert await store.get_run(owner_id=run_owner, run_id=created_run_id) is not None

        with pytest.raises(PermissionError):
            await reader.areset()
        with pytest.raises(PermissionError):
            await reader.aupdate_metadata(doc_id, {"note": "nope"})
        with pytest.raises(PermissionError):
            await reader.aingest(source_type="local", documents=[{"path": str(doc_path)}])
    finally:
        try:
            if created_run_id is not None:
                deletion = await delete_runs(
                    await pg_pool.get(),
                    store,
                    owner_id=run_owner,
                    run_ids=[created_run_id],
                )
                assert deletion.runs == 1
        finally:
            await reader.aclose()
            await pg_pool.close()

    # ── Cleanup: remove the workspace via a writer ─────────────────────
    set_config(writer_cfg)
    pg_pool.bind(writer_cfg)
    cleanup = await WorkspaceRag.acreate(
        workspace_id=workspace,
        settings=rag_settings(writer_cfg),
        backend=build_pg_corpus_backend(writer_cfg),
        models=models,
        telemetry=NOOP_TELEMETRY,
    )
    try:
        await cleanup.areset()
    finally:
        await cleanup.aclose()
        await pg_pool.close()
