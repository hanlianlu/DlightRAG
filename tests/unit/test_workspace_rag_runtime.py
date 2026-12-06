# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for the one-workspace RAG capability."""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, call, patch

import httpx
import pytest
from lightrag.constants import PARSED_DIR_NAME

from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.settings.projections import rag_settings
from dlightrag.engine.ai.settings import EmbeddingSettings, ModelSettings
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY, NoopTelemetry, Telemetry
from dlightrag.engine.rag.corpus.ingestion.document_embedding import (
    build_document_embedder,
    resolve_direct_image_embedding_enabled,
)
from dlightrag.engine.rag.corpus.ingestion.engine import (
    PreparedIngestFile,
    UnifiedIngestionEngine,
)
from dlightrag.engine.rag.corpus.ingestion.paths import (
    remote_parser_input_path,
    retained_remote_source_path,
)
from dlightrag.engine.rag.corpus.sources.base import AsyncDataSource, SourceDocument
from dlightrag.engine.rag.retrieval.rerank import Reranker
from dlightrag.engine.rag.workspace.pool import WorkspacePool, WorkspaceUnavailableError
from dlightrag.engine.rag.workspace.workspace_rag import RemoteIngestWindowProgress, WorkspaceRag
from dlightrag.engine.rag.workspace.workspaces import normalize_workspace
from tests.support.config_helpers import mutate_config
from tests.support.model_connections import (
    StaticBindings,
    StaticBindingsSource,
    lightrag_models,
    static_source,
)
from tests.unit.conftest import OtlpExport


def _service(
    config: DlightragConfig,
    *,
    backend: Any | None = None,
    telemetry: Telemetry | None = None,
) -> WorkspaceRag:
    workspace_id = normalize_workspace(config.deployment.workspace)
    return WorkspaceRag(
        workspace_id=workspace_id,
        settings=rag_settings(config),
        backend=cast(
            Any,
            backend if backend is not None else _backend(workspace_id, read_only=config.is_reader),
        ),
        models=lightrag_models(),
        telemetry=telemetry or NoopTelemetry(),
    )


def _reranker(func: Any, *, consumes_images: bool = True) -> Reranker:
    """The reranker a retrieval call hands the workspace, as the Retrieval service resolves it."""
    return Reranker(func=func, consumes_images=consumes_images, strategy="test", model="test")


def _set_failed_docs(service: WorkspaceRag, docs: list[dict[str, Any]]) -> None:
    service._initialized = True

    async def _pages() -> AsyncIterator[list[dict[str, Any]]]:
        yield list(docs)

    service._iter_failed_doc_pages = _pages  # type: ignore[method-assign]


def _serve_metadata(
    index: Any,
    rows: Mapping[str, Any] | Callable[[str], Any] | Exception,
) -> None:
    """Answer point and windowed metadata reads from the same rows."""

    def lookup(doc_id: str) -> Any:
        if isinstance(rows, Exception):
            raise rows
        return rows(doc_id) if callable(rows) else rows.get(doc_id)

    async def get(doc_id: str) -> Any:
        return lookup(doc_id)

    async def get_many(doc_ids: list[str]) -> dict[str, Any]:
        return {doc_id: row for doc_id in doc_ids if (row := lookup(doc_id)) is not None}

    index.get = AsyncMock(side_effect=get)
    index.get_many = AsyncMock(side_effect=get_many)


def _replay_each(
    service: WorkspaceRag, replay: AsyncMock, *, passes: list[int] | None = None
) -> AsyncMock:
    """Serve every shared retry pass one document at a time through ``replay``.

    ``passes`` collects the size of each shared pass the retry requested.
    """
    from dlightrag.engine.rag.corpus.ingestion.errors import RetryOutcomeUncertainError

    async def requests(batch: Sequence[Any], *, track_id: str | None = None) -> list[Any]:
        if passes is not None:
            passes.append(len(batch))
        outcomes: list[Any] = []
        for request in batch:
            try:
                outcomes.append(
                    await replay(
                        request.source_uri,
                        request.download_locator,
                        request.display_filename,
                        request.retry_metadata,
                        track_id=track_id,
                    )
                )
            except RetryOutcomeUncertainError:
                raise
            except Exception as exc:
                outcomes.append(exc)
        return outcomes

    service._aingest_retry_requests = requests  # type: ignore[method-assign]
    return replay


@pytest.mark.parametrize(
    "fetch_error",
    [
        httpx.ConnectError("connection refused"),
        httpx.HTTPStatusError(
            "Service Unavailable",
            request=httpx.Request("GET", "https://docs.example.com/b.pdf"),
            response=httpx.Response(503),
        ),
    ],
    ids=["refused", "503"],
)
async def test_a_url_that_cannot_be_fetched_fails_only_its_document(
    test_config: DlightragConfig,
    monkeypatch: pytest.MonkeyPatch,
    fetch_error: Exception,
) -> None:
    """A remote document server is the caller's source, not a dependency of the Run.

    Even a transient fetch failure fails that document alone: the Run is neither
    deferred nor reported to health as a provider outage, and its result names
    the document and why.
    """
    from dlightrag.engine.runtime.records import Failed
    from tests.unit.test_corpus_mutations import _executor, _Health, _payload, _Session

    async def download(url: str, destination: Path, **_kwargs: Any) -> None:
        if url.endswith("b.pdf"):
            raise fetch_error
        destination.write_bytes(b"%PDF-a")

    monkeypatch.setattr("dlightrag.engine.rag.corpus.sources.url.download_public_http", download)
    monkeypatch.setattr(
        "dlightrag.engine.rag.corpus.sources.url.validate_public_http_url",
        lambda url, **_kwargs: url,
    )
    service = _service(test_config)
    service._initialized = True
    service._ingestion_engine = MagicMock()
    service._ingestion_engine.aingest_files = AsyncMock(
        side_effect=lambda items, **_kwargs: {
            "processed": len(items),
            "errors": [],
            "results": [{"doc_id": f"doc-{item.display_filename}"} for item in items],
        }
    )
    runtime = SimpleNamespace(
        lightrag=SimpleNamespace(aget_docs_by_track_id=AsyncMock(return_value={})),
        aingest=service.aingest,
    )
    health = _Health()
    executor, _pool, _store = _executor(runtime, health=health)
    payload = _payload(
        "ingest",
        source={
            "source_type": "url",
            "urls": ["https://docs.example.com/a.pdf", "https://docs.example.com/b.pdf"],
            "retain_source_file": True,
            "replace": False,
        },
        staged_sources=[],
    )

    outcome = await executor.execute(cast(Any, _Session(payload)))

    assert isinstance(outcome, Failed)
    assert outcome.error_kind == "corpus_mutation_document_failed"
    assert outcome.result is not None
    assert outcome.result["documents"] == [
        {"document_id": "doc-a.pdf", "status": "ready", "phase": "finalized"},
        {
            "identifier": "b.pdf",
            "status": "failed",
            "phase": "pipeline",
            "reason": "the source could not be downloaded",
        },
    ]
    assert health.degraded == []


def _fetch_urls_with(
    monkeypatch: pytest.MonkeyPatch, download: Callable[..., Awaitable[None]]
) -> None:
    """Serve the real URL adapter's fetches through ``download``, without DNS."""
    monkeypatch.setattr("dlightrag.engine.rag.corpus.sources.url.download_public_http", download)
    monkeypatch.setattr(
        "dlightrag.engine.rag.corpus.sources.url.validate_public_http_url",
        lambda url, **_kwargs: url,
    )


async def test_a_url_document_retry_fetches_it_from_its_download_locator(
    test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The URL adapter keys its document by file name, so the retry fetches that one."""
    locator = "https://cdn.example.com/assets/1.pdf"
    fetched: list[str] = []

    async def download(url: str, destination: Path, **_kwargs: Any) -> None:
        fetched.append(url)
        destination.write_bytes(b"%PDF-1.4")

    _fetch_urls_with(monkeypatch, download)
    service = _service(test_config)
    _set_failed_docs(
        service, [{"doc_id": "doc-1", "file_path": "report.pdf", "error": "parser failed"}]
    )
    service._metadata_index = AsyncMock()
    _serve_metadata(
        service._metadata_index,
        {
            "doc-1": {
                "filename": "report.pdf",
                "source_uri": "bynder://asset/1",
                "download_locator": locator,
            }
        },
    )
    service._metadata_index.find_by_download_locator.side_effect = lambda value: (
        ["doc-1"] if value == locator else []
    )
    service._lightrag_stores = AsyncMock()
    service._lightrag_stores.get_doc_status.return_value = {"status": "failed"}
    service._ingestion_engine = MagicMock()
    service._ingestion_engine.aingest_files = AsyncMock(
        return_value={"processed": 1, "errors": [], "results": [{"doc_id": "doc-1"}]}
    )

    result = await service.aretry_failed_docs()

    assert result["succeeded"] == 1, result
    assert fetched == [locator]


_GONE_LOCATOR = "https://cdn.example.com/assets/gone.pdf"


async def _source_is_gone(_url: str, destination: Path, **_kwargs: Any) -> None:
    destination.write_bytes(b"partial")
    raise httpx.ConnectError("connection refused")


def _hold_unfinalized_document(
    service: WorkspaceRag, row: Mapping[str, Any] | None
) -> SimpleNamespace:
    """Give ``service`` ``doc-1``, a document LightRAG processed but DlightRAG never
    finalized, whose metadata row is ``row`` (None: it has none).

    Returns the service with its store, metadata and engine doubles.
    """
    stores = AsyncMock()
    stores.get_full_doc_statuses.side_effect = lambda doc_ids: {
        doc_id: SimpleNamespace(status="processed", file_path="report.pdf") for doc_id in doc_ids
    }
    stores.get_doc_status.return_value = {"status": "processed"}
    metadata = AsyncMock()
    _serve_metadata(metadata, {} if row is None else {"doc-1": row})
    locator = None if row is None else row.get("download_locator")
    metadata.find_by_download_locator.side_effect = lambda value: (
        ["doc-1"] if value == locator else []
    )
    engine = MagicMock()
    engine.aingest_files = AsyncMock(
        side_effect=AssertionError("a document that cannot be replayed replays nothing")
    )
    service._initialized = True
    service._lightrag_stores = stores
    service._metadata_index = metadata
    service._ingestion_engine = engine
    return SimpleNamespace(service=service, stores=stores, metadata=metadata, engine=engine)


def _unfinalized_url_document(
    config: DlightragConfig,
    monkeypatch: pytest.MonkeyPatch,
    download: Callable[..., Awaitable[None]] = _source_is_gone,
) -> SimpleNamespace:
    """A writer holding ``doc-1``, a URL document LightRAG processed but DlightRAG
    never finalized, whose bytes were not retained.

    Returns the service, its store, metadata and engine doubles, and the parser
    input a fetch of the document's source writes.
    """
    _fetch_urls_with(monkeypatch, download)
    service = _service(config)
    document = _hold_unfinalized_document(
        service,
        {
            "filename": "report.pdf",
            "source_uri": "bynder://asset/1",
            "download_locator": _GONE_LOCATOR,
            "_dlightrag_finalization_complete": False,
        },
    )
    document.parser_input = (
        service._workspace_input_root()
        / remote_parser_input_path(
            input_root=Path(), source_uri="bynder://asset/1", key="report.pdf"
        ).name
    )
    return document


#: The ways a processed document cannot be replayed, each with the reason it fails with.
_UNREPLAYABLE_REASONS = {
    "remote_source_gone": "the source could not be downloaded",
    "source_file_gone": "the source file is no longer available",
    "metadata_row_missing": "source metadata incomplete",
    "metadata_incomplete": "source metadata incomplete",
    "metadata_invalid": "source metadata invalid",
}
#: The ways whose reason also names the document's file.
_NAMED_UNREPLAYABLE = frozenset({"remote_source_gone", "source_file_gone"})


def _unfinalized_local_document(
    config: DlightragConfig, case: str | None = None
) -> SimpleNamespace:
    """A writer holding ``doc-1``, a local document LightRAG processed but DlightRAG
    never finalized, left unreplayable the way ``case`` names (None: replayable).

    Returns the service, its store, metadata and engine doubles, and the source file.
    """
    service = _service(config)
    source = service._workspace_input_root() / "report.pdf"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"%PDF-1.4")
    row: dict[str, Any] | None = {
        "filename": "report.pdf",
        "source_uri": "local://default/report.pdf",
        "download_locator": str(source),
        "_dlightrag_finalization_complete": False,
    }
    match case:
        case None:
            pass
        case "source_file_gone":
            source.unlink()
        case "metadata_row_missing":
            row = None
        case "metadata_incomplete":
            del row["download_locator"]
        case "metadata_invalid":
            row["filename"] = ".."
        case _:
            raise AssertionError(case)
    document = _hold_unfinalized_document(service, row)
    document.source = source
    return document


def _unreplayable_document(
    config: DlightragConfig, monkeypatch: pytest.MonkeyPatch, case: str
) -> SimpleNamespace:
    if case == "remote_source_gone":
        return _unfinalized_url_document(config, monkeypatch)
    return _unfinalized_local_document(config, case)


async def test_a_processed_document_whose_source_is_gone_fails_its_retry(
    test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fetching the source again failed before anything replayed: that is certain.

    The document fails and says why, as on first ingestion, rather than leaving
    the retry uncertain until a source that may never come back does. It keeps
    its state, unpublished, so it stays retryable.
    """
    document = _unfinalized_url_document(test_config, monkeypatch)

    result = await document.service.aretry_failed_docs(cohort_doc_ids=("doc-1",))

    assert result["failed"] == 1, result
    assert result["failed_docs"] == [
        {
            "doc_id": "doc-1",
            "file_path": "report.pdf",
            "identifier": "report.pdf",
            "reason": "the source could not be downloaded",
        }
    ]
    document.engine.aingest_files.assert_not_awaited()
    document.metadata.upsert.assert_not_awaited()
    document.metadata.delete.assert_not_awaited()
    assert not document.parser_input.exists()


@pytest.mark.parametrize("case", sorted(set(_UNREPLAYABLE_REASONS) - {"remote_source_gone"}))
async def test_a_processed_document_that_cannot_be_replayed_fails_its_retry(
    test_config: DlightragConfig, case: str
) -> None:
    """Waiting cannot bring a source file back or complete source metadata.

    So the document fails at once and says why, rather than leaving the retry
    uncertain for good. Nothing is replayed or rewritten: it keeps its state,
    unpublished.
    """
    document = _unfinalized_local_document(test_config, case)

    result = await document.service.aretry_failed_docs(cohort_doc_ids=("doc-1",))

    assert result["failed_docs"] == [
        {
            "doc_id": "doc-1",
            **({"identifier": "report.pdf"} if case in _NAMED_UNREPLAYABLE else {}),
            "reason": _UNREPLAYABLE_REASONS[case],
        }
    ]
    document.engine.aingest_files.assert_not_awaited()
    document.metadata.upsert.assert_not_awaited()
    document.metadata.delete.assert_not_awaited()


async def test_a_source_file_gone_before_its_replay_fails_the_document(
    test_config: DlightragConfig,
) -> None:
    """The file can go after preflight admitted the replay, which then reads nothing."""
    document = _unfinalized_local_document(test_config)

    async def owners(_locator: str) -> list[str]:
        document.source.unlink()
        return ["doc-1"]

    document.metadata.find_by_download_locator.side_effect = owners

    result = await document.service.aretry_failed_docs(cohort_doc_ids=("doc-1",))

    assert result["failed_docs"] == [
        {
            "doc_id": "doc-1",
            "file_path": "report.pdf",
            "identifier": "report.pdf",
            "reason": "the source file is no longer available",
        }
    ]
    document.engine.aingest_files.assert_not_awaited()


async def _source_is_back(_url: str, destination: Path, **_kwargs: Any) -> None:
    destination.write_bytes(b"%PDF-1.4")


@pytest.mark.parametrize("case", ["status_not_terminal", "replay_failed"])
async def test_a_retry_whose_outcome_is_not_known_stays_uncertain(
    test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Only a failed fetch replays nothing; otherwise the document may still change."""
    from dlightrag.engine.rag.corpus.ingestion.errors import RetryOutcomeUncertainError

    if case == "status_not_terminal":
        document = _unfinalized_url_document(test_config, monkeypatch)
        document.stores.get_doc_status.return_value = {"status": "processing"}
    else:
        document = _unfinalized_url_document(test_config, monkeypatch, download=_source_is_back)
        document.engine.aingest_files.side_effect = RuntimeError("finalizer failed")

    with pytest.raises(RetryOutcomeUncertainError, match="not yet authoritative"):
        await document.service.aretry_failed_docs(cohort_doc_ids=("doc-1",))


@pytest.mark.parametrize("case", list(_UNREPLAYABLE_REASONS))
@pytest.mark.parametrize("action", ["retry", "ingest"])
async def test_a_run_settles_when_a_processed_document_cannot_be_replayed(
    test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch, action: str, case: str
) -> None:
    """A retry Run, or an ingest resuming once LightRAG processed the document,
    fails with it instead of waiting for a repair or deferring without bound."""
    from dlightrag.engine.runtime.records import Failed
    from tests.unit.test_corpus_mutations import _executor, _Health, _payload, _Session

    document = _unreplayable_document(test_config, monkeypatch, case)
    runtime = SimpleNamespace(
        lightrag=SimpleNamespace(
            aget_docs_by_track_id=AsyncMock(
                return_value={"doc-1": {"status": "processed"}} if action == "ingest" else {}
            )
        ),
        aretry_failed_docs=document.service.aretry_failed_docs,
    )
    health = _Health()
    executor, _pool, _store = _executor(runtime, health=health)
    if action == "retry":
        session = _Session(_payload("retry", document_ids=["doc-1"], selector=None))
    else:
        source = {"source_type": "url", "urls": [_GONE_LOCATOR], "retain_source_file": False}
        session = _Session(
            _payload("ingest", source=source, staged_sources=[]), handoff_started=True
        )

    outcome = await executor.execute(cast(Any, session))

    assert isinstance(outcome, Failed), outcome
    assert outcome.error_kind == (
        "corpus_retry_document_failed" if action == "retry" else "corpus_mutation_document_failed"
    )
    assert outcome.result is not None
    assert outcome.result["documents"] == [
        {
            "document_id": "doc-1",
            **({"identifier": "report.pdf"} if case in _NAMED_UNREPLAYABLE else {}),
            "status": "failed",
            "phase": "retry",
            "reason": _UNREPLAYABLE_REASONS[case],
        }
    ]
    assert health.degraded == []


def _runtime_lightrag() -> SimpleNamespace:
    return SimpleNamespace(
        workspace="default",
        chunks_vdb=SimpleNamespace(),
        text_chunks=object(),
        full_docs=object(),
        doc_status=object(),
        initialize_storages=AsyncMock(),
        finalize_storages=AsyncMock(),
        aquery_data=AsyncMock(),
        apipeline_enqueue_documents=AsyncMock(),
        apipeline_process_enqueue_documents=AsyncMock(),
    )


def _runtime_binder() -> SimpleNamespace:
    return SimpleNamespace(
        create=MagicMock(return_value=_runtime_lightrag()),
        attach=AsyncMock(
            return_value=SimpleNamespace(
                metadata_index=object(),
                chunks=object(),
                chunk_vectors=object(),
                bm25=object(),
                bm25_languages=(),
                scoped_chunk_reader=object(),
                doc_status_lookup=object(),
            )
        ),
    )


def _backend(workspace_id: str, *, read_only: bool) -> SimpleNamespace:
    return SimpleNamespace(
        workspace_id=workspace_id,
        read_only=read_only,
        coordination=SimpleNamespace(
            workspace_initialization=lambda: _CoordinationContext(),
            pipeline_recovery=lambda: _CoordinationContext(),
        ),
        maintenance=AsyncMock(),
        runtime=_runtime_binder(),
    )


class _CoordinationContext:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


class _Embedder:
    """The embedder a workspace is built from, as the model provider answers for it."""

    supports_images = False
    model = "embed-model"
    dim = 1024
    input_modality = "text"
    supports_asymmetric = False
    fingerprint = SimpleNamespace(provider="voyage", model="embed-model", endpoint_fingerprint=None)

    def __init__(self, events: list[str] | None = None) -> None:
        self.events = events

    async def aclose(self) -> None:
        if self.events is not None:
            self.events.append("embedder closed")


def _build_with(service: WorkspaceRag, embedder: Any) -> None:
    """Let ``service`` be built from ``embedder`` instead of a provider's."""
    service._models.embeddings.new = lambda _settings: embedder  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# TestWorkspaceRagAingest
# ---------------------------------------------------------------------------


class TestWorkspaceRagAingest:
    """Test ingestion logic -- replace defaults, azure lifecycle."""

    def _make_initialized_service(self, config: DlightragConfig) -> tuple[WorkspaceRag, MagicMock]:
        service = _service(config)
        service._initialized = True
        ingestion = MagicMock()
        ingestion.aingest_files = AsyncMock(
            return_value={"processed": 1, "errors": [], "results": [{"status": "success"}]}
        )
        service._ingestion_engine = ingestion
        return service, ingestion

    async def test_workspace_meta_creation_uses_canonical_workspace_id(
        self,
        test_config: DlightragConfig,
    ) -> None:
        mutate_config(test_config, "deployment.workspace", "test-fallback-ws")
        maintenance = MagicMock()
        maintenance.create_workspace_record = AsyncMock(return_value=True)
        backend = _backend("test_fallback_ws", read_only=False)
        backend.maintenance = maintenance
        service = _service(test_config, backend=backend)
        service._initialized = True
        service._embedding_space = ("embed-model", 8)

        assert await service.aregister_workspace(created_by="owner-1") is True

        maintenance.create_workspace_record.assert_awaited_once_with(
            workspace="test_fallback_ws",
            display_name="test_fallback_ws",
            embedding_model="embed-model",
            created_by="owner-1",
        )

    async def test_aingest_not_initialized_raises(self, test_config: DlightragConfig) -> None:
        service = _service(test_config)
        with pytest.raises(RuntimeError, match="not initialized"):
            await service.aingest(source_type="local", documents=[{"path": "/tmp/f.pdf"}])

    async def test_acreate_closes_partial_service_when_initialization_fails(
        self,
        test_config: DlightragConfig,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        initialize = AsyncMock(side_effect=RuntimeError("initialization failed"))
        close = AsyncMock()
        monkeypatch.setattr(WorkspaceRag, "initialize", initialize)
        monkeypatch.setattr(WorkspaceRag, "aclose", close)

        with pytest.raises(RuntimeError, match="initialization failed"):
            await WorkspaceRag.acreate(
                workspace_id=normalize_workspace(test_config.deployment.workspace),
                settings=rag_settings(test_config),
                backend=cast(
                    Any,
                    _backend(
                        normalize_workspace(test_config.deployment.workspace),
                        read_only=test_config.is_reader,
                    ),
                ),
                models=lightrag_models(),
                telemetry=NoopTelemetry(),
            )

        close.assert_awaited_once()

    @pytest.mark.parametrize(("stated", "expected"), [({}, True), ({"replace": False}, False)])
    async def test_aingest_replace_comes_from_config_unless_the_caller_states_it(
        self,
        test_config: DlightragConfig,
        tmp_path: Path,
        stated: dict[str, bool],
        expected: bool,
    ) -> None:
        mutate_config(test_config, "corpus.ingestion.replace_default", True)
        fake_pdf = tmp_path / "file.pdf"
        fake_pdf.write_bytes(b"%PDF-fake")
        service, ingestion = self._make_initialized_service(test_config)
        await service.aingest(source_type="local", documents=[{"path": str(fake_pdf)}], **stated)
        assert ingestion.aingest_files.call_args.kwargs["replace"] is expected

    async def test_aingest_single_file_failure_is_a_document_outcome(
        self, test_config: DlightragConfig, tmp_path: Path
    ) -> None:
        """A corrupt single file must not raise; a raise parks replace in repair."""
        fake_pdf = tmp_path / "broken.pdf"
        fake_pdf.write_bytes(b"not a pdf")
        service, ingestion = self._make_initialized_service(test_config)
        ingestion.aingest_files.return_value = {
            "processed": 0,
            "errors": ["broken.pdf: document processing failed"],
            "results": [],
        }

        result = await service.aingest(
            source_type="local", documents=[{"path": str(fake_pdf)}], replace=True
        )

        assert result["errors"] == ["broken.pdf: document processing failed"]

    # -- Azure blob lifecycle --

    async def test_aingest_azure_defaults_prefix_when_neither_set(
        self, test_config: DlightragConfig
    ) -> None:
        """When neither blob_path nor prefix provided, prefix defaults to '' (entire container)."""
        service, _ = self._make_initialized_service(test_config)
        mock_source = AsyncMock()
        seen_prefixes: list[str | None] = []

        async def _aiter_documents(prefix: str | None = None):
            seen_prefixes.append(prefix)
            for item in ():
                yield item

        mock_source.aiter_documents = _aiter_documents
        await service.aingest(source_type="azure_blob", source=mock_source, container_name="c")
        assert seen_prefixes == [""]

    async def test_aingest_azure_calls_aclose(self, test_config: DlightragConfig) -> None:
        """source.aclose() is called after successful ingestion."""
        service, _ = self._make_initialized_service(test_config)
        mock_source = AsyncMock()

        async def _aiter_documents(prefix: str | None = None):
            for item in ():
                yield item

        mock_source.aiter_documents = _aiter_documents
        await service.aingest(source_type="azure_blob", source=mock_source, container_name="c")
        mock_source.aclose.assert_awaited_once()

    async def test_aingest_azure_calls_aclose_on_error(self, test_config: DlightragConfig) -> None:
        """source.aclose() is called even when ingestion raises."""
        service, ingestion = self._make_initialized_service(test_config)
        ingestion.aingest_files = AsyncMock(side_effect=RuntimeError("ingestion failed"))
        mock_source = AsyncMock()

        async def _aiter_documents(prefix: str | None = None):
            yield SourceDocument(key="f.pdf")

        mock_source.aiter_documents = _aiter_documents
        mock_source.amaterialize_document = AsyncMock(
            side_effect=lambda _document, destination: destination.write_bytes(b"%PDF")
        )
        with pytest.raises(RuntimeError, match="ingestion failed"):
            await service.aingest(source_type="azure_blob", source=mock_source, container_name="c")
        mock_source.aclose.assert_awaited_once()


# ---------------------------------------------------------------------------
# TestWorkspaceRagClose
# ---------------------------------------------------------------------------


class TestWorkspaceRagClose:
    """Test cleanup logic."""

    async def test_close_defers_cancellation_until_all_resources_are_closed(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        service._initialized = True
        service._lightrag = MagicMock()
        service._lightrag.finalize_storages = AsyncMock()

        async def cancel_current_task(_lightrag: object) -> None:
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            await asyncio.sleep(0)

        with (
            patch(
                "dlightrag.engine.rag.workspace.workspace_rag.shutdown_lightrag_worker_pools",
                side_effect=cancel_current_task,
            ),
            pytest.raises(asyncio.CancelledError),
        ):
            await service.aclose()

        service._lightrag.finalize_storages.assert_awaited_once()

    async def test_close_stops_following_the_head(self, test_config: DlightragConfig) -> None:
        service = _service(test_config)
        service._initialized = True
        lightrag = MagicMock()
        lightrag.finalize_storages = AsyncMock()
        service._lightrag = lightrag
        service._models.follow(lightrag)
        assert service._models._following

        await service.aclose()

        assert not service._models._following

    async def test_close_handles_errors(self, test_config: DlightragConfig) -> None:
        service = _service(test_config)
        service._initialized = True
        service._lightrag = MagicMock()
        service._lightrag.finalize_storages = AsyncMock(side_effect=RuntimeError("cleanup failed"))

        # Should not raise
        await service.aclose()

    async def test_close_shuts_down_lightrag_role_worker_pools(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        service._initialized = True
        lightrag = MagicMock()
        lightrag.finalize_storages = AsyncMock()
        service._lightrag = lightrag

        with patch(
            "dlightrag.engine.rag.workspace.workspace_rag.shutdown_lightrag_worker_pools",
            new_callable=AsyncMock,
            return_value=3,
        ) as shutdown:
            await service.aclose()

        shutdown.assert_awaited_once_with(lightrag)
        lightrag.finalize_storages.assert_awaited_once()

    async def test_startup_pipeline_recovery_waits_for_current_owner_then_runs(
        self, test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        allow_lock = asyncio.Event()

        class FakeCoordination:
            @asynccontextmanager
            async def pipeline_recovery(self):
                await allow_lock.wait()
                yield

        backend = _backend(normalize_workspace(test_config.deployment.workspace), read_only=False)
        backend.coordination = FakeCoordination()
        service = _service(test_config, backend=backend)
        service._lightrag = MagicMock()
        service._lightrag.apipeline_process_enqueue_documents = AsyncMock()

        recovery = asyncio.create_task(service._resume_lightrag_pipeline())
        await asyncio.sleep(0)
        service._lightrag.apipeline_process_enqueue_documents.assert_not_awaited()

        allow_lock.set()
        await recovery

        service._lightrag.apipeline_process_enqueue_documents.assert_awaited_once_with()

    async def test_startup_pipeline_recovery_drains_on_the_head_it_finds(
        self, test_config: DlightragConfig
    ) -> None:
        """The sweep has no Run, so it is its own drain: it pins the head, and LightRAG's role
        functions find that pin in the context the drain runs in."""
        from dlightrag.engine.ai.bindings import current_pin

        class FakeCoordination:
            @asynccontextmanager
            async def pipeline_recovery(self):
                yield

        backend = _backend(normalize_workspace(test_config.deployment.workspace), read_only=False)
        backend.coordination = FakeCoordination()
        service = _service(test_config, backend=backend)
        pinned: list[str | None] = []

        async def drain() -> None:
            pinned.append(current_pin())

        service._lightrag = MagicMock()
        service._lightrag.apipeline_process_enqueue_documents = AsyncMock(side_effect=drain)

        await service._resume_lightrag_pipeline()

        assert pinned == ["sha256:test"]
        assert current_pin() is None

    async def test_startup_pipeline_recovery_with_no_head_drains_nothing(
        self, test_config: DlightragConfig
    ) -> None:
        """Every document the sweep processed would fail for want of a model, so it leaves them
        pending for the next sweep or a retry."""
        from tests.support.model_connections import StaticBindingsSource

        service = _service(test_config)
        service._models = lightrag_models(StaticBindingsSource())
        service._lightrag = MagicMock()
        service._lightrag.apipeline_process_enqueue_documents = AsyncMock()

        await service._resume_lightrag_pipeline()

        service._lightrag.apipeline_process_enqueue_documents.assert_not_awaited()

    async def test_startup_pipeline_recovery_opens_no_trace_but_hides_no_model_work(
        self, test_config: DlightragConfig, otlp_export: OtlpExport
    ) -> None:
        """The sweep is a safety net, not a unit of work; the spend it starts stays visible."""

        class FakeCoordination:
            @asynccontextmanager
            async def pipeline_recovery(self):
                yield

        backend = _backend(normalize_workspace(test_config.deployment.workspace), read_only=False)
        backend.coordination = FakeCoordination()
        service = _service(test_config, backend=backend, telemetry=otlp_export.telemetry)

        async def resume() -> None:
            async with service.telemetry.observe("generate-completion"):
                pass

        service._lightrag = MagicMock()
        service._lightrag.apipeline_process_enqueue_documents = AsyncMock(side_effect=resume)

        await service._resume_lightrag_pipeline()

        assert [(span.name, span.parent) for span in otlp_export.spans()] == [
            ("generate-completion", None)
        ]


# ---------------------------------------------------------------------------
# TestWorkspaceRagRetrieve
# ---------------------------------------------------------------------------


def _publishing_index(*, published: bool) -> AsyncMock:
    """A metadata index that answers the publication probe and holds no extra metadata."""
    index = AsyncMock()
    index.has_visible_documents.return_value = published
    index.get_many.return_value = {}
    return index


class TestWorkspaceRagRetrieve:
    """Test aretrieve delegation to RetrievalEngine."""

    def _make_retrieval_service(
        self, config: DlightragConfig, *, metadata_index: AsyncMock | None = None
    ) -> tuple[WorkspaceRag, MagicMock]:
        from dlightrag.engine.rag.retrieval.results import (
            RetrievalResult,
        )

        service = _service(config)
        service._initialized = True
        orchestrator = MagicMock()
        orchestrator.aretrieve = AsyncMock(return_value=RetrievalResult(contexts={"chunks": []}))
        service._retrieval_orchestrator = orchestrator
        service._lightrag_stores = MagicMock()
        service._metadata_index = metadata_index or _publishing_index(published=True)
        return service, orchestrator

    async def test_aretrieve_runs_no_leg_in_a_workspace_that_publishes_nothing(
        self, test_config
    ) -> None:
        """No LightRAG query, so no keyword-extraction call and no no-result "failure"."""
        service, orchestrator = self._make_retrieval_service(
            test_config, metadata_index=_publishing_index(published=False)
        )

        result = await service.aretrieve("test query", rerank=None)

        orchestrator.aretrieve.assert_not_awaited()
        assert result.contexts == {"chunks": [], "entities": [], "relationships": []}
        assert result.trace == {"workspace": service.workspace_id, "workspace_empty": True}

    async def test_federated_search_passes_over_an_empty_workspace_but_reports_a_broken_one(
        self, test_config
    ) -> None:
        from dlightrag.engine.rag.retrieval.federation import (
            FederationMergePolicy,
            federated_retrieve,
        )
        from dlightrag.engine.rag.retrieval.results import (
            RetrievalResult,
        )

        broken = _publishing_index(published=True)
        broken.has_visible_documents.side_effect = ConnectionError("corpus unreachable")
        indexes = {
            "published": _publishing_index(published=True),
            "empty": _publishing_index(published=False),
            "broken": broken,
        }
        services: dict[str, WorkspaceRag] = {}
        orchestrators: dict[str, MagicMock] = {}
        for workspace, index in indexes.items():
            service = WorkspaceRag(
                workspace_id=workspace,
                settings=rag_settings(test_config),
                backend=cast(Any, _backend(workspace, read_only=False)),
                models=lightrag_models(),
                telemetry=NoopTelemetry(),
            )
            service._initialized = True
            service._metadata_index = index
            orchestrator = MagicMock()
            orchestrator.aretrieve = AsyncMock(
                return_value=RetrievalResult(
                    contexts={
                        "chunks": [{"chunk_id": f"{workspace}-c1", "content": "evidence"}],
                        "entities": [],
                        "relationships": [],
                    },
                    trace={"lightrag_status": "success"},
                )
            )
            service._retrieval_orchestrator = orchestrator
            services[workspace] = service
            orchestrators[workspace] = orchestrator

        async def acquire(workspace: str) -> WorkspaceRag:
            return services[workspace]

        result = await federated_retrieve(
            "query",
            list(services),
            acquire,
            policy=FederationMergePolicy(chunk_top_k=5),
            rerank=None,
        )

        assert [chunk["_workspace"] for chunk in result.contexts["chunks"]] == ["published"]
        assert result.trace["per_workspace"]["empty"] == {
            "workspace": "empty",
            "workspace_empty": True,
        }
        assert result.trace["failed_workspaces"] == ["broken"]
        orchestrators["published"].aretrieve.assert_awaited_once()
        orchestrators["empty"].aretrieve.assert_not_awaited()
        orchestrators["broken"].aretrieve.assert_not_awaited()

    async def test_aretrieve_tags_all_context_rows_with_workspace(self, test_config) -> None:
        from dlightrag.engine.rag.retrieval.results import (
            RetrievalResult,
        )

        service, orchestrator = self._make_retrieval_service(test_config)
        service._lightrag_stores = None
        orchestrator.aretrieve.return_value = RetrievalResult(
            contexts={
                "chunks": [
                    {
                        "chunk_id": "shared-hash",
                        "reference_id": "1",
                        "file_path": "/docs/report.pdf",
                        "content": "Evidence",
                    }
                ],
                "entities": [
                    {
                        "entity_name": "Revenue",
                        "description": "Metric",
                        "source_id": "shared-hash",
                    }
                ],
                "relationships": [
                    {
                        "src_id": "Acme",
                        "tgt_id": "Revenue",
                        "source_id": "shared-hash",
                    }
                ],
            }
        )

        result = await service.aretrieve("test query", rerank=None)

        assert {
            row["_workspace"]
            for key in ("chunks", "entities", "relationships")
            for row in result.contexts[key]
        } == {test_config.deployment.workspace}

    @pytest.mark.parametrize(
        ("stated", "forwarded"), [({"bm25_query": "alpha beta"}, "alpha beta"), ({}, None)]
    )
    async def test_aretrieve_forwards_the_callers_bm25_query_or_none(
        self, test_config, stated, forwarded
    ):
        service, orchestrator = self._make_retrieval_service(test_config)
        await service.aretrieve("test query", rerank=None, **stated)
        assert orchestrator.aretrieve.call_args.kwargs["bm25_query"] == forwarded

    async def test_aretrieve_reranks_after_hydrating_fused_chunks(
        self, test_config, monkeypatch: pytest.MonkeyPatch
    ):
        from dlightrag.engine.rag.retrieval.results import (
            RetrievalResult,
        )

        service, orchestrator = self._make_retrieval_service(test_config)
        orchestrator.aretrieve.return_value = RetrievalResult(
            contexts={
                "chunks": [
                    {"chunk_id": "semantic-a", "content": "semantic"},
                    {"chunk_id": "bm25-visual", "content": "visual text"},
                ],
                "entities": [],
                "relationships": [],
            }
        )

        async def hydrate(_stores, chunks, *, include_image_data=True, cache=None):
            assert include_image_data is True
            chunks[1]["image_data"] = "hydrated-image"

        async def rerank_func(query: str, chunks: list[dict], top_k: int) -> list[dict]:
            assert query == "test query"
            assert top_k == 3
            assert chunks[1]["image_data"] == "hydrated-image"
            return [chunks[1], chunks[0]]

        monkeypatch.setattr(
            "dlightrag.engine.rag.retrieval.provenance.hydrate_lightrag_chunk_provenance",
            hydrate,
        )

        result = await service.aretrieve("test query", rerank=_reranker(rerank_func), chunk_top_k=3)

        assert [c["chunk_id"] for c in result.contexts["chunks"]] == ["bm25-visual", "semantic-a"]
        assert result.trace["reranked_chunk_count"] == 2

    async def test_aretrieve_retains_mix_graph_independently_of_reranked_chunks(
        self, test_config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dlightrag.engine.rag.retrieval.results import (
            RetrievalResult,
        )

        service, orchestrator = self._make_retrieval_service(test_config)
        orchestrator.aretrieve.return_value = RetrievalResult(
            contexts={
                "chunks": [
                    {"chunk_id": "first", "content": "first"},
                    {"chunk_id": "winner", "content": "winner"},
                ],
                "entities": [
                    {"entity_name": "No source"},
                    {"entity_name": "Other source", "source_id": "not-retained"},
                    {"entity_name": "Multi source", "source_id": "first,not-retained"},
                ],
                "relationships": [
                    {"src_id": "A", "tgt_id": "B"},
                    {"src_id": "C", "tgt_id": "D", "source_id": "not-retained"},
                    {
                        "src_id": "E",
                        "tgt_id": "F",
                        "source_id": "winner,not-retained",
                    },
                ],
            }
        )

        async def hydrate(_stores, chunks, *, include_image_data=True, cache=None):
            return None

        async def rerank_func(query: str, chunks: list[dict], top_k: int) -> list[dict]:
            assert query == "test query"
            assert top_k == 1
            return [chunks[1]]

        monkeypatch.setattr(
            "dlightrag.engine.rag.retrieval.provenance.hydrate_lightrag_chunk_provenance",
            hydrate,
        )

        result = await service.aretrieve("test query", rerank=_reranker(rerank_func), chunk_top_k=1)

        assert [chunk["chunk_id"] for chunk in result.contexts["chunks"]] == ["winner"]
        assert [entity["entity_name"] for entity in result.contexts["entities"]] == [
            "No source",
            "Other source",
            "Multi source",
        ]
        assert [(row["src_id"], row["tgt_id"]) for row in result.contexts["relationships"]] == [
            ("A", "B"),
            ("C", "D"),
            ("E", "F"),
        ]
        assert result.trace["reranked_chunk_count"] == 1

    async def test_aretrieve_caps_fused_chunks_when_rerank_disabled(
        self, test_config, monkeypatch: pytest.MonkeyPatch
    ):
        from dlightrag.engine.rag.retrieval.results import (
            RetrievalResult,
        )

        service, orchestrator = self._make_retrieval_service(test_config)
        orchestrator.aretrieve.return_value = RetrievalResult(
            contexts={
                "chunks": [{"chunk_id": f"c{i}", "content": f"c{i}"} for i in range(5)],
                "entities": [],
                "relationships": [],
            }
        )

        async def hydrate(_stores, chunks, *, include_image_data=True, cache=None):
            return None

        monkeypatch.setattr(
            "dlightrag.engine.rag.retrieval.provenance.hydrate_lightrag_chunk_provenance",
            hydrate,
        )

        result = await service.aretrieve("test query", rerank=None, chunk_top_k=3)

        # Budget is honored even without a reranker: only the top-3 fused chunks
        # survive instead of leaking the full semantic∪BM25 union.
        assert [c["chunk_id"] for c in result.contexts["chunks"]] == ["c0", "c1", "c2"]
        assert result.trace["reranked_chunk_count"] == 3

    async def test_aretrieve_rerank_failure_keeps_hydrated_rrf_top_k(
        self, test_config, monkeypatch: pytest.MonkeyPatch
    ):
        from dlightrag.engine.rag.retrieval.results import (
            RetrievalResult,
        )

        service, orchestrator = self._make_retrieval_service(test_config)
        orchestrator.aretrieve.return_value = RetrievalResult(
            contexts={
                "chunks": [{"chunk_id": f"c{i}", "content": f"c{i}"} for i in range(5)],
                "entities": [],
                "relationships": [],
            }
        )

        async def hydrate(_stores, chunks, *, include_image_data=True, cache=None):
            for chunk in chunks:
                chunk["page_number"] = 7

        async def fail_rerank(query: str, chunks: list[dict], top_k: int) -> list[dict]:
            from dlightrag.engine.rag.retrieval.rerank import RerankBatchError

            assert query == "test query"
            assert top_k == 3
            assert all(chunk["page_number"] == 7 for chunk in chunks)
            error = RerankBatchError(
                batch_ordinal=2,
                batch_start=7,
                error_type="RuntimeError",
            )
            raise error from RuntimeError("provider unavailable")

        monkeypatch.setattr(
            "dlightrag.engine.rag.retrieval.provenance.hydrate_lightrag_chunk_provenance",
            hydrate,
        )

        result = await service.aretrieve("test query", rerank=_reranker(fail_rerank), chunk_top_k=3)

        assert [chunk["chunk_id"] for chunk in result.contexts["chunks"]] == [
            "c0",
            "c1",
            "c2",
        ]
        assert result.trace["reranked_chunk_count"] == 3
        assert result.trace["rerank_error_type"] == "RuntimeError"
        assert result.trace["rerank_failed_batch"] == 2

    async def test_aretrieve_defers_image_hydration_for_text_reranker(
        self, test_config, monkeypatch: pytest.MonkeyPatch
    ):
        """Text reranker: image bytes are read only for chunks that survive rerank."""
        from dlightrag.engine.rag.retrieval.results import (
            RetrievalResult,
        )

        service, orchestrator = self._make_retrieval_service(test_config)
        orchestrator.aretrieve.return_value = RetrievalResult(
            contexts={
                "chunks": [
                    {"chunk_id": "keep", "content": "keep"},
                    {"chunk_id": "drop", "content": "drop"},
                ],
                "entities": [],
                "relationships": [],
            }
        )

        calls: list[tuple[list[str], bool]] = []

        async def hydrate(_stores, chunks, *, include_image_data=True, cache=None):
            calls.append(([c["chunk_id"] for c in chunks], include_image_data))
            if include_image_data:
                for c in chunks:
                    c["image_data"] = f"img-{c['chunk_id']}"

        async def rerank_func(query: str, chunks: list[dict], top_k: int) -> list[dict]:
            # Image bytes are still deferred at rerank time for a text reranker.
            assert "image_data" not in chunks[0]
            return [c for c in chunks if c["chunk_id"] == "keep"]

        monkeypatch.setattr(
            "dlightrag.engine.rag.retrieval.provenance.hydrate_lightrag_chunk_provenance",
            hydrate,
        )

        result = await service.aretrieve(
            "test query", rerank=_reranker(rerank_func, consumes_images=False), chunk_top_k=3
        )

        # Pass 1 hydrates metadata only (no image bytes) for the union; pass 2
        # reads image bytes for the single surviving chunk.
        assert calls[0] == (["keep", "drop"], False)
        assert calls[1] == (["keep"], True)
        survivors = result.contexts["chunks"]
        assert [c["chunk_id"] for c in survivors] == ["keep"]
        assert survivors[0]["image_data"] == "img-keep"

    async def test_aretrieve_not_initialized_raises(self, test_config):
        service = _service(test_config)
        with pytest.raises(RuntimeError, match="not initialized"):
            await service.aretrieve("query", rerank=None)


# ---------------------------------------------------------------------------
# TestWorkspaceRagFileManagement
# ---------------------------------------------------------------------------


class TestWorkspaceRagFileManagement:
    """Test file deletion delegation."""

    async def test_adelete_not_initialized_raises(self, test_config):
        service = _service(test_config)
        with pytest.raises(RuntimeError, match="not initialized"):
            await service.adelete_files(filenames=["a.pdf"])

    async def test_adelete_uses_cascade_pipeline(self, test_config):
        service = _service(test_config)
        service._initialized = True
        service._lightrag = MagicMock()
        service._lightrag.adelete_by_doc_id = AsyncMock(return_value={"status": "success"})
        service._lightrag.doc_status = MagicMock()
        service._lightrag.doc_status.get_doc_by_file_path = AsyncMock(return_value=None)
        service._lightrag.doc_status.get_docs_by_status = AsyncMock(
            return_value={"d1": MagicMock(file_path="/tmp/a.pdf")}
        )
        service._doc_status_lookup = MagicMock()
        service._doc_status_lookup.resolve_deletion_matches = AsyncMock(
            return_value=(SimpleNamespace(doc_id="d1", file_path="/tmp/a.pdf"),)
        )
        result = await service.adelete_files(filenames=["a.pdf"])
        assert result[0]["status"] == "deleted"
        assert result[0]["docs_deleted"] == 1
        service._lightrag.adelete_by_doc_id.assert_awaited_once()


# ---------------------------------------------------------------------------
# TestBuildAddonParams
# ---------------------------------------------------------------------------


class TestBuildAddonParams:
    """Test LightRAG 1.5 addon_params contract."""

    def test_uses_lightrag_15_entity_guidance(self, test_config: DlightragConfig) -> None:
        mutate_config(
            test_config,
            "corpus.retrieval.kg_entity_types",
            ["Product", "Technology", "Organization"],
        )

        result = rag_settings(test_config).addon_params()

        assert result["language"] == "English"
        assert "entity_types" not in result
        assert result["entity_types_guidance"] == (
            "Prioritize domain entities in these categories: Product, Technology, Organization."
        )

    def test_addon_params_include_extraction_prompt_profile(
        self, test_config: DlightragConfig
    ) -> None:
        mutate_config(test_config, "corpus.extraction.language", "Chinese")
        mutate_config(
            test_config, "corpus.extraction.entity_type_prompt_file", "domain-entities.yaml"
        )
        mutate_config(test_config, "corpus.retrieval.kg_entity_types", [])

        result = rag_settings(test_config).addon_params()

        assert result == {
            "language": "Chinese",
            "entity_type_prompt_file": "domain-entities.yaml",
            "chunker": {"paragraph_semantic": {"chunk_token_size": 2000}},
        }


class TestBuildRetrievalBackend:
    """Test DlightRAG retrieval backend configuration wiring."""

    def test_passes_query_budget_config(self, test_config: DlightragConfig) -> None:
        mutate_config(test_config, "corpus.retrieval.max_entity_tokens", 111)
        mutate_config(test_config, "corpus.retrieval.max_relation_tokens", 222)
        mutate_config(test_config, "corpus.retrieval.max_total_tokens", 333)

        backend = WorkspaceRag._build_retrieval_backend(
            rag_settings(test_config),
            lightrag=MagicMock(),
            stores=MagicMock(),
        )

        assert backend._max_entity_tokens == 111
        assert backend._max_relation_tokens == 222
        assert backend._max_total_tokens == 333


def _provider_status_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://embeddings.test/v1/embeddings")
    return httpx.HTTPStatusError(
        f"provider answered {status}",
        request=request,
        response=httpx.Response(status, request=request),
    )


class TestDirectImageEmbeddingCapability:
    """Test image embedding capability resolution for the direct-visual leg."""

    async def test_text_only_embedder_disables_direct_image_embedding_without_probe(self) -> None:
        embedder = MagicMock()
        embedder.supports_images = False
        embedder.probe_image_embedding = AsyncMock()

        enabled = await resolve_direct_image_embedding_enabled(
            embedder,
            startup_probe=True,
            require_image_support=False,
        )

        assert enabled is False
        embedder.probe_image_embedding.assert_not_awaited()

    async def test_failed_startup_probe_disables_direct_image_embedding(self) -> None:
        embedder = MagicMock()
        embedder.supports_images = True
        embedder.probe_image_embedding = AsyncMock(side_effect=RuntimeError("image rejected"))

        enabled = await resolve_direct_image_embedding_enabled(
            embedder,
            startup_probe=True,
            require_image_support=False,
        )

        assert enabled is False
        embedder.probe_image_embedding.assert_awaited_once()

    @pytest.mark.parametrize(
        "failure",
        [
            httpx.ConnectError("provider unreachable"),
            httpx.ReadTimeout("provider timed out"),
            _provider_status_error(503),
            _provider_status_error(429),
        ],
        ids=["connect", "timeout", "503", "429"],
    )
    @pytest.mark.parametrize("required", [False, True], ids=["auto", "multimodal"])
    async def test_transient_probe_failure_is_raised_not_settled(
        self, failure: Exception, required: bool
    ) -> None:
        """Raised as the model provider's outage, whatever client error carried it."""
        from dlightrag.engine.dependencies import ProviderUnavailableError

        embedder = MagicMock()
        embedder.supports_images = True
        embedder.probe_image_embedding = AsyncMock(side_effect=failure)

        with pytest.raises(ProviderUnavailableError) as raised:
            await resolve_direct_image_embedding_enabled(
                embedder,
                startup_probe=True,
                require_image_support=required,
            )
        assert raised.value.__cause__ is failure

    async def test_definitive_provider_rejection_disables_direct_image_embedding(self) -> None:
        embedder = MagicMock()
        embedder.supports_images = True
        embedder.probe_image_embedding = AsyncMock(side_effect=_provider_status_error(400))

        enabled = await resolve_direct_image_embedding_enabled(
            embedder,
            startup_probe=True,
            require_image_support=False,
        )

        assert enabled is False

    async def test_transient_probe_failure_backs_off_the_workspace_then_settles_fused(
        self,
    ) -> None:
        now = 0.0
        embedder = MagicMock()
        embedder.supports_images = True
        embedder.probe_image_embedding = AsyncMock(
            side_effect=[httpx.ConnectError("provider unreachable"), None]
        )
        runtime = cast(WorkspaceRag, object())
        settled: list[bool] = []

        async def build(_workspace: str) -> WorkspaceRag:
            settled.append(
                await resolve_direct_image_embedding_enabled(
                    embedder,
                    startup_probe=True,
                    require_image_support=False,
                )
            )
            return runtime

        pool = WorkspacePool(build=build, clock=lambda: now)
        with pytest.raises(WorkspaceUnavailableError, match="temporarily unavailable") as failed:
            await pool.acquire("research")
        # A bare transport error from the embedding client is the provider's
        # outage, not corpus storage's.
        assert failed.value.component == "providers"
        cause = failed.value.__cause__
        assert cause is not None
        assert isinstance(cause.__cause__, httpx.ConnectError)
        with pytest.raises(WorkspaceUnavailableError, match="backoff"):
            await pool.acquire("research")
        assert settled == []

        now = 16.0
        assert await pool.acquire("research") is runtime
        assert settled == [True]

    async def test_required_multimodal_rejects_text_only_embedder(self) -> None:
        embedder = MagicMock()
        embedder.supports_images = False
        embedder.probe_image_embedding = AsyncMock()

        with pytest.raises(
            ValueError,
            match="input_modality='multimodal'.*does not support image inputs",
        ):
            await resolve_direct_image_embedding_enabled(
                embedder,
                startup_probe=True,
                require_image_support=True,
            )

        embedder.probe_image_embedding.assert_not_awaited()

    async def test_required_multimodal_probe_failure_is_fatal(self) -> None:
        embedder = MagicMock()
        embedder.supports_images = True
        embedder.probe_image_embedding = AsyncMock(side_effect=RuntimeError("image rejected"))

        with pytest.raises(
            ValueError,
            match="input_modality='multimodal'.*startup probe failed",
        ):
            await resolve_direct_image_embedding_enabled(
                embedder,
                startup_probe=True,
                require_image_support=True,
            )

    async def test_disabled_probe_trusts_resolved_multimodal_capability(self) -> None:
        embedder = MagicMock()
        embedder.supports_images = True
        embedder.probe_image_embedding = AsyncMock()

        enabled = await resolve_direct_image_embedding_enabled(
            embedder,
            startup_probe=False,
            require_image_support=True,
        )

        assert enabled is True
        embedder.probe_image_embedding.assert_not_awaited()

    def test_document_embedder_factory_uses_shared_runtime_limits(
        self,
        test_config: DlightragConfig,
    ) -> None:
        mutate_config(test_config, "models.lightrag.embedding_concurrency", 5)
        mutate_config(test_config, "corpus.sidecars.vlm.min_image_pixel", 80)
        embedder = MagicMock()
        embedder.dim = 7
        expected = MagicMock()

        with patch(
            "dlightrag.engine.rag.corpus.ingestion.document_embedding.RobustDocumentEmbedder",
            return_value=expected,
        ) as constructor:
            result = build_document_embedder(
                rag_settings(test_config),
                embedder,
                image_enabled=True,
            )

        assert result is expected
        constructor.assert_called_once_with(
            embedder=embedder,
            image_enabled=True,
            dimension=7,
            min_image_pixel=80,
            batch_size=8,
            max_concurrency=5,
        )


# ---------------------------------------------------------------------------
# TestWorkspaceRagLightRAGMainPath
# ---------------------------------------------------------------------------


class TestWorkspaceRagLightRAGMainPath:
    """Test LightRAG-main path behavior in WorkspaceRag."""

    async def test_initialize_syncs_and_validates_parser_config(
        self, test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []
        monkeypatch.setattr(
            "dlightrag.adapters.postgres.corpus.corpus.apply_lightrag_environment",
            lambda config: events.append("environment"),
        )
        monkeypatch.setattr(
            "dlightrag.engine.rag.lightrag.patches.apply",
            lambda **_kwargs: events.append("patches"),
        )
        monkeypatch.setattr(
            "lightrag.parser.routing.validate_parser_routing_config",
            lambda rules: events.append(f"validate:{rules}"),
        )
        from dlightrag.adapters.postgres.corpus.corpus import build_pg_corpus_backend

        backend = build_pg_corpus_backend(test_config)
        service = _service(test_config, backend=backend)
        monkeypatch.setattr(service, "_do_initialize_unified", AsyncMock())

        await service._do_initialize(MagicMock())

        assert events == [
            "environment",
            f"validate:{test_config.parser_rules}",
            "patches",
        ]

    async def test_writer_initialization_uses_backend_attach(
        self, test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        resume_pipeline = AsyncMock()

        class FakeCoordination:
            @asynccontextmanager
            async def pipeline_recovery(self):
                yield

        runtime = _runtime_binder()
        runtime.create.return_value.apipeline_process_enqueue_documents = resume_pipeline
        backend = _backend(normalize_workspace(test_config.deployment.workspace), read_only=False)
        backend.coordination = FakeCoordination()
        backend.runtime = runtime
        service = _service(test_config, backend=backend)
        _build_with(service, _Embedder())

        monkeypatch.setattr(
            "dlightrag.engine.rag.workspace.workspace_rag.resolve_direct_image_embedding_enabled",
            AsyncMock(return_value=False),
        )
        monkeypatch.setattr(
            WorkspaceRag, "_build_retrieval_backend", lambda self, *args, **kwargs: object()
        )
        with (
            patch(
                "dlightrag.engine.rag.retrieval.filtering.FilteredVectorStorage",
                side_effect=lambda **kwargs: kwargs["original"],
            ),
            patch("dlightrag.engine.rag.lightrag.stores.LightRAGStores", return_value=object()),
            patch(
                "dlightrag.engine.rag.corpus.visual_assets.ThumbnailCache", return_value=object()
            ),
            patch(
                "dlightrag.engine.rag.corpus.visual_assets.VisualAssetResolver",
                return_value=object(),
            ),
            patch(
                "dlightrag.engine.rag.retrieval.retriever.UnifiedRetriever", return_value=object()
            ),
        ):
            await service._do_initialize_unified(await service._resolve_models())
            await asyncio.sleep(0)

        # The KG legs resolve chunks through text_chunks, so a document scope
        # only reaches them while this wrapper is installed.
        assert type(service._lightrag.text_chunks).__name__ == "FilteredChunkStore"
        resume_pipeline.assert_awaited_once_with()

    async def test_provider_requests_settle_before_the_initialization_lock_is_taken(
        self, test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Other processes wait on the lock, so it covers storage and never a provider; the
        embedder the probe used is closed whatever initialization does next."""
        events: list[str] = []

        class RecordingCoordination:
            @asynccontextmanager
            async def workspace_initialization(self):
                events.append("lock taken")
                try:
                    yield
                finally:
                    events.append("lock released")

        class Embedder(_Embedder):
            supports_images = True

            async def probe_image_embedding(self) -> None:
                await asyncio.sleep(0)
                events.append("embedding probed")

        def create(**_kwargs: object) -> SimpleNamespace:
            events.append("storages created")
            return _runtime_lightrag()

        async def attach(_lightrag: object) -> None:
            events.append("storages attached")
            raise RuntimeError("stop after attach")

        workspace_id = normalize_workspace(test_config.deployment.workspace)
        backend = _backend(workspace_id, read_only=False)
        backend.coordination = RecordingCoordination()
        backend.runtime.create = create
        backend.runtime.attach = attach
        service = WorkspaceRag(
            workspace_id=workspace_id,
            settings=rag_settings(test_config),
            backend=cast(Any, backend),
            models=lightrag_models(),
            telemetry=NoopTelemetry(),
        )
        _build_with(service, Embedder(events))
        monkeypatch.setattr("dlightrag.engine.rag.lightrag.patches.apply", lambda **_kwargs: None)
        monkeypatch.setattr(
            "lightrag.parser.routing.validate_parser_routing_config", lambda _rules: None
        )

        with pytest.raises(RuntimeError, match="stop after attach"):
            await service.initialize()

        assert events == [
            "embedding probed",
            "embedder closed",
            "lock taken",
            "storages created",
            "storages attached",
            "lock released",
        ]

    async def test_storages_are_attached_on_the_revision_the_runtime_was_built_from(
        self, test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """LightRAG may embed while it attaches (a container that predates its embedding baseline
        is probed), and that call has no Run to take a pin from."""
        from dlightrag.engine.ai.bindings import current_pin

        pins: list[str | None] = []

        async def attach(_lightrag: object) -> None:
            pins.append(current_pin())
            raise RuntimeError("stop after attach")

        workspace_id = normalize_workspace(test_config.deployment.workspace)
        backend = _backend(workspace_id, read_only=False)
        backend.runtime.attach = attach
        service = _service(test_config, backend=backend)
        _build_with(service, _Embedder())
        monkeypatch.setattr("dlightrag.engine.rag.lightrag.patches.apply", lambda **_kwargs: None)
        monkeypatch.setattr(
            "lightrag.parser.routing.validate_parser_routing_config", lambda _rules: None
        )

        with pytest.raises(RuntimeError, match="stop after attach"):
            await service.initialize()

        assert pins == ["sha256:test"]
        assert current_pin() is None

    async def test_a_workspace_is_built_while_its_embedding_connection_is_revoked(
        self, test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """What the vectors are made with is read without the key, so a workspace can be reset or
        deleted whatever became of the Connection; the provider is not probed with a key that is
        gone, and what it states of itself is trusted."""
        from dlightrag.engine.ai.bindings import ConnectionRevokedError

        built_with: list[str | None] = []

        class Embedder(_Embedder):
            supports_images = True

            async def probe_image_embedding(self) -> None:
                raise AssertionError("a revoked Connection's key must not be used")

        def new_embedder(settings: Any) -> Embedder:
            built_with.append(settings.api_key)
            return Embedder()

        head = StaticBindings(revision="sha256:revoked")
        head.fail_embedding = ConnectionRevokedError("revoked")
        service = _service(test_config)
        service._models = lightrag_models(StaticBindingsSource(head))
        service._models.embeddings.new = new_embedder  # type: ignore[method-assign]

        resolved = await service._resolve_models()

        assert built_with == [None]
        assert resolved.embedding_space == ("voyage-multimodal-3.5", 1024)
        assert service._direct_image_embedding_enabled is True

    async def test_initialization_builds_nothing_without_a_head(
        self, test_config: DlightragConfig
    ) -> None:
        """A workspace that needs an embedding waits as for any dependency outage."""
        from dlightrag.engine.ai.bindings import NoModelConfiguredError
        from tests.support.model_connections import StaticBindingsSource

        service = _service(test_config)
        service._models = lightrag_models(StaticBindingsSource())

        with pytest.raises(NoModelConfiguredError):
            await service.initialize()

        service.backend.runtime.create.assert_not_called()  # type: ignore[attr-defined]

    async def test_the_runtime_is_built_on_the_head_and_its_roles_carry_its_models(
        self, test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every role is an explicit override, so each carries the head's model as its cache
        identity; LightRAG is handed the dispatchers, which hold no model of their own."""
        service = _service(test_config)
        service._models = lightrag_models(
            static_source(
                ModelSettings(model="base"),
                extract=ModelSettings(model="extractor", base_url="https://models.example/v1"),
            )
        )
        _build_with(service, _Embedder())
        monkeypatch.setattr(
            "dlightrag.engine.rag.workspace.workspace_rag.resolve_direct_image_embedding_enabled",
            AsyncMock(return_value=False),
        )

        resolved = await service._resolve_models()

        assert resolved.revision == "sha256:test"
        roles = resolved.runtime.role_llm_configs
        assert sorted(roles) == ["extract", "keyword", "query", "vlm"]
        assert roles["extract"].metadata == {
            "binding": "openai",
            "model": "extractor",
            "host": "https://models.example/v1",
        }
        assert roles["keyword"].metadata["model"] == "base"
        assert all(config.timeout is None for config in roles.values())

    @pytest.mark.parametrize("case", ["reader_attach_drift", "fused_vectors_without_a_store"])
    async def test_initialization_stops_on_storage_the_runtime_cannot_use(
        self, test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch, case: str
    ) -> None:
        service = _service(test_config)
        attach = cast(Any, service.backend.runtime.attach)
        if case == "reader_attach_drift":
            mutate_config(test_config, "deployment.service_role", "reader")
            attach.side_effect = RuntimeError("reader attach drift")
            refusal: tuple[type[Exception], str] = (RuntimeError, "reader attach drift")
        else:
            # The probe settled on fused visual vectors, but the attached vector
            # storage has no operations to write them with.
            attach.return_value.chunk_vectors = None
            refusal = (ValueError, "holds no fused visual vectors")

        _build_with(service, _Embedder())
        monkeypatch.setattr(
            "dlightrag.engine.rag.workspace.workspace_rag.resolve_direct_image_embedding_enabled",
            AsyncMock(return_value=case == "fused_vectors_without_a_store"),
        )
        monkeypatch.setattr(
            WorkspaceRag, "_build_retrieval_backend", lambda self, *args, **kwargs: object()
        )
        with (
            patch("dlightrag.engine.rag.lightrag.stores.LightRAGStores", return_value=object()),
            patch(
                "dlightrag.engine.rag.corpus.visual_assets.ThumbnailCache", return_value=object()
            ),
            patch(
                "dlightrag.engine.rag.corpus.visual_assets.VisualAssetResolver",
                return_value=object(),
            ),
            patch(
                "dlightrag.engine.rag.retrieval.retriever.UnifiedRetriever", return_value=object()
            ),
        ):
            with pytest.raises(refusal[0], match=refusal[1]):
                await service._do_initialize_unified(await service._resolve_models())

    async def test_aingest_azure_blob_single(self, test_config: DlightragConfig) -> None:
        """Downloads one blob into an ephemeral parser item and stores remote metadata."""
        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        seen_items: list[PreparedIngestFile] = []

        async def _ingest(items: list[PreparedIngestFile], **_: object) -> dict[str, object]:
            seen_items.extend(items)
            assert len(items) == 1
            assert items[0].parser_path.exists()
            return {
                "processed": 1,
                "errors": [],
                "results": [{"doc_id": "d1", "page_count": 2}],
            }

        service._ingestion_engine.aingest_files = AsyncMock(side_effect=_ingest)

        mock_source = AsyncMock()
        mock_source.amaterialize_document = AsyncMock(
            side_effect=lambda _doc_id, destination: destination.write_bytes(b"%PDF-fake-content")
        )

        result = await service.aingest(
            source_type="azure_blob",
            container_name="test-container",
            blob_path="docs/report.pdf",
            source=mock_source,
        )

        service._ingestion_engine.aingest_files.assert_awaited_once()
        assert result["doc_id"] == "d1"
        item = seen_items[0]
        assert item.source_uri == "azure://test-container/docs/report.pdf"
        assert item.download_locator == "azure://test-container/docs/report.pdf"
        assert item.display_filename == "report.pdf"
        assert item.parser_path.suffix == ".pdf"
        assert "report" in item.parser_path.name
        assert not item.parser_path.exists()
        assert not (test_config.deployment.working_dir_path / "sources").exists()

    async def test_aingest_unified_azure_blob_batch(self, test_config: DlightragConfig) -> None:
        """Prefix ingest calls the engine once with a prepared batch."""
        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        seen_items: list[PreparedIngestFile] = []

        async def _ingest(items: list[PreparedIngestFile], **_: object) -> dict[str, object]:
            seen_items.extend(items)
            assert all(item.parser_path.exists() for item in items)
            return {
                "processed": len(items),
                "errors": [],
                "results": [{"doc_id": item.display_filename} for item in items],
            }

        service._ingestion_engine.aingest_files = AsyncMock(side_effect=_ingest)

        mock_source = AsyncMock()

        async def _aiter_documents(prefix: str | None = None):
            assert prefix == "docs/"
            yield SourceDocument(key="team-a/report.pdf")
            yield SourceDocument(key="team-b/report.pdf")

        mock_source.aiter_documents = _aiter_documents
        mock_source.amaterialize_document = AsyncMock(
            side_effect=lambda _document, destination: destination.write_bytes(b"%PDF-fake")
        )

        result = await service.aingest(
            source_type="azure_blob",
            container_name="c",
            prefix="docs/",
            source=mock_source,
        )

        service._ingestion_engine.aingest_files.assert_awaited_once()
        assert result["processed"] == 2
        assert [item.source_uri for item in seen_items] == [
            "azure://c/team-a/report.pdf",
            "azure://c/team-b/report.pdf",
        ]
        assert [item.download_locator for item in seen_items] == [
            "azure://c/team-a/report.pdf",
            "azure://c/team-b/report.pdf",
        ]
        assert [item.display_filename for item in seen_items] == ["report.pdf", "report.pdf"]
        assert len({item.parser_path.name for item in seen_items}) == 2
        assert all(item.parser_path.suffix == ".pdf" for item in seen_items)
        assert all(not item.parser_path.exists() for item in seen_items)

    async def test_aingest_unified_s3(self, test_config: DlightragConfig) -> None:
        """S3 single-object ingest uses the same remote batch path."""
        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service._ingestion_engine.aingest_files = AsyncMock(
            return_value={
                "processed": 1,
                "errors": [],
                "results": [{"doc_id": "d1", "status": "success"}],
            }
        )

        mock_source = AsyncMock()
        mock_source.amaterialize_document = AsyncMock(
            side_effect=lambda _doc_id, destination: destination.write_bytes(b"%PDF-fake")
        )
        mock_source.aclose = AsyncMock()

        with patch(
            "dlightrag.engine.rag.corpus.sources.aws_s3.S3DataSource", return_value=mock_source
        ):
            result = await service.aingest(
                source_type="s3",
                bucket="my-bucket",
                s3_key="docs/report.pdf",
                replace=True,
            )

        service._ingestion_engine.aingest_files.assert_awaited_once()
        assert result["status"] == "success"

    async def test_aingest_s3_prefix_streams_keys_without_materializing_list(
        self, test_config: DlightragConfig
    ) -> None:
        """S3 prefix ingest consumes keys as they stream."""

        class StreamingS3Source:
            def __init__(self) -> None:
                self.loaded: list[str] = []

            async def aiter_documents(self, prefix: str | None = None):
                assert prefix == "docs/"
                yield SourceDocument(key="docs/a.pdf")
                yield SourceDocument(key="docs/b.pdf")

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                self.loaded.append(document.key)
                destination.write_bytes(b"%PDF-fake")

            async def aclose(self) -> None:
                return None

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service._ingestion_engine.aingest_files = AsyncMock(
            return_value={
                "processed": 2,
                "errors": [],
                "results": [{"doc_id": "d1"}, {"doc_id": "d2"}],
            }
        )
        source = StreamingS3Source()

        result = await service.aingest(
            source_type="s3",
            bucket="my-bucket",
            prefix="docs/",
            source=source,
        )

        assert result["processed"] == 2
        assert source.loaded == ["docs/a.pdf", "docs/b.pdf"]

    async def test_aingest_s3_prefix_resume_skips_completed_windows(
        self, test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Recovered remote jobs resume from the next unfinished source window."""
        monkeypatch.setattr(
            "dlightrag.engine.rag.workspace.workspace_rag._REMOTE_INGEST_BATCH_SIZE", 2
        )

        class StreamingS3Source:
            def __init__(self) -> None:
                self.loaded: list[str] = []

            async def aiter_documents(self, prefix: str | None = None):
                assert prefix == "docs/"
                for name in ("a", "b", "c", "d", "e"):
                    yield SourceDocument(key=f"docs/{name}.pdf")

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                self.loaded.append(document.key)
                destination.write_bytes(b"%PDF-fake")

            async def aclose(self) -> None:
                return None

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service._ingestion_engine.aingest_files = AsyncMock(
            side_effect=lambda items, **_: {
                "processed": len(items),
                "errors": [],
                "results": [{"doc_id": item.display_filename} for item in items],
            }
        )
        source = StreamingS3Source()

        result = await service.aingest(
            source_type="s3",
            bucket="my-bucket",
            prefix="docs/",
            source=source,
            _resume_from_window=2,
        )

        assert result["processed"] == 1
        assert source.loaded == ["docs/e.pdf"]
        service._ingestion_engine.aingest_files.assert_awaited_once()

    async def test_a_parser_outage_in_one_window_still_ingests_the_others(
        self, test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every document is tracked before the outage is raised.

        A Run resumes a remote ingest from the documents LightRAG tracks, so a
        window never started would be lost to it.
        """
        from dlightrag.engine.dependencies import ParserUnavailableError

        monkeypatch.setattr(
            "dlightrag.engine.rag.workspace.workspace_rag._REMOTE_INGEST_BATCH_SIZE", 2
        )

        class StreamingS3Source:
            async def aiter_documents(self, prefix: str | None = None):
                for name in ("a", "b", "c", "d", "e"):
                    yield SourceDocument(key=f"docs/{name}.pdf")

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                destination.write_bytes(b"%PDF-fake")

            async def aclose(self) -> None:
                return None

        windows: list[list[str]] = []

        async def ingest(items: list[PreparedIngestFile], **_kwargs: Any) -> dict[str, Any]:
            windows.append([str(item.display_filename) for item in items])
            if len(windows) == 1:
                raise ParserUnavailableError()
            return {"processed": len(items), "errors": [], "results": []}

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service._ingestion_engine.aingest_files = AsyncMock(side_effect=ingest)

        with pytest.raises(ParserUnavailableError):
            await service.aingest(
                source_type="s3", bucket="my-bucket", prefix="docs/", source=StreamingS3Source()
            )

        assert windows == [["a.pdf", "b.pdf"], ["c.pdf", "d.pdf"], ["e.pdf"]]
        root = service._workspace_input_root()
        assert not [path for path in root.rglob("*") if path.is_file()]

    async def test_aingest_s3_prefix_progress_includes_download_errors(
        self, test_config: DlightragConfig
    ) -> None:
        class PartiallyFailingS3Source:
            async def aiter_documents(self, prefix: str | None = None):
                yield SourceDocument(key="docs/a.pdf")
                yield SourceDocument(key="docs/b.pdf")

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                if document.key == "docs/b.pdf":
                    raise RuntimeError("download failed")
                destination.write_bytes(b"%PDF-fake")

            async def aclose(self) -> None:
                return None

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service._ingestion_engine.aingest_files = AsyncMock(
            return_value={"processed": 1, "errors": [], "results": [{"doc_id": "d1"}]}
        )
        progress_events: list[RemoteIngestWindowProgress] = []

        async def _record_progress(progress: RemoteIngestWindowProgress) -> None:
            progress_events.append(progress)

        result = await service.aingest(
            source_type="s3",
            bucket="my-bucket",
            prefix="docs/",
            source=PartiallyFailingS3Source(),
            _progress_callback=_record_progress,
        )

        assert result["processed"] == 1
        assert result["errors"] == ["b.pdf: the source could not be downloaded"]
        assert len(progress_events) == 1
        progress = progress_events[0]
        assert progress.total_delta == 2
        assert progress.processed_delta == 1
        assert progress.failed_delta == 1
        assert progress.errors == ("b.pdf: the source could not be downloaded",)

    async def test_failed_remote_download_leaves_no_partial_parser_copy(
        self, test_config: DlightragConfig
    ) -> None:
        class InterruptedSource(AsyncDataSource):
            async def aiter_documents(self, prefix: str | None = None):
                yield SourceDocument(key="docs/a.pdf", download_uri="https://cdn.example.com/a.pdf")

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                destination.write_bytes(b"%PDF-partial")
                raise RuntimeError("connection reset mid-download")

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service._ingestion_engine.aingest_files = AsyncMock()

        result = await service.aingest_source(
            InterruptedSource(), source_type="s3", retain_source_file=False
        )

        assert result["errors"] == ["a.pdf: the source could not be downloaded"]
        service._ingestion_engine.aingest_files.assert_not_awaited()
        root = service._workspace_input_root()
        assert not root.exists() or not [path for path in root.rglob("*") if path.is_file()]

    @pytest.mark.parametrize(
        ("source_type", "source_uri"),
        [
            ("s3", "s3://my-bucket/docs/report.pdf"),
            ("azure_blob", "azure://my-container/docs/report.pdf"),
            ("url", "https://example.com/docs/report.pdf?token=secret"),
        ],
    )
    async def test_remote_source_retention_keeps_workspace_file_and_explicit_contract(
        self,
        test_config: DlightragConfig,
        source_type: str,
        source_uri: str,
    ) -> None:
        class RemoteSource(AsyncDataSource):
            async def aiter_documents(self, prefix: str | None = None):
                yield SourceDocument(key="asset-123", display_filename="report.pdf")

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                destination.write_bytes(b"%PDF-retained")

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        seen_items: list[PreparedIngestFile] = []

        async def _ingest(items: list[PreparedIngestFile], **_: object) -> dict[str, object]:
            seen_items.extend(items)
            assert items[0].parser_path.exists()
            return {"processed": 1, "errors": [], "results": [{"doc_id": "d1"}]}

        service._ingestion_engine.aingest_files = AsyncMock(side_effect=_ingest)

        result = await service.aingest_source(
            RemoteSource(),
            source_type=source_type,
            source_uri_for_key=lambda _key: source_uri,
            retain_source_file=True,
        )

        assert result["processed"] == 1
        item = seen_items[0]
        assert item.parser_path.exists()
        assert item.parser_path.read_bytes() == b"%PDF-retained"
        assert item.source_uri == source_uri
        assert item.download_locator == str(item.parser_path)
        assert item.display_filename == "report.pdf"
        assert item.parser_path.suffix == ".pdf"
        assert item.source_uri != item.download_locator
        assert item.parser_path.is_relative_to(
            test_config.corpus_dir_path
            / test_config.deployment.workspace
            / "__remote_sources__"
            / source_type
        )
        assert "__remote_ingest__" not in str(item.parser_path)

    async def test_remote_source_retention_call_override_can_disable_config(
        self, test_config: DlightragConfig
    ) -> None:
        mutate_config(test_config, "corpus.ingestion.retain_remote_source_files", True)

        class RemoteSource(AsyncDataSource):
            async def aiter_documents(self, prefix: str | None = None):
                yield SourceDocument(key="docs/report.pdf")

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                destination.write_bytes(b"%PDF-transient")

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        seen_items: list[PreparedIngestFile] = []

        async def _ingest(items: list[PreparedIngestFile], **_: object) -> dict[str, object]:
            seen_items.extend(items)
            assert items[0].parser_path.exists()
            return {"processed": 1, "errors": [], "results": [{"doc_id": "d1"}]}

        service._ingestion_engine.aingest_files = AsyncMock(side_effect=_ingest)

        result = await service.aingest_source(
            RemoteSource(),
            source_type="s3",
            source_uri_for_key=lambda _key: "s3://my-bucket/docs/report.pdf",
            download_uri_for_key=lambda _key: "s3://my-bucket/docs/report.pdf",
            retain_source_file=False,
        )

        assert result["processed"] == 1
        item = seen_items[0]
        assert item.source_uri == "s3://my-bucket/docs/report.pdf"
        assert item.download_locator == "s3://my-bucket/docs/report.pdf"
        assert not item.parser_path.exists()

    async def test_aingest_source_accepts_sdk_async_data_source(
        self, test_config: DlightragConfig
    ) -> None:
        """SDK callers can ingest custom connector output without pretending it is S3."""

        class BynderSource(AsyncDataSource):
            def __init__(self) -> None:
                self.loaded: list[str] = []
                self.closed = False

            async def aiter_documents(
                self, prefix: str | None = None
            ) -> AsyncIterator[SourceDocument]:
                assert prefix == "approved/"
                yield SourceDocument(key="asset-123/report.pdf")

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                self.loaded.append(document.key)
                destination.write_bytes(b"%PDF-fake")

            async def aclose(self) -> None:
                self.closed = True

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        seen_items: list[PreparedIngestFile] = []

        async def _ingest(items: list[PreparedIngestFile], **_: object) -> dict[str, object]:
            seen_items.extend(items)
            return {
                "processed": len(items),
                "errors": [],
                "results": [{"doc_id": item.display_filename} for item in items],
            }

        service._ingestion_engine.aingest_files = AsyncMock(side_effect=_ingest)
        source = BynderSource()

        result = await service.aingest_source(
            source,
            source_type="bynder",
            prefix="approved/",
            source_uri_for_key=lambda key: f"bynder://assets/{key}",
            download_uri_for_key=lambda key: f"https://cdn.example.com/assets/{Path(key).name}",
            title="Approved asset",
            metadata={"collection": "marketing"},
        )

        assert result["processed"] == 1
        assert source.loaded == ["asset-123/report.pdf"]
        assert source.closed is True
        assert seen_items[0].source_uri == "bynder://assets/asset-123/report.pdf"
        assert seen_items[0].download_locator == ("https://cdn.example.com/assets/report.pdf")
        assert seen_items[0].display_filename == "report.pdf"
        assert seen_items[0].parser_path.suffix == ".pdf"

    async def test_custom_non_retained_source_without_download_uri_fails_before_materialize(
        self, test_config: DlightragConfig
    ) -> None:
        materialized = False

        class BynderSource(AsyncDataSource):
            async def aiter_documents(self, prefix: str | None = None):
                yield SourceDocument(key="asset/report.pdf", source_uri="bynder://asset/1")

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                nonlocal materialized
                materialized = True

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service._ingestion_engine.aingest_files = AsyncMock(
            return_value={"processed": 1, "errors": [], "results": []}
        )

        result = await service.aingest_source(
            BynderSource(),
            source_type="bynder",
            retain_source_file=False,
        )

        assert result["processed"] == 0
        assert result["errors"] == [
            "retain_source_file=false requires a durable download_uri for source report.pdf; "
            "provide download_uri/download_uri_for_key or enable retain_source_file"
        ]
        assert materialized is False

    async def test_signed_url_requires_retention_or_explicit_download_uri(
        self, test_config: DlightragConfig
    ) -> None:
        class SignedUrlSource(AsyncDataSource):
            async def aiter_documents(self, prefix: str | None = None):
                yield SourceDocument(
                    key="report.pdf",
                    source_uri="https://fetch.example.com/report.pdf?token=secret",
                )

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                raise AssertionError("materialization must not run")

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service._ingestion_engine.aingest_files = AsyncMock(
            return_value={"processed": 1, "errors": [], "results": []}
        )

        result = await service.aingest_source(
            SignedUrlSource(),
            source_type="url",
            retain_source_file=False,
        )

        assert result["processed"] == 0
        assert "durable download_uri" in result["errors"][0]
        assert "token=secret" not in result["errors"][0]

    async def test_custom_non_retained_source_accepts_separate_download_uri(
        self, test_config: DlightragConfig
    ) -> None:
        class BynderSource(AsyncDataSource):
            async def aiter_documents(self, prefix: str | None = None):
                yield SourceDocument(
                    key="asset/report.pdf",
                    source_uri="bynder://asset/1",
                    download_uri="https://cdn.example.com/assets/1.pdf",
                )

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(b"%PDF-fake")

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service._ingestion_engine.aingest_files = AsyncMock(
            return_value={"processed": 1, "errors": [], "results": []}
        )

        result = await service.aingest_source(
            BynderSource(),
            source_type="bynder",
            download_uri_for_key=lambda _key: "s3://fallback/report.pdf",
            retain_source_file=False,
        )

        assert result["processed"] == 1
        await_args = service._ingestion_engine.aingest_files.await_args
        assert await_args is not None
        prepared = await_args.args[0][0]
        assert prepared.source_uri == "bynder://asset/1"
        assert prepared.download_locator == "https://cdn.example.com/assets/1.pdf"

    async def test_invalid_download_uri_fails_before_materialize_and_logs_safely(
        self,
        test_config: DlightragConfig,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        materialized = False

        class BynderSource(AsyncDataSource):
            async def aiter_documents(self, prefix: str | None = None):
                yield SourceDocument(
                    key="asset/report.pdf",
                    source_uri="bynder://asset/1",
                    download_uri="https://cdn.example.com/assets/1.pdf?token=secret",
                )

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                nonlocal materialized
                materialized = True

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()

        with caplog.at_level(logging.INFO, logger="dlightrag.engine.rag.workspace.workspace_rag"):
            result = await service.aingest_source(
                BynderSource(),
                source_type="bynder",
                retain_source_file=False,
            )

        assert result["processed"] == 0
        assert result["errors"] == [
            "invalid durable download_uri for source report.pdf; "
            "provide a supported durable URI or enable retain_source_file"
        ]
        assert materialized is False
        outcome = next(
            record
            for record in caplog.records
            if record.message == "source_download_locator_outcome"
        )
        outcome_fields = vars(outcome)
        assert outcome_fields["outcome"] == "unsupported"
        assert outcome_fields["locator_kind"] == "https"
        assert outcome_fields["source_filename"] == "report.pdf"
        assert "token=secret" not in caplog.text

    async def test_materialization_failure_does_not_expose_remote_exception(
        self,
        test_config: DlightragConfig,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        signed_url = "https://fetch.example.com/report.pdf?token=secret"

        class BynderSource(AsyncDataSource):
            async def aiter_documents(self, prefix: str | None = None):
                yield SourceDocument(
                    key=signed_url,
                    source_uri="bynder://asset/1",
                    download_uri="https://cdn.example.com/assets/1.pdf",
                )

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                raise ValueError(f"download failed from {signed_url}")

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()

        with caplog.at_level(logging.WARNING):
            result = await service.aingest_source(
                BynderSource(), source_type="bynder", retain_source_file=False
            )

        assert result["errors"] == ["report.pdf: the source could not be downloaded"]
        assert "token=secret" not in caplog.text
        assert signed_url not in caplog.text

    async def test_source_uri_callback_failure_is_sanitized_before_bounded_map(
        self,
        test_config: DlightragConfig,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        materialized = False
        secret = "resolver_token=secret"

        class BynderSource(AsyncDataSource):
            async def aiter_documents(self, prefix: str | None = None):
                yield SourceDocument(key="asset/report.pdf")

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                nonlocal materialized
                materialized = True

        def source_uri_for_key(_key: str) -> str:
            raise RuntimeError(f"resolver failed: https://fetch.example.com/?{secret}")

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()

        with caplog.at_level(logging.WARNING):
            result = await service.aingest_source(
                BynderSource(),
                source_type="bynder",
                source_uri_for_key=source_uri_for_key,
                retain_source_file=False,
            )

        assert result["errors"] == ["report.pdf: source_uri resolution failed"]
        assert materialized is False
        assert secret not in caplog.text
        assert all(
            secret not in str(value) for record in caplog.records for value in vars(record).values()
        )

    async def test_remote_replace_uses_only_exact_download_locator_matches(
        self, test_config: DlightragConfig
    ) -> None:
        class BynderSource(AsyncDataSource):
            def __init__(self, asset_id: str) -> None:
                self.asset_id = asset_id

            async def aiter_documents(self, prefix: str | None = None):
                yield SourceDocument(
                    key="asset/report.pdf",
                    source_uri=f"bynder://asset/{self.asset_id}",
                    download_uri=(f"https://cdn.example.com/assets/{self.asset_id}/report.pdf"),
                    display_filename="report.pdf",
                )

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(b"%PDF-fake")

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service._ingestion_engine.aingest_files = AsyncMock(
            return_value={"processed": 1, "errors": [], "results": []}
        )
        service._lightrag = MagicMock()
        service._lightrag.adelete_by_doc_id = AsyncMock(
            return_value=SimpleNamespace(status="success")
        )
        service._lightrag.doc_status = MagicMock()
        service._lightrag.doc_status.get_doc_by_file_path = AsyncMock(
            side_effect=AssertionError("remote replace must not use fuzzy file lookup")
        )
        service._lightrag.doc_status.get_docs_by_status = AsyncMock(
            side_effect=AssertionError("remote replace must not scan same-basename docs")
        )
        service._metadata_index = AsyncMock()

        retained_locators = {
            asset_id: str(
                retained_remote_source_path(
                    input_root=service._workspace_input_root(),
                    source_type="bynder",
                    source_uri=f"bynder://asset/{asset_id}",
                    key="report.pdf",
                )
            )
            for asset_id in ("1", "2")
        }

        async def find_exact(locator: str) -> list[str]:
            if locator == "https://cdn.example.com/assets/1/report.pdf":
                return ["doc-exact"]
            if locator == retained_locators["1"]:
                return ["doc-retained-1"]
            if locator == retained_locators["2"]:
                return ["doc-retained-2"]
            return []

        service._metadata_index.find_by_download_locator.side_effect = find_exact

        await service.aingest_source(
            BynderSource("1"),
            source_type="bynder",
            replace=True,
            retain_source_file=False,
        )
        await service.aingest_source(
            BynderSource("2"),
            source_type="bynder",
            replace=True,
            retain_source_file=True,
        )

        locator_calls = service._metadata_index.find_by_download_locator.await_args_list
        assert locator_calls == [
            call("https://cdn.example.com/assets/1/report.pdf"),
            call(retained_locators["1"]),
            call("https://cdn.example.com/assets/2/report.pdf"),
            call(retained_locators["2"]),
        ]
        first_items = service._ingestion_engine.aingest_files.await_args_list[0].args[0]
        second_items = service._ingestion_engine.aingest_files.await_args_list[1].args[0]
        assert first_items[0].replacement_doc_ids == ("doc-exact", "doc-retained-1")
        assert first_items[0].replacement_ownership == (
            (
                "doc-exact",
                "https://cdn.example.com/assets/1/report.pdf",
                "bynder://asset/1",
            ),
            ("doc-retained-1", retained_locators["1"], "bynder://asset/1"),
        )
        assert second_items[0].replacement_doc_ids == ("doc-retained-2",)
        assert second_items[0].replacement_ownership == (
            ("doc-retained-2", retained_locators["2"], "bynder://asset/2"),
        )
        assert all(
            awaited.kwargs["replace"] is True
            for awaited in service._ingestion_engine.aingest_files.await_args_list
        )
        service._lightrag.adelete_by_doc_id.assert_not_awaited()
        service._metadata_index.delete.assert_not_awaited()
        service._lightrag.doc_status.get_doc_by_file_path.assert_not_awaited()
        service._lightrag.doc_status.get_docs_by_status.assert_not_awaited()

    async def test_aingest_source_accepts_per_document_metadata(
        self, test_config: DlightragConfig
    ) -> None:
        class BynderSource(AsyncDataSource):
            async def aiter_documents(
                self, prefix: str | None = None
            ) -> AsyncIterator[SourceDocument]:
                assert prefix == "approved/"
                yield SourceDocument(
                    key="asset-123/report.pdf",
                    source_uri="bynder://assets/asset-123",
                    download_uri="https://cdn.example.com/assets/asset-123.pdf",
                    display_filename="report.pdf",
                    title="Asset report",
                    metadata={"department": "Legal", "asset_id": "asset-123"},
                )

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                assert document.key == "asset-123/report.pdf"
                destination.write_bytes(b"%PDF-fake")

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        seen_items: list[PreparedIngestFile] = []

        async def _ingest(items: list[PreparedIngestFile], **kwargs: object) -> dict[str, object]:
            seen_items.extend(items)
            assert kwargs["metadata"] == {"source_system": "bynder", "department": "Marketing"}
            return {"processed": len(items), "errors": [], "results": []}

        service._ingestion_engine.aingest_files = AsyncMock(side_effect=_ingest)

        result = await service.aingest_source(
            BynderSource(),
            source_type="bynder",
            prefix="approved/",
            metadata={"source_system": "bynder", "department": "Marketing"},
        )

        assert result["processed"] == 1
        assert seen_items[0].source_uri == "bynder://assets/asset-123"
        assert seen_items[0].download_locator == ("https://cdn.example.com/assets/asset-123.pdf")
        assert seen_items[0].display_filename == "report.pdf"
        assert seen_items[0].title == "Asset report"
        assert seen_items[0].metadata == {"department": "Legal", "asset_id": "asset-123"}

    async def test_remote_parser_path_uses_display_filename_extension(
        self, test_config: DlightragConfig
    ) -> None:
        class BynderSource(AsyncDataSource):
            async def aiter_documents(self, prefix: str | None = None):
                yield SourceDocument(
                    key="asset-123",
                    source_uri="bynder://assets/asset-123",
                    download_uri="https://cdn.example.com/assets/asset-123",
                    display_filename="report.pdf",
                )

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                destination.write_bytes(b"%PDF-fake")

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        seen_items: list[PreparedIngestFile] = []

        async def _ingest(items: list[PreparedIngestFile], **_: object) -> dict[str, object]:
            seen_items.extend(items)
            return {"processed": 1, "errors": [], "results": [{"doc_id": "doc-new"}]}

        service._ingestion_engine.aingest_files = AsyncMock(side_effect=_ingest)

        result = await service.aingest_source(
            BynderSource(), source_type="bynder", retain_source_file=False
        )

        assert result["processed"] == 1
        assert seen_items[0].parser_path.suffix == ".pdf"
        assert seen_items[0].display_filename == "report.pdf"

    async def test_aingest_local_manifest_names_each_documents_own_copy(
        self, test_config: DlightragConfig
    ) -> None:
        input_root = test_config.corpus_dir_path / test_config.deployment.workspace
        kept = input_root / "__local_sources__"
        source = input_root / ".runs" / "run-1" / "sources" / "0" / "report.pdf"
        explicit = input_root / ".runs" / "run-1" / "sources" / "1" / "custom.pdf"
        explicit.parent.mkdir(parents=True)
        source.parent.mkdir(parents=True)
        source.write_bytes(b"%PDF-fake")
        explicit.write_bytes(b"%PDF-explicit")
        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        seen_items: list[PreparedIngestFile] = []

        async def _ingest(items: list[PreparedIngestFile], **_: object) -> dict[str, object]:
            seen_items.extend(items)
            return {"processed": len(items), "errors": [], "results": []}

        service._ingestion_engine.aingest_files = AsyncMock(side_effect=_ingest)

        result = await service.aingest(
            source_type="local",
            documents=[
                {"path": str(source), "metadata": {"asset_id": "local-a"}},
                {
                    "path": str(explicit),
                    "source_uri": "local://custom/docs/custom.pdf",
                    "filename": "renamed.pdf",
                },
            ],
        )

        assert result["processed"] == 2
        assert seen_items[0].parser_path == source
        assert seen_items[0].source_uri == f"local://{test_config.deployment.workspace}/report.pdf"
        assert seen_items[0].download_locator == str(kept / "report.pdf")
        assert seen_items[0].metadata == {"asset_id": "local-a"}
        assert seen_items[0].source_uri_explicit is False
        assert seen_items[0].download_locator_explicit is False
        assert seen_items[0].display_filename_explicit is False
        assert seen_items[1].parser_path == explicit
        assert seen_items[1].source_uri == "local://custom/docs/custom.pdf"
        assert seen_items[1].download_locator == str(kept / "custom.pdf")
        assert seen_items[1].display_filename == "renamed.pdf"
        assert seen_items[1].source_uri_explicit is True
        assert seen_items[1].download_locator_explicit is False
        assert seen_items[1].display_filename_explicit is True

    async def test_aingest_source_accepts_sync_close(self, test_config: DlightragConfig) -> None:
        class SyncCloseSource(AsyncDataSource):
            def __init__(self) -> None:
                self.closed = False

            async def aiter_documents(
                self, prefix: str | None = None
            ) -> AsyncIterator[SourceDocument]:
                yield SourceDocument(key="asset-123/report.pdf")

            async def amaterialize_document(
                self, document: SourceDocument, destination: Path
            ) -> None:
                destination.write_bytes(b"%PDF-fake")

            def aclose(self) -> None:
                self.closed = True

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service._ingestion_engine.aingest_files = AsyncMock(
            return_value={"processed": 1, "errors": [], "results": [{"doc_id": "d1"}]}
        )
        source = SyncCloseSource()

        result = await service.aingest_source(
            source,
            source_type="bynder",
            source_uri_for_key=lambda key: f"bynder://assets/{key}",
            download_uri_for_key=lambda _key: "https://cdn.example.com/assets/report.pdf",
        )

        assert result["processed"] == 1
        assert source.closed is True

    async def test_aingest_url_uses_url_data_source(self, test_config: DlightragConfig) -> None:
        """REST/MCP URL jobs enter the same remote ingest pipeline."""
        mutate_config(
            test_config, "corpus.ingestion.url_private_host_allowlist", ("*.corp.example",)
        )
        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service._ingestion_engine.aingest_files = AsyncMock(
            return_value={
                "processed": 1,
                "errors": [],
                "results": [{"doc_id": "d1", "status": "success"}],
            }
        )

        mock_source = MagicMock()

        async def _aiter_documents(prefix: str | None = None):
            assert prefix is None
            yield SourceDocument(
                key="getting-started.html",
                source_uri="https://api.bynder.com/docs/getting-started",
            )

        mock_source.aiter_documents = _aiter_documents
        mock_source.amaterialize_document = AsyncMock(
            side_effect=lambda _document, destination: destination.write_bytes(b"<html></html>")
        )
        mock_source.source_uri_for_key = lambda key: "https://api.bynder.com/docs/getting-started"
        mock_source.download_uri_for_key = lambda key: "https://api.bynder.com/docs/getting-started"
        mock_source.aclose = AsyncMock()

        with patch(
            "dlightrag.engine.rag.corpus.sources.url.URLDataSource", return_value=mock_source
        ) as cls:
            result = await service.aingest(
                source_type="url",
                url="https://api.bynder.com/docs/getting-started",
                filename="getting-started.html",
            )

        cls.assert_called_once_with(
            urls=["https://api.bynder.com/docs/getting-started"],
            filename="getting-started.html",
            documents=None,
            source_uri=None,
            source_uris=None,
            download_uri=None,
            download_uris=None,
            max_download_bytes=test_config.corpus.ingestion.url_max_bytes,
            allow_private_hosts=("*.corp.example",),
        )
        assert result["status"] == "success"
        await_args = service._ingestion_engine.aingest_files.await_args
        assert await_args is not None
        call_items = await_args.args[0]
        assert call_items[0].source_uri == "https://api.bynder.com/docs/getting-started"
        assert call_items[0].download_locator == ("https://api.bynder.com/docs/getting-started")
        assert call_items[0].display_filename == "getting-started.html"
        mock_source.aclose.assert_awaited_once()

    @pytest.mark.parametrize(
        ("request_fields", "constructor_fields"),
        [
            (
                {
                    "url": "https://fetch.example.com/report.pdf?token=secret",
                    "download_uri": "https://cdn.example.com/report.pdf",
                },
                {"download_uri": "https://cdn.example.com/report.pdf"},
            ),
            (
                {
                    "urls": [
                        "https://fetch.example.com/a.pdf?token=one",
                        "https://fetch.example.com/b.pdf?token=two",
                    ],
                    "download_uris": [
                        "https://cdn.example.com/a.pdf",
                        "https://cdn.example.com/b.pdf",
                    ],
                },
                {
                    "download_uris": [
                        "https://cdn.example.com/a.pdf",
                        "https://cdn.example.com/b.pdf",
                    ]
                },
            ),
        ],
    )
    async def test_aingest_url_forwards_download_shortcuts_and_callbacks(
        self,
        test_config: DlightragConfig,
        request_fields: dict[str, object],
        constructor_fields: dict[str, object],
    ) -> None:
        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service.aingest_source = AsyncMock(  # type: ignore[method-assign]
            return_value={"processed": 1, "errors": [], "results": []}
        )
        mock_source = MagicMock()
        mock_source.source_uri_for_key = MagicMock()
        mock_source.download_uri_for_key = MagicMock()

        with patch(
            "dlightrag.engine.rag.corpus.sources.url.URLDataSource", return_value=mock_source
        ) as cls:
            await service.aingest(source_type="url", **request_fields)

        constructor_call = cls.call_args
        assert constructor_call is not None
        for field, value in constructor_fields.items():
            assert constructor_call.kwargs[field] == value
        delegated_call = service.aingest_source.await_args
        assert delegated_call is not None
        delegated = delegated_call.kwargs
        assert delegated["source_uri_for_key"] is mock_source.source_uri_for_key
        assert delegated["download_uri_for_key"] is mock_source.download_uri_for_key

    async def test_aingest_unified_blob_batch_failure_removes_remote_staging(
        self, test_config: DlightragConfig
    ) -> None:
        """A failed remote batch removes the parser inputs it staged."""
        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service._ingestion_engine.aingest_files = AsyncMock(
            side_effect=RuntimeError("render failed")
        )

        staged: list[Path] = []

        def _materialize(_doc_id: str, destination: Path) -> None:
            staged.append(destination)
            destination.write_bytes(b"%PDF-fake")

        mock_source = AsyncMock()
        mock_source.amaterialize_document = AsyncMock(side_effect=_materialize)

        with pytest.raises(RuntimeError, match="render failed"):
            await service.aingest(
                source_type="azure_blob",
                container_name="c",
                blob_path="f.pdf",
                source=mock_source,
            )

        assert staged, "the batch must have staged a parser input"
        assert staged[0].parent == service._workspace_input_root()
        assert not staged[0].exists()

    async def test_aingest_unified_delegates_to_engine(
        self, test_config: DlightragConfig, tmp_path: Path
    ) -> None:
        """Local ingestion names the copy the engine keeps of each source."""
        fake_pdf = tmp_path / "f.pdf"
        fake_pdf.write_bytes(b"%PDF-fake")

        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service._ingestion_engine.aingest_files = AsyncMock(
            return_value={
                "processed": 1,
                "errors": [],
                "results": [{"doc_id": "d1", "page_count": 3, "file_path": str(fake_pdf)}],
            }
        )

        result = await service.aingest(source_type="local", documents=[{"path": str(fake_pdf)}])
        service._ingestion_engine.aingest_files.assert_awaited_once()
        kept = test_config.corpus_dir_path / test_config.deployment.workspace / "__local_sources__"
        (item,) = service._ingestion_engine.aingest_files.call_args.args[0]
        assert item.parser_path == fake_pdf
        assert item.source_uri == f"local://{test_config.deployment.workspace}/f.pdf"
        assert item.download_locator == str(kept / "f.pdf")
        assert result["results"][0]["doc_id"] == "d1"
        assert result["results"][0]["page_count"] == 3
        assert item.source_uri_explicit is False
        assert item.download_locator_explicit is False

    async def test_aingest_local_needs_an_explicit_file_list(
        self, test_config: DlightragConfig, tmp_path: Path
    ) -> None:
        """Nothing scans a folder: a local ingest names every file it reads."""
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "a.pdf").write_bytes(b"a")
        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service._ingestion_engine.aingest_files = AsyncMock()

        with pytest.raises(ValueError, match="explicit 'documents' list"):
            await service.aingest(source_type="local", path=str(docs_dir))

        service._ingestion_engine.aingest_files.assert_not_awaited()

    async def test_aingest_replace_delegates_cleanup_to_ingestion_engine(
        self, test_config: DlightragConfig, tmp_path: Path
    ) -> None:
        """Workspace never deletes ahead of the engine's compensation seam."""
        fake_pdf = tmp_path / "f.pdf"
        fake_pdf.write_bytes(b"%PDF-fake")
        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service._ingestion_engine.aingest_files = AsyncMock(
            return_value={
                "processed": 1,
                "errors": [],
                "results": [{"doc_id": "new-doc", "page_count": 1, "file_path": str(fake_pdf)}],
            }
        )
        service._lightrag = MagicMock()
        service._lightrag.adelete_by_doc_id = AsyncMock()

        result = await service.aingest(
            source_type="local", documents=[{"path": str(fake_pdf)}], replace=True
        )

        assert result["results"][0]["doc_id"] == "new-doc"
        assert service._ingestion_engine.aingest_files.await_args.kwargs["replace"] is True
        service._lightrag.adelete_by_doc_id.assert_not_awaited()

    async def test_metadata_enrichment_uses_full_doc_id_without_path_fallback(
        self, test_config: DlightragConfig
    ) -> None:
        from dlightrag.engine.rag.retrieval.results import (
            RetrievalResult,
        )

        service = _service(test_config)
        service._metadata_index = AsyncMock()
        service._metadata_index.find_by_file_path = AsyncMock()
        service._metadata_index.find_by_filename = AsyncMock()
        service._metadata_index.get = AsyncMock()
        service._metadata_index.get_many = AsyncMock(
            return_value={
                "doc-right": {
                    "filename": "report.pdf",
                    "custom_metadata": {"department": "finance"},
                }
            }
        )
        result = RetrievalResult(
            contexts={
                "chunks": [
                    {
                        "chunk_id": "chunk-1",
                        "full_doc_id": "doc-right",
                        "file_path": "/inputs/default/finance/report.pdf",
                    },
                    {
                        "chunk_id": "chunk-2",
                        "file_path": "/inputs/default/finance/report.pdf",
                    },
                ]
            }
        )

        await service._enrich_chunks_with_metadata(result)

        # Custom metadata is why the column exists: the answer context must see it.
        assert result.contexts["chunks"][0]["metadata"] == {
            "department": "finance",
            "source_file_name": "report.pdf",
        }
        assert "metadata" not in result.contexts["chunks"][1]
        service._metadata_index.get_many.assert_awaited_once_with(["doc-right"])
        service._metadata_index.get.assert_not_awaited()
        service._metadata_index.find_by_file_path.assert_not_awaited()
        service._metadata_index.find_by_filename.assert_not_awaited()

    async def test_metadata_enrichment_surfaces_distinct_source_contract(
        self, test_config: DlightragConfig
    ) -> None:
        from dlightrag.engine.rag.retrieval.results import (
            RetrievalResult,
        )

        service = _service(test_config)
        service._metadata_index = AsyncMock()
        service._metadata_index.get_many = AsyncMock(
            return_value={
                "doc-remote": {
                    "filename": "report.pdf",
                    "source_uri": "bynder://asset/1",
                    "download_locator": "https://cdn.example.com/assets/1.pdf",
                }
            }
        )
        result = RetrievalResult(
            contexts={
                "chunks": [
                    {
                        "chunk_id": "chunk-1",
                        "full_doc_id": "doc-remote",
                        "file_path": "report__a1b2c3d4e5f6.pdf",
                    }
                ]
            }
        )

        await service._enrich_chunks_with_metadata(result)

        meta = result.contexts["chunks"][0]["metadata"]
        assert meta == {
            "source_uri": "bynder://asset/1",
            "source_download_locator": "https://cdn.example.com/assets/1.pdf",
            "source_file_name": "report.pdf",
        }
        assert "download_locator" not in meta

    async def test_get_metadata_hides_internal_paths_and_locator(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        service._metadata_index = AsyncMock()
        service._metadata_index.get.return_value = {
            "workspace": "finance",
            "doc_id": "doc-1",
            "filename": "report.pdf",
            "source_uri": "bynder://asset/1",
            "download_locator": "https://cdn.example.com/assets/1.pdf",
            "_dlightrag_finalization_complete": True,
        }

        result = await service.aget_metadata("doc-1")

        assert result == {
            "filename": "report.pdf",
            "source_uri": "bynder://asset/1",
        }

    async def test_get_metadata_hides_unpublished_rows(self, test_config: DlightragConfig) -> None:
        service = _service(test_config)
        service._metadata_index = AsyncMock()
        for metadata in (
            {"filename": "pending.pdf", "_dlightrag_finalization_complete": False},
            {"filename": "legacy.pdf"},
            None,
        ):
            service._metadata_index.get.return_value = metadata
            assert await service.aget_metadata("doc-hidden") == {}

    async def test_metadata_updates_reject_unpublished_and_concurrently_hidden_rows(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        service._metadata_index = AsyncMock()
        service._metadata_index.is_visible.return_value = False

        with pytest.raises(KeyError):
            await service.aupdate_metadata("doc-hidden", {"team": "core"})
        service._metadata_index.merge_custom_metadata.assert_not_awaited()

        service._metadata_index.is_visible.return_value = True
        service._metadata_index.merge_custom_metadata.return_value = False
        with pytest.raises(KeyError):
            await service.aupdate_metadata("doc-raced", {"team": "core"})

    async def test_failed_doc_pages_hydrate_full_error_rows(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        stores = MagicMock()

        async def _pages(*_args, **_kwargs):
            yield {"doc-failed": object()}

        stores.iter_doc_status_pages = _pages
        stores.get_full_doc_statuses = AsyncMock(
            return_value={
                "doc-failed": SimpleNamespace(
                    file_path="report.pdf",
                    error_msg="parser failed",
                    content_summary="fallback",
                    updated_at="2026-08-27T00:00:00",
                )
            }
        )
        service._lightrag_stores = stores

        pages = [page async for page in service._iter_failed_doc_pages()]

        assert pages == [
            [
                {
                    "doc_id": "doc-failed",
                    "file_path": "report.pdf",
                    "error": "parser failed",
                    "updated_at": "2026-08-27T00:00:00",
                }
            ]
        ]
        stores.get_full_doc_statuses.assert_awaited_once_with(["doc-failed"])

    async def test_retry_failed_docs_requires_initialized_runtime(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)

        with pytest.raises(RuntimeError, match="not initialized"):
            await service.aretry_failed_docs()

    async def test_retry_returns_exact_outcomes_within_mutation_bound(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        _set_failed_docs(
            service,
            [{"doc_id": f"doc-{index}", "error": "failed"} for index in range(101)],
        )
        service._metadata_index = None
        service._lightrag = MagicMock()

        result = await service.aretry_failed_docs()

        assert result["retried"] == 101
        assert result["failed"] == 101
        assert len(result["failed_docs"]) == 101
        assert result["details_truncated"] is False

    async def test_recovered_processed_item_reenters_same_id_finalization_seam(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        service._initialized = True
        service._metadata_index = AsyncMock()
        # The durable completion marker is authoritative even if the original
        # download locator is no longer available after restart.
        _serve_metadata(
            service._metadata_index,
            {"doc-committed": {"_dlightrag_finalization_complete": True}},
        )
        replay = _replay_each(
            service, AsyncMock(return_value={"processed": 1, "doc_id": "doc-committed"})
        )
        service._lightrag_stores = AsyncMock()
        service._lightrag_stores.get_full_doc_statuses.return_value = {
            "doc-committed": SimpleNamespace(
                status="processed",
                file_path="report.pdf",
            )
        }
        outcomes: list[tuple[str, str]] = []

        async def outcome(doc_id: str, state: str, _summary: dict[str, Any]) -> None:
            outcomes.append((doc_id, state))

        result = await service.aretry_failed_docs(
            cohort_doc_ids=("doc-committed",),
            outcome_callback=outcome,
        )

        assert result["retried"] == 1
        assert result["succeeded"] == 1
        assert outcomes == [("doc-committed", "succeeded")]
        service._metadata_index.get_many.assert_awaited_once_with(["doc-committed"])
        service._metadata_index.get.assert_not_awaited()
        replay.assert_not_awaited()

    async def test_recovered_processed_replay_retires_remaining_locator_owner(
        self, test_config: DlightragConfig
    ) -> None:
        import hashlib

        from lightrag.utils import compute_mdhash_id
        from lightrag.utils_pipeline import (
            compute_text_content_hash,
            normalize_document_file_path,
        )

        service = _service(test_config)
        source = service._workspace_input_root() / "report.pdf"
        source.parent.mkdir(parents=True, exist_ok=True)
        content = b"%PDF-1.4 recovered"
        source.write_bytes(content)
        candidate_id = compute_mdhash_id(normalize_document_file_path(source), prefix="doc-")
        old_id = "doc-old-owner"
        source_uri = "local://default/report.pdf"
        locator = str(source)
        statuses: dict[str, dict[str, object]] = {
            candidate_id: {
                "status": "processed",
                "file_path": locator,
                "chunks_list": ["chunk-new"],
                "content_hash": compute_text_content_hash(content.decode()),
            }
        }
        metadata: dict[str, dict[str, object]] = {
            candidate_id: {
                "filename": "report.pdf",
                "source_uri": source_uri,
                "download_locator": locator,
                "_dlightrag_finalization_complete": False,
                "_dlightrag_parser_input_sha256": (f"sha256:{hashlib.sha256(content).hexdigest()}"),
            },
            old_id: {
                "filename": "old-report.pdf",
                "source_uri": source_uri,
                "download_locator": locator,
            },
        }
        events: list[tuple[str, str, object]] = []

        stores = AsyncMock()
        stores.get_full_doc_statuses.return_value = {
            candidate_id: SimpleNamespace(status="processed", file_path=locator)
        }
        stores.get_doc_status.side_effect = lambda doc_id: statuses.get(doc_id)
        stores.get_full_doc.return_value = {"sidecar_location": None}

        metadata_index = AsyncMock()
        _serve_metadata(metadata_index, metadata)
        metadata_index.find_by_download_locator.return_value = [candidate_id, old_id]

        async def upsert_metadata(doc_id: str, row: dict[str, object]) -> None:
            metadata[doc_id] = dict(row)
            events.append(("upsert", doc_id, row.get("_dlightrag_finalization_complete")))

        async def delete_metadata(doc_id: str) -> None:
            metadata.pop(doc_id, None)
            events.append(("delete", doc_id, None))

        metadata_index.upsert.side_effect = upsert_metadata
        metadata_index.delete.side_effect = delete_metadata
        lightrag = MagicMock()
        lightrag.apipeline_enqueue_documents = AsyncMock()
        lightrag.apipeline_process_enqueue_documents = AsyncMock()
        document_embedder = AsyncMock()
        document_embedder.image_enabled = False
        document_embedder.dimension = EmbeddingSettings().dim

        service._initialized = True
        service._lightrag = lightrag
        service._lightrag_stores = stores
        service._metadata_index = metadata_index
        service._ingestion_engine = UnifiedIngestionEngine(
            lightrag=lightrag,
            stores=stores,
            metadata_index=metadata_index,
            document_embedder=document_embedder,
            workspace=test_config.deployment.workspace,
            input_root=service._workspace_input_root(),
            parser_rules=test_config.corpus.parser_rules,
            chunk_options=dict(test_config.corpus.parser.chunk_options),
            telemetry=NOOP_TELEMETRY,
        )

        result = await service.aretry_failed_docs(cohort_doc_ids=(candidate_id,))

        assert result["succeeded"] == 1
        assert set(metadata) == {candidate_id}
        retirement = events.index(("delete", old_id, None))
        completion = events.index(("upsert", candidate_id, True))
        assert retirement < completion
        assert metadata[candidate_id]["_dlightrag_finalization_complete"] is True
        assert call(old_id) in metadata_index.get.await_args_list
        lightrag.apipeline_enqueue_documents.assert_not_awaited()
        lightrag.apipeline_process_enqueue_documents.assert_not_awaited()

    async def test_remote_recovered_processed_replay_retires_retained_owner(
        self, test_config: DlightragConfig
    ) -> None:
        import hashlib

        from lightrag.utils import compute_mdhash_id
        from lightrag.utils_pipeline import (
            compute_text_content_hash,
            normalize_document_file_path,
        )

        service = _service(test_config)
        source_uri = "bynder://asset/1"
        primary_locator = "https://cdn.example.com/assets/1/report.pdf"
        display_filename = "report.pdf"
        parser_filename = remote_parser_input_path(
            input_root=Path(), source_uri=source_uri, key=display_filename
        ).name
        parser_path = service._workspace_input_root() / parser_filename
        content = b"%PDF-1.4 remote recovered"
        candidate_id = compute_mdhash_id(normalize_document_file_path(parser_path), prefix="doc-")
        old_id = "doc-retained-owner"
        retained_locator = retained_remote_source_path(
            input_root=service._workspace_input_root(),
            source_type="url",
            source_uri=source_uri,
            key=display_filename,
        )
        statuses: dict[str, dict[str, object]] = {
            candidate_id: {
                "status": "processed",
                "file_path": str(parser_path),
                "chunks_list": ["chunk-new"],
                "content_hash": compute_text_content_hash(content.decode()),
            }
        }
        metadata: dict[str, dict[str, object]] = {
            candidate_id: {
                "filename": display_filename,
                "source_uri": source_uri,
                "download_locator": primary_locator,
                "_dlightrag_finalization_complete": False,
                "_dlightrag_parser_input_sha256": (f"sha256:{hashlib.sha256(content).hexdigest()}"),
            },
            old_id: {
                "filename": "old-report.pdf",
                "source_uri": source_uri,
                "download_locator": str(retained_locator),
            },
        }
        events: list[tuple[str, str, object]] = []

        stores = AsyncMock()
        stores.get_full_doc_statuses.return_value = {
            candidate_id: SimpleNamespace(status="processed", file_path=str(parser_path))
        }
        stores.get_doc_status.side_effect = lambda doc_id: statuses.get(doc_id)
        stores.get_full_doc.return_value = {"sidecar_location": None}

        metadata_index = AsyncMock()
        _serve_metadata(metadata_index, metadata)

        async def find_owners(locator: str) -> list[str]:
            if locator == primary_locator:
                return [candidate_id]
            if locator == str(retained_locator):
                return [old_id]
            return []

        metadata_index.find_by_download_locator.side_effect = find_owners

        async def upsert_metadata(doc_id: str, row: dict[str, object]) -> None:
            metadata[doc_id] = dict(row)
            events.append(("upsert", doc_id, row.get("_dlightrag_finalization_complete")))

        async def delete_metadata(doc_id: str) -> None:
            metadata.pop(doc_id, None)
            events.append(("delete", doc_id, None))

        metadata_index.upsert.side_effect = upsert_metadata
        metadata_index.delete.side_effect = delete_metadata
        lightrag = MagicMock()
        lightrag.apipeline_enqueue_documents = AsyncMock()
        lightrag.apipeline_process_enqueue_documents = AsyncMock()
        document_embedder = AsyncMock()
        document_embedder.image_enabled = False
        document_embedder.dimension = EmbeddingSettings().dim

        service._initialized = True
        service._lightrag = lightrag
        service._lightrag_stores = stores
        service._metadata_index = metadata_index
        service._ingestion_engine = UnifiedIngestionEngine(
            lightrag=lightrag,
            stores=stores,
            metadata_index=metadata_index,
            document_embedder=document_embedder,
            workspace=test_config.deployment.workspace,
            input_root=service._workspace_input_root(),
            parser_rules=test_config.corpus.parser_rules,
            chunk_options=dict(test_config.corpus.parser.chunk_options),
            telemetry=NOOP_TELEMETRY,
        )
        source = MagicMock()

        async def iter_documents(prefix: str | None = None):
            assert prefix is None
            yield SourceDocument(
                key=primary_locator,
                source_uri=source_uri,
                download_uri=primary_locator,
                display_filename=display_filename,
            )

        source.aiter_documents = iter_documents
        source.source_uri_for_key = lambda _key: source_uri
        source.download_uri_for_key = lambda _key: primary_locator
        source.amaterialize_document = AsyncMock(
            side_effect=lambda _document, destination: destination.write_bytes(content)
        )
        source.aclose = AsyncMock()

        with patch("dlightrag.engine.rag.corpus.sources.url.URLDataSource", return_value=source):
            result = await service.aretry_failed_docs(cohort_doc_ids=(candidate_id,))

        assert result["succeeded"] == 1, result
        assert set(metadata) == {candidate_id}
        retirement = events.index(("delete", old_id, None))
        completion = events.index(("upsert", candidate_id, True))
        assert retirement < completion
        assert metadata[candidate_id]["_dlightrag_finalization_complete"] is True
        assert metadata_index.find_by_download_locator.await_args_list == [
            call(primary_locator),
            call(str(retained_locator)),
        ]
        assert call(old_id) in metadata_index.get.await_args_list
        lightrag.apipeline_enqueue_documents.assert_not_awaited()
        lightrag.apipeline_process_enqueue_documents.assert_not_awaited()

    async def test_recovered_processed_incomplete_metadata_failure_stays_uncertain(
        self, test_config: DlightragConfig
    ) -> None:
        from dlightrag.engine.rag.corpus.ingestion.errors import RetryOutcomeUncertainError

        service = _service(test_config)
        service._initialized = True
        service._metadata_index = AsyncMock()
        _serve_metadata(service._metadata_index, RuntimeError("metadata temporarily down"))
        service._lightrag_stores = AsyncMock()
        service._lightrag_stores.get_full_doc_statuses.return_value = {
            "doc-committed": SimpleNamespace(status="processed", file_path="report.pdf")
        }
        outcomes: list[tuple[str, str]] = []

        async def outcome(doc_id: str, state: str, _summary: dict[str, Any]) -> None:
            outcomes.append((doc_id, state))

        with pytest.raises(RetryOutcomeUncertainError, match="metadata read failed"):
            await service.aretry_failed_docs(
                cohort_doc_ids=("doc-committed",), outcome_callback=outcome
            )

        assert outcomes == []

    async def test_recovered_processed_invalid_source_locator_fails(
        self, test_config: DlightragConfig
    ) -> None:
        """Waiting cannot make an invalid source locator valid."""
        service = _service(test_config)
        service._initialized = True
        service._metadata_index = AsyncMock()
        _serve_metadata(
            service._metadata_index,
            {
                "doc-committed": {
                    "filename": "report.pdf",
                    "source_uri": "bynder://asset/committed",
                    "download_locator": "file:///outside/workspace/report.pdf",
                    "_dlightrag_finalization_complete": False,
                }
            },
        )
        service._lightrag_stores = AsyncMock()
        service._lightrag_stores.get_full_doc_statuses.return_value = {
            "doc-committed": SimpleNamespace(status="processed", file_path="report.pdf")
        }
        outcomes: list[tuple[str, str]] = []

        async def outcome(doc_id: str, state: str, _summary: dict[str, Any]) -> None:
            outcomes.append((doc_id, state))

        result = await service.aretry_failed_docs(
            cohort_doc_ids=("doc-committed",),
            outcome_callback=outcome,
        )

        assert outcomes == [("doc-committed", "failed")]
        assert result["failed_docs"] == [
            {"doc_id": "doc-committed", "reason": "source metadata invalid"}
        ]

    async def test_recovered_cohort_status_read_failure_is_typed_uncertainty(
        self, test_config: DlightragConfig
    ) -> None:
        from dlightrag.engine.rag.corpus.ingestion.errors import RetryOutcomeUncertainError

        service = _service(test_config)
        service._initialized = True
        service._lightrag_stores = AsyncMock()
        service._lightrag_stores.get_full_doc_statuses.side_effect = RuntimeError(
            "status temporarily down"
        )

        with pytest.raises(RetryOutcomeUncertainError, match="cohort status read failed"):
            await service.aretry_failed_docs(cohort_doc_ids=("doc-a",))

    async def test_recovered_cohort_partial_status_read_is_typed_uncertainty(
        self, test_config: DlightragConfig
    ) -> None:
        from dlightrag.engine.rag.corpus.ingestion.errors import RetryOutcomeUncertainError

        service = _service(test_config)
        service._initialized = True
        service._lightrag_stores = AsyncMock()
        service._lightrag_stores.get_full_doc_statuses.return_value = {}
        outcomes: list[tuple[str, str]] = []

        async def outcome(doc_id: str, state: str, _summary: dict[str, Any]) -> None:
            outcomes.append((doc_id, state))

        with pytest.raises(RetryOutcomeUncertainError, match="rows are incomplete"):
            await service.aretry_failed_docs(cohort_doc_ids=("doc-a",), outcome_callback=outcome)

        assert outcomes == []

    async def test_retry_freezes_initial_failed_cohort_before_rows_are_recreated(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        service._initialized = True
        scheduled = [
            {"doc_id": f"doc-{index}", "file_path": f"{index}.pdf", "error": "failed"}
            for index in range(200)
        ]

        async def dynamic_failed_pages() -> AsyncIterator[list[dict[str, Any]]]:
            index = 0
            while index < len(scheduled) and index < 400:
                yield [scheduled[index]]
                index += 1

        service._iter_failed_doc_pages = dynamic_failed_pages  # type: ignore[method-assign]
        service._metadata_index = AsyncMock()
        _serve_metadata(
            service._metadata_index,
            lambda doc_id: {
                "filename": f"{doc_id}.pdf",
                "source_uri": f"bynder://asset/{doc_id}",
                "download_locator": f"https://cdn.example.com/{doc_id}.pdf",
            },
        )

        async def retry(
            _source_uri: str, download_locator: str, *_args: object, **_kwargs: object
        ) -> dict[str, object]:
            doc_id = download_locator.rsplit("/", 1)[-1].removesuffix(".pdf")
            scheduled.append({"doc_id": doc_id, "file_path": "recreated.pdf", "error": "again"})
            return {"doc_id": doc_id}

        service._lightrag = MagicMock()
        passes: list[int] = []
        replay = _replay_each(service, AsyncMock(side_effect=retry), passes=passes)

        result = await service.aretry_failed_docs()

        assert result["retried"] == 200
        assert result["succeeded"] == 200
        assert replay.await_count == 200
        # The cohort replays in bounded shared passes, reading metadata one
        # window at a time.
        assert passes == [64, 64, 64, 8]
        assert service._metadata_index.get_many.await_count == 4
        service._metadata_index.get.assert_not_awaited()

    async def test_retry_failed_doc_uses_metadata_locator_not_deleted_parser_path(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        deleted_parser_path = "/srv/dlightrag/inputs/finance/__remote_ingest__/url/batch/report.pdf"
        events: list[str] = []
        _set_failed_docs(
            service,
            [
                {
                    "doc_id": "doc-failed",
                    "file_path": deleted_parser_path,
                    "error": "parser failed",
                }
            ],
        )
        service._metadata_index = AsyncMock()

        def get_metadata(doc_id: str) -> dict[str, str]:
            assert doc_id == "doc-failed"
            events.append("metadata")
            return {
                "filename": "/private/reports/report.pdf",
                "source_uri": "bynder://asset/1",
                "download_locator": "https://cdn.example.com/assets/1.pdf",
            }

        _serve_metadata(service._metadata_index, get_metadata)
        service._lightrag = MagicMock()

        service._lightrag.adelete_by_doc_id = AsyncMock()

        async def retry_locator(
            source_uri: str,
            download_locator: str,
            filename: str,
            retry_metadata: dict[str, object],
            *,
            track_id: str | None = None,
        ) -> dict[str, str]:
            assert track_id is None
            assert events == ["metadata"]
            assert source_uri == "bynder://asset/1"
            assert download_locator == "https://cdn.example.com/assets/1.pdf"
            assert filename == "report.pdf"
            assert deleted_parser_path not in (source_uri, download_locator)
            assert retry_metadata == {}
            events.append("ingest")
            return {"doc_id": "doc-failed", "status": "success"}

        _replay_each(service, AsyncMock(side_effect=retry_locator))
        service.aingest = AsyncMock(side_effect=AssertionError("must not parse doc_status path"))

        result = await service.aretry_failed_docs()

        assert events == ["metadata", "ingest"]
        assert result["retried"] == 1
        assert result["succeeded"] == 1
        assert result["failed"] == 0

    async def test_retry_failed_doc_preserves_allowed_metadata_and_exact_identity(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        _set_failed_docs(
            service,
            [{"doc_id": "doc-same", "file_path": "report.pdf", "error": "parser failed"}],
        )
        service._metadata_index = AsyncMock()
        _serve_metadata(
            service._metadata_index,
            {
                "doc-same": {
                    "filename": "report.pdf",
                    "source_uri": "bynder://asset/1",
                    "download_locator": "https://cdn.example.com/assets/1.pdf",
                    "title": "Annual report",
                    "author": "Finance team",
                    "creation_date": "2026-01-02",
                    "custom_metadata": {"department": "finance"},
                    "workspace": "must-not-be-forwarded",
                }
            },
        )
        service._lightrag = MagicMock()

        async def retry_locator(
            source_uri: str,
            download_locator: str,
            filename: str,
            metadata: dict[str, object],
            *,
            track_id: str | None = None,
        ) -> dict[str, object]:
            assert track_id is None
            assert metadata == {
                "title": "Annual report",
                "author": "Finance team",
                "creation_date": "2026-01-02",
                "custom_metadata": {"department": "finance"},
            }
            return {"processed": 1, "errors": [], "results": [{"doc_id": "doc-same"}]}

        replay = _replay_each(service, AsyncMock(side_effect=retry_locator))

        result = await service.aretry_failed_docs()

        assert replay.await_count == 1, result
        assert result["succeeded"] == 1
        assert result["succeeded_docs"] == [
            {"doc_id": "doc-same", "file_path": "report.pdf", "replacement_count": 1}
        ]

    async def test_retry_enqueue_failure_leaves_hidden_finalization_tombstone(
        self, test_config: DlightragConfig, tmp_path: Path
    ) -> None:
        from lightrag.utils import compute_mdhash_id
        from lightrag.utils_pipeline import normalize_document_file_path

        from dlightrag.engine.rag.corpus.ingestion.errors import RetryOutcomeUncertainError

        service = _service(test_config)
        source = service._workspace_input_root() / "report.pdf"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"%PDF-1.4")
        original_doc_id = compute_mdhash_id(normalize_document_file_path(source), prefix="doc-")
        original_status = {
            "status": "failed",
            "chunks_list": [],
            "content_hash": None,
            "content_summary": "parser failed",
            "error_msg": "parser failed",
        }
        original_metadata = {
            "filename": "report.pdf",
            "source_uri": "local://default/report.pdf",
            "download_locator": str(source),
        }
        statuses = {original_doc_id: dict(original_status)}
        full_docs = {original_doc_id: {"sidecar_location": None}}
        metadata_records: dict[str, dict[str, object]] = {original_doc_id: dict(original_metadata)}

        stores = AsyncMock()
        stores.get_doc_status.side_effect = lambda doc_id: statuses.get(doc_id)
        stores.get_full_doc.side_effect = lambda doc_id: full_docs.get(doc_id)

        async def upsert_status(rows: dict[str, dict[str, object]]) -> None:
            statuses.update({doc_id: dict(row) for doc_id, row in rows.items()})

        stores.doc_status = MagicMock()
        stores.doc_status.upsert = AsyncMock(side_effect=upsert_status)

        metadata_index = AsyncMock()
        _serve_metadata(metadata_index, metadata_records)

        async def upsert_metadata(doc_id: str, record: dict[str, object]) -> None:
            metadata_records[doc_id] = dict(record)

        async def delete_metadata(doc_id: str) -> None:
            metadata_records.pop(doc_id, None)

        metadata_index.upsert.side_effect = upsert_metadata
        metadata_index.delete.side_effect = delete_metadata

        lightrag = MagicMock()

        async def delete_document(doc_id: str, *, delete_llm_cache: bool) -> SimpleNamespace:
            assert delete_llm_cache is True
            statuses.pop(doc_id, None)
            full_docs.pop(doc_id, None)
            return SimpleNamespace(status="success")

        lightrag.adelete_by_doc_id = AsyncMock(side_effect=delete_document)
        lightrag.apipeline_enqueue_documents = AsyncMock(side_effect=RuntimeError("enqueue failed"))
        lightrag.apipeline_process_enqueue_documents = AsyncMock()

        service._initialized = True
        service._lightrag = lightrag
        service._lightrag_stores = stores
        service._metadata_index = metadata_index
        document_embedder = AsyncMock()
        document_embedder.image_enabled = False
        document_embedder.dimension = EmbeddingSettings().dim
        service._ingestion_engine = UnifiedIngestionEngine(
            lightrag=lightrag,
            stores=stores,
            metadata_index=metadata_index,
            document_embedder=document_embedder,
            workspace=test_config.deployment.workspace,
            input_root=service._workspace_input_root(),
            parser_rules=test_config.corpus.parser_rules,
            chunk_options=dict(test_config.corpus.parser.chunk_options),
            telemetry=NOOP_TELEMETRY,
        )
        _set_failed_docs(
            service,
            [
                {
                    "doc_id": original_doc_id,
                    "file_path": "report.pdf",
                    "error": "parser failed",
                }
            ],
        )

        with pytest.raises(RetryOutcomeUncertainError):
            await service.aretry_failed_docs()

        assert original_doc_id not in statuses
        assert {
            key: metadata_records[original_doc_id][key] for key in original_metadata
        } == original_metadata
        assert metadata_records[original_doc_id]["_dlightrag_finalization_complete"] is False
        lightrag.adelete_by_doc_id.assert_awaited_once_with(original_doc_id, delete_llm_cache=True)

    async def test_remote_retry_reuses_original_parser_identity_and_metadata(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        service._initialized = True
        service._ingestion_engine = MagicMock()
        service._metadata_index = AsyncMock()
        primary_locator = "https://cdn.example.com/assets/1"
        retained_locator = str(
            retained_remote_source_path(
                input_root=service._workspace_input_root(),
                source_type="url",
                source_uri="bynder://asset/1",
                key="report.pdf",
            )
        )
        service._metadata_index.find_by_download_locator.side_effect = lambda locator: (
            ["doc-new"]
            if locator == primary_locator
            else ["doc-old"]
            if locator == retained_locator
            else []
        )
        seen_items: list[PreparedIngestFile] = []

        async def ingest(items: list[PreparedIngestFile], **_: object) -> dict[str, object]:
            seen_items.extend(items)
            return {"processed": 1, "errors": [], "results": [{"doc_id": "doc-new"}]}

        service._ingestion_engine.aingest_files = AsyncMock(side_effect=ingest)
        source = MagicMock()

        async def iter_documents(prefix: str | None = None):
            assert prefix is None
            yield SourceDocument(
                key="report.pdf",
                source_uri="bynder://asset/1",
                download_uri="https://cdn.example.com/assets/1",
                display_filename="report.pdf",
            )

        source.aiter_documents = iter_documents
        source.source_uri_for_key = lambda _key: "bynder://asset/1"
        source.download_uri_for_key = lambda _key: "https://cdn.example.com/assets/1"
        source.amaterialize_document = AsyncMock(
            side_effect=lambda _document, destination: destination.write_bytes(b"%PDF-1.4")
        )
        source.aclose = AsyncMock()

        with patch("dlightrag.engine.rag.corpus.sources.url.URLDataSource", return_value=source):
            result = await service._aingest_download_locator(  # type: ignore[attr-defined]
                "bynder://asset/1",
                "https://cdn.example.com/assets/1",
                "report.pdf",
            )

        assert result["doc_id"] == "doc-new"
        assert len(seen_items) == 1
        item = seen_items[0]
        expected_parser_path = remote_parser_input_path(
            input_root=service._workspace_input_root(),  # type: ignore[attr-defined]
            source_uri="bynder://asset/1",
            key="report.pdf",
        )
        assert item.parser_path == expected_parser_path
        assert item.display_filename == "report.pdf"
        assert item.source_uri == "bynder://asset/1"
        assert item.download_locator == "https://cdn.example.com/assets/1"
        assert item.replacement_doc_ids == ("doc-new", "doc-old")
        assert item.replacement_ownership == (
            ("doc-new", primary_locator, "bynder://asset/1"),
            ("doc-old", retained_locator, "bynder://asset/1"),
        )

    @pytest.mark.parametrize(
        "metadata",
        [
            None,
            {"download_locator": "https://cdn.example.com/assets/1.pdf"},
            {"source_uri": "bynder://asset/1"},
            {
                "source_uri": "bynder://asset/1",
                "download_locator": "https://cdn.example.com/assets/1.pdf",
            },
        ],
    )
    async def test_retry_failed_doc_requires_complete_metadata_contract(
        self,
        test_config: DlightragConfig,
        metadata: dict[str, str] | None,
    ) -> None:
        service = _service(test_config)
        _set_failed_docs(
            service,
            [
                {
                    "doc_id": "doc-failed",
                    "file_path": "https://legacy.example.com/report.pdf",
                    "error": "parser failed",
                }
            ],
        )
        service._metadata_index = AsyncMock()
        _serve_metadata(service._metadata_index, lambda _doc_id: metadata)
        service._lightrag = MagicMock()
        service._lightrag.adelete_by_doc_id = AsyncMock()
        replay = _replay_each(service, AsyncMock())
        service.aingest = AsyncMock()

        result = await service.aretry_failed_docs()

        assert result["failed"] == 1
        service._lightrag.adelete_by_doc_id.assert_not_awaited()
        replay.assert_not_awaited()
        service.aingest.assert_not_awaited()

    async def test_retry_failed_doc_rejects_non_raising_ingest_failure(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        _set_failed_docs(
            service,
            [
                {
                    "doc_id": "doc-failed",
                    "error": "parser failed",
                }
            ],
        )
        service._metadata_index = AsyncMock()
        _serve_metadata(
            service._metadata_index,
            lambda _doc_id: {
                "filename": "report.pdf",
                "source_uri": "bynder://asset/1",
                "download_locator": "https://cdn.example.com/assets/1.pdf",
            },
        )
        service._lightrag = MagicMock()
        service._lightrag.adelete_by_doc_id = AsyncMock()
        _replay_each(
            service,
            AsyncMock(
                return_value={
                    "processed": 0,
                    "errors": ["report.pdf: the source could not be downloaded"],
                    "results": [],
                }
            ),
        )

        result = await service.aretry_failed_docs()

        assert result["retried"] == 1
        assert result["succeeded"] == 0
        assert result["failed"] == 1
        assert result["failed_docs"] == [
            {"doc_id": "doc-failed", "reason": "retry ingestion failed"}
        ]
        service._lightrag.adelete_by_doc_id.assert_not_awaited()
        service._metadata_index.delete.assert_not_awaited()

    async def test_retry_failed_doc_hides_metadata_load_exception(
        self, test_config: DlightragConfig, caplog: pytest.LogCaptureFixture
    ) -> None:
        service = _service(test_config)
        _set_failed_docs(
            service,
            [
                {
                    "doc_id": "doc-failed",
                    "error": "parser failed",
                }
            ],
        )
        service._metadata_index = AsyncMock()
        _serve_metadata(
            service._metadata_index,
            RuntimeError("database failed for https://private?token=secret"),
        )
        service._lightrag = MagicMock()
        service._lightrag.adelete_by_doc_id = AsyncMock()

        result = await service.aretry_failed_docs()

        assert result["failed_docs"] == [
            {"doc_id": "doc-failed", "reason": "source metadata unavailable"}
        ]
        service._lightrag.adelete_by_doc_id.assert_not_awaited()
        assert "token=secret" not in caplog.text

    async def test_retry_failed_doc_preserves_original_when_ingest_raises(
        self, test_config: DlightragConfig, caplog: pytest.LogCaptureFixture
    ) -> None:
        service = _service(test_config)
        _set_failed_docs(
            service,
            [
                {
                    "doc_id": "doc-failed",
                    "file_path": "/deleted/__remote_ingest__/report.pdf",
                    "error": "parser failed",
                }
            ],
        )
        service._metadata_index = AsyncMock()
        _serve_metadata(
            service._metadata_index,
            lambda _doc_id: {
                "filename": "report.pdf",
                "source_uri": "bynder://asset/1",
                "download_locator": "https://cdn.example.com/assets/1.pdf",
            },
        )
        service._lightrag = MagicMock()
        service._lightrag.adelete_by_doc_id = AsyncMock()
        service._lightrag_stores = AsyncMock()
        service._lightrag_stores.get_doc_status.return_value = {"status": "failed"}
        _replay_each(
            service,
            AsyncMock(
                side_effect=RuntimeError(
                    "download failed for https://signed.example.com/report?token=secret"
                )
            ),
        )

        result = await service.aretry_failed_docs()

        assert result["failed_docs"] == [
            {
                "doc_id": "doc-failed",
                "file_path": "/deleted/__remote_ingest__/report.pdf",
                "reason": "retry ingestion failed",
            }
        ]
        service._lightrag.adelete_by_doc_id.assert_not_awaited()
        service._metadata_index.delete.assert_not_awaited()
        assert "token=secret" not in caplog.text

    async def test_retry_failed_doc_requires_returned_document_id(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        _set_failed_docs(
            service,
            [
                {
                    "doc_id": "doc-failed",
                    "error": "parser failed",
                }
            ],
        )
        service._metadata_index = AsyncMock()
        _serve_metadata(
            service._metadata_index,
            lambda _doc_id: {
                "filename": "report.pdf",
                "source_uri": "bynder://asset/1",
                "download_locator": "https://cdn.example.com/assets/1.pdf",
            },
        )
        service._lightrag = MagicMock()
        service._lightrag.adelete_by_doc_id = AsyncMock()
        service._lightrag_stores = AsyncMock()
        service._lightrag_stores.get_doc_status.return_value = {"status": "failed"}
        _replay_each(
            service,
            AsyncMock(return_value={"processed": 1, "errors": [], "results": []}),
        )

        result = await service.aretry_failed_docs()

        assert result["succeeded"] == 0
        assert result["failed"] == 1
        service._lightrag.adelete_by_doc_id.assert_not_awaited()
        service._metadata_index.delete.assert_not_awaited()

    async def test_retry_failed_doc_never_deletes_a_reported_mismatched_document_id(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        _set_failed_docs(service, [{"doc_id": "doc-old", "error": "parser failed"}])
        service._metadata_index = AsyncMock()
        _serve_metadata(
            service._metadata_index,
            lambda _doc_id: {
                "filename": "report.pdf",
                "source_uri": "bynder://asset/1",
                "download_locator": "s3://documents/assets/1.pdf",
            },
        )
        service._lightrag = MagicMock()
        service._lightrag.adelete_by_doc_id = AsyncMock(
            return_value=SimpleNamespace(status="success")
        )
        service._lightrag_stores = AsyncMock()
        service._lightrag_stores.get_doc_status.return_value = {"status": "failed"}
        _replay_each(
            service,
            AsyncMock(
                return_value={
                    "processed": 1,
                    "errors": [],
                    "results": [{"doc_id": "doc-new", "chunks": ["not-persisted"]}],
                }
            ),
        )

        result = await service.aretry_failed_docs()

        assert result["succeeded"] == 0
        assert result["failed"] == 1
        service._lightrag.adelete_by_doc_id.assert_not_awaited()
        service._metadata_index.delete.assert_not_awaited()

    async def test_retry_identity_mismatch_overrides_processed_reconciliation(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        _set_failed_docs(
            service,
            [{"doc_id": "doc-expected", "file_path": "report.pdf", "error": "parser failed"}],
        )
        source_contract = {
            "filename": "report.pdf",
            "source_uri": "bynder://asset/expected",
            "download_locator": "s3://documents/assets/expected.pdf",
        }
        service._metadata_index = AsyncMock()
        _serve_metadata(service._metadata_index, lambda _doc_id: source_contract)
        processed_row = {
            "status": "processed",
            "file_path": "/inputs/default/report.pdf",
            "chunks_list": ["chunk-expected"],
            "chunks_count": 1,
            "content_hash": "sha256:expected",
            "content_summary": "committed",
            "error_msg": None,
        }
        service._lightrag_stores = AsyncMock()
        service._lightrag_stores.get_doc_status.return_value = processed_row
        service._lightrag = MagicMock()
        service._lightrag.adelete_by_doc_id = AsyncMock()
        _replay_each(
            service,
            AsyncMock(
                return_value={
                    "processed": 1,
                    "errors": [],
                    "results": [{"doc_id": "doc-unrelated"}],
                }
            ),
        )
        outcomes: list[tuple[str, str]] = []

        async def outcome(doc_id: str, state: str, _summary: dict[str, Any]) -> None:
            outcomes.append((doc_id, state))

        result = await service.aretry_failed_docs(outcome_callback=outcome)

        assert result["succeeded"] == 0
        assert result["failed"] == 1
        assert outcomes == [("doc-expected", "failed")]
        service._lightrag_stores.doc_status.upsert.assert_not_awaited()
        service._lightrag.adelete_by_doc_id.assert_not_awaited()
        service._metadata_index.delete.assert_not_awaited()
        service._metadata_index.upsert.assert_not_awaited()

    async def test_retry_rejects_extra_ids_without_deleting_unrelated_documents(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        _set_failed_docs(service, [{"doc_id": "doc-same", "error": "parser failed"}])
        service._metadata_index = AsyncMock()
        _serve_metadata(
            service._metadata_index,
            lambda _doc_id: {
                "filename": "report.pdf",
                "source_uri": "bynder://asset/1",
                "download_locator": "s3://documents/assets/1.pdf",
            },
        )
        service._lightrag = MagicMock()
        service._lightrag.adelete_by_doc_id = AsyncMock(
            return_value=SimpleNamespace(status="success")
        )
        service._lightrag_stores = AsyncMock()
        service._lightrag_stores.get_doc_status.return_value = {"status": "failed"}
        _replay_each(
            service,
            AsyncMock(
                return_value={
                    "doc_id": "doc-same",
                    "processed": 1,
                    "results": [{"doc_id": "doc-extra"}],
                }
            ),
        )

        result = await service.aretry_failed_docs()

        assert result["succeeded"] == 0
        assert result["failed"] == 1
        service._lightrag.adelete_by_doc_id.assert_not_awaited()
        service._metadata_index.delete.assert_not_awaited()

    async def test_retry_failed_doc_keeps_old_metadata_for_same_single_doc_id(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        _set_failed_docs(
            service,
            [
                {
                    "doc_id": "doc-same",
                    "file_path": "/inputs/default/report.pdf",
                    "error": "parser failed",
                }
            ],
        )
        service._metadata_index = AsyncMock()
        _serve_metadata(
            service._metadata_index,
            lambda _doc_id: {
                "filename": "report.pdf",
                "source_uri": "local://default/report.pdf",
                "download_locator": "/inputs/default/report.pdf",
            },
        )
        service._lightrag = MagicMock()
        service._lightrag.adelete_by_doc_id = AsyncMock()
        service._validate_retry_source_contract = MagicMock(  # type: ignore[method-assign]
            return_value=("local", {"path": "/inputs/default/report.pdf"})
        )
        _replay_each(
            service,
            AsyncMock(return_value={"doc_id": "doc-same", "source_kind": "document"}),
        )

        result = await service.aretry_failed_docs()

        assert result["succeeded"] == 1
        service._lightrag.adelete_by_doc_id.assert_not_awaited()
        service._metadata_index.delete.assert_not_awaited()

    @pytest.mark.parametrize(
        ("download_locator", "source_type", "source_class_path"),
        [
            (
                "https://cdn.example.com/assets/1.pdf",
                "url",
                "dlightrag.engine.rag.corpus.sources.url.URLDataSource",
            ),
            (
                "s3://documents/assets/1.pdf",
                "s3",
                "dlightrag.engine.rag.corpus.sources.aws_s3.S3DataSource",
            ),
            (
                "azure://documents/assets/1.pdf",
                "azure_blob",
                "dlightrag.engine.rag.corpus.sources.azure_blob.AzureBlobDataSource",
            ),
        ],
    )
    async def test_download_locator_dispatch_preserves_remote_source_identity(
        self,
        test_config: DlightragConfig,
        download_locator: str,
        source_type: str,
        source_class_path: str,
    ) -> None:
        service = _service(test_config)
        service._initialized = True
        service._metadata_index = AsyncMock()
        retained_locator = str(
            retained_remote_source_path(
                input_root=service._workspace_input_root(),
                source_type=source_type,
                source_uri="bynder://asset/1",
                key="report.pdf",
            )
        )
        service._metadata_index.find_by_download_locator.side_effect = lambda locator: (
            ["doc-candidate"]
            if locator == download_locator
            else ["doc-old"]
            if locator == retained_locator
            else []
        )
        service._ingestion_engine = AsyncMock()
        service._ingestion_engine.aingest_files.return_value = {
            "processed": 1,
            "errors": [],
            "results": [{"status": "success"}],
        }
        content = b"%PDF-1.4 remote dispatch"
        source = MagicMock()
        # The URL adapter keys its document by file name, not by URL.
        url_keyed = SourceDocument(
            key="report.pdf", source_uri="bynder://asset/1", display_filename="report.pdf"
        )

        async def keyed_documents(prefix: str | None = None) -> AsyncIterator[SourceDocument]:
            yield url_keyed

        source.aiter_documents = keyed_documents
        source.amaterialize_document = AsyncMock(
            side_effect=lambda _document, destination: destination.write_bytes(content)
        )
        source.aclose = AsyncMock()

        with patch(source_class_path, return_value=source):
            result = await service._aingest_download_locator(  # type: ignore[attr-defined]
                "bynder://asset/1",
                download_locator,
                "report.pdf",
            )

        assert result == {"status": "success"}
        source.amaterialize_document.assert_awaited_once()
        materialized = source.amaterialize_document.await_args.args[0]
        if source_type == "url":
            assert materialized is url_keyed
        else:
            assert materialized.key == "assets/1.pdf"
        source.aclose.assert_awaited_once()
        assert service._ingestion_engine.aingest_files.await_count == 1
        call = service._ingestion_engine.aingest_files.await_args
        assert call.kwargs["replace"] is False
        assert len(call.args[0]) == 1
        item = call.args[0][0]
        assert isinstance(item, PreparedIngestFile)
        assert item.download_locator == download_locator
        assert item.source_uri == "bynder://asset/1"
        assert item.display_filename == "report.pdf"
        assert item.replacement_doc_ids == ("doc-candidate", "doc-old")
        assert item.replacement_ownership == (
            ("doc-candidate", download_locator, "bynder://asset/1"),
            ("doc-old", retained_locator, "bynder://asset/1"),
        )
        expected_parser_path = (
            service._workspace_input_root()
            / remote_parser_input_path(
                input_root=Path(), source_uri="bynder://asset/1", key="report.pdf"
            ).name
        )
        assert item.parser_path == expected_parser_path
        # The transient parser source is removed after the engine settles it.
        assert not expected_parser_path.exists()

    async def test_remote_retry_materialization_failure_removes_partial_parser_source(
        self, test_config: DlightragConfig
    ) -> None:
        from dlightrag.engine.rag.workspace.workspace_rag import _RetrySourceUnavailableError

        service = _service(test_config)
        service._initialized = True
        service._metadata_index = AsyncMock()
        service._metadata_index.find_by_download_locator.return_value = []
        service._ingestion_engine = AsyncMock()
        parser_path = (
            service._workspace_input_root()
            / remote_parser_input_path(
                input_root=Path(), source_uri="bynder://asset/1", key="report.pdf"
            ).name
        )
        # An earlier attempt was interrupted after LightRAG archived its copy.
        archived = parser_path.parent / PARSED_DIR_NAME / parser_path.name
        archived.parent.mkdir(parents=True)
        archived.write_bytes(b"%PDF-stale")
        source = MagicMock()

        async def keyed_documents(prefix: str | None = None) -> AsyncIterator[SourceDocument]:
            yield SourceDocument(key="report.pdf", display_filename="report.pdf")

        source.aiter_documents = keyed_documents

        async def fail_after_partial_write(_document: object, destination: Path) -> None:
            destination.write_bytes(b"partial")
            raise RuntimeError("download interrupted")

        source.amaterialize_document = AsyncMock(side_effect=fail_after_partial_write)
        source.aclose = AsyncMock()

        with (
            patch(
                "dlightrag.engine.rag.corpus.sources.url.URLDataSource",
                return_value=source,
            ),
            pytest.raises(_RetrySourceUnavailableError) as raised,
        ):
            await service._aingest_download_locator(  # type: ignore[attr-defined]
                "bynder://asset/1",
                "https://cdn.example.com/assets/1.pdf",
                "report.pdf",
            )

        assert raised.value.reason == "the source could not be downloaded"
        assert isinstance(raised.value.__cause__, RuntimeError)
        assert not parser_path.exists()
        assert not archived.exists()
        source.aclose.assert_awaited_once()
        service._ingestion_engine.aingest_files.assert_not_awaited()

    async def test_download_locator_dispatch_preserves_local_source_identity(
        self, test_config: DlightragConfig, tmp_path: Path
    ) -> None:
        service = _service(test_config)
        source = service._workspace_input_root() / "report.pdf"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"%PDF-1.4")
        service._metadata_index = AsyncMock()
        service._metadata_index.find_by_download_locator.return_value = [
            "doc-candidate",
            "doc-old",
        ]
        service._ingestion_engine = AsyncMock()
        service._ingestion_engine.aingest_files.return_value = {
            "processed": 1,
            "errors": [],
            "results": [{"status": "success"}],
        }

        result = await service._aingest_download_locator(  # type: ignore[attr-defined]
            "local://legacy/abcdef/report.pdf",
            str(source),
            "report.pdf",
        )

        assert result == {"status": "success"}
        service._ingestion_engine.aingest_files.assert_awaited_once()
        items = service._ingestion_engine.aingest_files.await_args.args[0]
        assert len(items) == 1
        item = items[0]
        assert item.source_uri == "local://legacy/abcdef/report.pdf"
        assert item.download_locator == str(source)
        assert item.display_filename == "report.pdf"
        assert item.parser_path == source
        assert item.parser_path.exists()
        assert item.replacement_doc_ids == ("doc-candidate", "doc-old")
        assert item.replacement_ownership == (
            ("doc-candidate", str(source), "local://legacy/abcdef/report.pdf"),
            ("doc-old", str(source), "local://legacy/abcdef/report.pdf"),
        )

    async def test_download_locator_dispatch_rejects_existing_file_outside_workspace(
        self, test_config: DlightragConfig, tmp_path: Path
    ) -> None:
        from dlightrag.engine.rag.workspace.workspace_rag import _RetrySourceUnavailableError

        service = _service(test_config)
        outside = tmp_path / "other-workspace" / "report.pdf"
        outside.parent.mkdir(parents=True)
        outside.write_bytes(b"%PDF-private")
        service._ingestion_engine = AsyncMock()

        with pytest.raises(_RetrySourceUnavailableError) as raised:
            await service._aingest_download_locator(  # type: ignore[attr-defined]
                "local://other/report.pdf",
                str(outside),
                "report.pdf",
            )

        assert raised.value.reason == "the source file is no longer available"
        assert isinstance(raised.value.__cause__, FileNotFoundError)
        service._ingestion_engine.aingest_files.assert_not_awaited()

    async def test_download_locator_dispatch_never_replays_lightrags_archive(
        self, test_config: DlightragConfig
    ) -> None:
        """LightRAG archives the copy it parsed, an image's with its page margin."""
        from dlightrag.engine.rag.workspace.workspace_rag import _RetrySourceUnavailableError

        service = _service(test_config)
        input_root = service._workspace_input_root()  # type: ignore[attr-defined]
        kept = input_root / "__local_sources__" / "plate.png"
        archived = input_root / "__parsed__" / kept.name
        archived.parent.mkdir(parents=True)
        archived.write_bytes(b"padded by the parser input")
        service._metadata_index = AsyncMock()
        service._metadata_index.find_by_download_locator.return_value = []
        service._ingestion_engine = AsyncMock()

        with pytest.raises(_RetrySourceUnavailableError) as raised:
            await service._aingest_download_locator(  # type: ignore[attr-defined]
                "local://default/plate.png",
                str(kept),
                "plate.png",
            )

        assert raised.value.reason == "the source file is no longer available"
        service._ingestion_engine.aingest_files.assert_not_awaited()

    async def test_download_locator_dispatch_rejects_invalid_remote_locator(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        service.aingest = AsyncMock()

        with pytest.raises(ValueError, match="durable download_uri"):
            await service._aingest_download_locator(  # type: ignore[attr-defined]
                "bynder://asset/1",
                "https://cdn.example.com/assets/1.pdf?token=secret",
                "report.pdf",
            )

        service.aingest.assert_not_awaited()

    async def test_download_locator_dispatch_fails_closed_on_owner_lookup_error(
        self, test_config: DlightragConfig
    ) -> None:
        from dlightrag.engine.rag.corpus.ingestion.errors import RetryOutcomeUncertainError

        service = _service(test_config)
        service._metadata_index = AsyncMock()
        service._metadata_index.find_by_download_locator.side_effect = RuntimeError(
            "metadata unavailable"
        )
        service.aingest = AsyncMock()

        with pytest.raises(RetryOutcomeUncertainError, match="ownership lookup failed"):
            await service._aingest_download_locator(  # type: ignore[attr-defined]
                "bynder://asset/1",
                "https://cdn.example.com/assets/1.pdf",
                "report.pdf",
            )

        service.aingest.assert_not_awaited()

    async def test_adelete_files_dry_run_reports_matches_without_mutating(
        self, test_config: DlightragConfig
    ) -> None:
        service = _service(test_config)
        service._initialized = True
        service._lightrag = MagicMock()
        service._lightrag.adelete_by_doc_id = AsyncMock()
        service._lightrag.doc_status = MagicMock()
        service._lightrag.doc_status.get_doc_by_file_path = AsyncMock(return_value=None)
        service._lightrag.doc_status.get_docs_by_status = AsyncMock(
            return_value={"d1": MagicMock(file_path="/tmp/a.pdf")}
        )
        service._metadata_index = MagicMock()
        service._metadata_index.find_by_download_locator = AsyncMock(return_value=[])
        service._metadata_index.find_by_filename = AsyncMock(return_value=[])
        service._metadata_index.delete = AsyncMock()
        service._doc_status_lookup = MagicMock()
        service._doc_status_lookup.resolve_deletion_matches = AsyncMock(
            return_value=(SimpleNamespace(doc_id="d1", file_path="/tmp/a.pdf"),)
        )

        results = await service.adelete_files(filenames=["a.pdf"], dry_run=True)

        assert results == [
            {
                "identifier": "a.pdf",
                "status": "would_delete",
                "dry_run": True,
                "docs_deleted": 0,
                "errors": [],
                "matched_doc_ids": ["d1"],
                "matched_file_paths": ["/tmp/a.pdf"],
                "sources_used": ["doc_status"],
            }
        ]
        service._lightrag.adelete_by_doc_id.assert_not_awaited()
        service._metadata_index.delete.assert_not_awaited()

    async def test_adelete_files_unified_not_found(self, test_config: DlightragConfig) -> None:
        """Deletion returns not_found when doc is not in doc_status or metadata."""
        service = _service(test_config)
        service._initialized = True
        service._lightrag = MagicMock()
        service._lightrag.doc_status = MagicMock()
        service._lightrag.doc_status.get_doc_by_file_path = AsyncMock(return_value=None)
        service._lightrag.doc_status.get_docs_by_status = AsyncMock(return_value={})

        results = await service.adelete_files(filenames=["nonexistent.pdf"])

        assert results[0]["status"] == "not_found"

    async def test_adelete_files_removes_sources_off_the_event_loop(
        self, test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import threading

        from dlightrag.engine.rag.corpus.ingestion import cleanup
        from dlightrag.engine.rag.corpus.ingestion.cleanup import DeletionContext

        service = _service(test_config)
        service._initialized = True
        service._lightrag = MagicMock()
        context = DeletionContext(
            identifier="report.pdf", doc_ids={"doc-1"}, file_paths={"report.pdf"}
        )
        monkeypatch.setattr(cleanup, "collect_deletion_context", AsyncMock(return_value=context))
        monkeypatch.setattr(
            cleanup,
            "cascade_delete",
            AsyncMock(
                return_value={
                    "docs_deleted": 1,
                    "errors": [],
                    "outcomes": [{"doc_id": "doc-1", "status": "deleted"}],
                }
            ),
        )
        threads: list[threading.Thread] = []

        def remove(file_paths: set[str], input_dir: str) -> int:
            threads.append(threading.current_thread())
            return len(file_paths)

        monkeypatch.setattr(cleanup, "remove_deleted_files", remove)

        results = await service.adelete_files(filenames=["report.pdf"])

        assert results[0]["status"] == "deleted"
        assert results[0]["files_removed"] == 1
        assert threads and threads[0] is not threading.current_thread()


async def test_retry_status_read_error_stays_uncertain_then_recovers_processed(
    test_config: DlightragConfig,
) -> None:
    from dlightrag.engine.rag.corpus.ingestion.errors import RetryOutcomeUncertainError

    service = _service(test_config)
    _set_failed_docs(service, [{"doc_id": "doc-a", "file_path": "a.pdf"}])
    service._metadata_index = AsyncMock()
    _serve_metadata(
        service._metadata_index,
        lambda _doc_id: {
            "filename": "a.pdf",
            "source_uri": "bynder://asset/a",
            "download_locator": "https://cdn.example.com/a.pdf",
        },
    )
    _replay_each(
        service,
        AsyncMock(
            side_effect=[
                RuntimeError("late finalization"),
                {"processed": 1, "doc_id": "doc-a"},
            ]
        ),
    )
    stores = AsyncMock()
    stores.get_doc_status.side_effect = RuntimeError("status database unavailable")
    stores.get_full_doc_statuses.return_value = {
        "doc-a": SimpleNamespace(status="processed", file_path="a.pdf")
    }
    service._lightrag_stores = stores
    outcomes: list[tuple[str, str]] = []

    async def outcome(doc_id: str, state: str, _summary: dict[str, Any]) -> None:
        outcomes.append((doc_id, state))

    with pytest.raises(RetryOutcomeUncertainError):
        await service.aretry_failed_docs(outcome_callback=outcome)
    assert outcomes == []

    result = await service.aretry_failed_docs(cohort_doc_ids=("doc-a",), outcome_callback=outcome)
    assert result["succeeded"] == 1
    assert result["failed"] == 0
    assert outcomes == [("doc-a", "succeeded")]


async def test_retry_identity_mismatch_records_failed_without_status_write(
    test_config: DlightragConfig,
) -> None:
    service = _service(test_config)
    _set_failed_docs(service, [{"doc_id": "doc-a", "file_path": "a.pdf"}])
    service._metadata_index = AsyncMock()
    _serve_metadata(
        service._metadata_index,
        lambda _doc_id: {
            "filename": "a.pdf",
            "source_uri": "bynder://asset/a",
            "download_locator": "https://cdn.example.com/a.pdf",
        },
    )
    _replay_each(
        service,
        AsyncMock(return_value={"processed": 1, "doc_id": "doc-other"}),
    )
    service._lightrag_stores = AsyncMock()
    service._lightrag_stores.get_doc_status.return_value = {
        "status": "processed",
        "chunks_list": ["chunk"],
    }
    service._lightrag_stores.doc_status.upsert.side_effect = RuntimeError("store down")
    outcomes: list[tuple[str, str]] = []

    async def outcome(doc_id: str, state: str, _summary: dict[str, Any]) -> None:
        outcomes.append((doc_id, state))

    result = await service.aretry_failed_docs(outcome_callback=outcome)

    assert result["failed"] == 1
    assert outcomes == [("doc-a", "failed")]
    service._lightrag_stores.doc_status.upsert.assert_not_awaited()


async def test_retryable_cohort_snapshot_reads_finalization_once_per_page(
    test_config: DlightragConfig,
) -> None:
    service = _service(test_config)
    service._initialized = True
    pages = [
        {"doc-f1": object(), "doc-p1": object(), "doc-p2": object()},
        {"doc-p3": object()},
    ]
    statuses = {
        "doc-f1": SimpleNamespace(status="failed"),
        "doc-p1": SimpleNamespace(status="processed"),
        "doc-p2": SimpleNamespace(status="processed"),
        "doc-p3": SimpleNamespace(status="processed"),
    }

    async def status_pages(*_args: Any) -> AsyncIterator[dict[str, object]]:
        for page in pages:
            yield page

    stores = MagicMock()
    stores.iter_doc_status_pages = status_pages
    stores.get_full_doc_statuses = AsyncMock(
        side_effect=lambda doc_ids: {doc_id: statuses[doc_id] for doc_id in doc_ids}
    )
    service._lightrag_stores = stores
    service._metadata_index = AsyncMock()
    service._metadata_index.visible_subset.side_effect = lambda doc_ids: frozenset(
        doc_id for doc_id in doc_ids if doc_id in {"doc-p1", "doc-p3"}
    )

    cohort = await service.aretryable_document_ids()

    assert cohort == ("doc-f1", "doc-p2")
    assert service._metadata_index.visible_subset.await_args_list == [
        call(["doc-p1", "doc-p2"]),
        call(["doc-p3"]),
    ]
    service._metadata_index.get.assert_not_awaited()


def _local_retry_service(
    test_config: DlightragConfig,
    names: Sequence[str],
    *,
    locators: Mapping[str, str] | None = None,
    statuses: Mapping[str, str] | None = None,
) -> tuple[WorkspaceRag, dict[str, dict[str, Any]], dict[str, str]]:
    """Build a writer whose FAILED cohort replays local files through a fake engine.

    Returns the service, its live metadata rows, and the parser file name -> doc id map.
    """
    service = _service(test_config)
    root = service._workspace_input_root()
    root.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, dict[str, Any]] = {}
    doc_by_file: dict[str, str] = {}
    for name in names:
        doc_id = f"doc-{name}"
        source = root / f"{name}.pdf"
        source.write_bytes(b"%PDF-1.4")
        locator = (locators or {}).get(name, str(source))
        metadata[doc_id] = {
            "filename": Path(locator).name,
            "source_uri": f"local://default/{Path(locator).name}",
            "download_locator": locator,
        }
        doc_by_file[Path(locator).name] = doc_id
    _set_failed_docs(
        service,
        [
            {
                "doc_id": f"doc-{name}",
                "file_path": f"{name}.pdf",
                **({"status": statuses[name]} if statuses and name in statuses else {}),
            }
            for name in names
        ],
    )
    service._metadata_index = AsyncMock()
    _serve_metadata(service._metadata_index, metadata)
    service._metadata_index.find_by_download_locator.side_effect = lambda locator: [
        doc_id for doc_id, row in metadata.items() if row.get("download_locator") == locator
    ]
    service._lightrag_stores = AsyncMock()
    service._lightrag_stores.get_doc_status.side_effect = lambda doc_id: {"status": "failed"}
    return service, metadata, doc_by_file


def _fake_engine(
    doc_by_file: Mapping[str, str],
    *,
    fail: Callable[[list[str]], Exception | None] = lambda _doc_ids: None,
    metadata: dict[str, dict[str, Any]] | None = None,
) -> tuple[SimpleNamespace, list[list[str]]]:
    """An ingestion engine that records each pass and retires replacement owners."""
    passes: list[list[str]] = []

    async def aingest_files(
        items: list[PreparedIngestFile], *, replace: bool, track_id: str | None = None
    ) -> dict[str, Any]:
        assert replace is False
        doc_ids = [doc_by_file[item.parser_path.name] for item in items]
        passes.append(doc_ids)
        if (error := fail(doc_ids)) is not None:
            raise error
        for item, doc_id in zip(items, doc_ids, strict=True):
            for owner in item.replacement_doc_ids:
                if owner != doc_id and metadata is not None:
                    metadata.pop(owner, None)
        return {
            "processed": len(doc_ids),
            "errors": [],
            "results": [{"doc_id": doc_id} for doc_id in doc_ids],
        }

    return SimpleNamespace(aingest_files=aingest_files), passes


async def test_retry_details_keep_the_cohort_leaders_whatever_order_outcomes_settle(
    test_config: DlightragConfig,
) -> None:
    from dlightrag.application.corpus_admin.mutations import _retry_outcomes

    service = _service(test_config)
    service._initialized = True
    finalized = [f"doc-done-{index}" for index in range(600)]
    # A resumed all-retryable cohort: the third document failed last time and
    # replays now, after preflight has already settled 600 finalized ones.
    cohort = (*finalized[:2], "doc-retry", *finalized[2:])
    statuses = {
        doc_id: SimpleNamespace(status="processed", file_path=f"{doc_id}.pdf")
        for doc_id in finalized
    }
    statuses["doc-retry"] = SimpleNamespace(status="failed", file_path="retry.pdf")
    stores = AsyncMock()
    stores.get_full_doc_statuses.side_effect = lambda doc_ids: {
        doc_id: statuses[doc_id] for doc_id in doc_ids
    }
    service._lightrag_stores = stores
    rows: dict[str, dict[str, object]] = {
        doc_id: {"_dlightrag_finalization_complete": True} for doc_id in finalized
    }
    rows["doc-retry"] = {
        "filename": "retry.pdf",
        "source_uri": "bynder://asset/retry",
        "download_locator": "https://cdn.example.com/retry.pdf",
    }
    service._metadata_index = AsyncMock()
    _serve_metadata(service._metadata_index, rows)
    _replay_each(service, AsyncMock(return_value={"processed": 1, "doc_id": "doc-retry"}))

    result = await service.aretry_failed_docs(cohort_doc_ids=cohort)

    assert (result["succeeded"], result["failed"]) == (601, 0)
    assert result["details_truncated"] is True
    assert len(result["succeeded_docs"]) == 500
    assert [item["doc_id"] for item in result["succeeded_docs"][:3]] == list(cohort[:3])
    # The Application reads the leading documents' details: every one is ready.
    outcomes = _retry_outcomes(result, list(cohort))
    assert {item["status"] for item in outcomes} == {"ready"}


async def test_retry_replays_admitted_documents_in_one_shared_pass(
    test_config: DlightragConfig,
) -> None:
    service, _metadata, doc_by_file = _local_retry_service(test_config, ["a", "b", "c"])
    engine, passes = _fake_engine(doc_by_file)
    service._ingestion_engine = engine  # type: ignore[assignment]

    result = await service.aretry_failed_docs(track_id="track-1")

    assert result["succeeded"] == 3
    assert result["failed"] == 0
    assert passes == [["doc-a", "doc-b", "doc-c"]]
    index = cast(AsyncMock, service._metadata_index)
    index.get_many.assert_awaited_once_with(["doc-a", "doc-b", "doc-c"])
    index.get.assert_not_awaited()


async def test_failed_shared_pass_replays_each_document_alone(
    test_config: DlightragConfig,
) -> None:
    service, _metadata, doc_by_file = _local_retry_service(test_config, ["a", "b", "c"])

    def fail(doc_ids: list[str]) -> Exception | None:
        if len(doc_ids) > 1:
            return ValueError("one document poisons the shared pass")
        return RuntimeError("still broken") if doc_ids == ["doc-b"] else None

    engine, passes = _fake_engine(doc_by_file, fail=fail)
    service._ingestion_engine = engine  # type: ignore[assignment]
    outcomes: list[tuple[str, str]] = []

    async def outcome(doc_id: str, state: str, _summary: dict[str, Any]) -> None:
        outcomes.append((doc_id, state))

    result = await service.aretry_failed_docs(outcome_callback=outcome)

    assert passes == [["doc-a", "doc-b", "doc-c"], ["doc-a"], ["doc-b"], ["doc-c"]]
    assert outcomes == [("doc-a", "succeeded"), ("doc-b", "failed"), ("doc-c", "succeeded")]
    assert result["succeeded"] == 2
    assert result["failed"] == 1


async def test_a_parser_outage_ends_a_retry_without_replaying_documents_alone(
    test_config: DlightragConfig,
) -> None:
    """The others would meet the same outage; the Run resumes the cohort later."""
    from dlightrag.engine.dependencies import ParserUnavailableError

    service, _metadata, doc_by_file = _local_retry_service(test_config, ["a", "b", "c"])
    engine, passes = _fake_engine(doc_by_file, fail=lambda _doc_ids: ParserUnavailableError())
    service._ingestion_engine = engine  # type: ignore[assignment]

    with pytest.raises(ParserUnavailableError):
        await service.aretry_failed_docs()

    assert passes == [["doc-a", "doc-b", "doc-c"]]


async def test_retry_reads_a_document_after_the_replay_that_may_retire_it(
    test_config: DlightragConfig,
) -> None:
    service, metadata, doc_by_file = _local_retry_service(test_config, ["a", "b"])
    shared = metadata["doc-a"]["download_locator"]
    # Both rows claim a's source, so replaying a retires b's row, exactly as a
    # one-at-a-time retry would observe before reading b.
    metadata["doc-b"] = {**metadata["doc-b"], "download_locator": shared}
    engine, passes = _fake_engine(doc_by_file, metadata=metadata)
    service._ingestion_engine = engine  # type: ignore[assignment]

    result = await service.aretry_failed_docs()

    assert passes == [["doc-a"]]
    assert result["succeeded_docs"] == [
        {"doc_id": "doc-a", "file_path": "a.pdf", "replacement_count": 1}
    ]
    assert result["failed_docs"] == [{"doc_id": "doc-b", "reason": "source metadata incomplete"}]
    cast(AsyncMock, service._metadata_index).get.assert_awaited_once_with("doc-b")


async def test_retry_rereads_every_document_a_settled_replay_may_have_retired(
    test_config: DlightragConfig,
) -> None:
    service, metadata, doc_by_file = _local_retry_service(test_config, ["a", "b", "c"])
    shared = metadata["doc-a"]["download_locator"]
    # All three rows claim a's source. Replaying a retires b and c; b settles
    # that replay before it is read, and c, no longer waiting on any pending
    # replay, must not trust the window read before a replayed either.
    for doc_id in ("doc-b", "doc-c"):
        metadata[doc_id] = {**metadata[doc_id], "download_locator": shared}
    engine, passes = _fake_engine(doc_by_file, metadata=metadata)
    service._ingestion_engine = engine  # type: ignore[assignment]

    result = await service.aretry_failed_docs()

    assert passes == [["doc-a"]]
    assert result["succeeded_docs"] == [
        {"doc_id": "doc-a", "file_path": "a.pdf", "replacement_count": 1}
    ]
    assert result["failed_docs"] == [
        {"doc_id": "doc-b", "reason": "source metadata incomplete"},
        {"doc_id": "doc-c", "reason": "source metadata incomplete"},
    ]
    assert cast(AsyncMock, service._metadata_index).get.await_args_list == [
        call("doc-b"),
        call("doc-c"),
    ]


async def test_remote_replays_sharing_a_retained_locator_never_share_a_pass(
    test_config: DlightragConfig,
) -> None:
    service = _service(test_config)
    service._initialized = True
    # Two rows fetched the same Bynder asset from different mirrors. Their own
    # locators differ, but ingestion retains both at one workspace path, so
    # either replay may retire whichever document owns that path.
    rows = {
        f"doc-{mirror}": {
            "filename": "report.pdf",
            "source_uri": "bynder://asset/report",
            "download_locator": f"https://{mirror}.example.com/report.pdf",
        }
        for mirror in ("cdn", "mirror")
    }
    _set_failed_docs(service, [{"doc_id": doc_id, "file_path": "report.pdf"} for doc_id in rows])
    service._metadata_index = AsyncMock()
    _serve_metadata(service._metadata_index, rows)
    doc_by_locator = {row["download_locator"]: doc_id for doc_id, row in rows.items()}

    async def replay(
        _source_uri: str, download_locator: str, *_args: Any, **_kwargs: Any
    ) -> dict[str, Any]:
        return {"processed": 1, "doc_id": doc_by_locator[download_locator]}

    passes: list[int] = []
    _replay_each(service, AsyncMock(side_effect=replay), passes=passes)

    result = await service.aretry_failed_docs()

    assert passes == [1, 1]
    assert (result["succeeded"], result["failed"]) == (2, 0)


async def test_uncertain_preflight_still_replays_documents_admitted_before_it(
    test_config: DlightragConfig,
) -> None:
    from dlightrag.engine.rag.corpus.ingestion.errors import RetryOutcomeUncertainError

    service, metadata, doc_by_file = _local_retry_service(
        test_config, ["a", "b"], statuses={"b": "processed"}
    )

    def row(doc_id: str) -> Any:
        if doc_id == "doc-b":
            # b's finalization marker cannot be read: its outcome is uncertain.
            raise RuntimeError("metadata temporarily down")
        return metadata.get(doc_id)

    _serve_metadata(service._metadata_index, row)
    engine, passes = _fake_engine(doc_by_file)
    service._ingestion_engine = engine  # type: ignore[assignment]
    outcomes: list[tuple[str, str]] = []

    async def outcome(doc_id: str, state: str, _summary: dict[str, Any]) -> None:
        outcomes.append((doc_id, state))

    with pytest.raises(RetryOutcomeUncertainError, match="metadata read failed"):
        await service.aretry_failed_docs(outcome_callback=outcome)

    assert passes == [["doc-a"]]
    assert outcomes == [("doc-a", "succeeded")]


async def test_an_uncertain_pass_drops_its_outcomes_and_the_same_cohort_converges(
    test_config: DlightragConfig,
) -> None:
    from dlightrag.engine.rag.corpus.ingestion.errors import RetryOutcomeUncertainError
    from dlightrag.engine.rag.retrieval.metadata_fields import INGEST_FINALIZATION_COMPLETE_FIELD

    service, metadata, doc_by_file = _local_retry_service(test_config, ["a", "b"])
    engine, passes = _fake_engine(
        doc_by_file,
        # The first pass commits both documents but cannot report it.
        fail=lambda _doc_ids: (
            RetryOutcomeUncertainError("pass outcome unknown") if len(passes) == 1 else None
        ),
    )
    service._ingestion_engine = engine  # type: ignore[assignment]
    outcomes: list[tuple[str, str]] = []

    async def outcome(doc_id: str, state: str, _summary: dict[str, Any]) -> None:
        outcomes.append((doc_id, state))

    with pytest.raises(RetryOutcomeUncertainError, match="pass outcome unknown"):
        await service.aretry_failed_docs(outcome_callback=outcome)

    assert passes == [["doc-a", "doc-b"]]
    assert outcomes == []

    for doc_id in ("doc-a", "doc-b"):
        metadata[doc_id][INGEST_FINALIZATION_COMPLETE_FIELD] = True
    stores = cast(AsyncMock, service._lightrag_stores)
    stores.get_full_doc_statuses.side_effect = lambda doc_ids: {
        doc_id: SimpleNamespace(status="processed", file_path=f"{doc_id[4:]}.pdf")
        for doc_id in doc_ids
    }

    result = await service.aretry_failed_docs(
        cohort_doc_ids=["doc-a", "doc-b"], outcome_callback=outcome
    )

    assert passes == [["doc-a", "doc-b"]]
    assert outcomes == [("doc-a", "succeeded"), ("doc-b", "succeeded")]
    assert (result["succeeded"], result["failed"]) == (2, 0)


@pytest.mark.parametrize(
    "requested,configured,expected",
    [
        ("eu-north-1", "us-east-1", "eu-north-1"),
        (None, "eu-west-1", "eu-west-1"),
        (None, None, None),
    ],
)
@pytest.mark.parametrize("selection", ["single", "manifest", "prefix"])
async def test_s3_ingest_retry_preserves_accepted_region(
    test_config: DlightragConfig, requested, configured, expected, selection: str
) -> None:
    """A retry after settings change uses the same accepted routing, for every input form."""
    from dlightrag.engine.rag.retrieval.metadata_fields import SOURCE_RETRIEVAL_OPTIONS_FIELD

    mutate_config(test_config, "corpus.sources.s3_region", configured)
    regions: list[str | None] = []
    closed: list[bool] = []
    prepared: list[PreparedIngestFile] = []

    class Source(AsyncDataSource):
        def __init__(self, bucket: str, region: str | None) -> None:
            assert bucket == "reports"
            regions.append(region)

        async def aiter_documents(self, prefix: str | None = None):
            assert prefix == "docs/"
            yield SourceDocument(key="docs/report.pdf")

        async def amaterialize_document(self, document: SourceDocument, destination: Path):
            assert document.key == "docs/report.pdf"
            destination.write_bytes(b"%PDF-source")

        async def aclose(self):
            closed.append(True)

    async def ingest(items: list[PreparedIngestFile], **kwargs: Any):
        assert kwargs["replace"] is False
        prepared.extend(items)
        return {"processed": 1, "errors": [], "results": [{"doc_id": "doc-report"}]}

    first = _service(test_config)
    first._initialized = True
    first._ingestion_engine = MagicMock()
    first._ingestion_engine.aingest_files = AsyncMock(side_effect=ingest)
    arguments: dict[str, Any] = {"bucket": "reports", "s3_region": requested, "replace": False}
    if selection == "single":
        arguments["s3_key"] = "docs/report.pdf"
    elif selection == "manifest":
        arguments["documents"] = [{"key": "docs/report.pdf"}]
    else:
        arguments["prefix"] = "docs/"

    with patch("dlightrag.engine.rag.corpus.sources.aws_s3.S3DataSource", Source):
        await first.aingest(source_type="s3", **arguments)
        original = prepared[0]
        assert original.source_options is not None
        assert original.source_options.payload() == {"s3_region": expected}
        # An application restart sees only this saved non-secret contract.
        stored = {
            "source_uri": original.source_uri,
            "download_locator": original.download_locator,
            "filename": original.display_filename,
            SOURCE_RETRIEVAL_OPTIONS_FIELD: original.source_options.payload(),
        }
        mutate_config(test_config, "corpus.sources.s3_region", "ap-south-1")
        retry = _service(test_config)
        _set_failed_docs(retry, [{"doc_id": "doc-report", "error": "parser failed"}])
        retry._metadata_index = AsyncMock()
        _serve_metadata(retry._metadata_index, lambda _doc_id: stored)
        retry._metadata_index.find_by_download_locator.return_value = []
        retry._ingestion_engine = MagicMock()
        retry._ingestion_engine.aingest_files = AsyncMock(side_effect=ingest)
        result = await retry.aretry_failed_docs()

    assert result["succeeded"] == 1
    assert regions == [expected, expected]
    assert len(closed) == 2
    assert len(prepared) == 2
    assert prepared[1].source_options == original.source_options
    assert prepared[1].source_uri == original.source_uri
    assert prepared[1].download_locator == original.download_locator
    assert all(not item.parser_path.exists() for item in prepared)


@pytest.mark.parametrize(
    "mirror",
    [
        "https://cdn.example.com/report.pdf",
        "s3://mirror-bucket/report.pdf",
    ],
)
async def test_s3_manifest_mirror_does_not_inherit_original_routing(test_config, mirror) -> None:
    service = _service(test_config)
    service._initialized = True
    service._ingestion_engine = MagicMock()
    items: list[PreparedIngestFile] = []

    async def ingest(prepared: list[PreparedIngestFile], **_):
        items.extend(prepared)
        return {"processed": 1, "errors": [], "results": [{"doc_id": "report"}]}

    source = AsyncMock()
    source.amaterialize_document.side_effect = lambda _doc, dest: dest.write_bytes(b"%PDF-file")
    service._ingestion_engine.aingest_files = AsyncMock(side_effect=ingest)
    with patch("dlightrag.engine.rag.corpus.sources.aws_s3.S3DataSource", return_value=source):
        await service.aingest(
            source_type="s3",
            bucket="original",
            s3_region="eu-north-1",
            documents=[{"key": "report.pdf", "download_uri": mirror}],
        )
    assert len(items) == 1
    assert items[0].source_uri == "s3://original/report.pdf"
    assert items[0].download_locator == mirror
    assert items[0].source_options is None
