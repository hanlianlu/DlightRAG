# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""One-workspace storage-neutral RAG capability."""

import asyncio
import heapq
import itertools
import logging
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import AsyncExitStack
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from inspect import isawaitable
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, cast

from dlightrag.engine.ai.bindings import ConnectionRevokedError, NoModelConfiguredError, pinned_to
from dlightrag.engine.ai.telemetry import Telemetry
from dlightrag.engine.dependencies import ParserUnavailableError, defer_cancellation
from dlightrag.engine.rag.corpus.contracts import (
    DocStatusLookup,
    IngestDocument,
    SourceType,
    VisualAssetSize,
)
from dlightrag.engine.rag.corpus.ingestion.document_embedding import (
    RobustDocumentEmbedder,
    build_document_embedder,
    resolve_direct_image_embedding_enabled,
)
from dlightrag.engine.rag.corpus.ingestion.engine import (
    PreparedIngestFile,
    UnifiedIngestionEngine,
)
from dlightrag.engine.rag.corpus.ingestion.errors import RetryOutcomeUncertainError
from dlightrag.engine.rag.corpus.ingestion.paths import (
    discard_parser_input,
    local_source_path,
    remote_parser_input_path,
    retained_remote_source_path,
    workspace_input_root,
)
from dlightrag.engine.rag.corpus.metadata_index import MetadataIndexProtocol
from dlightrag.engine.rag.corpus.sources.base import AsyncDataSource, SourceDocument
from dlightrag.engine.rag.corpus.sources.factory import (
    RemoteSourceFactory,
    SourceRetrievalOptions,
    resolve_source_options,
)
from dlightrag.engine.rag.corpus.sources.source_contract import (
    SourceDownloadContractError,
    local_source_uri,
    validate_download_uri,
    validate_source_uri,
)
from dlightrag.engine.rag.corpus.visual_assets import ThumbnailCache, VisualAssetResolver
from dlightrag.engine.rag.lightrag.models import (
    LightRagModels,
    PinnedEmbedder,
    build_lightrag_embedding,
)
from dlightrag.engine.rag.lightrag.status import lightrag_status
from dlightrag.engine.rag.retrieval.metadata_fields import (
    INGEST_FINALIZATION_COMPLETE_FIELD,
    PARSER_INPUT_SHA256_FIELD,
    SOURCE_RETRIEVAL_OPTIONS_FIELD,
)
from dlightrag.engine.rag.retrieval.models import MetadataFilter
from dlightrag.engine.rag.retrieval.rerank import Reranker
from dlightrag.engine.rag.retrieval.results import (
    RetrievalResult,
)
from dlightrag.engine.rag.retrieval.visibility import ingest_finalization_complete
from dlightrag.engine.rag.workspace.lifecycle import shutdown_lightrag_worker_pools
from dlightrag.engine.rag.workspace.ports import CorpusRuntimeModels, WorkspaceCorpusBackend
from dlightrag.engine.rag.workspace.settings import RagSettings
from dlightrag.engine.rag.workspace.workspaces import require_canonical_workspace_id
from dlightrag.engine.sources import safe_source_filename

if TYPE_CHECKING:
    from dlightrag.engine.rag.lightrag.stores import LightRAGStores
    from dlightrag.engine.rag.retrieval.lightrag_backend import LightRAGMixBackend
    from dlightrag.engine.rag.retrieval.ports import BM25Search, RetrievalBackend
    from dlightrag.engine.rag.retrieval.provenance import ProvenanceCache
    from dlightrag.engine.rag.retrieval.retriever import UnifiedRetriever
    from dlightrag.engine.rag.retrieval.visual import PreparedVisualQuery, VisualEmbeddingDomain

logger = logging.getLogger(__name__)


def _ingest_documents(value: Any | None) -> list[IngestDocument] | None:
    if value is None:
        return None
    return [
        document
        if isinstance(document, IngestDocument)
        else IngestDocument.model_validate(document)
        for document in value
    ]


def _source_document_from_manifest(document: IngestDocument, *, key: str) -> SourceDocument:
    return SourceDocument(
        key=key,
        source_uri=document.source_uri,
        download_uri=document.download_uri,
        display_filename=document.filename,
        title=document.title,
        author=document.author,
        metadata=document.metadata,
    )


_REMOTE_INGEST_BATCH_SIZE = 64
_REMOTE_DOWNLOAD_CONCURRENCY = 8
# One retry pipeline pass is bounded like a remote ingest window: its remote
# sources are materialized together.
_RETRY_BATCH_SIZE = _REMOTE_INGEST_BATCH_SIZE
# Per outcome kind, a retry reports details for at most this many documents.
_RETRY_DETAIL_LIMIT = 500
_NO_RETRY_RESULT: Mapping[str, Any] = MappingProxyType(
    {"processed": 0, "errors": ["retry ingestion failed"], "results": []}
)

RemoteIngestProgressCallback = Callable[["RemoteIngestWindowProgress"], Awaitable[None]]


@dataclass(frozen=True)
class RemoteIngestWindowProgress:
    """Progress emitted after one remote object ingest window finishes."""

    source_type: str
    batch_index: int
    total_delta: int
    processed_delta: int
    failed_delta: int
    errors: tuple[str, ...] = ()
    # Successfully committed chunks in this window; feeds the workspace's
    # monotonic ingested-chunk counter behind the promotion trigger.
    chunk_delta: int = 0


@dataclass(frozen=True)
class _RemoteDownloadFailure:
    """Sanitized per-document failure returned without exposing source exceptions."""

    error: str


@dataclass(frozen=True, slots=True)
class _RetryRequest:
    """One cohort document whose preflight admitted a same-ID replay."""

    doc_id: str
    file_path: str
    source_uri: str
    download_locator: str
    display_filename: str
    retry_metadata: dict[str, Any]
    # Locators whose owners the replay may retire; replays sharing one never
    # share a pipeline pass.
    ownership_locators: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ResolvedModels:
    """The models one runtime is built from, settled before any storage is touched."""

    runtime: CorpusRuntimeModels
    embedder: PinnedEmbedder
    document_embedder: RobustDocumentEmbedder
    #: The head the runtime was built from: the revision its construction calls models on.
    revision: str
    #: The embedding model and dimension the workspace's vectors are made with.
    embedding_space: tuple[str, int]


def _metadata_download_locator(metadata: object) -> str | None:
    if isinstance(metadata, Mapping):
        locator = metadata.get("download_locator")
        if isinstance(locator, str):
            return locator
    return None


def _safe_remote_source_id(document: SourceDocument) -> str:
    return safe_source_filename(document.display_filename or document.key)


_DOWNLOAD_FAILURE_REASON = "the source could not be downloaded"
_SOURCE_FILE_MISSING_REASON = "the source file is no longer available"


def _download_failure(safe_source_id: str) -> str:
    return f"{safe_source_id}: {_DOWNLOAD_FAILURE_REASON}"


class _RetrySourceUnavailableError(Exception):
    """A retry could not read its document's source, so it replayed nothing."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _retry_display_filename(value: object) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("source filename is invalid")
    raw_basename = value.replace("\\", "/").rsplit("/", 1)[-1]
    if not raw_basename or raw_basename in {".", ".."}:
        raise ValueError("source filename is invalid")
    filename = safe_source_filename(value)
    if filename in {".", ".."}:
        raise ValueError("source filename is invalid")
    return filename


def _download_locator_kind(locator: str | None, *, retained: bool = False) -> str:
    if retained:
        return "local"
    if locator is None:
        return "none"
    for scheme in ("s3", "azure", "https"):
        if locator.startswith(f"{scheme}://"):
            return scheme
    return "unsupported"


def _log_download_locator_outcome(*, outcome: str, locator_kind: str, source_filename: str) -> None:
    logger.info(
        "source_download_locator_outcome",
        extra={
            "outcome": outcome,
            "locator_kind": locator_kind,
            "source_filename": source_filename,
        },
    )


# Identity and storage plumbing: never part of a caller-facing answer or payload.
_INTERNAL_FIELDS = frozenset(
    {
        "workspace",
        "doc_id",
        "download_locator",
        SOURCE_RETRIEVAL_OPTIONS_FIELD,
        INGEST_FINALIZATION_COMPLETE_FIELD,
        PARSER_INPUT_SHA256_FIELD,
    }
)


class WorkspaceRag:
    """Own one canonical workspace's retrieval and ingestion lifecycle.

    Usage:
        rag = await WorkspaceRag.acreate(
            workspace_id="research",
            settings=settings,
            backend=backend,
            models=models,
            telemetry=telemetry,
        )
    """

    @classmethod
    async def acreate(
        cls,
        *,
        workspace_id: str,
        settings: RagSettings,
        backend: WorkspaceCorpusBackend,
        models: LightRagModels,
        telemetry: Telemetry,
    ) -> WorkspaceRag:
        """Create and initialize one workspace capability."""
        instance = cls(
            workspace_id=workspace_id,
            settings=settings,
            backend=backend,
            models=models,
            telemetry=telemetry,
        )
        try:
            await instance.initialize()
        except BaseException:
            try:
                await instance.aclose()
            except BaseException:  # preserve the initialization failure
                logger.warning("Failed to close partially initialized WorkspaceRag", exc_info=True)
            raise
        return instance

    def __init__(
        self,
        *,
        workspace_id: str,
        settings: RagSettings,
        backend: WorkspaceCorpusBackend,
        models: LightRagModels,
        telemetry: Telemetry,
    ) -> None:
        """Store immutable settings and collaborators without side effects."""
        self.workspace_id = require_canonical_workspace_id(workspace_id)
        if backend.workspace_id != self.workspace_id:
            raise ValueError(
                f"backend workspace {backend.workspace_id!r} does not match {self.workspace_id!r}"
            )
        if backend.read_only != settings.read_only:
            raise ValueError("backend reader role does not match RagSettings")
        self.settings = settings
        self._models = models
        self.telemetry = telemetry
        self._initialized: bool = False
        self._pipeline_recovery_task: asyncio.Task[None] | None = None
        self._corpus_backend: WorkspaceCorpusBackend = backend

        # Direct LightRAG runtime and DlightRAG orchestration.
        self._lightrag: Any = None  # Direct LightRAG reference
        self._metadata_index: MetadataIndexProtocol | None = None
        self._doc_status_lookup: DocStatusLookup | None = None
        self._lightrag_stores: LightRAGStores | None = None
        self._ingestion_engine: UnifiedIngestionEngine | None = None
        self._bm25: BM25Search | None = None
        self._retrieval_orchestrator: UnifiedRetriever | None = None
        self._embedding_space: tuple[str, int] | None = None
        self._direct_image_embedding_enabled = False
        self._visual_asset_resolver: VisualAssetResolver | None = None

        # Retrieval backend (satisfies RetrievalBackend Protocol).
        # Explicitly wired by the unified LightRAG initialization path.
        self._backend: RetrievalBackend | None = None

    @property
    def lightrag(self) -> Any:
        """Return the underlying LightRAG instance for the unified runtime."""
        return self._lightrag

    @property
    def backend(self) -> WorkspaceCorpusBackend:
        """Return the coherent backend bundle bound to this workspace."""
        return self._corpus_backend

    @property
    def embedding_space(self) -> tuple[str, int]:
        """The embedding model and dimension this workspace was built to embed in. A head that
        names another is one this workspace cannot serve, and it is built again."""
        if self._embedding_space is None:
            raise RuntimeError("WorkspaceRag is not built from a Model Bindings revision yet")
        return self._embedding_space

    @property
    def embedding_model(self) -> str:
        return self.embedding_space[0]

    def _require_writer(self, operation: str) -> None:
        if self.settings.read_only:
            raise PermissionError(
                f"{operation} is not available on a reader instance; "
                "route corpus writes to a writer instance."
            )

    @staticmethod
    def _build_retrieval_backend(
        settings: RagSettings,
        *,
        lightrag: Any,
        stores: Any,
    ) -> LightRAGMixBackend:
        """Build the LightRAG retrieval backend from immutable RAG settings."""
        from dlightrag.engine.rag.retrieval.lightrag_backend import LightRAGMixBackend

        return LightRAGMixBackend(
            lightrag=lightrag,
            stores=stores,
            max_entity_tokens=settings.max_entity_tokens,
            max_relation_tokens=settings.max_relation_tokens,
            max_total_tokens=settings.max_total_tokens,
        )

    async def initialize(self) -> None:
        """Initialize LightRAG storages and caches (idempotent)."""
        if self._initialized:
            return

        # Provider round trips (the embedding probe) settle before the cross-process
        # lock is taken, so a process waiting for the lock never waits on a provider.
        models = await self._resolve_models()
        async with self.backend.coordination.workspace_initialization():
            # Attaching storages may embed (LightRAG probes a container that predates its
            # embedding baseline), so it runs on the revision the runtime was built from.
            with pinned_to(models.revision):
                await self._do_initialize(models)

        self._initialized = True
        logger.debug("WorkspaceRag initialized")

    async def _resolve_models(self) -> _ResolvedModels:
        """Resolve the models LightRAG is handed, probing image embedding.

        Reaches the model provider, never corpus storage. What LightRAG is handed are the
        process's dispatchers, which resolve the revision each call is pinned to; this reads the
        head only for what is fixed when the runtime is built: the vector space it embeds in, and
        the cache identity of its roles. A deployment with no head has nothing to build from.
        """
        head = self._models.head()
        if head is None:
            raise NoModelConfiguredError
        logger.info("Initializing unified representational RAG mode...")

        # What the vectors are made with is read without the Connection's key, so that a workspace
        # is built (and reset, and deleted) while that Connection is revoked. The key is asked
        # for only to probe the provider, and a revoked one leaves the probe out: the capability
        # the provider states is then trusted, as ``startup_probe: false`` does.
        embedding = head.embedding_options()
        try:
            keyed = head.embedding()
        except ConnectionRevokedError:
            keyed = None
            logger.warning("The embedding Connection is revoked; its image probe is skipped")
        reference = self._models.embeddings.new(keyed or embedding)
        try:
            self._direct_image_embedding_enabled = await resolve_direct_image_embedding_enabled(
                reference,
                startup_probe=embedding.startup_probe and keyed is not None,
                require_image_support=embedding.input_modality == "multimodal",
            )
            embedder = self._models.pinned_embedder(reference)
        finally:
            await reference.aclose()
        role_configs = self._models.role_configs(head)
        logger.info("LightRAG role overrides: %s", sorted(role_configs))
        document_embedder = build_document_embedder(
            self.settings, embedder, image_enabled=self._direct_image_embedding_enabled
        )
        return _ResolvedModels(
            runtime=CorpusRuntimeModels(
                default_llm_func=self._models.llm_func("default"),
                embedding_func=build_lightrag_embedding(embedding, embedder),
                role_llm_configs=role_configs,
            ),
            embedder=embedder,
            document_embedder=document_embedder,
            revision=head.revision,
            embedding_space=(embedding.model, embedding.dim),
        )

    async def _do_initialize(self, models: _ResolvedModels) -> None:
        """Create one LightRAG-backed unified pipeline."""
        from lightrag.parser.routing import validate_parser_routing_config

        from dlightrag.engine.rag.lightrag.patches import apply as apply_lightrag_patches

        validate_parser_routing_config(self.settings.parser_rules)
        apply_lightrag_patches(
            docling_active=self.settings.docling_active,
            docling_code_formula_preset=self.settings.docling_code_formula_preset,
        )
        await self._do_initialize_unified(models)

    async def _do_initialize_unified(self, models: _ResolvedModels) -> None:
        """Initialize the direct LightRAG multimodal runtime.

        Wires storage-neutral retrieval and ingestion around the backend runtime.
        """
        settings = self.settings
        lightrag = self.backend.runtime.create(models=models.runtime, settings=settings)
        self._lightrag = lightrag
        self._embedding_space = models.embedding_space
        # From here its cache identity is the head's, whenever the head moves.
        self._models.follow(lightrag)
        corpus_stores = await self.backend.runtime.attach(lightrag)
        logger.info(
            "LightRAG storages %s",
            "attached (read-only)" if settings.read_only else "initialized",
        )
        # Wrap chunks_vdb for metadata in-filtering
        if lightrag.chunks_vdb is not None:
            from dlightrag.engine.rag.retrieval.filtering import FilteredVectorStorage

            filtered_vdb = FilteredVectorStorage(
                original=lightrag.chunks_vdb,
                embedding_func=models.runtime.embedding_func,
                chunk_vectors=corpus_stores.chunk_vectors,
            )
            lightrag.chunks_vdb = filtered_vdb  # type: ignore[assignment]

        # Wrap text_chunks so the same scope reaches the entity/relation legs,
        # which resolve chunks by id and never pass through chunks_vdb. Under
        # an active scope the wrapper replaces the KV round trip with the
        # storage's one-query scoped chunk read.
        if lightrag.text_chunks is not None:
            from dlightrag.engine.rag.retrieval.filtering import FilteredChunkStore

            lightrag.text_chunks = FilteredChunkStore(  # type: ignore[assignment]
                original=lightrag.text_chunks,
                scoped_reader=corpus_stores.scoped_chunk_reader,
            )

        from dlightrag.engine.rag.lightrag.stores import LightRAGStores

        self._lightrag_stores = LightRAGStores(
            lightrag,
            chunk_store=corpus_stores.chunks,
            chunk_vectors=corpus_stores.chunk_vectors,
        )

        self._visual_asset_resolver = VisualAssetResolver(
            stores=self._lightrag_stores,
            visibility_lookup=corpus_stores.metadata_index,
            thumb_cache=ThumbnailCache(max_size=settings.thumb_cache_size),
        )

        self._backend = self._build_retrieval_backend(
            settings,
            lightrag=lightrag,
            stores=self._lightrag_stores,
        )

        self._metadata_index = corpus_stores.metadata_index
        self._doc_status_lookup = corpus_stores.doc_status_lookup
        from dlightrag.engine.rag.retrieval.language import BM25LanguageClassifier

        bm25_language_classifier = (
            BM25LanguageClassifier(corpus_stores.bm25_languages)
            if corpus_stores.bm25 is not None
            else None
        )
        self._ingestion_engine = (
            None
            if settings.read_only
            else UnifiedIngestionEngine(
                lightrag=lightrag,
                stores=self._lightrag_stores,
                metadata_index=self._metadata_index,
                document_embedder=models.document_embedder,
                workspace=self.workspace_id,
                input_root=self._workspace_input_root(),
                parser_rules=settings.parser_rules,
                chunk_options=dict(settings.chunk_options),
                image_margin=settings.image_margin,
                bm25_language_classifier=bm25_language_classifier,
                telemetry=self.telemetry,
            )
        )

        self._bm25 = corpus_stores.bm25

        from dlightrag.engine.rag.retrieval.retriever import UnifiedRetriever
        from dlightrag.engine.rag.retrieval.visual import DirectVisualRetriever

        self._retrieval_orchestrator = UnifiedRetriever(
            backend=self._backend,
            bm25=self._bm25,
            visual=(
                DirectVisualRetriever(
                    embedder=models.embedder,
                    stores=self._lightrag_stores,
                    top_k=settings.direct_visual_top_k,
                )
                if self._direct_image_embedding_enabled
                else None
            ),
            stores=self._lightrag_stores,
            rrf_k=settings.rrf_k,
        )

        logger.info("LightRAG main runtime path ready")

        if not settings.read_only:
            self._pipeline_recovery_task = asyncio.create_task(self._resume_lightrag_pipeline())

    async def _resume_lightrag_pipeline(self) -> None:
        """Run LightRAG's native sweep for pending and interrupted documents.

        A safety net that has nothing to resume on almost every start, so it is not a
        unit of work and opens no observation. Model calls it does make have no root to
        nest under and surface as their own traces.

        The sweep is a drain, and a drain is what pins: it has no Run, so it runs on the head.
        Without one it drains nothing, since every document it processed would fail for want of
        a model; they stay pending for the next sweep or retry.
        """
        try:
            head = self._models.head()
            if head is None:
                raise NoModelConfiguredError
            with pinned_to(head.revision):
                async with self.backend.coordination.pipeline_recovery():
                    await self._lightrag.apipeline_process_enqueue_documents()
                    logger.info("LightRAG startup pipeline recovery complete")
        except Exception:
            logger.warning("LightRAG startup pipeline recovery failed", exc_info=True)

    def _ensure_initialized(self) -> None:
        """Raise error if not initialized."""
        if not self._initialized:
            raise RuntimeError(
                "WorkspaceRag not initialized. Use 'await WorkspaceRag.acreate()' instead."
            )

    async def aclose(self) -> None:
        """Clean up storages and worker pools (best-effort)."""
        cancellation: asyncio.CancelledError | None = None
        if self._pipeline_recovery_task is not None:
            self._pipeline_recovery_task.cancel()
            try:
                await self._pipeline_recovery_task
            except asyncio.CancelledError as exc:
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    cancellation = defer_cancellation(cancellation, exc)
            except Exception:
                logger.warning("Pipeline recovery task raised during shutdown", exc_info=True)
            self._pipeline_recovery_task = None
        # Shutdown LightRAG worker pools first — they hold background asyncio
        # tasks that block asyncio.run() from exiting.
        try:
            await self._shutdown_worker_pools()
        except asyncio.CancelledError as exc:
            cancellation = defer_cancellation(cancellation, exc)
        except Exception:
            logger.warning("Failed to shutdown LightRAG worker pools", exc_info=True)

        if self._lightrag is not None:
            self._models.unfollow(self._lightrag)
            try:
                await self._lightrag.finalize_storages()
            except asyncio.CancelledError as exc:
                cancellation = defer_cancellation(cancellation, exc)
            except Exception:
                logger.warning("Failed to finalize LightRAG storages", exc_info=True)
        if cancellation is not None:
            raise cancellation

    async def areset(self) -> dict[str, Any]:
        """Clear this workspace's corpus content and files; its identity stays registered.

        Delegates to the dedicated five-phase RAG reset module. Run stages stay:
        each belongs to its Run.
        """
        self._require_writer("workspace reset")
        from dlightrag.engine.rag.corpus.reset import areset

        result = await areset(
            workspace_id=self.workspace_id,
            input_root=self.settings.input_root,
            lightrag=self.lightrag,
            metadata_index=self._metadata_index,
            maintenance=self.backend.maintenance,
        )
        self._initialized = False
        return result

    async def _shutdown_worker_pools(self) -> None:
        """Shutdown LightRAG priority-queue worker pools."""
        await shutdown_lightrag_worker_pools(self.lightrag)

    async def aregister_workspace(
        self,
        *,
        display_name: str | None = None,
        created_by: str,
    ) -> bool:
        """Make this initialized workspace discoverable; False when it already exists.

        ``created_by`` is the owner the host attributes the workspace to, kept
        verbatim beside its identity.
        """
        self._require_writer("workspace registration")
        self._ensure_initialized()
        return await self.backend.maintenance.create_workspace_record(
            workspace=self.workspace_id,
            display_name=display_name or self.workspace_id,
            embedding_model=self.embedding_model,
            created_by=created_by,
        )

    # === INGESTION API ===

    def _resolve_replace(self, explicit: Any) -> bool:
        if explicit is None:
            return self.settings.ingestion_replace_default
        return bool(explicit)

    def _remote_replacement_locators(
        self,
        *,
        primary_locator: str,
        source_type: str,
        source_uri: str,
        key: str,
    ) -> tuple[str, ...]:
        """Return every locator representation remote ingestion can persist."""
        retained_locator = retained_remote_source_path(
            input_root=self._workspace_input_root(),
            source_type=source_type,
            source_uri=source_uri,
            key=key,
        )
        return tuple(dict.fromkeys((primary_locator, str(retained_locator))))

    async def _replacement_owners_for_locators(
        self,
        *,
        download_locators: tuple[str, ...],
        source_uri: str,
    ) -> tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]]:
        """Resolve exact locator owners for engine-side locked revalidation."""
        if self._metadata_index is None:
            return (), ()
        ownership_by_id: dict[str, str] = {}
        for locator in dict.fromkeys(download_locators):
            owner_ids = await self._metadata_index.find_by_download_locator(locator)
            if any(not isinstance(owner_id, str) or not owner_id for owner_id in owner_ids):
                raise RuntimeError("replacement document ownership is invalid")
            for owner_id in owner_ids:
                prior_locator = ownership_by_id.setdefault(owner_id, locator)
                if prior_locator != locator:
                    raise RuntimeError("replacement document ownership is inconsistent")
        owner_ids = tuple(ownership_by_id)
        return owner_ids, tuple(
            (owner_id, ownership_by_id[owner_id], source_uri) for owner_id in owner_ids
        )

    async def _retry_replacement_owners(
        self,
        *,
        download_locators: tuple[str, ...],
        source_uri: str,
    ) -> tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]]:
        """Reconstruct retry retirement intent for engine-side locked revalidation."""
        if self._metadata_index is None:
            raise RetryOutcomeUncertainError("retry replacement ownership is unavailable")
        try:
            return await self._replacement_owners_for_locators(
                download_locators=download_locators,
                source_uri=source_uri,
            )
        except Exception as exc:
            raise RetryOutcomeUncertainError("retry replacement ownership lookup failed") from exc

    async def _aingest_local_manifest(
        self,
        documents: list[IngestDocument],
        *,
        replace: bool,
        title: str | None = None,
        author: str | None = None,
        metadata: dict[str, Any] | None = None,
        track_id: str | None = None,
    ) -> dict[str, Any]:
        """Ingest explicitly listed local files with per-document metadata."""
        engine = self._require_ingestion_engine()
        items: list[PreparedIngestFile] = []
        for document in documents:
            if document.path is None:
                raise ValueError("local manifest documents require a path")
            items.append(self._local_item(Path(document.path), document=document))
        return await engine.aingest_files(
            items,
            replace=replace,
            title=title,
            author=author,
            metadata=metadata,
            track_id=track_id,
        )

    def _local_item(
        self, file_path: Path, *, document: IngestDocument | None = None
    ) -> PreparedIngestFile:
        """Describe one local source, which keeps its own copy of ``file_path``.

        The download locator names that copy in the Workspace's local source
        folder, where the engine keeps the bytes the caller supplied; LightRAG
        parses another copy (an image with its page margin). A manifest
        ``document`` may name its own stable source URI, display filename and
        metadata; otherwise the file's name identifies the source.
        """
        source_uri = None if document is None else document.source_uri
        display_filename = None if document is None else document.filename
        return PreparedIngestFile(
            parser_path=file_path,
            source_uri=source_uri or local_source_uri(self.workspace_id, file_path.name),
            download_locator=str(local_source_path(self._workspace_input_root(), file_path)),
            display_filename=display_filename,
            title=None if document is None else document.title,
            author=None if document is None else document.author,
            metadata=None if document is None else document.metadata,
            source_uri_explicit=source_uri is not None,
            download_locator_explicit=False,
            display_filename_explicit=display_filename is not None,
        )

    def _workspace_input_root(self) -> Path:
        return workspace_input_root(self.settings.input_root, self.workspace_id)

    async def _download_remote_to_prepared_item(
        self,
        *,
        source: AsyncDataSource,
        document: SourceDocument,
        source_uri: str,
        download_locator: str,
        retain_source_file: bool,
        source_options: SourceRetrievalOptions | None = None,
    ) -> PreparedIngestFile:
        """Download one remote document to its parser input.

        A retained source is its own locator; any other download goes straight to
        the flat parser input, where LightRAG reads it, and is removed once the
        ingest settles.
        """
        key = document.display_filename or document.key
        if retain_source_file:
            parser_path = Path(download_locator)
        else:
            parser_path = remote_parser_input_path(
                input_root=self._workspace_input_root(),
                source_uri=source_uri,
                key=key,
            )
        parser_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            await source.amaterialize_document(document, parser_path)
        except BaseException:
            if not retain_source_file:
                # A transient parser copy is never adopted, so neither a partial
                # download nor the copy an interrupted earlier attempt left in
                # LightRAG's parsed archive may outlive this failed attempt.
                discard_parser_input(parser_path)
            raise
        return PreparedIngestFile(
            parser_path=parser_path,
            source_uri=source_uri,
            download_locator=download_locator,
            display_filename=document.display_filename or Path(key).name,
            title=document.title,
            author=document.author,
            metadata=document.metadata,
            source_options=source_options if not retain_source_file else None,
        )

    async def _aingest_remote_documents(
        self,
        *,
        source: AsyncDataSource,
        source_type: str,
        documents: Iterable[SourceDocument] | AsyncIterable[SourceDocument],
        source_uri_for_key: Callable[[str], str],
        download_uri_for_key: Callable[[str], str | None] | None,
        replace: bool,
        title: str | None = None,
        author: str | None = None,
        metadata: dict[str, Any] | None = None,
        progress_callback: RemoteIngestProgressCallback | None = None,
        resume_from_window: int = 0,
        retain_source_file: bool | None = None,
        track_id: str | None = None,
        source_options: SourceRetrievalOptions | None = None,
    ) -> dict[str, Any]:
        """Download remote objects into ephemeral parser batches and ingest them.

        A window the parser service could not take still settles, and every later
        window is still ingested, so all of the source's documents are tracked
        before the outage is raised as ``ParserUnavailableError``.
        """
        if self._ingestion_engine is None:
            raise RuntimeError("Ingestion engine not initialized")
        from dlightrag.engine.ai.concurrency import bounded_map

        resume_from_window = max(0, int(resume_from_window))
        parser_outage = False
        processed = 0
        results: list[dict[str, Any]] = []
        errors: list[str] = []
        saw_documents = False
        retain_source_files = (
            self.settings.retain_remote_source_files
            if retain_source_file is None
            else bool(retain_source_file)
        )

        async for batch_index, window in _aiter_chunks(documents, _REMOTE_INGEST_BATCH_SIZE):
            saw_documents = True
            if batch_index < resume_from_window:
                continue

            prepared_items: list[PreparedIngestFile] = []
            window_errors: list[str] = []
            remote_primary_locators: dict[int, str] = {}

            async def _download(
                document: SourceDocument,
                *,
                current_primary_locators: dict[int, str] = remote_primary_locators,
            ) -> PreparedIngestFile | _RemoteDownloadFailure:
                safe_source_id = _safe_remote_source_id(document)
                try:
                    source_uri = validate_source_uri(
                        document.source_uri or source_uri_for_key(document.key)
                    )
                except asyncio.CancelledError:
                    raise
                except TypeError, ValueError:
                    return _RemoteDownloadFailure(f"{safe_source_id}: source_uri is invalid")
                except Exception as exc:  # noqa: BLE001 - a caller's key mapper
                    logger.warning(
                        "Resolving the source_uri of %s failed (%s)",
                        safe_source_id,
                        type(exc).__name__,
                    )
                    return _RemoteDownloadFailure(f"{safe_source_id}: source_uri resolution failed")

                try:
                    download_uri = document.download_uri
                    if download_uri is None and download_uri_for_key is not None:
                        download_uri = download_uri_for_key(document.key)

                    if retain_source_files:
                        download_locator = str(
                            retained_remote_source_path(
                                input_root=self._workspace_input_root(),
                                source_type=source_type,
                                source_uri=source_uri,
                                key=document.display_filename or document.key,
                            )
                        )
                        _log_download_locator_outcome(
                            outcome="accepted",
                            locator_kind=_download_locator_kind(None, retained=True),
                            source_filename=safe_source_id,
                        )
                    else:
                        if download_uri is None:
                            _log_download_locator_outcome(
                                outcome="missing",
                                locator_kind=_download_locator_kind(None),
                                source_filename=safe_source_id,
                            )
                            raise SourceDownloadContractError(
                                "retain_source_file=false requires a durable download_uri "
                                f"for source {safe_source_id}; "
                                "provide download_uri/download_uri_for_key or enable "
                                "retain_source_file"
                            )
                        try:
                            download_locator = validate_download_uri(download_uri)
                        except ValueError:
                            _log_download_locator_outcome(
                                outcome="unsupported",
                                locator_kind=_download_locator_kind(download_uri),
                                source_filename=safe_source_id,
                            )
                            raise SourceDownloadContractError(
                                f"invalid durable download_uri for source {safe_source_id}; "
                                "provide a supported durable URI or enable retain_source_file"
                            ) from None
                        _log_download_locator_outcome(
                            outcome="accepted",
                            locator_kind=_download_locator_kind(download_locator),
                            source_filename=safe_source_id,
                        )

                    if retain_source_files and download_uri is not None:
                        try:
                            current_primary_locators[id(document)] = validate_download_uri(
                                download_uri
                            )
                        except ValueError:
                            pass
                    else:
                        current_primary_locators[id(document)] = download_locator

                    return await self._download_remote_to_prepared_item(
                        source=source,
                        document=document,
                        source_uri=source_uri,
                        download_locator=download_locator,
                        retain_source_file=retain_source_files,
                        # An explicit mirror locator has its own routing. Do
                        # not stamp the original provider's options onto it.
                        source_options=(
                            source_options
                            if source_options is not None
                            and download_uri_for_key is not None
                            and download_locator == download_uri_for_key(document.key)
                            else None
                        ),
                    )
                except SourceDownloadContractError as exc:
                    return _RemoteDownloadFailure(str(exc))
                except Exception as exc:  # noqa: BLE001 - the caller's source; this document fails
                    # The remote server is the caller's source, not a dependency of
                    # this deployment: a fetch that fails, even for a moment, is this
                    # document's failure, and the caller submits it again.
                    logger.warning("Downloading %s failed (%s)", safe_source_id, type(exc).__name__)
                    return _RemoteDownloadFailure(_download_failure(safe_source_id))

            try:
                download_results = await bounded_map(
                    window,
                    _download,
                    max_concurrent=_REMOTE_DOWNLOAD_CONCURRENCY,
                    task_name=f"{source_type}-download",
                )

                prepared_documents: list[SourceDocument] = []
                for document, downloaded in zip(window, download_results, strict=True):
                    if isinstance(downloaded, _RemoteDownloadFailure):
                        error = downloaded.error
                        errors.append(error)
                        window_errors.append(error)
                        continue
                    if isinstance(downloaded, Exception):
                        error = _download_failure(_safe_remote_source_id(document))
                        errors.append(error)
                        window_errors.append(error)
                        continue
                    prepared_items.append(downloaded)
                    prepared_documents.append(document)

                if not prepared_items:
                    if progress_callback is not None:
                        await progress_callback(
                            RemoteIngestWindowProgress(
                                source_type=source_type,
                                batch_index=batch_index,
                                total_delta=len(window),
                                processed_delta=0,
                                failed_delta=len(window),
                                errors=tuple(window_errors),
                            )
                        )
                    continue

                if replace:
                    replacement_items: list[PreparedIngestFile] = []
                    for document, prepared_item in zip(
                        prepared_documents, prepared_items, strict=True
                    ):
                        replacement_locators = self._remote_replacement_locators(
                            primary_locator=remote_primary_locators.get(
                                id(document), prepared_item.download_locator
                            ),
                            source_type=source_type,
                            source_uri=prepared_item.source_uri,
                            key=document.display_filename or document.key,
                        )
                        (
                            replacement_doc_ids,
                            replacement_ownership,
                        ) = await self._replacement_owners_for_locators(
                            download_locators=replacement_locators,
                            source_uri=prepared_item.source_uri,
                        )
                        replacement_items.append(
                            dataclass_replace(
                                prepared_item,
                                replacement_doc_ids=replacement_doc_ids,
                                replacement_ownership=replacement_ownership,
                            )
                        )
                    prepared_items = replacement_items

                try:
                    batch_result = await self._ingestion_engine.aingest_files(
                        prepared_items,
                        replace=replace,
                        title=title,
                        author=author,
                        metadata=metadata,
                        track_id=track_id,
                    )
                except ParserUnavailableError:
                    parser_outage = True
                    continue

                processed += int(batch_result.get("processed") or 0)
                results.extend(batch_result.get("results") or [])
                batch_errors = [str(error) for error in batch_result.get("errors") or []]
                errors.extend(batch_errors)
                if progress_callback is not None:
                    await progress_callback(
                        RemoteIngestWindowProgress(
                            source_type=source_type,
                            batch_index=batch_index,
                            total_delta=len(window),
                            processed_delta=int(batch_result.get("processed") or 0),
                            failed_delta=len(batch_errors)
                            + max(0, len(window) - len(prepared_items)),
                            errors=tuple([*window_errors, *batch_errors]),
                            chunk_delta=sum(
                                len(item.get("chunks") or [])
                                for item in batch_result.get("results") or []
                                if isinstance(item, dict)
                            ),
                        )
                    )
            finally:
                if not retain_source_files:
                    await asyncio.to_thread(_remove_remote_parser_sources, prepared_items)

        if parser_outage:
            raise ParserUnavailableError()
        if not saw_documents:
            return {"processed": 0, "errors": [], "results": []}
        return {"processed": processed, "errors": errors, "results": results}

    @staticmethod
    def _single_file_result(batch_result: dict[str, Any]) -> dict[str, Any]:
        results = batch_result.get("results")
        if isinstance(results, list) and results:
            return results[0]
        return batch_result

    @staticmethod
    def _default_source_uri_for_key(source_type: str, key: str) -> str:
        if not source_type or "://" in source_type:
            raise ValueError("source_type must be a non-empty URI scheme name")
        return f"{source_type}://{key.lstrip('/')}"

    async def aingest_source(
        self,
        source: AsyncDataSource,
        *,
        source_type: str = "source",
        documents: Iterable[SourceDocument] | AsyncIterable[SourceDocument] | None = None,
        prefix: str | None = None,
        source_uri_for_key: Callable[[str], str] | None = None,
        download_uri_for_key: Callable[[str], str | None] | None = None,
        replace: bool | None = None,
        title: str | None = None,
        author: str | None = None,
        metadata: dict[str, Any] | None = None,
        retain_source_file: bool | None = None,
        _progress_callback: RemoteIngestProgressCallback | None = None,
        _resume_from_window: int = 0,
        _track_id: str | None = None,
        _source_options: SourceRetrievalOptions | None = None,
    ) -> dict[str, Any]:
        """Ingest documents from a caller-provided async data source.

        SDK connectors expose stable document ids and write bytes into the
        destination path DlightRAG provides. DlightRAG handles temporary parser
        files, metadata provenance, replace semantics, and cleanup.
        """
        self._require_writer("ingestion")
        self._ensure_initialized()
        if self._ingestion_engine is None:
            raise RuntimeError("Ingestion engine not initialized")

        resolved_documents = (
            documents
            if documents is not None
            else cast(
                Iterable[SourceDocument] | AsyncIterable[SourceDocument],
                source.aiter_documents(prefix=prefix),
            )
        )
        uri_for_key = source_uri_for_key or (
            lambda key: self._default_source_uri_for_key(source_type, key)
        )
        try:
            return await self._aingest_remote_documents(
                source=source,
                source_type=source_type,
                documents=resolved_documents,
                source_uri_for_key=uri_for_key,
                download_uri_for_key=download_uri_for_key,
                replace=self._resolve_replace(replace),
                title=title,
                author=author,
                metadata=metadata,
                progress_callback=_progress_callback,
                resume_from_window=_resume_from_window,
                retain_source_file=retain_source_file,
                track_id=_track_id,
                source_options=_source_options,
            )
        finally:
            await _aclose_source(source)

    async def _aingest_url(self, *, replace: bool, **kwargs: Any) -> dict[str, Any]:
        factory = RemoteSourceFactory(self.settings)
        documents = _ingest_documents(kwargs.get("documents"))
        if documents is not None:
            source = factory.url(
                documents=[
                    _source_document_from_manifest(document, key=cast(str, document.url))
                    for document in documents
                ]
            )
            single = len(documents) == 1
        else:
            raw_urls = kwargs.get("urls")
            urls = list(raw_urls) if isinstance(raw_urls, list) else []
            if kwargs.get("url"):
                urls = [str(kwargs["url"])]
            source = factory.url(
                urls=urls,
                filename=kwargs.get("filename"),
                source_uri=kwargs.get("source_uri"),
                source_uris=kwargs.get("source_uris"),
                download_uri=kwargs.get("download_uri"),
                download_uris=kwargs.get("download_uris"),
            )
            single = len(urls) == 1
        result = await self.aingest_source(
            source,
            source_type="url",
            source_uri_for_key=source.source_uri_for_key,
            download_uri_for_key=source.download_uri_for_key,
            replace=replace,
            title=kwargs.get("title"),
            author=kwargs.get("author"),
            metadata=kwargs.get("metadata"),
            retain_source_file=kwargs.get("retain_source_file"),
            _progress_callback=kwargs.get("_progress_callback"),
            _resume_from_window=int(kwargs.get("_resume_from_window") or 0),
            _track_id=kwargs.get("_track_id"),
        )
        return self._single_file_result(result) if single else result

    async def _aingest_object_store(
        self,
        *,
        source_type: str,
        source: Any,
        locator_for_key: Callable[[str], str],
        single_key: str | None,
        replace: bool,
        kwargs: dict[str, Any],
        source_options: SourceRetrievalOptions | None = None,
    ) -> dict[str, Any]:
        """Shared manifest/single-key/prefix routing for blob-style sources."""
        common_kwargs = {
            "source_type": source_type,
            "source_uri_for_key": locator_for_key,
            "download_uri_for_key": locator_for_key,
            "replace": replace,
            "title": kwargs.get("title"),
            "author": kwargs.get("author"),
            "metadata": kwargs.get("metadata"),
            "retain_source_file": kwargs.get("retain_source_file"),
            "_progress_callback": kwargs.get("_progress_callback"),
            "_resume_from_window": int(kwargs.get("_resume_from_window") or 0),
            "_track_id": kwargs.get("_track_id"),
            "_source_options": source_options,
        }
        documents = _ingest_documents(kwargs.get("documents"))
        if documents is not None:
            return await self.aingest_source(
                source,
                documents=[
                    _source_document_from_manifest(document, key=cast(str, document.key))
                    for document in documents
                ],
                **common_kwargs,
            )
        if single_key:
            return self._single_file_result(
                await self.aingest_source(
                    source,
                    documents=[SourceDocument(key=single_key)],
                    **common_kwargs,
                )
            )
        prefix = "" if kwargs.get("prefix") is None else str(kwargs.get("prefix"))
        return await self.aingest_source(source, prefix=prefix, **common_kwargs)

    async def _aingest_azure_blob(self, *, replace: bool, **kwargs: Any) -> dict[str, Any]:
        container_name = kwargs.get("container_name")
        source = kwargs.get("source")
        if source is None:
            if not container_name:
                raise ValueError("'container_name' is required for azure_blob source_type")
            source = RemoteSourceFactory(self.settings).azure(str(container_name))
        blob_path = kwargs.get("blob_path")
        return await self._aingest_object_store(
            source_type="azure_blob",
            source=source,
            locator_for_key=lambda key: f"azure://{container_name}/{key}",
            single_key=str(blob_path) if blob_path else None,
            replace=replace,
            kwargs=kwargs,
        )

    async def _aingest_s3(self, *, replace: bool, **kwargs: Any) -> dict[str, Any]:
        bucket = kwargs.get("bucket")
        source = kwargs.get("source")
        source_options = None
        if source is None:
            if not bucket:
                raise ValueError("'bucket' is required for s3 source_type")
            source_options = SourceRetrievalOptions(
                kwargs.get("s3_region") or self.settings.s3_region
            )
            source = RemoteSourceFactory(self.settings).s3(str(bucket), source_options)
        # The MCP contract accepts either name for the single-object case.
        key = kwargs.get("s3_key") or kwargs.get("blob_path")
        return await self._aingest_object_store(
            source_type="s3",
            source=source,
            locator_for_key=lambda key: f"s3://{bucket}/{key}",
            single_key=str(key) if key else None,
            replace=replace,
            kwargs=kwargs,
            source_options=source_options,
        )

    async def aingest(
        self,
        source_type: SourceType,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Unified ingestion API.

        Args:
            source_type: "local", "azure_blob", "s3", or "url"
            kwargs:
                local: documents (each naming one file), replace
                azure_blob: source, container_name, blob_path, prefix, replace
                s3: bucket, key, prefix, replace
                url: url or urls, optional filename, replace
        """
        self._require_writer("ingestion")
        self._ensure_initialized()
        replace = self._resolve_replace(kwargs.pop("replace", None))
        track_id = kwargs.pop("_track_id", None)

        if self._ingestion_engine is not None and source_type == "local":
            # A local ingest names its files explicitly; nothing scans a folder.
            documents = _ingest_documents(kwargs.get("documents"))
            if documents is None:
                raise ValueError("local ingestion needs an explicit 'documents' list")
            # One file is a one-item batch: a failed document settles as a
            # per-document outcome, never as an exception the Corpus Mutation
            # executor must treat as an ambiguous destructive handoff.
            return await self._aingest_local_manifest(
                documents,
                replace=replace,
                title=kwargs.get("title"),
                author=kwargs.get("author"),
                metadata=kwargs.get("metadata"),
                track_id=track_id,
            )

        kwargs["_track_id"] = track_id
        if self._ingestion_engine is not None and source_type == "azure_blob":
            return await self._aingest_azure_blob(replace=replace, **kwargs)

        if self._ingestion_engine is not None and source_type == "s3":
            return await self._aingest_s3(replace=replace, **kwargs)

        if self._ingestion_engine is not None and source_type == "url":
            return await self._aingest_url(replace=replace, **kwargs)

        raise RuntimeError("Ingestion engine not initialized")

    # === RETRIEVAL API ===

    @property
    def visual_embedding_domain(self) -> VisualEmbeddingDomain | None:
        """Return the enabled direct-visual vector compatibility domain."""
        orchestrator = self._retrieval_orchestrator
        return orchestrator.visual_embedding_domain if orchestrator is not None else None

    async def prepare_visual_query(
        self, query_image_blocks: list[dict[str, Any]]
    ) -> PreparedVisualQuery | None:
        """Prepare query-image vectors without searching this workspace."""
        self._ensure_initialized()
        orchestrator = self._retrieval_orchestrator
        if orchestrator is None:
            raise RuntimeError("Retrieval orchestrator not initialized")
        return await orchestrator.prepare_visual_query(query_image_blocks)

    async def aretrieve(
        self,
        query: str,
        top_k: int | None = None,
        chunk_top_k: int | None = None,
        filters: MetadataFilter | None = None,
        *,
        filter_source: str | None = None,
        bm25_query: str | None = None,
        hl_keywords: Sequence[str] = (),
        ll_keywords: Sequence[str] = (),
        rerank: Reranker | None,
        **kwargs: Any,
    ) -> RetrievalResult:
        """Retrieve structured data without generating answer.

        The unified retriever applies metadata scope inside every retrieval leg,
        fuses the resulting candidates, and this service hydrates provenance,
        reranks, enriches metadata, and assigns citation identities. A workspace
        that publishes no document returns an empty result without running a leg.

        Args:
            filters: Optional MetadataFilter for structured metadata queries.
            filter_source: Whether filters are explicit or LLM-inferred.
            hl_keywords: Optional high-level keywords forwarded to LightRAG KG leg.
            ll_keywords: Optional low-level keywords forwarded to LightRAG KG leg.
            rerank: The reranker of the Model Bindings revision this call runs on, or ``None``
                where that revision has none (ADR 0127): the workspace holds none of its own.
        """
        self._ensure_initialized()
        if self._retrieval_orchestrator is None or self._metadata_index is None:
            raise RuntimeError("Retrieval orchestrator not initialized")
        if not await self._metadata_index.has_visible_documents():
            # No leg can return evidence here. Asking LightRAG anyway spends a
            # keyword-extraction model call to report its no-result "failure".
            return RetrievalResult(trace={"workspace": self.workspace_id, "workspace_empty": True})

        orchestrator_kwargs = dict(kwargs)
        if hl_keywords:
            orchestrator_kwargs["hl_keywords"] = tuple(hl_keywords)
        if ll_keywords:
            orchestrator_kwargs["ll_keywords"] = tuple(ll_keywords)
        kg_result = await self._retrieval_orchestrator.aretrieve(
            query,
            metadata_filter=filters,
            metadata_filter_source=filter_source,
            bm25_query=(bm25_query or "").strip() or None,
            top_k=top_k,
            chunk_top_k=chunk_top_k,
            **orchestrator_kwargs,
        )

        # --- Step 2.5: Hydrate provenance for the complete fused candidate set ---
        stores = self._lightrag_stores
        consumes_images = rerank is not None and rerank.consumes_images
        provenance_cache: ProvenanceCache | None = None
        if stores is not None:
            from dlightrag.engine.rag.retrieval.provenance import (
                ProvenanceCache,
                hydrate_lightrag_chunk_provenance,
            )

            chunks_to_hydrate = kg_result.contexts.get("chunks", [])
            if chunks_to_hydrate:
                # Defer image bytes past rerank truncation for a text-only
                # reranker; multimodal rerankers need them with the candidates.
                provenance_cache = ProvenanceCache()
                await hydrate_lightrag_chunk_provenance(
                    stores,
                    chunks_to_hydrate,
                    include_image_data=consumes_images,
                    cache=provenance_cache,
                )

        await self._rerank_retrieval_chunks(
            query,
            kg_result,
            rerank,
            top_k=top_k,
            chunk_top_k=chunk_top_k,
        )

        # Text-reranker path: image bytes were deferred above, so hydrate them for
        # the surviving chunks now (already-hydrated chunks skip the read).
        if stores is not None and not consumes_images:
            survivors = kg_result.contexts.get("chunks", [])
            if survivors:
                from dlightrag.engine.rag.retrieval.provenance import (
                    hydrate_lightrag_chunk_provenance,
                )

                await hydrate_lightrag_chunk_provenance(stores, survivors, cache=provenance_cache)

        # --- Step 3: Enrich chunks with document metadata ---
        await self._enrich_chunks_with_metadata(kg_result)
        kg_result.trace["metadata_enriched"] = True

        # --- Step 4: Canonicalize reference_id across all merged chunks ---
        # Required so fused chunks get stable doc-level IDs and become citable
        # as [ref-chunk_idx].
        from dlightrag.engine.rag.retrieval.references import (
            canonicalize_reference_ids,
            tag_context_workspace,
        )

        kg_result.contexts["chunks"] = canonicalize_reference_ids(
            kg_result.contexts.get("chunks", [])
        )
        tag_context_workspace(kg_result.contexts, self.workspace_id)
        kg_result.trace["workspace"] = self.workspace_id

        return kg_result

    async def aread_passage(
        self,
        *,
        chunk_id: str | None = None,
        full_doc_id: str | None = None,
        chunk_order_index: int | None = None,
        window: int = 2,
    ) -> RetrievalResult:
        """Read a visibility-guarded window of adjacent chunks from one document.

        Supports deep reading of surrounding pages, tables, or sections around a
        chunk returned by ``aretrieve``, with full provenance hydration and
        document metadata enrichment.
        """
        self._ensure_initialized()
        if self._lightrag_stores is None or self._metadata_index is None:
            raise RuntimeError("Corpus stores not initialized")
        if not await self._metadata_index.has_visible_documents():
            return RetrievalResult(
                trace={
                    "workspace": self.workspace_id,
                    "workspaces": [self.workspace_id],
                    "workspace_empty": True,
                    "passage_read": True,
                }
            )

        rows = await self._lightrag_stores.read_chunk_window(
            chunk_id=chunk_id,
            full_doc_id=full_doc_id,
            chunk_order_index=chunk_order_index,
            window=window,
        )
        chunks: list[dict[str, Any]] = []
        for row in rows:
            cid = row.get("id") or row.get("chunk_id")
            if not cid:
                continue
            chunk: dict[str, Any] = {
                "chunk_id": str(cid),
                "reference_id": "",
                "file_path": str(row.get("file_path") or ""),
                "content": str(row.get("content") or ""),
            }
            if row.get("full_doc_id"):
                chunk["full_doc_id"] = str(row["full_doc_id"])
            if row.get("chunk_order_index") is not None:
                chunk["chunk_order_index"] = int(row["chunk_order_index"])
            for key in ("sidecar", "sidecar_location", "page_number"):
                if row.get(key) is not None:
                    chunk[key] = row[key]
            chunks.append(chunk)

        result = RetrievalResult(
            contexts={"chunks": chunks, "entities": [], "relationships": []},
            trace={
                "workspace": self.workspace_id,
                "workspaces": [self.workspace_id],
                "passage_read": True,
                "anchor_chunk_id": chunk_id,
                "full_doc_id": full_doc_id or (chunks[0].get("full_doc_id") if chunks else None),
                "chunk_order_index": chunk_order_index,
                "window": window,
                "returned_chunk_count": len(chunks),
            },
        )
        if chunks:
            from dlightrag.engine.rag.retrieval.provenance import (
                ProvenanceCache,
                hydrate_lightrag_chunk_provenance,
            )
            from dlightrag.engine.rag.retrieval.references import (
                canonicalize_reference_ids,
                tag_context_workspace,
            )

            await hydrate_lightrag_chunk_provenance(
                self._lightrag_stores,
                chunks,
                include_image_data=True,
                cache=ProvenanceCache(),
            )
            await self._enrich_chunks_with_metadata(result)
            result.trace["metadata_enriched"] = True
            result.contexts["chunks"] = canonicalize_reference_ids(result.contexts["chunks"])
            tag_context_workspace(result.contexts, self.workspace_id)
        return result

    async def _rerank_retrieval_chunks(
        self,
        query: str,
        result: RetrievalResult,
        rerank: Reranker | None,
        *,
        top_k: int | None,
        chunk_top_k: int | None,
    ) -> None:
        chunks = result.contexts.get("chunks", [])
        result.trace.setdefault("reranked_chunk_count", 0)
        if not chunks:
            logger.info("[Rerank] skipped: chunks=0 reason=no_chunks")
            return

        limit = chunk_top_k or top_k or len(chunks)
        from dlightrag.engine.rag.retrieval.rerank_fallback import rerank_with_fallback

        outcome = await rerank_with_fallback(
            query=query,
            chunks=chunks,
            top_k=limit,
            rerank_func=rerank.func if rerank is not None else None,
        )
        result.contexts["chunks"] = outcome.chunks
        result.trace["reranked_chunk_count"] = len(outcome.chunks)
        if rerank is None:
            logger.info(
                "[Rerank] skipped: chunks=%d limit=%d reason=no_function", len(chunks), limit
            )
            return
        if outcome.error_type:
            result.trace["rerank_error_type"] = outcome.error_type
            if outcome.failed_batch is not None:
                result.trace["rerank_failed_batch"] = outcome.failed_batch
            return
        top_score = outcome.chunks[0].get("rerank_score") if outcome.chunks else None
        logger.info(
            "[Rerank] strategy=%s model=%s input_chunks=%d limit=%d output_chunks=%d top_score=%s",
            rerank.strategy,
            rerank.model,
            len(chunks),
            limit,
            result.trace["reranked_chunk_count"],
            top_score,
        )

    async def aget_visual_asset(
        self, chunk_id: str, *, size: VisualAssetSize = "full"
    ) -> Any | None:
        """Resolve a chunk image asset for API/Web image routes."""
        self._ensure_initialized()
        if self._visual_asset_resolver is None:
            return None
        if size == "thumb":
            return await self._visual_asset_resolver.resolve_thumbnail(
                chunk_id,
                max_px=self.settings.thumb_max_px,
            )
        if size == "full":
            return await self._visual_asset_resolver.resolve(chunk_id)
        raise ValueError("size must be 'full' or 'thumb'")

    async def _enrich_chunks_with_metadata(self, result: RetrievalResult) -> None:
        """Inject document metadata into chunk contexts.

        Looks up each chunk's LightRAG full_doc_id in the metadata index and merges
        its non-empty descriptive fields, minus ``_SKIP``'s bookkeeping, and the
        owner's custom metadata into the chunk's metadata dict. The source uri,
        download locator and stored file name ride along for citations; the
        evidence renderer keeps them from the model.
        """
        _SKIP = _INTERNAL_FIELDS | frozenset(
            {
                "source_uri",
                "file_extension",
                "filename",
                "filename_stem",
                "ingested_at",
                "custom_metadata",
            }
        )

        chunks = result.contexts.get("chunks", [])
        if not chunks:
            return

        # Collect unique LightRAG full_doc_id values. Retrieval adapters must
        # propagate this identity; file_path lookup is for deletion/cleanup, not
        # answer-time enrichment.
        doc_meta: dict[str, dict[str, Any]] = {}
        for chunk in chunks:
            doc_id = chunk.get("full_doc_id") or chunk.get("_full_doc_id")
            if doc_id:
                doc_meta.setdefault(str(doc_id), {})

        idx = self._metadata_index
        if idx is None or not doc_meta:
            return

        try:
            fetched = await idx.get_many(list(doc_meta))
        except Exception as exc:  # noqa: BLE001 - a search result stands without its metadata
            logger.warning(
                "Chunk metadata lookup failed (%s); the results go without it", type(exc).__name__
            )
            fetched = {}

        for doc_id, meta in fetched.items():
            fetched_meta = {
                k: v for k, v in meta.items() if k not in _SKIP and v is not None and v != ""
            }
            custom = meta.get("custom_metadata")
            if isinstance(custom, dict):
                # User metadata is the reason the column exists: the model sees it.
                fetched_meta.update(custom)
            source_uri = meta.get("source_uri")
            download_locator = meta.get("download_locator")
            if isinstance(source_uri, str) and source_uri:
                fetched_meta["source_uri"] = source_uri
            if isinstance(download_locator, str) and download_locator:
                fetched_meta["source_download_locator"] = download_locator
            display_name = meta.get("filename")
            if isinstance(display_name, str) and display_name:
                fetched_meta["source_file_name"] = display_name
            if fetched_meta:
                doc_meta[doc_id] = fetched_meta

        # Inject into each chunk's metadata field
        for chunk in chunks:
            doc_id = chunk.get("full_doc_id") or chunk.get("_full_doc_id")
            fetched_meta = doc_meta.get(str(doc_id)) if doc_id else None
            if fetched_meta:
                existing = chunk.get("metadata") or {}
                existing.update(fetched_meta)
                chunk["metadata"] = existing

    # === METADATA API ===

    async def aget_metadata(self, doc_id: str) -> dict[str, Any]:
        """Get document metadata by ID."""
        result = await self._metadata_index.get(doc_id)  # type: ignore[union-attr]
        if not ingest_finalization_complete(result):
            return {}
        return {key: value for key, value in result.items() if key not in _INTERNAL_FIELDS}

    async def aupdate_metadata(
        self,
        doc_id: str,
        data: dict[str, Any],
    ) -> None:
        """Update (merge) document metadata."""
        self._require_writer("metadata update")
        from dlightrag.engine.rag.retrieval.metadata_fields import normalize_user_metadata

        if self._metadata_index is None:
            raise RuntimeError("Metadata index not initialized")
        normalized = normalize_user_metadata(data)
        if not await self._metadata_index.is_visible(doc_id):
            raise KeyError(doc_id)
        updated = await self._metadata_index.merge_custom_metadata(
            doc_id,
            {
                **normalized.system,
                "custom_metadata": normalized.custom_metadata,
            },
        )
        if not updated:
            raise KeyError(doc_id)

    # === FILE MANAGEMENT API ===

    async def _iter_failed_doc_pages(self) -> AsyncIterator[list[dict[str, Any]]]:
        """Yield full failed-document presentation rows one bounded page at a time."""
        if self._lightrag_stores is None:
            return

        from lightrag.base import DocStatus

        async for scheduled in self._lightrag_stores.iter_doc_status_pages((DocStatus.FAILED,)):
            doc_ids = list(scheduled)
            full_rows = await self._lightrag_stores.get_full_doc_statuses(doc_ids)
            missing = set(doc_ids).difference(full_rows)
            if missing:
                raise RuntimeError(
                    f"document-status rows disappeared during failed listing: {sorted(missing)}"
                )
            yield [
                {
                    "doc_id": doc_id,
                    "file_path": full_rows[doc_id].file_path or "",
                    "error": full_rows[doc_id].error_msg or full_rows[doc_id].content_summary,
                    "updated_at": str(full_rows[doc_id].updated_at),
                }
                for doc_id in doc_ids
            ]

    async def aretryable_document_ids(self) -> tuple[str, ...]:
        """Snapshot FAILED plus PROCESSED-but-unfinalized Product Documents."""
        self._require_writer("failed-document retry")
        self._ensure_initialized()
        if self._lightrag_stores is None or self._metadata_index is None:
            raise RuntimeError("retry document stores are unavailable")
        from lightrag.base import DocStatus

        cohort: list[str] = []
        async for rows in self._lightrag_stores.iter_doc_status_pages(
            (DocStatus.FAILED, DocStatus.PROCESSED)
        ):
            full = await self._lightrag_stores.get_full_doc_statuses(list(rows))
            unsettled = [doc_id for doc_id, row in full.items() if lightrag_status(row) != "failed"]
            # The publication marker is the finalization marker, so one
            # set-wise read settles the whole page.
            finalized = (
                await self._metadata_index.visible_subset(unsettled) if unsettled else frozenset()
            )
            cohort.extend(
                doc_id
                for doc_id, row in full.items()
                if lightrag_status(row) == "failed" or doc_id not in finalized
            )
        return tuple(dict.fromkeys(cohort))

    async def aretry_failed_docs(
        self,
        *,
        cohort_doc_ids: Sequence[str] | None = None,
        cohort_callback: Callable[[tuple[str, ...]], Awaitable[None]] | None = None,
        outcome_callback: Callable[[str, str, dict[str, Any]], Awaitable[None]] | None = None,
        track_id: str | None = None,
    ) -> dict[str, Any]:
        """Retry one frozen FAILED cohort and report compact per-document outcomes.

        Admitted documents replay together, up to ``_RETRY_BATCH_SIZE`` per
        pipeline pass. A replay that may retire another cohort document's row
        settles before that document is read, and replays that may retire the
        same owner never share a pass, so every recorded outcome matches a
        one-document-at-a-time retry.

        A document that cannot be replayed fails with the reason, even one
        LightRAG processed but DlightRAG never finalized: its remote source
        cannot be downloaded, its source file is gone, or its source metadata is
        incomplete or invalid. Nothing was replayed, so it keeps its state.

        ``RetryOutcomeUncertainError`` ends the retry. Raised by a document's
        preflight, it first replays the documents already admitted, as a
        one-at-a-time retry would; raised while a pass prepares, runs, or
        settles its documents, it drops that pass's unrecorded outcomes.
        ``ParserUnavailableError`` from a pass, which has settled its documents,
        ends it the same way. Retrying the same cohort converges either way: a
        document an interrupted pass committed settles from its finalization
        marker, and the others replay.
        """
        self._require_writer("failed-document retry")
        self._ensure_initialized()

        if cohort_doc_ids is None:
            entries = [entry async for page in self._iter_failed_doc_pages() for entry in page]
        else:
            entries = await self._retry_cohort_entries(cohort_doc_ids)
        entries = list({str(entry.get("doc_id")): entry for entry in entries}.values())
        cohort = tuple(str(entry["doc_id"]) for entry in entries)
        if cohort_callback is not None:
            # The durable coordinator seals the complete cohort before the
            # first destructive retry starts.
            await cohort_callback(cohort)

        succeeded_count = 0
        failed_count = 0
        details_truncated = False
        # Each detail list is bounded, and keeps the documents earliest in the
        # cohort whatever order outcomes settle in: a shared pass settles its
        # replays after the documents preflight settles, while callers read the
        # details of the cohort's leading documents.
        positions = {doc_id: index for index, doc_id in enumerate(cohort)}
        sequence = itertools.count()
        details: dict[str, list[tuple[int, int, dict[str, Any]]]] = {
            "succeeded": [],
            "failed": [],
        }

        async def record(doc_id: str, outcome: str, detail: dict[str, Any]) -> None:
            nonlocal details_truncated, failed_count, succeeded_count
            if outcome_callback is not None:
                await outcome_callback(doc_id, outcome, detail)
            if outcome == "succeeded":
                succeeded_count += 1
            else:
                failed_count += 1
            kept = details["succeeded" if outcome == "succeeded" else "failed"]
            position = positions.get(doc_id, len(cohort))
            heapq.heappush(kept, (-position, next(sequence), detail))
            if len(kept) > _RETRY_DETAIL_LIMIT:
                heapq.heappop(kept)  # the latest cohort position
                details_truncated = True

        def cohort_ordered(kept: list[tuple[int, int, dict[str, Any]]]) -> list[dict[str, Any]]:
            return [detail for _position, _sequence, detail in sorted(kept, reverse=True)]

        pending: list[_RetryRequest] = []
        # Locators whose owners a pending replay may retire, and those of the
        # replays settled since the current metadata window was read.
        claimed: set[str] = set()
        replayed: set[str] = set()
        window: Mapping[str, Any] | None = None

        async def replay_pending() -> None:
            if not pending:
                return
            requests = tuple(pending)
            pending.clear()
            replayed.update(claimed)
            claimed.clear()
            outcomes = await self._aingest_retry_requests(requests, track_id=track_id)
            for request, outcome in zip(requests, outcomes, strict=True):
                await self._settle_retry_outcome(request, outcome, record)

        async def read_metadata(doc_id: str) -> object:
            if self._metadata_index is None:
                return None
            try:
                return await self._metadata_index.get(doc_id)
            except Exception as exc:  # noqa: BLE001 - preflight settles the read failure
                return exc

        for position, entry in enumerate(entries):
            doc_id = str(entry["doc_id"])
            if position % _RETRY_BATCH_SIZE == 0:
                window = await self._retry_metadata_window(
                    entries[position : position + _RETRY_BATCH_SIZE]
                )
                replayed.clear()
            metadata = window.get(doc_id) if window is not None else await read_metadata(doc_id)
            locator = _metadata_download_locator(metadata)
            if locator in claimed:
                await replay_pending()
                metadata = await read_metadata(doc_id)
            elif window is not None and locator in replayed:
                metadata = await read_metadata(doc_id)
            try:
                request = await self._retry_preflight(entry, metadata, record)
            except RetryOutcomeUncertainError:
                # Documents admitted before the uncertain one still replay, as
                # they would have one at a time. (An uncertain pass cannot do
                # the same for its own documents; see the docstring.)
                await replay_pending()
                raise
            if request is None:
                continue
            if claimed.intersection(request.ownership_locators):
                await replay_pending()
            pending.append(request)
            claimed.update(request.ownership_locators)
            if len(pending) >= _RETRY_BATCH_SIZE:
                await replay_pending()
        await replay_pending()

        retried = len(entries)
        if retried == 0:
            return {"retried": 0, "succeeded": 0, "failed": 0, "results": []}
        return {
            "retried": retried,
            "succeeded": succeeded_count,
            "failed": failed_count,
            "succeeded_docs": cohort_ordered(details["succeeded"]),
            "failed_docs": cohort_ordered(details["failed"]),
            "details_truncated": details_truncated,
        }

    async def _retry_metadata_window(
        self, entries: Sequence[Mapping[str, Any]]
    ) -> Mapping[str, Any] | None:
        """Read one window's metadata rows at once; None reads each row alone."""
        if self._metadata_index is None:
            return {}
        try:
            return await self._metadata_index.get_many([str(entry["doc_id"]) for entry in entries])
        except Exception as exc:  # noqa: BLE001 - each document then settles its own read
            # Storage errors can echo connection details, so only the type is logged.
            logger.warning("Failed to load a retry metadata window (%s)", type(exc).__name__)
            return None

    async def _retry_preflight(
        self,
        entry: Mapping[str, Any],
        metadata: object,
        record: Callable[[str, str, dict[str, Any]], Awaitable[None]],
    ) -> _RetryRequest | None:
        """Settle an entry that needs no replay, or admit its same-ID replay.

        ``metadata`` is the entry's metadata row, or the exception its read
        raised.
        """
        doc_id = str(entry["doc_id"])
        file_path = str(entry.get("file_path") or "")
        recovered_processed = str(entry.get("status") or "") == "processed"

        async def preflight_failure(reason: str, **detail: str) -> None:
            # Waiting cannot complete source metadata or bring a source file
            # back, so even a processed document fails; it keeps its state,
            # unpublished.
            await record(doc_id, "failed", {"doc_id": doc_id, **detail, "reason": reason})

        # A pending durable item with PROCESSED LightRAG status may have
        # crashed before required DlightRAG finalization. A durable complete
        # marker proves success without requiring the source to still exist;
        # incomplete/legacy markers re-enter the same-ID finalization seam.
        # While the marker cannot be read, such an item may already be a
        # complete commit, so its outcome is uncertain.
        if self._metadata_index is None:
            if recovered_processed:
                raise RetryOutcomeUncertainError("source metadata unavailable")
            await preflight_failure("source metadata unavailable")
            return None
        if isinstance(metadata, Exception):
            logger.warning("Failed to load retry metadata for doc_id=%s", doc_id)
            if recovered_processed:
                raise RetryOutcomeUncertainError(
                    "retry finalization metadata read failed"
                ) from metadata
            await preflight_failure("source metadata unavailable")
            return None
        if not isinstance(metadata, Mapping):
            await preflight_failure("source metadata incomplete")
            return None
        if recovered_processed and ingest_finalization_complete(metadata):
            await record(
                doc_id,
                "succeeded",
                {"doc_id": doc_id, "file_path": file_path, "replacement_count": 1},
            )
            return None
        source_uri = metadata.get("source_uri")
        download_locator = metadata.get("download_locator")
        stored_filename = metadata.get("filename")
        if (
            not isinstance(source_uri, str)
            or not source_uri
            or not isinstance(download_locator, str)
            or not download_locator
            or not isinstance(stored_filename, str)
            or not stored_filename
        ):
            await preflight_failure("source metadata incomplete")
            return None

        try:
            display_filename = _retry_display_filename(stored_filename)
            source_type, _ = self._validate_retry_source_contract(source_uri, download_locator)
            resolve_source_options(
                source_type,
                metadata.get(SOURCE_RETRIEVAL_OPTIONS_FIELD),
                default_s3_region=self.settings.s3_region,
            )
            ownership_locators = self._retry_ownership_locators(
                source_type=source_type,
                source_uri=validate_source_uri(source_uri),
                download_locator=download_locator,
                display_filename=display_filename,
            )
        except FileNotFoundError:
            await preflight_failure(
                _SOURCE_FILE_MISSING_REASON, identifier=safe_source_filename(stored_filename)
            )
            return None
        except OSError, TypeError, ValueError:
            await preflight_failure("source metadata invalid")
            return None

        return _RetryRequest(
            doc_id=doc_id,
            file_path=file_path,
            source_uri=source_uri,
            download_locator=download_locator,
            display_filename=display_filename,
            retry_metadata=self._allowed_retry_metadata(metadata),
            ownership_locators=ownership_locators,
        )

    async def _aingest_retry_requests(
        self,
        requests: Sequence[_RetryRequest],
        *,
        track_id: str | None,
    ) -> list[Mapping[str, Any] | Exception]:
        """Replay admitted retries through one shared pipeline pass.

        Each outcome is the document's ingest result or the exception its
        replay raised. When the shared pass itself fails, every document
        replays alone, so one bad document cannot fail the others with it.
        ``RetryOutcomeUncertainError`` from any document's preparation, the
        pass, or a lone replay propagates at once, and the pass's other
        outcomes are dropped with it; so does ``ParserUnavailableError`` from
        the pass or a lone replay, since the others would meet the same outage.
        """
        outcomes: list[Mapping[str, Any] | Exception] = [_NO_RETRY_RESULT] * len(requests)
        admitted: list[tuple[int, PreparedIngestFile]] = []
        replay_alone = False
        async with AsyncExitStack() as cleanup:
            for index, request in enumerate(requests):
                try:
                    item = await self._prepare_retry_item(
                        request.source_uri,
                        request.download_locator,
                        request.display_filename,
                        request.retry_metadata,
                        cleanup=cleanup,
                    )
                except RetryOutcomeUncertainError:
                    raise
                except Exception as exc:  # noqa: BLE001 - settled per document
                    outcomes[index] = exc
                else:
                    admitted.append((index, item))
            if admitted:
                try:
                    batch = await self._require_ingestion_engine().aingest_files(
                        [item for _index, item in admitted], replace=False, track_id=track_id
                    )
                except RetryOutcomeUncertainError, ParserUnavailableError:
                    raise
                except Exception as exc:  # noqa: BLE001 - settled per document
                    if len(admitted) == 1:
                        outcomes[admitted[0][0]] = exc
                    else:
                        logger.warning(
                            "Shared retry pass failed (%s); replaying %d documents one at a time",
                            type(exc).__name__,
                            len(admitted),
                        )
                        replay_alone = True
                else:
                    if len(admitted) == 1:
                        outcomes[admitted[0][0]] = self._single_file_result(batch)
                    else:
                        results = {
                            result["doc_id"]: result
                            for result in batch.get("results") or ()
                            if isinstance(result, dict) and isinstance(result.get("doc_id"), str)
                        }
                        for index, _item in admitted:
                            outcomes[index] = results.get(requests[index].doc_id, _NO_RETRY_RESULT)
        if replay_alone:
            for index, _item in admitted:
                request = requests[index]
                try:
                    outcomes[index] = await self._aingest_download_locator(
                        request.source_uri,
                        request.download_locator,
                        request.display_filename,
                        request.retry_metadata,
                        track_id=track_id,
                    )
                except RetryOutcomeUncertainError, ParserUnavailableError:
                    raise
                except Exception as exc:  # noqa: BLE001 - settled per document
                    outcomes[index] = exc
        return outcomes

    async def _settle_retry_outcome(
        self,
        request: _RetryRequest,
        outcome: Mapping[str, Any] | Exception,
        record: Callable[[str, str, dict[str, Any]], Awaitable[None]],
    ) -> None:
        """Record one replay's ingest result, or its failure, as the document outcome."""
        doc_id = request.doc_id
        succeeded = {"doc_id": doc_id, "file_path": request.file_path, "replacement_count": 1}
        failed = {
            "doc_id": doc_id,
            **({"file_path": request.file_path} if request.file_path else {}),
            "reason": "retry ingestion failed",
        }
        if isinstance(outcome, Exception):
            logger.warning("Retry failed for doc_id=%s", doc_id)
            authoritative = await self._retry_doc_authoritative_outcome(doc_id)
            if authoritative == "succeeded":
                # Corpus commit won a late finalization/outcome race. Keep
                # durable totals aligned with the authoritative status.
                await record(doc_id, "succeeded", succeeded)
                return
            if isinstance(outcome, _RetrySourceUnavailableError) and authoritative is not None:
                # A source that could not be read replayed nothing: the document
                # keeps its state, unpublished, and stays retryable.
                failed.update(identifier=request.display_filename, reason=outcome.reason)
            elif authoritative != "failed":
                raise RetryOutcomeUncertainError("retry document status is not yet authoritative")
            await record(doc_id, "failed", failed)
            return
        processed = outcome.get("processed")
        if outcome.get("errors") or (isinstance(processed, int | float) and processed < 1):
            await record(doc_id, "failed", failed)
            return
        if self._retry_result_identity(outcome) != doc_id:
            # The parser path fixes the canonical ID before ingestion. An
            # identity-invalid result is not an ambiguous finalization
            # error and must never be reconciled from PROCESSED to success.
            # A reported mismatch may name a pre-existing unrelated doc.
            logger.warning("Retry returned invalid identity for doc_id=%s", doc_id)
            await record(doc_id, "failed", failed)
            return
        await record(doc_id, "succeeded", succeeded)

    async def _retry_doc_authoritative_outcome(
        self, doc_id: str
    ) -> Literal["succeeded", "unfinalized", "failed"] | None:
        """Return the document's authoritative terminal state, or None if it has none.

        ``unfinalized`` is LightRAG ``processed`` without DlightRAG's finalization.
        """
        if self._lightrag_stores is None:
            raise RetryOutcomeUncertainError("retry document status store is unavailable")
        try:
            row = await self._lightrag_stores.get_doc_status(doc_id)
        except Exception as exc:
            raise RetryOutcomeUncertainError("retry document status read failed") from exc
        status = lightrag_status(row)
        if status == "processed":
            if self._metadata_index is None:
                raise RetryOutcomeUncertainError("retry finalization metadata is unavailable")
            try:
                metadata = await self._metadata_index.get(doc_id)
            except Exception as exc:
                raise RetryOutcomeUncertainError("retry finalization metadata read failed") from exc
            return "succeeded" if ingest_finalization_complete(metadata) else "unfinalized"
        if status == "failed":
            return "failed"
        return None

    async def _retry_cohort_entries(self, cohort_doc_ids: Sequence[str]) -> list[dict[str, Any]]:
        """Project named durable items, including already-committed success."""
        doc_ids = tuple(dict.fromkeys(str(doc_id) for doc_id in cohort_doc_ids if doc_id))
        if not doc_ids:
            return []
        if self._lightrag_stores is None:
            raise RetryOutcomeUncertainError("retry document status store is unavailable")
        try:
            rows = await self._lightrag_stores.get_full_doc_statuses(list(doc_ids))
        except Exception as exc:
            raise RetryOutcomeUncertainError("retry cohort status read failed") from exc
        missing = set(doc_ids).difference(rows)
        if missing:
            raise RetryOutcomeUncertainError("retry cohort status rows are incomplete")
        entries: list[dict[str, Any]] = []
        for doc_id in doc_ids:
            row = rows.get(doc_id)
            status = lightrag_status(row)
            entries.append(
                {
                    "doc_id": doc_id,
                    "file_path": str(getattr(row, "file_path", "") or ""),
                    "status": status,
                }
            )
        return entries

    @staticmethod
    def _allowed_retry_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
        allowed: dict[str, Any] = {}
        for key in ("title", "author", "creation_date"):
            value = metadata.get(key)
            if value is not None:
                allowed[key] = value
        custom = metadata.get("custom_metadata")
        if isinstance(custom, Mapping):
            allowed["custom_metadata"] = dict(custom)
        if SOURCE_RETRIEVAL_OPTIONS_FIELD in metadata:
            allowed[SOURCE_RETRIEVAL_OPTIONS_FIELD] = metadata[SOURCE_RETRIEVAL_OPTIONS_FIELD]
        return allowed

    @staticmethod
    def _retry_result_identity(result: Mapping[str, Any]) -> str | None:
        direct = result.get("doc_id")
        nested = result.get("results")
        direct_id = direct if isinstance(direct, str) and direct else None
        nested_ids = (
            tuple(
                item["doc_id"]
                for item in nested
                if isinstance(item, Mapping)
                and isinstance(item.get("doc_id"), str)
                and item.get("doc_id")
            )
            if isinstance(nested, list)
            else ()
        )
        if direct_id is not None and not nested_ids:
            accepted = direct_id
        elif direct_id is None and len(nested_ids) == 1:
            accepted = nested_ids[0]
        else:
            accepted = None
        return accepted

    def _validate_retry_source_contract(
        self,
        source_uri: str,
        download_locator: str,
    ) -> tuple[SourceType, dict[str, Any]]:
        from dlightrag.engine.rag.corpus.sources.uri import parse_remote_uri

        stable_source_uri = validate_source_uri(source_uri)
        if not download_locator or "\x00" in download_locator:
            raise ValueError("download locator is invalid")
        source_type, parts = parse_remote_uri(download_locator)
        if source_type == "local":
            self._retry_local_source_path(download_locator)
        else:
            validate_download_uri(download_locator)
        if not stable_source_uri:
            raise ValueError("source identity is invalid")
        return source_type, parts

    def _retry_local_source_path(self, download_locator: str) -> Path:
        """Resolve a local locator to the file it names in this Workspace's corpus directory.

        It names a document's own copy (a local source's, or a retained remote
        source), which LightRAG never moves.
        """
        try:
            resolved = Path(download_locator).resolve()
            resolved.relative_to(self._workspace_input_root().resolve())
        except ValueError:
            raise FileNotFoundError("download locator is unavailable") from None
        if not resolved.is_file():
            raise FileNotFoundError("download locator is unavailable")
        return resolved

    def _require_ingestion_engine(self) -> UnifiedIngestionEngine:
        if self._ingestion_engine is None:
            raise RuntimeError("Ingestion engine not initialized")
        return self._ingestion_engine

    def _retry_ownership_locators(
        self,
        *,
        source_type: str,
        source_uri: str,
        download_locator: str,
        display_filename: str,
    ) -> tuple[str, ...]:
        """Return the locators whose owners one retry replay may retire."""
        if source_type == "local":
            return (download_locator,)
        return self._remote_replacement_locators(
            primary_locator=download_locator,
            source_type=source_type,
            source_uri=source_uri,
            key=display_filename,
        )

    async def _aingest_download_locator(
        self,
        source_uri: str,
        download_locator: str,
        display_filename: str,
        retry_metadata: Mapping[str, Any] | None = None,
        *,
        track_id: str | None = None,
    ) -> dict[str, Any]:
        """Replay one validated locator alone while preserving source provenance."""
        async with AsyncExitStack() as cleanup:
            item = await self._prepare_retry_item(
                source_uri,
                download_locator,
                display_filename,
                retry_metadata,
                cleanup=cleanup,
            )
            result = await self._require_ingestion_engine().aingest_files(
                [item], replace=False, track_id=track_id
            )
        return self._single_file_result(result)

    async def _prepare_retry_item(
        self,
        source_uri: str,
        download_locator: str,
        display_filename: str,
        retry_metadata: Mapping[str, Any] | None,
        *,
        cleanup: AsyncExitStack,
    ) -> PreparedIngestFile:
        """Materialize one retry locator as same-ID parser input.

        A remote source is downloaded to a transient parser file; ``cleanup``
        removes that file and closes its adapter once the replay settles. A
        source that cannot be read raises ``_RetrySourceUnavailableError``.
        """
        try:
            source_type, parts = self._validate_retry_source_contract(source_uri, download_locator)
        except FileNotFoundError as exc:
            raise _RetrySourceUnavailableError(_SOURCE_FILE_MISSING_REASON) from exc
        stable_source_uri = validate_source_uri(source_uri)
        replacement_doc_ids, replacement_ownership = await self._retry_replacement_owners(
            download_locators=self._retry_ownership_locators(
                source_type=source_type,
                source_uri=stable_source_uri,
                download_locator=download_locator,
                display_filename=display_filename,
            ),
            source_uri=stable_source_uri,
        )
        self._require_ingestion_engine()

        raw_title = retry_metadata.get("title") if retry_metadata else None
        raw_author = retry_metadata.get("author") if retry_metadata else None
        title = raw_title if isinstance(raw_title, str) else None
        author = raw_author if isinstance(raw_author, str) else None
        user_metadata: dict[str, Any] = {}
        custom_metadata = retry_metadata.get("custom_metadata") if retry_metadata else None
        if isinstance(custom_metadata, Mapping):
            user_metadata.update(
                (key, value) for key, value in custom_metadata.items() if isinstance(key, str)
            )
        if retry_metadata and retry_metadata.get("creation_date") is not None:
            user_metadata["creation_date"] = retry_metadata["creation_date"]

        if source_type == "local":
            try:
                parser_path = self._retry_local_source_path(download_locator)
            except FileNotFoundError as exc:
                raise _RetrySourceUnavailableError(_SOURCE_FILE_MISSING_REASON) from exc
            return PreparedIngestFile(
                parser_path=parser_path,
                source_uri=stable_source_uri,
                download_locator=download_locator,
                display_filename=display_filename,
                title=title,
                author=author,
                metadata=user_metadata,
                replacement_doc_ids=replacement_doc_ids,
                replacement_ownership=replacement_ownership,
            )

        # Replays with ``replace=False``; the adapter and transient parser
        # source are cleaned up either way.
        source_options = resolve_source_options(
            source_type,
            retry_metadata.get(SOURCE_RETRIEVAL_OPTIONS_FIELD) if retry_metadata else None,
            default_s3_region=self.settings.s3_region,
        )
        common_fields: dict[str, Any] = {
            "filename": display_filename,
            "source_uri": stable_source_uri,
            "title": title,
            "author": author,
            "metadata": user_metadata,
        }
        factory = RemoteSourceFactory(self.settings)
        try:
            if source_type == "url":
                document = IngestDocument(
                    url=download_locator, download_uri=download_locator, **common_fields
                )
                url_source = factory.url(
                    documents=[
                        _source_document_from_manifest(document, key=cast(str, document.url))
                    ]
                )
                cleanup.push_async_callback(_aclose_retry_source, url_source)
                # The adapter keys its document by file name rather than by URL, so
                # the retry fetches the document the adapter keyed.
                (source_document,) = [item async for item in url_source.aiter_documents()]
                source: AsyncDataSource = url_source
            else:
                object_key = str(
                    parts["blob_path"] if source_type == "azure_blob" else parts["key"]
                )
                document = IngestDocument(key=object_key, **common_fields)
                source_document = _source_document_from_manifest(document, key=object_key)
                if source_type == "s3":
                    source = factory.s3(
                        str(parts["bucket"]),
                        source_options or SourceRetrievalOptions(self.settings.s3_region),
                    )
                else:
                    source = factory.azure(str(parts["container_name"]))
                cleanup.push_async_callback(_aclose_retry_source, source)
            prepared = await self._download_remote_to_prepared_item(
                source=source,
                document=source_document,
                source_uri=stable_source_uri,
                download_locator=download_locator,
                retain_source_file=False,
                source_options=source_options,
            )
        except Exception as exc:
            # As on first ingestion, the remote server is the caller's source, and
            # a fetch that fails, even for a moment, fails this document.
            logger.warning(
                "Downloading %s for a retry failed (%s)", display_filename, type(exc).__name__
            )
            raise _RetrySourceUnavailableError(_DOWNLOAD_FAILURE_REASON) from exc
        cleanup.push_async_callback(asyncio.to_thread, _remove_remote_parser_sources, [prepared])
        return dataclass_replace(
            prepared,
            replacement_doc_ids=replacement_doc_ids,
            replacement_ownership=replacement_ownership,
        )

    async def adelete_files(
        self,
        *,
        file_paths: list[str] | None = None,
        filenames: list[str] | None = None,
        dry_run: bool = False,
    ) -> list[dict[str, Any]]:
        """Unified file deletion — DB records and physical files."""
        if not dry_run:
            self._require_writer("file deletion")
        self._ensure_initialized()
        from dlightrag.engine.rag.corpus.ingestion.cleanup import (
            cascade_delete,
            collect_deletion_context,
            remove_deleted_files,
        )

        identifiers = [*(file_paths or []), *(filenames or [])]
        results: list[dict[str, Any]] = []
        for identifier in identifiers:
            ctx = await collect_deletion_context(
                identifier=identifier,
                metadata_index=self._metadata_index,
                doc_status_lookup=self._doc_status_lookup,
            )
            if dry_run:
                results.append(
                    {
                        "identifier": identifier,
                        "status": "would_delete" if ctx.doc_ids else "not_found",
                        "dry_run": True,
                        "docs_deleted": 0,
                        "errors": [],
                        "matched_doc_ids": sorted(ctx.doc_ids),
                        "matched_file_paths": sorted(ctx.file_paths),
                        "sources_used": list(ctx.sources_used),
                    }
                )
                continue

            stats = await cascade_delete(
                ctx=ctx,
                lightrag=self._lightrag,
                metadata_index=self._metadata_index,
            )
            outcomes = [
                dict(item) for item in stats.get("outcomes") or () if isinstance(item, Mapping)
            ]
            outcome_states = {str(item.get("status") or "") for item in outcomes}
            if not ctx.doc_ids:
                status = "not_found"
            elif "waiting_for_repair" in outcome_states:
                status = "waiting_for_repair"
            elif "failed" in outcome_states or "rejected" in outcome_states:
                status = "rejected"
            else:
                try:
                    removed = await asyncio.to_thread(
                        remove_deleted_files,
                        ctx.file_paths,
                        str(self.settings.input_root / self.workspace_id),
                    )
                    stats["files_removed"] = removed
                    status = "deleted"
                except OSError:
                    stats.setdefault("errors", []).append("Physical source cleanup is ambiguous")
                    status = "waiting_for_repair"

            results.append({"identifier": identifier, "status": status, **stats})
        return results


async def _aiter_chunks[T](
    items: Iterable[T] | AsyncIterable[T],
    size: int,
) -> AsyncIterator[tuple[int, list[T]]]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    batch_index = 0
    window: list[T] = []
    async for item in _aiter_items(items):
        window.append(item)
        if len(window) >= size:
            yield batch_index, window
            batch_index += 1
            window = []
    if window:
        yield batch_index, window


async def _aiter_items[T](items: Iterable[T] | AsyncIterable[T]) -> AsyncIterator[T]:
    if isinstance(items, AsyncIterable):
        async for item in items:
            yield item
        return
    for item in items:
        yield item


async def _aclose_source(source: object) -> None:
    """Close one source adapter, whether its ``aclose`` is a coroutine or not."""
    close = getattr(source, "aclose", None)
    if close is not None:
        result = close()
        if isawaitable(result):
            await result


async def _aclose_retry_source(source: object) -> None:
    """Close a retry's source adapter; a failed close never changes an outcome."""
    try:
        await _aclose_source(source)
    except Exception as exc:  # noqa: BLE001 - the replay has already settled
        logger.warning("Failed to close a retry source adapter (%s)", type(exc).__name__)


def _remove_remote_parser_sources(items: list[PreparedIngestFile]) -> None:
    for item in items:
        discard_parser_input(item.parser_path)


__all__ = ["WorkspaceRag"]
