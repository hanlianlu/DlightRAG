# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""DlightRAG offline vector storage rebuild command.

The embedding a rebuild embeds with is the Model Bindings head's, read through the registry the
services use (ADR 0127), and a rebuild that finishes records it as each target's embedding
baseline, which is what the publication check and LightRAG's start compare the corpus with.

A rebuild holds the vector-rebuild lock exclusively while it runs, so it is refused while a
writer (the API or MCP service) is up, and no writer starts beside it; a check takes nothing and
only reports how many writer sessions hold the lock.
"""

import argparse
import asyncio
import logging
import os
import sys
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from types import SimpleNamespace
from typing import Any, Literal

import asyncpg
from dlightrag_memory.ports import vector_space
from dlightrag_memory.postgres import EmbeddingRebuildStats, PostgresMemoryStore
from dlightrag_observability.otlp import OtlpTelemetry
from lightrag.base import DocStatus
from lightrag.config_store import resolve_configuration_storage
from lightrag.kg.working_dir_lock import release_working_dir_lock
from lightrag.namespace import NameSpace
from lightrag.tools.rebuild_vdb import DEFAULT_BATCH_SIZE, RebuildTool
from lightrag.utils import get_env_value

from dlightrag.adapters.postgres.core._connection import pg_connection_kwargs
from dlightrag.adapters.postgres.core._pool import pg_pool
from dlightrag.adapters.postgres.corpus.corpus import chunk_vector_store
from dlightrag.adapters.postgres.corpus.lightrag_environment import (
    apply_lightrag_environment,
    lightrag_backend_env,
)
from dlightrag.adapters.postgres.corpus.lightrag_storage import (
    DOC_STATUS_STORAGE,
    GRAPH_STORAGE,
    KV_STORAGE,
    VECTOR_STORAGE,
    verify_lightrag_storage_implementations,
)
from dlightrag.adapters.postgres.held_embeddings import PGHeldEmbeddings
from dlightrag.adapters.postgres.rebuild_bm25 import canonical_workspace_config, run_rebuild_bm25
from dlightrag.adapters.postgres.standalone_registry import standalone_registry
from dlightrag.adapters.postgres.vector_rebuild_lock import (
    VectorRebuildLockHeldError,
    exclusive_rebuild,
    lock_connection,
    writer_sessions,
)
from dlightrag.application.config.loading import get_config, load_config, set_config
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.errors import ApplicationError
from dlightrag.application.settings.projections import rag_settings
from dlightrag.engine.ai.embedding import create_embedding_model
from dlightrag.engine.ai.providers.base import provider_usage_buckets
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import EmbeddingSettings
from dlightrag.engine.ai.telemetry import SPAN_TYPES, Telemetry
from dlightrag.engine.dependencies import classify_transient_dependency
from dlightrag.engine.rag.corpus.ingestion.document_embedding import (
    build_document_embedder,
    resolve_direct_image_embedding_enabled,
)
from dlightrag.engine.rag.corpus.ingestion.engine import UnifiedIngestionEngine
from dlightrag.engine.rag.corpus.ingestion.paths import workspace_input_root
from dlightrag.engine.rag.lightrag.models import build_lightrag_embedding
from dlightrag.engine.rag.lightrag.stores import LightRAGStores
from dlightrag.engine.rag.workspace.settings import RagSettings

logger = logging.getLogger(__name__)

RebuildTarget = Literal["check", "graph", "chunks", "all"]

_PROVIDER_UNAVAILABLE_EXIT = (
    "Nothing was rebuilt: the embedding provider failed transiently while confirming "
    "the image/fusion embedding that fused visual vectors need. Run the same command "
    "again once the provider is reachable."
)
_RESTORATION_FAILED = (
    "The chunk vectors were rebuilt, but the fused visual vectors were not all restored, so "
    "the chunks' baseline was not recorded and the corpus still refuses this embedding at its "
    "start. Run the same command again."
)
_STOP_WRITERS = "docker compose stop dlightrag-api dlightrag-mcp"
_WRITERS_RUNNING = (
    "Nothing was rebuilt: the vector-rebuild lock is held, by a running service (the API and MCP "
    "services hold it for as long as they run) or by another rebuild. Stop the writers "
    f"({_STOP_WRITERS}), then run the same command again."
)
_NO_BINDINGS = (
    "No Model Bindings are published, so there is no embedding to rebuild with; "
    "publish them first (Settings, or dlightrag-models apply)."
)
_UNREADABLE_BINDINGS = (
    "The published Model Bindings are in a form this release cannot read, so there is no "
    "embedding to rebuild with; publish them again (Settings, or dlightrag-models apply)."
)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for `dlightrag-rebuild-vdb`."""
    parser = argparse.ArgumentParser(
        description="Offline DlightRAG vector storage rebuild command",
        suggest_on_error=True,
    )
    parser.add_argument("--env-file", help="Path to .env configuration file")
    parser.add_argument(
        "--target",
        choices=("check", "graph", "chunks", "all"),
        default="check",
        help=(
            "What to run: check graph->VDB consistency, rebuild graph vectors, "
            "rebuild chunk vectors, or rebuild all vector storages."
        ),
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm that DlightRAG and other writers are stopped for destructive rebuilds.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Source records per rebuild batch (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--no-restore-sidecar-alignment",
        action="store_false",
        dest="restore_sidecar_alignment",
        help="Skip DlightRAG direct image-vector restoration after chunks rebuild.",
    )
    parser.set_defaults(restore_sidecar_alignment=True)
    parser.add_argument(
        "--embedding-model",
        help=(
            "Re-embed with this model instead of the Model Bindings head's, on the head's "
            "Connection; publish bindings with it afterwards."
        ),
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        help="The dimension of --embedding-model, where it differs from the head's.",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    """Validate destructive rebuild flags."""
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")
    if args.target != "check" and not args.yes:
        raise SystemExit("--yes is required for rebuild targets; stop DlightRAG first")
    if args.embedding_dim is not None and args.embedding_dim < 1:
        raise SystemExit("--embedding-dim must be >= 1")
    if args.embedding_model is not None and not args.embedding_model.strip():
        raise SystemExit("--embedding-model must name a model")
    if (args.embedding_model is not None or args.embedding_dim is not None) and (
        args.target != "all"
    ):
        raise SystemExit(
            "--embedding-model and --embedding-dim move the whole corpus to another embedding, "
            "so they need --target all"
        )


class DlightRAGRebuildTool(RebuildTool):
    """LightRAG's rebuild tool, configured from DlightRAG's settings and the bindings' embedding.

    Setup is LightRAG's own, so the rebuild opens the configuration storage the corpus records
    its baselines in, holds the working-directory and anchor locks the server's start takes, and
    records the embedding as each target's baseline when that target's rebuild is durable. Only
    what differs is stated here: where the names and the embedding come from, and the two
    document stores a restoration of fused visual vectors reads.
    """

    def __init__(
        self, config: DlightragConfig, *, embedding: EmbeddingSettings, embedding_func: Any
    ) -> None:
        super().__init__(workspace=config.deployment.workspace)
        self.config = config
        self.embedding = embedding
        self.embedding_func = embedding_func
        self.full_docs = None
        self.doc_status = None
        # Whether the chunks' baseline waits for the fused visual vectors to be restored.
        self.hold_chunks_baseline = False
        self._held_chunks: dict[str, Any] | None = None

    def resolve_storage_names(self) -> dict[str, str]:
        return {
            "graph": GRAPH_STORAGE,
            "vector": VECTOR_STORAGE,
            "kv": KV_STORAGE,
            "doc_status": DOC_STATUS_STORAGE,
            # Where the server records baselines: resolved as it resolves it, or a baseline is
            # recorded where nothing reads it.
            "config": resolve_configuration_storage(
                os.environ.get("LIGHTRAG_CONFIG_STORAGE", ""), kv_storage=KV_STORAGE
            ),
        }

    def build_embedding_func(self) -> Any:
        return self.embedding_func

    def build_global_config(self) -> dict[str, Any]:
        if not self.storage_names:
            self.storage_names = self.resolve_storage_names()
        global_config: dict[str, Any] = {
            "working_dir": str(self.config.working_dir_path),
            "kv_storage": self.storage_names["kv"],
            "vector_storage": self.storage_names["vector"],
            "graph_storage": self.storage_names["graph"],
            "workspace": self.workspace,
            "embedding_batch_num": self.embedding.batch_size,
            "vector_db_storage_cls_kwargs": {
                "cosine_better_than_threshold": self.config.corpus.retrieval.vector_cosine_threshold
            },
            "embedding_func": self.embedding_func,
        }

        max_token_size = getattr(self.embedding_func, "max_token_size", None)
        if max_token_size:
            try:
                from lightrag.utils import TiktokenTokenizer

                global_config["tokenizer"] = TiktokenTokenizer(
                    get_env_value("TIKTOKEN_MODEL_NAME", "gpt-4o-mini", str)
                )
                global_config["embedding_token_limit"] = max_token_size
            except Exception as exc:  # noqa: BLE001 - tiktoken's download may fail
                logger.warning("Tokenizer unavailable, skipping truncation: %s", exc)
        return global_config

    async def setup_storages(self) -> bool:
        """LightRAG's storages, then the document stores a fused-vector restoration reads."""
        from lightrag.kg.factory import get_storage_class

        apply_lightrag_environment(self.config)
        verify_lightrag_storage_implementations()
        # The anchor and the directory lock are the server's own: the directory it runs on.
        os.environ["WORKING_DIR"] = str(self.config.working_dir_path)
        if not await super().setup_storages():
            return False

        self.full_docs = get_storage_class(self.storage_names["kv"])(
            namespace=NameSpace.KV_STORE_FULL_DOCS,
            workspace=self.workspace,
            global_config=self.global_config,
            embedding_func=self.embedding_func,
        )
        self.doc_status = get_storage_class(self.storage_names["doc_status"])(
            namespace=NameSpace.DOC_STATUS,
            workspace=self.workspace,
            global_config=self.global_config,
            embedding_func=None,
        )
        try:
            await self.full_docs.initialize()
            await self.doc_status.initialize()
        except Exception as exc:  # noqa: BLE001 - a CLI: it prints why and setup ends
            print(f"Storage initialization failed: {exc}")
            return False
        print(f"- Doc Status:     {self.storage_names['doc_status']}")
        return True

    def all_storages(self) -> list[Any]:
        return [
            storage
            for storage in (*super().all_storages(), self.full_docs, self.doc_status)
            if storage is not None
        ]

    async def finalize_storages(self) -> None:
        for storage in self.all_storages():
            try:
                await storage.finalize()
            except Exception:
                logger.warning("Failed to finalize rebuild storage", exc_info=True)

    def release_locks(self) -> None:
        """Give back the locks setup took, as LightRAG's own run does, after the storages."""
        if self._holds_working_dir:
            self._holds_working_dir = False
            release_working_dir_lock(self.config_dir)
        self.release_anchor_lock()

    async def commit_baseline(self, label: str, stats: dict[str, Any]) -> None:
        """LightRAG's, except that the chunks' baseline waits where fused vectors are restored
        after the rebuild: until then the drawings are not in the space it would record."""
        if label == "chunks" and self.hold_chunks_baseline:
            self._held_chunks = stats
            return
        await super().commit_baseline(label, stats)

    async def commit_held_chunks_baseline(self) -> None:
        held, self._held_chunks = self._held_chunks, None
        if held is not None:
            await super().commit_baseline("chunks", held)


async def restore_sidecar_image_vectors(
    *,
    workspace_id: str,
    settings: RagSettings,
    lightrag: Any,
    stores: Any,
    multimodal_embedder: Any,
    telemetry: Telemetry,
) -> dict[str, int]:
    """Restore DlightRAG direct image vectors after a chunks VDB rebuild."""
    document_embedder = build_document_embedder(
        settings,
        multimodal_embedder,
        image_enabled=True,
    )
    engine = UnifiedIngestionEngine(
        lightrag=lightrag,
        stores=stores,
        metadata_index=None,
        document_embedder=document_embedder,
        workspace=workspace_id,
        input_root=workspace_input_root(settings.input_root, workspace_id),
        parser_rules=settings.parser_rules,
        chunk_options={},
        telemetry=telemetry,
    )

    stats = {"processed_docs": 0, "skipped_docs": 0}
    async for processed in stores.iter_doc_status_pages((DocStatus.PROCESSED,)):
        doc_ids = list(processed)
        full_statuses = await stores.get_full_doc_statuses(doc_ids)
        missing = set(doc_ids).difference(full_statuses)
        if missing:
            raise RuntimeError(
                f"document-status rows disappeared during sidecar restore: {sorted(missing)}"
            )
        for doc_id in doc_ids:
            chunks = _status_chunks(full_statuses[doc_id])
            if not chunks:
                stats["skipped_docs"] += 1
                continue
            full_doc = await stores.get_full_doc(doc_id)
            sidecar_location = _mapping_get(full_doc, "sidecar_location")
            if not sidecar_location:
                stats["skipped_docs"] += 1
                continue
            await engine._overwrite_sidecar_image_vectors(
                doc_id=doc_id,
                sidecar_location=str(sidecar_location),
                chunk_ids=set(chunks),
            )
            stats["processed_docs"] += 1
    return stats


class _RebuildMemoryEmbedder:
    """Adapt the rebuild's embedding client to Memory's ``TextEmbedder`` port."""

    def __init__(self, embedding: EmbeddingSettings, client: Any) -> None:
        self._embedding = embedding
        self._client = client

    @property
    def dim(self) -> int:
        return int(self._embedding.dim)

    @property
    def embedding_fingerprint(self) -> str:
        return vector_space(self._embedding.model, self._embedding.dim)

    @property
    def relevance_floor(self) -> float | None:
        return None

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        if hasattr(self._client, "embed_documents"):
            vectors = await self._client.embed_documents(texts)
        else:
            vectors = await self._client.embed_texts(texts, context="document")
        return [
            [float(value) for value in (vector.tolist() if hasattr(vector, "tolist") else vector)]
            for vector in vectors
        ]

    async def embed_query(self, text: str) -> Sequence[float]:
        (vector,) = await self.embed_documents((text,))
        return vector


async def rebuild_memory_vectors(
    *,
    config: DlightragConfig,
    embedding: EmbeddingSettings,
    multimodal_embedder: Any,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> EmbeddingRebuildStats:
    """Migrate Memory's vector column if needed and backfill active records under ``embedding``.

    Uses an owned short-lived pool so calling this during a rebuild never closes a caller's
    process-wide ``pg_pool``.
    """
    pool = await asyncpg.create_pool(
        **pg_connection_kwargs(config.storage.postgres),
        min_size=1,
        max_size=2,
    )
    try:
        store = PostgresMemoryStore(
            pool=pool,
            embedder=_RebuildMemoryEmbedder(embedding, multimodal_embedder),
        )
        return await store.rebuild_embeddings(batch_size=batch_size)
    finally:
        await pool.close()


async def run_rebuild(
    *,
    embedding: EmbeddingSettings,
    config: DlightragConfig | None = None,
    target: RebuildTarget = "check",
    assume_yes: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    restore_sidecar_alignment: bool = True,
) -> int:
    """Run a non-interactive DlightRAG rebuild target, embedding with ``embedding``."""
    if target != "check" and not assume_yes:
        raise SystemExit("--yes is required for rebuild targets; stop DlightRAG first")

    resolved_config = canonical_workspace_config(config or get_config())
    resolved_embedding = embedding
    # A check embeds nothing: it needs the embedding's name and dimension, which is all a
    # baseline compares, and so it opens no key and no connection to the provider.
    multimodal_embedder = (
        None
        if target == "check"
        else _open_embedder(
            resolved_embedding,
            scheduler=ModelScheduler(max_concurrency=resolved_config.models.max_concurrency),
        )
    )
    embedding_func = build_lightrag_embedding(
        resolved_embedding,
        _CheckOnlyEmbedder() if multimodal_embedder is None else multimodal_embedder,
    )
    tool = DlightRAGRebuildTool(
        resolved_config, embedding=resolved_embedding, embedding_func=embedding_func
    )
    tool.batch_size = batch_size
    exit_code = 0

    from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data

    async with AsyncExitStack() as closing:
        # LightRAG's own order, last in first out: the storages, then the shared data they
        # lived in, then the locks, then the provider; each runs whatever an earlier one did.
        if multimodal_embedder is not None:
            closing.push_async_callback(multimodal_embedder.aclose)
            await _probe_embedder(multimodal_embedder)
        closing.callback(tool.release_locks)
        initialize_share_data(workers=1)
        closing.callback(_finalize_share_data, finalize_share_data)
        closing.push_async_callback(tool.finalize_storages)
        if not await tool.setup_storages():
            return 1
        if target == "check":
            await tool.run_check()
            return 0

        # Settle everything fused-vector restoration depends on before the
        # first write: once the chunk vectors are rewritten text-only, only a
        # completed restoration puts the fused visual vectors back.
        restore_fused_vectors = False
        # (A check returned above, and is the one target with no provider client.)
        if (
            restore_sidecar_alignment
            and multimodal_embedder is not None
            and target in {"chunks", "all"}
        ):
            try:
                restore_fused_vectors = await resolve_direct_image_embedding_enabled(
                    multimodal_embedder,
                    startup_probe=resolved_embedding.startup_probe,
                    require_image_support=resolved_embedding.input_modality == "multimodal",
                )
            except ValueError as exc:
                print(f"Nothing was rebuilt: {exc}", file=sys.stderr)
                return 1
            except Exception as exc:
                if classify_transient_dependency(exc, component_hint="providers") is None:
                    raise
                print(_PROVIDER_UNAVAILABLE_EXIT, file=sys.stderr)
                return 1
            if restore_fused_vectors:
                _verify_restoration_surface(_lightrag_surface(tool))
        # The chunks' baseline says their vectors are in the new space, drawings included, so
        # it is recorded after the drawings' fused vectors are put back, not before.
        tool.hold_chunks_baseline = restore_fused_vectors

        all_stats: list[dict[str, Any]] = []
        if target in {"graph", "all"}:
            graph_stats = await tool.run_rebuild_entities_relations()
            all_stats.extend(graph_stats or [])
        if target in {"chunks", "all"}:
            chunk_stats = await tool.run_rebuild_chunks()
            all_stats.extend(chunk_stats or [])

        if all_stats and tool.report_rebuild(all_stats):
            exit_code = 1

        if exit_code == 0 and target in {"chunks", "all"}:
            if resolved_config.corpus.retrieval.bm25_enabled:
                bm25_stats = await run_rebuild_bm25(
                    config=resolved_config,
                    assume_yes=True,
                    batch_size=batch_size,
                )
                print(
                    "BM25 language labels: "
                    f"{bm25_stats['processed_chunks']} scanned, "
                    f"{bm25_stats['updated_chunks']} updated"
                )

            if restore_fused_vectors:
                from dlightrag.adapters.postgres.corpus.corpus_chunks import PGCorpusChunkStore

                lightrag_surface = _lightrag_surface(tool)
                try:
                    stats = await restore_sidecar_image_vectors(
                        workspace_id=resolved_config.deployment.workspace,
                        settings=rag_settings(resolved_config),
                        lightrag=lightrag_surface,
                        stores=LightRAGStores(
                            lightrag_surface,
                            chunk_store=PGCorpusChunkStore(lightrag_surface),
                            chunk_vectors=chunk_vector_store(lightrag_surface, resolved_config),
                        ),
                        multimodal_embedder=multimodal_embedder,
                        telemetry=OtlpTelemetry(
                            span_types=SPAN_TYPES, usage_buckets=provider_usage_buckets
                        ),
                    )
                except Exception:
                    print(_RESTORATION_FAILED, file=sys.stderr)
                    raise
                print(
                    "Sidecar fused visual-vector alignment: "
                    f"{stats['processed_docs']} processed, {stats['skipped_docs']} skipped"
                )
                await tool.commit_held_chunks_baseline()
                if any(item["errors"] for item in all_stats):
                    print(_RESTORATION_FAILED, file=sys.stderr)
                    exit_code = 1

        if exit_code == 0 and target == "all" and multimodal_embedder is not None:
            memory_stats = await rebuild_memory_vectors(
                config=resolved_config,
                embedding=resolved_embedding,
                multimodal_embedder=multimodal_embedder,
                batch_size=batch_size,
            )
            if memory_stats.migrated:
                from_label = (
                    "none"
                    if memory_stats.previous_dim is None
                    else f"halfvec({memory_stats.previous_dim})"
                )
                print(
                    f"Profile Memory vectors: migrated {from_label} -> "
                    f"halfvec({memory_stats.current_dim}), "
                    f"backfilled {memory_stats.backfilled} active record(s) under "
                    f"{memory_stats.embedding_fingerprint}"
                )
            elif memory_stats.backfilled:
                print(
                    "Profile Memory vectors: "
                    f"backfilled {memory_stats.backfilled} active record(s) under "
                    f"{memory_stats.embedding_fingerprint}"
                )
    return exit_code


class _CheckOnlyEmbedder:
    """What a check embeds with: nothing. Its function names the model and dimension, which is
    what the baselines and the vector tables are found by."""

    supports_asymmetric = False

    async def embed_texts(self, texts: Sequence[str], *, context: str = "document") -> Any:
        raise RuntimeError("A check embeds nothing")


def _open_embedder(embedding: EmbeddingSettings, *, scheduler: ModelScheduler) -> Any:
    """The provider client the rebuild embeds with; settings it cannot be built from (a dimension
    the model does not have, no endpoint) end the command with what is wrong."""
    try:
        return create_embedding_model(
            embedding,
            scheduler=scheduler,
            telemetry=OtlpTelemetry(span_types=SPAN_TYPES, usage_buckets=provider_usage_buckets),
        )
    except ValueError as exc:
        raise SystemExit(f"Nothing was rebuilt: the embedding cannot be used: {exc}") from None


async def _probe_embedder(embedder: Any) -> None:
    """Embed one string before any storage is touched, so a key, an endpoint or a dimension that
    does not work ends the command before a vector has been dropped."""
    try:
        await embedder.embed_texts(["probe"])
    except Exception as exc:  # noqa: BLE001 - any failed probe stops the rebuild before it drops
        raise SystemExit(
            f"Nothing was rebuilt: the embedding did not answer a probe ({type(exc).__name__}); "
            "check the Connection, the model and the dimension."
        ) from None


def _finalize_share_data(finalize: Callable[[], None]) -> None:
    try:
        finalize()
    except Exception:
        logger.warning("Failed to finalize LightRAG shared storage", exc_info=True)


def main() -> None:
    """Entry point for dlightrag-rebuild-vdb."""
    parser = build_parser()
    args = parser.parse_args()
    validate_args(args)

    config = load_config(args.env_file) if args.env_file else get_config()
    set_config(config)
    logging.basicConfig(
        level=getattr(logging, config.observability.log_level.upper(), logging.INFO)
    )

    exit_code = asyncio.run(_run(config, args))
    if exit_code:
        raise SystemExit(exit_code)


async def _run(config: DlightragConfig, args: argparse.Namespace) -> int:
    """The command: a check beside the writers, which it only reports, or a rebuild that holds
    the vector-rebuild lock exclusively from before its first read to its last write."""
    connect = lock_connection(config)
    if args.target == "check":
        print(_writers_note(await writer_sessions(connect)))
        return await _rebuild(config, args)
    try:
        async with exclusive_rebuild(connect):
            return await _rebuild(config, args)
    except VectorRebuildLockHeldError:
        raise SystemExit(_WRITERS_RUNNING) from None


def _writers_note(sessions: int) -> str:
    if not sessions:
        return "No writer holds the vector-rebuild lock; a rebuild may run."
    return (
        f"Writer sessions holding the vector-rebuild lock: {sessions}. A rebuild is refused "
        f"until they stop ({_STOP_WRITERS})."
    )


async def _rebuild(config: DlightragConfig, args: argparse.Namespace) -> int:
    moved = args.embedding_model is not None or args.embedding_dim is not None
    embedding = await bindings_embedding(
        config,
        model=args.embedding_model,
        dim=args.embedding_dim,
        open_key=args.target != "check",
    )
    async with _held_embeddings(config) as held:
        column = await held.memory_dimension()
    if column is not None and column != embedding.dim:
        if args.target == "check":
            print(
                f"Profile Memory's vector column holds {column} dimensions while the embedding "
                f"has {embedding.dim}; run --target all --yes to migrate and backfill Memory."
            )
        elif args.target != "all":
            raise SystemExit(
                f"Nothing was rebuilt: Memory's vector column holds {column} dimensions and the "
                f"embedding has {embedding.dim}; run --target all --yes to migrate Memory's "
                "vector column together with the corpus."
            )
    exit_code = await run_rebuild(
        config=config,
        embedding=embedding,
        target=args.target,
        assume_yes=args.yes,
        batch_size=args.batch_size,
        restore_sidecar_alignment=args.restore_sidecar_alignment,
    )
    if exit_code == 0 and moved:
        print(await _publish_note(config, embedding))
    return exit_code


async def _publish_note(config: DlightragConfig, embedding: EmbeddingSettings) -> str:
    """What to do next: a publication is refused while any workspace is recorded under another
    embedding, and this command rebuilds one workspace at a time."""
    try:
        async with _held_embeddings(config) as held:
            recorded = await held.corpus()
    except ApplicationError:
        recorded = ()
    pending = sorted(
        {
            item.workspace
            for item in recorded
            if item.model != embedding.model or (item.dim is not None and item.dim != embedding.dim)
        }
    )
    where = f" Still recorded under another embedding: {', '.join(pending)}." if pending else ""
    return (
        f"Workspace {config.deployment.workspace!r} is now embedded with {embedding.model!r} at "
        f"{embedding.dim} dimensions. Every workspace must be rebuilt with it before Model "
        f"Bindings are published, because a publication is refused while any is recorded "
        f"under another.{where} Then publish Model Bindings whose embedding is that (Settings, "
        "or dlightrag-models apply) and start the services."
    )


@asynccontextmanager
async def _held_embeddings(config: DlightragConfig) -> AsyncIterator[PGHeldEmbeddings]:
    """What the stored vectors say they were made with, read as a publication reads it."""
    pg_pool.bind(config)
    try:
        yield PGHeldEmbeddings(lightrag_environment=lightrag_backend_env(config))
    finally:
        await pg_pool.close()


async def bindings_embedding(
    config: DlightragConfig,
    *,
    model: str | None = None,
    dim: int | None = None,
    open_key: bool = True,
) -> EmbeddingSettings:
    """The embedding to rebuild with: the Model Bindings head's, read as the services read it.

    The head already is the embedding of a corpus that is rebuilt to repair it. A corpus that is
    moved to another model cannot be rebuilt with the head, because the publication check refuses
    a head whose embedding is not the one the corpus is recorded with (a rebuild is how that is
    changed, not a publication). So ``model`` and ``dim`` replace the head's own: the Connection
    and every other option stay, and the head is published with the new embedding once the
    rebuild has recorded it. Without ``open_key`` the Connection is not opened: a check needs the
    model and the dimension, and no key.
    """
    try:
        async with standalone_registry(config) as registry:
            head = registry.head()
            if head is None:
                raise SystemExit(
                    _UNREADABLE_BINDINGS if registry.head_state == "unreadable" else _NO_BINDINGS
                )
            assignment = head.document.embedding
            embedding = (
                head.embedding()
                if open_key
                else EmbeddingSettings.model_validate(
                    {
                        **assignment.model_dump(exclude={"connection"}),
                        "api_key": None,
                        "base_url": None,
                    }
                )
            )
    except ApplicationError as exc:
        raise SystemExit(f"The Model Bindings embedding cannot be read: {exc}") from None
    if model is None and dim is None:
        return embedding
    return EmbeddingSettings.model_validate(
        {
            **embedding.model_dump(),
            "model": embedding.model if model is None else model,
            "dim": embedding.dim if dim is None else dim,
        }
    )


def _lightrag_surface(tool: DlightRAGRebuildTool) -> Any:
    return SimpleNamespace(
        chunks_vdb=tool.chunks_vdb,
        text_chunks=tool.text_chunks,
        full_docs=tool.full_docs,
        doc_status=tool.doc_status,
        entities_vdb=tool.entities_vdb,
        relationships_vdb=tool.relationships_vdb,
        chunk_entity_relation_graph=tool.graph,
        full_entities=object(),
        full_relations=object(),
        entity_chunks=object(),
        relation_chunks=object(),
        llm_response_cache=object(),
    )


_RESTORATION_DOC_STATUS_READS = ("get_docs_by_statuses_page", "get_full_docs_by_ids")


def _verify_restoration_surface(surface: Any) -> None:
    """Fail when a document-status read fused-vector restoration makes has drifted.

    The rebuild opens LightRAG's storages, never a LightRAG instance, so the
    pipeline surface the service's contract guard checks is absent by design;
    only the reads restoration makes are checked here.
    """
    missing = [
        name
        for name in _RESTORATION_DOC_STATUS_READS
        if not callable(getattr(surface.doc_status, name, None))
    ]
    if missing:
        raise RuntimeError(
            "LightRAG doc_status storage is missing "
            + ", ".join(repr(name) for name in missing)
            + "; fused visual-vector restoration cannot run"
        )


def _mapping_get(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        return value.get(key)
    return getattr(value, key, None)


def _status_chunks(status_info: Any) -> list[str]:
    raw = _mapping_get(status_info, "chunks_list") or []
    return [str(chunk_id) for chunk_id in raw if chunk_id]


__all__ = [
    "DlightRAGRebuildTool",
    "bindings_embedding",
    "build_parser",
    "main",
    "rebuild_memory_vectors",
    "restore_sidecar_image_vectors",
    "run_rebuild",
    "validate_args",
]
