# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Unified ingestion over LightRAG parser sidecars and image vector overrides."""

import asyncio
import hashlib
import logging
import os
import shutil
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import AsyncExitStack
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast
from weakref import WeakValueDictionary

from lightrag.constants import FULL_DOCS_FORMAT_PENDING_PARSE  # pyright: ignore[reportMissingTypeStubs]
from lightrag.parser.routing import (  # pyright: ignore[reportMissingTypeStubs]
    chunk_strategy_key,
    encode_parse_engine,
    resolve_chunk_options,
    resolve_parser_directives,
)
from lightrag.utils import compute_mdhash_id  # pyright: ignore[reportMissingTypeStubs]
from lightrag.utils_pipeline import (  # pyright: ignore[reportMissingTypeStubs]
    normalize_document_file_path,
    resolve_sidecar_uri,
)

from dlightrag.engine.ai.telemetry import Telemetry, safe_log_text
from dlightrag.engine.dependencies import ParserUnavailableError, defer_cancellation
from dlightrag.engine.rag.corpus.ingestion.document_embedding import (
    DocumentEmbeddingInput,
    RobustDocumentEmbedder,
)
from dlightrag.engine.rag.corpus.ingestion.errors import (
    ParserInputPlacementError,
    RetryOutcomeUncertainError,
)
from dlightrag.engine.rag.corpus.ingestion.image_normalization import (
    DEFAULT_IMAGE_MARGIN,
    apadded_parser_path,
    discard_padded_images,
    is_image_source,
    normalize_image_margin,
)
from dlightrag.engine.rag.corpus.ingestion.lightrag_sidecar import collect_lightrag_drawing_assets
from dlightrag.engine.rag.corpus.ingestion.parser_transport import parser_unavailable_recorded
from dlightrag.engine.rag.corpus.ingestion.paths import (
    clear_archived_source,
    discard_parser_input,
    local_source_path,
    parser_input_path,
    place_parser_input,
    stage_local_source,
)
from dlightrag.engine.rag.corpus.sources.factory import SourceRetrievalOptions
from dlightrag.engine.rag.corpus.sources.source_contract import local_source_uri
from dlightrag.engine.rag.lightrag.status import lightrag_status
from dlightrag.engine.rag.retrieval.metadata_fields import (
    INGEST_FINALIZATION_COMPLETE_FIELD,
    PARSER_INPUT_SHA256_FIELD,
    SOURCE_RETRIEVAL_OPTIONS_FIELD,
    extract_system_metadata,
    normalize_user_metadata,
)
from dlightrag.engine.rag.retrieval.visibility import ingest_finalization_complete
from dlightrag.engine.rag.workspace.lifecycle import await_shared_cleanup
from dlightrag.engine.sources import safe_source_filename

logger = logging.getLogger(__name__)

_FINALIZATION_COMPLETE_KEY = INGEST_FINALIZATION_COMPLETE_FIELD
_ACTIVE_INGEST_STATUSES = frozenset(
    {"pending", "parsing", "analyzing", "processing", "preprocessed"}
)
_STATUS_POLL_INITIAL_SECONDS = 0.05
_STATUS_POLL_MAX_SECONDS = 1.0
#: An ingest ends when this many reads of its cohort's status fail in a row.
_MAX_FAILED_STATUS_READS = 5
#: Cap consecutive queue re-drives and wall-clock stall time with no cohort status progress,
#: so a permanently stuck LightRAG row fails cleanly instead of spinning forever.
_MAX_STALE_QUEUE_REDRIVES = 3600
_STALE_REDRIVE_DEADLINE_SECONDS = 3600.0


@dataclass(frozen=True)
class PreparedIngestFile:
    """Prepared parser input with explicit provenance and download identity.

    ``parser_path`` must be a local file because LightRAG pending-parse
    ingestion requires local parser input; it holds the bytes the caller
    supplied, and LightRAG parses a copy of them (an image with its page
    margin). ``source_uri`` is stable provenance; ``download_locator`` is the
    durable location used to reacquire the bytes. A locator naming the file's
    :func:`local_source_path` has the engine keep a copy of ``parser_path`` there.
    """

    parser_path: Path
    source_uri: str
    download_locator: str
    display_filename: str | None = None
    title: str | None = None
    author: str | None = None
    metadata: Mapping[str, Any] | None = None
    source_options: SourceRetrievalOptions | None = None
    source_uri_explicit: bool = True
    download_locator_explicit: bool = True
    display_filename_explicit: bool = False
    replacement_doc_ids: tuple[str, ...] = ()
    # (doc_id, accepted download locator, accepted stable source URI).
    # The engine revalidates this ownership under the per-document lock.
    replacement_ownership: tuple[tuple[str, str, str], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "parser_path", Path(self.parser_path))


@dataclass(frozen=True)
class _PendingDocumentIngest:
    index: int
    # The bytes the caller supplied, which the document's digest and own copy
    # keep; ``parser_path`` is what LightRAG parses: that file, or an image's
    # padded copy.
    source_path: Path
    parser_path: Path
    doc_id: str
    metadata_record: dict[str, Any]
    metadata_update_requested: bool
    parse_engine: str | None
    process_options: str | None
    chunk_options: dict[str, Any] | None
    replacement_doc_ids: tuple[str, ...]
    replacement_ownership: tuple[tuple[str, str, str], ...]


@dataclass(frozen=True)
class _DocumentIngestDecision:
    enqueue: bool
    cleanup_kind: str | None = None
    result: dict[str, Any] | None = None
    metadata_update: bool = False
    finalize_only: bool = False


@dataclass(frozen=True)
class _PlacedInput:
    """Where one enqueued document's bytes were copied ahead of its enqueue."""

    parser_input: Path
    # A local document's own copy as (staged, kept): staged until the document's
    # old version is gone, then moved to where it is kept.
    own_copy: tuple[Path, Path] | None = None


class UnifiedIngestionEngine:
    """One ingestion path over LightRAG parser/routing.

    ``input_root`` is the Workspace's directory in LightRAG's ``INPUT_DIR``. Right
    before a document is enqueued, its parser input (an image with its page
    margin) is copied there under its own basename, the only place LightRAG looks
    it up. That copy is never a document's source: it is removed, with the copy
    LightRAG archived, once LightRAG has settled the document. LightRAG archives
    an input under its own name only while that name is free, so whatever holds
    it goes right before the enqueue.

    A document whose ``download_locator`` names its :func:`local_source_path` (an
    upload or a local source) keeps the bytes the caller supplied there. They are
    staged with the parser input, before any replacement deletes the old version,
    and moved into place right before the enqueue, once that version is gone.
    """

    def __init__(
        self,
        *,
        lightrag: Any,
        stores: Any,
        metadata_index: Any,
        document_embedder: RobustDocumentEmbedder,
        workspace: str,
        input_root: Path,
        parser_rules: str,
        chunk_options: dict[str, Any] | None,
        bm25_language_classifier: Any | None = None,
        image_margin: float = DEFAULT_IMAGE_MARGIN,
        telemetry: Telemetry,
    ) -> None:
        self._lightrag = lightrag
        self._stores = stores
        self._metadata_index = metadata_index
        self._document_embedder = document_embedder
        self._workspace = workspace
        self._input_root = Path(input_root)
        self._parser_rules = parser_rules
        self._chunk_options = chunk_options or {}
        self._bm25_language_classifier = bm25_language_classifier
        self._image_margin = normalize_image_margin(image_margin)
        self._telemetry = telemetry
        self._ingest_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    async def _process_enqueued(
        self,
        doc_ids: list[str],
        settled: Callable[[str], Awaitable[None]],
    ) -> None:
        """Drive the shared queue, handing on each cohort document once it settles.

        The queue runs as its own task while the cohort's status rows are polled,
        so ``settled`` gets a document as soon as LightRAG has processed or failed
        it, while the rest of the cohort is still in the pipeline. LightRAG tells
        its caller nothing per document, and another owner may hold its single
        processing reservation: the durable status row is what says a document
        settled, whoever processed it.

        LightRAG returns immediately when another owner already holds that
        reservation. The enqueue is still durable and wakes that owner, so an
        immediate finalization read would misclassify the PENDING row as a
        processing failure. Poll the accepted cohort while rows report a known
        active state; missing or unknown rows fall through to finalization's
        existing consistency error instead of waiting forever. A read that fails
        is made again after the next interval, and ``_MAX_FAILED_STATUS_READS``
        failing in a row end the ingest.

        This returns once the queue run it started has ended. A queue run that
        fails ends the ingest with its error. Cancelling the ingest cancels the
        queue run with it; any other error lets the queue run finish first, so
        it never interrupts LightRAG's work on the rest of the cohort.
        """
        async with self._telemetry.observe(
            "ingest-documents",
            metadata={"document_count": len(doc_ids), "doc_ids": doc_ids},
        ):
            pending = list(dict.fromkeys(doc_ids))
            delay = _STATUS_POLL_INITIAL_SECONDS
            failed_reads = 0
            last_snapshot: tuple[tuple[str, str | None], ...] | None = None
            last_progress = time.monotonic()
            stale_redrives = 0
            queue_run = asyncio.create_task(self._lightrag.apipeline_process_enqueue_documents())
            try:
                while True:
                    await asyncio.wait((queue_run,), timeout=delay)
                    if queue_run.done():
                        queue_run.result()
                    try:
                        statuses = await self._stores.get_full_doc_statuses(pending)
                    except Exception as exc:
                        failed_reads += 1
                        if failed_reads == _MAX_FAILED_STATUS_READS:
                            raise
                        # A failed read only holds the cohort's documents until the
                        # next one. Storage errors can echo connection details, so
                        # only the type is logged.
                        logger.warning(
                            "Could not read the status of an ingest cohort (%s); reading it again",
                            type(exc).__name__,
                        )
                    else:
                        failed_reads = 0
                        active: list[str] = []
                        active_snapshot: list[tuple[str, str | None]] = []
                        for doc_id in pending:
                            status = statuses.get(doc_id)
                            normalized_status = (
                                lightrag_status(status) if status is not None else None
                            )
                            if normalized_status in _ACTIVE_INGEST_STATUSES:
                                active.append(doc_id)
                                active_snapshot.append((doc_id, normalized_status))
                            else:
                                await settled(doc_id)
                        pending = active
                        if not pending:
                            break
                        snapshot = tuple(active_snapshot)
                        if snapshot != last_snapshot:
                            last_snapshot = snapshot
                            last_progress = time.monotonic()
                            stale_redrives = 0
                    delay = min(delay * 2, _STATUS_POLL_MAX_SECONDS)
                    if queue_run.done():
                        queue_run.result()
                        stale_redrives += 1
                        if (
                            stale_redrives >= _MAX_STALE_QUEUE_REDRIVES
                            or (time.monotonic() - last_progress) >= _STALE_REDRIVE_DEADLINE_SECONDS
                        ):
                            raise RuntimeError(
                                "LightRAG ingest queue made no progress for "
                                f"{len(pending)} pending document(s)"
                            )
                        # A prior owner can abort after restoring its cohort to
                        # PENDING. Re-drive the queue so this waiter does not depend
                        # on a future, unrelated ingest to provide LightRAG's next
                        # explicit trigger.
                        await asyncio.sleep(delay)
                        queue_run = asyncio.create_task(
                            self._lightrag.apipeline_process_enqueue_documents()
                        )
                # The run can outlast the cohort, draining work enqueued meanwhile.
                await queue_run
            except BaseException as error:
                await _end_queue_run(queue_run, error)
                raise

    async def aingest_files(
        self,
        paths: Sequence[str | Path | PreparedIngestFile],
        *,
        replace: bool = False,
        title: str | None = None,
        author: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        track_id: str | None = None,
    ) -> dict[str, Any]:
        """Ingest local files as one LightRAG staged batch.

        LightRAG 1.5 accepts per-document parser directives, so a single
        enqueue can mix native DOCX parsing and MinerU PDF/image parsing.
        DlightRAG keeps only the product-layer metadata and sidecar vector
        overrides around that native batch pipeline.

        Each document is finalized, and so published, as soon as LightRAG has
        settled it, while the rest of the batch is still in the pipeline; one
        at a time, never two at once. A replacement that retires other
        documents waits for the pipeline call to end instead, since undoing its
        failure deletes through LightRAG.

        A document that fails is reported in ``errors``, except one the parser
        service could not take: once every document of the batch has settled,
        that outage is raised as ``ParserUnavailableError`` for the caller to
        retry later, since the same document may well parse then.
        """
        if not paths:
            return {"processed": 0, "errors": [], "results": []}

        entries: list[_PendingDocumentIngest] = []
        padded_inputs: list[Path] = []
        try:
            for index, path in enumerate(paths):
                item = _prepare_ingest_item(path, workspace=self._workspace)
                entries.append(
                    self._prepare_pending_document(
                        index=index,
                        item=item,
                        parser_path=await self._parser_path(item.parser_path, padded_inputs),
                        title=title,
                        author=author,
                        metadata=metadata,
                        resolve_parser_directives=False,
                    )
                )
        except BaseException:
            discard_padded_images(padded_inputs)
            raise

        # LightRAG derives a document's id from its basename, and one flat parser
        # input serves each name: a later document with a name already in the
        # batch is refused alone, before anything is placed or deleted.
        errors: list[str] = []
        named: set[str] = set()
        unique_entries: list[_PendingDocumentIngest] = []
        for entry in entries:
            if entry.doc_id in named:
                errors.append(
                    f"{_entry_filename(entry)}: another document in this batch has the same name"
                )
                continue
            named.add(entry.doc_id)
            unique_entries.append(entry)
        entries = unique_entries

        results_by_index: dict[int, dict[str, Any]] = {}
        # Documents settle in whatever order LightRAG finishes them; outcomes are
        # reported in the batch's order.
        failures_by_index: dict[int, str] = {}
        parser_outage = False
        deferred_metadata_updates: list[tuple[_PendingDocumentIngest, dict[str, Any]]] = []
        deferred_finalizations: list[_PendingDocumentIngest] = []
        to_enqueue: list[tuple[_PendingDocumentIngest, _DocumentIngestDecision]] = []

        async with AsyncExitStack() as stack:
            # Derived parser inputs live until the batch settles (parse,
            # analysis, finalization); the stack unwinds on failure too.
            stack.callback(discard_padded_images, padded_inputs)
            locked_doc_ids = {
                doc_id for entry in entries for doc_id in (entry.doc_id, *entry.replacement_doc_ids)
            }
            for doc_id in sorted(locked_doc_ids):
                await stack.enter_async_context(self._get_ingest_lock(doc_id))

            for entry in entries:
                decision = await self._decide_document_ingest(entry, replace=replace)
                if decision.enqueue:
                    to_enqueue.append((entry, decision))
                    continue
                if decision.finalize_only:
                    deferred_finalizations.append(self._ensure_enqueue_entry(entry))
                    continue
                if decision.metadata_update and decision.result is not None:
                    deferred_metadata_updates.append((entry, decision.result))
                    continue
                if decision.result is not None:
                    results_by_index[entry.index] = decision.result
            validated_to_enqueue = [
                (self._ensure_enqueue_entry(entry), decision) for entry, decision in to_enqueue
            ]
            # Placed before any replacement deletes the old document, so a parser
            # input or own copy that cannot be copied changes nothing.
            try:
                placed = (
                    await asyncio.to_thread(
                        self._place_parser_inputs,
                        [entry for entry, _decision in validated_to_enqueue],
                    )
                    if validated_to_enqueue
                    else {}
                )
            except OSError as exc:
                raise ParserInputPlacementError(
                    "a document could not be copied to where ingestion needs it"
                ) from exc
            # An own copy the batch never moved into place goes with it.
            stack.callback(_discard_staged_copies, list(placed.values()))

            cleanup_snapshots: dict[str, tuple[dict[str, Any] | None, dict[str, Any] | None]] = {}
            cleanup_ids_by_entry: dict[int, tuple[str, ...]] = {}
            try:
                for entry, decision in validated_to_enqueue:
                    if any(old_doc_id != entry.doc_id for old_doc_id in entry.replacement_doc_ids):
                        await self._validate_candidate_ownership_if_present(entry)
                    cleanup_ids = tuple(
                        dict.fromkeys(
                            (
                                *((entry.doc_id,) if decision.cleanup_kind is not None else ()),
                                *entry.replacement_doc_ids,
                            )
                        )
                    )
                    cleanup_ids_by_entry[entry.index] = cleanup_ids
                    for cleanup_doc_id in cleanup_ids:
                        if cleanup_doc_id in cleanup_snapshots:
                            continue
                        external_replacement = cleanup_doc_id in entry.replacement_doc_ids
                        if external_replacement:
                            await self._validate_replacement_ownership(entry, cleanup_doc_id)
                        cleanup_snapshots[cleanup_doc_id] = await self._cleanup_partial_doc(
                            cleanup_doc_id,
                            allow_metadata_tombstone=external_replacement,
                        )

                for entry, result in deferred_metadata_updates:
                    finalized_metadata = dict(entry.metadata_record)
                    finalized_metadata[_FINALIZATION_COMPLETE_KEY] = True
                    await self._metadata_index.upsert(entry.doc_id, finalized_metadata)
                    results_by_index[entry.index] = result

                for entry in deferred_finalizations:
                    results_by_index[entry.index] = await self._run_deferred_finalization(entry)

                if validated_to_enqueue:
                    parser_outage = await self._enqueue_and_finalize_batch(
                        validated_to_enqueue=validated_to_enqueue,
                        placed=placed,
                        cleanup_snapshots=cleanup_snapshots,
                        cleanup_ids_by_entry=cleanup_ids_by_entry,
                        results_by_index=results_by_index,
                        failures_by_index=failures_by_index,
                        track_id=track_id,
                    )
            except BaseException as error:
                # Enqueue/process can partially create candidate rows before it
                # raises. Settle every affected replacement, rather than merely
                # restoring old snapshots and leaving two locator owners.
                for entry, _decision in validated_to_enqueue:
                    entry_snapshots = {
                        cleanup_doc_id: cleanup_snapshots[cleanup_doc_id]
                        for cleanup_doc_id in cleanup_ids_by_entry.get(entry.index, ())
                        if cleanup_doc_id in cleanup_snapshots
                    }
                    if not entry_snapshots:
                        continue
                    await self._settle_failed_replacement(entry, entry_snapshots, error)
                    for cleanup_doc_id in entry_snapshots:
                        cleanup_snapshots.pop(cleanup_doc_id, None)
                await self._restore_cleanup_after_error(cleanup_snapshots, error)
                raise

        if parser_outage:
            # Raised after the batch settled and released its documents: nothing
            # of it is left in flight when the caller retries.
            raise ParserUnavailableError()
        return {
            "processed": len(results_by_index),
            "errors": [*errors, *(failures_by_index[index] for index in sorted(failures_by_index))],
            "results": [results_by_index[index] for index in sorted(results_by_index)],
        }

    async def _run_deferred_finalization(
        self,
        entry: _PendingDocumentIngest,
    ) -> dict[str, Any]:
        parse_engine, process_options = _required_enqueue_fields(entry)
        external_ids = tuple(
            dict.fromkeys(doc_id for doc_id in entry.replacement_doc_ids if doc_id != entry.doc_id)
        )
        recovered_snapshots: dict[str, tuple[dict[str, Any] | None, dict[str, Any] | None]] = {}
        try:
            if external_ids:
                await self._validate_candidate_ownership_if_present(entry)
            present_external_ids: list[str] = []
            for external_id in external_ids:
                current = await self._metadata_index.get(external_id)
                if current is None:
                    if await self._stores.get_doc_status(external_id) is not None:
                        raise RuntimeError("replacement document ownership changed")
                    continue
                await self._validate_replacement_ownership(entry, external_id)
                present_external_ids.append(external_id)
            for external_id in present_external_ids:
                recovered_snapshots[external_id] = await self._cleanup_partial_doc(
                    external_id,
                    allow_metadata_tombstone=True,
                )
            durable_result = await self._finalize_ingested_document(
                doc_id=entry.doc_id,
                metadata_record=entry.metadata_record,
                parse_engine=parse_engine,
                process_options=process_options,
                commit_complete=not present_external_ids,
            )
            for external_id in present_external_ids:
                await self._metadata_index.delete(external_id)
                recovered_snapshots.pop(external_id, None)
            if present_external_ids:
                await self._commit_finalization_complete(
                    entry.doc_id,
                    entry.metadata_record,
                )
        except BaseException as error:
            await self._restore_cleanup_after_error(
                recovered_snapshots,
                error,
            )
            raise
        # An ingest that stopped before the document settled left its
        # parser input, which LightRAG may have parsed and archived
        # since; the document has settled, so neither is read again.
        await asyncio.to_thread(
            discard_parser_input,
            parser_input_path(self._input_root, entry.parser_path),
        )
        return durable_result

    async def _enqueue_and_finalize_batch(
        self,
        *,
        validated_to_enqueue: list[tuple[_PendingDocumentIngest, _DocumentIngestDecision]],
        placed: dict[int, _PlacedInput],
        cleanup_snapshots: dict[str, tuple[dict[str, Any] | None, dict[str, Any] | None]],
        cleanup_ids_by_entry: dict[int, tuple[str, ...]],
        results_by_index: dict[int, dict[str, Any]],
        failures_by_index: dict[int, str],
        track_id: str | None,
    ) -> bool:
        parser_outage = False
        enqueue_entries = [entry for entry, _decision in validated_to_enqueue]
        chunk_options = self._batch_chunk_options(enqueue_entries)
        for entry in enqueue_entries:
            await self._metadata_index.upsert(entry.doc_id, entry.metadata_record)
        # The cleanup above deleted each old version's document, so its
        # own copy gives way to the new one, and its archive name is
        # freed for LightRAG to archive the new parser input under.
        await asyncio.to_thread(
            _ready_for_enqueue,
            [placed[entry.index] for entry in enqueue_entries],
        )
        await self._lightrag.apipeline_enqueue_documents(
            input=[""] * len(enqueue_entries),
            file_paths=[str(placed[entry.index].parser_input) for entry in enqueue_entries],
            docs_format=FULL_DOCS_FORMAT_PENDING_PARSE,
            parse_engine=[entry.parse_engine for entry in enqueue_entries],
            process_options=[entry.process_options for entry in enqueue_entries],
            chunk_options=chunk_options,
            track_id=track_id,
        )

        async def finalize(entry: _PendingDocumentIngest) -> None:
            nonlocal parser_outage
            cleanup_ids = cleanup_ids_by_entry.get(entry.index, ())
            try:
                parse_engine, process_options = _required_enqueue_fields(entry)
                external_cleanup_ids = tuple(
                    cleanup_doc_id
                    for cleanup_doc_id in cleanup_ids
                    if cleanup_doc_id != entry.doc_id
                )
                durable_result = await self._finalize_ingested_document(
                    doc_id=entry.doc_id,
                    metadata_record=entry.metadata_record,
                    parse_engine=parse_engine,
                    process_options=process_options,
                    commit_complete=not external_cleanup_ids,
                )
                for cleanup_doc_id in cleanup_ids:
                    if cleanup_doc_id != entry.doc_id:
                        await self._metadata_index.delete(cleanup_doc_id)
                    cleanup_snapshots.pop(cleanup_doc_id, None)
                if external_cleanup_ids:
                    # Replacement completion is authoritative only
                    # after every old locator owner is retired.
                    await self._commit_finalization_complete(
                        entry.doc_id,
                        entry.metadata_record,
                    )
                # Publish only after old locator metadata retirement
                # and the final completion marker commit.
                results_by_index[entry.index] = durable_result
            except BaseException as error:
                entry_snapshots = {
                    cleanup_doc_id: cleanup_snapshots[cleanup_doc_id]
                    for cleanup_doc_id in cleanup_ids
                    if cleanup_doc_id in cleanup_snapshots
                }
                await self._settle_failed_replacement(entry, entry_snapshots, error)
                for cleanup_doc_id in entry_snapshots:
                    cleanup_snapshots.pop(cleanup_doc_id, None)
                if isinstance(error, asyncio.CancelledError):
                    raise
                filename = _entry_filename(entry)
                if isinstance(error, ParserUnavailableError):
                    parser_outage = True
                    logger.warning("The document parser was unavailable for %s", filename)
                else:
                    logger.warning("Document finalization failed for %s", filename, exc_info=True)
                failures_by_index[entry.index] = f"{filename}: document processing failed"

        enqueued = {entry.doc_id: entry for entry in enqueue_entries}
        # Undoing a failed replacement of other documents deletes it
        # through LightRAG, which refuses while its queue runs: such a
        # replacement is finalized once the queue run has ended.
        replaces_others = {
            entry.doc_id
            for entry in enqueue_entries
            if any(
                cleanup_doc_id != entry.doc_id
                for cleanup_doc_id in cleanup_ids_by_entry.get(entry.index, ())
            )
        }

        async def settle(doc_id: str) -> None:
            entry = enqueued[doc_id]
            # LightRAG parses none of a settled document again. The copy
            # of one that had not settled when the ingest stopped stays,
            # since recovery may parse it.
            await asyncio.to_thread(discard_parser_input, placed[entry.index].parser_input)
            if doc_id not in replaces_others:
                await finalize(entry)

        await self._process_enqueued(list(enqueued), settle)
        for entry in enqueue_entries:
            if entry.doc_id in replaces_others:
                await finalize(entry)
        return parser_outage

    async def _parser_path(self, source: Path, padded_inputs: list[Path]) -> Path:
        """What LightRAG parses for ``source``: an image source gets page context.

        The padded copy is a derived parser input, never the document's source:
        its digest, own copy, download and metadata keep describing ``source``.
        """
        if self._image_margin <= 0 or not is_image_source(source):
            return source
        padded = await apadded_parser_path(source, margin=self._image_margin)
        if padded is None:
            return source
        padded_inputs.append(padded)
        return padded

    def _place_parser_inputs(
        self, entries: Sequence[_PendingDocumentIngest]
    ) -> dict[int, _PlacedInput]:
        """Copy each entry's bytes where its enqueue needs them, by entry index.

        Its parser input goes where LightRAG resolves it; a document that keeps its
        own copy has it staged too.
        """
        placed: dict[int, _PlacedInput] = {}
        try:
            for entry in entries:
                parser_input = place_parser_input(entry.parser_path, self._input_root)
                own_copy = None
                kept = local_source_path(self._input_root, entry.source_path)
                if entry.metadata_record.get("download_locator") == str(kept):
                    staged = stage_local_source(entry.source_path, self._input_root)
                    own_copy = None if staged is None else (staged, kept)
                placed[entry.index] = _PlacedInput(parser_input, own_copy)
        except BaseException:
            _discard_staged_copies(placed.values())
            raise
        return placed

    def _prepare_pending_document(
        self,
        *,
        index: int,
        item: PreparedIngestFile,
        parser_path: Path,
        title: str | None = None,
        author: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        resolve_parser_directives: bool = True,
    ) -> _PendingDocumentIngest:
        effective_title = item.title if item.title is not None else title
        effective_author = item.author if item.author is not None else author
        effective_metadata = _overlay_metadata(metadata, item.metadata)
        parse_engine: str | None = None
        process_options: str | None = None
        chunk_options: dict[str, Any] | None = None
        if resolve_parser_directives:
            parse_engine, process_options, chunk_options = self._parser_directives_for(
                item.parser_path
            )
        return _PendingDocumentIngest(
            index=index,
            source_path=item.parser_path,
            parser_path=parser_path,
            doc_id=_canonical_file_doc_id(item.parser_path),
            metadata_record=self._prepare_metadata_record(
                item.parser_path,
                source_uri=item.source_uri,
                download_locator=item.download_locator,
                source_options=item.source_options,
                display_filename=item.display_filename,
                title=effective_title,
                author=effective_author,
                metadata=effective_metadata,
            ),
            metadata_update_requested=(
                _source_contract_update_requested(item)
                or effective_title is not None
                or effective_author is not None
                or effective_metadata is not None
            ),
            parse_engine=parse_engine,
            process_options=process_options,
            chunk_options=chunk_options,
            replacement_doc_ids=tuple(dict.fromkeys(item.replacement_doc_ids)),
            replacement_ownership=tuple(dict.fromkeys(item.replacement_ownership)),
        )

    def _ensure_enqueue_entry(self, entry: _PendingDocumentIngest) -> _PendingDocumentIngest:
        if entry.parse_engine is not None and entry.process_options is not None:
            return entry
        parse_engine, process_options, chunk_options = self._parser_directives_for(
            entry.parser_path
        )
        return replace(
            entry,
            parse_engine=parse_engine,
            process_options=process_options,
            chunk_options=chunk_options,
        )

    async def _decide_document_ingest(
        self,
        entry: _PendingDocumentIngest,
        *,
        replace: bool,
    ) -> _DocumentIngestDecision:
        # Recorded with the document, so a later ingest of the same bytes is known:
        # the bytes the caller supplied, whatever page margin LightRAG then parses.
        entry.metadata_record[PARSER_INPUT_SHA256_FIELD] = await asyncio.to_thread(
            _file_sha256, entry.source_path
        )
        existing_status = await self._stores.get_doc_status(entry.doc_id)
        if existing_status is None:
            return _DocumentIngestDecision(enqueue=True)

        if replace:
            return _DocumentIngestDecision(enqueue=True, cleanup_kind="replace")

        hash_match_decision = await self._hash_match_decision(entry, existing_status)
        if hash_match_decision is not None:
            return hash_match_decision

        if lightrag_status(existing_status) == "processed":
            # LightRAG rejects an existing canonical ID as a duplicate. A hash
            # mismatch must therefore delete the old corpus before enqueue.
            return _DocumentIngestDecision(enqueue=True, cleanup_kind="replace")

        return _DocumentIngestDecision(
            enqueue=True,
            cleanup_kind="partial",
        )

    async def _hash_match_decision(
        self,
        entry: _PendingDocumentIngest,
        existing_status: Mapping[str, Any] | None,
    ) -> _DocumentIngestDecision | None:
        if lightrag_status(existing_status) != "processed":
            return None
        persisted_raw = await self._metadata_index.get(entry.doc_id)
        if not isinstance(persisted_raw, Mapping):
            return None
        persisted = cast(Mapping[str, Any], persisted_raw)
        if (
            persisted.get(PARSER_INPUT_SHA256_FIELD)
            != entry.metadata_record[PARSER_INPUT_SHA256_FIELD]
        ):
            return None

        chunks = list(_mapping_get(existing_status, "chunks_list") or [])
        # Metadata-only edits do not silently discard accepted routing. An
        # explicitly declared choice (including SDK discovery) still replaces
        # it, while a changed locator starts with its own options.
        if not entry.metadata_record[SOURCE_RETRIEVAL_OPTIONS_FIELD] and entry.metadata_record[
            "download_locator"
        ] == persisted.get("download_locator"):
            entry.metadata_record[SOURCE_RETRIEVAL_OPTIONS_FIELD] = (
                deepcopy(persisted.get(SOURCE_RETRIEVAL_OPTIONS_FIELD)) or {}
            )
        if not ingest_finalization_complete(persisted):
            # LightRAG may have committed PROCESSED immediately before a hard
            # crash. Replay only DlightRAG's idempotent required finalization.
            return _DocumentIngestDecision(enqueue=False, finalize_only=True)

        if not await self._metadata_update_required(entry, persisted=persisted):
            return _DocumentIngestDecision(
                enqueue=False,
                result={
                    "doc_id": entry.doc_id,
                    "source_kind": "skipped",
                    "reason": "content_hash_match",
                    "chunks": chunks,
                },
            )

        return _DocumentIngestDecision(
            enqueue=False,
            metadata_update=True,
            result={
                "doc_id": entry.doc_id,
                "source_kind": "metadata_updated",
                "reason": "content_hash_match",
                "chunks": chunks,
            },
        )

    async def _metadata_update_required(
        self,
        entry: _PendingDocumentIngest,
        *,
        persisted: Mapping[str, Any] | None = None,
    ) -> bool:
        if not entry.metadata_update_requested:
            return False
        if persisted is None:
            persisted = await self._metadata_index.get(entry.doc_id)
        if not isinstance(persisted, Mapping):
            return True
        return _hash_match_metadata_record(entry.metadata_record) != _hash_match_metadata_record(
            persisted
        )

    def _prepare_metadata_record(
        self,
        file_path: Path,
        *,
        source_uri: str,
        download_locator: str,
        source_options: SourceRetrievalOptions | None = None,
        display_filename: str | None = None,
        title: str | None,
        author: str | None,
        metadata: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        normalized_metadata = normalize_user_metadata(metadata)
        system_metadata = extract_system_metadata(
            download_locator,
            display_filename=display_filename,
            source_uri=source_uri,
            download_locator=download_locator,
        )
        if title is not None:
            system_metadata["title"] = title
        if author is not None:
            system_metadata["author"] = author
        system_metadata.update(normalized_metadata.system)
        return {
            **system_metadata,
            "custom_metadata": normalized_metadata.custom_metadata,
            SOURCE_RETRIEVAL_OPTIONS_FIELD: source_options.payload() if source_options else {},
            # Application-owned crash journal; user metadata cannot override it.
            _FINALIZATION_COMPLETE_KEY: False,
        }

    def _get_ingest_lock(self, doc_id: str) -> asyncio.Lock:
        """Return a per-doc async lock to serialize concurrent ingests of the same file."""
        lock = self._ingest_locks.get(doc_id)
        if lock is None:
            lock = asyncio.Lock()
            self._ingest_locks[doc_id] = lock
        return lock

    async def _settle_failed_replacement(
        self,
        entry: _PendingDocumentIngest,
        snapshots: dict[str, tuple[dict[str, Any] | None, dict[str, Any] | None]],
        error: BaseException,
    ) -> None:
        """Leave exactly one retry identity after an old-ID replacement fails."""
        external = tuple(doc_id for doc_id in entry.replacement_doc_ids if doc_id != entry.doc_id)
        if not external:
            await self._restore_cleanup_after_error(snapshots, error)
            return

        candidate_status = await self._stores.get_doc_status(entry.doc_id)
        # A metadata-only old tombstone cannot safely be recreated. Once the
        # candidate has a status, it is the authoritative failed identity.
        if any(snapshots.get(doc_id, (None, None))[0] is None for doc_id in external):
            if candidate_status is not None:
                for old_doc_id in external:
                    await self._metadata_index.delete(old_doc_id)
                return

            # Enqueue failed before it created a candidate status. The intent
            # metadata written immediately before enqueue must not overwrite a
            # pre-existing canonical candidate that owned another locator.
            candidate_snapshot = snapshots.get(entry.doc_id)
            if candidate_snapshot is not None and candidate_snapshot[0] is not None:
                await self._restore_cleanup_snapshots({entry.doc_id: candidate_snapshot})
            else:
                await self._metadata_index.delete(entry.doc_id)

            # Every external ID was ownership-validated for the incoming
            # locator under its lock. Retain one deterministic retry tombstone
            # and retire only surplus owners, restoring its status when one was
            # available before cleanup.
            authoritative_old = external[0]
            authoritative_snapshot = snapshots.get(authoritative_old)
            if authoritative_snapshot is not None and authoritative_snapshot[0] is not None:
                await self._restore_cleanup_snapshots({authoritative_old: authoritative_snapshot})
            for old_doc_id in external[1:]:
                await self._metadata_index.delete(old_doc_id)
            return

        if candidate_status is None:
            await self._metadata_index.delete(entry.doc_id)
            await self._restore_cleanup_after_error(snapshots, error)
            return

        cancellation = (
            defer_cancellation(None, error) if isinstance(error, asyncio.CancelledError) else None
        )
        delete_task = asyncio.create_task(
            self._lightrag.adelete_by_doc_id(entry.doc_id, delete_llm_cache=True)
        )
        try:
            deletion = await await_shared_cleanup(delete_task)
        except asyncio.CancelledError as exc:
            cancellation = defer_cancellation(cancellation, exc)
            deletion = None
        except Exception:  # LightRAG's delete; the status read below decides
            logger.warning(
                "Deleting the failed replacement %s did not complete", entry.doc_id, exc_info=True
            )
            deletion = None
        deletion_status = lightrag_status(deletion)
        candidate_gone = await self._stores.get_doc_status(entry.doc_id) is None
        if deletion_status in {"success", "not_found"} or candidate_gone:
            await self._metadata_index.delete(entry.doc_id)
            await self._restore_cleanup_snapshots(snapshots)
        else:
            # Candidate remains authoritative; retire only the already-deleted
            # old locator tombstones so the next retry cannot see two owners.
            for old_doc_id in external:
                await self._metadata_index.delete(old_doc_id)
        # The caller re-raises the original cancellation after removing these
        # settled snapshots from the outer compensation set.

    async def _validate_candidate_ownership_if_present(self, entry: _PendingDocumentIngest) -> None:
        """Never replace an unrelated pre-existing canonical candidate."""
        current = await self._metadata_index.get(entry.doc_id)
        if current is None:
            if await self._stores.get_doc_status(entry.doc_id) is not None:
                raise RuntimeError("replacement candidate ownership changed")
            return
        if not isinstance(current, Mapping):
            raise RuntimeError("replacement candidate ownership changed")
        current_map = cast(Mapping[str, Any], current)
        expected_locator = entry.metadata_record.get("download_locator")
        expected_source = entry.metadata_record.get("source_uri")
        if (
            current_map.get("download_locator") != expected_locator
            or current_map.get("source_uri") != expected_source
        ):
            await self._collapse_safe_external_tombstones(entry)
            raise RuntimeError("replacement candidate ownership changed")

    async def _collapse_safe_external_tombstones(
        self,
        entry: _PendingDocumentIngest,
    ) -> None:
        """Retain one proven metadata-only owner without touching corpus rows."""
        external = tuple(
            dict.fromkeys(doc_id for doc_id in entry.replacement_doc_ids if doc_id != entry.doc_id)
        )
        if len(external) < 2:
            return

        # Validate every owner and every status before the first mutation. If
        # any row is uncertain or status-bearing, candidate collision remains
        # a pure fail-closed no-op.
        for doc_id in external:
            await self._validate_replacement_ownership(entry, doc_id)
            if await self._stores.get_doc_status(doc_id) is not None:
                return
        for surplus_doc_id in external[1:]:
            await self._metadata_index.delete(surplus_doc_id)

    async def _validate_replacement_ownership(
        self, entry: _PendingDocumentIngest, doc_id: str
    ) -> None:
        """Prove locator ownership under the already-acquired document lock."""
        accepted = tuple(
            (locator, source_uri)
            for owned_id, locator, source_uri in entry.replacement_ownership
            if owned_id == doc_id
        )
        if not accepted:
            raise RuntimeError("replacement document ownership is unavailable")
        current = await self._metadata_index.get(doc_id)
        if not isinstance(current, Mapping):
            raise RuntimeError("replacement document ownership changed")
        current_map = cast(Mapping[str, Any], current)
        if not any(
            current_map.get("download_locator") == locator
            and current_map.get("source_uri") == source_uri
            for locator, source_uri in accepted
        ):
            raise RuntimeError("replacement document ownership changed")

    async def _restore_cleanup_snapshots(
        self,
        snapshots: dict[str, tuple[dict[str, Any] | None, dict[str, Any] | None]],
    ) -> None:
        """Retain only a DlightRAG-owned hidden repair identity.

        LightRAG document status is upstream state and is never reconstructed
        from a local snapshot after a destructive handoff.
        """
        for doc_id, (_status_snapshot, metadata_snapshot) in snapshots.items():
            if metadata_snapshot is None:
                continue
            current_metadata = await self._metadata_index.get(doc_id)
            if current_metadata is None:
                unpublished_snapshot = dict(metadata_snapshot)
                unpublished_snapshot[_FINALIZATION_COMPLETE_KEY] = False
                await self._metadata_index.upsert(doc_id, unpublished_snapshot)

    async def _restore_cleanup_after_error(
        self,
        snapshots: dict[str, tuple[dict[str, Any] | None, dict[str, Any] | None]],
        error: BaseException,
    ) -> None:
        cancellation = (
            defer_cancellation(None, error) if isinstance(error, asyncio.CancelledError) else None
        )
        cleanup_task = asyncio.create_task(self._restore_cleanup_snapshots(snapshots))
        try:
            await await_shared_cleanup(cleanup_task)
        except asyncio.CancelledError as exc:
            cancellation = defer_cancellation(cancellation, exc)
        except Exception:
            logger.warning("Failed to restore cleaned document snapshots", exc_info=True)
        if cancellation is not None:
            raise cancellation from None

    async def _cleanup_partial_doc(
        self,
        doc_id: str,
        *,
        allow_metadata_tombstone: bool = False,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Remove a document, accepting only a validated metadata-only tombstone."""
        status_snapshot = await self._stores.get_doc_status(doc_id)
        metadata_snapshot = await self._metadata_index.get(doc_id)
        metadata_dict = (
            dict(cast(Mapping[str, Any], metadata_snapshot))
            if isinstance(metadata_snapshot, Mapping)
            else None
        )
        # Publication must stop before the first destructive upstream effect.
        await self._metadata_index.upsert(
            doc_id,
            {_FINALIZATION_COMPLETE_KEY: False},
        )
        if not isinstance(status_snapshot, Mapping):
            if allow_metadata_tombstone and metadata_dict is not None:
                # A prior owner committed deletion but crashed before enqueue.
                # Ownership was revalidated under this doc lock by the caller.
                return None, metadata_dict
            raise RuntimeError("document status snapshot is unavailable")
        status_dict = dict(cast(Mapping[str, Any], status_snapshot))
        full_doc = await self._stores.get_full_doc(doc_id)
        sidecar_uri = _mapping_get(full_doc, "sidecar_location")

        try:
            result = await self._lightrag.adelete_by_doc_id(doc_id, delete_llm_cache=True)
        except BaseException as error:
            current_status = await self._stores.get_doc_status(doc_id)
            if current_status is not None:
                await self._restore_cleanup_after_error(
                    {doc_id: (status_dict, metadata_dict)},
                    error,
                )
            raise
        status = lightrag_status(result)
        if status != "success":
            current_status = await self._stores.get_doc_status(doc_id)
            if current_status is None:
                # Pinned LightRAG deletes doc_status first at its final stage and
                # intentionally treats a later retry as already deleted. Never
                # recreate that row as a zombie.
                return None, metadata_dict
            await self._restore_cleanup_snapshots({doc_id: (status_dict, metadata_dict)})
            raise RuntimeError("LightRAG document deletion was not acknowledged")

        # Keep source metadata until the replacement record is durably written.
        # A hard process exit after deletion can then reconstruct the same ID.
        artifact_dir = resolve_sidecar_uri(sidecar_uri)
        if artifact_dir is not None:
            await asyncio.to_thread(_remove_sidecar_dir, artifact_dir)
        return status_dict, metadata_dict

    async def _finalize_ingested_document(
        self,
        *,
        doc_id: str,
        metadata_record: dict[str, Any],
        parse_engine: str,
        process_options: str,
        commit_complete: bool = True,
    ) -> dict[str, Any]:
        doc_status_raw: Any = await self._stores.get_doc_status(doc_id)
        doc_status: Mapping[str, Any] = (
            cast(Mapping[str, Any], doc_status_raw) if isinstance(doc_status_raw, Mapping) else {}
        )
        if (
            lightrag_status(doc_status if isinstance(doc_status_raw, Mapping) else doc_status_raw)
            != "processed"
        ):
            if parser_unavailable_recorded(
                doc_status if isinstance(doc_status_raw, Mapping) else doc_status_raw
            ):
                raise ParserUnavailableError()
            error_summary: Any = doc_status.get("error_msg") or doc_status.get("content_summary")
            raise RuntimeError(str(error_summary or "LightRAG document processing failed"))

        full_doc = await self._stores.get_full_doc(doc_id)
        light_chunks: list[str] = list(doc_status.get("chunks_list") or [])
        finalized_metadata = dict(metadata_record)
        finalized_metadata[_FINALIZATION_COMPLETE_KEY] = commit_complete
        visual_trace = await self._overwrite_sidecar_image_vectors(
            doc_id=doc_id,
            sidecar_location=_mapping_get(full_doc, "sidecar_location"),
            chunk_ids=set(light_chunks),
        )
        await self._label_bm25_languages(light_chunks)
        # The DlightRAG-owned marker is the only publication commit point.
        # LightRAG's upstream PROCESSED status remains untouched when any
        # idempotent finalizer fails, so retry re-enters finalization only.
        await self._metadata_index.upsert(doc_id, finalized_metadata)

        result: dict[str, Any] = {
            "doc_id": doc_id,
            "source_kind": "document",
            "chunks": light_chunks,
            "parse_engine": parse_engine,
            "process_options": process_options,
        }
        if isinstance(visual_trace, dict):
            result["visual_embedding"] = visual_trace
            if visual_trace.get("warnings"):
                result["warnings"] = list(visual_trace["warnings"])
        return result

    async def _commit_finalization_complete(
        self,
        doc_id: str,
        metadata_record: dict[str, Any],
    ) -> None:
        """Commit replacement completion only after old-owner retirement."""
        try:
            doc_status = await self._stores.get_doc_status(doc_id)
        except Exception as error:
            raise RetryOutcomeUncertainError(
                "replacement finalization status is uncertain"
            ) from error
        if lightrag_status(doc_status) != "processed":
            raise RetryOutcomeUncertainError("replacement finalization status is uncertain")
        completed = dict(metadata_record)
        completed[_FINALIZATION_COMPLETE_KEY] = True
        await self._metadata_index.upsert(doc_id, completed)

    def _parser_directives_for(self, file_path: Path) -> tuple[str, str, dict[str, Any] | None]:
        directives = resolve_parser_directives(
            file_path,
            parser_rules=self._parser_rules,
            require_external_endpoint=False,
        )
        parse_engine = encode_parse_engine(directives.engine, directives.engine_params)
        chunk_options = self._chunk_options_for_directives(
            directives.process_options,
            directives.chunk_params,
        )
        return parse_engine, directives.process_options, chunk_options

    def _chunk_options_for_directives(
        self,
        process_options: str,
        chunk_params: dict[str, dict[str, Any]],
    ) -> dict[str, Any] | None:
        if not chunk_params:
            return None

        merged = self._base_chunk_options(process_options)
        for selector, params in chunk_params.items():
            key = chunk_strategy_key(selector)
            current = merged.get(key)
            merged[key] = {
                **(current if isinstance(current, dict) else {}),
                **params,
            }
        return merged

    def _base_chunk_options(self, process_options: str) -> dict[str, Any]:
        if self._chunk_options:
            return deepcopy(self._chunk_options)
        return resolve_chunk_options(
            getattr(self._lightrag, "addon_params", None),
            process_options=process_options,
        )

    def _batch_chunk_options(
        self,
        entries: Sequence[_PendingDocumentIngest],
    ) -> list[dict[str, Any]] | dict[str, Any] | None:
        if not any(entry.chunk_options is not None for entry in entries):
            return deepcopy(self._chunk_options) if self._chunk_options else None
        options: list[dict[str, Any]] = []
        for entry in entries:
            if entry.chunk_options is not None:
                options.append(entry.chunk_options)
                continue
            _, process_options = _required_enqueue_fields(entry)
            options.append(self._base_chunk_options(process_options))
        return options

    async def _overwrite_sidecar_image_vectors(
        self,
        *,
        doc_id: str,
        sidecar_location: str | None,
        chunk_ids: set[str],
    ) -> dict[str, Any] | None:
        if not self._document_embedder.image_enabled:
            return None
        # A unified multimodal embedder (image support probed at startup) fuses the
        # VLM description with the image into one vector, keeping the visual chunk
        # reachable by text queries.
        artifact_dir = resolve_sidecar_uri(sidecar_location)
        if artifact_dir is None or not artifact_dir.exists():
            return None

        assets = [
            asset
            for asset in collect_lightrag_drawing_assets(artifact_dir, doc_id=doc_id)
            if asset.chunk_id in chunk_ids and asset.image_path.exists()
        ]
        if not assets:
            return None

        descriptions = await self._fetch_chunk_descriptions([a.chunk_id for a in assets])
        inputs = [
            DocumentEmbeddingInput(
                key=asset.chunk_id,
                text=descriptions.get(asset.chunk_id, ""),
                image_path=asset.image_path,
            )
            for asset in assets
        ]
        async with self._telemetry.observe(
            "ingest-documents",
            metadata={
                "stage": "sidecar_visual_embedding",
                "doc_id": doc_id,
                "asset_count": len(inputs),
            },
        ) as observation:
            embedded, trace = await self._document_embedder.aembed_documents(inputs)
            image_rejected = sum(1 for item in embedded if item.fallback_reason == "image_rejected")
            provider_fallback = sum(
                1 for item in embedded if item.fallback_reason == "fused_provider_failed"
            )
            # Fail hard only when no vectors were produced, all items failed, or
            # failed items occurred with zero fused embeddings. Degraded completion
            # where trace.failed == 0 and every input received a valid text-fallback
            # vector succeeds with an explicit warning; hard provider refusals
            # (MODEL_CALL_REFUSALS) propagate directly out of aembed_documents.
            all_visual_failed = (
                not embedded
                or trace.failed >= len(inputs)
                or (trace.fused == 0 and trace.failed > 0)
            )
            warnings: list[str] = []
            if image_rejected:
                warnings.append(
                    f"{image_rejected} drawing image(s) unreadable or below minimum pixel "
                    "threshold; fell back to text embedding"
                )
            if trace.fused_to_text_fallback:
                warnings.append(
                    f"{trace.fused_to_text_fallback} drawing image(s) fell back from fused "
                    f"to text embedding ({trace.error_type or 'provider_error'})"
                )
            if trace.failed:
                warnings.append(
                    f"{trace.failed} drawing image(s) could not be embedded "
                    f"({trace.error_type or 'embedding_error'})"
                )
            visual_trace: dict[str, Any] = {
                "total": len(inputs),
                "fused": trace.fused,
                "text": trace.text,
                "image_rejected": image_rejected,
                "fused_to_text_fallback": trace.fused_to_text_fallback,
                "provider_fallback": provider_fallback,
                "failed": trace.failed,
                "error_type": trace.error_type,
                "warnings": warnings,
            }
            if all_visual_failed:
                observation.update(
                    level="ERROR",
                    output=visual_trace,
                    status_message="required sidecar visual fusion failed for all items",
                )
                raise RuntimeError("required sidecar visual fusion did not complete")

            if warnings:
                logger.warning(
                    "Sidecar visual embedding degraded for doc_id=%s: fused=%d text=%d "
                    "image_rejected=%d fused_to_text_fallback=%d failed=%d error_type=%s",
                    safe_log_text(doc_id),
                    trace.fused,
                    trace.text,
                    image_rejected,
                    trace.fused_to_text_fallback,
                    trace.failed,
                    trace.error_type,
                )
                observation.update(level="WARNING", output=visual_trace)
            else:
                logger.debug(
                    "Sidecar document embedding outcomes: fused=%d text=%d fallback=%d failed=%d",
                    trace.fused,
                    trace.text,
                    trace.fused_to_text_fallback,
                    trace.failed,
                )
                observation.update(output=visual_trace)

            vectors = {item.key: item.vector for item in embedded}
            if vectors:
                await self._stores.overwrite_chunk_vectors(
                    vectors,
                    embedding_dim=self._document_embedder.dimension,
                )
            return visual_trace

    async def _fetch_chunk_descriptions(self, chunk_ids: list[str]) -> dict[str, str]:
        """Return {chunk_id: VLM description} to fuse into visual-chunk vectors."""
        rows = await self._stores.fetch_chunk_contents(chunk_ids)
        return {str(row["id"]): str(row.get("content") or "") for row in rows if row.get("id")}

    async def _label_bm25_languages(self, chunk_ids: list[str]) -> None:
        classifier = self._bm25_language_classifier
        if classifier is None or not chunk_ids:
            return
        rows = await self._stores.fetch_chunk_contents(chunk_ids)

        # lingua n-gram detection is CPU-bound and runs over every chunk of the
        # document, so keep it off the loop serving concurrent queries.
        def _detect() -> dict[str, str]:
            return {
                str(row["id"]): classifier.detect(str(row.get("content") or ""))
                for row in rows
                if row.get("id")
            }

        labels = await asyncio.to_thread(_detect)
        if labels:
            await self._stores.update_chunk_bm25_languages(labels)


def _remove_sidecar_dir(artifact_dir: Path) -> None:
    if artifact_dir.exists():
        shutil.rmtree(artifact_dir, ignore_errors=True)


async def _end_queue_run(queue_run: asyncio.Task[Any], ending: BaseException) -> None:
    """Let a queue run end before the ingest that started it: cancelled, or finished.

    A cancelled ingest cancels its queue run; any other error lets it finish. A
    failure of its own gives way to what is ending the ingest, and is logged.
    """
    if not isinstance(ending, Exception):
        queue_run.cancel()
    (outcome,) = await asyncio.gather(queue_run, return_exceptions=True)
    if isinstance(outcome, Exception) and outcome is not ending:
        logger.warning(
            "LightRAG's queue run failed as its ingest ended (%s)", type(outcome).__name__
        )


def _ready_for_enqueue(placed: Sequence[_PlacedInput]) -> None:
    """Free each parser input's archive name and keep each staged own copy."""
    for item in placed:
        clear_archived_source(item.parser_input)
        if item.own_copy is not None:
            staged, kept = item.own_copy
            os.replace(staged, kept)


def _discard_staged_copies(placed: Iterable[_PlacedInput]) -> None:
    for item in placed:
        if item.own_copy is None:
            continue
        staged, _kept = item.own_copy
        try:
            staged.unlink(missing_ok=True)
        except OSError:
            logger.debug("Failed to remove a staged copy: %s", staged, exc_info=True)


def _entry_filename(entry: _PendingDocumentIngest) -> str:
    return safe_source_filename(
        str(entry.metadata_record.get("filename") or entry.source_path.name)
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _prepare_ingest_item(
    path: str | Path | PreparedIngestFile, *, workspace: str
) -> PreparedIngestFile:
    if isinstance(path, PreparedIngestFile):
        return path
    parser_path = Path(path)
    return PreparedIngestFile(
        parser_path=parser_path,
        source_uri=_raw_path_source_uri(parser_path, workspace=workspace),
        download_locator=str(parser_path.resolve()),
        source_uri_explicit=False,
        download_locator_explicit=False,
    )


def _hash_match_metadata_record(metadata_record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "filename": metadata_record.get("filename"),
        "filename_stem": metadata_record.get("filename_stem"),
        "source_uri": metadata_record.get("source_uri"),
        "download_locator": metadata_record.get("download_locator"),
        SOURCE_RETRIEVAL_OPTIONS_FIELD: metadata_record.get(SOURCE_RETRIEVAL_OPTIONS_FIELD) or {},
        "file_extension": metadata_record.get("file_extension"),
        "title": metadata_record.get("title"),
        "author": metadata_record.get("author"),
        "creation_date": metadata_record.get("creation_date"),
        "custom_metadata": deepcopy(metadata_record.get("custom_metadata")) or {},
    }


def _raw_path_source_uri(path: Path, *, workspace: str) -> str:
    digest = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()
    return local_source_uri(workspace, Path(digest) / path.name)


def _source_contract_update_requested(item: PreparedIngestFile) -> bool:
    return (
        item.source_uri_explicit or item.download_locator_explicit or item.display_filename_explicit
    )


def _overlay_metadata(
    defaults: Mapping[str, Any] | None,
    overlay: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    if defaults is None:
        return overlay
    if overlay is None:
        return defaults
    return {**defaults, **overlay}


def _mapping_get(value: Any, key: str) -> Any:
    if isinstance(value, Mapping):
        return cast(Mapping[str, Any], value).get(key)
    return getattr(value, key, None)


def _required_enqueue_fields(entry: _PendingDocumentIngest) -> tuple[str, str]:
    if entry.parse_engine is None or entry.process_options is None:
        raise RuntimeError("ingest decision resolved without parser directives")
    return entry.parse_engine, entry.process_options


def _canonical_file_doc_id(path: Path) -> str:
    """Match LightRAG's file-backed document id derivation."""
    return compute_mdhash_id(normalize_document_file_path(path), prefix="doc-")


__all__ = [
    "PreparedIngestFile",
    "UnifiedIngestionEngine",
]
