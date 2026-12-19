# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Durable Corpus Mutation acceptance and execution on the common RunRuntime."""

from __future__ import annotations

import asyncio
import datetime
import errno
import hashlib
import logging
import os
import shutil
import stat
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import (
    AbstractContextManager,
    AsyncExitStack,
    nullcontext,
)
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Protocol, assert_never, cast
from uuid import UUID, uuid7

from dlightrag.application.errors import ApplicationError, ApplicationUnavailableError
from dlightrag.application.runs import (
    RunAdmission,
    RunAdmissionScheduler,
    RunCreation,
    RunReplayer,
    RunView,
)
from dlightrag.engine.ai.bindings import (
    MODEL_CONNECTION_REVOKED,
    BindingsSource,
    ConnectionRevokedError,
    NoModelConfiguredError,
    pinned_to,
)
from dlightrag.engine.dependencies import (
    DependencyComponent,
    ParserUnavailableError,
    classify_transient_dependency,
    dependency_component_from_checkpoint,
    next_dependency_retry,
)
from dlightrag.engine.rag.corpus.contracts import IngestDocument
from dlightrag.engine.rag.corpus.ingestion.errors import (
    ParserInputPlacementError,
    RetryOutcomeUncertainError,
)
from dlightrag.engine.rag.corpus.ingestion.paths import (
    RUN_STAGES_DIR_NAME,
    document_name,
    reserved_corpus_name,
)
from dlightrag.engine.rag.corpus.ingestion.uploads import safe_upload_relative_path
from dlightrag.engine.rag.lightrag.status import lightrag_status
from dlightrag.engine.rag.workspace.pool import WorkspacePool
from dlightrag.engine.rag.workspace.ports import CorpusMaintenanceStore, WorkspaceWriteFencedError
from dlightrag.engine.rag.workspace.workspaces import require_canonical_workspace_id
from dlightrag.engine.runtime.coordinator import (
    LeaseLostError,
    RunExecutor,
    RunSession,
)
from dlightrag.engine.runtime.policy import CORPUS_MUTATION_RUN_RETENTION_SECONDS
from dlightrag.engine.runtime.records import (
    Deferred,
    Failed,
    PreparedRunEnvelope,
    RunAccessScope,
    RunDeletion,
    RunExecutionOutcome,
    Succeeded,
    WaitingForRepair,
    run_request_fingerprint,
)
from dlightrag.engine.runtime.records import RunCreation as RuntimeRunCreation
from dlightrag.engine.runtime.store import RunSweepReader
from dlightrag.engine.runtime.sweep_gate import (
    TreeAudit,
    database_matches_volume,
    volume_mismatch,
)

from .errors import (
    CorpusMutationInputError,
    CorpusMutationUnavailableError,
    UnsafeUploadNameError,
    UploadTooLargeError,
    WorkspaceNotFoundError,
)
from .service import IngestSpec, safe_upload_basename

type CorpusMutationAction = Literal[
    "ingest", "replace", "delete", "retry", "reset", "delete_workspace"
]
type DependencyStateCallback = Callable[[DependencyComponent], None]
type RetrySelector = Literal["all_retryable"]


@dataclass(frozen=True, slots=True)
class _ActionSpec:
    """What one Corpus Mutation action accepts and how its recovery behaves."""

    # Prepared-input fields beside action, workspace, and track_id.
    fields: frozenset[str]
    # Reads a source (ingest/replace) rather than selecting existing documents.
    source_based: bool
    # A recovered handoff is never repeated without repair evidence.
    destructive: bool
    # Enqueues LightRAG pipeline work under the Run's track id, so recovery first
    # reconciles what upstream already did.
    tracks_upstream: bool
    # Calls a model (extraction, merge summaries, a delete's knowledge-graph rebuild), so it
    # pins a Model Bindings revision and is refused where the deployment has none.
    calls_model: bool


# The one list of actions; validation, recovery, and projections derive from it.
_ACTIONS: Mapping[CorpusMutationAction, _ActionSpec] = MappingProxyType(
    {
        "ingest": _ActionSpec(frozenset({"source", "staged_sources"}), True, False, True, True),
        "replace": _ActionSpec(frozenset({"source", "staged_sources"}), True, True, True, True),
        "delete": _ActionSpec(
            frozenset({"file_paths", "filenames", "document_ids"}), False, True, False, True
        ),
        "retry": _ActionSpec(frozenset({"document_ids", "selector"}), False, True, True, True),
        "reset": _ActionSpec(frozenset({"supersedes_run_id"}), False, True, False, False),
        "delete_workspace": _ActionSpec(
            frozenset({"supersedes_run_id"}), False, True, False, False
        ),
    }
)

_CONNECTION_REVOKED_MESSAGE = (
    "A Model Connection this corpus operation needs was revoked. An administrator enters its key "
    "again in Settings; then submit it again."
)
_REPAIR_REASON = "The upstream corpus outcome is not safe to repeat automatically."
_REPAIR_REMEDY = "Inspect the public LightRAG state, repair it, then resume this Run."
logger = logging.getLogger(__name__)

#: The prepared-input field that names the Model Bindings revision the Run was accepted with.
MODEL_BINDINGS_REVISION = "model_bindings_revision"
_MAX_RESULT_DOCUMENTS = 100
#: The failures of a Run that reached its documents and saw some of them fail.
_DOCUMENT_FAILURE_KINDS = frozenset(
    {"corpus_mutation_document_failed", "corpus_retry_document_failed"}
)
_DESTRUCTIVE_ACTIONS = frozenset(action for action, spec in _ACTIONS.items() if spec.destructive)
_SUCCESSOR_PAGE_LIMIT = 100
_UPLOAD_CHUNK_BYTES = 1024 * 1024
_DEFER_BASE_SECONDS = 2
_DEFER_MAX_SECONDS = 60


class CorpusMutationStore(RunReplayer[RuntimeRunCreation], Protocol):
    async def accept_run(
        self, *, envelope: PreparedRunEnvelope, run_id: str
    ) -> RuntimeRunCreation: ...

    async def record_corpus_window(
        self,
        *,
        run_id: str,
        workspace: str,
        window_number: int,
        docs: int,
        chunks: int,
    ) -> bool: ...

    async def list_runs(
        self, *, owner_id: str, after_run_id: str | None = None, limit: int = 50
    ) -> Sequence[Any]: ...

    async def request_cancellation(self, *, owner_id: str, run_id: str) -> Any: ...


@dataclass(frozen=True, slots=True)
class StagedCorpusSource:
    """One bounded upload atomically committed to a Run-exclusive source path."""

    path: Path
    filename: str
    content_sha256: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class UploadLimits:
    """Bounds every upload surface shares: one file, one request, and file count."""

    file_bytes: int
    request_bytes: int
    request_files: int = 100


class CorpusMutationService:
    """Accept all product corpus writes as generic ``corpus_mutation`` Runs.

    Local sources are read from ``source_root/<workspace>``, the folder operators
    place them in, which this service never writes. Every Run stage lives under
    ``corpus_root``, this service's own corpus directory.
    """

    def __init__(
        self,
        *,
        source_root: Path,
        corpus_root: Path,
        store: CorpusMutationStore,
        coordinator: RunAdmissionScheduler,
        upload_limits: UploadLimits,
        workspace_exists: Callable[[str], Awaitable[bool]],
        writable: bool = True,
        default_workspace: str = "default",
        bindings: BindingsSource | None = None,
    ) -> None:
        self._source_root = Path(source_root)
        self._corpus_root = Path(corpus_root)
        self._workspace_exists = workspace_exists
        self._store = store
        self._admission = RunAdmission(
            run_kind="corpus_mutation",
            lane="corpus_mutation",
            runtime="Corpus Mutation",
            retention_seconds=CORPUS_MUTATION_RUN_RETENTION_SECONDS,
            input_error=CorpusMutationInputError,
            scheduler=coordinator,
        )
        self._upload_limits = upload_limits
        self._writable = writable
        self._default_workspace = require_canonical_workspace_id(default_workspace)
        #: The head a model-calling action pins, read once at the door (ADR 0127). A process that
        #: composes no registry (the owner-data erase command) has none, and can accept only the
        #: actions that call no model.
        self._bindings = bindings

    def _require_writable(self, request: str) -> None:
        """Refuse a corpus write before any of it happens, and say who can take it."""
        if not self._writable:
            raise CorpusMutationUnavailableError(request=request)

    async def replay(
        self,
        *,
        submitted_by: str,
        idempotency_key: str | None,
        normalized_request: Mapping[str, Any],
    ) -> RunCreation | None:
        """Resolve a supplied digest/key before receiving an upload body."""
        replay = await self._admission.replay(
            self._store,
            submitted_by=submitted_by,
            idempotency_key=idempotency_key,
            fingerprint=run_request_fingerprint(normalized_request),
        )
        return RunCreation.from_runtime(replay) if replay is not None else None

    async def create_ingest(
        self,
        *,
        workspace: str,
        spec: IngestSpec,
        submitted_by: str,
        idempotency_key: str | None = None,
    ) -> RunCreation:
        self._require_writable("the ingest")
        canonical = require_canonical_workspace_id(workspace)
        action: CorpusMutationAction = "replace" if bool(spec.replace) else "ingest"
        request = {
            "action": action,
            "workspace": canonical,
            "source": spec.model_dump(mode="json", exclude_none=True),
        }
        if spec.source_type != "local":
            replay = await self.replay(
                submitted_by=submitted_by,
                idempotency_key=idempotency_key,
                normalized_request=request,
            )
            if replay is not None:
                return replay
            await self._require_workspace(canonical, action)
            run_id = str(uuid7())
            return await self._accept(
                run_id=run_id,
                workspace=canonical,
                submitted_by=submitted_by,
                idempotency_key=idempotency_key,
                normalized_request=request,
                payload={**request, "staged_sources": [], "track_id": _track_id(run_id)},
            )

        await self._require_workspace(canonical, action)
        run_id = str(uuid7())
        execution_spec, staged_sources = await asyncio.to_thread(
            self._snapshot_local_spec, run_id, canonical, spec
        )
        # A local source is identified by the bytes it had, so a retried key can
        # only be matched once they are staged.
        normalized_request = {
            **request,
            "staged_sources": [
                {"content_sha256": item["content_sha256"], "size_bytes": item["size_bytes"]}
                for item in staged_sources
            ],
        }
        try:
            replay = await self.replay(
                submitted_by=submitted_by,
                idempotency_key=idempotency_key,
                normalized_request=normalized_request,
            )
        except BaseException:
            await self.discard_staged_run(workspace=canonical, run_id=run_id)
            raise
        if replay is not None:
            await self.discard_staged_run(workspace=canonical, run_id=run_id)
            return replay
        return await self._accept_staged(
            run_id=run_id,
            workspace=canonical,
            submitted_by=submitted_by,
            idempotency_key=idempotency_key,
            normalized_request=normalized_request,
            payload={
                **request,
                "source": execution_spec.model_dump(mode="json", exclude_none=True),
                "staged_sources": staged_sources,
                "track_id": _track_id(run_id),
            },
        )

    async def create_staged_ingest(
        self,
        *,
        workspace: str,
        run_id: str,
        staged: StagedCorpusSource,
        submitted_by: str,
        idempotency_key: str | None = None,
        title: str | None = None,
        author: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        replace: bool = False,
    ) -> RunCreation:
        """Accept one upload that ``stage_uploads`` staged for ``run_id``."""
        self._require_writable("the upload")
        canonical = require_canonical_workspace_id(workspace)
        action: CorpusMutationAction = "replace" if replace else "ingest"
        defaults = {
            **({"title": title} if title is not None else {}),
            **({"author": author} if author is not None else {}),
            **({"metadata": dict(metadata)} if metadata is not None else {}),
        }
        request = {
            "action": action,
            "workspace": canonical,
            "source": {
                "source_type": "local",
                "filename": staged.filename,
                "content_sha256": staged.content_sha256,
                "size_bytes": staged.size_bytes,
                **defaults,
            },
        }
        return await self._accept_staged(
            run_id=run_id,
            workspace=canonical,
            submitted_by=submitted_by,
            idempotency_key=idempotency_key,
            normalized_request=request,
            payload={
                **request,
                "source": {
                    "source_type": "local",
                    "documents": [{"path": str(staged.path)}],
                    "replace": replace,
                    **defaults,
                },
                "staged_sources": [_staged_source_record(staged)],
                "track_id": _track_id(run_id),
            },
        )

    async def create_staged_batch(
        self,
        *,
        workspace: str,
        run_id: str,
        staged: Sequence[StagedCorpusSource],
        submitted_by: str,
        idempotency_key: str | None = None,
        replace: bool = False,
    ) -> RunCreation:
        """Accept the uploads ``stage_uploads`` staged for ``run_id`` as one Run."""
        self._require_writable("the upload")
        if not staged:
            raise ValueError("at least one staged source is required")
        canonical = require_canonical_workspace_id(workspace)
        action: CorpusMutationAction = "replace" if replace else "ingest"
        request = {
            "action": action,
            "workspace": canonical,
            "sources": [
                {
                    "filename": item.filename,
                    "content_sha256": item.content_sha256,
                    "size_bytes": item.size_bytes,
                }
                for item in staged
            ],
        }
        return await self._accept_staged(
            run_id=run_id,
            workspace=canonical,
            submitted_by=submitted_by,
            idempotency_key=idempotency_key,
            normalized_request=request,
            payload={
                **request,
                "source": {
                    "source_type": "local",
                    "documents": [{"path": str(item.path)} for item in staged],
                    "replace": replace,
                },
                "staged_sources": [_staged_source_record(item) for item in staged],
                "track_id": _track_id(run_id),
            },
        )

    async def _accept_staged(
        self,
        *,
        run_id: str,
        workspace: str,
        submitted_by: str,
        idempotency_key: str | None,
        normalized_request: Mapping[str, Any],
        payload: Mapping[str, Any],
    ) -> RunCreation:
        """Accept a Run over the stage this request wrote, which it removes unless accepted."""
        try:
            creation = await self._accept(
                run_id=run_id,
                workspace=workspace,
                submitted_by=submitted_by,
                idempotency_key=idempotency_key,
                normalized_request=normalized_request,
                payload=payload,
            )
        except BaseException:
            await self.discard_staged_run(workspace=workspace, run_id=run_id)
            raise
        if creation.replayed and creation.run.run_id != run_id:
            await self.discard_staged_run(workspace=workspace, run_id=run_id)
        return creation

    async def create_delete(
        self,
        *,
        workspace: str,
        submitted_by: str,
        file_paths: Sequence[str] = (),
        filenames: Sequence[str] = (),
        document_ids: Sequence[str] = (),
        idempotency_key: str | None = None,
    ) -> RunCreation:
        self._require_writable("the delete")
        selectors = {
            "file_paths": _bounded_unique(file_paths),
            "filenames": _bounded_unique(filenames),
            "document_ids": _bounded_unique(document_ids),
        }
        if not any(selectors.values()):
            raise CorpusMutationInputError("at least one exact document identifier is required")
        return await self._create_action(
            action="delete",
            workspace=workspace,
            submitted_by=submitted_by,
            idempotency_key=idempotency_key,
            fields=selectors,
        )

    async def create_retry(
        self,
        *,
        workspace: str,
        submitted_by: str,
        document_ids: Sequence[str] = (),
        selector: RetrySelector | None = None,
        idempotency_key: str | None = None,
    ) -> RunCreation:
        self._require_writable("the retry")
        ids = _bounded_unique(document_ids)
        if bool(ids) == bool(selector):
            raise CorpusMutationInputError(
                "provide document_ids or selector='all_retryable', but not both"
            )
        if selector not in {None, "all_retryable"}:
            raise CorpusMutationInputError("unknown retry selector")
        return await self._create_action(
            action="retry",
            workspace=workspace,
            submitted_by=submitted_by,
            idempotency_key=idempotency_key,
            fields={"document_ids": ids, "selector": selector},
        )

    async def create_reset(
        self,
        *,
        workspace: str,
        submitted_by: str,
        supersedes_run_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> RunCreation:
        self._require_writable("the Corpus Reset")
        return await self._create_action(
            action="reset",
            workspace=workspace,
            submitted_by=submitted_by,
            idempotency_key=idempotency_key,
            fields={"supersedes_run_id": supersedes_run_id},
        )

    async def create_workspace_delete(
        self,
        *,
        workspace: str,
        submitted_by: str,
        supersedes_run_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> RunCreation:
        """Accept the Workspace's final mutation: a full reset, then identity removal.

        Like a Corpus Reset it may supersede the Workspace's mutation waiting for
        repair, which would otherwise hold the FIFO lane ahead of it for good.
        """
        self._require_writable("the Workspace Delete")
        if require_canonical_workspace_id(workspace) == self._default_workspace:
            raise CorpusMutationInputError(
                "The default workspace cannot be deleted; reset its corpus instead."
            )
        return await self._create_action(
            action="delete_workspace",
            workspace=workspace,
            submitted_by=submitted_by,
            idempotency_key=idempotency_key,
            # Omitted when absent, so a plain delete keeps its request fingerprint.
            fields={"supersedes_run_id": supersedes_run_id} if supersedes_run_id else {},
        )

    async def _create_action(
        self,
        *,
        action: CorpusMutationAction,
        workspace: str,
        submitted_by: str,
        idempotency_key: str | None,
        fields: Mapping[str, Any],
    ) -> RunCreation:
        canonical = require_canonical_workspace_id(workspace)
        request = {"action": action, "workspace": canonical, **dict(fields)}
        replay = await self.replay(
            submitted_by=submitted_by,
            idempotency_key=idempotency_key,
            normalized_request=request,
        )
        if replay is not None:
            return replay
        await self._require_workspace(canonical, action)
        run_id = str(uuid7())
        return await self._accept(
            run_id=run_id,
            workspace=canonical,
            submitted_by=submitted_by,
            idempotency_key=idempotency_key,
            normalized_request=request,
            payload={**request, "track_id": _track_id(run_id)},
        )

    async def _require_workspace(self, workspace: str, action: CorpusMutationAction) -> None:
        """Refuse a corpus write to a Workspace the catalog does not list.

        Every write needs a created Workspace: data written under an unlisted name
        is invisible to the catalog and its access rules, and a misspelled reset
        would otherwise "succeed" on an empty corpus. An unreadable catalog refuses
        rather than letting the write through.
        """
        try:
            registered = await self._workspace_exists(workspace)
        except ApplicationError:
            raise
        except Exception as exc:
            raise ApplicationUnavailableError(
                "Workspace catalog is temporarily unavailable"
            ) from exc
        if not registered:
            raise WorkspaceNotFoundError(
                "Workspace no longer exists"
                if action == "delete_workspace"
                else "Workspace does not exist; create it first"
            )

    def _pinned_revision(self, action: CorpusMutationAction) -> str | None:
        """The Model Bindings revision this action is accepted with. One that calls a model is
        refused where the head is unconfigured or unreadable; ``reset`` and ``delete_workspace``
        call none, and are accepted either way."""
        head = self._bindings.head() if self._bindings is not None else None
        if head is None and _ACTIONS[action].calls_model:
            raise NoModelConfiguredError
        return head.revision if head is not None else None

    async def _accept(
        self,
        *,
        run_id: str,
        workspace: str,
        submitted_by: str,
        idempotency_key: str | None,
        normalized_request: Mapping[str, Any],
        payload: Mapping[str, Any],
    ) -> RunCreation:
        try:
            revision = self._pinned_revision(payload["action"])
        except NoModelConfiguredError:
            # The door asks for a model only to pin a new Run: a keyed retry of what a key
            # already accepted is answered from that, with or without one.
            replay = await self.replay(
                submitted_by=submitted_by,
                idempotency_key=idempotency_key,
                normalized_request=normalized_request,
            )
            if replay is None:
                raise
            return replay
        creation = await self._admission.admit(
            self._store.accept_run,
            run_id=run_id,
            submitted_by=submitted_by,
            access_scope=RunAccessScope(kind="workspace", scope_id=workspace),
            idempotency_key=idempotency_key,
            fingerprint=run_request_fingerprint(normalized_request),
            payload={
                **payload,
                MODEL_BINDINGS_REVISION: revision,
            },
            accepted_input={
                "action": str(payload["action"]),
                "workspace": workspace,
                **_accepted_selector(payload),
            },
            supersedes_run_id=(
                str(payload["supersedes_run_id"])
                if payload.get("supersedes_run_id") is not None
                else None
            ),
        )
        return RunCreation.from_runtime(creation)

    @property
    def upload_limits(self) -> UploadLimits:
        return self._upload_limits

    async def stage_uploads(
        self,
        *,
        workspace: str,
        run_id: str,
        uploads: Sequence[tuple[str, Any]],
        content_sha256: str | None = None,
    ) -> list[StagedCorpusSource]:
        """Stage one request's files under the shared per-file and per-request caps.

        Every file is bounded by the per-file cap and by what the request has left,
        so no surface can let one file use the whole request budget. A file whose
        path a folder listing would skip is left out; a name no document may have,
        and two files that would become one document, are refused before any is
        staged. A failed file removes the whole Run stage.
        """
        self._require_writable("the upload")
        limits = self._upload_limits
        if not uploads:
            raise CorpusMutationInputError("at least one upload is required")
        await self._require_workspace(require_canonical_workspace_id(workspace), "ingest")
        if len(uploads) > limits.request_files:
            raise UploadTooLargeError(f"upload contains more than {limits.request_files} files")
        if content_sha256 is not None and len(uploads) != 1:
            raise CorpusMutationInputError("content_sha256 is supported only for a single upload")
        # A folder upload carries what a folder listing skips (.DS_Store, a parser
        # folder), and leaves it out the same way.
        uploads = [
            (filename, reader)
            for filename, reader in uploads
            if not any(reserved_corpus_name(part) for part in _upload_path(filename).parts)
        ]
        if not uploads:
            raise CorpusMutationInputError(
                "upload contains no files to ingest: files named with a leading dot, "
                "or inside such a folder or a corpus folder, are skipped"
            )
        names: set[str] = set()
        for filename, _reader in uploads:
            _claim_document_name(names, _upload_basename(filename))
        staged: list[StagedCorpusSource] = []
        remaining = limits.request_bytes
        for ordinal, (filename, reader) in enumerate(uploads):
            if remaining <= 0:
                await self.discard_staged_run(workspace=workspace, run_id=run_id)
                raise UploadTooLargeError(f"upload exceeds {limits.request_bytes} bytes")
            item = await self.stage_upload(
                workspace=workspace,
                run_id=run_id,
                filename=filename,
                reader=reader,
                max_bytes=min(limits.file_bytes, remaining),
                content_sha256=content_sha256,
                ordinal=ordinal,
            )
            staged.append(item)
            remaining -= item.size_bytes
        return staged

    async def stage_upload(
        self,
        *,
        workspace: str,
        run_id: str,
        filename: str,
        reader: Any,
        max_bytes: int,
        content_sha256: str | None = None,
        ordinal: int = 0,
    ) -> StagedCorpusSource:
        """Stream, hash and bound one upload into its own folder of the Run's stage.

        Nothing reads a stage before its Run is accepted, and a Run ingests only the
        files it lists, so a half-written file needs no scratch folder: a failure
        removes the whole stage.
        """
        self._require_writable("the upload")
        canonical = require_canonical_workspace_id(workspace)
        name = _upload_basename(filename)
        expected = content_sha256.lower() if content_sha256 else None
        if expected is not None and (
            len(expected) != 64 or any(ch not in "0123456789abcdef" for ch in expected)
        ):
            raise CorpusMutationInputError(
                "content_sha256 must be a lowercase or uppercase SHA-256 hex digest"
            )
        target = self._run_root(canonical, run_id) / "sources" / str(ordinal) / name
        try:
            await asyncio.to_thread(target.parent.mkdir, parents=True)
            digest = hashlib.sha256()
            size = 0
            with target.open("xb") as stream:
                while chunk := await reader.read(_UPLOAD_CHUNK_BYTES):
                    size += len(chunk)
                    if size > max_bytes:
                        raise UploadTooLargeError(f"upload exceeds {max_bytes} bytes")
                    digest.update(chunk)
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
            actual = digest.hexdigest()
            if expected is not None and actual != expected:
                raise CorpusMutationInputError("content_sha256 does not match the uploaded bytes")
        except BaseException:
            await self.discard_staged_run(workspace=canonical, run_id=run_id)
            raise
        return StagedCorpusSource(
            path=target,
            filename=safe_upload_relative_path(filename).as_posix(),
            content_sha256=actual,
            size_bytes=size,
        )

    async def discard_staged_run(self, *, workspace: str, run_id: str) -> None:
        """Delete one Run's stage, whole, without leaking its layout."""
        run_root = self._run_root(require_canonical_workspace_id(workspace), run_id)
        await asyncio.to_thread(shutil.rmtree, run_root, True)

    async def discard_cancelled_run(self, run: RunView) -> None:
        """Drop the stage of a Corpus Mutation that cancellation ended while queued.

        It never ran, so its executor, which otherwise removes the stage, never
        will; nothing else reads it.
        """
        if run.run_kind == "corpus_mutation" and run.access_scope_kind == "workspace":
            await self.discard_staged_run(workspace=run.access_scope_id, run_id=run.run_id)

    def _run_root(self, workspace: str, run_id: str) -> Path:
        return _run_stage_root(self._corpus_root, workspace, run_id)

    def _snapshot_local_spec(
        self, run_id: str, workspace: str, spec: IngestSpec
    ) -> tuple[IngestSpec, list[dict[str, Any]]]:
        """Copy a local source's files into the Run's stage and list them explicitly.

        Returns the spec the Run executes, whose ``documents`` are exactly the
        staged files in manifest order, and that manifest. ``path`` may name a
        file or a folder; each ``documents`` entry must name a file and keeps its
        own fields. Every file is staged as ``sources/<ordinal>/<basename>``.
        """
        canonical = require_canonical_workspace_id(workspace)
        workspace_root = (self._source_root / canonical).resolve()
        sources = self._run_root(canonical, run_id) / "sources"
        requested = (
            [(cast(str, document.path), document) for document in spec.documents]
            if spec.documents is not None
            else [(cast(str, spec.path), None)]
        )
        manifest: list[dict[str, Any]] = []
        documents: list[IngestDocument] = []
        names: set[str] = set()
        try:
            for raw, document in requested:
                root, name = _open_local_source(workspace_root, raw)
                try:
                    members = _local_source_members(
                        root,
                        name,
                        folder_allowed=document is None,
                        max_files=_MAX_RESULT_DOCUMENTS - len(manifest),
                    )
                    for parts, member in members:
                        _claim_document_name(names, member)
                        target = sources / str(len(manifest)) / member
                        target.parent.mkdir(parents=True)
                        fd = _open_below(root, parts) if parts else os.dup(root)
                        try:
                            record = _copy_regular_file(fd, target)
                        finally:
                            os.close(fd)
                        manifest.append(record)
                        fields = document.model_dump(exclude_none=True) if document else {}
                        documents.append(
                            IngestDocument.model_validate({**fields, "path": record["path"]})
                        )
                finally:
                    os.close(root)
        except BaseException:
            shutil.rmtree(self._run_root(canonical, run_id), ignore_errors=True)
            raise
        return spec.model_copy(update={"path": None, "documents": documents}), manifest


class _TrackedPipelineNotSettled(RuntimeError):
    """A recoverable tracked LightRAG cohort has not reached a terminal status."""


_TRACKED_PIPELINE_ACTIVE_STATUSES = {
    "parsing",
    "analyzing",
    "processing",
    "preprocessed",
}
# Statuses upstream will not advance further. ``deleting`` is a deletion that stopped
# partway and is never ingestion work: waiting on it never ends, so the cohort retry
# settles it instead, and replaying it re-issues the deletion.
_TRACKED_PIPELINE_SETTLED_STATUSES = {"processed", "failed", "deleting"}


class CorpusMutationExecutor(RunExecutor):
    """Recoverable executor for every Corpus Mutation action, via public LightRAG operations."""

    def __init__(
        self,
        *,
        pool: WorkspacePool,
        maintenance: CorpusMaintenanceStore,
        store: CorpusMutationStore,
        corpus_root: Path,
        workspace_exists: Callable[[str], Awaitable[bool]],
        bindings: BindingsSource,
        now: Callable[[], datetime.datetime] | None = None,
        on_dependency_unavailable: DependencyStateCallback | None = None,
        on_dependency_recovered: DependencyStateCallback | None = None,
    ) -> None:
        self._pool = pool
        self._maintenance = maintenance
        #: Where a Run finds the Model Bindings revision it was accepted with (ADR 0127).
        self._bindings = bindings
        self._store = store
        self._corpus_root = Path(corpus_root)
        self._workspace_exists = workspace_exists
        self._now = now or (lambda: datetime.datetime.now(datetime.UTC))
        self._on_dependency_unavailable = on_dependency_unavailable
        self._on_dependency_recovered = on_dependency_recovered

    async def execute(self, session: RunSession) -> RunExecutionOutcome:
        raw = session.prepared_input
        if not isinstance(raw, Mapping):
            return Failed("invalid_corpus_mutation", "Corpus Mutation input is unavailable.")
        try:
            action, workspace = validate_corpus_mutation_prepared_input(raw)
        except ValueError:
            return Failed("invalid_corpus_mutation", "Corpus Mutation input is invalid.")
        if workspace != session.owner_id:
            return Failed("invalid_corpus_mutation", "Corpus Mutation scope does not match input.")

        # A Run's stage is its own: the Run removes it once it ends. A Run that
        # defers or waits for repair may still read it, and one whose lease moved
        # leaves it to the next owner.
        try:
            outcome = await self._execute(session, raw, action, workspace)
        except LeaseLostError:
            raise
        except Exception:
            # Cancellation, spent deferrals and every unclassified error end the
            # Run in the coordinator, which never runs it again.
            if _ACTIONS[action].source_based:
                await self._discard_stage(workspace, session.run_id)
            raise
        if _ACTIONS[action].source_based and isinstance(outcome, Succeeded | Failed):
            await self._discard_stage(workspace, session.run_id)
        if isinstance(outcome, Succeeded) or (
            isinstance(outcome, Failed) and outcome.error_kind in _DOCUMENT_FAILURE_KINDS
        ):
            # The operation reached its documents, so the dependency an earlier
            # attempt waited for answered.
            recovered = dependency_component_from_checkpoint(session.checkpoint)
            if recovered is not None and self._on_dependency_recovered is not None:
                self._on_dependency_recovered(recovered)
        return outcome

    async def _pin(
        self, action: CorpusMutationAction, raw: Mapping[str, Any], checkpoint: Mapping[str, Any]
    ) -> AbstractContextManager[None]:
        """The pin this action's model calls run on: the revision it was accepted with. An action
        that calls no model needs none.

        Its extraction model and its embedding must be usable before the drain starts: LightRAG
        turns a refusal into a failed document, so a revoked Connection met inside it would show
        as every document failing instead of as the Run's own failure. A Run whose operation
        settled only records its outcome, and needs no model."""
        if not _ACTIONS[action].calls_model or checkpoint.get("operation_settled") is True:
            return nullcontext()
        bindings = await self._bindings.at(raw[MODEL_BINDINGS_REVISION])
        bindings.chat("extract")
        bindings.embedding()
        return pinned_to(bindings.revision)

    def _defer(
        self,
        checkpoint: Mapping[str, Any],
        component: DependencyComponent,
        *,
        outage: bool = True,
    ) -> Deferred:
        deferred = _deferred(checkpoint, component, now=self._now, outage=outage)
        if outage and self._on_dependency_unavailable is not None:
            self._on_dependency_unavailable(component)
        return deferred

    async def _discard_stage(self, workspace: str, run_id: str) -> None:
        stage = _run_stage_root(self._corpus_root, workspace, run_id)
        await asyncio.to_thread(shutil.rmtree, stage, True)

    async def _execute(
        self,
        session: RunSession,
        raw: Mapping[str, Any],
        action: CorpusMutationAction,
        workspace: str,
    ) -> RunExecutionOutcome:
        recovered_after_handoff = session.handoff_started
        checkpoint = dict(session.checkpoint or {})
        checkpoint.update(
            action=action,
            workspace=workspace,
            track_id=str(raw.get("track_id") or _track_id(session.run_id)),
        )
        try:
            pin = await self._pin(action, raw, checkpoint)
        except ConnectionRevokedError:
            if session.handoff_started and _requires_repair_resume(action, checkpoint):
                # What an earlier attempt began upstream is not for a new Run to guess at, so the
                # Run waits for repair, as one that met an outage after its handoff does, rather
                # than failing and losing the state a repair needs.
                return WaitingForRepair(_repair_checkpoint(checkpoint, ()))
            return Failed(MODEL_CONNECTION_REVOKED, _CONNECTION_REVOKED_MESSAGE)
        except Exception as exc:
            # Resolving the revision precedes every upstream effect, so a wait for the registry's
            # database or for keys the ring cannot open is an outage like any other, whatever the
            # action; a bare connection error is the database's.
            component = classify_transient_dependency(exc, component_hint="corpus_storage")
            if component is None:
                raise
            return self._defer(checkpoint, component)
        # The workspace is held for the whole operation: a head that moves to another embedding
        # retires its runtime, which is then closed once this Run lets go, not under it.
        held = AsyncExitStack()
        try:
            if action != "delete_workspace":
                # Submission refuses an unlisted Workspace, but a Run accepted while
                # its Workspace was being deleted is queued behind that delete: the
                # lane orders this check after it, so the Run never writes into it.
                try:
                    listed = await self._workspace_exists(workspace)
                except Exception as exc:
                    component = classify_transient_dependency(exc, component_hint="corpus_storage")
                    if component is None:
                        raise
                    return self._defer(checkpoint, component)
                if not listed:
                    return Failed(
                        "workspace_not_found",
                        "The Workspace no longer exists.",
                        result=_result(action, (), checkpoint),
                    )
            runtime = await held.enter_async_context(self._pool.lease(workspace))
            if _ACTIONS[action].tracks_upstream:
                await session.enter_phase("reconciling_upstream")
                upstream = await runtime.lightrag.aget_docs_by_track_id(checkpoint["track_id"])
                checkpoint["upstream_documents"] = _public_upstream_state(upstream)
                await session.checkpoint_state(checkpoint, phase="reconciled")

            if recovered_after_handoff and _requires_repair_resume(action, checkpoint):
                if checkpoint.get("repair_resume_confirmed") is not True:
                    return WaitingForRepair(_repair_checkpoint(checkpoint, ()))
                checkpoint["repair_resume_confirmed"] = False
                checkpoint["phase"] = "repair_attempt_started"
                await session.checkpoint_state(checkpoint, phase="repair_attempt_started")

            # The drain LightRAG runs for this operation is this task's, so what it extracts
            # with is the revision pinned here, whoever else's documents it also processes.
            with pin:
                match action:
                    case "ingest" | "replace":
                        return await self._ingest(session, runtime, raw, checkpoint)
                    case "delete":
                        return await self._delete(session, runtime, raw, checkpoint)
                    case "retry":
                        return await self._retry(session, runtime, raw, checkpoint)
                    case "delete_workspace":
                        return await self._delete_workspace(session, runtime, raw, checkpoint)
                    case "reset":
                        return await self._reset(session, runtime, raw, checkpoint)
                    case _:
                        assert_never(action)
        except WorkspaceWriteFencedError, _TrackedPipelineNotSettled:
            # A write fence or an upstream pipeline still settling is a wait, not
            # an outage: it keeps the backoff but spends none of the Run's retries.
            return self._defer(checkpoint, "corpus_storage", outage=False)
        except RetryOutcomeUncertainError:
            if action in _DESTRUCTIVE_ACTIONS and session.handoff_started:
                return WaitingForRepair(_repair_checkpoint(checkpoint, ()))
            return self._defer(checkpoint, "corpus_storage", outage=False)
        except ParserUnavailableError:
            # Ingestion reports a parser outage only once every document it
            # attempted has settled, so running the operation again once the
            # parser is back repeats nothing unsafe: a Run that would otherwise
            # wait for repair after its handoff resumes on its own.
            if session.handoff_started and _requires_repair_resume(action, checkpoint):
                checkpoint["repair_resume_confirmed"] = True
            return self._defer(checkpoint, "parser")
        except ParserInputPlacementError:
            # Placing a batch's parser inputs precedes every upstream effect of it.
            return Failed(
                "corpus_source_unavailable",
                "A corpus source could not be copied to where LightRAG parses it.",
                result=_result(action, (), checkpoint),
            )
        except FileNotFoundError:
            return Failed(
                "corpus_source_unavailable",
                "A complete accepted corpus source is no longer available.",
                result=_result(action, (), checkpoint),
            )
        except ValueError:
            return Failed(
                "invalid_corpus_mutation",
                "Corpus Mutation input failed validation.",
                result=_result(action, (), checkpoint),
            )
        except Exception as exc:
            if action in _DESTRUCTIVE_ACTIONS and session.handoff_started:
                return WaitingForRepair(_repair_checkpoint(checkpoint, ()))
            component = classify_transient_dependency(exc)
            if component is not None:
                return self._defer(checkpoint, component)
            raise
        finally:
            await held.aclose()

    async def _ingest(
        self,
        session: RunSession,
        runtime: Any,
        raw: Mapping[str, Any],
        checkpoint: dict[str, Any],
    ) -> RunExecutionOutcome:
        source = raw.get("source")
        if not isinstance(source, Mapping):
            return Failed("invalid_corpus_mutation", "Corpus source is unavailable.")
        if checkpoint.get("operation_settled") is True:
            return await self._settle_ingest(session, str(raw["action"]), checkpoint)

        kwargs = dict(source)
        source_type = str(kwargs.pop("source_type", ""))
        upstream = list(checkpoint.get("upstream_documents") or ())
        if session.handoff_started and upstream:
            result = await self._reconcile_tracked_ingest(session, runtime, checkpoint)
            documents = _retry_outcomes(
                result,
                [str(item.get("document_id") or "") for item in upstream],
            )
        else:
            if source_type == "local" and not await asyncio.to_thread(
                _staged_sources_present, raw["staged_sources"]
            ):
                raise FileNotFoundError
            kwargs["replace"] = raw.get("action") == "replace"
            kwargs["_track_id"] = checkpoint["track_id"]
            await session.checkpoint_state(
                {**checkpoint, "phase": "source_staged"}, phase="source_staged"
            )
            if not session.handoff_started:
                await session.begin_handoff({**checkpoint, "phase": "handoff_started"})
            await session.enter_phase("upstream_pipeline")
            async with self._maintenance.workspace_write_gate(session.owner_id):
                result = await _join_public_operation(runtime.aingest(source_type, **kwargs))
            documents = _document_outcomes(result)
        errors = result.get("errors") if isinstance(result, Mapping) else None
        processed = (
            int(result.get("processed") or len(documents)) if isinstance(result, Mapping) else 0
        )
        checkpoint.update(
            document_outcomes=documents,
            operation_settled=True,
            result_had_errors=bool(errors),
            processed_count=max(0, processed),
        )
        await session.checkpoint_state(checkpoint, phase="documents_reconciled")
        return await self._settle_ingest(session, str(raw["action"]), checkpoint)

    async def _settle_ingest(
        self,
        session: RunSession,
        action: str,
        checkpoint: Mapping[str, Any],
    ) -> RunExecutionOutcome:
        documents = _checkpoint_documents(checkpoint)
        public = _result(action, documents, checkpoint)
        if checkpoint.get("result_had_errors") is True or any(
            item.get("status") == "failed" for item in documents
        ):
            return Failed(
                "corpus_mutation_document_failed",
                "One or more documents did not become ready.",
                result=public,
            )
        await self._store.record_corpus_window(
            run_id=session.run_id,
            workspace=session.owner_id,
            window_number=1,
            docs=_nonnegative_checkpoint_int(checkpoint, "processed_count"),
            chunks=sum(_chunk_count(item.get("chunks")) for item in documents),
        )
        return Succeeded(public)

    async def _reconcile_tracked_ingest(
        self,
        session: RunSession,
        runtime: Any,
        checkpoint: dict[str, Any],
    ) -> Mapping[str, Any]:
        """Settle one already-handed-off cohort without replaying replace deletion."""
        states = _tracked_states(checkpoint)
        if any(status in _TRACKED_PIPELINE_ACTIVE_STATUSES for status in states.values()):
            # Another LightRAG queue owner is still advancing this cohort. Calling
            # the public sweep here can register a pending follow-up sweep that
            # reprocesses the same files after the authoritative run finalizes and
            # archives its staging source.
            raise _TrackedPipelineNotSettled
        if any(status not in _TRACKED_PIPELINE_SETTLED_STATUSES for status in states.values()):
            await session.enter_phase("recovering_upstream_pipeline")
            async with self._maintenance.workspace_write_gate(session.owner_id):
                await _join_public_operation(runtime.lightrag.apipeline_process_enqueue_documents())
            refreshed = await runtime.lightrag.aget_docs_by_track_id(checkpoint["track_id"])
            checkpoint["upstream_documents"] = _public_upstream_state(refreshed)
            await session.checkpoint_state(checkpoint, phase="reconciled")
            states = _tracked_states(checkpoint)
        if not states or any(
            status not in _TRACKED_PIPELINE_SETTLED_STATUSES for status in states.values()
        ):
            raise _TrackedPipelineNotSettled
        await session.enter_phase("finalizing_tracked_documents")
        async with self._maintenance.workspace_write_gate(session.owner_id):
            return await _join_public_operation(
                runtime.aretry_failed_docs(
                    cohort_doc_ids=tuple(states),
                    track_id=checkpoint["track_id"],
                )
            )

    async def _delete(
        self,
        session: RunSession,
        runtime: Any,
        raw: Mapping[str, Any],
        checkpoint: dict[str, Any],
    ) -> RunExecutionOutcome:
        file_paths = [str(value) for value in raw.get("file_paths") or ()]
        filenames = [str(value) for value in raw.get("filenames") or ()]
        document_ids = [str(value) for value in raw.get("document_ids") or ()]
        identifiers = [*file_paths, *filenames, *document_ids]
        if checkpoint.get("operation_settled") is True:
            return _settled_delete_outcome(checkpoint)
        if "resolved_documents" not in checkpoint:
            preview = await runtime.adelete_files(
                file_paths=[*file_paths, *document_ids], filenames=filenames, dry_run=True
            )
            checkpoint["resolved_documents"] = [
                {
                    "identifier": str(item.get("identifier") or ""),
                    "document_ids": [str(value) for value in item.get("matched_doc_ids") or ()][
                        :_MAX_RESULT_DOCUMENTS
                    ],
                    "file_paths": [str(value) for value in item.get("matched_file_paths") or ()][
                        :_MAX_RESULT_DOCUMENTS
                    ],
                }
                for item in preview
                if isinstance(item, Mapping)
            ][:_MAX_RESULT_DOCUMENTS]
            await session.checkpoint_state(checkpoint, phase="identities_resolved")
        if not session.handoff_started:
            await session.begin_handoff({**checkpoint, "phase": "handoff_started"})
        await session.enter_phase("deleting_upstream")
        async with self._maintenance.workspace_write_gate(session.owner_id):
            results = await _join_public_operation(
                runtime.adelete_files(
                    file_paths=[*file_paths, *document_ids], filenames=filenames, dry_run=False
                )
            )
        documents = [dict(item) for item in results if isinstance(item, Mapping)]
        if any(str(item.get("status")) == "waiting_for_repair" for item in documents):
            return WaitingForRepair(_repair_checkpoint(checkpoint, documents))
        if not identifiers:
            return Failed("invalid_corpus_mutation", "No delete identifiers were accepted.")
        checkpoint.update(document_outcomes=documents, operation_settled=True)
        await session.checkpoint_state(checkpoint, phase="delete_settled")
        return _settled_delete_outcome(checkpoint)

    async def _retry(
        self,
        session: RunSession,
        runtime: Any,
        raw: Mapping[str, Any],
        checkpoint: dict[str, Any],
    ) -> RunExecutionOutcome:
        cohort = [str(value) for value in checkpoint.get("cohort_doc_ids") or ()]
        if checkpoint.get("operation_settled") is True:
            return await self._settle_retry(session, checkpoint)
        if not checkpoint.get("cohort_sealed"):
            requested = [str(value) for value in raw.get("document_ids") or ()]
            if requested:
                cohort = list(dict.fromkeys(requested))
            else:
                cohort = list(await runtime.aretryable_document_ids())
            checkpoint.update(cohort_doc_ids=cohort, cohort_sealed=True, phase="cohort_sealed")
            await session.checkpoint_state(checkpoint, phase="cohort_sealed")
        if not cohort:
            return Succeeded(_result("retry", (), checkpoint))
        if not session.handoff_started:
            await session.begin_handoff({**checkpoint, "phase": "handoff_started"})
        await session.enter_phase("retrying_documents")
        async with self._maintenance.workspace_write_gate(session.owner_id):
            result = await _join_public_operation(
                runtime.aretry_failed_docs(
                    cohort_doc_ids=cohort,
                    track_id=checkpoint["track_id"],
                )
            )
        documents = _retry_outcomes(result, cohort)
        checkpoint.update(
            document_outcomes=documents,
            operation_settled=True,
            retry_failed_count=(
                max(0, int(result.get("failed") or 0))
                if isinstance(result, Mapping)
                else len(documents)
            ),
            retry_succeeded_count=(
                max(0, int(result.get("succeeded") or 0)) if isinstance(result, Mapping) else 0
            ),
        )
        await session.checkpoint_state(checkpoint, phase="retry_settled")
        return await self._settle_retry(session, checkpoint)

    async def _settle_retry(
        self,
        session: RunSession,
        checkpoint: Mapping[str, Any],
    ) -> RunExecutionOutcome:
        documents = _checkpoint_documents(checkpoint)
        public = _result("retry", documents, checkpoint)
        if _nonnegative_checkpoint_int(checkpoint, "retry_failed_count") > 0 or any(
            item.get("status") == "failed" for item in documents
        ):
            return Failed(
                "corpus_retry_document_failed",
                "One or more retry documents did not become ready.",
                result=public,
            )
        await self._store.record_corpus_window(
            run_id=session.run_id,
            workspace=session.owner_id,
            window_number=1,
            docs=_nonnegative_checkpoint_int(checkpoint, "retry_succeeded_count"),
            chunks=0,
        )
        return Succeeded(public)

    async def _reset(
        self,
        session: RunSession,
        runtime: Any,
        raw: Mapping[str, Any],
        checkpoint: dict[str, Any],
    ) -> RunExecutionOutcome:
        waiting = await self._settle_full_reset(session, runtime, checkpoint)
        if waiting is not None:
            return waiting
        await self._discard_superseded_stage(session.owner_id, raw)
        await self._pool.evict(session.owner_id)
        return Succeeded(_result("reset", _checkpoint_documents(checkpoint), checkpoint))

    async def _delete_workspace(
        self,
        session: RunSession,
        runtime: Any,
        raw: Mapping[str, Any],
        checkpoint: dict[str, Any],
    ) -> RunExecutionOutcome:
        """Reset the whole corpus, then retire the Workspace and every queued successor.

        The per-Workspace FIFO lane guarantees that every earlier mutation is
        terminal and no successor has started. Identity removal precedes the
        successor sweep so a browser submission can no longer join the queue.
        Both are idempotent, so recovery after the settled reset repeats them.
        """
        workspace = session.owner_id
        waiting = await self._settle_full_reset(session, runtime, checkpoint)
        if waiting is not None:
            return waiting
        await session.enter_phase("removing_workspace")
        await self._maintenance.unregister_workspace(workspace)
        await self._discard_superseded_stage(workspace, raw)
        await self._cancel_successors(workspace, session.run_id)
        await self._pool.evict(workspace)
        await asyncio.to_thread(_remove_empty_workspace_folders, self._corpus_root, workspace)
        return Succeeded(_result("delete_workspace", _checkpoint_documents(checkpoint), checkpoint))

    async def _settle_full_reset(
        self,
        session: RunSession,
        runtime: Any,
        checkpoint: dict[str, Any],
    ) -> WaitingForRepair | None:
        """Reset the whole corpus once, or say why it needs repair.

        Run stages stay: each belongs to its Run. A settled reset is
        checkpointed, so recovery never repeats it.
        """
        if checkpoint.get("operation_settled") is True:
            return None
        if not session.handoff_started:
            await session.begin_handoff({**checkpoint, "phase": "handoff_started"})
        await session.enter_phase("resetting_corpus")
        async with self._maintenance.workspace_write_gate(session.owner_id):
            result = await _join_public_operation(runtime.areset())
        documents = [dict(result)] if isinstance(result, Mapping) else []
        if not isinstance(result, Mapping) or result.get("errors"):
            return WaitingForRepair(_repair_checkpoint(checkpoint, documents))
        checkpoint.update(document_outcomes=documents, operation_settled=True)
        await session.checkpoint_state(checkpoint, phase="reset_settled")
        return None

    async def _discard_superseded_stage(self, workspace: str, raw: Mapping[str, Any]) -> None:
        """The Run a full reset superseded ended at acceptance and never runs again."""
        superseded = raw.get("supersedes_run_id")
        if isinstance(superseded, str) and superseded:
            await self._discard_stage(workspace, superseded)

    async def _cancel_successors(self, workspace: str, run_id: str) -> None:
        """Cancel every Corpus Mutation queued behind this one, and drop its stage."""
        after = run_id
        while True:
            page = await self._store.list_runs(
                owner_id=workspace, after_run_id=after, limit=_SUCCESSOR_PAGE_LIMIT
            )
            for record in page:
                if record.run_kind != "corpus_mutation":
                    continue
                if not record.terminal:
                    cancellation = await self._store.request_cancellation(
                        owner_id=workspace, run_id=record.run_id
                    )
                    if cancellation.outcome not in {"cancelled", "already_terminal"}:
                        continue
                await self._discard_stage(workspace, record.run_id)
            if len(page) < _SUCCESSOR_PAGE_LIMIT:
                return
            after = page[-1].run_id


#: How long a stage with no Run is left alone after its request began, the time
#: its uuid7 run id carries: a request stages its files before its Run is
#: accepted, and none takes nearly this long.
_UNACCEPTED_STAGE_GRACE = datetime.timedelta(days=1)


class CorpusStageReclaimer:
    """Removes the Run stages no Corpus Mutation will read again.

    A Run's executor removes its stage when the Run ends there. One that ends
    elsewhere (cancelled or failed by the Runtime's sweep, abandoned when
    claimed) leaves it, as does a request that stopped between staging and
    acceptance. The maintenance sweep removes the stage of a Run that has ended,
    and one with no Run a day after its request began.
    """

    def __init__(
        self,
        corpus_root: Path,
        *,
        now: Callable[[], datetime.datetime] | None = None,
    ) -> None:
        self._corpus_root = Path(corpus_root)
        self._now = now or (lambda: datetime.datetime.now(datetime.UTC))

    async def reclaim(self, deletion: RunDeletion) -> None:
        """Nothing to do: the sweep after every retention pass finds these stages."""

    async def sweep_orphans(self, store: RunSweepReader) -> int:
        """Remove the stages of Runs that have ended, and unclaimed ones a day after they began.

        A stage with no Run row is only an orphan once the grace has passed, so those are the stages
        a database that is not this volume's would lose: with no Run in it at all, beside stages
        past the grace, the sweep removes nothing and says why.
        """
        removed = 0
        stages = await asyncio.to_thread(_list_run_stages, self._corpus_root)
        past_grace = self._past_grace(stages)

        async def count_stages() -> int:
            return len(past_grace)

        if past_grace and not await database_matches_volume(
            holds_any=store.any_run,
            rows="Run",
            trees="Corpus Run stage",
            count_trees=count_stages,
        ):
            return 0
        for stage in stages:
            began = _run_began(stage.name)
            if began is None:
                continue
            try:
                record = await store.get_run_global(run_id=stage.name)
            except Exception:
                logger.warning(
                    "Failed to read run %s during the Run stage sweep", stage.name, exc_info=True
                )
                continue
            if record is None:
                if self._now() - began < _UNACCEPTED_STAGE_GRACE:
                    continue
            elif getattr(record, "terminal", False) is not True:
                continue
            try:
                await asyncio.to_thread(shutil.rmtree, stage)
            except FileNotFoundError:
                continue
            except Exception:
                logger.warning("Failed to remove the Run stage %s", stage, exc_info=True)
                continue
            removed += 1
        return removed

    async def audit(self, store: RunSweepReader, *, sample: int = 20) -> TreeAudit:
        """Report the stages the sweep would judge, and the ones past the grace with no Run row. Removes nothing.

        A database that holds no Run beside stages past the grace is reported as ``mismatch``,
        as the sweep treats it. A stage whose Run has ended is the sweep's own to remove and is
        not counted here: only a stage no Run row names is an orphan.
        """
        stages = [
            stage
            for stage in await asyncio.to_thread(_list_run_stages, self._corpus_root)
            if _run_began(stage.name) is not None
        ]
        past_grace = self._past_grace(stages)
        orphan_count = 0
        orphans: list[str] = []
        unreadable = 0
        for stage in past_grace:
            try:
                record = await store.get_run_global(run_id=stage.name)
            except Exception:
                logger.warning(
                    "Failed to read run %s during the Run stage audit", stage.name, exc_info=True
                )
                unreadable += 1
                continue
            if record is None:
                orphan_count += 1
                if len(orphans) < max(0, sample):
                    orphans.append(stage.relative_to(self._corpus_root).as_posix())
        mismatch = (
            await volume_mismatch(
                holds_any=store.any_run,
                rows="Run",
                trees="Corpus Run stage",
                count=len(past_grace),
            )
            if past_grace
            else None
        )
        return TreeAudit(
            trees=len(stages),
            orphan_count=orphan_count,
            orphans=tuple(orphans),
            unreadable=unreadable,
            mismatch=mismatch,
        )

    def _past_grace(self, stages: Sequence[Path]) -> list[Path]:
        """The stages whose request began longer ago than a request takes to accept its Run."""
        return [
            stage
            for stage in stages
            if (began := _run_began(stage.name)) is not None
            and self._now() - began >= _UNACCEPTED_STAGE_GRACE
        ]


def _list_run_stages(corpus_root: Path) -> list[Path]:
    """Every folder in a Workspace's Run stages: ``<workspace>/.runs/<run id>``."""
    try:
        with os.scandir(corpus_root) as entries:
            workspaces = [
                Path(entry.path) for entry in entries if entry.is_dir(follow_symlinks=False)
            ]
    except FileNotFoundError:
        return []
    stages: list[Path] = []
    for workspace in workspaces:
        try:
            with os.scandir(workspace / RUN_STAGES_DIR_NAME) as entries:
                stages.extend(
                    Path(entry.path) for entry in entries if entry.is_dir(follow_symlinks=False)
                )
        except FileNotFoundError, NotADirectoryError:
            continue
    return sorted(stages)


def _run_began(name: str) -> datetime.datetime | None:
    """When the request that chose this uuid7 run id began; None for any other name."""
    try:
        run_id = UUID(name)
    except ValueError:
        return None
    if run_id.version != 7 or str(run_id) != name:
        return None
    return datetime.datetime.fromtimestamp(run_id.time / 1000, datetime.UTC)


def _remove_empty_workspace_folders(corpus_root: Path, workspace: str) -> None:
    """Remove a deleted Workspace's corpus folders once nothing is left in them.

    A stage an upload still writes keeps them; removing only empty folders never
    races with it.
    """
    for folder in (corpus_root / workspace / RUN_STAGES_DIR_NAME, corpus_root / workspace):
        try:
            folder.rmdir()
        except OSError:
            return


async def _join_public_operation[T](operation: Awaitable[T]) -> T:
    """Never let task cancellation abandon an in-process upstream operation."""
    task = asyncio.ensure_future(operation)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # Handoff already occurred before every public operation joined here.
        # Finish and classify the authoritative outcome instead of labelling a
        # completed destructive effect as cancelled.
        return await asyncio.shield(task)


# A local source sits in the folder operators write, so every path component of it
# is opened relative to its parent's descriptor and never through a link: no swap
# made while a copy runs can reach outside the workspace folder. O_NONBLOCK keeps a
# FIFO that replaced a file from stalling the open; its type check then refuses it.
# Stages live in this service's own corpus directory, which nobody else writes.
_READ_NO_FOLLOW = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
#: A local source is a folder tree an operator placed under input_dir; these bound
#: the listing so a pathological tree cannot occupy a worker thread for minutes.
_MAX_LOCAL_DEPTH = 32
_MAX_LOCAL_ENTRIES = 10_000


def _run_stage_root(corpus_root: Path, workspace: str, run_id: str) -> Path:
    """One Run's stage: ``corpus_root/<workspace>/.runs/<run_id>``."""
    return corpus_root / workspace / RUN_STAGES_DIR_NAME / str(UUID(run_id))


def _upload_path(filename: str) -> Path:
    try:
        return safe_upload_relative_path(filename)
    except ValueError:
        raise UnsafeUploadNameError(f"Unsafe filename: {filename!r}") from None


def _upload_basename(filename: str) -> str:
    return _upload_path(filename).name


def _claim_document_name(names: set[str], filename: str) -> None:
    """Refuse a source whose name is not free to be a document's.

    A document's parser input is placed in the corpus directory under this name,
    so it may not be one that directory keeps for itself; and LightRAG stores two
    sources of one name as the same document.
    """
    if reserved_corpus_name(Path(filename).name):
        raise CorpusMutationInputError(
            f"a document cannot be named {filename!r}: names that start with a dot, "
            "and the corpus directory's own folder names, are reserved"
        )
    name = document_name(filename)
    if name in names:
        raise CorpusMutationInputError(
            f"two sources would become the same document {filename!r}: "
            "LightRAG names a document by its file name, so rename one"
        )
    names.add(name)


def _open_no_follow(parent: int, name: str, *, directory: bool = False) -> int:
    try:
        return os.open(name, _READ_NO_FOLLOW | (os.O_DIRECTORY if directory else 0), dir_fd=parent)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise CorpusMutationInputError("local corpus sources cannot contain symlinks") from None
        if exc.errno in {errno.ENOENT, errno.ENOTDIR}:
            raise CorpusMutationInputError(
                "local corpus source changed while it was being copied"
            ) from None
        if exc.errno == errno.EACCES:
            raise CorpusMutationInputError("local corpus source cannot be read") from None
        if exc.errno == errno.ENXIO:
            raise CorpusMutationInputError(
                "local corpus sources may contain only regular files and folders"
            ) from None
        if exc.errno == errno.ENAMETOOLONG:
            raise CorpusMutationInputError("local corpus source has a name too long") from None
        raise


def _open_below(root: int, parts: Sequence[str], *, directory: bool = False) -> int:
    """Open ``parts`` under the ``root`` descriptor, one unfollowed component at a time."""
    fd = os.dup(root)
    try:
        for index, name in enumerate(parts):
            last = index == len(parts) - 1
            opened = _open_no_follow(fd, name, directory=directory or not last)
            os.close(fd)
            fd = opened
        return fd
    except BaseException:
        os.close(fd)
        raise


def _open_local_source(workspace_root: Path, raw: str) -> tuple[int, str]:
    """Open one requested local source below ``workspace_root``, never through a link.

    Returns its descriptor and its name. The path must resolve inside the workspace
    folder; every component is then reopened from that folder without following a
    link, so a link swapped in after the check is refused.
    """
    try:
        source = Path(raw).resolve(strict=True)
    except FileNotFoundError, NotADirectoryError:
        raise CorpusMutationInputError("local corpus source does not exist") from None
    except OSError:
        raise CorpusMutationInputError("local corpus source cannot be read") from None
    if not source.is_relative_to(workspace_root):
        raise CorpusMutationInputError("local corpus sources must stay under input_dir/<workspace>")
    try:
        root = os.open(workspace_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        raise CorpusMutationInputError("local corpus source cannot be read") from None
    try:
        return _open_below(root, source.relative_to(workspace_root).parts), source.name
    finally:
        os.close(root)


@dataclass(slots=True)
class _LocalListing:
    files: list[tuple[str, ...]]
    entries: int = 0


def _list_directory(
    fd: int, prefix: tuple[str, ...], listing: _LocalListing, *, max_files: int
) -> None:
    # Counted as they are read, so a folder past the bound refuses before the
    # rest of it is read, let alone sorted.
    listed: list[os.DirEntry[str]] = []
    with os.scandir(fd) as entries:
        for entry in entries:
            listing.entries += 1
            if listing.entries > _MAX_LOCAL_ENTRIES:
                raise CorpusMutationInputError(
                    f"local corpus source holds more than {_MAX_LOCAL_ENTRIES} entries"
                )
            listed.append(entry)
    for entry in sorted(listed, key=lambda entry: entry.name):
        if reserved_corpus_name(entry.name):
            continue
        is_dir = entry.is_dir(follow_symlinks=False)
        path = (*prefix, entry.name)
        if entry.is_symlink():
            raise CorpusMutationInputError("local corpus sources cannot contain symlinks")
        if is_dir:
            if len(path) > _MAX_LOCAL_DEPTH:
                raise CorpusMutationInputError(
                    f"local corpus source nests folders more than {_MAX_LOCAL_DEPTH} deep"
                )
            child = _open_no_follow(fd, entry.name, directory=True)
            try:
                _list_directory(child, path, listing, max_files=max_files)
            finally:
                os.close(child)
        elif entry.is_file(follow_symlinks=False):
            listing.files.append(path)
            if len(listing.files) > max_files:
                raise CorpusMutationInputError(
                    f"local corpus source contains more than {_MAX_RESULT_DOCUMENTS} files"
                )
        else:
            raise CorpusMutationInputError(
                "local corpus sources may contain only regular files and folders"
            )


def _local_source_members(
    source: int, name: str, *, folder_allowed: bool, max_files: int
) -> list[tuple[tuple[str, ...], str]]:
    """List the files one opened local source contributes, before anything is copied.

    Each member is its path below ``source`` (empty for ``source`` itself) and its
    file name. A folder is listed in full first: links and special files refuse,
    and so do a tree with more files than the request allows and one deeper or
    wider than a local source may be. Entries ingestion skips (dot entries and
    parser or staging folders) are left out of the list but count as entries.
    """
    mode = os.fstat(source).st_mode
    if stat.S_ISREG(mode):
        if max_files < 1:
            raise CorpusMutationInputError(
                f"local corpus source contains more than {_MAX_RESULT_DOCUMENTS} files"
            )
        return [((), _stage_name(name))]
    if not stat.S_ISDIR(mode):
        raise CorpusMutationInputError("local corpus source is not a regular file or directory")
    if not folder_allowed:
        raise CorpusMutationInputError("each local manifest document must name a file")
    listing = _LocalListing(files=[])
    _list_directory(source, (), listing, max_files=max_files)
    if not listing.files:
        raise CorpusMutationInputError("local corpus source contains no files to ingest")
    return [(parts, _stage_name(parts[-1])) for parts in sorted(listing.files)]


def _stage_name(name: str) -> str:
    try:
        return safe_upload_basename(name)
    except ValueError:
        raise UnsafeUploadNameError(f"Unsafe filename: {name!r}") from None


def _copy_regular_file(source: int, target: Path) -> dict[str, Any]:
    """Copy one opened regular file to ``target``, hashing the bytes it writes."""
    status = os.fstat(source)
    if not stat.S_ISREG(status.st_mode):
        raise CorpusMutationInputError(
            "local corpus sources may contain only regular files and folders"
        )
    digest = hashlib.sha256()
    size = 0
    with target.open("xb") as written:
        while chunk := os.read(source, _UPLOAD_CHUNK_BYTES):
            digest.update(chunk)
            written.write(chunk)
            size += len(chunk)
    os.utime(target, ns=(status.st_atime_ns, status.st_mtime_ns))
    return {"path": str(target), "content_sha256": digest.hexdigest(), "size_bytes": size}


def validate_corpus_mutation_prepared_input(
    raw: Mapping[str, Any],
) -> tuple[CorpusMutationAction, str]:
    """Validate the closed durable action schema used for recovery compatibility."""
    action = cast(CorpusMutationAction, str(raw.get("action") or ""))
    action_spec = _ACTIONS.get(action)
    if action_spec is None:
        raise ValueError("unknown Corpus Mutation action")
    workspace = require_canonical_workspace_id(str(raw.get("workspace") or ""))
    track_id = str(raw.get("track_id") or "")
    prefix = "dlightrag-corpus-"
    if not track_id.startswith(prefix):
        raise ValueError("Corpus Mutation track_id is invalid")
    try:
        if UUID(track_id.removeprefix(prefix)).version != 7:
            raise ValueError
    except ValueError:
        raise ValueError("Corpus Mutation track_id is invalid") from None
    expected_fields = frozenset({"action", "workspace", "track_id"}) | action_spec.fields
    allowed_field_sets = {expected_fields}
    if action == "delete_workspace":
        # Its supersession is omitted when absent (see create_workspace_delete).
        allowed_field_sets.add(expected_fields - {"supersedes_run_id"})
    if action_spec.source_based:
        allowed_field_sets.add(expected_fields | {"sources"})
    # The pin is no part of an action's shape, and every Run carries it (ADR 0127): a name, or
    # ``None`` for an action that calls no model, which has nothing to pin.
    if MODEL_BINDINGS_REVISION not in raw:
        raise ValueError("Corpus Mutation model_bindings_revision is missing")
    revision = raw[MODEL_BINDINGS_REVISION]
    if revision is None:
        if action_spec.calls_model:
            raise ValueError("Corpus Mutation model_bindings_revision is missing")
    elif not isinstance(revision, str) or not revision:
        raise ValueError("Corpus Mutation model_bindings_revision is invalid")
    if frozenset(raw) - {MODEL_BINDINGS_REVISION} not in allowed_field_sets:
        raise ValueError("Corpus Mutation input fields do not match its action")
    if action_spec.source_based:
        source = raw.get("source")
        if not isinstance(source, Mapping):
            raise ValueError("Corpus Mutation source is unavailable")
        spec = IngestSpec.model_validate(source)
        if bool(spec.replace) != (action == "replace"):
            raise ValueError("Corpus Mutation source action does not match replace mode")
        staged_sources = raw.get("staged_sources")
        if not isinstance(staged_sources, list) or len(staged_sources) > _MAX_RESULT_DOCUMENTS:
            raise ValueError("Corpus Mutation staged source manifest is invalid")
        for item in staged_sources:
            if not isinstance(item, Mapping) or set(item) != {
                "path",
                "content_sha256",
                "size_bytes",
            }:
                raise ValueError("Corpus Mutation staged source manifest is invalid")
            path = item.get("path")
            digest = item.get("content_sha256")
            size = item.get("size_bytes")
            if (
                not isinstance(path, str)
                or not path
                or not isinstance(digest, str)
                or len(digest) != 64
                or any(ch not in "0123456789abcdef" for ch in digest)
                or not isinstance(size, int)
                or isinstance(size, bool)
                or size < 0
            ):
                raise ValueError("Corpus Mutation staged source manifest is invalid")
        if spec.source_type == "local":
            # A local Run ingests exactly the files it staged, listed in order.
            listed = [document.path for document in spec.documents or ()]
            if not staged_sources or listed != [item["path"] for item in staged_sources]:
                raise ValueError("local Corpus Mutation must list exactly its staged sources")
        elif staged_sources:
            raise ValueError("remote Corpus Mutation cannot contain staged sources")
        sources = raw.get("sources")
        if sources is not None and (
            not isinstance(sources, list)
            or len(sources) != len(staged_sources)
            or any(
                not isinstance(item, Mapping)
                or set(item) != {"filename", "content_sha256", "size_bytes"}
                for item in sources
            )
        ):
            raise ValueError("Corpus Mutation source identity list is invalid")
    elif action == "delete":
        selectors = tuple(
            _prepared_string_list(raw.get(key), field=key)
            for key in ("file_paths", "filenames", "document_ids")
        )
        if not any(selectors):
            raise ValueError("delete requires an exact identifier")
    elif action == "retry":
        document_ids = _prepared_string_list(raw.get("document_ids"), field="document_ids")
        selector = raw.get("selector")
        if bool(document_ids) == bool(selector) or selector not in {None, "all_retryable"}:
            raise ValueError("retry requires one cohort selector")
    else:
        supersedes = raw.get("supersedes_run_id")
        if supersedes is not None and (not isinstance(supersedes, str) or not supersedes.strip()):
            raise ValueError("supersedes_run_id is invalid")
    return action, workspace


def _prepared_string_list(value: Any, *, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) > _MAX_RESULT_DOCUMENTS:
        raise ValueError(f"{field} must be a bounded list")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{field} contains an invalid identifier")
    normalized = tuple(item.strip() for item in value)
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{field} contains duplicate identifiers")
    return normalized


def _track_id(run_id: str) -> str:
    return f"dlightrag-corpus-{run_id}"


def _staged_source_record(source: StagedCorpusSource) -> dict[str, Any]:
    return {
        "path": str(source.path),
        "content_sha256": source.content_sha256,
        "size_bytes": source.size_bytes,
    }


def _requires_repair_resume(
    action: CorpusMutationAction,
    checkpoint: Mapping[str, Any],
) -> bool:
    """Fence recovered destructive work unless durable evidence makes replay unnecessary."""
    if checkpoint.get("operation_settled") is True:
        return False
    if not _ACTIONS[action].destructive:
        return False
    if action == "replace" and bool(checkpoint.get("upstream_documents")):
        return False
    return True


def _checkpoint_documents(checkpoint: Mapping[str, Any]) -> list[dict[str, Any]]:
    value = checkpoint.get("document_outcomes")
    if not isinstance(value, list):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)][:_MAX_RESULT_DOCUMENTS]


def _nonnegative_checkpoint_int(checkpoint: Mapping[str, Any], key: str) -> int:
    value = checkpoint.get(key)
    return max(0, value) if isinstance(value, int) and not isinstance(value, bool) else 0


def _settled_delete_outcome(checkpoint: Mapping[str, Any]) -> RunExecutionOutcome:
    documents = _checkpoint_documents(checkpoint)
    public = _result("delete", documents, checkpoint)
    if any(str(item.get("status")) in {"failed", "rejected"} for item in documents):
        return Failed(
            "corpus_delete_rejected",
            "One or more documents could not be deleted.",
            result=public,
        )
    return Succeeded(public)


def _deferred(
    checkpoint: Mapping[str, Any],
    component: DependencyComponent,
    *,
    now: Callable[[], datetime.datetime],
    outage: bool = True,
) -> Deferred:
    retry_checkpoint, delay = next_dependency_retry(
        checkpoint,
        component,
        base_seconds=_DEFER_BASE_SECONDS,
        max_seconds=_DEFER_MAX_SECONDS,
        outage=outage,
    )
    return Deferred(
        checkpoint={
            **dict(checkpoint),
            **retry_checkpoint,
            "phase": "deferred_dependency",
        },
        next_attempt_at=now() + datetime.timedelta(seconds=delay),
    )


def _bounded_unique(values: Sequence[str]) -> list[str]:
    normalized = list(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))
    if len(normalized) > _MAX_RESULT_DOCUMENTS:
        raise CorpusMutationInputError(
            f"at most {_MAX_RESULT_DOCUMENTS} document identifiers are allowed"
        )
    return normalized


def _accepted_selector(payload: Mapping[str, Any]) -> dict[str, Any]:
    spec = _ACTIONS.get(cast(CorpusMutationAction, str(payload.get("action") or "")))
    if spec is not None and not spec.source_based:
        return {
            key: value for key, value in payload.items() if key in spec.fields and value is not None
        }
    source = payload.get("source")
    return {
        "source_type": str(source.get("source_type") or "") if isinstance(source, Mapping) else ""
    }


def _staged_sources_present(staged_sources: Sequence[Mapping[str, Any]]) -> bool:
    """Whether every file the Run staged is still there, whole, checked before its handoff."""
    return all(_staged_file_present(item) for item in staged_sources)


def _staged_file_present(item: Mapping[str, Any]) -> bool:
    try:
        status = os.stat(str(item["path"]))
    except OSError:
        return False
    return stat.S_ISREG(status.st_mode) and status.st_size == int(item["size_bytes"])


def _public_upstream_state(value: Any) -> list[dict[str, str]]:
    """The documents LightRAG tracks for a Run, each with its normalized status."""
    if not isinstance(value, Mapping):
        return []
    return [
        {"document_id": str(doc_id), "status": lightrag_status(status) or "unknown"}
        for doc_id, status in list(value.items())[:_MAX_RESULT_DOCUMENTS]
    ]


def _tracked_states(checkpoint: Mapping[str, Any]) -> dict[str, str]:
    """Each tracked document's status, from the checkpoint's upstream state."""
    return {
        str(item["document_id"]): str(item.get("status") or "")
        for item in checkpoint.get("upstream_documents") or ()
        if isinstance(item, Mapping) and item.get("document_id")
    }


def _document_outcomes(result: Any) -> list[dict[str, Any]]:
    if not isinstance(result, Mapping):
        return [{"status": "failed", "phase": "pipeline"}]
    raw_results = result.get("results")
    rows = (
        [dict(item) for item in raw_results if isinstance(item, Mapping)]
        if isinstance(raw_results, list)
        else ([dict(result)] if result.get("doc_id") else [])
    )
    for row in rows:
        row.setdefault("status", "ready")
        row.setdefault("phase", "finalized")
    errors = [str(error)[:256] for error in result.get("errors") or ()]
    for error in errors[: max(0, _MAX_RESULT_DOCUMENTS - len(rows))]:
        # Ingestion names each failed document and why, as "<file name>: <reason>".
        name, separator, reason = error.partition(": ")
        rows.append(
            {"status": "failed", "phase": "pipeline", "identifier": name, "reason": reason}
            if separator
            else {"status": "failed", "phase": "pipeline", "error": error}
        )
    return rows[:_MAX_RESULT_DOCUMENTS]


def _retry_outcomes(result: Any, cohort: Sequence[str]) -> list[dict[str, Any]]:
    if not isinstance(result, Mapping):
        return [{"document_id": value, "status": "failed"} for value in cohort]
    succeeded = {
        str(item.get("doc_id"))
        for item in result.get("succeeded_docs") or ()
        if isinstance(item, Mapping)
    }
    failed = {
        str(item.get("doc_id")): item
        for item in result.get("failed_docs") or ()
        if isinstance(item, Mapping)
    }
    rows: list[dict[str, Any]] = []
    for doc_id in cohort[:_MAX_RESULT_DOCUMENTS]:
        if doc_id in succeeded and doc_id not in failed:
            rows.append({"document_id": doc_id, "status": "ready", "phase": "finalized"})
            continue
        # A failed document keeps the file name and reason its retry gave it.
        detail = failed.get(doc_id) or {}
        rows.append(
            {"document_id": doc_id, "status": "failed", "phase": "retry"}
            | {key: detail[key] for key in ("identifier", "reason") if detail.get(key)}
        )
    return rows


def _chunk_count(value: Any) -> int:
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return len(value)
    return 0


def _public_document_outcome(item: Mapping[str, Any]) -> dict[str, Any]:
    """Project bounded result evidence without source locators or diagnostics."""
    projected: dict[str, Any] = {}
    document_id = item.get("document_id") or item.get("doc_id")
    if document_id:
        projected["document_id"] = str(document_id)[:256]
    if item.get("identifier"):
        projected["identifier"] = str(item["identifier"])[:256]
    for key in ("status", "phase", "source_kind", "reason"):
        if item.get(key) is not None:
            projected[key] = str(item[key])[:256]
    chunks = item.get("chunks")
    if chunks is not None:
        projected["chunk_count"] = _chunk_count(chunks)
    for key in (
        "replacement_count",
        "documents_deleted",
        "chunks_deleted",
        "entities_deleted",
        "relationships_deleted",
        "local_files_removed",
        "orphan_tables_cleaned",
    ):
        value = item.get(key)
        if isinstance(value, int):
            projected[key] = max(0, value)
    if not projected:
        projected = {"status": "completed"}
    return projected


def _result(
    action: str, documents: Sequence[Mapping[str, Any]], checkpoint: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "action": action,
        "documents": [_public_document_outcome(item) for item in documents[:_MAX_RESULT_DOCUMENTS]],
        "document_count": min(len(documents), _MAX_RESULT_DOCUMENTS),
        "details_truncated": len(documents) > _MAX_RESULT_DOCUMENTS,
        "track_id": str(checkpoint.get("track_id") or ""),
    }


def _repair_checkpoint(
    checkpoint: Mapping[str, Any], documents: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    return {
        **dict(checkpoint),
        "phase": "waiting_for_repair",
        "repair_reason": _REPAIR_REASON,
        "repair_remedy": _REPAIR_REMEDY,
        "documents": [dict(item) for item in documents[:_MAX_RESULT_DOCUMENTS]],
    }


__all__ = [
    "CorpusMutationAction",
    "CorpusMutationExecutor",
    "CorpusMutationService",
    "RetrySelector",
    "StagedCorpusSource",
    "UploadLimits",
    "validate_corpus_mutation_prepared_input",
]
