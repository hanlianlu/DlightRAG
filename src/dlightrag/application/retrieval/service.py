# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Durable top-level Retrieval and the shared raw Retrieval Stage."""

import asyncio
import copy
import hashlib
import json
import logging
import time
from collections import OrderedDict
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from dlightrag.application.errors import (
    ApplicationInputError,
    CorpusUnavailableError,
    dependency_unavailable,
    require_head,
)
from dlightrag.application.runs import (
    RunAdmission,
    RunAdmissionScheduler,
    RunCancelledError,
    RunCreation,
    RunEvent,
    RunFailedError,
    RunReplayer,
    RunRuntimeUnavailableError,
)
from dlightrag.engine.ai.bindings import (
    MODEL_CALL_REFUSALS,
    Bindings,
    BindingsSource,
    ConnectionRevokedError,
    pinned_to,
)
from dlightrag.engine.ai.capacity import CONTEXT_POLICY_REVISION, ModelProfile
from dlightrag.engine.ai.client_cache import Lease
from dlightrag.engine.ai.concurrency import bounded_gather
from dlightrag.engine.ai.fingerprints import model_invocation_fingerprint
from dlightrag.engine.ai.settings import ModelRole
from dlightrag.engine.ai.telemetry import Telemetry
from dlightrag.engine.dependencies import TransientDependencyError
from dlightrag.engine.evidence.public import PublicContexts
from dlightrag.engine.rag.retrieval.federation import (
    FederationMergePolicy,
    WorkspaceRetriever,
    federated_retrieve,
)
from dlightrag.engine.rag.retrieval.models import (
    MetadataFilter,
    RetrievalOptions,
)
from dlightrag.engine.rag.retrieval.planner import (
    RetrievalPlan,
    RetrievalPlanner,
    normalize_keywords,
)
from dlightrag.engine.rag.retrieval.rerank import Reranker, RerankerSource
from dlightrag.engine.rag.retrieval.results import (
    RetrievalResult,
)
from dlightrag.engine.rag.retrieval.visual import PreparedVisualQuery, VisualEmbeddingDomain
from dlightrag.engine.rag.workspace.lifecycle import await_shared_cleanup
from dlightrag.engine.rag.workspace.pool import WorkspacePool
from dlightrag.engine.rag.workspace.workspaces import require_canonical_workspace_id
from dlightrag.engine.runtime.policy import RETRIEVAL_RUN_RETENTION_SECONDS
from dlightrag.engine.runtime.records import (
    PreparedRunEnvelope,
    RunAccessScope,
    RunRecord,
    run_request_fingerprint,
)
from dlightrag.engine.runtime.records import RunCreation as RuntimeRunCreation
from dlightrag.engine.runtime.records import RunEvent as RuntimeRunEvent

from .execution import PinnedRetrievalModel, RetrievalRunInput, restore_retrieval_result

logger = logging.getLogger(__name__)

type SchemaLookup = Callable[[Sequence[str]], Awaitable[dict[str, Any]]]
type QueryImagePreparer = Callable[[Bindings, Sequence[Mapping[str, Any]]], Awaitable[list[str]]]
type RetrievalProjection = Callable[[RetrievalResult, "RetrieveProjection"], "ProjectedRetrieval"]
type _VisualPreparationStatus = Literal["cache_hit", "singleflight_hit", "started"]

_VISUAL_QUERY_CACHE_SIZE = 32


@dataclass(frozen=True, slots=True)
class _VisualQueryCacheKey:
    domain: VisualEmbeddingDomain
    payload_digest: bytes


class RetrievalInputError(ApplicationInputError):
    """A top-level Retrieval request failed pre-acceptance validation."""


@dataclass(frozen=True, slots=True)
class RetrievalSettings:
    default_top_k: int
    default_chunk_top_k: int
    timeout_seconds: float
    query_image_limit: int
    federation_min_chunks_per_workspace: int = 7
    workspace_fanout_concurrency: int = 8


@dataclass(frozen=True, slots=True)
class RetrieveProjection:
    """Already-authorized reader scope for client-safe projection."""

    downloadable_workspaces: frozenset[str] | None
    visual_workspaces: frozenset[str] | None
    include_download_links: bool = False
    image_url_prefix: str | None = "/images"


@dataclass(frozen=True, slots=True)
class RetrieveRequest:
    """One authorized Retrieval request with concrete canonical workspaces."""

    query: str
    workspaces: tuple[str, ...]
    top_k: int | None = None
    chunk_top_k: int | None = None
    bm25_query: str | None = None
    filters: MetadataFilter | None = None
    query_images: tuple[Mapping[str, Any], ...] = ()
    federated_rerank: bool = False
    hl_keywords: tuple[str, ...] = ()
    ll_keywords: tuple[str, ...] = ()
    skip_planning: bool = False


@dataclass(frozen=True, slots=True)
class ProjectedRetrieval:
    contexts: PublicContexts
    sources: tuple[Mapping[str, Any], ...]


@dataclass(frozen=True, slots=True)
class RetrieveResponse:
    contexts: PublicContexts
    sources: tuple[Mapping[str, Any], ...]
    trace: Mapping[str, Any]
    image_descriptions: tuple[str, ...]


class PlannerProvider(Protocol):
    def planner_for(
        self, bindings: Bindings, model_profile: ModelProfile | None = None
    ) -> RetrievalPlanner: ...

    async def aclose(self) -> None: ...


class RetrievalRunRepository(RunReplayer[RuntimeRunCreation], Protocol):
    """Owner-scoped generic Run operations used by Retrieval acceptance."""

    async def accept_run(
        self, *, envelope: PreparedRunEnvelope, run_id: str
    ) -> RuntimeRunCreation: ...

    async def get_run(self, *, owner_id: str, run_id: str) -> RunRecord | None: ...


class RetrievalRunScheduler(RunAdmissionScheduler, Protocol):
    def subscribe(
        self, *, owner_id: str, run_id: str, after_sequence: int = 0
    ) -> AsyncGenerator[RuntimeRunEvent]: ...


class RetrievalService:
    """Accept durable Retrieval and expose the raw stage Answer reuses directly."""

    def __init__(
        self,
        *,
        pool: WorkspacePool,
        planners: PlannerProvider,
        schema_lookup: SchemaLookup,
        image_preparer: QueryImagePreparer,
        projector: RetrievalProjection,
        settings: RetrievalSettings,
        telemetry: Telemetry,
        bindings: BindingsSource,
        model_profile_for_role: Callable[[Bindings, ModelRole], ModelProfile],
        run_retention_seconds: int = RETRIEVAL_RUN_RETENTION_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        rerankers: RerankerSource,
    ) -> None:
        self._pool = pool
        self._planners = planners
        self._schema_lookup = schema_lookup
        self._image_preparer = image_preparer
        self._projector = projector
        self._settings = settings
        self._telemetry = telemetry
        # Bound by bind_runtime once the coordinator that executes this service exists.
        self._store: RetrievalRunRepository | None = None
        self._coordinator: RetrievalRunScheduler | None = None
        #: The head a submission pins, read once at the door (ADR 0127).
        self._bindings = bindings
        self._model_profile_for_role = model_profile_for_role
        self._run_retention_seconds = int(run_retention_seconds)
        self._clock = clock
        self._rerankers = rerankers
        self._schema_cache: dict[tuple[str, ...], tuple[float, dict[str, Any]]] = {}
        self._schema_refreshes: dict[tuple[str, ...], asyncio.Task[dict[str, Any]]] = {}
        self._visual_query_cache: OrderedDict[_VisualQueryCacheKey, PreparedVisualQuery] = (
            OrderedDict()
        )
        # A flight embeds with the Connection of the revision that started it, so a Retrieval
        # pinned to another does not join it; the vectors it makes serve every revision.
        self._visual_query_flights: dict[
            tuple[str, _VisualQueryCacheKey], asyncio.Task[PreparedVisualQuery | None]
        ] = {}
        self._warmups: dict[tuple[str, ...], asyncio.Task[None]] = {}
        self._close_task: asyncio.Task[None] | None = None
        self._closed = False

    async def _resolve_reranker(self, bindings: Bindings) -> Lease[Reranker] | None:
        """The reranker of the revision this retrieval runs on, on loan for the whole request.

        A reranker that cannot be built degrades the retrieval to the fused order, as a rerank
        that fails on a call does, and the next retrieval builds it again. A revoked Connection
        fails the Run, and an outage defers it, as for any other model.
        """
        try:
            return await self._rerankers.resolve(bindings)
        except ConnectionRevokedError, TransientDependencyError:
            raise
        except Exception:
            logger.warning("Reranker build failed", exc_info=True)
            return None

    @property
    def closed(self) -> bool:
        return self._closed

    def bind_runtime(
        self, *, store: RetrievalRunRepository, coordinator: RetrievalRunScheduler
    ) -> None:
        """Complete the single composition cycle shared with this service's executor."""
        if self._store is not None or self._coordinator is not None:
            raise RuntimeError("Retrieval runtime is already bound")
        self._store = store
        self._coordinator = coordinator

    def _runtime(self) -> tuple[RetrievalRunRepository, RetrievalRunScheduler]:
        """Return the bound Run store and scheduler; unbound, no Retrieval can run."""
        if self._store is None or self._coordinator is None:
            raise RunRuntimeUnavailableError("Retrieval runtime is unavailable")
        return self._store, self._coordinator

    async def _acquire(self, workspace: str) -> Any:
        """Acquire one workspace and translate Engine availability errors."""
        try:
            return await self._pool.acquire(workspace)
        except TransientDependencyError as exc:
            # The Engine's text names internals; it stays in the cause. What reaches
            # the caller names only the dependency that is out.
            raise dependency_unavailable(exc.component) from exc

    def planner_for(
        self, bindings: Bindings, model_profile: ModelProfile | None = None
    ) -> RetrievalPlanner:
        if self._closed:
            raise CorpusUnavailableError("Retrieval service is closed")
        return self._planners.planner_for(bindings, model_profile)

    async def schema_for(self, workspaces: Sequence[str]) -> dict[str, Any]:
        schema, _loaded = await self._schema_for_with_status(workspaces)
        return schema

    async def _schema_for_with_status(
        self, workspaces: Sequence[str]
    ) -> tuple[dict[str, Any], bool]:
        """Fetch metadata schema and report whether the lookup succeeded (``schema_loaded``).

        Distinguishing a failed lookup from a confirmed empty schema ensures transient DB hiccups
        do not silently skip metadata-filter planning.
        """
        key = tuple(sorted(workspaces))
        now = self._clock()
        cached = self._schema_cache.get(key)
        if cached is not None and now - cached[0] < 15.0:
            return copy.deepcopy(cached[1]), True
        refresh = self._schema_refreshes.get(key)
        if refresh is None:
            refresh = asyncio.create_task(self._refresh_schema(key))
            self._schema_refreshes[key] = refresh
            refresh.add_done_callback(
                lambda task, refresh_key=key: self._finish_schema_refresh(refresh_key, task)
            )
        try:
            schema = await asyncio.shield(refresh)
        except Exception:
            logger.debug("Schema lookup failed for workspaces %s", key, exc_info=True)
            return (copy.deepcopy(cached[1]) if cached is not None else {}), False
        if key not in self._schema_cache and len(self._schema_cache) >= 128:
            oldest = min(self._schema_cache, key=lambda item: self._schema_cache[item][0])
            self._schema_cache.pop(oldest, None)
        cached_schema = copy.deepcopy(schema)
        self._schema_cache[key] = (self._clock(), cached_schema)
        return copy.deepcopy(cached_schema), True

    async def _refresh_schema(self, key: tuple[str, ...]) -> dict[str, Any]:
        return await self._schema_lookup(key)

    def _finish_schema_refresh(
        self,
        key: tuple[str, ...],
        task: asyncio.Task[dict[str, Any]],
    ) -> None:
        if self._schema_refreshes.get(key) is task:
            self._schema_refreshes.pop(key, None)
        if not task.cancelled() and task.exception() is not None:
            logger.debug("Schema refresh failed for workspaces %s", key, exc_info=task.exception())

    async def _prepared_visual_query(
        self,
        service: WorkspaceRetriever,
        domain: VisualEmbeddingDomain,
        blocks: Sequence[Mapping[str, Any]],
        *,
        revision: str,
    ) -> tuple[PreparedVisualQuery | None, _VisualPreparationStatus]:
        if self._closed:
            raise CorpusUnavailableError("Retrieval service is closed")
        key = _VisualQueryCacheKey(domain=domain, payload_digest=_query_image_digest(blocks))
        cached = self._visual_query_cache.get(key)
        if cached is not None:
            self._visual_query_cache.move_to_end(key)
            return cached, "cache_hit"

        flight = (revision, key)
        task = self._visual_query_flights.get(flight)
        status: _VisualPreparationStatus = "singleflight_hit"
        if task is None:
            status = "started"
            # The owned task retains raw blocks only for the duration of decode
            # and embedding. Durable cache state contains only the digest and vectors.
            copied_blocks = [dict(block) for block in blocks]
            task = asyncio.create_task(
                self._run_visual_preparation(service, domain, copied_blocks),
                name="retrieval-visual-prepare",
            )
            self._visual_query_flights[flight] = task
            task.add_done_callback(
                lambda completed, started=flight: self._finish_visual_preparation(
                    started, completed
                )
            )
        return await asyncio.shield(task), status

    async def _run_visual_preparation(
        self,
        service: WorkspaceRetriever,
        domain: VisualEmbeddingDomain,
        blocks: list[dict[str, Any]],
    ) -> PreparedVisualQuery | None:
        try:
            prepared = await service.prepare_visual_query(blocks)
        except MODEL_CALL_REFUSALS:
            raise
        except Exception:
            logger.warning("Visual query preparation failed", exc_info=True)
            return None
        if prepared is None or not prepared.vectors:
            return None
        if prepared.domain != domain:
            logger.warning("Visual query preparation returned a mismatched embedding domain")
            return None
        return prepared

    def _finish_visual_preparation(
        self,
        flight: tuple[str, _VisualQueryCacheKey],
        task: asyncio.Task[PreparedVisualQuery | None],
    ) -> None:
        _revision, key = flight
        if self._visual_query_flights.get(flight) is task:
            self._visual_query_flights.pop(flight, None)
        if task.cancelled() or self._closed:
            return
        try:
            prepared = task.result()
        except Exception:
            logger.debug("Visual query preparation task failed", exc_info=True)
            return
        if prepared is None or not prepared.vectors:
            return
        self._visual_query_cache[key] = prepared
        self._visual_query_cache.move_to_end(key)
        while len(self._visual_query_cache) > _VISUAL_QUERY_CACHE_SIZE:
            self._visual_query_cache.popitem(last=False)

    async def create(
        self,
        *,
        request: RetrieveRequest,
        owner_id: str,
        idempotency_key: str | None = None,
    ) -> RunCreation:
        """Accept one durable Retrieval and return without waiting for execution."""
        pin, fingerprint, accepted_input = self._normalized_run_input(request)
        store, coordinator = self._runtime()
        admission = RunAdmission(
            run_kind="retrieval",
            lane="query",
            runtime="Retrieval",
            retention_seconds=self._run_retention_seconds,
            input_error=RetrievalInputError,
            scheduler=coordinator,
        )
        creation = await admission.replay(
            store, submitted_by=owner_id, idempotency_key=idempotency_key, fingerprint=fingerprint
        )
        if creation is None:
            # As Answer does, an unavailable runtime refuses before the input is bounded.
            admission.require_runtime()
            run_input = pin(require_head(self._bindings))
            creation = await admission.admit(
                store.accept_run,
                submitted_by=owner_id,
                access_scope=RunAccessScope(kind="owner", scope_id=owner_id),
                idempotency_key=idempotency_key,
                fingerprint=fingerprint,
                payload=run_input.as_request(),
                accepted_input=accepted_input,
            )
        return RunCreation.from_runtime(creation)

    def _normalized_run_input(
        self, request: RetrieveRequest
    ) -> tuple[Callable[[Bindings], RetrievalRunInput], str, dict[str, Any]]:
        """What a request asks for, bounded, with the fingerprint that names it and a function
        that pins it: the input exists only with the models and the revision it will run on, all
        taken from the one snapshot of the head the door reads."""
        if self._closed:
            raise CorpusUnavailableError("Retrieval service is closed")
        if not request.workspaces:
            raise RetrievalInputError("At least one canonical workspace is required")
        try:
            workspaces = tuple(
                require_canonical_workspace_id(workspace) for workspace in request.workspaces
            )
        except ValueError:
            raise RetrievalInputError("workspaces must be canonical workspace ids") from None
        images = tuple(dict(image) for image in request.query_images)
        if len(images) > self._settings.query_image_limit:
            raise RetrievalInputError(
                f"at most {self._settings.query_image_limit} current images are allowed"
            )
        top_k = request.top_k or self._settings.default_top_k
        chunk_top_k = request.chunk_top_k or self._settings.default_chunk_top_k
        if top_k < 1 or top_k > self._settings.default_top_k * 10:
            raise RetrievalInputError(
                f"top_k must be between 1 and {self._settings.default_top_k * 10}"
            )
        if chunk_top_k < 1 or chunk_top_k > self._settings.default_chunk_top_k * 10:
            raise RetrievalInputError(
                f"chunk_top_k must be between 1 and {self._settings.default_chunk_top_k * 10}"
            )
        filters = (
            request.filters.model_dump(exclude_none=True, mode="json")
            if request.filters is not None
            else None
        )
        hl_keywords = normalize_keywords(request.hl_keywords)
        ll_keywords = normalize_keywords(request.ll_keywords)
        skip_planning = bool(request.skip_planning)
        normalized_request = {
            "query": request.query,
            "workspaces": list(workspaces),
            "top_k": top_k,
            "chunk_top_k": chunk_top_k,
            "federated_rerank": bool(request.federated_rerank),
            "filters": filters,
            "bm25_query": (request.bm25_query or "").strip() or None,
            "hl_keywords": list(hl_keywords),
            "ll_keywords": list(ll_keywords),
            "skip_planning": skip_planning,
            "query_images": [dict(image) for image in images],
        }
        fingerprint = run_request_fingerprint(normalized_request)
        roles: tuple[ModelRole, ...] = ("extract", "vlm") if images else ("extract",)

        def pin(bindings: Bindings) -> RetrievalRunInput:
            return RetrievalRunInput(
                query=request.query,
                workspaces=workspaces,
                retrieval=RetrievalOptions(
                    top_k=top_k,
                    chunk_top_k=chunk_top_k,
                    federated_rerank=bool(request.federated_rerank),
                ),
                bm25_query=normalized_request["bm25_query"],
                filters=filters,
                query_images=images,
                pinned_models=tuple(
                    PinnedRetrievalModel(
                        role=role,
                        fingerprint=model_invocation_fingerprint(bindings.options(role)),
                        profile=self._model_profile_for_role(bindings, role),
                    )
                    for role in roles
                ),
                context_policy_revision=CONTEXT_POLICY_REVISION,
                model_bindings_revision=bindings.revision,
                idempotency_fingerprint=fingerprint,
                hl_keywords=hl_keywords,
                ll_keywords=ll_keywords,
                skip_planning=skip_planning,
            )

        accepted_input = {
            **{key: value for key, value in normalized_request.items() if key != "query_images"},
            "query_image_count": len(images),
            "query_image_digests": [_query_image_hexdigest((image,)) for image in images],
            "result_projection": "retrieval_v1",
            "retention_seconds": self._run_retention_seconds,
        }
        return pin, fingerprint, accepted_input

    async def wait(
        self,
        *,
        owner_id: str,
        run_id: str,
        projection: RetrieveProjection,
    ) -> RetrieveResponse:
        """Wait for one owned run and apply the caller's current reader scope."""
        store, coordinator = self._runtime()
        async with aclosing(coordinator.subscribe(owner_id=owner_id, run_id=run_id)) as events:
            async for _event in events:
                pass
        final = await store.get_run(owner_id=owner_id, run_id=run_id)
        if final is None:
            raise RunFailedError(
                "retrieval_run_missing",
                "Retrieval disappeared before it finished.",
            )
        if final.status == "succeeded":
            return self.project_stored(final.result or {}, projection)
        if final.status == "cancelled":
            raise RunCancelledError(final.run_id)
        raise RunFailedError(
            final.error_kind or "retrieval_failed",
            final.error_message or "Retrieval failed.",
        )

    def project_stored(
        self,
        stored: Mapping[str, Any],
        projection: RetrieveProjection,
    ) -> RetrieveResponse:
        """Apply current reader scope to canonical Retrieval output."""
        result = restore_retrieval_result(stored)
        projected = self._projector(result, projection)
        return RetrieveResponse(
            contexts=projected.contexts,
            sources=projected.sources,
            trace=dict(result.trace),
            image_descriptions=tuple(result.image_descriptions),
        )

    async def retrieve(
        self,
        request: RetrieveRequest,
        *,
        owner_id: str,
        projection: RetrieveProjection,
        idempotency_key: str | None = None,
    ) -> RetrieveResponse:
        """Create one durable Retrieval and wait through the common lifecycle."""
        creation = await self.create(
            request=request,
            owner_id=owner_id,
            idempotency_key=idempotency_key,
        )
        return await self.wait(
            owner_id=owner_id,
            run_id=creation.run.run_id,
            projection=projection,
        )

    async def stream(
        self,
        *,
        request: RetrieveRequest,
        owner_id: str,
        idempotency_key: str | None = None,
    ) -> AsyncGenerator[RunEvent]:
        """Create one durable Retrieval and follow its common ordered events."""
        creation = await self.create(
            request=request,
            owner_id=owner_id,
            idempotency_key=idempotency_key,
        )
        _store, coordinator = self._runtime()
        async with aclosing(
            coordinator.subscribe(owner_id=owner_id, run_id=creation.run.run_id)
        ) as events:
            async for event in events:
                yield RunEvent.from_runtime(event)

    async def prepare_query_images(
        self, bindings: Bindings, images: Sequence[Mapping[str, Any]]
    ) -> list[str]:
        """Describe accepted query images during owned run execution."""
        return await self._image_preparer(bindings, images) if images else []

    def warm(self, workspaces: Sequence[str]) -> None:
        """Start or join one owned warm waiter for an identical workspace set."""
        if self._closed:
            return
        key = tuple(sorted(set(workspaces)))
        if key in self._warmups:
            return
        warmup = asyncio.create_task(
            self._pool.warm(key),
            name=f"retrieval-warm:{','.join(key)}",
        )
        self._warmups[key] = warmup
        warmup.add_done_callback(
            lambda completed, warm_key=key: self._observe_warmup(warm_key, completed)
        )

    async def retrieve_result(
        self,
        query: str,
        *,
        bindings: Bindings,
        workspaces: Sequence[str],
        conversation_history: Sequence[Mapping[str, object]] | None = None,
        retrieval: RetrievalOptions = RetrievalOptions(),
        bm25_query: str | None = None,
        filters: MetadataFilter | None = None,
        hl_keywords: Sequence[str] = (),
        ll_keywords: Sequence[str] = (),
        skip_planning: bool = False,
        query_images: Sequence[Mapping[str, Any]] = (),
        image_descriptions: Sequence[str] = (),
        model_profile: ModelProfile | None = None,
        planner: RetrievalPlanner | None = None,
    ) -> RetrievalResult:
        """Plan and execute raw retrieval without inline timeout or reader projection."""
        if self._closed:
            raise CorpusUnavailableError("Retrieval service is closed")
        if not workspaces:
            raise ValueError("At least one canonical workspace is required")
        top_k = retrieval.top_k
        chunk_top_k = retrieval.chunk_top_k
        federated_rerank = retrieval.federated_rerank
        caller_hl = normalize_keywords(hl_keywords)
        caller_ll = normalize_keywords(ll_keywords)
        has_both_caller_keywords = bool(caller_hl and caller_ll)
        reranker_lease = await self._resolve_reranker(bindings)
        try:
            reranker = reranker_lease.client if reranker_lease is not None else None
            async with self._telemetry.observe(
                "plan-retrieval",
                input={"query": query},
                metadata={
                    "workspaces": list(workspaces),
                    "history_messages": len(conversation_history or ()),
                },
            ) as planning_observation:
                plan: RetrievalPlan | None = None
                if skip_planning or (has_both_caller_keywords and filters is not None):
                    plan = RetrievalPlan.skipped(
                        query,
                        bm25_query=bm25_query,
                        hl_keywords=caller_hl,
                        ll_keywords=caller_ll,
                        metadata_filter=filters,
                        metadata_filter_source="explicit" if filters is not None else None,
                    )
                else:
                    schema, schema_loaded = await self._schema_for_with_status(workspaces)
                    if (
                        has_both_caller_keywords
                        and schema_loaded
                        and not _schema_has_filters(schema)
                    ):
                        plan = RetrievalPlan.skipped(
                            query,
                            bm25_query=bm25_query,
                            hl_keywords=caller_hl,
                            ll_keywords=caller_ll,
                        )
                    else:
                        active_planner = planner or self.planner_for(bindings, model_profile)
                        plan = await active_planner.plan(
                            query,
                            conversation_history=conversation_history,
                            schema=schema,
                            current_image_descriptions=list(image_descriptions) or None,
                        )
                planning_observation.update(
                    output={
                        "standalone_query": plan.standalone_query,
                        "has_metadata_filter": plan.metadata_filter is not None,
                        "planning_outcome": plan.outcome,
                    }
                )

            effective_top_k = _positive_int_or_none(top_k) or self._settings.default_top_k
            effective_chunk_top_k = (
                _positive_int_or_none(chunk_top_k) or self._settings.default_chunk_top_k
            )
            kwargs: dict[str, Any] = {
                "top_k": effective_top_k,
                "chunk_top_k": effective_chunk_top_k,
                "rerank": reranker,
            }
            visual_stats = {
                "visual_preparation_domain_count": 0,
                "visual_preparation_started_count": 0,
                "visual_preparation_cache_hit_count": 0,
                "visual_preparation_singleflight_hit_count": 0,
                "visual_preparation_failed_count": 0,
            }
            visual_blocks = tuple(dict(image) for image in query_images)

            async def _prepare_visual(
                runtime: WorkspaceRetriever,
                domain: VisualEmbeddingDomain,
                blocks: Sequence[Mapping[str, Any]],
            ) -> PreparedVisualQuery | None:
                visual_stats["visual_preparation_domain_count"] += 1
                prepared, status = await self._prepared_visual_query(
                    runtime, domain, blocks, revision=bindings.revision
                )
                visual_stats[f"visual_preparation_{status}_count"] += 1
                if prepared is None:
                    visual_stats["visual_preparation_failed_count"] += 1
                return prepared

            effective_filters = filters if filters is not None else plan.metadata_filter
            if effective_filters is not None:
                kwargs["filters"] = effective_filters
            filter_source = "explicit" if filters is not None else plan.metadata_filter_source
            if filter_source is not None:
                kwargs["filter_source"] = filter_source
            effective_bm25_query = (bm25_query or "").strip() or plan.bm25_query
            if effective_bm25_query is not None:
                kwargs["bm25_query"] = effective_bm25_query
            plan_hl = normalize_keywords(getattr(plan, "hl_keywords", ()))
            plan_ll = normalize_keywords(getattr(plan, "ll_keywords", ()))
            effective_hl_keywords = caller_hl or plan_hl
            effective_ll_keywords = caller_ll or plan_ll
            if effective_hl_keywords:
                kwargs["hl_keywords"] = effective_hl_keywords
            if effective_ll_keywords:
                kwargs["ll_keywords"] = effective_ll_keywords

            # LightRAG's embedding and keyword calls inside the search run on the revision this
            # Run pinned: its dispatchers read it from the context the search runs in.
            with pinned_to(bindings.revision):
                async with self._telemetry.observe(
                    "retrieve-context",
                    input={"query": query},
                    metadata={
                        "workspaces": list(workspaces),
                        "top_k": effective_top_k,
                        "chunk_top_k": effective_chunk_top_k,
                        "has_filters": effective_filters is not None,
                        "federated_rerank": federated_rerank,
                    },
                ) as observation:
                    if len(workspaces) == 1:
                        runtime = await self._acquire(workspaces[0])
                        domain = getattr(runtime, "visual_embedding_domain", None)
                        if visual_blocks and isinstance(domain, VisualEmbeddingDomain):
                            kwargs["prepared_visual_query"] = await _prepare_visual(
                                runtime, domain, visual_blocks
                            )
                        result = await runtime.aretrieve(plan.standalone_query, **kwargs)
                        # Federation names the workspaces it searched; one workspace says the same.
                        result.trace.setdefault("workspaces", list(workspaces))
                    else:
                        policy = FederationMergePolicy(
                            chunk_top_k=effective_chunk_top_k,
                            min_chunks_per_workspace=(
                                self._settings.federation_min_chunks_per_workspace
                            ),
                        )
                        federated_reranker_fn = (
                            reranker.func if federated_rerank and reranker is not None else None
                        )
                        workspace_kwargs = {
                            key: value for key, value in kwargs.items() if key != "chunk_top_k"
                        }
                        if federated_reranker_fn is not None:
                            # Single-pass federated reranking: each workspace returns its
                            # RRF-ranked candidate pool without spending N extra rerank passes.
                            workspace_kwargs["rerank"] = None
                        result = await federated_retrieve(
                            plan.standalone_query,
                            list(workspaces),
                            self._acquire,
                            policy=policy,
                            reranker=federated_reranker_fn,
                            max_concurrency=self._settings.workspace_fanout_concurrency,
                            query_image_blocks=visual_blocks,
                            prepare_visual_query=_prepare_visual if visual_blocks else None,
                            **workspace_kwargs,
                        )
                        if federated_rerank and reranker is None:
                            result.trace["federated_rerank_unavailable"] = True
                    result.image_descriptions = list(image_descriptions)
                    result.trace["query_image_description_count"] = len(image_descriptions)
                    if visual_blocks:
                        result.trace.update(visual_stats)
                    observation.update(
                        output={
                            **_context_output(result.contexts),
                            "standalone_query": plan.standalone_query,
                            "query_image_description_count": len(image_descriptions),
                        }
                    )
                    return result
        finally:
            if reranker_lease is not None:
                reranker_lease.release()

    async def read_passage(
        self,
        *,
        workspaces: Sequence[str],
        chunk_id: str | None = None,
        workspace: str | None = None,
        full_doc_id: str | None = None,
        chunk_order_index: int | None = None,
        window: int = 2,
    ) -> RetrievalResult:
        """Expand adjacent chunks around a corpus target within authorized workspaces."""
        if self._closed:
            raise CorpusUnavailableError("Retrieval service is closed")
        authorized = tuple(workspaces)
        if not authorized:
            raise ValueError("At least one canonical workspace is required")
        if workspace is not None:
            if workspace not in authorized:
                raise RetrievalInputError(
                    f"Workspace {workspace!r} is not in this request's authorized workspaces"
                )
            targets: tuple[str, ...] = (workspace,)
        else:
            targets = authorized

        async def _read_one(ws: str) -> RetrievalResult:
            runtime = await self._acquire(ws)
            return await runtime.aread_passage(
                chunk_id=chunk_id,
                full_doc_id=full_doc_id,
                chunk_order_index=chunk_order_index,
                window=window,
            )

        if len(targets) == 1:
            return await _read_one(targets[0])

        outcomes = await bounded_gather(
            [_read_one(ws) for ws in targets],
            max_concurrent=self._settings.workspace_fanout_concurrency,
            task_name="read-corpus-passage",
        )
        first_error: Exception | None = None
        for outcome in outcomes:
            if isinstance(outcome, Exception):
                if first_error is None:
                    first_error = outcome
                continue
            if outcome.contexts.get("chunks"):
                return outcome
        if first_error is not None and all(isinstance(item, Exception) for item in outcomes):
            raise first_error
        return RetrievalResult(
            trace={
                "workspaces": list(targets),
                "passage_read": True,
                "anchor_chunk_id": chunk_id,
                "full_doc_id": full_doc_id,
                "chunk_order_index": chunk_order_index,
                "window": window,
                "returned_chunk_count": 0,
            }
        )

    async def aclose(self) -> None:
        close_task = self._close_task
        if close_task is None:
            self._closed = True
            close_task = asyncio.create_task(self._close_resources())
            self._close_task = close_task
        await await_shared_cleanup(close_task)

    async def _close_resources(self) -> None:
        warmups = list(self._warmups.values())
        for warmup in warmups:
            warmup.cancel()
        for refresh in self._schema_refreshes.values():
            refresh.cancel()
        visual_flights = list(self._visual_query_flights.values())
        for flight in visual_flights:
            flight.cancel()
        if warmups:
            await asyncio.gather(*warmups, return_exceptions=True)
        self._warmups.clear()
        if self._schema_refreshes:
            await asyncio.gather(*self._schema_refreshes.values(), return_exceptions=True)
            self._schema_refreshes.clear()
        if visual_flights:
            await asyncio.gather(*visual_flights, return_exceptions=True)
        self._visual_query_flights.clear()
        await self._rerankers.aclose()
        self._visual_query_cache.clear()
        await self._planners.aclose()

    def _observe_warmup(
        self,
        key: tuple[str, ...],
        task: asyncio.Task[None],
    ) -> None:
        if self._warmups.get(key) is task:
            self._warmups.pop(key, None)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.debug("Workspace warm-up failed", exc_info=error)


def retrieval_response_payload(response: RetrieveResponse) -> dict[str, Any]:
    """Serialize the shared reader projection for REST and MCP."""
    return {
        "contexts": response.contexts,
        "sources": [dict(source) for source in response.sources],
        "trace": dict(response.trace),
        "image_descriptions": list(response.image_descriptions),
    }


def _query_image_digest(blocks: Sequence[Mapping[str, Any]]) -> bytes:
    payload = json.dumps(
        [dict(block) for block in blocks],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).digest()


def _query_image_hexdigest(blocks: Sequence[Mapping[str, Any]]) -> str:
    return _query_image_digest(blocks).hex()


def _positive_int_or_none(value: int | None) -> int | None:
    return value if value is not None and value > 0 else None


def _schema_has_filters(schema: Mapping[str, Any] | None) -> bool:
    if not schema:
        return False
    return bool(schema.get("filters") or schema.get("custom_keys"))


def _context_output(contexts: PublicContexts) -> dict[str, int]:
    return {
        "chunk_count": len(contexts.get("chunks", [])),
        "entity_count": len(contexts.get("entities", [])),
        "relationship_count": len(contexts.get("relationships", [])),
    }


__all__ = [
    "CorpusUnavailableError",
    "ProjectedRetrieval",
    "QueryImagePreparer",
    "RetrieveProjection",
    "RetrieveRequest",
    "RetrieveResponse",
    "RetrievalInputError",
    "RetrievalOptions",
    "RetrievalRunRepository",
    "RetrievalRunScheduler",
    "RetrievalService",
    "RetrievalSettings",
    "SchemaLookup",
    "retrieval_response_payload",
]
