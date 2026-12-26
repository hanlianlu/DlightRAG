# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Focused contracts for durable top-level Retrieval acceptance and execution."""

import asyncio
import datetime
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest

from dlightrag.application.retrieval.execution import (
    PinnedRetrievalModel,
    RetrievalExecutor,
    RetrievalRunInput,
    validate_active_retrieval_input,
)
from dlightrag.application.retrieval.service import (
    ProjectedRetrieval,
    RetrievalInputError,
    RetrievalService,
    RetrievalSettings,
    RetrieveRequest,
)
from dlightrag.application.runs import IdempotencyKeyConflict
from dlightrag.engine.ai.bindings import ConnectionRevokedError, NoModelConfiguredError
from dlightrag.engine.ai.capacity import CONTEXT_POLICY_REVISION, ModelProfile
from dlightrag.engine.ai.fingerprints import ModelInvocationFingerprint
from dlightrag.engine.ai.settings import ModelSettings
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY, NoopTelemetry
from dlightrag.engine.dependencies import DependencyRetriesExhausted, ProviderUnavailableError
from dlightrag.engine.rag.retrieval.results import (
    RetrievalResult,
)
from dlightrag.engine.runtime.errors import IncompatibleActiveRunError, RunExecutionError
from dlightrag.engine.runtime.records import (
    Deferred,
    Failed,
    RunAccessScope,
    RunCreation,
    RunExecutionContext,
    RunRecord,
    Succeeded,
)
from dlightrag.engine.runtime.records import (
    IdempotencyKeyConflict as RuntimeIdempotencyKeyConflict,
)
from tests.support.model_connections import (
    StaticBindings,
    StaticBindingsSource,
    StaticRerankers,
    static_source,
)

_OWNER = "owner-1"
_FINGERPRINT = ModelInvocationFingerprint(
    provider="openai",
    model="query-model",
    endpoint_fingerprint=None,
    api_family="chat_completion",
)
_PROFILE = ModelProfile(context_window_tokens=128_000, supports_images=True)


def _pinned_head() -> Any:
    """The revision `_prepared` pins, with the models it pins."""
    return static_source(ModelSettings(model="query-model"))


_NOW = datetime.datetime(2026, 8, 14, tzinfo=datetime.UTC)


class _Planner:
    async def plan(self, query: str, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            standalone_query=query,
            metadata_filter=None,
            metadata_filter_source=None,
            bm25_query=None,
            outcome="planned",
        )


class _Planners:
    def planner_for(self, bindings: Any, model_profile: ModelProfile | None = None) -> Any:
        del bindings, model_profile
        return _Planner()

    async def aclose(self) -> None:
        return None


class _Coordinator:
    is_started = True

    def __init__(self) -> None:
        self.wakes = 0
        self.events: list[Any] = []

    @asynccontextmanager
    async def admission(self):
        yield self.is_started

    def wake(self) -> None:
        self.wakes += 1

    async def subscribe(self, **_kwargs: Any):
        for event in self.events:
            yield event


class _Store:
    def __init__(self) -> None:
        self.envelope = None
        self.run_id = ""
        self.replay: RunCreation | None = None
        self.final: RunRecord | None = None

    async def replay_run(self, **_kwargs: Any) -> RunCreation | None:
        return self.replay

    async def accept_run(self, *, envelope, run_id: str) -> RunCreation:
        self.envelope = envelope
        self.run_id = run_id
        record = _record(
            run_id=run_id,
            prepared=dict(envelope.payload),
            accepted=dict(envelope.accepted_input),
        )
        return RunCreation(run=record, replayed=False)

    async def get_run(self, **_kwargs: Any) -> RunRecord | None:
        return self.final


def test_retrieval_claim_exposes_no_answer_owned_execution_facilities() -> None:
    context = RunExecutionContext(
        owner_id=_OWNER,
        run_id="0199a0a0-0000-7000-8000-0000000000aa",
        worker_id="worker-1",
        lease_owner="worker-1",
        fencing_epoch=1,
    )

    with pytest.raises(RuntimeError, match="no Agent Session repository"):
        _ = context.session_repository


def _record(
    *,
    run_id: str = "0199a0a0-0000-7000-8000-0000000000aa",
    status: str = "queued",
    prepared: dict[str, Any] | None = None,
    accepted: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
) -> RunRecord:
    terminal = status in {"succeeded", "failed", "cancelled"}
    return RunRecord(
        run_id=run_id,
        run_kind="retrieval",
        lane="query",
        submitted_by=_OWNER,
        access_scope=RunAccessScope(kind="owner", scope_id=_OWNER),
        submission_key="key-1",
        request_fingerprint="fingerprint",
        prepared_input=prepared,
        accepted_input=accepted,
        status=status,  # type: ignore[arg-type]
        phase=None,
        stop_reason=None,
        cancel_requested_at=None,
        lease_owner=None,
        lease_expires_at=None,
        fencing_epoch=0,
        durable_progress_version=0,
        last_reclaim_progress_version=0,
        reclaims_without_progress=0,
        next_event_sequence=1,
        events_trimmed_at=None,
        result=result,
        error_kind=None,
        error_message=None,
        created_at=_NOW,
        updated_at=_NOW,
        started_at=None,
        finished_at=_NOW if terminal else None,
    )


def _service(*, store: Any, coordinator: Any, bindings: Any = None) -> RetrievalService:
    service = RetrievalService(
        rerankers=StaticRerankers(),
        pool=AsyncMock(),
        planners=_Planners(),
        schema_lookup=AsyncMock(return_value={}),
        image_preparer=AsyncMock(return_value=[]),
        projector=Mock(
            return_value=ProjectedRetrieval(
                contexts={"chunks": [], "entities": [], "relationships": []},
                sources=(),
            )
        ),
        settings=RetrievalSettings(
            default_top_k=40,
            default_chunk_top_k=20,
            timeout_seconds=300,
            query_image_limit=3,
        ),
        telemetry=NoopTelemetry(),
        bindings=bindings or static_source(),
        model_profile_for_role=lambda _bindings, _role: _PROFILE,
    )
    service.bind_runtime(store=store, coordinator=coordinator)
    return service


async def test_create_pins_normalized_recovery_input_and_seven_day_retention() -> None:
    store = _Store()
    coordinator = _Coordinator()
    service = _service(store=store, coordinator=coordinator)
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}

    creation = await service.create(
        request=RetrieveRequest(
            query="report",
            workspaces=("finance",),
            bm25_query="  quarterly  ",
            query_images=(image,),
        ),
        owner_id=_OWNER,
        idempotency_key="key-1",
    )

    assert creation.run.run_kind == "retrieval"
    assert creation.run.lane == "query"
    assert coordinator.wakes == 1
    envelope = store.envelope
    assert envelope is not None
    assert envelope.retention_seconds == 7 * 24 * 3600
    assert envelope.payload["top_k"] == 40
    assert envelope.payload["chunk_top_k"] == 20
    assert envelope.payload["bm25_query"] == "quarterly"
    assert envelope.payload["query_images"] == [image]
    assert envelope.payload["context_policy_revision"] == CONTEXT_POLICY_REVISION
    assert "model_catalog_revision" not in envelope.payload
    assert "capability_facts" not in envelope.payload
    assert {item["role"] for item in envelope.payload["pinned_models"]} == {"extract", "vlm"}
    assert {item["fingerprint"]["api_family"] for item in envelope.payload["pinned_models"]} == {
        "chat_completion"
    }
    assert envelope.accepted_input["query_image_count"] == 1
    assert len(envelope.accepted_input["query_image_digests"][0]) == 64
    assert "query_images" not in envelope.accepted_input
    assert envelope.accepted_input["result_projection"] == "retrieval_v1"


async def test_create_pins_the_model_bindings_revision_the_head_holds_at_the_door() -> None:
    source = StaticBindingsSource(StaticBindings(revision="sha256:one"))
    store = _Store()
    service = _service(store=store, coordinator=_Coordinator(), bindings=source)
    request = RetrieveRequest(query="report", workspaces=("finance",))
    pinned: list[object] = []

    # Each acceptance reads the head at its own door.
    for revision in ("sha256:one", "sha256:two"):
        source.publish(StaticBindings(revision=revision))
        await service.create(request=request, owner_id=_OWNER)
        assert store.envelope is not None
        pinned.append(store.envelope.payload["model_bindings_revision"])

    assert pinned == ["sha256:one", "sha256:two"]


async def test_create_is_refused_without_a_readable_head_and_a_replay_is_not() -> None:
    source = StaticBindingsSource(StaticBindings())
    store = _Store()
    service = _service(store=store, coordinator=_Coordinator(), bindings=source)
    request = RetrieveRequest(query="report", workspaces=("finance",))
    accepted = await service.create(request=request, owner_id=_OWNER, idempotency_key="key-1")
    store.envelope = None
    store.replay = RunCreation(run=_record(run_id=accepted.run.run_id), replayed=True)

    source.unconfigure()
    with pytest.raises(NoModelConfiguredError, match="an administrator sets one in Settings"):
        await service.create(request=request, owner_id=_OWNER)
    assert store.envelope is None
    # A keyed submission already accepted is answered from what was accepted, with no model asked.
    replayed = await service.create(request=request, owner_id=_OWNER, idempotency_key="key-1")
    assert replayed.replayed and replayed.run.run_id == accepted.run.run_id
    assert store.envelope is None


async def test_a_retrieval_input_carries_the_pin_it_was_accepted_with_and_loads_nowhere_without_it() -> (
    None
):
    store = _Store()
    await _service(store=store, coordinator=_Coordinator()).create(
        request=RetrieveRequest(query="report", workspaces=("finance",)), owner_id=_OWNER
    )
    assert store.envelope is not None
    prepared = dict(store.envelope.payload)

    assert RetrievalRunInput.from_prepared_input(prepared).model_bindings_revision == "sha256:test"
    validate_active_retrieval_input(prepared)
    # There is no head for a Run without a pin to fall back to: its input is not one this release
    # can execute, whether the pin is absent, null or empty.
    for unpinned in (
        {k: v for k, v in prepared.items() if k != "model_bindings_revision"},
    ) + tuple({**prepared, "model_bindings_revision": value} for value in (None, "")):
        with pytest.raises(RunExecutionError) as refused:
            RetrievalRunInput.from_prepared_input(unpinned)
        assert refused.value.kind == "retrieval_input_incompatible"
        with pytest.raises(IncompatibleActiveRunError):
            validate_active_retrieval_input(unpinned)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [("top_k", 401, "top_k"), ("chunk_top_k", 201, "chunk_top_k")],
)
async def test_create_validates_config_relative_k_limits_before_acceptance(
    field: str, value: int, message: str
) -> None:
    store = _Store()
    request = {"query": "q", "workspaces": ("finance",), field: value}

    with pytest.raises(ValueError, match=message):
        await _service(store=store, coordinator=_Coordinator()).create(
            request=RetrieveRequest(**request),  # type: ignore[arg-type]
            owner_id=_OWNER,
        )

    assert store.envelope is None


async def test_create_refuses_a_non_canonical_workspace_without_echoing_it() -> None:
    store = _Store()

    with pytest.raises(RetrievalInputError) as refused:
        await _service(store=store, coordinator=_Coordinator()).create(
            request=RetrieveRequest(query="q", workspaces=("Finance Reports",)),
            owner_id=_OWNER,
        )

    assert "Finance Reports" not in str(refused.value)
    assert store.envelope is None


async def test_create_rejects_oversized_query_images_before_storage() -> None:
    store = _Store()
    image = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + "A" * (8 * 1024 * 1024)},
    }

    with pytest.raises(RetrievalInputError, match="prepared_input_too_large"):
        await _service(store=store, coordinator=_Coordinator()).create(
            request=RetrieveRequest(query="q", workspaces=("finance",), query_images=(image,)),
            owner_id=_OWNER,
        )

    assert store.envelope is None


async def test_create_translates_atomic_changed_input_conflict() -> None:
    store = _Store()
    store_text = "owner 5f2c reused idempotency key key-1 with different normalized input"
    store.replay_run = AsyncMock(side_effect=RuntimeIdempotencyKeyConflict(store_text))

    with pytest.raises(IdempotencyKeyConflict) as raised:
        await _service(store=store, coordinator=_Coordinator()).create(
            request=RetrieveRequest(query="changed", workspaces=("finance",)),
            owner_id=_OWNER,
            idempotency_key="key-1",
        )

    # The store names the owner and key; the caller sees only the public text.
    assert str(raised.value) == "Idempotency key was reused with a different request"
    assert str(raised.value.__cause__) == store_text


class _Session:
    def __init__(self, prepared: dict[str, Any], checkpoint: dict[str, Any] | None = None) -> None:
        self.owner_id = "owner"
        self.run_id = "retrieval-run"
        self.cancel_requested = False
        self.prepared_input = prepared
        self.checkpoint = checkpoint
        self.phases: list[str] = []

    async def enter_phase(self, phase: str) -> None:
        self.phases.append(phase)

    async def check_cancelled(self) -> None:
        return None


def _prepared(*, query_images: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    pin = PinnedRetrievalModel(
        role="extract",
        fingerprint=_FINGERPRINT,
        profile=_PROFILE,
    )
    pins = [pin.as_json()]
    if query_images:
        pins.append(
            PinnedRetrievalModel(role="vlm", fingerprint=_FINGERPRINT, profile=_PROFILE).as_json()
        )
    return {
        "query": "report",
        "workspaces": ["finance"],
        "top_k": 40,
        "chunk_top_k": 20,
        "federated_rerank": False,
        "bm25_query": None,
        "filters": None,
        "query_images": query_images or [],
        "pinned_models": pins,
        "context_policy_revision": CONTEXT_POLICY_REVISION,
        "model_bindings_revision": "sha256:test",
        "idempotency_fingerprint": "fingerprint",
    }


async def test_executor_uses_two_phases_and_stores_no_projection_or_image_bytes() -> None:
    operation = SimpleNamespace(
        warm=Mock(),
        prepare_query_images=AsyncMock(return_value=["Image 1: chart"]),
        retrieve_result=AsyncMock(
            return_value=RetrievalResult(
                contexts={
                    "chunks": [
                        {
                            "chunk_id": "figure-1",
                            "file_path": "report.pdf",
                            "content": "chart",
                            "_workspace": "finance",
                            "image_data": "raw-bytes",
                            "image_url": "/stale/image",
                            "download_url": "/stale/download",
                        }
                    ]
                },
                trace={"thumbnail_url": "/stale/thumb", "count": 1},
                image_descriptions=["Image 1: chart"],
            )
        ),
    )
    session = _Session(
        _prepared(
            query_images=[{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
        )
    )
    executor = RetrievalExecutor(
        telemetry=NOOP_TELEMETRY,
        operation=cast(Any, operation),
        timeout_seconds=30,
        bindings=_pinned_head(),
    )

    outcome = await executor.execute(session)  # type: ignore[arg-type]

    assert isinstance(outcome, Succeeded)
    assert session.phases == ["planning", "searching"]
    chunk = outcome.result["contexts"]["chunks"][0]
    assert chunk["_has_visual_asset"] is True
    assert {"image_data", "image_url", "download_url"}.isdisjoint(chunk)
    assert "thumbnail_url" not in outcome.result["trace"]
    operation.retrieve_result.assert_awaited_once()


def _executor_over(operation: Any, bindings: Any = None, **overrides: Any) -> RetrievalExecutor:
    return RetrievalExecutor(
        telemetry=NOOP_TELEMETRY,
        operation=cast(Any, operation),
        timeout_seconds=30,
        bindings=bindings or _pinned_head(),
        **overrides,
    )


def _operation(**overrides: Any) -> SimpleNamespace:
    return SimpleNamespace(
        **{
            "warm": Mock(),
            "prepare_query_images": AsyncMock(return_value=[]),
            "retrieve_result": AsyncMock(return_value=RetrievalResult()),
            **overrides,
        }
    )


async def test_a_run_continues_on_its_pinned_revision_after_a_publication() -> None:
    operation = _operation()
    source = StaticBindingsSource(StaticBindings(revision="sha256:old"))
    prepared = {**_prepared(), "model_bindings_revision": "sha256:old"}
    source.publish(StaticBindings(revision="sha256:new"))

    outcome = await _executor_over(operation, source).execute(_Session(prepared))  # type: ignore[arg-type]

    assert isinstance(outcome, Succeeded)
    assert operation.retrieve_result.await_args.kwargs["bindings"].revision == "sha256:old"


async def test_a_revoked_connection_is_a_terminal_failure_with_its_kind() -> None:
    bindings = StaticBindings(ModelSettings(model="query-model"))
    operation = _operation(
        retrieve_result=AsyncMock(side_effect=lambda *_a, bindings, **_k: bindings.chat("extract"))
    )
    bindings.fail_with = ConnectionRevokedError("revoked")

    outcome = await _executor_over(operation, StaticBindingsSource(bindings)).execute(
        _Session(_prepared())  # type: ignore[arg-type]
    )

    assert isinstance(outcome, Failed)
    assert outcome.error_kind == "model_connection_revoked"


async def test_executor_timeout_is_a_terminal_public_failure() -> None:
    async def block(*_args: Any, **_kwargs: Any) -> RetrievalResult:
        await asyncio.Event().wait()
        raise AssertionError

    executor = RetrievalExecutor(
        telemetry=NOOP_TELEMETRY,
        operation=cast(
            Any,
            SimpleNamespace(
                warm=Mock(),
                prepare_query_images=AsyncMock(return_value=[]),
                retrieve_result=block,
            ),
        ),
        timeout_seconds=0.001,
        bindings=_pinned_head(),
    )

    with pytest.raises(RunExecutionError) as raised:
        await executor.execute(_Session(_prepared()))  # type: ignore[arg-type]

    assert raised.value.kind == "retrieval_timeout"


async def test_executor_defers_provider_unavailability_with_bounded_backoff() -> None:
    operation = SimpleNamespace(
        warm=Mock(),
        prepare_query_images=AsyncMock(return_value=[]),
        retrieve_result=AsyncMock(side_effect=ProviderUnavailableError()),
    )
    executor = RetrievalExecutor(
        telemetry=NOOP_TELEMETRY,
        operation=cast(Any, operation),
        timeout_seconds=30,
        bindings=_pinned_head(),
        now=lambda: _NOW,
    )

    outcome = await executor.execute(
        _Session(_prepared(), checkpoint={"providers_unavailable_attempt": 3})  # type: ignore[arg-type]
    )

    assert isinstance(outcome, Deferred)
    assert outcome.checkpoint == {"providers_unavailable_attempt": 4, "dependency_deferrals": 1}
    assert (outcome.next_attempt_at - _NOW).total_seconds() == 40


async def test_executor_stops_a_run_whose_outages_spent_its_deferrals() -> None:
    operation = SimpleNamespace(
        warm=Mock(),
        prepare_query_images=AsyncMock(return_value=[]),
        retrieve_result=AsyncMock(side_effect=ProviderUnavailableError()),
    )
    executor = RetrievalExecutor(
        telemetry=NOOP_TELEMETRY,
        operation=cast(Any, operation),
        timeout_seconds=30,
        bindings=_pinned_head(),
        now=lambda: _NOW,
    )
    session = _Session(
        _prepared(),
        checkpoint={"providers_unavailable_attempt": 10, "dependency_deferrals": 10},
    )

    with pytest.raises(DependencyRetriesExhausted) as raised:
        await executor.execute(session)  # type: ignore[arg-type]

    assert raised.value.kind == "dependency_unavailable"
    assert raised.value.component == "providers"


async def test_executor_keeps_unknown_failure_terminal() -> None:
    operation = SimpleNamespace(
        warm=Mock(),
        prepare_query_images=AsyncMock(return_value=[]),
        retrieve_result=AsyncMock(side_effect=RuntimeError("unknown")),
    )
    executor = RetrievalExecutor(
        telemetry=NOOP_TELEMETRY,
        operation=cast(Any, operation),
        timeout_seconds=30,
        bindings=_pinned_head(),
    )

    outcome = await executor.execute(_Session(_prepared()))  # type: ignore[arg-type]

    assert isinstance(outcome, Failed)
    assert outcome.error_kind == "retrieval_failed"


async def test_executor_defers_corpus_unavailability_with_bounded_backoff() -> None:
    from dlightrag.application.errors import CorpusUnavailableError

    operation = SimpleNamespace(
        warm=Mock(),
        prepare_query_images=AsyncMock(return_value=[]),
        retrieve_result=AsyncMock(side_effect=CorpusUnavailableError("offline")),
    )
    executor = RetrievalExecutor(
        telemetry=NOOP_TELEMETRY,
        operation=cast(Any, operation),
        timeout_seconds=30,
        bindings=_pinned_head(),
        now=lambda: _NOW,
    )

    outcome = await executor.execute(
        _Session(_prepared(), checkpoint={"corpus_unavailable_attempt": 4})  # type: ignore[arg-type]
    )

    assert isinstance(outcome, Deferred)
    assert outcome.checkpoint == {"corpus_unavailable_attempt": 5, "dependency_deferrals": 1}
    assert outcome.next_attempt_at == _NOW + datetime.timedelta(seconds=60)


async def test_durable_retrieval_persists_and_forwards_keywords_and_skip_planning() -> None:
    store = _Store()
    service = _service(store=store, coordinator=_Coordinator())

    await service.create(
        request=RetrieveRequest(
            query="Q4 margin",
            workspaces=("finance",),
            hl_keywords=("margin trends", "profitability"),
            ll_keywords=("NVDA", "Q4"),
            skip_planning=True,
        ),
        owner_id=_OWNER,
        idempotency_key="kw-run",
    )

    assert store.envelope is not None
    prepared = dict(store.envelope.payload)
    assert prepared["hl_keywords"] == ["margin trends", "profitability"]
    assert prepared["ll_keywords"] == ["NVDA", "Q4"]
    assert prepared["skip_planning"] is True
    validate_active_retrieval_input(prepared)

    parsed = RetrievalRunInput.from_prepared_input(prepared)
    assert parsed.hl_keywords == ("margin trends", "profitability")
    assert parsed.ll_keywords == ("NVDA", "Q4")
    assert parsed.skip_planning is True

    operation = _operation()
    outcome = await _executor_over(operation).execute(_Session(prepared))  # type: ignore[arg-type]
    assert isinstance(outcome, Succeeded)
    kwargs = operation.retrieve_result.await_args.kwargs
    assert kwargs["hl_keywords"] == ("margin trends", "profitability")
    assert kwargs["ll_keywords"] == ("NVDA", "Q4")
    assert kwargs["skip_planning"] is True
