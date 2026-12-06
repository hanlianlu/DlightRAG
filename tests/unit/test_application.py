# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Startup and shutdown contract of the local composition root."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any, cast

import pytest

from dlightrag.adapters.postgres.core._pool import pg_pool
from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
from dlightrag.adapters.postgres.web.web_conversations import PGWebConversationStore
from dlightrag.application import application as application_module
from dlightrag.application.access.control import (
    AllowAllAccessControl,
)
from dlightrag.application.answer.capabilities import AnswerCapabilityCoordinator
from dlightrag.application.answer.execution.input import (
    PinnedModelProfile,
    model_reasoning_settings,
    new_resource_identity,
    validate_active_answer_input,
)
from dlightrag.application.answer.model_runtime import AnswerModelRuntime
from dlightrag.application.answer.service import Answers
from dlightrag.application.application import (
    Application,
    ApplicationClosedError,
    _ApplicationComponents,
)
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.corpus_admin.service import CorpusAdmin
from dlightrag.application.errors import ApplicationUnavailableError, StorageSchemaError
from dlightrag.application.health import ApplicationHealth, SeedFailure
from dlightrag.application.memory.service import MemoryService
from dlightrag.application.policies.service import (
    RuntimePolicies,
)
from dlightrag.application.privacy import Privacy
from dlightrag.application.process_parts import ProcessHost, ProcessPart
from dlightrag.application.retrieval.execution import (
    PinnedRetrievalModel,
    validate_active_retrieval_input,
)
from dlightrag.application.retrieval.service import RetrievalService
from dlightrag.application.skills import identity_protection
from dlightrag.application.web_conversations.models import WebConversationSchemaError
from dlightrag.application.web_conversations.service import WebConversationService
from dlightrag.engine.ai.capacity import CONTEXT_POLICY_REVISION, ModelProfile
from dlightrag.engine.ai.fingerprints import (
    model_invocation_fingerprint,
)
from dlightrag.engine.ai.settings import CHAT_MODEL_SELECTORS
from dlightrag.engine.dependencies import ParserUnavailableError, ProviderUnavailableError
from dlightrag.engine.evidence.model import EVIDENCE_SCHEMA_REVISION
from dlightrag.engine.rag.workspace.pool import WorkspaceUnavailableError
from dlightrag.engine.rag.workspace.ports import CorpusSchemaError
from dlightrag.engine.rag.workspace.workspaces import normalize_workspace
from dlightrag.engine.runtime.coordinator import RunCoordinator
from dlightrag.engine.runtime.errors import (
    IncompatibleActiveRunError,
    RunSchemaError,
)
from tests.support.config_helpers import mutate_config
from tests.support.model_connections import StaticBindings
from tests.support.plans import fast_run_plan

_CLOSE_ORDER = [
    "close:corpora",
    "close:coordinator",
    "close:agent_execution",
    "close:listener",
    "close:web_conversations",
    "close:retrieval",
    "close:models",
    "close:pool",
    "close:lightrag_models",
    "close:embedding_clients",
]


@pytest.fixture(autouse=True)
async def _release_domain_pool():
    """Startup binds the process-wide domain pool; unbind it between tests."""
    yield
    await pg_pool.close()


class _Recorder:
    """One shared, ordered log of everything startup and shutdown did."""

    def __init__(self) -> None:
        self.events: list[str] = []

    def add(self, event: str) -> None:
        self.events.append(event)

    def started(self) -> list[str]:
        return [event for event in self.events if not event.startswith("close:")]

    def closed(self) -> list[str]:
        return [event for event in self.events if event.startswith("close:")]


class _Collaborator:
    """A collaborator that records its own lifecycle and can fail on demand."""

    def __init__(self, recorder: _Recorder, name: str) -> None:
        self._recorder = recorder
        self._name = name
        self.close_error: BaseException | None = None

    def _record(self, event: str) -> None:
        self._recorder.add(f"{self._name}:{event}")

    async def aclose(self) -> None:
        self._recorder.add(f"close:{self._name}")
        if self.close_error is not None:
            raise self.close_error


class _Capabilities(_Collaborator):
    def __init__(self, recorder: _Recorder) -> None:
        super().__init__(recorder, "capabilities")

    async def probe_rerank(self, bindings: object) -> None:
        # Overlaps the default workspace's warm-up, like the chat probe.
        pass

    async def probe_chat(self, bindings: object) -> None:
        # Overlaps the default workspace's warm-up, so where it lands among the
        # recorded events is not a contract; its own test pins the overlap.
        pass


class _Pool(_Collaborator):
    def __init__(self, recorder: _Recorder) -> None:
        super().__init__(recorder, "pool")
        self.acquire_error: Exception | None = None

    async def acquire(self, workspace_id: str) -> object:
        self._record(f"acquire:{workspace_id}")
        if self.acquire_error is not None:
            raise self.acquire_error
        return object()


class _RunStore(_Collaborator):
    def __init__(self, recorder: _Recorder) -> None:
        super().__init__(recorder, "run_store")
        self.initialize_error: Exception | None = None
        self.requirements: tuple[dict[str, Any], ...] = ()

    async def initialize(self, *, validate_only: bool = False) -> None:
        self._record(f"initialize:{validate_only}")
        if self.initialize_error is not None:
            raise self.initialize_error

    async def iter_active_run_requirements(self) -> AsyncIterator[dict[str, Any]]:
        self._record("iter_active_run_requirements")
        for requirement in self.requirements:
            yield requirement


class _WebStore(_Collaborator):
    def __init__(self, recorder: _Recorder) -> None:
        super().__init__(recorder, "web_store")
        self.initialize_error: Exception | None = None

    async def initialize(self, *, validate_only: bool = False) -> None:
        self._record(f"initialize:{validate_only}")
        if self.initialize_error is not None:
            raise self.initialize_error


class _MemoryStore(_Collaborator):
    def __init__(self, recorder: _Recorder) -> None:
        super().__init__(recorder, "memory_store")

    async def initialize(self) -> None:
        self._record("initialize")

    async def verify(self) -> None:
        self._record("verify")

    async def restate_fingerprints(self, rule: Any) -> None:
        self._record("restate_fingerprints")


class _CancellationListener:
    def __init__(self, recorder: _Recorder) -> None:
        self.recorder = recorder
        self.ready = asyncio.Event()
        self.ready_on_start = True

    async def start(self) -> None:
        self.recorder.add("listener:start")
        if self.ready_on_start:
            self.ready.set()

    def become_ready(self) -> None:
        self.recorder.add("listener:ready")
        self.ready.set()

    async def aclose(self) -> None:
        self.recorder.add("close:listener")


class _Coordinator(_Collaborator):
    def __init__(self, recorder: _Recorder) -> None:
        super().__init__(recorder, "coordinator")
        self.is_started = False
        self.start_error: Exception | None = None

    async def start(self) -> None:
        self._record("start")
        if self.start_error is not None:
            raise self.start_error
        self.is_started = True

    async def aclose(self) -> None:
        self.is_started = False
        await super().aclose()


class _WriterLock(_Collaborator):
    def __init__(self, recorder: _Recorder) -> None:
        super().__init__(recorder, "writer_lock")
        self.start_error: Exception | None = None

    async def start(self) -> None:
        self._record("start")
        if self.start_error is not None:
            raise self.start_error


class _RaceExecution(_Collaborator):
    def __init__(self, recorder: _Recorder) -> None:
        super().__init__(recorder, "agent_execution")
        self.closed = asyncio.Event()
        self.starts_after_close = 0

    async def start_process(self) -> None:
        if self.closed.is_set():
            self.starts_after_close += 1

    async def aclose(self) -> None:
        self._recorder.add("close:agent_execution")
        self.closed.set()
        await asyncio.sleep(0)


class _LiveProducerCoordinator(_Coordinator):
    def __init__(self, recorder: _Recorder, execution: _RaceExecution) -> None:
        super().__init__(recorder)
        self._execution = execution
        self._producer: asyncio.Task[None] | None = None

    async def start(self) -> None:
        await super().start()
        self._producer = asyncio.create_task(self._produce_after_adapter_close())

    async def _produce_after_adapter_close(self) -> None:
        await self._execution.closed.wait()
        if self.is_started:
            await self._execution.start_process()

    async def wait_for_producer(self) -> None:
        assert self._producer is not None
        await self._producer


class _Corpora(_Collaborator):
    def __init__(self, recorder: _Recorder) -> None:
        super().__init__(recorder, "corpora")
        self.initialize_error: Exception | None = None
        self.recovery_error: Exception | None = None

    async def initialize(self) -> None:
        self._record("initialize")
        if self.initialize_error is not None:
            raise self.initialize_error

    async def start_recovery(self) -> None:
        self._record("start_recovery")
        if self.recovery_error is not None:
            raise self.recovery_error

    def start_promotion_worker(self) -> None:
        self._record("start_promotion_worker")


class _Memory(_Collaborator):
    def __init__(self, recorder: _Recorder) -> None:
        super().__init__(recorder, "memory")

    async def purge_expired(self) -> int:
        self._record("purge_expired")
        return 0


class _Retrieval(_Collaborator):
    def __init__(self, recorder: _Recorder) -> None:
        super().__init__(recorder, "retrieval")


class _WebConversations(_Collaborator):
    def __init__(self, recorder: _Recorder) -> None:
        super().__init__(recorder, "web_conversations")

    async def start_retention(self) -> None:
        self._record("start_retention")


class _ModelConnections(_Collaborator):
    def __init__(self, recorder: _Recorder) -> None:
        super().__init__(recorder, "model_connections")

    async def start(self, *, validate_only: bool = False) -> None:
        self._record(f"start:{validate_only}")


class _ModelBindingsRegistry(_Collaborator):
    def __init__(self, recorder: _Recorder, head: StaticBindings | None = None) -> None:
        super().__init__(recorder, "model_bindings_registry")
        self._head = head

    def head(self) -> StaticBindings | None:
        return self._head

    async def start(self, *, validate_only: bool = False) -> None:
        self._record(f"start:{validate_only}")


class _ModelSeed(_Collaborator):
    def __init__(self, recorder: _Recorder, failures: tuple[SeedFailure, ...] = ()) -> None:
        super().__init__(recorder, "model_seed")
        self._failures = failures

    async def apply(self) -> tuple[SeedFailure, ...]:
        self._record("apply")
        return self._failures


class _Maintenance(_Collaborator):
    def __init__(self, recorder: _Recorder) -> None:
        super().__init__(recorder, "key_ring_maintenance")

    def start(self) -> None:
        self._record("start")


class _ProcessPart(_Collaborator):
    """A process part that records when it starts, stops and closes, and what it was told."""

    layers = ()

    def __init__(self, recorder: _Recorder, name: str = "process_part") -> None:
        super().__init__(recorder, name)
        self.name = name
        self.host: ProcessHost | None = None

    def start(self, host: ProcessHost) -> None:
        self.host = host
        self._record("start")

    async def stop(self) -> None:
        self._recorder.add(f"close:{self._name}:stop")

    async def close(self) -> None:
        self._recorder.add(f"close:{self._name}:close")


class _SessionMemoryPasses(_Collaborator):
    def __init__(self, recorder: _Recorder) -> None:
        super().__init__(recorder, "session_memory_passes")

    def start(self) -> None:
        self._record("start")


class _Parts:
    """The fakes behind one Application, addressable by the test that wired them."""

    def __init__(self) -> None:
        self.recorder = _Recorder()
        self.health = ApplicationHealth(readiness_probe=None)
        self.capabilities = _Capabilities(self.recorder)
        self.pool = _Pool(self.recorder)
        self.models = _Collaborator(self.recorder, "models")
        self.lightrag_models = _Collaborator(self.recorder, "lightrag_models")
        self.embedding_clients = _Collaborator(self.recorder, "embedding_clients")
        self.run_store = _RunStore(self.recorder)
        self.web_store = _WebStore(self.recorder)
        self.memory_store = _MemoryStore(self.recorder)
        self.agent_execution = _Collaborator(self.recorder, "agent_execution")
        self.coordinator = _Coordinator(self.recorder)
        self.cancellation_listener = _CancellationListener(self.recorder)
        self.corpora = _Corpora(self.recorder)
        self.retrieval = _Retrieval(self.recorder)
        self.runs = object()
        self.answers = object()
        self.policies = object()
        self.privacy = object()
        self.memory = _Memory(self.recorder)
        self.agent_accounts = object()
        self.goals = object()
        self.web_conversations = _WebConversations(self.recorder)
        self.key_ring_maintenance: _Maintenance | None = None
        self.writer_lock: _WriterLock | None = None
        self.model_connections: _ModelConnections | None = None
        self.model_bindings_registry: _ModelBindingsRegistry | None = None
        self.model_seed: _ModelSeed | None = None
        self.process_parts: tuple[ProcessPart, ...] = ()
        self.session_memory_passes: _SessionMemoryPasses | None = None

    def application(
        self,
        config: DlightragConfig,
        *,
        web_enabled: bool = True,
        recover_goal_rounds: Callable[[], Awaitable[None]] | None = None,
        look_schedules: Callable[[], Awaitable[None]] | None = None,
    ) -> Application:
        async def validate_active_runs() -> None:
            # Deliberately strict injected validator: Application propagates its failures.
            # Production composition's per-Answer isolation is exercised by the PG tests.
            async for requirement in self.run_store.iter_active_run_requirements():
                kind = requirement.get("run_kind")
                prepared = requirement.get("prepared_input")
                if not isinstance(prepared, Mapping):
                    raise IncompatibleActiveRunError("incompatible durable input schema")
                if kind == "answer":
                    validate_active_answer_input(prepared)
                elif kind == "retrieval":
                    validate_active_retrieval_input(prepared)
                else:
                    raise IncompatibleActiveRunError("incompatible durable input schema")

        return Application(
            config,
            _ApplicationComponents(
                health=self.health,
                capabilities=cast(AnswerCapabilityCoordinator, self.capabilities),
                pool=cast(Any, self.pool),
                models=cast(AnswerModelRuntime, self.models),
                lightrag_models=cast(Any, self.lightrag_models),
                embedding_clients=cast(Any, self.embedding_clients),
                run_store=cast(PGRunStore, self.run_store),
                web_store=cast(PGWebConversationStore, self.web_store),
                coordinator=cast(RunCoordinator, self.coordinator),
                cancellation_listener=cast(Any, self.cancellation_listener),
                validate_active_runs=validate_active_runs,
                corpora=cast(CorpusAdmin, self.corpora),
                access_control=AllowAllAccessControl(),
                policies=cast(RuntimePolicies, self.policies),
                privacy=cast(Privacy, self.privacy),
                retrieval=cast(RetrievalService, self.retrieval),
                runs=cast(Any, self.runs),
                answers=cast(Answers, self.answers),
                skill_protection=identity_protection(),
                memory=cast(MemoryService, self.memory),
                memory_store=cast(Any, self.memory_store),
                web_conversations=cast(WebConversationService, self.web_conversations),
                agent_accounts=cast(Any, self.agent_accounts),
                goals=cast(Any, self.goals),
                key_ring_maintenance=cast(Any, self.key_ring_maintenance),
                writer_lock=cast(Any, self.writer_lock),
                model_connections=cast(Any, self.model_connections),
                model_bindings_registry=cast(Any, self.model_bindings_registry),
                model_seed=cast(Any, self.model_seed),
                process_parts=cast(Any, self.process_parts),
                close_agent_execution=self.agent_execution.aclose,
                **(
                    {"recover_goal_rounds": recover_goal_rounds}
                    if recover_goal_rounds is not None
                    else {}
                ),
                **({"look_schedules": look_schedules} if look_schedules is not None else {}),
                **(
                    {
                        "start_session_memory_passes": self.session_memory_passes.start,
                        "close_session_memory_passes": self.session_memory_passes.aclose,
                    }
                    if self.session_memory_passes is not None
                    else {}
                ),
            ),
            web_enabled=web_enabled,
        )


def _requirement(*, run_kind: str = "answer", **overrides: Any) -> dict[str, Any]:
    """One active run pinned to exactly this deployment's policy and models."""
    bindings = StaticBindings()
    prepared = {
        "query": "why",
        "workspaces": ["default"],
        "context_policy_revision": CONTEXT_POLICY_REVISION,
        "evidence_schema_revision": EVIDENCE_SCHEMA_REVISION,
        "idempotency_fingerprint": "test-fingerprint",
        "resource_identity": new_resource_identity(),
        "pinned_models": [
            PinnedModelProfile(
                role=role,
                fingerprint=model_invocation_fingerprint(bindings.options(role)),
                profile=ModelProfile(context_window_tokens=200_000, max_output_tokens=32_000),
                reasoning_settings=model_reasoning_settings(bindings.options(role)),
            ).as_json()
            for role in CHAT_MODEL_SELECTORS
        ],
        "fast_run_plan": fast_run_plan().canonical_payload(),
        **overrides,
    }
    return {"run_kind": run_kind, "prepared_input": prepared}


def _retrieval_requirement(*, with_images: bool = False, **overrides: Any) -> dict[str, Any]:
    bindings = StaticBindings()
    roles = ("extract", "vlm") if with_images else ("extract",)
    prepared = {
        "query": "why",
        "workspaces": ["default"],
        "top_k": 40,
        "chunk_top_k": 20,
        "federated_rerank": False,
        "bm25_query": None,
        "filters": None,
        "query_images": (
            [{"type": "image_url", "image_url": {"url": "data:x"}}] if with_images else []
        ),
        "context_policy_revision": CONTEXT_POLICY_REVISION,
        "idempotency_fingerprint": "test-fingerprint",
        "pinned_models": [
            PinnedRetrievalModel(
                role=role,
                fingerprint=model_invocation_fingerprint(bindings.options(role)),
                profile=ModelProfile(context_window_tokens=200_000),
            ).as_json()
            for role in roles
        ],
        **overrides,
    }
    return {"run_kind": "retrieval", "prepared_input": prepared}


async def test_application_exposes_only_typed_services_and_closes_in_dependency_order(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    application = parts.application(test_config)

    await application.astart()

    assert parts.recorder.started() == [
        "run_store:initialize:False",
        "web_store:initialize:False",
        "memory_store:initialize",
        "memory_store:restate_fingerprints",
        "run_store:iter_active_run_requirements",
        "corpora:initialize",
        f"pool:acquire:{normalize_workspace(test_config.deployment.workspace)}",
        "corpora:start_promotion_worker",
        "listener:start",
        "coordinator:start",
        "web_conversations:start_retention",
        "memory:purge_expired",
    ]
    assert application.health.is_ready is True
    assert application.answers is parts.answers
    assert application.retrieval is parts.retrieval
    assert application.corpora is parts.corpora
    assert application.web_conversations is parts.web_conversations

    await application.aclose()

    assert parts.recorder.closed() == _CLOSE_ORDER
    assert application.health.is_closed is True


async def test_a_writer_holds_the_vector_rebuild_lock_from_before_any_store_opens_to_after_all_close(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.writer_lock = _WriterLock(parts.recorder)
    application = parts.application(test_config)

    await application.astart()
    await application.aclose()

    assert parts.recorder.events[0] == "writer_lock:start"
    assert parts.recorder.events[-1] == "close:writer_lock"
    assert parts.recorder.closed()[:-1] == _CLOSE_ORDER


async def test_a_writer_whose_lock_is_held_by_a_rebuild_does_not_start(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.writer_lock = _WriterLock(parts.recorder)
    parts.writer_lock.start_error = ApplicationUnavailableError("a rebuild holds the lock")
    application = parts.application(test_config)

    with pytest.raises(ApplicationUnavailableError, match="a rebuild holds the lock"):
        await application.astart()

    # Nothing else began, what was composed is closed, and the lock's own close runs last.
    assert parts.recorder.started() == ["writer_lock:start"]
    assert parts.recorder.events[-1] == "close:writer_lock"
    assert application.health.is_ready is False
    assert application.health.is_closed is True


async def test_startup_recovers_active_goal_rounds_after_the_conversations_exist(
    test_config: DlightragConfig,
) -> None:
    """The restart recovery runs in the startup sequence, not on the next human turn."""
    calls: list[str] = []
    parts = _Parts()

    async def recover_goal_rounds() -> None:
        calls.append("recover")
        parts.recorder.add("goal_recovery")

    application = parts.application(test_config, recover_goal_rounds=recover_goal_rounds)

    await application.astart()
    try:
        assert calls == ["recover"]
        # It needs the coordinator to admit the round and the Web conversations to hold it.
        ordered = parts.recorder.started()
        assert ordered.index("coordinator:start") < ordered.index("goal_recovery")
        assert ordered.index("web_conversations:start_retention") < ordered.index("goal_recovery")
        assert application.health.is_ready is True
    finally:
        await application.aclose()


async def test_startup_skips_goal_recovery_when_the_deployment_turns_it_off(
    test_config: DlightragConfig,
) -> None:
    """One process owns the startup scan; a second serving the same database opts out."""
    calls: list[str] = []

    async def recover_goal_rounds() -> None:
        calls.append("recover")

    mutate_config(test_config, "deployment.goal_recovery", False)
    parts = _Parts()
    application = parts.application(test_config, recover_goal_rounds=recover_goal_rounds)

    await application.astart()

    assert calls == []
    assert application.health.is_ready is True


async def test_a_failing_goal_recovery_never_costs_the_boot(
    test_config: DlightragConfig,
) -> None:
    async def recover_goal_rounds() -> None:
        raise RuntimeError("the store is down")

    parts = _Parts()
    application = parts.application(test_config, recover_goal_rounds=recover_goal_rounds)

    await application.astart()
    try:
        assert application.health.is_ready is True
    finally:
        await application.aclose()


async def test_the_recovery_process_rescans_goals_periodically_until_shutdown(
    test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A settlement task lost with its process is retried by the recovery process's sweep."""
    monkeypatch.setattr(application_module, "_GOAL_RECOVERY_INTERVAL_SECONDS", 0.01)
    calls: list[str] = []
    parts = _Parts()

    async def recover_goal_rounds() -> None:
        calls.append("recover")

    application = parts.application(test_config, recover_goal_rounds=recover_goal_rounds)
    await application.astart()
    try:
        deadline = asyncio.get_running_loop().time() + 2.0
        while len(calls) < 3 and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)
        assert len(calls) >= 3, "the startup scan plus at least two periodic sweeps"
    finally:
        await application.aclose()
    settled = len(calls)
    await asyncio.sleep(0.03)
    assert len(calls) == settled, "shutdown cancels the sweep"


async def test_a_failing_periodic_recovery_pass_never_ends_the_sweep(
    test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(application_module, "_GOAL_RECOVERY_INTERVAL_SECONDS", 0.01)
    calls: list[str] = []
    parts = _Parts()

    async def recover_goal_rounds() -> None:
        calls.append("recover")
        if len(calls) > 1:
            raise RuntimeError("the goal store is down")

    application = parts.application(test_config, recover_goal_rounds=recover_goal_rounds)
    await application.astart()
    try:
        deadline = asyncio.get_running_loop().time() + 2.0
        while len(calls) < 3 and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)
        assert len(calls) >= 3, "a failed sweep costs one pass, not the loop"
    finally:
        await application.aclose()


async def test_the_periodic_recovery_never_starts_where_recovery_is_disabled(
    test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(application_module, "_GOAL_RECOVERY_INTERVAL_SECONDS", 0.01)
    calls: list[str] = []
    parts = _Parts()

    async def recover_goal_rounds() -> None:
        calls.append("recover")

    mutate_config(test_config, "deployment.goal_recovery", False)
    application = parts.application(test_config, recover_goal_rounds=recover_goal_rounds)
    await application.astart()
    try:
        await asyncio.sleep(0.05)
        assert calls == []
    finally:
        await application.aclose()


async def _until(condition: Callable[[], bool], *, seconds: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + seconds
    while not condition() and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.01)


async def test_the_schedule_look_repeats_on_its_interval_until_shutdown(
    test_config: DlightragConfig,
) -> None:
    """Every process that hosts Web conversations looks for due Schedules, until it is closed."""
    calls: list[str] = []

    async def look() -> None:
        calls.append("look")

    mutate_config(test_config, "schedules.look_interval_seconds", 0.01)
    application = _Parts().application(test_config, look_schedules=look)
    await application.astart()
    try:
        await _until(lambda: len(calls) >= 3)
        assert len(calls) >= 3, "a look at startup and then one every interval"
    finally:
        await application.aclose()
    settled = len(calls)
    await asyncio.sleep(0.05)
    assert len(calls) == settled, "shutdown stops the look"


async def test_a_failing_schedule_look_costs_that_pass_and_not_the_loop(
    test_config: DlightragConfig,
) -> None:
    calls: list[str] = []

    async def look() -> None:
        calls.append("look")
        if len(calls) == 1:
            raise RuntimeError("the schedule store is down")

    mutate_config(test_config, "schedules.look_interval_seconds", 0.01)
    application = _Parts().application(test_config, look_schedules=look)
    await application.astart()
    try:
        await _until(lambda: len(calls) >= 3)
        assert len(calls) >= 3
        assert application.health.is_ready is True
    finally:
        await application.aclose()


@pytest.mark.parametrize("reason", ["the deployment turns it off", "no Web conversations"])
async def test_the_schedule_look_never_starts_where_a_fire_could_not_become_a_turn(
    test_config: DlightragConfig, reason: str
) -> None:
    calls: list[str] = []

    async def look() -> None:
        calls.append("look")

    mutate_config(test_config, "schedules.look_interval_seconds", 0.01)
    if reason == "the deployment turns it off":
        mutate_config(test_config, "deployment.schedules", False)
    application = _Parts().application(
        test_config, look_schedules=look, web_enabled=reason != "no Web conversations"
    )
    await application.astart()
    try:
        await asyncio.sleep(0.05)
        assert calls == []
    finally:
        await application.aclose()


async def test_key_ring_maintenance_runs_from_the_stores_start_to_the_applications_close(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.key_ring_maintenance = _Maintenance(parts.recorder)
    application = parts.application(test_config)

    await application.astart()

    # It needs the table the run stores create, and runs before anything starts claiming Runs.
    started = parts.recorder.started()
    assert (
        started.index("key_ring_maintenance:start")
        == started.index("memory_store:restate_fingerprints") + 1
    )
    assert started.index("key_ring_maintenance:start") < started.index("coordinator:start")

    await application.aclose()

    assert parts.recorder.closed()[0] == "close:key_ring_maintenance"


async def test_model_connections_start_before_anything_calls_a_model_and_before_the_key_ring_upkeep(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.model_connections = _ModelConnections(parts.recorder)
    parts.key_ring_maintenance = _Maintenance(parts.recorder)
    application = parts.application(test_config)

    await application.astart()

    # The registry reads them, and the upkeep re-seals their envelopes only once they exist.
    started = parts.recorder.started()
    assert started.index("model_connections:start:False") < started.index("memory_store:initialize")
    assert started.index("model_connections:start:False") < started.index(
        "key_ring_maintenance:start"
    )
    await application.aclose()


async def test_the_model_bindings_registry_starts_after_the_connections_it_reads_and_before_what_calls_a_model(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.model_connections = _ModelConnections(parts.recorder)
    parts.model_bindings_registry = _ModelBindingsRegistry(parts.recorder)
    application = parts.application(test_config)

    await application.astart()

    started = parts.recorder.started()
    registry = started.index("model_bindings_registry:start:False")
    assert started.index("model_connections:start:False") < registry
    # Memory's schema and the corpora need the embedding or a chat model.
    for consumer in (
        "memory_store:initialize",
        "corpora:initialize",
    ):
        assert registry < started.index(consumer)
    await application.aclose()
    assert "close:model_bindings_registry" in parts.recorder.closed()


async def test_the_first_start_seed_is_applied_once_the_registry_is_up_and_before_what_calls_a_model(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.model_bindings_registry = _ModelBindingsRegistry(parts.recorder)
    parts.model_seed = _ModelSeed(parts.recorder, (SeedFailure("chat", "live_check"),))
    application = parts.application(test_config)

    await application.astart()

    started = parts.recorder.started()
    seed = started.index("model_seed:apply")
    assert started.index("model_bindings_registry:start:False") < seed
    for consumer in (
        "memory_store:initialize",
        "corpora:initialize",
    ):
        assert seed < started.index(consumer)
    assert parts.health.models == {
        "state": "seed_failed",
        "failures": [{"where": "chat", "step": "live_check"}],
        "failure_count": 1,
    }
    await application.aclose()


async def test_a_process_part_runs_from_startup_and_ends_around_the_runs_it_serves(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    part = _ProcessPart(parts.recorder)
    parts.process_parts = (part,)
    application = parts.application(test_config)

    await application.astart()

    started = parts.recorder.started()
    assert started.count("process_part:start") == 1
    assert started.index("process_part:start") < started.index("coordinator:start")
    assert part.host is not None and part.host.web_enabled is True

    await application.aclose()

    closed = parts.recorder.closed()
    # Its background work stops before the Run coordinator does, and what a Run still draining may
    # ask for is let go once the coordinator and Agent execution have closed.
    assert closed.index("close:process_part:stop") < closed.index("close:coordinator")
    assert closed.index("close:agent_execution") < closed.index("close:process_part:close")
    assert closed.index("close:coordinator") < closed.index("close:process_part:close")


async def test_a_process_part_is_told_whether_this_process_serves_the_web_and_is_still_ended(
    test_config: DlightragConfig,
) -> None:
    "Whether a part runs its work is its own decision: the host says what this process serves."
    parts = _Parts()
    part = _ProcessPart(parts.recorder)
    parts.process_parts = (part,)
    application = parts.application(test_config, web_enabled=False)

    await application.astart()
    await application.aclose()

    assert part.host is not None and part.host.web_enabled is False
    assert {"close:process_part:stop", "close:process_part:close"} <= set(parts.recorder.closed())


async def test_process_parts_start_in_registry_order_and_end_in_reverse(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.process_parts = (
        _ProcessPart(parts.recorder, "first"),
        _ProcessPart(parts.recorder, "second"),
    )
    application = parts.application(test_config)

    await application.astart()
    await application.aclose()

    started = parts.recorder.started()
    assert started.index("first:start") < started.index("second:start")
    closed = parts.recorder.closed()
    assert closed.index("close:second:stop") < closed.index("close:first:stop")
    assert closed.index("close:second:close") < closed.index("close:first:close")


async def test_the_session_memory_sweep_starts_last_and_stops_before_the_runs_do(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.session_memory_passes = _SessionMemoryPasses(parts.recorder)
    application = parts.application(test_config)

    await application.astart()

    # Last of startup: the stores it reads are initialized and the Run coordinator is claiming.
    started = parts.recorder.started()
    assert started[-1] == "session_memory_passes:start"
    assert started.index("session_memory_passes:start") > started.index("coordinator:start")
    assert started.index("session_memory_passes:start") > started.index("memory_store:initialize")

    await application.aclose()

    # Closed before the coordinator that schedules passes and before the model runtime they use.
    closed = parts.recorder.closed()
    assert closed.index("close:session_memory_passes") < closed.index("close:coordinator")
    assert closed.index("close:session_memory_passes") < closed.index("close:models")
    assert closed.count("close:session_memory_passes") == 1


async def test_a_startup_that_fails_closes_a_sweep_that_never_started(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.session_memory_passes = _SessionMemoryPasses(parts.recorder)
    parts.run_store.initialize_error = RunSchemaError("the schema is wrong")
    application = parts.application(test_config)

    with pytest.raises(RunSchemaError):
        await application.astart()

    assert "session_memory_passes:start" not in parts.recorder.started()
    assert "close:session_memory_passes" in parts.recorder.closed()


async def test_close_stops_live_run_producer_before_execution_adapter(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    execution = _RaceExecution(parts.recorder)
    coordinator = _LiveProducerCoordinator(parts.recorder, execution)
    parts.agent_execution = execution
    parts.coordinator = coordinator
    application = parts.application(test_config)
    await application.astart()

    await application.aclose()
    await coordinator.wait_for_producer()

    assert execution.starts_after_close == 0
    assert parts.recorder.closed().index("close:coordinator") < parts.recorder.closed().index(
        "close:agent_execution"
    )


async def test_a_reader_validates_the_durable_schema_it_does_not_own(
    test_config: DlightragConfig,
) -> None:
    mutate_config(test_config, "deployment.service_role", "reader")
    parts = _Parts()

    await parts.application(test_config).astart()

    started = parts.recorder.started()
    assert "run_store:initialize:True" in started
    assert "web_store:initialize:True" in started
    # A reader only follows the schema a writer set up, and restates nothing in it.
    assert "memory_store:verify" in started
    assert "memory_store:initialize" not in started
    assert "memory_store:restate_fingerprints" not in started


async def test_a_non_web_process_does_not_start_conversation_retention(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    application = parts.application(test_config, web_enabled=False)

    await application.astart()

    assert "web_conversations:start_retention" not in parts.recorder.started()


@pytest.mark.parametrize(
    ("failure", "error", "expected"),
    [
        pytest.param("run_store", RunSchemaError("run schema missing"), None, id="run-schema"),
        pytest.param(
            "web_store", WebConversationSchemaError("web schema missing"), None, id="web-schema"
        ),
        pytest.param(
            "corpora",
            StorageSchemaError("corpus schema missing"),
            StorageSchemaError,
            id="corpus-schema",
        ),
        pytest.param(
            "workspace",
            CorpusSchemaError("workspace schema missing"),
            StorageSchemaError,
            id="workspace",
        ),
    ],
)
async def test_a_startup_schema_failure_closes_the_application(
    test_config: DlightragConfig, failure: str, error: Exception, expected: type | None
) -> None:
    parts = _Parts()
    match failure:
        case "run_store":
            parts.run_store.initialize_error = error
        case "web_store":
            parts.web_store.initialize_error = error
        case "corpora":
            parts.corpora.initialize_error = error
        case _:
            parts.pool.acquire_error = error
    application = parts.application(test_config)

    with pytest.raises(expected or type(error)):
        await application.astart()

    assert parts.recorder.closed() == _CLOSE_ORDER
    assert application.health.is_ready is False
    assert application.health.is_closed is True


async def test_cancelling_startup_closes_every_initialized_collaborator(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.model_bindings_registry = _ModelBindingsRegistry(parts.recorder, head=StaticBindings())
    application = parts.application(test_config)
    warm_started = asyncio.Event()
    chat_probe_cancelled = asyncio.Event()

    async def blocked_acquire(_workspace: str) -> Any:
        warm_started.set()
        await asyncio.Event().wait()

    async def pending_chat_probe(_bindings: object) -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            chat_probe_cancelled.set()
            raise

    parts.pool.acquire = blocked_acquire  # type: ignore[method-assign]
    parts.capabilities.probe_chat = pending_chat_probe  # type: ignore[method-assign]
    startup = asyncio.create_task(application.astart())
    await warm_started.wait()

    startup.cancel()
    with pytest.raises(asyncio.CancelledError):
        await startup

    assert chat_probe_cancelled.is_set()
    # The registry closes where the Application closes it: after the Retrieval service and before
    # the models whose Runs resolve through it.
    models_at = _CLOSE_ORDER.index("close:models")
    assert parts.recorder.closed() == [
        *_CLOSE_ORDER[:models_at],
        "close:model_bindings_registry",
        *_CLOSE_ORDER[models_at:],
    ]
    assert application.health.is_closed is True


async def test_active_runs_pinned_to_this_deployment_start_normally(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.run_store.requirements = (
        _requirement(),
        _retrieval_requirement(),
        _retrieval_requirement(with_images=True),
    )
    application = parts.application(test_config)

    await application.astart()

    assert application.health.is_ready is True


async def test_irrelevant_retrieval_capability_drift_does_not_block_startup(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.run_store.requirements = (
        _retrieval_requirement(
            capability_facts={"rerank_supports_vision": "obsolete-probe-value"},
        ),
    )

    await parts.application(test_config).astart()

    assert parts.health.is_ready is True


@pytest.mark.parametrize(
    ("override", "detail"),
    [
        pytest.param({"context_policy_revision": "stale"}, "context policy", id="policy"),
        pytest.param({"evidence_schema_revision": "stale"}, "Evidence in another", id="evidence"),
        pytest.param({"evidence_schema_revision": None}, "durable input schema", id="no-evidence"),
        pytest.param({"fast_run_plan": None}, "pinned a plan", id="no-plan"),
        pytest.param(
            {"fast_run_plan": {"schema_version": 2}}, "durable input schema", id="old-plan"
        ),
        pytest.param({"pinned_models": "not-an-array"}, "durable input schema", id="schema"),
        pytest.param({"pinned_models": []}, "durable input schema", id="roles"),
        # A Run mints its handles from its own identity; without it a resume could
        # not print the handles its history already names.
        pytest.param({"resource_identity": None}, "durable input schema", id="no-identity"),
        pytest.param(
            {"resource_identity": "A" * 64}, "durable input schema", id="malformed-identity"
        ),
        pytest.param({"resource_identity": "a" * 63}, "durable input schema", id="short-identity"),
    ],
)
async def test_an_injected_answer_validation_failure_closes_startup(
    test_config: DlightragConfig, override: dict[str, Any], detail: str
) -> None:
    parts = _Parts()
    parts.run_store.requirements = (_requirement(**override),)
    application = parts.application(test_config)

    with pytest.raises(IncompatibleActiveRunError, match=detail):
        await application.astart()

    assert parts.recorder.closed() == _CLOSE_ORDER


@pytest.mark.parametrize(
    ("override", "detail"),
    [
        pytest.param({"context_policy_revision": "stale"}, "context policy", id="policy"),
        pytest.param({"pinned_models": "not-an-array"}, "durable input schema", id="schema"),
        pytest.param({"pinned_models": []}, "durable input schema", id="roles"),
    ],
)
async def test_an_incompatible_active_retrieval_fails_startup(
    test_config: DlightragConfig, override: dict[str, Any], detail: str
) -> None:
    parts = _Parts()
    parts.run_store.requirements = (_retrieval_requirement(**override),)

    with pytest.raises(IncompatibleActiveRunError, match=detail):
        await parts.application(test_config).astart()

    assert parts.recorder.closed() == _CLOSE_ORDER


async def test_a_failed_default_workspace_degrades_instead_of_closing(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.pool.acquire_error = WorkspaceUnavailableError("workspace unavailable")
    application = parts.application(test_config)

    await application.astart()

    assert application.health.is_degraded is True
    assert application.health.is_closed is False
    assert application.health.warnings == ("Corpus storage unavailable",)
    assert application.health.is_ready is True
    # A degraded process still owns runs: the coordinator and Web retention start.
    started = parts.recorder.started()
    assert "coordinator:start" in started
    assert "web_conversations:start_retention" in started


@pytest.mark.parametrize(
    ("error", "warning"),
    [
        pytest.param(ProviderUnavailableError(), "Model providers unavailable", id="providers"),
        pytest.param(ParserUnavailableError(), "Document parser unavailable", id="parser"),
    ],
)
async def test_a_default_workspace_down_with_another_dependency_degrades_naming_it(
    test_config: DlightragConfig, error: Exception, warning: str
) -> None:
    """Building a workspace can reach more than corpus storage: its image probe asks
    the model provider. A transient outage of any dependency degrades startup and
    names that dependency; corpus storage itself stays healthy."""
    parts = _Parts()
    parts.pool.acquire_error = error
    application = parts.application(test_config)

    await application.astart()

    assert application.health.is_closed is False
    assert application.health.warnings == (warning,)
    assert application.health.components["corpus_storage"]["status"] == "healthy"
    assert application.health.is_ready is True
    assert "coordinator:start" in parts.recorder.started()


async def test_a_default_workspace_that_fails_for_good_closes_startup(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.pool.acquire_error = RuntimeError("embedding model is misconfigured")
    application = parts.application(test_config)

    with pytest.raises(RuntimeError, match="misconfigured"):
        await application.astart()

    assert application.health.is_closed is True


@pytest.mark.parametrize("warm_up", ["settles", "fails"])
async def test_the_head_probes_run_beside_the_default_workspace_warm_up(
    test_config: DlightragConfig, warm_up: str
) -> None:
    """The head's chat and rerank probes are still running while the workspace warms up, startup
    waits for them, and a failed warm-up leaves none running."""
    parts = _Parts()
    states = {"chat": "idle", "rerank": "idle"}
    started = {name: asyncio.Event() for name in states}
    released = asyncio.Event()
    seen: dict[str, str] = {}

    def probe(name: str) -> Callable[[object], Awaitable[None]]:
        async def run(_bindings: object) -> None:
            states[name] = "running"
            started[name].set()
            try:
                await released.wait()
            except asyncio.CancelledError:
                states[name] = "cancelled"
                raise
            states[name] = "finished"

        return run

    async def acquire(_workspace: str) -> object:
        await asyncio.gather(*(event.wait() for event in started.values()))
        seen.update(states)
        if warm_up == "fails":
            raise CorpusSchemaError("workspace schema missing")
        released.set()
        return object()

    parts.capabilities.probe_rerank = probe("rerank")  # type: ignore[method-assign]
    parts.capabilities.probe_chat = probe("chat")  # type: ignore[method-assign]
    parts.model_bindings_registry = _ModelBindingsRegistry(parts.recorder, head=StaticBindings())
    parts.pool.acquire = acquire  # type: ignore[method-assign]
    application = parts.application(test_config)
    tasks_before = asyncio.all_tasks()

    async with asyncio.timeout(5):
        if warm_up == "fails":
            with pytest.raises(StorageSchemaError):
                await application.astart()
        else:
            await application.astart()

    assert seen == {"chat": "running", "rerank": "running"}
    if warm_up == "fails":
        assert set(states.values()) == {"cancelled"}
        assert asyncio.all_tasks() <= tasks_before
    else:
        assert set(states.values()) == {"finished"}
        assert application.health.components["providers"]["status"] == "healthy"
        await application.aclose()


@pytest.mark.parametrize("failing_probe", ["probe_rerank", "probe_chat"])
async def test_a_failed_capability_probe_degrades_providers_without_failing_startup(
    test_config: DlightragConfig, failing_probe: str
) -> None:
    parts = _Parts()

    async def failed(*_bindings: object) -> None:
        raise RuntimeError("probe failed")

    setattr(parts.capabilities, failing_probe, failed)
    parts.model_bindings_registry = _ModelBindingsRegistry(parts.recorder, head=StaticBindings())
    application = parts.application(test_config)

    await application.astart()

    assert application.health.warnings == ("Model providers unavailable",)
    assert application.health.is_ready is True
    assert "coordinator:start" in parts.recorder.started()
    await application.aclose()


async def test_transient_startup_faults_warn_without_starting_the_run_coordinator(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.run_store.initialize_error = RuntimeError("database unavailable")
    parts.corpora.initialize_error = RuntimeError("registry unavailable")
    parts.corpora.recovery_error = RuntimeError("recovery unavailable")
    application = parts.application(test_config)

    await application.astart()

    assert application.health.is_degraded is True
    assert set(application.health.warnings) == {
        "Operational State unavailable",
        "Corpus storage unavailable",
    }
    started = parts.recorder.started()
    assert "run_store:iter_active_run_requirements" not in started
    assert "coordinator:start" not in started
    assert "web_conversations:start_retention" not in started


async def test_registry_failure_alone_degrades_liveness_not_readiness(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.corpora.initialize_error = RuntimeError("registry unavailable")
    application = parts.application(test_config)

    await application.astart()

    assert application.health.is_ready is True
    assert application.health.is_degraded is True
    assert application.health.warnings == ("Corpus storage unavailable",)
    assert parts.coordinator.is_started is True


async def test_a_coordinator_start_failure_degrades_the_application(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.coordinator.start_error = RuntimeError("scheduler unavailable")
    application = parts.application(test_config)

    await application.astart()

    assert application.health.is_degraded is True
    assert "Operational State unavailable" in application.health.warnings
    assert "Run coordinator unavailable" in application.health.warnings
    assert application.health.is_ready is False
    assert parts.coordinator.is_started is False


async def test_a_late_cancellation_listener_starts_the_coordinator_once_ready(
    test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Startup stops waiting for the listener; the coordinator does not stop with it."""
    monkeypatch.setattr(application_module, "_LISTENER_STARTUP_WAIT_SECONDS", 0.01)
    parts = _Parts()
    parts.cancellation_listener.ready_on_start = False
    application = parts.application(test_config)

    await application.astart()

    assert "coordinator:start" not in parts.recorder.started()
    assert application.health.is_ready is False
    assert application.health.warnings == (
        "Operational State unavailable",
        "Run cancellation listener unavailable",
    )

    parts.cancellation_listener.become_ready()
    async with asyncio.timeout(2):
        while not application.health.is_ready:
            await asyncio.sleep(0)

    # Claiming begins only behind the ready listener, then what startup skipped.
    assert parts.recorder.started()[-3:] == [
        "listener:ready",
        "coordinator:start",
        "web_conversations:start_retention",
    ]
    assert application.health.warnings == ()
    await application.aclose()


@pytest.mark.parametrize("ready_during_close", [False, True], ids=["never-ready", "ready-at-close"])
async def test_closing_while_the_listener_is_late_never_starts_the_coordinator(
    test_config: DlightragConfig, monkeypatch: pytest.MonkeyPatch, ready_during_close: bool
) -> None:
    monkeypatch.setattr(application_module, "_LISTENER_STARTUP_WAIT_SECONDS", 0.01)
    parts = _Parts()
    parts.cancellation_listener.ready_on_start = False
    application = parts.application(test_config)
    await application.astart()

    if ready_during_close:
        parts.cancellation_listener.become_ready()
    await application.aclose()

    assert "coordinator:start" not in parts.recorder.started()
    assert parts.recorder.closed() == _CLOSE_ORDER
    late_starts = [
        task
        for task in asyncio.all_tasks()
        if task.get_name() == application_module._LATE_COORDINATOR_START
    ]
    assert late_starts == []


async def test_config_is_read_only_application_state(test_config: DlightragConfig) -> None:
    application = _Parts().application(test_config)

    assert application.config is test_config
    with pytest.raises(AttributeError):
        application.config = test_config  # type: ignore[misc]


async def test_a_closed_application_refuses_services_but_stays_diagnosable(
    test_config: DlightragConfig,
) -> None:
    application = _Parts().application(test_config)
    await application.astart()

    await application.aclose()

    for name in ("answers", "retrieval", "corpora"):
        with pytest.raises(ApplicationClosedError) as closed:
            getattr(application, name)
        assert str(closed.value) == "Application is shutting down"
    assert application.config is test_config
    assert application.health.is_closed is True


async def test_closing_twice_closes_every_collaborator_once(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    application = parts.application(test_config)
    await application.astart()

    await application.aclose()
    await application.aclose()

    assert parts.recorder.closed() == _CLOSE_ORDER


async def test_concurrent_close_callers_join_the_same_cleanup(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    application = parts.application(test_config)
    await application.astart()
    close_started = asyncio.Event()
    release_close = asyncio.Event()

    async def blocking_corpora_close() -> None:
        parts.recorder.add("close:corpora")
        close_started.set()
        await release_close.wait()

    parts.corpora.aclose = blocking_corpora_close  # type: ignore[method-assign]
    first = asyncio.create_task(application.aclose())
    await close_started.wait()
    second = asyncio.create_task(application.aclose())
    await asyncio.sleep(0)

    assert second.done() is False

    release_close.set()
    await asyncio.gather(first, second)
    assert parts.recorder.closed() == _CLOSE_ORDER


async def test_an_ordinary_close_failure_never_aborts_later_cleanup(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.coordinator.close_error = RuntimeError("coordinator close failed")
    application = parts.application(test_config)
    await application.astart()

    await application.aclose()

    assert parts.recorder.closed() == _CLOSE_ORDER


async def test_close_defers_cancellation_until_every_collaborator_is_closed(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts()
    parts.corpora.close_error = asyncio.CancelledError()
    application = parts.application(test_config)
    await application.astart()

    with pytest.raises(asyncio.CancelledError):
        await application.aclose()

    assert parts.recorder.closed() == _CLOSE_ORDER


async def test_a_default_workspace_the_embedding_cannot_serve_degrades_and_names_the_rebuild(
    test_config: DlightragConfig, caplog: pytest.LogCaptureFixture
) -> None:
    """The process is up without the workspace, so Settings can show /health's
    ``embedding_mismatch`` and the rebuild hint; it does not exit."""
    from lightrag.exceptions import EmbeddingBaselineMismatchError

    from dlightrag._compose import _workspace_build_failure

    parts = _Parts()
    mismatch = EmbeddingBaselineMismatchError(
        workspace="default",
        mismatches=[
            {
                "target": "chunks",
                "recorded_model": "old",
                "recorded_dim": 8,
                "expected_model": "new",
                "expected_dim": 8,
            }
        ],
    )
    parts.pool.acquire_error = _workspace_build_failure(
        mismatch, workspace_id="default", health=parts.health
    )
    application = parts.application(test_config)

    with caplog.at_level("ERROR"):
        await application.astart()

    assert application.health.is_closed is False
    assert application.health.warnings == ("Corpus storage unavailable",)
    assert "dlightrag-rebuild-vdb" in caplog.text
    assert "coordinator:start" in parts.recorder.started()
    parts.health.set_model_bindings_head("ready", "sha256:abc")
    assert parts.health.models["state"] == "embedding_mismatch"
