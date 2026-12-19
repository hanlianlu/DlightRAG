# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The fakes behind one Application, addressable by the test that wired them."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any, cast

from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
from dlightrag.adapters.postgres.web.web_conversations import PGWebConversationStore
from dlightrag.application.access.control import AllowAllAccessControl
from dlightrag.application.answer.capabilities import AnswerCapabilityCoordinator
from dlightrag.application.answer.execution.input import validate_active_answer_input
from dlightrag.application.answer.model_runtime import AnswerModelRuntime
from dlightrag.application.answer.service import Answers
from dlightrag.application.application import Application, _ApplicationComponents
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.corpus_admin.service import CorpusAdmin
from dlightrag.application.health import ApplicationHealth, SeedFailure
from dlightrag.application.memory.service import MemoryService
from dlightrag.application.policies.service import RuntimePolicies
from dlightrag.application.privacy import Privacy
from dlightrag.application.process_parts import ProcessPart
from dlightrag.application.retrieval.execution import validate_active_retrieval_input
from dlightrag.application.retrieval.service import RetrievalService
from dlightrag.application.skills import identity_protection
from dlightrag.application.web_conversations.service import WebConversationService
from dlightrag.engine.runtime.coordinator import RunCoordinator
from dlightrag.engine.runtime.errors import IncompatibleActiveRunError
from tests.support.model_connections import StaticBindings


class Recorder:
    """One shared, ordered log of everything startup and shutdown did."""

    def __init__(self) -> None:
        self.events: list[str] = []

    def add(self, event: str) -> None:
        self.events.append(event)

    def started(self) -> list[str]:
        return [event for event in self.events if not event.startswith("close:")]

    def closed(self) -> list[str]:
        return [event for event in self.events if event.startswith("close:")]


class Collaborator:
    """A collaborator that records its own lifecycle and can fail on demand."""

    def __init__(self, recorder: Recorder, name: str) -> None:
        self._recorder = recorder
        self._name = name
        self.close_error: BaseException | None = None

    def _record(self, event: str) -> None:
        self._recorder.add(f"{self._name}:{event}")

    async def aclose(self) -> None:
        self._recorder.add(f"close:{self._name}")
        if self.close_error is not None:
            raise self.close_error


class _Capabilities(Collaborator):
    def __init__(self, recorder: Recorder) -> None:
        super().__init__(recorder, "capabilities")

    async def probe_rerank(self, bindings: object) -> None:
        # Overlaps the default workspace's warm-up, like the chat probe.
        pass

    async def probe_chat(self, bindings: object) -> None:
        # Overlaps the default workspace's warm-up, so where it lands among the
        # recorded events is not a contract; its own test pins the overlap.
        pass


class _Pool(Collaborator):
    def __init__(self, recorder: Recorder) -> None:
        super().__init__(recorder, "pool")
        self.acquire_error: Exception | None = None

    async def acquire(self, workspace_id: str) -> object:
        self._record(f"acquire:{workspace_id}")
        if self.acquire_error is not None:
            raise self.acquire_error
        return object()


class _RunStore(Collaborator):
    def __init__(self, recorder: Recorder) -> None:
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


class _WebStore(Collaborator):
    def __init__(self, recorder: Recorder) -> None:
        super().__init__(recorder, "web_store")
        self.initialize_error: Exception | None = None

    async def initialize(self, *, validate_only: bool = False) -> None:
        self._record(f"initialize:{validate_only}")
        if self.initialize_error is not None:
            raise self.initialize_error


class _MemoryStore(Collaborator):
    def __init__(self, recorder: Recorder) -> None:
        super().__init__(recorder, "memory_store")

    async def initialize(self) -> None:
        self._record("initialize")

    async def verify(self) -> None:
        self._record("verify")


class _CancellationListener:
    def __init__(self, recorder: Recorder) -> None:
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


class Coordinator(Collaborator):
    def __init__(self, recorder: Recorder) -> None:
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


class WriterLock(Collaborator):
    def __init__(self, recorder: Recorder) -> None:
        super().__init__(recorder, "writer_lock")
        self.start_error: Exception | None = None

    async def start(self) -> None:
        self._record("start")
        if self.start_error is not None:
            raise self.start_error


class _Corpora(Collaborator):
    def __init__(self, recorder: Recorder) -> None:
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


class _Memory(Collaborator):
    def __init__(self, recorder: Recorder) -> None:
        super().__init__(recorder, "memory")

    async def purge_expired(self) -> int:
        self._record("purge_expired")
        return 0


class _Retrieval(Collaborator):
    def __init__(self, recorder: Recorder) -> None:
        super().__init__(recorder, "retrieval")


class _WebConversations(Collaborator):
    def __init__(self, recorder: Recorder) -> None:
        super().__init__(recorder, "web_conversations")

    async def start_retention(self) -> None:
        self._record("start_retention")


class ModelConnections(Collaborator):
    def __init__(self, recorder: Recorder) -> None:
        super().__init__(recorder, "model_connections")

    async def start(self, *, validate_only: bool = False) -> None:
        self._record(f"start:{validate_only}")


class ModelBindingsRegistry(Collaborator):
    def __init__(self, recorder: Recorder, head: StaticBindings | None = None) -> None:
        super().__init__(recorder, "model_bindings_registry")
        self._head = head

    def head(self) -> StaticBindings | None:
        return self._head

    async def start(self, *, validate_only: bool = False) -> None:
        self._record(f"start:{validate_only}")


class ModelSeed(Collaborator):
    def __init__(self, recorder: Recorder, failures: tuple[SeedFailure, ...] = ()) -> None:
        super().__init__(recorder, "model_seed")
        self._failures = failures

    async def apply(self) -> tuple[SeedFailure, ...]:
        self._record("apply")
        return self._failures


class Maintenance(Collaborator):
    def __init__(self, recorder: Recorder) -> None:
        super().__init__(recorder, "key_ring_maintenance")

    def start(self) -> None:
        self._record("start")


class SessionMemoryPasses(Collaborator):
    def __init__(self, recorder: Recorder) -> None:
        super().__init__(recorder, "session_memory_passes")

    def start(self) -> None:
        self._record("start")


class ApplicationParts:
    """The fakes behind one Application, addressable by the test that wired them."""

    def __init__(self) -> None:
        self.recorder = Recorder()
        self.health = ApplicationHealth(readiness_probe=None)
        self.capabilities = _Capabilities(self.recorder)
        self.pool = _Pool(self.recorder)
        self.models = Collaborator(self.recorder, "models")
        self.lightrag_models = Collaborator(self.recorder, "lightrag_models")
        self.embedding_clients = Collaborator(self.recorder, "embedding_clients")
        self.run_store = _RunStore(self.recorder)
        self.web_store = _WebStore(self.recorder)
        self.memory_store = _MemoryStore(self.recorder)
        self.agent_execution = Collaborator(self.recorder, "agent_execution")
        self.coordinator = Coordinator(self.recorder)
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
        self.key_ring_maintenance: Maintenance | None = None
        self.writer_lock: WriterLock | None = None
        self.model_connections: ModelConnections | None = None
        self.model_bindings_registry: ModelBindingsRegistry | None = None
        self.model_seed: ModelSeed | None = None
        self.process_parts: tuple[ProcessPart, ...] = ()
        self.session_memory_passes: SessionMemoryPasses | None = None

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
