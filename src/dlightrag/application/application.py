# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Application lifecycle, capability accessors, and startup ordering."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol

from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.errors import ApplicationClosedError
from dlightrag.application.process_parts import ProcessHost
from dlightrag.application.provenance import RunAttestationCache
from dlightrag.application.skills import SkillProtection

if TYPE_CHECKING:
    from dlightrag.agent_modules.goals.goal_service import GoalService
    from dlightrag.application.access.control import AccessControl
    from dlightrag.application.agent_accounts import AgentAccounts
    from dlightrag.application.answer.capabilities import AnswerCapabilityCoordinator
    from dlightrag.application.answer.model_runtime import AnswerModelRuntime
    from dlightrag.application.answer.service import Answers
    from dlightrag.application.connections.service import Connections
    from dlightrag.application.corpus_admin.mutations import CorpusMutationService
    from dlightrag.application.corpus_admin.service import CorpusAdmin
    from dlightrag.application.health import ApplicationHealth, HealthComponentName
    from dlightrag.application.key_ring_maintenance import KeyRingMaintenance
    from dlightrag.application.live_browser.service import LiveBrowserService
    from dlightrag.application.memory.service import MemoryService
    from dlightrag.application.model_catalogue.service import ModelCatalogueAdmin
    from dlightrag.application.model_connections.publication import ModelBindingsAdmin
    from dlightrag.application.model_connections.registry import ModelBindingsRegistry
    from dlightrag.application.model_connections.seed import ModelSeed
    from dlightrag.application.model_connections.service import ModelConnections
    from dlightrag.application.notices.push import PushService
    from dlightrag.application.notices.service import Notices
    from dlightrag.application.notices.upkeep import NoticeUpkeep
    from dlightrag.application.policies.service import (
        RuntimePolicies,
    )
    from dlightrag.application.privacy import Privacy
    from dlightrag.application.process_parts import ProcessPart
    from dlightrag.application.retrieval.service import RetrievalService
    from dlightrag.application.runs import RunService
    from dlightrag.application.schedules.service import ScheduleService
    from dlightrag.application.web_conversations.service import WebConversationService
    from dlightrag.engine.dependencies import DependencyComponent

logger = logging.getLogger(__name__)

#: How long startup waits for the cancellation listener before it reports the
#: process not ready and leaves the Run coordinator to start once the listener is.
_LISTENER_STARTUP_WAIT_SECONDS = 30.0
_LATE_COORDINATOR_START = "Run coordinator start after a late cancellation listener"
#: How often the recovery process re-runs the goal scan. A settlement observer's task can be
#: lost with the process that owned it, so startup is not the only scan: the same durable-state
#: pass runs on this cadence, and CAS plus the pending-round row fence duplicate attempts.
_GOAL_RECOVERY_INTERVAL_SECONDS = 60.0
_GOAL_RECOVERY_TASK = "Goal recovery sweep"
_SCHEDULE_LOOK_TASK = "Schedule look"
_NOTICE_UPKEEP_TASK = "Notice upkeep"


def _noop_initialize_process(_config: DlightragConfig) -> None:
    return None


async def _noop_close_process() -> None:
    return None


def _noop_start_process() -> None:
    return None


class SandboxSweeperLifecycle(Protocol):
    """A periodic task this process starts and stops."""

    def start(self) -> None: ...

    async def aclose(self) -> None: ...


class WriterLockLifecycle(Protocol):
    """A writer's hold on the lock that keeps an offline vector rebuild from running beside it."""

    async def start(self) -> None: ...

    async def aclose(self) -> None: ...


class RunStoreLifecycle(Protocol):
    """The startup-only operational-store capability owned by Application."""

    async def initialize(self, *, validate_only: bool = False) -> None: ...


class AsyncClosable(Protocol):
    """A process collaborator closed asynchronously during Application shutdown."""

    async def aclose(self) -> None: ...


class WorkspacePoolLifecycle(Protocol):
    """The workspace pool lifecycle surface used by Application startup and shutdown."""

    async def acquire(self, workspace_id: str) -> Any: ...

    async def aclose(self) -> None: ...


class MemoryStoreLifecycle(Protocol):
    """The Memory store schema startup checks owned by Application."""

    async def initialize(self) -> None: ...

    async def verify(self) -> None: ...


class RunCoordinatorLifecycle(Protocol):
    """The Run coordinator lifecycle controls owned by Application."""

    async def start(self) -> None: ...

    def accept_only(self) -> None: ...

    async def aclose(self) -> None: ...


class CancellationListenerLifecycle(Protocol):
    """The Run cancellation listener lifecycle controls owned by Application."""

    @property
    def ready(self) -> asyncio.Event: ...

    async def start(self) -> None: ...

    async def aclose(self) -> None: ...


@dataclass(frozen=True, slots=True)
class ApplicationComponents:
    """Every injected collaborator one Application owns before startup."""

    health: ApplicationHealth
    capabilities: AnswerCapabilityCoordinator
    pool: WorkspacePoolLifecycle
    models: AnswerModelRuntime
    #: The model functions every workspace's LightRAG is handed, and the clients behind them.
    lightrag_models: AsyncClosable
    #: The embedding clients LightRAG's workspaces and Memory lease; closed after both.
    embedding_clients: AsyncClosable
    run_store: RunStoreLifecycle
    web_store: RunStoreLifecycle
    coordinator: RunCoordinatorLifecycle
    cancellation_listener: CancellationListenerLifecycle
    validate_active_runs: Callable[[], Awaitable[None]]
    corpora: CorpusAdmin
    access_control: AccessControl
    policies: RuntimePolicies
    privacy: Privacy
    retrieval: RetrievalService
    runs: RunService
    answers: Answers
    memory: MemoryService
    memory_store: MemoryStoreLifecycle
    web_conversations: WebConversationService
    agent_accounts: AgentAccounts
    #: The Session goal's durable service; the harness projects it to clients without reading
    #: round Run rows. Every components value must inject it: goal continuation is product state,
    #: not an optional integration.
    goals: GoalService
    #: The live preview of a Run's leased browser; None only where none was composed.
    live_browser: LiveBrowserService | None = None
    #: A writer's shared hold on the vector-rebuild lock, taken before it writes anything and
    #: released last (ADR 0127); None in a reader process, which writes no vectors.
    writer_lock: WriterLockLifecycle | None = None
    connections: Connections | None = None
    #: A writer's re-sealing of every envelope under a retired key ring key; None in a reader process.
    key_ring_maintenance: KeyRingMaintenance | None = None
    #: The periodic kill of Agent sandboxes whose Run no longer holds one (ADR 0122); None where
    #: execution is disabled and in a reader process.
    sandbox_sweeper: SandboxSweeperLifecycle | None = None
    #: What the capabilities that left the shared files do with this process (ADR 0001): started
    #: with it in registry order, stopped before the Run coordinator and closed after Agent
    #: execution, each in the reverse order.
    process_parts: tuple[ProcessPart, ...] = ()
    model_catalogue: ModelCatalogueAdmin | None = None
    model_connections: ModelConnections | None = None
    #: What an administrator does with the Model Bindings, and the process's reading of them.
    model_bindings: ModelBindingsAdmin | None = None
    model_bindings_registry: ModelBindingsRegistry | None = None
    #: The first-start seed a writer applies when it finds no Model Bindings head.
    model_seed: ModelSeed | None = None
    corpus_mutations: CorpusMutationService | None = None
    initialize_process: Callable[[DlightragConfig], None] = _noop_initialize_process
    close_agent_execution: Callable[[], Awaitable[None]] = _noop_close_process
    start_session_memory_passes: Callable[[], None] = _noop_start_process
    #: Take up the active goals the database holds when this process starts (ADR 0007). Composed
    #: by :mod:`dlightrag._compose`; a components value built without one starts no round.
    recover_goal_rounds: Callable[[], Awaitable[None]] = _noop_close_process
    #: One look for due Schedules (ADR 0007), repeated by the process that hosts Web conversations
    #: while ``deployment.schedules`` is on; a components value built without one starts no look.
    look_schedules: Callable[[], Awaitable[None]] = _noop_close_process
    #: Ends the check commands the look started and that are still running, as the process stops.
    stop_schedule_checks: Callable[[], Awaitable[None]] = _noop_close_process
    #: The owner-facing Schedule service; None only where none was composed.
    schedules: ScheduleService | None = None
    #: What needs an owner or an administrator (ADR 0042); None only where none was composed.
    notices: Notices | None = None
    #: Web Push key management, subscriptions, and delivery (ADR 0042 §5).
    push: PushService | None = None
    #: A writer's reconciliation of every producer's Notices from durable state, and the sweep of
    #: what retention no longer keeps; None in a reader process and where none was composed.
    notice_upkeep: NoticeUpkeep | None = None
    close_session_memory_passes: Callable[[], Awaitable[None]] = _noop_close_process
    close_process: Callable[[], Awaitable[None]] = _noop_close_process
    #: The reader content gate, composed by :mod:`dlightrag._compose`. A components value
    #: built without one — a unit test's — must supply its own; the property refuses rather
    #: than falling back to an unprotected gate, because a deployment that forgot to compose
    #: one would otherwise hand readers protected text and say nothing.
    skill_protection: SkillProtection | None = None


class Application:
    """This process's services, their startup order, and their shutdown order."""

    def __init__(
        self,
        config: DlightragConfig,
        components: ApplicationComponents,
        *,
        web_enabled: bool = False,
    ) -> None:
        self._config = config
        self._components = components
        self._web_enabled = web_enabled
        self._runs_ready = True
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None
        self._memory_janitor: asyncio.Task[None] | None = None
        self._goal_recovery_task: asyncio.Task[None] | None = None
        self._schedule_look_task: asyncio.Task[None] | None = None
        self._notice_upkeep_task: asyncio.Task[None] | None = None
        self._push_delivery_task: asyncio.Task[None] | None = None
        self._skill_protection_warmup: asyncio.Task[None] | None = None
        self._late_coordinator_start: asyncio.Task[None] | None = None
        self._attestation_cache = RunAttestationCache()

    @property
    def config(self) -> DlightragConfig:
        """The one configuration this process was composed from."""
        return self._config

    @property
    def health(self) -> ApplicationHealth:
        """Process health, readable after close so shutdown stays diagnosable."""
        return self._components.health

    @property
    def answers(self) -> Answers:
        return self._open().answers

    @property
    def skill_protection(self) -> SkillProtection:
        """The process's content fingerprints of the protected Skill documents.

        Every reader-facing surface asks this one object whether a passage is a Skill
        author's own text; the model's own transcript never does (ADR 0046).
        """
        protection = self._open().skill_protection
        if protection is None:
            raise RuntimeError("Reader content protection is not composed")
        return protection

    @property
    def runs(self) -> RunService:
        """The common owner-scoped durable lifecycle service."""
        return self._open().runs

    @property
    def attestation_cache(self) -> RunAttestationCache:
        """Bounded process-local cache for settled Runs' Artifact attestations."""
        return self._attestation_cache

    @property
    def live_browser(self) -> LiveBrowserService:
        """The live preview of a Run's browser, wherever the deployment composes one."""
        service = self._open().live_browser
        if service is None:
            raise RuntimeError("The live browser preview is unavailable")
        return service

    @property
    def connections(self) -> Connections:
        service = self._open().connections
        if service is None:
            raise RuntimeError("Personal Connections are unavailable")
        return service

    @property
    def memory(self) -> MemoryService:
        return self._open().memory

    @property
    def agent_accounts(self) -> AgentAccounts:
        """An owner's Agent Accounts in Settings: their list, the switch for new sign-ups, and
        removal."""
        return self._open().agent_accounts

    @property
    def retrieval(self) -> RetrievalService:
        return self._open().retrieval

    @property
    def model_catalogue(self) -> ModelCatalogueAdmin:
        from dlightrag.application.model_catalogue.service import ModelCatalogueUnavailableError

        catalogue = self._open().model_catalogue
        if catalogue is None:
            raise ModelCatalogueUnavailableError("runtime model catalogue is unavailable")
        return catalogue

    @property
    def model_connections(self) -> ModelConnections:
        """The deployment's Model Connections: where models are called and with what key."""
        service = self._open().model_connections
        if service is None:
            raise RuntimeError("Model Connections are unavailable")
        return service

    @property
    def model_bindings(self) -> ModelBindingsAdmin:
        """The deployment's Model Bindings: which Connection's model each role calls."""
        service = self._open().model_bindings
        if service is None:
            raise RuntimeError("Model Bindings are unavailable")
        return service

    @asynccontextmanager
    async def accepting(self) -> AsyncGenerator[WebConversationService]:
        """The browser conversations in a process that serves nothing, an operator's script: a turn is accepted into the store
        the deployment shares, and the deployment's own worker runs it."""
        components = self._open()
        components.coordinator.accept_only()
        async with self._model_configuration():
            yield components.web_conversations

    @asynccontextmanager
    async def _model_configuration(self) -> AsyncGenerator[None]:
        "The stored model configuration read by a process that serves nothing: only that is started, and closed again."
        components = self._open()
        catalogue, connections = components.model_catalogue, components.model_connections
        registry = components.model_bindings_registry
        if catalogue is None or connections is None or registry is None:
            raise RuntimeError("Model configuration is unavailable")
        try:
            await catalogue.start()
            await connections.start()
            await registry.start()
            yield
        finally:
            try:
                await registry.aclose()
            finally:
                await catalogue.aclose()

    @property
    def corpora(self) -> CorpusAdmin:
        return self._open().corpora

    @property
    def access_control(self) -> AccessControl:
        """Who may do what to which workspace, over this deployment's catalog."""
        return self._open().access_control

    @property
    def policies(self) -> RuntimePolicies:
        """The settings an administrator changes while the deployment runs, read per request."""
        return self._open().policies

    @property
    def privacy(self) -> Privacy:
        """An owner's Conversation Contribution in Settings: whether their conversations may be
        used to evaluate and train models, and since when."""
        return self._open().privacy

    @property
    def corpus_mutations(self) -> CorpusMutationService:
        """The sole product acceptance surface for corpus writes."""
        service = self._open().corpus_mutations
        if service is None:
            raise RuntimeError("Corpus Mutation acceptance is unavailable")
        return service

    @property
    def web_conversations(self) -> WebConversationService:
        """The browser conversation service, guarded by Application lifetime."""
        return self._open().web_conversations

    @property
    def goals(self) -> GoalService:
        """The Session goal service: the durable phase a round continues under."""
        return self._open().goals

    @property
    def schedules(self) -> ScheduleService:
        """An owner's Schedules: the records of work the clock starts."""
        service = self._open().schedules
        if service is None:
            raise RuntimeError("Schedules are unavailable")
        return service

    @property
    def notices(self) -> Notices:
        """What needs a person: the Notices a reader sees, and the sink their producers raise to."""
        service = self._open().notices
        if service is None:
            raise RuntimeError("Notices are unavailable")
        return service

    @property
    def push(self) -> PushService:
        """Web Push VAPID key, subscriptions, and delivery (ADR 0042 §5)."""
        service = self._open().push
        if service is None:
            raise RuntimeError("Web Push is unavailable")
        return service

    def _open(self) -> ApplicationComponents:
        if self._closed:
            raise ApplicationClosedError()
        return self._components

    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------

    async def astart(self) -> None:
        """Run the startup sequence in dependency order.

        A schema or accepted-run incompatibility needs operator action, so it
        closes what startup already began and propagates. A transient registry,
        store, recovery, or default-workspace fault only degrades the process.
        """
        components = self._components
        from dlightrag.engine.agent.run.execution_settings import validate_agent_execution

        validate_agent_execution(
            execution_environment=self._config.answer.agent.execution_environment,
            workspace_root=self._config.answer.agent.workspace_root,
            working_dir=self._config.deployment.working_dir,
        )
        components.initialize_process(self._config)
        try:
            # First, before any store is opened: a rebuild that holds the lock ends this start.
            if components.writer_lock is not None:
                await components.writer_lock.start()
            catalogue_ready = await self._initialize_model_catalogue()
            await self._start_model_bindings()
            await self._initialize_run_stores()
            if components.connections is not None:
                await components.connections.start(validate_only=self._config.is_reader)
            if components.notices is not None:
                await components.notices.start(validate_only=self._config.is_reader)
            if components.push is not None and not self._config.is_reader:
                await components.push.ensure_vapid_key()
            if components.key_ring_maintenance is not None:
                components.key_ring_maintenance.start()
            if components.sandbox_sweeper is not None:
                components.sandbox_sweeper.start()
            self._start_process_parts()
            await self._validate_active_runs()
            corpora_ready = await self._initialize_corpora()
            # Vision probes run once at startup, not from health endpoints. A
            # provider interruption degrades capability health without taking
            # down durable Run admission. The head's models, chat and rerank, are
            # the ones to probe, and they overlap the default workspace's warm-up;
            # a deployment with none has nothing to ask yet, and a head published
            # later is probed when something first needs its capability.
            capabilities = components.capabilities
            registry = components.model_bindings_registry
            head = registry.head() if registry is not None else None
            probes = [
                asyncio.create_task(self._probe_providers(partial(probe, head)))
                for probe in (capabilities.probe_chat, capabilities.probe_rerank)
                if head is not None
            ]
            try:
                degraded = await self._warm_default_workspace()
            except BaseException:
                for probe in probes:
                    probe.cancel()
                await asyncio.gather(*probes, return_exceptions=True)
                raise
            if probes and all(await asyncio.gather(*probes)):
                components.health.mark_component_healthy("providers")
            self._start_promotion_worker()
            await self._start_run_coordinator()
            await self._initialize_web_conversations()
            await self._recover_goal_rounds()
            self._start_goal_recovery()
            self._start_schedule_look()
            await self._start_memory_janitor()
            self._start_notice_upkeep()
            self._start_push_delivery()
            self._start_skill_protection_warmup()
            # Last, once the stores it reads are initialized: the sweep for Sessions whose pass a
            # restart or a failed model call lost. A store that is not ready only costs it a look.
            components.start_session_memory_passes()
        except BaseException:
            try:
                await self.aclose()
            except BaseException:
                logger.warning("Application cleanup failed during startup", exc_info=True)
            raise
        if degraded == "corpus_storage" or not corpora_ready:
            components.health.mark_component_degraded("corpus_storage")
        else:
            components.health.mark_component_healthy("corpus_storage")
        if degraded is not None:
            components.health.mark_component_degraded(degraded)
            logger.error(
                "DlightRAG started with the default workspace unavailable: %s is unavailable",
                degraded,
            )
        if not catalogue_ready:
            components.health.mark_component_degraded("providers")
        if self._runs_ready:
            components.health.mark_ready()
        else:
            components.health.mark_not_ready()

    def _start_process_parts(self) -> None:
        """Start what the process parts run in the background; each decides, from the host, whether
        this process is the one that runs it."""
        components = self._components
        host = ProcessHost(
            web_enabled=self._web_enabled,
            models=components.models,
            bindings=components.model_bindings_registry,
            schedules=components.schedules,
        )
        for part in components.process_parts:
            part.start(host)

    async def _initialize_model_catalogue(self) -> bool:
        """Synchronize the runtime overlay before resolving any model profile."""
        catalogue = self._components.model_catalogue
        if catalogue is None:
            return True
        from dlightrag.application.model_catalogue.service import (
            ModelCatalogueSchemaError,
            ModelCatalogueValidationError,
        )

        try:
            await catalogue.start(validate_only=self._config.is_reader)
        except ModelCatalogueSchemaError, ModelCatalogueValidationError:
            raise
        except Exception as exc:  # noqa: BLE001 - serve degraded
            self._components.health.mark_component_degraded("providers")
            logger.warning(
                "Runtime model catalogue initialization failed",
                extra={"error_type": type(exc).__name__},
            )
            return False
        return True

    async def _start_model_bindings(self) -> None:
        """Start the Model Bindings registry, and apply the first-start seed, before anything that
        calls a model: the capability profiles, Memory's schema and the corpora (ADR 0127). The
        catalogue it is checked against is already synchronized."""
        components = self._components
        validate_only = self._config.is_reader
        if components.model_connections is not None:
            await components.model_connections.start(validate_only=validate_only)
        if components.model_bindings_registry is not None:
            await components.model_bindings_registry.start(validate_only=validate_only)
            if components.model_seed is not None:
                components.health.set_model_seed_failures(await components.model_seed.apply())

    async def _probe_providers(self, probe: Callable[[], Awaitable[None]]) -> bool:
        """Run one startup capability probe; a failure degrades providers, never startup."""
        try:
            await probe()
        except Exception as exc:  # noqa: BLE001 - a failed probe only marks providers degraded
            self._components.health.mark_component_degraded("providers")
            logger.warning(
                "Startup model capability probe failed",
                extra={"error_type": type(exc).__name__},
            )
            return False
        return True

    async def _initialize_run_stores(self) -> None:
        """Migrate the durable operational schema, or validate it on a reader.

        Durable runs are startup state, not first-request state: a process whose
        run schema is absent must fail before readiness rather than accept runs
        it cannot durably record. The Web conversation link table is part of the
        same schema because run retention cascades turns through it, so every
        process that owns runs also establishes that table.
        """
        from dlightrag.engine.runtime.errors import RunSchemaError

        from .web_conversations.models import WebConversationSchemaError

        components = self._components
        validate_only = self._config.is_reader
        try:
            await components.run_store.initialize(validate_only=validate_only)
            await components.web_store.initialize(validate_only=validate_only)
            if validate_only:
                await components.memory_store.verify()
            else:
                await components.memory_store.initialize()
        except RunSchemaError, WebConversationSchemaError:
            raise
        except Exception as exc:  # noqa: BLE001 - the process serves, degraded, without Run state
            self._runs_ready = False
            components.health.mark_component_degraded("operational_state")
            logger.warning(
                "Run store initialization failed",
                extra={"error_type": type(exc).__name__},
            )
        else:
            components.health.mark_component_healthy("operational_state")

    async def _validate_active_runs(self) -> None:
        """Run the composed operation-owner compatibility checks in startup order."""
        if self._runs_ready:
            await self._components.validate_active_runs()

    async def _initialize_corpora(self) -> bool:
        from .errors import StorageSchemaError

        try:
            await self._components.corpora.initialize()
        except StorageSchemaError:
            raise
        except Exception as exc:  # noqa: BLE001 - the process serves, degraded, without corpora
            self._components.health.mark_component_degraded("corpus_storage")
            logger.warning(
                "Workspace registry initialization failed",
                extra={"error_type": type(exc).__name__},
            )
            return False
        return True

    async def _warm_default_workspace(self) -> DependencyComponent | None:
        """Warm the default workspace; return the dependency whose outage degrades startup.

        Building a workspace reaches corpus storage and, when it probes image
        embedding, the model provider: a transient outage of either is no reason
        to refuse to start, while any other failure is. Neither is a workspace whose
        vectors are not in the embedding it is served with: a rebuild is the remedy,
        and Settings must be up to show it, so that degrades corpus storage too.
        """
        from dlightrag.engine.dependencies import classify_transient_dependency
        from dlightrag.engine.rag.workspace.ports import CorpusSchemaError

        from .errors import CorpusEmbeddingMismatchError, StorageSchemaError

        workspace = self._config.deployment.workspace_id
        try:
            await self._components.pool.acquire(workspace)
        except CorpusSchemaError as exc:
            raise StorageSchemaError(str(exc)) from exc
        except CorpusEmbeddingMismatchError as exc:
            # The process stays up without the workspace, as for any other: /health names the
            # state, and an administrator in Settings can see it and rebuild.
            logger.error("The default workspace is not served: %s", exc)
            return "corpus_storage"
        except Exception as exc:
            component = classify_transient_dependency(exc)
            if component is None:
                raise
            logger.warning(
                "Failed to warm the default workspace",
                extra={
                    "workspace": workspace,
                    "error_type": type(exc).__name__,
                    "component": component,
                },
            )
            return component
        self._components.health.mark_component_healthy("corpus_storage")
        logger.info("Warmed up default workspace service '%s'", workspace)
        return None

    def _start_promotion_worker(self) -> None:
        """Start the background hot-workspace promotion worker (writers only)."""
        try:
            self._components.corpora.start_promotion_worker()
        except Exception as exc:  # noqa: BLE001 - serve degraded
            self._components.health.mark_component_degraded("corpus_storage")
            logger.warning(
                "Promotion worker failed to start",
                extra={"error_type": type(exc).__name__},
            )

    async def _start_run_coordinator(self) -> None:
        """Begin executing accepted runs once startup validated their schema.

        The cancellation listener's initial LISTEN and locally leased rescan
        must succeed before the coordinator claims work. A listener still
        retrying after the startup wait keeps readiness false and never permits
        heartbeat-only claiming; the coordinator starts, and readiness returns,
        in the background once the listener is ready.
        """
        if not self._runs_ready:
            return
        listener = self._components.cancellation_listener
        try:
            await listener.start()
        except Exception as exc:  # noqa: BLE001 - no listener degrades Runs, not the start
            self._degrade_runs("cancellation_listener")
            logger.warning(
                "Run cancellation listener failed to start",
                extra={"error_type": type(exc).__name__},
            )
            return
        try:
            await asyncio.wait_for(listener.ready.wait(), timeout=_LISTENER_STARTUP_WAIT_SECONDS)
        except TimeoutError:
            self._degrade_runs("cancellation_listener")
            logger.warning(
                "Run cancellation listener is not ready; the Run coordinator starts once it is"
            )
            self._late_coordinator_start = asyncio.create_task(
                self._start_run_coordinator_once_listener_ready(),
                name=_LATE_COORDINATOR_START,
            )
            return
        await self._start_coordinator()

    async def _start_run_coordinator_once_listener_ready(self) -> None:
        """Finish the Run startup a slow cancellation listener outlasted."""
        await self._components.cancellation_listener.ready.wait()
        if self._closed or not await self._start_coordinator():
            return
        self._runs_ready = True
        await self._initialize_web_conversations()
        await self._recover_goal_rounds()
        self._start_goal_recovery()
        self._start_schedule_look()
        self._components.health.mark_ready()
        logger.info("Run cancellation listener is ready; the Run coordinator started")

    async def _start_coordinator(self) -> bool:
        """Start claiming work behind a ready cancellation listener."""
        self._components.health.mark_component_healthy("cancellation_listener")
        try:
            await self._components.coordinator.start()
        except Exception as exc:  # noqa: BLE001 - no coordinator degrades Runs, not the start
            self._degrade_runs("run_coordinator")
            logger.warning(
                "Run coordinator failed to start",
                extra={"error_type": type(exc).__name__},
            )
            return False
        self._components.health.mark_component_healthy("run_coordinator")
        return True

    def _degrade_runs(self, component: HealthComponentName) -> None:
        self._runs_ready = False
        self._components.health.mark_component_degraded(component)
        self._components.health.mark_component_degraded("operational_state")

    async def _stop_late_coordinator_start(self) -> None:
        task = self._late_coordinator_start
        self._late_coordinator_start = None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return

    async def _recover_goal_rounds(self) -> None:
        """Take up the goals a previous process left active (ADR 0007).

        Runs after the coordinator exists, so a round the driver starts has something to admit it,
        and after the Web conversations are initialized, so the round can become their next turn.
        Only a process whose deployment setting asks for it runs the startup scan; the durable row
        and its compare-and-set fence the rest, so a second process cannot duplicate a round. A
        failure here costs the continuation, never the boot: the goal stays readable and the next
        settlement or human turn continues it.
        """
        if not self._config.deployment.goal_recovery:
            return
        if not self._runs_ready:
            return
        try:
            await self._components.recover_goal_rounds()
        except Exception:
            logger.warning("Goal rounds could not be recovered at startup", exc_info=True)

    def _start_goal_recovery(self) -> None:
        """Start the periodic goal scan in the one process that owns startup recovery.

        Only a process whose ``deployment.goal_recovery`` is true scans; the scan itself reuses
        the startup pass and CAS + the pending-round row fence a second process's attempts. A
        components value built without a recovery callback (a unit test's) has nothing to repeat,
        so no task starts there.
        """
        if not self._config.deployment.goal_recovery or not self._runs_ready or self._closed:
            return
        if self._components.recover_goal_rounds is _noop_close_process:
            return
        if self._goal_recovery_task is None:
            self._goal_recovery_task = asyncio.create_task(
                self._goal_recovery_forever(), name=_GOAL_RECOVERY_TASK
            )

    async def _goal_recovery_forever(self) -> None:
        """Re-run the goal recovery scan on its cadence; failures cost one pass, never the loop."""
        while True:
            await asyncio.sleep(_GOAL_RECOVERY_INTERVAL_SECONDS)
            try:
                await self._components.recover_goal_rounds()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Periodic goal recovery failed", exc_info=True)

    async def _stop_goal_recovery(self) -> None:
        task = self._goal_recovery_task
        self._goal_recovery_task = None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return

    def _start_schedule_look(self) -> None:
        """Start looking for due Schedules, where a fire can become a conversation turn.

        Only a process that hosts Web conversations looks, and only while ``deployment.schedules``
        is on and its runs are ready. Any number of processes may: the database fences each slot,
        so the MCP-only service turns the setting off to spare itself the queries, not for safety.
        """
        if not self._config.deployment.schedules or not self._web_enabled:
            return
        if not self._runs_ready or self._closed:
            return
        if self._components.look_schedules is _noop_close_process:
            return
        if self._schedule_look_task is None:
            self._schedule_look_task = asyncio.create_task(
                self._schedule_look_forever(), name=_SCHEDULE_LOOK_TASK
            )

    async def _schedule_look_forever(self) -> None:
        """Look on the configured cadence; a failed pass costs that pass, never the loop."""
        while True:
            try:
                await self._components.look_schedules()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Schedule look failed", exc_info=True)
            await asyncio.sleep(self._config.schedules.look_interval_seconds)

    async def _stop_schedule_look(self) -> None:
        task = self._schedule_look_task
        self._schedule_look_task = None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        # The checks the look started run beside it, so stopping the look does not stop them.
        await self._components.stop_schedule_checks()

    async def _initialize_web_conversations(self) -> None:
        if not self._web_enabled:
            return
        if not self._runs_ready:
            return
        await self._components.web_conversations.start_retention()

    async def _start_memory_janitor(self) -> None:
        try:
            await self._components.memory.purge_expired()
        except Exception:
            logger.warning("Memory retention failed", exc_info=True)
        if self._memory_janitor is None:
            self._memory_janitor = asyncio.create_task(self._purge_memory_forever())

    async def _purge_memory_forever(self) -> None:
        from dlightrag.engine.runtime.coordinator import MAINTENANCE_SECONDS

        while True:
            await asyncio.sleep(MAINTENANCE_SECONDS)
            try:
                await self._components.memory.purge_expired()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Memory retention failed", exc_info=True)

    def _start_notice_upkeep(self) -> None:
        """Start the writer's reconciliation and sweep of Notices; a reader writes none."""
        if self._components.notice_upkeep is None or self._closed:
            return
        if self._notice_upkeep_task is None:
            self._notice_upkeep_task = asyncio.create_task(
                self._notice_upkeep_forever(), name=_NOTICE_UPKEEP_TASK
            )

    async def _notice_upkeep_forever(self) -> None:
        """Reconcile at the start and then every maintenance interval; a failed pass costs that
        pass, never the loop."""
        from dlightrag.engine.runtime.coordinator import MAINTENANCE_SECONDS

        upkeep = self._components.notice_upkeep
        while upkeep is not None:
            try:
                await upkeep.run()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Notice upkeep failed", exc_info=True)
            await asyncio.sleep(MAINTENANCE_SECONDS)

    async def _stop_notice_upkeep(self) -> None:
        task = self._notice_upkeep_task
        self._notice_upkeep_task = None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return

    def _start_push_delivery(self) -> None:
        """Start the writer's 15-second Web Push delivery loop; a reader sends none."""
        if self._components.push is None or self._config.is_reader or self._closed:
            return
        if self._push_delivery_task is None:
            self._push_delivery_task = asyncio.create_task(
                self._push_delivery_forever(), name="dlightrag-web-push-delivery"
            )

    async def _push_delivery_forever(self) -> None:
        """Claim due subscriptions every 15 seconds and deliver pending Notices."""
        from dlightrag.application.notices.push import PUSH_DELIVERY_INTERVAL_SECONDS

        push = self._components.push
        while push is not None:
            try:
                await push.deliver_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Web Push delivery look failed", exc_info=True)
            await asyncio.sleep(PUSH_DELIVERY_INTERVAL_SECONDS)

    async def _stop_push_delivery(self) -> None:
        task = self._push_delivery_task
        self._push_delivery_task = None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return

    def _start_skill_protection_warmup(self) -> None:
        """Warm the protected Skill text index off-loop so the first non-admin read never stalls."""
        if self._components.skill_protection is None or self._skill_protection_warmup is not None:
            return
        self._skill_protection_warmup = asyncio.create_task(
            self._warm_skill_protection(),
            name="dlightrag-skill-protection-warmup",
        )

    async def _warm_skill_protection(self) -> None:
        protection = self._components.skill_protection
        if protection is None:
            return
        try:
            await protection.ensure_index()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Protected Skill text index warmup failed", exc_info=True)

    async def _stop_skill_protection_warmup(self) -> None:
        task = self._skill_protection_warmup
        self._skill_protection_warmup = None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return

    async def _stop_memory_janitor(self) -> None:
        task = self._memory_janitor
        self._memory_janitor = None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    async def aclose(self) -> None:
        """Close every owned collaborator in dependency order. Idempotent.

        An ordinary close failure is logged so later cleanup still runs, while
        cancellation is deferred and re-raised once nothing is left to close.
        """
        from dlightrag.engine.rag.workspace.lifecycle import await_shared_cleanup

        close_task = self._close_task
        if close_task is None:
            self._closed = True
            self._components.health.mark_closed()
            close_task = asyncio.create_task(self._close_components())
            self._close_task = close_task
        await await_shared_cleanup(close_task)

    async def _close_components(self) -> None:
        """Run the one shared shutdown sequence every close caller joins."""
        from dlightrag.engine.dependencies import defer_cancellation

        components = self._components
        cancellation: asyncio.CancelledError | None = None
        for label, close in (
            (
                "Connection refresh",
                components.connections.stop_refresh
                if components.connections is not None
                else _noop_close_process,
            ),
            (
                "live browser sessions",
                components.live_browser.aclose
                if components.live_browser is not None
                else _noop_close_process,
            ),
            (
                "key ring maintenance",
                components.key_ring_maintenance.aclose
                if components.key_ring_maintenance is not None
                else _noop_close_process,
            ),
            (
                "Agent sandbox sweeper",
                components.sandbox_sweeper.aclose
                if components.sandbox_sweeper is not None
                else _noop_close_process,
            ),
            *((f"{part.name} (stop)", part.stop) for part in reversed(components.process_parts)),
            ("memory janitor", self._stop_memory_janitor),
            ("Skill protection warmup", self._stop_skill_protection_warmup),
            ("Web Push delivery", self._stop_push_delivery),
            ("Notice upkeep", self._stop_notice_upkeep),
            ("goal recovery sweep", self._stop_goal_recovery),
            ("schedule look", self._stop_schedule_look),
            ("Session Memory Passes", components.close_session_memory_passes),
            ("the late Run coordinator start", self._stop_late_coordinator_start),
            ("corpus admin promotion worker", components.corpora.aclose),
            ("the durable run coordinator", components.coordinator.aclose),
            ("Agent execution", components.close_agent_execution),
            *((f"{part.name} (close)", part.close) for part in reversed(components.process_parts)),
            (
                "Connections",
                components.connections.aclose
                if components.connections is not None
                else _noop_close_process,
            ),
            ("the cancellation listener", components.cancellation_listener.aclose),
            ("Web conversation retention", components.web_conversations.aclose),
            ("the Retrieval service", components.retrieval.aclose),
            (
                "the runtime model catalogue",
                components.model_catalogue.aclose
                if components.model_catalogue is not None
                else _noop_close_process,
            ),
            (
                "the Model Bindings registry",
                components.model_bindings_registry.aclose
                if components.model_bindings_registry is not None
                else _noop_close_process,
            ),
            ("the Answer model runtime", components.models.aclose),
            ("the workspace pool", components.pool.aclose),
            ("the LightRAG model clients", components.lightrag_models.aclose),
            # Last of the clients: the workspaces just closed lease them, and so does Memory,
            # whose callers (Agent execution, the Session Memory Passes, the coordinator) were
            # closed above.
            ("the embedding clients", components.embedding_clients.aclose),
            ("process resources", components.close_process),
            # Last: until every store and client is closed this process can still write.
            (
                "the vector-rebuild lock",
                components.writer_lock.aclose
                if components.writer_lock is not None
                else _noop_close_process,
            ),
        ):
            try:
                await close()
            except asyncio.CancelledError as exc:
                cancellation = defer_cancellation(cancellation, exc)
            except Exception:
                logger.warning("Failed to close %s", label, exc_info=True)
        if cancellation is not None:
            raise cancellation


__all__ = [
    "Application",
    "ApplicationClosedError",
]
