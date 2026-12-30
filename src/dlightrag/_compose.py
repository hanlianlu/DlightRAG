# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Private process composition for a started Application."""

from __future__ import annotations

import datetime
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from lightrag.exceptions import VectorSpaceMismatchError

from dlightrag.application.application import Application, _ApplicationComponents
from dlightrag.application.config.loading import get_config
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.errors import CorpusEmbeddingMismatchError
from dlightrag.application.health import ApplicationHealth
from dlightrag.application.opaque_cursor import CursorSecretBox
from dlightrag.application.skills import (
    SkillOutputProtection,
    SkillProtection,
    skill_roots,
    skills_bundle_factory,
)
from dlightrag.engine.agent.environment.execution import (
    execution_offered,
    resolve_execution_adapter,
)
from dlightrag.engine.agent.environment.layers import DeclaredLayer, DeclaredLayers
from dlightrag.engine.agent.skill_protection import ReaderView
from dlightrag.engine.ai.bindings import BindingsSource, ConnectionRevokedError
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.telemetry import SPAN_TYPES, Telemetry
from dlightrag.engine.runtime.agentspace import SessionNotesLimits

if TYPE_CHECKING:
    from dlightrag_memory.postgres import PostgresMemoryStore

    from dlightrag.adapters.opensandbox import OpenSandboxProvider, OpenSandboxSettings
    from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
    from dlightrag.application.memory.service import MemoryService
    from dlightrag.application.memory.session_pass import SessionMemoryPassRunner
    from dlightrag.application.process_parts import ProcessPart
    from dlightrag.application.runs import RunService
    from dlightrag.engine.agent.run.agent_browser.mailbox import (
        AgentMailbox,
    )
    from dlightrag.engine.rag.workspace.workspace_rag import WorkspaceRag

logger = logging.getLogger(__name__)


def _operational_pool_factory() -> Any:
    """Lazily resolve DlightRAG's process-wide operational pool."""
    from dlightrag.adapters.postgres.core._pool import pg_pool

    return pg_pool.get


class _GoalRoundCanceller:
    """The narrow runtime action a Web pause receives: cancel one owner-scoped Run.

    The Web service knows a live Run's ``continuation_kind`` from its own read; this adapter is
    the only thing it can do about one, so the conversation layer never receives the Run service.
    """

    def __init__(self, runs: RunService) -> None:
        self._runs = runs

    async def cancel(self, *, owner_id: str, run_id: str) -> object:
        return await self._runs.cancel(owner_id=owner_id, run_id=run_id)


def _actionable_error(exc: Exception) -> str:
    """Return fixed operator guidance without reflecting endpoints or secrets."""
    if isinstance(exc, VectorSpaceMismatchError):
        return (
            "The embedding differs from what this corpus holds; "
            "rebuild it with dlightrag-rebuild-vdb."
        )
    text = str(exc).lower()
    if "authentication" in text or "password" in text or "denied" in text:
        return "Dependency authentication failed; check deployment credentials."
    if "connection" in text or "timeout" in text or "timed out" in text:
        return "A configured dependency is unreachable; check deployment endpoints."
    return f"Dependency initialization failed ({type(exc).__name__})."


def _workspace_build_failure(
    exc: Exception, *, workspace_id: str, health: ApplicationHealth
) -> RuntimeError:
    """The error a failed workspace build raises. Where LightRAG refused the workspace because the
    embedding is not the one its vectors were made with, health names that state too: the
    publication's embedding guard is the front door, and this is the backstop behind it."""
    if isinstance(exc, VectorSpaceMismatchError):
        health.mark_embedding_mismatch(workspace_id)
        return CorpusEmbeddingMismatchError(_actionable_error(exc))
    return RuntimeError(_actionable_error(exc))


async def _built_workspace(
    build: Awaitable[WorkspaceRag], *, workspace_id: str, health: ApplicationHealth
) -> WorkspaceRag:
    """Await a workspace build, and name its failure for the operator. What a caller maps to an
    outcome of its own passes as it is: a schema error, and a revoked Connection, which a Run
    that needs the workspace ends as ``model_connection_revoked``."""
    from dlightrag.engine.rag.workspace.ports import CorpusSchemaError

    try:
        return await build
    except CorpusSchemaError, ConnectionRevokedError:
        raise
    except Exception as exc:
        raise _workspace_build_failure(exc, workspace_id=workspace_id, health=health) from exc


def masked_view(protection: SkillProtection) -> Callable[[], ReaderView]:
    """The view a Run reads another conversation through, and what another conversation wrote through.

    It is the view of a reader who holds no protected Skill text, whoever the owner is, and it is
    asked for each time it is used so a Skill installed later is held: what a Run reads, or is sent,
    becomes part of the record of the conversation it is in, whose readers may not be allowed what an
    administrator is.
    """
    return lambda: protection.reader(administrator=False)


def _package_release() -> str:
    """Default the release to the running DlightRAG version.

    Read from installed metadata rather than the package root: importing
    ``dlightrag`` pulls the composition root and every transport with it.
    """
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("dlightrag")
    except PackageNotFoundError:
        return "unknown"


def _initialize_process(config: DlightragConfig) -> None:
    """Initialize tracing and logging, and bind the process-wide operational pool."""
    from dlightrag_observability.otlp import start_log_export, start_telemetry

    from dlightrag.adapters.postgres.core._pool import pg_pool
    from dlightrag.engine.ai.providers.base import provider_usage_buckets

    observability = config.observability
    release = observability.release or _package_release()
    # The application owns the vocabulary and the provider dialects; the package
    # owns how an observation is rendered and sent. A destination that is absent
    # or broken costs telemetry, never a boot.
    start_telemetry(
        span_types=SPAN_TYPES,
        usage_buckets=provider_usage_buckets,
        endpoint=observability.otlp_endpoint,
        headers=observability.otlp_headers,
        service_name=observability.service_name,
        environment=observability.environment,
        release=release,
        sample_rate=observability.sample_rate,
        timeout=observability.timeout,
    )
    # The same seam carries the process's own log records, so a trace and the
    # lines it logged meet in ClickHouse. stdout is untouched: the export is one
    # more handler, and no endpoint leaves it off with nothing else to configure.
    start_log_export(
        endpoint=observability.otlp_endpoint,
        headers=observability.otlp_headers,
        service_name=observability.service_name,
        environment=observability.environment,
        release=release,
        timeout=observability.timeout,
    )
    pg_pool.bind(config)


async def _close_process() -> None:
    """Close process-wide resources while always flushing both telemetry channels."""
    from dlightrag_observability.otlp import shutdown_log_export, shutdown_telemetry

    from dlightrag.adapters.postgres.core._pool import pg_pool

    try:
        await pg_pool.close()
    finally:
        shutdown_log_export()
        shutdown_telemetry()


def agent_layers(
    config: DlightragConfig, process_layers: Sequence[DeclaredLayer]
) -> DeclaredLayers:
    """Return what an Agent's processes may see beyond their own workspace.

    The corpus working directory and the project tree are the two trees an Agent may
    never see (ADR 0122), refused here rather than configured so a deployment cannot
    trade the property away. Declared layers belong to the capabilities that need
    them: a process part declares its own, each becoming a read-only mount of the Run's
    sandbox (ADR 0122). One outside the forbidden trees is mounted, one inside them
    fails here at startup (ADR 0090). The Skill roots are not layers (a Run's Skills are copied
    into its workspace), but each is refused here the same way: a root inside a forbidden tree
    would copy that tree.
    """
    layers = DeclaredLayers(
        forbidden=(config.working_dir_path, Path.cwd()),
        declared=tuple(process_layers),
    )
    for path, capability in skill_roots(config):
        layers.refuse(path, capability)
    return layers


def sandbox_settings(config: DlightragConfig, layers: DeclaredLayers) -> OpenSandboxSettings:
    """Project the sandbox configuration, and check every tree a sandbox mounts has a source.

    Each layer is mounted at the path the application sees, from the volume that provides it, so a
    layer no source covers fails the process here rather than the first Run that spawns a process.
    """
    from dlightrag.adapters.opensandbox import (
        OpenSandboxSettings,
        VolumeSource,
        require_mountable,
    )
    from dlightrag.engine.agent.run.agentspace import resolve_agentspace_root

    agent = config.answer.agent
    sandbox, storage = agent.sandbox, agent.sandbox.storage
    workspaces = resolve_agentspace_root(
        execution_environment=agent.execution_environment, workspace_root=agent.workspace_root
    )
    if workspaces is None:
        raise ValueError("a sandbox needs an Agent Workspace root")
    volumes = [
        VolumeSource(storage.agentspaces_volume, workspaces),
        *(VolumeSource(layer.volume, layer.path) for layer in layers.declared if layer.volume),
    ]
    settings = OpenSandboxSettings(
        url=sandbox.url,
        api_key=sandbox.api_key,
        image=sandbox.image,
        runtime=sandbox.runtime,
        secure_runtime=sandbox.secure_runtime,
        backend=storage.backend,
        volumes=tuple(volumes),
        egress_allow=sandbox.egress_allow,
        cpu=sandbox.cpu,
        memory=sandbox.memory,
        ttl_seconds=sandbox.ttl_seconds,
    )
    for tree in (workspaces, *(layer.resolved() for layer in layers.declared)):
        require_mountable(tree, settings)
    return settings


def _agent_sandbox(config: DlightragConfig, layers: DeclaredLayers) -> OpenSandboxProvider | None:
    """The deployment's sandbox service client, or none where execution is disabled."""
    if config.answer.agent.execution_environment == "disabled":
        return None
    from dlightrag.adapters.opensandbox import OpenSandboxProvider

    return OpenSandboxProvider(sandbox_settings(config, layers))


def _agent_mailbox(config: DlightragConfig) -> AgentMailbox | None:
    """The Agent Mailbox this deployment configures, or None where it names no bucket."""
    from dlightrag.adapters.agent_mailbox import S3AgentMailbox

    mailbox = config.answer.agent.mailbox
    if not mailbox.enabled:
        return None
    # The configuration requires the rest of the settings whenever it names a bucket.
    return S3AgentMailbox(
        alias_domain=cast(str, mailbox.alias_domain),
        bucket=cast(str, mailbox.bucket),
        prefix=mailbox.prefix,
        endpoint=mailbox.endpoint,
        region=mailbox.region,
        access_key_id=cast(str, mailbox.access_key_id),
        secret_access_key=cast(str, mailbox.secret_access_key),
    )


def _session_memory_passes(
    config: DlightragConfig,
    *,
    run_store: PGRunStore,
    memory_store: PostgresMemoryStore,
    memory: MemoryService,
    bindings: BindingsSource,
    scheduler: ModelScheduler,
    telemetry: Telemetry,
) -> SessionMemoryPassRunner | None:
    """The Session Memory Pass runner (ADR 0045), or None when the deployment turns it off.

    The pass calls the `query` role's model at `memory_consolidation.reasoning`, as the Model
    Bindings head has it when each call is made (ADR 0127).
    """
    settings = config.answer.agent.memory_consolidation
    if not settings.enabled:
        return None
    import uuid

    from dlightrag_memory import Memory

    from dlightrag.application.memory.session_pass import (
        SessionMemoryPass,
        SessionMemoryPassRunner,
        SessionPassSettings,
    )
    from dlightrag.engine.ai.head_model import HeadCompletion

    session_pass = SessionMemoryPass(
        memory=Memory(memory_store),
        store=run_store,
        gate=memory,
        # The pass sets its own reasoning level, not the query role's, which serve other work;
        # the model profile still clamps a level it does not support at call time.
        model=HeadCompletion(
            bindings,
            "query",
            scheduler=scheduler,
            telemetry=telemetry,
            reasoning=settings.reasoning,
        ),
        settings=SessionPassSettings(
            max_batch_tokens=settings.max_batch_tokens,
            session_record_limit=settings.session_record_limit,
        ),
        holder=f"session-pass-{uuid.uuid4().hex}",
    )
    return SessionMemoryPassRunner(session_pass=session_pass, store=run_store)


def _compose(config: DlightragConfig) -> _ApplicationComponents:
    """Construct this process's collaborators from one resolved configuration."""
    from dlightrag_memory.postgres import PostgresMemoryStore
    from dlightrag_observability.otlp import OtlpTelemetry
    from PIL import Image

    from dlightrag.adapters.mcp.oauth import PersonalOAuthClient
    from dlightrag.adapters.mcp.personal_http import PersonalMcpClient
    from dlightrag.adapters.opensandbox import SandboxSweeper, run_holds_sandbox
    from dlightrag.adapters.postgres.answer.agent_accounts import (
        PGAgentAccountSettingsStore,
        PGAgentAccountStore,
    )
    from dlightrag.adapters.postgres.answer.goals import PGAnswerGoalStore
    from dlightrag.adapters.postgres.answer.memory_settings import PGMemorySettingsStore
    from dlightrag.adapters.postgres.connections import PGConnectionsStore
    from dlightrag.adapters.postgres.corpus.corpus import (
        PGReadinessProbe,
        build_pg_corpus_backend,
    )
    from dlightrag.adapters.postgres.corpus.file_panel import PGFilePanelStore
    from dlightrag.adapters.postgres.corpus.lightrag_environment import lightrag_backend_env
    from dlightrag.adapters.postgres.corpus.pg_metadata_index import PGMetadataIndex
    from dlightrag.adapters.postgres.corpus.pg_metadata_search import PGMetadataSearchStore
    from dlightrag.adapters.postgres.corpus.workspaces import PGWorkspaceRegistry
    from dlightrag.adapters.postgres.corpus_mutations import build_corpus_mutations
    from dlightrag.adapters.postgres.held_embeddings import PGHeldEmbeddings
    from dlightrag.adapters.postgres.model_bindings import PGModelBindingsStore
    from dlightrag.adapters.postgres.model_catalogue import PGModelCatalogueStore
    from dlightrag.adapters.postgres.model_connections import PGModelConnectionsStore
    from dlightrag.adapters.postgres.notices import PGNoticeStore
    from dlightrag.adapters.postgres.notices_push import (
        PGPushKeyStore,
        PGPushSubscriptionStore,
    )
    from dlightrag.adapters.postgres.runtime.run_blob_store import PGRunBlobStore
    from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
    from dlightrag.adapters.postgres.runtime.schedules import PGScheduleStore, PGSessionWork
    from dlightrag.adapters.postgres.vector_rebuild_lock import WriterLock, lock_connection
    from dlightrag.adapters.postgres.web.conversation_messages import PGConversationMessages
    from dlightrag.adapters.postgres.web.owner_conversations import PGOwnerConversations
    from dlightrag.adapters.postgres.web.web_conversations import PGWebConversationStore
    from dlightrag.adapters.web_push import PyWebPushKeyGenerator, PyWebPushTransport
    from dlightrag.agent_modules.agent_browser.module import BrowserModule
    from dlightrag.agent_modules.artifacts.module import ArtifactsModule
    from dlightrag.agent_modules.child_sessions.module import ChildSessionsModule
    from dlightrag.agent_modules.connections.module import ConnectionsModule
    from dlightrag.agent_modules.conversations.messages import MessageLimits
    from dlightrag.agent_modules.conversations.module import ConversationsModule
    from dlightrag.agent_modules.corpus.module import CorpusModule
    from dlightrag.agent_modules.environment.module import EnvironmentModule
    from dlightrag.agent_modules.goals.goal_service import GoalService
    from dlightrag.agent_modules.goals.module import GoalsModule
    from dlightrag.agent_modules.human_wait.module import HumanWaitModule
    from dlightrag.agent_modules.profile_memory.module import ProfileMemoryModule
    from dlightrag.agent_modules.resources.module import ResourcesModule
    from dlightrag.agent_modules.schedules.module import SchedulesModule
    from dlightrag.agent_modules.skills.module import SkillsModule
    from dlightrag.agent_modules.web_search.module import WebSearchModule
    from dlightrag.application.access.control import (
        access_control_from_settings,
    )
    from dlightrag.application.agent_accounts import AgentAccounts
    from dlightrag.application.answer.capabilities import (
        AnswerCapabilityCoordinator,
        AnswerCapabilityView,
    )
    from dlightrag.application.answer.continuation.goal_notices import NoticingGoalStore
    from dlightrag.application.answer.continuation.goal_rounds import GoalRoundDriver
    from dlightrag.application.answer.continuation.queued_turns import QueuedTurnDriver
    from dlightrag.application.answer.execution.executor import AnswerExecutor
    from dlightrag.application.answer.human_wait_notices import HumanWaitNotifier
    from dlightrag.application.answer.model_runtime import (
        AnswerModelRuntime,
        AnswerModelRuntimeSettings,
    )
    from dlightrag.application.answer.resources.images import MAX_QUERY_IMAGES
    from dlightrag.application.answer.resources.resolver import AnswerResourceResolver
    from dlightrag.application.answer.service import build_answers
    from dlightrag.application.answer.service.artifacts import AnswerArtifacts
    from dlightrag.application.answer.service.observation import AnswerObservation
    from dlightrag.application.connections.service import Connections
    from dlightrag.application.corpus_admin.mutations import (
        CorpusMutationExecutor,
        CorpusStageReclaimer,
        validate_corpus_mutation_prepared_input,
    )
    from dlightrag.application.corpus_admin.service import CorpusAdmin
    from dlightrag.application.key_ring_maintenance import KeyRingMaintenance
    from dlightrag.application.live_browser.service import LiveBrowserService
    from dlightrag.application.memory.embedder import HeadMemoryEmbedder
    from dlightrag.application.memory.service import MemoryService
    from dlightrag.application.model_catalogue.service import ModelCatalogueAdmin
    from dlightrag.application.model_connections.apply import ModelsApplier
    from dlightrag.application.model_connections.checks import ConnectionChecker
    from dlightrag.application.model_connections.embedding import EmbeddingGuard
    from dlightrag.application.model_connections.notices import ModelsNotices
    from dlightrag.application.model_connections.publication import ModelBindingsAdmin
    from dlightrag.application.model_connections.registry import ModelBindingsRegistry
    from dlightrag.application.model_connections.seed import SEED_FILE, ModelSeed
    from dlightrag.application.model_connections.service import ModelConnections
    from dlightrag.application.notices.core_types import CORE_TYPES
    from dlightrag.application.notices.push import PushService
    from dlightrag.application.notices.registry import NoticeRegistry
    from dlightrag.application.notices.service import Notices
    from dlightrag.application.notices.upkeep import NoticeUpkeep
    from dlightrag.application.policies.service import (
        RuntimePolicies,
    )
    from dlightrag.application.privacy import Privacy
    from dlightrag.application.retrieval._answer_projection import (
        AnswerQueryImagePreparer,
        project_answer_retrieval,
    )
    from dlightrag.application.retrieval.execution import RetrievalExecutor
    from dlightrag.application.retrieval.service import RetrievalService
    from dlightrag.application.runs import RunService
    from dlightrag.application.schedules.agent import AgentSchedules, OwnerCallers
    from dlightrag.application.schedules.checks import ScheduleChecker
    from dlightrag.application.schedules.firing import ScheduleFirer
    from dlightrag.application.schedules.flags import ScheduleFlags
    from dlightrag.application.schedules.own import OwnSchedule
    from dlightrag.application.schedules.run_fires import RunFires
    from dlightrag.application.schedules.service import ScheduleService
    from dlightrag.application.settings.projections import (
        access_settings,
        agent_browser_settings,
        answer_capability_settings,
        answer_executor_settings,
        answer_resource_settings,
        corpus_admin_settings,
        live_preview_settings,
        rag_settings,
        retrieval_settings,
    )
    from dlightrag.application.web_conversations.messages import AgentConversationMessages
    from dlightrag.application.web_conversations.service import WebConversationService
    from dlightrag.application.web_conversations.transcript import OwnerConversationRecords
    from dlightrag.engine.agent.run.agent_browser.accounts import (
        AgentAccountsBinding,
        has_mailbox,
    )
    from dlightrag.engine.agent.run.agent_browser.contracts import (
        AgentBrowserBinding,
    )
    from dlightrag.engine.agent.run.agentspace import (
        agentspace_reclaimer,
        resolve_agentspace_root,
    )
    from dlightrag.engine.agent.run.agentspace_check import AgentspaceChecker
    from dlightrag.engine.agent.run.composer import check_child_sentence
    from dlightrag.engine.ai.catalog import MODEL_CATALOGUE, catalogue_overlay_revision
    from dlightrag.engine.ai.embedding import create_embedding_model
    from dlightrag.engine.ai.embedding_clients import EmbeddingClients
    from dlightrag.engine.ai.media import MAX_DECODE_IMAGE_PIXELS
    from dlightrag.engine.ai.providers.base import provider_usage_buckets
    from dlightrag.engine.ai.scheduler import ModelScheduler
    from dlightrag.engine.ai.settings import MODEL_ROLE_NAMES
    from dlightrag.engine.ai.telemetry import safe_log_text
    from dlightrag.engine.ai.vision import ModelImageCapabilities
    from dlightrag.engine.credential_cipher import KEYRING_FILE, deployment_cipher
    from dlightrag.engine.dependencies import DependencyComponent
    from dlightrag.engine.rag.corpus.downloads import SourceDownloadService
    from dlightrag.engine.rag.lightrag.models import LightRagModels
    from dlightrag.engine.rag.retrieval.language import ProfileBM25Languages
    from dlightrag.engine.rag.retrieval.rerank import Rerankers
    from dlightrag.engine.rag.retrieval.runtime import RetrievalPlannerRuntime
    from dlightrag.engine.rag.workspace.pool import WorkspacePool
    from dlightrag.engine.rag.workspace.workspace_rag import WorkspaceRag
    from dlightrag.engine.runtime.contracts import RunKind
    from dlightrag.engine.runtime.coordinator import (
        RunAgentspaceReclaimer,
        RunCoordinator,
        RunExecutor,
    )
    from dlightrag.engine.runtime.errors import IncompatibleActiveRunError, RunExecutionError

    # Large document scans are DlightRAG product policy, not an AI package import side effect.
    Image.MAX_IMAGE_PIXELS = MAX_DECODE_IMAGE_PIXELS
    health = ApplicationHealth(readiness_probe=PGReadinessProbe())
    run_blob_store = PGRunBlobStore()
    run_store = PGRunStore(
        query_max_nonterminal_runs=config.runtime.query.max_nonterminal_runs,
        corpus_mutation_max_nonterminal_runs=(config.runtime.corpus_mutation.max_nonterminal_runs),
        promotion_doc_threshold=config.corpus.promotion.doc_threshold,
        promotion_chunk_threshold=config.corpus.promotion.chunk_threshold,
    )
    # An administrator's settings are kept in the Run store's schema, which every process shares,
    # and each request reads them afresh.
    policies = RuntimePolicies(store=run_store)

    async def agentspace_snapshot_history() -> int:
        return (await policies.agentspace_retention()).snapshot_history

    run_store.set_agentspace_snapshot_history(agentspace_snapshot_history)
    # One key ring seals Connection credentials, Agent Account passwords and Model Connection
    # keys alike, and one writer's upkeep re-seals them all after a rotation.
    cipher = deployment_cipher(config.working_dir_path / KEYRING_FILE, create=not config.is_reader)
    # One process-wide handle: startup installs the provider it resolves, so the
    # components built here and the exporter that starts later are the same seam.
    telemetry = OtlpTelemetry(span_types=SPAN_TYPES, usage_buckets=provider_usage_buckets)
    # What the process parts of capabilities that left the shared files do with the process.
    process_parts: list[ProcessPart] = []
    layers = agent_layers(config, [layer for part in process_parts for layer in part.layers])
    sandbox = _agent_sandbox(config, layers)
    health.set_agent_shell_confinement("disabled" if sandbox is None else sandbox.state)
    scheduler = ModelScheduler(max_concurrency=config.models.max_concurrency)
    corpus_backend = build_pg_corpus_backend(config)
    model_connection_store = PGModelConnectionsStore()
    model_bindings_store = PGModelBindingsStore()
    # The Model Bindings registry is composed before anything that calls a model, as startup starts
    # it before any of them (ADR 0127).
    model_bindings_registry = ModelBindingsRegistry(
        bindings=model_bindings_store, connections=model_connection_store, cipher=cipher
    )

    async def track_model_bindings_head() -> None:
        health.set_model_bindings_head(
            model_bindings_registry.head_state, model_bindings_registry.head_revision
        )

    model_bindings_registry.on_head_change(track_model_bindings_head)

    # Image capability is per Model Bindings revision and role, and cached per resolved model
    # config, so roles that share one model share one probe.
    capabilities = AnswerCapabilityCoordinator(
        settings=answer_capability_settings(config),
        image_capabilities=ModelImageCapabilities(scheduler=scheduler),
        on_answer_capability=health.set_answer_image_capability,
    )

    async def track_capabilities_head() -> None:
        capabilities.follow_head(model_bindings_registry.head())

    model_bindings_registry.on_head_change(track_capabilities_head)

    # The one way an embedding client is built, and the clients it leases: LightRAG's workspaces
    # embed on the revision a Run is pinned to, and Memory on the head's.
    embedding_clients = EmbeddingClients(
        build=partial(create_embedding_model, scheduler=scheduler, telemetry=telemetry)
    )
    # Every workspace's LightRAG calls models through these dispatchers, which resolve the revision
    # a call is pinned to; when the head moves, the workspaces built so far follow its cache
    # identity.
    lightrag_models = LightRagModels(
        bindings=model_bindings_registry,
        scheduler=scheduler,
        telemetry=telemetry,
        embeddings=embedding_clients,
    )
    model_bindings_registry.on_head_change(lightrag_models.head_changed)

    def workspace_config(workspace_id: str) -> DlightragConfig:
        deployment = config.deployment.model_copy(update={"workspace": workspace_id})
        return config.model_copy(update={"deployment": deployment})

    async def build_workspace(workspace_id: str) -> WorkspaceRag:
        resolved = workspace_config(workspace_id)
        settings = rag_settings(resolved)
        backend = build_pg_corpus_backend(resolved)
        try:
            runtime = await _built_workspace(
                WorkspaceRag.acreate(
                    workspace_id=workspace_id,
                    settings=settings,
                    backend=backend,
                    models=lightrag_models,
                    telemetry=telemetry,
                ),
                workspace_id=workspace_id,
                health=health,
            )
        except CorpusEmbeddingMismatchError:
            await models_notices.embedding_mismatch(workspace_id)
            raise
        health.clear_embedding_mismatch(workspace_id)
        await models_notices.embedding_cleared(workspace_id)
        logger.info("Created WorkspaceRag for workspace '%s'", safe_log_text(workspace_id))
        return runtime

    default_workspace = config.deployment.workspace_id

    def workspace_unavailable(workspace_id: str, component: DependencyComponent) -> None:
        if workspace_id == default_workspace:
            health.mark_component_degraded(component)

    def workspace_available(workspace_id: str, recovered: DependencyComponent | None) -> None:
        if workspace_id == default_workspace:
            # A built workspace reached corpus storage, and whatever it waited for.
            health.mark_component_healthy("corpus_storage")
            if recovered is not None:
                health.mark_component_healthy(recovered)

    pool = WorkspacePool(
        build=build_workspace,
        on_workspace_unavailable=workspace_unavailable,
        on_workspace_available=workspace_available,
        on_workspace_evicted=health.clear_embedding_mismatch,
        bindings=model_bindings_registry,
    )
    model_bindings_registry.on_head_change(pool.head_changed)
    cursor_secrets = CursorSecretBox(
        (
            f"{config.storage.postgres.host}\0"
            f"{config.storage.postgres.database}\0"
            f"{config.storage.postgres.password}"
        ).encode()
    )
    # Stable across workers sharing the operational database. Cursors carry no authorization state and
    # expire on credential rotation.
    child_roster_cursor_secret = cursor_secrets.derive("dlightrag-child-roster-cursor")

    source_download_settings = rag_settings(config)
    corpora = CorpusAdmin(
        settings=corpus_admin_settings(
            config,
            default_embedding_model=lambda: (
                head.embedding_options().model
                if (head := model_bindings_registry.head()) is not None
                else ""
            ),
        ),
        pool=pool,
        maintenance=corpus_backend.maintenance,
        file_panel=PGFilePanelStore(),
        metadata_search=PGMetadataSearchStore(),
        promotion_worker=corpus_backend.promotion,
        source_download_for=lambda workspace: SourceDownloadService(
            settings=source_download_settings,
            metadata_index=PGMetadataIndex(workspace=workspace),
            workspace_id=workspace,
        ),
        # Stable across workers sharing the operational database. The cursor
        # carries no authorization state and expires on credential rotation.
        file_panel_cursor_secret=cursor_secrets.derive("dlightrag-file-panel-cursor"),
        metadata_search_cursor_secret=cursor_secrets.derive("dlightrag-metadata-search-cursor"),
        workspace_catalog_cursor_secret=cursor_secrets.derive("dlightrag-workspace-catalog-cursor"),
    )
    access_control = access_control_from_settings(
        access_settings(config),
        creators=PGWorkspaceRegistry(),
        standing_age=policies.standing_age,
        clock=run_store.now,
    )
    # What needs a person (ADR 0042). A reader is corpus-read-only, not process-read-only: it runs
    # Answers, Schedules and Connections and writes their state, so its producers raise too. The
    # head of the Model Bindings moves in every process and a writer tells of it; the upkeep that
    # reconciles and sweeps is a writer's alone.
    notice_registry = NoticeRegistry((*CORE_TYPES,))
    notices = Notices(
        store=PGNoticeStore(),
        registry=notice_registry,
        access=access_control,
        settings=policies.notices,
    )
    push_key_store = PGPushKeyStore()
    push_subscription_store = PGPushSubscriptionStore()
    push = PushService(
        keys=push_key_store,
        subscriptions=push_subscription_store,
        registry=notice_registry,
        access=access_control,
        settings=policies.notices,
        cipher=cipher,
        transport=PyWebPushTransport(allowed_hosts=config.notices.push.endpoint_hosts),
        key_generator=PyWebPushKeyGenerator(),
        allowed_hosts=config.notices.push.endpoint_hosts,
        standing_age=policies.standing_age,
    )
    models_notices = ModelsNotices(health=health, notices=notices)
    if not config.is_reader:
        model_bindings_registry.on_head_change(models_notices.head_changed)

    model_catalogue = ModelCatalogueAdmin(
        store=PGModelCatalogueStore(initial_revision=catalogue_overlay_revision(())),
        configured_models=lambda: (
            tuple(head.options(role) for role in MODEL_ROLE_NAMES)
            if (head := model_bindings_registry.head()) is not None
            else ()
        ),
        on_publish=lambda _snapshot: capabilities.invalidate_model_catalogue(),
        read_only=config.is_reader,
    )

    models = AnswerModelRuntime(
        settings=AnswerModelRuntimeSettings(query_image_limit=MAX_QUERY_IMAGES),
        scheduler=scheduler,
        telemetry=telemetry,
        vlm_image_policy=capabilities.vlm_image_policy,
        vlm_profile=lambda bindings: capabilities.model_profile(bindings, "vlm"),
    )
    resources = AnswerResourceResolver(
        settings=answer_resource_settings(config),
        models=models,
        capabilities=capabilities,
    )
    schema_index = PGMetadataIndex(workspace=config.deployment.workspace_id)

    async def schema_lookup(workspaces: Sequence[str]) -> dict[str, Any]:
        return await schema_index.get_field_schema(workspaces=tuple(workspaces))

    # Every Retrieval, in a workspace or across several, reranks through the reranker of the
    # revision it runs on, and the callers of one endpoint share its breaker: a down reranker is
    # noticed once, not once per workspace.
    rerankers = Rerankers(
        scheduler=scheduler, telemetry=telemetry, supports_vision=capabilities.rerank_vision
    )

    run_retention_seconds = config.runtime.run_retention_days * 24 * 3600

    retrieval = RetrievalService(
        pool=pool,
        planners=RetrievalPlannerRuntime(
            default_profile=lambda bindings: capabilities.model_profile(bindings, "extract"),
            scheduler=scheduler,
            telemetry=telemetry,
        ),
        schema_lookup=schema_lookup,
        image_preparer=AnswerQueryImagePreparer(capabilities=capabilities, models=models),
        projector=project_answer_retrieval,
        settings=retrieval_settings(config),
        telemetry=telemetry,
        bindings=model_bindings_registry,
        model_profile_for_role=capabilities.model_profile,
        rerankers=rerankers,
    )

    # A sandbox whose Run no longer holds a live lease at its epoch is killed here, whichever
    # process opened it; a reader process only serves, so a writer does the sweeping.
    sandbox_sweeper = (
        None
        if sandbox is None or config.is_reader
        else SandboxSweeper(sandbox, run_holds_sandbox(run_store))
    )
    # An owner's Conversation Contribution lives in the same schema, one row per owner who chose.
    privacy = Privacy(store=run_store)
    # Memory's dense leg is whatever embedding the Model Bindings head names, read at each call.
    head_embedder = HeadMemoryEmbedder(model_bindings_registry, clients=embedding_clients)
    memory_store = PostgresMemoryStore(
        pool_factory=_operational_pool_factory(),
        embedder=head_embedder,
        languages=ProfileBM25Languages(config.corpus.retrieval.bm25_profiles),
    )
    memory_settings = PGMemorySettingsStore()
    # A goal's write tells its owner when it leaves the goal blocked, so the one store every
    # writer of goals goes through is the one that observes them.
    web_store = PGWebConversationStore(run_store=run_store)

    async def _conversation_of_run(owner_id: str, run_id: str) -> str | None:
        turn = await web_store.find_turn_by_run(owner_id, run_id)
        return None if turn is None or not turn.conversation_id else turn.conversation_id

    async def _conversation_exists(owner_id: str, conversation_id: str) -> bool:
        return (
            await web_store.submission_seed(owner_id, conversation_id, attachment_limit=0)
        ) is not None

    goal_store = PGAnswerGoalStore()
    noticing_goal_store = NoticingGoalStore(
        goal_store,
        blocked=goal_store,
        notices=notices,
        conversation_of=web_store.conversation_for_session,
    )
    goal_service = GoalService(store=noticing_goal_store)
    # Every process holds the Agent's way to the owner's Schedules, because any process may claim a
    # Run that was accepted with its tools; ``deployment.schedules`` only says which look for due ones.
    # The Agent acts as the caller of the owner's latest human turn, which acceptance keeps; the
    # Schedule service it wraps is bound below, once the conversations it starts turns in exist.
    schedule_store = PGScheduleStore()
    owner_callers = OwnerCallers(schedule_store)
    agent_schedules = AgentSchedules(
        callers=owner_callers, conversation_of_run=_conversation_of_run
    )
    # The messages the owner's conversations send one another: kept beside the conversations,
    # and a message that asks to wake one starts its turn through the conversation service bound
    # below, accepted under the Runtime Policy values of the target conversation's own newest Run.
    conversation_messages = PGConversationMessages()

    async def message_limits() -> MessageLimits:
        settings = await policies.conversation_messages()
        return MessageLimits(
            chain=settings.wake_chain_limit,
            per_hour=settings.wake_per_hour,
            per_conversation=settings.wake_per_conversation_per_hour,
        )

    # A Run a Fire started can tell its owner it found something; the Notice points at the
    # conversation the Run is in.
    run_fires = RunFires(store=schedule_store)
    schedule_flags = ScheduleFlags(
        store=schedule_store,
        fires=run_fires,
        notices=notices,
        conversation_of_run=_conversation_of_run,
    )
    # A Schedule's check command runs in the same sandbox a Run's shell does, from its own adapter
    # over the same service: it never closes the service, which the answer executor does. Whether a
    # deployment can run one is this one fact, which every place that sets or runs a command asks.
    check_adapter = resolve_execution_adapter(
        config.answer.agent.execution_environment, layers=layers, provider=sandbox
    )
    check_root = resolve_agentspace_root(
        execution_environment=config.answer.agent.execution_environment,
        workspace_root=config.answer.agent.workspace_root,
    )
    agentspace_checker = (
        None
        if check_adapter is None or check_root is None
        else AgentspaceChecker(workspace_root=check_root, adapter=check_adapter)
    )
    checks_available = agentspace_checker is not None
    own_schedule = OwnSchedule(
        store=schedule_store,
        fires=run_fires,
        settings=config.schedules,
        checks_available=checks_available,
        notices=notices,
    )
    memory = MemoryService(
        memory_store,
        settings_store=memory_settings,
        # Turning memory back on restarts every Session, which the Run store keeps.
        sessions=run_store,
        superseded_retention_days=config.runtime.run_retention_days,
        # Stable across workers sharing the operational database. Cursors
        # carry no authorization state and expire on credential rotation.
        memory_list_cursor_secret=cursor_secrets.derive("dlightrag-memory-list-cursor"),
    )
    connection_checker = ConnectionChecker(scheduler=scheduler)
    model_connections = ModelConnections(
        store=model_connection_store,
        cipher=cipher,
        endpoint_policy=config.models.endpoint_policy,
        checker=connection_checker,
        head_uses=model_bindings_registry.uses_of,
        read_only=config.is_reader,
    )
    model_bindings = ModelBindingsAdmin(
        store=model_bindings_store,
        registry=model_bindings_registry,
        connections=model_connections,
        checker=connection_checker,
        catalogue=MODEL_CATALOGUE,
        embedding_guard=EmbeddingGuard(
            PGHeldEmbeddings(lightrag_environment=lightrag_backend_env(config))
        ),
        browser_enabled=lambda: config.answer.agent.browser.enabled,
        read_only=config.is_reader,
    )
    model_applier = ModelsApplier(
        connections=model_connections, registry=model_bindings_registry, bindings=model_bindings
    )
    model_seed = ModelSeed(
        path=config.working_dir_path / SEED_FILE,
        store=model_bindings_store,
        registry=model_bindings_registry,
        applier=model_applier,
        read_only=config.is_reader,
    )
    personal_mcp = PersonalMcpClient()
    connections_store = PGConnectionsStore()
    connections = Connections(
        store=connections_store,
        mcp=personal_mcp,
        # The same bounded transport serves on-demand resource reads; it is a separate
        # port so a deployment without it advertises no resource tools.
        resources=personal_mcp,
        oauth=PersonalOAuthClient(),
        policy=config.answer.agent.connections,
        cipher=cipher,
        notices=notices,
    )

    agent_account_store = PGAgentAccountStore()
    browser_settings = agent_browser_settings(config)
    # Whether the deployment lets the Agent register is one answer: there is an Agent Browser to
    # register with, and the operator has not turned account registration off. The binding,
    # health, Settings and acceptance all take it from here.
    registration_allowed = (
        browser_settings is not None and config.answer.agent.browser.account_registration
    )
    agent_browser = None
    live_sessions = None
    if browser_settings is not None:
        # Playwright loads only where an Agent Browser is configured.
        from dlightrag.adapters.agent_browser.live import (
            LiveBrowserSessions,
        )
        from dlightrag.adapters.agent_browser.pool import (
            PooledBrowserProvider,
        )
        from dlightrag.adapters.postgres.runtime.browser_leases import PGAgentBrowserLeaseStore

        browser_leases = PGAgentBrowserLeaseStore()
        browser_provider = PooledBrowserProvider(
            endpoints=browser_settings.endpoints,
            headed_endpoints=browser_settings.headed_endpoints,
            egress_proxy=browser_settings.egress_proxy,
            chromium_sandbox=browser_settings.chromium_sandbox,
            connect_timeout_seconds=browser_settings.connect_timeout_seconds,
            leases=browser_leases,
        )
        agent_browser = AgentBrowserBinding(
            browser_provider,
            browser_settings,
            AgentAccountsBinding(
                agent_account_store,
                cipher,
                _agent_mailbox(config),
                registration_allowed=registration_allowed,
            ),
        )
        # The live preview of a leased page, watched and co-driven over the Web surface. It
        # leases nothing itself: it shows the page a Run already holds, and ends with it,
        # so the pool tells it when a lease goes away rather than leaving a session open.
        live_sessions = LiveBrowserSessions(
            provider=browser_provider,
            leases=browser_leases,
            settings=live_preview_settings(config),
        )
        browser_provider.on_retire(live_sessions.retired)

    accounts = None if agent_browser is None else agent_browser.accounts
    agent_accounts = AgentAccounts(
        directory=agent_account_store,
        settings_store=PGAgentAccountSettingsStore(),
        available=accounts is not None,
        registration_allowed=registration_allowed,
    )
    health.set_agent_browser(
        endpoints=len(config.answer.agent.browser.endpoints),
        sandbox=config.answer.agent.browser.chromium_sandbox,
        accounts=accounts is not None,
        registration_allowed=registration_allowed,
        mailbox=has_mailbox(accounts),
    )

    skills_factory = skills_bundle_factory(config, ensure_dirs=True)
    # One process-wide content fingerprint index: every reader-facing surface asks it
    # whether a passage is a protected Skill document's own text (ADR 0046).
    skill_protection = SkillProtection(skills_factory)
    # What another conversation wrote goes into a Run's request through the view of a reader who holds no
    # protected Skill text, whoever the owner is.
    agent_messages = AgentConversationMessages(
        store=conversation_messages, reader=masked_view(skill_protection)
    )

    # The capabilities a Run may hold, in the order of the tools they give it. Each says at the
    # door whether the Run holds it, and what to pin of it.
    agent_environment = execution_offered(config.answer.agent.execution_environment)
    modules = (
        CorpusModule(),
        WebSearchModule(),
        ResourcesModule(),
        BrowserModule(
            available=agent_browser is not None,
            mailbox=has_mailbox(accounts),
            may_register=agent_accounts.may_register,
        ),
        ConnectionsModule(
            connections.bind_run,
            restore_tools=connections.restore_run,
            resources=connections,
        ),
        EnvironmentModule(available=agent_environment, layers=layers),
        ConversationsModule(
            conversations=OwnerConversationRecords(
                directory=PGOwnerConversations(),
                store=web_store,
                artifacts=AnswerArtifacts(store=run_store, blob_store=run_blob_store),
                # The same reads the Web's activity view makes of a Run, over the same store: what the
                # owner sees of a turn's steps is what another conversation's Run is handed.
                activity=AnswerObservation(
                    store=run_store, child_roster_cursor_secret=child_roster_cursor_secret
                ),
                # A conversation is read through the view of a reader who holds no protected Skill
                # text, whoever the owner is: what a Run reads becomes part of its own record.
                reader=masked_view(skill_protection),
            ),
            workspace_root=resolve_agentspace_root(
                execution_environment=config.answer.agent.execution_environment,
                workspace_root=config.answer.agent.workspace_root,
            ),
            messenger=agent_messages,
            inbox=agent_messages,
            limits=message_limits,
        ),
        ArtifactsModule(available=agent_environment),
        ChildSessionsModule(),
        ProfileMemoryModule(
            memory_store,
            capability_current=memory.capability_current,
            capability=memory.execution_capability,
        ),
        GoalsModule(goal_service),
        SchedulesModule(
            agent_schedules,
            keep_caller=owner_callers.remember,
            flags=schedule_flags,
            own=own_schedule,
        ),
        HumanWaitModule(),
        SkillsModule(skills_factory),
    )

    # The Child sentence is worded by the registry's order: a Module placed where it cannot parse
    # stops the process here, not at the first Run that spawns a Child.
    check_child_sentence(modules)

    human_wait_notifier = HumanWaitNotifier(
        notices=notices,
        conversation_of_run=_conversation_of_run,
    )

    answer_executor = AnswerExecutor(
        store=run_store,
        blob_store=run_blob_store,
        warm=retrieval.warm,
        retrieve=retrieval.retrieve_result,
        read_passage=retrieval.read_passage,
        models=models,
        capabilities=capabilities,
        resources=resources,
        settings=answer_executor_settings(config),
        telemetry=telemetry,
        bindings=model_bindings_registry,
        execution_environment=config.answer.agent.execution_environment,
        agent_layers=layers,
        sandbox=sandbox,
        workspace_root=config.answer.agent.workspace_root,
        session_notes_limits=SessionNotesLimits(
            max_count=config.answer.agent.session_notes.max_count,
            max_bytes=config.answer.agent.session_notes.max_bytes,
        ),
        working_dir=config.deployment.working_dir,
        memory_store=memory_store,
        goal_service=goal_service,
        modules=modules,
        skills_bundle_factory=skills_factory,
        # Lazy, so the index is built by the first reader projection (a conversation page, an
        # answer stream or a publication) rather than on every process start; the value
        # resolves through SkillProtection's own revalidation, so a Skill installed later is
        # covered without a restart. Publication asks the prose-only index: executable kit
        # strings are engine output on a case/page, not reader-facing Skill prose.
        protected_index=lambda: skill_protection.publication_index,
        browser=agent_browser,
        human_wait_notifier=human_wait_notifier,
        on_dependency_unavailable=health.mark_component_degraded,
        on_dependency_recovered=health.mark_component_healthy,
    )

    retrieval_executor = RetrievalExecutor(
        operation=retrieval,
        telemetry=telemetry,
        timeout_seconds=config.corpus.retrieval.timeout,
        bindings=model_bindings_registry,
        on_dependency_unavailable=health.mark_component_degraded,
        on_dependency_recovered=health.mark_component_healthy,
    )
    executors: dict[RunKind, RunExecutor] = {
        "answer": answer_executor,
        "retrieval": retrieval_executor,
    }

    async def agentspace_tree_retention() -> datetime.timedelta:
        return datetime.timedelta(days=(await policies.agentspace_retention()).working_tree_days)

    workspace_reclaimers: list[RunAgentspaceReclaimer] = []
    agent_reclaimer = agentspace_reclaimer(
        execution_environment=config.answer.agent.execution_environment,
        workspace_root=config.answer.agent.workspace_root,
        tree_retention=agentspace_tree_retention,
    )
    if agent_reclaimer is not None:
        workspace_reclaimers.append(agent_reclaimer)
    if not config.is_reader:
        executors["corpus_mutation"] = CorpusMutationExecutor(
            pool=pool,
            maintenance=corpus_backend.maintenance,
            store=run_store,
            corpus_root=config.corpus_dir_path,
            workspace_exists=corpora.workspace_exists,
            bindings=model_bindings_registry,
            on_dependency_unavailable=health.mark_component_degraded,
            on_dependency_recovered=health.mark_component_healthy,
        )
        workspace_reclaimers.append(CorpusStageReclaimer(config.corpus_dir_path))

    async def validate_active_runs() -> None:
        """Compose operation-owned durable-input checks at the process boundary."""
        async for requirement in run_store.iter_active_run_requirements():
            kind = requirement.get("run_kind")
            prepared = requirement.get("prepared_input")
            try:
                if not isinstance(prepared, Mapping):
                    raise ValueError("prepared_input must be an object")
                if kind == "answer":
                    answer_executor.validate_active_prepared_input(prepared)
                elif kind == "retrieval":
                    retrieval_executor.validate_active_prepared_input(prepared)
                elif kind == "corpus_mutation":
                    validate_corpus_mutation_prepared_input(prepared)
                else:
                    raise ValueError("unsupported active run kind")
            except IncompatibleActiveRunError:
                if kind == "answer":
                    # The Answer executor settles this Run without external effects;
                    # one obsolete accepted contract must not prevent new admission.
                    continue
                raise
            except (AttributeError, KeyError, TypeError, ValueError, RunExecutionError) as exc:
                raise IncompatibleActiveRunError(
                    f"active {kind or 'unknown'} runs use an incompatible durable input schema; "
                    "drain or owner-cancel them before deployment"
                ) from exc

    session_memory_passes = _session_memory_passes(
        config,
        run_store=run_store,
        memory_store=memory_store,
        memory=memory,
        bindings=model_bindings_registry,
        scheduler=scheduler,
        telemetry=telemetry,
    )
    claim_run_kinds: tuple[RunKind, ...] = tuple(
        kind for kind in executors if kind != "answer" or config.deployment.claim_answer_runs
    )
    coordinator = RunCoordinator(
        store=run_store,
        executors=executors,
        claim_run_kinds=claim_run_kinds,
        query_worker_concurrency=config.runtime.query.worker_concurrency,
        corpus_mutation_worker_concurrency=(config.runtime.corpus_mutation.worker_concurrency),
        workspace_reclaimers=workspace_reclaimers,
        subscribe_wake=run_store.subscribe_queued_runs,
    )
    if session_memory_passes is not None:
        coordinator.observe_settled(session_memory_passes.run_settled)
    retrieval.bind_runtime(store=run_store, coordinator=coordinator)

    corpus_mutations = build_corpus_mutations(
        config=config,
        store=run_store,
        workspace_exists=corpora.workspace_exists,
        coordinator=coordinator,
        bindings=model_bindings_registry,
    )

    async def _resolve_cancelled_human_wait(view: Any) -> None:
        if getattr(view, "run_kind", None) == "answer":
            await human_wait_notifier.wait_resolved(
                owner_id=str(view.access_scope_id),
                run_id=str(view.run_id),
            )

    cancelled_observers: list[Any] = [
        corpus_mutations.discard_cancelled_run,
        _resolve_cancelled_human_wait,
    ]

    async def _run_cancelled(view: Any) -> None:
        for observer in tuple(cancelled_observers):
            await observer(view)

    runs = RunService(
        store=run_store,
        scheduler=coordinator,
        on_cancelled=_run_cancelled,
    )

    async def _cancel_local(owner: str, run_id: str) -> None:
        coordinator.cancel_local(owner, run_id)

    cancellation_listener = run_store.build_cancellation_listener(
        worker_id=coordinator.worker_id,
        on_cancel=_cancel_local,
    )

    answers = build_answers(
        store=run_store,
        blob_store=run_blob_store,
        coordinator=coordinator,
        retrieval=retrieval,
        capabilities=capabilities,
        capability_view=AnswerCapabilityView(capabilities),
        models=models,
        resources=resources,
        bindings=model_bindings_registry,
        policies=policies,
        modules=modules,
        access=access_control,
        child_roster_cursor_secret=child_roster_cursor_secret,
        run_retention_seconds=run_retention_seconds,
        human_wait_notifier=human_wait_notifier,
    )
    # The live preview exists wherever the Web surface does; without an Agent Browser it
    # answers `not_configured` and still serves the screenshots a Run stored earlier.
    live_browser = LiveBrowserService(sessions=live_sessions, runs=answers.artifacts)
    # The driver and the Web conversations need each other: a round becomes a conversation
    # turn, and a human resume asks the driver to start its round. The driver is created first
    # and receives the conversations through its binding, so neither constructor closes a cycle.
    goal_rounds = GoalRoundDriver(
        goals=goal_service,
        answers=answers.runs,
        runs=runs,
    )
    web_conversations = WebConversationService(
        store=web_store,
        answers=answers,
        max_attachments=config.answer.generation.max_attachments,
        # Stable across workers sharing the operational database. Cursors
        # carry no authorization state and naturally expire on credential rotation.
        cursor_secret=cursor_secrets.derive("dlightrag-web-conversation-cursor"),
        goals=goal_service,
        goal_rounds=goal_rounds,
        goal_round_canceller=_GoalRoundCanceller(runs),
        workspace_heads=agent_reclaimer,
        message_wakes=conversation_messages,
        notices=notices,
    )
    agent_messages.bind(web_conversations)
    goal_rounds.bind_round_turns(web_conversations)
    # One settlement observer, ordered: the reader's queued messages are delivered first and
    # the goal round driver then decides whether a round may follow. Two observers would race
    # for the same lane; see ADR 0007.
    queued_turns = QueuedTurnDriver(
        turns=web_conversations,
        runs=runs,
        goal_rounds=goal_rounds,
    )
    # The goal driver requests its next round as a next-turn continuation; this is the one
    # delivery path that admits it, so a continued goal moves immediately while a human send
    # still keeps the Session first.
    goal_rounds.bind_pending_delivery(queued_turns.deliver_pending_goal_round)

    coordinator.observe_settled(queued_turns.run_settled)
    cancelled_observers.append(queued_turns.run_cancelled)
    # A Schedule's Fires hear of every settled Run too. It only records how a Fire went, never
    # starts work, so it does not race the observer above; each process settles the Runs it ran.
    schedule_firer = ScheduleFirer(
        store=schedule_store,
        turns=web_conversations,
        runs=runs,
        goals=goal_service,
        access=access_control,
        settings=config.schedules,
        standing_age=policies.standing_age,
        notices=notices,
    )
    coordinator.observe_settled(schedule_firer.run_settled)
    goal_rounds.bind_schedule_budget_check(schedule_firer.check_goal_budget)
    schedule_checker = ScheduleChecker(
        store=schedule_store,
        firer=schedule_firer,
        turns=web_conversations,
        work=PGSessionWork(),
        executor=agentspace_checker,
        egress=policies.sandbox_egress,
        settings=config.schedules,
        # What a check prints is held to what a `bash` result is, by the same Skill protection.
        protection=SkillOutputProtection(skills_factory, skill_protection).for_owner,
        notices=notices,
    )
    schedule_firer.bind_checks(schedule_checker)
    schedules = ScheduleService(
        store=schedule_store,
        firer=schedule_firer,
        settings=config.schedules,
        checks_available=checks_available,
        notices=notices,
        conversation_exists=_conversation_exists,
    )
    agent_schedules.bind(schedules)
    notice_upkeep = NoticeUpkeep(
        notices=notices,
        producers={
            "Schedule": schedules.reconcile_notices,
            "goal": noticing_goal_store.reconcile_notices,
            "Connection": connections.reconcile_notices,
            "Model Bindings": models_notices.reconcile,
        },
        push=push,
    )
    return _ApplicationComponents(
        connections=connections,
        agent_accounts=agent_accounts,
        # A writer re-seals every sealed envelope, Agent Accounts' whatever its browser
        # configuration, since envelopes sealed earlier must still follow a rotation; a reader
        # writes nothing.
        key_ring_maintenance=None
        if config.is_reader
        else KeyRingMaintenance(
            stores=(
                connections_store,
                agent_account_store,
                model_connection_store,
                push_key_store,
                push_subscription_store,
            ),
            cipher=cipher,
        ),
        sandbox_sweeper=sandbox_sweeper,
        # A writer holds the lock `dlightrag-rebuild-vdb` needs exclusively; a reader writes no
        # vectors, so a rebuild does not wait for it.
        writer_lock=None if config.is_reader else WriterLock(lock_connection(config)),
        health=health,
        capabilities=capabilities,
        model_catalogue=model_catalogue,
        model_connections=model_connections,
        model_bindings=model_bindings,
        model_bindings_registry=model_bindings_registry,
        model_applier=model_applier,
        model_seed=model_seed,
        pool=pool,
        models=models,
        lightrag_models=lightrag_models,
        embedding_clients=embedding_clients,
        run_store=run_store,
        web_store=web_store,
        coordinator=coordinator,
        cancellation_listener=cancellation_listener,
        validate_active_runs=validate_active_runs,
        corpora=corpora,
        access_control=access_control,
        policies=policies,
        privacy=privacy,
        corpus_mutations=corpus_mutations,
        retrieval=retrieval,
        runs=runs,
        answers=answers,
        goals=goal_service,
        skill_protection=skill_protection,
        live_browser=live_browser,
        memory=memory,
        memory_store=memory_store,
        web_conversations=web_conversations,
        # Active goals are taken up automatically at startup; ``deployment.goal_recovery`` decides
        # whether this process is the one that scans (the MCP service sets it false).
        recover_goal_rounds=queued_turns.resume_after_restart,
        schedules=schedules,
        notices=notices,
        push=push,
        notice_upkeep=None if config.is_reader else notice_upkeep,
        look_schedules=schedule_firer.look,
        stop_schedule_checks=schedule_firer.stop_checks,
        process_parts=tuple(process_parts),
        initialize_process=_initialize_process,
        close_agent_execution=answer_executor.aclose,
        close_process=_close_process,
        **(
            {
                "start_session_memory_passes": session_memory_passes.start,
                "close_session_memory_passes": session_memory_passes.aclose,
            }
            if session_memory_passes is not None
            else {}
        ),
    )


async def create_application(
    config: DlightragConfig | None = None,
    *,
    web_enabled: bool = False,
) -> Application:
    """Compose, start, and return one Application."""
    resolved = config or get_config()
    application = Application(resolved, _compose(resolved), web_enabled=web_enabled)
    await application.astart()
    return application


__all__ = ["create_application"]
