# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Answer execution over durable Runtime sessions and RAG workspaces."""

import asyncio
import datetime
import logging
import uuid
from collections.abc import (
    Callable,
    Mapping,
)
from dataclasses import dataclass
from functools import partial
from typing import Any

from dlightrag_memory import Memory, MemoryStore

from dlightrag.agent_modules.goals.goal_service import GoalService
from dlightrag.agent_modules.goals.module import archive_completed_goal
from dlightrag.agent_modules.profile_memory.module import recall_allowed
from dlightrag.application.answer.capabilities import AnswerCapabilityCoordinator
from dlightrag.application.answer.errors import (
    SESSION_BUSY,
    SESSION_BUSY_MESSAGE,
    public_answer_failure,
)
from dlightrag.application.answer.execution.assembly import (
    OrchestratorRun,
    prepare_orchestrated_run,
    run_browsing,
)
from dlightrag.application.answer.execution.contracts import (
    AnswerExecutionStore,
    AnswerExecutorSettings,
    CorpusPassageReader,
    RawRetrieval,
    WorkspaceWarmer,
)
from dlightrag.application.answer.execution.driver import (
    AgentRunDriver,
    HumanWaitPause,
    ProducedAnswer,
    RunContext,
)
from dlightrag.application.answer.execution.finish import finish_answer, protected_digests
from dlightrag.application.answer.execution.input import (
    AnswerRunInput,
    pinned_profiles,
    validate_active_answer_input,
)
from dlightrag.application.answer.human_wait_notices import HumanWaitNotifier
from dlightrag.application.answer.model_runtime import AnswerModelRuntime
from dlightrag.application.answer.resources.resolver import (
    AnswerResourceResolver,
    answer_run_resources,
)
from dlightrag.engine.agent.environment.execution import (
    ExecutionMode,
    resolve_execution_adapter,
)
from dlightrag.engine.agent.environment.layers import DeclaredLayers
from dlightrag.engine.agent.environment.sandbox import SandboxProvider
from dlightrag.engine.agent.run.agent_browser.contracts import (
    AgentBrowserBinding,
)
from dlightrag.engine.agent.run.agent_browser.run import RunBrowsing
from dlightrag.engine.agent.run.agentspace import RunAgentspace
from dlightrag.engine.agent.run.bindings import (
    RunToolClaim,
)
from dlightrag.engine.agent.run.composer import Registry, resolve_all
from dlightrag.engine.agent.run.contract import Accepted, RunEnd, RunFacts
from dlightrag.engine.agent.run.effects import FetchedResourceBuffer
from dlightrag.engine.agent.run.execution.agentspace_claim import (
    ClaimedAgentspace,
    claim_run_agentspace,
    stage_run_session_head,
)
from dlightrag.engine.agent.run.execution.close import close_execution_resources
from dlightrag.engine.agent.run.execution.lineage import RunBlobReader
from dlightrag.engine.agent.run.execution.operations import (
    CONNECTION_REVOKED_MESSAGE,
)
from dlightrag.engine.agent.run.execution.restore import (
    lineage_loader,
    restore_run_attachments,
)
from dlightrag.engine.agent.run.lanes import (
    open_lane,
    read_session_view,
    record_fork_point,
)
from dlightrag.engine.agent.run.phases import PREPARING, WAITING_FOR_HUMAN
from dlightrag.engine.agent.run.resources.lineage import LineageResourceLoader
from dlightrag.engine.agent.run.session_notes import (
    SESSION_NOTES_DEGRADED_KEY,
)
from dlightrag.engine.agent.session.fold import (
    PriorTurns,
)
from dlightrag.engine.agent.session.ids import (
    LaneId,
    SessionId,
)
from dlightrag.engine.agent.session.operation import HumanWaitKind
from dlightrag.engine.agent.session.repository import (
    AgentSessionSnapshot,
)
from dlightrag.engine.agent.session.runtime import (
    OperationConflictError,
)
from dlightrag.engine.agent.skill_protection import ProtectedTextIndex
from dlightrag.engine.agent.skills import SkillsBundleFactory
from dlightrag.engine.ai.bindings import (
    MODEL_CONNECTION_REVOKED,
    Bindings,
    BindingsSource,
    ConnectionRevokedError,
)
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.scheduler import model_call_scope
from dlightrag.engine.ai.settings import ChatModelSelector
from dlightrag.engine.ai.telemetry import (
    Observation,
    Telemetry,
    bounded_telemetry_text,
)
from dlightrag.engine.dependencies import (
    DependencyComponent,
    DependencyRetriesExhausted,
    classify_transient_dependency,
    dependency_component_from_checkpoint,
    next_dependency_retry,
)
from dlightrag.engine.rag.retrieval.models import (
    MetadataFilter,
)
from dlightrag.engine.runtime.agentspace import (
    DEFAULT_SESSION_NOTES_LIMITS,
    SessionNotesLimits,
)
from dlightrag.engine.runtime.coordinator import (
    LeaseLostError,
    RunCancellationObserved,
    RunSession,
)
from dlightrag.engine.runtime.errors import (
    IncompatibleActiveRunError,
    RunExecutionError,
)
from dlightrag.engine.runtime.policy import INCOMPATIBLE_ANSWER_RUN_ERROR_KIND
from dlightrag.engine.runtime.records import (
    Deferred,
    RunExecutionOutcome,
    Succeeded,
    WaitingForRepair,
)

logger = logging.getLogger(__name__)
_DEPENDENCY_DEFER_BASE_SECONDS = 5
_DEPENDENCY_DEFER_MAX_SECONDS = 60

type DependencyStateCallback = Callable[[DependencyComponent], None]


@dataclass(slots=True)
class _Attempt:
    """What one attempt of a Run holds that its exit reads: the driver, once there is one, and
    through it the view of the Session the attempt settled, which its Fork Point is taken from."""

    driver: AgentRunDriver | None = None
    human_wait_started: bool = False

    @property
    def settled_snapshot(self) -> AgentSessionSnapshot | None:
        return None if self.driver is None else self.driver.settled_snapshot


class AnswerExecutor:
    """Execute durable Answer runs without composition or storage dependencies."""

    def __init__(
        self,
        *,
        store: AnswerExecutionStore,
        blob_store: RunBlobReader,
        warm: WorkspaceWarmer,
        retrieve: RawRetrieval,
        read_passage: CorpusPassageReader | None = None,
        models: AnswerModelRuntime,
        capabilities: AnswerCapabilityCoordinator,
        resources: AnswerResourceResolver,
        settings: AnswerExecutorSettings,
        telemetry: Telemetry,
        bindings: BindingsSource,
        execution_environment: ExecutionMode = "sandbox",
        agent_layers: DeclaredLayers,
        sandbox: SandboxProvider | None,
        workspace_root: str | None = None,
        session_notes_limits: SessionNotesLimits | None = None,
        working_dir: str = "./dlightrag_storage",
        memory_store: MemoryStore | None = None,
        goal_service: GoalService | None = None,
        modules: Registry,
        skills_bundle_factory: SkillsBundleFactory | None = None,
        protected_index: Callable[[], ProtectedTextIndex] | None = None,
        browser: AgentBrowserBinding | None = None,
        human_wait_notifier: HumanWaitNotifier | None = None,
        now: Callable[[], datetime.datetime] | None = None,
        on_dependency_unavailable: DependencyStateCallback | None = None,
        on_dependency_recovered: DependencyStateCallback | None = None,
    ) -> None:
        self._store = store
        self._blob_store = blob_store
        self._warm = warm
        self._retrieve_result = retrieve
        self._read_passage = read_passage
        self._models = models
        self._capabilities = capabilities
        self._resources = resources
        self._settings = settings
        self._telemetry = telemetry
        #: Where a Run finds the Model Bindings revision it was accepted with (ADR 0127).
        self._bindings = bindings
        self._execution_environment: ExecutionMode = execution_environment
        self._workspace_root_setting = workspace_root
        self._session_notes_limits = session_notes_limits or DEFAULT_SESSION_NOTES_LIMITS
        self._working_dir = working_dir
        self._memory = Memory(memory_store) if memory_store is not None else None
        #: Where a Run's goal round and its current goal are read; ``None`` where the deployment
        #: composes no goals. The goal tools are the Goals Module's.
        self._goal_service = goal_service
        #: The capabilities this process may hold a Run with: a Run is composed with the Modules
        #: it was accepted with, whichever process executes it.
        self._modules = modules
        self._skills_bundle_factory = skills_bundle_factory
        #: The reader's content gate for a text deliverable (ADR 0046); the composition hands
        #: in a lazy accessor so this process builds the index only when one is validated.
        self._protected_index = protected_index
        self._browser = browser
        self._human_wait_notifier = human_wait_notifier
        self._now = now or (lambda: datetime.datetime.now(datetime.UTC))
        self._on_dependency_unavailable = on_dependency_unavailable
        self._on_dependency_recovered = on_dependency_recovered
        self._execution_adapter = resolve_execution_adapter(
            execution_environment, layers=agent_layers, provider=sandbox
        )

    async def aclose(self) -> None:
        """Finish adapter-owned process cleanup after the coordinator stops claims."""
        try:
            if self._execution_adapter is not None:
                await self._execution_adapter.aclose()
        finally:
            if self._browser is not None:
                await self._browser.provider.aclose()

    def validate_active_prepared_input(self, prepared: Mapping[str, Any]) -> None:
        """Validate active durable Answer input: its schema and its context policy."""
        validate_active_answer_input(prepared)

    async def execute(self, session: RunSession) -> RunExecutionOutcome:
        """Execute one claimed run; this is the trace that owns everything the run does."""
        prepared = session.prepared_input if isinstance(session.prepared_input, Mapping) else {}
        query = str(prepared.get("query") or "")
        attempt = _Attempt()
        with model_call_scope((session.owner_id, session.run_id)):
            with self._telemetry.trace(
                session_id=str(prepared.get("agent_session_id") or "") or None,
                user_id=session.owner_id,
            ):
                async with self._telemetry.observe(
                    "run-answer",
                    input={"query": bounded_telemetry_text(query, max_length=2000)},
                    metadata={
                        "run_id": session.run_id,
                        "parent_run_id": prepared.get("parent_run_id"),
                        "workspaces": tuple(prepared.get("workspaces") or ()),
                    },
                ) as run_trace:
                    try:
                        outcome = await self._execute_run(session, run_trace, attempt)
                    except RunCancellationObserved, LeaseLostError:
                        # A cancelled or fenced Run is a terminal outcome a user
                        # asked for, not a failure: name it instead of letting
                        # the generic exception mapping mark the trace ERROR.
                        if session.cancel_requested:
                            await self._record_partial_usage(
                                session, run_trace, attempt, include_answer=True
                            )
                            await self._resolve_human_wait_notice_if_present(session, attempt)
                        run_trace.update(
                            level="DEFAULT",
                            output={
                                "outcome": "cancelled" if session.cancel_requested else "lease_lost"
                            },
                        )
                        await self._record_fork_point(session, run_trace, attempt)
                        raise
                    except asyncio.CancelledError:
                        if session.cancel_requested:
                            # ``cancel_local`` marks the session before interrupting the task;
                            # settle as user cancellation rather than process shutdown requeue.
                            await self._record_partial_usage(
                                session, run_trace, attempt, include_answer=True
                            )
                            await self._resolve_human_wait_notice_if_present(session, attempt)
                            run_trace.update(level="DEFAULT", output={"outcome": "cancelled"})
                            await self._record_fork_point(session, run_trace, attempt)
                            raise RunCancellationObserved from None
                        # Shutdown cancels the task and *requeues* the Run, so this exit
                        # is not a settlement: a point recorded here would outlive the
                        # attempt that never ended, and the requeue clears it anyway.
                        raise
                    except (RunExecutionError, DependencyRetriesExhausted) as exc:
                        # The coordinator terminalizes this Run with the same kind, and
                        # the kind is already classified here; naming it on the root
                        # saves an alert from reading it back out of the message.
                        await self._record_partial_usage(session, run_trace, attempt)
                        await self._resolve_human_wait_notice_if_present(session, attempt)
                        run_trace.update(error_kind=exc.kind)
                        await self._record_fork_point(session, run_trace, attempt)
                        raise
                    except BaseException:
                        # A failure the coordinator will terminalize is still a state
                        # a Fork may branch from: record before it is written.
                        await self._record_partial_usage(session, run_trace, attempt)
                        await self._resolve_human_wait_notice_if_present(session, attempt)
                        await self._record_fork_point(session, run_trace, attempt)
                        raise
                    if isinstance(outcome, Deferred | WaitingForRepair):
                        # The Run keeps its claim and will run again, so its settled
                        # state does not exist yet. Recording the head it happens to
                        # be at would leave a stale branch point behind if the attempt
                        # that does settle could not write its own.
                        return outcome
                    await self._record_fork_point(session, run_trace, attempt)
                    return outcome

    async def _record_partial_usage(
        self,
        session: RunSession,
        run_trace: Observation,
        attempt: _Attempt,
        *,
        include_answer: bool = False,
    ) -> None:
        """Persist cumulative usage (and streamed partial answer text on cancel) onto ``session``."""
        if session.lease_lost:
            return
        partial: dict[str, Any] = {}
        if attempt.driver is not None:
            try:
                usage = await attempt.driver.partial_usage()
            except Exception:  # best-effort accounting never masks the Run's outcome
                logger.debug(
                    "Could not collect partial usage for run %s", session.run_id, exc_info=True
                )
                usage = None
            if usage is not None:
                partial["usage"] = usage
                run_trace.update(usage_details=usage["inclusive_usage_details"])
        if include_answer:
            raw_text = getattr(session, "streamed_text", "")
            if isinstance(raw_text, str) and raw_text:
                partial["answer"] = raw_text
        if partial:
            session.record_partial_result(partial)

    async def _resolve_human_wait_notice_if_present(
        self, session: RunSession, attempt: _Attempt
    ) -> None:
        if self._human_wait_notifier is None:
            return
        if attempt.human_wait_started or (
            isinstance(session.checkpoint, Mapping) and "human_wait" in session.checkpoint
        ):
            await self._human_wait_notifier.wait_resolved(
                owner_id=session.owner_id,
                run_id=session.run_id,
            )

    async def _record_fork_point(
        self, session: RunSession, run_trace: Observation, attempt: _Attempt
    ) -> None:
        """Record where a Fork from this Run branches, from the view its driver settled."""
        await record_fork_point(self._store, session, run_trace, snapshot=attempt.settled_snapshot)

    async def _execute_run(
        self,
        session: RunSession,
        run_trace: Observation,
        attempt: _Attempt,
    ) -> RunExecutionOutcome:
        """Run one attempt and report its product on the run's own trace.

        Only this layer and the terminal site in :meth:`_execute` write the root
        output, and never both: the pipeline reports the Answer it produced, the
        deferral path reports why the attempt ended without one.
        """
        try:
            if session.prepared_input is not None:
                self.validate_active_prepared_input(session.prepared_input)
            outcome = await self._execute(session, run_trace, attempt)
        except IncompatibleActiveRunError as exc:
            raise RunExecutionError(
                INCOMPATIBLE_ANSWER_RUN_ERROR_KIND,
                "This Answer Run uses an incompatible model or execution contract. Start a new Run.",
            ) from exc
        except ConnectionRevokedError as exc:
            raise RunExecutionError(MODEL_CONNECTION_REVOKED, CONNECTION_REVOKED_MESSAGE) from exc
        except (
            asyncio.CancelledError,
            RunCancellationObserved,
            LeaseLostError,
            RunExecutionError,
        ):
            raise
        except OperationConflictError as exc:
            # The Session's one agent lane was taken between admission and acceptance. Nothing of
            # this request ran, so it is retryable and is said so; the client can also send it as a
            # queue while the winning answer works.
            logger.warning(
                "Answer run %s lost the agent lane (%s): %s",
                session.run_id,
                type(exc).__name__,
                exc,
            )
            raise RunExecutionError(SESSION_BUSY, SESSION_BUSY_MESSAGE) from exc
        except Exception as exc:
            component = classify_transient_dependency(exc, component_hint="providers")
            if component is not None:
                await session.check_cancelled()
                # Clear any durable optimistic draft before releasing the
                # Query permit. The same Run and Agent Session resume from
                # their fenced durable state after the bounded delay.
                await session.reset_output()
                checkpoint, delay = next_dependency_retry(
                    session.checkpoint,
                    component,
                    base_seconds=_DEPENDENCY_DEFER_BASE_SECONDS,
                    max_seconds=_DEPENDENCY_DEFER_MAX_SECONDS,
                )
                self._notify_dependency(self._on_dependency_unavailable, component)
                run_trace.update(output={"outcome": "deferred", "component": component})
                return Deferred(
                    checkpoint=checkpoint,
                    next_attempt_at=self._now() + datetime.timedelta(seconds=delay),
                )
            logger.warning(
                "Answer run %s execution failed (%s)",
                session.run_id,
                type(exc).__name__,
            )
            kind, message = public_answer_failure(exc)
            raise RunExecutionError(kind, message) from exc
        recovered = dependency_component_from_checkpoint(session.checkpoint)
        if recovered is not None:
            self._notify_dependency(self._on_dependency_recovered, recovered)
        return outcome

    @staticmethod
    def _notify_dependency(
        callback: DependencyStateCallback | None,
        component: DependencyComponent,
    ) -> None:
        if callback is not None:
            callback(component)

    async def _run_facts(
        self,
        session: RunSession,
        request: AnswerRunInput,
        accepted: Accepted,
        agent_session_id: SessionId,
    ) -> RunFacts:
        """What the Run's Modules read of the world before it composes: its Connections' tools
        under this worker's claim, whether the owner's memory may still be used, and the goal
        round this turn is."""
        claim = RunToolClaim(
            owner_id=session.owner_id,
            run_id=session.run_id,
            worker_id=session.worker_id,
            fencing_epoch=session.fencing_epoch,
            check_cancelled=session.check_cancelled,
        )
        return RunFacts(
            owner_id=session.owner_id,
            run_id=session.run_id,
            session_id=agent_session_id.value,
            lane_id=request.agent_lane_id,
            workspaces=tuple(request.workspaces),
            resolved=await resolve_all(
                self._modules,
                accepted,
                claim,
            ),
        )

    async def _assemble(
        self,
        *,
        session: RunSession,
        request: AnswerRunInput,
        bindings: Bindings,
        accepted: Accepted,
        facts: RunFacts,
        browsing: RunBrowsing | None,
        history: PriorTurns,
        model_profiles: Mapping[ChatModelSelector, ModelProfile],
        fetched_buffer: FetchedResourceBuffer,
        lineage: LineageResourceLoader | None,
    ) -> OrchestratorRun:
        """Assemble the Run from the collaborators this executor holds."""
        notifier = self._human_wait_notifier
        takeover_waiters = 0
        active_takeover_wait_id: str | None = None

        async def _on_takeover_wait(waiting: bool) -> None:
            nonlocal takeover_waiters, active_takeover_wait_id
            if waiting:
                takeover_waiters += 1
                if takeover_waiters != 1:
                    return
                wait_id = f"browser-takeover:{uuid.uuid4()}"
                active_takeover_wait_id = wait_id
                if notifier is not None:
                    await notifier.wait_started(
                        owner_id=session.owner_id,
                        run_id=session.run_id,
                        wait_kind="browser_takeover",
                    )
                await session.emit_tool_event(
                    "human_wait",
                    {
                        "wait_id": wait_id,
                        "wait_kind": "browser_takeover",
                        "prompt": {"reason": "Browser control is held by the user."},
                        "tool_name": "browser",
                    },
                )
            else:
                takeover_waiters = max(0, takeover_waiters - 1)
                if takeover_waiters != 0:
                    return
                wait_id = active_takeover_wait_id or f"browser-takeover:{session.run_id}"
                active_takeover_wait_id = None
                try:
                    await session.emit_tool_event(
                        "human_wait_resolved",
                        {
                            "wait_id": wait_id,
                            "wait_kind": "browser_takeover",
                            "action": "hand_back",
                            "reason": "responded",
                            "tool_name": "browser",
                        },
                    )
                finally:
                    if notifier is not None:
                        await notifier.wait_resolved(
                            owner_id=session.owner_id,
                            run_id=session.run_id,
                        )

        return await prepare_orchestrated_run(
            retrieve_result=self._retrieve_result,
            read_passage=self._read_passage,
            warm=self._warm,
            models_runtime=self._models,
            capabilities=self._capabilities,
            resource_resolver=self._resources,
            settings=self._settings,
            telemetry=self._telemetry,
            protected_index=self._protected_index,
            modules=self._modules,
            bindings=bindings,
            agent_effort=request.effort,
            effort_ceiling=request.effort_ceiling,
            workspaces=list(request.workspaces),
            retrieval=request.retrieval,
            filters=MetadataFilter.model_validate(request.filters) if request.filters else None,
            resources=await answer_run_resources(
                self._blob_store, request, owner_id=session.owner_id
            ),
            fetched_bytes_sink=fetched_buffer.persist,
            resource_identity=request.resource_identity,
            pinned_image_descriptions=request.image_descriptions,
            projected_history=history,
            model_profiles=model_profiles,
            pinned_models=request.pinned_models,
            facts=facts,
            accepted=accepted,
            began=session.started_at,
            timezone=request.timezone,
            lineage_loader=lineage,
            skills=(
                self._skills_bundle_factory(session.owner_id, request.requested_skill)
                if self._skills_bundle_factory is not None
                else None
            ),
            browsing=browsing,
            on_browser_takeover_wait=_on_takeover_wait,
        )

    async def _claim_agentspace(
        self,
        session: RunSession,
        run_trace: Observation,
        agent_session_id: SessionId,
    ) -> ClaimedAgentspace:
        """Bind the Run's Agentspace epoch, and say on its trace if the Session's notes degraded."""
        claimed = await claim_run_agentspace(
            session=session,
            workspace_store=session.execution.workspace_store,
            session_id=agent_session_id.value,
            execution_environment=self._execution_environment,
            workspace_root=self._workspace_root_setting,
            working_dir=self._working_dir,
            session_notes_limits=self._session_notes_limits,
            execution_adapter=self._execution_adapter,
        )
        if claimed.notes.degraded_reason is not None:
            # Memory is not worth failing a Run over, so the degradation is stated
            # where it can be seen instead: the Run's own trace.
            logger.warning(
                "Session notes degraded for run %s: %s",
                session.run_id,
                claimed.notes.degraded_reason,
            )
            run_trace.update(metadata={SESSION_NOTES_DEGRADED_KEY: claimed.notes.degraded_reason})
        return claimed

    async def _finish(
        self,
        context: RunContext,
        driver: AgentRunDriver,
        produced: ProducedAnswer,
        generation_trace: Observation,
        run_trace: Observation,
        query_reasoning_keys: tuple[str, ...],
    ) -> dict[str, Any]:
        """Take what the agent produced to the result the Run stores."""
        return await finish_answer(
            context=context,
            driver=driver,
            produced=produced,
            generation_trace=generation_trace,
            run_trace=run_trace,
            settings=self._settings,
            models=self._models,
            skills_bundle_factory=self._skills_bundle_factory,
            protected_index=self._protected_index,
            shell_confinement=(
                "disabled" if self._execution_adapter is None else self._execution_adapter.state
            ),
            query_reasoning_keys=query_reasoning_keys,
        )

    async def _carry_workspace(
        self,
        session: RunSession,
        request: AnswerRunInput,
        claimed: ClaimedAgentspace,
        bound: RunAgentspace,
        agent_session_id: SessionId,
    ) -> None:
        """Stage the Session head this attempt carries on, and archive a completed goal."""
        if claimed.head_target is not None:
            await stage_run_session_head(
                session=session,
                bound=bound,
                target=claimed.head_target,
                workspace_store=session.execution.workspace_store,
            )
        await archive_completed_goal(
            session=session,
            bound=bound,
            session_id=agent_session_id.value,
            goal_service=self._goal_service,
            protected_digests=protected_digests(self._skills_bundle_factory, session, request),
            protected_index=self._protected_index,
        )

    async def _execute(
        self, session: RunSession, run_trace: Observation, attempt: _Attempt
    ) -> RunExecutionOutcome:
        request = AnswerRunInput.from_prepared_input(session.prepared_input)
        bindings = await self._bindings.at(request.model_bindings_revision)
        # Said once, before anything is generated: what the trace reports of the answering role
        # is what this Run was prepared with, and reading it later opens nothing.
        query_reasoning_keys = bindings.options("query").raw_agentic_reasoning_keys
        model_profiles = pinned_profiles(request.pinned_models)
        agent_session_id = SessionId(request.agent_session_id)
        agent_lane_id = LaneId(request.agent_lane_id)
        repository = session.execution.session_repository
        view = await read_session_view(self._store, session, request, repository)
        has_agent_history = bool(view.messages)
        await session.enter_phase(PREPARING)
        # A Session's history is folded where it is sent: the agent folds its own, so only a
        # Session with none is answered from the history the Run was accepted with.
        projected_history = (
            PriorTurns()
            if has_agent_history
            else PriorTurns(
                [dict(message) for message in request.history],
                episodic_summary=request.episodic_summary,
            )
        )
        plan = request.agent_run_plan
        accepted = Accepted(prepared=session.prepared_input or {}, plan=plan)
        fetched_buffer = FetchedResourceBuffer()
        facts = await self._run_facts(session, request, accepted, agent_session_id)
        lineage = lineage_loader(
            self._store,
            self._blob_store,
            session,
            agent_session_id,
            adoption=self._settings.lineage_adoption,
        )
        browsing = run_browsing(self._browser, session)
        agent_browser = None if browsing is None else browsing.browser
        try:
            run = await self._assemble(
                session=session,
                request=request,
                bindings=bindings,
                accepted=accepted,
                facts=facts,
                browsing=browsing,
                history=projected_history,
                model_profiles=model_profiles,
                fetched_buffer=fetched_buffer,
                lineage=lineage,
            )
        except BaseException:
            if agent_browser is not None:
                await agent_browser.aclose()
            raise
        cancel_children_on_exit = False
        lease_lost = False
        bound: RunAgentspace | None = None
        try:
            try:
                attachments = await restore_run_attachments(
                    self._store,
                    self._blob_store,
                    session,
                    registry=run.registry,
                    image_budget=run.image_budget,
                    selected_snapshot=view.selected,
                    authoritative_messages=view.messages,
                )
                context = RunContext(
                    session=session,
                    request=request,
                    plan=plan,
                    bindings=bindings,
                    run=run,
                    repository=repository,
                    session_id=agent_session_id,
                    lane_id=agent_lane_id,
                    canonical_snapshot=view.canonical,
                    attachments=attachments,
                    lineage=lineage,
                    store=self._store,
                    blob_store=self._blob_store,
                    telemetry=self._telemetry,
                    memory=self._memory,
                    may_recall=recall_allowed(facts),
                )
                notifier = self._human_wait_notifier

                async def _on_human_wait_started(wait_kind: HumanWaitKind) -> None:
                    attempt.human_wait_started = True
                    if notifier is not None:
                        await notifier.wait_started(
                            owner_id=session.owner_id,
                            run_id=session.run_id,
                            wait_kind=wait_kind,
                        )

                async def _on_human_wait_resolved(_wait_id: str) -> None:
                    if notifier is not None:
                        await notifier.wait_resolved(
                            owner_id=session.owner_id,
                            run_id=session.run_id,
                        )

                driver = AgentRunDriver(
                    context,
                    agent_browser=agent_browser,
                    fetched_buffer=fetched_buffer,
                    on_human_wait_started=_on_human_wait_started,
                    on_human_wait_resolved=(
                        _on_human_wait_resolved if notifier is not None else None
                    ),
                    now=self._now,
                )
                attempt.driver = driver
                await open_lane(repository, session, request, view)
                claimed = await self._claim_agentspace(session, run_trace, agent_session_id)
                bound = claimed.bound
                async with self._telemetry.observe(
                    "generate-answer",
                    metadata={
                        "history_messages": len(view.messages)
                        if has_agent_history
                        else len(request.history),
                        "query_image_count": run.current_image_count,
                        "semantic_highlights": request.semantic_highlights,
                    },
                ) as generation_trace:
                    produced = await driver.run(claimed)
                    if isinstance(produced, HumanWaitPause):
                        run_trace.update(
                            output={
                                "outcome": "waiting_for_human",
                                "wait_id": produced.wait_id,
                                "wait_kind": produced.wait_kind,
                            }
                        )
                        return Deferred(
                            checkpoint={
                                "human_wait": {
                                    "wait_id": produced.wait_id,
                                    "wait_kind": produced.wait_kind,
                                    "prompt": dict(produced.prompt_payload),
                                    "expires_at": produced.expires_at.astimezone(
                                        datetime.UTC
                                    ).isoformat(),
                                    "call_id": produced.call_id,
                                    "tool_name": produced.tool_name,
                                }
                            },
                            next_attempt_at=produced.expires_at,
                            phase=WAITING_FOR_HUMAN,
                        )
                    stored = await self._finish(
                        context, driver, produced, generation_trace, run_trace, query_reasoning_keys
                    )
                    if bound is not None:
                        await self._carry_workspace(
                            session, request, claimed, bound, agent_session_id
                        )
                    return Succeeded(stored)
            except BaseException as exc:
                lease_lost = isinstance(exc, LeaseLostError) or bool(
                    getattr(session, "lease_lost", False)
                )
                cancel_children_on_exit = not lease_lost and not (
                    isinstance(exc, asyncio.CancelledError) and not session.cancel_requested
                )
                raise
        finally:
            lease_lost = lease_lost or bool(getattr(session, "lease_lost", False))
            if attempt.driver is not None:
                await attempt.driver.settle(
                    cancel_children=cancel_children_on_exit and not lease_lost,
                    lease_lost=lease_lost,
                )
                lease_lost = lease_lost or bool(getattr(session, "lease_lost", False))
            await close_execution_resources(
                run.registry,
                agent_browser,
                partial(run.orchestrator.close_modules, RunEnd(lease_lost=lease_lost)),
                None if bound is None else bound.environment,
            )


__all__ = [
    "AnswerExecutor",
]
