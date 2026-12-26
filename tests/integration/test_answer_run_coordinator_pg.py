# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Integration tests for the durable Answer coordinator on PostgreSQL.

Exercises the coordinator against the real fenced repository: claim, durable
Session progress, process restart from committed Session state, gap-free event
replay across a reconnect, observed cancellation, graceful-shutdown requeue,
and Session Entry/register round trips through JSONB.

Every test runs inside a throwaway database created and dropped per test, so the
configured administrative database is never mutated. Connection settings come
from the shared integration-test PostgreSQL environment; skipped if unavailable.
"""

import asyncio
import base64
import datetime
import io
import json
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any, cast

import asyncpg
import pytest

from dlightrag._compose import _compose
from dlightrag.adapters.postgres.answer import session_repository as pg_session_repository
from dlightrag.adapters.postgres.answer.session_repository import PGAgentSessionRepository
from dlightrag.adapters.postgres.runtime.run_blob_store import PGRunBlobStore
from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
from dlightrag.adapters.postgres.web.web_conversations import PGWebConversationStore
from dlightrag.agent_modules.artifacts.publication import ArtifactIssue, PublicationPlan
from dlightrag.agent_modules.artifacts.tools import attach_artifact_tool
from dlightrag.agent_modules.connections.module import ConnectionsModule, ConnectionsResolved
from dlightrag.agent_modules.resources.tools import make_resource_reader
from dlightrag.application.answer.context import ContextAssembler
from dlightrag.application.answer.execution import driver as driver_module
from dlightrag.application.answer.execution import executor as answer_executor_module
from dlightrag.application.answer.execution import finish as finish_module
from dlightrag.application.answer.execution.assembly import OrchestratorRun
from dlightrag.application.answer.execution.executor import AnswerExecutor
from dlightrag.application.answer.execution.input import (
    AnswerRunInput,
    PinnedModelProfile,
    model_reasoning_settings,
    new_resource_identity,
)
from dlightrag.application.answer.resources.resolver import AnswerResourceResolver
from dlightrag.application.application import Application
from dlightrag.application.config.sections import (
    DlightragConfig,
    LaneRuntimeConfig,
    RuntimeConfig,
)
from dlightrag.application.settings.projections import (
    answer_executor_settings,
    answer_resource_settings,
)
from dlightrag.engine.agent.environment.access import AccessScheduler
from dlightrag.engine.agent.environment.layers import DeclaredLayers
from dlightrag.engine.agent.run.agent_browser.contracts import (
    AgentBrowserBinding,
    BrowserHolder,
    BrowserProvider,
)
from dlightrag.engine.agent.run.children.subagents import SubagentHost
from dlightrag.engine.agent.run.contract import RunFacts
from dlightrag.engine.agent.run.images import RunImageBudget
from dlightrag.engine.agent.run.orchestrator import RunOrchestrator
from dlightrag.engine.agent.run.published_artifacts import PublicationLimits
from dlightrag.engine.agent.run.resources.lineage import LINEAGE_ADOPTION_KIND
from dlightrag.engine.agent.run.resources.models import ResourceInput
from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
from dlightrag.engine.agent.session.entries import ToolResultMessageEntry, UserMessageEntry
from dlightrag.engine.agent.session.fold import PriorTurns
from dlightrag.engine.agent.session.ids import EntryId, LaneId, SessionId
from dlightrag.engine.agent.session.operation import OperationCancelled
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.session.registers import (
    LaneHead,
    LaneState,
    OperationStateRegister,
    SetRegister,
)
from dlightrag.engine.agent.session.transactions import (
    RegisterExpectation,
    SessionTransaction,
    TransactionCommit,
)
from dlightrag.engine.agent.tools.contracts import (
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.agent.tools.files import ResourceReadRequest
from dlightrag.engine.ai.capacity import CONTEXT_POLICY_REVISION, ModelProfile
from dlightrag.engine.ai.fingerprints import ModelInvocationFingerprint
from dlightrag.engine.ai.messages import AssistantTurn, ToolCall
from dlightrag.engine.ai.settings import CHAT_MODEL_SELECTORS, MODEL_ROLE_NAMES, ModelSettings
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.evidence.model import EVIDENCE_SCHEMA_REVISION
from dlightrag.engine.rag.retrieval.results import (
    RetrievalResult,
)
from dlightrag.engine.runtime.coordinator import (
    RunCoordinator,
    RunSession,
)
from dlightrag.engine.runtime.records import (
    RunExecutionOutcome,
    Succeeded,
    run_request_fingerprint,
)
from tests.conftest import FingerprintingRunStore
from tests.support.agent_browser import (
    FakeLease,
    FakeProvider,
    browser_settings,
    idle_accounts_binding,
    inert_browsing,
)
from tests.support.assembly import stand_in_for_assembly
from tests.support.dns import public_dns
from tests.support.host_sandbox import HostSandboxProvider
from tests.support.model_connections import StaticBindings, static_source
from tests.support.modules import ACCEPTED, PORTLESS_MODULES, corpus_hosts
from tests.support.pg import (
    PG_CONN_KWARGS,
    drop_database,
    notification_hub,
    skip_without_postgres,
)
from tests.support.reader_gate import reader_of
from tests.support.resources import png
from tests.support.resources import tools as resource_tools
from tests.unit.conftest import answer_image_policy

pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
]

_PG_CONN_KWARGS: dict[str, Any] = PG_CONN_KWARGS

_OWNER = "owner-alpha"
_REQUEST: dict[str, Any] = {
    "query": "why",
    "workspaces": ["default"],
    "agent_session_id": "00000000-0000-7000-8000-000000000001",
    "agent_lane_id": "main",
}
_REQUEST_FINGERPRINT = run_request_fingerprint(_REQUEST)
_VISUAL_B64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake-corpus-visual").decode("ascii")
#: What the Session holds of a turn whose agent searched the knowledge base once and answered.
_ONE_SEARCH_THEN_THE_ANSWER = [
    "user_message",
    "assistant_message",
    "tool_result",
    "assistant_message",
]


def _answer_run_input(agent_run_plan: AgentRunPlan | None = None) -> AnswerRunInput:
    bindings = StaticBindings()
    return AnswerRunInput(
        query="why",
        workspaces=("default",),
        pinned_models=tuple(
            PinnedModelProfile(
                role=role,
                fingerprint=ModelInvocationFingerprint(
                    "openai", f"test-{role}-model", None, "chat_completion"
                ),
                profile=ModelProfile(context_window_tokens=1_000_000),
                reasoning_settings=model_reasoning_settings(bindings.options(role)),
            )
            for role in CHAT_MODEL_SELECTORS
        ),
        context_policy_revision=CONTEXT_POLICY_REVISION,
        model_bindings_revision=bindings.revision,
        evidence_schema_revision=EVIDENCE_SCHEMA_REVISION,
        idempotency_fingerprint="public-request-hash",
        resource_identity=new_resource_identity(),
        agent_session_id="00000000-0000-7000-8000-000000000001",
        agent_lane_id="main",
        agent_run_plan=agent_run_plan or _default_plan(),
    )


def _answer_run_request(*, agent_run_plan: AgentRunPlan | None = None) -> dict[str, Any]:
    """The request a Run is created with: accepted on ``agent_run_plan``, or on the tools
    ``_orchestrator`` composes when a test is not about its own."""
    return _answer_run_input(agent_run_plan).as_request()


@pytest.fixture
async def store() -> AsyncIterator[FingerprintingRunStore]:
    await skip_without_postgres()

    db_name = f"dlightrag_runtime_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(**_PG_CONN_KWARGS)
    try:
        await admin.execute(f'CREATE DATABASE "{db_name}"')
    finally:
        await admin.close()

    pool = await asyncpg.create_pool(
        **{**_PG_CONN_KWARGS, "database": db_name}, min_size=1, max_size=8
    )
    try:
        assert pool is not None
        async with notification_hub(pool) as hub:
            created = FingerprintingRunStore(pool=pool, notifications=hub)
            await created.initialize()
            # Establish the complete operational schema exactly as a real process does.
            await PGWebConversationStore(pool=pool, run_store=created).initialize()
            yield created
    finally:
        if pool is not None:
            await pool.close()
        await drop_database(db_name)


class _Executor:
    def __init__(self, body: Any) -> None:
        self._body = body

    async def execute(self, session: RunSession) -> RunExecutionOutcome:
        return await self._body(session)


async def _settle(predicate: Any, *, timeout: float = 10.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if await predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition never became true")


async def _wait_for_status(
    store: PGRunStore,
    *,
    owner_id: str,
    run_id: str,
    status: str,
    timeout: float = 10.0,
) -> Any:
    async def _check() -> bool:
        run = await store.get_run(owner_id=owner_id, run_id=run_id)
        return run is not None and run.status == status

    await _settle(_check, timeout=timeout)
    run = await store.get_run(owner_id=owner_id, run_id=run_id)
    assert run is not None
    return run


def _newest_tool_text(messages: Any) -> str:
    """Return the newest Tool result's text from one provider request.

    A Tool's own observation is what these controlled providers act on, and it is not
    necessarily the request's last message: what the Run composes for its request, such as the
    visual lane of a found image, comes after the transcript.
    """
    for message in reversed(list(messages or ())):
        if isinstance(message, dict) and message.get("role") == "tool":
            return str(message.get("content") or "")
    return ""


def _status_is(store: PGRunStore, run_id: str, status: str) -> Any:
    async def _check() -> bool:
        run = await store.get_run(owner_id=_OWNER, run_id=run_id)
        return run is not None and run.status == status

    return _check


class _AsyncChildProvider:
    """Controlled provider for the real parent/Child Agent composition."""

    def __init__(
        self,
        *,
        resumed_parent: bool = False,
        fail_children: bool = False,
        child_evidence: bool = False,
    ) -> None:
        self.resumed_parent = resumed_parent
        self.fail_children = fail_children
        self.child_evidence = child_evidence
        self.release_children = asyncio.Event()
        self.children_started = asyncio.Event()
        self.parent_progressed = asyncio.Event()
        self.parent_notification_started = asyncio.Event()
        self.parent_calls = 0
        self.child_calls = 0

    async def __call__(self, **kwargs: Any) -> AssistantTurn:
        tools = kwargs.get("tools") or ()
        names = {str(tool.name) for tool in tools}
        if "spawn_agent" not in names:
            self.child_calls += 1
            messages = kwargs.get("messages") or ()
            has_tool_result = any(
                isinstance(message, dict) and message.get("role") == "tool" for message in messages
            )
            if self.child_calls >= 2:
                self.children_started.set()
            if self.fail_children:
                raise RuntimeError("controlled child provider failure")
            if self.child_evidence and not has_tool_result:
                await self.release_children.wait()
                return AssistantTurn(
                    text="",
                    tool_calls=(
                        ToolCall(
                            id=f"child-search-{self.child_calls}",
                            name="search_knowledge_base",
                            arguments={"query": "durable child evidence"},
                        ),
                    ),
                    stop_reason="tool_use",
                    usage_details={"input_tokens": 2, "output_tokens": 1},
                )
            if not self.child_evidence:
                await self.release_children.wait()
            return AssistantTurn(
                text=f"child finding {self.child_calls}",
                tool_calls=(),
                stop_reason="stop",
                usage_details={"input_tokens": 2, "output_tokens": 1},
            )

        self.parent_calls += 1
        if not self.resumed_parent and self.parent_calls == 1:
            return AssistantTurn(
                text="",
                tool_calls=(
                    ToolCall(
                        id="spawn-investigations",
                        name="spawn_agent",
                        arguments={
                            "children": [
                                {"objective": "investigation one"},
                                {"objective": "investigation two"},
                            ]
                        },
                    ),
                ),
                stop_reason="tool_use",
                usage_details={"input_tokens": 3, "output_tokens": 1},
            )
        if not self.resumed_parent and self.parent_calls == 2:
            self.parent_progressed.set()
            return AssistantTurn(
                text="parent completed useful independent analysis",
                tool_calls=(),
                stop_reason="stop",
                usage_details={"input_tokens": 4, "output_tokens": 2},
            )
        self.parent_notification_started.set()
        return AssistantTurn(
            text="parent synthesis after child settlement",
            tool_calls=(),
            stop_reason="stop",
            usage_details={"input_tokens": 5, "output_tokens": 2},
        )


class _CancelPendingChildProvider:
    def __init__(self) -> None:
        self.parent_calls = 0
        self.child_tool_started = asyncio.Event()
        self._block_tool = asyncio.Event()

    async def __call__(self, **kwargs: Any) -> AssistantTurn:
        tools = kwargs.get("tools") or ()
        names = {str(tool.name) for tool in tools}
        if "spawn_agent" not in names:
            return AssistantTurn(
                text="",
                tool_calls=(
                    ToolCall(
                        id="pending-child-search",
                        name="search_knowledge_base",
                        arguments={"query": "pending child effect"},
                    ),
                ),
                stop_reason="tool_use",
            )

        self.parent_calls += 1
        if self.parent_calls == 1:
            return AssistantTurn(
                text="",
                tool_calls=(
                    ToolCall(
                        id="spawn-pending-child",
                        name="spawn_agent",
                        arguments={"children": [{"objective": "pending child"}]},
                    ),
                ),
                stop_reason="tool_use",
            )
        if self.parent_calls == 2:
            await self.child_tool_started.wait()
            last_content = _newest_tool_text(kwargs["messages"])
            child_id = next(
                token.strip(".,;:()[]{}")
                for token in last_content.split()
                if len(token.strip(".,;:()[]{}")) == 36
                and token.strip(".,;:()[]{}").count("-") == 4
            )
            return AssistantTurn(
                text="",
                tool_calls=(
                    ToolCall(
                        id="cancel-pending-child",
                        name="cancel_subagent",
                        arguments={"child_session_id": child_id},
                    ),
                ),
                stop_reason="tool_use",
            )
        return AssistantTurn(
            text="parent cancelled the active child coherently",
            tool_calls=(),
            stop_reason="stop",
        )

    async def retrieve(self, _query: str) -> RetrievalResult:
        self.child_tool_started.set()
        await self._block_tool.wait()
        raise AssertionError("blocked child retrieval should be cancelled")


class _InteractiveGuidanceProvider:
    """Parent wait_subagent wakes on a durable child question in real composition."""

    def __init__(self) -> None:
        self.parent_calls = 0
        self.child_calls = 0
        self.wait_text = ""
        self.child_reply = ""

    async def __call__(self, **kwargs: Any) -> AssistantTurn:
        tools = kwargs.get("tools") or ()
        names = {str(tool.name) for tool in tools}
        messages = kwargs.get("messages") or ()
        if "spawn_agent" not in names:
            self.child_calls += 1
            if "ask_parent" not in names:
                raise AssertionError("interactive child lost ask_parent")
            has_tool_result = any(
                isinstance(message, dict) and message.get("role") == "tool" for message in messages
            )
            if not has_tool_result:
                return AssistantTurn(
                    text="",
                    tool_calls=(
                        ToolCall(
                            id="ask-parent",
                            name="ask_parent",
                            arguments={"question": "Which source should I prioritize?"},
                        ),
                    ),
                    stop_reason="tool_use",
                    usage_details={"input_tokens": 2, "output_tokens": 1},
                )
            self.child_reply = _newest_tool_text(messages)
            return AssistantTurn(
                text="child used the official report",
                tool_calls=(),
                stop_reason="stop",
                usage_details={"input_tokens": 2, "output_tokens": 1},
            )

        self.parent_calls += 1
        if self.parent_calls == 1:
            return AssistantTurn(
                text="",
                tool_calls=(
                    ToolCall(
                        id="spawn-guidance-child",
                        name="spawn_agent",
                        arguments={"children": [{"objective": "investigate sources"}]},
                    ),
                ),
                stop_reason="tool_use",
                usage_details={"input_tokens": 3, "output_tokens": 1},
            )
        last_content = _newest_tool_text(messages)
        if self.parent_calls == 2:
            child_id = next(
                token.strip(".,;:()[]{}")
                for token in last_content.split()
                if len(token.strip(".,;:()[]{}")) == 36
                and token.strip(".,;:()[]{}").count("-") == 4
            )
            return AssistantTurn(
                text="",
                tool_calls=(
                    ToolCall(
                        id="wait-guidance-child",
                        name="wait_subagent",
                        arguments={"child_session_id": child_id},
                    ),
                ),
                stop_reason="tool_use",
                usage_details={"input_tokens": 3, "output_tokens": 1},
            )
        if "request_id=" in last_content and "reply_subagent" in names:
            self.wait_text = last_content
            request_id = last_content.split("request_id=", 1)[1].split(")", 1)[0].strip()
            return AssistantTurn(
                text="",
                tool_calls=(
                    ToolCall(
                        id="reply-guidance-child",
                        name="reply_subagent",
                        arguments={"request_id": request_id, "content": "Use the official report."},
                    ),
                ),
                stop_reason="tool_use",
                usage_details={"input_tokens": 4, "output_tokens": 1},
            )
        return AssistantTurn(
            text="parent synthesized after the child question",
            tool_calls=(),
            stop_reason="stop",
            usage_details={"input_tokens": 5, "output_tokens": 2},
        )


def _orchestrator(
    model: Any,
    *,
    retrieve: Any = None,
) -> RunOrchestrator:
    """The agent a Run executes: ``model`` answers its calls, and its knowledge base serves
    ``retrieve``."""
    profile = ModelProfile(context_window_tokens=1_000_000)
    return RunOrchestrator(
        modules=PORTLESS_MODULES,
        accepted=ACCEPTED,
        hosts=corpus_hosts(retrieve or _retrieve_visual),
        context_factory=ContextAssembler,
        model_func=model,
        model_profile=profile,
        telemetry=NOOP_TELEMETRY,
        subagent_host=SubagentHost(),
    )


def _plan_of(orchestrator: RunOrchestrator) -> AgentRunPlan:
    """The Plan a Run is accepted with when it is executed by ``orchestrator``."""
    return AgentRunPlan.from_tools(
        orchestrator.prepare_run("why").tools,
        model_role="query",
        context_policy_revision=CONTEXT_POLICY_REVISION,
    )


def _default_plan() -> AgentRunPlan:
    return _plan_of(_orchestrator(_cited_answer()))


async def test_session_turn_survives_a_new_worker(store: FingerprintingRunStore) -> None:
    creation = await store.create_run(
        owner_id=_OWNER,
        request=_REQUEST,
        idempotency_fingerprint=_REQUEST_FINGERPRINT,
    )
    run_id = creation.run.run_id
    seen: list[int] = []

    from dlightrag.engine.agent.session.entries import AssistantMessageEntry
    from dlightrag.engine.agent.session.ids import EntryId, LaneId, SessionId
    from dlightrag.engine.agent.session.registers import LaneHead, LaneState, SetRegister
    from dlightrag.engine.agent.session.transactions import (
        RegisterExpectation,
        SessionTransaction,
    )

    async def body(session: RunSession) -> RunExecutionOutcome:
        repository = session.execution.session_repository
        assert session.prepared_input is not None
        session_id = SessionId(str(session.prepared_input["agent_session_id"]))
        snapshot = await repository.load(session_id)
        seen.append(snapshot.commit_sequence)
        if snapshot.commit_sequence == 0:
            entry = AssistantMessageEntry(
                entry_id=EntryId.new(),
                session_id=session_id,
                timestamp=datetime.datetime.now(datetime.UTC),
                content="searched",
                stop_reason="stop",
            )
            head = LaneHead(LaneId.main(), entry.entry_id)
            state = LaneState(LaneId.main())
            committed = await repository.transact(
                session_id=session_id,
                fencing_epoch=session.execution.fencing_epoch,
                transaction=SessionTransaction.from_parts(
                    entries=[entry],
                    register_writes=[SetRegister(head), SetRegister(state)],
                    expectations=[
                        RegisterExpectation(head.ref, None),
                        RegisterExpectation(state.ref, None),
                    ],
                ),
            )
            assert committed.__class__.__name__ == "TransactionCommit"
            await asyncio.sleep(30)
        return Succeeded({"answer": "second attempt", "turns": snapshot.commit_sequence})

    first = RunCoordinator(
        store=store,
        executors={"answer": _Executor(body)},
        query_worker_concurrency=1,
        corpus_mutation_worker_concurrency=1,
    )
    await first.start()
    await _settle(_session_committed(store, run_id))
    await first.aclose()

    second = RunCoordinator(
        store=store,
        executors={"answer": _Executor(body)},
        query_worker_concurrency=1,
        corpus_mutation_worker_concurrency=1,
    )
    await second.start()
    try:
        await _settle(_status_is(store, run_id, "succeeded"))
    finally:
        await second.aclose()

    run = await store.get_run(owner_id=_OWNER, run_id=run_id)
    assert run is not None
    assert run.durable_progress_version == 1
    assert run.result == {"answer": "second attempt", "turns": 1}
    assert seen == [0, 1]


def _session_committed(store: PGRunStore, run_id: str) -> Any:
    async def _check() -> bool:
        run = await store.get_run(owner_id=_OWNER, run_id=run_id)
        return run is not None and run.durable_progress_version == 1

    return _check


async def test_the_coordinator_applies_retention_without_an_execution_slot(
    store: FingerprintingRunStore,
) -> None:
    """Every run-owning process trims expired event logs and prunes expired runs."""
    expired = await store.create_run(
        owner_id=_OWNER,
        request=_REQUEST,
        idempotency_fingerprint=_REQUEST_FINGERPRINT,
    )
    live_request = {**_REQUEST, "query": "recent"}
    live = await store.create_run(
        owner_id=_OWNER,
        request=live_request,
        idempotency_fingerprint=run_request_fingerprint(live_request),
    )
    for creation in (expired, live):
        claim = await store.claim_next(worker_id="retention-setup")
        assert claim is not None
        await store.finish_success(
            owner_id=_OWNER,
            run_id=claim.run.run_id,
            worker_id="retention-setup",
            fencing_epoch=claim.run.fencing_epoch,
            result={"answer": creation.run.run_id},
        )
    pool = store._operation_pool  # noqa: SLF001 - backdating is test-only setup
    assert pool is not None
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE dlightrag_runs SET finished_at = NOW() - INTERVAL '370 days', "
            "purge_after = NOW() - INTERVAL '5 days' WHERE run_id = $1",
            uuid.UUID(expired.run.run_id),
        )

    held = asyncio.Event()

    async def body(session: RunSession) -> RunExecutionOutcome:
        await held.wait()
        return Succeeded({"answer": "held"})

    coordinator = RunCoordinator(
        store=store,
        executors={"answer": _Executor(body)},
        query_worker_concurrency=1,
        corpus_mutation_worker_concurrency=1,
        maintenance_seconds=0.05,
    )
    await coordinator.start()
    try:

        async def _pruned() -> bool:
            return await store.get_run(owner_id=_OWNER, run_id=expired.run.run_id) is None

        await _settle(_pruned)
    finally:
        held.set()
        await coordinator.aclose()

    survivor = await store.get_run(owner_id=_OWNER, run_id=live.run.run_id)
    assert survivor is not None
    assert survivor.events_trimmed_at is None


async def test_graceful_shutdown_requeues_without_crash_recovery(
    store: FingerprintingRunStore,
) -> None:
    creation = await store.create_run(
        owner_id=_OWNER,
        request=_REQUEST,
        idempotency_fingerprint=_REQUEST_FINGERPRINT,
    )
    run_id = creation.run.run_id
    running = asyncio.Event()

    async def body(session: RunSession) -> RunExecutionOutcome:
        running.set()
        await asyncio.sleep(30)
        return Succeeded({"answer": "unreachable"})

    coordinator = RunCoordinator(
        store=store,
        executors={"answer": _Executor(body)},
        query_worker_concurrency=1,
        corpus_mutation_worker_concurrency=1,
    )
    await coordinator.start()
    await asyncio.wait_for(running.wait(), timeout=10)
    await coordinator.aclose()

    run = await store.get_run(owner_id=_OWNER, run_id=run_id)
    assert run is not None
    assert run.status == "queued"
    assert run.reclaims_without_progress == 0
    assert run.lease_owner is None


async def test_reconnecting_subscriber_replays_without_gaps_or_duplicates(
    store: FingerprintingRunStore,
) -> None:
    creation = await store.create_run(
        owner_id=_OWNER,
        request=_REQUEST,
        idempotency_fingerprint=_REQUEST_FINGERPRINT,
    )
    run_id = creation.run.run_id

    async def body(session: RunSession) -> RunExecutionOutcome:
        await session.enter_phase("generating")
        await session.emit_token("hello ")
        await session.flush_tokens()
        await session.emit_token("world")
        await session.flush_tokens()
        return Succeeded({"answer": "hello world"})

    coordinator = RunCoordinator(
        store=store,
        executors={"answer": _Executor(body)},
        query_worker_concurrency=1,
        corpus_mutation_worker_concurrency=1,
    )
    await coordinator.start()
    try:
        await _settle(_status_is(store, run_id, "succeeded"))
        first: list[int] = []
        async for event in coordinator.subscribe(owner_id=_OWNER, run_id=run_id):
            first.append(event.sequence)
            if len(first) == 2:
                break
        second = [
            event.sequence
            async for event in coordinator.subscribe(
                owner_id=_OWNER, run_id=run_id, after_sequence=first[-1]
            )
        ]
    finally:
        await coordinator.aclose()

    assert first == [1, 2]
    assert second == [3, 4]
    events = await store.read_event_page(owner_id=_OWNER, run_id=run_id)
    assert [event.event_type for event in events] == ["progress", "token", "token", "done"]


async def test_running_run_observes_cancellation_and_commits_cancelled(
    store: FingerprintingRunStore,
) -> None:
    creation = await store.create_run(
        owner_id=_OWNER,
        request=_REQUEST,
        idempotency_fingerprint=_REQUEST_FINGERPRINT,
    )
    run_id = creation.run.run_id
    started = asyncio.Event()

    async def body(session: RunSession) -> RunExecutionOutcome:
        started.set()
        for _ in range(2000):
            await session.check_cancelled()
            await asyncio.sleep(0.01)
        return Succeeded({"answer": "unreachable"})

    coordinator = RunCoordinator(
        store=store,
        executors={"answer": _Executor(body)},
        query_worker_concurrency=1,
        corpus_mutation_worker_concurrency=1,
        heartbeat_seconds=0.05,
    )
    await coordinator.start()
    try:
        await asyncio.wait_for(started.wait(), timeout=10)
        outcome = await store.request_cancellation(owner_id=_OWNER, run_id=run_id)
        assert outcome.outcome == "pending"
        await _settle(_status_is(store, run_id, "cancelled"))
    finally:
        await coordinator.aclose()

    events = await store.read_event_page(owner_id=_OWNER, run_id=run_id)
    assert events[-1].event_type == "done"
    assert events[-1].payload == {"status": "cancelled"}


async def test_accepted_cancellation_wins_coordinator_failure_settlement(
    store: FingerprintingRunStore,
) -> None:
    creation = await store.create_run(
        owner_id=_OWNER,
        request=_REQUEST,
        idempotency_fingerprint=_REQUEST_FINGERPRINT,
    )
    run_id = creation.run.run_id
    started = asyncio.Event()
    fail = asyncio.Event()

    async def body(session: RunSession) -> RunExecutionOutcome:
        started.set()
        await fail.wait()
        raise RuntimeError("provider internals must not win cancellation")

    coordinator = RunCoordinator(
        store=store,
        executors={"answer": _Executor(body)},
        query_worker_concurrency=1,
        corpus_mutation_worker_concurrency=1,
    )
    await coordinator.start()
    try:
        await asyncio.wait_for(started.wait(), timeout=10)
        outcome = await store.request_cancellation(owner_id=_OWNER, run_id=run_id)
        assert outcome.outcome == "pending"
        fail.set()
        await _settle(_status_is(store, run_id, "cancelled"))
    finally:
        fail.set()
        await coordinator.aclose()

    record = await store.get_run(owner_id=_OWNER, run_id=run_id)
    assert record is not None
    assert record.error_kind is None
    assert record.error_message is None
    events = await store.read_event_page(owner_id=_OWNER, run_id=run_id)
    assert [(event.event_type, event.payload) for event in events] == [
        ("done", {"status": "cancelled"})
    ]


async def test_session_round_trips_through_jsonb(store: FingerprintingRunStore) -> None:
    creation = await store.create_run(
        owner_id=_OWNER,
        request=_REQUEST,
        idempotency_fingerprint=_REQUEST_FINGERPRINT,
    )
    run_id = creation.run.run_id
    claimed = await store.claim_next(worker_id="worker-1")
    assert claimed is not None
    repository = claimed.execution.session_repository

    from dlightrag.engine.agent.session.entries import AssistantMessageEntry, UserMessageEntry
    from dlightrag.engine.agent.session.fold import fold_entries
    from dlightrag.engine.agent.session.ids import EntryId, LaneId, SessionId
    from dlightrag.engine.agent.session.registers import LaneHead, LaneState, SetRegister
    from dlightrag.engine.agent.session.transactions import (
        RegisterExpectation,
        SessionTransaction,
    )

    assert creation.run.prepared_input is not None
    session_id = SessionId(str(creation.run.prepared_input["agent_session_id"]))
    user_entry_id = EntryId.new()
    entries = [
        UserMessageEntry(
            entry_id=user_entry_id,
            session_id=session_id,
            timestamp=datetime.datetime.now(datetime.UTC),
            content="question",
        ),
        AssistantMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            parent_entry_id=user_entry_id,
            timestamp=datetime.datetime.now(datetime.UTC),
            content="searched",
            stop_reason="stop",
            provider_state={"native": True},
        ),
    ]
    head = LaneHead(LaneId.main(), entries[-1].entry_id)
    state = LaneState(LaneId.main())
    committed = await repository.transact(
        session_id=session_id,
        fencing_epoch=claimed.execution.fencing_epoch,
        transaction=SessionTransaction.from_parts(
            entries=entries,
            register_writes=[SetRegister(head), SetRegister(state)],
            expectations=[
                RegisterExpectation(head.ref, None),
                RegisterExpectation(state.ref, None),
            ],
        ),
    )
    assert committed.__class__.__name__ == "TransactionCommit"

    await store.release_for_shutdown(
        owner_id=_OWNER,
        run_id=run_id,
        worker_id="worker-1",
        fencing_epoch=claimed.run.fencing_epoch,
    )
    reclaimed = await store.claim_next(worker_id="worker-2")
    assert reclaimed is not None

    snapshot = await reclaimed.execution.session_repository.load(session_id)
    assert snapshot.commit_sequence == 1
    folded = fold_entries(snapshot.entries)
    assert [message["role"] for message in folded] == ["user", "assistant"]
    assert folded[1]["provider_state"] == {"native": True}


async def test_accepted_run_executes_and_stores_a_projected_result_without_a_subscriber(
    store: FingerprintingRunStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A descriptor-only caller still gets a finished run and a safe canonical result."""
    repository_calls = {"load": 0, "refresh": 0}
    original_load = PGAgentSessionRepository.load
    original_refresh = PGAgentSessionRepository.refresh

    async def counted_load(repository: Any, session_id: SessionId) -> Any:
        repository_calls["load"] += 1
        return await original_load(repository, session_id)

    async def counted_refresh(
        repository: Any,
        session_id: SessionId,
        *,
        previous: Any,
    ) -> Any:
        repository_calls["refresh"] += 1
        return await original_refresh(repository, session_id, previous=previous)

    monkeypatch.setattr(PGAgentSessionRepository, "load", counted_load)
    monkeypatch.setattr(PGAgentSessionRepository, "refresh", counted_refresh)
    finish_success_calls = 0
    original_finish_success = store.finish_success

    async def tracked_finish_success(**kwargs: Any) -> Any:
        nonlocal finish_success_calls
        finish_success_calls += 1
        return await original_finish_success(**kwargs)

    store.finish_success = tracked_finish_success  # type: ignore[method-assign]
    application, coordinator = _answer_runtime(store)
    await coordinator.start()
    creation = await store.create_run(
        owner_id=_OWNER,
        request=_answer_run_request(),
        idempotency_fingerprint=_REQUEST_FINGERPRINT,
    )
    run_id = creation.run.run_id
    coordinator.wake()
    try:
        await _settle(_status_is(store, run_id, "succeeded"))
    finally:
        await coordinator.aclose()
        await application.aclose()

    run = await store.get_run(owner_id=_OWNER, run_id=run_id)
    assert run is not None
    result = run.result
    assert result is not None
    session_snapshot = await store.load_routing(owner_id=_OWNER, run_id=run_id)
    assert session_snapshot is not None
    # The Session is read whole once; startup, accept, and drive entry refresh once while
    # intra-drive commits reuse the locally projected snapshot (down from 13 to 4 refreshes).
    assert repository_calls == {"load": 1, "refresh": 4}
    agent_snapshot = await store.claim_next(worker_id="unused")
    assert agent_snapshot is None
    session_id = SessionId(session_snapshot.agent_session_id)
    repository = PGAgentSessionRepository(
        pool=cast(Any, store)._operation_pool,
        owner_id=_OWNER,
        run_id=uuid.UUID(run_id),
        worker_id="reader",
        lease_owner="reader",
        fencing_epoch=1,
    )
    canonical = await repository.load(session_id)
    assert [entry.entry_type for entry in canonical.tree.ancestry()] == _ONE_SEARCH_THEN_THE_ANSWER
    chunk = result["contexts"]["chunks"][0]
    assert "image_data" not in chunk
    assert "_evidence_key" not in chunk
    assert "source_uri" not in chunk["metadata"]
    assert "source_download_locator" not in chunk["metadata"]

    events = await store.read_event_page(owner_id=_OWNER, run_id=run_id)
    done = events[-1]
    assert done.event_type == "done"
    assert done.payload["status"] == "succeeded"
    assert done.payload["result"] == result

    serialized = json.dumps(dict(result))
    assert _VISUAL_B64 not in serialized
    assert "data:image" not in serialized
    assert "/srv/private/book.pdf" not in serialized
    assert result["sources"][0]["source_uri"] == "corpus://book.pdf"
    assert result["evidence_images"][0]["chunk_id"] == "c1"
    assert "answer_images" not in result
    assert result["trace"]["knowledge_base_retrievals"] == [{"query": "why", "retrieval": "ok"}]
    assert finish_success_calls == 1

    # The Fork Point is recorded before the Run's terminal row commits, which the exit hook is
    # too late to do. The lane-head identity itself is pinned by the executor's own tests, which
    # can read the session without perturbing the repository call counts this test asserts.
    routing = await store.load_routing(owner_id=_OWNER, run_id=run_id)
    assert routing is not None
    assert routing.fork_point_entry_id is not None


async def test_a_fork_from_an_earlier_turn_opens_at_that_runs_head_not_the_tip(
    store: FingerprintingRunStore,
) -> None:
    """Forking turn one after turn two must not inherit turn two's Lane head."""
    histories: list[list[dict[str, Any]]] = []
    application, coordinator = _answer_runtime(store, history_sink=histories)
    await coordinator.start()
    try:
        first = await store.create_run(
            owner_id=_OWNER,
            request=_answer_run_request(),
            idempotency_fingerprint=_REQUEST_FINGERPRINT,
        )
        coordinator.wake()
        await _settle(_status_is(store, first.run.run_id, "succeeded"))
        first_routing = await store.load_routing(owner_id=_OWNER, run_id=first.run.run_id)
        assert first_routing is not None
        assert first_routing.fork_point_entry_id is not None
        session_id = first_routing.agent_session_id
        first_head = first_routing.fork_point_entry_id

        second_request = {
            **_answer_run_request(),
            "query": "and then",
            "agent_session_id": session_id,
            "agent_lane_id": "main",
            "parent_run_id": first.run.run_id,
            "continuation_kind": "follow_up",
        }
        second = await store.create_run(
            owner_id=_OWNER,
            request=second_request,
            idempotency_fingerprint=run_request_fingerprint(second_request),
        )
        coordinator.wake()
        await _settle(_status_is(store, second.run.run_id, "succeeded"))
        second_routing = await store.load_routing(owner_id=_OWNER, run_id=second.run.run_id)
        assert second_routing is not None
        assert second_routing.fork_point_entry_id != first_head

        fork_lane = str(uuid.uuid4())
        fork_request = {
            **_answer_run_request(),
            "query": "other branch",
            "agent_session_id": session_id,
            "agent_lane_id": fork_lane,
            "source_lane_id": "main",
            "parent_run_id": first.run.run_id,
            "continuation_kind": "fork",
        }
        fork = await store.create_run(
            owner_id=_OWNER,
            request=fork_request,
            idempotency_fingerprint=run_request_fingerprint(fork_request),
        )
        coordinator.wake()
        await _settle(_status_is(store, fork.run.run_id, "succeeded"))
        fork_id = fork.run.run_id
    finally:
        await coordinator.aclose()
        await application.aclose()

    repository = PGAgentSessionRepository(
        pool=cast(Any, store)._operation_pool,
        owner_id=_OWNER,
        run_id=uuid.UUID(fork_id),
        worker_id="reader",
        lease_owner="reader",
        fencing_epoch=1,
    )
    snapshot = await repository.load(SessionId(session_id))
    tip = snapshot.tree.lane(LaneId.main()).head_entry_id
    assert tip is not None
    assert tip.value != first_head
    fork_ancestry = snapshot.tree.ancestry(LaneId(fork_lane))
    assert all(entry.entry_id != tip for entry in fork_ancestry)
    assert any(entry.entry_id.value == first_head for entry in fork_ancestry)
    fork_user = next(
        entry
        for entry in reversed(fork_ancestry)
        if isinstance(entry, UserMessageEntry) and entry.content == "other branch"
    )
    assert fork_user.parent_entry_id is not None
    assert fork_user.parent_entry_id.value == first_head

    # The Lane structure is not the claim: the Fork's own first request must carry the
    # state it branched from, and none of the turn that came after it.
    fork_history = str(histories[-1])
    assert any(
        m.get("role") == "user"
        and str(m.get("content", "")).split("\n\n<run_context>", 1)[0] == "why"
        for m in histories[-1]
    )
    assert "the drawing shows it" in fork_history
    assert "and then" not in fork_history


async def test_a_later_turn_shows_the_picture_an_earlier_turn_looked_at(
    store: FingerprintingRunStore,
) -> None:
    """The model copies the reference a turn before it was given, and its own Run holds the image."""
    registry = ResourceRegistry()
    chart = registry.register(
        ResourceInput(filename="chart.png", declared_mime="image/png", content=png())
    )
    _, view = resource_tools(registry)
    looks = 0

    async def model(**kwargs: Any) -> AssistantTurn:
        nonlocal looks
        reference = re.search(r"!\[chart\.png\]\(evidence:res-view-\w+\)", str(kwargs["messages"]))
        if reference is not None:
            return AssistantTurn(text=f"Here:\n\n{reference[0]}", tool_calls=(), stop_reason="stop")
        looks += 1
        look = ToolCall("look", "view", {"resource_id": chart})
        return AssistantTurn(text="", tool_calls=(look,), stop_reason="tool_use")

    orchestrator = RunOrchestrator(
        modules=PORTLESS_MODULES,
        accepted=ACCEPTED,
        hosts=corpus_hosts(_retrieve_visual),
        context_factory=ContextAssembler,
        model_func=model,
        model_profile=ModelProfile(context_window_tokens=1_000_000),
        telemetry=NOOP_TELEMETRY,
        facts=RunFacts(resolved={ConnectionsModule.key: ConnectionsResolved(tools=(view,))}),
    )
    application, coordinator = _answer_runtime(
        store,
        orchestrator=orchestrator,
        image_budget=answer_image_policy(max_images=4).new_budget(),
    )
    first_request = _answer_run_request(agent_run_plan=_plan_of(orchestrator))
    await coordinator.start()
    try:
        turns = []
        for query in ("show me the chart", "show it again"):
            request = {**first_request, "query": query}
            if turns:
                request |= {"parent_run_id": turns[-1], "continuation_kind": "follow_up"}
            created = await store.create_run(
                owner_id=_OWNER,
                request=request,
                idempotency_fingerprint=run_request_fingerprint(request),
            )
            coordinator.wake()
            await _settle(_status_is(store, created.run.run_id, "succeeded"))
            turns.append(created.run.run_id)
    finally:
        await coordinator.aclose()
        await application.aclose()

    assert looks == 1, "the later turn had no need to look again"
    shown = []
    for run_id in turns:
        run = await store.get_run(owner_id=_OWNER, run_id=run_id)
        assert run is not None and run.result is not None
        (image,) = run.result["evidence_images"]
        row = await store.read_run_resource_row(
            owner_id=_OWNER, run_id=run_id, resource_id=image["resource_id"]
        )
        assert row is not None
        shown.append((image["id"], row.digest, row.capabilities["resource_kind"]))
    (first_id, first_digest, _), later = shown
    assert later == (first_id, first_digest, LINEAGE_ADOPTION_KIND)


async def test_a_fork_naming_an_existing_lane_still_checks_its_parent(
    store: FingerprintingRunStore,
) -> None:
    """An existing Lane must not become a way to branch without a Fork Point.

    A re-claimed Fork reuses the Lane its first attempt seeded, so the seed step is
    skipped for it — but the parent's point is what the Run branches from, and a
    request that names an existing Lane must still be refused when it has none.
    """
    application, coordinator = _answer_runtime(store)
    await coordinator.start()
    try:
        first = await store.create_run(
            owner_id=_OWNER,
            request=_answer_run_request(),
            idempotency_fingerprint=_REQUEST_FINGERPRINT,
        )
        coordinator.wake()
        await _settle(_status_is(store, first.run.run_id, "succeeded"))
        first_routing = await store.load_routing(owner_id=_OWNER, run_id=first.run.run_id)
        assert first_routing is not None
        fork_lane = str(uuid.uuid4())
        settled_fork = {
            **_answer_run_request(),
            "query": "first branch",
            "agent_session_id": first_routing.agent_session_id,
            "agent_lane_id": fork_lane,
            "source_lane_id": "main",
            "parent_run_id": first.run.run_id,
            "continuation_kind": "fork",
        }
        opened = await store.create_run(
            owner_id=_OWNER,
            request=settled_fork,
            idempotency_fingerprint=run_request_fingerprint(settled_fork),
        )
        coordinator.wake()
        await _settle(_status_is(store, opened.run.run_id, "succeeded"))

        async with cast(Any, store)._operation_pool.acquire() as conn:
            await conn.execute(
                "UPDATE dlightrag_answer_run_routing "
                "SET fork_point_entry_id = NULL, fork_point_projection_id = NULL "
                "WHERE owner_id = $1 AND run_id = $2",
                _OWNER,
                uuid.UUID(first.run.run_id),
            )
        refused_request = {
            **settled_fork,
            "query": "second branch",
        }
        refused = await store.create_run(
            owner_id=_OWNER,
            request=refused_request,
            idempotency_fingerprint=run_request_fingerprint(refused_request),
        )
        coordinator.wake()
        await _settle(_status_is(store, refused.run.run_id, "failed"))
        failed = await store.get_run(owner_id=_OWNER, run_id=refused.run.run_id)
    finally:
        await coordinator.aclose()
        await application.aclose()

    assert failed is not None
    assert failed.error_kind == "fork_point_missing"


async def test_a_run_lost_after_its_answer_committed_replays_it_without_asking_again(
    store: FingerprintingRunStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker lost once the Session holds the answer settles the Run from what is stored.

    The retrieval and each model call are made once: the replay finds the Operation completed and
    publishes what the Session holds.
    """
    retrievals = 0
    model_calls = 0
    cited = _cited_answer()

    async def retrieve(query: str) -> RetrievalResult:
        nonlocal retrievals
        retrievals += 1
        return await _retrieve_visual(query)

    async def model(**kwargs: Any) -> AssistantTurn:
        nonlocal model_calls
        model_calls += 1
        return await cited(**kwargs)

    crashed = False
    original_plan = finish_module.publication_plan

    async def crash_once(*args: Any, **kwargs: Any) -> Any:
        nonlocal crashed
        if not crashed:
            crashed = True
            raise asyncio.CancelledError
        return await original_plan(*args, **kwargs)

    monkeypatch.setattr(finish_module, "publication_plan", crash_once)
    application, coordinator = _answer_runtime(
        store, orchestrator=_orchestrator(model, retrieve=retrieve)
    )
    creation = await store.create_run(
        owner_id=_OWNER,
        request=_answer_run_request(),
        idempotency_fingerprint=_REQUEST_FINGERPRINT,
    )
    await coordinator.start()
    coordinator.wake()
    try:
        await _settle(_status_is(store, creation.run.run_id, "succeeded"))
    finally:
        await coordinator.aclose()
        await application.aclose()

    run = await store.get_run(owner_id=_OWNER, run_id=creation.run.run_id)
    assert run is not None
    assert run.result is not None
    assert crashed is True
    # One call asked for the search, one wrote the answer from what it found.
    assert (retrievals, model_calls) == (1, 2)
    assert "the drawing shows it" in run.result["answer"]
    routing = await store.load_routing(owner_id=_OWNER, run_id=creation.run.run_id)
    assert routing is not None
    snapshot = await _read_session(store, creation.run.run_id, routing.agent_session_id)
    ancestry = snapshot.tree.ancestry()
    assert [entry.entry_type for entry in ancestry] == _ONE_SEARCH_THEN_THE_ANSWER
    assert ancestry[-1].parent_entry_id == ancestry[-2].entry_id


@pytest.mark.parametrize(
    "failure",
    [
        asyncpg.exceptions.SerializationError("could not serialize access"),
        asyncpg.exceptions.DeadlockDetectedError("deadlock detected"),
        ConnectionResetError("connection reset by peer"),
    ],
    ids=["serialization", "deadlock", "connection"],
)
async def test_one_failed_commit_defers_the_run_and_leaves_its_session_usable(
    store: FingerprintingRunStore, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    """The database being briefly out is a deferral, not a Session that cannot be trusted.

    The first commit that carries the search's evidence fails as the database says; the Run is
    deferred and, asking again, answers from the same Session.
    """
    monkeypatch.setattr(answer_executor_module, "_DEPENDENCY_DEFER_BASE_SECONDS", 0)
    monkeypatch.setattr(answer_executor_module, "_DEPENDENCY_DEFER_MAX_SECONDS", 0)
    failed = False
    original = PGAgentSessionRepository._write_host_update

    async def fail_once(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal failed
        if not failed:
            failed = True
            raise failure
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(PGAgentSessionRepository, "_write_host_update", fail_once)
    application, coordinator = _answer_runtime(store)
    creation = await store.create_run(
        owner_id=_OWNER,
        request=_answer_run_request(),
        idempotency_fingerprint=_REQUEST_FINGERPRINT,
    )
    await coordinator.start()
    coordinator.wake()
    try:
        await _settle(_status_is(store, creation.run.run_id, "succeeded"))
    finally:
        await coordinator.aclose()
        await application.aclose()

    assert failed
    routing = await store.load_routing(owner_id=_OWNER, run_id=creation.run.run_id)
    assert routing is not None
    snapshot = await _read_session(store, creation.run.run_id, routing.agent_session_id)
    assert [entry.entry_type for entry in snapshot.tree.ancestry()] == _ONE_SEARCH_THEN_THE_ANSWER
    assert not any(record.ref.kind == "session_fault" for record in snapshot.registers)


async def test_a_failed_turn_keeps_its_question_and_leaves_the_session_usable(
    store: FingerprintingRunStore,
) -> None:
    """A model that fails ends the Run, not the Session: the question stays, nothing is faulted."""

    async def model(**_kwargs: Any) -> Any:
        raise RuntimeError("generation failed")

    application, coordinator = _answer_runtime(store, orchestrator=_orchestrator(model))
    await coordinator.start()
    request = _answer_run_request()
    creation = await store.create_run(
        owner_id=_OWNER,
        request=request,
        idempotency_fingerprint=run_request_fingerprint(request),
    )
    coordinator.wake()
    try:
        await _settle(_status_is(store, creation.run.run_id, "failed"))
    finally:
        await coordinator.aclose()
        await application.aclose()

    routing = await store.load_routing(owner_id=_OWNER, run_id=creation.run.run_id)
    assert routing is not None
    snapshot = await _read_session(store, creation.run.run_id, routing.agent_session_id)
    assert [entry.entry_type for entry in snapshot.tree.ancestry()] == ["user_message"]
    assert not any(record.ref.kind == "session_fault" for record in snapshot.registers)


async def test_a_continuation_of_a_failed_turn_still_sees_its_question(
    store: FingerprintingRunStore,
) -> None:
    """The turn being continued is the context, even when it never got an answer.

    A failed turn leaves its user entry unanswered. A continuation is the turn that comes after it,
    so the question it continues must still reach the model.
    """
    sent: list[list[dict[str, Any]]] = []

    async def model(**kwargs: Any) -> Any:
        # What the model would have received, not a value prepared before it.
        sent.append(kwargs["messages"])
        raise RuntimeError("generation failed")

    application, coordinator = _answer_runtime(store, orchestrator=_orchestrator(model))
    await coordinator.start()
    try:
        request = _answer_run_request()
        creation = await store.create_run(
            owner_id=_OWNER,
            request=request,
            idempotency_fingerprint=run_request_fingerprint(request),
        )
        coordinator.wake()
        await _settle(_status_is(store, creation.run.run_id, "failed"))
        parent_routing = await store.load_routing(owner_id=_OWNER, run_id=creation.run.run_id)
        assert parent_routing is not None

        continuation = {
            **request,
            "query": "try that again",
            "agent_session_id": parent_routing.agent_session_id,
            "agent_lane_id": "main",
            "parent_run_id": creation.run.run_id,
            "continuation_kind": "follow_up",
        }
        child = await store.create_run(
            owner_id=_OWNER,
            request=continuation,
            idempotency_fingerprint=run_request_fingerprint(continuation),
        )
        coordinator.wake()
        await _settle(_status_is(store, child.run.run_id, "failed"))
    finally:
        await coordinator.aclose()
        await application.aclose()

    # The question the first turn never got an answer to is a user message of the second's history.
    user_questions = [
        str(m.get("content", "")).split("\n\n<run_context>", 1)[0]
        for m in sent[-1]
        if m.get("role") == "user"
    ]
    assert "why" in user_questions
    assert "try that again" in user_questions


async def test_async_children_run_while_parent_progresses_and_barrier_adopts_results(
    store: FingerprintingRunStore,
) -> None:
    provider = _AsyncChildProvider()
    orchestrator = _orchestrator(provider)
    plan = _plan_of(orchestrator)
    application, coordinator = _answer_runtime(store=store, orchestrator=orchestrator)
    creation = await store.create_run(
        owner_id="owner-async-child",
        request=_answer_run_request(agent_run_plan=plan),
    )
    try:
        await coordinator.start()
        coordinator.wake()
        await asyncio.wait_for(provider.children_started.wait(), timeout=10.0)
        await asyncio.wait_for(provider.parent_progressed.wait(), timeout=10.0)
        active = await store.get_run(owner_id="owner-async-child", run_id=creation.run.run_id)
        children = await store.list_child_sessions(
            owner_id="owner-async-child", run_id=creation.run.run_id
        )
        assert active is not None and active.status == "running"
        assert len(children) == 2
        assert {row["status"] for row in children} == {"running"}
        assert all(row["plan"]["model_identity"]["scope"] == "child" for row in children)
        assert all(row["budget"]["provider_attempt_limit"] == 2 for row in children)
        assert all("context_snapshot" in row for row in children)

        provider.release_children.set()
        run = await _wait_for_status(
            store,
            owner_id="owner-async-child",
            run_id=creation.run.run_id,
            status="succeeded",
            timeout=15.0,
        )
    finally:
        provider.release_children.set()
        await coordinator.aclose()
        await application.aclose()

    children = await store.list_child_sessions(
        owner_id="owner-async-child", run_id=creation.run.run_id
    )
    assert {row["status"] for row in children} == {"succeeded"}
    assert provider.parent_calls == 3
    assert run.result is not None
    assert run.result["answer"] == "parent synthesis after child settlement"
    assert [item["purpose"] for item in run.result["trace"]["agent_operations"]] == [
        "question",
        "child_result",
    ]
    # The Child's result reached the parent Session as input the owner never wrote, and says so.
    routing = await store.load_routing(owner_id="owner-async-child", run_id=creation.run.run_id)
    assert routing is not None
    reader = PGAgentSessionRepository(
        pool=cast(Any, store)._operation_pool,
        owner_id="owner-async-child",
        run_id=uuid.UUID(creation.run.run_id),
        worker_id="reader",
        lease_owner="reader",
        fencing_epoch=1,
    )
    snapshot = await reader.load(SessionId(routing.agent_session_id))
    users = [entry for entry in snapshot.tree.ancestry() if isinstance(entry, UserMessageEntry)]
    assert [entry.origin for entry in users] == [None, "child_notification"]
    assert str(users[1].content).startswith("Child ")
    assert run.result["trace"]["usage"]["child_usage_details"] == {
        "input_tokens": 4,
        "output_tokens": 2,
    }
    assert run.result["trace"]["usage"]["inclusive_usage_details"]["input_tokens"] >= 16
    # The Run states what its Agent's processes run in, in the record it produced (ADR 0122): this
    # runtime composes none (`_answer_runtime` disables the execution environment), and says so.
    assert run.result["trace"]["agent_shell_confinement"] == "disabled"


class _SiblingFailSucceedProvider(_AsyncChildProvider):
    async def __call__(self, **kwargs: Any) -> AssistantTurn:
        tools = kwargs.get("tools") or ()
        names = {str(tool.name) for tool in tools}
        if "spawn_agent" not in names:
            self.child_calls += 1
            self.children_started.set()
            messages = kwargs.get("messages") or ()
            content = " ".join(
                str(message.get("content") or "")
                for message in messages
                if isinstance(message, dict)
            )
            if "investigation one" in content:
                raise RuntimeError("controlled sibling failure")
            await self.release_children.wait()
            return AssistantTurn(
                text="sibling survived",
                tool_calls=(),
                stop_reason="stop",
                usage_details={"input_tokens": 2, "output_tokens": 1},
            )
        return await super().__call__(**kwargs)


async def test_async_sibling_failure_does_not_fail_the_surviving_child(
    store: FingerprintingRunStore,
) -> None:
    provider = _SiblingFailSucceedProvider()
    orchestrator = _orchestrator(provider)
    plan = _plan_of(orchestrator)
    application, coordinator = _answer_runtime(store=store, orchestrator=orchestrator)
    creation = await store.create_run(
        owner_id="owner-sibling-fail",
        request=_answer_run_request(agent_run_plan=plan),
    )
    try:
        await coordinator.start()
        coordinator.wake()
        await asyncio.wait_for(provider.children_started.wait(), timeout=10.0)
        provider.release_children.set()
        run = await _wait_for_status(
            store,
            owner_id="owner-sibling-fail",
            run_id=creation.run.run_id,
            status="succeeded",
            timeout=15.0,
        )
    finally:
        provider.release_children.set()
        await coordinator.aclose()
        await application.aclose()

    children = await store.list_child_sessions(
        owner_id="owner-sibling-fail", run_id=creation.run.run_id
    )
    assert {row["status"] for row in children} == {"failed", "succeeded"}
    assert run.result is not None
    assert run.result["answer"] == "parent synthesis after child settlement"


async def test_async_child_dispatch_reconstructs_after_parent_worker_detach(
    store: FingerprintingRunStore,
) -> None:
    first_provider = _AsyncChildProvider()
    first_orchestrator = _orchestrator(first_provider)
    plan = _plan_of(first_orchestrator)
    first_application, first = _answer_runtime(store=store, orchestrator=first_orchestrator)
    creation = await store.create_run(
        owner_id="owner-async-restart",
        request=_answer_run_request(agent_run_plan=plan),
    )
    await first.start()
    first.wake()
    try:
        await asyncio.wait_for(first_provider.children_started.wait(), timeout=10.0)
        await asyncio.wait_for(first_provider.parent_progressed.wait(), timeout=10.0)
    finally:
        await first.aclose()
        await first_application.aclose()

    detached = await store.list_child_sessions(
        owner_id="owner-async-restart", run_id=creation.run.run_id
    )
    accepted_ids = {row["child_session_id"] for row in detached}
    assert len(accepted_ids) == 2
    assert {row["status"] for row in detached} == {"running"}
    assert {row["cancel_requested_at"] for row in detached} == {None}

    second_provider = _AsyncChildProvider(resumed_parent=True)
    second_provider.release_children.set()
    second_orchestrator = _orchestrator(second_provider)
    second_application, second = _answer_runtime(store=store, orchestrator=second_orchestrator)
    try:
        await second.start()
        second.wake()
        try:
            run = await _wait_for_status(
                store,
                owner_id="owner-async-restart",
                run_id=creation.run.run_id,
                status="succeeded",
                timeout=15.0,
            )
        except AssertionError as exc:
            current = await store.get_run(
                owner_id="owner-async-restart", run_id=creation.run.run_id
            )
            current_children = await store.list_child_sessions(
                owner_id="owner-async-restart", run_id=creation.run.run_id
            )
            raise AssertionError(
                (
                    current,
                    current_children,
                    second_provider.parent_calls,
                    second_provider.child_calls,
                )
            ) from exc
    finally:
        await second.aclose()
        await second_application.aclose()

    restored = await store.list_child_sessions(
        owner_id="owner-async-restart", run_id=creation.run.run_id
    )
    assert {row["child_session_id"] for row in restored} == accepted_ids
    assert {row["status"] for row in restored} == {"succeeded"}
    assert second_provider.child_calls == 2
    # The detach can land immediately before or after the parent's independent
    # second turn is durable; reclaim must correctly resume either boundary.
    assert second_provider.parent_calls in {1, 2}, (
        second_provider.child_calls,
        run.result,
    )
    assert run.result is not None
    assert run.result["answer"] == "parent synthesis after child settlement"


async def test_terminal_child_race_and_second_scan_survive_reclaim_exactly_once(
    store: FingerprintingRunStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _AsyncChildProvider(child_evidence=True)
    orchestrator = _orchestrator(provider)
    plan = _plan_of(orchestrator)
    application, coordinator = _answer_runtime(store=store, orchestrator=orchestrator)
    creation = await store.create_run(
        owner_id="owner-result-before-adoption",
        request=_answer_run_request(agent_run_plan=plan),
    )
    host = orchestrator.subagent_host
    assert host is not None
    original_notifications = host.completed_dispatch_notifications
    original_finish = store.finish_child_session
    first_scan = asyncio.Event()
    terminalized = asyncio.Event()
    second_scan = asyncio.Event()
    allow_second_scan = asyncio.Event()
    terminal_count = 0
    forced_race = False
    second_scan_interrupted = False

    async def _counted_finish(**kwargs: Any) -> bool:
        nonlocal terminal_count
        finished = await original_finish(**kwargs)
        if finished and str(kwargs["status"]) != "running":
            terminal_count += 1
            if terminal_count == 2:
                terminalized.set()
        return finished

    async def _controlled_notifications(*, seen: set[str]) -> tuple[tuple[str, str], ...]:
        nonlocal forced_race, second_scan_interrupted
        notifications = await original_notifications(seen=seen)
        if not forced_race and not notifications:
            rows = await store.list_child_sessions(
                owner_id="owner-result-before-adoption",
                run_id=creation.run.run_id,
            )
            if len(rows) == 2 and any(row["status"] == "running" for row in rows):
                first_scan.set()
                provider.release_children.set()
                await terminalized.wait()
                forced_race = True
                return ()
        if forced_race and notifications and not second_scan_interrupted:
            second_scan.set()
            try:
                await allow_second_scan.wait()
            except asyncio.CancelledError:
                second_scan_interrupted = True
                raise
        return notifications

    monkeypatch.setattr(store, "finish_child_session", _counted_finish)
    monkeypatch.setattr(host, "completed_dispatch_notifications", _controlled_notifications)
    await coordinator.start()
    coordinator.wake()
    try:
        await asyncio.wait_for(provider.parent_progressed.wait(), timeout=10.0)
        await asyncio.wait_for(first_scan.wait(), timeout=10.0)
        await asyncio.wait_for(second_scan.wait(), timeout=10.0)
    finally:
        await coordinator.aclose()
        await application.aclose()

    assert provider.parent_calls == 2
    assert forced_race is True
    assert terminal_count == 2
    terminal = await store.list_child_sessions(
        owner_id="owner-result-before-adoption", run_id=creation.run.run_id
    )
    terminal_states: dict[str, list[str]] = {}
    if any(row["status"] != "succeeded" for row in terminal):
        diagnostic_reader = PGAgentSessionRepository(
            pool=cast(Any, store)._operation_pool,
            owner_id="owner-result-before-adoption",
            run_id=uuid.UUID(creation.run.run_id),
            worker_id="reader",
            lease_owner="reader",
            fencing_epoch=1,
        )
        for row in terminal:
            diagnostic_snapshot = await diagnostic_reader.load(SessionId(row["child_session_id"]))
            terminal_states[row["child_session_id"]] = [
                repr(record.value) for record in diagnostic_snapshot.registers
            ]
    assert {row["status"] for row in terminal} == {"succeeded"}, (
        [(row["status"], row["summary"], row["host_state"]) for row in terminal],
        terminal_states,
    )
    assert {tuple(sorted((row["usage"] or {}).items())) for row in terminal} == {
        (("input_tokens", 4), ("output_tokens", 2))
    }

    resumed_provider = _AsyncChildProvider(resumed_parent=True)
    resumed_orchestrator = _orchestrator(resumed_provider)
    resumed_application, resumed = _answer_runtime(store=store, orchestrator=resumed_orchestrator)
    try:
        await resumed.start()
        resumed.wake()
        run = await _wait_for_status(
            store,
            owner_id="owner-result-before-adoption",
            run_id=creation.run.run_id,
            status="succeeded",
            timeout=15.0,
        )
    finally:
        allow_second_scan.set()
        await resumed.aclose()
        await resumed_application.aclose()

    assert resumed_provider.child_calls == 0
    assert resumed_provider.parent_calls == 1
    assert run.result is not None
    assert run.result["answer"] == "parent synthesis after child settlement"
    assert [item["purpose"] for item in run.result["trace"]["agent_operations"]] == [
        "question",
        "child_result",
    ]
    assert len(run.result["contexts"]["chunks"]) == 1
    assert run.result["contexts"]["chunks"][0]["chunk_id"] == "c1"
    assert run.result["usage"]["child_usage_details"] == {
        "input_tokens": 8,
        "output_tokens": 4,
    }
    async with cast(Any, store)._operation_pool.acquire() as conn:
        evidence_rows = await conn.fetch(
            "SELECT session_id, intent_id, result_ordinal "
            "FROM dlightrag_answer_evidence WHERE owner_id = $1 AND run_id = $2",
            "owner-result-before-adoption",
            uuid.UUID(creation.run.run_id),
        )
    evidence_keys = {
        (str(row["session_id"]), str(row["intent_id"]), int(row["result_ordinal"]))
        for row in evidence_rows
    }
    assert len(evidence_rows) == 2
    assert len(evidence_keys) == 2


async def test_child_provider_exceptions_finalize_roster_and_notify_parent(
    store: FingerprintingRunStore,
) -> None:
    provider = _AsyncChildProvider(fail_children=True)
    orchestrator = _orchestrator(provider)
    application, coordinator = _answer_runtime(store=store, orchestrator=orchestrator)
    creation = await store.create_run(
        owner_id="owner-child-exception",
        request=_answer_run_request(agent_run_plan=_plan_of(orchestrator)),
    )
    try:
        await coordinator.start()
        coordinator.wake()
        run = await _wait_for_status(
            store,
            owner_id="owner-child-exception",
            run_id=creation.run.run_id,
            status="succeeded",
            timeout=15.0,
        )
    finally:
        await coordinator.aclose()
        await application.aclose()

    children = await store.list_child_sessions(
        owner_id="owner-child-exception", run_id=creation.run.run_id
    )
    assert {row["status"] for row in children} == {"failed"}
    assert provider.parent_calls == 3
    assert run.result is not None
    assert run.result["answer"] == "parent synthesis after child settlement"


async def test_cancel_active_child_closes_pending_agent_effect_before_roster_terminal(
    store: FingerprintingRunStore,
) -> None:
    provider = _CancelPendingChildProvider()
    orchestrator = _orchestrator(provider, retrieve=provider.retrieve)
    application, coordinator = _answer_runtime(store=store, orchestrator=orchestrator)
    creation = await store.create_run(
        owner_id="owner-cancel-pending-child",
        request=_answer_run_request(agent_run_plan=_plan_of(orchestrator)),
    )
    try:
        await coordinator.start()
        coordinator.wake()
        try:
            run = await _wait_for_status(
                store,
                owner_id="owner-cancel-pending-child",
                run_id=creation.run.run_id,
                status="succeeded",
                timeout=15.0,
            )
        except AssertionError as exc:
            current = await store.get_run(
                owner_id="owner-cancel-pending-child", run_id=creation.run.run_id
            )
            current_children = await store.list_child_sessions(
                owner_id="owner-cancel-pending-child", run_id=creation.run.run_id
            )
            raise AssertionError((current, current_children, provider.parent_calls)) from exc
    finally:
        await coordinator.aclose()
        await application.aclose()

    children = await store.list_child_sessions(
        owner_id="owner-cancel-pending-child", run_id=creation.run.run_id
    )
    assert len(children) == 1
    assert children[0]["status"] == "cancelled"
    assert children[0]["cancel_requested_at"] is not None
    assert provider.parent_calls >= 3
    assert run.result is not None
    assert run.result["answer"] == "parent cancelled the active child coherently"

    reader = PGAgentSessionRepository(
        pool=cast(Any, store)._operation_pool,
        owner_id="owner-cancel-pending-child",
        run_id=uuid.UUID(creation.run.run_id),
        worker_id="reader",
        lease_owner="reader",
        fencing_epoch=1,
    )
    child_snapshot = await reader.load(SessionId(children[0]["child_session_id"]))
    child_state = next(
        record.value.state
        for record in child_snapshot.registers
        if isinstance(record.value, OperationStateRegister)
    )
    assert isinstance(child_state, OperationCancelled)
    pending_result = next(
        entry for entry in child_snapshot.entries if isinstance(entry, ToolResultMessageEntry)
    )
    assert pending_result.result.call_id == "pending-child-search"
    assert pending_result.result.outcome == "outcome_unknown"


async def test_parent_cancellation_settles_active_children_before_terminal_run(
    store: FingerprintingRunStore,
) -> None:
    provider = _AsyncChildProvider()
    orchestrator = _orchestrator(provider)
    application, coordinator = _answer_runtime(store=store, orchestrator=orchestrator)
    creation = await store.create_run(
        owner_id="owner-parent-cancel",
        request=_answer_run_request(agent_run_plan=_plan_of(orchestrator)),
    )
    try:
        await coordinator.start()
        coordinator.wake()
        await asyncio.wait_for(provider.children_started.wait(), timeout=10.0)
        outcome = await store.request_cancellation(
            owner_id="owner-parent-cancel", run_id=creation.run.run_id
        )
        assert outcome.outcome == "pending"
        coordinator.cancel_local("owner-parent-cancel", creation.run.run_id)
        await _wait_for_status(
            store,
            owner_id="owner-parent-cancel",
            run_id=creation.run.run_id,
            status="cancelled",
            timeout=15.0,
        )
    finally:
        provider.release_children.set()
        await coordinator.aclose()
        await application.aclose()

    children = await store.list_child_sessions(
        owner_id="owner-parent-cancel", run_id=creation.run.run_id
    )
    assert len(children) == 2
    assert {row["status"] for row in children} == {"cancelled"}
    assert all(row["cancel_requested_at"] is not None for row in children)
    reader = PGAgentSessionRepository(
        pool=cast(Any, store)._operation_pool,
        owner_id="owner-parent-cancel",
        run_id=uuid.UUID(creation.run.run_id),
        worker_id="reader",
        lease_owner="reader",
        fencing_epoch=1,
    )
    for child in children:
        snapshot = await reader.load(SessionId(child["child_session_id"]))
        child_state = next(
            record.value.state
            for record in snapshot.registers
            if isinstance(record.value, OperationStateRegister)
        )
        assert isinstance(child_state, OperationCancelled)


async def test_wait_subagent_wakes_on_ask_parent_and_parent_replies(
    store: FingerprintingRunStore,
) -> None:
    provider = _InteractiveGuidanceProvider()
    orchestrator = _orchestrator(provider)
    plan = _plan_of(orchestrator)
    application, coordinator = _answer_runtime(store=store, orchestrator=orchestrator)
    creation = await store.create_run(
        owner_id="owner-interactive-guidance",
        request=_answer_run_request(agent_run_plan=plan),
    )
    try:
        await coordinator.start()
        coordinator.wake()
        run = await _wait_for_status(
            store,
            owner_id="owner-interactive-guidance",
            run_id=creation.run.run_id,
            status="succeeded",
            timeout=20.0,
        )
    finally:
        await coordinator.aclose()
        await application.aclose()

    children = await store.list_child_sessions(
        owner_id="owner-interactive-guidance", run_id=creation.run.run_id
    )
    assert {row["status"] for row in children} == {"succeeded"}
    assert provider.child_calls >= 2
    assert provider.parent_calls >= 3
    assert "request_id=" in provider.wait_text
    assert "Which source should I prioritize?" in provider.wait_text
    assert "Use the official report." in provider.child_reply
    assert run.result is not None
    assert run.result["answer"] == "parent synthesized after the child question"
    purposes = [item["purpose"] for item in run.result["trace"]["agent_operations"]]
    assert "question" in purposes


@pytest.mark.parametrize(
    "final_answer", ["Report ready.", "[Report][r]\n\n[r]: artifact:report.html"]
)
async def test_workspace_link_correction_attaches_and_publishes_the_report(
    store: FingerprintingRunStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    final_answer: str,
) -> None:
    # The completed file is the state immediately before the real incident's
    # final answer. Publication and attachment settlement both remain real.
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "report.html").write_text("<!doctype html><html><body>Report</body></html>")
    model_calls = 0

    async def model(**kwargs: Any) -> AssistantTurn:
        nonlocal model_calls
        model_calls += 1
        if model_calls == 1:
            return AssistantTurn(
                text="[Report](artifacts/report.html)", tool_calls=(), stop_reason="stop"
            )
        if model_calls == 2:
            assert "cannot be opened" in json.dumps(kwargs["messages"])
            return AssistantTurn(
                text="",
                tool_calls=(
                    ToolCall(
                        id="attach-report",
                        name="attach_artifact",
                        arguments={"path": "report.html"},
                    ),
                ),
                stop_reason="tool_use",
            )
        assert model_calls == 3
        assert "attached report.html" in json.dumps(kwargs["messages"])
        return AssistantTurn(text=final_answer, tool_calls=(), stop_reason="stop")

    orchestrator = RunOrchestrator(
        modules=PORTLESS_MODULES,
        accepted=ACCEPTED,
        hosts=corpus_hosts(_retrieve_visual),
        context_factory=ContextAssembler,
        model_func=model,
        model_profile=ModelProfile(context_window_tokens=1_000_000),
        telemetry=NOOP_TELEMETRY,
        facts=RunFacts(
            resolved={
                ConnectionsModule.key: ConnectionsResolved(
                    tools=(
                        attach_artifact_tool(
                            root, scheduler=AccessScheduler(), limits=PublicationLimits()
                        ),
                    )
                )
            }
        ),
    )
    monkeypatch.setattr(orchestrator, "artifact_root", lambda: root)
    plan = _plan_of(orchestrator)
    application, coordinator = _answer_runtime(store, orchestrator=orchestrator)
    request = _answer_run_request(agent_run_plan=plan)
    creation = await store.create_run(
        owner_id=_OWNER,
        request=request,
        idempotency_fingerprint=run_request_fingerprint(request),
    )
    await coordinator.start()
    coordinator.wake()
    try:
        await _settle(_status_is(store, creation.run.run_id, "succeeded"))
    finally:
        await coordinator.aclose()
        await application.aclose()

    run = await store.get_run(owner_id=_OWNER, run_id=creation.run.run_id)
    assert run is not None and run.result is not None
    assert model_calls == 3
    assert run.result["artifact_outcome"] == {"status": "complete", "issues": []}
    assert len(run.result["artifacts"]) == 1
    artifact = run.result["artifacts"][0]
    assert artifact["filename"] == "report.html"
    assert artifact["status"] == "available"
    if final_answer.startswith("[Report]"):
        assert run.result["answer"] == final_answer
        assert run.result["artifact_bindings"]["artifact:report.html"] == artifact["resource_id"]
    else:
        assert artifact["resource_id"] in run.result["answer"]
    from dlightrag.adapters.http.browser.answer_events import render_done_event

    presentation = render_done_event(
        {"result": run.result},
        downloadable_workspaces=None,
        visual_workspaces=None,
        run_id=run.run_id,
        reader=reader_of(),
    ).presentation
    assert presentation is not None
    placements = [part for part in presentation.parts if part.type == "artifact"]
    assert len(placements) == 1
    assert placements[0].artifact is not None
    assert placements[0].artifact.resource_id == artifact["resource_id"]
    assert [item["purpose"] for item in run.result["trace"]["agent_operations"]] == [
        "question",
        "publication_correction",
    ]
    assert len(await store.list_artifact_attachments(owner_id=_OWNER, run_id=run.run_id)) == 1


@pytest.mark.parametrize("lineage_adoption", [True, False])
async def test_the_terminal_commit_stores_a_converted_products_view_from_the_runs_registry(
    store: FingerprintingRunStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lineage_adoption: bool,
) -> None:
    """Publication converts through the Run's own registry, only for an adopting Run."""
    import hashlib
    import hmac

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (6, 6), (200, 30, 30)).save(buffer, "PNG")
    chart = base64.b64encode(buffer.getvalue()).decode()
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "report.html").write_text(
        "<!doctype html><html><body><p>Revenue grew eleven percent.</p>"
        f'<img alt="revenue chart" src="data:image/png;base64,{chart}"></body></html>'
    )
    model_calls = 0

    async def model(**_kwargs: Any) -> AssistantTurn:
        nonlocal model_calls
        model_calls += 1
        if model_calls == 1:
            return AssistantTurn(
                text="",
                tool_calls=(
                    ToolCall(
                        id="attach-report",
                        name="attach_artifact",
                        arguments={"path": "report.html"},
                    ),
                ),
                stop_reason="tool_use",
            )
        return AssistantTurn(
            text="[Report](artifact:report.html)", tool_calls=(), stop_reason="stop"
        )

    orchestrator = RunOrchestrator(
        modules=PORTLESS_MODULES,
        accepted=ACCEPTED,
        hosts=corpus_hosts(_retrieve_visual),
        context_factory=ContextAssembler,
        model_func=model,
        model_profile=ModelProfile(context_window_tokens=1_000_000),
        telemetry=NOOP_TELEMETRY,
        facts=RunFacts(
            resolved={
                ConnectionsModule.key: ConnectionsResolved(
                    tools=(
                        attach_artifact_tool(
                            root, scheduler=AccessScheduler(), limits=PublicationLimits()
                        ),
                    )
                )
            }
        ),
    )
    monkeypatch.setattr(orchestrator, "artifact_root", lambda: root)
    plan = _plan_of(orchestrator)
    # The Run's own registry: every handle it mints comes from this key.
    run_key = b"k" * 32
    application, coordinator = _answer_runtime(
        store,
        orchestrator=orchestrator,
        registry=ResourceRegistry(resource_secret=run_key),
        lineage_adoption=lineage_adoption,
    )
    request = _answer_run_request(agent_run_plan=plan)
    creation = await store.create_run(
        owner_id=_OWNER,
        request=request,
        idempotency_fingerprint=run_request_fingerprint(request),
    )
    await coordinator.start()
    coordinator.wake()
    try:
        await _settle(_status_is(store, creation.run.run_id, "succeeded"))
    finally:
        await coordinator.aclose()
        await application.aclose()

    run = await store.get_run(owner_id=_OWNER, run_id=creation.run.run_id)
    assert run is not None and run.result is not None
    (artifact,) = run.result["artifacts"]
    rows = await store.lineage_resource_rows(
        owner_id=_OWNER,
        session_id=str(request["agent_session_id"]),
        resource_id=artifact["resource_id"],
    )
    kinds = sorted(str(row.capabilities["resource_kind"]) for row in rows)
    if not lineage_adoption:
        # No later Run can adopt the product, so publication converted nothing.
        assert kinds == ["published_artifact"]
        return
    assert kinds == ["conversion_asset", "conversion_snapshot", "published_artifact"]
    (asset,) = (row for row in rows if row.capabilities["resource_kind"] == "conversion_asset")
    # The embedded image's handle is the one the Run's own registry mints for it.
    minted = hmac.new(run_key, f"{artifact['resource_id']}:0".encode(), hashlib.sha256)
    assert asset.resource_id == f"vis-{minted.hexdigest()[:24]}"
    snapshot = next(
        row for row in rows if row.capabilities["resource_kind"] == "conversion_snapshot"
    )
    blobs = PGRunBlobStore(pool=store._operation_pool)  # noqa: SLF001
    view = json.loads(await blobs.read(owner_id=_OWNER, digest=snapshot.digest) or b"")
    assert view["resource_id"] == artifact["resource_id"]
    assert "Revenue grew eleven percent." in view["text"]


async def test_a_run_leases_its_browser_on_first_need_and_returns_it_at_settlement(
    store: FingerprintingRunStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The browser is leased for the Run's own claim, settles with its renderings, and is closed."""
    monkeypatch.setattr("dlightrag.engine.network_admission.socket.getaddrinfo", public_dns)
    url = "https://spa.example.com/quotes.html"
    lease = FakeLease()
    provider = FakeProvider(lease)
    seen: list[Any] = []
    before_the_read: list[Any] = []
    run_lease: dict[str, Any] = {}

    async def model(**kwargs: Any) -> AssistantTurn:
        seen.append(kwargs["messages"])
        if len(seen) > 1:
            return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")
        before_the_read.append(provider.leased)
        async with cast(Any, store)._operation_pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT lease_owner, fencing_epoch FROM dlightrag_runs WHERE run_id = $1",
                uuid.UUID(run_id),
            )
        run_lease.update(row)
        return AssistantTurn(
            text="",
            tool_calls=(ToolCall("read-1", "read_resource", {"url": url, "rendered": True}),),
            stop_reason="tool_use",
        )

    window_tokens = 850_000
    registries: list[ResourceRegistry] = []

    def prepare_registry(prepared: dict[str, Any]) -> ResourceRegistry:
        registries.append(
            ResourceRegistry(
                resource_secret=b"k" * 32,
                page_renderer=prepared["browsing"].browser.render,
                fetched_bytes_sink=prepared["fetched_bytes_sink"],
            )
        )
        return registries[0]

    async def read(request: ResourceReadRequest, runtime: ToolRuntime) -> ToolResult:
        # The reader serves the registry the executor prepared, which exists only once the
        # Run is claimed.
        return await make_resource_reader(registries[0], window_tokens)(request, runtime)

    orchestrator = RunOrchestrator(
        modules=PORTLESS_MODULES,
        accepted=ACCEPTED,
        hosts=corpus_hosts(_retrieve_visual),
        context_factory=ContextAssembler,
        model_func=model,
        model_profile=ModelProfile(context_window_tokens=1_000_000),
        telemetry=NOOP_TELEMETRY,
        resource_reader=read,
        browsing=inert_browsing(),
        registry=ResourceRegistry(),
    )
    plan = _plan_of(orchestrator)
    application, coordinator = _answer_runtime(
        store, orchestrator=orchestrator, registry=prepare_registry, browser_provider=provider
    )
    request = _answer_run_request(agent_run_plan=plan)
    creation = await store.create_run(
        owner_id=_OWNER,
        request=request,
        idempotency_fingerprint=run_request_fingerprint(request),
    )
    run_id = creation.run.run_id
    await coordinator.start()
    coordinator.wake()
    try:
        await _settle(_status_is(store, run_id, "succeeded"))
    finally:
        await coordinator.aclose()
        await application.aclose()

    run = await store.get_run(owner_id=_OWNER, run_id=run_id)
    assert run is not None and run.result is not None
    # Nothing is leased until the Run first needs a page rendered.
    assert before_the_read == [0]
    assert "| rendered |" in str(seen[-1]) and url in str(seen[-1])
    (holder,) = provider.holders
    assert holder == BrowserHolder(
        owner_id=_OWNER,
        run_id=run_id,
        worker_id=run_lease["lease_owner"],
        fencing_epoch=run_lease["fencing_epoch"],
    )
    assert (lease.rendered, lease.closed) == ([url], 1)
    async with cast(Any, store)._operation_pool.acquire() as conn:
        kinds = [
            json.loads(row["capabilities"])["resource_kind"]
            for row in await conn.fetch(
                "SELECT capabilities FROM dlightrag_answer_resources WHERE run_id = $1"
                " ORDER BY resource_id",
                uuid.UUID(run_id),
            )
        ]
    assert sorted(kinds) == ["conversion_snapshot", "web_render"]


async def test_a_run_that_never_renders_a_page_leases_no_browser(
    store: FingerprintingRunStore,
) -> None:
    provider = FakeProvider()
    prepared: list[dict[str, Any]] = []
    application, coordinator = _answer_runtime(store, browser_provider=provider, prepared=prepared)
    creation = await store.create_run(
        owner_id=_OWNER, request=_answer_run_request(), idempotency_fingerprint=_REQUEST_FINGERPRINT
    )
    await coordinator.start()
    coordinator.wake()
    try:
        await _settle(_status_is(store, creation.run.run_id, "succeeded"))
    finally:
        await coordinator.aclose()
        await application.aclose()

    run = await store.get_run(owner_id=_OWNER, run_id=creation.run.run_id)
    assert run is not None and run.result is not None
    assert [call["browsing"] is not None for call in prepared] == [True]
    assert provider.leased == 0


async def test_publication_correction_is_one_linked_agent_operation(
    store: FingerprintingRunStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository_calls = {"load": 0, "refresh": 0}
    decoded_rows = 0
    original_load = PGAgentSessionRepository.load
    original_refresh = PGAgentSessionRepository.refresh
    original_decode = pg_session_repository._decode_entry

    def counted_decode(*args: Any, **kwargs: Any) -> Any:
        nonlocal decoded_rows
        decoded_rows += 1
        return original_decode(*args, **kwargs)

    async def counted_load(
        repository: PGAgentSessionRepository,
        session_id: SessionId,
    ) -> Any:
        repository_calls["load"] += 1
        return await original_load(repository, session_id)

    async def counted_refresh(
        repository: PGAgentSessionRepository,
        session_id: SessionId,
        *,
        previous: Any,
    ) -> Any:
        repository_calls["refresh"] += 1
        return await original_refresh(repository, session_id, previous=previous)

    monkeypatch.setattr(PGAgentSessionRepository, "load", counted_load)
    monkeypatch.setattr(PGAgentSessionRepository, "refresh", counted_refresh)
    monkeypatch.setattr(pg_session_repository, "_decode_entry", counted_decode)
    turns = [
        AssistantTurn(
            text="Draft answer with broken Artifact.",
            tool_calls=(),
            stop_reason="stop",
            usage_details={"input_tokens": 3, "output_tokens": 2},
        ),
        AssistantTurn(
            text="Answer after queued follow-up.",
            tool_calls=(),
            stop_reason="stop",
            usage_details={"input_tokens": 4, "output_tokens": 2},
        ),
        AssistantTurn(
            text="Answer after terminal-race steer.",
            tool_calls=(),
            stop_reason="stop",
            usage_details={"input_tokens": 5, "output_tokens": 2},
        ),
        AssistantTurn(
            text="Corrected answer.",
            tool_calls=(),
            stop_reason="stop",
            usage_details={"input_tokens": 6, "output_tokens": 2},
        ),
    ]

    async def model(**_kwargs: Any) -> AssistantTurn:
        return turns.pop(0)

    profile = ModelProfile(context_window_tokens=1_000_000)
    orchestrator = RunOrchestrator(
        modules=PORTLESS_MODULES,
        accepted=ACCEPTED,
        hosts=corpus_hosts(_retrieve_visual),
        context_factory=ContextAssembler,
        model_func=model,
        model_profile=profile,
        telemetry=NOOP_TELEMETRY,
    )
    plan = _plan_of(orchestrator)
    publication_calls = 0

    async def publication_plan(
        _root: Any,
        *,
        answer: str,
        attachments: Any,
        accepted: Any = None,
        limits: Any,
        evidence: Any,
        protected_digests: Any = frozenset(),
        protected_index: Any = None,
        protected_text_exempt_names: Any = (),
    ) -> PublicationPlan:
        nonlocal publication_calls
        del attachments, accepted, limits, evidence, protected_digests, protected_index
        del protected_text_exempt_names
        publication_calls += 1
        if publication_calls == 1:
            return PublicationPlan(
                answer=answer,
                issues=(
                    ArtifactIssue(
                        kind="missing_file",
                        description="report is missing",
                    ),
                ),
            )
        return PublicationPlan(
            answer=answer,
            issues=(
                ArtifactIssue(
                    kind="missing_file",
                    description="report is still missing after correction",
                ),
            ),
        )

    monkeypatch.setattr(
        "dlightrag.application.answer.execution.finish.publication_plan", publication_plan
    )
    control_polls = 0
    acknowledged_controls: set[int] = set()

    async def pending_controls(**_kwargs: Any) -> tuple[dict[str, Any], ...]:
        nonlocal control_polls
        control_polls += 1
        if control_polls == 1 and 1 not in acknowledged_controls:
            return (
                {
                    "control_sequence": 1,
                    "kind": "follow_up",
                    "content": "queued follow-up",
                },
            )
        if control_polls == 6 and 2 not in acknowledged_controls:
            return (
                {
                    "control_sequence": 2,
                    "kind": "steer",
                    "content": "late steer becomes follow-up",
                },
            )
        return ()

    async def acknowledge_controls(**kwargs: Any) -> bool:
        acknowledged_controls.update(int(item) for item in kwargs["control_sequences"])
        return True

    store.load_pending_agent_controls = pending_controls  # type: ignore[method-assign]
    store.acknowledge_agent_controls = acknowledge_controls  # type: ignore[method-assign]
    application, coordinator = _answer_runtime(store, orchestrator=orchestrator)
    request = _answer_run_request(agent_run_plan=plan)
    creation = await store.create_run(
        owner_id=_OWNER,
        request=request,
        idempotency_fingerprint=run_request_fingerprint(request),
    )
    claimed = await store.claim_next(worker_id="history-seed")
    assert claimed is not None
    session_id = SessionId(_answer_run_input().agent_session_id)
    history: list[UserMessageEntry] = []
    parent_id: EntryId | None = None
    for index in range(1000):
        entry = UserMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=datetime.datetime.now(datetime.UTC),
            parent_entry_id=parent_id,
            content=f"historical question {index}",
        )
        history.append(entry)
        parent_id = entry.entry_id
    assert parent_id is not None
    head = LaneHead(LaneId.main(), parent_id)
    state = LaneState(LaneId.main())
    seeded = await claimed.execution.session_repository.transact(
        session_id=session_id,
        fencing_epoch=claimed.execution.fencing_epoch,
        transaction=SessionTransaction.from_parts(
            entries=history,
            register_writes=[SetRegister(head), SetRegister(state)],
            expectations=[
                RegisterExpectation(head.ref, None),
                RegisterExpectation(state.ref, None),
            ],
        ),
    )
    assert isinstance(seeded, TransactionCommit)
    await store.release_for_shutdown(
        owner_id=_OWNER,
        run_id=creation.run.run_id,
        worker_id="history-seed",
        fencing_epoch=claimed.run.fencing_epoch,
    )
    await coordinator.start()
    coordinator.wake()
    try:
        await _settle(_status_is(store, creation.run.run_id, "succeeded"))
    finally:
        await coordinator.aclose()
        await application.aclose()

    run = await store.get_run(owner_id=_OWNER, run_id=creation.run.run_id)
    assert run is not None and run.result is not None
    assert run.result["answer"] == "Corrected answer."
    operations = run.result["trace"]["agent_operations"]
    assert [item["purpose"] for item in operations] == [
        "question",
        "follow_up",
        "follow_up",
        "publication_correction",
    ]
    assert len({item["operation_id"] for item in operations}) == 4
    assert [item["usage"] for item in operations] == [
        {"input_tokens": 3, "output_tokens": 2},
        {"input_tokens": 4, "output_tokens": 2},
        {"input_tokens": 5, "output_tokens": 2},
        {"input_tokens": 6, "output_tokens": 2},
    ]
    # The Session is read whole once and its 1,000 historical rows are decoded once; local
    # snapshot projection eliminates redundant refreshes within each linked Operation.
    assert repository_calls == {"load": 1, "refresh": 11}
    assert decoded_rows == 1000
    # Detached-parent baseline: load=4, decoded_rows=4,000, refresh=26.
    assert publication_calls == 2
    residual_outcome = {
        "status": "failed",
        "issues": [
            {
                "kind": "missing_file",
                "description": "report is still missing after correction",
            }
        ],
    }
    assert run.result["artifact_outcome"] == residual_outcome
    assert operations[-1]["publication_outcome"] == residual_outcome
    assert run.result["trace"]["usage"]["usage_details"] == {
        "input_tokens": 18,
        "output_tokens": 8,
    }
    assert acknowledged_controls == {1, 2}
    events = await store.read_event_page(owner_id=_OWNER, run_id=creation.run.run_id)
    assert sum(event.event_type == "reset" for event in events) == 1
    routing = await store.load_routing(owner_id=_OWNER, run_id=creation.run.run_id)
    assert routing is not None
    reader = PGAgentSessionRepository(
        pool=cast(Any, store)._operation_pool,
        owner_id=_OWNER,
        run_id=uuid.UUID(creation.run.run_id),
        worker_id="reader",
        lease_owner="reader",
        fencing_epoch=1,
    )
    snapshot = await reader.load(SessionId(routing.agent_session_id))
    assert [entry.entry_type for entry in snapshot.tree.ancestry()[-8:]] == [
        "user_message",
        "assistant_message",
        "user_message",
        "assistant_message",
        "user_message",
        "assistant_message",
        "user_message",
        "assistant_message",
    ]
    users = [entry for entry in snapshot.tree.ancestry() if isinstance(entry, UserMessageEntry)]
    assert users[-3].content == "queued follow-up"
    assert users[-2].content == "late steer becomes follow-up"
    # A Fork continues after the corrected answer, not after the one that was refused.
    corrected_head = snapshot.tree.lane(LaneId.main()).head_entry_id
    assert corrected_head is not None
    assert routing.fork_point_entry_id == corrected_head.value


async def test_empty_canonical_uses_concurrently_advanced_refresh_for_restore(
    store: FingerprintingRunStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_load = PGAgentSessionRepository.load
    original_refresh = PGAgentSessionRepository.refresh
    original_transact = PGAgentSessionRepository.transact
    original_decode = pg_session_repository._decode_entry
    original_restore = driver_module.restore_durable_evidence
    counters = {"load": 0, "refresh": 0, "decoded_rows": 0}
    injected = False
    restored: list[SessionId] = []

    async def counted_load(
        repository: PGAgentSessionRepository,
        session_id: SessionId,
    ) -> Any:
        counters["load"] += 1
        return await original_load(repository, session_id)

    async def counted_refresh(
        repository: PGAgentSessionRepository,
        session_id: SessionId,
        *,
        previous: Any,
    ) -> Any:
        counters["refresh"] += 1
        return await original_refresh(repository, session_id, previous=previous)

    async def concurrent_transact(
        repository: PGAgentSessionRepository,
        *,
        session_id: SessionId,
        fencing_epoch: int,
        transaction: SessionTransaction[Any],
    ) -> Any:
        nonlocal injected
        if not injected:
            injected = True
            entry = UserMessageEntry(
                entry_id=EntryId.new(),
                session_id=session_id,
                timestamp=datetime.datetime.now(datetime.UTC),
                content="concurrently committed history",
            )
            head = LaneHead(LaneId.main(), entry.entry_id)
            state = LaneState(LaneId.main())
            committed = await original_transact(
                repository,
                session_id=session_id,
                fencing_epoch=fencing_epoch,
                transaction=SessionTransaction.from_parts(
                    entries=[entry],
                    register_writes=[SetRegister(head), SetRegister(state)],
                    expectations=[
                        RegisterExpectation(head.ref, None),
                        RegisterExpectation(state.ref, None),
                    ],
                ),
            )
            assert isinstance(committed, TransactionCommit)
        return await original_transact(
            repository,
            session_id=session_id,
            fencing_epoch=fencing_epoch,
            transaction=transaction,
        )

    def counted_decode(*args: Any, **kwargs: Any) -> Any:
        counters["decoded_rows"] += 1
        return original_decode(*args, **kwargs)

    async def tracked_restore(prepared: Any, repository: Any, session_id: SessionId) -> None:
        restored.append(session_id)
        await original_restore(prepared, repository, session_id)

    monkeypatch.setattr(PGAgentSessionRepository, "load", counted_load)
    monkeypatch.setattr(PGAgentSessionRepository, "refresh", counted_refresh)
    monkeypatch.setattr(PGAgentSessionRepository, "transact", concurrent_transact)
    monkeypatch.setattr(pg_session_repository, "_decode_entry", counted_decode)
    monkeypatch.setattr(driver_module, "restore_durable_evidence", tracked_restore)

    async def model(**_kwargs: Any) -> AssistantTurn:
        return AssistantTurn(
            text="answer after concurrent history",
            tool_calls=(),
            stop_reason="stop",
            usage_details={"input_tokens": 2, "output_tokens": 1},
        )

    profile = ModelProfile(context_window_tokens=1_000_000)
    orchestrator = RunOrchestrator(
        modules=PORTLESS_MODULES,
        accepted=ACCEPTED,
        hosts=corpus_hosts(_retrieve_visual),
        context_factory=ContextAssembler,
        model_func=model,
        model_profile=profile,
        telemetry=NOOP_TELEMETRY,
    )
    plan = _plan_of(orchestrator)
    application, coordinator = _answer_runtime(store, orchestrator=orchestrator)
    await coordinator.start()
    request = _answer_run_request(agent_run_plan=plan)
    creation = await store.create_run(
        owner_id=_OWNER,
        request=request,
        idempotency_fingerprint=run_request_fingerprint(request),
    )
    coordinator.wake()
    try:
        await _settle(_status_is(store, creation.run.run_id, "succeeded"))
    finally:
        await coordinator.aclose()
        await application.aclose()

    run = await store.get_run(owner_id=_OWNER, run_id=creation.run.run_id)
    assert run is not None and run.result is not None
    assert injected is True
    assert restored == [SessionId(_answer_run_input().agent_session_id)]
    assert counters["load"] == 1
    assert counters["decoded_rows"] == 1
    assert counters["refresh"] > 1


def _answer_runtime(
    store: FingerprintingRunStore,
    *,
    orchestrator: RunOrchestrator | None = None,
    history_sink: list[list[dict[str, Any]]] | None = None,
    registry: ResourceRegistry | Callable[[dict[str, Any]], ResourceRegistry] | None = None,
    lineage_adoption: bool = True,
    browser_provider: BrowserProvider | None = None,
    prepared: list[dict[str, Any]] | None = None,
    image_budget: RunImageBudget | None = None,
) -> tuple[Application, RunCoordinator]:
    """Compose the final executor and coordinator over the throwaway database.

    A ``registry`` factory is given what the executor prepares the Run with, as the
    resolver is, and ``prepared`` collects each such call. A Run is executed by
    ``orchestrator``, or by an agent that searches and answers with the cited answer, and
    ``history_sink`` collects the messages that agent's model is sent. ``image_budget`` is what
    the images of earlier turns are charged to, for a Run that is sent any.
    """
    config = DlightragConfig(  # pyright: ignore[reportCallIssue, reportArgumentType]
        runtime=RuntimeConfig(
            query=LaneRuntimeConfig(
                worker_concurrency=1,
                max_nonterminal_runs=30_000,
            )
        ),
        answer={
            "agent": {"execution_environment": "disabled"},
            "generation": {"lineage_adoption": lineage_adoption},
        },
    )
    components = _compose(config)
    application = Application(config, components)
    orchestrator = orchestrator or _orchestrator(_cited_answer(sent=history_sink))

    executor = AnswerExecutor(
        modules=(),
        store=store,
        blob_store=PGRunBlobStore(pool=store._operation_pool),  # noqa: SLF001
        warm=components.retrieval.warm,
        retrieve=components.retrieval.retrieve_result,
        models=components.models,
        capabilities=components.capabilities,
        resources=AnswerResourceResolver(
            settings=answer_resource_settings(config),
            models=components.models,
            capabilities=components.capabilities,
        ),
        settings=answer_executor_settings(config),
        telemetry=NOOP_TELEMETRY,
        # The models, and the revision, `_answer_run_input` pins.
        bindings=static_source(
            ModelSettings(model="test-default-model"),
            **{role: ModelSettings(model=f"test-{role}-model") for role in MODEL_ROLE_NAMES},
        ),
        execution_environment=config.answer.agent.execution_environment,
        agent_layers=DeclaredLayers(),
        sandbox=HostSandboxProvider(),
        browser=(
            AgentBrowserBinding(
                browser_provider, browser_settings(idle=30.0), idle_accounts_binding()
            )
            if browser_provider is not None
            else None
        ),
    )

    async def _prepare(**kwargs: Any) -> OrchestratorRun:
        projected: PriorTurns = kwargs.get("projected_history") or PriorTurns()
        if prepared is not None:
            prepared.append(kwargs)
        return OrchestratorRun(
            orchestrator=orchestrator,
            image_budget=image_budget,
            image_descriptions=[],
            query_images=None,
            history=projected,
            current_image_count=0,
            workspaces=["default"],
            registry=registry(kwargs) if callable(registry) else registry,
        )

    stand_in_for_assembly(executor, _prepare)
    coordinator = RunCoordinator(
        store=store,
        executors={"answer": executor},
        query_worker_concurrency=1,
        corpus_mutation_worker_concurrency=1,
    )
    return application, coordinator


def _has_searched(messages: Any) -> bool:
    """Whether the turn being asked of has a search result: a tool result that follows the newest
    question, which is a user message of plain text (the visual lane that carries a found image
    is a user message too, but of blocks, and the Run's own date and time, which closes every
    request, is not a question)."""
    for message in reversed(list(messages)):
        if message["role"] == "tool":
            return True
        if (
            message["role"] == "user"
            and isinstance(message["content"], str)
            and "Current date and time" not in message["content"]
        ):
            return False
    return False


def _cited_answer(
    *, sent: list[list[dict[str, Any]]] | None = None
) -> Callable[..., Awaitable[AssistantTurn]]:
    """The model of a Run that searches the knowledge base once, for the visual passage, and
    answers citing it.

    ``sent`` collects the messages each call to the model receives, which is the history it saw.
    """

    async def model(**kwargs: Any) -> AssistantTurn:
        messages = kwargs["messages"]
        if sent is not None:
            sent.append(messages)
        if _has_searched(messages):
            return AssistantTurn(text="the drawing shows it [1]", tool_calls=(), stop_reason="stop")
        return AssistantTurn(
            text="",
            tool_calls=(ToolCall("search-1", "search_knowledge_base", {"query": "why"}),),
            stop_reason="tool_use",
        )

    return model


async def _read_session(store: FingerprintingRunStore, run_id: str, session_id: str) -> Any:
    """The Session as it is stored, read the way the Run's own worker would."""
    repository = PGAgentSessionRepository(
        pool=cast(Any, store)._operation_pool,
        owner_id=_OWNER,
        run_id=uuid.UUID(run_id),
        worker_id="reader",
        lease_owner="reader",
        fencing_epoch=1,
    )
    return await repository.load(SessionId(session_id))


async def _retrieve_visual(query: str) -> RetrievalResult:
    return RetrievalResult(
        contexts={
            "chunks": [
                {
                    "chunk_id": "c1",
                    "content": "evidence",
                    "reference_id": "1",
                    "file_path": "book.pdf",
                    "_workspace": "default",
                    "_evidence_key": "search_knowledge_base:c1",
                    "image_data": _VISUAL_B64,
                    "metadata": {
                        "source_type": "corpus",
                        "source_uri": "corpus://book.pdf",
                        "source_download_locator": "/srv/private/book.pdf",
                        "title": "book.pdf",
                    },
                }
            ],
            "entities": [],
            "relationships": [],
        },
        trace={"retrieval": "ok"},
    )


class _AdoptThenParkProvider(_AsyncChildProvider):
    def __init__(self):
        super().__init__(child_evidence=True)
        self.partial_adoption_settled = asyncio.Event()

    async def __call__(self, **kwargs):
        parent = "spawn_agent" in {tool.name for tool in kwargs.get("tools") or ()}
        if parent and self.parent_calls == 2:
            self.parent_calls += 1
            return AssistantTurn(
                text="",
                tool_calls=(
                    ToolCall(
                        id="parent-after-adoption",
                        name="search_knowledge_base",
                        arguments={"query": "cross check child evidence"},
                    ),
                ),
                stop_reason="tool_use",
            )
        if parent and self.parent_calls == 3:
            self.parent_calls += 1
            self.partial_adoption_settled.set()
            await asyncio.Event().wait()
        return await super().__call__(**kwargs)


async def _leave_a_child_result_holding_the_lane(store: FingerprintingRunStore, owner: str) -> str:
    """Stop a Run's worker while its child-result Operation holds the Lane."""
    provider = _AdoptThenParkProvider()
    orchestrator = _orchestrator(provider)
    application, coordinator = _answer_runtime(store=store, orchestrator=orchestrator)
    creation = await store.create_run(
        owner_id=owner,
        request=_answer_run_request(agent_run_plan=_plan_of(orchestrator)),
    )
    try:
        await coordinator.start()
        coordinator.wake()
        await asyncio.wait_for(provider.parent_progressed.wait(), 10)
        provider.release_children.set()
        await asyncio.wait_for(provider.partial_adoption_settled.wait(), 10)
    finally:
        provider.release_children.set()
        await coordinator.aclose()
        await application.aclose()
    return creation.run.run_id


async def test_a_reclaim_resumes_the_operation_holding_the_lane_before_new_input(
    store: FingerprintingRunStore,
) -> None:
    owner = "owner-reclaim-after-adoption"
    run_id = await _leave_a_child_result_holding_the_lane(store, owner)
    # New input waits for the reclaim. The Operation holding the Lane runs first, and
    # takes the steer at its next checkpoint instead of being displaced by it.
    assert await store.enqueue_agent_control(
        owner_id=owner, run_id=run_id, kind="steer", content="Prefer the official report."
    )
    resumed_provider = _AsyncChildProvider(resumed_parent=True)
    resumed_orchestrator = _orchestrator(resumed_provider)
    resumed_application, resumed = _answer_runtime(store=store, orchestrator=resumed_orchestrator)
    try:
        await resumed.start()
        resumed.wake()
        run = await _wait_for_status(
            store, owner_id=owner, run_id=run_id, status="succeeded", timeout=15
        )
    finally:
        await resumed.aclose()
        await resumed_application.aclose()
    assert resumed_provider.child_calls == 0
    # One call settles the interrupted request, and the steer earns one more.
    assert resumed_provider.parent_calls == 2
    assert len(run.result["contexts"]["chunks"]) == 1
    assert run.result["usage"]["child_usage_details"] == {"input_tokens": 8, "output_tokens": 4}
    assert [op["purpose"] for op in run.result["trace"]["agent_operations"]] == [
        "question",
        "resumed",
    ]


async def test_a_run_takes_back_the_lane_a_cancelled_run_left_held(
    store: FingerprintingRunStore,
) -> None:
    owner = "owner-cancelled-holder"
    holder = await _leave_a_child_result_holding_the_lane(store, owner)
    # A queued Run is cancelled without a worker, so nothing closes the Operation it
    # left holding the Lane: the next Run on the Lane does.
    cancelled = await store.request_cancellation(owner_id=owner, run_id=holder)
    assert cancelled.outcome == "cancelled"
    provider = _AsyncChildProvider(resumed_parent=True)
    orchestrator = _orchestrator(provider)
    application, coordinator = _answer_runtime(store=store, orchestrator=orchestrator)
    follow_up = await store.create_run(
        owner_id=owner,
        request=_answer_run_request(agent_run_plan=_plan_of(orchestrator)),
    )
    try:
        await coordinator.start()
        coordinator.wake()
        run = await _wait_for_status(
            store, owner_id=owner, run_id=follow_up.run.run_id, status="succeeded", timeout=15
        )
    finally:
        await coordinator.aclose()
        await application.aclose()
    assert run.result["answer"] == "parent synthesis after child settlement"
    reader = PGAgentSessionRepository(
        pool=cast(Any, store)._operation_pool,
        owner_id=owner,
        run_id=uuid.UUID(follow_up.run.run_id),
        worker_id="reader",
        lease_owner="reader",
        fencing_epoch=1,
    )
    snapshot = await reader.load(SessionId(_REQUEST["agent_session_id"]))
    states = [
        record.value.state
        for record in snapshot.registers
        if isinstance(record.value, OperationStateRegister)
    ]
    assert sum(isinstance(state, OperationCancelled) for state in states) == 1
