# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Whole Answers, driven at the executor layer over a scripted model provider.

``run_rig`` stops at the first model call; ``AnswerWorld`` runs a Run to its end. It builds a
real ``AnswerExecutor`` over a real ``AnswerModelRuntime`` (real ``ToolModel`` and
``CompletionModel`` over a ``RecordingProvider``), the real resource resolver, and the in-memory
Agent Session and workspace stores. The three seams the executor reaches outside its package are
doubles that record: retrieval (``engine.rag`` answers a fixed ``RetrievalResult`` and notes each
call) and the run store. The Run executes under a real ``RunSession``. What a Run hands back is what it sent a provider and what it stored, so a
refactor under the executor is checked against bytes, not against its own structure.

The driver relies on what ``AnswerExecutor.execute`` itself uses (a ``RunSession``, the Session
repository, the stores). Every nondeterministic input is frozen by ``freeze_answer_inputs``.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
import uuid
from collections import deque
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest
from dlightrag_memory import MemoryProvenance, MemoryRecord
from dlightrag_memory.ports import SearchCandidate
from pydantic import BaseModel

from dlightrag.agent_modules.connections.module import ConnectionsModule
from dlightrag.agent_modules.skills.module import SkillsModule
from dlightrag.application.answer.capabilities import RequestModelContext
from dlightrag.application.answer.execution.contracts import AnswerExecutorSettings
from dlightrag.application.answer.execution.executor import AnswerExecutor
from dlightrag.application.answer.execution.input import (
    AnswerRunInput,
    AttachmentReference,
    PinnedModelProfile,
    child_model_guidance,
    model_reasoning_settings,
)
from dlightrag.application.answer.highlights import SemanticHighlightSettings
from dlightrag.application.answer.image_capability import AnswerImageCapability
from dlightrag.application.answer.model_runtime import (
    AnswerModelRuntime,
    AnswerModelRuntimeSettings,
)
from dlightrag.application.answer.records.routing import RoutingRecord
from dlightrag.application.answer.resources.resolver import (
    AnswerResourceResolver,
    AnswerResourceSettings,
)
from dlightrag.engine.agent.environment.layers import DeclaredLayers
from dlightrag.engine.agent.run.bindings import (
    ConnectionResourceOperations,
    ConnectionSurface,
    RunConnectionBinding,
)
from dlightrag.engine.agent.run.composer import Registry, admit, compose
from dlightrag.engine.agent.run.contract import Door
from dlightrag.engine.agent.run.images import RunImagePolicy
from dlightrag.engine.agent.session.ids import LaneId, SessionId
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.session.registers import LaneState
from dlightrag.engine.agent.session.transactions import (
    SessionTransaction,
    TransactionCommit,
    TransactionOutcome,
)
from dlightrag.engine.agent.skills import SkillsBundleFactory
from dlightrag.engine.agent.tools.contracts import ToolDeclaration
from dlightrag.engine.ai.bindings import Bindings
from dlightrag.engine.ai.capacity import CONTEXT_POLICY_REVISION, ModelProfile
from dlightrag.engine.ai.fingerprints import model_invocation_fingerprint
from dlightrag.engine.ai.messages import AssistantTurn
from dlightrag.engine.ai.reasoning import ReasoningLevels, ReasoningProfile
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import CHAT_MODEL_SELECTORS, ChatModelSelector, ModelSettings
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.evidence.model import EVIDENCE_SCHEMA_REVISION
from dlightrag.engine.rag.retrieval.models import MetadataFilter, RetrievalOptions
from dlightrag.engine.rag.retrieval.results import RetrievalResult
from dlightrag.engine.runtime.coordinator import LeaseLostError
from dlightrag.engine.runtime.errors import RunExecutionError
from dlightrag.engine.runtime.records import RunEvent, Succeeded
from dlightrag.engine.web_sources.rotation import KeyedWebSourceAdapter
from dlightrag.engine.web_sources.service import WebSourceService
from tests.support.answer_children import InMemoryChildSessions
from tests.support.host_sandbox import HostSandboxProvider
from tests.support.in_memory_session_repository import RecordingAgentSessionRepository
from tests.support.model_connections import StaticBindings, StaticBindingsSource, StaticPosition
from tests.support.model_provider import ProviderRequest, RecordingProvider
from tests.support.modules import registry_of, replacing
from tests.support.run_session import emitted, run_session
from tests.support.run_store import MemoryRunStore
from tests.support.tool_shapes import ToolShape
from tests.support.workspace_store import InMemoryWorkspaceStore

#: The instant every clock the answer path reads is frozen at.
FROZEN_NOW = datetime.datetime(2026, 3, 14, 9, 26, 53, tzinfo=datetime.UTC)
#: The salt a Run mints its Resource handles from, fixed so the handles a request prints are too.
RESOURCE_IDENTITY = "5e" * 32
OWNER_ID = "owner-golden"
SESSION_ID = "0192f0a0-0000-7000-8000-000000000001"
WORKSPACE = "docs"

_REASONING = ReasoningProfile(
    format="openai",
    levels=ReasoningLevels(
        off="none", minimal=None, low="low", medium="medium", high="high", xhigh=None, max=None
    ),
)
#: The facts every role is pinned with. The window puts the compaction trigger at 12,000 tokens,
#: so a modest history crosses it; reasoning is verified, so the ``medium`` the query role asks for
#: reaches the wire.
ANSWER_PROFILE = ModelProfile(
    context_window_tokens=80_192, max_output_tokens=8_192, reasoning=_REASONING
)

type Step = str | AssistantTurn | Callable[[ProviderRequest], str | AssistantTurn]


class Script:
    """The replies a provider gives, in order within each lane.

    A text step answers a streamed request and a turn step answers a tool turn; either may be a
    function of the request, for a reply that must name something the request printed. ``route``
    names the lane (one agent) a request belongs to, so Agents that run concurrently each read
    their own steps. A request that finds the wrong kind of step, or none, fails the test at once.
    """

    def __init__(
        self,
        steps: Sequence[Step] | Mapping[str, Sequence[Step]],
        route: Callable[[ProviderRequest], str] | None = None,
    ) -> None:
        lanes = steps if isinstance(steps, Mapping) else {"main": steps}
        self._lanes = {lane: deque(items) for lane, items in lanes.items()}
        self.route = route or (lambda _request: "main")

    def _take(self, request: ProviderRequest, want: type) -> Any:
        lane = self.route(request)
        assert self._lanes[lane], f"the {lane} script ran out at a {want.__name__} request"
        step = self._lanes[lane].popleft()
        if callable(step):
            step = step(request)
        assert isinstance(step, want), f"the {lane} script has {step!r} for a {want.__name__}"
        return step

    def tool_turn(self, request: ProviderRequest) -> AssistantTurn:
        return cast(AssistantTurn, self._take(request, AssistantTurn))

    def text(self, request: ProviderRequest) -> str:
        return cast(str, self._take(request, str))

    def assert_spent(self) -> None:
        left = {lane: len(steps) for lane, steps in self._lanes.items() if steps}
        assert not left, f"scripted replies were never asked for: {left}"


class ScriptedRetrieval:
    """``engine.rag``'s retrieval, answered with fixed results and noting each call it was given.

    ``results`` are served in order, the last repeating. ``after_call`` runs once a result is ready
    and before it is returned, with the call's number, so a test can end a worker right there.
    """

    def __init__(
        self, *results: RetrievalResult, after_call: Callable[[int], None] | None = None
    ) -> None:
        self._results = results or (RetrievalResult(),)
        self._after_call = after_call
        self.calls: list[dict[str, Any]] = []

    async def __call__(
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
    ) -> RetrievalResult:
        del hl_keywords, ll_keywords, skip_planning
        self.calls.append(
            {
                "query": query,
                "workspaces": list(workspaces),
                "conversation_history": copy.deepcopy(list(conversation_history or ())),
                "top_k": retrieval.top_k,
                "chunk_top_k": retrieval.chunk_top_k,
                "federated_rerank": retrieval.federated_rerank,
                "bm25_query": bm25_query,
                "filters": filters.model_dump(mode="json") if filters is not None else None,
                "query_images": len(query_images),
                "image_descriptions": list(image_descriptions),
                "model_profile": asdict(model_profile) if model_profile is not None else None,
            }
        )
        number = len(self.calls)
        result = copy.deepcopy(self._results[min(number, len(self._results)) - 1])
        if self._after_call is not None:
            self._after_call(number)
        return result


def freeze_answer_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Freeze every identifier the answer path draws.

    The Session, Entry and Operation ids (UUIDv7), and the ids the agent spills tool output under
    become counters. A Run's own identities (the salt, the Session, the Run) are
    passed in by the cases, not drawn.
    """
    sessions = iter(range(1, 1_000_000))
    monkeypatch.setattr(
        "dlightrag.engine.agent.session.ids.new_uuid7",
        lambda: str(uuid.UUID(int=next(sessions), version=7)),
    )
    spills = iter(range(1, 1_000_000))
    monkeypatch.setattr(
        "dlightrag.engine.agent.run.agentspace.uuid4",
        lambda: uuid.UUID(int=next(spills), version=4),
    )


def role_settings(role: str) -> ModelSettings:
    """What one chat role is configured with: a model of its own name, and sampling."""
    return ModelSettings(
        provider="openai",
        model=f"golden-{role}",
        api_key="test-key",
        base_url="https://gateway.example/v1",
        temperature=0.2,
        reasoning="medium" if role == "query" else None,
        model_kwargs={"top_p": 0.9},
    )


def model_bindings(web_search: Sequence[str] = ()) -> StaticBindings:
    """The one Model Bindings revision every Run here is accepted on and executed on: a model of
    its own for each chat role, and a Web Search chain of ``web_search``, in order."""
    roles: dict[str, Any] = {
        role: role_settings(role) for role in CHAT_MODEL_SELECTORS if role != "default"
    }
    return StaticBindings(role_settings("default"), **roles).with_uses(
        web_search=[StaticPosition(adapter) for adapter in web_search]
    )


def pinned_models(
    bindings: StaticBindings, profile: ModelProfile
) -> tuple[PinnedModelProfile, ...]:
    """What acceptance pins for every chat role: the endpoint it would call, and what it measured."""
    return tuple(
        PinnedModelProfile(
            role=role,
            fingerprint=model_invocation_fingerprint(bindings.options(role)),
            profile=profile,
            reasoning_settings=model_reasoning_settings(bindings.options(role)),
        )
        for role in CHAT_MODEL_SELECTORS
    )


def answer_image_policy(max_images: int = 0) -> RunImagePolicy:
    """The transport policy of the answer model: images off unless a case opts in."""
    return RunImagePolicy(
        max_images=max_images,
        max_total_bytes=24_000_000,
        max_bytes_per_image=3_000_000,
        max_pixels=4_000_000,
        max_px=1536,
        min_px=1024,
        quality=89,
        min_quality=79,
    )


class _Capabilities:
    """The capability coordinator's answers the executor takes: pinned profiles and image policy."""

    def __init__(self, image_policy: RunImagePolicy) -> None:
        self._image_policy = image_policy

    def request_model_context(
        self, _bindings: Bindings, profiles: Mapping[ChatModelSelector, ModelProfile]
    ) -> Any:
        return RequestModelContext(
            extract=profiles["extract"], query=profiles["query"], vlm=profiles["vlm"]
        )

    def answer_image_policy(self, _profile: ModelProfile) -> RunImagePolicy:
        return self._image_policy

    async def pinned_answer_context(self, bindings: Bindings, models: RequestModelContext) -> Any:
        """The startup probe's answer: a case that gives the model images has a model that takes them."""
        if self._image_policy.max_images <= 0:
            return models, None
        query = bindings.options("query")
        return models, AnswerImageCapability(
            status="supported",
            configured_ceiling=self._image_policy.max_images,
            effective_max_images=self._image_policy.max_images,
            provider=query.provider,
            base_url=query.base_url,
            model=query.model,
            failure_kind=None,
        )


class RunStore(InMemoryChildSessions, MemoryRunStore):
    """The Answer run store as the executor reads it: the Runs' rows and events, one routing row,
    Children, no uploads, and attachment rows, which outlive the attempt that wrote them."""

    def __init__(self) -> None:
        self.fencing_epoch = 1
        InMemoryChildSessions.__init__(self, lambda: self.fencing_epoch)
        MemoryRunStore.__init__(self)
        #: The Skills the Session's earlier Runs loaded, which a scoped memory waits for.
        self.loaded_skills: tuple[str, ...] = ()
        #: The durable Skill events of the Session's earlier Runs, one tuple per Run, oldest first.
        self.session_skill_runs: tuple[Any, ...] = ()
        #: ``(run_id, relative_path)`` to its row, written by ``AnswerRepository`` as it settles.
        self.attachments: dict[tuple[str, str], Any] = {}

    async def load_routing(self, *, owner_id: str, run_id: str) -> RoutingRecord:
        return RoutingRecord(
            agent_session_id=SESSION_ID,
            agent_lane_id="main",
            source_lane_id=None,
        )

    async def get_run(self, *, owner_id: str, run_id: str) -> None:
        return None

    async def record_fork_point(self, **_kwargs: Any) -> bool:
        return True

    async def list_artifact_attachments(self, *, run_id: str, **_kwargs: Any) -> tuple[Any, ...]:
        return tuple(row for (run, _), row in self.attachments.items() if run == run_id)

    async def list_fetched_resources(self, **_kwargs: Any) -> tuple[()]:
        return ()

    async def branch_loaded_skills(self, **_kwargs: Any) -> tuple[str, ...]:
        return self.loaded_skills

    async def session_skill_records(self, **_kwargs: Any) -> tuple[Any, ...]:
        return self.session_skill_runs


class AnswerRepository(RecordingAgentSessionRepository[Any]):
    """The in-memory Session store, reading back the evidence a Run's request was committed with, as
    the PostgreSQL adapter does: the adapter is bound to one Run, and the latest evidence it reads
    is the one that Run itself wrote, never a Run's before it. ``run_id`` is the Run the next
    reads and writes belong to; ``AnswerWorld.run`` sets it. An attach's row is written into
    ``attachments`` by the commit that settles it."""

    def __init__(self, attachments: dict[tuple[str, str], Any]) -> None:
        super().__init__(fencing_epoch=1)
        self.run_id = ""
        self._attachments = attachments
        self._evidence: dict[tuple[SessionId, str], list[Any]] = {}

    async def transact(
        self,
        *,
        session_id: SessionId,
        fencing_epoch: int,
        transaction: SessionTransaction[Any],
    ) -> TransactionOutcome:
        outcome = await super().transact(
            session_id=session_id, fencing_epoch=fencing_epoch, transaction=transaction
        )
        if isinstance(outcome, TransactionCommit) and transaction.settlements:
            for settlement in transaction.settlements:
                self._evidence.setdefault((session_id, self.run_id), []).extend(
                    settlement.value.evidence
                )
                if row := settlement.value.artifact_attachment:
                    self._attachments[self.run_id, row.relative_path] = row
        return outcome

    async def load_latest_evidence(self, session_id: Any) -> Any:
        """The evidence this Run last settled in the Session, as the PostgreSQL adapter reads it."""
        written = self._evidence.get((session_id, self.run_id))
        return written[-1] if written else None


def _json(value: object) -> Any:
    """``value`` as the JSON a fixture stores, so a comparison is on bytes, not on Python types."""
    return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str))


@dataclass
class RunRecord:
    """One attempt of a Run: what it sent, what retrieval was asked, what the client saw, its end."""

    query: str
    requests: dict[str, list[ProviderRequest]]
    retrieval_calls: list[dict[str, Any]]
    client_events: list[str]
    tool_events: dict[str, list[dict[str, Any]]]
    outcome: str
    result: dict[str, Any] | None
    #: What the Session held when the attempt ended, for a case that asks to see it.
    session: dict[str, Any] | None = None

    def as_json(self) -> dict[str, Any]:
        return _json(
            {
                "query": self.query,
                "outcome": self.outcome,
                "requests": {
                    lane: [asdict(request) for request in requests]
                    for lane, requests in self.requests.items()
                },
                "retrieval_calls": self.retrieval_calls,
                "client_events": self.client_events,
                "tool_events": self.tool_events,
                "result": self.result,
                **({} if self.session is None else {"session": self.session}),
            }
        )


#: What the driver's executor accepts and holds a Run with: the knowledge base, the Web,
#: Resources, a sandbox and Artifacts, and Child Sessions. Every other Module is in the registry
#: and holds nothing, as in a deployment that configures none of them.
_MODULES = registry_of(ToolShape(environment=True), Path("."))

#: The one Connection a case may enable: its id, its token, and the tool its server publishes.
CONNECTION = ConnectionSurface(
    connection_id="a" * 32,
    token="notion",
    label="Notion",
    instructions="Search the workspace before fetching a page.",
)
CONNECTION_TOOL = "mcp__notion__search"


class _SearchArguments(BaseModel):
    query: str


def _connection_declaration() -> ToolDeclaration:
    return ToolDeclaration(CONNECTION_TOOL, "Search the connected workspace.", _SearchArguments)


def _connection_binding() -> RunConnectionBinding:
    return RunConnectionBinding(
        owner_id=OWNER_ID,
        connection_id=CONNECTION.connection_id,
        generation=1,
        activation_epoch=1,
        catalogue_digest="b" * 64,
    )


async def _bind_connections(*, owner_id: str) -> Any:
    """What binding the owner's one enabled Connection to a Run gives it."""
    return SimpleNamespace(
        tools=[_connection_declaration()],
        bindings=(_connection_binding(),),
        surface=(CONNECTION,),
        resource_tools_available=True,
    )


async def _resolve_connection_tools(*, bindings: Any, claim: Any) -> tuple[Any, ...]:
    return (_connection_declaration().bind(AsyncMock()),)


class RecallStore:
    """The memory store a Run recalls from: it finds the records it was given, and no standing ones."""

    def __init__(self, records: Sequence[MemoryRecord]) -> None:
        self._records = tuple(records)

    async def search(
        self, *, owner_id: str, query: str, limit: int, scopes: Collection[str] | None = None
    ) -> tuple[SearchCandidate, ...]:
        return tuple(
            SearchCandidate(record=record, leg="dense", score=1.0)
            for record in self._records
            if scopes is None or record.scope is None or record.scope in scopes
        )

    async def list_standing(
        self, *, owner_id: str, limit: int, scopes: Collection[str] | None = None
    ) -> tuple[list[MemoryRecord], int]:
        return [], 0


def remembered(body: str) -> MemoryRecord:
    """One fact the owner's memory holds."""
    return MemoryRecord(
        owner_id=OWNER_ID,
        memory_id="memory-1",
        kind="fact",
        body=body,
        provenance=MemoryProvenance(origin_kind="answer_run", origin_id="origin", run_id="origin"),
    )


@dataclass
class AnswerWorld:
    """One Session's executor, stores and provider, and the Runs driven through them in turn."""

    executor: AnswerExecutor
    provider: RecordingProvider
    script: Script
    retrieval: ScriptedRetrieval
    repository: AnswerRepository
    store: RunStore
    profile: ModelProfile
    bindings: StaticBindings
    tmp_path: Path
    blobs: dict[str, bytes]
    #: The Modules this process holds Runs with, and whether its owner's memory is on.
    modules: Registry = _MODULES
    memory: bool = False
    runs: list[RunRecord] = field(default_factory=list)
    _workspaces: dict[str, InMemoryWorkspaceStore] = field(default_factory=dict)
    _notes: dict[str, dict[str, bytes]] = field(default_factory=dict)

    def attach(self, filename: str, mime_type: str, content: bytes) -> AttachmentReference:
        """Upload ``content`` as an attachment of the next Run, by its digest."""
        digest = hashlib.sha256(content).hexdigest()
        self.blobs[digest] = content
        return AttachmentReference(digest, filename, mime_type, 0, len(content))

    async def prepared_input(
        self,
        query: str,
        *,
        run_id: str,
        attachments: Sequence[AttachmentReference],
        history: Sequence[Mapping[str, Any]] = (),
        episodic_summary: str = "",
        image_descriptions: Sequence[str] = (),
        timezone: str | None = None,
    ) -> dict[str, Any]:
        """The input an accepted Run is stored with: this executor's pins and the Plan it composes."""
        pins = pinned_models(self.bindings, self.profile)
        admitted = await admit(
            self.modules,
            Door(
                owner_id=OWNER_ID,
                caller=None,
                person_started=False,
                web_search=bool(self.bindings.web_search()),
                model_guidance=child_model_guidance(pins, effort_ceiling="max"),
                egress="allowlist",
            ),
        )
        plan = AgentRunPlan.from_tools(
            compose(self.modules, admitted.pins).declarations,
            model_role="query",
            context_policy_revision=CONTEXT_POLICY_REVISION,
        )
        connections = {
            "run_connection_bindings": admitted.connection_bindings,
            "connection_surface": admitted.connection_surface,
        }
        # What the Modules pinned beside their tools, as acceptance writes it into the input.
        stored = admitted.stored
        accepted = AnswerRunInput(
            query=query,
            workspaces=(WORKSPACE,),
            pinned_models=pins,
            context_policy_revision=CONTEXT_POLICY_REVISION,
            model_bindings_revision=self.bindings.revision,
            evidence_schema_revision=EVIDENCE_SCHEMA_REVISION,
            idempotency_fingerprint=f"submission-{run_id}",
            resource_identity=RESOURCE_IDENTITY,
            agent_run_plan=plan,
            agent_session_id=SESSION_ID,
            attachments=tuple(attachments),
            history=tuple(history),
            episodic_summary=episodic_summary,
            image_descriptions=tuple(image_descriptions),
            timezone=timezone,
            **connections,
        )
        # The Modules pinned memory on at the door; whether the owner's memory is on for this Run is
        # what the case says, as the owner's own setting would have said it at acceptance.
        return {
            **accepted.as_request(),
            **stored,
            "profile_memory_enabled": self.memory,
            "profile_memory_epoch": 0,
        }

    async def session_state(self) -> dict[str, Any]:
        """What the Session holds, as a case that asks to see it records it: whether it is faulted,
        whether its Lane is free for the next turn, and the turns it kept, by who spoke."""
        snapshot = await self.repository.load(SessionId(SESSION_ID))
        lane = snapshot.tree.lane(LaneId.main())
        state = lane.state.value
        assert isinstance(state, LaneState)
        return {
            "faulted": any(record.ref.kind == "session_fault" for record in snapshot.registers),
            "lane_free": state.active_operation_id is None,
            "turns": [
                [type(entry).__name__, getattr(entry, "content", None)]
                for entry in snapshot.tree.ancestry(LaneId.main())
            ],
        }

    def lose_worker(self) -> None:
        """Fence the claim in force, as a lease transfer does: its next write is refused."""
        self.store.fencing_epoch += 1
        self.repository.transfer_lease(self.store.fencing_epoch)
        for row in self.store.runs.values():
            row["fencing_epoch"] = self.store.fencing_epoch

    async def run(
        self,
        query: str,
        *,
        run_id: str,
        record: bool = True,
        attachments: Sequence[AttachmentReference] = (),
        recovered: bool = False,
        fails: bool = False,
        observe_session: bool = False,
        history: Sequence[Mapping[str, Any]] = (),
        episodic_summary: str = "",
        image_descriptions: Sequence[str] = (),
        timezone: str | None = None,
        began: datetime.datetime = FROZEN_NOW,
    ) -> RunRecord:
        """Execute one claimed Run to its end and return what it did.

        ``recovered`` claims it again after a worker was lost: at the fencing epoch the loss moved
        to, over the workspace the first attempt left. ``record`` False keeps a Run
        that only builds history out of the case's record. ``observe_session`` adds the Session as
        it stood when the Run ended. ``history`` and ``episodic_summary`` are what a stateless caller
        (REST, MCP) sends with its question, and ``image_descriptions`` what the acceptance
        pinned of its pictures. ``timezone`` is the zone the request named, if it did, and
        ``began`` the instant the Run's row says it began.
        """
        epoch = self.store.fencing_epoch
        self.repository.run_id = run_id
        workspace_store = self._workspaces.setdefault(run_id, InMemoryWorkspaceStore())
        workspace_store.session_notes = self._notes
        session = run_session(
            self.store,
            owner_id=OWNER_ID,
            run_id=run_id,
            worker_id=f"worker-{epoch}",
            fencing_epoch=epoch,
            started_at=began,
            prepared_input=await self.prepared_input(
                query,
                run_id=run_id,
                attachments=attachments,
                history=history,
                episodic_summary=episodic_summary,
                image_descriptions=image_descriptions,
                timezone=timezone,
            ),
            workspace_epoch=workspace_store.workspace_epoch if recovered else None,
            session_repository=self.repository,
            workspace_store=workspace_store,
        )
        earlier_events = len(emitted(self.store, run_id))

        first_request = len(self.provider.requests)
        first_retrieval = len(self.retrieval.calls)
        result: dict[str, Any] | None = None
        try:
            outcome = await self.executor.execute(session)
            await session.flush_tokens()
            assert isinstance(outcome, Succeeded), outcome
            result = _json(outcome.result)
            ended = "completed"
        except RunExecutionError as exc:
            if not fails:
                stopped = [
                    getattr(record.value, "state", None)
                    for record in (await self.repository.load(SessionId(SESSION_ID))).registers
                    if record.ref.kind == "operation_state"
                ]
                raise AssertionError(
                    f"the Run failed as {exc.kind}: {exc.public_message} ({exc.__cause__!r}); "
                    f"its Operations ended {stopped}"
                ) from exc
            ended = f"failed:{exc.kind}"
        except LeaseLostError:
            # A fenced worker's write is refused and the Run is left for the next claim.
            if not fails:
                raise
            ended = "lease_lost"
        finally:
            await session.aclose()
        attempt_events = emitted(self.store, run_id)[earlier_events:]
        lanes: dict[str, list[ProviderRequest]] = {}
        for request in self.provider.requests[first_request:]:
            lanes.setdefault(self.script.route(request), []).append(request)
        attempt = RunRecord(
            query=query,
            requests=lanes,
            retrieval_calls=self.retrieval.calls[first_retrieval:],
            client_events=_told_events(attempt_events),
            tool_events=_tool_events(attempt_events),
            outcome=ended,
            result=result,
            session=await self.session_state() if observe_session else None,
        )
        if record:
            self.runs.append(attempt)
        return attempt

    def golden(self, case: str, description: str) -> dict[str, Any]:
        """Everything the case recorded, in the shape its fixture stores."""
        self.script.assert_spent()
        document = golden_document(
            case, description, runs=[attempt.as_json() for attempt in self.runs]
        )
        text = json.dumps(document)
        leaked = [p for p in {str(self.tmp_path), str(self.tmp_path.resolve())} if p in text]
        assert not leaked, f"a path of this test leaked into the record: {leaked}"
        return document


#: The events that are the Run's own, so every other one is a Tool's.
_RUN_EVENTS = frozenset({"progress", "token", "reasoning", "reset", "done", "error"})


def _told_events(events: Sequence[RunEvent]) -> list[str]:
    """What a client is told of the answer: its phases, resets and text. Adjacent batches of one
    channel are joined, since where the session cut a batch depends on the clock."""
    told: list[str] = []
    channel: str | None = None
    for event in events:
        if event.event_type in ("token", "reasoning"):
            text = str(event.payload["text"])
            if channel == event.event_type:
                told[-1] += text
            else:
                told.append(f"{event.event_type}:{text}")
        elif event.event_type == "progress":
            told.append(f"phase:{event.payload['phase']}")
        elif event.event_type == "reset":
            told.append("reset_output")
        channel = event.event_type
    return told


def _tool_events(events: Sequence[RunEvent]) -> dict[str, list[dict[str, Any]]]:
    """What a client is told of a tool, without the wall time the call took and the id of the
    attempt; grouped by call, since two agents' calls interleave as they please."""
    told: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        if event.event_type in _RUN_EVENTS:
            continue
        shown = {k: v for k, v in event.payload.items() if k not in {"duration_ms", "attempt_id"}}
        told.setdefault(str(event.payload.get("call_id")), []).append({event.event_type: shown})
    return told


def golden_document(case: str, description: str, **body: Any) -> dict[str, Any]:
    """The shape every fixture shares: what case it is, that its data is invented, and its body."""
    return cast(
        dict[str, Any],
        _json(
            {
                "case": case,
                "description": " ".join(description.split()),
                "synthetic_data": "Every name, number and passage here is invented for this test.",
                **body,
            }
        ),
    )


def answer_world(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    script: Script | Sequence[Step],
    retrieval: ScriptedRetrieval,
    profile: ModelProfile = ANSWER_PROFILE,
    max_images: int = 0,
    web_search: Mapping[str, Callable[[str], KeyedWebSourceAdapter]] | None = None,
    recalled: Sequence[MemoryRecord] | None = None,
    connections: bool = False,
    skills: SkillsBundleFactory | None = None,
) -> AnswerWorld:
    """A frozen executor over a provider that answers from ``script``.

    ``web_search`` names the Web Search chain of the Model Bindings the Run is accepted on, in order,
    each position by its adapter and the source its key opens. ``recalled`` turns the owner's memory
    on, holding those records; ``connections`` enables one Connection for the owner; ``skills``
    serves the Skills a Run may load.
    """
    freeze_answer_inputs(monkeypatch)
    scripted = script if isinstance(script, Script) else Script(script)
    provider = RecordingProvider(reply=scripted.tool_turn, text=scripted.text)
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider", lambda *_args, **_kwargs: provider
    )
    bindings = model_bindings(tuple(web_search or ()))
    policy = answer_image_policy(max_images)
    models = AnswerModelRuntime(
        settings=AnswerModelRuntimeSettings(query_image_limit=0),
        scheduler=ModelScheduler(max_concurrency=4),
        telemetry=NOOP_TELEMETRY,
        vlm_image_policy=lambda _profile: policy,
        vlm_profile=lambda _bindings: profile,
    )
    if web_search:
        models._web = WebSourceService(build=web_search)  # pyright: ignore[reportPrivateUsage]
    capabilities = cast(Any, _Capabilities(policy))
    resolver = AnswerResourceResolver(
        settings=AnswerResourceSettings(
            max_attachments=6,
            max_attachment_bytes=10_000_000,
            max_total_attachment_bytes=20_000_000,
            image_max_bytes=5_000_000,
            image_max_pixels=4_000_000,
        ),
        models=models,
        capabilities=capabilities,
    )
    blobs: dict[str, bytes] = {}

    async def stream(*, owner_id: str, digest: str, **_range: Any) -> Any:
        if digest in blobs:
            yield blobs[digest]

    store = RunStore()
    (tmp_path / "corpus").mkdir()
    modules = (
        replacing(
            _MODULES,
            ConnectionsModule(
                _bind_connections,
                restore_tools=_resolve_connection_tools,
                resources=AsyncMock(spec=ConnectionResourceOperations),
            ),
        )
        if connections
        else _MODULES
    )
    if skills is not None:
        modules = replacing(modules, SkillsModule(skills))
    executor = AnswerExecutor(
        store=cast(Any, store),
        blob_store=cast(Any, SimpleNamespace(stream=stream)),
        warm=Mock(),
        retrieve=retrieval,
        models=models,
        capabilities=capabilities,
        resources=resolver,
        settings=AnswerExecutorSettings(
            default_top_k=10,
            default_chunk_top_k=20,
            semantic_highlights=SemanticHighlightSettings(
                enabled=False,
                timeout=10.0,
                max_concurrency=1,
                batch_size=1,
                max_input_chars=4096,
                cache_size=1,
            ),
        ),
        telemetry=NOOP_TELEMETRY,
        bindings=StaticBindingsSource(bindings),
        execution_environment="sandbox",
        agent_layers=DeclaredLayers(),
        sandbox=HostSandboxProvider(),
        workspace_root=str(tmp_path / "workspaces"),
        working_dir=str(tmp_path / "corpus"),
        modules=modules,
        skills_bundle_factory=skills,
        memory_store=cast(Any, RecallStore(recalled)) if recalled is not None else None,
        now=lambda: FROZEN_NOW,
    )
    return AnswerWorld(
        executor=executor,
        provider=provider,
        script=scripted,
        retrieval=retrieval,
        repository=AnswerRepository(store.attachments),
        store=store,
        profile=profile,
        bindings=bindings,
        tmp_path=tmp_path,
        blobs=blobs,
        modules=modules,
        memory=recalled is not None,
    )


__all__ = [
    "ANSWER_PROFILE",
    "CONNECTION_TOOL",
    "FROZEN_NOW",
    "WORKSPACE",
    "AnswerWorld",
    "RunRecord",
    "Script",
    "ScriptedRetrieval",
    "answer_world",
    "golden_document",
    "remembered",
]
