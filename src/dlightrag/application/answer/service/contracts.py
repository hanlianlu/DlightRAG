# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What an Answer is asked and tells: its requests, receipts and errors, and the ports it is built on."""

from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Protocol

from dlightrag.application.answer.capabilities import AnswerCapabilities, RequestModelContext
from dlightrag.application.answer.client_contracts import AnswerEffort
from dlightrag.application.answer.errors import (
    ACTIVE_RUN_LIMIT,
    ACTIVE_RUN_LIMIT_MESSAGE,
    OWNER_DAILY_TOKEN_LIMIT_EXCEEDED,
    OWNER_DAILY_TOKEN_LIMIT_MESSAGE,
)
from dlightrag.application.answer.execution.input import AnswerRunRequest
from dlightrag.application.answer.feedback import AnswerFeedback
from dlightrag.application.answer.image_capability import AnswerImageCapability
from dlightrag.application.answer.records.routing import RoutingAcceptance
from dlightrag.application.answer.resources.images import QueryImageDescriber
from dlightrag.application.answer.resources.resolver import ResolvedAnswerResources
from dlightrag.application.answer.views.child_roster import (
    ChildRosterPageRequest,
    ChildRosterRowPage,
)
from dlightrag.application.errors import (
    ApplicationConflictError,
    ApplicationInputError,
    ApplicationUnavailableError,
)
from dlightrag.application.runs import RunAdmissionScheduler, RunReplayer
from dlightrag.engine.agent.environment.sandbox import EgressProfile
from dlightrag.engine.agent.run.bindings import RunConnectionBinding
from dlightrag.engine.agent.run.execution.lineage import RunBlobReader
from dlightrag.engine.agent.run.images import RunImagePolicy
from dlightrag.engine.agent.run.resources.models import ResourceInput
from dlightrag.engine.ai.bindings import Bindings
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.settings import ChatModelSelector
from dlightrag.engine.rag.retrieval.models import MetadataFilter, RetrievalOptions
from dlightrag.engine.rag.retrieval.planner import RetrievalPlanner
from dlightrag.engine.runtime.records import (
    ArtifactReferenceKind,
    PendingArtifact,
    PendingArtifactReference,
    PreparedRunEnvelope,
    RunArtifactReference,
    RunFetchedResource,
    RunRecord,
)
from dlightrag.engine.runtime.records import RunCreation as RuntimeRunCreation
from dlightrag.engine.runtime.records import RunEvent as RuntimeRunEvent

#: Accepted input uploads, in the precedence one ordinal resolves against.
INPUT_REFERENCE_KINDS: tuple[ArtifactReferenceKind, ...] = (
    "current_attachment",
    "history_attachment",
)

#: The most characters a steering instruction, a Child control or a continuation query may hold.
AGENT_CONTROL_CONTENT_LIMIT = 20_000
CHILD_CONTROL_SUCCESS_OUTCOMES: frozenset[str] = frozenset(
    {"queued", "consumed", "accepted", "cancellation_requested"}
)


def child_control_succeeded(outcome: str) -> bool:
    """Return whether one owner Child control was durably applied."""
    return outcome in CHILD_CONTROL_SUCCESS_OUTCOMES


@dataclass(frozen=True, slots=True)
class AnswerHistoryResource:
    """One accepted upload carried from an owned prior run into this request."""

    run_id: str
    source_ordinal: int
    digest: str
    filename: str
    mime_type: str
    byte_size: int
    reference_kind: ArtifactReferenceKind = "current_attachment"


@dataclass(frozen=True, slots=True)
class AgentEffortOffer:
    """The agent efforts one deployment applies for one caller, and the level that caller's
    Answers run at when they choose none."""

    levels: tuple[AnswerEffort, ...]
    default: AnswerEffort | None


class Caller(Protocol):
    """Whoever submits an Answer: the verified facts a Runtime Policy may name them by.

    It has the shape of the Application's ``Principal``, which every transport's identity
    satisfies. It is stated here because Answer imports nothing of access: who may
    submit was decided before a submission reaches it.
    """

    @property
    def user_id(self) -> str: ...

    @property
    def auth_mode(self) -> str: ...

    @property
    def claims(self) -> Mapping[str, object]: ...


class RunAccess(Protocol):
    """What the access rules say of whoever an Answer is accepted for: may they query these workspaces, what
    they look at of them, and whether that still reads a Run's workspaces.

    Stated here, like ``Caller`` and ``RunPolicies``, because Answer imports nothing of access. A transport
    resolves the workspaces a person names, and the one acceptance asks the rules about every set it takes
    (``require_query``), so an entrance that forgets to ask cannot start a Run on what the person may not
    read. It keeps what the rules looked at (``standing``) in the Run, and a Run that is not a person's own
    submission asks the rules again with it (``readable``), now, so a rule withdrawn since reaches that Run
    and not only a person's turn.
    """

    async def require_query(
        self, caller: Caller | None, /, *, workspaces: Sequence[str]
    ) -> None: ...

    async def fingerprint(self) -> str: ...

    async def standing(
        self, caller: Caller | None, /, *, confirmed_at: datetime | None = None
    ) -> Mapping[str, object]: ...

    async def readable(
        self,
        standing: Mapping[str, object],
        /,
        *,
        owner_id: str,
        workspaces: Sequence[str],
    ) -> Sequence[str]: ...


@dataclass(frozen=True, slots=True)
class StartedBy:
    """A person's command starts this Run, so the Runtime Policies are read for them as for their message.

    ``caller`` is ``None`` where the deployment tells no one apart. A Run with no ``StartedBy`` is one
    nobody submitted, and is accepted under the values the Run it continues was accepted under.
    """

    caller: Caller | None


class RunPolicies(Protocol):
    """What the Runtime Policies decide about an Answer, read for whoever submits it.

    Every call reads the current document, so a change holds for the next submission.
    A document that can no longer be read raises, and a submission is then refused rather
    than admitted under a default.
    """

    async def effort_ceiling(self, caller: Caller | None, /) -> AnswerEffort: ...

    async def active_run_limit(self, caller: Caller | None, /) -> int | None: ...

    async def owner_daily_token_limit(self, caller: Caller | None, /) -> int | None: ...

    async def sandbox_egress(self, caller: Caller | None, /) -> EgressProfile: ...


@dataclass(frozen=True, slots=True)
class AnswerRequest:
    """One authorized answer request over concrete canonical workspaces.

    Authorization happens before this contract exists: the workspace set is the
    already-expanded canonical result, never a policy wildcard, a token claim,
    or a user-visible display name.
    """

    query: str
    workspaces: tuple[str, ...]
    history: tuple[Mapping[str, Any], ...] = ()
    episodic_summary: str = ""
    retrieval: RetrievalOptions = RetrievalOptions()
    filters: MetadataFilter | None = None
    semantic_highlights: bool = False
    resources: tuple[ResourceInput, ...] = ()
    history_resources: tuple[AnswerHistoryResource, ...] = ()
    parent_run_id: str | None = None
    continuation_kind: str | None = None
    #: The goal identity of a goal round, so its settlement can tell which goal it served.
    goal_id: str | None = None
    goal_revision: int | None = None
    goal_round: int | None = None
    agent_session_id: str = ""
    agent_lane_id: str = "main"
    source_lane_id: str | None = None
    requested_skill: str | None = None
    #: The caller's own agent effort for this run, when one was chosen.
    effort: AnswerEffort | None = None
    #: The IANA time zone of whoever the run is for, when it is known: the Run states its start in
    #: that zone as well as in UTC. A fact of this request, not a setting of its owner.
    timezone: str | None = None
    #: The run is asked to read nothing of the owner's other conversations (ADR 0019).
    independent: bool = False


@dataclass(frozen=True, slots=True)
class AnswerInputArtifact:
    """One accepted run input upload, read back with its stored bytes."""

    reference_kind: ArtifactReferenceKind
    ordinal: int
    filename: str
    mime_type: str
    digest: str
    content: bytes


@dataclass(frozen=True, slots=True)
class RunResourceDescriptor:
    """One run-scoped byte surface, resolved from whichever registry owns it.

    A run records bytes in two registries: the accepted input artifacts and
    publications of ``dlightrag_answer_run_artifacts``, and the resources a worker
    fetched, rendered, or adopted during the run. Both name the same
    content-addressed blob plane, so one id resolves to one digest and one read
    path serves them all.
    """

    resource_id: str
    registry: Literal["artifact", "resource"]
    reference_kind: ArtifactReferenceKind | None
    ordinal: int
    filename: str
    mime_type: str
    digest: str


@dataclass(frozen=True, slots=True)
class AgentControlReceipt:
    """One ordered control accepted for a live Run."""

    run_id: str
    control_sequence: int
    kind: str


@dataclass(frozen=True, slots=True)
class HumanWaitResponseReceipt:
    """Result of one owner human-wait response against a paused Answer Run (ADR 0136)."""

    status: Literal["resumed", "already_resolved", "conflict"]
    run_id: str
    wait_id: str
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class ChildControlReceipt:
    """Durable result of one owner-scoped Child intervention."""

    run_id: str
    action: str
    outcome: str
    child_session_id: str | None = None
    request_id: str | None = None
    operation_id: str | None = None
    operation_sequence: int | None = None
    control_sequence: int | None = None
    consumed_at: Any | None = None
    status: str | None = None

    def payload(self) -> dict[str, Any]:
        """Return the transport-neutral control receipt document."""
        return child_control_receipt_payload(self)


def child_control_receipt_payload(receipt: Any) -> dict[str, Any]:
    """Project one Child control receipt for REST, MCP, and Web."""
    consumed = getattr(receipt, "consumed_at", None)
    isoformat = getattr(consumed, "isoformat", None)
    child_session_id = getattr(receipt, "child_session_id", None)
    operation_id = getattr(receipt, "operation_id", None)
    return {
        "run_id": receipt.run_id,
        "child_session_id": child_session_id or None,
        "request_id": getattr(receipt, "request_id", None),
        "action": receipt.action,
        "outcome": receipt.outcome,
        "operation_id": operation_id or None,
        "operation_sequence": getattr(receipt, "operation_sequence", None),
        "control_sequence": getattr(receipt, "control_sequence", None),
        "consumed_at": isoformat() if callable(isoformat) else consumed,
        **({"status": receipt.status} if getattr(receipt, "status", None) is not None else {}),
    }


@dataclass(frozen=True, slots=True)
class AgentTranscriptTail:
    """Bounded application projection shared by every transport."""

    run_id: str
    status: str
    messages: tuple[Mapping[str, Any], ...]


@dataclass(frozen=True, slots=True)
class ChildObservation:
    """Bounded child transcript, control, question, and result lineage."""

    run_id: str
    child: Mapping[str, Any]
    transcript: tuple[Mapping[str, Any], ...]
    controls: tuple[Mapping[str, Any], ...]
    questions: tuple[Mapping[str, Any], ...]
    result: Mapping[str, Any] | None

    def payload(self) -> dict[str, Any]:
        """Return the transport-neutral observation document."""
        return {
            "run_id": self.run_id,
            "child": dict(self.child),
            "transcript": [dict(item) for item in self.transcript],
            "controls": [dict(item) for item in self.controls],
            "questions": [dict(item) for item in self.questions],
            "result": dict(self.result) if self.result is not None else None,
        }


#: One Activity page holds this many messages unless the caller asks for fewer.
# A search answers with every match in one Run, and a Run is bounded: the ceiling is a guard
# against a single character matching thousands of messages, not a page size. The answer states
# how many matches there are, so a reader is never shown a silently shortened list.
ACTIVITY_PAGE_DEFAULT_LIMIT = 30
ACTIVITY_PAGE_MAX_LIMIT = 50

ActivityFilter = Literal["all", "tools", "thinking", "failed", "compaction"]
ACTIVITY_FILTERS: frozenset[str] = frozenset({"all", "tools", "thinking", "failed", "compaction"})


@dataclass(frozen=True, slots=True)
class ActivityCounts:
    """Whole-agent step counts across the entire Run, independent of the loaded page slice."""

    all: int
    tools: int
    thinking: int
    failed: int
    compaction: int

    def payload(self) -> dict[str, int]:
        return {
            "all": self.all,
            "tools": self.tools,
            "thinking": self.thinking,
            "failed": self.failed,
            "compaction": self.compaction,
        }


@dataclass(frozen=True, slots=True)
class ActivityPage:
    """One page of an Agent Session's public transcript, oldest message first.

    The page holds the newest messages older than the caller's cursor. ``next_before`` is the
    cursor of the next older page, or None when this page reaches the start. ``running`` says
    whether the Session's agent is still working, so a call without a result is in flight.
    ``counts`` carries the whole-agent totals across every filter category so filter tabs always
    reflect the entire agent rather than the currently loaded page.
    """

    messages: tuple[Mapping[str, Any], ...]
    next_before: int | None
    running: bool
    counts: ActivityCounts | None = None

    def payload(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "messages": [dict(item) for item in self.messages],
            "next_before": self.next_before,
            "running": self.running,
        }
        if self.counts is not None:
            body["counts"] = self.counts.payload()
        return body


class AnswerRequestError(ApplicationInputError):
    """A steering, child-control, continuation, or feedback request is invalid as given."""


class AnswerConnectionsChangedError(ApplicationConflictError):
    """The owner's Connections kept changing while an Answer was being accepted."""

    def __init__(self) -> None:
        super().__init__("Connections changed; submit the Answer again")


class ActiveRunLimitError(ApplicationUnavailableError):
    """The owner already has as many Answers in progress as the policy lets them.

    It is the caller's own limit rather than the deployment's, so transports answer it as a
    refusal to retry once one of their Answers has ended (HTTP 429), under a kind of its own.
    """

    error_kind = ACTIVE_RUN_LIMIT

    def __init__(self, limit: int) -> None:
        super().__init__(ACTIVE_RUN_LIMIT_MESSAGE)
        self.limit = limit


class DailyTokenLimitError(ApplicationUnavailableError):
    """The owner reached their rolling 24-hour Answer token limit (HTTP 429)."""

    error_kind = OWNER_DAILY_TOKEN_LIMIT_EXCEEDED

    def __init__(self, limit: int, *, spent: int | None = None) -> None:
        super().__init__(OWNER_DAILY_TOKEN_LIMIT_MESSAGE)
        self.limit = limit
        self.spent = spent


class AnswerRunAcceptor[T](RunReplayer[T], Protocol):
    """Persist or replay one prepared run, optionally with an atomic domain link."""

    async def accept_run(
        self,
        *,
        envelope: PreparedRunEnvelope,
        run_id: str,
        artifacts: Sequence[PendingArtifact] = (),
        references: Sequence[PendingArtifactReference] = (),
        routing: RoutingAcceptance | None = None,
        connection_bindings: tuple[RunConnectionBinding, ...] = (),
    ) -> T | None: ...


TranscriptScope = Literal["run", "lane"]
"""Which messages a transcript read asks for: the named Run's, or a Session's lane across Runs.

A conversation's agent is one Session across the Runs that continue it, so both questions are
asked of the same Session and only the caller knows which one it means.
"""


class AnswerRunRepository(AnswerRunAcceptor[RuntimeRunCreation], Protocol):
    """The owner-scoped durable operations the Answer services perform."""

    async def get_run(self, *, owner_id: str, run_id: str) -> RunRecord | None: ...

    async def enqueue_agent_control(
        self, *, owner_id: str, run_id: str, kind: str, content: str
    ) -> Mapping[str, Any] | None: ...

    async def resolve_human_wait(
        self,
        *,
        owner_id: str,
        run_id: str,
        wait_id: str,
        action: Literal["reply", "hand_back"],
        selected_option: str | None = None,
        text: str | None = None,
        observation_text: str | None = None,
    ) -> Mapping[str, Any]: ...

    async def list_child_sessions(
        self, *, owner_id: str, run_id: str
    ) -> tuple[Mapping[str, Any], ...]: ...

    async def list_child_sessions_page(
        self,
        *,
        owner_id: str,
        run_id: str,
        page: ChildRosterPageRequest,
    ) -> ChildRosterRowPage: ...

    async def load_agent_transcript(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str | None,
        limit: int,
        before: int | None = None,
        scope: TranscriptScope = ...,
        since: int | None = None,
    ) -> tuple[Mapping[str, Any], ...]: ...

    async def load_agent_transcript_counts(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str,
    ) -> Mapping[str, int]: ...

    async def load_agent_transcript_filtered(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str,
        activity_filter: str,
        limit: int,
        before: int | None = None,
        since: int | None = None,
    ) -> tuple[tuple[Mapping[str, Any], ...], int | None]: ...

    async def load_agent_transcript_entry(
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str,
        sequence: int,
    ) -> Mapping[str, Any] | None: ...

    async def search_run_transcript(
        self,
        *,
        owner_id: str,
        run_id: str,
        terms: Sequence[str],
        require_all: bool,
        limit: int = ...,
    ) -> tuple[Mapping[str, Any], ...]: ...

    async def load_run_timeline_steps(
        self, *, owner_id: str, run_id: str
    ) -> tuple[Mapping[str, Any], ...]: ...

    async def load_run_timeline_token(
        self, *, owner_id: str, run_id: str
    ) -> Mapping[str, Any] | None: ...

    async def load_timeline_entries(
        self,
        *,
        owner_id: str,
        run_id: str,
        keys: Sequence[tuple[str, int]],
    ) -> tuple[Mapping[str, Any], ...]: ...

    async def load_tool_subjects(
        self, *, owner_id: str, run_id: str, call_ids: Sequence[str]
    ) -> Mapping[str, str]: ...

    async def put_answer_feedback(
        self,
        *,
        owner_id: str,
        run_id: str,
        agent: str,
        sequence: int,
        value: str,
        reasons: Sequence[str],
        note: str | None,
    ) -> AnswerFeedback | None: ...

    async def delete_answer_feedback(
        self, *, owner_id: str, run_id: str, agent: str, sequence: int
    ) -> None: ...

    async def list_answer_feedback(
        self, *, owner_id: str, run_id: str
    ) -> tuple[AnswerFeedback, ...]: ...

    async def load_child_session(
        self, *, owner_id: str, run_id: str, child_session_id: str
    ) -> Mapping[str, Any] | None: ...

    async def list_child_controls(
        self, *, owner_id: str, run_id: str, child_session_id: str, limit: int
    ) -> tuple[Mapping[str, Any], ...]: ...

    async def list_child_guidance(
        self, *, owner_id: str, run_id: str, child_session_id: str, limit: int
    ) -> tuple[Mapping[str, Any], ...]: ...

    async def enqueue_child_control(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
        worker_id: str | None = None,
        fencing_epoch: int | None = None,
    ) -> Mapping[str, Any] | bool: ...

    async def continue_child_session(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
        reauthorize_user_cancelled: bool = False,
        worker_id: str | None = None,
        fencing_epoch: int | None = None,
    ) -> Mapping[str, Any] | bool: ...

    async def cancel_child_session_by_owner(
        self,
        *,
        owner_id: str,
        run_id: str,
        child_session_id: str,
        submission_key: str,
        parent_session_id: str | None = None,
    ) -> Mapping[str, Any]: ...

    async def reply_child_guidance(
        self,
        *,
        owner_id: str,
        run_id: str,
        request_id: str,
        content: str,
        submission_key: str,
        origin: str = "user",
        parent_session_id: str | None = None,
        worker_id: str | None = None,
        fencing_epoch: int | None = None,
    ) -> Mapping[str, Any] | bool: ...

    async def list_run_artifacts(
        self, *, owner_id: str, run_id: str
    ) -> tuple[RunArtifactReference, ...]: ...

    async def list_fetched_resources(
        self, *, owner_id: str, run_id: str
    ) -> tuple[RunFetchedResource, ...]: ...

    async def read_run_resource_row(
        self, *, owner_id: str, run_id: str, resource_id: str
    ) -> RunFetchedResource | None: ...

    async def latest_run_attachment(
        self, *, owner_id: str, run_id: str, safe_name: str
    ) -> RunFetchedResource | None: ...


class SizedRunBlobReader(RunBlobReader, Protocol):
    """The opaque bytes seam, with the size a Published Artifact is served by; Answer metadata
    never owns blob persistence."""

    async def size(self, *, owner_id: str, digest: str) -> int | None: ...


class RunScheduler(RunAdmissionScheduler, Protocol):
    """The started coordinator accepted runs execute and stream through."""

    def cancel_local(self, owner_id: str, run_id: str) -> None: ...

    def subscribe(
        self, *, owner_id: str, run_id: str, after_sequence: int = 0
    ) -> AsyncGenerator[RuntimeRunEvent]: ...


class RetrievalPlanning(Protocol):
    """The retrieval facts acceptance needs before a run is scheduled."""

    def planner_for(
        self, bindings: Bindings, model_profile: ModelProfile | None = None
    ) -> RetrievalPlanner: ...

    def warm(self, workspaces: Sequence[str]) -> None: ...

    async def schema_for(self, workspaces: Sequence[str]) -> dict[str, Any]: ...


class AnswerCapabilityReader(Protocol):
    """The public immutable capability snapshot callers may read."""

    async def read(self, bindings: Bindings, /) -> AnswerCapabilities: ...


class AnswerCapabilityPlanner(Protocol):
    """Role profiles and image policy one acceptance pins itself against."""

    async def refresh_vlm(self, bindings: Bindings, /) -> AnswerCapabilities: ...

    def current_profiles(self, bindings: Bindings, /) -> dict[ChatModelSelector, ModelProfile]: ...

    def request_model_context(
        self, bindings: Bindings, pinned: Mapping[ChatModelSelector, ModelProfile] | None, /
    ) -> RequestModelContext: ...

    def answer_image_policy(self, profile: ModelProfile, /) -> RunImagePolicy: ...

    async def confirmed_live_answer_context(
        self, bindings: Bindings, models: RequestModelContext, /
    ) -> tuple[RequestModelContext, AnswerImageCapability | None]: ...


class QueryImageRuntime(Protocol):
    """The model runtime acceptance describes current-turn images with."""

    def query_image_describer(self, bindings: Bindings, /) -> QueryImageDescriber: ...


class AnswerResourcePreparer(Protocol):
    """Resource materialization and resolution shared with run execution."""

    async def pin_current_image_links(
        self,
        bindings: Bindings,
        request: AnswerRunRequest,
        attachment_bytes: Sequence[bytes],
        /,
    ) -> tuple[AnswerRunRequest, list[bytes]]: ...

    async def resolve(
        self,
        resources: list[ResourceInput] | None,
        /,
        *,
        bindings: Bindings,
        models: RequestModelContext,
        confirm_image_context: Callable[
            [RequestModelContext],
            Awaitable[tuple[RequestModelContext, AnswerImageCapability | None]],
        ],
        resource_identity: str | None = None,
    ) -> ResolvedAnswerResources: ...
