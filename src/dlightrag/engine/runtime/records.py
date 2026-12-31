# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Storage-neutral records for one durable run lifecycle."""

import datetime
import hashlib
import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from dlightrag.engine.runtime.agentspace import AgentspaceStore
from dlightrag.engine.runtime.contracts import RunKind, RunLane, RunPhase, RunStatus
from dlightrag.engine.runtime.policy import MAX_RECLAIMS_WITHOUT_PROGRESS
from dlightrag.engine.runtime.settlements import FetchedResourceSettlementUpdate
from dlightrag.engine.sources import DeclaredSource

# Event labels are executor-owned. RunRuntime orders and persists them without
# importing an operation-specific vocabulary.
type RunEventType = str
type ArtifactReferenceKind = Literal[
    "current_attachment",
    "history_attachment",
    "fetched_resource",
    "published_artifact",
]
#: How a graceful shutdown left one owned run.
type ShutdownOutcome = Literal["requeued", "cancelled", "lease_lost"]

_TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})
MAX_PREPARED_INPUT_BYTES = 8 * 1024 * 1024


class PreparedInputTooLargeError(ValueError):
    """A generic prepared Run envelope exceeds its durable size bound."""

    def __init__(self, *, encoded_bytes: int) -> None:
        self.encoded_bytes = encoded_bytes
        super().__init__(
            "prepared_input_too_large: "
            f"{encoded_bytes} bytes exceed the {MAX_PREPARED_INPUT_BYTES} byte bound"
        )


def canonical_run_request_json(request: Mapping[str, Any]) -> str:
    """Serialize a run request to its one durable JSON representation."""
    return json.dumps(
        dict(request),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def run_request_fingerprint(request: Mapping[str, Any]) -> str:
    """Digest one canonical public request for submission replay comparison."""
    encoded = canonical_run_request_json(request).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def require_prepared_input_bounds(prepared_input: Mapping[str, Any]) -> None:
    """Enforce the one generic canonical bound for durable execution input."""
    encoded = canonical_run_request_json(prepared_input).encode("utf-8")
    if len(encoded) > MAX_PREPARED_INPUT_BYTES:
        raise PreparedInputTooLargeError(encoded_bytes=len(encoded))


def artifact_digest(content: bytes) -> str:
    """Content address for one immutable run artifact."""
    return hashlib.sha256(content).hexdigest()


def parse_run_id(run_id: str) -> uuid.UUID | None:
    """Parse an opaque run id; malformed caller input reads as unknown."""
    try:
        return uuid.UUID(str(run_id))
    except ValueError:
        return None


class IdempotencyKeyConflict(RuntimeError):
    """One submitter reused a submission key with different normalized input."""


class RunAdmissionLimitExceededError(RuntimeError):
    """A deployment-wide nonterminal admission limit was reached."""


class SessionWorkBusyError(RuntimeError):
    """Another Run already holds this Session's work head.

    Admission claims the Session's one work slot in the same transaction that links a
    conversation turn, so two producers can never both be admitted: the loser is a typed
    refusal naming the Run that holds the slot, not a crash later on the agent lane.
    """

    def __init__(self, active_run_id: str | None = None) -> None:
        super().__init__(f"Session is already working on run {active_run_id}")
        self.active_run_id = active_run_id


class ActiveRunLimitExceededError(RuntimeError):
    """The submitter already holds as many queued or running Runs as an envelope allows."""

    def __init__(self, limit: int) -> None:
        super().__init__(f"Active run limit of {limit} reached")
        self.limit = limit


class OwnerDailyTokenLimitExceededError(RuntimeError):
    """The submitter's rolling 24-hour token spend reached an envelope's daily limit."""

    def __init__(self, limit: int, *, spent: int | None = None) -> None:
        super().__init__(f"Owner daily token limit of {limit} reached")
        self.limit = limit
        self.spent = spent


@dataclass(frozen=True, slots=True)
class RunAccessScope:
    """The authorization scope required to observe or cancel one run."""

    kind: Literal["owner", "workspace"]
    scope_id: str


@dataclass(frozen=True, slots=True)
class PreparedRunEnvelope:
    """Generic durable input submitted by an Application use case.

    ``payload`` is opaque to RunRuntime. ``accepted_input`` is the bounded
    terminal-surviving projection. ``supersedes_run_id`` is an explicit generic
    acceptance relationship, never parsed from an operation payload. A
    submission key is mandatory even when the external caller did not provide
    one; the Application then uses the run id.

    ``active_run_limit`` is how many Runs of this kind the owner may hold queued
    or running, this one included; None is no limit. It is a condition of this
    acceptance only: it is not stored with the Run and not part of its request
    fingerprint, so a keyed replay is never refused by a limit that has changed.
    """

    run_kind: RunKind
    lane: RunLane
    submitted_by: str
    access_scope: RunAccessScope
    submission_key: str
    request_fingerprint: str
    payload: Mapping[str, Any]
    accepted_input: Mapping[str, Any]
    retention_seconds: int
    supersedes_run_id: str | None = None
    active_run_limit: int | None = None
    owner_daily_token_limit: int | None = None


@dataclass(frozen=True, slots=True)
class RunRecord:
    """Authoritative lifecycle state of one durable run.

    Durable progress replaces the checkpoint-era turn and recovery counters:
    ``durable_progress_version`` advances only on live fenced work — model
    turn appends, compaction appends, and live effect settlements. Recovery
    prelude (interrupted ``never`` intents, contract changes, workspace-epoch
    handoff) does not advance it.
    """

    run_id: str
    run_kind: RunKind
    lane: RunLane
    submitted_by: str
    access_scope: RunAccessScope
    submission_key: str
    request_fingerprint: str
    prepared_input: Mapping[str, Any] | None
    status: RunStatus
    phase: RunPhase | None
    stop_reason: str | None
    cancel_requested_at: datetime.datetime | None
    lease_owner: str | None
    lease_expires_at: datetime.datetime | None
    fencing_epoch: int
    durable_progress_version: int
    last_reclaim_progress_version: int
    reclaims_without_progress: int
    next_event_sequence: int
    events_trimmed_at: datetime.datetime | None
    result: Mapping[str, Any] | None
    error_kind: str | None
    error_message: str | None
    created_at: datetime.datetime
    updated_at: datetime.datetime
    started_at: datetime.datetime | None
    finished_at: datetime.datetime | None
    purge_after: datetime.datetime | None = None
    next_attempt_at: datetime.datetime | None = None
    checkpoint: Mapping[str, Any] | None = None
    handoff_started_at: datetime.datetime | None = None
    superseded_by_run_id: str | None = None
    agent_workspace_epoch: int | None = None
    #: The bounded public envelope (query, workspaces, attachment
    #: identities) that survives the terminal transition: prepared_input_json
    #: is cleared at finish, so post-terminal readers project from this.
    accepted_input: Mapping[str, Any] | None = None

    @property
    def owner_id(self) -> str:
        """The owner scope id; new callers should read access_scope."""
        return self.access_scope.scope_id

    def request_input(self) -> Mapping[str, Any]:
        """The run's public request for projection: envelope first, then input.

        Terminal transitions clear ``prepared_input_json``; the accepted
        envelope is the durable public face readers use for history, workspace
        download authorization, and turn projection.
        """
        return self.accepted_input or self.prepared_input or {}

    @property
    def cancel_requested(self) -> bool:
        return self.cancel_requested_at is not None

    @property
    def terminal(self) -> bool:
        return self.status in _TERMINAL_STATUSES


@dataclass(frozen=True, slots=True)
class ReclaimState:
    """The three durable-progress counters one reclaim consults and updates."""

    durable_progress_version: int
    last_reclaim_progress_version: int
    reclaims_without_progress: int


@dataclass(frozen=True, slots=True)
class ReclaimDecision:
    """What one expired-lease reclaim decided: claimable or abandoned."""

    abandoned: bool
    reclaims_without_progress: int
    last_reclaim_progress_version: int


def advance_reclaim(
    state: ReclaimState,
    *,
    max_reclaims: int = MAX_RECLAIMS_WITHOUT_PROGRESS,
) -> ReclaimDecision:
    """Advance the reclaim counters for one expired-lease reclaim.

    Progress since the last reclaim resets the no-progress counter to one (this
    reclaim itself). Consecutive reclaims without durable progress abandon the
    run once the declared bound is reached: the fourth such reclaim abandons
    under the default bound.
    """
    if max_reclaims < 1:
        raise ValueError("max_reclaims must be positive")
    if state.durable_progress_version > state.last_reclaim_progress_version:
        return ReclaimDecision(
            abandoned=False,
            reclaims_without_progress=1,
            last_reclaim_progress_version=state.durable_progress_version,
        )
    reclaims = state.reclaims_without_progress + 1
    return ReclaimDecision(
        abandoned=reclaims >= max_reclaims,
        reclaims_without_progress=reclaims,
        last_reclaim_progress_version=state.last_reclaim_progress_version,
    )


@dataclass(frozen=True, slots=True)
class RunEvent:
    """One durable event in a run's gap-free sequence."""

    sequence: int
    event_type: RunEventType
    payload: Mapping[str, Any]
    created_at: datetime.datetime


@dataclass(frozen=True, slots=True)
class RunCreation:
    """Result of an owner-scoped create, including idempotent replays."""

    run: RunRecord
    replayed: bool


class SessionRepository(Protocol):
    """The Session store a claimed Run carries: coherent reads and the atomic transaction.

    The runtime only carries it from the claim to the executor, so it names none of the Session's
    types. The agent kernel's ``AgentSessionRepository`` is what the executor reads it as, and the
    kernel's repository satisfies this one.
    """

    async def load(self, session_id: Any) -> Any: ...

    async def refresh(self, session_id: Any, *, previous: Any) -> Any: ...

    async def transact(self, *, session_id: Any, fencing_epoch: int, transaction: Any) -> Any: ...


@dataclass(frozen=True, slots=True, init=False)
class RunExecutionContext:
    """The immutable claim-bound execution surface one worker receives.

    The PostgreSQL adapter creates this binding at claim/reclaim: owner id,
    run id, worker id, lease owner, and fencing epoch are embedded. Answer-owned
    facilities fail explicitly when an executor for another run kind asks for
    them, while Answer consumers retain their non-optional bound interfaces.
    """

    owner_id: str
    run_id: str
    worker_id: str
    lease_owner: str
    fencing_epoch: int
    _session_repository: SessionRepository | None
    workspace_store: AgentspaceStore | None

    def __init__(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        lease_owner: str,
        fencing_epoch: int,
        session_repository: SessionRepository | None = None,
        workspace_store: AgentspaceStore | None = None,
    ) -> None:
        object.__setattr__(self, "owner_id", owner_id)
        object.__setattr__(self, "run_id", run_id)
        object.__setattr__(self, "worker_id", worker_id)
        object.__setattr__(self, "lease_owner", lease_owner)
        object.__setattr__(self, "fencing_epoch", fencing_epoch)
        object.__setattr__(self, "_session_repository", session_repository)
        object.__setattr__(self, "workspace_store", workspace_store)

    @property
    def session_repository(self) -> SessionRepository:
        """Return the Session repository bound to this claimed run."""
        if self._session_repository is None:
            raise RuntimeError("claimed run has no Agent Session repository")
        return self._session_repository


@dataclass(frozen=True, slots=True)
class ClaimedRun:
    """A run this worker now owns, with its claim-bound execution surface."""

    run: RunRecord
    execution: RunExecutionContext


@dataclass(frozen=True, slots=True)
class LeaseRenewal:
    """Whether a fenced worker still owns its run and its cancellation state."""

    renewed: bool
    cancel_requested: bool


@dataclass(frozen=True, slots=True)
class TerminalOutcome:
    """Result of a fenced terminal transition and its single terminal event."""

    committed: bool
    status: RunStatus | None
    event_sequence: int | None


@dataclass(frozen=True, slots=True)
class Succeeded:
    """Execution succeeded; the coordinator still owns the terminal write."""

    result: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class Failed:
    """Execution failed with an optional durable partial result."""

    error_kind: str
    error_message: str
    result: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class Deferred:
    """Execution yielded its local slot until a durable retry time or human wake."""

    checkpoint: Mapping[str, Any]
    next_attempt_at: datetime.datetime
    phase: RunPhase = "deferred"


@dataclass(frozen=True, slots=True)
class WaitingForRepair:
    """Execution needs operator repair while retaining its mutation barrier."""

    checkpoint: Mapping[str, Any]


type RunExecutionOutcome = Succeeded | Failed | Deferred | WaitingForRepair


@dataclass(frozen=True, slots=True)
class CancellationOutcome:
    """Result of a scoped cancellation request.

    ``rejected`` means execution crossed its durable external handoff and the
    runtime deliberately did not set ``cancel_requested_at``.
    """

    outcome: Literal["unknown", "cancelled", "pending", "already_terminal", "rejected"]
    run: RunRecord | None


@dataclass(frozen=True, slots=True)
class SweepOutcome:
    """Rows the slot-free sweeper finalized in one pass."""

    cancelled: int
    abandoned: int


@dataclass(frozen=True, slots=True)
class DeletedRun:
    """One run a deletion or retention prune removed."""

    owner_id: str
    run_id: str
    run_kind: RunKind


@dataclass(frozen=True, slots=True)
class DeletedSession:
    """One Agent Session whose row a deletion or retention prune removed.

    The row takes the Session's pointers and snapshots with it; the files its heads held on
    disk are the caller's to reclaim, and this is what tells it which Sessions went.
    """

    owner_id: str
    session_id: str


@dataclass(frozen=True, slots=True)
class RunDeletion:
    """Rows and now-unreferenced blobs removed by deletion or retention."""

    runs: int
    artifacts: int
    deleted: tuple[DeletedRun, ...] = ()
    #: The Agent Sessions no routed Run referenced any longer, so the same deletion removed them.
    sessions: tuple[DeletedSession, ...] = ()


@dataclass(frozen=True, slots=True)
class PendingPublication:
    """Staged workspace bytes to attach at successful terminal commit."""

    resource_id: str
    reference_kind: ArtifactReferenceKind
    filename: str
    mime_type: str
    content: bytes
    #: The Agent Session that published it, so the durable row is adoptable by this
    #: conversation's later Runs and by no other Session or owner.
    session_id: str | None = None
    #: The Artifact root inside the publishing Run's workspace, and how the browser
    #: should present it. The resource id is derived from this path, which is what
    #: makes the handle a later turn can name already known when the tool returns.
    relative_path: str = ""
    presentation: str = "download"
    label: str = ""
    #: The conversion view a later Run adopts with the product, as the rows a read of
    #: it would settle, or nothing when the product needs none or has none.
    view: tuple[FetchedResourceSettlementUpdate, ...] = ()
    #: What this product was built from, and the handles its sources were published under.
    #: They ride on the product's Resource capabilities, which is what lets a later Run that
    #: reopens the published version get the files that rebuild it (ADR 0038).
    declared_sources: tuple[DeclaredSource, ...] = ()


@dataclass(frozen=True, slots=True)
class PendingArtifact:
    """Immutable bytes in one owner's content-addressed namespace."""

    content: bytes

    @property
    def digest(self) -> str:
        return artifact_digest(self.content)


@dataclass(frozen=True, slots=True)
class PendingArtifactReference:
    """One ordered run input or discovered resource pointing at stored bytes."""

    resource_id: str
    reference_kind: ArtifactReferenceKind
    ordinal: int
    digest: str
    filename: str
    mime_type: str
    transform_locator: Mapping[str, Any] = field(default_factory=dict[str, Any])


@dataclass(frozen=True, slots=True)
class RunFetchedResource:
    """Durable catalog entry for one fixed Web or tool-attachment snapshot."""

    resource_id: str
    ordinal: int
    digest: str
    filename: str
    mime_type: str
    source_locator: bytes
    capabilities: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class RunArtifactReference:
    """A stored run-artifact reference read back with its creation time."""

    resource_id: str
    reference_kind: ArtifactReferenceKind
    ordinal: int
    digest: str
    filename: str
    mime_type: str
    transform_locator: Mapping[str, Any]
    created_at: datetime.datetime


__all__ = [
    "RunEvent",
    "RunEventType",
    "RunRecord",
    "ActiveRunLimitExceededError",
    "OwnerDailyTokenLimitExceededError",
    "ArtifactReferenceKind",
    "CancellationOutcome",
    "ClaimedRun",
    "Deferred",
    "Failed",
    "IdempotencyKeyConflict",
    "LeaseRenewal",
    "MAX_PREPARED_INPUT_BYTES",
    "PendingArtifact",
    "PendingPublication",
    "PendingArtifactReference",
    "PreparedInputTooLargeError",
    "PreparedRunEnvelope",
    "ReclaimDecision",
    "ReclaimState",
    "RunAccessScope",
    "RunArtifactReference",
    "RunAdmissionLimitExceededError",
    "SessionWorkBusyError",
    "RunFetchedResource",
    "RunCreation",
    "DeletedRun",
    "DeletedSession",
    "RunDeletion",
    "RunExecutionContext",
    "ShutdownOutcome",
    "SweepOutcome",
    "TerminalOutcome",
    "WaitingForRepair",
    "Succeeded",
    "advance_reclaim",
    "run_request_fingerprint",
    "artifact_digest",
    "canonical_run_request_json",
    "parse_run_id",
    "require_prepared_input_bounds",
]
