# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Durable Web Conversation records and persistence port."""

import datetime
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol
from uuid import UUID

from dlightrag.application.answer.accepted_policies import AcceptedPolicies
from dlightrag.application.answer.errors import SESSION_BUSY_MESSAGE
from dlightrag.application.answer.feedback import Judgement
from dlightrag.application.answer.records.routing import RoutingAcceptance
from dlightrag.application.errors import (
    ApplicationConflictError,
    ApplicationInputError,
    ApplicationUnavailableError,
)
from dlightrag.application.opaque_cursor import (
    OpaqueCursorEnvelope,
    format_utc_timestamp,
    parse_canonical_uuid,
    parse_utc_timestamp,
)
from dlightrag.application.runs import RunView
from dlightrag.engine.agent.run.bindings import RunConnectionBinding
from dlightrag.engine.runtime.contracts import RunPhase, RunStatus
from dlightrag.engine.runtime.records import (
    DeletedSession,
    PendingArtifact,
    PendingArtifactReference,
    PreparedRunEnvelope,
)


@dataclass(frozen=True, slots=True)
class LinkedTurn:
    """One conversation entry and the authoritative run state behind it."""

    turn_id: str
    turn_number: int
    submission_id: str
    created_at: datetime.datetime
    run: RunView
    conversation_id: str = ""
    #: The Session ``sequence`` of the message the Run answered with, which is what a reader
    #: names to judge it: the Run's last assistant message when that carries no tool calls and
    #: says something. None until the Run has answered, and for a turn just accepted.
    answer_sequence: int | None = None
    #: The owner's judgement of that message, None while they have given none.
    feedback: Judgement | None = None
    steering_messages: tuple[str, ...] = ()
    #: A turn a Schedule's Fire started that told its owner nothing: the page folds it into a
    #: quiet line (ADR 0007 §3).
    quiet: bool = False

    @property
    def answer_run_id(self) -> str:
        return self.run.run_id


@dataclass(frozen=True, slots=True)
class ConversationHead:
    """Owned conversation identity and durable execution mapping, without turns."""

    principal_id: str
    conversation_id: str
    content_revision: int
    title: str | None
    created_at: datetime.datetime
    updated_at: datetime.datetime
    agent_session_id: str
    agent_lane_id: str
    #: Its newest turn's Run was accepted asked to be independent of the owner's other conversations,
    #: and so is every turn that follows it; a conversation with no turn yet has not chosen.
    independent: bool = False
    goal_phase: str | None = None
    goal_objective: str | None = None


@dataclass(frozen=True, slots=True)
class CarriedAttachment:
    """Bounded metadata for one successful prior current attachment."""

    run_id: str
    source_ordinal: int
    digest: str
    filename: str
    mime_type: str
    byte_size: int


@dataclass(frozen=True, slots=True)
class ConversationGoal:
    """A conversation's current goal, projected for the browser's goal bar.

    The phase is the whole continuation state: an ``active`` goal is one the platform continues on
    its own, a ``paused`` or ``blocked`` goal waits for a human, and ``complete`` is terminal. There
    is no process-local activation to project.
    """

    conversation_id: str
    goal_id: str
    revision: int
    objective: str
    phase: str
    max_rounds: int
    rounds_started: int
    blocked_reason: str | None

    @property
    def rounds_left(self) -> int:
        return max(0, self.max_rounds - self.rounds_started)


#: How one server-owned command's result is presented to the reader.
CommandTone = Literal["success", "error"]


@dataclass(frozen=True, slots=True)
class ConversationCommand:
    """One command the server executed for a conversation, as the transcript shows it.

    A command is an append-only, human-initiated Web event: it carries the one ordering
    ``sequence`` the conversation's turns also allocate from, so a reader interleaves both
    streams by that number. ``input`` is the words the caller sent after the command name,
    unmodified; ``result`` is the server's canonical English text for this execution,
    successful or refused. ``result_data`` is the same execution's structured payload,
    which lets a browser localize the result line while the stored text stays the audit
    fallback; it is data, never reader prose.
    """

    command_id: str
    sequence: int
    name: str
    input: str
    result: str
    tone: CommandTone
    created_at: datetime.datetime
    result_data: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class LiveAnswerRun:
    """One non-terminal Answer Run the conversation's Session lane is executing.

    It is the one fact admission needs: an ``answer`` Run linked to this conversation whose
    status is ``queued`` or ``running``. ``continuation_kind`` states what the Run continues:
    a ``goal_round`` is the pause command's to cancel when the reader pauses the goal, while a
    human turn (or any other continuation) is the reader's own work and is left running.
    """

    run_id: str
    status: str
    continuation_kind: str | None = None


@dataclass(frozen=True, slots=True)
class QueuedMessage:
    """One human message waiting behind the conversation's live Run.

    A queue is not a transcript event: the message has not started a Run and carries
    no answer. ``position`` is the conversation's queue order (1-based), allocated when
    the message arrives and rewritten by a reorder; ``content`` is the caller's own
    words, unmodified.
    """

    message_id: str
    content: str
    position: int
    created_at: datetime.datetime
    #: What the Runtime Policies and the access rules said of the person when they queued it, who was present:
    #: delivered later, the turn is accepted under the narrower of these and the conversation's record, so
    #: words that waited are not read for an identity older than the one that sent them. ``None`` for a row
    #: queued before the values were kept (and for one that is only being listed).
    policies: AcceptedPolicies | None = None


@dataclass(frozen=True, slots=True)
class SubmissionSeed:
    """Conversation mapping plus bounded attachment carry-forward metadata."""

    head: ConversationHead
    attachments: tuple[CarriedAttachment, ...] = ()
    #: The conversation's newest turn's Run: what this submission follows in its
    #: conversation. It is lineage, not a memory transport (ADR 0019).
    parent_run_id: str | None = None
    #: What the Runtime Policies said when that Run was accepted, which a Run nobody submits is accepted
    #: under; ``None`` where the conversation has no turn or that Run kept no readable record of them.
    policies: AcceptedPolicies | None = None
    #: The IANA zone that Run was accepted in, which a Run nobody submits is accepted in as well: it is
    #: started for whoever asked last, so it states the date and time as they would read them. ``None``
    #: where the conversation has no turn or that Run named none.
    timezone: str | None = None


@dataclass(frozen=True, slots=True)
class ConversationSchedule:
    """The Schedule whose Fire opened a conversation, as the conversation list names it."""

    schedule_id: str
    name: str


@dataclass(frozen=True, slots=True)
class ConversationSummary:
    """Application projection of one durable conversation row."""

    conversation_id: str
    title: str | None
    created_at: datetime.datetime
    updated_at: datetime.datetime
    forked_from_conversation_id: str | None = None
    forked_from_title: str | None = None
    #: Set when a Fire of one of the owner's Schedules wrote this conversation; null otherwise.
    schedule: ConversationSchedule | None = None
    #: Current Goal phase and objective on this conversation's Session, when a Goal exists.
    goal_phase: str | None = None
    goal_objective: str | None = None


CONVERSATION_PAGE_DEFAULT_LIMIT = 50
CONVERSATION_PAGE_MAX_LIMIT = 100
CONVERSATION_HISTORY_PAGE_DEFAULT_LIMIT = 40
CONVERSATION_HISTORY_PAGE_MAX_LIMIT = 100
#: One hard-bounded page of the owner's recent conversation-linked Answer runs.
RUN_ACTIVITY_DEFAULT_LIMIT = 30
RUN_ACTIVITY_MAX_LIMIT = 100
#: The newest steering messages one turn carries in history; the Web draws no more.
STEERING_MESSAGES_PER_TURN = 50


@dataclass(frozen=True, slots=True)
class WebRunActivity:
    """One conversation-linked Answer run, as the Web's run-activity read projects it.

    The row is a read-only projection of the durable Run and the turn that links it to a
    conversation; it carries no execution internals. ``status`` is the Run's lifecycle
    state and ``phase`` the executor-owned string, both authoritative on every poll.
    ``goal_round`` states the one continuation fact the page needs: this Run continues a
    goal, so its settlement is activity rather than a per-answer completion notice.
    ``quiet`` says the Run is a Schedule's Fire's that told its owner nothing, so it is activity
    that is no news: no unread mark and no notice.
    """

    run_id: str
    conversation_id: str
    conversation_title: str | None
    status: RunStatus
    phase: RunPhase | None
    created_at: datetime.datetime
    started_at: datetime.datetime | None
    finished_at: datetime.datetime | None
    goal_round: bool
    quiet: bool = False


class ConversationCursorError(ApplicationInputError):
    """An opaque conversation page cursor is malformed or fails integrity checking."""


@dataclass(frozen=True, slots=True)
class ConversationCursor:
    """The complete ordering key for the next newest-first page."""

    updated_at: datetime.datetime
    conversation_id: UUID

    def __post_init__(self) -> None:
        if not isinstance(self.updated_at, datetime.datetime):
            raise ValueError("conversation cursor timestamp must be a datetime")
        if self.updated_at.tzinfo is None or self.updated_at.utcoffset() is None:
            raise ValueError("conversation cursor timestamp must include a timezone")
        if not isinstance(self.conversation_id, UUID):
            raise ValueError("conversation cursor id must be a UUID")


@dataclass(frozen=True, slots=True)
class ConversationPageRequest:
    """One hard-bounded application request for conversation summaries."""

    limit: int = CONVERSATION_PAGE_DEFAULT_LIMIT
    cursor: ConversationCursor | None = None

    def __post_init__(self) -> None:
        if isinstance(self.limit, bool) or not isinstance(self.limit, int):
            raise ValueError("conversation page limit must be an integer")
        if not 1 <= self.limit <= CONVERSATION_PAGE_MAX_LIMIT:
            raise ValueError(
                f"conversation page limit must be between 1 and {CONVERSATION_PAGE_MAX_LIMIT}"
            )
        if self.cursor is not None and not isinstance(self.cursor, ConversationCursor):
            raise ValueError("conversation cursor must contain paired ordering fields")


@dataclass(frozen=True, slots=True)
class ConversationRowPage:
    """Bounded persistence result, including the measured physical fetch size."""

    items: tuple[Mapping[str, Any], ...]
    has_more: bool
    fetched_rows: int


@dataclass(frozen=True, slots=True)
class ConversationPage:
    """Newest-first application page with a paired continuation key."""

    items: tuple[ConversationSummary, ...]
    next_cursor: ConversationCursor | None
    fetched_rows: int


@dataclass(frozen=True, slots=True)
class ConversationHistoryCursor:
    """Immutable boundary for an older page in one conversation.

    The boundary is the conversation's shared ordering counter: a page returns the turns
    and commands whose ``sequence`` is strictly older than ``before_sequence``.
    """

    conversation_id: UUID
    before_sequence: int

    def __post_init__(self) -> None:
        if not isinstance(self.conversation_id, UUID):
            raise ValueError("conversation history cursor id must be a UUID")
        if isinstance(self.before_sequence, bool) or not isinstance(self.before_sequence, int):
            raise ValueError("conversation history cursor sequence must be an integer")
        if self.before_sequence < 1:
            raise ValueError("conversation history cursor sequence must be positive")


@dataclass(frozen=True, slots=True)
class ConversationHistoryPageRequest:
    """One hard-bounded recent or older turn-page request."""

    limit: int = CONVERSATION_HISTORY_PAGE_DEFAULT_LIMIT
    cursor: ConversationHistoryCursor | None = None

    def __post_init__(self) -> None:
        if isinstance(self.limit, bool) or not isinstance(self.limit, int):
            raise ValueError("conversation history page limit must be an integer")
        if not 1 <= self.limit <= CONVERSATION_HISTORY_PAGE_MAX_LIMIT:
            raise ValueError(
                "conversation history page limit must be between 1 and "
                f"{CONVERSATION_HISTORY_PAGE_MAX_LIMIT}"
            )
        if self.cursor is not None and not isinstance(self.cursor, ConversationHistoryCursor):
            raise ValueError("conversation history cursor is invalid")


@dataclass(frozen=True, slots=True)
class ConversationMessage:
    """One message between two conversations of one owner, as the record of one of them shows it.

    ``received`` is the one in the record of the conversation a message was sent to and ``sent`` the
    one in the sender's; ``other`` is the conversation at the far end, with its title as it was when
    the message was sent. The words are another conversation's Agent's: data, never the owner's.
    """

    message_id: str
    sequence: int
    direction: Literal["received", "sent"]
    other_conversation_id: str | None
    other_title: str | None
    text: str
    wake: bool
    chain_step: int
    created_at: datetime.datetime


@dataclass(frozen=True, slots=True)
class ConversationHistoryPage:
    """Chronological presentation page with an older-page continuation.

    ``turns`` and ``commands`` are each in chronological (oldest-first) order; their shared
    ``sequence`` numbers order them against each other. A page fetches both streams before
    its cursor, so the continuation is the oldest included sequence across the two.
    """

    conversation: ConversationHead
    turns: tuple[LinkedTurn, ...]
    next_cursor: ConversationHistoryCursor | None
    fetched_rows: int
    #: Commands are a newer durable event than turns; a page without them is compatible.
    commands: tuple[ConversationCommand, ...] = ()
    #: The messages whose sequence falls inside the page's window of the shared counter: they ride
    #: with the page that holds the turns around them and never count toward its limit.
    messages: tuple[ConversationMessage, ...] = ()


class ConversationCursorCodec:
    """Encode paired ordering facts as an opaque, integrity-checked token.

    The cursor deliberately carries no principal. Ownership remains a mandatory
    query predicate derived from authentication on every page. Pre-governance
    tokens without scope/version pins are intentionally invalidated because
    continuation cursors are short-lived state.
    """

    def __init__(self, secret: bytes) -> None:
        self._envelope = OpaqueCursorEnvelope(
            secret,
            domain="conversation-list",
            scope="conversation-list",
            fields={"conversation_id", "updated_at"},
        )

    def encode(self, cursor: ConversationCursor) -> str:
        return self._envelope.encode(
            {
                "conversation_id": str(cursor.conversation_id),
                "updated_at": format_utc_timestamp(cursor.updated_at),
            }
        )

    def decode(self, token: str) -> ConversationCursor:
        try:
            decoded = self._envelope.decode(token)
            return ConversationCursor(
                updated_at=parse_utc_timestamp(decoded["updated_at"]),
                conversation_id=parse_canonical_uuid(decoded["conversation_id"]),
            )
        except ValueError as exc:
            raise ConversationCursorError("invalid conversation page cursor") from exc


class ConversationHistoryCursorCodec:
    """Sealed, opaque, conversation-bound ordering cursor with canonical decoding."""

    def __init__(self, secret: bytes) -> None:
        self._envelope = OpaqueCursorEnvelope(
            secret,
            domain="conversation-history",
            scope="conversation-history",
            fields={"before_sequence", "conversation_id"},
        )

    def encode(self, cursor: ConversationHistoryCursor) -> str:
        return self._envelope.encode(
            {
                "before_sequence": cursor.before_sequence,
                "conversation_id": str(cursor.conversation_id),
            }
        )

    def decode(self, token: str) -> ConversationHistoryCursor:
        try:
            decoded = self._envelope.decode(token)
            return ConversationHistoryCursor(
                conversation_id=parse_canonical_uuid(decoded["conversation_id"]),
                before_sequence=decoded["before_sequence"],
            )
        except ValueError as exc:
            raise ConversationCursorError("invalid conversation history cursor") from exc


@dataclass(frozen=True, slots=True)
class AnswerTurnCreation:
    """The run and conversation entry one submission durably created."""

    turn: LinkedTurn
    summary: dict[str, Any]
    replayed: bool


@dataclass(frozen=True, slots=True)
class GoalRoundRequest:
    """One goal continuation waiting to become the conversation's next turn.

    The identity bytes name the goal and the admitted round this continuation belongs to: the
    delivery path compares them with the durable goal, so a continuation from a cleared, replaced
    or superseded goal is dropped instead of being started as the new goal's work.
    """

    request_id: str
    content: str
    prompt_digest: str
    workspaces: tuple[str, ...] = ()
    goal_id: str = ""
    goal_revision: int = 0
    goal_round: int = 0
    created_at: datetime.datetime | None = None
    #: What the Runtime Policies and the access rules said of the person whose command made this round (a
    #: ``/goal`` command, a resume): delivered later, the round is accepted under the narrower of these and the
    #: conversation's record. ``None`` for a round nobody triggered: the goal's own next one.
    policies: AcceptedPolicies | None = None
    #: The zone of the browser that command came from, which the round states its start in. ``None`` where the
    #: conversation's own newest Run says it.
    timezone: str | None = None


@dataclass(frozen=True, slots=True)
class WaitingCursor:
    """Where one page of waiting turns ends: the next begins after this (since, conversation) pair."""

    since: datetime.datetime
    conversation_id: str


@dataclass(frozen=True, slots=True)
class WaitingTurn:
    """A conversation whose next turn nobody has started: what it holds back, and since when.

    Only a conversation that could be started is one: its Session has no Run working, and its newest
    Run kept the Runtime Policy values a Run nobody submits is accepted under. ``held`` is the reader's
    queued messages or a goal's next round, which a settlement delivers first; ``wake`` is a message
    that asked for a turn, which it delivers last.
    """

    conversation_id: str
    waiting_since: datetime.datetime
    held: bool
    wake: bool

    @property
    def cursor(self) -> WaitingCursor:
        """Where the page after this one begins when this is its last."""
        return WaitingCursor(since=self.waiting_since, conversation_id=self.conversation_id)


@dataclass(frozen=True, slots=True)
class GoalRoundGuard:
    """The continuation a delivery read, as the transaction must still find it.

    The identity bytes make the fenced check content, not sequencing: the delivery's own
    transaction re-reads the goal row and refuses a continuation whose goal was paused,
    cleared, replaced or moved past the round it reserved.
    """

    request_id: str
    prompt_digest: str
    goal_id: str
    goal_revision: int
    goal_round: int


@dataclass(frozen=True, slots=True)
class QueuedDeliveryGuard:
    """The queue rows one delivery read, as the transaction must still find them.

    The coalesced prompt is built outside the transaction; the digest re-reads the queue
    under the conversation lock, so a message edited or dropped in between makes the
    acceptance refuse instead of delivering words the reader changed.
    """

    message_ids: tuple[str, ...]
    digest: str


def queued_delivery_digest(messages: Sequence[QueuedMessage]) -> str:
    """The digest of exactly what a delivery read: ids, order and content."""
    payload = [[message.message_id, message.position, message.content] for message in messages]
    canonical = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class AgentspaceHead:
    """One branch's committed workspace pointer, as the Inspector reads it."""

    lane_id: str
    head_run_id: str
    manifest_digest: str
    revision: int
    committed_at: datetime.datetime


#: Which way one snapshot moved a path, compared with the snapshot it was built on.
AgentspaceChange = Literal["added", "changed", "unchanged"]


@dataclass(frozen=True, slots=True)
class AgentspaceSnapshotChanges:
    """How one snapshot differs from its parent snapshot, counted per path.

    ``added`` counts paths the parent manifest did not carry, ``changed`` counts paths both
    carried with a different content digest, and ``removed`` counts paths the parent carried
    that this snapshot no longer does. A parent that is no longer retained (never kept, or
    pruned out of the history bound) is read as an empty manifest, so every file is ``added``
    and nothing is ``removed``: the read reports the difference the retained rows still show
    instead of inventing one against a snapshot nobody can restore.
    """

    added: int
    changed: int
    removed: int


@dataclass(frozen=True, slots=True)
class AgentspaceSnapshot:
    """One settled Run's restorable snapshot, summarized for a list."""

    run_id: str
    parent_run_id: str | None
    manifest_digest: str
    file_count: int
    created_at: datetime.datetime
    #: How this snapshot differs from its parent, zeroed against a parent it cannot see.
    changes: AgentspaceSnapshotChanges


@dataclass(frozen=True, slots=True)
class AgentspaceFile:
    """One carried file in a snapshot, and how that snapshot got it.

    ``change`` compares this snapshot's manifest with its parent's: ``added`` when the parent
    did not carry the path, ``changed`` when both carried it with a different digest, and
    ``unchanged`` when the digest is the same. Parsing a manifest alone cannot know any of
    that, so the parser starts every file at ``unchanged`` and the projector's one diff helper
    annotates the real value before a reader sees the file.
    """

    relative_path: str
    content_digest: str
    size_bytes: int
    change: AgentspaceChange = "unchanged"


@dataclass(frozen=True, slots=True)
class AgentspaceFileVersion:
    """One snapshot's version of a file, and whether that snapshot changed it."""

    run_id: str
    content_digest: str
    size_bytes: int
    created_at: datetime.datetime
    change: AgentspaceChange


@dataclass(frozen=True, slots=True)
class ConversationDeletion:
    """What deleting conversations removed, as the disk needs to hear it.

    ``sessions`` names the Agent Sessions whose rows this deletion itself removed, because no
    routed Run references them any more, with the owner each belonged to (a sweep of empty
    conversations spans owners). A Session a fork still routes to is not among them: its heads,
    and the files they carry, belong to the fork until the fork goes too.
    """

    conversations: int
    sessions: tuple[DeletedSession, ...] = ()
    #: ``(principal_id, conversation_id)`` pairs removed by multi-owner retention pruning.
    pruned: tuple[tuple[str, str], ...] = ()


class ConversationSubmissionConflict(ApplicationConflictError):
    """One principal reused a submission id for different accepted input."""


class ConversationSessionBusy(ApplicationConflictError):
    """The Session's one work slot already holds a live Run.

    The refusal happens at the front door, in the transaction that would have linked the
    turn, so nothing was accepted. It names the Run that holds the slot; a send retried
    while that Run is live belongs in the conversation queue instead.
    """

    error_kind = "session_busy"

    def __init__(self, active_run_id: str | None = None) -> None:
        super().__init__(SESSION_BUSY_MESSAGE)
        self.active_run_id = active_run_id


class ConversationQueueConflict(ApplicationConflictError):
    """A queue reorder named a set of messages that is no longer the queued set.

    The caller reads the queue, edits it, and writes the new order back: another tab or
    the delivery path may have changed it between the read and the write, and silently
    reordering a different set would lose or invent a message.
    """

    def __init__(self) -> None:
        super().__init__("the conversation queue changed before the reorder was applied")


class UnknownConversationCommand(ApplicationConflictError):
    """The caller named a command this revision does not register."""

    def __init__(self, name: str) -> None:
        super().__init__(f"unknown conversation command: {name}")


class WebConversationUnavailableError(ApplicationUnavailableError):
    """Durable Web Conversation storage cannot currently be reached."""

    def __init__(self) -> None:
        super().__init__("Web conversation storage is unavailable")


class WebConversationSchemaError(RuntimeError):
    """The durable Web Conversation schema is incompatible with this revision."""


class SessionHeadReclaimer(Protocol):
    """Owns on-disk access to a Session's committed workspace trees.

    Reclaims trees once the Session or its workspace is gone, and reads manifest-verified
    snapshot bytes for read-only Agentspace inspection and export.
    """

    async def reclaim_session(self, *, owner_id: str, session_id: str) -> None: ...
    async def read_snapshot_file(
        self,
        *,
        owner_id: str,
        session_id: str,
        run_id: str,
        relative_path: str,
        size: int,
        digest: str,
    ) -> bytes | None: ...


class WebConversationStore(Protocol):
    """Persistence operations owned by Web Conversations."""

    async def prune_empty_conversations(self, *, batch_size: int = 500) -> ConversationDeletion: ...
    async def create_conversation(self, principal_id: str) -> dict[str, Any]: ...
    async def ensure_conversation(self, principal_id: str, conversation_id: str) -> None: ...
    async def mark_turn_quiet(self, principal_id: str, run_id: str) -> None: ...
    async def list_conversations(
        self,
        principal_id: str,
        *,
        page: ConversationPageRequest,
    ) -> ConversationRowPage: ...
    async def recent_answer_runs(
        self, principal_id: str, *, limit: int
    ) -> tuple[WebRunActivity, ...]: ...
    async def rename_conversation(
        self, principal_id: str, conversation_id: str, *, title: str
    ) -> dict[str, Any] | None: ...
    async def agentspace_heads(
        self, principal_id: str, conversation_id: str
    ) -> tuple[AgentspaceHead, ...] | None: ...
    async def agentspace_snapshots(
        self, principal_id: str, conversation_id: str, *, limit: int
    ) -> tuple[AgentspaceSnapshot, ...] | None: ...
    async def agentspace_snapshot_files(
        self, principal_id: str, conversation_id: str, run_id: str
    ) -> tuple[AgentspaceFile, ...] | None: ...
    async def agentspace_snapshot_session_files(
        self, principal_id: str, conversation_id: str, run_id: str
    ) -> tuple[str, tuple[AgentspaceFile, ...]] | None: ...
    async def agentspace_file_versions(
        self, principal_id: str, conversation_id: str, relative_path: str
    ) -> tuple[AgentspaceFileVersion, ...] | None: ...
    async def reset_session_agentspace(
        self, principal_id: str, conversation_id: str
    ) -> str | None: ...
    async def conversation_for_session(self, principal_id: str, session_id: str) -> str | None: ...
    async def newest_answer_workspaces(
        self, principal_id: str, conversation_id: str
    ) -> tuple[str, ...] | None: ...
    async def delete_conversation(
        self, principal_id: str, conversation_id: str
    ) -> ConversationDeletion: ...
    async def delete_conversations(
        self, principal_id: str, conversation_ids: Sequence[str]
    ) -> ConversationDeletion: ...
    async def delete_all_conversations(self, principal_id: str) -> ConversationDeletion: ...
    async def history_page(
        self,
        principal_id: str,
        conversation_id: str,
        *,
        page: ConversationHistoryPageRequest,
    ) -> ConversationHistoryPage | None: ...
    async def append_command(
        self,
        principal_id: str,
        conversation_id: str,
        *,
        name: str,
        command_input: str,
        result: str,
        tone: CommandTone,
        result_data: Mapping[str, Any] | None = None,
    ) -> ConversationCommand | None: ...
    async def live_answer_run(
        self, principal_id: str, conversation_id: str
    ) -> LiveAnswerRun | None: ...
    async def waiting_turns(
        self,
        principal_id: str,
        *,
        limit: int,
        after: WaitingCursor | None = None,
        refused_under: Sequence[str] = (),
    ) -> tuple[WaitingTurn, ...]: ...
    async def owners_with_waiting_turns(
        self, *, refused_under: Sequence[str] = ()
    ) -> tuple[str, ...]: ...
    async def mark_turn_refused(
        self, principal_id: str, conversation_id: str, *, run_id: str | None, under: str
    ) -> bool: ...
    async def queue_messages(
        self, principal_id: str, conversation_id: str
    ) -> tuple[QueuedMessage, ...] | None: ...
    async def append_queued_message(
        self,
        principal_id: str,
        conversation_id: str,
        *,
        content: str,
        policies: AcceptedPolicies,
    ) -> QueuedMessage | None: ...
    async def edit_queued_message(
        self,
        principal_id: str,
        conversation_id: str,
        message_id: str,
        *,
        content: str,
    ) -> QueuedMessage | None: ...
    async def remove_queued_message(
        self, principal_id: str, conversation_id: str, message_id: str
    ) -> bool: ...
    async def reorder_queued_messages(
        self,
        principal_id: str,
        conversation_id: str,
        *,
        message_ids: Sequence[str],
    ) -> tuple[QueuedMessage, ...] | None: ...
    async def submission_seed(
        self,
        principal_id: str,
        conversation_id: str,
        *,
        attachment_limit: int,
    ) -> SubmissionSeed | None: ...
    async def find_turn_by_run(self, principal_id: str, run_id: str) -> LinkedTurn | None: ...
    async def find_answer_turn_by_submission(
        self, principal_id: str, submission_id: str
    ) -> AnswerTurnCreation | None: ...
    async def replay_answer_turn(
        self,
        *,
        principal_id: str,
        conversation_id: str,
        submission_id: str,
        idempotency_fingerprint: str,
    ) -> AnswerTurnCreation | None: ...
    async def enqueue_goal_round(
        self,
        principal_id: str,
        conversation_id: str,
        *,
        request_id: str,
        content: str,
        prompt_digest: str,
        workspaces: Sequence[str] = (),
        goal_id: str,
        goal_revision: int,
        goal_round: int,
        policies: AcceptedPolicies | None = None,
        timezone: str | None = None,
    ) -> bool: ...
    async def pending_goal_round(
        self, principal_id: str, conversation_id: str
    ) -> GoalRoundRequest | None: ...
    async def clear_goal_round(
        self,
        principal_id: str,
        conversation_id: str,
        *,
        request_id: str,
        prompt_digest: str,
    ) -> bool: ...
    async def submission_exists(
        self, principal_id: str, conversation_id: str, submission_id: str
    ) -> bool: ...
    async def run_policies(
        self, principal_id: str, run_ids: Sequence[str]
    ) -> Mapping[str, AcceptedPolicies | None]: ...
    async def create_answer_turn(
        self,
        *,
        principal_id: str,
        conversation_id: str,
        submission_id: str,
        envelope: PreparedRunEnvelope,
        run_id: str,
        artifacts: Sequence[PendingArtifact],
        references: Sequence[PendingArtifactReference],
        title_hint: str | None,
        routing: RoutingAcceptance | None = None,
        connection_bindings: tuple[RunConnectionBinding, ...] = (),
        create_conversation: bool = False,
        forked_from_conversation_id: str | None = None,
        queue_guard: QueuedDeliveryGuard | None = None,
        goal_round_guard: GoalRoundGuard | None = None,
    ) -> AnswerTurnCreation | None: ...


__all__ = [
    "AnswerTurnCreation",
    "CarriedAttachment",
    "CONVERSATION_HISTORY_PAGE_DEFAULT_LIMIT",
    "CONVERSATION_HISTORY_PAGE_MAX_LIMIT",
    "CONVERSATION_PAGE_DEFAULT_LIMIT",
    "CONVERSATION_PAGE_MAX_LIMIT",
    "RUN_ACTIVITY_DEFAULT_LIMIT",
    "RUN_ACTIVITY_MAX_LIMIT",
    "STEERING_MESSAGES_PER_TURN",
    "CommandTone",
    "ConversationCommand",
    "ConversationCursor",
    "ConversationCursorCodec",
    "ConversationCursorError",
    "ConversationDeletion",
    "ConversationGoal",
    "ConversationHead",
    "ConversationMessage",
    "ConversationHistoryCursor",
    "ConversationHistoryCursorCodec",
    "ConversationHistoryPage",
    "ConversationHistoryPageRequest",
    "ConversationPage",
    "ConversationPageRequest",
    "ConversationQueueConflict",
    "ConversationSchedule",
    "ConversationSessionBusy",
    "ConversationRowPage",
    "ConversationSummary",
    "ConversationSubmissionConflict",
    "LinkedTurn",
    "LiveAnswerRun",
    "QueuedDeliveryGuard",
    "QueuedMessage",
    "SessionHeadReclaimer",
    "SubmissionSeed",
    "UnknownConversationCommand",
    "WaitingCursor",
    "WaitingTurn",
    "WebConversationSchemaError",
    "WebConversationStore",
    "WebConversationUnavailableError",
    "WebRunActivity",
    "AgentspaceChange",
    "AgentspaceFile",
    "AgentspaceFileVersion",
    "AgentspaceHead",
    "AgentspaceSnapshot",
    "AgentspaceSnapshotChanges",
]
