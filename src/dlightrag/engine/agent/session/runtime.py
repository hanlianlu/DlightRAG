# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Deep durable Agent Session Runtime.

The Runtime is the sole interpreter of total OperationState. It plans one
closed action, persists every external-effect intent, executes through typed
ports, and atomically settles Runtime state, Entry placement, and HostDelta.
Recovery drives the same interpreter over the current registers.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any, Literal, NoReturn, Protocol

from pydantic import BaseModel, ValidationError

from dlightrag.engine.agent.session.effects import (
    ReplayPolicy,
    ToolResultEntry,
    ToolResultOutcome,
    canonical_json,
)
from dlightrag.engine.agent.session.entries import (
    AssistantMessageEntry,
    CompactionEntry,
    ControlMessageEntry,
    DeliveryWarningEntry,
    SessionEntry,
    ToolResultMessageEntry,
    UserMessageEntry,
)
from dlightrag.engine.agent.session.ids import (
    AttemptId,
    EntryId,
    IntentId,
    LaneId,
    OperationId,
    SessionId,
)
from dlightrag.engine.agent.session.interpreter import (
    TOOL_DISPOSITION_OUTCOME,
    AssembleProviderRequest,
    BeginToolEffect,
    CallProvider,
    CloseCancellationPosition,
    CommitSyntheticToolResult,
    CompleteOperation,
    ConsumeSteer,
    ContinueAfterToolBatch,
    FinishCancellation,
    NextAction,
    NoAction,
    RecoverToolEffect,
    RunCompaction,
    SuspendForHuman,
    next_action,
)
from dlightrag.engine.agent.session.loop_guard import Refusal, judge_turn
from dlightrag.engine.agent.session.operation import (
    AcceptedSteer,
    Cancelling,
    CompactionPending,
    CompletionReady,
    HumanWaitKind,
    OperationCancelled,
    OperationCompleted,
    OperationFailed,
    OperationMeta,
    ProviderRequestPending,
    ReadyForProvider,
    RunOperationState,
    TerminalFailureKind,
    ToolBatchItem,
    ToolBatchPlan,
    ToolBatchReady,
    ToolCallDisposition,
    ToolEffectPending,
    WaitingForHuman,
    WrapUp,
    human_wait_timeout_text,
)
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.session.projection import ContextProjection
from dlightrag.engine.agent.session.provenance import call_payload, request_prompt_digests
from dlightrag.engine.agent.session.registers import (
    ContextProjectionRegister,
    DeleteRegister,
    FollowUpInput,
    LaneHead,
    LaneState,
    OperationMetaRegister,
    OperationStateRegister,
    PendingInput,
    RegisterRecord,
    RegisterRef,
    RegisterWrite,
    RequestSnapshot,
    SessionFault,
    SetRegister,
    ToolArguments,
)
from dlightrag.engine.agent.session.repository import (
    AgentSessionCursor,
    AgentSessionRepository,
    AgentSessionSnapshot,
    UnrepresentablePayloadError,
    project_transaction_commit,
    validate_snapshot_refresh,
)
from dlightrag.engine.agent.session.transactions import (
    HostDeltaSettlement,
    RegisterConflict,
    RegisterExpectation,
    SessionTransaction,
    TransactionCommit,
    TransactionLeaseLost,
)
from dlightrag.engine.agent.tools.contracts import (
    OBSERVED_TRUNCATED_DETAIL,
    AgentTool,
    SourceOrder,
    already_in_source_order,
)
from dlightrag.engine.ai.messages import LOAD_TOOLS, AssistantTurn, ToolCall
from dlightrag.engine.ai.replay import drop_replay_payload, strip_thinking_blocks
from dlightrag.engine.ai.telemetry import safe_log_text
from dlightrag.engine.dependencies import ProviderUnavailableError, TransientDependencyError

logger = logging.getLogger(__name__)


class AgentSessionRuntimeError(RuntimeError):
    """Base typed failure at the approved Runtime seam."""


class OperationConflictError(AgentSessionRuntimeError):
    """An exact operation/Lane register changed under this owner."""


class OperationNotFoundError(AgentSessionRuntimeError):
    """The requested operation is not present in this Session."""


class OperationIdempotencyConflict(AgentSessionRuntimeError):
    """An idempotency key was reused with another acceptance payload."""


class SessionLeaseLostError(AgentSessionRuntimeError):
    """The Runtime's fencing epoch no longer owns this Session."""


class AgentOperationCancelled(Exception):
    """A typed Host cancellation crossing an effect port without reclassification."""

    def __init__(self, reason: BaseException) -> None:
        super().__init__(str(reason))
        self.reason = reason


class OperationEffectFailed(Exception):
    """Typed ordinary effect/Plan/context outcome that leaves Session usable."""

    kind: TerminalFailureKind
    detail: str

    def __init__(self, kind: TerminalFailureKind, detail: str) -> None:
        super().__init__(detail)
        self.kind = kind
        self.detail = detail


class ProviderContextOverflow(Exception):
    """The exact provider request exceeded context and requires compaction."""


class ProviderAttemptFailed(Exception):
    """Typed provider failure used for bounded durable recovery."""

    def __init__(
        self,
        detail: str,
        *,
        retryable: bool,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(detail)
        self.detail = detail
        self.retryable = retryable
        self.retry_after_seconds = retry_after_seconds


@dataclass(frozen=True, slots=True)
class CompactionRequired:
    """Marker that the exact Plan-bound context requires compaction."""


@dataclass(frozen=True, slots=True)
class AssembledRequest:
    """One exact provider request, persisted before an attempt begins."""

    snapshot: RequestSnapshot


@dataclass(frozen=True, slots=True)
class CompactionResult:
    """One prepared compaction, or this Run's statement that none is possible.

    ``entry`` is None when the projection cannot advance: every exchange the
    projection does not already cover sits inside the retained tail, so there is
    nothing left to summarize and no tail the policy could pick would change that.
    That is a property of the Session, not a failure of the Run, so the Runtime
    assembles the request against the projection it already has; a request that
    genuinely cannot fit still fails on the hard input limit, by name. Where the provider
    itself refused the request as over its window, that same request would be refused
    again, so the Operation ends as ``provider_context_overflow``.
    """

    projection: ContextProjection | None = None
    entry: CompactionEntry | None = None
    declined: str | None = None


@dataclass(frozen=True, slots=True)
class ToolEffectResult[HostDeltaT]:
    result: ToolResultEntry
    host_delta: HostDeltaT | None
    duration_ms: int | None = None
    """Wall time of this one effect attempt, when the adapter measured it.

    Only the adapter that awaited the effect can measure it, and only the
    settlement event publishes it: synthetic settlements (changed contract,
    raised effect, unknown outcome) leave it None rather than inventing a value.
    """


@dataclass(frozen=True, slots=True)
class ToolWaitRequested:
    """Returned by ``execute_tool`` when the call transitions durably into ``WaitingForHuman``."""

    wait_id: str
    wait_kind: HumanWaitKind
    prompt_payload: Mapping[str, Any]
    expires_at: datetime


@dataclass(frozen=True, slots=True)
class RuntimeContext:
    session_id: SessionId
    lane_id: LaneId
    operation_id: OperationId
    meta: OperationMeta
    state: RunOperationState
    snapshot: AgentSessionSnapshot


type AgentSessionEventKind = Literal[
    "operation_accepted",
    "provider_request_committed",
    "provider_attempt_started",
    "provider_attempt_unknown",
    "provider_context_overflow",
    "assistant_committed",
    "tool_intent_committed",
    "tool_replay_started",
    "tool_result_committed",
    "tool_batch_completed",
    "human_wait_started",
    "human_wait_resolved",
    "steer_accepted",
    "steer_consumed",
    "follow_up_queued",
    "cancel_requested",
    "operation_completed",
    "operation_cancelled",
    "operation_failed",
    "compaction_required",
    "compaction_retry",
    "compaction_declined",
    "compaction_committed",
    "model_start",
    "model_end",
    "provider_delta",
    "tool_start",
    "tool_update",
]


@dataclass(frozen=True, slots=True)
class AgentSessionEvent:
    """Observe-only event; durable events carry their commit sequence."""

    kind: AgentSessionEventKind
    session_id: SessionId
    lane_id: LaneId
    operation_id: OperationId
    commit_sequence: int | None
    data: Mapping[str, Any]
    ephemeral: bool = False


EventSink = Callable[[AgentSessionEvent], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class CompletionGateDecision:
    """Host decision returned before the Runtime completes an Operation.

    ``warning_findings`` asks the Runtime to append a durable ``DeliveryWarningEntry`` and give
    the model a revision turn (bounded by the operation's durable warning count).
    ``rewritten_content`` replaces the assistant message content when non-None, dropping any
    provider replay payload so stateless replay stays consistent.
    """

    warning_findings: tuple[str, ...] = ()
    rewritten_content: str | None = None


class CompletionGate(Protocol):
    """Domain-neutral hook evaluated before an Operation transitions to CompletionReady."""

    async def evaluate(
        self,
        context: RuntimeContext,
        entry: AssistantMessageEntry,
    ) -> CompletionGateDecision: ...


class AgentRuntimeEffects[HostDeltaT](Protocol):
    """Closed effect adapters. Context assembly must be side-effect free."""

    async def assemble_request(
        self, context: RuntimeContext, *, compaction_declined: bool = False
    ) -> AssembledRequest | CompactionRequired: ...

    async def call_provider(
        self,
        context: RuntimeContext,
        request: RequestSnapshot,
        attempt_id: AttemptId,
        emit_ephemeral: EventSink,
    ) -> AssistantTurn: ...

    async def execute_tool(
        self,
        context: RuntimeContext,
        item: ToolBatchItem,
        arguments: Mapping[str, Any],
        attempt_id: AttemptId,
        emit_ephemeral: EventSink,
        in_source_order: SourceOrder,
    ) -> ToolEffectResult[HostDeltaT] | ToolWaitRequested:
        """Execute one call, awaiting ``in_source_order`` before touching shared Run state.

        Read-only calls of one batch may execute at once, and ``in_source_order``
        returns only once the calls before this one have returned, so whatever an
        effect does after awaiting it happens exactly as if the calls ran alone.
        """
        ...

    async def compact(
        self,
        context: RuntimeContext,
        attempt: int,
    ) -> CompactionResult: ...


@dataclass(frozen=True, slots=True)
class SteerCommand:
    command_id: str
    content: Any


@dataclass(frozen=True, slots=True)
class FollowUpCommand:
    command_id: str
    input_id: str
    idempotency_key: str
    content: Any


type RuntimeControl = SteerCommand | FollowUpCommand


class RuntimeControlPort(Protocol):
    async def poll(self, context: RuntimeContext) -> tuple[RuntimeControl, ...]: ...

    async def acknowledge(self, command_ids: tuple[str, ...]) -> bool: ...


@dataclass(frozen=True, slots=True)
class AcceptedOperation:
    """Accepted identity plus the authoritative Session cursor at its boundary."""

    session_id: SessionId
    lane_id: LaneId
    operation_id: OperationId
    created: bool
    cursor: AgentSessionCursor


@dataclass(frozen=True, slots=True)
class OperationView:
    context: RuntimeContext

    @property
    def state(self) -> RunOperationState:
        return self.context.state

    @property
    def terminal(self) -> bool:
        return isinstance(
            self.state,
            (OperationCompleted, OperationCancelled, OperationFailed),
        )

    @property
    def suspended(self) -> bool:
        return isinstance(self.state, WaitingForHuman)


@dataclass(frozen=True, slots=True)
class AgentSessionSnapshotSeed[HostDeltaT]:
    """One repository-bound startup snapshot for exactly one Session Runtime."""

    repository: AgentSessionRepository[HostDeltaT]
    session_id: SessionId
    snapshot: AgentSessionSnapshot

    def __post_init__(self) -> None:
        if self.snapshot.session_id != self.session_id:
            raise ValueError("Agent Session seed snapshot belongs to another Session")


class AgentSessionRuntime[HostDeltaT]:
    """Accept, restore, drive, control, and close durable Agent work.

    A Runtime acts for one opaque Host ``holder``: every Operation it accepts holds
    its Lane in that holder's name until the Operation ends.
    """

    def __init__(
        self,
        *,
        repository: AgentSessionRepository[HostDeltaT],
        effects: AgentRuntimeEffects[HostDeltaT],
        tools: Sequence[AgentTool],
        fencing_epoch: int,
        holder: str,
        provider_attempt_limit: int = 2,
        event_sink: EventSink | None = None,
        controls: RuntimeControlPort | None = None,
        completion_gate: CompletionGate | None = None,
        initial_snapshot: AgentSessionSnapshotSeed[HostDeltaT] | None = None,
        max_turns: int | None = None,
        provider_retry_backoff_seconds: float = 0.5,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if fencing_epoch < 1:
            raise ValueError("Agent Session Runtime fencing epoch must be positive")
        if not holder:
            raise ValueError("Agent Session Runtime holder cannot be empty")
        if provider_attempt_limit < 1:
            raise ValueError("provider attempt limit must be positive")
        if max_turns is not None and max_turns < 1:
            raise ValueError("max_turns must be positive")
        if provider_retry_backoff_seconds < 0:
            raise ValueError("provider retry backoff must be non-negative")
        self._holder = holder
        self._repository = repository
        self._effects = effects
        self._tools = {tool.name: tool for tool in tools}
        if len(self._tools) != len(tools):
            raise ValueError("Agent Session Runtime Tool names must be unique")
        self._fencing_epoch = fencing_epoch
        self._max_turns = max_turns
        self._provider_retry_backoff_seconds = provider_retry_backoff_seconds
        self._provider_attempt_limit = provider_attempt_limit
        self._event_sink = event_sink
        self._controls = controls
        self._completion_gate = completion_gate
        self._clock = clock or _now
        if initial_snapshot is not None and initial_snapshot.repository is not repository:
            raise ValueError("Agent Session seed belongs to another repository")
        self._snapshots: dict[SessionId, AgentSessionSnapshot] = (
            {initial_snapshot.session_id: initial_snapshot.snapshot}
            if initial_snapshot is not None
            else {}
        )
        self._snapshot_locks: dict[SessionId, asyncio.Lock] = (
            {initial_snapshot.session_id: asyncio.Lock()} if initial_snapshot is not None else {}
        )

    async def accept(
        self,
        *,
        session_id: SessionId,
        lane_id: LaneId,
        idempotency_key: str,
        content: Any,
        plan: AgentRunPlan,
        origin: Literal["child_notification", "system_turn"] | None = None,
        run_context: str = "",
        has_ephemeral_images: bool = False,
    ) -> AcceptedOperation:
        """Atomically append UserMessage plus initial total Operation state."""
        if not idempotency_key:
            raise ValueError("Agent operation idempotency key cannot be empty")
        operation_id = OperationId.deterministic(idempotency_key=idempotency_key)
        # ``origin`` stays out of the digest: the idempotency key already names the notification,
        # and an Operation accepted before it existed must still match when a recovery accepts it.
        acceptance_digest = _digest(
            {
                "session_id": session_id.value,
                "lane_id": lane_id.value,
                "idempotency_key": idempotency_key,
                "content": content,
                "plan_digest": plan.digest,
            }
        )
        snapshot = await self._refresh_snapshot(session_id)
        if _register(snapshot, RegisterRef("session_fault", "session")) is not None:
            raise AgentSessionRuntimeError("a faulted Session cannot accept new work")
        existing = _register(snapshot, RegisterRef("operation_meta", operation_id.value))
        if existing is not None:
            value = existing.value
            if not isinstance(value, OperationMetaRegister):
                raise TypeError("Operation Meta register has the wrong value type")
            if value.meta.acceptance_digest != acceptance_digest:
                raise OperationIdempotencyConflict(idempotency_key)
            return AcceptedOperation(
                session_id,
                lane_id,
                operation_id,
                created=False,
                cursor=snapshot.cursor,
            )

        meta = OperationMeta(
            operation_id=operation_id,
            lane_id=lane_id,
            idempotency_key=idempotency_key,
            acceptance_digest=acceptance_digest,
            plan_json=plan.canonical_json(),
            plan_digest=plan.digest,
        )
        object.__setattr__(meta, "_plan_cache", plan)
        state = ReadyForProvider(operation_id)
        message = UserMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=_now(),
            content=content,
            origin=origin,
            run_context=run_context,
            has_ephemeral_images=has_ephemeral_images,
        )
        try:
            lane = snapshot.tree.lane(lane_id)
        except KeyError:
            if snapshot.entries or lane_id != LaneId.main():
                raise OperationNotFoundError(f"unknown Lane: {lane_id.value}") from None
            parent = None
            lane_head_sequence = None
            lane_state_sequence = None
            lane_state = LaneState(
                lane_id, active_operation_id=operation_id.value, holder=self._holder
            )
        else:
            lane_state_value = lane.state.value
            if not isinstance(lane_state_value, LaneState):
                raise TypeError("Lane State register has the wrong value type")
            if lane.archived:
                raise ValueError("an archived Lane cannot accept an operation")
            if lane_state_value.active_operation_id is not None:
                raise OperationConflictError("Lane already owns an active operation")
            parent = lane.head_entry_id
            lane_head_sequence = lane.head.sequence
            lane_state_sequence = lane.state.sequence
            lane_state = replace(
                lane_state_value, active_operation_id=operation_id.value, holder=self._holder
            )
        message = replace(message, parent_entry_id=parent)
        pending_record = _register(snapshot, RegisterRef("pending_input", lane_id.value))
        pending_write: SetRegister | DeleteRegister | None = None
        if pending_record is not None:
            if not isinstance(pending_record.value, PendingInput):
                raise TypeError("Pending Input register has the wrong value type")
            queued = pending_record.value.items
            if queued:
                first = queued[0]
                if first.idempotency_key != idempotency_key or first.content_json != canonical_json(
                    content
                ):
                    raise OperationConflictError(
                        "Lane must accept its oldest pending follow-up first"
                    )
                pending_write = (
                    SetRegister(PendingInput(lane_id, queued[1:]))
                    if len(queued) > 1
                    else DeleteRegister(pending_record.ref)
                )
        writes = [
            SetRegister(LaneHead(lane_id, message.entry_id)),
            SetRegister(lane_state),
            SetRegister(OperationMetaRegister(meta)),
            SetRegister(OperationStateRegister(state)),
            *((pending_write,) if pending_write is not None else ()),
        ]
        expectations = [
            RegisterExpectation(writes[0].ref, lane_head_sequence),
            RegisterExpectation(writes[1].ref, lane_state_sequence),
            RegisterExpectation(writes[2].ref, None),
            RegisterExpectation(writes[3].ref, None),
            *(
                (RegisterExpectation(pending_record.ref, pending_record.sequence),)
                if pending_write is not None and pending_record is not None
                else ()
            ),
        ]
        commit = await self._transact(
            session_id,
            SessionTransaction.from_parts(
                entries=[message],
                register_writes=writes,
                expectations=expectations,
            ),
        )
        await self._emit_commit(
            "operation_accepted",
            session_id=session_id,
            lane_id=lane_id,
            operation_id=operation_id,
            commit=commit,
            data={"entry_id": message.entry_id.value},
        )
        return AcceptedOperation(
            session_id,
            lane_id,
            operation_id,
            created=True,
            cursor=AgentSessionCursor(
                commit_sequence=commit.commit_sequence,
                last_entry_sequence=commit.appended_sequences[-1],
            ),
        )

    def _view_from_snapshot(
        self,
        *,
        session_id: SessionId,
        operation_id: OperationId,
        snapshot: AgentSessionSnapshot,
    ) -> OperationView:
        meta_record = _require_register(snapshot, RegisterRef("operation_meta", operation_id.value))
        state_record = _require_register(
            snapshot, RegisterRef("operation_state", operation_id.value)
        )
        if not isinstance(meta_record.value, OperationMetaRegister):
            raise TypeError("Operation Meta register has the wrong value type")
        if not isinstance(state_record.value, OperationStateRegister):
            raise TypeError("Operation State register has the wrong value type")
        meta = meta_record.value.meta
        state = state_record.value.state
        snapshot = snapshot.with_selected_lane(meta.lane_id)
        if state.operation_id != operation_id or meta.operation_id != operation_id:
            raise ValueError("Operation register identity is corrupt")
        return OperationView(
            RuntimeContext(
                session_id=session_id,
                lane_id=meta.lane_id,
                operation_id=operation_id,
                meta=meta,
                state=state,
                snapshot=snapshot,
            )
        )

    async def _cached_or_restore(
        self,
        *,
        session_id: SessionId,
        operation_id: OperationId,
    ) -> OperationView:
        """Build an OperationView from our locally projected snapshot, falling back to refresh."""
        snapshot = self._snapshots.get(session_id)
        if snapshot is None:
            snapshot = await self._refresh_snapshot(session_id)
        return self._view_from_snapshot(
            session_id=session_id,
            operation_id=operation_id,
            snapshot=snapshot,
        )

    async def restore(
        self,
        *,
        session_id: SessionId,
        operation_id: OperationId,
    ) -> OperationView:
        snapshot = await self._refresh_snapshot(session_id)
        return self._view_from_snapshot(
            session_id=session_id,
            operation_id=operation_id,
            snapshot=snapshot,
        )

    async def drive(
        self,
        *,
        session_id: SessionId,
        operation_id: OperationId,
    ) -> OperationView:
        """Drive the pure interpreter until terminal or external cancellation."""
        first = True
        while True:
            if first:
                view = await self.restore(session_id=session_id, operation_id=operation_id)
                first = False
            else:
                view = await self._cached_or_restore(
                    session_id=session_id, operation_id=operation_id
                )
            if (
                _register(view.context.snapshot, RegisterRef("session_fault", "session"))
                is not None
                and not view.terminal
                and not isinstance(view.state, Cancelling)
            ):
                raise AgentSessionRuntimeError("Session is faulted")
            try:
                if await self._apply_controls(view):
                    continue
                action = next_action(view.state)
                if isinstance(action, NoAction):
                    return view
                if isinstance(action, SuspendForHuman):
                    if action.expires_at <= self._clock():
                        await self._expire_human_wait(view)
                        continue
                    return view
                await self._execute_action(view, action)
            except (
                asyncio.CancelledError,
                AgentOperationCancelled,
                OperationConflictError,
                TransientDependencyError,
                SessionLeaseLostError,
            ):
                # A dependency outage, of the provider, the sandbox or a Connection's keys,
                # ends this attempt for the owning Run to defer, and not the Operation.
                raise
            except OperationEffectFailed as exc:
                refreshed = await self.restore(
                    session_id=session_id,
                    operation_id=operation_id,
                )
                await self._fail(refreshed, kind=exc.kind, detail=exc.detail)
            except UnrepresentablePayloadError as exc:
                # The transaction rolled back whole, so the Session is still
                # consistent: this value, not the Session state, is the problem.
                # Terminating the Operation keeps the Session able to accept work.
                logger.warning(
                    "Agent Runtime payload is not representable in the store",
                    exc_info=True,
                )
                refreshed = await self.restore(
                    session_id=session_id,
                    operation_id=operation_id,
                )
                await self._fail(
                    refreshed,
                    kind="payload_unrepresentable",
                    detail=exc.detail,
                )
            except Exception as exc:  # noqa: BLE001 - any fault ends the Operation as failed
                refreshed = await self.restore(
                    session_id=session_id,
                    operation_id=operation_id,
                )
                await self._fail(
                    refreshed,
                    kind="runtime_fault",
                    detail=f"Runtime invariant failed: {exc}",
                )

    async def _execute_action(self, view: OperationView, action: NextAction) -> None:
        """Execute one already-planned closed action and its atomic transition."""
        if isinstance(action, AssembleProviderRequest):
            await self._assemble_request(
                view, action.turn_number, compaction_declined=action.compaction_declined
            )
        elif isinstance(action, CallProvider):
            await self._call_provider(view)
        elif isinstance(action, CommitSyntheticToolResult):
            await self._settle_synthetic(view, action.item, action.outcome)
        elif isinstance(action, BeginToolEffect):
            await self._begin_tool(view, action.item, action.concurrent)
        elif isinstance(action, RecoverToolEffect):
            if action.replay:
                await self._replay_tool(view, action.item)
            else:
                await self._settle_pending_unknown(view, action.item)
        elif isinstance(action, ContinueAfterToolBatch):
            await self._continue_after_tools(view)
        elif isinstance(action, ConsumeSteer):
            await self._consume_steer(view, action.control_id)
        elif isinstance(action, CompleteOperation):
            await self._complete(view)
        elif isinstance(action, RunCompaction):
            await self._compact(view, action.attempt)
        elif isinstance(action, CloseCancellationPosition):
            await self._close_cancel_position(
                view,
                action.item,
                outcome_unknown=action.outcome_unknown,
            )
        elif isinstance(action, FinishCancellation):
            await self._finish_cancel(view)
        else:
            raise AssertionError(f"unhandled NextAction: {type(action).__name__}")

    async def _apply_controls(self, view: OperationView) -> bool:
        if self._controls is None or not isinstance(
            view.state, (ReadyForProvider, CompletionReady)
        ):
            return False
        commands = await self._controls.poll(view.context)
        if not commands:
            return False
        acknowledged: list[str] = []
        for command in commands:
            if isinstance(command, SteerCommand):
                await self.steer(
                    session_id=view.context.session_id,
                    operation_id=view.context.operation_id,
                    control_id=command.command_id,
                    content=command.content,
                )
            else:
                await self.follow_up(
                    session_id=view.context.session_id,
                    lane_id=view.context.lane_id,
                    input_id=command.input_id,
                    idempotency_key=command.idempotency_key,
                    content=command.content,
                )
            acknowledged.append(command.command_id)
            view = await self._cached_or_restore(
                session_id=view.context.session_id,
                operation_id=view.context.operation_id,
            )
        if not await self._controls.acknowledge(tuple(acknowledged)):
            raise SessionLeaseLostError(view.context.session_id.value)
        return True

    async def steer(
        self,
        *,
        session_id: SessionId,
        operation_id: OperationId,
        control_id: str,
        content: Any,
    ) -> None:
        """Durably enqueue one Steer without changing a persisted request."""
        view = await self.restore(session_id=session_id, operation_id=operation_id)
        state = view.state
        if _register(view.context.snapshot, RegisterRef("session_fault", "session")) is not None:
            raise AgentSessionRuntimeError("a faulted Session cannot be steered")
        if isinstance(state, (OperationCompleted, OperationCancelled, OperationFailed)):
            raise OperationConflictError("a terminal operation cannot be steered")
        if isinstance(state, Cancelling):
            raise OperationConflictError("a cancelling operation cannot be steered")
        steers = getattr(state, "steers", ())
        if any(item.control_id == control_id for item in steers):
            return
        plan = view.context.meta.plan
        if len(steers) >= plan.max_pending_steers:
            raise OperationConflictError("operation Steer inbox is full")
        updated = replace(state, steers=(*steers, AcceptedSteer.from_content(control_id, content)))
        await self._replace_state(view, updated, event="steer_accepted")

    async def follow_up(
        self,
        *,
        session_id: SessionId,
        lane_id: LaneId,
        input_id: str,
        idempotency_key: str,
        content: Any,
    ) -> None:
        """Queue bounded unaccepted input; it receives a fresh Plan when dequeued."""
        snapshot = await self._refresh_snapshot(session_id)
        if _register(snapshot, RegisterRef("session_fault", "session")) is not None:
            raise AgentSessionRuntimeError("a faulted Session cannot accept follow-up input")
        lane = snapshot.tree.lane(lane_id)
        state = lane.state.value
        if not isinstance(state, LaneState):
            raise TypeError("Lane State register has the wrong value type")
        if state.active_operation_id is None:
            raise OperationConflictError("idle Lane input must be accepted as a new operation")
        ref = RegisterRef("pending_input", lane_id.value)
        record = _register(snapshot, ref)
        current = ()
        if record is not None:
            if not isinstance(record.value, PendingInput):
                raise TypeError("Pending Input register has the wrong value type")
            current = record.value.items
        if any(item.input_id == input_id for item in current):
            return
        meta_record = _require_register(
            snapshot,
            RegisterRef("operation_meta", state.active_operation_id),
        )
        if not isinstance(meta_record.value, OperationMetaRegister):
            raise TypeError("Operation Meta register has the wrong value type")
        plan = meta_record.value.meta.plan
        if len(current) >= plan.max_pending_follow_ups:
            raise OperationConflictError("Lane follow-up FIFO is full")
        value = PendingInput(
            lane_id,
            (
                *current,
                FollowUpInput.from_content(
                    input_id=input_id,
                    idempotency_key=idempotency_key,
                    content=content,
                ),
            ),
        )
        commit = await self._transact(
            session_id,
            SessionTransaction.from_parts(
                register_writes=[SetRegister(value)],
                expectations=[RegisterExpectation(ref, record.sequence if record else None)],
            ),
        )
        await self._emit_commit(
            "follow_up_queued",
            session_id=session_id,
            lane_id=lane_id,
            operation_id=OperationId(state.active_operation_id),
            commit=commit,
            data={"input_id": input_id},
        )

    async def cancel(
        self,
        *,
        session_id: SessionId,
        operation_id: OperationId,
    ) -> None:
        """Durably request cancellation and stop all new effect dispatch."""
        view = await self.restore(session_id=session_id, operation_id=operation_id)
        state = view.state
        if isinstance(state, (OperationCompleted, OperationCancelled, OperationFailed, Cancelling)):
            return
        batch: ToolBatchPlan | None = None
        next_index = 0
        uncertain: int | None = None
        uncertain_attempt: AttemptId | None = None
        concurrent: tuple[AttemptId, ...] = ()
        if isinstance(state, ToolBatchReady):
            batch = state.batch
            next_index = state.next_source_index
        elif isinstance(state, ToolEffectPending):
            batch = state.batch
            next_index = state.source_index
            uncertain = state.source_index
            uncertain_attempt = state.attempt_id
            concurrent = state.concurrent_attempt_ids
        elif isinstance(state, WaitingForHuman):
            batch = state.batch
            next_index = state.source_index
        cancelling = Cancelling(
            operation_id,
            turn_count=_turn_count(state),
            batch=batch,
            next_source_index=next_index,
            uncertain_source_index=uncertain,
            uncertain_attempt_id=uncertain_attempt,
            concurrent_attempt_ids=concurrent,
        )
        await self._replace_state(view, cancelling, event="cancel_requested")

    async def close(
        self,
        *,
        session_id: SessionId,
        operation_id: OperationId,
    ) -> OperationView:
        """Finish a requested cancellation, or return an existing terminal state."""
        view = await self.restore(session_id=session_id, operation_id=operation_id)
        if not view.terminal and not isinstance(view.state, Cancelling):
            await self.cancel(session_id=session_id, operation_id=operation_id)
        return await self.drive(session_id=session_id, operation_id=operation_id)

    async def _assemble_request(
        self,
        view: OperationView,
        turn_number: int,
        *,
        compaction_declined: bool = False,
    ) -> None:
        assembled = await self._effects.assemble_request(
            view.context, compaction_declined=compaction_declined
        )
        wrap_up = getattr(view.state, "wrap_up", None)
        if isinstance(assembled, CompactionRequired):
            plan = view.context.meta.plan
            state = CompactionPending(
                view.context.operation_id,
                turn_count=_turn_count(view.state),
                attempt=1,
                max_attempts=plan.compaction_attempt_limit,
                steers=getattr(view.state, "steers", ()),
                wrap_up=wrap_up,
            )
            await self._replace_state(view, state, event="compaction_required")
            return
        request = assembled.snapshot
        if (
            request.operation_id != view.context.operation_id
            or request.turn_number != turn_number
            or request.plan_digest != view.context.meta.plan_digest
        ):
            raise ValueError("Context Assembler returned a mismatched Request Snapshot")
        attempt_id = AttemptId.new()
        started = ProviderRequestPending(
            view.context.operation_id,
            turn_number=turn_number,
            provider_attempts=1,
            attempt_ids=(attempt_id,),
            steers=getattr(view.state, "steers", ()),
            wrap_up=wrap_up,
        )
        await self._write_state_and_request(view, started, request, attempt_id=attempt_id)
        refreshed = await self._cached_or_restore(
            session_id=view.context.session_id,
            operation_id=view.context.operation_id,
        )
        await self._invoke_provider(refreshed, request, started, attempt_id)

    async def _call_provider(self, view: OperationView) -> None:
        state = view.state
        if not isinstance(state, ProviderRequestPending):
            raise TypeError("provider action requires ProviderRequestPending")
        request_record = _require_register(
            view.context.snapshot,
            RegisterRef("request_snapshot", view.context.operation_id.value),
        )
        if not isinstance(request_record.value, RequestSnapshot):
            raise TypeError("Request Snapshot register has the wrong value type")
        attempt_id = AttemptId.new()
        started = replace(
            state,
            provider_attempts=state.provider_attempts + 1,
            attempt_ids=(*state.attempt_ids, attempt_id),
        )
        await self._replace_state(view, started, event="provider_attempt_started")
        refreshed = await self._cached_or_restore(
            session_id=view.context.session_id,
            operation_id=view.context.operation_id,
        )
        await self._invoke_provider(refreshed, request_record.value, started, attempt_id)

    async def _invoke_provider(
        self,
        refreshed: OperationView,
        request: RequestSnapshot,
        started: ProviderRequestPending,
        attempt_id: AttemptId,
    ) -> None:
        try:
            assistant = await self._effects.call_provider(
                refreshed.context,
                request,
                attempt_id,
                self._ephemeral_sink(refreshed),
            )
        except asyncio.CancelledError, AgentOperationCancelled:
            raise
        except OperationEffectFailed, TransientDependencyError:
            # Typed outcomes of the effect keep their kind: a revoked Connection is not a
            # provider that did not answer, and unreadable keys are an outage to defer on.
            raise
        except ProviderContextOverflow:
            plan = refreshed.context.meta.plan
            compacting = CompactionPending(
                refreshed.context.operation_id,
                turn_count=started.turn_number - 1,
                attempt=1,
                max_attempts=plan.compaction_attempt_limit,
                steers=started.steers,
                cause="provider_context_overflow",
                wrap_up=started.wrap_up,
            )
            await self._replace_state(
                refreshed,
                compacting,
                event="provider_context_overflow",
            )
            return
        except ProviderAttemptFailed as exc:
            if exc.retryable and started.provider_attempts < self._provider_attempt_limit:
                delay = _retry_backoff_seconds(
                    attempt=started.provider_attempts,
                    base_seconds=self._provider_retry_backoff_seconds,
                    retry_after_seconds=exc.retry_after_seconds,
                )
                await self._emit_observe_only(
                    AgentSessionEvent(
                        kind="provider_attempt_unknown",
                        session_id=refreshed.context.session_id,
                        lane_id=refreshed.context.lane_id,
                        operation_id=refreshed.context.operation_id,
                        commit_sequence=None,
                        data={"attempt_id": attempt_id.value, "retry_delay_seconds": delay},
                        ephemeral=True,
                    )
                )
                if delay > 0:
                    await asyncio.sleep(delay)
                return
            if exc.retryable:
                # Keep ProviderAttemptStarted durable and let the owning Run
                # release compute capacity. Reclaim recovery resolves the
                # interrupted attempt before resuming this same operation.
                raise ProviderUnavailableError from exc
            await self._fail(
                refreshed,
                kind="provider_unavailable",
                detail=exc.detail,
            )
            return
        except Exception as exc:  # noqa: BLE001 - the Operation fails as provider_unavailable
            await self._fail(
                refreshed,
                kind="provider_unavailable",
                detail=f"Model provider request failed: {type(exc).__name__}",
            )
            return
        await self._commit_assistant(refreshed, assistant)

    async def _commit_assistant(self, view: OperationView, assistant: AssistantTurn) -> None:
        state = view.state
        if not isinstance(state, ProviderRequestPending):
            raise TypeError("Assistant settlement requires ProviderRequestPending")
        duplicate_ids = _duplicates(call.id for call in assistant.tool_calls)
        if duplicate_ids:
            await self._fail(
                view,
                kind="provider_invalid",
                detail=f"provider returned duplicate Tool call ids: {duplicate_ids}",
            )
            return
        request_record = _require_register(
            view.context.snapshot, RegisterRef("request_snapshot", view.context.operation_id.value)
        )
        request = request_record.value
        if not isinstance(request, RequestSnapshot):
            raise TypeError("Request Snapshot register has the wrong value type")
        # Requests with a volatile suffix after ``stable_prefix`` (ephemeral repair envelopes
        # or the trailing run-local visual lane) will not replay that suffix before this turn on
        # subsequent requests, so strip Anthropic ``thinking_blocks`` at commit time rather than
        # persisting a signature guaranteed to fail prefix verification on the next turn.
        provider_state = (
            strip_thinking_blocks(assistant.provider_state)
            if request.stable_prefix is not None and request.stable_prefix < len(request.messages)
            else assistant.provider_state
        )
        entry = AssistantMessageEntry(
            entry_id=EntryId.new(),
            session_id=view.context.session_id,
            timestamp=_now(),
            content=assistant.text,
            reasoning=assistant.reasoning,
            stop_reason=assistant.stop_reason,
            tool_calls=assistant.tool_calls,
            usage=assistant.usage_details,
            cost=assistant.cost_details,
            provider_state=provider_state,
            # The wrapper stated the model and parameters of the attempt that made this turn;
            # the request it answered states the rest. Neither takes part in usage, cost, the
            # Plan digest or recovery, so a Run that resumes across a deploy is judged as before.
            call=call_payload(
                assistant.call,
                role=request.model_role,
                prompt=request_prompt_digests(request),
                plan_digest=request.plan_digest,
            )
            if assistant.call is not None
            else None,
            parent_entry_id=_lane_head(view.context.snapshot, view.context.lane_id).entry_id,
        )
        plan = view.context.meta.plan
        read_only_tools = plan.read_only_tools
        repeat_guards = plan.repeat_guards
        entering_wrap_up: WrapUp | None = None
        if state.wrap_up is not None:
            if assistant.tool_calls:
                await self._fail(
                    view,
                    kind=state.wrap_up.cause,
                    detail=_wrap_up_failure_detail(
                        state.wrap_up,
                        max_turns=self._max_turns,
                        reason="still requested tool calls",
                    ),
                )
                return
            batch = ToolBatchPlan(entry.entry_id, ())
            arguments: tuple[ToolArguments, ...] = ()
        else:
            graph = view.context.snapshot.graph
            verdict = judge_turn(
                () if graph is None else tuple(graph.ancestry()),
                assistant.tool_calls,
                read_only_tools=read_only_tools,
                repeat_guards=repeat_guards,
                executable_call_ids=self._executable_call_ids(
                    view.context.meta, assistant, request
                ),
            )
            if verdict.wrap_up:
                # Refusing has not changed course: settle paired synthetic refusals and grant one
                # tool-free synthesis turn (tool_choice="none") so the evidence already gathered
                # can still answer.
                entering_wrap_up = WrapUp("repeated_call_loop", verdict.wrap_up)
                batch = _wrap_up_batch(
                    entry,
                    assistant,
                    disposition="repeated_call",
                    because=f"repetition stopped: {verdict.wrap_up}",
                )
                arguments = ()
            elif (
                assistant.tool_calls
                and self._max_turns is not None
                and state.turn_number >= self._max_turns
            ):
                # Do not hard-kill on the turn ceiling: settle paired synthetic refusals for
                # every requested call and grant one tool-free synthesis turn (tool_choice="none")
                # so the work already gathered is returned cleanly.
                entering_wrap_up = WrapUp("turn_budget_exhausted")
                batch = _wrap_up_batch(
                    entry,
                    assistant,
                    disposition="turn_budget_reached",
                    because=f"the {self._max_turns}-turn ceiling was reached.",
                )
                arguments = ()
            else:
                batch, arguments = self._tool_batch_for_meta(
                    view.context.meta, entry, assistant, request, verdict.refusals
                )
        warning: DeliveryWarningEntry | None = None
        if batch.items:
            next_state: RunOperationState = ToolBatchReady(
                view.context.operation_id,
                turn_number=state.turn_number,
                batch=batch,
                steers=state.steers,
                wrap_up=entering_wrap_up,
            )
        elif assistant.stop_reason == "length" and not assistant.text.strip():
            # The provider cut this turn off before the model emitted any text or
            # tool call, so it is neither an answer nor a finished operation.
            # Recover the way an input overflow does: compact, then ask for the
            # same turn again, bounded by the pinned compaction attempt limit.
            next_state = CompactionPending(
                view.context.operation_id,
                turn_count=state.turn_number - 1,
                attempt=1,
                max_attempts=plan.compaction_attempt_limit,
                steers=state.steers,
                cause="empty_output",
                wrap_up=state.wrap_up,
            )
        elif state.wrap_up is not None and not assistant.text.strip():
            await self._fail(
                view,
                kind=state.wrap_up.cause,
                detail=_wrap_up_failure_detail(
                    state.wrap_up,
                    max_turns=self._max_turns,
                    reason="produced no final answer",
                ),
            )
            return
        else:
            next_state, warning, rewritten = await self._evaluate_completion_gate(
                view, entry, state
            )
            if rewritten is not None and rewritten != entry.content:
                # The provider replays the answer only while its own native output text is
                # the canonical content (the Responses transport checks exactly that). The
                # rewritten answer no longer matches the provider output text, so the replay
                # state would fail stateless verification if kept. Dropping it falls back to
                # the canonical message every provider without replay carries.
                entry = replace(
                    entry,
                    content=rewritten,
                    provider_state=drop_replay_payload(entry.provider_state),
                )
        snapshot = view.context.snapshot
        head_record = _require_register(snapshot, LaneHead(view.context.lane_id, None).ref)
        state_record = _state_record(snapshot, view.context.operation_id)
        head_entry = entry if warning is None else warning
        writes = [
            SetRegister(LaneHead(view.context.lane_id, head_entry.entry_id)),
            SetRegister(OperationStateRegister(next_state)),
            DeleteRegister(request_record.ref),
            *(SetRegister(value) for value in arguments),
        ]
        expectations = [
            RegisterExpectation(head_record.ref, head_record.sequence),
            RegisterExpectation(state_record.ref, state_record.sequence),
            RegisterExpectation(request_record.ref, request_record.sequence),
            *(RegisterExpectation(value.ref, None) for value in arguments),
        ]
        commit = await self._transact(
            view.context.session_id,
            SessionTransaction.from_parts(
                entries=[entry] if warning is None else [entry, warning],
                register_writes=writes,
                expectations=expectations,
            ),
        )
        await self._emit_commit(
            "assistant_committed",
            session_id=view.context.session_id,
            lane_id=view.context.lane_id,
            operation_id=view.context.operation_id,
            commit=commit,
            data={
                "entry_id": entry.entry_id.value,
                "turn_number": state.turn_number,
                "tool_positions": len(batch.items),
                **({"delivery_warning": warning.attempt} if warning is not None else {}),
            },
        )

    async def _evaluate_completion_gate(
        self,
        view: OperationView,
        entry: AssistantMessageEntry,
        state: ProviderRequestPending,
    ) -> tuple[RunOperationState, DeliveryWarningEntry | None, str | None]:
        """Evaluate the optional CompletionGate before completing an Operation.

        Complete, or warn and let the model revise. The retry count is read from the operation's
        durable DeliveryWarningEntry rows, never a local counter. The gate is advisory: a failure
        in it never blocks completion. Any rewritten content returned by the gate applies on every
        proposal, warned about or not.
        """
        completion = CompletionReady(
            view.context.operation_id,
            turn_count=state.turn_number,
            assistant_entry_id=entry.entry_id,
            steers=state.steers,
            wrap_up=state.wrap_up,
        )
        gate = self._completion_gate
        if gate is None:
            return completion, None, None
        operation_id = view.context.operation_id.value
        try:
            decision = await gate.evaluate(view.context, entry)
        except Exception:
            logger.warning("Completion gate failed for operation %s", operation_id, exc_info=True)
            return completion, None, None
        attempts = sum(
            1
            for item in view.context.snapshot.graph.ancestry()
            if isinstance(item, DeliveryWarningEntry) and item.operation_id == operation_id
        )
        if (
            not decision.warning_findings
            or attempts >= 2
            or _latest_input_is_child_notification(view)
            or state.wrap_up is not None
        ):
            return completion, None, decision.rewritten_content
        warning = DeliveryWarningEntry(
            entry_id=EntryId.new(),
            session_id=view.context.session_id,
            timestamp=_now(),
            operation_id=operation_id,
            attempt=attempts + 1,
            findings=decision.warning_findings,
            parent_entry_id=entry.entry_id,
        )
        return (
            ReadyForProvider(
                view.context.operation_id,
                turn_count=state.turn_number,
                steers=state.steers,
            ),
            warning,
            decision.rewritten_content,
        )

    def _executable_call_ids(
        self,
        meta: OperationMeta,
        assistant: AssistantTurn,
        request: RequestSnapshot,
    ) -> frozenset[str]:
        """Call IDs in ``assistant.tool_calls`` that pass pinning, contract, and argument validation
        and would actually execute if not refused by the loop guard."""
        if assistant.stop_reason == "length":
            return frozenset()
        pinned = meta.plan.tools_by_name
        defined = request.defined_tools if LOAD_TOOLS in pinned else None
        admitted: list[str] = []
        for call in assistant.tool_calls:
            pinned_tool = pinned.get(call.name)
            resolved = self._tools.get(call.name)
            if (
                pinned_tool is None
                or resolved is None
                or resolved.replay_policy != pinned_tool.replay_policy
                or resolved.read_only != pinned_tool.read_only
                or resolved.contract_version != pinned_tool.contract_version
                or resolved.input_schema_digest != pinned_tool.input_schema_digest
            ):
                continue
            if not isinstance(admitted_arguments(call, resolved.input_model, defined=defined), str):
                admitted.append(call.id)
        return frozenset(admitted)

    def _tool_batch_for_meta(
        self,
        meta: OperationMeta,
        assistant_entry: AssistantMessageEntry,
        assistant: AssistantTurn,
        request: RequestSnapshot,
        refusals: Mapping[str, Refusal] | None = None,
    ) -> tuple[ToolBatchPlan, tuple[ToolArguments, ...]]:
        plan = meta.plan
        pinned = plan.tools_by_name
        # Only a Run that loads tools answers requests that held less than its Plan.
        defined = request.defined_tools if LOAD_TOOLS in pinned else None
        items: list[ToolBatchItem] = []
        arguments: list[ToolArguments] = []
        for index, call in enumerate(assistant.tool_calls):
            disposition: ToolCallDisposition = "executable"
            synthetic = ""
            intent_id: IntentId | None = None
            replay_policy: ReplayPolicy = "never"
            read_only = False
            contract_version = 0
            schema = ""
            effective = ""
            canonical_input = ""
            pinned_tool = pinned.get(call.name)
            resolved = self._tools.get(call.name)
            if assistant.stop_reason == "length":
                disposition = "truncated_call"
                synthetic = (
                    f'Tool "{call.name}" was not executed because the provider response '
                    "was truncated."
                )
            elif pinned_tool is None:
                disposition = "unknown_tool" if resolved is None else "plan_denied"
                synthetic = unpinned_call_message(call.name)
            elif resolved is None:
                disposition = "contract_changed"
                synthetic = f'Tool "{call.name}" contract is unavailable.'
            elif (
                resolved.replay_policy != pinned_tool.replay_policy
                or resolved.read_only != pinned_tool.read_only
                or resolved.contract_version != pinned_tool.contract_version
                or resolved.input_schema_digest != pinned_tool.input_schema_digest
            ):
                disposition = "contract_changed"
                synthetic = _CONTRACT_CHANGED.format(name=call.name)
            else:
                validated = admitted_arguments(call, resolved.input_model, defined=defined)
                if isinstance(validated, str):
                    disposition = "invalid_arguments"
                    synthetic = validated
                else:
                    canonical_input = canonical_json(validated.model_dump(mode="json"))
                    intent_id = IntentId.new()
                    replay_policy = pinned_tool.replay_policy
                    read_only = pinned_tool.read_only
                    contract_version = pinned_tool.contract_version
                    schema = pinned_tool.input_schema_digest
                    effective = sha256(canonical_input.encode("utf-8")).hexdigest()
                    if refusals and (refusal := refusals.get(call.id)) is not None:
                        disposition = "repeated_call"
                        synthetic = refusal.message
                        intent_id = None
                        read_only = False
                    else:
                        arguments.append(ToolArguments(intent_id, canonical_input))
            items.append(
                ToolBatchItem(
                    source_index=index,
                    call_id=call.id,
                    tool_name=call.name,
                    disposition=disposition,
                    result_entry_id=EntryId.new(),
                    intent_id=intent_id,
                    replay_policy=replay_policy,
                    contract_version=contract_version,
                    input_schema_digest=schema,
                    effective_input_digest=effective,
                    synthetic_message=synthetic,
                    read_only=read_only,
                )
            )
        return ToolBatchPlan(assistant_entry.entry_id, tuple(items)), tuple(arguments)

    async def _settle_synthetic(
        self,
        view: OperationView,
        item: ToolBatchItem,
        outcome: ToolResultOutcome,
    ) -> None:
        result = ToolResultEntry.text(
            tool_name=item.tool_name,
            call_id=item.call_id,
            outcome=outcome,
            text=item.synthetic_message,
        )
        await self._append_tool_result(view, item, result, attempt_id=None, host_delta=None)

    async def _begin_tool(
        self,
        view: OperationView,
        item: ToolBatchItem,
        concurrent: tuple[ToolBatchItem, ...] = (),
    ) -> None:
        state = view.state
        if not isinstance(state, ToolBatchReady) or item.intent_id is None:
            raise TypeError("Tool start requires an executable ToolBatchReady item")
        group = (item, *concurrent)
        if all(call.read_only and call.replay_policy == "replayable" for call in group):
            # Purely read-only replayable calls recover identically from ToolBatchReady, so we
            # skip the pre-call ToolEffectPending write barrier while keeping strict commit-before-
            # call semantics for every mutating or ``replay_policy="never"`` call.
            if concurrent:
                attempts = tuple(AttemptId.new() for _ in group)
                await self._execute_concurrent_tools(
                    view, items=group, attempts=attempts, from_pending=False
                )
            else:
                await self._execute_pending_tool(
                    view, item, recovery=False, attempt_id=AttemptId.new()
                )
            return
        pending = ToolEffectPending(
            view.context.operation_id,
            turn_number=state.turn_number,
            batch=state.batch,
            source_index=item.source_index,
            attempt_id=AttemptId.new(),
            steers=state.steers,
            concurrent_attempt_ids=tuple(AttemptId.new() for _ in concurrent),
        )
        await self._replace_state(view, pending, event="tool_intent_committed")
        refreshed = await self._cached_or_restore(
            session_id=view.context.session_id,
            operation_id=view.context.operation_id,
        )
        if concurrent:
            await self._execute_concurrent_tools(
                refreshed,
                items=group,
                attempts=(pending.attempt_id, *pending.concurrent_attempt_ids),
                from_pending=True,
            )
        else:
            await self._execute_pending_tool(
                refreshed, item, recovery=False, attempt_id=pending.attempt_id
            )

    async def _replay_tool(self, view: OperationView, item: ToolBatchItem) -> None:
        state = view.state
        if not isinstance(state, ToolEffectPending):
            raise TypeError("Tool recovery requires ToolEffectPending")
        rotated = replace(state, attempt_id=AttemptId.new())
        await self._replace_state(view, rotated, event="tool_replay_started")
        refreshed = await self._cached_or_restore(
            session_id=view.context.session_id,
            operation_id=view.context.operation_id,
        )
        await self._execute_pending_tool(
            refreshed, item, recovery=True, attempt_id=rotated.attempt_id
        )

    async def resolve_human_wait(
        self,
        *,
        session_id: SessionId,
        operation_id: OperationId,
        wait_id: str,
        result: ToolResultEntry,
        action: str = "reply",
    ) -> Literal["resumed", "conflict"]:
        """Atomically settle an active ``WaitingForHuman`` position and advance the Operation."""
        view = await self.restore(session_id=session_id, operation_id=operation_id)
        state = view.state
        if not isinstance(state, WaitingForHuman) or state.wait_id != wait_id:
            return "conflict"
        item = state.batch.items[state.source_index]
        await self._append_tool_result(
            view,
            item,
            result,
            attempt_id=state.attempt_id,
            host_delta=None,
        )
        await self._emit_observe_only(
            AgentSessionEvent(
                kind="human_wait_resolved",
                session_id=session_id,
                lane_id=view.context.lane_id,
                operation_id=operation_id,
                commit_sequence=None,
                data={
                    "wait_id": wait_id,
                    "wait_kind": state.wait_kind,
                    "action": action,
                    "reason": "responded",
                    "call_id": item.call_id,
                    "tool_name": item.tool_name,
                },
            )
        )
        return "resumed"

    async def _suspend_for_human(
        self,
        view: OperationView,
        item: ToolBatchItem,
        wait: ToolWaitRequested,
        *,
        attempt_id: AttemptId,
    ) -> None:
        state = view.state
        if not isinstance(state, (ToolEffectPending, ToolBatchReady)):
            raise TypeError("human wait suspension requires ToolEffectPending or ToolBatchReady")
        waiting = WaitingForHuman(
            operation_id=view.context.operation_id,
            turn_number=state.turn_number,
            batch=state.batch,
            source_index=item.source_index,
            wait_id=wait.wait_id,
            wait_kind=wait.wait_kind,
            prompt_payload=dict(wait.prompt_payload),
            expires_at=wait.expires_at,
            attempt_id=attempt_id,
            steers=state.steers,
        )
        record = _state_record(view.context.snapshot, view.context.operation_id)
        commit = await self._transact(
            view.context.session_id,
            SessionTransaction.from_parts(
                register_writes=[SetRegister(OperationStateRegister(waiting))],
                expectations=[RegisterExpectation(record.ref, record.sequence)],
            ),
        )
        await self._emit_commit(
            "human_wait_started",
            session_id=view.context.session_id,
            lane_id=view.context.lane_id,
            operation_id=view.context.operation_id,
            commit=commit,
            data={
                "wait_id": waiting.wait_id,
                "wait_kind": waiting.wait_kind,
                "prompt": dict(waiting.prompt_payload),
                "expires_at": waiting.expires_at.astimezone(UTC).isoformat(),
                "call_id": item.call_id,
                "tool_name": item.tool_name,
                "source_index": item.source_index,
            },
        )

    async def _expire_human_wait(self, view: OperationView) -> None:
        state = view.state
        if not isinstance(state, WaitingForHuman):
            raise TypeError("human wait expiration requires WaitingForHuman")
        item = state.batch.items[state.source_index]
        result = ToolResultEntry.text(
            tool_name=item.tool_name,
            call_id=item.call_id,
            outcome="failed",
            text=human_wait_timeout_text(state),
            facts={
                "wait_id": state.wait_id,
                "wait_kind": state.wait_kind,
                "expired": True,
            },
        )
        await self._append_tool_result(
            view,
            item,
            result,
            attempt_id=state.attempt_id,
            host_delta=None,
        )
        await self._emit_observe_only(
            AgentSessionEvent(
                kind="human_wait_resolved",
                session_id=view.context.session_id,
                lane_id=view.context.lane_id,
                operation_id=view.context.operation_id,
                commit_sequence=None,
                data={
                    "wait_id": state.wait_id,
                    "wait_kind": state.wait_kind,
                    "reason": "expired",
                    "call_id": item.call_id,
                    "tool_name": item.tool_name,
                },
            )
        )

    async def _execute_pending_tool(
        self,
        view: OperationView,
        item: ToolBatchItem,
        *,
        recovery: bool,
        attempt_id: AttemptId,
    ) -> None:
        state = view.state
        if not isinstance(state, (ToolEffectPending, ToolBatchReady)) or item.intent_id is None:
            raise TypeError("Tool execution requires ToolEffectPending or ToolBatchReady")
        if self._contract_changed(item):
            await self._append_tool_result(
                view,
                item,
                _contract_changed_result(item),
                attempt_id=attempt_id,
                host_delta=None,
                advances_durable_progress=not recovery,
            )
            return
        effect = await self._run_effect(view, item, attempt_id, already_in_source_order)
        if isinstance(effect, ToolWaitRequested):
            await self._suspend_for_human(view, item, effect, attempt_id=attempt_id)
            return
        await self._append_tool_result(
            view,
            item,
            effect.result,
            attempt_id=attempt_id,
            host_delta=effect.host_delta,
            duration_ms=effect.duration_ms,
        )

    async def _execute_concurrent_tools(
        self,
        view: OperationView,
        *,
        items: tuple[ToolBatchItem, ...],
        attempts: tuple[AttemptId, ...],
        from_pending: bool,
    ) -> None:
        """Run the pending read-only calls at once and settle them in source order.

        A call reaches source order once every call before it has returned, and it
        returns only after reaching it, so whatever an effect does in source order
        happens exactly as if the calls ran alone. Each result commits in its own
        transaction once the results before it have. When a call does not return,
        the calls after it are cancelled and stay pending for recovery or
        cancellation to close.
        """
        returned = [asyncio.Event() for _ in items]

        async def execute(
            position: int, item: ToolBatchItem, attempt_id: AttemptId
        ) -> ToolEffectResult[HostDeltaT] | None:
            async def in_source_order() -> None:
                if position:
                    await returned[position - 1].wait()

            effect = (
                None
                if self._contract_changed(item)
                else await self._run_effect(view, item, attempt_id, in_source_order)
            )
            if isinstance(effect, ToolWaitRequested):
                raise RuntimeError("concurrent read-only Tool cannot enter WaitingForHuman")
            await in_source_order()
            returned[position].set()
            return effect

        tasks = [
            asyncio.create_task(execute(position, item, attempt_id))
            for position, (item, attempt_id) in enumerate(zip(items, attempts, strict=True))
        ]
        try:
            index = 0
            total = len(items)
            while index < total:
                effect = await tasks[index]
                chunk: list[
                    tuple[ToolBatchItem, AttemptId, ToolEffectResult[HostDeltaT] | None]
                ] = [(items[index], attempts[index], effect)]
                index += 1
                # Adaptive group commit: coalesce any contiguous following siblings whose
                # work already completed without ever blocking on a still-running sibling.
                while index < total:
                    if not tasks[index].done():
                        await asyncio.sleep(0)
                    if not tasks[index].done():
                        break
                    if tasks[index].cancelled() or tasks[index].exception() is not None:
                        break
                    chunk.append((items[index], attempts[index], tasks[index].result()))
                    index += 1
                await self._settle_concurrent_group(view, chunk, from_pending=from_pending)
        finally:
            for task in tasks:
                task.cancel()
            for outcome in await asyncio.gather(*tasks, return_exceptions=True):
                if isinstance(outcome, Exception) and not isinstance(
                    outcome, AgentOperationCancelled
                ):
                    logger.warning(
                        "Agent Runtime concurrent Tool call failed outside its effect (%s)",
                        type(outcome).__name__,
                    )

    def _matches_concurrent_state(
        self,
        state: RunOperationState,
        item: ToolBatchItem,
        attempt_id: AttemptId,
        *,
        from_pending: bool,
    ) -> bool:
        if from_pending:
            return (
                isinstance(state, ToolEffectPending)
                and state.source_index == item.source_index
                and state.attempt_id == attempt_id
            )
        return isinstance(state, ToolBatchReady) and state.next_source_index == item.source_index

    async def _settle_concurrent_group(
        self,
        view: OperationView,
        completed: Sequence[tuple[ToolBatchItem, AttemptId, ToolEffectResult[HostDeltaT] | None]],
        *,
        from_pending: bool,
    ) -> None:
        """Atomically commit a contiguous completed prefix of concurrent read-only Tool results."""
        if not completed:
            return
        current = await self._cached_or_restore(
            session_id=view.context.session_id,
            operation_id=view.context.operation_id,
        )
        pending = current.state
        first_item, first_attempt, _ = completed[0]
        if not self._matches_concurrent_state(
            pending, first_item, first_attempt, from_pending=from_pending
        ) or not isinstance(pending, (ToolEffectPending, ToolBatchReady)):
            # Only a worker that took the Operation over moves it while this
            # group runs, so this one must stop without writing anything.
            raise SessionLeaseLostError(view.context.session_id.value)
        try:
            await self._commit_concurrent_results(current, pending, completed)
        except OperationConflictError:
            refreshed = await self.restore(
                session_id=view.context.session_id,
                operation_id=view.context.operation_id,
            )
            if not self._matches_concurrent_state(
                refreshed.state, first_item, first_attempt, from_pending=from_pending
            ):
                raise SessionLeaseLostError(view.context.session_id.value) from None
            raise
        except UnrepresentablePayloadError:
            logger.warning(
                "Concurrent Tool batch carried an unrepresentable payload; "
                "falling back to per-item settlement",
                exc_info=True,
            )
            for item, attempt_id, effect in completed:
                step_view = await self._cached_or_restore(
                    session_id=view.context.session_id,
                    operation_id=view.context.operation_id,
                )
                if not self._matches_concurrent_state(
                    step_view.state, item, attempt_id, from_pending=from_pending
                ):
                    raise SessionLeaseLostError(view.context.session_id.value) from None
                await self._append_tool_result(
                    step_view,
                    item,
                    _contract_changed_result(item) if effect is None else effect.result,
                    attempt_id=attempt_id,
                    host_delta=None if effect is None else effect.host_delta,
                    duration_ms=None if effect is None else effect.duration_ms,
                )

    async def _commit_concurrent_results(
        self,
        view: OperationView,
        state: ToolEffectPending | ToolBatchReady,
        completed: Sequence[tuple[ToolBatchItem, AttemptId, ToolEffectResult[HostDeltaT] | None]],
    ) -> None:
        snapshot = view.context.snapshot
        head_record = _require_register(snapshot, LaneHead(view.context.lane_id, None).ref)
        state_record = _state_record(snapshot, view.context.operation_id)
        parent_id = _lane_head(snapshot, view.context.lane_id).entry_id
        entries: list[ToolResultMessageEntry] = []
        settled_rows: list[tuple[ToolBatchItem, ToolResultEntry, int | None]] = []
        writes: list[RegisterWrite] = []
        expectations: list[RegisterExpectation] = [
            RegisterExpectation(head_record.ref, head_record.sequence),
            RegisterExpectation(state_record.ref, state_record.sequence),
        ]
        deltas: list[HostDeltaSettlement[HostDeltaT]] = []
        now = _now()
        for item, attempt_id, effect in completed:
            result = _contract_changed_result(item) if effect is None else effect.result
            durable_result = replace(result, details=None)
            entry = ToolResultMessageEntry(
                entry_id=item.result_entry_id,
                session_id=view.context.session_id,
                timestamp=now,
                parent_entry_id=parent_id,
                result=durable_result,
                intent_id=item.intent_id,
                source_index=item.source_index,
                contract_version=item.contract_version,
                input_schema_digest=item.input_schema_digest,
                replay_policy=item.replay_policy,
                attempt_id=attempt_id,
                effective_input_digest=item.effective_input_digest,
            )
            parent_id = entry.entry_id
            entries.append(entry)
            settled_rows.append((item, result, None if effect is None else effect.duration_ms))
            if item.intent_id is not None:
                args_record = _require_register(
                    snapshot, RegisterRef("tool_arguments", item.intent_id.value)
                )
                writes.append(DeleteRegister(args_record.ref))
                expectations.append(RegisterExpectation(args_record.ref, args_record.sequence))
                if effect is not None and effect.host_delta is not None:
                    deltas.append(HostDeltaSettlement(item.intent_id, effect.host_delta))
        settled_count = len(completed)
        if isinstance(state, ToolEffectPending):
            next_index = state.source_index + settled_count
            remaining_concurrent = state.concurrent_attempt_ids[settled_count - 1 :]
            if remaining_concurrent:
                next_state: RunOperationState = replace(
                    state,
                    source_index=next_index,
                    attempt_id=remaining_concurrent[0],
                    concurrent_attempt_ids=remaining_concurrent[1:],
                )
            elif next_index == len(state.batch.items):
                next_state = ReadyForProvider(
                    view.context.operation_id,
                    turn_count=state.turn_number,
                    steers=state.steers,
                )
            else:
                next_state = ToolBatchReady(
                    view.context.operation_id,
                    turn_number=state.turn_number,
                    batch=state.batch,
                    next_source_index=next_index,
                    steers=state.steers,
                )
        else:
            next_index = state.next_source_index + settled_count
            if next_index == len(state.batch.items):
                next_state = ReadyForProvider(
                    view.context.operation_id,
                    turn_count=state.turn_number,
                    steers=state.steers,
                    wrap_up=state.wrap_up,
                )
            else:
                next_state = ToolBatchReady(
                    view.context.operation_id,
                    turn_number=state.turn_number,
                    batch=state.batch,
                    next_source_index=next_index,
                    steers=state.steers,
                    wrap_up=state.wrap_up,
                )
        writes = [
            SetRegister(LaneHead(view.context.lane_id, entries[-1].entry_id)),
            SetRegister(OperationStateRegister(next_state)),
            *writes,
        ]
        commit = await self._transact(
            view.context.session_id,
            SessionTransaction.from_parts(
                entries=entries,
                register_writes=writes,
                expectations=expectations,
                host_deltas=deltas,
            ),
        )
        for entry, sequence, (item, result, duration_ms) in zip(
            entries, commit.appended_sequences, settled_rows, strict=True
        ):
            await self._emit_commit(
                "tool_result_committed",
                session_id=view.context.session_id,
                lane_id=view.context.lane_id,
                operation_id=view.context.operation_id,
                commit=commit,
                data={
                    "entry_id": entry.entry_id.value,
                    "entry_sequence": sequence,
                    **_settlement_facts(item, result, duration_ms),
                },
            )

    def _contract_changed(self, item: ToolBatchItem) -> bool:
        resolved = self._tools.get(item.tool_name)
        return (
            resolved is None
            or resolved.replay_policy != item.replay_policy
            or resolved.read_only != item.read_only
            or resolved.contract_version != item.contract_version
            or resolved.input_schema_digest != item.input_schema_digest
        )

    async def _run_effect(
        self,
        view: OperationView,
        item: ToolBatchItem,
        attempt_id: AttemptId,
        in_source_order: SourceOrder,
    ) -> ToolEffectResult[HostDeltaT] | ToolWaitRequested:
        """Execute one pending call; an ordinary effect failure becomes its failed result."""
        if item.intent_id is None:
            raise TypeError("Tool execution requires an executable item")
        args_record = _require_register(
            view.context.snapshot,
            RegisterRef("tool_arguments", item.intent_id.value),
        )
        if not isinstance(args_record.value, ToolArguments):
            raise TypeError("Tool Arguments register has the wrong value type")
        try:
            return await self._effects.execute_tool(
                view.context,
                item,
                args_record.value.arguments,
                attempt_id,
                self._ephemeral_sink(view),
                in_source_order,
            )
        except asyncio.CancelledError, AgentOperationCancelled, SessionLeaseLostError:
            raise
        except OperationEffectFailed, TransientDependencyError:
            # A typed outcome of the effect keeps its kind, as on the provider path: a revoked
            # Connection ends the Run with it, and an outage (the sandbox, a Connection's keys, a
            # model that cannot be reached) defers the Run rather than telling the model its tool
            # failed. A sandbox call is `never` replayable, so recovery settles it unknown and
            # starts a new sandbox.
            raise
        except Exception as exc:
            logger.warning("Agent Runtime Tool effect failed", exc_info=True)
            return ToolEffectResult(
                result=ToolResultEntry.text(
                    tool_name=item.tool_name,
                    call_id=item.call_id,
                    outcome="failed",
                    text=_tool_failure_text(item.tool_name, exc),
                ),
                host_delta=None,
            )

    async def _settle_pending_unknown(self, view: OperationView, item: ToolBatchItem) -> None:
        result = ToolResultEntry.text(
            tool_name=item.tool_name,
            call_id=item.call_id,
            outcome="outcome_unknown",
            text=(
                f'Tool "{item.tool_name}" was not replayed because its prior effect may '
                "have happened; its outcome is unknown."
            ),
        )
        state = view.state
        attempt = state.attempt_id if isinstance(state, ToolEffectPending) else None
        await self._append_tool_result(
            view,
            item,
            result,
            attempt_id=attempt,
            host_delta=None,
            advances_durable_progress=False,
        )

    async def _append_tool_result(
        self,
        view: OperationView,
        item: ToolBatchItem,
        result: ToolResultEntry,
        *,
        attempt_id: AttemptId | None,
        host_delta: HostDeltaT | None,
        advances_durable_progress: bool = True,
        duration_ms: int | None = None,
    ) -> None:
        """Settle one Tool result, degrading to a synthetic failure if it cannot be stored.

        A Tool that returns text the durable store refuses must not end the Run:
        the synthetic-result path already tells the model that one Tool call
        failed, and the refused transaction rolled back whole, so the Session
        state this settlement reads is still the committed one.
        """
        try:
            await self._commit_tool_result(
                view,
                item,
                result,
                attempt_id=attempt_id,
                host_delta=host_delta,
                advances_durable_progress=advances_durable_progress,
                duration_ms=duration_ms,
            )
        except UnrepresentablePayloadError:
            logger.warning(
                "Agent Runtime Tool result is not representable; settling a synthetic failure",
                exc_info=True,
            )
            await self._commit_tool_result(
                view,
                item,
                ToolResultEntry.text(
                    tool_name=item.tool_name,
                    call_id=item.call_id,
                    outcome="failed",
                    text=(
                        f'Tool "{item.tool_name}" returned content the durable store cannot keep.'
                    ),
                ),
                attempt_id=attempt_id,
                host_delta=None,
                advances_durable_progress=advances_durable_progress,
            )

    async def _commit_tool_result(
        self,
        view: OperationView,
        item: ToolBatchItem,
        result: ToolResultEntry,
        *,
        attempt_id: AttemptId | None,
        host_delta: HostDeltaT | None,
        advances_durable_progress: bool = True,
        duration_ms: int | None = None,
    ) -> None:
        state = view.state
        if isinstance(state, ToolBatchReady):
            batch = state.batch
            turn_number = state.turn_number
            steers = state.steers
            position = state.next_source_index
        elif isinstance(state, ToolEffectPending):
            batch = state.batch
            turn_number = state.turn_number
            steers = state.steers
            position = state.source_index
        elif isinstance(state, WaitingForHuman):
            batch = state.batch
            turn_number = state.turn_number
            steers = state.steers
            position = state.source_index
        elif isinstance(state, Cancelling) and state.batch is not None:
            batch = state.batch
            turn_number = state.turn_count
            steers = ()
            position = state.next_source_index
        else:
            raise TypeError("ToolResult settlement requires a Tool Batch state")
        if item.source_index != position:
            raise ValueError("a ToolResult settles only its batch's next source position")
        # ``details`` are transport-private and for recovery, so they stay out of the entry;
        # the Tool's bounded ``facts`` are the product's own step-card structure and are kept.
        durable_result = replace(result, details=None)
        entry = ToolResultMessageEntry(
            entry_id=item.result_entry_id,
            session_id=view.context.session_id,
            timestamp=_now(),
            parent_entry_id=_lane_head(view.context.snapshot, view.context.lane_id).entry_id,
            result=durable_result,
            intent_id=item.intent_id,
            source_index=item.source_index,
            contract_version=item.contract_version,
            input_schema_digest=item.input_schema_digest,
            replay_policy=item.replay_policy,
            attempt_id=attempt_id,
            effective_input_digest=item.effective_input_digest,
        )
        if isinstance(state, Cancelling):
            concurrent = state.concurrent_attempt_ids
            next_state: RunOperationState = replace(
                state,
                next_source_index=item.source_index + 1,
                uncertain_source_index=item.source_index + 1 if concurrent else None,
                uncertain_attempt_id=concurrent[0] if concurrent else None,
                concurrent_attempt_ids=concurrent[1:],
            )
        elif isinstance(state, ToolEffectPending) and state.concurrent_attempt_ids:
            next_state = replace(
                state,
                source_index=item.source_index + 1,
                attempt_id=state.concurrent_attempt_ids[0],
                concurrent_attempt_ids=state.concurrent_attempt_ids[1:],
            )
        elif item.source_index + 1 == len(batch.items):
            next_state = ReadyForProvider(
                view.context.operation_id,
                turn_count=turn_number,
                steers=steers,
                wrap_up=getattr(state, "wrap_up", None),
            )
        else:
            next_state = ToolBatchReady(
                view.context.operation_id,
                turn_number=turn_number,
                batch=batch,
                next_source_index=item.source_index + 1,
                steers=steers,
                wrap_up=getattr(state, "wrap_up", None),
            )
        snapshot = view.context.snapshot
        head_record = _require_register(snapshot, LaneHead(view.context.lane_id, None).ref)
        state_record = _state_record(snapshot, view.context.operation_id)
        writes: list[RegisterWrite] = [
            SetRegister(LaneHead(view.context.lane_id, entry.entry_id)),
            SetRegister(OperationStateRegister(next_state)),
        ]
        expectations = [
            RegisterExpectation(head_record.ref, head_record.sequence),
            RegisterExpectation(state_record.ref, state_record.sequence),
        ]
        if item.intent_id is not None:
            args_record = _require_register(
                snapshot, RegisterRef("tool_arguments", item.intent_id.value)
            )
            writes.append(DeleteRegister(args_record.ref))
            expectations.append(RegisterExpectation(args_record.ref, args_record.sequence))
        delta = (
            HostDeltaSettlement(item.intent_id, host_delta)
            if item.intent_id is not None and host_delta is not None
            else None
        )
        commit = await self._transact(
            view.context.session_id,
            SessionTransaction.from_parts(
                entries=[entry],
                register_writes=writes,
                expectations=expectations,
                host_delta=delta,
                advances_durable_progress=advances_durable_progress,
            ),
        )
        await self._emit_commit(
            "tool_result_committed",
            session_id=view.context.session_id,
            lane_id=view.context.lane_id,
            operation_id=view.context.operation_id,
            commit=commit,
            data={
                "entry_id": entry.entry_id.value,
                # Where the result lies in the Session, which says whether a compaction has since
                # summarized it: a boundary is a sequence, and the commit is the only place that
                # knows the one this entry was given.
                "entry_sequence": commit.appended_sequences[-1],
                **_settlement_facts(item, result, duration_ms),
            },
        )

    async def _continue_after_tools(self, view: OperationView) -> None:
        state = view.state
        if not isinstance(state, ToolBatchReady):
            raise TypeError("Tool Batch completion requires ToolBatchReady")
        ready = ReadyForProvider(
            view.context.operation_id,
            turn_count=state.turn_number,
            steers=state.steers,
            wrap_up=state.wrap_up,
        )
        await self._replace_state(view, ready, event="tool_batch_completed")

    async def _consume_steer(self, view: OperationView, control_id: str) -> None:
        state = view.state
        steers = getattr(state, "steers", ())
        if not steers or steers[0].control_id != control_id:
            raise OperationConflictError("Steer inbox changed before consumption")
        control = steers[0]
        entry = ControlMessageEntry(
            entry_id=EntryId.new(),
            session_id=view.context.session_id,
            timestamp=_now(),
            parent_entry_id=_lane_head(view.context.snapshot, view.context.lane_id).entry_id,
            control_id=control.control_id,
            content=control.content,
        )
        ready = ReadyForProvider(
            view.context.operation_id,
            turn_count=_turn_count(state),
            steers=steers[1:],
            # A steer taken up after the answer gives the Run a normal turn again; one taken up
            # before it is read by the wrap-up turn itself.
            wrap_up=None if isinstance(state, CompletionReady) else getattr(state, "wrap_up", None),
        )
        await self._append_entry_and_state(view, entry, ready, "steer_consumed")

    async def _complete(self, view: OperationView) -> None:
        state = view.state
        if not isinstance(state, CompletionReady):
            raise TypeError("completion requires CompletionReady")
        terminal = OperationCompleted(
            view.context.operation_id,
            turn_count=state.turn_count,
            assistant_entry_id=state.assistant_entry_id,
            wrap_up=state.wrap_up,
        )
        await self._terminalize(view, terminal, event="operation_completed")

    async def _compact(self, view: OperationView, attempt: int) -> None:
        state = view.state
        if not isinstance(state, CompactionPending):
            raise TypeError("Compaction action requires CompactionPending")
        try:
            result = await self._effects.compact(view.context, attempt)
        except (
            asyncio.CancelledError,
            AgentOperationCancelled,
            SessionLeaseLostError,
            TransientDependencyError,
            OperationConflictError,
            OperationEffectFailed,
        ):
            # Cancellation, lease loss, conflicts, dependency outages, and typed Host outcomes
            # propagate rather than being retried or recorded as compaction failures.
            raise
        except Exception as exc:  # noqa: BLE001 - retried, then the Operation fails and logs it
            if attempt < state.max_attempts:
                await self._replace_state(
                    view,
                    replace(state, attempt=attempt + 1),
                    event="compaction_retry",
                )
            else:
                logger.warning(
                    "Compaction failed after %d attempts: %s", attempt, safe_log_text(exc)
                )
                await self._fail(
                    view,
                    kind="compaction_failed",
                    detail=str(exc),
                )
            return
        if result.entry is None:
            if state.cause == "provider_context_overflow":
                # The provider refused this request and nothing earlier is left to summarize:
                # the Run proceeding against the projection it holds would send the same request
                # again, to be refused again.
                await self._fail(
                    view,
                    kind="provider_context_overflow",
                    detail=(
                        "the provider refused the request as over its context window and no "
                        f"compaction can shorten it ({result.declined})"
                    ),
                )
                return
            if state.cause == "empty_output":
                # The provider ended the turn at its output limit before any text or call, and
                # no compaction can leave it more room: the same request would end the same way.
                await self._fail(
                    view,
                    kind="output_truncated",
                    detail=(
                        "the provider ended the turn at its output limit with no text and no "
                        f"call, and no compaction can leave it more room ({result.declined})"
                    ),
                )
                return
            # Declined, not failed: the projection cannot advance, and the Run
            # proceeds against the one it holds.
            await self._replace_state(
                view,
                ReadyForProvider(
                    view.context.operation_id,
                    turn_count=state.turn_count,
                    steers=state.steers,
                    compaction_declined=True,
                    wrap_up=state.wrap_up,
                ),
                event="compaction_declined",
            )
            return
        if result.entry.session_id != view.context.session_id:
            raise ValueError("Compaction result belongs to another Session")
        entry = replace(
            result.entry,
            parent_entry_id=_lane_head(view.context.snapshot, view.context.lane_id).entry_id,
        )
        ready = ReadyForProvider(
            view.context.operation_id,
            turn_count=state.turn_count,
            steers=state.steers,
            wrap_up=state.wrap_up,
        )
        await self._append_entry_and_state(
            view,
            entry,
            ready,
            "compaction_committed",
            projection=result.projection,
        )

    async def _close_cancel_position(
        self,
        view: OperationView,
        item: ToolBatchItem,
        *,
        outcome_unknown: bool,
    ) -> None:
        if item.disposition != "executable":
            result = ToolResultEntry.text(
                tool_name=item.tool_name,
                call_id=item.call_id,
                outcome=TOOL_DISPOSITION_OUTCOME[item.disposition],
                text=item.synthetic_message,
            )
        else:
            outcome = "outcome_unknown" if outcome_unknown else "interrupted"
            detail = (
                "its prior effect may have happened and its outcome is unknown"
                if outcome_unknown
                else "it was cancelled before dispatch"
            )
            result = ToolResultEntry.text(
                tool_name=item.tool_name,
                call_id=item.call_id,
                outcome=outcome,
                text=f'Tool "{item.tool_name}" did not settle: {detail}.',
            )
        state = view.state
        attempt = (
            state.uncertain_attempt_id
            if isinstance(state, Cancelling) and outcome_unknown
            else None
        )
        await self._append_tool_result(
            view,
            item,
            result,
            attempt_id=attempt,
            host_delta=None,
        )

    async def _finish_cancel(self, view: OperationView) -> None:
        terminal = OperationCancelled(
            view.context.operation_id,
            turn_count=_turn_count(view.state),
        )
        await self._terminalize(view, terminal, event="operation_cancelled")

    def _open_batch_settlements(
        self,
        state: RunOperationState,
    ) -> list[tuple[ToolBatchItem, ToolResultEntry, AttemptId | None]]:
        """Build synthetic closure results for any unsettled Tool calls before failing."""
        batch: ToolBatchPlan | None = None
        next_index = 0
        pending_attempts: dict[int, AttemptId] = {}
        if isinstance(state, ToolBatchReady):
            batch = state.batch
            next_index = state.next_source_index
        elif isinstance(state, ToolEffectPending):
            batch = state.batch
            next_index = state.source_index
            pending_attempts[state.source_index] = state.attempt_id
            for offset, attempt_id in enumerate(state.concurrent_attempt_ids, start=1):
                pending_attempts[state.source_index + offset] = attempt_id
        elif isinstance(state, WaitingForHuman):
            batch = state.batch
            next_index = state.source_index
        elif isinstance(state, Cancelling) and state.batch is not None:
            batch = state.batch
            next_index = state.next_source_index
            if state.uncertain_source_index is not None and state.uncertain_attempt_id is not None:
                pending_attempts[state.uncertain_source_index] = state.uncertain_attempt_id
                for offset, attempt_id in enumerate(state.concurrent_attempt_ids, start=1):
                    pending_attempts[state.uncertain_source_index + offset] = attempt_id
        if batch is None or next_index >= len(batch.items):
            return []
        settlements: list[tuple[ToolBatchItem, ToolResultEntry, AttemptId | None]] = []
        for item in batch.items[next_index:]:
            if item.disposition != "executable":
                result = ToolResultEntry.text(
                    tool_name=item.tool_name,
                    call_id=item.call_id,
                    outcome=TOOL_DISPOSITION_OUTCOME[item.disposition],
                    text=item.synthetic_message,
                )
                settlements.append((item, result, None))
                continue
            attempt_id = pending_attempts.get(item.source_index)
            if attempt_id is not None:
                result = ToolResultEntry.text(
                    tool_name=item.tool_name,
                    call_id=item.call_id,
                    outcome="outcome_unknown",
                    text=(
                        f'Tool "{item.tool_name}" did not settle: its prior effect may have '
                        "happened and its outcome is unknown."
                    ),
                )
            else:
                result = ToolResultEntry.text(
                    tool_name=item.tool_name,
                    call_id=item.call_id,
                    outcome="interrupted",
                    text=(
                        f'Tool "{item.tool_name}" did not settle: the operation failed before '
                        "dispatch."
                    ),
                )
            settlements.append((item, result, attempt_id))
        return settlements

    async def _fail(
        self,
        view: OperationView,
        *,
        kind: TerminalFailureKind,
        detail: str,
    ) -> None:
        terminal = OperationFailed(
            view.context.operation_id,
            turn_count=_turn_count(view.state),
            kind=kind,
            detail=detail,
            provider_attempt_ids=(
                view.state.attempt_ids if isinstance(view.state, ProviderRequestPending) else ()
            ),
        )
        await self._terminalize(
            view,
            terminal,
            event="operation_failed",
            session_fault=(detail if kind == "runtime_fault" else None),
            open_settlements=self._open_batch_settlements(view.state),
        )

    async def _terminalize(
        self,
        view: OperationView,
        terminal: RunOperationState,
        *,
        event: AgentSessionEventKind,
        session_fault: str | None = None,
        open_settlements: Sequence[tuple[ToolBatchItem, ToolResultEntry, AttemptId | None]] = (),
    ) -> None:
        snapshot = view.context.snapshot
        lane_record = _require_register(snapshot, LaneState(view.context.lane_id).ref)
        lane = lane_record.value
        if not isinstance(lane, LaneState):
            raise TypeError("Lane State register has the wrong value type")
        if lane.active_operation_id != view.context.operation_id.value:
            raise OperationConflictError("Operation no longer owns its Lane")
        state_record = _state_record(snapshot, view.context.operation_id)
        entries: list[ToolResultMessageEntry] = []
        writes: list[RegisterWrite] = [
            SetRegister(OperationStateRegister(terminal)),
            SetRegister(
                replace(
                    lane,
                    active_operation_id=None,
                    holder=None,
                    last_operation_id=view.context.operation_id.value,
                )
            ),
        ]
        expectations = [
            RegisterExpectation(state_record.ref, state_record.sequence),
            RegisterExpectation(lane_record.ref, lane_record.sequence),
        ]
        if open_settlements:
            head_record = _require_register(snapshot, LaneHead(view.context.lane_id, None).ref)
            parent_id = _lane_head(snapshot, view.context.lane_id).entry_id
            now = _now()
            for item, result, attempt_id in open_settlements:
                entry = ToolResultMessageEntry(
                    entry_id=item.result_entry_id,
                    session_id=view.context.session_id,
                    timestamp=now,
                    parent_entry_id=parent_id,
                    result=replace(result, details=None),
                    intent_id=item.intent_id,
                    source_index=item.source_index,
                    contract_version=item.contract_version,
                    input_schema_digest=item.input_schema_digest,
                    replay_policy=item.replay_policy,
                    attempt_id=attempt_id,
                    effective_input_digest=item.effective_input_digest,
                )
                parent_id = entry.entry_id
                entries.append(entry)
                if item.intent_id is not None:
                    args_record = _register(
                        snapshot, RegisterRef("tool_arguments", item.intent_id.value)
                    )
                    if args_record is not None:
                        writes.append(DeleteRegister(args_record.ref))
                        expectations.append(
                            RegisterExpectation(args_record.ref, args_record.sequence)
                        )
            writes.append(SetRegister(LaneHead(view.context.lane_id, entries[-1].entry_id)))
            expectations.append(RegisterExpectation(head_record.ref, head_record.sequence))
        if (
            session_fault is not None
            and _register(snapshot, RegisterRef("session_fault", "session")) is None
        ):
            fault = SessionFault(session_fault)
            writes.append(SetRegister(fault))
            expectations.append(RegisterExpectation(fault.ref, None))
        request = _register(
            snapshot, RegisterRef("request_snapshot", view.context.operation_id.value)
        )
        if request is not None:
            writes.append(DeleteRegister(request.ref))
            expectations.append(RegisterExpectation(request.ref, request.sequence))
        commit = await self._transact(
            view.context.session_id,
            SessionTransaction.from_parts(
                entries=entries,
                register_writes=writes,
                expectations=expectations,
                advances_durable_progress=False,
            ),
        )
        for entry, sequence, (item, result, _attempt_id) in zip(
            entries, commit.appended_sequences, open_settlements, strict=True
        ):
            await self._emit_commit(
                "tool_result_committed",
                session_id=view.context.session_id,
                lane_id=view.context.lane_id,
                operation_id=view.context.operation_id,
                commit=commit,
                data={
                    "entry_id": entry.entry_id.value,
                    "entry_sequence": sequence,
                    **_settlement_facts(item, result, None),
                },
            )
        await self._emit_commit(
            event,
            session_id=view.context.session_id,
            lane_id=view.context.lane_id,
            operation_id=view.context.operation_id,
            commit=commit,
            data={"state_type": terminal.state_type},
        )

    async def _replace_state(
        self,
        view: OperationView,
        state: RunOperationState,
        *,
        event: AgentSessionEventKind,
    ) -> TransactionCommit:
        record = _state_record(view.context.snapshot, view.context.operation_id)
        commit = await self._transact(
            view.context.session_id,
            SessionTransaction.from_parts(
                register_writes=[SetRegister(OperationStateRegister(state))],
                expectations=[RegisterExpectation(record.ref, record.sequence)],
            ),
        )
        await self._emit_commit(
            event,
            session_id=view.context.session_id,
            lane_id=view.context.lane_id,
            operation_id=view.context.operation_id,
            commit=commit,
            data={"state_type": state.state_type},
        )
        return commit

    async def _write_state_and_request(
        self,
        view: OperationView,
        state: RunOperationState,
        request: RequestSnapshot,
        *,
        attempt_id: AttemptId | None = None,
    ) -> None:
        state_record = _state_record(view.context.snapshot, view.context.operation_id)
        existing_request = _register(view.context.snapshot, request.ref)
        commit = await self._transact(
            view.context.session_id,
            SessionTransaction.from_parts(
                register_writes=[
                    SetRegister(OperationStateRegister(state)),
                    SetRegister(request),
                ],
                expectations=[
                    RegisterExpectation(state_record.ref, state_record.sequence),
                    RegisterExpectation(
                        request.ref,
                        existing_request.sequence if existing_request else None,
                    ),
                ],
            ),
        )
        await self._emit_commit(
            "provider_request_committed",
            session_id=view.context.session_id,
            lane_id=view.context.lane_id,
            operation_id=view.context.operation_id,
            commit=commit,
            data={"turn_number": request.turn_number},
        )
        if attempt_id is not None:
            await self._emit_commit(
                "provider_attempt_started",
                session_id=view.context.session_id,
                lane_id=view.context.lane_id,
                operation_id=view.context.operation_id,
                commit=commit,
                data={"state_type": state.state_type},
            )

    async def _append_entry_and_state(
        self,
        view: OperationView,
        entry: SessionEntry,
        state: RunOperationState,
        event: AgentSessionEventKind,
        *,
        projection: ContextProjection | None = None,
    ) -> None:
        snapshot = view.context.snapshot
        head = _require_register(snapshot, LaneHead(view.context.lane_id, None).ref)
        state_record = _state_record(snapshot, view.context.operation_id)
        writes: list[RegisterWrite] = [
            SetRegister(LaneHead(view.context.lane_id, entry.entry_id)),
            SetRegister(OperationStateRegister(state)),
        ]
        expectations = [
            RegisterExpectation(head.ref, head.sequence),
            RegisterExpectation(state_record.ref, state_record.sequence),
        ]
        if projection is not None:
            value = ContextProjectionRegister(view.context.lane_id, projection)
            current = _register(snapshot, value.ref)
            writes.append(SetRegister(value))
            expectations.append(
                RegisterExpectation(value.ref, current.sequence if current else None)
            )
        commit = await self._transact(
            view.context.session_id,
            SessionTransaction.from_parts(
                entries=[entry],
                register_writes=writes,
                expectations=expectations,
            ),
        )
        await self._emit_commit(
            event,
            session_id=view.context.session_id,
            lane_id=view.context.lane_id,
            operation_id=view.context.operation_id,
            commit=commit,
            data={"entry_id": entry.entry_id.value},
        )

    def _snapshot_lock(self, session_id: SessionId) -> asyncio.Lock:
        lock = self._snapshot_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._snapshot_locks[session_id] = lock
        return lock

    async def _refresh_snapshot(self, session_id: SessionId) -> AgentSessionSnapshot:
        """Refresh and publish one base snapshot without allowing cache regression."""
        async with self._snapshot_lock(session_id):
            previous = self._snapshots.get(session_id)
            try:
                snapshot = (
                    await self._repository.load(session_id)
                    if previous is None
                    else await self._repository.refresh(session_id, previous=previous)
                )
            except BaseException:
                self._snapshots.pop(session_id, None)
                raise
            if previous is not None:
                try:
                    validate_snapshot_refresh(
                        session_id,
                        previous=previous,
                        snapshot=snapshot,
                    )
                except ValueError:
                    self._snapshots.pop(session_id, None)
                    raise
            elif snapshot.session_id != session_id:
                self._snapshots.pop(session_id, None)
                raise ValueError("Agent Session repository returned another Session")
            self._snapshots[session_id] = snapshot
            return snapshot

    async def _transact(
        self,
        session_id: SessionId,
        transaction: SessionTransaction[HostDeltaT],
    ) -> TransactionCommit:
        # The same per-Session lock orders repository outcomes and cache publication.
        async with self._snapshot_lock(session_id):
            try:
                outcome = await self._repository.transact(
                    session_id=session_id,
                    fencing_epoch=self._fencing_epoch,
                    transaction=transaction,
                )
            except BaseException:
                # The write may have committed before its acknowledgement was lost.
                self._snapshots.pop(session_id, None)
                raise
            if isinstance(outcome, RegisterConflict):
                self._snapshots.pop(session_id, None)
                raise OperationConflictError(
                    f"register {outcome.ref.kind}:{outcome.ref.key} changed"
                )
            if isinstance(outcome, TransactionLeaseLost):
                self._snapshots.pop(session_id, None)
                raise SessionLeaseLostError(session_id.value)
            previous = self._snapshots.get(session_id)
            if previous is not None:
                projected = project_transaction_commit(previous, transaction, outcome)
                if projected is None:
                    self._snapshots.pop(session_id, None)
                else:
                    self._snapshots[session_id] = projected
            return outcome

    async def _emit_commit(
        self,
        kind: AgentSessionEventKind,
        *,
        session_id: SessionId,
        lane_id: LaneId,
        operation_id: OperationId,
        commit: TransactionCommit,
        data: Mapping[str, Any],
    ) -> None:
        await self._emit_observe_only(
            AgentSessionEvent(
                kind=kind,
                session_id=session_id,
                lane_id=lane_id,
                operation_id=operation_id,
                commit_sequence=commit.commit_sequence,
                data=data,
            )
        )

    def _ephemeral_sink(self, view: OperationView) -> EventSink:
        async def emit(event: AgentSessionEvent) -> None:
            if not event.ephemeral or event.commit_sequence is not None:
                raise ValueError("effect streams may publish only ephemeral events")
            await self._emit_observe_only(event)

        return emit

    async def _emit_observe_only(self, event: AgentSessionEvent) -> None:
        if self._event_sink is None:
            return
        try:
            await self._event_sink(event)
        except Exception:
            logger.warning("Agent Session event sink failed", exc_info=True)


class _ClosingEffects:
    """The effects of a Runtime that only closes Operations.

    Closing settles every open Tool position without dispatching it and ends the
    Operation cancelled, so a closing Runtime never reaches any of these.
    """

    async def assemble_request(
        self, context: RuntimeContext, *, compaction_declined: bool = False
    ) -> NoReturn:
        raise AssertionError("closing an Operation assembles no provider request")

    async def call_provider(
        self,
        context: RuntimeContext,
        request: RequestSnapshot,
        attempt_id: AttemptId,
        emit_ephemeral: EventSink,
    ) -> NoReturn:
        raise AssertionError("closing an Operation calls no provider")

    async def execute_tool(
        self,
        context: RuntimeContext,
        item: ToolBatchItem,
        arguments: Mapping[str, Any],
        attempt_id: AttemptId,
        emit_ephemeral: EventSink,
        in_source_order: SourceOrder,
    ) -> NoReturn:
        raise AssertionError("closing an Operation dispatches no Tool")

    async def compact(self, context: RuntimeContext, attempt: int) -> NoReturn:
        raise AssertionError("closing an Operation compacts nothing")


async def close_operation(
    repository: AgentSessionRepository[Any],
    *,
    fencing_epoch: int,
    holder: str,
    session_id: SessionId,
    operation_id: OperationId,
) -> OperationView:
    """Close, for ``holder``, an Operation whose own holder can no longer finish it.

    The Host decides that the Operation's holder is gone; this is the same typed close
    a requested cancellation takes. Every open Tool position settles as interrupted or
    of unknown outcome, nothing is dispatched, the Operation ends cancelled, and its
    Lane is released.
    """
    runtime = AgentSessionRuntime(
        repository=repository,
        effects=_ClosingEffects(),
        tools=(),
        fencing_epoch=fencing_epoch,
        holder=holder,
    )
    return await runtime.close(session_id=session_id, operation_id=operation_id)


def _now() -> datetime:
    return datetime.now(UTC)


def _contract_changed_result(item: ToolBatchItem) -> ToolResultEntry:
    return ToolResultEntry.text(
        tool_name=item.tool_name,
        call_id=item.call_id,
        outcome="tool_contract_changed",
        text=_CONTRACT_CHANGED.format(name=item.tool_name),
    )


def _settlement_facts(
    item: ToolBatchItem,
    result: ToolResultEntry,
    duration_ms: int | None,
) -> dict[str, Any]:
    """The one place that decides what a Tool settlement publishes.

    Call identity belongs here because a settlement is the only event that says
    a call finished: without it a reader can only guess which row to close. The
    durable contract keeps these events metadata-only, so no Tool output,
    arguments, or stdout ever joins them; the exceptions are the metadata bool
    ``observed_truncated``, read from the result's ``details`` before the durable entry strips
    them, and the result's own bounded ``facts`` -- structure a step card shows, never result text.
    """
    facts: dict[str, Any] = {
        "tool_name": item.tool_name,
        "call_id": item.call_id,
        "source_index": item.source_index,
        "outcome": result.outcome,
    }
    if duration_ms is not None:
        facts["duration_ms"] = max(0, int(duration_ms))
    if isinstance(result.details, Mapping) and result.details.get(OBSERVED_TRUNCATED_DETAIL):
        facts[OBSERVED_TRUNCATED_DETAIL] = True
    if isinstance(result.facts, Mapping) and result.facts:
        # Already bounded by ``bounded_tool_facts`` where the Tool reported them, so the event
        # carries the same structure the entry keeps rather than a second, weak copy of it.
        facts["facts"] = dict(result.facts)
    return facts


def _digest(value: Any) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


#: Exceptions no Tool raises to tell the model something: each is a defect in the platform's own
#: code (a bad index, key, type or attribute, a broken invariant). Their text describes the code,
#: not the call, so the model is told what such a failure means instead of reading it.
_PLATFORM_DEFECTS: tuple[type[BaseException], ...] = (
    LookupError,
    TypeError,
    AttributeError,
    NameError,
    AssertionError,
    ArithmeticError,
    RecursionError,
)


def _tool_failure_text(tool_name: str, exc: Exception) -> str:
    """What the model reads for a Tool that raised.

    A failure a Tool raises on purpose (a refused page, a bad path, an HTTP status) keeps its
    words, which name what to change. A platform defect does not: ``read`` once handed the model
    only ``no such group`` from an ``IndexError`` in the block detector, which it could not act on,
    so it re-issued the identical call for two hours.
    """
    if isinstance(exc, _PLATFORM_DEFECTS):
        return (
            f'Tool "{tool_name}" failed with an internal error in the platform '
            f"({type(exc).__name__}); it was not caused by your arguments, and re-issuing the "
            "same call fails the same way. Use another source or Tool, or continue without it."
        )
    return f'Tool "{tool_name}" failed: {exc}'


#: What a call is told when the Tool's contract is no longer the one the Run was accepted with: the
#: Run holds the contract it began with, and a turn started afterwards has the new one.
_CONTRACT_CHANGED = (
    'Tool "{name}" contract changed; call was not executed. This Run is pinned to the earlier '
    "contract, and the next turn starts with the new one."
)
#: Maximum delay in seconds for one retryable provider backoff sleep.
_MAX_RETRY_BACKOFF_SECONDS = 30.0


def unpinned_call_message(name: str) -> str:
    """What a call is told when the Run's Plan does not hold the Tool."""
    return f'Tool "{name}" is not allowed by the accepted Plan.'


def admitted_arguments(
    call: ToolCall, input_model: type[BaseModel], *, defined: frozenset[str] | None
) -> BaseModel | str:
    """The arguments a call to a pinned Tool is made with, or what it is told of why it is not made.

    ``defined`` names the Tools whose definitions the request the model answered held, in a Run
    that loads tools, and is ``None`` in any other. It is judged ahead of the arguments: ones
    guessed from a name can be valid and still wrong.
    """
    if defined is not None and call.name not in defined:
        return undefined_call_message(call.name)
    if call.argument_error:
        return f'Arguments for Tool "{call.name}" are invalid: {call.argument_error}'
    try:
        return input_model.model_validate(call.arguments)
    except ValidationError as exc:
        return f'Arguments for Tool "{call.name}" are invalid: {exc}'


def undefined_call_message(name: str) -> str:
    """What a call is told when the request the model answered did not hold the Tool's definition."""
    return (
        f'Tool "{name}" was not called: its definition was not in front of you. Load it with '
        f"{LOAD_TOOLS} if you have not, read what it takes, then call it."
    )


def _retry_backoff_seconds(
    *,
    attempt: int,
    base_seconds: float,
    retry_after_seconds: float | None,
) -> float:
    """Bounded exponential backoff with jitter, honoring provider Retry-After when given."""
    if base_seconds <= 0 and retry_after_seconds is None:
        return 0.0
    if retry_after_seconds is not None and retry_after_seconds > 0:
        return min(_MAX_RETRY_BACKOFF_SECONDS, retry_after_seconds)
    exponential = min(_MAX_RETRY_BACKOFF_SECONDS, base_seconds * (2 ** max(0, attempt - 1)))
    return round(exponential * secrets.SystemRandom().uniform(0.8, 1.2), 3)


def _wrap_up_failure_detail(wrap_up: WrapUp, *, max_turns: int | None, reason: str) -> str:
    if wrap_up.cause == "repeated_call_loop":
        return f"{wrap_up.detail} The wrap-up turn {reason}."
    return f"Reached the {max_turns}-turn ceiling and the wrap-up turn {reason}."


def _wrap_up_batch(
    assistant_entry: AssistantMessageEntry,
    assistant: AssistantTurn,
    *,
    disposition: ToolCallDisposition,
    because: str,
) -> ToolBatchPlan:
    """Settle every requested call with a paired synthetic notice: the operation answers now."""
    items = tuple(
        ToolBatchItem(
            source_index=index,
            call_id=call.id,
            tool_name=call.name,
            disposition=disposition,
            result_entry_id=EntryId.new(),
            synthetic_message=(
                f'Tool "{call.name}" was not executed because {because} No further tool calls '
                "will execute; immediately synthesize and return your complete final answer using "
                "the evidence already gathered."
            ),
        )
        for index, call in enumerate(assistant.tool_calls)
    )
    return ToolBatchPlan(assistant_entry.entry_id, items)


def label_unsealed(text: str, labels: Sequence[str]) -> str:
    """Prefix the answer with each label it does not already open with; the body is never rewritten.

    The label is the declaring Skill's own text, so a model that already opened the answer with it
    (bold, heading or quote markup aside) is left alone and a second pass over a revised answer adds
    nothing. Only the answer's opening lines count, one per label: the same words further down are
    prose, not the label. An empty answer stays empty, so the empty-answer guard still sees it.
    """
    if not text.strip():
        return text
    opening = [line.lstrip("#*> \t") for line in text.splitlines() if line.strip()][: len(labels)]
    missing = [label for label in labels if not any(line.startswith(label) for line in opening)]
    return "".join(f"**{label}**\n\n" for label in missing) + text


def _latest_input_is_child_notification(view: OperationView) -> bool:
    """Whether the current turn answers a Child result rather than the owner's request."""
    graph = view.context.snapshot.graph
    if graph is None:
        return False
    for item in reversed(graph.ancestry()):
        if isinstance(item, UserMessageEntry):
            return item.origin == "child_notification"
    return False


def _duplicates(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    repeated: set[str] = set()
    for value in values:
        if value in seen:
            repeated.add(value)
        seen.add(value)
    return sorted(repeated)


def _register(snapshot: AgentSessionSnapshot, ref: RegisterRef) -> RegisterRecord | None:
    return next((record for record in snapshot.registers if record.ref == ref), None)


def _require_register(snapshot: AgentSessionSnapshot, ref: RegisterRef) -> RegisterRecord:
    record = _register(snapshot, ref)
    if record is None:
        raise OperationNotFoundError(f"missing register {ref.kind}:{ref.key}")
    return record


def _state_record(snapshot: AgentSessionSnapshot, operation_id: OperationId) -> RegisterRecord:
    return _require_register(snapshot, RegisterRef("operation_state", operation_id.value))


def _lane_head(snapshot: AgentSessionSnapshot, lane_id: LaneId) -> LaneHead:
    value = _require_register(snapshot, LaneHead(lane_id, None).ref).value
    if not isinstance(value, LaneHead):
        raise TypeError("Lane Head register has the wrong value type")
    return value


def _turn_count(state: RunOperationState) -> int:
    if isinstance(state, ProviderRequestPending):
        return state.turn_number - 1
    if isinstance(state, (ToolBatchReady, ToolEffectPending, WaitingForHuman)):
        return state.turn_number
    return int(getattr(state, "turn_count", 0))


__all__ = [
    "AcceptedOperation",
    "AgentOperationCancelled",
    "AgentRuntimeEffects",
    "AgentSessionEvent",
    "AgentSessionEventKind",
    "AgentSessionRuntime",
    "AgentSessionRuntimeError",
    "AgentSessionSnapshotSeed",
    "AssembledRequest",
    "CompactionRequired",
    "CompactionResult",
    "CompletionGate",
    "CompletionGateDecision",
    "EventSink",
    "FollowUpCommand",
    "OperationConflictError",
    "OperationEffectFailed",
    "OperationIdempotencyConflict",
    "OperationNotFoundError",
    "OperationView",
    "ProviderAttemptFailed",
    "ProviderContextOverflow",
    "RuntimeContext",
    "RuntimeControl",
    "RuntimeControlPort",
    "SessionLeaseLostError",
    "SteerCommand",
    "ToolEffectResult",
    "ToolWaitRequested",
    "admitted_arguments",
    "close_operation",
    "undefined_call_message",
    "unpinned_call_message",
]
