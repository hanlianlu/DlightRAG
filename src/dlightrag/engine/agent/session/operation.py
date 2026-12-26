# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Total durable state for one Agent operation.

The operation register is the Runtime program counter.  Every variant contains
all data needed by the pure interpreter for its next decision; no absent Entry
or nullable phase field is interpreted as state.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from dlightrag.engine.agent.session.effects import ReplayPolicy, canonical_json
from dlightrag.engine.agent.session.ids import AttemptId, EntryId, IntentId, LaneId, OperationId

if TYPE_CHECKING:
    from dlightrag.engine.agent.session.plan import AgentRunPlan

type CompactionCause = Literal["trigger", "provider_context_overflow", "empty_output"]
type WrapUpCause = Literal["turn_budget_exhausted", "repeated_call_loop"]
type HumanWaitKind = Literal["ask_user", "browser_takeover"]

ToolCallDisposition = Literal[
    "executable",
    "unknown_tool",
    "invalid_arguments",
    "plan_denied",
    "truncated_call",
    "contract_changed",
    "repeated_call",
    "turn_budget_reached",
]
TerminalFailureKind = Literal[
    "provider_unavailable",
    "provider_invalid",
    "plan_unavailable",
    "model_connection_revoked",
    #: The Host found the request over the model's input limit (or a resource over its budget)
    #: before sending it: its detail is the public message the Host states of that.
    "context_overflow",
    #: The provider refused a request as over its context window and no compaction can shorten
    #: it: there is nothing earlier left to summarize, so asking again would ask the same thing.
    "provider_context_overflow",
    #: Every attempt to compact failed; the detail is each attempt's reason, for the operator.
    "compaction_failed",
    "runtime_fault",
    "payload_unrepresentable",
    #: The provider ended a turn at its output limit with no text and no call, and no compaction
    #: can make room: asking again would end the same way.
    "output_truncated",
    "repeated_call_loop",
    #: A write named an identity the store already holds with other content. The transaction
    #: rolled back whole, so the Session is consistent and only this Operation ends.
    "evidence_conflict",
    #: A bounded Child Session reached its turn ceiling while still requesting more tools.
    "turn_budget_exhausted",
]


@dataclass(frozen=True, slots=True)
class WrapUp:
    """Why an operation is made to answer with its tools off: the turn ceiling or the loop guard.

    While the operation runs it forces the next model call (``tool_choice="none"``); on the
    states that end it, it records that the answer did not end by the model's own choice.
    """

    cause: WrapUpCause
    #: What the loop guard saw; the turn ceiling needs no detail.
    detail: str = ""


@dataclass(frozen=True, slots=True)
class OperationMeta:
    """Immutable accepted identity and Plan pin for one operation."""

    operation_id: OperationId
    lane_id: LaneId
    idempotency_key: str
    acceptance_digest: str
    plan_json: str
    plan_digest: str
    _plan_cache: Any = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.idempotency_key:
            raise ValueError("Operation idempotency key cannot be empty")
        if len(self.acceptance_digest) != 64 or len(self.plan_digest) != 64:
            raise ValueError("Operation Meta digests must be SHA-256")

    @property
    def plan(self) -> AgentRunPlan:
        """Lazily decode and memoize the pinned :class:`AgentRunPlan` for this Operation."""
        cached = self._plan_cache
        if cached is None:
            from dlightrag.engine.agent.session.plan import AgentRunPlan

            payload = json.loads(self.plan_json)
            if not isinstance(payload, dict):
                raise ValueError("canonical Plan is not an object")
            cached = AgentRunPlan.from_payload(payload)
            object.__setattr__(self, "_plan_cache", cached)
        return cached

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id.value,
            "lane_id": self.lane_id.value,
            "idempotency_key": self.idempotency_key,
            "acceptance_digest": self.acceptance_digest,
            "plan_json": self.plan_json,
            "plan_digest": self.plan_digest,
        }


@dataclass(frozen=True, slots=True)
class AcceptedSteer:
    """One accepted correction waiting for the next stable checkpoint."""

    control_id: str
    content_json: str

    def __post_init__(self) -> None:
        if not self.control_id or not self.content_json:
            raise ValueError("accepted Steer requires identity and content")

    @classmethod
    def from_content(cls, control_id: str, content: Any) -> AcceptedSteer:
        return cls(control_id=control_id, content_json=canonical_json(content))

    @property
    def content(self) -> Any:
        import json

        return json.loads(self.content_json)

    def canonical_payload(self) -> dict[str, Any]:
        return {"control_id": self.control_id, "content": self.content}


@dataclass(frozen=True, slots=True)
class ToolBatchItem:
    """One provider source position with reserved durable identities.

    ``read_only`` is the pinned contract fact that lets an executable call run
    beside its read-only neighbours; every other call runs alone.
    """

    source_index: int
    call_id: str
    tool_name: str
    disposition: ToolCallDisposition
    result_entry_id: EntryId
    intent_id: IntentId | None = None
    replay_policy: ReplayPolicy = "never"
    contract_version: int = 1
    input_schema_digest: str = ""
    effective_input_digest: str = ""
    synthetic_message: str = ""
    read_only: bool = False

    def __post_init__(self) -> None:
        if self.source_index < 0:
            raise ValueError("Tool Batch source index cannot be negative")
        if not self.call_id or not self.tool_name:
            raise ValueError("Tool Batch item requires call and Tool identity")
        executable = self.disposition == "executable"
        if executable != (self.intent_id is not None):
            raise ValueError("only executable Tool Batch items carry an IntentId")
        if executable:
            if self.contract_version < 1:
                raise ValueError("Tool contract version must be positive")
            if len(self.input_schema_digest) != 64 or len(self.effective_input_digest) != 64:
                raise ValueError("executable Tool Batch item digests must be SHA-256")
        elif not self.synthetic_message:
            raise ValueError("non-executable Tool Batch item requires a synthetic result")
        elif self.read_only:
            raise ValueError("only an executable Tool Batch item can be read-only")

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "source_index": self.source_index,
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "disposition": self.disposition,
            "result_entry_id": self.result_entry_id.value,
            "intent_id": self.intent_id.value if self.intent_id is not None else None,
            "replay_policy": self.replay_policy,
            "contract_version": self.contract_version,
            "input_schema_digest": self.input_schema_digest,
            "effective_input_digest": self.effective_input_digest,
            "synthetic_message": self.synthetic_message,
            "read_only": self.read_only,
        }


@dataclass(frozen=True, slots=True)
class ToolBatchPlan:
    """Complete ordered plan for every call in one Assistant response."""

    assistant_entry_id: EntryId
    items: tuple[ToolBatchItem, ...]

    def __post_init__(self) -> None:
        if tuple(item.source_index for item in self.items) != tuple(range(len(self.items))):
            raise ValueError("Tool Batch Plan must cover contiguous provider source positions")
        call_ids = [item.call_id for item in self.items]
        if len(call_ids) != len(set(call_ids)):
            raise ValueError("Tool Batch Plan call identities must be unique")
        result_ids = [item.result_entry_id for item in self.items]
        if len(result_ids) != len(set(result_ids)):
            raise ValueError("Tool Batch Plan result identities must be unique")

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "assistant_entry_id": self.assistant_entry_id.value,
            "items": [item.canonical_payload() for item in self.items],
        }


@dataclass(frozen=True, slots=True)
class ReadyForProvider:
    operation_id: OperationId
    turn_count: int = 0
    provider_attempts: int = 0
    steers: tuple[AcceptedSteer, ...] = ()
    #: True when this turn's compaction request was declined because the projection
    #: could not advance. The Runtime then asks for the request itself instead of
    #: asking the same effect for the same compaction again, which would spin without
    #: a provider call; a later turn may compact again, because a new exchange can
    #: give the projection something to cover.
    compaction_declined: bool = False
    wrap_up: WrapUp | None = None
    state_type: Literal["ready_for_provider"] = "ready_for_provider"


@dataclass(frozen=True, slots=True)
class ProviderRequestPending:
    operation_id: OperationId
    turn_number: int
    provider_attempts: int
    attempt_ids: tuple[AttemptId, ...] = ()
    steers: tuple[AcceptedSteer, ...] = ()
    wrap_up: WrapUp | None = None
    state_type: Literal["provider_request_pending"] = "provider_request_pending"

    def __post_init__(self) -> None:
        if self.provider_attempts != len(self.attempt_ids):
            raise ValueError("provider attempt count and identities must match")


@dataclass(frozen=True, slots=True)
class ToolBatchReady:
    operation_id: OperationId
    turn_number: int
    batch: ToolBatchPlan
    next_source_index: int = 0
    steers: tuple[AcceptedSteer, ...] = ()
    wrap_up: WrapUp | None = None
    state_type: Literal["tool_batch_ready"] = "tool_batch_ready"

    def __post_init__(self) -> None:
        if not 0 <= self.next_source_index <= len(self.batch.items):
            raise ValueError("Tool Batch cursor is outside its complete Plan")


@dataclass(frozen=True, slots=True)
class ToolEffectPending:
    """Calls whose intents are durable and whose results have not settled.

    The call at ``source_index`` is pending under ``attempt_id``. Read-only calls
    running beside it are pending at the positions that follow it, one attempt each
    in ``concurrent_attempt_ids``. Results settle in source order, so every earlier
    position is settled and the first pending call is always this one.
    """

    operation_id: OperationId
    turn_number: int
    batch: ToolBatchPlan
    source_index: int
    attempt_id: AttemptId
    steers: tuple[AcceptedSteer, ...] = ()
    concurrent_attempt_ids: tuple[AttemptId, ...] = ()
    state_type: Literal["tool_effect_pending"] = "tool_effect_pending"

    def __post_init__(self) -> None:
        if not 0 <= self.source_index < len(self.batch.items):
            raise ValueError("pending Tool source position is outside its Plan")
        if self.batch.items[self.source_index].disposition != "executable":
            raise ValueError("only an executable Tool item may be pending")
        if self.concurrent_attempt_ids:
            _require_concurrent(self.batch, self.source_index, self.concurrent_attempt_ids)


@dataclass(frozen=True, slots=True)
class WaitingForHuman:
    """One executable Tool call paused awaiting owner input or browser hand-back (ADR 0136).

    The call at ``source_index`` inside ``batch`` remains unsettled while awaiting a
    response keyed by ``wait_id`` before ``expires_at``. Because ``ask_user`` and
    ``browser`` execute sequentially (``read_only=False``), at most one human wait can
    be active per Operation.
    """

    operation_id: OperationId
    turn_number: int
    batch: ToolBatchPlan
    source_index: int
    wait_id: str
    wait_kind: HumanWaitKind
    prompt_payload: Mapping[str, Any]
    expires_at: datetime
    attempt_id: AttemptId | None = None
    steers: tuple[AcceptedSteer, ...] = ()
    state_type: Literal["waiting_for_human"] = "waiting_for_human"

    def __post_init__(self) -> None:
        if not 0 <= self.source_index < len(self.batch.items):
            raise ValueError("waiting Tool source position is outside its Plan")
        if self.batch.items[self.source_index].disposition != "executable":
            raise ValueError("only an executable Tool item may wait for human input")
        if not self.wait_id.strip():
            raise ValueError("WaitingForHuman wait_id cannot be empty")
        if self.wait_kind not in {"ask_user", "browser_takeover"}:
            raise ValueError(f"unknown WaitingForHuman wait_kind: {self.wait_kind}")
        if self.expires_at.tzinfo is None or self.expires_at.utcoffset() is None:
            raise ValueError("WaitingForHuman expires_at must be timezone-aware")
        object.__setattr__(self, "prompt_payload", dict(self.prompt_payload))


@dataclass(frozen=True, slots=True)
class CompactionPending:
    operation_id: OperationId
    turn_count: int
    attempt: int
    max_attempts: int
    steers: tuple[AcceptedSteer, ...] = ()
    #: Why this compaction is asked for. The trigger asks of a history that has grown; where it
    #: cannot advance, the Run goes on as it is. The provider asks when it refused the request as
    #: over its context window, and when it ended a turn at its output limit before any text or
    #: call: there the same request would fail the same way, so a compaction that cannot advance
    #: ends the Operation instead of sending it again.
    cause: CompactionCause = "trigger"
    wrap_up: WrapUp | None = None
    state_type: Literal["compaction_pending"] = "compaction_pending"

    def __post_init__(self) -> None:
        if self.attempt < 0 or self.max_attempts < 1 or self.attempt > self.max_attempts:
            raise ValueError("Compaction attempt is outside its bounded policy")


@dataclass(frozen=True, slots=True)
class CompletionReady:
    """A terminal-looking provider response awaiting checkpoint controls."""

    operation_id: OperationId
    turn_count: int
    assistant_entry_id: EntryId
    steers: tuple[AcceptedSteer, ...] = ()
    wrap_up: WrapUp | None = None
    state_type: Literal["completion_ready"] = "completion_ready"


@dataclass(frozen=True, slots=True)
class Cancelling:
    """A requested cancellation closing the rest of its Tool Batch in source order.

    A call that was pending when the request arrived may have run, so it closes as
    an unknown outcome under its attempt: the call at ``uncertain_source_index``,
    then the read-only calls that were running beside it, one attempt each in
    ``concurrent_attempt_ids``. Every other open position closes as interrupted.
    """

    operation_id: OperationId
    turn_count: int
    batch: ToolBatchPlan | None = None
    next_source_index: int = 0
    uncertain_source_index: int | None = None
    uncertain_attempt_id: AttemptId | None = None
    concurrent_attempt_ids: tuple[AttemptId, ...] = ()
    state_type: Literal["cancelling"] = "cancelling"

    def __post_init__(self) -> None:
        if not self.concurrent_attempt_ids:
            return
        if (
            self.batch is None
            or self.uncertain_attempt_id is None
            or self.uncertain_source_index != self.next_source_index
        ):
            raise ValueError("concurrent uncertain Tool calls follow the next open position")
        _require_concurrent(self.batch, self.next_source_index, self.concurrent_attempt_ids)


def _require_concurrent(
    batch: ToolBatchPlan, source_index: int, concurrent: tuple[AttemptId, ...]
) -> None:
    """Calls may be pending together only as adjacent executable read-only items."""
    items = batch.items[source_index : source_index + 1 + len(concurrent)]
    if len(items) != 1 + len(concurrent):
        raise ValueError("concurrent Tool source positions are outside their Plan")
    if not all(item.disposition == "executable" and item.read_only for item in items):
        raise ValueError("only read-only Tool items may be pending together")


@dataclass(frozen=True, slots=True)
class OperationCompleted:
    operation_id: OperationId
    turn_count: int
    assistant_entry_id: EntryId
    wrap_up: WrapUp | None = None
    state_type: Literal["completed"] = "completed"


@dataclass(frozen=True, slots=True)
class OperationCancelled:
    operation_id: OperationId
    turn_count: int
    state_type: Literal["cancelled"] = "cancelled"


@dataclass(frozen=True, slots=True)
class OperationFailed:
    operation_id: OperationId
    turn_count: int
    kind: TerminalFailureKind
    detail: str
    provider_attempt_ids: tuple[AttemptId, ...] = ()
    state_type: Literal["failed"] = "failed"


type RunOperationState = (
    ReadyForProvider
    | ProviderRequestPending
    | ToolBatchReady
    | ToolEffectPending
    | WaitingForHuman
    | CompactionPending
    | CompletionReady
    | Cancelling
    | OperationCompleted
    | OperationCancelled
    | OperationFailed
)


def next_state_after_human_wait(state: WaitingForHuman) -> ReadyForProvider | ToolBatchReady:
    """Return the exact state that follows settling ``state``'s waiting Tool call."""
    if state.source_index + 1 == len(state.batch.items):
        return ReadyForProvider(
            state.operation_id,
            turn_count=state.turn_number,
            steers=state.steers,
        )
    return ToolBatchReady(
        state.operation_id,
        turn_number=state.turn_number,
        batch=state.batch,
        next_source_index=state.source_index + 1,
        steers=state.steers,
    )


def format_human_wait_reply(
    *,
    action: Literal["reply", "hand_back"],
    selected_option: str | None = None,
    text: str | None = None,
    observation_text: str | None = None,
) -> str:
    """Render one owner human-wait response into deterministic model-visible tool output."""
    if action == "hand_back":
        note = (text or "").strip()
        base = (observation_text or "").strip() or (
            "The user handed browser control back to the agent. Inspect the current page before acting."
        )
        return f"{base}\nUser note: {note}" if note else base
    option = (selected_option or "").strip()
    free_text = (text or "").strip()
    if option and free_text:
        return f"User selected: {option}\nUser note: {free_text}"
    if option:
        return f"User selected: {option}"
    return f"User replied: {free_text}"


def human_wait_timeout_text(state: WaitingForHuman) -> str:
    """Deterministic tool-result message when a ``WaitingForHuman`` deadline expires."""
    deadline = state.expires_at.astimezone(UTC).isoformat()
    if state.wait_kind == "browser_takeover":
        return (
            f"Browser takeover wait ({state.wait_id}) timed out at {deadline} without hand-back. "
            "Snapshot the current page or inform the user what remains blocked."
        )
    return (
        f"The user did not respond to ask_user ({state.wait_id}) before the deadline ({deadline}). "
        "Proceed with reasonable defaults where safe, or explain clearly what remains blocked."
    )


def operation_state_payload(state: RunOperationState) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "state_type": state.state_type,
        "operation_id": state.operation_id.value,
        "turn_count": getattr(state, "turn_count", 0),
    }
    if isinstance(state, ReadyForProvider):
        payload.update(
            provider_attempts=state.provider_attempts,
            steers=[item.canonical_payload() for item in state.steers],
        )
        if state.compaction_declined:
            payload["compaction_declined"] = True
        _encode_wrap_up(payload, state.wrap_up)
    elif isinstance(state, ProviderRequestPending):
        payload.update(
            turn_number=state.turn_number,
            provider_attempts=state.provider_attempts,
            attempt_ids=[attempt.value for attempt in state.attempt_ids],
            steers=[item.canonical_payload() for item in state.steers],
        )
        _encode_wrap_up(payload, state.wrap_up)
    elif isinstance(state, ToolBatchReady):
        payload.update(
            turn_number=state.turn_number,
            batch=state.batch.canonical_payload(),
            next_source_index=state.next_source_index,
            steers=[item.canonical_payload() for item in state.steers],
        )
        _encode_wrap_up(payload, state.wrap_up)
    elif isinstance(state, ToolEffectPending):
        payload.update(
            turn_number=state.turn_number,
            batch=state.batch.canonical_payload(),
            source_index=state.source_index,
            attempt_id=state.attempt_id.value,
            concurrent_attempt_ids=[attempt.value for attempt in state.concurrent_attempt_ids],
            steers=[item.canonical_payload() for item in state.steers],
        )
    elif isinstance(state, WaitingForHuman):
        payload.update(
            turn_number=state.turn_number,
            batch=state.batch.canonical_payload(),
            source_index=state.source_index,
            wait_id=state.wait_id,
            wait_kind=state.wait_kind,
            prompt_payload=dict(state.prompt_payload),
            expires_at=state.expires_at.astimezone(UTC).isoformat(),
            attempt_id=(state.attempt_id.value if state.attempt_id is not None else None),
            steers=[item.canonical_payload() for item in state.steers],
        )
    elif isinstance(state, CompactionPending):
        payload.update(
            attempt=state.attempt,
            max_attempts=state.max_attempts,
            steers=[item.canonical_payload() for item in state.steers],
        )
        if state.cause != "trigger":
            payload["cause"] = state.cause
        _encode_wrap_up(payload, state.wrap_up)
    elif isinstance(state, CompletionReady):
        payload.update(
            assistant_entry_id=state.assistant_entry_id.value,
            steers=[item.canonical_payload() for item in state.steers],
        )
        _encode_wrap_up(payload, state.wrap_up)
    elif isinstance(state, Cancelling):
        payload.update(
            batch=state.batch.canonical_payload() if state.batch is not None else None,
            next_source_index=state.next_source_index,
            uncertain_source_index=state.uncertain_source_index,
            uncertain_attempt_id=(
                state.uncertain_attempt_id.value if state.uncertain_attempt_id is not None else None
            ),
            concurrent_attempt_ids=[attempt.value for attempt in state.concurrent_attempt_ids],
        )
    elif isinstance(state, OperationCompleted):
        payload["assistant_entry_id"] = state.assistant_entry_id.value
        _encode_wrap_up(payload, state.wrap_up)
    elif isinstance(state, OperationFailed):
        payload.update(
            kind=state.kind,
            detail=state.detail,
            provider_attempt_ids=[attempt.value for attempt in state.provider_attempt_ids],
        )
    return payload


def _attempts(payload: dict[str, Any], key: str) -> tuple[AttemptId, ...]:
    return tuple(AttemptId(str(attempt_id)) for attempt_id in payload.get(key) or ())


def _steers(payload: dict[str, Any]) -> tuple[AcceptedSteer, ...]:
    return tuple(
        AcceptedSteer.from_content(str(item["control_id"]), item["content"])
        for item in payload.get("steers") or ()
    )


def _batch(payload: dict[str, Any]) -> ToolBatchPlan:
    return ToolBatchPlan(
        assistant_entry_id=EntryId(str(payload["assistant_entry_id"])),
        items=tuple(
            ToolBatchItem(
                source_index=int(item["source_index"]),
                call_id=str(item["call_id"]),
                tool_name=str(item["tool_name"]),
                disposition=item["disposition"],
                result_entry_id=EntryId(str(item["result_entry_id"])),
                intent_id=(IntentId(str(item["intent_id"])) if item.get("intent_id") else None),
                replay_policy=item.get("replay_policy", "never"),
                contract_version=int(item.get("contract_version") or 1),
                input_schema_digest=str(item.get("input_schema_digest") or ""),
                effective_input_digest=str(item.get("effective_input_digest") or ""),
                synthetic_message=str(item.get("synthetic_message") or ""),
                read_only=bool(item.get("read_only", False)),
            )
            for item in payload.get("items") or ()
        ),
    )


def _encode_wrap_up(payload: dict[str, Any], wrap_up: WrapUp | None) -> None:
    if wrap_up is None:
        return
    payload["wrap_up"] = True
    if wrap_up.cause != "turn_budget_exhausted":
        payload["wrap_up_cause"] = wrap_up.cause
    if wrap_up.detail:
        payload["wrap_up_detail"] = wrap_up.detail


def _wrap_up(payload: dict[str, Any]) -> WrapUp | None:
    if not payload.get("wrap_up"):
        return None
    cause: WrapUpCause = (
        "repeated_call_loop"
        if payload.get("wrap_up_cause") == "repeated_call_loop"
        else "turn_budget_exhausted"
    )
    return WrapUp(cause, str(payload.get("wrap_up_detail") or ""))


def _compaction_cause(value: object) -> CompactionCause:
    if value == "provider_context_overflow":
        return "provider_context_overflow"
    if value == "empty_output":
        return "empty_output"
    return "trigger"


def decode_operation_state(payload: dict[str, Any]) -> RunOperationState:
    kind = str(payload["state_type"])
    operation_id = OperationId(str(payload["operation_id"]))
    turn_count = int(payload.get("turn_count") or 0)
    if kind == "ready_for_provider":
        return ReadyForProvider(
            operation_id,
            turn_count=turn_count,
            provider_attempts=int(payload.get("provider_attempts") or 0),
            steers=_steers(payload),
            compaction_declined=bool(payload.get("compaction_declined", False)),
            wrap_up=_wrap_up(payload),
        )
    if kind == "provider_request_pending":
        return ProviderRequestPending(
            operation_id,
            turn_number=int(payload["turn_number"]),
            provider_attempts=int(payload.get("provider_attempts") or 0),
            attempt_ids=tuple(
                AttemptId(str(attempt_id)) for attempt_id in payload.get("attempt_ids") or ()
            ),
            steers=_steers(payload),
            wrap_up=_wrap_up(payload),
        )
    if kind == "tool_batch_ready":
        return ToolBatchReady(
            operation_id,
            turn_number=int(payload["turn_number"]),
            batch=_batch(dict(payload["batch"])),
            next_source_index=int(payload.get("next_source_index") or 0),
            steers=_steers(payload),
            wrap_up=_wrap_up(payload),
        )
    if kind == "tool_effect_pending":
        return ToolEffectPending(
            operation_id,
            turn_number=int(payload["turn_number"]),
            batch=_batch(dict(payload["batch"])),
            source_index=int(payload["source_index"]),
            attempt_id=AttemptId(str(payload["attempt_id"])),
            steers=_steers(payload),
            concurrent_attempt_ids=_attempts(payload, "concurrent_attempt_ids"),
        )
    if kind == "waiting_for_human":
        raw_expires = payload.get("expires_at")
        if not isinstance(raw_expires, str) or not raw_expires:
            raise ValueError("WaitingForHuman requires an ISO-8601 expires_at timestamp")
        parsed_expires = datetime.fromisoformat(raw_expires)
        if parsed_expires.tzinfo is None:
            parsed_expires = parsed_expires.replace(tzinfo=UTC)
        raw_prompt = payload.get("prompt_payload")
        prompt_payload = dict(raw_prompt) if isinstance(raw_prompt, Mapping) else {}
        raw_wait_kind = str(payload["wait_kind"])
        if raw_wait_kind not in {"ask_user", "browser_takeover"}:
            raise ValueError(f"unknown WaitingForHuman wait_kind: {raw_wait_kind}")
        return WaitingForHuman(
            operation_id,
            turn_number=int(payload["turn_number"]),
            batch=_batch(dict(payload["batch"])),
            source_index=int(payload["source_index"]),
            wait_id=str(payload["wait_id"]),
            wait_kind=raw_wait_kind,  # type: ignore[arg-type]
            prompt_payload=prompt_payload,
            expires_at=parsed_expires,
            attempt_id=(
                AttemptId(str(payload["attempt_id"])) if payload.get("attempt_id") else None
            ),
            steers=_steers(payload),
        )
    if kind == "compaction_pending":
        return CompactionPending(
            operation_id,
            turn_count=turn_count,
            attempt=int(payload["attempt"]),
            max_attempts=int(payload["max_attempts"]),
            steers=_steers(payload),
            cause=_compaction_cause(payload.get("cause")),
            wrap_up=_wrap_up(payload),
        )
    if kind == "completion_ready":
        return CompletionReady(
            operation_id,
            turn_count=turn_count,
            assistant_entry_id=EntryId(str(payload["assistant_entry_id"])),
            steers=_steers(payload),
            wrap_up=_wrap_up(payload),
        )
    if kind == "cancelling":
        raw_batch = payload.get("batch")
        return Cancelling(
            operation_id,
            turn_count=turn_count,
            batch=_batch(dict(raw_batch)) if isinstance(raw_batch, dict) else None,
            next_source_index=int(payload.get("next_source_index") or 0),
            uncertain_source_index=(
                int(payload["uncertain_source_index"])
                if payload.get("uncertain_source_index") is not None
                else None
            ),
            uncertain_attempt_id=(
                AttemptId(str(payload["uncertain_attempt_id"]))
                if payload.get("uncertain_attempt_id")
                else None
            ),
            concurrent_attempt_ids=_attempts(payload, "concurrent_attempt_ids"),
        )
    if kind == "completed":
        return OperationCompleted(
            operation_id,
            turn_count=turn_count,
            assistant_entry_id=EntryId(str(payload["assistant_entry_id"])),
            wrap_up=_wrap_up(payload),
        )
    if kind == "cancelled":
        return OperationCancelled(operation_id, turn_count=turn_count)
    if kind == "failed":
        return OperationFailed(
            operation_id,
            turn_count=turn_count,
            kind=payload["kind"],
            detail=str(payload["detail"]),
            provider_attempt_ids=tuple(
                AttemptId(str(attempt_id))
                for attempt_id in payload.get("provider_attempt_ids") or ()
            ),
        )
    raise ValueError(f"unknown Agent Operation state type: {kind}")


__all__ = [
    "AcceptedSteer",
    "Cancelling",
    "CompactionPending",
    "CompletionReady",
    "HumanWaitKind",
    "OperationCancelled",
    "OperationCompleted",
    "OperationFailed",
    "OperationMeta",
    "ProviderRequestPending",
    "ReadyForProvider",
    "RunOperationState",
    "TerminalFailureKind",
    "ToolBatchItem",
    "ToolBatchPlan",
    "ToolBatchReady",
    "ToolCallDisposition",
    "ToolEffectPending",
    "WaitingForHuman",
    "WrapUp",
    "WrapUpCause",
    "decode_operation_state",
    "format_human_wait_reply",
    "human_wait_timeout_text",
    "next_state_after_human_wait",
    "operation_state_payload",
]
