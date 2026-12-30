# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Durable asynchronous child Agent tools owned by one parent Run.

Accepted child envelopes live in the roster before ``spawn_agent`` returns.
Process-local tasks only accelerate that durable work; parent reclaim rebuilds
running children from their stored envelope under the current contract.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dlightrag.engine.agent.run.attachment_replay import AttachmentOccurrence
from dlightrag.engine.agent.run.children.activity import render_child_activity
from dlightrag.engine.agent.run.children.persistence import ChildStore
from dlightrag.engine.agent.session.effects import canonical_json
from dlightrag.engine.agent.session.ids import EntryId, IntentId, SessionId
from dlightrag.engine.agent.session.runtime import (
    AgentOperationCancelled,
    OperationEffectFailed,
)
from dlightrag.engine.agent.tool_content import tool_content_message_fields
from dlightrag.engine.agent.tools.contracts import (
    AgentTool,
    ToolDeclaration,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.dependencies import TransientDependencyError
from dlightrag.engine.evidence.citations.syntax import parse_citations
from dlightrag.engine.evidence.ledger import ChildMerge, EvidenceDelta
from dlightrag.engine.runtime.coordinator import LeaseLostError, RunCancellationObserved

type ChildStatus = Literal["running", "succeeded", "failed", "cancelled"]
type ChildContextMode = Literal["isolated", "parent"]
type ChildModelRole = Literal["query", "extract", "keyword", "vlm", "default"]

logger = logging.getLogger(__name__)

#: How many children one ``spawn_agent`` call may start, and how many children a Run
#: runs at once unless ``answer.agent.child_concurrency`` says otherwise. The two agree
#: so that no child of one call waits unseen for a slot. The configured default repeats
#: this number: the configuration layer may not import the harness, and a test
#: holds the two together.
MAX_CHILDREN_PER_SPAWN = 16
DEFAULT_CHILD_CONCURRENCY = MAX_CHILDREN_PER_SPAWN
#: Safety-fuse turn ceiling for unbounded child Sessions (prevents non-repeating divergent
#: loops from stalling a ``wake="all"`` fan-out forever; normal research finishes naturally well
#: below this limit, and hitting any ceiling transitions into one tool-free wrap-up turn).
CHILD_SAFETY_MAX_TURNS = 200
MAX_CHILD_MAX_TURNS = CHILD_SAFETY_MAX_TURNS

#: How many ids a refusal for an unknown child or request lists before it counts the rest.
_LISTED_IDS = 16
#: Total character budget across child summaries in a multi-child notification/result batch.
#: Keeps a 16-child fan-out bounded while pointing to ``read_subagent`` for full detail.
_MAX_MANY_RESULT_SUMMARY_CHARS = 32_000
#: Minimum character share preserved for each individual child summary when truncating a batch.
_MIN_PER_CHILD_SUMMARY_CHARS = 1_000


#: Exceptions that abort the Child Operation rather than being turned into a failed ToolResult
#: by ``AgentSessionRuntime._run_effect``.
_ABORTING_WAIT_EXCEPTIONS = (
    asyncio.CancelledError,
    LeaseLostError,
    RunCancellationObserved,
    AgentOperationCancelled,
    TransientDependencyError,
    OperationEffectFailed,
)


class _ParentRunCancelled(asyncio.CancelledError):
    """A cooperative parent cancellation crossing the Tool execution seam."""


# No docstring: pydantic would send it to the model as the schema's description.
class ChildRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)

    title: str | None = Field(
        default=None,
        min_length=1,
        max_length=80,
        description=(
            "Short 2-6 word label shown in the trace tree to distinguish sibling children "
            "(e.g. '10-K Financials', 'Patent & LOE Audit')."
        ),
    )
    objective: str = Field(min_length=1, description="What the child must do and report back.")
    context: ChildContextMode = Field(
        default="isolated",
        description=(
            "isolated starts from the objective, plus the Run's resources and recalled memory; "
            "parent also receives your conversation and the evidence gathered so far."
        ),
    )
    model_role: ChildModelRole = Field(
        default="query",
        description="Which configured model runs this child; the roles are listed below.",
    )
    tools: tuple[str, ...] | None = Field(
        default=None,
        description=(
            "Restrict this child to these tools; omit for every tool a child may have. "
            "Names this Run does not offer are ignored."
        ),
    )
    max_turns: int | None = Field(
        default=None,
        ge=1,
        le=CHILD_SAFETY_MAX_TURNS,
        description=(
            "Optional turn cap for quick bounded probes. Omit for standard or deep research so "
            "the child finishes naturally."
        ),
    )


class SpawnAgentInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    children: tuple[ChildRequest, ...] = Field(
        min_length=1,
        max_length=MAX_CHILDREN_PER_SPAWN,
        description="Children to start together; their objectives must differ.",
    )
    wake: Literal["all", "each"] = Field(
        default="all",
        description=(
            "When you end your turn with children still running, the Run resumes you with "
            "their results: all once every child of this call has settled, each as children "
            "settle, with the new results and the children still running named. Use each only "
            "if you can act on partial results, and cancel children you no longer need."
        ),
    )

    @model_validator(mode="after")
    def _unique_objectives(self) -> SpawnAgentInput:
        if len({child.objective for child in self.children}) != len(self.children):
            raise ValueError("child objectives must be unique within one spawn call")
        return self


class ChildControlInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)

    child_session_id: str = Field(min_length=1, description="The child's id, from spawn_agent.")


class ChildMessageInput(ChildControlInput):
    content: str = Field(min_length=1, max_length=20_000)


class ReadSubagentInput(ChildControlInput):
    limit: int = Field(
        default=10, ge=1, le=30, description="How many of its newest messages to read."
    )
    after: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Read only what is newer than a message number you have seen: "
            "the oldest `limit` messages after it."
        ),
    )


class GuidanceReplyInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)

    request_id: str = Field(min_length=1, description="The request_id shown with the question.")
    content: str = Field(min_length=1, max_length=20_000)


class AskParentInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)

    question: str = Field(min_length=1, max_length=20_000)
    expires_after_seconds: int | None = Field(
        default=None,
        ge=1,
        le=86_400,
        description="Seconds to wait for the reply before the question expires; omit for the default.",
    )


@dataclass(frozen=True, slots=True)
class ChildContextSnapshot:
    """Bounded immutable parent context explicitly handed to one Child Session."""

    parent_session_id: SessionId
    parent_entry_id: EntryId
    depth: int
    messages_json: str
    evidence_state_json: str = "{}"
    attachment_occurrences: tuple[AttachmentOccurrence, ...] = ()

    def __post_init__(self) -> None:
        import json

        if self.depth < 0:
            raise ValueError("Child context depth cannot be negative")
        messages = json.loads(self.messages_json)
        if not isinstance(messages, list):
            raise ValueError("Child context messages must be an array")
        if not isinstance(json.loads(self.evidence_state_json), dict):
            raise ValueError("Child context evidence state must be an object")
        expected = [
            tool_content_message_fields((occurrence.attachment,))["attachments"][0]
            for occurrence in self.attachment_occurrences
        ]
        actual = [
            attachment for message in messages for attachment in message.get("attachments", [])
        ]
        if actual != expected or any(
            occurrence.attachment.data for occurrence in self.attachment_occurrences
        ):
            raise ValueError("Child tool attachments require exact byte-free occurrence pins")
        references = [item.reference_id for item in self.attachment_occurrences]
        if len(set(references)) != len(references):
            raise ValueError("duplicate Child attachment occurrence pin")

    @classmethod
    def from_values(
        cls,
        *,
        parent_session_id: SessionId,
        parent_entry_id: EntryId,
        depth: int,
        messages: list[dict[str, Any]],
        evidence_state: Mapping[str, Any] | None = None,
        attachment_occurrences: tuple[AttachmentOccurrence, ...] = (),
    ) -> ChildContextSnapshot:
        # TOOL pixels are transport-private. User image blocks keep their existing
        # input contract; only tool attachments are replaced by occurrence pins.
        messages = [
            {
                **message,
                "attachments": [
                    {key: value for key, value in attachment.items() if key != "data_url"}
                    for attachment in message["attachments"]
                ],
            }
            if message.get("role") == "tool" and "attachments" in message
            else message
            for message in messages
        ]
        return cls(
            parent_session_id=parent_session_id,
            parent_entry_id=parent_entry_id,
            depth=depth,
            messages_json=canonical_json(messages),
            evidence_state_json=canonical_json(dict(evidence_state or {})),
            attachment_occurrences=attachment_occurrences,
        )

    @property
    def messages(self) -> list[dict[str, Any]]:
        import json

        return json.loads(self.messages_json)

    @property
    def evidence_state(self) -> dict[str, Any]:
        import json

        return json.loads(self.evidence_state_json)

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "parent_session_id": self.parent_session_id.value,
            "parent_entry_id": self.parent_entry_id.value,
            "depth": self.depth,
            "messages": self.messages,
            "evidence_state": self.evidence_state,
            "attachment_occurrences": [
                item.canonical_payload() for item in self.attachment_occurrences
            ],
        }


@dataclass(frozen=True, slots=True)
class ChildOutcome:
    """Distilled Child result returned to the parent ToolResult."""

    status: ChildStatus
    summary: str
    handles: tuple[str, ...] = ()
    usage: Mapping[str, int] | None = None
    delta: EvidenceDelta | None = None
    child_session_id: str = ""
    evidence_state: Mapping[str, Any] | None = None
    operation_id: str = ""
    fencing_epoch: int | None = None

    def durable_payload(self) -> dict[str, Any]:
        """Return the exact parent-visible outcome needed for replay."""
        return {
            "status": self.status,
            "summary": self.summary,
            "handles": list(self.handles),
            "usage": dict(self.usage or {}),
            "child_session_id": self.child_session_id,
            "operation_id": self.operation_id,
            "evidence_state": (
                dict(self.evidence_state) if self.evidence_state is not None else None
            ),
        }

    @classmethod
    def from_durable_payload(cls, payload: Mapping[str, Any]) -> ChildOutcome:
        status = payload.get("status")
        if status not in {"running", "succeeded", "failed", "cancelled"}:
            raise ValueError("persisted Child outcome has an invalid status")
        handles = payload.get("handles")
        usage = payload.get("usage")
        evidence_state = payload.get("evidence_state")
        if not isinstance(handles, list) or not all(isinstance(item, str) for item in handles):
            raise ValueError("persisted Child outcome has invalid handles")
        if not isinstance(usage, Mapping) or not all(
            isinstance(key, str) and isinstance(value, int) for key, value in usage.items()
        ):
            raise ValueError("persisted Child outcome has invalid usage")
        if "evidence_state" not in payload or (
            evidence_state is not None and not isinstance(evidence_state, Mapping)
        ):
            raise ValueError("persisted Child outcome has invalid evidence state")
        return cls(
            status=cast(ChildStatus, status),
            summary=str(payload.get("summary") or ""),
            handles=tuple(handles),
            usage={str(key): int(value) for key, value in usage.items()},
            child_session_id=str(payload.get("child_session_id") or ""),
            evidence_state=(dict(evidence_state) if isinstance(evidence_state, Mapping) else None),
            operation_id=str(payload.get("operation_id") or ""),
        )


@dataclass
class SubagentHost:
    """Late-bound durable child scheduler for one parent execution owner."""

    parent_session_id: SessionId | None = None
    run_id: str = ""
    owner_id: str = ""
    max_concurrency: int = DEFAULT_CHILD_CONCURRENCY
    check_cancelled: Callable[[], Awaitable[None]] | None = None
    store: ChildStore | None = None
    guidance_timeout_seconds: int = 300
    model_guidance: str | None = None
    prepare_dispatch: (
        Callable[[SessionId, ChildRequest, ChildContextSnapshot], Mapping[str, Any]] | None
    ) = None
    run_child: (
        Callable[[SessionId, ChildRequest, str, ChildContextSnapshot], Awaitable[ChildOutcome]]
        | None
    ) = None
    context_snapshot: ChildContextSnapshot | None = None
    depth: int = 0
    merge_evidence: Callable[[Mapping[str, Any], str, str], ChildMerge] | None = None
    tasks: dict[str, asyncio.Task[ChildOutcome]] = field(default_factory=dict)
    outcomes: dict[str, ChildOutcome] = field(default_factory=dict)
    # The parent call that dispatched each Child started in this process; the
    # durable roster row records the same call for every accepted Child.
    parent_call_ids: dict[str, str] = field(default_factory=dict)
    _semaphore: asyncio.Semaphore | None = field(default=None, init=False, repr=False)
    _held_slots: set[str] = field(default_factory=set, init=False, repr=False)
    _detaching: bool = field(default=False, init=False, repr=False)
    _cancel_requested: set[str] = field(default_factory=set, init=False, repr=False)
    # Settled results the parent has been handed through status, wait, cancel or an
    # accepted notification, and the results each notification not yet taken carries.
    # They live in this process only. After a crash the parent may be sent a result
    # again, whether a wait or an earlier notification of a spawn with wake="each"
    # delivered it.
    _read_results: set[str] = field(default_factory=set, init=False, repr=False)
    _notified_results: dict[str, tuple[str, ...]] = field(
        default_factory=dict, init=False, repr=False
    )
    _parent_wake: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)

    @property
    def detaching(self) -> bool:
        return self._detaching

    def note_result_read(self, outcome: ChildOutcome) -> None:
        """Record a settled result the parent now has, so it is not sent to it again."""
        if outcome.status != "running":
            self._read_results.add(_result_key(outcome))

    def note_notification_accepted(self, notification_id: str) -> None:
        """Record the results a notification carried once the parent has taken it."""
        self._read_results.update(self._notified_results.pop(notification_id, ()))

    def semaphore(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(max(1, self.max_concurrency))
        return self._semaphore

    @asynccontextmanager
    async def release_slot_while_waiting(self, child_session_id: str) -> AsyncIterator[None]:
        """Yield a running child's concurrency slot while parked in ``ask_parent``.

        Re-acquires the slot on normal return AND on ordinary exceptions that
        ``AgentSessionRuntime._run_effect`` catches and converts into a failed ``ToolResult``
        (so the continuing child remains bounded by ``max_concurrency``). Skips re-acquire
        only on aborting exceptions (cancellation, lease loss, dependency outage, or operation
        effect failure) so shutdown never blocks on ``acquire()`` and leaves ``_held_slots``
        clear so ``_run_one``'s finally will not double-release.
        """
        sem = self._semaphore
        released = sem is not None and child_session_id in self._held_slots
        if released and sem is not None:
            self._held_slots.discard(child_session_id)
            sem.release()
        reacquire = False
        try:
            yield
            reacquire = True
        except _ABORTING_WAIT_EXCEPTIONS:
            raise
        except Exception:
            reacquire = True
            raise
        finally:
            if reacquire and released and sem is not None:
                await sem.acquire()
                self._held_slots.add(child_session_id)

    async def restore_pending(self) -> None:
        """Rebuild runnable process tasks from durable accepted envelopes."""
        if self.store is None:
            return
        rows = await self.store.list_child_statuses(owner_id=self.owner_id, run_id=self.run_id)
        for row in rows or ():
            if not isinstance(row, Mapping) or str(row.get("status")) != "running":
                continue
            child_id = str(row.get("child_session_id") or "")
            existing = self.tasks.get(child_id)
            if existing is not None and not existing.done():
                continue
            if not _is_running_work(self, row):
                continue
            full_row: Mapping[str, Any] | None = (
                row
                if "context_snapshot" in row
                else await self.store.load_child(
                    owner_id=self.owner_id,
                    run_id=self.run_id,
                    child_session_id=child_id,
                )
            )
            if full_row is None or str(full_row.get("status")) != "running":
                continue
            dispatch = _dispatch_from_row(self, full_row)
            if dispatch is not None:
                _start_child_task(self, *dispatch)

    async def completed_dispatch_notifications(
        self,
        *,
        seen: set[str],
    ) -> tuple[tuple[str, str], ...]:
        """Return complete durable dispatch outcomes whose notification is not in ``seen``.

        ``seen`` holds the keys of the Operations the parent Session has accepted, so
        no recovered attempt takes the same notification twice. Notification identity
        includes each Child Operation identity, so later
        Operations in the same Child Session surface without deduplicating the
        Session forever. A dispatch with ``wake="each"`` is complete as soon as one
        Child has settled: its notification carries the results not yet read and names
        the Children still running, and the next has a new identity.
        """
        if self.store is None:
            return ()
        if self.parent_session_id is not None:
            questions = await self.store.list_guidance(
                owner_id=self.owner_id,
                run_id=self.run_id,
                parent_session_id=self.parent_session_id.value,
            )
            for question in questions or ():
                request_id = str(question.get("request_id") or "")
                notification_id = f"child-guidance:{request_id}"
                if request_id and notification_id not in seen:
                    child_id = str(question.get("child_session_id") or "")
                    content = (
                        f"Child session {child_id} asks for guidance "
                        f"(request_id={request_id}): {question.get('question') or ''}. "
                        "Reply with reply_subagent using exactly this request_id."
                    )
                    return ((notification_id, content),)
        rows = await self.store.list_child_statuses(owner_id=self.owner_id, run_id=self.run_id)
        grouped: dict[str, list[Mapping[str, Any]]] = {}
        for row in rows or ():
            if not isinstance(row, Mapping):
                continue
            parent_intent_id = str(row.get("parent_intent_id") or "")
            if parent_intent_id:
                grouped.setdefault(parent_intent_id, []).append(row)
        notifications: list[tuple[str, str]] = []
        for parent_intent_id, dispatch_rows in grouped.items():
            running = [
                str(row.get("child_session_id") or "")
                for row in dispatch_rows
                if str(row.get("status")) == "running"
            ]
            if running and not all(_wakes_each(row) for row in dispatch_rows):
                continue
            outcomes = _settled_results(self, dispatch_rows)
            identities = sorted(_result_key(outcome) for outcome in outcomes)
            digest = hashlib.sha256("\0".join(identities).encode("utf-8")).hexdigest()[:24]
            notification_id = f"child-results:{parent_intent_id}:{digest}"
            unread = _unread(self, outcomes)
            if notification_id in seen or not unread:
                continue
            self._notified_results[notification_id] = tuple(_result_key(o) for o in unread)
            content = _many_result(unread).text_content
            if running:
                content += f"\nStill running: {', '.join(running)}."
            notifications.append((notification_id, content))
        return tuple(notifications)

    def notify_parent(self) -> None:
        """Wake the parent barrier after a durable result, steer, or question write."""
        self._parent_wake.set()

    def cancel_local_task(self, child_session_id: str) -> bool:
        """Cancel one locally running Child task immediately after durable cancellation."""
        self._cancel_requested.add(child_session_id)
        task = self.tasks.get(child_session_id)
        if task is not None and not task.done():
            task.cancel()
            return True
        return False

    async def wait_for_activity(self, *, child_id: str | None = None) -> None:
        """Park until durable child work changes; never poll a provider in a loop.

        This is intentionally an activity barrier rather than ``gather(all)``.
        Slice-2 question delivery can become another durable parent notification
        and wake the same loop while a Child is parked awaiting its parent.
        """
        await self.restore_pending()
        selected = (
            [self.tasks[child_id]]
            if child_id is not None and child_id in self.tasks
            else list(self.tasks.values())
        )
        finished = [task for task in selected if task.done()]
        for task in finished:
            await task
        active = [task for task in selected if not task.done()]
        if self._parent_wake.is_set():
            self._parent_wake.clear()
            return
        if active:
            wake = asyncio.create_task(self._parent_wake.wait())
            done, _pending = await asyncio.wait(
                (*active, wake),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if wake in done:
                self._parent_wake.clear()
            else:
                wake.cancel()
                await asyncio.gather(wake, return_exceptions=True)
            for task in done:
                if task is not wake:
                    await task
            return
        if self.store is None:
            return
        rows = await self.store.list_child_statuses(owner_id=self.owner_id, run_id=self.run_id)
        if any(_is_running_work(self, row) for row in rows or () if isinstance(row, Mapping)):
            raise RuntimeError("accepted Child dispatch lost its reconstructible envelope")

    async def has_running_children(self) -> bool:
        if self.store is None:
            return any(not task.done() for task in self.tasks.values())
        rows = await self.store.list_child_statuses(owner_id=self.owner_id, run_id=self.run_id)
        return any(_is_running_work(self, row) for row in rows or () if isinstance(row, Mapping))

    async def _cancel_and_clear_local_tasks(self, *, propagate: bool) -> None:
        tasks = tuple(task for task in self.tasks.values() if not task.done())
        for task in tasks:
            task.cancel()
        try:
            if tasks:
                results = await asyncio.gather(*tasks, return_exceptions=True)
                if propagate:
                    for result in results:
                        if isinstance(result, BaseException) and not isinstance(
                            result, asyncio.CancelledError
                        ):
                            raise result
        finally:
            self.tasks.clear()

    async def stop(self, *, cancel: bool, lease_lost: bool = False) -> None:
        """Join local tasks, preserving durable work on process detach."""
        try:
            if cancel and not lease_lost:
                child_ids = {child_id for child_id, task in self.tasks.items() if not task.done()}
                if self.store is not None:
                    rows = await self.store.list_child_statuses(
                        owner_id=self.owner_id, run_id=self.run_id
                    )
                    child_ids.update(
                        str(row.get("child_session_id") or "")
                        for row in rows or ()
                        if isinstance(row, Mapping) and str(row.get("status")) == "running"
                    )
                for child_id in sorted(child_ids - {""}):
                    await _request_child_cancel(self, child_id)
            else:
                self._detaching = True
        except BaseException:
            # Detach cleanly before unwinding so no local Child task survives
            # teardown or writes durable cancellation against a lost lease.
            self._detaching = True
            await self._cancel_and_clear_local_tasks(propagate=False)
            raise
        await self._cancel_and_clear_local_tasks(propagate=True)
        if cancel and not lease_lost and await self.has_running_children():
            # A task cancelled before entering its coroutine did not get a
            # chance to close the durable Agent Operation. Reconstruct it with
            # the persisted cancellation request and drive that closure now.
            try:
                await self.restore_pending()
                closing = tuple(task for task in self.tasks.values() if not task.done())
                if closing:
                    await asyncio.gather(*closing)
            except BaseException:
                self._detaching = True
                await self._cancel_and_clear_local_tasks(propagate=False)
                raise
            self.tasks.clear()
            if await self.has_running_children():
                raise RuntimeError("cancelled Child Session did not settle")
        if not cancel and not lease_lost and self.store is not None:
            await self.store.release_children(owner_id=self.owner_id, run_id=self.run_id)


#: What ``spawn_agent`` says before the sentence about what a child may not hold, which the
#: Modules that keep tools from a child word between these two.
_SPAWN_BEFORE = (
    "Start child agents, each working on its own objective in its own context. A handle for "
    "each comes back at once and the children run beside you, in parallel as capacity "
    "allows. A child has your tools except those that spend the Run's authority: "
)
_SPAWN_AFTER = (
    ". Children run in the background and their results and citable handles arrive automatically "
    "once they settle: end your turn whenever you have no other work to do (never poll). "
    "If you need to block on one specific child mid-turn before another tool call, use "
    "wait_subagent."
)


def subagent_declarations(
    *, forbidden: str, model_guidance: str | None = None
) -> tuple[ToolDeclaration, ...]:
    """Declare the child-session tools without constructing a Host.

    ``version`` marks the asynchronous child lifecycle, which the executor checks;
    a tool's wording is not part of it.
    """
    version = 5
    return (
        ToolDeclaration(
            "spawn_agent",
            _SPAWN_BEFORE
            + forbidden
            + _SPAWN_AFTER
            + ("" if model_guidance is None else "\n" + model_guidance),
            SpawnAgentInput,
            replay_policy="replayable",
            contract_version=version,
        ),
        ToolDeclaration(
            "wait_subagent",
            "Block until one specific child settles (or another child settles / asks a question). "
            "Prefer ending your turn when waiting for a spawned batch — the Run wakes you "
            "automatically with all settled results at zero token cost.",
            ChildControlInput,
            replay_policy="replayable",
            contract_version=version,
        ),
        ToolDeclaration(
            "cancel_subagent",
            "Stop one running child; its siblings keep running. Returns its final state.",
            ChildControlInput,
            replay_policy="never",
            contract_version=version,
        ),
        ToolDeclaration(
            "message_subagent",
            "Send guidance to a running child, or give a settled child a follow-up task in the "
            "same session with its earlier work, model, and tools intact.",
            ChildMessageInput,
            replay_policy="replayable",
            contract_version=version,
        ),
        ToolDeclaration(
            "reply_subagent",
            "Answer a question a child has asked you.",
            GuidanceReplyInput,
            replay_policy="replayable",
            contract_version=version,
        ),
        ToolDeclaration(
            "read_subagent",
            "Read what one child has done so far: its newest messages, oldest first, with its own "
            "words, the tools it called, and short excerpts of what they returned. Use it to "
            "inspect progress before messaging or cancelling a child, never to poll for completion.",
            ReadSubagentInput,
            replay_policy="replayable",
            read_only=True,
            contract_version=version,
        ),
    )


def subagent_tools(
    *, host: SubagentHost, declarations: Sequence[ToolDeclaration]
) -> tuple[AgentTool, ...]:
    """Return versioned spawn/wait/message/read/cancel/reply tools over one durable roster."""

    async def spawn(raw: BaseModel, runtime: ToolRuntime) -> ToolResult:
        args = cast(SpawnAgentInput, raw)
        return await _spawn(host, args, runtime)

    async def wait(raw: BaseModel, _runtime: ToolRuntime) -> ToolResult:
        args = cast(ChildControlInput, raw)
        await _check_cancelled(host)
        found = await _roster_status(host, args.child_session_id)
        if found is None:
            return await _unknown_child(host, args.child_session_id)
        current, parent_call_id = found
        if current.status != "running":
            return _result_with_guidance(
                host,
                current,
                await _pending_guidance(host, args.child_session_id),
                parent_call_id=parent_call_id,
            )
        await host.restore_pending()
        pending = await _pending_guidance(host, args.child_session_id)
        siblings = await _unread_siblings(host, args.child_session_id)
        # A wake that brings nothing new, such as one a sibling left behind while the
        # parent was not waiting, is not worth a return.
        while not pending and not siblings:
            task = host.tasks.get(args.child_session_id)
            if task is None or task.done():
                break
            await host.wait_for_activity(child_id=args.child_session_id)
            # The wake may be a sibling's question, which nothing else shows the
            # parent while it waits here.
            pending = await _pending_guidance(host)
            siblings = await _unread_siblings(host, args.child_session_id)
        current, parent_call_id = await _known_status(host, args.child_session_id)
        return _result_with_guidance(
            host, current, pending, parent_call_id=parent_call_id, siblings=siblings
        )

    async def cancel(raw: BaseModel, _runtime: ToolRuntime) -> ToolResult:
        args = cast(ChildControlInput, raw)
        await _check_cancelled(host)
        found = await _roster_status(host, args.child_session_id)
        if found is None:
            return await _unknown_child(host, args.child_session_id)
        current, parent_call_id = found
        if current.status == "running":
            current = await _cancel_child(host, args.child_session_id)
        adopted = _adopt_outcome(host, current, parent_call_id=parent_call_id)
        host.note_result_read(adopted)
        return _single_result(adopted)

    async def message_child(raw: BaseModel, runtime: ToolRuntime) -> ToolResult:
        """Atomically steer a running child or continue a settled one without a status race."""
        args = cast(ChildMessageInput, raw)
        if host.store is None or host.parent_session_id is None:
            return ToolResult.text("Child messaging is unavailable.", is_error=True)
        if not await _roster_holds(host, args.child_session_id):
            return await _unknown_child(host, args.child_session_id)
        receipt = await host.store.steer_child(
            owner_id=host.owner_id,
            run_id=host.run_id,
            child_session_id=args.child_session_id,
            parent_session_id=host.parent_session_id.value,
            content=args.content,
            submission_key=f"parent-steer:{runtime.intent_id.value}",
            origin="parent",
        )
        if receipt.get("outcome") == "unknown_child":
            return await _unknown_child(host, args.child_session_id)
        if receipt.get("outcome") != "terminal_child":
            return ToolResult.text(canonical_json(dict(receipt)))
        receipt = await host.store.continue_child(
            owner_id=host.owner_id,
            run_id=host.run_id,
            child_session_id=args.child_session_id,
            parent_session_id=host.parent_session_id.value,
            content=args.content,
            submission_key=f"parent-continuation:{runtime.intent_id.value}",
            origin="parent",
            reauthorize_user_cancelled=False,
        )
        if receipt.get("outcome") == "unknown_child":
            return await _unknown_child(host, args.child_session_id)
        if receipt.get("outcome") == "accepted":
            await host.restore_pending()
        return ToolResult.text(canonical_json(dict(receipt)))

    async def reply(raw: BaseModel, runtime: ToolRuntime) -> ToolResult:
        args = cast(GuidanceReplyInput, raw)
        if host.store is None or host.parent_session_id is None:
            return ToolResult.text("Child guidance reply is unavailable.", is_error=True)
        if not await _guidance_holds(host, args.request_id):
            return await _unknown_request(host, args.request_id)
        receipt = await host.store.reply_guidance(
            owner_id=host.owner_id,
            run_id=host.run_id,
            request_id=args.request_id,
            parent_session_id=host.parent_session_id.value,
            content=args.content,
            submission_key=f"parent-reply:{runtime.intent_id.value}",
            origin="parent",
        )
        if receipt.get("outcome") == "unknown_request":
            return await _unknown_request(host, args.request_id)
        return ToolResult.text(canonical_json(dict(receipt)))

    async def read(raw: BaseModel, _runtime: ToolRuntime) -> ToolResult:
        args = cast(ReadSubagentInput, raw)
        await _check_cancelled(host)
        if host.store is None:
            return ToolResult.text("Child transcript is unavailable.", is_error=True)
        row = await host.store.load_child_status(
            owner_id=host.owner_id,
            run_id=host.run_id,
            child_session_id=args.child_session_id,
        )
        if row is None:
            return await _unknown_child(host, args.child_session_id)
        status = str(row.get("status") or "running")
        # One message beyond the page says whether the page is all there is.
        page = await host.store.load_transcript(
            owner_id=host.owner_id,
            run_id=host.run_id,
            session_id=args.child_session_id,
            limit=args.limit + 1,
            since=args.after,
        )
        text = render_child_activity(
            args.child_session_id, status, page, limit=args.limit, after=args.after
        )
        notice = _guidance_notice(await _pending_guidance(host, args.child_session_id))
        return ToolResult.text(f"{text}\n{notice}" if notice else text)

    handlers = {
        "spawn_agent": spawn,
        "wait_subagent": wait,
        "cancel_subagent": cancel,
        "message_subagent": message_child,
        "reply_subagent": reply,
        "read_subagent": read,
    }
    return tuple(declaration.bind(handlers[declaration.name]) for declaration in declarations)


def child_guidance_declarations() -> tuple[ToolDeclaration, ...]:
    return (
        ToolDeclaration(
            "ask_parent",
            "Ask your parent a question and wait for the reply; the question expires if none arrives "
            "in time.",
            AskParentInput,
            replay_policy="replayable",
            contract_version=4,
        ),
    )


def child_guidance_tools(*, host: SubagentHost) -> tuple[AgentTool, ...]:
    """Return the durable child-to-parent question tool."""

    async def ask(raw: BaseModel, runtime: ToolRuntime) -> ToolResult:
        args = cast(AskParentInput, raw)
        if host.store is None or host.parent_session_id is None:
            return ToolResult.text("Parent guidance is unavailable.", is_error=True)
        child_id = runtime.execution_scope
        child = await host.store.load_child_status(
            owner_id=host.owner_id,
            run_id=host.run_id,
            child_session_id=child_id,
        )
        if not isinstance(child, Mapping) or not child.get("operation_id"):
            return ToolResult.text("Current Child Operation is unavailable.", is_error=True)
        operation_id = str(child["operation_id"])
        child_epoch = int(child.get("fencing_epoch") or 0)
        request_id = runtime.intent_id.value
        timeout = args.expires_after_seconds or host.guidance_timeout_seconds
        guidance = await host.store.create_guidance(
            owner_id=host.owner_id,
            run_id=host.run_id,
            request_id=request_id,
            child_session_id=child_id,
            child_operation_id=operation_id,
            parent_session_id=host.parent_session_id.value,
            question=args.question,
            expires_after_seconds=timeout,
            child_fencing_epoch=child_epoch,
        )
        if guidance is None:
            return ToolResult.text("Child guidance request lost its lease.", is_error=True)
        if guidance.get("status") == "queue_full":
            return ToolResult.text("Too many pending parent guidance requests.", is_error=True)
        host.notify_parent()
        await runtime.emit_update(
            ToolResult.text(f"Waiting for parent reply (request_id={request_id}).")
        )
        while True:
            status = str(guidance.get("status") or "")
            if status == "replied":
                origin = str(guidance.get("reply_origin") or "parent").capitalize()
                return ToolResult.text(
                    f"{origin} reply (request_id={request_id}): {guidance.get('reply') or ''}"
                )
            if status == "cancelled":
                return ToolResult.text("Parent guidance request was cancelled.", is_error=True)
            if status == "expired":
                return ToolResult.text("Parent guidance request expired.", is_error=True)
            expires_at = guidance.get("expires_at")
            if expires_at is None:
                return ToolResult.text("Parent guidance request is corrupt.", is_error=True)
            remaining = max(0.0, (expires_at - datetime.now(UTC)).total_seconds())
            if remaining <= 0:
                await host.store.expire_guidance(
                    owner_id=host.owner_id,
                    run_id=host.run_id,
                    request_id=request_id,
                    child_session_id=child_id,
                    child_operation_id=operation_id,
                    child_fencing_epoch=child_epoch,
                )
                guidance = await host.store.load_guidance(
                    owner_id=host.owner_id, run_id=host.run_id, request_id=request_id
                )
                if not isinstance(guidance, Mapping):
                    return ToolResult.text("Parent guidance request disappeared.", is_error=True)
                if str(guidance.get("status") or "") == "pending":
                    from dlightrag.engine.runtime.coordinator import LeaseLostError

                    raise LeaseLostError
                continue
            async with host.release_slot_while_waiting(child_id):
                guidance = await host.store.wait_guidance(
                    owner_id=host.owner_id,
                    run_id=host.run_id,
                    request_id=request_id,
                    timeout_seconds=remaining,
                )
            if not isinstance(guidance, Mapping):
                return ToolResult.text("Parent guidance request disappeared.", is_error=True)

    return tuple(declaration.bind(ask) for declaration in child_guidance_declarations())


def _snapshot_for_child(
    context_snapshot: ChildContextSnapshot,
    request: ChildRequest,
) -> ChildContextSnapshot:
    """Return a zero-transcript snapshot for ``isolated`` children; full snapshot for ``parent``."""
    if request.context == "parent":
        return context_snapshot
    if (
        context_snapshot.messages_json == "[]"
        and context_snapshot.evidence_state_json == "{}"
        and not context_snapshot.attachment_occurrences
    ):
        return context_snapshot
    return ChildContextSnapshot.from_values(
        parent_session_id=context_snapshot.parent_session_id,
        parent_entry_id=context_snapshot.parent_entry_id,
        depth=context_snapshot.depth,
        messages=[],
        evidence_state=None,
        attachment_occurrences=(),
    )


async def _spawn(
    host: SubagentHost,
    args: SpawnAgentInput,
    runtime: ToolRuntime,
) -> ToolResult:
    if host.parent_session_id is None or not host.run_id:
        raise RuntimeError("spawn_agent is not bound to a parent session")
    if host.run_child is None:
        raise RuntimeError("spawn_agent has no child runner")
    await _check_cancelled(host)
    context_snapshot = host.context_snapshot
    if context_snapshot is None:
        raise RuntimeError("spawn_agent has no explicit parent ContextSnapshot")
    child_ids = tuple(
        child_session_id(
            run_id=host.run_id,
            parent_session_id=host.parent_session_id,
            parent_intent_id=runtime.intent_id,
            position=position,
        )
        for position in range(len(args.children))
    )
    child_snapshots = tuple(
        _snapshot_for_child(context_snapshot, request) for request in args.children
    )

    # Every reconstructible envelope commits before any handle becomes visible, and
    # every envelope is built before the first commits: a child that cannot be prepared
    # must not leave its siblings persisted as running with nothing to start them.
    if host.store is not None:
        if host.prepare_dispatch is None:
            raise RuntimeError("spawn_agent has no durable dispatch envelope builder")
        envelopes = [
            _with_dispatch_state(
                host.prepare_dispatch(child_id, request, child_snapshot),
                wake=args.wake,
                max_turns=request.max_turns,
                title=request.title,
            )
            for child_id, request, child_snapshot in zip(
                child_ids, args.children, child_snapshots, strict=True
            )
        ]
        for child_id, request, child_snapshot, envelope in zip(
            child_ids, args.children, child_snapshots, envelopes, strict=True
        ):
            await host.store.persist_child(
                owner_id=host.owner_id,
                run_id=host.run_id,
                child_session_id=child_id.value,
                parent_session_id=host.parent_session_id.value,
                parent_call_id=runtime.call_id,
                parent_intent_id=runtime.intent_id.value,
                objective=request.objective,
                context_mode=request.context,
                model_role=request.model_role,
                tools=request.tools,
                depth=child_snapshot.depth + 1,
                context_snapshot=child_snapshot.canonical_payload(),
                **envelope,
            )

    for child_id, request, child_snapshot in zip(
        child_ids, args.children, child_snapshots, strict=True
    ):
        _start_child_task(host, child_id, request, runtime.call_id, child_snapshot)
    return _many_result(
        tuple(
            ChildOutcome(
                status="running",
                summary=(
                    "Child session accepted and running in the background. End your turn once you "
                    "have no other work to do and the Run will wake you automatically with its "
                    "result (never poll)."
                ),
                child_session_id=child_id.value,
            )
            for child_id in child_ids
        )
    )


def _with_dispatch_state(
    envelope: Mapping[str, Any],
    *,
    wake: str,
    max_turns: int | None,
    title: str | None = None,
) -> Mapping[str, Any]:
    """Record non-default dispatch choices in a Child's host state; defaults add nothing."""
    extra: dict[str, Any] = {}
    if wake != "all":
        extra["wake"] = wake
    if max_turns is not None:
        extra["max_turns"] = max_turns
    if title is not None and title.strip():
        extra["title"] = title.strip()
    if not extra:
        return envelope
    return {**envelope, "host_state": {**(envelope.get("host_state") or {}), **extra}}


def _wakes_each(row: Mapping[str, Any]) -> bool:
    """Whether the call that dispatched this Child asked to be resumed as Children settle."""
    host_state = row.get("host_state")
    return isinstance(host_state, Mapping) and host_state.get("wake") == "each"


def _start_child_task(
    host: SubagentHost,
    child_id: SessionId,
    request: ChildRequest,
    parent_call_id: str,
    context_snapshot: ChildContextSnapshot,
) -> asyncio.Task[ChildOutcome]:
    existing = host.tasks.get(child_id.value)
    if existing is not None and not existing.done():
        return existing
    if existing is not None:
        host.tasks.pop(child_id.value, None)
    host.parent_call_ids[child_id.value] = parent_call_id
    task = asyncio.create_task(
        _run_one(host, child_id, request, parent_call_id, context_snapshot),
        name=f"agent-child:{child_id.value}",
    )
    host.tasks[child_id.value] = task
    task.add_done_callback(lambda _task: host.notify_parent())
    return task


async def _run_one(
    host: SubagentHost,
    child_id: SessionId,
    request: ChildRequest,
    parent_call_id: str,
    context_snapshot: ChildContextSnapshot,
) -> ChildOutcome:
    persisted = await _load_terminal_child(host, child_id.value)
    if persisted is not None:
        host.outcomes[child_id.value] = persisted
        return persisted
    if host.run_child is None:
        raise RuntimeError("spawn_agent has no child runner")
    try:
        sem = host.semaphore()
        await sem.acquire()
        host._held_slots.add(child_id.value)
        try:
            await _check_cancelled(host)
            outcome = await host.run_child(
                child_id,
                request,
                parent_call_id,
                context_snapshot,
            )
        finally:
            if child_id.value in host._held_slots:
                host._held_slots.discard(child_id.value)
                sem.release()
    except RunCancellationObserved as exc:
        await _finish_cancelled_child(host, child_id.value)
        raise _ParentRunCancelled from exc
    except _ParentRunCancelled:
        await _finish_cancelled_child(host, child_id.value)
        raise
    except asyncio.CancelledError:
        if host._detaching:
            raise
        return await _finish_cancelled_child(host, child_id.value)
    except Exception as exc:
        # Lease/fencing failures must trigger parent reclaim, never false failure.
        from dlightrag.engine.runtime.coordinator import LeaseLostError
        from dlightrag.engine.runtime.errors import IncompatibleActiveRunError

        if isinstance(exc, (LeaseLostError, IncompatibleActiveRunError)):
            raise
        logger.warning(
            "Child Session %s failed before returning an outcome",
            child_id.value,
            exc_info=True,
        )
        outcome = ChildOutcome(
            status="failed",
            summary="Child session failed before producing a result.",
            child_session_id=child_id.value,
        )
    return await _finish_outcome(host, child_id.value, outcome)


async def _finish_outcome(
    host: SubagentHost,
    child_id: str,
    outcome: ChildOutcome,
) -> ChildOutcome:
    if host.store is not None:
        committed = await host.store.finish_child(
            owner_id=host.owner_id,
            run_id=host.run_id,
            child_session_id=child_id,
            status=outcome.status,
            summary=outcome.summary,
            usage=outcome.usage,
            outcome=outcome.durable_payload(),
            child_fencing_epoch=outcome.fencing_epoch,
        )
        if committed is False:
            persisted = await _load_terminal_child(host, child_id)
            if persisted is None:
                from dlightrag.engine.runtime.coordinator import LeaseLostError

                raise LeaseLostError
            outcome = persisted
    host.outcomes[child_id] = outcome
    return outcome


def _dispatch_from_row(
    host: SubagentHost,
    row: Mapping[str, Any],
) -> tuple[SessionId, ChildRequest, str, ChildContextSnapshot] | None:
    """Decode only complete accepted envelopes; sparse precreation is not work."""
    if host.parent_session_id is None:
        return None
    raw_snapshot = row.get("context_snapshot")
    if not isinstance(raw_snapshot, Mapping) or not raw_snapshot.get("parent_entry_id"):
        return None
    try:
        snapshot = ChildContextSnapshot.from_values(
            parent_session_id=SessionId(str(raw_snapshot["parent_session_id"])),
            parent_entry_id=EntryId(str(raw_snapshot["parent_entry_id"])),
            depth=int(raw_snapshot.get("depth") or 0),
            messages=list(raw_snapshot.get("messages") or ()),
            attachment_occurrences=tuple(
                AttachmentOccurrence.from_payload(item)
                for item in raw_snapshot.get("attachment_occurrences", [])
            ),
            evidence_state=(
                dict(raw_snapshot.get("evidence_state") or {})
                if isinstance(raw_snapshot.get("evidence_state"), Mapping)
                else {}
            ),
        )
        if snapshot.parent_session_id != host.parent_session_id:
            raise ValueError("Child envelope parent identity changed")
        raw_tools = row.get("tools")
        host_state = row.get("host_state")
        raw_max_turns = host_state.get("max_turns") if isinstance(host_state, Mapping) else None
        raw_title = host_state.get("title") if isinstance(host_state, Mapping) else None
        title = raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else None
        request = ChildRequest(
            title=title,
            objective=str(row.get("operation_input") or row["objective"]),
            context=str(row["context"]),  # type: ignore[arg-type]
            model_role=str(row["model_role"]),  # type: ignore[arg-type]
            tools=(tuple(str(item) for item in raw_tools) if isinstance(raw_tools, list) else None),
            max_turns=int(raw_max_turns) if isinstance(raw_max_turns, int) else None,
        )
        return (
            SessionId(str(row["child_session_id"])),
            request,
            str(row["parent_call_id"]),
            snapshot,
        )
    except KeyError, TypeError, ValueError:
        logger.warning("Accepted Child Session envelope is not reconstructible", exc_info=True)
        return None


def _is_running_work(host: SubagentHost, row: Mapping[str, Any]) -> bool:
    """Return whether one roster or slim status row is reconstructible running Child work."""
    if str(row.get("status")) != "running":
        return False
    if "has_dispatch_envelope" in row:
        if not bool(row.get("has_dispatch_envelope")):
            return False
        if host.parent_session_id is None:
            return False
        return str(row.get("envelope_parent_session_id") or "") == host.parent_session_id.value
    return _dispatch_from_row(host, row) is not None


async def _check_cancelled(host: SubagentHost) -> None:
    if host.check_cancelled is None:
        return
    try:
        await host.check_cancelled()
    except RunCancellationObserved as exc:
        raise _ParentRunCancelled from exc


async def _request_child_cancel(host: SubagentHost, child_id: str) -> None:
    """Persist cancellation intent without revoking the active Child writer."""
    host._cancel_requested.add(child_id)
    if host.store is None:
        return
    requested = await host.store.request_cancel(
        owner_id=host.owner_id,
        run_id=host.run_id,
        child_session_id=child_id,
    )
    if requested is False:
        persisted = await _load_terminal_child(host, child_id)
        if persisted is None:
            from dlightrag.engine.runtime.coordinator import LeaseLostError

            raise LeaseLostError
        host.outcomes[child_id] = persisted


async def _cancel_child(host: SubagentHost, child_id: str) -> ChildOutcome:
    await _request_child_cancel(host, child_id)
    task = host.tasks.get(child_id)
    if task is not None and not task.done():
        task.cancel()
        try:
            outcome = await task
            if host.store is None:
                return outcome
            current = await _status(host, child_id)
            if current.status != "running":
                return current
        except asyncio.CancelledError:
            # Cancellation before coroutine entry leaves the durable request for
            # the reconstructed closure path below.
            pass
    if host.store is None:
        return await _finish_cancelled_child(host, child_id)
    host.tasks.pop(child_id, None)
    await host.restore_pending()
    task = host.tasks.get(child_id)
    if task is not None and not task.done():
        await task
    outcome = await _status(host, child_id)
    if outcome.status == "running":
        raise RuntimeError("cancelled Child Session did not close its Agent Operation")
    return outcome


async def _finish_cancelled_child(host: SubagentHost, child_id: str) -> ChildOutcome:
    host._cancel_requested.add(child_id)
    cancelled = ChildOutcome(
        status="cancelled",
        summary="Child session cancelled.",
        child_session_id=child_id,
    )
    if host.store is not None:
        committed = await host.store.finish_child(
            owner_id=host.owner_id,
            run_id=host.run_id,
            child_session_id=child_id,
            status="cancelled",
            summary=cancelled.summary,
            usage=None,
            outcome=cancelled.durable_payload(),
        )
        if committed is False:
            persisted = await _load_terminal_child(host, child_id)
            if persisted is not None:
                host.outcomes[child_id] = persisted
                return persisted
            from dlightrag.engine.runtime.coordinator import LeaseLostError

            raise LeaseLostError
    host.outcomes[child_id] = cancelled
    return cancelled


async def _load_terminal_child(host: SubagentHost, child_id: str) -> ChildOutcome | None:
    if host.store is None:
        return None
    row = await host.store.load_child_status(
        owner_id=host.owner_id,
        run_id=host.run_id,
        child_session_id=child_id,
    )
    if row is None or str(row.get("status") or "running") == "running":
        return None
    return _terminal_outcome_from_row(row, child_id)


async def _status(host: SubagentHost, child_id: str) -> ChildOutcome:
    outcome, _parent_call_id = await _known_status(host, child_id)
    return outcome


async def _known_status(host: SubagentHost, child_id: str) -> tuple[ChildOutcome, str]:
    """A Child this host already found in the roster; one that left it lost its row."""
    found = await _roster_status(host, child_id)
    if found is None:
        raise RuntimeError(f"Child session {child_id} left the roster")
    return found


async def _roster_status(host: SubagentHost, child_id: str) -> tuple[ChildOutcome, str] | None:
    """Return one Child's current outcome and the parent call that dispatched it.

    None means the Run has no such Child, which is not the same as a Child that failed.
    """
    if host.store is not None:
        row = await host.store.load_child_status(
            owner_id=host.owner_id,
            run_id=host.run_id,
            child_session_id=child_id,
        )
        if row is not None:
            parent_call_id = str(row.get("parent_call_id") or "")
            if str(row.get("status") or "failed") != "running":
                return _terminal_outcome_from_row(row, child_id), parent_call_id
            return (
                ChildOutcome(
                    status="running",
                    summary="Child session is running.",
                    child_session_id=child_id,
                    operation_id=str(row.get("operation_id") or ""),
                ),
                parent_call_id,
            )
    else:
        parent_call_id = host.parent_call_ids.get(child_id, "")
        task = host.tasks.get(child_id)
        if task is not None:
            if task.done():
                return task.result(), parent_call_id
            return (
                ChildOutcome(
                    status="running",
                    summary="Child session is running.",
                    child_session_id=child_id,
                ),
                parent_call_id,
            )
        if child_id in host.outcomes:
            return host.outcomes[child_id], parent_call_id
    return None


async def _roster_holds(host: SubagentHost, child_id: str) -> bool:
    """Whether the roster has the Child."""
    if host.store is None:
        return True
    row = await host.store.load_child_status(
        owner_id=host.owner_id, run_id=host.run_id, child_session_id=child_id
    )
    return row is not None


async def _guidance_holds(host: SubagentHost, request_id: str) -> bool:
    """Whether the Run has the request, replied to or not."""
    if host.store is None:
        return True
    row = await host.store.load_guidance(
        owner_id=host.owner_id, run_id=host.run_id, request_id=request_id
    )
    return row is not None


def _id_list(ids: tuple[str, ...]) -> str:
    """The first few ids, with a count of the rest."""
    shown = ", ".join(ids[:_LISTED_IDS])
    return f"{shown} and {len(ids) - _LISTED_IDS} more" if len(ids) > _LISTED_IDS else shown


async def _unknown_child(host: SubagentHost, child_id: str) -> ToolResult:
    """Refuse a child id this Run never issued, naming the ids it did."""
    if host.store is None:
        known = tuple(dict.fromkeys((*host.tasks, *host.outcomes, *host.parent_call_ids)))
    else:
        parent = host.parent_session_id.value if host.parent_session_id is not None else None
        rows = await host.store.list_child_statuses(owner_id=host.owner_id, run_id=host.run_id)
        known = tuple(
            child
            for row in rows or ()
            if isinstance(row, Mapping)
            and (parent is None or str(row.get("parent_session_id") or "") == parent)
            and (child := str(row.get("child_session_id") or ""))
        )
    refusal = f"Unknown child session {child_id}."
    if not known:
        return ToolResult.text(
            f"{refusal} This Run has no children yet; spawn_agent returns a child's id.",
            is_error=True,
        )
    return ToolResult.text(f"{refusal} This Run's children: {_id_list(known)}.", is_error=True)


async def _unknown_request(host: SubagentHost, request_id: str) -> ToolResult:
    """Refuse a guidance request id no child asked under, naming the questions waiting."""
    waiting = tuple(
        request
        for question in await _pending_guidance(host)
        if (request := str(question.get("request_id") or ""))
    )
    refusal = f"Unknown guidance request {request_id}."
    if not waiting:
        return ToolResult.text(
            f"{refusal} No child question is waiting for a reply.", is_error=True
        )
    return ToolResult.text(
        f"{refusal} Questions waiting for a reply: {_id_list(waiting)}.", is_error=True
    )


def _terminal_outcome_from_row(row: Mapping[str, Any], child_id: str) -> ChildOutcome:
    host_state = row.get("host_state")
    payload = host_state.get("terminal_outcome") if isinstance(host_state, Mapping) else None
    if not isinstance(payload, Mapping):
        raise RuntimeError("terminal Child session lost its durable outcome")
    outcome = ChildOutcome.from_durable_payload(payload)
    if outcome.child_session_id != child_id or outcome.status != str(row.get("status")):
        raise RuntimeError("terminal Child session outcome identity changed")
    return outcome


def _result_key(outcome: ChildOutcome) -> str:
    return f"{outcome.child_session_id}:{outcome.operation_id or 'initial'}"


def _adopt_outcome(
    host: SubagentHost,
    outcome: ChildOutcome,
    *,
    parent_call_id: str,
) -> ChildOutcome:
    """Idempotently admit one durable outcome into the live parent materializer.

    ``parent_call_id`` is the call that dispatched the Child, as its roster
    row records it; whichever path adopts first labels the admitted evidence,
    so every path passes the same one. The report comes back with its citation
    markers read under the parent's numbering, which the Child's own never matches.
    """
    if outcome.evidence_state is None or host.merge_evidence is None:
        return outcome
    merge = host.merge_evidence(outcome.evidence_state, outcome.child_session_id, parent_call_id)
    return replace(
        outcome,
        summary=parse_citations(outcome.summary).retag(merge.tags),
        handles=merge.handles,
    )


def _settled_results(
    host: SubagentHost, rows: Iterable[Mapping[str, Any]]
) -> tuple[ChildOutcome, ...]:
    """The results of the settled rows, each adopted under the call that dispatched it."""
    return tuple(
        _adopt_outcome(
            host,
            _terminal_outcome_from_row(row, str(row.get("child_session_id") or "")),
            parent_call_id=str(row.get("parent_call_id") or ""),
        )
        for row in rows
        if str(row.get("status")) != "running"
    )


def _unread(host: SubagentHost, outcomes: tuple[ChildOutcome, ...]) -> tuple[ChildOutcome, ...]:
    """The results the parent has not been handed through any path."""
    return tuple(o for o in outcomes if _result_key(o) not in host._read_results)


def child_session_id(
    *,
    run_id: str,
    parent_session_id: SessionId,
    parent_intent_id: IntentId,
    position: int = 0,
) -> SessionId:
    """Deterministic child identity owned by a durable parent Effect intent."""
    suffix = f":{position}" if position else ""
    return SessionId.deterministic(
        run_id=run_id,
        name=f"child:{parent_session_id.value}:{parent_intent_id.value}{suffix}",
    )


async def _pending_guidance(
    host: SubagentHost,
    child_id: str | None = None,
) -> tuple[Mapping[str, Any], ...]:
    """The questions the parent owes an answer, of one child or of every child."""
    if host.store is None or host.parent_session_id is None:
        return ()
    questions = await host.store.list_guidance(
        owner_id=host.owner_id,
        run_id=host.run_id,
        parent_session_id=host.parent_session_id.value,
    )
    return tuple(
        question
        for question in questions or ()
        if isinstance(question, Mapping)
        and (child_id is None or str(question.get("child_session_id") or "") == child_id)
    )


async def _unread_siblings(host: SubagentHost, child_id: str) -> tuple[ChildOutcome, ...]:
    """The settled results of every child but ``child_id`` that the parent has not read."""
    if host.store is None:
        return ()
    rows = await host.store.list_child_statuses(owner_id=host.owner_id, run_id=host.run_id)
    return _unread(
        host,
        _settled_results(
            host,
            (
                row
                for row in rows or ()
                if isinstance(row, Mapping) and str(row.get("child_session_id") or "") != child_id
            ),
        ),
    )


def _guidance_notice(questions: tuple[Mapping[str, Any], ...]) -> str:
    lines: list[str] = []
    for question in questions:
        request_id = str(question.get("request_id") or "")
        if not request_id:
            continue
        lines.append(
            f"Child session {question.get('child_session_id') or ''} asks for guidance "
            f"(request_id={request_id}): {question.get('question') or ''}. "
            "Reply with reply_subagent using exactly this request_id."
        )
    return "\n".join(lines)


def _result_with_guidance(
    host: SubagentHost,
    outcome: ChildOutcome,
    questions: tuple[Mapping[str, Any], ...],
    *,
    parent_call_id: str,
    siblings: tuple[ChildOutcome, ...] = (),
) -> ToolResult:
    """The child's state, the results of ``siblings`` that came with it, and the questions."""
    results = (_adopt_outcome(host, outcome, parent_call_id=parent_call_id), *siblings)
    for item in results:
        host.note_result_read(item)
    result = _many_result(results)
    notice = _guidance_notice(questions)
    if not notice:
        return result
    return ToolResult.text(f"{result.text_content}\n{notice}", details=result.details)


#: What a result that names sources by handle tells the parent about them: the report's markers
#: are read under its numbering, and the sources' text is held but not repeated in its context.
_HANDLES_NOTE = (
    "Citation markers in a report are already this conversation's: cite them as written. The "
    "sources' text is not repeated here: read a source again with `read_resource` when its line "
    "shows a `[resource: …]` handle; a line without one is a knowledge-base document, which you "
    "retrieve again."
)


def _single_result(outcome: ChildOutcome) -> ToolResult:
    return _many_result((outcome,))


def _bounded_batch_summaries(
    outcomes: tuple[ChildOutcome, ...],
    *,
    max_total_chars: int = _MAX_MANY_RESULT_SUMMARY_CHARS,
    min_per_child_chars: int = _MIN_PER_CHILD_SUMMARY_CHARS,
) -> list[str]:
    """Keep single results untouched; water-fill truncate oversized multi-child batches."""
    summaries = [outcome.summary.strip() or "(no summary)" for outcome in outcomes]
    if len(outcomes) <= 1 or sum(len(text) for text in summaries) <= max_total_chars:
        return summaries
    remaining_budget = max_total_chars
    order = sorted(range(len(summaries)), key=lambda idx: len(summaries[idx]))
    caps: dict[int, int] = {}
    for position, idx in enumerate(order):
        share = max(min_per_child_chars, remaining_budget // (len(order) - position))
        length = len(summaries[idx])
        if length <= share:
            caps[idx] = length
            remaining_budget = max(0, remaining_budget - length)
        else:
            caps[idx] = share
            remaining_budget = max(0, remaining_budget - share)
    bounded: list[str] = []
    for idx, (outcome, text) in enumerate(zip(outcomes, summaries, strict=True)):
        cap = caps[idx]
        if len(text) <= cap:
            bounded.append(text)
            continue
        cut = cap
        min_break = int(cap * 0.8)
        for sep in ("\n", " "):
            boundary = text.rfind(sep, min_break, cap)
            if boundary > 0:
                cut = boundary
                break
        prefix = text[:cut].rstrip()
        omitted = len(text) - len(prefix)
        bounded.append(
            f"{prefix}\n[truncated {omitted} chars; call "
            f'read_subagent(child_session_id="{outcome.child_session_id}") for the full report]'
        )
    return bounded


def _many_result(outcomes: tuple[ChildOutcome, ...]) -> ToolResult:
    lines: list[str] = []
    children: list[dict[str, Any]] = []
    inclusive_usage: dict[str, int] = {}
    summaries = _bounded_batch_summaries(outcomes)
    for outcome, summary in zip(outcomes, summaries, strict=True):
        lines.append(f"Child {outcome.child_session_id} [{outcome.status}]: {summary}")
        if outcome.handles:
            lines.extend(f"- merged {item}" for item in outcome.handles)
        if outcome.usage:
            for key, value in outcome.usage.items():
                inclusive_usage[key] = inclusive_usage.get(key, 0) + int(value)
        children.append(
            {
                "child_session_id": outcome.child_session_id,
                "status": outcome.status,
                "evidence_handles": list(outcome.handles),
                "usage": dict(outcome.usage or {}),
            }
        )
    if any(outcome.handles for outcome in outcomes):
        lines.append(_HANDLES_NOTE)
    return ToolResult.text(
        "\n".join(lines),
        details={"children": children, "inclusive_usage": inclusive_usage},
    )


__all__ = [
    "AskParentInput",
    "ChildContextMode",
    "ChildContextSnapshot",
    "ChildControlInput",
    "ChildModelRole",
    "ChildOutcome",
    "ChildRequest",
    "ChildStatus",
    "ReadSubagentInput",
    "SpawnAgentInput",
    "SubagentHost",
    "child_guidance_tools",
    "child_session_id",
    "subagent_tools",
]
