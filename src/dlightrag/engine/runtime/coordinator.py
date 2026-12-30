# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The local owner of accepted durable run execution.

One coordinator per process schedules, executes, and finalizes durable runs. It
reserves a local execution slot *before* it claims a row, so a worker never
holds a lease while waiting for capacity, and every durable write it makes is
predicated on its own lease owner and fencing epoch. Lease duration, heartbeat
cadence, sweep cadence, and token coalescing are fixed internal constants; the
public worker bound is ``runtime.query.worker_concurrency``. AI provider calls
and RAG pipeline work have independent admission owners.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import logging
import random
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, assert_never

from dlightrag.engine.dependencies import DependencyRetriesExhausted
from dlightrag.engine.runtime.agentspace import AgentspaceHeadCommit
from dlightrag.engine.runtime.contracts import RunKind, RunLane, RunPhase
from dlightrag.engine.runtime.errors import RunExecutionError
from dlightrag.engine.runtime.records import (
    ClaimedRun,
    Deferred,
    Failed,
    PendingPublication,
    RunDeletion,
    RunEvent,
    RunExecutionOutcome,
    ShutdownOutcome,
    Succeeded,
    TerminalOutcome,
    WaitingForRepair,
)
from dlightrag.engine.runtime.store import OrphanSweepReader, RunStore
from dlightrag.engine.runtime.subscription import RunEventBroker, follow_run_events

logger = logging.getLogger(__name__)

#: Fallback sweep cadence for deferred Runs, expired leases, and missed NOTIFY hints.
SWEEP_SECONDS = 12.0
#: Cadence for renewing an owned run's storage lease.
RUN_HEARTBEAT_SECONDS = 30.0
#: How often each process runs the retention-floor event trim and run/artifact prune.
#: Every pass is bounded, ``SKIP LOCKED``, and idempotent, so running it on every
#: run-owning process needs no leader election and exposes no operator knob.
MAINTENANCE_SECONDS = 3600.0
#: Share of one cadence a process may defer its first retention pass by, so a
#: fleet that restarts together does not trim on the same instant.
_MAINTENANCE_JITTER_FRACTION = 0.1
#: Pause between drained retention batches, so a large backlog stays background
#: work rather than a burst against the pool.
_MAINTENANCE_BATCH_PAUSE_SECONDS = 0.05
#: How long a graceful shutdown waits for writes that were already in flight.
SHUTDOWN_WRITE_GRACE_SECONDS = 5.0
#: Coalescing bounds for durable text batches (tokens and reasoning share them): a
#: batch is committed as soon as it reaches the character bound or, via the run's
#: scheduled flush, no later than the wall-clock bound after its first token even if
#: the provider stalls.
TOKEN_BATCH_CHARS = 512
TOKEN_BATCH_SECONDS = 0.25

_RUN_EXECUTION_FAILED = "run_execution_failed"
_RUN_EXECUTION_FAILED_MESSAGE = "Run execution failed."


def _stop_reason(result: Mapping[str, Any]) -> str | None:
    """The success result's trace stop reason, when its executor recorded one."""
    trace = result.get("trace")
    if not isinstance(trace, Mapping):
        return None
    reason = trace.get("agent_stop_reason")
    return reason if isinstance(reason, str) and reason else None


def _startup_jitter(cadence: float) -> float:
    return random.uniform(0.0, max(0.0, cadence) * _MAINTENANCE_JITTER_FRACTION)  # noqa: S311


class RunCancellationObserved(Exception):
    """The run's owner requested cancellation and the worker observed it."""


class LeaseLostError(Exception):
    """This worker no longer owns the run and must persist nothing further."""


class DurableWrites:
    """Keeps every shielded durable write joinable across a shutdown.

    ``asyncio.shield`` stops a cancelled worker from tearing a small fenced write
    in half, but on its own it leaves that write running as an unreferenced task:
    a graceful shutdown could return before the requeue or terminal transition it
    already started ever reached PostgreSQL. Registering each one lets ``aclose``
    join them within the shutdown grace.
    """

    def __init__(self) -> None:
        self._writes: set[asyncio.Task[Any]] = set()

    def shield[T](self, operation: Awaitable[T]) -> Awaitable[T]:
        task = asyncio.ensure_future(operation)
        self._writes.add(task)
        task.add_done_callback(self._writes.discard)
        return asyncio.shield(task)

    async def drain(self, timeout: float) -> None:
        """Wait out the writes already in flight; never start new ones."""
        deadline = asyncio.get_running_loop().time() + timeout
        while self._writes:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                logger.warning("Shutdown left %d durable Run writes in flight", len(self._writes))
                return
            await asyncio.wait(tuple(self._writes), timeout=remaining)


class RunExecutor(Protocol):
    """Executes one claimed run or raises an owner-classified failure."""

    async def execute(self, session: RunSession) -> RunExecutionOutcome: ...


class RunAgentspaceReclaimer(Protocol):
    """Removes the working trees of what a deletion removed, once nothing will use them again.

    Runtime stays filesystem-neutral: it reports the Runs and the Agent Sessions a prune
    deleted and asks, then lets each reclaimer sweep for trees whose Run or Session it can look
    up. A missing tree is success. A failed deletion must not raise to the maintenance pass; the
    next orphan sweep retries a Run's tree and, once a Session's head trees have been untouched
    long enough, theirs, so a failure is logged with what it concerned and finished later.
    """

    async def reclaim(self, deletion: RunDeletion) -> None: ...

    async def sweep_orphans(self, store: OrphanSweepReader) -> int: ...


class RunSession:
    """One claimed run's fenced view of its durable state.

    Every write is predicated on this worker's lease owner and fencing epoch and
    is shielded, so a shutdown cancellation never tears a small fenced write in
    half. The first zero-row write means the lease is gone: the session latches
    closed so no later event, settlement, or terminal transition can be written
    by a worker the run no longer belongs to. Checkpoint and artifact methods
    are gone: Session settlements and acceptance carry those facts.

    Token durability: the first buffered token arms one wall-clock flush timer,
    so a stalled provider's text still lands within ``TOKEN_BATCH_SECONDS``.
    Reasoning text is buffered and committed the same way in a second buffer, in
    arrival order with tokens: before either channel buffers text it commits what
    the other one holds, so a reader never sees a batch of one cross a batch of the
    other. ``self._lane`` is the one serialization lane for text-buffer mutation,
    writes, and control writes; the timer and executor race only through it, which
    keeps every batch whole and ordered before any control or terminal event. A
    timer failure is latched and re-raised at the next session boundary; ``aclose``
    joins or cancels the timer and is called on every coordinator exit path.
    """

    def __init__(
        self,
        store: RunStore,
        claimed: ClaimedRun,
        *,
        broker: RunEventBroker,
        writes: DurableWrites,
        notify: Callable[[], None] | None = None,
        _token_flush_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        execution = claimed.execution
        run = claimed.run
        self.owner_id = execution.owner_id
        self.run_id = execution.run_id
        self.run_kind: RunKind = run.run_kind
        if run.started_at is None:
            raise ValueError(f"claimed run {run.run_id} has no start: a claim stamps it")
        #: When the Run first began: the row's own, which a claim sets once and a takeover or a
        #: restart keeps, so every attempt of the Run states the same instant.
        self.started_at: datetime.datetime = run.started_at
        self.worker_id = execution.worker_id
        self.fencing_epoch = execution.fencing_epoch
        self.durable_progress_version = run.durable_progress_version
        self.execution = execution
        self.prepared_input: Mapping[str, Any] | None = run.prepared_input
        self.checkpoint: Mapping[str, Any] | None = run.checkpoint
        self.workspace_epoch: int | None = run.agent_workspace_epoch
        self._store = store
        self._broker = broker
        self._writes = writes
        self._notify = notify
        self._token_flush_sleep = _token_flush_sleep
        self._cancel_requested = run.cancel_requested
        self._handoff_started = run.handoff_started_at is not None
        self._lease_lost = False
        self._sealed = False
        self._lane = asyncio.Lock()
        self._pending_tokens: list[str] = []
        self._pending_chars = 0
        self._pending_reasoning: list[str] = []
        self._pending_reasoning_chars = 0
        self._streamed_answer_parts: list[str] = []
        self._flush_deadline: float | None = None
        self._flush_task: asyncio.Task[None] | None = None
        self._background_failure: Exception | None = None
        # A run that already committed an event has a partial draft somewhere;
        # regenerated output must clear it before the first new token.
        self._reset_pending = run.next_event_sequence > 1
        self.pending_publications: list[PendingPublication] = []
        #: The one workspace-head commit this Run may make if it settles succeeded; the
        #: executor stages the tree, the terminal transaction applies the pointer.
        self.pending_workspace_head: AgentspaceHeadCommit | None = None
        #: Partial result (such as cumulative token usage and streamed answer text) recorded by
        #: an executor before a Run fails or is cancelled, so non-succeeded Runs keep accurate
        #: cost accounting and partial drafts.
        self._partial_result: Mapping[str, Any] | None = None
        self._on_control_wake: Callable[[], None] | None = None
        self._on_child_cancel: Callable[[str], Any] | None = None

    @property
    def partial_result(self) -> Mapping[str, Any] | None:
        return self._partial_result

    @property
    def streamed_text(self) -> str:
        """The partial answer text streamed on the current draft so far."""
        return "".join(self._streamed_answer_parts)

    def record_partial_result(self, result: Mapping[str, Any]) -> None:
        self._partial_result = dict(result)

    # -- state ---------------------------------------------------------
    @property
    def cancel_requested(self) -> bool:
        return self._cancel_requested

    @property
    def lease_lost(self) -> bool:
        return self._lease_lost

    @property
    def handoff_started(self) -> bool:
        return self._handoff_started

    def observe_cancellation(self) -> None:
        self._cancel_requested = True

    def observe_lease_loss(self) -> None:
        self._lease_lost = True

    def register_wake_callback(self, callback: Callable[[], None] | None) -> None:
        """Register one in-process callback woken when a control arrives for this Run."""
        self._on_control_wake = callback

    def register_child_cancel_callback(self, callback: Callable[[str], Any] | None) -> None:
        """Register one in-process callback cancelling a running Child task by session id."""
        self._on_child_cancel = callback

    def notify_control(self) -> None:
        """Wake any in-process wait loop on this Run after a durable control write."""
        callback = self._on_control_wake
        if callback is not None:
            callback()

    def cancel_local_child(self, child_session_id: str) -> None:
        """Cancel a locally running Child task immediately after durable cancellation."""
        callback = self._on_child_cancel
        if callback is not None:
            callback(child_session_id)

    async def check_cancelled(self) -> None:
        """Raise at a control boundary once the owner asked to cancel."""
        self._guard()
        if self._cancel_requested:
            raise RunCancellationObserved

    def _guard(self) -> None:
        """Refuse every further durable write once this session lost coherence."""
        if self._background_failure is not None:
            raise self._background_failure
        if self._lease_lost:
            raise LeaseLostError
        if self._sealed:
            raise RuntimeError("run session is closed")

    # -- durable writes -------------------------------------------------
    async def checkpoint_state(
        self, checkpoint: Mapping[str, object], *, phase: RunPhase | None = None
    ) -> None:
        """Replace the executor-owned bounded checkpoint under this run's fence."""
        async with self._lane:
            self._guard()
            await self._flush_locked()
            committed = await self._writes.shield(
                self._store.write_checkpoint(
                    owner_id=self.owner_id,
                    run_id=self.run_id,
                    worker_id=self.worker_id,
                    fencing_epoch=self.fencing_epoch,
                    checkpoint=checkpoint,
                    phase=phase,
                )
            )
            if not committed:
                self._lease_lost = True
                raise LeaseLostError

    async def begin_handoff(self, checkpoint: Mapping[str, object]) -> None:
        """Atomically cross the point after which cancellation is rejected."""
        async with self._lane:
            self._guard()
            await self._flush_locked()
            committed = await self._writes.shield(
                self._store.start_handoff(
                    owner_id=self.owner_id,
                    run_id=self.run_id,
                    worker_id=self.worker_id,
                    fencing_epoch=self.fencing_epoch,
                    checkpoint=checkpoint,
                )
            )
            if not committed:
                # Cancellation and handoff are a single-row race. A cancellation
                # that won is observed as cancellation, not as an ambiguous lease loss.
                if self._cancel_requested:
                    raise RunCancellationObserved
                self._lease_lost = True
                raise LeaseLostError
            self._handoff_started = True

    async def enter_phase(self, phase: RunPhase) -> None:
        async with self._lane:
            self._guard()
            await self._flush_locked()
            await self._fenced(
                self._store.record_phase(
                    owner_id=self.owner_id,
                    run_id=self.run_id,
                    worker_id=self.worker_id,
                    fencing_epoch=self.fencing_epoch,
                    phase=phase,
                )
            )

    async def emit_token(self, text: str) -> None:
        """Buffer text until its fixed age or size bound is reached."""
        if not text:
            return
        async with self._lane:
            # The timer can latch a failure while the executor is idle.  Check
            # before mutating the buffer so text is never accepted after that.
            self._guard()
            # A model turn streams its reasoning before its answer; committing the
            # other channel first keeps the durable order the reader saw.
            await self._flush_reasoning_locked()
            self._streamed_answer_parts.append(text)
            self._pending_tokens.append(text)
            self._pending_chars += len(text)
            now = asyncio.get_running_loop().time()
            if self._flush_deadline is None:
                self._flush_deadline = now + TOKEN_BATCH_SECONDS
                self._flush_task = asyncio.create_task(
                    self._flush_timer(self._flush_deadline),
                    name=f"run-token-flush:{self.run_id}",
                )
            if self._pending_chars >= TOKEN_BATCH_CHARS or now >= self._flush_deadline:
                await self._flush_tokens_locked()
        await self.check_cancelled()

    async def emit_reasoning(self, text: str) -> None:
        """Buffer the model's reasoning text under the token age and size bounds."""
        if not text:
            return
        async with self._lane:
            self._guard()
            await self._flush_tokens_locked()
            self._pending_reasoning.append(text)
            self._pending_reasoning_chars += len(text)
            now = asyncio.get_running_loop().time()
            if self._flush_deadline is None:
                self._flush_deadline = now + TOKEN_BATCH_SECONDS
                self._flush_task = asyncio.create_task(
                    self._flush_timer(self._flush_deadline),
                    name=f"run-reasoning-flush:{self.run_id}",
                )
            if self._pending_reasoning_chars >= TOKEN_BATCH_CHARS or now >= self._flush_deadline:
                await self._flush_reasoning_locked()
        await self.check_cancelled()

    async def reset_output(self) -> None:
        """Clear the current streamed draft before a linked corrective operation."""
        async with self._lane:
            self._guard()
            await self._flush_locked()
            await self._fenced(
                self._store.append_event(
                    owner_id=self.owner_id,
                    run_id=self.run_id,
                    worker_id=self.worker_id,
                    fencing_epoch=self.fencing_epoch,
                    phase=None,
                    event_type="reset",
                    payload={},
                )
            )
            if not self._cancel_requested:
                self._streamed_answer_parts.clear()
            self._reset_pending = False

    async def emit_tool_event(
        self,
        event_type: str,
        payload: Mapping[str, object],
    ) -> None:
        """Commit one metadata-only tool lifecycle event for SSE subscribers."""
        async with self._lane:
            self._guard()
            await self._flush_locked()
            await self._fenced(
                self._store.append_event(
                    owner_id=self.owner_id,
                    run_id=self.run_id,
                    worker_id=self.worker_id,
                    fencing_epoch=self.fencing_epoch,
                    phase=None,
                    event_type=event_type,
                    payload=payload,
                )
            )

    async def flush_tokens(self) -> None:
        """Commit any buffered text; a reset clears the previous draft first."""
        async with self._lane:
            # Re-check after joining an in-flight scheduled flush: its failure
            # is latched while this coroutine waits on the lane.
            self._guard()
            await self._flush_locked()

    async def _flush_locked(self) -> None:
        """Commit every buffered batch in arrival order; caller holds ``_lane``."""
        await self._flush_reasoning_locked()
        await self._flush_tokens_locked()

    async def _flush_reasoning_locked(self) -> None:
        """Commit the buffered reasoning batch; caller holds ``_lane``."""
        if not self._pending_reasoning:
            return
        text = "".join(self._pending_reasoning)
        await self._disarm_timer_locked()
        try:
            if self._reset_pending:
                await self._fenced(
                    self._store.append_event(
                        owner_id=self.owner_id,
                        run_id=self.run_id,
                        worker_id=self.worker_id,
                        fencing_epoch=self.fencing_epoch,
                        phase=None,
                        event_type="reset",
                        payload={},
                    )
                )
                self._reset_pending = False
            await self._fenced(
                self._store.append_event(
                    owner_id=self.owner_id,
                    run_id=self.run_id,
                    worker_id=self.worker_id,
                    fencing_epoch=self.fencing_epoch,
                    phase=None,
                    event_type="reasoning",
                    payload={"text": text},
                )
            )
        except Exception as exc:
            # As with a token batch, the commit state is unknown after a storage
            # failure: keep the text for diagnosis and latch instead of retrying.
            self._background_failure = exc
            raise
        self._pending_reasoning.clear()
        self._pending_reasoning_chars = 0
        self._flush_deadline = None

    async def _flush_tokens_locked(self) -> None:
        """Commit the buffered batch as one reset+token pair; caller holds ``_lane``."""
        if not self._pending_tokens:
            return
        text = "".join(self._pending_tokens)
        await self._disarm_timer_locked()
        try:
            if self._reset_pending:
                await self._fenced(
                    self._store.append_event(
                        owner_id=self.owner_id,
                        run_id=self.run_id,
                        worker_id=self.worker_id,
                        fencing_epoch=self.fencing_epoch,
                        phase=None,
                        event_type="reset",
                        payload={},
                    )
                )
                self._reset_pending = False
            await self._fenced(
                self._store.append_event(
                    owner_id=self.owner_id,
                    run_id=self.run_id,
                    worker_id=self.worker_id,
                    fencing_epoch=self.fencing_epoch,
                    phase=None,
                    event_type="token",
                    payload={"text": text},
                )
            )
        except Exception as exc:
            # The write's commit state is unknown after a storage failure.  Keep
            # the text for diagnosis and latch the failure rather than retrying
            # it (which could duplicate an append) or silently dropping it.
            self._background_failure = exc
            raise
        self._pending_tokens.clear()
        self._pending_chars = 0
        self._flush_deadline = None

    async def _flush_timer(self, deadline: float) -> None:
        """Flush one batch at its first-token deadline without a later API call."""
        try:
            delay = max(0.0, deadline - asyncio.get_running_loop().time())
            await self._token_flush_sleep(delay)
            async with self._lane:
                self._guard()
                if self._flush_deadline == deadline and (
                    self._pending_tokens or self._pending_reasoning
                ):
                    await self._flush_locked()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - kept and raised at the next boundary
            # Retrieve failures in this owned task and surface them at the next
            # executor/coordinator boundary; success is then impossible.
            self._background_failure = exc
        finally:
            if self._flush_task is asyncio.current_task():
                self._flush_task = None

    async def _disarm_timer_locked(self) -> None:
        """Cancel and reap the sleeping/lock-waiting timer while holding the lane."""
        task = self._flush_task
        if task is None or task is asyncio.current_task():
            return
        self._flush_task = None
        task.cancel()
        # ``return_exceptions`` converts only the child timer's cancellation
        # into a result. Cancellation of this caller still cancels ``gather``
        # and propagates, so shutdown cannot be mistaken for timer cleanup.
        result = (await asyncio.gather(task, return_exceptions=True))[0]
        if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
            raise result

    async def _seal(self, *, flush_tokens: bool) -> None:
        """Disarm the timer and prevent future writes before terminal/release."""
        failure: Exception | None = None
        async with self._lane:
            if self._sealed:
                return
            await self._disarm_timer_locked()
            if flush_tokens:
                try:
                    self._guard()
                    await self._flush_locked()
                except Exception as exc:  # noqa: BLE001 - kept and raised once sealing is done
                    failure = exc
            else:
                self._pending_tokens.clear()
                self._pending_chars = 0
                self._pending_reasoning.clear()
                self._pending_reasoning_chars = 0
                self._flush_deadline = None
            self._sealed = True
            self._on_control_wake = None
            self._on_child_cancel = None
        if failure is not None:
            raise failure

    async def aclose(self) -> None:
        """Disarm this session without flushing; idempotent and join-safe."""
        await self._seal(flush_tokens=False)

    async def _fenced(self, operation: Awaitable[int | None]) -> None:
        self._guard()
        sequence = await self._writes.shield(operation)
        if sequence is None:
            self._lease_lost = True
            raise LeaseLostError
        self._broker.notify(self.owner_id, self.run_id)
        if self._notify is not None:
            self._notify()


@dataclass(frozen=True, slots=True)
class SettledRun:
    """One Run that reached a terminal state, as the settlement observer is told of it.

    The observer hears success, failure and cancellation alike, because a goal round's settlement
    decides whether the goal continues, pauses or blocks. It is called after the terminal commit
    and is synchronous and schedule-only: it may start a task but never waits on the Run it is
    told about.

    ``stop_reason`` is the success result's trace stop reason (``agent_stop_reason``) when the
    executor recorded one; failure and cancellation carry ``None``. The goal driver reads it to
    tell a round that ended on the model token limit from one that finished normally.
    """

    owner_id: str
    run_id: str
    run_kind: RunKind
    status: Literal["succeeded", "failed", "cancelled"]
    error_kind: str | None = None
    stop_reason: str | None = None


class RunCoordinator:
    """Schedule, execute, and finalize this process's durable runs."""

    def __init__(
        self,
        *,
        store: RunStore,
        executors: Mapping[RunKind, RunExecutor],
        query_worker_concurrency: int,
        corpus_mutation_worker_concurrency: int,
        claim_run_kinds: Sequence[RunKind] | None = None,
        worker_id: str | None = None,
        heartbeat_seconds: float = RUN_HEARTBEAT_SECONDS,
        sweep_seconds: float = SWEEP_SECONDS,
        maintenance_seconds: float = MAINTENANCE_SECONDS,
        workspace_reclaimers: Sequence[RunAgentspaceReclaimer] = (),
        subscribe_wake: Callable[[Callable[[RunLane | None], None]], Callable[[], None]]
        | None = None,
        _token_flush_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if query_worker_concurrency < 1:
            raise ValueError("query_worker_concurrency must be positive")
        if corpus_mutation_worker_concurrency < 1:
            raise ValueError("corpus_mutation_worker_concurrency must be positive")
        if not executors:
            raise ValueError("at least one run executor must be registered")
        self._store = store
        self._executors = dict(executors)
        self._run_kinds = tuple(self._executors)
        if claim_run_kinds is None:
            self._claim_kinds = self._run_kinds
        else:
            unknown = set(claim_run_kinds) - set(self._executors)
            if unknown:
                raise ValueError(f"unknown claim_run_kinds: {', '.join(sorted(unknown))}")
            self._claim_kinds = tuple(dict.fromkeys(claim_run_kinds))
        self._lane_kinds: dict[RunLane, tuple[RunKind, ...]] = {
            "query": tuple(kind for kind in self._claim_kinds if kind != "corpus_mutation"),
            "corpus_mutation": tuple(
                kind for kind in self._claim_kinds if kind == "corpus_mutation"
            ),
        }
        self._query_worker_concurrency = int(query_worker_concurrency)
        self._corpus_mutation_worker_concurrency = int(corpus_mutation_worker_concurrency)
        self._worker_id = worker_id or f"run-worker-{uuid.uuid4().hex}"
        self._heartbeat_seconds = heartbeat_seconds
        self._sweep_seconds = sweep_seconds
        self._maintenance_seconds = maintenance_seconds
        self._workspace_reclaimers = tuple(workspace_reclaimers)
        # Told the owner, Run and terminal status of every terminal Run, on every path a
        # Run reaches one; each schedules and returns, and names no kind of follow-up work.
        self._settled_observers: list[Callable[[SettledRun], None]] = []
        # Private deterministic test seam; production always uses asyncio.sleep
        # with the fixed TOKEN_BATCH_SECONDS bound.
        self._token_flush_sleep = _token_flush_sleep
        self._slots_by_lane: dict[RunLane, asyncio.Semaphore] = {
            "query": asyncio.Semaphore(self._query_worker_concurrency),
            "corpus_mutation": asyncio.Semaphore(self._corpus_mutation_worker_concurrency),
        }
        self._broker = RunEventBroker()
        self._writes = DurableWrites()
        self._wake_by_lane: dict[RunLane, asyncio.Event] = {
            "query": asyncio.Event(),
            "corpus_mutation": asyncio.Event(),
        }
        self._subscribe_wake = subscribe_wake
        self._unsubscribe_wake: Callable[[], None] | None = None
        self._acceptance_lock = asyncio.Lock()
        self._closing = False
        #: Whether this process accepts Runs for a worker of the deployment to claim (`accept_only`).
        self._accepts_only = False
        self._scheduler: asyncio.Task[None] | None = None
        self._mutation_scheduler: asyncio.Task[None] | None = None
        self._sweeper: asyncio.Task[None] | None = None
        self._maintainer: asyncio.Task[None] | None = None
        self._runs: dict[str, asyncio.Task[None]] = {}
        self._sessions: dict[str, RunSession] = {}

    @property
    def query_worker_concurrency(self) -> int:
        return self._query_worker_concurrency

    @property
    def corpus_mutation_worker_concurrency(self) -> int:
        return self._corpus_mutation_worker_concurrency

    @property
    def worker_id(self) -> str:
        return self._worker_id

    @property
    def claim_run_kinds(self) -> tuple[RunKind, ...]:
        """The Run kinds this process's schedulers claim from durable storage."""
        return self._claim_kinds

    @property
    def is_started(self) -> bool:
        """Whether this process can currently execute newly accepted runs, or leaves them to a worker (`accept_only`)."""
        if self._accepts_only:
            return True
        tasks = [self._sweeper, self._maintainer]
        if self._lane_kinds["query"]:
            tasks.append(self._scheduler)
        if self._lane_kinds["corpus_mutation"]:
            tasks.append(self._mutation_scheduler)
        return not self._closing and all(task is not None and not task.done() for task in tasks)

    @contextlib.asynccontextmanager
    async def admission(self) -> AsyncIterator[bool]:
        """Keep shutdown from crossing one short durable acceptance write."""
        async with self._acceptance_lock:
            yield self.is_started

    def accept_only(self) -> None:
        """Accept Runs and execute none, as an operator's command does.

        A worker of the deployment claims them from the store they share: its claim loop polls. No process can answer for
        another whether one is up, so whoever runs the command follows the Run it was given.
        """
        self._accepts_only = True

    async def start(self) -> None:
        """Begin claiming accepted runs and sweeping abandoned ones."""
        async with self._acceptance_lock:
            if self._sweeper is not None:
                return
            self._closing = False
            if self._subscribe_wake is not None:
                self._unsubscribe_wake = self._subscribe_wake(self.wake)
            if self._lane_kinds["query"]:
                self._scheduler = asyncio.create_task(self._schedule_forever("query"))
            if self._lane_kinds["corpus_mutation"]:
                self._mutation_scheduler = asyncio.create_task(
                    self._schedule_forever("corpus_mutation")
                )
            self._sweeper = asyncio.create_task(self._sweep_forever())
            self._maintainer = asyncio.create_task(self._maintain_forever())

    def cancel_local(self, owner_id: str, run_id: str) -> None:
        """Signal a locally leased run's task; the listener re-read authority first.

        Cancelling the task interrupts the executor at its next control
        boundary; its shielded writes settle and the coordinator commits the
        single cancelled terminal transition.
        """
        task = self._runs.get(run_id)
        session = self._sessions.get(run_id)
        if (
            task is not None
            and not task.done()
            and session is not None
            and session.owner_id == owner_id
            and not session.handoff_started
        ):
            # The cancellation store write precedes this callback. Mark the
            # live session before interrupting execution so operation-owned
            # cleanup can distinguish user cancellation from process detach.
            session.observe_cancellation()
            task.cancel()

    def notify_local(self, owner_id: str, run_id: str) -> None:
        """Wake an in-process wait loop on a locally leased Run after a durable control write."""
        session = self._sessions.get(run_id)
        if session is not None and session.owner_id == owner_id:
            session.notify_control()

    def cancel_local_child(self, owner_id: str, run_id: str, child_session_id: str) -> None:
        """Cancel a locally running Child task on a leased Run after durable cancellation."""
        session = self._sessions.get(run_id)
        if session is not None and session.owner_id == owner_id:
            session.cancel_local_child(child_session_id)

    def notify_event(self, owner_id: str, run_id: str) -> None:
        """Wake local SSE subscribers after a durable run event commit outside a worker lease."""
        self._broker.notify(owner_id, run_id)

    def wake(self, lane: RunLane | None = None) -> None:
        """Wake idle scheduler lane(s) immediately; the fallback sweep remains the safety net."""
        if lane is None:
            for event in self._wake_by_lane.values():
                event.set()
        else:
            self._wake_by_lane[lane].set()

    async def aclose(self) -> None:
        """Stop claiming, let fenced writes settle, then requeue owned work."""
        async with self._acceptance_lock:
            self._closing = True
            if self._unsubscribe_wake is not None:
                self._unsubscribe_wake()
                self._unsubscribe_wake = None
            self.wake()
            for task in (
                self._scheduler,
                self._mutation_scheduler,
                self._sweeper,
                self._maintainer,
            ):
                if task is not None:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
            self._scheduler = None
            self._mutation_scheduler = None
            self._sweeper = None
            self._maintainer = None
            running = list(self._runs.values())
            for task in running:
                task.cancel()
            for task in running:
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            await self._writes.drain(SHUTDOWN_WRITE_GRACE_SECONDS)
            self._runs.clear()
            self._sessions.clear()

    def subscribe(
        self, *, owner_id: str, run_id: str, after_sequence: int = 0
    ) -> AsyncGenerator[RunEvent]:
        """Follow one run's durable events; detaching never mutates the run."""

        async def _is_finished() -> bool:
            run = await self._store.get_run(owner_id=owner_id, run_id=run_id)
            return run is None or run.terminal

        return follow_run_events(
            self._store,
            self._broker,
            owner_id=owner_id,
            run_id=run_id,
            after_sequence=after_sequence,
            is_finished=_is_finished,
        )

    # -- scheduling -----------------------------------------------------
    async def _schedule_forever(self, lane: RunLane = "query") -> None:
        slots = self._slots_by_lane[lane]
        run_kinds = self._lane_kinds[lane]
        while not self._closing:
            await slots.acquire()
            if self._closing:
                slots.release()
                return
            # Clear before claiming so a wake arriving while claim_next runs is never lost.
            self._wake_by_lane[lane].clear()
            claimed: ClaimedRun | None = None
            try:
                claimed = await self._store.claim_next(
                    worker_id=self._worker_id,
                    run_kinds=run_kinds,
                    lanes=(lane,),
                )
            except Exception:
                logger.warning("%s Run claim failed", lane, exc_info=True)
            if claimed is None:
                slots.release()
                await self._idle(lane)
                continue
            run_id = claimed.run.run_id
            task = asyncio.create_task(self._execute(claimed))
            self._runs[run_id] = task
            task.add_done_callback(
                lambda _task, key=run_id, owned_lane=lane, owned_slots=slots: self._forget(
                    key, owned_lane, owned_slots
                )
            )

    async def _idle(self, lane: RunLane) -> None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._wake_by_lane[lane].wait(), timeout=self._sweep_seconds)

    def _forget(self, run_id: str, lane: RunLane, slots: asyncio.Semaphore) -> None:
        self._runs.pop(run_id, None)
        self._sessions.pop(run_id, None)
        slots.release()
        self.wake(lane)

    async def _sweep_forever(self) -> None:
        """Finalize abandoned and cancel-pending rows without holding a slot."""
        while True:
            try:
                await self._store.sweep_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Run sweep failed", exc_info=True)
            await asyncio.sleep(self._sweep_seconds)

    async def _maintain_forever(self) -> None:
        """Apply the configured retention floor without reserving an execution slot.

        The first pass is deferred by a bounded share of the cadence so a fleet
        that restarts together spreads its trims out instead of aligning them.
        """
        await asyncio.sleep(_startup_jitter(self._maintenance_seconds))
        while True:
            try:
                await self._maintain_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Run retention failed", exc_info=True)
            await asyncio.sleep(self._maintenance_seconds)

    async def _maintain_once(self) -> None:
        """Drain every retention pass.

        Each pass is a bounded batch that strictly shrinks its own candidate set,
        so draining is finite; pausing between batches keeps a large backlog from
        monopolizing the pool, and a transient fault defers only the remainder.
        What a finished Run no longer needs goes first — its Evidence log, then the
        working state its children ran on — before the event logs are trimmed and Runs
        are pruned, so what the database holds shrinks in the order it was written.
        """
        while await self._store.compact_evidence_logs() > 0:
            await asyncio.sleep(_MAINTENANCE_BATCH_PAUSE_SECONDS)
        while await self._store.clear_finished_run_working_state() > 0:
            await asyncio.sleep(_MAINTENANCE_BATCH_PAUSE_SECONDS)
        while await self._store.trim_expired_event_logs() > 0:
            await asyncio.sleep(_MAINTENANCE_BATCH_PAUSE_SECONDS)
        while True:
            deletion = await self._store.prune_expired_runs()
            if deletion.deleted or deletion.sessions:
                for reclaimer in self._workspace_reclaimers:
                    try:
                        await reclaimer.reclaim(deletion)
                    except Exception:
                        logger.warning("Run workspace reclaim failed", exc_info=True)
            if deletion.runs <= 0:
                break
            await asyncio.sleep(_MAINTENANCE_BATCH_PAUSE_SECONDS)
        for reclaimer in self._workspace_reclaimers:
            try:
                await reclaimer.sweep_orphans(self._store)
            except Exception:
                logger.warning("Run workspace orphan sweep failed", exc_info=True)

    # -- execution ------------------------------------------------------
    async def _execute(self, claimed: ClaimedRun) -> None:
        session = RunSession(
            self._store,
            claimed,
            broker=self._broker,
            writes=self._writes,
            notify=self.wake,
            _token_flush_sleep=self._token_flush_sleep,
        )
        self._sessions[session.run_id] = session
        heartbeat = asyncio.create_task(self._heartbeat_forever(session))
        try:
            executor = self._executors.get(claimed.run.run_kind)
            if executor is None:
                raise RunExecutionError(
                    "executor_unavailable",
                    "No executor is registered for this run kind.",
                )
            outcome = await executor.execute(session)
            if isinstance(outcome, Succeeded):
                # Sealing flushes pending text and joins/disarms its timer before
                # the terminal write, leaving one strict event order.
                await session._seal(flush_tokens=True)
                await self._finish_success(session, outcome.result)
            elif isinstance(outcome, Failed):
                await session._seal(flush_tokens=True)
                await self._finish_failure(
                    session,
                    outcome.error_kind,
                    outcome.error_message,
                    result=outcome.result,
                )
            elif isinstance(outcome, Deferred):
                await session.aclose()
                await self._store.defer(
                    owner_id=session.owner_id,
                    run_id=session.run_id,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                    checkpoint=outcome.checkpoint,
                    next_attempt_at=outcome.next_attempt_at,
                    phase=outcome.phase,
                )
                self.wake(claimed.run.lane)
            elif isinstance(outcome, WaitingForRepair):
                await session.aclose()
                await self._store.wait_for_repair(
                    owner_id=session.owner_id,
                    run_id=session.run_id,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                    checkpoint=outcome.checkpoint,
                )
                self.wake(claimed.run.lane)
            else:
                assert_never(outcome)
        except asyncio.CancelledError:
            if session.cancel_requested:
                # User cancellation interrupts the task via ``cancel_local`` after
                # marking ``session.observe_cancellation()``: commit the cancelled
                # terminal state with any partial result and notify observers.
                await self._finish_cancelled(session)
                return
            # Join or cancel the flush timer before the requeue so no token
            # write can land after this worker released the lease.
            await session.aclose()
            await self._release(session)
            raise
        except RunCancellationObserved:
            await self._finish_cancelled(session)
        except LeaseLostError:
            logger.info("Run %s lost its lease; leaving recovery to the next owner", session.run_id)
        except (RunExecutionError, DependencyRetriesExhausted) as exc:
            # An executor's classified failure, or a Run whose dependency outages
            # spent its deferrals: either way a public terminal error.
            await self._finish_failure(session, exc.kind, exc.public_message)
        except Exception:
            logger.warning(
                "Run %s failed with an unclassified executor error", session.run_id, exc_info=True
            )
            await self._finish_failure(
                session,
                _RUN_EXECUTION_FAILED,
                _RUN_EXECUTION_FAILED_MESSAGE,
            )
        finally:
            heartbeat.cancel()
            try:
                await heartbeat
            except asyncio.CancelledError:
                pass
            except Exception:
                # A dead heartbeat is never this run's outcome.
                logger.warning("Run %s heartbeat ended in failure", session.run_id, exc_info=True)
            await session.aclose()

    async def _heartbeat_forever(self, session: RunSession) -> None:
        """Renew this worker's fenced lease and surface pending cancellation.

        A store that fails to answer is a transient fault, not lease loss: the renewal is retried
        on the next cadence. A refused renewal means another worker holds the Run -- the fencing
        epoch moved -- not that this one was slow, because the store renews any Run this worker
        still owns and is not itself a clock.

        That is a race this worker usually wins and cannot be promised: a stall or an outage longer
        than the lease leaves the row reclaimable, and another worker's sweep (one second, against
        this cadence) may take it before this renewal lands. What the timer guarantees is that a
        live owner is not declared dead for being busy; a release longer than the lease is a Run
        handed over, which is what a lease is for.
        """
        while True:
            await asyncio.sleep(self._heartbeat_seconds)
            try:
                renewal = await self._store.heartbeat(
                    owner_id=session.owner_id,
                    run_id=session.run_id,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning(
                    "Run %s heartbeat failed; retrying next cadence",
                    session.run_id,
                    exc_info=True,
                )
                continue
            if not renewal.renewed:
                session.observe_lease_loss()
                task = self._runs.get(session.run_id)
                if task is not None:
                    task.cancel()
                return
            if renewal.cancel_requested:
                session.observe_cancellation()

    def observe_settled(self, observer: Callable[[SettledRun], None]) -> None:
        """Add a settlement observer before the coordinator starts; each is contained separately."""
        self._settled_observers.append(observer)

    def _settled(
        self,
        session: RunSession,
        status: Literal["succeeded", "failed", "cancelled"],
        error_kind: str | None = None,
        *,
        stop_reason: str | None = None,
    ) -> None:
        """Tell every settlement observer a Run is terminal; their failure is never the Run's."""
        settled = SettledRun(
            owner_id=session.owner_id,
            run_id=session.run_id,
            run_kind=session.run_kind,
            status=status,
            error_kind=error_kind,
            stop_reason=stop_reason,
        )
        for observer in self._settled_observers:
            try:
                observer(settled)
            except Exception:
                logger.warning("Run %s settlement observer failed", session.run_id, exc_info=True)

    async def _finish_success(self, session: RunSession, result: Mapping[str, Any]) -> None:
        if session.lease_lost:
            return
        outcome = await self._writes.shield(
            self._store.finish_success(
                owner_id=session.owner_id,
                run_id=session.run_id,
                worker_id=session.worker_id,
                fencing_epoch=session.fencing_epoch,
                result=result,
                publications=tuple(session.pending_publications),
                workspace_head=session.pending_workspace_head,
            )
        )
        self._broker.notify(session.owner_id, session.run_id)
        if not outcome.committed:
            session.observe_lease_loss()
            return
        if outcome.status == "cancelled":
            self._settled(session, "cancelled")
            return
        self._settled(session, "succeeded", stop_reason=_stop_reason(result))

    async def _finish_failure(
        self,
        session: RunSession,
        kind: str,
        message: str,
        *,
        result: Mapping[str, Any] | None = None,
    ) -> None:
        # Failure still preserves text when possible, but a failed/ambiguous
        # token append is never retried.  Either way the timer is gone before
        # the terminal transition.
        with contextlib.suppress(Exception):
            await session._seal(flush_tokens=True)
        if session.lease_lost:
            return
        effective_result = result if result is not None else session.partial_result
        outcome: TerminalOutcome | None = None
        try:
            outcome = await self._writes.shield(
                self._store.finish_failure(
                    owner_id=session.owner_id,
                    run_id=session.run_id,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                    error_kind=kind,
                    error_message=message,
                    **({"result": effective_result} if effective_result is not None else {}),
                )
            )
        except Exception:
            logger.warning(
                "Run %s failed to commit terminal failure", session.run_id, exc_info=True
            )
        self._broker.notify(session.owner_id, session.run_id)
        if outcome is None or not outcome.committed:
            if outcome is not None:
                session.observe_lease_loss()
            return
        if outcome.status == "cancelled":
            self._settled(session, "cancelled")
            return
        self._settled(session, "failed", kind)

    async def _finish_cancelled(self, session: RunSession) -> None:
        with contextlib.suppress(Exception):
            await session._seal(flush_tokens=True)
        if session.lease_lost:
            return
        outcome: TerminalOutcome | None = None
        try:
            outcome = await self._writes.shield(
                self._store.finish_cancelled(
                    owner_id=session.owner_id,
                    run_id=session.run_id,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                    **(
                        {"result": session.partial_result}
                        if session.partial_result is not None
                        else {}
                    ),
                )
            )
        except Exception:
            logger.warning(
                "Run %s failed to commit terminal cancellation", session.run_id, exc_info=True
            )
        self._broker.notify(session.owner_id, session.run_id)
        if outcome is None or not outcome.committed:
            if outcome is not None:
                session.observe_lease_loss()
            return
        self._settled(session, "cancelled")

    async def _release(self, session: RunSession) -> None:
        """Requeue owned work on shutdown; this is not crash recovery."""
        if session.lease_lost:
            return
        outcome: ShutdownOutcome | None = None
        try:
            outcome = await self._writes.shield(
                self._store.release_for_shutdown(
                    owner_id=session.owner_id,
                    run_id=session.run_id,
                    worker_id=session.worker_id,
                    fencing_epoch=session.fencing_epoch,
                )
            )
        except Exception:
            logger.warning(
                "Run %s failed to release lease for shutdown", session.run_id, exc_info=True
            )
        self._broker.notify(session.owner_id, session.run_id)
        if outcome == "cancelled":
            self._settled(session, "cancelled")
        elif outcome == "lease_lost":
            session.observe_lease_loss()


__all__ = [
    "MAINTENANCE_SECONDS",
    "SettledRun",
    "RUN_HEARTBEAT_SECONDS",
    "SHUTDOWN_WRITE_GRACE_SECONDS",
    "SWEEP_SECONDS",
    "TOKEN_BATCH_CHARS",
    "TOKEN_BATCH_SECONDS",
    "DurableWrites",
    "RunCoordinator",
    "RunExecutor",
    "RunAgentspaceReclaimer",
    "LeaseLostError",
    "RunCancellationObserved",
    "RunSession",
]
