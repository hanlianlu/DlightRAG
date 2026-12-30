# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Lanes of an Agent Session: opening or forking one, rebuilding the projection a Lane held,
and what a Run does to the Session's boundary before it works on one.

A Lane is seeded at an Entry its Session already holds, with the projection that Entry's branch
had: one a caller supplies must cover that branch, or the Lane is not opened. A Run reserves the
Session's boundary, takes a Lane back from a holder that is gone, resolves the Fork Point a new Lane
opens at, and records the Fork Point it ended at.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

from dlightrag.engine.agent.session.entries import CompactionEntry, SessionEntry
from dlightrag.engine.agent.session.fold import project_session_messages
from dlightrag.engine.agent.session.ids import EntryId, LaneId, OperationId, SessionId
from dlightrag.engine.agent.session.projection import ContextProjection, projection_source_digest
from dlightrag.engine.agent.session.registers import (
    ContextProjectionRegister,
    LaneHead,
    LaneState,
    SetRegister,
)
from dlightrag.engine.agent.session.repository import (
    AgentSessionRepository,
    AgentSessionSnapshot,
    validate_snapshot_refresh,
)
from dlightrag.engine.agent.session.runtime import SessionLeaseLostError, close_operation
from dlightrag.engine.agent.session.transactions import (
    RegisterConflict,
    RegisterExpectation,
    SessionTransaction,
    TransactionLeaseLost,
)
from dlightrag.engine.ai.telemetry import Observation
from dlightrag.engine.runtime.coordinator import LeaseLostError, RunSession
from dlightrag.engine.runtime.errors import RunExecutionError
from dlightrag.engine.runtime.records import RunRecord

logger = logging.getLogger(__name__)


class LaneRequest(Protocol):
    """What the Lanes read of the request a Run was accepted with."""

    @property
    def agent_session_id(self) -> str: ...

    @property
    def agent_lane_id(self) -> str: ...

    @property
    def source_lane_id(self) -> str | None: ...

    @property
    def parent_run_id(self) -> str | None: ...

    @property
    def continuation_kind(self) -> str | None: ...


class ForkRouting(Protocol):
    """A Run's routing facts a Fork reads: the Session and Lane it ran on, and the Fork Point it
    ended at."""

    @property
    def agent_session_id(self) -> str: ...

    @property
    def agent_lane_id(self) -> str: ...

    @property
    def fork_point_entry_id(self) -> str | None: ...

    @property
    def fork_point_projection_id(self) -> str | None: ...


class LaneStore(Protocol):
    """The durable records the Lanes read and write: a Run, its routing row, and the Fork Point it
    ends at."""

    async def get_run(self, *, owner_id: str, run_id: str) -> RunRecord | None: ...

    async def load_routing(self, *, owner_id: str, run_id: str) -> ForkRouting | None: ...

    async def record_fork_point(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        entry_id: str | None,
        projection_id: str | None,
    ) -> bool: ...


def projection_from_compaction_at(
    snapshot: AgentSessionSnapshot,
    head_entry_id: EntryId,
) -> ContextProjection | None:
    """Rebuild the projection from the newest CompactionEntry at or before this head."""
    for entry in reversed(snapshot.tree.graph.ancestry(head_entry_id)):
        if isinstance(entry, CompactionEntry):
            return ContextProjection(
                projection_id=entry.projection_id,
                first_retained_sequence=entry.first_retained_sequence,
                covered_through_sequence=entry.covered_through_sequence,
                summary=entry.summary,
                covered_through_entry_id=entry.covered_through_entry_id,
                first_retained_entry_id=entry.first_retained_entry_id,
                source_digest=entry.source_digest,
            )
    return None


async def ensure_session_lane(
    *,
    repository: AgentSessionRepository[Any],
    snapshot: AgentSessionSnapshot,
    fencing_epoch: int,
    session_id: SessionId,
    lane_id: LaneId,
    source_lane_id: LaneId | None,
    head_entry_id: EntryId | None = None,
    projection: ContextProjection | None = None,
) -> None:
    """Open or fork a Lane from the executor's authoritative cold-load boundary.

    An explicit ``head_entry_id`` seeds the new Lane at that Entry instead of the
    source Lane's current head; a Fork passes the parent's recorded Fork Point, and
    a caller that omits it seeds from the source Lane's current head.
    """
    if snapshot.session_id != session_id:
        raise ValueError("Agent Session Lane snapshot belongs to another Session")
    try:
        snapshot.tree.lane(lane_id)
        return
    except KeyError:
        pass
    if source_lane_id is None:
        if snapshot.commit_sequence == 0 and lane_id == LaneId.main():
            return
        raise RunExecutionError("agent_session_conflict", "Agent Lane mapping is missing.")
    try:
        source = snapshot.tree.lane(source_lane_id)
        target = head_entry_id if head_entry_id is not None else source.head_entry_id
        if target is None or not snapshot.tree.is_stable_checkpoint(target):
            raise ValueError("source Lane is not a stable fork checkpoint")
        if head_entry_id is not None:
            source_ids = {entry.entry_id for entry in snapshot.tree.ancestry(source_lane_id)}
            if head_entry_id not in source_ids:
                raise ValueError("fork head is not on the source Lane")
        head = LaneHead(lane_id, target)
        state = LaneState(lane_id)
        writes: list[SetRegister] = [SetRegister(head), SetRegister(state)]
        expectations = [
            RegisterExpectation(head.ref, None),
            RegisterExpectation(state.ref, None),
        ]
        if projection is not None:
            if projection.covered_through_entry_id is not None and not projection_covers_ancestry(
                snapshot.tree.graph.ancestry(target), projection
            ):
                raise ValueError("fork projection does not cover the seeded head")
            projection_register = ContextProjectionRegister(lane_id, projection)
            writes.append(SetRegister(projection_register))
            expectations.append(RegisterExpectation(projection_register.ref, None))
        outcome = await repository.transact(
            session_id=session_id,
            fencing_epoch=fencing_epoch,
            transaction=SessionTransaction.from_parts(
                register_writes=writes,
                expectations=expectations,
            ),
        )
    except (KeyError, ValueError) as exc:
        raise RunExecutionError(
            "agent_session_conflict",
            (
                "The recorded Fork Point could not open a branch. "
                "Fork from a Run whose head is still present."
                if head_entry_id is not None
                else "The Agent Session changed before its branch could be created."
            ),
        ) from exc
    if isinstance(outcome, TransactionLeaseLost):
        raise LeaseLostError
    if isinstance(outcome, RegisterConflict):
        raise RunExecutionError(
            "agent_session_conflict",
            "The Agent Lane changed before its branch could be created.",
        )


def projection_covers_ancestry(
    ancestry: Sequence[SessionEntry],
    projection: ContextProjection,
) -> bool:
    """Verify a candidate's branch identities against one exact ancestry."""
    branch = [entry for entry in ancestry if not isinstance(entry, CompactionEntry)]
    covered_index = next(
        (
            index
            for index, entry in enumerate(branch)
            if entry.entry_id == projection.covered_through_entry_id
        ),
        None,
    )
    if covered_index is None:
        return False
    if (
        projection_source_digest([entry.entry_id for entry in branch[: covered_index + 1]])
        != projection.source_digest
    ):
        return False
    if projection.first_retained_entry_id is None:
        return covered_index == len(branch) - 1
    retained_index = next(
        (
            index
            for index, entry in enumerate(branch)
            if entry.entry_id == projection.first_retained_entry_id
        ),
        None,
    )
    return retained_index is not None and retained_index > covered_index


__all__ = [
    "ensure_session_lane",
    "projection_covers_ancestry",
    "projection_from_compaction_at",
]


async def reserve_agent_session_boundary(
    repository: Any,
    *,
    session_id: SessionId,
    fencing_epoch: int,
    previous: Any,
) -> Any:
    """Claim one Host-neutral Session boundary before the Run's history is read.

    The durable repository binds Session writes to the active Answer run. An
    empty transaction establishes that lease, then the refresh supplies the exact
    authoritative history boundary that no earlier run can advance while this run
    accepts its operation.
    """
    snapshot = previous
    while True:
        lanes = tuple(snapshot.tree.lanes)
        if lanes:
            lane = next(
                (item for item in lanes if item.lane_id == snapshot.selected_lane_id),
                lanes[0],
            )
            lane_state = lane.state
            if not isinstance(lane_state.value, LaneState):
                raise TypeError("Lane State register has the wrong value type")
            transaction = SessionTransaction.from_parts(
                register_writes=[SetRegister(lane_state.value)],
                expectations=[RegisterExpectation(lane_state.ref, lane_state.sequence)],
            )
        else:
            lane_id = LaneId.main()
            head = LaneHead(lane_id, None)
            state = LaneState(lane_id)
            transaction = SessionTransaction.from_parts(
                register_writes=[SetRegister(head), SetRegister(state)],
                expectations=[
                    RegisterExpectation(head.ref, None),
                    RegisterExpectation(state.ref, None),
                ],
            )
        outcome = await repository.transact(
            session_id=session_id,
            fencing_epoch=fencing_epoch,
            transaction=transaction,
        )
        if isinstance(outcome, TransactionLeaseLost):
            raise SessionLeaseLostError(session_id.value)
        refreshed = await repository.refresh(session_id, previous=snapshot)
        validate_snapshot_refresh(
            session_id,
            previous=snapshot,
            snapshot=refreshed,
        )
        if isinstance(outcome, RegisterConflict):
            snapshot = refreshed
            continue
        return refreshed


async def reclaim_lane(
    store: LaneStore,
    session: RunSession,
    snapshot: AgentSessionSnapshot,
    lane_id: LaneId,
) -> AgentSessionSnapshot:
    """Take this Run's Lane back from a holder that is no longer live.

    A Lane is held by the Run that accepted its active Operation. A live holder keeps it, and
    acceptance refuses as it always has. A Run that has ended can never release it, so this
    Run closes the Operation that one left, through the Runtime's typed close.
    """
    try:
        state = snapshot.tree.lane(lane_id).state.value
    except KeyError:
        return snapshot
    if not isinstance(state, LaneState):
        raise TypeError("Lane State register has the wrong value type")
    holder = state.holder
    if holder is None or holder == session.run_id or state.active_operation_id is None:
        return snapshot
    run = await store.get_run(owner_id=session.owner_id, run_id=holder)
    if run is not None and not run.terminal:
        return snapshot
    repository: AgentSessionRepository[Any] = session.execution.session_repository
    await close_operation(
        repository,
        fencing_epoch=session.execution.fencing_epoch,
        holder=session.run_id,
        session_id=snapshot.session_id,
        operation_id=OperationId(state.active_operation_id),
    )
    refreshed = await repository.refresh(snapshot.session_id, previous=snapshot)
    validate_snapshot_refresh(snapshot.session_id, previous=snapshot, snapshot=refreshed)
    return refreshed


async def resolve_fork_seed(
    store: LaneStore,
    session: RunSession,
    request: LaneRequest,
    snapshot: AgentSessionSnapshot,
) -> tuple[EntryId, ContextProjection | None]:
    """Return the recorded Fork Point a new Lane must open at.

    Missing, foreign, or unrecorded parents refuse with a remedy rather than
    falling back to the source Lane's current head.
    """
    if not request.parent_run_id:
        raise RunExecutionError(
            "fork_point_missing",
            "A Fork needs a parent Run. Fork from a Run that has one.",
        )
    parent = await store.load_routing(owner_id=session.owner_id, run_id=request.parent_run_id)
    if parent is None:
        raise RunExecutionError(
            "fork_point_missing",
            "The parent Run is missing. Fork from a Run that still exists.",
        )
    if parent.agent_session_id != request.agent_session_id:
        raise RunExecutionError(
            "fork_point_missing",
            "The parent Run belongs to another Session. Fork from a Run in this conversation.",
        )
    if parent.fork_point_entry_id is None:
        raise RunExecutionError(
            "fork_point_missing",
            "This Run has no recorded Fork Point. Fork from a Run that has one.",
        )
    try:
        head = EntryId(parent.fork_point_entry_id)
        reconstructed = projection_from_compaction_at(snapshot, head)
    except (KeyError, ValueError) as exc:
        raise RunExecutionError(
            "fork_point_stale",
            "The recorded Fork Point is no longer on this Session. "
            "Fork from a Run whose head is still present.",
        ) from exc
    if not snapshot.tree.is_stable_checkpoint(head):
        # A terminally failed run can settle with a Tool Call whose
        # Result never arrived; branching there would start inside a batch.
        raise RunExecutionError(
            "fork_point_stale",
            "The recorded Fork Point is not a settled turn. Fork from a Run that ended on one.",
        )
    if request.source_lane_id:
        try:
            source_ids = {
                entry.entry_id for entry in snapshot.tree.ancestry(LaneId(request.source_lane_id))
            }
        except KeyError as exc:
            raise RunExecutionError(
                "fork_point_stale",
                "The recorded Fork Point is no longer on this Session. "
                "Fork from a Run whose head is still present.",
            ) from exc
        if head not in source_ids:
            raise RunExecutionError(
                "fork_point_stale",
                "The recorded Fork Point is no longer on this Session. "
                "Fork from a Run whose head is still present.",
            )
    if parent.fork_point_projection_id is None:
        return head, None
    if (
        reconstructed is None
        or reconstructed.projection_id.value != parent.fork_point_projection_id
    ):
        raise RunExecutionError(
            "fork_point_stale",
            "The recorded Fork Point is no longer on this Session. "
            "Fork from a Run whose head is still present.",
        )
    return head, reconstructed


async def record_fork_point(
    store: LaneStore,
    session: RunSession,
    run_trace: Observation,
    *,
    snapshot: AgentSessionSnapshot | None = None,
) -> None:
    """Record the state this Run ended at, for a Fork to branch from.

    Every terminal outcome is a state worth branching from — a Run that died
    established whatever it established — so this runs on the way out of both.
    It is deliberately best effort: the fact is one a Fork refuses to guess
    without, so a lost lease or a store error leaves the Run without a Fork
    Point rather than turning a settled Run into a failed one.

    The Lane comes from the durable routing row, which is the same record that
    fixed it at acceptance, rather than from the prepared input: the two ids
    are routing facts, and decoding the whole pinned contract here would let an
    unrelated pin problem cost the Run its Fork Point.
    """
    try:
        routing = await store.load_routing(owner_id=session.owner_id, run_id=session.run_id)
        if routing is None:
            raise LookupError("answer run has no routing row")
        lane_id = LaneId(routing.agent_lane_id)
        settled = snapshot
        if settled is None:
            # Only a path that never held the settled snapshot pays for it — a run that
            # failed, say, whose Session is a single turn. A long run passes the view it
            # just drove.
            repository: AgentSessionRepository[Any] = session.execution.session_repository
            settled = await repository.load(SessionId(routing.agent_session_id))
        head = settled.tree.lane(lane_id).head_entry_id
        projection = lane_projection(settled, lane_id)
        written = await store.record_fork_point(
            owner_id=session.owner_id,
            run_id=session.run_id,
            worker_id=session.worker_id,
            fencing_epoch=session.fencing_epoch,
            entry_id=head.value if head is not None else None,
            projection_id=(projection.projection_id.value if projection is not None else None),
        )
    except LeaseLostError:
        raise
    except Exception as exc:  # noqa: BLE001 - a fork point is a convenience; never fail a Run
        # Deliberately no exception text and no traceback: a store failure's
        # message may carry a connection string, and this hook is a convenience
        # rather than an operator diagnostic. The kind is enough to find it.
        logger.warning(
            "answer run could not record its fork point (%s)",
            type(exc).__name__,
            extra={"run_id": session.run_id},
        )
        return
    if not written:
        # The claim moved on: this worker's state is not the Run's settled one.
        run_trace.update(metadata={"fork_point": "unwritten"})


def lane_projection(
    snapshot: AgentSessionSnapshot | None, lane_id: LaneId
) -> ContextProjection | None:
    """Return one Lane's active projection from an exact register snapshot.

    Read by Lane rather than through the snapshot's selected Lane: this records a
    settled fact about one specific Lane, and a selection that drifted for any
    reason would otherwise record another branch's projection at this Run's head.
    A caller with no snapshot simply has none to read.
    """
    if snapshot is None:
        return None
    for record in snapshot.registers:
        value = record.value
        if isinstance(value, ContextProjectionRegister) and value.lane_id == lane_id:
            return value.projection
    return None


@dataclass(frozen=True, slots=True)
class SessionView:
    """The Session as a Run reads it before it routes: its boundary reserved, the Lane reclaimed,
    the Fork Point a Fork opens at, and the history the router and the Answer's shape fold from."""

    canonical: AgentSessionSnapshot
    selected: AgentSessionSnapshot
    messages: list[dict[str, Any]]
    fork_head: EntryId | None
    fork_projection: ContextProjection | None


async def read_session_view(
    store: LaneStore,
    session: RunSession,
    request: LaneRequest,
    repository: AgentSessionRepository[Any],
) -> SessionView:
    """Reserve the Session's boundary for this Run and read the history it continues from."""
    agent_session_id = SessionId(request.agent_session_id)
    agent_lane_id = LaneId(request.agent_lane_id)
    loaded_snapshot = await repository.load(agent_session_id)
    canonical_snapshot = await reserve_agent_session_boundary(
        repository,
        session_id=agent_session_id,
        fencing_epoch=session.execution.fencing_epoch,
        previous=loaded_snapshot,
    )
    canonical_snapshot = await reclaim_lane(store, session, canonical_snapshot, agent_lane_id)
    lane_ids = {lane.lane_id for lane in canonical_snapshot.tree.lanes}
    source_lane_id = LaneId(request.source_lane_id) if request.source_lane_id else None
    fork_head: EntryId | None = None
    fork_projection: ContextProjection | None = None
    if request.continuation_kind == "fork":
        # Every Fork resolves its parent's recorded point, whether or not its own
        # Lane already exists: a re-claimed Fork reuses the Lane its first attempt
        # seeded, and skipping the parent checks for an existing Lane would be a
        # way to branch from the tip without ever naming a Fork Point.
        fork_head, fork_projection = await resolve_fork_seed(
            store, session, request, canonical_snapshot
        )
    if fork_head is not None and agent_lane_id not in lane_ids:
        # A Fork's first request is bounded by the recorded Fork Point, not by
        # whatever the source Lane has since grown to.
        selected_snapshot = replace(
            canonical_snapshot,
            selected_lane_id=source_lane_id or LaneId.main(),
        )
        authoritative_messages = project_session_messages(
            canonical_snapshot.tree.graph.ancestry(fork_head),
            fork_projection,
            # This fold only tells whether the Session has history and which attachments it
            # holds: the agent folds its own history as its request is assembled.
            re_readable_handles=False,
        )
    else:
        history_lane_id = (
            agent_lane_id
            if agent_lane_id in lane_ids
            else source_lane_id
            if source_lane_id in lane_ids
            else LaneId.main()
        )
        selected_snapshot = replace(
            canonical_snapshot,
            selected_lane_id=history_lane_id,
        )
        authoritative_messages = project_session_messages(
            canonical_snapshot.tree.ancestry(history_lane_id),
            selected_snapshot.active_projection,
            # This fold only tells whether the Session has history and which attachments it
            # holds: the agent folds its own history as its request is assembled.
            re_readable_handles=False,
        )
    return SessionView(
        canonical=canonical_snapshot,
        selected=selected_snapshot,
        messages=authoritative_messages,
        fork_head=fork_head,
        fork_projection=fork_projection,
    )


async def open_lane(
    repository: AgentSessionRepository[Any],
    session: RunSession,
    request: LaneRequest,
    view: SessionView,
) -> None:
    """Open the Run's Lane on its Session, or say that the Fork Point it opens at is stale."""
    try:
        await ensure_session_lane(
            repository=repository,
            snapshot=view.canonical,
            fencing_epoch=session.execution.fencing_epoch,
            session_id=SessionId(request.agent_session_id),
            lane_id=LaneId(request.agent_lane_id),
            source_lane_id=(
                LaneId(request.source_lane_id) if request.source_lane_id is not None else None
            ),
            head_entry_id=view.fork_head,
            projection=view.fork_projection,
        )
    except RunExecutionError as exc:
        if view.fork_head is None or exc.kind != "agent_session_conflict":
            raise
        # A Fork Point that could not open a branch is a stale point, not a
        # Session race: the caller asked for a state that is no longer there.
        raise RunExecutionError("fork_point_stale", exc.public_message) from exc
