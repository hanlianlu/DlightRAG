# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Canonical Agent Session repository/store read and transaction contract."""

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from dlightrag.engine.agent.session.entries import SessionEntry
from dlightrag.engine.agent.session.graph import AgentSessionGraph
from dlightrag.engine.agent.session.ids import LaneId, SessionId
from dlightrag.engine.agent.session.operation import (
    OperationCancelled,
    OperationCompleted,
    OperationFailed,
)
from dlightrag.engine.agent.session.projection import ContextProjection
from dlightrag.engine.agent.session.registers import (
    ContextProjectionRegister,
    DeleteRegister,
    LaneHead,
    LaneState,
    OperationMetaRegister,
    OperationStateRegister,
    RegisterRecord,
    RegisterRef,
    RegisterWrite,
    SetRegister,
)
from dlightrag.engine.agent.session.transactions import (
    SessionTransaction,
    TransactionCommit,
    TransactionOutcome,
)
from dlightrag.engine.agent.session.tree import AgentSessionTree, LaneSnapshot


@dataclass(frozen=True, slots=True)
class AgentSessionCursor:
    """Authoritative mutable and immutable high-water marks for one Session."""

    commit_sequence: int
    last_entry_sequence: int

    def __post_init__(self) -> None:
        if self.commit_sequence < 0 or self.last_entry_sequence < 0:
            raise ValueError("Agent Session cursor sequences cannot be negative")


@dataclass(frozen=True, slots=True)
class AgentSessionSnapshot:
    """One immutable Session Tree and its exact current-register snapshot."""

    session_id: SessionId
    commit_sequence: int
    last_entry_sequence: int
    entries: tuple[SessionEntry, ...]
    registers: tuple[RegisterRecord, ...] = ()
    selected_lane_id: LaneId = LaneId.main()
    # Views derived from the immutable fields above, built on first use. A
    # replaced snapshot is a new instance and starts without them.
    _tree: AgentSessionTree | None = field(default=None, init=False, repr=False, compare=False)
    _graph: AgentSessionGraph | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        AgentSessionCursor(self.commit_sequence, self.last_entry_sequence)
        if len(self.entries) != self.last_entry_sequence:
            raise ValueError("Agent Session Entry count does not match its cursor")
        # Keep incremental construction O(delta): full repository loads scrub every
        # decoded row, while refresh/projection validate only the newly appended suffix.
        if self.entries and (
            self.entries[0].sequence != 1 or self.entries[-1].sequence != self.last_entry_sequence
        ):
            raise ValueError("Agent Session snapshot Entry sequence is not gap-free")

    @property
    def cursor(self) -> AgentSessionCursor:
        return AgentSessionCursor(self.commit_sequence, self.last_entry_sequence)

    def with_selected_lane(self, lane_id: LaneId) -> AgentSessionSnapshot:
        """Select ``lane_id`` without discarding cached graph/tree structures."""
        if self.selected_lane_id == lane_id:
            return self
        updated = AgentSessionSnapshot(
            session_id=self.session_id,
            commit_sequence=self.commit_sequence,
            last_entry_sequence=self.last_entry_sequence,
            entries=self.entries,
            registers=self.registers,
            selected_lane_id=lane_id,
        )
        if self._tree is not None:
            object.__setattr__(updated, "_tree", self._tree)
        if self._graph is not None:
            graph = self._graph
            for record in self.registers:
                if (
                    isinstance(record.value, LaneHead)
                    and record.value.lane_id == lane_id
                    and record.value.entry_id is not None
                ):
                    with contextlib.suppress(KeyError):
                        graph = graph.select_head(record.value.entry_id)
                    break
            object.__setattr__(updated, "_graph", graph)
        return updated

    @property
    def active_projection(self) -> ContextProjection | None:
        """Return the selected Lane's typed branch-local projection register."""
        for record in self.registers:
            if (
                isinstance(record.value, ContextProjectionRegister)
                and record.value.lane_id == self.selected_lane_id
            ):
                return record.value.projection
        return None

    @property
    def graph(self) -> AgentSessionGraph:
        """Return the physical Entry Tree selected at the chosen Lane Head."""
        graph = self._graph
        if graph is None:
            graph = self._selected_graph()
            object.__setattr__(self, "_graph", graph)
        return graph

    def _selected_graph(self) -> AgentSessionGraph:
        if self._tree is None:
            # The Lane tree validates these Entries into the same graph, so
            # share it rather than validate them twice. A snapshot whose Lane
            # registers cannot form a tree still has its Entry graph.
            with contextlib.suppress(ValueError):
                _ = self.tree
        tree = self._tree
        graph = (
            tree.graph
            if tree is not None
            else AgentSessionGraph.from_entries(self.session_id, self.entries)
        )
        for record in self.registers:
            if (
                isinstance(record.value, LaneHead)
                and record.value.lane_id == self.selected_lane_id
                and record.value.entry_id is not None
            ):
                return graph.select_head(record.value.entry_id)
        return graph

    @property
    def tree(self) -> AgentSessionTree:
        tree = self._tree
        if tree is None:
            tree = self._lane_tree()
            object.__setattr__(self, "_tree", tree)
        return tree

    def _lane_tree(self) -> AgentSessionTree:
        heads = {
            record.value.lane_id: record
            for record in self.registers
            if isinstance(record.value, LaneHead)
        }
        states = {
            record.value.lane_id: record
            for record in self.registers
            if isinstance(record.value, LaneState)
        }
        if set(heads) != set(states):
            raise ValueError("Agent Session Lane registers are incomplete")
        lanes = tuple(
            LaneSnapshot(lane_id=lane_id, head=head, state=states[lane_id])
            for lane_id, head in sorted(heads.items(), key=lambda item: item[0].value)
        )
        if self._graph is not None:
            return AgentSessionTree._from_validated_graph(
                session_id=self.session_id,
                commit_sequence=self.commit_sequence,
                entries=self.entries,
                lanes=lanes,
                graph=self._graph,
            )
        return AgentSessionTree(
            session_id=self.session_id,
            commit_sequence=self.commit_sequence,
            entries=self.entries,
            lanes=lanes,
        )


def slim_terminal_operation_meta(
    registers: dict[RegisterRef, RegisterRecord],
    writes: Sequence[RegisterWrite],
) -> None:
    """Slim ``plan_json`` on ``operation_meta`` once its Operation reaches a terminal state.

    Preserves the register row, its exact sequence, ``idempotency_key``, ``acceptance_digest``,
    and ``plan_digest`` for idempotent replay and inspection while avoiding retaining 50-100KB
    tool schemas for historical completed operations.
    """
    for write in writes:
        if (
            isinstance(write, SetRegister)
            and isinstance(write.value, OperationStateRegister)
            and isinstance(
                write.value.state,
                (OperationCompleted, OperationCancelled, OperationFailed),
            )
        ):
            meta_ref = RegisterRef("operation_meta", write.value.state.operation_id.value)
            meta_record = registers.get(meta_ref)
            if (
                meta_record is not None
                and isinstance(meta_record.value, OperationMetaRegister)
                and meta_record.value.meta.plan_json != "{}"
            ):
                registers[meta_ref] = RegisterRecord(
                    value=OperationMetaRegister(replace(meta_record.value.meta, plan_json="{}")),
                    sequence=meta_record.sequence,
                )


def project_transaction_commit(
    snapshot: AgentSessionSnapshot,
    transaction: SessionTransaction[Any],
    commit: TransactionCommit,
) -> AgentSessionSnapshot | None:
    """Project one contiguous authoritative commit, or require an authoritative reload."""
    if commit.commit_sequence != snapshot.commit_sequence + 1:
        return None
    expected_sequences = tuple(
        range(
            snapshot.last_entry_sequence + 1,
            snapshot.last_entry_sequence + 1 + len(transaction.entries),
        )
    )
    if commit.appended_sequences != expected_sequences:
        return None
    expected_register_sequences = tuple(
        (write.ref, commit.commit_sequence) for write in transaction.register_writes
    )
    if commit.register_sequences != expected_register_sequences:
        return None
    stamped_entries = tuple(
        replace(entry, sequence=sequence)
        for entry, sequence in zip(
            transaction.entries,
            commit.appended_sequences,
            strict=True,
        )
    )
    registers = {record.ref: record for record in snapshot.registers}
    for write in transaction.register_writes:
        if isinstance(write, SetRegister):
            registers[write.ref] = RegisterRecord(
                value=write.value,
                sequence=commit.commit_sequence,
            )
        elif isinstance(write, DeleteRegister):
            registers.pop(write.ref, None)
    slim_terminal_operation_meta(registers, transaction.register_writes)
    try:
        # Tuple concatenation preserves the identity of every decoded historical Entry.
        projected = AgentSessionSnapshot(
            session_id=snapshot.session_id,
            commit_sequence=commit.commit_sequence,
            last_entry_sequence=snapshot.last_entry_sequence + len(stamped_entries),
            entries=snapshot.entries + stamped_entries,
            registers=tuple(
                record
                for _, record in sorted(
                    registers.items(),
                    key=lambda item: (item[0].kind, item[0].key),
                )
            ),
            selected_lane_id=snapshot.selected_lane_id,
        )
    except TypeError, ValueError:
        return None
    # Incrementally advance cached graph/tree views in O(delta) instead of O(N) rebuilds.
    base_graph = snapshot._tree.graph if snapshot._tree is not None else snapshot._graph
    if base_graph is not None:
        try:
            next_graph = base_graph.append_entries(stamped_entries)
        except KeyError, ValueError:
            return None
        selected_head_record = registers.get(
            RegisterRef("lane_head", projected.selected_lane_id.value)
        )
        selected_graph = next_graph
        if (
            selected_head_record is not None
            and isinstance(selected_head_record.value, LaneHead)
            and selected_head_record.value.entry_id is not None
        ):
            try:
                selected_graph = next_graph.select_head(selected_head_record.value.entry_id)
            except KeyError:
                return None
        object.__setattr__(projected, "_graph", selected_graph)
        if snapshot._tree is not None:
            with contextlib.suppress(ValueError):
                object.__setattr__(projected, "_tree", projected._lane_tree())
    return projected


def validate_snapshot_refresh(
    session_id: SessionId,
    *,
    previous: AgentSessionSnapshot,
    snapshot: AgentSessionSnapshot,
) -> None:
    """Reject a refresh that cannot coherently advance its immutable boundary."""
    if previous.session_id != session_id or snapshot.session_id != session_id:
        raise ValueError("Agent Session refresh returned another Session")
    if (
        snapshot.commit_sequence < previous.commit_sequence
        or snapshot.last_entry_sequence < previous.last_entry_sequence
    ):
        raise ValueError("Agent Session refresh cursor regressed")
    if snapshot.selected_lane_id != previous.selected_lane_id:
        raise ValueError("Agent Session refresh changed its selected Lane")
    if snapshot.commit_sequence == previous.commit_sequence:
        if snapshot.last_entry_sequence != previous.last_entry_sequence:
            raise ValueError("Agent Session refresh metadata is inconsistent")
        if snapshot != previous:
            raise ValueError("Agent Session refresh changed without commit advancement")
    elif previous.entries and (
        snapshot.entries[0] is not previous.entries[0]
        or snapshot.entries[previous.last_entry_sequence - 1] is not previous.entries[-1]
    ):
        raise ValueError("Agent Session refresh replaced its historical Entry prefix")


class UnrepresentablePayloadError(RuntimeError):
    """A durable payload holds a character its store cannot represent.

    PostgreSQL text and jsonb values cannot carry U+0000, and a lone surrogate
    cannot be encoded at all, so a payload that reaches the store with one is
    refused. The refusal describes the *value*, not the stored Session: the
    transaction rolled back whole, which is why the Session Runtime terminates
    the Operation instead of faulting the Session.
    """

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class AgentSessionRepository[HostDeltaT](Protocol):
    """Coherent snapshot reads plus the atomic transaction adapter seam."""

    async def load(self, session_id: SessionId) -> AgentSessionSnapshot: ...

    async def refresh(
        self,
        session_id: SessionId,
        *,
        previous: AgentSessionSnapshot,
    ) -> AgentSessionSnapshot: ...

    async def transact(
        self,
        *,
        session_id: SessionId,
        fencing_epoch: int,
        transaction: SessionTransaction[HostDeltaT],
    ) -> TransactionOutcome: ...


__all__ = [
    "AgentSessionCursor",
    "AgentSessionRepository",
    "AgentSessionSnapshot",
    "UnrepresentablePayloadError",
    "project_transaction_commit",
    "slim_terminal_operation_meta",
    "validate_snapshot_refresh",
]
