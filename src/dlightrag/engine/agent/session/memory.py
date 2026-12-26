# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The in-memory Agent Session repository.

It holds a Session that exists only for as long as the process that asks holds it:
nothing is written anywhere, and the Session is gone with the repository. A
transaction is compare-and-set over the Session's registers and fenced by one
epoch, with the PostgreSQL adapter's semantics.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from dlightrag.engine.agent.session.entries import SessionEntry
from dlightrag.engine.agent.session.ids import LaneId, SessionId
from dlightrag.engine.agent.session.registers import (
    DeleteRegister,
    LaneHead,
    LaneState,
    RegisterRecord,
    RegisterRef,
    RegisterWrite,
    SetRegister,
)
from dlightrag.engine.agent.session.repository import (
    AgentSessionSnapshot,
    slim_terminal_operation_meta,
)
from dlightrag.engine.agent.session.transactions import (
    RegisterConflict,
    SessionTransaction,
    TransactionCommit,
    TransactionLeaseLost,
    TransactionOutcome,
)


@dataclass(slots=True)
class _Session:
    entries: list[SessionEntry] = field(default_factory=list[SessionEntry])
    registers: dict[RegisterRef, RegisterRecord] = field(
        default_factory=dict[RegisterRef, RegisterRecord]
    )
    commit_sequence: int = 0

    @property
    def last_entry_sequence(self) -> int:
        return len(self.entries)

    def ordered_registers(self) -> tuple[RegisterRecord, ...]:
        return tuple(
            record
            for _, record in sorted(
                self.registers.items(),
                key=lambda item: (item[0].kind, item[0].key),
            )
        )


class MemoryAgentSessionRepository[HostDeltaT]:
    """Sessions that exist only for as long as the process that asks holds them.

    A transaction's Host deltas have no Host state to settle here, so they are
    not kept.
    """

    def __init__(self, *, fencing_epoch: int = 1) -> None:
        if fencing_epoch < 1:
            raise ValueError("fencing epoch must be positive")
        self._sessions: dict[SessionId, _Session] = {}
        self._fencing_epoch = fencing_epoch

    async def load(self, session_id: SessionId) -> AgentSessionSnapshot:
        session = self._sessions.get(session_id, _Session())
        return AgentSessionSnapshot(
            session_id=session_id,
            commit_sequence=session.commit_sequence,
            last_entry_sequence=session.last_entry_sequence,
            entries=tuple(session.entries),
            registers=session.ordered_registers(),
        )

    async def refresh(
        self,
        session_id: SessionId,
        *,
        previous: AgentSessionSnapshot,
    ) -> AgentSessionSnapshot:
        """Refresh from exact high-water marks without copying old Entry objects."""
        if previous.session_id != session_id:
            raise ValueError("Agent Session refresh snapshot belongs to another Session")
        session = self._sessions.get(session_id, _Session())
        commit_sequence = session.commit_sequence
        last_entry_sequence = session.last_entry_sequence
        if (
            commit_sequence < previous.commit_sequence
            or last_entry_sequence < previous.last_entry_sequence
        ):
            raise ValueError("Agent Session refresh cursor regressed")
        if commit_sequence == previous.commit_sequence:
            if last_entry_sequence != previous.last_entry_sequence:
                raise ValueError("Agent Session refresh metadata is inconsistent")
            return previous
        delta = tuple(session.entries[previous.last_entry_sequence :])
        if any(
            entry.sequence != previous.last_entry_sequence + offset
            for offset, entry in enumerate(delta, start=1)
        ):
            raise ValueError("Agent Session refresh Entry delta is not gap-free")
        # Tuple concatenation reuses every decoded immutable old Entry reference.
        refreshed = AgentSessionSnapshot(
            session_id=session_id,
            commit_sequence=commit_sequence,
            last_entry_sequence=last_entry_sequence,
            entries=previous.entries + delta,
            registers=session.ordered_registers(),
            selected_lane_id=previous.selected_lane_id,
        )
        previous_graph = previous._graph
        if previous_graph is not None:
            try:
                next_graph = previous_graph.append_entries(delta) if delta else previous_graph
            except ValueError:
                return refreshed
            selected_graph = next_graph
            for record in refreshed.registers:
                if (
                    isinstance(record.value, LaneHead)
                    and record.value.lane_id == refreshed.selected_lane_id
                    and record.value.entry_id is not None
                ):
                    try:
                        selected_graph = next_graph.select_head(record.value.entry_id)
                    except KeyError:
                        return refreshed
                    break
            object.__setattr__(refreshed, "_graph", selected_graph)
        return refreshed

    async def transact(
        self,
        *,
        session_id: SessionId,
        fencing_epoch: int,
        transaction: SessionTransaction[HostDeltaT],
    ) -> TransactionOutcome:
        if fencing_epoch != self._fencing_epoch:
            return TransactionLeaseLost()
        session = self._sessions.setdefault(session_id, _Session())
        for expectation in transaction.expectations:
            current = session.registers.get(expectation.ref)
            current_sequence = current.sequence if current is not None else None
            if current_sequence != expectation.sequence:
                return RegisterConflict(
                    ref=expectation.ref,
                    expected_sequence=expectation.sequence,
                    current_sequence=current_sequence,
                )
        _validate_entries(session_id, session, transaction.entries)
        _validate_register_writes(
            session, entries=transaction.entries, writes=transaction.register_writes
        )
        commit_sequence = session.commit_sequence + 1
        sequences = tuple(
            range(
                session.last_entry_sequence + 1,
                session.last_entry_sequence + 1 + len(transaction.entries),
            )
        )
        session.entries.extend(
            replace(entry, sequence=sequence)
            for entry, sequence in zip(transaction.entries, sequences, strict=True)
        )
        register_sequences: list[tuple[RegisterRef, int]] = []
        for write in transaction.register_writes:
            if isinstance(write, SetRegister):
                session.registers[write.ref] = RegisterRecord(
                    value=write.value,
                    sequence=commit_sequence,
                )
                register_sequences.append((write.ref, commit_sequence))
            elif isinstance(write, DeleteRegister):
                session.registers.pop(write.ref, None)
                register_sequences.append((write.ref, commit_sequence))
        slim_terminal_operation_meta(session.registers, transaction.register_writes)
        session.commit_sequence = commit_sequence
        return TransactionCommit(
            commit_sequence=commit_sequence,
            appended_sequences=sequences,
            register_sequences=tuple(register_sequences),
        )


def _validate_register_writes(
    session: _Session,
    *,
    entries: Sequence[SessionEntry],
    writes: Sequence[RegisterWrite],
) -> None:
    values = {ref: record.value for ref, record in session.registers.items()}
    for write in writes:
        if isinstance(write, SetRegister):
            values[write.ref] = write.value
        elif isinstance(write, DeleteRegister):
            values.pop(write.ref, None)
    refs = set(values)
    heads = {ref.key for ref in refs if ref.kind == "lane_head"}
    states = {ref.key for ref in refs if ref.kind == "lane_state"}
    if heads != states or LaneId.main().value not in heads:
        raise ValueError("Session registers require complete main and Lane pairs")
    if entries:
        advanced_lanes = {
            write.value.lane_id
            for write in writes
            if isinstance(write, SetRegister)
            and isinstance(write.value, LaneHead)
            and write.value.entry_id == entries[-1].entry_id
        }
        for lane_id in advanced_lanes:
            state = values.get(LaneState(lane_id).ref)
            if isinstance(state, LaneState) and state.archived:
                raise ValueError("an archived Lane is not writable")


def _validate_entries(
    session_id: SessionId,
    session: _Session,
    entries: Sequence[SessionEntry],
) -> None:
    known = {entry.entry_id for entry in session.entries}
    roots = sum(entry.parent_entry_id is None for entry in session.entries)
    for entry in entries:
        if entry.session_id != session_id:
            raise ValueError("transaction Entry belongs to another Session")
        if entry.entry_id in known:
            raise ValueError("transaction Entry identity already exists")
        if entry.parent_entry_id is None:
            if known or roots:
                raise ValueError("only the first Session Entry can be a root")
            roots += 1
        elif entry.parent_entry_id not in known:
            raise ValueError("transaction Entry parent is missing")
        known.add(entry.entry_id)


__all__ = ["MemoryAgentSessionRepository"]
