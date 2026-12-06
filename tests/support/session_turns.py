# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Turns committed straight to a Session's Lane, for a test whose subject is what a Session holds
and not how a Run wrote it."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from dlightrag.engine.agent.session.entries import AssistantMessageEntry, UserMessageEntry
from dlightrag.engine.agent.session.ids import EntryId, LaneId, SessionId
from dlightrag.engine.agent.session.registers import LaneHead, LaneState, SetRegister
from dlightrag.engine.agent.session.transactions import RegisterExpectation, SessionTransaction


async def commit_turn(
    repository: Any,
    session_id: SessionId,
    question: str,
    answer: str | None = None,
    *,
    lane_id: LaneId = LaneId.main(),
    fencing_epoch: int = 1,
) -> tuple[UserMessageEntry, AssistantMessageEntry | None]:
    """Commit a question at the end of the Lane, and its answer when it has one."""
    snapshot = await repository.load(session_id)
    try:
        head = snapshot.tree.lane(lane_id).head
        parent = snapshot.tree.lane(lane_id).head_entry_id
    except KeyError:
        head, parent = None, None
    user = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        parent_entry_id=parent,
        content=question,
    )
    entries: list[UserMessageEntry | AssistantMessageEntry] = [user]
    assistant = None
    if answer is not None:
        assistant = AssistantMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=datetime.now(UTC),
            parent_entry_id=user.entry_id,
            content=answer,
            stop_reason="stop",
        )
        entries.append(assistant)
    moved = LaneHead(lane_id, entries[-1].entry_id)
    writes: list[Any] = [SetRegister(moved)]
    expectations = [RegisterExpectation(moved.ref, head.sequence if head else None)]
    if head is None:
        state = LaneState(lane_id)
        writes.append(SetRegister(state))
        expectations.append(RegisterExpectation(state.ref, None))
    await repository.transact(
        session_id=session_id,
        fencing_epoch=fencing_epoch,
        transaction=SessionTransaction.from_parts(
            entries=entries, register_writes=writes, expectations=expectations
        ),
    )
    return user, assistant


__all__ = ["commit_turn"]
