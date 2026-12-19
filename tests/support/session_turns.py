# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Turns committed straight to a Session's Lane, for a test whose subject is what a Session holds
and not how a Run wrote it."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from dlightrag.engine.agent.session.effects import ToolResultEntry
from dlightrag.engine.agent.session.entries import (
    AssistantMessageEntry,
    ToolResultMessageEntry,
    UserMessageEntry,
)
from dlightrag.engine.agent.session.ids import AttemptId, EntryId, IntentId, LaneId, SessionId
from dlightrag.engine.agent.session.registers import LaneHead, LaneState, SetRegister
from dlightrag.engine.agent.session.transactions import RegisterExpectation, SessionTransaction
from dlightrag.engine.ai.messages import ToolCall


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


async def commit_tool_exchanges(
    repository: Any,
    session_id: SessionId,
    question: str,
    *,
    exchanges: int = 2,
    fencing_epoch: int = 1,
) -> tuple[UserMessageEntry, list[tuple[AssistantMessageEntry, ToolResultMessageEntry]]]:
    """Commit a question and the tool exchanges an agent made on it, one call and its result each,
    to the end of the main Lane."""
    snapshot = await repository.load(session_id)
    lane_id = LaneId.main()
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
    entries: list[UserMessageEntry | AssistantMessageEntry | ToolResultMessageEntry] = [user]
    made: list[tuple[AssistantMessageEntry, ToolResultMessageEntry]] = []
    previous = user.entry_id
    for index in range(exchanges):
        call = AssistantMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=datetime.now(UTC),
            parent_entry_id=previous,
            content="",
            stop_reason="tool_use",
            tool_calls=(ToolCall(f"call-{index}", "lookup", {"value": str(index)}),),
        )
        result = ToolResultMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=datetime.now(UTC),
            parent_entry_id=call.entry_id,
            result=ToolResultEntry.text(
                tool_name="lookup",
                call_id=f"call-{index}",
                outcome="succeeded",
                text=f"result {index}",
            ),
            intent_id=IntentId.new(),
            source_index=0,
            contract_version=1,
            input_schema_digest="a" * 64,
            replay_policy="never",
            attempt_id=AttemptId.new(),
            effective_input_digest="b" * 64,
        )
        entries.extend((call, result))
        made.append((call, result))
        previous = result.entry_id
    moved = LaneHead(lane_id, previous)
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
    return user, made


__all__ = ["commit_tool_exchanges", "commit_turn"]
