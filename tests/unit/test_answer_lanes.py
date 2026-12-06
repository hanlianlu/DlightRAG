# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Where a branch of an Answer's Session opens, and what a Run sees of the Session at its boundary.

A Fork names the head it branched from, and the projection that covers that head. Seeding the new
Lane from the source Lane's tip would hand it a later turn's state, so each of these tells the two
apart.
"""

from datetime import UTC, datetime

import pytest

from dlightrag.engine.agent.run.lanes import (
    ensure_session_lane,
    projection_from_compaction_at,
    reserve_agent_session_boundary,
)
from dlightrag.engine.agent.session.entries import (
    CompactionEntry,
)
from dlightrag.engine.agent.session.fold import project_session_messages
from dlightrag.engine.agent.session.ids import EntryId, LaneId, ProjectionId, SessionId
from dlightrag.engine.agent.session.projection import (
    CompactionSummary,
    ContextProjection,
    projection_source_digest,
)
from dlightrag.engine.agent.session.registers import (
    ContextProjectionRegister,
    LaneHead,
    SetRegister,
)
from dlightrag.engine.agent.session.transactions import RegisterExpectation, SessionTransaction
from dlightrag.engine.runtime.errors import RunExecutionError
from tests.support.in_memory_session_repository import MemoryAgentSessionRepository
from tests.support.session_turns import commit_turn


async def _compact(
    repository: MemoryAgentSessionRepository[None], session_id: SessionId, goal: str
) -> tuple[ContextProjection, EntryId]:
    """Compact everything the main Lane holds into a summary of ``goal``."""
    snapshot = await repository.load(session_id)
    ancestry = snapshot.tree.ancestry(LaneId.main())
    assistant = ancestry[-1]
    head = snapshot.tree.lane(LaneId.main()).head
    projection = ContextProjection(
        projection_id=ProjectionId.new(),
        first_retained_sequence=assistant.sequence + 1,
        covered_through_sequence=assistant.sequence,
        summary=CompactionSummary(goal=goal).canonical_json(),
        covered_through_entry_id=assistant.entry_id,
        first_retained_entry_id=None,
        source_digest=projection_source_digest(
            [entry.entry_id for entry in ancestry if not isinstance(entry, CompactionEntry)]
        ),
    )
    entry = CompactionEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        parent_entry_id=assistant.entry_id,
        projection_id=projection.projection_id,
        summary=projection.summary,
        covered_through_sequence=projection.covered_through_sequence,
        first_retained_sequence=projection.first_retained_sequence,
        covered_through_entry_id=projection.covered_through_entry_id,
        first_retained_entry_id=None,
        source_digest=projection.source_digest,
    )
    register = ContextProjectionRegister(LaneId.main(), projection)
    previous = next(
        (record.sequence for record in snapshot.registers if record.ref == register.ref), None
    )
    await repository.transact(
        session_id=session_id,
        fencing_epoch=1,
        transaction=SessionTransaction.from_parts(
            entries=[entry],
            register_writes=[
                SetRegister(LaneHead(LaneId.main(), entry.entry_id)),
                SetRegister(register),
            ],
            expectations=[
                RegisterExpectation(head.ref, head.sequence),
                RegisterExpectation(register.ref, previous),
            ],
        ),
    )
    return projection, entry.entry_id


async def _seeded_projection(
    repository: MemoryAgentSessionRepository[None], session_id: SessionId, lane: LaneId
) -> ContextProjection:
    forked = await repository.load(session_id)
    return next(
        record.value.projection
        for record in forked.registers
        if isinstance(record.value, ContextProjectionRegister) and record.value.lane_id == lane
    )


async def test_a_fork_opens_at_the_head_it_names_and_not_at_the_source_tip() -> None:
    repository = MemoryAgentSessionRepository[None]()
    session_id = SessionId.new()
    await commit_turn(repository, session_id, "first", "first answer")
    first_head = (await repository.load(session_id)).tree.lane(LaneId.main()).head_entry_id
    assert first_head is not None
    await commit_turn(repository, session_id, "second", "second answer")
    tip = (await repository.load(session_id)).tree.lane(LaneId.main()).head_entry_id
    assert tip is not None and tip != first_head

    fork_lane = LaneId.new()
    await ensure_session_lane(
        repository=repository,
        snapshot=await repository.load(session_id),
        fencing_epoch=1,
        session_id=session_id,
        lane_id=fork_lane,
        source_lane_id=LaneId.main(),
        head_entry_id=first_head,
    )

    forked = await repository.load(session_id)
    assert forked.tree.lane(fork_lane).head_entry_id == first_head
    assert forked.tree.lane(LaneId.main()).head_entry_id == tip


async def test_a_fork_whose_parent_compacted_inherits_that_projection() -> None:
    repository = MemoryAgentSessionRepository[None]()
    session_id = SessionId.new()
    await commit_turn(repository, session_id, "first", "first answer")
    projection, compaction_head = await _compact(repository, session_id, "Keep the decision.")
    rebuilt = projection_from_compaction_at(await repository.load(session_id), compaction_head)
    assert rebuilt == projection

    fork_lane = LaneId.new()
    await ensure_session_lane(
        repository=repository,
        snapshot=await repository.load(session_id),
        fencing_epoch=1,
        session_id=session_id,
        lane_id=fork_lane,
        source_lane_id=LaneId.main(),
        head_entry_id=compaction_head,
        projection=rebuilt,
    )

    assert (await repository.load(session_id)).tree.lane(fork_lane).head_entry_id == compaction_head
    assert await _seeded_projection(repository, session_id, fork_lane) == projection


async def test_the_fork_point_projection_wins_over_the_source_lanes_newer_one() -> None:
    """The point names which projection a branch starts from, not which is newest.

    The source Lane compacts twice; a Fork at a head between them must inherit the first
    projection. Copying the source register, as seeding from the tip would, installs the second.
    """
    repository = MemoryAgentSessionRepository[None]()
    session_id = SessionId.new()
    await commit_turn(repository, session_id, "first", "first answer")
    older, older_head = await _compact(repository, session_id, "Keep the first decision.")
    await commit_turn(repository, session_id, "second", "second answer")
    newer, _ = await _compact(repository, session_id, "Keep the second decision.")
    assert older.projection_id != newer.projection_id

    fork_lane = LaneId.new()
    snapshot = await repository.load(session_id)
    await ensure_session_lane(
        repository=repository,
        snapshot=snapshot,
        fencing_epoch=1,
        session_id=session_id,
        lane_id=fork_lane,
        source_lane_id=LaneId.main(),
        head_entry_id=older_head,
        projection=projection_from_compaction_at(snapshot, older_head),
    )

    seeded = await _seeded_projection(repository, session_id, fork_lane)
    assert seeded.projection_id == older.projection_id
    assert seeded.projection_id != newer.projection_id


async def test_a_branch_refuses_a_projection_from_another_branch() -> None:
    """A branch may only install a projection that covers the head it opens at."""
    repository = MemoryAgentSessionRepository[None]()
    session_id = SessionId.new()
    user, assistant = await commit_turn(repository, session_id, "first", "first answer")
    assert assistant is not None
    foreign = ContextProjection(
        projection_id=ProjectionId.new(),
        first_retained_sequence=3,
        covered_through_sequence=2,
        summary=CompactionSummary(goal="Another branch.").canonical_json(),
        covered_through_entry_id=assistant.entry_id,
        first_retained_entry_id=None,
        source_digest=projection_source_digest([user.entry_id, EntryId.new()]),
    )

    with pytest.raises(RunExecutionError) as raised:
        await ensure_session_lane(
            repository=repository,
            snapshot=await repository.load(session_id),
            fencing_epoch=1,
            session_id=session_id,
            lane_id=LaneId.new(),
            source_lane_id=LaneId.main(),
            head_entry_id=assistant.entry_id,
            projection=foreign,
        )

    assert raised.value.kind == "agent_session_conflict"
    assert "recorded Fork Point" in raised.value.public_message


async def test_the_boundary_a_run_routes_from_observes_a_turn_settled_after_its_first_load() -> (
    None
):
    repository = MemoryAgentSessionRepository[None]()
    session_id = SessionId.new()
    initial = await repository.load(session_id)
    await commit_turn(repository, session_id, "earlier question", "earlier answer")

    boundary = await reserve_agent_session_boundary(
        repository, session_id=session_id, fencing_epoch=1, previous=initial
    )

    assert [
        message["content"] for message in project_session_messages(boundary.tree.ancestry(), None)
    ] == ["earlier question", "earlier answer"]
