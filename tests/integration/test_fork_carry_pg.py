# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A fork carries the snapshot its fork point settled at, and keeps carrying it (ADR 0019).

Against PostgreSQL: which snapshot a Run settled at (the nearest one on its chain of parents, its
own first), the head a fork's lane takes from it in its first claim, and that the head is what the
lane's later Runs stand on once the conversation the fork came from is gone and the Session has
moved on.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import asyncpg
import pytest

from dlightrag.adapters.postgres.answer.agentspace import PGAgentspaceStore
from dlightrag.adapters.postgres.runtime.run_store import _WORKSPACE_SNAPSHOT_HISTORY
from dlightrag.engine.agent.run.agentspace import session_heads_root, stage_session_head
from dlightrag.engine.agent.run.execution.agentspace_claim import claim_run_agentspace
from dlightrag.engine.runtime.agentspace import AgentspaceHeadCommit, SessionNotesLimits
from dlightrag.engine.runtime.coordinator import RunSession
from tests.conftest import FingerprintingRunStore
from tests.support.host_sandbox import host_adapter
from tests.support.pg import PG_CONN_KWARGS, drop_database, skip_without_postgres

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

_OWNER = "owner-alpha"
_WORKER = "worker-1"
SESSION = "00000000-0000-7000-8000-000000000001"
FORK_LANE = "fork-1"


@pytest.fixture
async def pool() -> AsyncIterator[Any]:
    await skip_without_postgres()
    name = f"dlightrag_forkcarry_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(**PG_CONN_KWARGS)
    try:
        await admin.execute(f'CREATE DATABASE "{name}"')
    finally:
        await admin.close()
    created = await asyncpg.create_pool(
        **{**PG_CONN_KWARGS, "database": name}, min_size=1, max_size=8
    )
    try:
        yield created
    finally:
        await created.close()
        await drop_database(name)


@pytest.fixture
async def store(pool: Any) -> FingerprintingRunStore:
    created = FingerprintingRunStore(pool=pool)
    await created.initialize()
    return created


async def _claimed(store: FingerprintingRunStore) -> Any:
    claim = await store.claim_next(worker_id=_WORKER)
    assert claim is not None
    return claim


class Conversation:
    """Runs of one Session, created and settled the way the coordinator does, one at a time."""

    def __init__(self, store: FingerprintingRunStore, pool: Any) -> None:
        self.store = store
        self.pool = pool

    def reader(self, run_id: str = "00000000-0000-7000-8000-0000000000aa") -> PGAgentspaceStore:
        return PGAgentspaceStore(
            pool=self.pool,
            owner_id=_OWNER,
            run_id=uuid.UUID(run_id),
            worker_id=_WORKER,
            lease_owner=_WORKER,
            fencing_epoch=0,
        )

    async def create(
        self, *, parent: str | None = None, fork: bool = False, lane: str | None = None
    ) -> str:
        extra: dict[str, Any] = {"agent_session_id": SESSION}
        if parent is not None:
            extra.update(parent_run_id=parent, continuation_kind="fork" if fork else "follow_up")
        if fork:
            extra.update(agent_lane_id=FORK_LANE, source_lane_id="main")
        elif lane is not None:
            extra.update(agent_lane_id=lane)
        request = {"query": "q", "workspaces": ["alpha"], "agent_lane_id": "main", **extra}
        creation = await self.store.create_run(owner_id=_OWNER, request=request)
        async with self.pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO dlightrag_agent_sessions (owner_id, session_id, lease_run_id,"
                " fencing_epoch) VALUES ($1, $2, $3, 1) ON CONFLICT DO NOTHING",
                _OWNER,
                uuid.UUID(SESSION),
                uuid.UUID(creation.run.run_id),
            )
        return creation.run.run_id

    async def settle(
        self,
        run_id: str,
        *,
        lane: str = "main",
        digest: str | None = None,
        expected: str | None = None,
        parent: str | None = None,
    ) -> None:
        """Claim the Run and succeed it, committing a snapshot when a digest is given."""
        claim = await _claimed(self.store)
        assert claim.run.run_id == run_id
        head = (
            AgentspaceHeadCommit(
                session_id=SESSION,
                lane_id=lane,
                head_run_id=run_id,
                manifest_digest=digest * 64,
                expected_head_run_id=expected,
                parent_run_id=parent,
            )
            if digest is not None
            else None
        )
        done = await self.store.finish_success(
            owner_id=_OWNER,
            run_id=run_id,
            worker_id=_WORKER,
            fencing_epoch=claim.run.fencing_epoch,
            result={"answer": "done"},
            workspace_head=head,
        )
        assert done.committed

    async def heads(self) -> dict[str, tuple[str, int]]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT lane_id, head_run_id::text AS run_id, revision"
                " FROM dlightrag_session_workspace_heads WHERE owner_id = $1",
                _OWNER,
            )
        return {str(row["lane_id"]): (str(row["run_id"]), int(row["revision"])) for row in rows}

    async def snapshots(self) -> set[str]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT run_id::text AS run_id FROM dlightrag_session_workspace_snapshots"
                " WHERE owner_id = $1",
                _OWNER,
            )
        return {str(row["run_id"]) for row in rows}


@pytest.fixture
def conversation(store: FingerprintingRunStore, pool: Any) -> Conversation:
    return Conversation(store, pool)


async def _settled_at(conversation: Conversation, run_id: str) -> str | None:
    snapshot = await conversation.reader().load_settled_agentspace_snapshot(
        session_id=SESSION, run_id=run_id
    )
    return None if snapshot is None else snapshot.run_id


async def test_a_run_settles_at_its_own_snapshot_else_the_nearest_one_on_its_chain(
    conversation: Conversation,
) -> None:
    """Nearest wins over older, and a Run's own wins over its ancestors': flipping the order of
    the walk answers the first Run's snapshot for all of these."""
    first = await conversation.create()
    await conversation.settle(first, digest="a")
    second = await conversation.create(parent=first)
    await conversation.settle(second, digest="b", expected=first, parent=first)
    third = await conversation.create(parent=second)
    await conversation.settle(third)
    fourth = await conversation.create(parent=third)
    await conversation.settle(fourth)

    assert await _settled_at(conversation, first) == first
    assert await _settled_at(conversation, second) == second  # its own, not the first's
    assert await _settled_at(conversation, third) == second  # the nearest, not the first's
    assert await _settled_at(conversation, fourth) == second


async def test_a_snapshot_the_session_no_longer_keeps_is_skipped_for_the_next_one_back(
    conversation: Conversation, pool: Any
) -> None:
    """The nearest snapshot the Session still keeps: once the newer one is pruned the walk reaches
    the older one, which is what a Run that started from the newer one is then seeded with."""
    first = await conversation.create()
    await conversation.settle(first, digest="a")
    second = await conversation.create(parent=first)
    await conversation.settle(second, digest="b", expected=first, parent=first)
    third = await conversation.create(parent=second)
    await conversation.settle(third)
    assert await _settled_at(conversation, third) == second

    async with pool.acquire() as conn:
        await conn.execute(
            "DELETE FROM dlightrag_session_workspace_snapshots"
            " WHERE owner_id = $1 AND run_id = $2::uuid",
            _OWNER,
            second,
        )

    assert await _settled_at(conversation, third) == first


async def test_a_forks_claim_gives_its_lane_the_fork_points_snapshot_once(
    conversation: Conversation, pool: Any
) -> None:
    first = await conversation.create()
    await conversation.settle(first, digest="a")
    second = await conversation.create(parent=first)
    await conversation.settle(second)  # a chat turn: no snapshot
    fork_one = await conversation.create(parent=second, fork=True)
    reader = conversation.reader(fork_one)

    adopted = await reader.adopt_fork_point_snapshot(
        session_id=SESSION, lane_id=FORK_LANE, run_id=second
    )

    assert adopted is not None and adopted.run_id == first and adopted.manifest_digest == "a" * 64
    assert await conversation.heads() == {"main": (first, 1), FORK_LANE: (first, 1)}
    # Asked again, the answer is the same and the head is not rewritten.
    again = await reader.adopt_fork_point_snapshot(
        session_id=SESSION, lane_id=FORK_LANE, run_id=second
    )
    assert again == adopted
    assert (await conversation.heads())[FORK_LANE] == (first, 1)


async def test_a_lane_that_has_a_head_keeps_it_when_a_fork_point_is_adopted(
    conversation: Conversation,
) -> None:
    first = await conversation.create()
    await conversation.settle(first, digest="a")
    other = await conversation.create(parent=first, fork=True)
    await conversation.settle(other, lane=FORK_LANE, digest="b", parent=first)
    later = await conversation.create(parent=first, fork=True)

    adopted = await conversation.reader(later).adopt_fork_point_snapshot(
        session_id=SESSION, lane_id=FORK_LANE, run_id=first
    )

    # The answer is still the fork point's snapshot; the lane's own head is what it was.
    assert adopted is not None and adopted.run_id == first
    assert (await conversation.heads())[FORK_LANE] == (other, 1)


async def test_a_fork_point_with_no_snapshot_on_its_chain_writes_no_head(
    conversation: Conversation,
) -> None:
    first = await conversation.create()
    await conversation.settle(first)
    fork_one = await conversation.create(parent=first, fork=True)

    adopted = await conversation.reader(fork_one).adopt_fork_point_snapshot(
        session_id=SESSION, lane_id=FORK_LANE, run_id=first
    )

    assert adopted is None
    assert await conversation.heads() == {}


async def test_the_snapshot_a_fork_lane_stands_on_survives_the_sessions_history_bound(
    conversation: Conversation, store: FingerprintingRunStore, pool: Any
) -> None:
    """A Session keeps its newest snapshots and each lane's head. Without the head, the snapshot a
    fork was seeded from is the oldest and goes once the main line has committed enough more; with
    it, it stays, and the main line's own superseded snapshot, which nothing names, is gone."""
    first = await conversation.create()
    await conversation.settle(first, digest="a")
    await conversation.reader().adopt_fork_point_snapshot(
        session_id=SESSION, lane_id=FORK_LANE, run_id=first
    )

    async def commit(run_id: str, *, after: str) -> None:
        async with pool.acquire() as conn:
            await store._commit_agentspace_head(  # noqa: SLF001 - the terminal write's own step
                conn,
                _OWNER,
                AgentspaceHeadCommit(
                    session_id=SESSION,
                    head_run_id=run_id,
                    manifest_digest="b" * 64,
                    expected_head_run_id=after,
                    parent_run_id=after,
                ),
            )

    tip = first
    committed: list[str] = []
    for _ in range(_WORKSPACE_SNAPSHOT_HISTORY + 1):
        run = str(uuid.uuid7())
        await commit(run, after=tip)
        committed.append(run)
        tip = run

    kept = await conversation.snapshots()
    assert first in kept  # the fork lane's head names it
    assert committed[0] not in kept  # nothing names the main line's second snapshot any more
    assert tip in kept


async def _claim_for(
    run_id: str, claimed_epoch: int, store: PGAgentspaceStore, root: Path, **prepared: Any
) -> Any:
    session = MagicMock(
        owner_id=_OWNER,
        run_id=run_id,
        workspace_epoch=None,
        execution=MagicMock(fencing_epoch=claimed_epoch, workspace_store=store),
        prepared_input={"agent_session_id": SESSION, **prepared},
    )
    return await claim_run_agentspace(
        session=cast(RunSession, session),
        workspace_store=store,
        session_id=SESSION,
        execution_environment="sandbox",
        workspace_root=str(root / "ws"),
        working_dir=str(root / "corpus"),
        session_notes_limits=SessionNotesLimits(),
        execution_adapter=host_adapter(),
    )


def _carried(claimed: Any) -> dict[str, str]:
    workspace = claimed.bound.workspace
    return {
        path.relative_to(workspace).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(workspace.rglob("*"))
        if path.is_file() and path.relative_to(workspace).parts[0] not in {"notes", "skills"}
    }


async def test_a_forks_next_run_starts_from_its_files_after_the_source_conversation_is_deleted(
    conversation: Conversation, pool: Any, store: FingerprintingRunStore, tmp_path: Path
) -> None:
    """The review's repro. The source conversation wrote model.py (run 1) and chatted (run 2); a
    fork at run 2 changed nothing; the source conversation was then deleted, which removes its
    Run rows and keeps the shared Session. The fork's next Run used to walk its parents into the
    deleted rows and start with no files."""
    root = tmp_path
    (root / "corpus").mkdir()
    (root / "ws").mkdir()
    heads_root = session_heads_root((root / "ws").resolve(), _OWNER, SESSION)

    first = await conversation.create()
    first_claim = await _claimed(store)
    workspace = root / "first-epoch"
    workspace.mkdir()
    (workspace / "model.py").write_text("model = 1\n", encoding="utf-8")
    staged = stage_session_head(workspace=workspace, heads_root=heads_root, run_id=first)
    done = await store.finish_success(
        owner_id=_OWNER,
        run_id=first,
        worker_id=_WORKER,
        fencing_epoch=first_claim.run.fencing_epoch,
        result={"answer": "wrote model.py"},
        workspace_head=AgentspaceHeadCommit(
            session_id=SESSION,
            head_run_id=first,
            manifest_digest=staged.manifest_digest,
            expected_head_run_id=None,
            manifest=staged.files,
        ),
    )
    assert done.committed
    second = await conversation.create(parent=first)
    await conversation.settle(second)

    # The fork's first Run: seeded from the first Run's snapshot, which nothing on its own
    # chain of two Runs committed, and it changes nothing.
    fork_one = await conversation.create(parent=second, fork=True)
    fork_claim = await _claimed(store)
    fork_store = PGAgentspaceStore(
        pool=pool,
        owner_id=_OWNER,
        run_id=uuid.UUID(fork_one),
        worker_id=_WORKER,
        lease_owner=_WORKER,
        fencing_epoch=fork_claim.run.fencing_epoch,
    )
    claimed = await _claim_for(
        fork_one,
        fork_claim.run.fencing_epoch,
        fork_store,
        root,
        parent_run_id=second,
        source_lane_id="main",
        agent_lane_id=FORK_LANE,
    )
    assert _carried(claimed) == {"model.py": "model = 1\n"}
    assert claimed.head_target is not None and claimed.head_target.expected_head_run_id == first
    done = await store.finish_success(
        owner_id=_OWNER,
        run_id=fork_one,
        worker_id=_WORKER,
        fencing_epoch=fork_claim.run.fencing_epoch,
        result={"answer": "looked"},
    )
    assert done.committed

    # The source conversation goes: its Runs' rows are deleted, the Session stays for the fork.
    async with pool.acquire() as conn, conn.transaction():
        deletion = await store.delete_runs_in(conn, owner_id=_OWNER, run_ids=[first, second])
    assert deletion.runs == 2 and deletion.sessions == ()
    assert await _settled_at(conversation, fork_one) is None  # the chain is cut: no longer needed

    # The fork's next Run is the lane's follow-up: it stands on the lane's own head.
    fork_two = await conversation.create(parent=fork_one, lane=FORK_LANE)
    follow_claim = await _claimed(store)
    follow_store = PGAgentspaceStore(
        pool=pool,
        owner_id=_OWNER,
        run_id=uuid.UUID(fork_two),
        worker_id=_WORKER,
        lease_owner=_WORKER,
        fencing_epoch=follow_claim.run.fencing_epoch,
    )
    followed = await _claim_for(
        fork_two,
        follow_claim.run.fencing_epoch,
        follow_store,
        root,
        parent_run_id=fork_one,
        agent_lane_id=FORK_LANE,
    )
    assert _carried(followed) == {"model.py": "model = 1\n"}
    assert followed.head_target is not None
    assert followed.head_target.expected_head_run_id == first
