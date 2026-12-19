# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a fresh Run's workspace starts from: a branch's head, a fork point, or nothing (ADR 0019).

The claim chooses the snapshot; the store answers which snapshot a Run settled at. These tests
hold the choice, over real staged trees and a store that records what it was asked, and the
settled lookup itself is held against PostgreSQL (`test_answer_runs_pg.py`).
"""

from __future__ import annotations

import datetime
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from dlightrag.engine.agent.run.agentspace import (
    carried_manifest_digest,
    session_heads_root,
    stage_session_head,
)
from dlightrag.engine.agent.run.check_state import PendingOverlay, lane_directory, load_overlay
from dlightrag.engine.agent.run.execution.agentspace_claim import (
    ClaimedAgentspace,
    claim_run_agentspace,
)
from dlightrag.engine.runtime.agentspace import (
    AgentspaceSnapshotRecord,
    SessionAgentspaceHeadRecord,
    SessionNotesLimits,
)
from dlightrag.engine.runtime.coordinator import RunSession
from tests.support.host_sandbox import host_adapter
from tests.support.workspace_store import InMemoryWorkspaceStore

_OWNER = "owner"
_SESSION = "01930000-0000-7000-8000-000000000001"
#: Runs of one conversation, oldest first, and the Run that claims.
_FIRST = "01930000-0000-7000-8000-0000000000a1"
_SECOND = "01930000-0000-7000-8000-0000000000a2"
_THIRD = "01930000-0000-7000-8000-0000000000a3"
_NEW = "01930000-0000-7000-8000-0000000000ff"


class _HeadStore(InMemoryWorkspaceStore):
    """Branch heads and settled snapshots as the claim reads them, and what it asked for."""

    def __init__(
        self,
        *,
        heads: Mapping[str, SessionAgentspaceHeadRecord] | None = None,
        settled: Mapping[str, AgentspaceSnapshotRecord] | None = None,
    ) -> None:
        super().__init__()
        self.heads = dict(heads or {})
        self.settled = dict(settled or {})
        self.asked_for_settled: list[str] = []
        self.adopted: list[tuple[str, str]] = []

    async def load_session_agentspace_head(
        self, *, session_id: str, lane_id: str = "main"
    ) -> SessionAgentspaceHeadRecord | None:
        return self.heads.get(lane_id)

    async def load_settled_agentspace_snapshot(
        self, *, session_id: str, run_id: str
    ) -> AgentspaceSnapshotRecord | None:
        self.asked_for_settled.append(run_id)
        return self.settled.get(run_id)

    async def adopt_fork_point_snapshot(
        self, *, session_id: str, lane_id: str, run_id: str
    ) -> AgentspaceSnapshotRecord | None:
        """What the store does in one statement: answer, and give a head-less lane the answer."""
        self.asked_for_settled.append(run_id)
        snapshot = self.settled.get(run_id)
        if snapshot is not None and lane_id not in self.heads:
            self.heads[lane_id] = SessionAgentspaceHeadRecord(
                session_id=session_id,
                lane_id=lane_id,
                head_run_id=snapshot.run_id,
                manifest_digest=snapshot.manifest_digest,
                revision=1,
                committed_at=datetime.datetime.now(datetime.UTC),
            )
            self.adopted.append((lane_id, snapshot.run_id))
        return snapshot

    async def load_session_snapshot_run_ids(self, *, session_id: str) -> tuple[str, ...]:
        return tuple(snapshot.run_id for snapshot in self.settled.values())


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """The Agent Workspace root the claim resolves, beside a working directory it must not overlap."""
    (tmp_path / "corpus").mkdir()
    (tmp_path / "ws").mkdir()
    return (tmp_path / "ws").resolve()


def _committed(root: Path, run_id: str, files: dict[str, str]) -> AgentspaceSnapshotRecord:
    """A Run's snapshot, staged on disk as the terminal commit leaves it."""
    source = root.parent / f"epoch-of-{run_id}"
    for relative, text in files.items():
        (source / relative).parent.mkdir(parents=True, exist_ok=True)
        (source / relative).write_text(text, encoding="utf-8")
    staged = stage_session_head(
        workspace=source,
        heads_root=session_heads_root(root, _OWNER, _SESSION),
        run_id=run_id,
    )
    return AgentspaceSnapshotRecord(
        session_id=_SESSION,
        run_id=run_id,
        parent_run_id=None,
        manifest_digest=staged.manifest_digest,
    )


def _head_of(snapshot: AgentspaceSnapshotRecord) -> SessionAgentspaceHeadRecord:
    return SessionAgentspaceHeadRecord(
        session_id=_SESSION,
        lane_id="main",
        head_run_id=snapshot.run_id,
        manifest_digest=snapshot.manifest_digest,
        revision=1,
        committed_at=datetime.datetime.now(datetime.UTC),
    )


async def _claim(root: Path, store: _HeadStore, **prepared: Any) -> ClaimedAgentspace:
    session = MagicMock(
        owner_id=_OWNER,
        run_id=_NEW,
        workspace_epoch=None,
        execution=MagicMock(fencing_epoch=1, workspace_store=store),
        prepared_input={"agent_session_id": _SESSION, **prepared},
    )
    return await claim_run_agentspace(
        session=cast(RunSession, session),
        workspace_store=store,
        session_id=_SESSION,
        execution_environment="sandbox",
        workspace_root=str(root),
        working_dir=str(root.parent / "corpus"),
        session_notes_limits=SessionNotesLimits(),
        execution_adapter=host_adapter(),
    )


def _carried(claimed: ClaimedAgentspace) -> dict[str, str]:
    assert claimed.bound is not None
    workspace = claimed.bound.workspace
    return {
        path.relative_to(workspace).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(workspace.rglob("*"))
        if path.is_file() and path.relative_to(workspace).parts[0] not in {"notes", "skills"}
    }


def _fork(fork_point: str) -> dict[str, Any]:
    return {"parent_run_id": fork_point, "source_lane_id": "main", "agent_lane_id": "fork-1"}


@pytest.mark.asyncio
async def test_a_fork_starts_from_its_fork_points_own_snapshot(root: Path) -> None:
    older = _committed(root, _FIRST, {"model.py": "v1"})
    own = _committed(root, _SECOND, {"model.py": "v2", "case.json": "{}"})
    # The branch it forks from has moved on since: the fork point wins, never the newer head.
    newest = _committed(root, _THIRD, {"model.py": "v3"})
    store = _HeadStore(
        heads={"main": _head_of(newest)}, settled={_FIRST: older, _SECOND: own, _THIRD: newest}
    )

    claimed = await _claim(root, store, **_fork(_SECOND))

    assert _carried(claimed) == {"model.py": "v2", "case.json": "{}"}
    assert store.asked_for_settled == [_SECOND]
    assert claimed.head_target is not None
    # What it built on, for its snapshot's lineage and so that an unchanged fork commits nothing.
    assert claimed.head_target.parent_run_id == _SECOND
    assert claimed.head_target.seeded_manifest_digest == own.manifest_digest
    # The fork's lane now has a head, the snapshot it was seeded from, so that is what its first
    # commit replaces; the branch it forked from is untouched.
    assert store.adopted == [("fork-1", _SECOND)]
    assert claimed.head_target.expected_head_run_id == _SECOND
    assert store.heads["main"].head_run_id == _THIRD


@pytest.mark.asyncio
async def test_a_fork_from_a_run_that_committed_nothing_starts_from_the_workspace_that_run_saw(
    root: Path,
) -> None:
    """The Run failed, was cancelled, or left the files as it found them: it settled at what it
    started with, which is the nearest snapshot on its chain of parents. The store resolves the
    chain; here it answers with that ancestor, and the claim seeds from it, not from nothing."""
    ancestor = _committed(root, _FIRST, {"model.py": "v1"})
    # The fork point (_SECOND) has no snapshot of its own; the store resolves it to _FIRST's.
    store = _HeadStore(settled={_SECOND: ancestor})

    claimed = await _claim(root, store, **_fork(_SECOND))

    assert _carried(claimed) == {"model.py": "v1"}
    assert store.asked_for_settled == [_SECOND]
    assert claimed.head_target is not None
    assert claimed.head_target.parent_run_id == _FIRST
    assert claimed.head_target.seeded_manifest_digest == ancestor.manifest_digest
    # The lane's head is the snapshot it settled at, however far back on the chain that was.
    assert store.adopted == [("fork-1", _FIRST)]
    assert claimed.head_target.expected_head_run_id == _FIRST


@pytest.mark.asyncio
async def test_a_fork_whose_chain_never_carried_files_starts_empty(root: Path) -> None:
    store = _HeadStore()

    claimed = await _claim(root, store, **_fork(_SECOND))

    assert _carried(claimed) == {}
    assert claimed.head_target is not None
    assert claimed.head_target.parent_run_id is None
    assert claimed.head_target.seeded_manifest_digest is None
    # Nothing to adopt: the lane has no head, and the first commit on it creates one.
    assert store.adopted == [] and "fork-1" not in store.heads
    assert claimed.head_target.expected_head_run_id is None


@pytest.mark.asyncio
async def test_a_fork_whose_lane_already_has_a_head_writes_none_and_expects_the_one_it_has(
    root: Path,
) -> None:
    """A Run claimed again (its first attempt ended before it settled) finds the head the first
    attempt gave its lane, and the claim moves nothing."""
    own = _committed(root, _SECOND, {"model.py": "v2"})
    taken = SessionAgentspaceHeadRecord(
        session_id=_SESSION,
        lane_id="fork-1",
        head_run_id=_SECOND,
        manifest_digest=own.manifest_digest,
        revision=1,
        committed_at=datetime.datetime.now(datetime.UTC),
    )
    store = _HeadStore(heads={"fork-1": taken}, settled={_SECOND: own})

    claimed = await _claim(root, store, **_fork(_SECOND))

    assert store.adopted == []
    assert store.heads["fork-1"] is taken
    assert claimed.head_target is not None
    assert claimed.head_target.expected_head_run_id == _SECOND
    assert _carried(claimed) == {"model.py": "v2"}


@pytest.mark.asyncio
async def test_a_follow_up_starts_from_its_branchs_head_without_asking_what_its_parent_settled_at(
    root: Path,
) -> None:
    head = _committed(root, _SECOND, {"model.py": "v2"})
    store = _HeadStore(heads={"main": _head_of(head)})

    claimed = await _claim(root, store, parent_run_id=_THIRD, agent_lane_id="main")

    assert _carried(claimed) == {"model.py": "v2"}
    assert store.asked_for_settled == []
    assert claimed.head_target is not None
    assert claimed.head_target.expected_head_run_id == _SECOND
    assert claimed.head_target.parent_run_id == _SECOND


@pytest.mark.asyncio
async def test_a_follow_up_on_a_branch_with_no_head_yet_carries_what_its_parent_settled_at(
    root: Path,
) -> None:
    """A fork whose first Run left the files as it found them committed no head on its branch,
    and the Run that follows it must not start empty because of that."""
    ancestor = _committed(root, _FIRST, {"model.py": "v1"})
    store = _HeadStore(settled={_SECOND: ancestor})

    claimed = await _claim(root, store, parent_run_id=_SECOND, agent_lane_id="fork-1")

    assert _carried(claimed) == {"model.py": "v1"}
    assert store.asked_for_settled == [_SECOND]
    assert claimed.head_target is not None
    # The branch has no head, so the first commit on it is the one that creates it.
    assert claimed.head_target.expected_head_run_id is None
    assert claimed.head_target.parent_run_id == _FIRST


@pytest.mark.asyncio
async def test_a_first_run_of_a_session_starts_empty_and_asks_nothing(root: Path) -> None:
    store = _HeadStore()

    claimed = await _claim(root, store, agent_lane_id="main")

    assert _carried(claimed) == {}
    assert store.asked_for_settled == []


# -- what checks left over a head (ADR 0103 Decision 17) ---------------------------------------------


def _check_left(
    root: Path, head_run_id: str, files: dict[str, str], deleted: tuple[str, ...] = ()
) -> None:
    """The state a check kept over the head ``head_run_id`` of this Session's main lane."""
    heads_root = session_heads_root(root, _OWNER, _SESSION)
    PendingOverlay(
        {relative: text.encode("utf-8") for relative, text in files.items()}, deleted
    ).write(lane_directory(heads_root, "main"), head_run_id)


@pytest.mark.asyncio
async def test_a_continuation_starts_from_its_branchs_head_with_what_checks_left_over_it(
    root: Path,
) -> None:
    head = _committed(root, _FIRST, {"watch/check.py": "v1", "seen.json": "[]"})
    _check_left(root, _FIRST, {"seen.json": '["a"]', "new.txt": "n"}, deleted=("watch/check.py",))
    store = _HeadStore(heads={"main": _head_of(head)}, settled={_FIRST: head})

    claimed = await _claim(root, store, parent_run_id=_FIRST)

    assert _carried(claimed) == {"seen.json": '["a"]', "new.txt": "n"}
    assert claimed.head_target is not None
    # What its own changes are measured against is the head with the checks' files over it: a Run that
    # changes nothing commits nothing and leaves their state where it is, and one that undoes what
    # they left (back to the head's own files) is a change, and commits.
    assert claimed.bound is not None
    assert claimed.head_target.seeded_manifest_digest == carried_manifest_digest(
        claimed.bound.workspace
    )
    assert claimed.head_target.seeded_manifest_digest != head.manifest_digest
    (claimed.bound.workspace / "watch").mkdir(exist_ok=True)
    (claimed.bound.workspace / "watch" / "check.py").write_text("v1")
    (claimed.bound.workspace / "seen.json").write_text("[]")
    (claimed.bound.workspace / "new.txt").unlink()
    assert carried_manifest_digest(claimed.bound.workspace) == head.manifest_digest
    assert (
        carried_manifest_digest(claimed.bound.workspace)
        != claimed.head_target.seeded_manifest_digest
    )


@pytest.mark.asyncio
async def test_what_checks_left_over_an_older_head_is_not_laid_over_the_head_that_replaced_it(
    root: Path,
) -> None:
    older = _committed(root, _FIRST, {"seen.json": "[]"})
    newer = _committed(root, _SECOND, {"seen.json": '["run"]'})
    _check_left(root, _FIRST, {"seen.json": '["check"]'})
    store = _HeadStore(heads={"main": _head_of(newer)}, settled={_FIRST: older, _SECOND: newer})

    claimed = await _claim(root, store, parent_run_id=_SECOND)

    assert _carried(claimed) == {"seen.json": '["run"]'}
    # An overlay over a head that is no longer the lane's is dropped when it is next read.
    assert (
        load_overlay(lane_directory(session_heads_root(root, _OWNER, _SESSION), "main"), _FIRST)
        is None
    )


@pytest.mark.asyncio
async def test_a_fork_does_not_take_what_checks_left_over_another_lanes_head(root: Path) -> None:
    point = _committed(root, _FIRST, {"seen.json": "[]"})
    _check_left(root, _FIRST, {"seen.json": '["check"]'})
    store = _HeadStore(settled={_FIRST: point})

    claimed = await _claim(root, store, **_fork(_FIRST))

    assert _carried(claimed) == {"seen.json": "[]"}


@pytest.mark.asyncio
async def test_check_state_that_cannot_be_read_costs_a_run_the_files_not_the_run(
    root: Path,
) -> None:
    head = _committed(root, _FIRST, {"seen.json": "[]"})
    _check_left(root, _FIRST, {"seen.json": '["a"]'})
    lane = lane_directory(session_heads_root(root, _OWNER, _SESSION), "main")
    # The manifest says the file holds other bytes than it does: the state is dropped, the Run goes on.
    (next(lane.glob("state-*")) / "files" / "seen.json").write_text("tampered", encoding="utf-8")
    store = _HeadStore(heads={"main": _head_of(head)}, settled={_FIRST: head})

    claimed = await _claim(root, store, parent_run_id=_FIRST)

    assert _carried(claimed) == {"seen.json": "[]"}
    assert not list(lane.glob("state-*"))
