# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The sweep of Session head trees, and a Run's settling, against the real Session rows.

The filesystem rules of the sweep are held in `tests/unit/test_session_head_sweep.py`; here the
question "does this Session still have a row" is answered by PostgreSQL, in a temporary database
and a temporary directory.
"""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import asyncpg
import pytest

from dlightrag.adapters.postgres.answer.agentspace import PGAgentspaceStore
from dlightrag.adapters.postgres.workspace_audit import ExistenceProbe
from dlightrag.engine.agent.run.agentspace import (
    AgentspaceHeadTarget,
    AgentspaceReclaimer,
    RunAgentspace,
    audit_run_agentspaces,
    audit_session_heads,
    run_root,
    session_heads_root,
)
from dlightrag.engine.agent.run.execution.agentspace_claim import stage_run_session_head
from dlightrag.engine.runtime.coordinator import RunSession
from tests.conftest import FingerprintingRunStore
from tests.support.pg import PG_CONN_KWARGS, drop_database, skip_without_postgres

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

_OWNER = "owner-alpha"
_OTHER_OWNER = "owner-beta"
_DAY = 24 * 60 * 60


@pytest.fixture
async def pool() -> AsyncIterator[Any]:
    await skip_without_postgres()
    name = f"dlightrag_headsweep_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(**PG_CONN_KWARGS)
    try:
        await admin.execute(f'CREATE DATABASE "{name}"')
    finally:
        await admin.close()
    created = await asyncpg.create_pool(
        **{**PG_CONN_KWARGS, "database": name}, min_size=1, max_size=4
    )
    try:
        yield created
    finally:
        await created.close()
        await drop_database(name)


@pytest.fixture
async def runs(pool: Any) -> FingerprintingRunStore:
    created = FingerprintingRunStore(pool=pool)
    await created.initialize()
    return created


async def _a_run(runs: FingerprintingRunStore) -> str:
    """One Run row, of whatever kind, which makes the database one that holds Runs."""
    creation = await runs.create_run(
        owner_id=_OWNER, request={"query": "q", "workspaces": ["alpha"], "agent_lane_id": "main"}
    )
    return creation.run.run_id


async def _session_row(pool: Any, owner: str, session_id: str) -> None:
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO dlightrag_agent_sessions (owner_id, session_id, lease_run_id,"
            " fencing_epoch) VALUES ($1, $2::uuid, $3, 1)",
            owner,
            session_id,
            uuid.uuid4(),
        )


def _tree(root: Path, owner: str, session_id: str, *, idle_days: float = 8) -> Path:
    heads = session_heads_root(root, owner, session_id)
    workspace = heads / str(uuid.uuid4()) / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "model.py").write_text("the owner's file", encoding="utf-8")
    moment = time.time() - idle_days * _DAY
    os.utime(heads, (moment, moment))
    return heads


async def test_the_run_store_says_which_sessions_have_a_row_whichever_owner(
    pool: Any, runs: FingerprintingRunStore
) -> None:
    mine, theirs, gone = (str(uuid.uuid4()) for _ in range(3))
    await _session_row(pool, _OWNER, mine)
    await _session_row(pool, _OTHER_OWNER, theirs)

    present = await runs.agent_sessions_present(
        session_ids=[mine, theirs, gone, "not-a-uuid", mine.upper()]
    )

    # An upper-case spelling is the same UUID and reported in its canonical form; a name that is
    # no UUID is no Session.
    assert present == frozenset({mine, theirs})
    assert await runs.agent_sessions_present(session_ids=[]) == frozenset()
    assert await runs.agent_sessions_present(session_ids=["nonsense"]) == frozenset()


async def test_the_sweep_removes_the_trees_of_sessions_with_no_row_and_keeps_the_others(
    tmp_path: Path, pool: Any, runs: FingerprintingRunStore
) -> None:
    root = (tmp_path / "ws").resolve()
    root.mkdir()
    deleted, kept, kept_for_another_owner, recent = (str(uuid.uuid4()) for _ in range(4))
    await _session_row(pool, _OWNER, kept)
    await _session_row(pool, _OTHER_OWNER, kept_for_another_owner)
    orphan = _tree(root, _OWNER, deleted)
    named = _tree(root, _OWNER, kept)
    # A row under a different owner than the path's still names the Session: the id is unique.
    another = _tree(root, _OWNER, kept_for_another_owner)
    young = _tree(root, _OWNER, recent, idle_days=1)

    removed = await AgentspaceReclaimer(root).sweep_orphans(runs)

    assert removed == 1
    assert not orphan.exists()
    assert named.is_dir() and another.is_dir() and young.is_dir()


async def test_the_sweep_finishes_what_a_failed_reclaim_left_behind(
    tmp_path: Path, pool: Any, runs: FingerprintingRunStore
) -> None:
    """The deletion removed the row and its removal of the files failed; the trees are untouched
    from then on, and the sweep collects them once they are old enough."""
    root = (tmp_path / "ws").resolve()
    root.mkdir()
    session_id = str(uuid.uuid4())
    await _session_row(pool, _OWNER, session_id)
    await _session_row(pool, _OTHER_OWNER, str(uuid.uuid4()))  # the database holds other Sessions
    tree = _tree(root, _OWNER, session_id)
    async with pool.acquire() as conn:
        await conn.execute(
            "DELETE FROM dlightrag_agent_sessions WHERE session_id = $1::uuid", session_id
        )

    assert await AgentspaceReclaimer(root).sweep_orphans(runs) == 1
    assert not tree.exists()


async def test_a_database_without_any_session_is_not_taken_for_a_volume_of_orphans(
    tmp_path: Path, pool: Any, runs: FingerprintingRunStore, caplog: pytest.LogCaptureFixture
) -> None:
    """The volume attached to an empty (or the wrong) database: every Session would read as deleted.
    Nothing is removed and the log says why; once the database holds a Session, the tree that has
    no row is judged like any other."""
    root = (tmp_path / "ws").resolve()
    root.mkdir()
    trees = [_tree(root, _OWNER, str(uuid.uuid4())) for _ in range(2)]
    assert await runs.any_agent_session() is False

    with caplog.at_level("WARNING"):
        assert await AgentspaceReclaimer(root).sweep_orphans(runs) == 0

    assert all(tree.is_dir() for tree in trees)
    (record,) = [r for r in caplog.records if "holds no Agent Session" in r.getMessage()]
    assert "2 Session head tree(s)" in record.getMessage()

    await _session_row(pool, _OTHER_OWNER, str(uuid.uuid4()))
    assert await runs.any_agent_session() is True
    assert await AgentspaceReclaimer(root).sweep_orphans(runs) == 2
    assert not any(tree.exists() for tree in trees)


async def test_a_database_without_any_run_is_not_taken_for_a_volume_of_orphan_run_roots(
    tmp_path: Path, runs: FingerprintingRunStore, caplog: pytest.LogCaptureFixture
) -> None:
    """The same gate as the head trees', for the roots named by Run id: a root with no row goes at
    once, so on an empty or wrong database one sweep would take every Run's workspace."""
    from dlightrag.engine.agent.run.agentspace import run_root

    roots = [run_root(tmp_path, _OWNER, str(uuid.uuid4())) for _ in range(2)]
    for root in roots:
        root.mkdir(parents=True)
        (root / "note.txt").write_text("x", encoding="utf-8")
    assert await runs.any_run() is False

    with caplog.at_level("WARNING"):
        assert await AgentspaceReclaimer(tmp_path).sweep_orphans(runs) == 0

    assert all(root.is_dir() for root in roots)
    (record,) = [r for r in caplog.records if "holds no Run" in r.getMessage()]
    assert "2 Agent Workspace run root(s)" in record.getMessage()

    await _a_run(runs)
    assert await runs.any_run() is True
    assert await AgentspaceReclaimer(tmp_path).sweep_orphans(runs) == 2
    assert not any(root.exists() for root in roots)


async def test_a_database_without_any_run_is_not_taken_for_a_volume_of_orphan_stages(
    tmp_path: Path, runs: FingerprintingRunStore, caplog: pytest.LogCaptureFixture
) -> None:
    import datetime

    from dlightrag.application.corpus_admin.mutations import CorpusStageReclaimer

    began = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=3)
    milliseconds = int(began.timestamp() * 1000)
    stale = str(uuid.UUID(int=(milliseconds << 80) | (0x7 << 76) | (0b10 << 62) | 1))
    stage = tmp_path / "default" / ".runs" / stale
    (stage / "sources").mkdir(parents=True)

    with caplog.at_level("WARNING"):
        assert await CorpusStageReclaimer(tmp_path).sweep_orphans(runs) == 0
    assert stage.is_dir()
    assert any("holds no Run" in r.getMessage() for r in caplog.records)

    await _a_run(runs)
    assert await CorpusStageReclaimer(tmp_path).sweep_orphans(runs) == 1
    assert not stage.exists()


def _staging(tmp_path: Path, session_id: str, store: Any) -> tuple[Any, Any, AgentspaceHeadTarget]:
    workspace = tmp_path / "epoch" / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "report.md").write_text("the user's file", encoding="utf-8")
    run = SimpleNamespace(
        run_id=str(uuid.uuid4()), pending_workspace_head=None, execution=MagicMock()
    )
    target = AgentspaceHeadTarget(
        heads_root=session_heads_root(tmp_path / "ws", _OWNER, session_id),
        session_id=session_id,
        expected_head_run_id=None,
    )
    bound = RunAgentspace(
        epoch=1, workspace=workspace, spill_dir=tmp_path / "spill", environment=MagicMock()
    )
    return run, bound, target


@pytest.mark.usefixtures("runs")
async def test_a_run_whose_session_was_deleted_meanwhile_stages_no_head_and_makes_no_directory(
    tmp_path: Path, pool: Any
) -> None:
    """The review's repro: a conversation deleted while its Run was still working. The Run's
    settling used to create the Session's directory again, after the deletion removed it, and
    nothing ever collected it."""
    session_id = str(uuid.uuid4())
    await _session_row(pool, _OWNER, session_id)
    store = PGAgentspaceStore(
        pool=pool,
        owner_id=_OWNER,
        run_id=uuid.uuid4(),
        worker_id="w",
        lease_owner="w",
        fencing_epoch=1,
    )
    run, bound, target = _staging(tmp_path, session_id, store)
    async with pool.acquire() as conn:
        await conn.execute(
            "DELETE FROM dlightrag_agent_sessions WHERE session_id = $1::uuid", session_id
        )

    await stage_run_session_head(
        session=cast(RunSession, run), bound=bound, target=target, workspace_store=store
    )

    assert run.pending_workspace_head is None
    assert not target.heads_root.exists()
    assert not (tmp_path / "ws").exists()


@pytest.mark.usefixtures("runs")
async def test_a_run_whose_session_still_exists_stages_its_head(tmp_path: Path, pool: Any) -> None:
    session_id = str(uuid.uuid4())
    await _session_row(pool, _OWNER, session_id)
    store = PGAgentspaceStore(
        pool=pool,
        owner_id=_OWNER,
        run_id=uuid.uuid4(),
        worker_id="w",
        lease_owner="w",
        fencing_epoch=1,
    )
    run, bound, target = _staging(tmp_path, session_id, store)

    await stage_run_session_head(
        session=cast(RunSession, run), bound=bound, target=target, workspace_store=store
    )

    assert run.pending_workspace_head is not None
    assert (target.heads_root / run.run_id / "workspace" / "report.md").is_file()


@pytest.mark.usefixtures("runs")
async def test_a_session_of_another_owner_is_not_this_runs_session(
    tmp_path: Path, pool: Any
) -> None:
    session_id = str(uuid.uuid4())
    await _session_row(pool, _OTHER_OWNER, session_id)
    store = PGAgentspaceStore(
        pool=pool,
        owner_id=_OWNER,
        run_id=uuid.uuid4(),
        worker_id="w",
        lease_owner="w",
        fencing_epoch=1,
    )

    assert await store.agent_session_present(session_id=session_id) is False


def _probe(pool: Any) -> ExistenceProbe:
    async def run_once(operation: Any) -> Any:
        async with pool.acquire() as conn:
            return await operation(conn)

    return ExistenceProbe(run_once)


async def test_the_audit_reads_run_and_session_rows_from_the_database_and_deletes_nothing(
    tmp_path: Path, pool: Any, runs: FingerprintingRunStore
) -> None:
    root = (tmp_path / "ws").resolve()
    root.mkdir()
    named, orphan_session = str(uuid.uuid4()), str(uuid.uuid4())
    await _session_row(pool, _OWNER, named)
    live_run = await _a_run(runs)
    dead_run = str(uuid.uuid4())
    for run_id in (live_run, dead_run):
        run_root(root, _OWNER, run_id).mkdir(parents=True)
    heads = [_tree(root, _OWNER, named), _tree(root, _OTHER_OWNER, orphan_session, idle_days=0.1)]
    probe = _probe(pool)

    run_roots = await audit_run_agentspaces(workspace_root=root, store=probe)
    session_heads = await audit_session_heads(workspace_root=root, store=probe)

    assert (run_roots.trees, run_roots.orphan_count, run_roots.mismatch) == (2, 1, None)
    assert (session_heads.trees, session_heads.orphan_count, session_heads.mismatch) == (2, 1, None)
    assert session_heads.orphans[0].endswith(orphan_session)
    assert all(head.is_dir() for head in heads) and run_root(root, _OWNER, dead_run).is_dir()


async def test_the_audit_says_when_the_database_holds_no_row_beside_trees(
    tmp_path: Path, pool: Any, runs: FingerprintingRunStore
) -> None:
    root = (tmp_path / "ws").resolve()
    root.mkdir()
    run_root(root, _OWNER, str(uuid.uuid4())).mkdir(parents=True)
    _tree(root, _OWNER, str(uuid.uuid4()))
    probe = _probe(pool)

    run_roots = await audit_run_agentspaces(workspace_root=root, store=probe)
    session_heads = await audit_session_heads(workspace_root=root, store=probe)

    assert run_roots.mismatch is not None and "may not belong together" in run_roots.mismatch
    assert session_heads.mismatch is not None and "holds no Agent Session" in session_heads.mismatch
