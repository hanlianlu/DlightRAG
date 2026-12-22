# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The sweep of Session head trees whose Session row is gone.

A deletion removes a Session's head trees after its transaction commits, so a crash or a failed
removal leaves a tree nothing names, and a Run still working when its Session was deleted can stage
one again. The orphan sweep collects them, and only the ones it can prove: canonical names all the
way down, no link on the path, no row for the Session whichever owner, and untouched for the tree
clock. Every test runs in a temporary directory.
"""

from __future__ import annotations

import datetime
import os
import time
import uuid
from collections.abc import Sequence
from pathlib import Path

import pytest

from dlightrag.engine.agent.run.agentspace import (
    AgentspaceIntegrityError,
    AgentspaceReclaimer,
    audit_session_heads,
    list_session_head_trees,
    owner_shard,
    owner_tag,
    reclaim_discovered_session_heads,
    session_heads_root,
)
from tests.support.sweep_store import SweepStoreRows

pytestmark = pytest.mark.asyncio

_OWNER = "a" * 64
_OTHER_OWNER = "b" * 64
_DAY = 24 * 60 * 60


class _Store(SweepStoreRows):
    """The reads the sweep makes: no Run row anywhere, and the Sessions that have a row.

    The database is not empty unless a test says so: it holds some Session besides the ones a test
    names, which is how a database that belongs to the volume looks when a tree has no row.
    """

    def __init__(
        self, *present: str, fail: bool = False, fail_any: bool = False, empty: bool = False
    ) -> None:
        self.present = set(present)
        self.fail = fail  # the page read fails
        self.fail_any = fail_any  # the question whether any Session exists fails
        self.empty = empty
        self.asked: list[list[str]] = []
        self.asked_any = 0

    async def any_agent_session(self) -> bool:
        self.asked_any += 1
        if self.fail_any:
            raise RuntimeError("database down")
        return not self.empty

    async def get_run_global(self, *, run_id: str) -> object | None:
        return None

    async def agent_sessions_present(self, *, session_ids: Sequence[str]) -> frozenset[str]:
        self.asked.append(list(session_ids))
        if self.fail:
            raise RuntimeError("database down")
        return frozenset(self.present & set(session_ids))


def _session() -> str:
    return str(uuid.uuid4())


def _tree(root: Path, owner: str, session: str, *, idle_days: float = 8) -> Path:
    """One Session's head tree with a file in it, last modified ``idle_days`` ago."""
    heads = session_heads_root(root, owner, session)
    workspace = heads / str(uuid.uuid4()) / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "model.py").write_text("the owner's file", encoding="utf-8")
    _age(heads, idle_days)
    return heads


def _age(path: Path, days: float) -> None:
    moment = time.time() - days * _DAY
    os.utime(path, (moment, moment), follow_symlinks=False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "ws").mkdir()
    return (tmp_path / "ws").resolve()


async def test_an_old_tree_whose_session_has_no_row_is_removed_and_nothing_else(
    root: Path,
) -> None:
    gone, kept, newcomer = _session(), _session(), _session()
    orphan = _tree(root, _OWNER, gone)
    named = _tree(root, _OWNER, kept)
    neighbour = _tree(root, _OTHER_OWNER, newcomer)
    store = _Store(kept, newcomer)

    removed = await AgentspaceReclaimer(root).sweep_orphans(store)

    assert removed == 1
    assert not orphan.exists()
    assert named.is_dir() and neighbour.is_dir()
    # The owner's own directory and the shard are untouched: only the Session's tree goes.
    assert orphan.parent.is_dir() and orphan.parent.parent.is_dir()


async def test_a_database_with_no_session_at_all_sweeps_no_head_tree_and_says_why(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The volume may be attached to an empty or wrong database, or restored without its database:
    then every Session reads as deleted, and the trees are what a restore needs. The sweep removes
    nothing and counts what it left."""
    trees = [_tree(root, _OWNER, _session(), idle_days=400) for _ in range(3)]
    trees.append(_tree(root, _OTHER_OWNER, _session()))
    store = _Store(empty=True)

    with caplog.at_level("WARNING"):
        removed = await AgentspaceReclaimer(root, page_size=2).sweep_orphans(store)

    assert removed == 0
    assert all(tree.is_dir() for tree in trees)
    assert store.asked == []  # it never got as far as judging a tree
    (record,) = [r for r in caplog.records if "holds no Agent Session" in r.getMessage()]
    assert record.levelname == "WARNING"
    assert "4 Session head tree(s)" in record.getMessage()  # across pages, not the first page's


async def test_a_tree_with_no_row_goes_when_the_database_holds_other_sessions(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The same tree, the same age: the database is not empty, so no row means deleted."""
    tree = _tree(root, _OWNER, _session(), idle_days=400)
    store = _Store(_session())

    with caplog.at_level("WARNING"):
        removed = await AgentspaceReclaimer(root).sweep_orphans(store)

    assert removed == 1 and not tree.exists()
    assert store.asked_any == 1
    assert not [r for r in caplog.records if "holds no Agent Session" in r.getMessage()]


async def test_a_volume_with_no_trees_to_judge_never_asks_whether_the_database_is_empty(
    root: Path,
) -> None:
    """The gate is a question about trees that would be judged: a young tree, or none, asks none."""
    _tree(root, _OWNER, _session(), idle_days=1)
    store = _Store(empty=True)

    assert await AgentspaceReclaimer(root).sweep_orphans(store) == 0
    assert store.asked_any == 0


async def test_a_database_that_cannot_say_whether_it_holds_sessions_sweeps_nothing(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    tree = _tree(root, _OWNER, _session())
    broken = _Store(fail_any=True)

    with caplog.at_level("WARNING"):
        assert await AgentspaceReclaimer(root).sweep_orphans(broken) == 0

    assert tree.is_dir() and broken.asked == []
    assert any("Failed to read Agent Sessions before" in r.getMessage() for r in caplog.records)
    # The next sweep, with a database that answers, judges it.
    assert await AgentspaceReclaimer(root).sweep_orphans(_Store()) == 1


async def test_a_tree_whose_session_still_has_a_row_is_kept_however_old(root: Path) -> None:
    session = _session()
    tree = _tree(root, _OWNER, session, idle_days=400)

    assert await AgentspaceReclaimer(root).sweep_orphans(_Store(session)) == 0
    assert tree.is_dir()


async def test_a_row_of_any_owner_keeps_the_tree(root: Path) -> None:
    """Existence is asked by the Session id alone, which is unique: the owner is only a hash in the
    path, and a row under another owner is still a reason not to delete."""
    session = _session()
    tree = _tree(root, _OWNER, session)

    asked = _Store(session)
    assert await AgentspaceReclaimer(root).sweep_orphans(asked) == 0
    assert tree.is_dir() and asked.asked == [[session]]


async def test_a_tree_touched_inside_the_tree_clock_is_left_for_a_later_sweep(
    root: Path,
) -> None:
    """A claim or a settling may still be about to write it: nothing under a week is judged."""
    recent = _tree(root, _OWNER, _session(), idle_days=3)
    store = _Store()

    assert await AgentspaceReclaimer(root).sweep_orphans(store) == 0
    assert recent.is_dir()
    assert store.asked == []  # not even a database question for a tree it may not touch


async def test_the_clock_is_the_trees_own_and_a_clock_in_the_future_never_removes(
    root: Path,
) -> None:
    tree = _tree(root, _OWNER, _session(), idle_days=8)
    clock = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=30)

    assert await AgentspaceReclaimer(root, now=lambda: clock).sweep_orphans(_Store()) == 0
    assert tree.is_dir()


@pytest.mark.parametrize(
    "name",
    [
        "session-1",
        "not-a-uuid",
        # Literals, not generated ones: parametrized ids must be the same in every pytest-xdist worker.
        "3F2504E0-4F89-41D3-9A0C-0305E82C3301",
        "3f2504e04f8941d39a0c0305e82c3301",
        "{3f2504e0-4f89-41d3-9a0c-0305e82c3301}",
        ".staging-x",
        ".blobs",
    ],
)
async def test_a_session_directory_whose_name_is_not_a_canonical_id_is_left(
    root: Path, name: str
) -> None:
    heads = session_heads_root(root, _OWNER, _session()).parent
    odd = heads / name
    (odd / "run" / "workspace").mkdir(parents=True)
    _age(odd, 30)
    store = _Store()

    assert await AgentspaceReclaimer(root).sweep_orphans(store) == 0
    assert odd.is_dir() and store.asked == []


async def test_a_shard_or_owner_tag_that_is_not_canonical_is_not_entered(root: Path) -> None:
    session = _session()
    kept: list[Path] = []
    for shard, tag in (
        ("zz", owner_tag(_OWNER)),  # not two hex digits
        ("abc", owner_tag(_OWNER)),
        (owner_shard(_OWNER), "owner-tag"),  # not sixteen
        (owner_shard(_OWNER), owner_tag(_OWNER).upper()),
        (owner_shard(_OWNER), owner_tag(_OWNER) + "0"),
    ):
        tree = root / shard / tag / "_session-heads" / session
        (tree / "run" / "workspace").mkdir(parents=True)
        _age(tree, 30)
        kept.append(tree)
    elsewhere = root / owner_shard(_OWNER) / owner_tag(_OWNER) / "not-session-heads" / session
    (elsewhere / "run").mkdir(parents=True)
    _age(elsewhere, 30)
    kept.append(elsewhere)
    store = _Store()

    assert await AgentspaceReclaimer(root).sweep_orphans(store) == 0
    assert all(path.is_dir() for path in kept) and store.asked == []


@pytest.mark.parametrize("linked_level", ["session", "heads", "tag", "shard"])
async def test_a_link_is_never_followed_at_any_level(
    root: Path, tmp_path: Path, linked_level: str
) -> None:
    """Each level the sweep walks may be a link an attacker or a mistake left: none is entered, and
    what a link points at, outside the root, is never touched, even an old orphan tree inside it."""
    outside = tmp_path / "outside"
    shard, tag = owner_shard(_OWNER), owner_tag(_OWNER)
    # A tree laid out exactly like a real one, whose Session has no row and is long idle.
    real = _tree(outside, _OWNER, _session())
    target = {
        "session": real,
        "heads": real.parent,
        "tag": real.parent.parent,
        "shard": real.parent.parent.parent,
    }[linked_level]
    here = {
        "session": root / shard / tag / "_session-heads" / real.name,
        "heads": root / shard / tag / "_session-heads",
        "tag": root / shard / tag,
        "shard": root / shard,
    }[linked_level]
    here.parent.mkdir(parents=True, exist_ok=True)
    here.symlink_to(target, target_is_directory=True)
    _age(here, 30)  # the link itself is old too, so only not following it keeps it
    store = _Store()

    assert await AgentspaceReclaimer(root).sweep_orphans(store) == 0

    assert here.is_symlink()
    assert (real / next(real.iterdir()).name / "workspace" / "model.py").is_file()
    assert store.asked == []


async def test_a_workspace_root_that_is_a_link_or_missing_is_not_swept(
    tmp_path: Path,
) -> None:
    real = tmp_path / "real"
    _tree(real, _OWNER, _session())
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)

    assert await AgentspaceReclaimer(link).sweep_orphans(_Store()) == 0
    assert await AgentspaceReclaimer(tmp_path / "missing").sweep_orphans(_Store()) == 0
    assert len(list(real.rglob("model.py"))) == 1


async def test_a_page_the_database_cannot_answer_is_left_whole_and_the_sweep_goes_on(
    root: Path,
) -> None:
    """Not knowing is not a reason to delete: the trees stay, the failure is logged, and the next
    sweep asks again."""
    tree = _tree(root, _OWNER, _session())
    broken = _Store(fail=True)

    assert await AgentspaceReclaimer(root).sweep_orphans(broken) == 0
    assert tree.is_dir() and broken.asked != []
    assert await AgentspaceReclaimer(root).sweep_orphans(_Store()) == 1
    assert not tree.exists()


async def test_the_sweep_reads_in_pages_and_judges_each_tree(root: Path) -> None:
    sessions = sorted(_session() for _ in range(5))
    trees = {session: _tree(root, _OWNER, session) for session in sessions}
    store = _Store(sessions[1], sessions[3])

    removed = await AgentspaceReclaimer(root, page_size=2).sweep_orphans(store)

    assert removed == 3
    assert {session for session, tree in trees.items() if tree.exists()} == {
        sessions[1],
        sessions[3],
    }
    assert [len(page) for page in store.asked] == [2, 2, 1]


async def test_a_tree_modified_after_it_was_listed_is_not_removed(root: Path) -> None:
    """The removal re-checks the clock itself: a Run that wrote into the tree between the listing
    and the removal keeps it."""
    session = _session()
    tree = _tree(root, _OWNER, session)
    cutoff = time.time() - 7 * _DAY
    (listed,) = list_session_head_trees(root, modified_before=cutoff)
    assert listed == tree
    _age(tree, 0)

    assert reclaim_discovered_session_heads(root, listed, modified_before=cutoff) is False
    assert tree.is_dir()


async def test_a_path_that_is_not_a_session_head_tree_is_refused_not_removed(
    root: Path, tmp_path: Path
) -> None:
    session = _session()
    tree = _tree(root, _OWNER, session)
    cutoff = time.time() + _DAY
    for refused in (
        root,
        root / owner_shard(_OWNER),
        tree.parent,  # `_session-heads` itself
        tree / next(tree.iterdir()).name,  # a tree inside the Session's
        tmp_path,  # outside the root
        tree.parent / "session-1",
    ):
        with pytest.raises(AgentspaceIntegrityError):
            reclaim_discovered_session_heads(root, refused, modified_before=cutoff)
    assert tree.is_dir()


async def test_a_listed_directory_that_became_a_link_is_not_removed(
    root: Path, tmp_path: Path
) -> None:
    session = _session()
    tree = _tree(root, _OWNER, session)
    cutoff = time.time() - 7 * _DAY
    (listed,) = list_session_head_trees(root, modified_before=cutoff)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "kept.txt").write_text("kept", encoding="utf-8")
    _age(outside, 30)
    for child in sorted(tree.rglob("*"), reverse=True):
        child.rmdir() if child.is_dir() else child.unlink()
    tree.rmdir()
    tree.symlink_to(outside, target_is_directory=True)

    assert reclaim_discovered_session_heads(root, listed, modified_before=cutoff) is False
    assert (outside / "kept.txt").is_file() and tree.is_symlink()


async def test_a_tree_with_a_link_inside_is_removed_without_following_it(
    root: Path, tmp_path: Path
) -> None:
    session = _session()
    tree = _tree(root, _OWNER, session)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "kept.txt").write_text("kept", encoding="utf-8")
    (tree / "link").symlink_to(outside, target_is_directory=True)
    _age(tree, 8)

    assert await AgentspaceReclaimer(root).sweep_orphans(_Store()) == 1

    assert not tree.exists()
    assert (outside / "kept.txt").read_text(encoding="utf-8") == "kept"


async def test_the_audit_reports_every_tree_no_session_names_whatever_its_age_and_deletes_none(
    root: Path,
) -> None:
    """The sweep waits out the tree clock; the operator's look does not, and removes nothing."""
    named, old_orphan, young_orphan = _session(), _session(), _session()
    trees = [
        _tree(root, _OWNER, named),
        _tree(root, _OWNER, old_orphan),
        _tree(root, _OTHER_OWNER, young_orphan, idle_days=0.1),
    ]

    report = await audit_session_heads(workspace_root=root, store=_Store(named), sample=1)

    assert (report.trees, report.orphan_count, report.unreadable) == (3, 2, 0)
    assert len(report.orphans) == 1 and report.mismatch is None
    assert all(tree.is_dir() for tree in trees)
    assert (
        await AgentspaceReclaimer(root).sweep_orphans(_Store(named)) == 1
    )  # the clock spares the young one


async def test_the_audit_says_when_the_database_holds_no_session_beside_head_trees(
    root: Path,
) -> None:
    trees = [_tree(root, _OWNER, _session()) for _ in range(2)]

    report = await audit_session_heads(workspace_root=root, store=_Store(empty=True))

    assert report.orphan_count == 2
    assert report.mismatch is not None
    assert "holds no Agent Session" in report.mismatch
    assert "2 Session head tree(s)" in report.mismatch
    assert all(tree.is_dir() for tree in trees)


async def test_the_audit_counts_the_trees_of_a_page_it_could_not_judge_as_unreadable(
    root: Path,
) -> None:
    _tree(root, _OWNER, _session())

    report = await audit_session_heads(workspace_root=root, store=_Store(fail=True))

    assert (report.trees, report.orphan_count, report.unreadable) == (1, 0, 1)


async def test_the_sweep_honors_a_live_tree_retention_override_and_falls_back_on_error(
    root: Path,
) -> None:
    three_day_orphan = _tree(root, _OWNER, _session(), idle_days=3)
    store = _Store()
    days = 7

    async def retention() -> datetime.timedelta:
        return datetime.timedelta(days=days)

    reclaimer = AgentspaceReclaimer(root, tree_retention=retention)
    assert await reclaimer.sweep_orphans(store) == 0
    assert three_day_orphan.is_dir()

    days = 2
    assert await reclaimer.sweep_orphans(store) == 1
    assert not three_day_orphan.exists()

    # An unreadable policy falls back cleanly to the 7-day code default without failing the sweep.
    eight_day_orphan = _tree(root, _OWNER, _session(), idle_days=8)
    young_orphan = _tree(root, _OWNER, _session(), idle_days=3)

    async def broken_retention() -> datetime.timedelta:
        raise RuntimeError("policy unreadable")

    fallback_reclaimer = AgentspaceReclaimer(root, tree_retention=broken_retention)
    assert await fallback_reclaimer.sweep_orphans(store) == 1
    assert not eight_day_orphan.exists()
    assert young_orphan.is_dir()
