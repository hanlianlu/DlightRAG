# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Epoch workspace bind creates a rooted environment and can copy a prior epoch."""

import datetime
import hashlib
import logging
import shutil
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dlightrag.engine.agent.environment.agentspace import AgentspaceEnvironment
from dlightrag.engine.agent.environment.execution import SandboxExecutionAdapter
from dlightrag.engine.agent.environment.layers import DeclaredLayers
from dlightrag.engine.agent.environment.sandbox import SandboxBinding
from dlightrag.engine.agent.run import agentspace as agentspace_module
from dlightrag.engine.agent.run.agentspace import (
    AgentspaceIntegrityError,
    AgentspaceReclaimer,
    AgentspaceUnavailable,
    agentspace_reclaimer,
    copy_epoch_verified,
    epoch_paths,
    materialize_session_notes,
    owner_shard,
    reclaim_discovered_run_root,
    reclaim_run_agentspace,
    run_root,
    session_heads_root,
    write_spill_file,
)
from dlightrag.engine.agent.run.session_notes import SessionNotesPlane
from dlightrag.engine.runtime.agentspace import CommittedSpillRecord, SessionNoteRecord
from dlightrag.engine.runtime.coordinator import LeaseLostError
from dlightrag.engine.runtime.records import DeletedRun, DeletedSession, RunDeletion
from dlightrag.engine.runtime.settlements import InventoryPathRecord
from tests.support.host_sandbox import HostSandboxProvider, bind_run_agentspace
from tests.support.sweep_store import SweepStoreRows
from tests.support.workspace_store import InMemoryWorkspaceStore


class RecordingWorkspaceStore(InMemoryWorkspaceStore):
    def __init__(self) -> None:
        super().__init__()
        self.page_calls: list[tuple[str | None, int]] = []
        self.returned_page_sizes: list[int] = []
        self.returned_resource_ids: list[str] = []

    async def load_spills_page(
        self, *, after_resource_id: str | None, limit: int
    ) -> tuple[CommittedSpillRecord, ...]:
        page = await super().load_spills_page(after_resource_id=after_resource_id, limit=limit)
        self.page_calls.append((after_resource_id, limit))
        self.returned_page_sizes.append(len(page))
        self.returned_resource_ids.extend(spill.resource_id for spill in page)
        return page


class BrokenPageWorkspaceStore(InMemoryWorkspaceStore):
    def __init__(self, page: tuple[CommittedSpillRecord, ...]) -> None:
        super().__init__()
        self.page = page

    async def load_spills_page(
        self, *, after_resource_id: str | None, limit: int
    ) -> tuple[CommittedSpillRecord, ...]:
        return self.page


class FailingPageWorkspaceStore(InMemoryWorkspaceStore):
    async def load_spills_page(
        self, *, after_resource_id: str | None, limit: int
    ) -> tuple[CommittedSpillRecord, ...]:
        raise RuntimeError("page fetch failed")


def _spill(resource_id: str, content: bytes) -> CommittedSpillRecord:
    return CommittedSpillRecord(
        resource_id=resource_id,
        content_digest=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        session_id="session",
        intent_id="intent",
    )


async def _seed_spills(
    root: Path, store: InMemoryWorkspaceStore, resource_ids: list[str]
) -> dict[str, bytes]:
    workspace, spill_dir = epoch_paths(root, 1)
    workspace.mkdir(parents=True, exist_ok=True)
    spill_dir.mkdir(parents=True, exist_ok=True)
    contents: dict[str, bytes] = {}
    for resource_id in resource_ids:
        content = f"content for {resource_id}".encode()
        contents[resource_id] = content
        (spill_dir / f"{resource_id}.txt").write_bytes(content)
        store.spills.append(_spill(resource_id, content))
    return contents


def _assert_no_temp_recovery_tree(root: Path, destination: int) -> None:
    epochs = root / "epochs"
    assert not (epochs / str(destination)).exists()
    assert list(epochs.glob(f".tmp-{destination}-*")) == []


@pytest.mark.asyncio
async def test_binding_opens_the_runs_sandbox_for_its_claim_with_its_pinned_egress(
    tmp_path: Path,
) -> None:
    """The sandbox belongs to the claim: its Run, its fencing epoch and the egress it was accepted with.

    A recovered attempt binds at a later epoch and opens a sandbox of its own, which is what lets
    the sweeper tell the earlier attempt's sandbox from the one in use (ADR 0122).
    """
    provider = HostSandboxProvider()
    bound = await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id="owner",
        run_id="run-sandboxed",
        fencing_epoch=3,
        recorded_epoch=None,
        store=InMemoryWorkspaceStore(),
        execution_adapter=SandboxExecutionAdapter(DeclaredLayers(), provider),
        egress="allowlist",
    )

    [spec] = provider.opened
    assert spec.binding == SandboxBinding(
        run_id="run-sandboxed", owner_id="owner", fencing_epoch=3, egress="allowlist"
    )
    assert spec.workspace == bound.workspace.resolve()
    assert isinstance(bound.environment, AgentspaceEnvironment)


@pytest.mark.asyncio
async def test_first_bind_creates_workspace_and_handoffs(tmp_path: Path) -> None:
    store = InMemoryWorkspaceStore()
    bound = await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id="owner",
        run_id="run-1",
        fencing_epoch=3,
        recorded_epoch=None,
        store=store,
    )
    assert bound.epoch == 3
    assert (bound.workspace / "artifacts").is_dir()
    # The carried plane is created with the other two: a Run that never creates the
    # directory itself still sees the one place a later step can read a value again.
    assert (bound.workspace / "notes").is_dir()
    assert (bound.workspace / "tmp").is_dir()
    assert store.workspace_epoch == 3
    write_spill_file(bound.spill_dir, "res_1", "overflow")
    assert (bound.spill_dir / "res_1.txt").read_text(encoding="utf-8") == "overflow"


@pytest.mark.asyncio
async def test_first_bind_reclaims_only_exact_older_claim_local_temps(tmp_path: Path) -> None:
    root = run_root(tmp_path, "owner", "run-temps")
    epochs = root / "epochs"
    epochs.mkdir(parents=True)
    stale_names = [
        ".tmp-1-00000000000000000000000000000000",
        ".tmp-2-abcdefabcdefabcdefabcdefabcdefab",
    ]
    for name in stale_names:
        nested = epochs / name / "nested" / "deeper"
        nested.mkdir(parents=True)
        (nested / "orphan.txt").write_text("remove", encoding="utf-8")

    preserved_names = [
        ".tmp-3-11111111111111111111111111111111",
        ".tmp-4-22222222222222222222222222222222",
        ".tmp-0-33333333333333333333333333333333",
        ".tmp-01-44444444444444444444444444444444",
        ".tmp-1-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        ".tmp-1-short",
        ".tmp-other",
        ".unrelated",
    ]
    # A numbered epoch below this attempt is residue: the Run's row records no epoch,
    # so an interrupted bind left it, and fencing generations only grow.
    residue_name = "1"
    for name in preserved_names:
        preserved = epochs / name
        preserved.mkdir()
        (preserved / "keep.txt").write_text("keep", encoding="utf-8")

    residue = epochs / residue_name
    residue.mkdir()
    (residue / "keep.txt").write_text("residue", encoding="utf-8")

    other_root = run_root(tmp_path, "owner", "other-run")
    other_temp = other_root / "epochs" / ".tmp-1-55555555555555555555555555555555"
    other_temp.mkdir(parents=True)
    (other_temp / "outside-claim.txt").write_text("keep", encoding="utf-8")

    await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id="owner",
        run_id="run-temps",
        fencing_epoch=3,
        recorded_epoch=None,
        store=InMemoryWorkspaceStore(),
    )

    assert all(not (epochs / name).exists() for name in stale_names)
    assert not (epochs / residue_name).exists()
    assert all(
        (epochs / name / "keep.txt").read_text(encoding="utf-8") == "keep"
        for name in preserved_names
    )
    assert other_temp.is_dir()
    assert (other_temp / "outside-claim.txt").read_text(encoding="utf-8") == "keep"


@pytest.mark.asyncio
async def test_recover_copies_prior_epoch(tmp_path: Path) -> None:
    store = InMemoryWorkspaceStore(workspace_epoch=1)
    first = await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id="owner",
        run_id="run-1",
        fencing_epoch=1,
        recorded_epoch=1,
        store=store,
    )
    (first.workspace / "notes.txt").write_text("keep", encoding="utf-8")
    stale_temp = (
        run_root(tmp_path, "owner", "run-1") / "epochs" / ".tmp-1-66666666666666666666666666666666"
    )
    (stale_temp / "nested").mkdir(parents=True)
    (stale_temp / "nested" / "orphan.txt").write_text("remove", encoding="utf-8")
    recovered = await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id="owner",
        run_id="run-1",
        fencing_epoch=2,
        recorded_epoch=1,
        store=store,
    )
    assert recovered.epoch == 2
    assert (recovered.workspace / "notes.txt").read_text(encoding="utf-8") == "keep"
    assert store.workspace_epoch == 2
    assert not stale_temp.exists()
    assert first.workspace.exists() is False or recovered.workspace != first.workspace


@pytest.mark.asyncio
async def test_stale_temp_symlinks_are_unlinked_without_touching_their_targets(
    tmp_path: Path,
) -> None:
    root = run_root(tmp_path, "owner", "run-symlink-temp")
    epochs = root / "epochs"
    epochs.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep", encoding="utf-8")
    stale_link = epochs / ".tmp-1-77777777777777777777777777777777"
    stale_link.symlink_to(outside, target_is_directory=True)
    stale_tree = epochs / ".tmp-2-88888888888888888888888888888888"
    stale_tree.mkdir()
    (stale_tree / "outside-link").symlink_to(outside, target_is_directory=True)

    await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id="owner",
        run_id="run-symlink-temp",
        fencing_epoch=3,
        recorded_epoch=None,
        store=InMemoryWorkspaceStore(),
    )

    assert not stale_link.exists()
    assert not stale_link.is_symlink()
    assert not stale_tree.exists()
    assert (outside / "keep.txt").read_text(encoding="utf-8") == "keep"


@pytest.mark.asyncio
async def test_stale_temp_cleanup_is_best_effort_per_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    root = run_root(tmp_path, "owner", "run-cleanup-failure")
    epochs = root / "epochs"
    failed = epochs / ".tmp-1-99999999999999999999999999999999"
    removable = epochs / ".tmp-2-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    (failed / "nested").mkdir(parents=True)
    removable.mkdir(parents=True)
    outside = tmp_path / "outside-cleanup-failure"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep", encoding="utf-8")
    real_rmtree = shutil.rmtree

    def fail_one_tree(path: str | Path, *args: Any, **kwargs: Any) -> None:
        if Path(path) == failed:
            raise PermissionError("simulated undeletable temp")
        real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(agentspace_module.shutil, "rmtree", fail_one_tree)
    with caplog.at_level(logging.WARNING, logger=agentspace_module.__name__):
        bound = await bind_run_agentspace(
            workspace_root=tmp_path,
            owner_id="owner",
            run_id="run-cleanup-failure",
            fencing_epoch=3,
            recorded_epoch=None,
            store=InMemoryWorkspaceStore(),
        )

    assert bound.workspace.is_dir()
    assert failed.is_dir()
    assert not removable.exists()
    assert (outside / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert "Failed to reclaim stale epoch-copy temp" in caplog.text


@pytest.mark.asyncio
async def test_recover_rejects_a_symlink_as_integrity_error(tmp_path: Path) -> None:
    store = InMemoryWorkspaceStore(workspace_epoch=1)
    first = await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id="owner",
        run_id="run-2",
        fencing_epoch=1,
        recorded_epoch=1,
        store=store,
    )
    (first.workspace / "link").symlink_to(tmp_path / "outside")
    with pytest.raises(AgentspaceIntegrityError):
        await bind_run_agentspace(
            workspace_root=tmp_path,
            owner_id="owner",
            run_id="run-2",
            fencing_epoch=2,
            recorded_epoch=1,
            store=store,
        )


@pytest.mark.asyncio
async def test_a_recovery_that_cannot_finish_leaves_only_the_recorded_epoch(tmp_path: Path) -> None:
    """Whatever stops a recovery, the recorded epoch is left whole and alone.

    A directory the volume will not list is an outage, never a smaller tree that
    verifies; a lease lost at the handoff stops the worker, and the copy no handoff
    recorded is discarded.
    """
    store = InMemoryWorkspaceStore(workspace_epoch=1)
    first = await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id="owner",
        run_id="run-3",
        fencing_epoch=1,
        recorded_epoch=1,
        store=store,
    )
    data = first.workspace / "data"
    data.mkdir()
    (data / "rows.csv").write_text("1,2", encoding="utf-8")
    epochs = run_root(tmp_path, "owner", "run-3") / "epochs"

    data.chmod(0)
    try:
        with pytest.raises(AgentspaceUnavailable):
            await bind_run_agentspace(
                workspace_root=tmp_path,
                owner_id="owner",
                run_id="run-3",
                fencing_epoch=2,
                recorded_epoch=1,
                store=store,
            )
    finally:
        data.chmod(0o755)
    assert [entry.name for entry in epochs.iterdir()] == ["1"]

    store.live = False
    with pytest.raises(LeaseLostError):
        await bind_run_agentspace(
            workspace_root=tmp_path,
            owner_id="owner",
            run_id="run-3",
            fencing_epoch=3,
            recorded_epoch=1,
            store=store,
        )
    assert [entry.name for entry in epochs.iterdir()] == ["1"]
    assert (data / "rows.csv").read_text(encoding="utf-8") == "1,2"
    assert store.workspace_epoch == 1


@pytest.mark.asyncio
async def test_recovery_pages_spills_in_keyset_order_without_repeats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agentspace_module, "_SPILL_RECOVERY_PAGE_SIZE", 2)
    root = tmp_path / "run"
    store = RecordingWorkspaceStore()
    resource_ids = [f"spill-{index:02d}" for index in reversed(range(7))]
    contents = await _seed_spills(root, store, resource_ids)

    await copy_epoch_verified(root, 1, 2, store)

    _, destination_spills = epoch_paths(root, 2)
    for resource_id, expected in contents.items():
        copied = (destination_spills / f"{resource_id}.txt").read_bytes()
        assert copied == expected
        assert hashlib.sha256(copied).hexdigest() == hashlib.sha256(expected).hexdigest()
    assert store.page_calls == [
        (None, 2),
        ("spill-01", 2),
        ("spill-03", 2),
        ("spill-05", 2),
    ]
    assert store.returned_page_sizes == [2, 2, 2, 1]
    assert max(store.returned_page_sizes) == 2
    assert store.returned_resource_ids == sorted(contents)
    assert len(store.returned_resource_ids) == len(set(store.returned_resource_ids))


@pytest.mark.asyncio
async def test_recovery_exact_page_multiple_fetches_one_final_empty_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agentspace_module, "_SPILL_RECOVERY_PAGE_SIZE", 2)
    root = tmp_path / "run"
    store = RecordingWorkspaceStore()
    await _seed_spills(root, store, ["spill-03", "spill-01", "spill-02", "spill-00"])

    await copy_epoch_verified(root, 1, 2, store)

    assert store.returned_page_sizes == [2, 2, 0]
    assert store.page_calls[-1] == ("spill-03", 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resource_ids",
    [("spill-02", "spill-01"), ("spill-01", "spill-01")],
    ids=["non-monotonic", "duplicate"],
)
async def test_recovery_rejects_broken_spill_page_and_removes_temp_tree(
    tmp_path: Path, resource_ids: tuple[str, str]
) -> None:
    root = tmp_path / "run"
    records = tuple(_spill(resource_id, resource_id.encode()) for resource_id in resource_ids)
    store = BrokenPageWorkspaceStore(records)
    _, source_spills = epoch_paths(root, 1)
    source_spills.mkdir(parents=True)
    for record in records:
        (source_spills / f"{record.resource_id}.txt").write_bytes(record.resource_id.encode())

    with pytest.raises(AgentspaceIntegrityError, match="strictly ordered"):
        await copy_epoch_verified(root, 1, 2, store)

    _assert_no_temp_recovery_tree(root, 2)


@pytest.mark.asyncio
async def test_recovery_page_failure_removes_temp_tree(tmp_path: Path) -> None:
    root = tmp_path / "run"

    with pytest.raises(RuntimeError, match="page fetch failed"):
        await copy_epoch_verified(root, 1, 2, FailingPageWorkspaceStore())

    _assert_no_temp_recovery_tree(root, 2)


@pytest.mark.asyncio
async def test_recovery_rejects_corrupt_spill_and_removes_temp_tree(tmp_path: Path) -> None:
    root = tmp_path / "run"
    store = InMemoryWorkspaceStore()
    await _seed_spills(root, store, ["spill-01"])
    _, source_spills = epoch_paths(root, 1)
    (source_spills / "spill-01.txt").write_text("corrupt", encoding="utf-8")

    with pytest.raises(AgentspaceIntegrityError, match="failed digest check"):
        await copy_epoch_verified(root, 1, 2, store)

    _assert_no_temp_recovery_tree(root, 2)


@pytest.mark.asyncio
async def test_handoff_records_the_copied_epochs_observation(tmp_path: Path) -> None:
    """A verified copy is an observation, not an unknown.

    The Run Note set is a filter over the Workspace Inventory, so a handoff that
    replaced the table with nothing left every note unnamed after a crash-recovery
    claim — the bytes copied, the names gone — while the copy itself had just
    proven every path, size, and digest it was throwing away.
    """
    store = InMemoryWorkspaceStore()
    first = await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id="owner",
        run_id="run-notes",
        fencing_epoch=1,
        recorded_epoch=None,
        store=store,
    )
    payload = "decided: keep the spill handles\n"
    note = first.workspace / "notes" / "plan.md"
    note.parent.mkdir(exist_ok=True)
    note.write_text(payload, encoding="utf-8")

    recovered = await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id="owner",
        run_id="run-notes",
        fencing_epoch=2,
        recorded_epoch=1,
        store=store,
    )

    assert recovered.epoch == 2
    observed = await store.load_inventory()
    assert [(item.relative_path, item.entry_type, item.size_bytes) for item in observed] == [
        ("notes/plan.md", "file", len(payload.encode("utf-8")))
    ]
    assert observed[0].content_digest == hashlib.sha256(payload.encode("utf-8")).hexdigest()
    # The retiring epoch is gone and the note is not: the observation describes the copy.
    assert not (note).exists()
    assert (recovered.workspace / "notes" / "plan.md").read_text(encoding="utf-8") == payload


def test_reclaim_removes_a_run_root_is_idempotent_and_does_not_follow_symlinks(
    tmp_path: Path,
) -> None:
    owner = "owner"
    run_id = str(uuid.uuid4())
    root = run_root(tmp_path, owner, run_id)
    inside = root / "epochs" / "1" / "workspace"
    inside.mkdir(parents=True)
    (inside / "note.txt").write_text("gone", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("keep", encoding="utf-8")
    (inside / "escape").symlink_to(outside)

    reclaim_run_agentspace(tmp_path, owner, run_id)
    assert not root.exists()
    assert outside.read_text(encoding="utf-8") == "keep"

    reclaim_run_agentspace(tmp_path, owner, run_id)
    assert not root.exists()
    assert outside.read_text(encoding="utf-8") == "keep"


def test_reclaim_unlinks_a_run_root_symlink_without_following_it(tmp_path: Path) -> None:
    owner = "owner"
    run_id = str(uuid.uuid4())
    expected = run_root(tmp_path, owner, run_id)
    expected.parent.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("keep", encoding="utf-8")
    expected.symlink_to(outside)

    reclaim_run_agentspace(tmp_path, owner, run_id)

    assert not expected.exists()
    assert (outside / "secret.txt").read_text(encoding="utf-8") == "keep"


def test_reclaim_refuses_a_path_that_is_not_the_expected_run_root(tmp_path: Path) -> None:
    with pytest.raises(AgentspaceIntegrityError, match="not a run root"):
        reclaim_run_agentspace(tmp_path, "owner", "../not-a-run")
    with pytest.raises(AgentspaceIntegrityError, match="not a run root"):
        reclaim_run_agentspace(tmp_path, "owner", "not-a-uuid")


@pytest.mark.asyncio
async def test_orphan_sweep_deletes_a_directory_with_no_run_row_and_keeps_one_whose_row_exists(
    tmp_path: Path,
) -> None:
    owner = "owner"
    live_id = str(uuid.uuid4())
    dead_id = str(uuid.uuid4())
    live = run_root(tmp_path, owner, live_id)
    dead = run_root(tmp_path, owner, dead_id)
    for path in (live, dead):
        path.mkdir(parents=True)
        (path / "marker.txt").write_text("x", encoding="utf-8")

    class _Store(SweepStoreRows):
        async def get_run_global(self, *, run_id: str) -> object | None:
            if run_id == live_id:
                return object()
            return None

    removed = await AgentspaceReclaimer(tmp_path, page_size=1).sweep_orphans(_Store())

    assert removed == 1
    assert live.exists()
    assert not dead.exists()


@pytest.mark.asyncio
async def test_a_finished_run_past_the_clock_loses_its_whole_tree(tmp_path: Path) -> None:
    """Nothing reads a finished Run's tree, so no plane of it is kept for the row's year.

    The notes are the Session's rows and the next Run materializes them from there; a
    published Artifact is a Blob its row pins; a spill is read only by the Run that wrote
    it, and a finished Run never runs again. What an Agent fetched into `work/` is the
    case that made this whole-tree: a wheel and a font, 45 MB, kept a year for no reader.
    """
    owner = "owner"
    run_id = str(uuid.uuid4())
    root = run_root(tmp_path, owner, run_id)
    workspace, spill = epoch_paths(root, 1)
    planes = (
        workspace / "tmp",
        workspace / "artifacts",
        workspace / "notes",
        workspace / "work" / "libs",
        spill,
    )
    for plane in planes:
        plane.mkdir(parents=True)
        (plane / "left.txt").write_text("x", encoding="utf-8")

    now = datetime.datetime(2026, 10, 11, tzinfo=datetime.UTC)
    record = SimpleNamespace(terminal=True, finished_at=now - datetime.timedelta(days=7))

    class _Store(SweepStoreRows):
        async def get_run_global(self, *, run_id: str) -> object | None:
            return record

    changed = await AgentspaceReclaimer(tmp_path, now=lambda: now).sweep_orphans(_Store())

    assert changed == 1
    assert not root.exists()
    assert root.parent.exists(), "the owner's shard is not the Run's to remove"


@pytest.mark.asyncio
async def test_a_tree_is_kept_until_its_clock_says_otherwise(tmp_path: Path) -> None:
    """A Run that just finished, and one still working, keep what they wrote."""
    owner = "owner"
    now = datetime.datetime(2026, 10, 11, tzinfo=datetime.UTC)
    just_finished = str(uuid.uuid4())
    still_running = str(uuid.uuid4())
    for run_id in (just_finished, still_running):
        workspace, _spill = epoch_paths(run_root(tmp_path, owner, run_id), 1)
        (workspace / "tmp").mkdir(parents=True)
        (workspace / "tmp" / "half-written.py").write_text("x", encoding="utf-8")
        (workspace / "work").mkdir()
        (workspace / "work" / "draft.md").write_text("x", encoding="utf-8")

    records = {
        just_finished: SimpleNamespace(terminal=True, finished_at=now - datetime.timedelta(days=1)),
        # Nothing but the Run itself may decide that an agent still working has stopped
        # needing its scratch, however long it has been at it.
        still_running: SimpleNamespace(
            terminal=False, finished_at=now - datetime.timedelta(days=30)
        ),
    }

    class _Store(SweepStoreRows):
        async def get_run_global(self, *, run_id: str) -> object | None:
            return records[run_id]

    changed = await AgentspaceReclaimer(tmp_path, now=lambda: now).sweep_orphans(_Store())

    assert changed == 0
    for run_id in records:
        workspace, _spill = epoch_paths(run_root(tmp_path, owner, run_id), 1)
        assert (workspace / "tmp" / "half-written.py").exists()
        assert (workspace / "work" / "draft.md").exists()


@pytest.mark.asyncio
async def test_a_record_that_states_no_finish_keeps_its_tree(tmp_path: Path) -> None:
    """The clock is the Run's own end: a row that states none sweeps nothing."""
    owner = "owner"
    run_id = str(uuid.uuid4())
    workspace, _spill = epoch_paths(run_root(tmp_path, owner, run_id), 1)
    (workspace / "tmp").mkdir(parents=True)
    (workspace / "tmp" / "left.py").write_text("x", encoding="utf-8")

    class _Store(SweepStoreRows):
        async def get_run_global(self, *, run_id: str) -> object | None:
            return SimpleNamespace(terminal=True, finished_at=None)

    changed = await AgentspaceReclaimer(tmp_path).sweep_orphans(_Store())

    assert changed == 0
    assert (workspace / "tmp" / "left.py").exists()


def test_a_reclaimer_follows_the_configured_root_not_the_execution_mode(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    reclaimer = agentspace_reclaimer(
        execution_environment="disabled",
        workspace_root=str(root),
    )
    assert reclaimer is not None
    assert reclaimer._root == root.resolve()
    assert not root.exists()
    assert agentspace_reclaimer(execution_environment="disabled", workspace_root=None) is None


@pytest.mark.asyncio
async def test_the_production_reclaimer_removes_an_answer_runs_bytes(tmp_path: Path) -> None:
    """The claim is that a pruned Run's workspace is gone, not that a fake was asked.

    `reclaim` is the collaborator the retention prune drives, so it is the thing
    that has to delete: a version of it that only skipped non-answer runs would
    satisfy every coordinator test while leaving every working tree behind.
    """
    owner = "owner"
    answer_id = str(uuid.uuid4())
    retrieval_id = str(uuid.uuid4())
    for run_id in (answer_id, retrieval_id):
        root = run_root(tmp_path, owner, run_id)
        root.mkdir(parents=True)
        (root / "note.txt").write_text("x", encoding="utf-8")

    await AgentspaceReclaimer(tmp_path).reclaim(
        RunDeletion(
            runs=2,
            artifacts=0,
            deleted=(
                DeletedRun(owner_id=owner, run_id=answer_id, run_kind="answer"),
                DeletedRun(owner_id=owner, run_id=retrieval_id, run_kind="retrieval"),
            ),
        )
    )

    assert not run_root(tmp_path, owner, answer_id).exists()
    assert run_root(tmp_path, owner, retrieval_id).exists()


@pytest.mark.asyncio
async def test_a_retention_prune_reclaims_the_head_trees_of_the_sessions_it_removed(
    tmp_path: Path,
) -> None:
    """The prune deletes a Session's rows and, with them, the files its heads carried.

    Only the Sessions it names go: a surviving Session of the same owner, and another owner's
    Session with the same id, keep their trees.
    """
    owner, other_owner = "owner", "other-owner"
    gone, kept = str(uuid.uuid4()), str(uuid.uuid4())
    gone_tree = session_heads_root(tmp_path, owner, gone)
    kept_tree = session_heads_root(tmp_path, owner, kept)
    others_tree = session_heads_root(tmp_path, other_owner, gone)
    for tree in (gone_tree, kept_tree, others_tree):
        (tree / "run-1" / "workspace").mkdir(parents=True)
        (tree / "run-1" / "workspace" / "model.py").write_text("x", encoding="utf-8")

    await AgentspaceReclaimer(tmp_path).reclaim(
        RunDeletion(
            runs=0, artifacts=0, sessions=(DeletedSession(owner_id=owner, session_id=gone),)
        )
    )

    assert not gone_tree.exists()
    assert (kept_tree / "run-1" / "workspace" / "model.py").is_file()
    assert (others_tree / "run-1" / "workspace" / "model.py").is_file()


@pytest.mark.asyncio
async def test_a_failed_reclaim_is_retried_by_the_next_orphan_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tree that survived one failure must not survive the pass that follows it."""
    owner = "owner"
    run_id = str(uuid.uuid4())
    root = run_root(tmp_path, owner, run_id)
    root.mkdir(parents=True)
    (root / "note.txt").write_text("x", encoding="utf-8")
    real_rmtree = shutil.rmtree

    def fail_this_tree(path: str | Path, *args: Any, **kwargs: Any) -> None:
        if Path(path) == root:
            raise PermissionError("simulated undeletable workspace")
        real_rmtree(path, *args, **kwargs)

    class _Store(SweepStoreRows):
        async def get_run_global(self, *, run_id: str) -> object | None:
            return None

    reclaimer = AgentspaceReclaimer(tmp_path)
    monkeypatch.setattr(agentspace_module.shutil, "rmtree", fail_this_tree)
    await reclaimer.reclaim(
        RunDeletion(
            runs=1,
            artifacts=0,
            deleted=(DeletedRun(owner_id=owner, run_id=run_id, run_kind="answer"),),
        )
    )
    assert root.exists()

    monkeypatch.setattr(agentspace_module.shutil, "rmtree", real_rmtree)
    assert await reclaimer.sweep_orphans(_Store()) == 1
    assert not root.exists()


@pytest.mark.asyncio
async def test_the_sweep_walks_every_page_of_orphans(tmp_path: Path) -> None:
    """A bounded page that stops after the first would leave the rest forever."""
    owner = "owner"
    run_ids = [str(uuid.uuid4()) for _ in range(3)]
    for run_id in run_ids:
        root = run_root(tmp_path, owner, run_id)
        root.mkdir(parents=True)
        (root / "note.txt").write_text("x", encoding="utf-8")

    class _Store(SweepStoreRows):
        async def get_run_global(self, *, run_id: str) -> object | None:
            return None

    removed = await AgentspaceReclaimer(tmp_path, page_size=1).sweep_orphans(_Store())

    assert removed == 3
    assert all(not run_root(tmp_path, owner, run_id).exists() for run_id in run_ids)


def _orphan_roots(tmp_path: Path, count: int) -> list[Path]:
    roots = [run_root(tmp_path, "owner", str(uuid.uuid4())) for _ in range(count)]
    for root in roots:
        root.mkdir(parents=True)
        (root / "note.txt").write_text("x", encoding="utf-8")
    return roots


@pytest.mark.asyncio
async def test_a_database_with_no_run_at_all_sweeps_no_run_root_and_says_why(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A volume on an empty or wrong database: every root reads as an orphan, and a root with no row
    goes at once, so without the question one sweep would take every Run's workspace."""
    roots = _orphan_roots(tmp_path, 3)
    asked: list[str] = []

    class _Store(SweepStoreRows):
        async def any_run(self) -> bool:
            return False

        async def get_run_global(self, *, run_id: str) -> object | None:
            asked.append(run_id)
            return None

    with caplog.at_level("WARNING"):
        removed = await AgentspaceReclaimer(tmp_path, page_size=2).sweep_orphans(_Store())

    assert removed == 0 and asked == []
    assert all(root.is_dir() for root in roots)
    (record,) = [r for r in caplog.records if "holds no Run" in r.getMessage()]
    # Counted across pages, not the first page's.
    assert "3 Agent Workspace run root(s)" in record.getMessage()


@pytest.mark.asyncio
async def test_a_root_with_no_row_goes_at_once_when_the_database_holds_runs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """No age condition: a root only ever follows its Run's row, so one with none belongs to a Run
    that was deleted."""
    (root,) = _orphan_roots(tmp_path, 1)
    questions: list[str] = []

    class _Store(SweepStoreRows):
        async def any_run(self) -> bool:
            questions.append("any_run")
            return True

        async def get_run_global(self, *, run_id: str) -> object | None:
            return None

    with caplog.at_level("WARNING"):
        assert await AgentspaceReclaimer(tmp_path).sweep_orphans(_Store()) == 1

    assert not root.exists() and questions == ["any_run"]
    assert not [r for r in caplog.records if "holds no Run" in r.getMessage()]


@pytest.mark.asyncio
async def test_a_database_that_cannot_say_whether_it_holds_runs_sweeps_no_run_root(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    roots = _orphan_roots(tmp_path, 2)

    class _Store(SweepStoreRows):
        async def any_run(self) -> bool:
            raise RuntimeError("database down")

        async def get_run_global(self, *, run_id: str) -> object | None:
            return None

    with caplog.at_level("WARNING"):
        assert await AgentspaceReclaimer(tmp_path).sweep_orphans(_Store()) == 0

    assert all(root.is_dir() for root in roots)
    assert any("Failed to read Runs before" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_a_volume_with_no_run_roots_never_asks_whether_the_database_holds_runs(
    tmp_path: Path,
) -> None:
    class _Store(SweepStoreRows):
        async def any_run(self) -> bool:
            raise AssertionError("nothing on the volume to judge")

        async def get_run_global(self, *, run_id: str) -> object | None:
            raise AssertionError("nothing on the volume to judge")

    assert await AgentspaceReclaimer(tmp_path).sweep_orphans(_Store()) == 0


def test_reclaim_refuses_a_path_outside_the_shard_layout(tmp_path: Path) -> None:
    """The discovered-path jail is the check that keeps a sweep inside the root."""
    outside = tmp_path / "outside"
    run_id = str(uuid.uuid4())
    outside.mkdir()
    (outside / run_id).mkdir()

    with pytest.raises(AgentspaceIntegrityError, match="not a run root"):
        reclaim_discovered_run_root(tmp_path, outside / run_id)
    with pytest.raises(AgentspaceIntegrityError, match="not a run root"):
        reclaim_discovered_run_root(tmp_path, tmp_path / "zz" / run_id)
    assert (outside / run_id).exists()


def test_reclaim_never_follows_a_symlinked_shard(tmp_path: Path) -> None:
    """A shard is two hex characters of path; following one would leave the root."""
    owner = "owner"
    run_id = str(uuid.uuid4())
    outside = tmp_path / "outside" / owner_shard(owner)
    (outside / run_id).mkdir(parents=True)
    (outside / run_id / "keep.txt").write_text("keep", encoding="utf-8")
    shard = tmp_path / owner_shard(owner)
    shard.symlink_to(outside, target_is_directory=True)

    with pytest.raises(AgentspaceIntegrityError, match="not a run root"):
        reclaim_run_agentspace(tmp_path, owner, run_id)

    assert (outside / run_id / "keep.txt").read_text(encoding="utf-8") == "keep"


def _note(
    relative_path: str, content: bytes, *, digest: str | None = ""
) -> tuple[InventoryPathRecord, bytes]:
    recorded = hashlib.sha256(content).hexdigest() if digest == "" else digest
    return (
        InventoryPathRecord(
            relative_path=relative_path,
            entry_type="file",
            size_bytes=len(content),
            content_digest=recorded,
        ),
        content,
    )


def _claim_over(plane: dict[str, dict[str, bytes]]) -> InMemoryWorkspaceStore:
    """Return one Run's claim-bound store over a shared Session notes plane.

    Each Run has its own claim and its own Inventory; the plane is the Session's, so
    the unit double is split the same way the durable adapter is.
    """
    store = InMemoryWorkspaceStore()
    store.session_notes = plane
    return store


def test_materialize_session_notes_writes_bytes_and_records_the_epoch_digest(
    tmp_path: Path,
) -> None:
    """A materialized note is a framework write: its bytes and its digest are ours."""
    dest = tmp_path / "workspace"
    dest.mkdir()
    content = b"the numbers are 4 and 9"

    written, degraded = materialize_session_notes(
        (SessionNoteRecord(relative_path="notes/plan.md", content=content),),
        dest,
    )

    assert degraded is None
    assert (dest / "notes" / "plan.md").read_bytes() == content
    assert written == (
        InventoryPathRecord(
            relative_path="notes/plan.md",
            entry_type="file",
            size_bytes=len(content),
            content_digest=hashlib.sha256(content).hexdigest(),
        ),
    )


def test_a_failed_materialization_degrades_and_leaves_no_notes_behind(
    tmp_path: Path,
) -> None:
    """Memory is not worth failing a Run over: a refusal is a reason, not an epoch."""
    dest = tmp_path / "workspace"
    dest.mkdir()
    # The reserved path is a symlink, which the swap refuses by design.
    (tmp_path / "elsewhere").mkdir()
    (dest / "notes").symlink_to(tmp_path / "elsewhere")

    written, degraded = materialize_session_notes(
        (SessionNoteRecord(relative_path="notes/plan.md", content=b"value"),),
        dest,
    )

    assert written == ()
    assert degraded == "materialize_failed"
    assert list((tmp_path / "elsewhere").iterdir()) == []


@pytest.mark.asyncio
async def test_a_sessions_notes_outlive_the_run_that_wrote_them(tmp_path: Path) -> None:
    """Memory belongs to the Session, so a Run's reclamation cannot take it away.

    Two real binds and two real promotions over one plane. Between them the writing
    Run's tree is removed, which is what per-Run reclamation does, and the next turn
    still reads the note: under the retired carry that hop was the failure the plane
    exists to remove.
    """
    owner = "owner"
    session = "01930000-0000-7000-8000-0000000000c0"
    writer_id = "01930000-0000-7000-8000-0000000000c1"
    reader_id = "01930000-0000-7000-8000-0000000000c2"
    plane: dict[str, dict[str, bytes]] = {}

    writer_store = _claim_over(plane)
    writer = await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id=owner,
        run_id=writer_id,
        fencing_epoch=1,
        recorded_epoch=None,
        store=writer_store,
    )
    (writer.workspace / "notes").mkdir(exist_ok=True)
    (writer.workspace / "notes" / "plan.md").write_text("inherited", encoding="utf-8")
    writer_notes = SessionNotesPlane(store=writer_store, session_id=session)
    writer_notes.rebind(workspace=writer.workspace, records=())
    assert await writer_notes.reconcile() is None
    assert [
        note.relative_path for note in await writer_store.load_session_notes(session_id=session)
    ] == ["notes/plan.md"]

    # What per-Run reclamation does to the Run that wrote the note.
    shutil.rmtree(run_root(tmp_path, owner, writer_id))

    reader_store = _claim_over(plane)
    reader = await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id=owner,
        run_id=reader_id,
        fencing_epoch=1,
        recorded_epoch=None,
        store=reader_store,
        notes=await reader_store.load_session_notes(session_id=session),
    )
    assert (reader.workspace / "notes" / "plan.md").read_text(encoding="utf-8") == "inherited"
    (reader.workspace / "notes" / "findings.md").write_text("written", encoding="utf-8")
    reader_notes = SessionNotesPlane(store=reader_store, session_id=session)
    reader_notes.rebind(
        workspace=reader.workspace,
        records=await reader_store.load_session_notes(session_id=session),
    )
    assert await reader_notes.reconcile() is None

    third_store = _claim_over(plane)
    await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id=owner,
        run_id="01930000-0000-7000-8000-0000000000c3",
        fencing_epoch=1,
        recorded_epoch=None,
        store=third_store,
        notes=await third_store.load_session_notes(session_id=session),
    )
    assert [item.relative_path for item in await third_store.load_inventory()] == [
        "notes/findings.md",
        "notes/plan.md",
    ]


@pytest.mark.asyncio
async def test_first_bind_records_the_materialized_notes_as_its_inventory(tmp_path: Path) -> None:
    """The epoch's Inventory is the observation of the bytes materialization wrote."""
    owner = "owner"
    session = "01930000-0000-7000-8000-0000000000e0"
    content = b"the numbers are 4 and 9"
    store = _claim_over({})
    await store.promote_session_notes(
        session_id=session,
        upserts=(SessionNoteRecord(relative_path="notes/plan.md", content=content),),
        deletes=(),
    )

    bound = await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id=owner,
        run_id="01930000-0000-7000-8000-0000000000e1",
        fencing_epoch=1,
        recorded_epoch=None,
        store=store,
        notes=await store.load_session_notes(session_id=session),
    )

    assert (bound.workspace / "notes" / "plan.md").read_bytes() == content
    assert store.inventory[0].relative_path == "notes/plan.md"
    assert store.inventory[0].content_digest == hashlib.sha256(content).hexdigest()


@pytest.mark.asyncio
async def test_recovery_bind_does_not_materialize_over_the_runs_own_notes(
    tmp_path: Path,
) -> None:
    """A recovered Run may have written notes of its own; the plane must not replace them."""
    owner = "owner"
    child_id = str(uuid.uuid4())
    store = InMemoryWorkspaceStore()
    first = await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id=owner,
        run_id=child_id,
        fencing_epoch=1,
        recorded_epoch=None,
        store=store,
    )
    (first.workspace / "notes").mkdir(exist_ok=True)
    (first.workspace / "notes" / "own.md").write_text("mine", encoding="utf-8")

    recovered = await bind_run_agentspace(
        workspace_root=tmp_path,
        owner_id=owner,
        run_id=child_id,
        fencing_epoch=2,
        recorded_epoch=1,
        store=InMemoryWorkspaceStore(workspace_epoch=1),
        notes=(SessionNoteRecord(relative_path="notes/plan.md", content=b"memory"),),
    )

    assert (recovered.workspace / "notes" / "own.md").read_text(encoding="utf-8") == "mine"
    assert not (recovered.workspace / "notes" / "plan.md").exists()


@pytest.mark.asyncio
async def test_the_audit_reports_orphans_and_deletes_nothing(tmp_path: Path) -> None:
    """The audit is the operator's look at the same fact the sweep acts on.

    It must never delete: a root left by an earlier configuration whose path this
    deployment does not own has to be countable before anything is asked to remove
    it. Both directories therefore still exist after the pass.
    """
    from dlightrag.engine.agent.run.agentspace import audit_run_agentspaces

    owner = "owner"
    live_id = str(uuid.uuid4())
    dead_id = str(uuid.uuid4())
    for run_id in (live_id, dead_id):
        root = run_root(tmp_path, owner, run_id)
        root.mkdir(parents=True)
        (root / "marker.txt").write_text("x", encoding="utf-8")

    class _Store:
        async def get_run_global(self, *, run_id: str) -> object | None:
            return object() if run_id == live_id else None

        async def any_run(self) -> bool:
            return True

    report = await audit_run_agentspaces(
        workspace_root=tmp_path, store=_Store(), page_size=1, sample=5
    )

    assert report.trees == 2
    assert report.unreadable == 0
    assert report.orphan_count == 1 and report.mismatch is None
    assert report.orphans == (f"{owner_shard(owner)}/{dead_id}",)
    # Nothing was deleted, and the audit said so by leaving both roots in place.
    assert run_root(tmp_path, owner, live_id).exists()
    assert run_root(tmp_path, owner, dead_id).exists()


@pytest.mark.asyncio
async def test_the_audit_counts_every_orphan_though_it_lists_a_sample_and_says_when_the_database_is_empty(
    tmp_path: Path,
) -> None:
    from dlightrag.engine.agent.run.agentspace import audit_run_agentspaces

    for _ in range(3):
        run_root(tmp_path, "owner", str(uuid.uuid4())).mkdir(parents=True)

    class _EmptyDatabase:
        async def get_run_global(self, *, run_id: str) -> object | None:
            return None

        async def any_run(self) -> bool:
            return False

    report = await audit_run_agentspaces(workspace_root=tmp_path, store=_EmptyDatabase(), sample=1)

    assert (report.trees, report.orphan_count, len(report.orphans)) == (3, 3, 1)
    assert report.mismatch is not None
    assert "holds no Run" in report.mismatch and "3 Agent Workspace run root(s)" in report.mismatch
    assert "may not belong together" in report.mismatch


def test_the_root_rule_follows_a_named_path_whatever_the_execution_mode(
    tmp_path: Path,
) -> None:
    """Reclamation and auditing must reach a named root an earlier config left.

    An unnamed root is the default path, and only an enabled configuration owns it;
    disabled does not invent it.
    """
    from dlightrag.engine.agent.run.agentspace import (
        agentspace_reclaimer,
        resolve_agentspace_root,
    )

    named = str(tmp_path / "dlightrag-named-root")
    assert resolve_agentspace_root(execution_environment="disabled", workspace_root=named) == Path(
        named
    )
    assert resolve_agentspace_root(execution_environment="disabled", workspace_root=None) is None
    default = resolve_agentspace_root(execution_environment="sandbox", workspace_root=None)
    assert default is not None and default.is_absolute()
    assert agentspace_reclaimer(execution_environment="disabled", workspace_root=named) is not None
    assert agentspace_reclaimer(execution_environment="disabled", workspace_root=None) is None
