# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Agent Workspace layout and epoch handoff for configured execution adapters."""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import gzip
import hashlib
import io
import itertools
import json
import logging
import math
import os
import re
import shutil
import stat
import tarfile
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, NoReturn
from uuid import uuid4

from dlightrag.engine.agent.environment.errors import (
    TOOL_RESULT_MAX_BYTES,
    TOOL_RESULT_MAX_LINES,
    WORKSPACE_MAX_BYTES,
)
from dlightrag.engine.agent.environment.execution import (
    ExecutionEnvironment,
    ExecutionEnvironmentAdapter,
    ExecutionMode,
)
from dlightrag.engine.agent.environment.sandbox import EgressProfile, SandboxBinding
from dlightrag.engine.agent.path_component import is_path_component
from dlightrag.engine.agent.run.check_state import (
    CHECKS_DIRECTORY,
    CheckOverlay,
    CheckStateError,
    discard_overlay,
)
from dlightrag.engine.agent.run.continuation_handles import (
    SESSION_NOTE_DIRECTORY,
    is_session_note,
)
from dlightrag.engine.agent.run.execution_settings import default_local_agentspace_root
from dlightrag.engine.agent.skill_protection import MASK_PLACEHOLDER
from dlightrag.engine.agent.skill_withholding import SKILLS_DIRECTORY
from dlightrag.engine.agent.tools.contracts import CommittedOutput, ToolResult
from dlightrag.engine.agent.tools.output import WITHHELD_SPILL_MARK, OutputStage
from dlightrag.engine.dependencies import TransientDependencyError
from dlightrag.engine.runtime.agentspace import (
    SESSION_NOTES_MATERIALIZE_FAILED,
    AgentspaceSnapshotFile,
    AgentspaceStore,
    CommittedSpillRecord,
    HandoffCommit,
    HandoffConflict,
    HandoffLeaseLost,
    SessionNoteRecord,
    note_digest,
)
from dlightrag.engine.runtime.coordinator import LeaseLostError
from dlightrag.engine.runtime.records import RunDeletion, parse_run_id
from dlightrag.engine.runtime.settlements import InventoryPathRecord
from dlightrag.engine.runtime.store import (
    AgentSessionExistenceReader,
    OrphanSweepReader,
    RunSweepReader,
)
from dlightrag.engine.runtime.sweep_gate import (
    TreeAudit,
    database_matches_volume,
    volume_mismatch,
)


class AgentspaceUnavailable(TransientDependencyError):
    """The Agent Workspace volume did not answer, so the Run defers rather than fails.

    An OSError while observing, copying, or creating an epoch, a source that moved
    while it was copied, or no room for one maximum epoch copy. None is a verdict on
    the Run: nothing recorded changes before a handoff commits, so the next claim
    copies the recorded epoch again from the start.
    """

    def __init__(self) -> None:
        super().__init__("agent_workspace", "Agent Workspace is temporarily unavailable")


class AgentspaceIntegrityError(RuntimeError):
    """Unsupported entries or a stable source/destination digest mismatch."""


logger = logging.getLogger(__name__)

_SPILL_RECOVERY_PAGE_SIZE = 128
_ORPHAN_SWEEP_PAGE_SIZE = 128
_EPOCH_COPY_TEMP_NAME = re.compile(r"\.tmp-([1-9][0-9]*)-[0-9a-f]{32}")
_SHARD_NAME = re.compile(r"^[0-9a-f]{2}$")
_CANONICAL_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_OWNER_TAG_NAME = re.compile(r"^[0-9a-f]{16}$")

#: The plane of a Run's workspace its processes are given as ``HOME`` and ``TMPDIR``,
#: where they leave what they generate on the way — a script, a chart preview, a
#: downloaded page. ``prepare_process_directories`` recreates it the next time a
#: process is run.
_SCRATCH_DIRECTORY = "tmp"

#: How long a finished Run keeps its tree. A constant rather than a configuration key,
#: like the grace the Runtime gives a finished Run's working state and the one a stage
#: without a Run gets: this is hygiene, not retention — nothing a reader can ask for is
#: removed, and a deployment that wants a different span changes one number. It is
#: deliberately far below ``run_retention_days``, which the record and its events keep:
#: a week leaves an operator time to look at what a Run did before it goes.
_TREE_RETENTION = datetime.timedelta(days=7)


@dataclass(frozen=True, slots=True)
class RunAgentspace:
    """One claimed run's epoch directories and rooted environment."""

    epoch: int
    workspace: Path
    spill_dir: Path
    environment: ExecutionEnvironment
    #: Why the Session's notes are missing from this working copy, when they are.
    #: Memory degrades rather than failing the Run that could not be given it.
    notes_degraded: str | None = None
    #: The Session head this fresh epoch was seeded from, when it was.
    seeded_head_run_id: str | None = None
    #: The digest of the carried files this epoch was seeded with (the head's, and the check state
    #: over it): what the Run's own changes are measured against, so a Run that undoes what a check
    #: left commits the head it comes to rather than being taken for one that changed nothing.
    seeded_manifest_digest: str | None = None


#: Where a Session's committed workspace trees live, beside its Run trees: the head
#: belongs to the Session, and a Run's own epoch stays disposable.
_SESSION_HEADS_DIRECTORY = "_session-heads"
_HEAD_TREE_DIRECTORY = "workspace"

#: What a head never carries. Scratch is not state, notes are the memory plane's (ADR 0019), and
#: ``skills/`` is a copy of the Skills the runtime lays down again in each Run: in no snapshot, no
#: goal archive and no listing of what the Session holds.
HEAD_EXCLUDED_TOP_LEVEL = frozenset({"tmp", "notes", SKILLS_DIRECTORY})

#: Content-addressed snapshot bytes beside the heads. Every head tree links the bytes it
#: carries, so an unchanged file is stored once across a Session's retained snapshots and the
#: committed tree outlives the Run tree it was copied from.
_SNAPSHOT_BLOBS_DIRECTORY = ".blobs"
_SNAPSHOT_MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True, slots=True)
class AgentspaceSeed:
    """One committed head a fresh epoch is allowed to start from."""

    head_run_id: str
    manifest_digest: str
    workspace: Path
    #: What checks changed over this head since a Run last committed it: laid over the copy, so the
    #: Run starts from the files a check left (ADR 0007).
    overlay: CheckOverlay | None = None


@dataclass(frozen=True, slots=True)
class AgentspaceHeadTarget:
    """Where an attempt stages its head if it settles succeeded, and on what."""

    heads_root: Path
    session_id: str
    expected_head_run_id: str | None
    #: What the committed head already carried, when this attempt was seeded from it.
    seeded_manifest_digest: str | None = None
    #: The branch of the Session this attempt continues; a fork owns its own branch.
    lane_id: str = "main"
    #: The Run whose snapshot this attempt built on, for the snapshot's lineage.
    parent_run_id: str | None = None


@dataclass(frozen=True, slots=True)
class StagedAgentspaceHead:
    """One succeeded tree copied out as a candidate Session head."""

    workspace: Path
    manifest_digest: str
    files: tuple[AgentspaceSnapshotFile, ...] = ()


def owner_tag(owner_id: str) -> str:
    """A stable directory tag for one owner: the shard alone is shared by owners."""
    return hashlib.sha256(owner_id.encode("utf-8")).hexdigest()[:16]


def session_heads_root(workspace_root: Path, owner_id: str, session_id: str) -> Path:
    """Where one Session's head trees live, isolated by owner under its shard.

    A Session id is globally unique, but head cleanup is owner-scoped (a reader
    deletes conversations, not the whole volume), so the owner must be a path
    component the cleanup can address without walking everyone else's sessions.
    The Session id is the last component, so it must be one name.
    """
    if not is_path_component(session_id):
        raise AgentspaceIntegrityError("Session head path names no Session")
    return (
        workspace_root
        / owner_shard(owner_id)
        / owner_tag(owner_id)
        / _SESSION_HEADS_DIRECTORY
        / session_id
    )


def prune_session_head_trees(
    heads_root: Path,
    *,
    keep_run_ids: Set[str] = frozenset(),
    tree_retention: datetime.timedelta = _TREE_RETENTION,
) -> int:
    """Remove every head tree but the committed one, and stale staging leftovers.

    A Run stages its tree before the terminal write, so a crash or a refused CAS can
    leave a directory no row names. The next claim of the same Session is the one safe
    moment to collect them: it holds the lane and has just read the authoritative head.
    Trees a snapshot row still names are kept — every settled Run's tree is restorable —
    and staging leftovers are only removed once they are older than the tree clock, so a
    concurrent attempt's copy is never pulled from under it.
    """
    try:
        entries = tuple(heads_root.iterdir())
    except FileNotFoundError:
        return 0
    removed = 0
    cutoff = time.time() - tree_retention.total_seconds()
    for entry in entries:
        try:
            mode = entry.lstat().st_mode
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(mode):
            continue
        try:
            stale_staging = entry.name.startswith(".staging-") and entry.lstat().st_mtime < cutoff
        except FileNotFoundError:
            continue
        if entry.name in {_SNAPSHOT_BLOBS_DIRECTORY, CHECKS_DIRECTORY, *keep_run_ids} or (
            entry.name.startswith(".staging-") and not stale_staging
        ):
            continue
        shutil.rmtree(entry, ignore_errors=True)
        removed += 1
    _collect_snapshot_blobs(heads_root)
    return removed


def reclaim_session_heads(root: Path, owner_id: str, session_id: str) -> None:
    """Remove one Session's head trees, and nothing else. Missing is success.

    The path is built from the two identifiers and checked to be what it should be: each is one
    path component, the result lies under ``root``, and no directory on the way is a symlink. A
    failure to remove raises, so the caller that logs it can say which Session was left.
    """
    _remove_session_heads(_expected_heads_path(root, owner_id, session_id), root=root)


def reclaim_owner_session_heads(root: Path, owner_id: str) -> int:
    """Remove every head tree one owner had, and the owner's directory when it is empty.

    Returns how many Sessions' trees were removed. Only the owner's own ``_session-heads`` goes:
    the shard is shared by owners, but the owner tag below it is this owner's alone. Missing is
    success; a failure to remove raises.
    """
    heads = _expected_heads_path(root, owner_id, None)
    sessions = 0
    if stat.S_ISDIR(_lstat_mode(heads)):
        sessions = sum(1 for _entry in heads.iterdir())
    _remove_session_heads(heads, root=root)
    with contextlib.suppress(OSError):
        heads.parent.rmdir()  # the owner tag: only while it holds nothing else
    return sessions


def list_session_head_trees(workspace_root: Path, *, modified_before: float) -> Iterator[Path]:
    """Yield each ``<shard>/<owner tag>/_session-heads/<Session id>`` last modified before the time.

    The shard, the owner tag and the Session id are matched in their canonical forms (two and
    sixteen hex digits, and a lowercase hyphenated UUID), and the walk never follows a link: a
    symlink at any level is skipped, not entered, so what comes out is a real directory on a real
    path under ``workspace_root``. Whether a row still names the Session is the caller's question.
    """
    try:
        root_mode = workspace_root.lstat().st_mode
    except OSError:
        return
    if not stat.S_ISDIR(root_mode):
        return
    for shard in _real_directories(workspace_root, _SHARD_NAME):
        for tag in _real_directories(shard, _OWNER_TAG_NAME):
            heads = tag / _SESSION_HEADS_DIRECTORY
            if not stat.S_ISDIR(_lstat_mode(heads)):
                continue
            for session in _real_directories(heads, _CANONICAL_UUID):
                try:
                    if session.lstat().st_mtime < modified_before:
                        yield session
                except OSError:
                    continue


def _real_directories(parent: Path, name: re.Pattern[str]) -> Iterator[Path]:
    """The entries of ``parent`` that are real directories (not links) with a matching name."""
    try:
        entries = sorted(os.scandir(parent), key=lambda entry: entry.name)
    except OSError:
        logger.warning("Failed to list %s", parent, exc_info=True)
        return
    for entry in entries:
        try:
            if name.fullmatch(entry.name) is not None and entry.is_dir(follow_symlinks=False):
                yield parent / entry.name
        except OSError:
            continue


def reclaim_discovered_session_heads(
    workspace_root: Path, path: Path, *, modified_before: float
) -> bool:
    """Remove one head tree the sweep found, when it is still what the sweep judged it to be.

    The layout is checked again from the path itself (the canonical parts, directly under the
    root), the directory must still be a real one and still older than ``modified_before``, and the
    removal refuses a link on the way. Returns whether anything was removed.
    """
    try:
        parts = path.relative_to(workspace_root).parts
    except ValueError as exc:
        raise AgentspaceIntegrityError("Session head path is outside the workspace root") from exc
    if (
        len(parts) != 4
        or _SHARD_NAME.fullmatch(parts[0]) is None
        or _OWNER_TAG_NAME.fullmatch(parts[1]) is None
        or parts[2] != _SESSION_HEADS_DIRECTORY
        or _CANONICAL_UUID.fullmatch(parts[3]) is None
    ):
        raise AgentspaceIntegrityError("Session head path is not a Session's head tree")
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(info.st_mode) or info.st_mtime >= modified_before:
        return False
    _remove_session_heads(path, root=workspace_root)
    return True


def _lstat_mode(path: Path) -> int:
    """The path's own mode (a symlink is not followed), or 0 when nothing is there."""
    try:
        return path.lstat().st_mode
    except FileNotFoundError:
        return 0


def _expected_heads_path(root: Path, owner_id: str, session_id: str | None) -> Path:
    """``<root>/<shard>/<owner tag>/_session-heads[/<session id>]``, or a refusal.

    The one construction every removal goes through: an identifier that is not a single path
    component (``..``, a separator, empty) is refused rather than resolved into some other tree.
    """
    if not owner_id or not owner_id.isprintable():
        raise AgentspaceIntegrityError("Session head path names no owner")
    path = root / owner_shard(owner_id) / owner_tag(owner_id) / _SESSION_HEADS_DIRECTORY
    if session_id is not None:
        if not is_path_component(session_id):
            raise AgentspaceIntegrityError("Session head path names no Session")
        path = path / session_id
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise AgentspaceIntegrityError("Session head path is outside the workspace root") from exc
    return path


def _remove_session_heads(path: Path, *, root: Path) -> None:
    """Remove a head directory built by ``_expected_heads_path``, refusing a symlinked way to it."""
    below = path.relative_to(root)
    walked = root
    for part in below.parts[:-1]:
        walked = walked / part
        try:
            mode = walked.lstat().st_mode
        except FileNotFoundError:
            return
        if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
            raise AgentspaceIntegrityError("Session head path crosses a non-directory")
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return
    if stat.S_ISLNK(mode):
        path.unlink()
        return
    if not stat.S_ISDIR(mode):
        raise AgentspaceIntegrityError("Session head path is not a directory")
    try:
        shutil.rmtree(path)  # unlinks nested symlinks instead of following them
    except FileNotFoundError:
        return


def head_run_agentspace(heads_root: Path, head_run_id: str) -> Path:
    return heads_root / head_run_id / _HEAD_TREE_DIRECTORY


def head_carries(relative: str) -> bool:
    """Whether a path in a head's manifest is the Session's own file, which a head carries.

    A head staged before ``skills/`` was left out still holds it (and its manifest names it), so
    whoever lists or reads a head asks this and never reads the Skills' copy, scratch or notes as
    the Session's files.
    """
    return relative.split("/", 1)[0] not in HEAD_EXCLUDED_TOP_LEVEL


def read_head_file(
    workspace_root: Path,
    owner_id: str,
    session_id: str,
    head_run_id: str,
    relative: str,
    *,
    size: int,
    digest: str,
) -> bytes:
    """The bytes one committed head carries at ``relative``, which must be the ones its manifest names.

    The caller names the file by the manifest of the head (``size`` and ``digest``), never by what the
    disk holds: the path is built from the owner, the Session and the head's Run, each one canonical
    name, and it is walked a component at a time without following a link, the file last, so nothing
    but the head's own tree is read. A file that is gone is ``FileNotFoundError``; one that is not
    what the manifest says (another size, other bytes, a link in the way) is an
    ``AgentspaceIntegrityError``. Nothing is written.
    """
    if (
        _CANONICAL_UUID.fullmatch(session_id) is None
        or _CANONICAL_UUID.fullmatch(head_run_id) is None
    ):
        raise AgentspaceIntegrityError("a head is named by its Session and Run ids")
    parts = PurePosixPath(relative).parts
    if (
        not parts
        or relative.startswith("/")
        or any(part in {"", ".", ".."} for part in parts)
        or "\x00" in relative
        or not head_carries(relative)
    ):
        raise AgentspaceIntegrityError("a head file is named by a relative path below its tree")
    below = (
        session_heads_root(workspace_root, owner_id, session_id).relative_to(workspace_root).parts
    )
    walked = workspace_root
    for part in (*below, head_run_id, _HEAD_TREE_DIRECTORY, *parts[:-1]):
        walked = walked / part
        mode = walked.lstat().st_mode
        if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
            raise AgentspaceIntegrityError("a head path crosses a link or a non-directory")
    descriptor = os.open(walked / parts[-1], os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise AgentspaceIntegrityError("a head file is not a regular file")
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = -1
            data = handle.read()
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise AgentspaceIntegrityError("a head file is not what its manifest names")
    return data


def owner_shard(owner_id: str) -> str:
    return hashlib.sha256(owner_id.encode("utf-8")).hexdigest()[:2]


def run_root(workspace_root: Path, owner_id: str, run_id: str) -> Path:
    return workspace_root / owner_shard(owner_id) / run_id


def epoch_paths(root: Path, epoch: int) -> tuple[Path, Path]:
    base = root / "epochs" / str(epoch)
    return base / "workspace", base / "internal" / "tool-results"


async def bind_run_agentspace(
    *,
    workspace_root: Path,
    owner_id: str,
    run_id: str,
    fencing_epoch: int,
    recorded_epoch: int | None,
    store: AgentspaceStore | None,
    execution_adapter: ExecutionEnvironmentAdapter,
    egress: EgressProfile,
    notes: Sequence[SessionNoteRecord] = (),
    seed: AgentspaceSeed | None = None,
) -> RunAgentspace:
    """Create or recover the active epoch and return a rooted environment.

    The Session's notes are materialized into a fresh epoch *before* the handoff
    records the inventory, so a crash cannot leave the files on disk with an empty
    observation. Recovery copies the whole epoch and must not materialize again: this
    Run may have written notes of its own since. Materialization is the caller's to
    attempt: memory degrades rather than failing the Run that could not read it.

    Epoch I/O runs off the event loop, and a volume that does not answer raises
    :class:`AgentspaceUnavailable`: the recorded epoch is never modified before a
    handoff commits, so the deferred Run's next claim copies it again.
    """
    root = run_root(workspace_root, owner_id, run_id)
    # The sandbox is bound to the claim, so a Run recovered at a later epoch opens its own, with the
    # egress profile its acceptance pinned (ADR 0042, ADR 0122).
    binding = SandboxBinding(
        run_id=run_id, owner_id=owner_id, fencing_epoch=fencing_epoch, egress=egress
    )
    source_epoch = recorded_epoch
    destination = fencing_epoch
    head_bytes = (
        await _volume(_tree_bytes, seed.workspace)
        if seed is not None and recorded_epoch is None
        else 0
    )
    await _volume(require_epoch_headroom, workspace_root, head_bytes)
    # This is deliberately claim-local, not a startup sweep: bind's caller already owns
    # this run's current fenced claim before stale epoch-copy trees may be reclaimed.
    await _volume(_cleanup_stale_epoch_copy_temps, root, current_epoch=destination)
    if source_epoch is None:
        # Nothing is recorded for this Run, so no numbered epoch below this attempt
        # is authoritative: an interrupted bind (crash or a lost claim between the
        # copy and the handoff) left one behind, and fencing epochs only grow.
        await _volume(_discard_unrecorded_epochs, root, below=destination)
        workspace, spill = await _volume(_prepare_epoch_dirs, root, destination)
        inventory: tuple[InventoryPathRecord, ...] = ()
        notes_degraded: str | None = None
        seeded_digest: str | None = None
        if seed is not None:
            seeded = await _volume(seed_epoch_from_head, seed, workspace)
            inventory = seeded.inventory
            seeded_digest = seeded.manifest_digest
        if notes:
            note_inventory, notes_degraded = await _volume(
                materialize_session_notes, notes, workspace
            )
            inventory = inventory + note_inventory
        if store is not None:
            committed = await store.handoff_epoch(
                expected_epoch=None, destination_epoch=destination, inventory=inventory
            )
            if not isinstance(committed, HandoffCommit):
                # A fenced-out worker must not compose a request that claims notes are
                # in a workspace this Run does not own.
                await _volume(_discard_unrecorded_epochs, root, below=destination + 1)
                _refuse_handoff(committed)
        await _volume(_cleanup_stale_epoch_copy_temps, root, current_epoch=destination)
        return RunAgentspace(
            epoch=destination,
            workspace=workspace,
            spill_dir=spill,
            environment=execution_adapter.create(workspace, binding),
            notes_degraded=notes_degraded,
            seeded_head_run_id=(seed.head_run_id if seed is not None else None),
            seeded_manifest_digest=seeded_digest,
        )
    if source_epoch != destination:
        observed = await copy_epoch_verified(root, source_epoch, destination, store)
        if store is not None:
            # The copy was just verified byte-identical to the source, so the new
            # epoch's observation is known rather than unknown: discarding it here
            # left every reader of the inventory — a Run Note set is exactly that —
            # empty until the Run happened to write again.
            result = await store.handoff_epoch(
                expected_epoch=source_epoch,
                destination_epoch=destination,
                inventory=observed,
            )
            if not isinstance(result, HandoffCommit):
                # A copy no handoff recorded is no epoch: discard it as the fresh path
                # does, and keep the recorded source for the claim that can record one.
                await _volume(
                    _discard_unrecorded_epochs, root, below=destination + 1, keep=source_epoch
                )
                _refuse_handoff(result)
        await _volume(_retire_epoch, root, source_epoch)
        await _volume(_discard_unrecorded_epochs, root, below=destination, keep=destination)
        # Narrow the race in which the fenced-out worker creates its unique temp tree
        # after the pre-copy cleanup. A later creation remains safe but may survive.
        await _volume(_cleanup_stale_epoch_copy_temps, root, current_epoch=destination)
    workspace, spill = epoch_paths(root, destination)
    await _volume(workspace.mkdir, parents=True, exist_ok=True)
    await _volume(spill.mkdir, parents=True, exist_ok=True)
    return RunAgentspace(
        epoch=destination,
        workspace=workspace,
        spill_dir=spill,
        environment=execution_adapter.create(workspace, binding),
    )


async def copy_epoch_verified(
    root: Path, source_epoch: int, destination: int, store: AgentspaceStore | None
) -> tuple[InventoryPathRecord, ...]:
    """Copy a stable source; the one fenced claimed run keeps spills immutable while paging.

    Returns the verified observation of the copied workspace, which is the source
    manifest the copy had to match: the caller records it as the new epoch's
    Workspace Inventory, so a reader after a recovery sees what the Run holds
    rather than an empty table.
    """
    spills = await _committed_spills(store) if store is not None else ()
    return await _volume(_copy_epoch, root, source_epoch, destination, spills)


def _copy_epoch(
    root: Path, source_epoch: int, destination: int, spills: Sequence[CommittedSpillRecord]
) -> tuple[InventoryPathRecord, ...]:
    """Copy into a unique temp tree, verify it, and move it into place.

    It runs whole in one thread, which removes its temp tree whatever fails: a
    cancelled bind cannot race its own cleanup, and the source is only ever read.
    """
    source_ws, source_spill = epoch_paths(root, source_epoch)
    dest_parent = root / "epochs" / str(destination)
    temp_parent = root / "epochs" / f".tmp-{destination}-{uuid.uuid4().hex}"
    try:
        temp_ws = temp_parent / "workspace"
        temp_spill = temp_parent / "internal" / "tool-results"
        temp_ws.mkdir(parents=True)
        temp_spill.mkdir(parents=True)
        manifest = _agentspace_manifest(source_ws)
        _copy_tree_regular_files(source_ws, temp_ws)
        if _agentspace_manifest(source_ws) != manifest:
            # A fenced-out writer is still settling into it: copy again later.
            logger.warning("Agent Workspace %s changed while it was copied", source_ws)
            raise AgentspaceUnavailable()
        if _agentspace_manifest(temp_ws) != manifest:
            raise AgentspaceIntegrityError("copied workspace does not match the source manifest")
        for spill in spills:
            _copy_committed_spill(source_spill, temp_spill, spill)
        if dest_parent.exists():
            shutil.rmtree(dest_parent)
        temp_parent.rename(dest_parent)
    except BaseException:
        shutil.rmtree(temp_parent, ignore_errors=True)
        raise
    return _inventory_observation(manifest)


async def _volume[**P, T](operation: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Run blocking workspace I/O off the event loop; an OSError there is an outage.

    A copy on a slow shared mount must not stall the loop that renews leases. The
    OSError names files the Agent chose, and dependency classification reads the text
    of the whole cause chain, so it is logged here and the outage is raised outside
    the handler, chained to nothing.
    """
    try:
        return await asyncio.to_thread(operation, *args, **kwargs)
    except OSError:
        logger.warning("Agent Workspace volume did not answer", exc_info=True)
    raise AgentspaceUnavailable()


def require_epoch_headroom(workspace_root: Path, extra_bytes: int = 0) -> None:
    """Defer a claim the volume cannot hold one maximum epoch copy for right now.

    Free space is the volume's state at this claim, not configuration: other Runs
    write and retention reclaims, so a shortfall is an outage rather than a refusal.
    A seeded claim also keeps a committed head beside its epoch, so its copy headroom
    is raised by the head's own size.
    """
    usage = os.statvfs(workspace_root)
    if usage.f_bavail * usage.f_frsize < WORKSPACE_MAX_BYTES + max(0, extra_bytes):
        logger.warning("Agent Workspace volume %s has no room for an epoch copy", workspace_root)
        raise AgentspaceUnavailable()


def _refuse_handoff(result: HandoffConflict | HandoffLeaseLost) -> NoReturn:
    """A handoff that did not commit: this worker lost its claim, or the record moved."""
    if isinstance(result, HandoffLeaseLost):
        raise LeaseLostError
    raise AgentspaceIntegrityError("the recorded workspace epoch moved under this claim")


def _inventory_observation(
    manifest: Mapping[str, tuple[str, int, str]],
) -> tuple[InventoryPathRecord, ...]:
    """Return a copied epoch's observation from the manifest that verified it.

    ``mode`` stays unobserved here: the manifest proves type, size, and content,
    and the caller of a copy needs those, not the permission bits.
    """
    return tuple(
        InventoryPathRecord(
            relative_path=relative_path,
            entry_type=entry_type,
            size_bytes=size_bytes,
            content_digest=digest,
        )
        for relative_path, (entry_type, size_bytes, digest) in sorted(manifest.items())
    )


def _tree_bytes(root: Path) -> int:
    total = 0
    for directory, files in _carried_tree(root):
        del directory
        for path in files:
            total += path.stat().st_size
    return total


def active_epoch_agentspace(root: Path) -> Path | None:
    """Return the highest numbered epoch's workspace directory, if it is a real tree.

    Retired epochs are deleted after a successful handoff, so the highest number is
    the live tree. A missing root is a continuation's explicit refusal, not an empty
    carry: silently copying nothing is the behaviour this slice removes.
    """
    for component in (root, root / "epochs"):
        try:
            mode = component.lstat().st_mode
        except FileNotFoundError:
            return None
        except OSError:
            return None
        if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
            return None
    newest: int | None = None
    try:
        entries = tuple((root / "epochs").iterdir())
    except OSError:
        return None
    for entry in entries:
        if not entry.name.isdigit():
            continue
        epoch = int(entry.name)
        if epoch < 1:
            continue
        try:
            entry_mode = entry.lstat().st_mode
        except FileNotFoundError:
            continue
        except OSError:
            continue
        if stat.S_ISLNK(entry_mode) or not stat.S_ISDIR(entry_mode):
            continue
        if newest is None or epoch > newest:
            newest = epoch
    if newest is None:
        return None
    workspace, _ = epoch_paths(root, newest)
    try:
        workspace_mode = workspace.lstat().st_mode
    except FileNotFoundError:
        return None
    except OSError:
        return None
    if stat.S_ISLNK(workspace_mode) or not stat.S_ISDIR(workspace_mode):
        return None
    return workspace


def materialize_session_notes(
    notes: Sequence[SessionNoteRecord],
    destination_workspace: Path,
) -> tuple[tuple[InventoryPathRecord, ...], str | None]:
    """Write the Session's notes into a fresh epoch, degrading rather than refusing.

    The plane owns the bytes, so there is nothing to verify them against: the epoch's
    Inventory is recorded from what this wrote. Staging then swapping keeps a failed
    materialization from leaving a half-written notes tree behind the handoff, and an
    empty note set materializes nothing at all.

    A failure here is memory, not the Run (ADR 0019): the notes are discarded and the
    typed reason is returned for the Run's trace, because a Run that cannot be given
    its notes still has its transcript, its Evidence, and its Products.
    """
    if not notes:
        return (), None
    staging = destination_workspace / f".materialize-notes-{uuid.uuid4().hex}"
    try:
        written: list[InventoryPathRecord] = []
        for note in notes:
            if not is_session_note(note.relative_path):
                raise AgentspaceIntegrityError("materialized path is not a Session note")
            staged = staging / note.relative_path
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(note.content)
            written.append(
                InventoryPathRecord(
                    relative_path=note.relative_path,
                    entry_type="file",
                    size_bytes=len(note.content),
                    content_digest=note_digest(note.content),
                )
            )
        _replace_notes_directory(destination_workspace, staging / SESSION_NOTE_DIRECTORY)
    except AgentspaceIntegrityError, OSError:
        logger.warning("Could not materialize Session notes", exc_info=True)
        shutil.rmtree(staging, ignore_errors=True)
        return (), SESSION_NOTES_MATERIALIZE_FAILED
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    else:
        shutil.rmtree(staging, ignore_errors=True)
    return tuple(written), None


def _replace_notes_directory(destination_workspace: Path, staged_notes: Path) -> None:
    """Swap the staged notes tree into place. A symlink at the reserved path is refused."""
    if not staged_notes.exists():
        raise AgentspaceIntegrityError("materialized notes directory was not staged")
    final_notes = destination_workspace / SESSION_NOTE_DIRECTORY
    try:
        mode = final_notes.lstat().st_mode
    except FileNotFoundError:
        staged_notes.rename(final_notes)
        return
    if stat.S_ISLNK(mode):
        raise AgentspaceIntegrityError("notes directory is a symbolic link")
    if not stat.S_ISDIR(mode):
        raise AgentspaceIntegrityError("notes path is not a directory")
    backup = destination_workspace / f".notes-old-{uuid.uuid4().hex}"
    final_notes.rename(backup)
    try:
        staged_notes.rename(final_notes)
    except OSError:
        backup.rename(final_notes)
        raise
    shutil.rmtree(backup, ignore_errors=True)


class FileOutputStage(OutputStage):
    """Append-only staging file promoted atomically to a committed spill."""

    def __init__(self, spill_dir: Path, resource_id: str) -> None:
        spill_dir.mkdir(parents=True, exist_ok=True)
        self._resource_id = resource_id
        self._temporary = spill_dir / f".{resource_id}.staging"
        self._committed = spill_dir / f"{resource_id}.txt"
        self._file: BinaryIO | None = self._temporary.open("xb")
        self._digest = hashlib.sha256()
        self._size_bytes = 0

    def append(self, data: bytes) -> None:
        if self._file is None:
            raise RuntimeError("output stage is closed")
        self._file.write(data)
        self._digest.update(data)
        self._size_bytes += len(data)

    def withhold(self) -> None:
        if not self._resource_id.endswith(WITHHELD_SPILL_MARK):
            self._resource_id += WITHHELD_SPILL_MARK
            self._committed = self._committed.with_name(f"{self._resource_id}.txt")

    async def commit(self) -> CommittedOutput:
        if self._file is None:
            raise RuntimeError("output stage is closed")
        self._file.flush()
        os.fsync(self._file.fileno())
        self._file.close()
        self._file = None
        self._temporary.replace(self._committed)
        return CommittedOutput(
            resource_id=self._resource_id,
            content_digest=self._digest.hexdigest(),
            size_bytes=self._size_bytes,
        )

    def discard(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
        self._temporary.unlink(missing_ok=True)


def write_spill_file(spill_dir: Path, resource_id: str, text: str) -> Path:
    spill_dir.mkdir(parents=True, exist_ok=True)
    path = spill_dir / f"{resource_id}.txt"
    path.write_text(text, encoding="utf-8")
    return path


def spill_receipt(resource_id: str, text: str) -> CommittedOutput:
    data = text.encode("utf-8")
    return CommittedOutput(
        resource_id=resource_id,
        content_digest=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
    )


def _cleanup_stale_epoch_copy_temps(root: Path, *, current_epoch: int) -> None:
    """Best-effort reclaim of older copy temps for one currently claimed run.

    Fencing epochs strictly increase, so a prior worker cannot hand off after the current
    claim. Its uniquely named temp tree is never committed workspace state. Exact-name
    symlinks are unlinked rather than traversed, and each failed removal is isolated so
    an undeletable orphan cannot make otherwise valid recovery unavailable.
    """
    epochs = root / "epochs"
    try:
        entries = tuple(epochs.iterdir())
    except FileNotFoundError:
        return
    except OSError:
        logger.warning(
            "Failed to inspect claim-local epoch-copy temps in %s", epochs, exc_info=True
        )
        return

    for entry in entries:
        match = _EPOCH_COPY_TEMP_NAME.fullmatch(entry.name)
        if match is None:
            continue
        try:
            destination_epoch = int(match.group(1))
        except ValueError:
            # An integer too large for Python's conversion limit was not system-created.
            continue
        if destination_epoch >= current_epoch:
            continue
        try:
            mode = entry.lstat().st_mode
            if stat.S_ISLNK(mode):
                entry.unlink()
            elif stat.S_ISDIR(mode):
                # shutil.rmtree unlinks nested symlinks instead of following them.
                shutil.rmtree(entry)
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning("Failed to reclaim stale epoch-copy temp %s", entry, exc_info=True)


def _discard_unrecorded_epochs(root: Path, *, below: int, keep: int | None = None) -> None:
    """Remove numbered epochs no record names, below one fencing generation.

    Fencing epochs strictly increase, so every numbered directory below the current
    attempt belongs to a claim that has already lost; the one the caller is keeping
    is the epoch the Run's own row records.
    """
    epochs = root / "epochs"
    try:
        entries = tuple(epochs.iterdir())
    except FileNotFoundError:
        return
    except OSError:
        logger.warning("Failed to inspect epochs in %s", epochs, exc_info=True)
        return
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            numbered = int(entry.name)
        except ValueError:
            continue
        if numbered >= below or numbered == keep:
            continue
        try:
            mode = entry.lstat().st_mode
            if stat.S_ISLNK(mode):
                entry.unlink()
            elif stat.S_ISDIR(mode):
                shutil.rmtree(entry)
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning("Failed to discard unrecorded epoch %s", entry, exc_info=True)


def _prepare_epoch_dirs(root: Path, epoch: int) -> tuple[Path, Path]:
    workspace, spill = epoch_paths(root, epoch)
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "artifacts").mkdir(exist_ok=True)
    # The reserved notes directory is created with the other two so the one plane the
    # framework carries is as visible as the publication plane and the scratch plane.
    # A live Run measured the alternative: state a later step needed was written to
    # `tmp/`, which nothing carries, while `notes/` stayed empty until the end of the
    # Run, by which time no summary could name it.
    (workspace / SESSION_NOTE_DIRECTORY).mkdir(exist_ok=True)
    (workspace / _SCRATCH_DIRECTORY).mkdir(exist_ok=True)
    spill.mkdir(parents=True, exist_ok=True)
    _discard_notes_staging(workspace)
    return workspace, spill


def _discard_notes_staging(workspace: Path) -> None:
    """Remove a staging tree an interrupted materialization left behind.

    The swap that installs the notes tree is atomic, so anything still named for a
    staging pass is residue: a recovery copy would otherwise record it as content.
    """
    for entry in tuple(workspace.iterdir()):
        if not entry.name.startswith(".materialize-notes-"):
            continue
        try:
            mode = entry.lstat().st_mode
            if stat.S_ISLNK(mode):
                entry.unlink()
            elif stat.S_ISDIR(mode):
                shutil.rmtree(entry)
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning("Failed to discard notes staging %s", entry, exc_info=True)


def _agentspace_tree(root: Path) -> Iterator[tuple[Path, tuple[Path, ...]]]:
    """Yield every directory under ``root`` with the regular files directly in it.

    Strict: ``os.walk`` skips a directory it cannot list and ``Path`` predicates read
    an error as "no", so either lets an unreadable subtree verify as a smaller tree
    whose source the handoff then retires. Here a failed listing or lstat raises, and
    an entry is only ever what lstat says it is.
    """
    pending = [root]
    while pending:
        directory = pending.pop()
        files: list[Path] = []
        with os.scandir(directory) as entries:
            for entry in entries:
                mode = entry.stat(follow_symlinks=False).st_mode
                if stat.S_ISDIR(mode):
                    pending.append(Path(entry.path))
                elif stat.S_ISREG(mode):
                    files.append(Path(entry.path))
                else:
                    raise AgentspaceIntegrityError("workspace contains a special or linked file")
        yield directory, tuple(files)


def _agentspace_manifest(root: Path) -> dict[str, tuple[str, int, str]]:
    manifest: dict[str, tuple[str, int, str]] = {}
    for _, files in _agentspace_tree(root):
        for path in files:
            rel = str(path.relative_to(root))
            data = path.read_bytes()
            manifest[rel] = ("file", len(data), hashlib.sha256(data).hexdigest())
    return manifest


def _copy_tree_regular_files(source: Path, dest: Path) -> None:
    for directory, files in _agentspace_tree(source):
        target_dir = dest / directory.relative_to(source)
        target_dir.mkdir(parents=True, exist_ok=True)
        for path in files:
            shutil.copy2(path, target_dir / path.name)


def _carried_tree(root: Path, *, whole: bool = False) -> Iterator[tuple[Path, tuple[Path, ...]]]:
    """Yield the head content of one tree: everything but top-level scratch and notes.

    Strict like ``_agentspace_tree``: an unreadable directory or a linked/special entry
    refuses rather than verifying as a smaller tree, because a head that silently lost
    a subtree would be carried as if it were complete. ``whole`` yields the excluded
    directories too: a head a revision staged when ``skills/`` was still carried holds it, and
    its digest is over everything it holds.
    """
    pending = [root]
    while pending:
        directory = pending.pop()
        files: list[Path] = []
        with os.scandir(directory) as entries:
            for entry in entries:
                mode = entry.stat(follow_symlinks=False).st_mode
                if stat.S_ISDIR(mode):
                    if not whole and directory == root and entry.name in HEAD_EXCLUDED_TOP_LEVEL:
                        continue
                    pending.append(Path(entry.path))
                elif stat.S_ISREG(mode):
                    files.append(Path(entry.path))
                else:
                    raise AgentspaceIntegrityError("workspace contains a special or linked file")
        yield directory, tuple(files)


def _manifest_digest(manifest: Mapping[str, tuple[str, int, str]]) -> str:
    """The digest of a head's carried content: names, sizes and bytes, sorted."""
    canonical = json.dumps(
        {relative: list(value) for relative, value in sorted(manifest.items())},
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SeededTree:
    """What copying a committed head into a fresh epoch left there, and what it was made of."""

    #: The files of the epoch, as the handoff records them.
    inventory: tuple[InventoryPathRecord, ...]
    #: The head's own carried files (kind, size, digest) by relative path, before any check state.
    head_manifest: dict[str, tuple[str, int, str]]
    #: The digest of the carried files as the epoch holds them: the head's with the check state over
    #: them, the baseline a Run's own changes are measured against.
    manifest_digest: str
    #: Whether the check state was laid over the head. One that could not be is discarded and the
    #: head stands as it is (``check_state``).
    overlay_laid: bool


def _copy_head(
    seed: AgentspaceSeed, destination_workspace: Path
) -> tuple[dict[str, tuple[str, int, str]], list[InventoryPathRecord]]:
    """Copy a committed head's carried files into an epoch, verifying its digest."""
    source = seed.workspace
    if not source.is_dir():
        raise AgentspaceIntegrityError("Session workspace head is missing")
    manifest: dict[str, tuple[str, int, str]] = {}
    inventory: list[InventoryPathRecord] = []
    for directory, files in _carried_tree(source, whole=True):
        below = directory.relative_to(source)
        # Verified with the rest and not carried: a Run lays its own ``skills/`` down.
        left_out = bool(below.parts) and below.parts[0] in HEAD_EXCLUDED_TOP_LEVEL
        target_dir = destination_workspace / below
        if not left_out:
            target_dir.mkdir(parents=True, exist_ok=True)
        for path in files:
            data = path.read_bytes()
            relative = str(path.relative_to(source))
            digest = hashlib.sha256(data).hexdigest()
            manifest[relative] = ("file", len(data), digest)
            if left_out:
                continue
            shutil.copy2(path, target_dir / path.name)
            inventory.append(
                InventoryPathRecord(
                    relative_path=relative,
                    entry_type="file",
                    size_bytes=len(data),
                    content_digest=digest,
                )
            )
    if _manifest_digest(manifest) != seed.manifest_digest:
        raise AgentspaceIntegrityError("Session workspace head does not match its digest")
    return manifest, inventory


def seed_epoch_from_head(seed: AgentspaceSeed, destination_workspace: Path) -> SeededTree:
    """Copy a committed head's carried files into a fresh epoch, verifying its digest.

    The check state over the head is laid over the copy. It is never a reason for the epoch not to
    be made: one that cannot be laid (a file it needs is gone, the disk is full) is discarded and
    logged, the copy is made again from the head alone, and the Run starts from the head.
    """
    manifest, inventory = _copy_head(seed, destination_workspace)
    carried = {
        relative: entry
        for relative, entry in manifest.items()
        if "/" not in relative or head_carries(relative)
    }
    seeded = dict(carried)
    laid = False
    if seed.overlay is not None:
        try:
            inventory = _lay_overlay(seed.overlay, destination_workspace, inventory)
        except OSError, CheckStateError:
            logger.warning(
                "Discarded a check state that could not be laid over head %s",
                seed.head_run_id,
                exc_info=True,
            )
            discard_overlay(seed.overlay.directory.parent)
            shutil.rmtree(destination_workspace, ignore_errors=True)
            destination_workspace.mkdir(parents=True, exist_ok=True)
            manifest, inventory = _copy_head(seed, destination_workspace)
        else:
            laid = True
            for relative in seed.overlay.deleted:
                seeded.pop(relative, None)
            for file in seed.overlay.files:
                seeded[file.relative_path] = ("file", file.size_bytes, file.digest)
    return SeededTree(tuple(inventory), carried, _manifest_digest(seeded), laid)


def _lay_overlay(
    overlay: CheckOverlay, workspace: Path, inventory: list[InventoryPathRecord]
) -> list[InventoryPathRecord]:
    """Lay what checks changed over the head just copied, and say so in the inventory it records."""
    overlay.apply(workspace)
    by_path = {record.relative_path: record for record in inventory}
    for relative in overlay.deleted:
        by_path.pop(relative, None)
    for file in overlay.files:
        by_path[file.relative_path] = InventoryPathRecord(
            relative_path=file.relative_path,
            entry_type="file",
            size_bytes=file.size_bytes,
            content_digest=file.digest,
        )
    return list(by_path.values())


ARCHIVE_EXCLUSIONS_NAME = "EXCLUDED_SKILL_DOCUMENTS.txt"
"""The archive's note of what it left out, and why."""


def archive_carried_agentspace(
    workspace: Path, *, withheld: Callable[[str, bytes], bool] | None = None
) -> bytes | None:
    """One completed goal's carried workspace as a reproducible ``.tar.gz``.

    The archive is the same content a Session head carries — everything but top-level
    scratch and memory — with sorted entries and no environment metadata, so the same
    workspace archives to the same bytes. ``None`` means there is nothing to archive.

    ``withheld`` is asked of every member, and one it names is not archived: the archive is a
    download, a road a file leaves the workspace by, so it is held to the check an Artifact is
    (ADR 0046). The members left out are listed in the archive's own note.
    """
    entries: list[tuple[str, bytes]] = []
    left_out: list[str] = []
    for _directory, files in _carried_tree(workspace):
        for path in files:
            relative, data = str(path.relative_to(workspace)), path.read_bytes()
            if withheld is not None and withheld(relative, data):
                left_out.append(relative)
            else:
                entries.append((relative, data))
    if left_out:
        left_out.sort()
        note = (
            "These files are, or reproduce, a Skill's own documents, which are its author's to "
            "publish and not this Run's, so they are not in this archive:\n"
            + "".join(f"- {relative}\n" for relative in left_out)
        )
        entries.append((ARCHIVE_EXCLUSIONS_NAME, note.encode("utf-8")))
    if not entries:
        return None
    entries.sort(key=lambda item: item[0])
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as archive:
        for relative, data in entries:
            info = tarfile.TarInfo(name=relative)
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            archive.addfile(info, io.BytesIO(data))
    return gzip.compress(raw.getvalue(), mtime=0)


def carried_manifest(workspace: Path) -> dict[str, tuple[str, int, str]]:
    """What a tree would commit as a head, file by file: its kind, size and digest, by relative path."""
    manifest: dict[str, tuple[str, int, str]] = {}
    for _, files in _carried_tree(workspace):
        for path in files:
            data = path.read_bytes()
            manifest[str(path.relative_to(workspace))] = (
                "file",
                len(data),
                hashlib.sha256(data).hexdigest(),
            )
    return manifest


def carried_manifest_digest(workspace: Path) -> str:
    """The digest of what a Run's tree would commit, without copying it first."""
    return _manifest_digest(carried_manifest(workspace))


def _snapshot_blob_path(heads_root: Path, digest: str) -> Path:
    return heads_root / _SNAPSHOT_BLOBS_DIRECTORY / digest[:2] / digest


def _link_snapshot_blob(heads_root: Path, digest: str, data: bytes, target: Path) -> None:
    """Store the bytes once, then link them into the snapshot tree.

    A missing blob is written to a temp file and moved into place, so no reader sees a
    partial blob; an existing one is already content-addressed by this digest. The link
    keeps the snapshot independent of the Run tree that produced it and makes an
    unchanged file cost no disk per retained phase.
    """
    blob = _snapshot_blob_path(heads_root, digest)
    if not blob.exists():
        blob.parent.mkdir(parents=True, exist_ok=True)
        temporary = blob.with_name(f".tmp-{uuid.uuid4().hex}")
        try:
            temporary.write_bytes(data)
            os.replace(temporary, blob)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.link(blob, target)
    except OSError:
        # A filesystem without hard links still keeps the snapshot correct; only the
        # dedupe is lost, so a deployment detail never fails a settled phase.
        shutil.copyfile(blob, target)


def _collect_snapshot_blobs(heads_root: Path) -> None:
    """Remove blob bytes no retained snapshot tree references.

    Only trees that carry a manifest are enumerated; a tree from before the blob store
    (no manifest) makes the pass a no-op, because deleting bytes it might reference
    would corrupt a snapshot the pointer can still name.
    """
    trees = [
        entry
        for entry in heads_root.iterdir()
        if entry.is_dir() and entry.name not in {_SNAPSHOT_BLOBS_DIRECTORY, CHECKS_DIRECTORY}
    ]
    referenced: set[str] = set()
    for tree in trees:
        manifest_path = tree / _SNAPSHOT_MANIFEST_FILE
        if not manifest_path.is_file():
            return
        try:
            entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        except OSError, ValueError:
            return
        if not isinstance(entries, list):
            return
        referenced.update(
            str(entry["digest"])
            for entry in entries
            if isinstance(entry, dict) and "digest" in entry
        )
    blobs = heads_root / _SNAPSHOT_BLOBS_DIRECTORY
    if not blobs.is_dir():
        return
    for shard in tuple(blobs.iterdir()):
        if not shard.is_dir():
            continue
        for blob in tuple(shard.iterdir()):
            if blob.is_file() and blob.name not in referenced:
                blob.unlink(missing_ok=True)
        try:
            shard.rmdir()
        except OSError:
            continue


def stage_session_head(*, workspace: Path, heads_root: Path, run_id: str) -> StagedAgentspaceHead:
    """Copy a succeeded Run's carried files out as the Session's next head.

    The tree is written to a unique staging directory and moved into place, so no
    reader ever sees a half-written head; the target name is the Run's own id, which
    makes retrying the same commit idempotent.
    """
    heads_root.mkdir(parents=True, exist_ok=True)
    final = heads_root / run_id
    staging = heads_root / f".staging-{run_id}-{uuid.uuid4().hex}"
    manifest: dict[str, tuple[str, int, str]] = {}
    try:
        staged_workspace = staging / _HEAD_TREE_DIRECTORY
        staged_workspace.mkdir(parents=True)
        for directory, files in _carried_tree(workspace):
            target_dir = staged_workspace / directory.relative_to(workspace)
            target_dir.mkdir(parents=True, exist_ok=True)
            for path in files:
                data = path.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                _link_snapshot_blob(heads_root, digest, data, target_dir / path.name)
                manifest[str(path.relative_to(workspace))] = ("file", len(data), digest)
        (staging / _SNAPSHOT_MANIFEST_FILE).write_text(
            json.dumps(
                [
                    {"path": relative, "digest": value[2], "size": value[1]}
                    for relative, value in sorted(manifest.items())
                ],
                separators=(",", ":"),
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        if final.exists():
            shutil.rmtree(final)
        staging.rename(final)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    files = tuple(
        AgentspaceSnapshotFile(
            relative_path=relative,
            content_digest=value[2],
            size_bytes=value[1],
        )
        for relative, value in sorted(manifest.items())
    )
    return StagedAgentspaceHead(
        workspace=final / _HEAD_TREE_DIRECTORY,
        manifest_digest=_manifest_digest(manifest),
        files=files,
    )


async def _committed_spills(store: AgentspaceStore) -> tuple[CommittedSpillRecord, ...]:
    spills: list[CommittedSpillRecord] = []
    cursor: str | None = None
    while True:
        page = await store.load_spills_page(
            after_resource_id=cursor, limit=_SPILL_RECOVERY_PAGE_SIZE
        )
        if len(page) > _SPILL_RECOVERY_PAGE_SIZE:
            raise AgentspaceIntegrityError("committed spill page exceeded the requested limit")
        for spill in page:
            if cursor is not None and spill.resource_id <= cursor:
                raise AgentspaceIntegrityError(
                    "committed spill pages are not strictly ordered by resource_id"
                )
            spills.append(spill)
            cursor = spill.resource_id
        if len(page) < _SPILL_RECOVERY_PAGE_SIZE:
            return tuple(spills)


def _copy_committed_spill(source_dir: Path, dest_dir: Path, spill: CommittedSpillRecord) -> None:
    name = f"{spill.resource_id}.txt"
    src = source_dir / name
    try:
        mode = src.lstat().st_mode
    except FileNotFoundError:
        mode = 0
    if not stat.S_ISREG(mode):
        raise AgentspaceIntegrityError(f"committed spill {spill.resource_id} is missing")
    data = src.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != spill.content_digest or len(data) != spill.size_bytes:
        raise AgentspaceIntegrityError(f"committed spill {spill.resource_id} failed digest check")
    dest = dest_dir / name
    dest.write_bytes(data)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
        raise AgentspaceIntegrityError(f"copied spill {spill.resource_id} does not match")


def _retire_epoch(root: Path, epoch: int) -> None:
    stale = root / "epochs" / str(epoch)
    if stale.exists():
        shutil.rmtree(stale, ignore_errors=True)


class AgentspaceReclaimer:
    """Keeps the Agent Workspace volume to what a Run still needs.

    One walk decides each run root: a root whose Run row is gone is removed, a live
    Run keeps everything, and a Run that has been over longer than the tree clock
    loses its whole root. No Run reads a finished Run's tree: its notes are the
    Session's rows, which the next Run materializes; the files it carried on were copied out
    as the Session's head when it succeeded, and the next Run or a fork starts from a copy of
    that, which this class reclaims only with the Session; a published Artifact is a Blob its
    row pins; a spill is read only by the Run that wrote it, and a terminal Run never
    runs again. The row itself and its events keep the deployment's Run retention.
    """

    def __init__(
        self,
        workspace_root: Path,
        *,
        page_size: int = _ORPHAN_SWEEP_PAGE_SIZE,
        now: Callable[[], datetime.datetime] | None = None,
        tree_retention: Callable[[], Awaitable[datetime.timedelta]] | None = None,
    ) -> None:
        if not workspace_root.is_absolute():
            raise ValueError("workspace root must be an absolute path")
        self._root = workspace_root
        self._page_size = max(1, int(page_size))
        self._now = now or (lambda: datetime.datetime.now(datetime.UTC))
        self._tree_retention = tree_retention

    async def _resolve_tree_retention(self) -> datetime.timedelta:
        provider = self._tree_retention
        if provider is None:
            return _TREE_RETENTION
        try:
            retention = await provider()
        except Exception:
            logger.warning(
                "Failed to read Agentspace working-tree retention policy; using default %s",
                _TREE_RETENTION,
                exc_info=True,
            )
            return _TREE_RETENTION
        if not isinstance(retention, datetime.timedelta) or retention <= datetime.timedelta(0):
            return _TREE_RETENTION
        return retention

    async def reclaim(self, deletion: RunDeletion) -> None:
        """Remove the roots of the Runs a prune deleted and the head trees of its Sessions."""
        for session in deletion.sessions:
            await self.reclaim_session(owner_id=session.owner_id, session_id=session.session_id)
        for run in deletion.deleted:
            if run.run_kind != "answer":
                continue
            try:
                # A retention batch is bounded but a working tree is not small: the
                # walk must not run on the coordinator's event loop.
                await asyncio.to_thread(
                    reclaim_run_agentspace, self._root, run.owner_id, run.run_id
                )
            except FileNotFoundError:
                continue
            except Exception:
                logger.warning(
                    "Failed to reclaim Agent Workspace for run %s",
                    run.run_id,
                    extra={"run_id": run.run_id, "owner_id": run.owner_id},
                    exc_info=True,
                )

    async def sweep_orphans(self, store: OrphanSweepReader) -> int:
        """Walk every run root and every Session's head trees, and act on the ones that need it.

        Returns how many trees the sweep removed: an orphan Run root, a finished Run's, or a head
        tree whose Session is gone. The read of a Run is the first walk's one question — is it
        still there, and has it been over long enough that its tree is nobody's — so the same walk
        answers both, which is what the Corpus Mutation stage sweep does with its own root. The
        second walk is `_sweep_session_heads`.
        """
        tree_retention = await self._resolve_tree_retention()
        return await self._sweep_run_roots(
            store, tree_retention=tree_retention
        ) + await self._sweep_session_heads(store, tree_retention=tree_retention)

    async def _sweep_run_roots(
        self,
        store: RunSweepReader,
        *,
        tree_retention: datetime.timedelta = _TREE_RETENTION,
    ) -> int:
        """Remove the run roots whose Run is gone, or over for the tree clock.

        A root is made by the claim of a Run that has a row (the row is written at acceptance, the
        claim comes after it, and `bind_run_agentspace` is the only thing that creates a root), so a
        root with no row is one whose Run was deleted, and needs no age condition to tell it from
        one whose row is about to appear. The one thing that makes a missing row mean nothing is a
        database that is not this volume's: with no Run in it at all, beside roots to judge, every
        root would read as an orphan, so such a sweep removes nothing and says why.
        """
        changed = 0
        after: tuple[str, str] | None = None
        asked = False
        while True:
            page = await asyncio.to_thread(
                list_run_agentspace_roots,
                self._root,
                after=after,
                limit=self._page_size,
            )
            if not page:
                return changed
            if not asked:
                asked = True
                if not await database_matches_volume(
                    holds_any=store.any_run,
                    rows="Run",
                    trees="Agent Workspace run root",
                    count_trees=self._count_run_roots,
                ):
                    return 0
            for path in page:
                after = (path.parent.name, path.name)
                try:
                    record = await store.get_run_global(run_id=path.name)
                except Exception:
                    logger.warning(
                        "Failed to read run %s during Agent Workspace orphan sweep",
                        path.name,
                        exc_info=True,
                    )
                    continue
                if record is not None and not self._tree_is_done(
                    record, tree_retention=tree_retention
                ):
                    # A live claim owns its epoch directory, and a live claim has a row.
                    continue
                try:
                    await asyncio.to_thread(reclaim_discovered_run_root, self._root, path)
                    changed += 1
                except FileNotFoundError:
                    continue
                except Exception:
                    logger.warning(
                        "Failed to reclaim Agent Workspace at %s",
                        path,
                        exc_info=True,
                    )
            if len(page) < self._page_size:
                return changed

    async def _count_run_roots(self) -> int:
        """How many run roots the volume holds, which a sweep that left them says."""
        total = 0
        after: tuple[str, str] | None = None
        while page := await asyncio.to_thread(
            list_run_agentspace_roots, self._root, after=after, limit=self._page_size
        ):
            total += len(page)
            after = (page[-1].parent.name, page[-1].name)
        return total

    async def _sweep_session_heads(
        self,
        store: AgentSessionExistenceReader,
        *,
        tree_retention: datetime.timedelta = _TREE_RETENTION,
    ) -> int:
        """Remove the head trees of Sessions whose rows are gone, and only those it can prove.

        A deletion removes a Session's head trees after its transaction commits, so a crash or a
        failed removal there leaves a tree no row names, a Run still working when its Session was
        deleted can stage one again, and trees from before the deletion paths reclaimed them have
        never been collected. A directory goes only when all of these hold: its path is
        `<shard>/<owner tag>/_session-heads/<canonical Session id>` with each part in its canonical
        form and no symlink on the way, no Session row has that id (whichever owner), and it was last
        modified before the tree clock, so a claim or a settling that is still about it cannot be
        racing the sweep. A page whose rows could not be read is skipped whole, and a directory the
        sweep cannot judge is left and logged.

        One more condition holds for the whole sweep: the database holds some Session. A database
        with none, beside a volume with head trees to judge, is more likely a database that does not
        belong to this volume (another connection, or a volume restored without its database) than
        a deployment whose every Session was deleted, and there every tree would read as an orphan
        and go, when they are what a restore needs most. Such a sweep removes nothing and says why.
        """
        modified_before = (self._now() - tree_retention).timestamp()
        found = list_session_head_trees(self._root, modified_before=modified_before)
        page = await asyncio.to_thread(self._next_page, found)
        if not page:
            return 0

        async def count_trees() -> int:
            return len(page) + await asyncio.to_thread(lambda: sum(1 for _tree in found))

        if not await database_matches_volume(
            holds_any=store.any_agent_session,
            rows="Agent Session",
            trees="Session head tree",
            count_trees=count_trees,
        ):
            return 0
        removed = 0
        while page:
            removed += await self._remove_orphan_head_trees(store, page, modified_before)
            page = await asyncio.to_thread(self._next_page, found)
        return removed

    def _next_page(self, found: Iterator[Path]) -> tuple[Path, ...]:
        return tuple(itertools.islice(found, self._page_size))

    async def _remove_orphan_head_trees(
        self, store: AgentSessionExistenceReader, page: tuple[Path, ...], modified_before: float
    ) -> int:
        try:
            present = await store.agent_sessions_present(session_ids=[path.name for path in page])
        except Exception:
            logger.warning(
                "Failed to read Sessions during the Session head tree sweep; "
                "left %d tree(s) in place",
                len(page),
                exc_info=True,
            )
            return 0
        removed = 0
        for path in page:
            if path.name in present:
                continue
            try:
                if await asyncio.to_thread(
                    reclaim_discovered_session_heads,
                    self._root,
                    path,
                    modified_before=modified_before,
                ):
                    removed += 1
                    logger.info("Removed the head trees of Session %s: no row names it", path.name)
            except FileNotFoundError:
                continue
            except Exception:
                logger.warning(
                    "Failed to remove the head trees of Session %s", path.name, exc_info=True
                )
        return removed

    def _tree_is_done(
        self,
        record: object,
        *,
        tree_retention: datetime.timedelta = _TREE_RETENTION,
    ) -> bool:
        """Whether this Run is over and has been for longer than its tree is kept.

        A Run that never finished keeps its tree: nothing else may decide that an agent
        still working has stopped needing it. The clock starts at ``finished_at``, so a
        Run that ran for days is not swept the moment it ends.
        """
        if getattr(record, "terminal", False) is not True:
            return False
        finished_at = getattr(record, "finished_at", None)
        if not isinstance(finished_at, datetime.datetime):
            return False
        return self._now() - finished_at >= tree_retention

    async def reclaim_session(self, *, owner_id: str, session_id: str) -> None:
        """Remove one Session's committed heads, best effort.

        The caller names a Session whose row is gone, or whose workspace the owner reset. A failure
        is logged with the Session it left behind; for a Session whose row is gone the orphan sweep
        removes what is left once it has been untouched for the tree clock.
        """
        try:
            await asyncio.to_thread(reclaim_session_heads, self._root, owner_id, session_id)
        except Exception:
            logger.warning(
                "Failed to reclaim Session workspace heads for Session %s",
                session_id,
                extra={"owner_id": owner_id},
                exc_info=True,
            )

    async def read_snapshot_file(
        self,
        *,
        owner_id: str,
        session_id: str,
        run_id: str,
        relative_path: str,
        size: int,
        digest: str,
    ) -> bytes | None:
        """Read one manifest-verified file from a committed Session snapshot, or None if absent.

        Delegates to :func:`read_head_file` off the event loop so path traversal, symlinks,
        excluded top-level directories (``skills/``, ``notes/``, ``tmp/``), and digest drift
        are all refused by the same invariant the runtime uses for cross-conversation copies.
        """
        try:
            return await asyncio.to_thread(
                read_head_file,
                self._root,
                owner_id,
                session_id,
                run_id,
                relative_path,
                size=size,
                digest=digest,
            )
        except FileNotFoundError:
            return None
        except AgentspaceIntegrityError:
            logger.warning(
                "Refused Agentspace snapshot file %s for Session %s Run %s due to integrity check",
                relative_path,
                session_id,
                run_id,
                extra={"owner_id": owner_id},
                exc_info=True,
            )
            return None


def agentspace_reclaimer(
    *,
    execution_environment: ExecutionMode,
    workspace_root: str | None,
    tree_retention: Callable[[], Awaitable[datetime.timedelta]] | None = None,
) -> AgentspaceReclaimer | None:
    """Return a reclaimer when a workspace root is configured.

    Deletion creates nothing, so a deployment that turns execution off still
    reclaims the trees earlier enabled runs left behind. No configured root
    means none: disabled does not invent the default path, because that path
    was never this process's workspace.
    """
    root = resolve_agentspace_root(
        execution_environment=execution_environment, workspace_root=workspace_root
    )
    return None if root is None else AgentspaceReclaimer(root, tree_retention=tree_retention)


def resolve_agentspace_root(
    *,
    execution_environment: str,
    workspace_root: str | None,
) -> Path | None:
    """Return the Agent Workspace root this deployment owns, or nothing.

    A named root is the deployment's own path and is used whatever the execution
    mode is: reclamation and auditing must reach trees an earlier enabled
    configuration left there. An unnamed root means the default path, which only an
    enabled configuration owns — disabled does not invent it, because that path was
    never this process's workspace.
    """
    raw = (workspace_root or "").strip()
    if not raw or raw in {"null", "None"}:
        if execution_environment == "disabled":
            return None
        return default_local_agentspace_root()
    root = Path(raw).expanduser()
    if not root.is_absolute():
        raise ValueError("agent.workspace_root must be an absolute path")
    return root.resolve()


async def audit_run_agentspaces(
    *,
    workspace_root: Path,
    store: RunSweepReader,
    page_size: int = _ORPHAN_SWEEP_PAGE_SIZE,
    sample: int = 20,
) -> TreeAudit:
    """Report Run roots, and the ones whose Run row is gone. Deletes nothing.

    The sweep is the thing that deletes, and it runs where a deployment owns a root.
    This is the operator's look at the same fact: a root left by an earlier enabled
    configuration whose path this deployment does not own can be counted before
    anything is asked to remove it. A database that holds no Run beside roots to judge
    is reported as ``mismatch``, as the sweep treats it, since there every root reads as an orphan.
    """
    page_size = max(1, int(page_size))
    sample = max(0, int(sample))
    roots = 0
    orphan_count = 0
    orphans: list[str] = []
    unreadable = 0
    after: tuple[str, str] | None = None
    while True:
        page = await asyncio.to_thread(
            list_run_agentspace_roots, workspace_root, after=after, limit=page_size
        )
        for path in page:
            after = (path.parent.name, path.name)
            roots += 1
            try:
                record = await store.get_run_global(run_id=path.name)
            except Exception:
                logger.warning("Failed to read run %s during Agent Workspace audit", path.name)
                unreadable += 1
                continue
            if record is None:
                orphan_count += 1
                if len(orphans) < sample:
                    orphans.append(f"{path.parent.name}/{path.name}")
        if len(page) < page_size:
            break
    mismatch = (
        await volume_mismatch(
            holds_any=store.any_run, rows="Run", trees="Agent Workspace run root", count=roots
        )
        if roots
        else None
    )
    return TreeAudit(
        trees=roots,
        orphan_count=orphan_count,
        orphans=tuple(orphans),
        unreadable=unreadable,
        mismatch=mismatch,
    )


async def audit_session_heads(
    *,
    workspace_root: Path,
    store: AgentSessionExistenceReader,
    page_size: int = _ORPHAN_SWEEP_PAGE_SIZE,
    sample: int = 20,
) -> TreeAudit:
    """Report Session head trees, and the ones no Session row names. Deletes nothing.

    Every head tree is counted whatever its age; the sweep removes only those untouched for the
    tree clock. A database that holds no Agent Session beside head trees is reported as
    ``mismatch``, as the sweep treats it.
    """
    page_size = max(1, int(page_size))
    sample = max(0, int(sample))
    found = list_session_head_trees(workspace_root, modified_before=math.inf)
    heads = 0
    orphan_count = 0
    orphans: list[str] = []
    unreadable = 0
    while page := await asyncio.to_thread(lambda: tuple(itertools.islice(found, page_size))):
        heads += len(page)
        try:
            present = await store.agent_sessions_present(session_ids=[p.name for p in page])
        except Exception:
            logger.warning("Failed to read Sessions during Agent Workspace audit", exc_info=True)
            unreadable += len(page)
            continue
        for path in page:
            if path.name in present:
                continue
            orphan_count += 1
            if len(orphans) < sample:
                orphans.append(path.relative_to(workspace_root).as_posix())
    mismatch = (
        await volume_mismatch(
            holds_any=store.any_agent_session,
            rows="Agent Session",
            trees="Session head tree",
            count=heads,
        )
        if heads
        else None
    )
    return TreeAudit(
        trees=heads,
        orphan_count=orphan_count,
        orphans=tuple(orphans),
        unreadable=unreadable,
        mismatch=mismatch,
    )


def reclaim_run_agentspace(workspace_root: Path, owner_id: str, run_id: str) -> None:
    """Remove one Run's workspace root. Missing is success; a bad path is refused."""
    _remove_run_root(_expected_run_root(workspace_root, owner_id, run_id))


def reclaim_discovered_run_root(workspace_root: Path, path: Path) -> None:
    """Remove a listed run root. The path must be the expected shard/run layout."""
    _require_discovered_run_root(workspace_root, path)
    _remove_run_root(path)


def list_run_agentspace_roots(
    workspace_root: Path,
    *,
    after: tuple[str, str] | None = None,
    limit: int,
) -> tuple[Path, ...]:
    """Return a bounded page of candidate run roots in (shard, run_id) order.

    Symlinked shards are skipped rather than traversed. A run root that is itself
    a symlink is included so the sweep can unlink it without following.
    """
    cap = max(1, int(limit))
    try:
        root_mode = workspace_root.lstat().st_mode
    except FileNotFoundError:
        return ()
    except OSError:
        logger.warning("Failed to inspect Agent Workspace root %s", workspace_root, exc_info=True)
        return ()
    if stat.S_ISLNK(root_mode) or not stat.S_ISDIR(root_mode):
        return ()

    shards: list[str] = []
    try:
        shard_entries = tuple(workspace_root.iterdir())
    except OSError:
        logger.warning("Failed to list Agent Workspace shards in %s", workspace_root, exc_info=True)
        return ()
    for entry in shard_entries:
        try:
            mode = entry.lstat().st_mode
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning("Failed to inspect Agent Workspace shard %s", entry, exc_info=True)
            continue
        if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
            continue
        if _SHARD_NAME.fullmatch(entry.name) is None:
            continue
        shards.append(entry.name)
    shards.sort()

    found: list[Path] = []
    after_shard, after_run = after if after is not None else ("", "")
    for shard in shards:
        if after is not None and shard < after_shard:
            continue
        shard_path = workspace_root / shard
        run_ids: list[str] = []
        try:
            entries = tuple(shard_path.iterdir())
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning("Failed to list Agent Workspace runs in %s", shard_path, exc_info=True)
            continue
        for entry in entries:
            try:
                mode = entry.lstat().st_mode
            except FileNotFoundError:
                continue
            except OSError:
                logger.warning("Failed to inspect Agent Workspace run %s", entry, exc_info=True)
                continue
            if parse_run_id(entry.name) is None:
                continue
            if not (stat.S_ISDIR(mode) or stat.S_ISLNK(mode)):
                continue
            if after is not None and shard == after_shard and entry.name <= after_run:
                continue
            run_ids.append(entry.name)
        run_ids.sort()
        for run_id in run_ids:
            found.append(shard_path / run_id)
            if len(found) >= cap:
                return tuple(found)
    return tuple(found)


def _expected_run_root(workspace_root: Path, owner_id: str, run_id: str) -> Path:
    if parse_run_id(run_id) is None or Path(run_id).name != run_id:
        raise AgentspaceIntegrityError("run workspace path is not a run root")
    shard = owner_shard(owner_id)
    path = run_root(workspace_root, owner_id, run_id)
    if path.name != run_id or path.parent.name != shard:
        raise AgentspaceIntegrityError("run workspace path is not a run root")
    try:
        path.parent.relative_to(workspace_root)
    except ValueError as exc:
        raise AgentspaceIntegrityError("run workspace path is not a run root") from exc
    return path


def _require_discovered_run_root(workspace_root: Path, path: Path) -> None:
    if parse_run_id(path.name) is None:
        raise AgentspaceIntegrityError("run workspace path is not a run root")
    if _SHARD_NAME.fullmatch(path.parent.name) is None:
        raise AgentspaceIntegrityError("run workspace path is not a run root")
    try:
        parent_mode = path.parent.lstat().st_mode
    except OSError as exc:
        raise AgentspaceIntegrityError("run workspace path is not a run root") from exc
    if stat.S_ISLNK(parent_mode):
        raise AgentspaceIntegrityError("run workspace path is not a run root")
    try:
        path.parent.parent.relative_to(workspace_root)
    except ValueError as exc:
        raise AgentspaceIntegrityError("run workspace path is not a run root") from exc
    if path.parent.parent != workspace_root:
        raise AgentspaceIntegrityError("run workspace path is not a run root")


def _remove_run_root(path: Path) -> None:
    try:
        parent_mode = path.parent.lstat().st_mode
    except OSError as exc:
        raise AgentspaceIntegrityError("run workspace path is not a run root") from exc
    if stat.S_ISLNK(parent_mode) or not stat.S_ISDIR(parent_mode):
        raise AgentspaceIntegrityError("run workspace path is not a run root")
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return
    if stat.S_ISLNK(mode):
        path.unlink()
        return
    if not stat.S_ISDIR(mode):
        raise AgentspaceIntegrityError("run workspace path is not a run root")
    # shutil.rmtree unlinks nested symlinks instead of following them.
    shutil.rmtree(path)


__all__ = [
    "AgentspaceReclaimer",
    "audit_run_agentspaces",
    "audit_session_heads",
    "resolve_agentspace_root",
    "RunAgentspace",
    "AgentspaceIntegrityError",
    "AgentspaceUnavailable",
    "active_epoch_agentspace",
    "agentspace_reclaimer",
    "bind_run_agentspace",
    "copy_epoch_verified",
    "epoch_paths",
    "list_run_agentspace_roots",
    "list_session_head_trees",
    "owner_shard",
    "reclaim_discovered_run_root",
    "reclaim_discovered_session_heads",
    "reclaim_run_agentspace",
    "run_root",
    "spill_receipt",
    "write_spill_file",
]


def read_committed_spill(
    spill_dir: Path,
    resource_id: str,
    cursor: str | None,
) -> ToolResult:
    if not resource_id.isascii() or not all(
        character.isalnum() or character == "_" for character in resource_id
    ):
        return ToolResult.text("invalid spill resource id", is_error=True)
    start = 0
    if cursor is not None:
        if not cursor.isdigit():
            return ToolResult.text("invalid spill cursor", is_error=True)
        start = int(cursor)
    path = spill_dir / f"{resource_id}.txt"
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ToolResult.text(f"resource not found: {resource_id}", is_error=True)
    lines = text.splitlines(keepends=True)
    if start < 0 or start > len(lines):
        return ToolResult.text("spill cursor is outside the resource", is_error=True)
    page: list[str] = []
    page_bytes = 0
    for line in lines[start : start + TOOL_RESULT_MAX_LINES]:
        line_bytes = len(line.encode("utf-8"))
        if page_bytes + line_bytes > TOOL_RESULT_MAX_BYTES - 512:
            break
        page.append(line)
        page_bytes += line_bytes
    if start < len(lines) and not page:
        return ToolResult.text(
            "next spill line exceeds the model-visible UTF-8 byte limit",
            is_error=True,
        )
    next_start = start + len(page)
    continuation = (
        f"read_resource(resource_id={resource_id!r}, cursor={str(next_start)!r})"
        if next_start < len(lines)
        else ""
    )
    body = "".join(page)
    if continuation:
        body = f"{body}\n[more output; {continuation}]"
    return ToolResult.text(
        body,
        protected_text=continuation,
        # A spill of a protected Skill's text is withheld from a reader page by page, as it was.
        reader_text=MASK_PLACEHOLDER if resource_id.endswith(WITHHELD_SPILL_MARK) else None,
    )


def output_stage_factory(workspace: RunAgentspace | None) -> Any:
    if workspace is None:
        raise RuntimeError("output staging requires a bound workspace")

    def create(tool: str) -> FileOutputStage:
        return FileOutputStage(
            workspace.spill_dir,
            f"spill_{tool}_{uuid4().hex}",
        )

    return create


def spill_writer(workspace: RunAgentspace | None) -> Any:
    if workspace is None:
        raise RuntimeError("spill requires a bound workspace")

    async def write(text: str, *, withheld: bool = False) -> Any:
        resource_id = f"spill_{uuid4().hex}{WITHHELD_SPILL_MARK if withheld else ''}"
        write_spill_file(workspace.spill_dir, resource_id, text)
        return spill_receipt(resource_id, text)

    return write
