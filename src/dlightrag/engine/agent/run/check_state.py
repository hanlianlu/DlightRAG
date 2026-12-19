# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a check leaves in a Session's workspace between two Runs.

A check is a command run in the carried workspace with no Run behind it, so it has no Run id to
commit a snapshot under and must never move the Session's head. What it writes is kept beside the
heads as an *overlay*: the files it created or changed since the head it ran on, and the files it
removed. The next check and the next Run that starts from that head lay the overlay over it, so a
file a check wrote is there for both, and the files stay the Session's.

An overlay belongs to one head and says which. It is only ever read for that head: a Run that
succeeds moves the head, and the overlay it was seeded with is in the tree that Run committed, so
what is left under the old head is stale and is removed when something next reads it. A Run that
fails or is cancelled leaves the head where it was, and the overlay with it.

The overlay is replaced whole, as a new numbered generation, written beside the old one and
completed by its manifest before it counts: a crash leaves the previous generation or an unfinished
directory that nothing reads. A generation's name carries a token of its own, so two writers that
count the same number cannot collide.

An overlay is never a reason for a Run or a check not to start: one that cannot be read whole, or
cannot be laid over its head (the disk is full, a path changed kind), is discarded and logged, and
the head is used as it stands.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import stat
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dlightrag.engine.agent.path_component import is_path_component

logger = logging.getLogger(__name__)

#: Beside the heads of a Session, below which each lane keeps its overlay and its scratch trees. The
#: sweeps that walk a Session's head trees leave it alone by this name.
CHECKS_DIRECTORY = "_checks"

#: How much one check may change of the carried files, and so how much an overlay holds. A check
#: keeps its own state in a few small files; what is larger is a check doing a Run's work.
MAX_OVERLAY_FILES = 1_000
MAX_OVERLAY_BYTES = 64 * 1024 * 1024

_GENERATION = re.compile(r"^state-([0-9]{8})-[0-9a-f]{8}$")
_MANIFEST = "state.json"
_FILES = "files"


class CheckStateError(Exception):
    """An overlay that cannot be read or written as it should be."""


class CheckStateTooLarge(CheckStateError):
    """A check changed more of the carried files than an overlay holds."""


@dataclass(frozen=True, slots=True)
class OverlayFile:
    relative_path: str
    digest: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class CheckOverlay:
    """The files checks changed over one head, as the generation directory that holds them."""

    directory: Path
    head_run_id: str
    files: tuple[OverlayFile, ...]
    deleted: tuple[str, ...]

    def verify(self) -> list[tuple[str, bytes]]:
        """Every file of the overlay, read and checked against its digest, by relative path."""
        loaded: list[tuple[str, bytes]] = []
        for file in self.files:
            data = (self.directory / _FILES / file.relative_path).read_bytes()
            if hashlib.sha256(data).hexdigest() != file.digest:
                raise CheckStateError("a file of the check state does not match its digest")
            loaded.append((file.relative_path, data))
        return loaded

    def apply(self, workspace: Path) -> None:
        """Lay the overlay over a workspace seeded from its head: every file verified before one is written.

        What the check removed goes first, then what it wrote, and a path that is a directory where a
        file is to be written (or the reverse, at any level) gives way: a check that swapped a file
        and a directory leaves a state that lays over its head like any other.
        """
        loaded = self.verify()
        for relative in self.deleted:
            _remove(workspace, relative)
        for relative, data in loaded:
            _clear_the_way(workspace, relative)
            target = workspace / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)


def _remove(workspace: Path, relative: str) -> None:
    """Remove the entry at ``relative`` whatever it is; a link is removed and never followed."""
    target = workspace / relative
    try:
        mode = target.lstat().st_mode
    except FileNotFoundError, NotADirectoryError:
        return
    if stat.S_ISDIR(mode):
        shutil.rmtree(target)
    else:
        target.unlink()


def _clear_the_way(workspace: Path, relative: str) -> None:
    """Make ``workspace/relative`` writable as a file: no file or link on the way down, no directory in its place."""
    parts = relative.split("/")
    for depth in range(1, len(parts)):
        ancestor = workspace.joinpath(*parts[:depth])
        try:
            mode = ancestor.lstat().st_mode
        except FileNotFoundError:
            return
        if not stat.S_ISDIR(mode):
            ancestor.unlink()
            return
    _remove(workspace, relative)


@dataclass(frozen=True, slots=True)
class PendingOverlay:
    """What a check changed of the carried files, read and bounded, and not yet kept.

    ``changed`` holds the bytes of each file the check created or changed, by relative path, and
    ``deleted`` the paths it removed. More than an overlay holds is refused here, when the check
    ends, so a check that changed too much fails and keeps nothing.
    """

    changed: Mapping[str, bytes]
    deleted: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.changed) > MAX_OVERLAY_FILES or len(self.deleted) > MAX_OVERLAY_FILES:
            raise CheckStateTooLarge(f"more than {MAX_OVERLAY_FILES} files changed")
        if sum(len(data) for data in self.changed.values()) > MAX_OVERLAY_BYTES:
            raise CheckStateTooLarge(f"more than {MAX_OVERLAY_BYTES // (1024 * 1024)} MiB changed")

    def write(self, lane_dir: Path, head_run_id: str) -> None:
        """Replace the lane's overlay with this one.

        Nothing is written for no change, and a lane that had an overlay and now changes nothing
        over the head loses it: the overlay says what differs from the head, and nothing does.
        """
        generations = _generations(lane_dir)
        if not self.changed and not self.deleted:
            discard_overlay(lane_dir)
            return
        number = (generations[-1][0] + 1) if generations else 1
        final = lane_dir / f"state-{number:08d}-{uuid.uuid4().hex[:8]}"
        staging = lane_dir / f".staging-{uuid.uuid4().hex}"
        try:
            (staging / _FILES).mkdir(parents=True)
            files: list[dict[str, object]] = []
            for relative, data in sorted(self.changed.items()):
                _require_relative(relative)
                target = staging / _FILES / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                files.append(
                    {
                        "path": relative,
                        "digest": hashlib.sha256(data).hexdigest(),
                        "size": len(data),
                    }
                )
            for relative in self.deleted:
                _require_relative(relative)
            # The manifest is the last thing written: a generation without one is never read.
            (staging / _MANIFEST).write_text(
                json.dumps(
                    {"head_run_id": head_run_id, "files": files, "deleted": sorted(self.deleted)},
                    separators=(",", ":"),
                ),
                encoding="utf-8",
            )
            staging.rename(final)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        for _number, name in generations:
            shutil.rmtree(lane_dir / name, ignore_errors=True)


def discard_overlay(lane_dir: Path) -> None:
    """Remove every generation of the lane's check state: what it held is lost, and the head stands."""
    for _number, name in _generations(lane_dir):
        shutil.rmtree(lane_dir / name, ignore_errors=True)


def lane_directory(heads_root: Path, lane_id: str) -> Path:
    """Where one lane's overlay and scratch trees live."""
    if not is_path_component(lane_id):
        raise CheckStateError("the lane of a check names no directory")
    return heads_root / CHECKS_DIRECTORY / lane_id


def load_overlay(lane_dir: Path, head_run_id: str) -> CheckOverlay | None:
    """The overlay over ``head_run_id``, or ``None``; an overlay over another head is removed.

    An overlay that cannot be read whole (a manifest that does not parse, a file that is gone or
    does not match its digest) is no overlay and is removed: the state is lost, and the next check
    starts from the head, which is the same as a first check. What is returned has been verified, so
    laying it over a workspace cannot fail for its content.
    """
    generations = _generations(lane_dir)
    if not generations:
        return None
    newest = generations[-1]
    try:
        manifest = json.loads((lane_dir / newest[1] / _MANIFEST).read_text(encoding="utf-8"))
        overlay = _overlay_of(lane_dir / newest[1], manifest)
        if overlay.head_run_id == head_run_id:
            overlay.verify()
    except OSError, ValueError, KeyError, TypeError, CheckStateError:
        logger.warning("Discarded an unreadable check state in %s", lane_dir, exc_info=True)
        overlay = None
    if overlay is None or overlay.head_run_id != head_run_id:
        discard_overlay(lane_dir)
        return None
    for _number, name in generations[:-1]:
        shutil.rmtree(lane_dir / name, ignore_errors=True)
    return overlay


def _generations(lane_dir: Path) -> list[tuple[int, str]]:
    try:
        names = os.listdir(lane_dir)
    except FileNotFoundError:
        return []
    found = [
        (int(match.group(1)), name)
        for name in names
        if (match := _GENERATION.fullmatch(name)) is not None
    ]
    return sorted(found)


def _overlay_of(directory: Path, manifest: object) -> CheckOverlay:
    if not isinstance(manifest, dict):
        raise CheckStateError("the check state manifest is not an object")
    head = manifest["head_run_id"]
    if not isinstance(head, str):
        raise CheckStateError("the check state names no head")
    files = tuple(
        OverlayFile(_require_relative(str(item["path"])), str(item["digest"]), int(item["size"]))
        for item in manifest["files"]
    )
    deleted = tuple(_require_relative(str(item)) for item in manifest["deleted"])
    return CheckOverlay(directory=directory, head_run_id=head, files=files, deleted=deleted)


def _require_relative(relative: str) -> str:
    """A path as the overlay may hold it: below the workspace, not in a directory a head leaves out."""
    parts = relative.split("/")
    if (
        not relative
        or "\x00" in relative
        or relative.startswith("/")
        or any(part in {"", ".", ".."} for part in parts)
    ):
        raise CheckStateError("the check state names a path outside the workspace")
    return relative


__all__ = [
    "CHECKS_DIRECTORY",
    "MAX_OVERLAY_BYTES",
    "MAX_OVERLAY_FILES",
    "CheckOverlay",
    "CheckStateError",
    "CheckStateTooLarge",
    "OverlayFile",
    "PendingOverlay",
    "discard_overlay",
    "lane_directory",
    "load_overlay",
]
