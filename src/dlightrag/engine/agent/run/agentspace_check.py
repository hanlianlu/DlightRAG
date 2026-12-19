# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A command run in a Session's carried files with no Run behind it, and what it printed.

A Schedule's check (ADR 0103) is the one thing that runs the Agent's code with nothing to
supervise it but its time limit. It runs exactly as a Run's ``bash`` does: the sandbox the
deployment builds from its declared layers, the egress profile the caller names, HOME and the
temporary directory inside the workspace, the same fixed environment, the same integrity and quota
scans afterwards, and its output held to the protection a ``bash`` result is. Nothing here grants a
process anything ``bash`` lacks.

The workspace it runs in is a scratch copy of the Session's committed head (verified against the
head's digest, as a Run's own seed is) with the check state laid over it (``check_state``); the
command's working directory is that copy's root. The head itself is never written. What the check
changed is read when it ends, and kept (``keep``) only once its caller has made the event it
printed durable, so a check whose record could not be written leaves nothing behind and is simply
made again. It is not kept at all when the check failed, timed out, raced a Run, or when the sandbox
was not confirmed gone, which ends the check as a sandbox service that did not answer
(``SandboxUnavailable``) with nothing read from the copy: a process that outlives its sandbox could
still be changing it.

Nothing a check's process says about this host reaches the caller: a refusal names what failed in
fixed words, and the cause is logged.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import shutil
import stat
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from dlightrag.engine.agent.environment.errors import PathRejected
from dlightrag.engine.agent.environment.execution import ExecutionEnvironmentAdapter
from dlightrag.engine.agent.environment.sandbox import (
    EgressProfile,
    ProcessChunk,
    SandboxBinding,
    SandboxUnavailable,
    process_environment,
)
from dlightrag.engine.agent.run.agentspace import (
    HEAD_EXCLUDED_TOP_LEVEL,
    AgentspaceIntegrityError,
    AgentspaceSeed,
    AgentspaceUnavailable,
    head_run_agentspace,
    require_epoch_headroom,
    seed_epoch_from_head,
    session_heads_root,
)
from dlightrag.engine.agent.run.check_state import (
    MAX_OVERLAY_BYTES,
    CheckStateError,
    CheckStateTooLarge,
    PendingOverlay,
    lane_directory,
    load_overlay,
)

logger = logging.getLogger(__name__)

#: How much of a check's output is read: a command that prints more is read up to this, and told so.
STDOUT_MAX_BYTES = 64 * 1024
STDERR_MAX_BYTES = 8 * 1024

#: The carried files a check may be given a copy of. The copy is made at every check, so a workspace
#: that is larger than this is one a check cannot be run in, and the check says so.
MAX_CARRIED_BYTES = 512 * 1024 * 1024

#: A scratch tree left by a check that was killed with its process is removed once it is this old: longer
#: than the longest time limit a check may be given, so a check that is still running keeps its own.
_SCRATCH_STALE_SECONDS = 7200.0
_SCRATCH_PREFIX = "work-"

_SHELL = ("/bin/bash", "--noprofile", "--norc", "-c")

#: What stands for output that names a protected Skill's file: the check is not told what it said.
WITHHELD_OUTPUT = "[output withheld: it names a protected Skill's file]"


class OutputProtection(Protocol):
    """What a ``bash`` result is held to, asked of a check's output (ADR 0046, ADR 0061)."""

    def withholds(self, command: str, text: str, root: str) -> bool:
        """Whether the command, or what it printed, names a protected Skill's file."""
        ...

    def mask(self, text: str) -> str:
        """The text with every verified passage of a protected Skill's document replaced."""
        ...


@dataclass(frozen=True, slots=True)
class CheckTarget:
    """Whose workspace a check runs in: one lane of one Session, at the head it has committed."""

    owner_id: str
    session_id: str
    lane_id: str
    #: The head the lane has committed, or ``None`` when no Run has left any file.
    head_run_id: str | None = None
    head_manifest_digest: str | None = None


@dataclass(frozen=True, slots=True)
class CheckOutcome:
    """How one check went.

    ``failure`` says why it did not run to the end or left the workspace unsafe: a timeout, a copy
    that could not be made, unsafe entries, a change too large to keep. A check that exited non-zero
    with nothing printed is one too. ``voided`` says the workspace moved while it ran, so what it
    saw and wrote is not kept and the caller tries again. Output a failed check printed is dropped.
    ``pending`` is what the check changed of the carried files, read and bounded and not yet kept.
    """

    stdout: str = ""
    stdout_truncated: bool = False
    stderr: str = ""
    exit_code: int | None = None
    failure: str | None = None
    voided: bool = False
    pending: PendingOverlay | None = None


class _Collector:
    """A command's output, bounded: all of stdout up to a limit, and the end of stderr."""

    def __init__(self) -> None:
        self.stdout = bytearray()
        self.truncated = False
        self._stderr = bytearray()

    async def feed(self, chunk: ProcessChunk) -> None:
        if chunk.stream == "stdout":
            room = STDOUT_MAX_BYTES - len(self.stdout)
            self.stdout += chunk.data[: max(room, 0)]
            self.truncated = self.truncated or len(chunk.data) > room
        else:
            self._stderr += chunk.data
            del self._stderr[: max(len(self._stderr) - STDERR_MAX_BYTES, 0)]

    @property
    def stderr(self) -> bytes:
        return bytes(self._stderr)


@dataclass(frozen=True, slots=True)
class _Scratch:
    """The copy one check runs in, and what it was copied from."""

    workspace: Path
    lane_dir: Path
    #: The head's own files, before the check state was laid over them: what a check's changes are
    #: measured against.
    head_manifest: dict[str, tuple[str, int, str]]


class AgentspaceChecker:
    """Runs checks in the sandbox of one execution environment adapter, under one workspace root."""

    def __init__(self, *, workspace_root: Path, adapter: ExecutionEnvironmentAdapter) -> None:
        self._root = workspace_root
        self._adapter = adapter

    async def run(
        self,
        target: CheckTarget,
        command: str,
        *,
        egress: EgressProfile,
        timeout_seconds: float,
        still_current: Callable[[], Awaitable[bool]],
        protection: OutputProtection | None = None,
    ) -> CheckOutcome:
        """Run ``command`` once in the target's workspace.

        ``still_current`` is asked after the command has ended and before anything is read of it:
        the caller says whether the Session still has the head, and nobody is working in it, that
        the check was started on. Anything else voids the check. A volume with no room for a copy is
        ``AgentspaceUnavailable``, which is nobody's failure.
        """
        heads_root = session_heads_root(self._root, target.owner_id, target.session_id)
        try:
            lane_dir = lane_directory(heads_root, target.lane_id)
        except CheckStateError:
            return CheckOutcome(failure="its conversation's workspace cannot be named")
        scratch_root = lane_dir / f"{_SCRATCH_PREFIX}{uuid.uuid4().hex}"
        try:
            try:
                scratch = await asyncio.to_thread(
                    self._prepare, lane_dir, heads_root, scratch_root / "workspace", target
                )
            except AgentspaceUnavailable:
                raise
            except (AgentspaceIntegrityError, CheckStateError, OSError) as error:
                logger.warning("A check's workspace could not be made", exc_info=True)
                # The head is read from disk after the caller read it from the database: a head
                # that has moved on since has been collected, and that is a retry, not a failure.
                if not await still_current():
                    return CheckOutcome(voided=True)
                return CheckOutcome(failure=_why_not_prepared(error))
            return await self._run(
                target, command, scratch, egress, timeout_seconds, still_current, protection
            )
        finally:
            await asyncio.to_thread(shutil.rmtree, scratch_root, True)

    async def keep(
        self,
        target: CheckTarget,
        outcome: CheckOutcome,
        *,
        still_current: Callable[[], Awaitable[bool]],
    ) -> bool:
        """Keep what the check changed, as the lane's check state; ``False`` when it was not kept.

        The caller does this after it has made what the check printed durable, so that state never
        runs ahead of the event it belongs to. It is not kept for a lane with no committed head
        (there are no files for a state to be laid over, and the Run that commits the first one
        would not find it), and not when the conversation moved on since the check ended.
        """
        pending = outcome.pending
        if pending is None or target.head_run_id is None:
            return True
        if not await still_current():
            return False
        heads_root = session_heads_root(self._root, target.owner_id, target.session_id)
        try:
            lane_dir = lane_directory(heads_root, target.lane_id)
            await asyncio.to_thread(pending.write, lane_dir, target.head_run_id)
        except CheckStateError, OSError:
            logger.warning("A check's state could not be kept", exc_info=True)
            return False
        return True

    def _prepare(
        self, lane_dir: Path, heads_root: Path, workspace: Path, target: CheckTarget
    ) -> _Scratch:
        """Make the scratch workspace: the head, verified, with the check state laid over it."""
        _remove_stale_scratch(lane_dir)
        workspace.mkdir(parents=True)
        if target.head_run_id is None or target.head_manifest_digest is None:
            return _Scratch(workspace, lane_dir, {})
        source = head_run_agentspace(heads_root, target.head_run_id)
        head_bytes = _tree_bytes(source)
        if head_bytes > MAX_CARRIED_BYTES:
            raise CheckStateError(
                f"its workspace holds more than {MAX_CARRIED_BYTES // (1024 * 1024)} MiB of files, "
                "more than a check is given a copy of"
            )
        require_epoch_headroom(self._root, head_bytes)
        seeded = seed_epoch_from_head(
            AgentspaceSeed(
                head_run_id=target.head_run_id,
                manifest_digest=target.head_manifest_digest,
                workspace=source,
                overlay=load_overlay(lane_dir, target.head_run_id),
            ),
            workspace,
        )
        return _Scratch(workspace, lane_dir, seeded.head_manifest)

    async def _run(
        self,
        target: CheckTarget,
        command: str,
        scratch: _Scratch,
        egress: EgressProfile,
        timeout_seconds: float,
        still_current: Callable[[], Awaitable[bool]],
        protection: OutputProtection | None,
    ) -> CheckOutcome:
        binding = SandboxBinding(
            run_id=f"check-{uuid.uuid4().hex}",
            owner_id=target.owner_id,
            fencing_epoch=0,
            egress=egress,
            holder="check",
        )
        environment = self._adapter.create(scratch.workspace, binding)
        collector = _Collector()
        gone = False
        try:
            try:
                home, tmp = environment.prepare_process_directories()
            except OSError, PathRejected, ValueError:
                logger.warning("A check's workspace could not be prepared", exc_info=True)
                return CheckOutcome(failure="its workspace could not be prepared")
            started = time.monotonic()
            try:
                completed = await environment.run(
                    [*_SHELL, command],
                    env=process_environment(home=home, tmp=tmp),
                    cwd=environment.root,
                    timeout_seconds=timeout_seconds,
                    on_output=collector.feed,
                )
            finally:
                violations = environment.refresh_integrity()
            elapsed = time.monotonic() - started
        finally:
            gone = await environment.aclose()
        if not gone:
            # What a process left running could still be changing the copy: nothing is read from it, and
            # the check is made again. It is the sandbox service that did not answer, which is nobody's failure.
            logger.warning(
                "A check's sandbox was not confirmed ended; nothing of the check is kept"
            )
            raise SandboxUnavailable
        root = str(environment.root)
        stderr = _guard(
            collector.stderr.decode("utf-8", errors="replace"), command, root, protection
        )
        stdout = _guard(
            bytes(collector.stdout).decode("utf-8", errors="replace"), command, root, protection
        )
        failed = CheckOutcome(stderr=stderr, exit_code=completed.returncode)
        if completed.timed_out:
            return replace(failed, failure=f"it did not end within {round(elapsed)} seconds")
        if violations:
            # The names are the workspace's own relative paths, which the process chose.
            unsafe = _guard(", ".join(violations[:5]), command, root, protection)
            return replace(failed, failure=f"it left unsafe entries in the workspace: {unsafe}")
        if environment.quota_violation is not None:
            return replace(failed, failure=environment.quota_violation)
        if completed.returncode != 0 and not stdout:
            return replace(
                failed, failure=f"it exited with status {completed.returncode} and printed nothing"
            )
        if not await still_current():
            return CheckOutcome(voided=True)
        if target.head_run_id is None:
            # No files for a state to be laid over: nothing is kept, so nothing is read.
            return CheckOutcome(
                stdout=stdout,
                stdout_truncated=collector.truncated,
                stderr=stderr,
                exit_code=completed.returncode,
            )
        try:
            pending = await asyncio.to_thread(self._read_changes, scratch)
        except CheckStateTooLarge as error:
            return replace(failed, failure=f"it changed too much of the workspace: {error}")
        except CheckStateError, AgentspaceIntegrityError, OSError:
            logger.warning("What a check changed could not be read", exc_info=True)
            return replace(failed, failure="what it changed could not be read")
        return CheckOutcome(
            stdout=stdout,
            stdout_truncated=collector.truncated,
            stderr=stderr,
            exit_code=completed.returncode,
            pending=pending,
        )

    @staticmethod
    def _read_changes(scratch: _Scratch) -> PendingOverlay:
        """What the command changed of the carried files, read without following a link.

        Each file is opened from its directory's descriptor with no-follow, and what is read is
        what was found to be a regular file, so a path swapped for a link after the command ended
        reads as unsafe and never as another file's bytes.
        """
        changed: dict[str, bytes] = {}
        seen: set[str] = set()
        kept = 0
        for relative, data in _read_carried(scratch.workspace):
            seen.add(relative)
            entry = scratch.head_manifest.get(relative)
            digest = hashlib.sha256(data).hexdigest()
            if entry is not None and entry[1] == len(data) and entry[2] == digest:
                continue
            kept += len(data)
            if kept > MAX_OVERLAY_BYTES:
                raise CheckStateTooLarge("more than a state holds")
            changed[relative] = data
        deleted = tuple(relative for relative in scratch.head_manifest if relative not in seen)
        return PendingOverlay(changed, deleted)


def _guard(text: str, command: str, root: str, protection: OutputProtection | None) -> str:
    """What a check printed, as it may be told: no NUL, and nothing a ``bash`` result may not carry."""
    text = _clean(text).strip()
    if protection is None or not text:
        return text
    if protection.withholds(command, text, root):
        return WITHHELD_OUTPUT
    return protection.mask(text)


def _clean(text: str) -> str:
    """Text a column of TEXT can hold: a NUL is replaced, as a process may print one."""
    return text.replace("\x00", "\ufffd")


def _why_not_prepared(error: Exception) -> str:
    if isinstance(error, CheckStateError):
        return str(error)
    if isinstance(error, AgentspaceIntegrityError):
        return "its workspace failed its integrity check"
    return "its workspace could not be read"


def _tree_bytes(root: Path) -> int:
    total = 0
    for path in root.rglob("*"):
        try:
            if path.is_file() and not path.is_symlink():
                total += path.stat().st_size
        except OSError:
            continue
    return total


@contextmanager
def _opened(name: str, *, directory: bool, dir_fd: int | None) -> Iterator[int]:
    flags = os.O_RDONLY | os.O_NOFOLLOW | (os.O_DIRECTORY if directory else os.O_NONBLOCK)
    descriptor = os.open(name, flags, dir_fd=dir_fd)
    try:
        yield descriptor
    finally:
        os.close(descriptor)


def _read_carried(root: Path) -> Iterator[tuple[str, bytes]]:
    """Every carried regular file below ``root`` with its bytes, never following a link.

    A directory or file that is not what the listing said it was (a link, a special file) is an
    ``AgentspaceIntegrityError``. The directories a head leaves out (``tmp``, ``notes`` and the
    Skills' copy) are not read.
    """
    with _opened(str(root), directory=True, dir_fd=None) as top:
        yield from _read_directory(top, "")


def _read_directory(descriptor: int, prefix: str) -> Iterator[tuple[str, bytes]]:
    with os.scandir(descriptor) as entries:
        listed = sorted(entries, key=lambda entry: entry.name)
    for entry in listed:
        relative = f"{prefix}{entry.name}"
        mode = entry.stat(follow_symlinks=False).st_mode
        if stat.S_ISDIR(mode):
            if not prefix and entry.name in HEAD_EXCLUDED_TOP_LEVEL:
                continue
            try:
                with _opened(entry.name, directory=True, dir_fd=descriptor) as child:
                    yield from _read_directory(child, f"{relative}/")
            except OSError as error:
                raise AgentspaceIntegrityError("workspace changed while it was read") from error
        elif stat.S_ISREG(mode):
            try:
                with _opened(entry.name, directory=False, dir_fd=descriptor) as file:
                    if not stat.S_ISREG(os.fstat(file).st_mode):
                        raise AgentspaceIntegrityError("workspace contains a special file")
                    with os.fdopen(os.dup(file), "rb") as handle:
                        data = handle.read()
            except OSError as error:
                raise AgentspaceIntegrityError("workspace changed while it was read") from error
            yield relative, data
        else:
            raise AgentspaceIntegrityError("workspace contains a special or linked file")


def _remove_stale_scratch(lane_dir: Path) -> None:
    """Remove the scratch trees an earlier check left behind when its process was killed."""
    cutoff = time.time() - _SCRATCH_STALE_SECONDS
    try:
        entries = list(lane_dir.iterdir())
    except FileNotFoundError:
        return
    for entry in entries:
        if not entry.name.startswith(_SCRATCH_PREFIX):
            continue
        try:
            if entry.lstat().st_mtime < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            continue


__all__ = [
    "MAX_CARRIED_BYTES",
    "STDERR_MAX_BYTES",
    "STDOUT_MAX_BYTES",
    "WITHHELD_OUTPUT",
    "AgentspaceChecker",
    "CheckOutcome",
    "CheckTarget",
    "OutputProtection",
]
