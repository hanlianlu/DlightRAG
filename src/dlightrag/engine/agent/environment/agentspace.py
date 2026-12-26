# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Agentspace environment: rooted files here, processes in the Run's sandbox.

File operations (resolve, read, write, listing, the integrity and quota scans) act on the
Agentspace directory in the application, which is the same directory the Run's sandbox mounts
read-write (ADR 0122). Only ``run`` crosses the process port.
"""

from __future__ import annotations

import errno
import os
import stat
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from dlightrag.engine.agent.environment.confined_fs import (
    fsync_confined_dir,
    is_special_mode,
    list_confined_dir,
    open_confined_dir,
    parse_relative_parts,
    parts_under_root,
    read_confined_file,
    remove_created_dirs,
    scan_confined_state,
    stat_confined,
    stat_kind_confined,
    write_confined_file,
    write_confined_files,
)
from dlightrag.engine.agent.environment.errors import (
    WORKSPACE_MAX_BYTES,
    WORKSPACE_MAX_ENTRIES,
    AgentspaceQuotaExceeded,
    PathRejected,
)
from dlightrag.engine.agent.environment.sandbox import (
    CompletedProcess,
    ProcessOutputSink,
    ProcessSandbox,
)


@dataclass(frozen=True, slots=True)
class DirectoryEntry:
    """One listing row: relative name, type, and size in bytes."""

    name: str
    kind: str
    size: int


class AgentspaceEnvironment:
    """POSIX workspace rooted at one directory; its processes run in the Run's sandbox."""

    def __init__(
        self,
        root: Path,
        *,
        sandbox: ProcessSandbox,
        layer_environment: Mapping[str, str] | None = None,
    ) -> None:
        resolved = root.expanduser().resolve()
        if not resolved.is_absolute():
            raise ValueError("execution environment root must be absolute")
        resolved.mkdir(parents=True, exist_ok=True)
        self._root = resolved
        (
            self._integrity_violations,
            self._usage_entries,
            self._usage_bytes,
        ) = self._scan_agentspace_state()
        self._quota_violation = self._quota_error(
            entries=self._usage_entries,
            total_bytes=self._usage_bytes,
        )
        self._sandbox = sandbox
        #: The names of the layers the sandbox mounts (``DeclaredLayer.environment``), set on
        #: every command beside the caller's own, so a mount and its variable are one declaration.
        self._layer_environment = dict(layer_environment or {})

    @property
    def root(self) -> Path:
        return self._root

    @property
    def integrity_violations(self) -> tuple[str, ...]:
        """Unsafe or unreadable entries left by unrestricted workspace changes."""
        return self._integrity_violations

    @property
    def quota_violation(self) -> str | None:
        """Latched workspace quota failure left by unrestricted Bash."""
        return self._quota_violation

    def refresh_integrity(self) -> tuple[str, ...]:
        """Rescan special entries and quota usage after unrestricted execution."""
        (
            self._integrity_violations,
            self._usage_entries,
            self._usage_bytes,
        ) = self._scan_agentspace_state()
        self._quota_violation = self._quota_error(
            entries=self._usage_entries,
            total_bytes=self._usage_bytes,
        )
        return self._integrity_violations

    def _scan_agentspace_state(self) -> tuple[tuple[str, ...], int, int]:
        """Scan at most one quota envelope via dir_fd + O_NOFOLLOW."""
        return scan_confined_state(
            self._root,
            max_entries=WORKSPACE_MAX_ENTRIES,
            max_bytes=WORKSPACE_MAX_BYTES,
        )

    def prepare_process_directories(self) -> tuple[Path, Path]:
        """Create HOME/TMP inside the workspace and account for them incrementally."""
        tmp = self.resolve("tmp")
        home = self.resolve("tmp/home")
        missing = self._missing_parent_directories(("tmp", "home"))
        if error := self._quota_error(
            entries=self._usage_entries + len(missing),
            total_bytes=self._usage_bytes,
        ):
            raise AgentspaceQuotaExceeded(error)
        if missing:
            created: list[tuple[str, ...]] = []
            try:
                with open_confined_dir(
                    self._root, ("tmp", "home"), create=True, created=created
                ) as home_fd:
                    os.fsync(home_fd)
                for rel_dir in reversed(created):
                    fsync_confined_dir(self._root, rel_dir[:-1])
            except Exception:
                remove_created_dirs(self._root, created)
                self._usage_entries, self._usage_bytes = self._scan_agentspace_usage()
                self._quota_violation = self._quota_error(
                    entries=self._usage_entries,
                    total_bytes=self._usage_bytes,
                )
                raise
            self._usage_entries += len(created)
        return home, tmp

    def resolve(self, relative: str) -> Path:
        parts = parse_relative_parts(relative)
        # Validate every existing component via dir_fd + O_NOFOLLOW without resolving symlinks.
        for idx in range(1, len(parts) + 1):
            try:
                st = stat_confined(self._root, parts[:idx])
            except OSError as exc:
                if exc.errno == errno.ENAMETOOLONG:
                    break
                raise
            if st is None:
                break
            mode = st.st_mode
            if stat.S_ISLNK(mode):
                raise PathRejected("path tools never follow symbolic links")
            if idx < len(parts):
                if not stat.S_ISDIR(mode):
                    raise PathRejected("path must name a regular file or directory")
            elif not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)) or is_special_mode(mode):
                raise PathRejected("path must name a regular file or directory")
        return self._root.joinpath(*parts) if parts else self._root

    def stat_kind(self, path: Path) -> str:
        return stat_kind_confined(self._root, parts_under_root(self._root, path))

    def list_directory(self, path: Path) -> tuple[DirectoryEntry, ...]:
        entries = list_confined_dir(self._root, parts_under_root(self._root, path))
        return tuple(
            DirectoryEntry(name=entry.name, kind=entry.kind, size=entry.size) for entry in entries
        )

    def read_bytes(self, path: Path) -> bytes:
        parts = parts_under_root(self._root, path)
        try:
            data, _st = read_confined_file(self._root, parts)
        except FileNotFoundError as exc:
            raise PathRejected("read requires a regular file") from exc
        return data

    def write_bytes(self, path: Path, data: bytes) -> None:
        parts = parts_under_root(self._root, path)
        if not parts:
            raise PathRejected("cannot overwrite a directory")
        existing = stat_confined(self._root, parts)
        if existing is not None:
            if stat.S_ISLNK(existing.st_mode):
                raise PathRejected("path tools never follow symbolic links")
            if stat.S_ISDIR(existing.st_mode):
                raise PathRejected("cannot overwrite a directory")
            if not stat.S_ISREG(existing.st_mode):
                raise PathRejected("path must name a regular file or directory")

        existed = existing is not None
        old_size = existing.st_size if existing is not None else 0
        missing_parents = self._missing_parent_directories(parts[:-1])
        proposed_entries = self._usage_entries + len(missing_parents) + (0 if existed else 1)
        proposed_bytes = self._usage_bytes - old_size + len(data)
        if error := self._quota_error(entries=proposed_entries, total_bytes=proposed_bytes):
            raise AgentspaceQuotaExceeded(error)

        try:
            write_confined_file(self._root, parts, data, preserve_metadata=True)
        except Exception:
            self.refresh_integrity()
            raise

        self._usage_entries = proposed_entries
        self._usage_bytes = proposed_bytes
        self._quota_violation = None

    def write_files(self, files: Sequence[tuple[Path, int, Callable[[], bytes]]]) -> None:
        """Write several files together or none, each from the bytes its callable makes.

        Each entry is a target, the size its bytes must have, and what produces them. The quota is
        judged once for all of them before anything is read. Every file is then written to a
        temporary file beside its target inside a pinned dir_fd, one at a time, so only one file's
        bytes are held; the targets are replaced via renameat only when every file has been staged.
        A producer that raises (its source is gone), bytes of another size, or a failed write
        removes every temporary file and every directory this call made, so no part of the set is
        left in the workspace.
        """
        confined_items: list[tuple[tuple[str, ...], int, Callable[[], bytes]]] = []
        missing: set[tuple[str, ...]] = set()
        replaced = 0
        new_files = 0
        for target, size, produce in files:
            parts = parts_under_root(self._root, target)
            if not parts:
                raise PathRejected("cannot overwrite a directory")
            existing = stat_confined(self._root, parts)
            if existing is not None:
                if stat.S_ISLNK(existing.st_mode):
                    raise PathRejected("path tools never follow symbolic links")
                if stat.S_ISDIR(existing.st_mode):
                    raise PathRejected("cannot overwrite a directory")
                if not stat.S_ISREG(existing.st_mode):
                    raise PathRejected("path must name a regular file or directory")
                replaced += existing.st_size
            else:
                new_files += 1
            missing.update(self._missing_parent_directories(parts[:-1]))
            confined_items.append((parts, size, produce))

        if error := self._quota_error(
            entries=self._usage_entries + len(missing) + new_files,
            total_bytes=self._usage_bytes - replaced + sum(size for _t, size, _p in files),
        ):
            raise AgentspaceQuotaExceeded(error)
        try:
            write_confined_files(self._root, confined_items)
        except BaseException:
            self.refresh_integrity()
            raise
        self._usage_entries, self._usage_bytes = self._scan_agentspace_usage()
        self._quota_violation = None

    async def aclose(self) -> bool:
        """Kill the Run's sandbox, if its first process created one; whether it is known gone."""
        return await self._sandbox.aclose()

    async def run(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path | None = None,
        timeout_seconds: float | None = None,
        on_output: ProcessOutputSink | None = None,
    ) -> CompletedProcess:
        if not argv:
            raise ValueError("process argv cannot be empty")
        return await self._sandbox.run(
            argv,
            env={**env, **self._layer_environment},
            cwd=cwd or self._root,
            timeout_seconds=timeout_seconds,
            on_output=on_output,
        )

    def _scan_agentspace_usage(self) -> tuple[int, int]:
        _violations, entries, total_bytes = self._scan_agentspace_state()
        return entries, total_bytes

    @staticmethod
    def _quota_error(*, entries: int, total_bytes: int) -> str | None:
        if entries > WORKSPACE_MAX_ENTRIES:
            return f"workspace quota exceeded: {entries} entries > {WORKSPACE_MAX_ENTRIES} entries"
        if total_bytes > WORKSPACE_MAX_BYTES:
            return f"workspace quota exceeded: {total_bytes} bytes > {WORKSPACE_MAX_BYTES} bytes"
        return None

    def _missing_parent_directories(self, parent_parts: Sequence[str]) -> list[tuple[str, ...]]:
        missing: list[tuple[str, ...]] = []
        for idx in range(1, len(parent_parts) + 1):
            prefix = tuple(parent_parts[:idx])
            if stat_confined(self._root, prefix) is None:
                missing.append(prefix)
        return missing


__all__ = ["AgentspaceEnvironment", "DirectoryEntry"]
