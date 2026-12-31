# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Symlink-safe, TOCTOU-free file operations confined beneath one root directory.

Every traversal below ``root`` walks one path component at a time using
``O_RDONLY | O_DIRECTORY | O_NOFOLLOW`` directory file descriptors, opens regular files
with ``O_NOFOLLOW | O_NONBLOCK`` and verifies ``S_ISREG(fstat(fd))``, and commits writes
via ``renameat`` inside a pinned parent directory descriptor. A concurrent process inside a
shared sandbox volume cannot redirect any host-side read, write, stat, listing, or walk
outside ``root`` by swapping files or ancestor directories to symbolic links.
"""

from __future__ import annotations

import contextlib
import errno
import os
import secrets
import stat
from collections.abc import Callable, Collection, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast

from dlightrag.engine.agent.environment.errors import PathRejected

_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)

_OPEN_ROOT_FLAGS = os.O_RDONLY | _DIRECTORY | _CLOEXEC
_OPEN_DIR_FLAGS = os.O_RDONLY | _DIRECTORY | _NOFOLLOW | _CLOEXEC
_OPEN_FILE_FLAGS = os.O_RDONLY | _NOFOLLOW | _NONBLOCK | _CLOEXEC
_CREATE_FILE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW | _CLOEXEC

_SYMLINK_ERROR = "path tools never follow symbolic links"
_REGULAR_OR_DIR_ERROR = "path must name a regular file or directory"


@dataclass(frozen=True, slots=True)
class ConfinedEntry:
    """One directory entry observed under a pinned directory descriptor."""

    name: str
    kind: str
    size: int
    mode: int


@dataclass(frozen=True, slots=True)
class ConfinedFile:
    """One regular file read from a pinned file descriptor during a confined walk."""

    relative_path: str
    size: int
    mode: int
    data: bytes


class ConfinedSpecialEntryError(OSError):
    """Raised during a strict confined walk when a symlink, device, FIFO, or socket is seen."""

    def __init__(self, relative_path: str, message: str = "") -> None:
        super().__init__(message or f"unsafe workspace entry: {relative_path}")
        self.relative_path = relative_path


def is_special_mode(mode: int) -> bool:
    """Whether ``mode`` names a FIFO, device, or socket."""
    return stat.S_ISFIFO(mode) or stat.S_ISCHR(mode) or stat.S_ISBLK(mode) or stat.S_ISSOCK(mode)


def parse_relative_parts(relative: str) -> tuple[str, ...]:
    """Validate a workspace-relative path string into safe single-segment components."""
    candidate = relative.strip()
    if not candidate or candidate.startswith(("/", "~")) or "\x00" in candidate:
        raise PathRejected("path must be a relative workspace path")
    raw_parts = PurePosixPath(candidate).parts
    cleaned: list[str] = []
    for part in raw_parts:
        if part == ".":
            continue
        if part == "..":
            raise PathRejected("path must not escape the workspace")
        if not part or "/" in part or "\x00" in part:
            raise PathRejected("path must be a relative workspace path")
        cleaned.append(part)
    return tuple(cleaned)


def parts_under_root(root: Path, path: Path) -> tuple[str, ...]:
    """Extract validated relative components of ``path`` beneath ``root`` without resolving links."""
    try:
        rel = path.relative_to(root)
    except ValueError as exc:
        raise PathRejected("path must stay inside the workspace") from exc
    if rel == Path("."):
        return ()
    parts: list[str] = []
    for part in rel.parts:
        if part == ".":
            continue
        if part == "..":
            raise PathRejected("path must not escape the workspace")
        if not part or "/" in part or "\x00" in part:
            raise PathRejected("path must be a relative workspace path")
        parts.append(part)
    return tuple(parts)


def _classify_open_error(exc: OSError, name: str, dir_fd: int, *, expect_dir: bool) -> Exception:
    if exc.errno == errno.ELOOP:
        return PathRejected(_SYMLINK_ERROR)
    if exc.errno == errno.ENOTDIR:
        try:
            st = os.lstat(name, dir_fd=dir_fd)
        except OSError:
            return PathRejected(_REGULAR_OR_DIR_ERROR)
        if stat.S_ISLNK(st.st_mode):
            return PathRejected(_SYMLINK_ERROR)
        if expect_dir:
            return PathRejected("directory listing requires a directory")
        return PathRejected(_REGULAR_OR_DIR_ERROR)
    if exc.errno == errno.EISDIR:
        return PathRejected("read requires a regular file")
    return exc


@contextmanager
def open_root_dir(root: Path) -> Generator[int]:
    """Open the trusted workspace root directory itself as a pinned descriptor."""
    fd = os.open(os.fspath(root), _OPEN_ROOT_FLAGS)
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def open_confined_dir(
    root: Path,
    parts: Sequence[str],
    *,
    create: bool = False,
    created: list[tuple[str, ...]] | None = None,
) -> Generator[int]:
    """Walk ``parts`` beneath ``root`` opening every directory with ``O_DIRECTORY | O_NOFOLLOW``.

    When ``create`` is true, missing directories are created step-by-step via ``mkdirat`` and
    their relative component tuples are appended to ``created`` in creation order.
    """
    cur_fd = os.open(os.fspath(root), _OPEN_ROOT_FLAGS)
    prefix: list[str] = []
    try:
        for part in parts:
            prefix.append(part)
            try:
                next_fd = os.open(part, _OPEN_DIR_FLAGS, dir_fd=cur_fd)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(part, 0o755, dir_fd=cur_fd)
                except FileExistsError:
                    pass
                else:
                    if created is not None:
                        created.append(tuple(prefix))
                try:
                    next_fd = os.open(part, _OPEN_DIR_FLAGS, dir_fd=cur_fd)
                except OSError as exc:
                    raise _classify_open_error(exc, part, cur_fd, expect_dir=True) from exc
            except OSError as exc:
                raise _classify_open_error(exc, part, cur_fd, expect_dir=True) from exc
            os.close(cur_fd)
            cur_fd = next_fd
        yield cur_fd
    finally:
        os.close(cur_fd)


def remove_created_dirs(root: Path, created: Sequence[tuple[str, ...]]) -> None:
    """Best-effort rollback of directories newly created by ``open_confined_dir(..., create=True)``."""
    for rel_parts in reversed(created):
        if not rel_parts:
            continue
        try:
            with open_confined_dir(root, rel_parts[:-1]) as parent_fd:
                os.rmdir(rel_parts[-1], dir_fd=parent_fd)
        except OSError, PathRejected:
            break


def fsync_confined_dir(root: Path, parts: Sequence[str]) -> None:
    """Fsync a confined directory via ``dir_fd + O_NOFOLLOW``."""
    with open_confined_dir(root, parts) as dir_fd:
        os.fsync(dir_fd)


def stat_confined(root: Path, parts: Sequence[str]) -> os.stat_result | None:
    """Return ``lstat`` for ``parts`` beneath ``root`` without following any symlink.

    Returns ``None`` when any directory component or the target does not exist.
    Raises ``PathRejected`` when any ancestor component is a symlink or non-directory.
    """
    if not parts:
        try:
            with open_root_dir(root) as root_fd:
                return os.fstat(root_fd)
        except FileNotFoundError:
            return None
    try:
        with open_confined_dir(root, parts[:-1]) as parent_fd:
            return os.lstat(parts[-1], dir_fd=parent_fd)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ENAMETOOLONG:
            return None
        raise


def stat_kind_confined(root: Path, parts: Sequence[str]) -> str:
    """Return ``"missing"``, ``"directory"``, or ``"file"`` via symlink-safe ``dir_fd`` checks."""
    st = stat_confined(root, parts)
    if st is None:
        return "missing"
    mode = st.st_mode
    if stat.S_ISLNK(mode):
        raise PathRejected(_SYMLINK_ERROR)
    if stat.S_ISDIR(mode):
        return "directory"
    if stat.S_ISREG(mode):
        return "file"
    raise PathRejected(_REGULAR_OR_DIR_ERROR)


def list_confined_dir(root: Path, parts: Sequence[str]) -> tuple[ConfinedEntry, ...]:
    """List one confined directory via ``open_confined_dir`` and ``os.scandir(dir_fd)``."""
    try:
        with open_confined_dir(root, parts) as dir_fd:
            entries: list[ConfinedEntry] = []
            with os.scandir(dir_fd) as children:
                for child in children:
                    try:
                        st = child.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    mode = st.st_mode
                    if stat.S_ISLNK(mode):
                        kind, size = "symlink", 0
                    elif stat.S_ISDIR(mode):
                        kind, size = "directory", 0
                    elif stat.S_ISREG(mode):
                        kind, size = "file", st.st_size
                    else:
                        kind, size = "special", 0
                    entries.append(ConfinedEntry(name=child.name, kind=kind, size=size, mode=mode))
    except FileNotFoundError as exc:
        raise PathRejected("directory listing requires a directory") from exc
    entries.sort(key=lambda entry: (entry.name.casefold(), entry.name))
    return tuple(entries)


def _read_fd_regular(fd: int, *, max_bytes: int | None = None) -> tuple[bytes, os.stat_result]:
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise PathRejected("read requires a regular file")
    with os.fdopen(os.dup(fd), "rb") as handle:
        if max_bytes is None:
            data = handle.read()
        else:
            data = handle.read(max_bytes + 1)
    return data, st


def read_confined_file(
    root: Path,
    parts: Sequence[str],
    *,
    max_bytes: int | None = None,
) -> tuple[bytes, os.stat_result]:
    """Open and read one regular file beneath ``root`` via ``dir_fd + O_NOFOLLOW | O_NONBLOCK``."""
    if not parts:
        raise PathRejected("read requires a regular file")
    with open_confined_dir(root, parts[:-1]) as parent_fd:
        try:
            file_fd = os.open(parts[-1], _OPEN_FILE_FLAGS, dir_fd=parent_fd)
        except OSError as exc:
            raise _classify_open_error(exc, parts[-1], parent_fd, expect_dir=False) from exc
        try:
            return _read_fd_regular(file_fd, max_bytes=max_bytes)
        finally:
            os.close(file_fd)


def _snapshot_fd_metadata(parent_fd: int, name: str) -> tuple[int, dict[str, bytes]] | None:
    try:
        existing_fd = os.open(name, _OPEN_FILE_FLAGS, dir_fd=parent_fd)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _classify_open_error(exc, name, parent_fd, expect_dir=False) from exc
    try:
        st = os.fstat(existing_fd)
        if not stat.S_ISREG(st.st_mode):
            raise PathRejected(_REGULAR_OR_DIR_ERROR)
        mode = stat.S_IMODE(st.st_mode)
        attributes: dict[str, bytes] = {}
        list_xattrs = cast(Callable[..., list[str]] | None, getattr(os, "listxattr", None))
        get_xattr = cast(Callable[..., bytes] | None, getattr(os, "getxattr", None))
        if callable(list_xattrs) and callable(get_xattr):
            for attr_name in list_xattrs(existing_fd):
                attributes[attr_name] = get_xattr(existing_fd, attr_name)
        return mode, attributes
    finally:
        os.close(existing_fd)


def _restore_fd_xattrs(fd: int, attributes: Mapping[str, bytes]) -> None:
    set_xattr = cast(Callable[..., None] | None, getattr(os, "setxattr", None))
    if attributes and not callable(set_xattr):
        raise OSError("platform cannot preserve file extended attributes")
    if not callable(set_xattr):
        return
    for attr_name, value in attributes.items():
        set_xattr(fd, attr_name, value)


def _create_temp_in_dir(parent_fd: int, prefix: str = ".dlightrag-write-") -> tuple[int, str]:
    for _ in range(64):
        tmp_name = f"{prefix}{secrets.token_hex(8)}"
        try:
            fd = os.open(tmp_name, _CREATE_FILE_FLAGS, 0o600, dir_fd=parent_fd)
        except FileExistsError:
            continue
        return fd, tmp_name
    raise OSError("could not allocate a unique temporary file in directory")


def _verify_target_replaceable(parent_fd: int, name: str) -> os.stat_result | None:
    try:
        st = os.lstat(name, dir_fd=parent_fd)
    except FileNotFoundError:
        return None
    mode = st.st_mode
    if stat.S_ISLNK(mode):
        raise PathRejected(_SYMLINK_ERROR)
    if stat.S_ISDIR(mode):
        raise PathRejected("cannot overwrite a directory")
    if not stat.S_ISREG(mode):
        raise PathRejected(_REGULAR_OR_DIR_ERROR)
    return st


def write_confined_file(
    root: Path,
    parts: Sequence[str],
    data: bytes,
    *,
    preserve_metadata: bool = True,
) -> tuple[int, list[tuple[str, ...]]]:
    """Atomically write ``data`` to ``parts`` beneath ``root`` using pinned ``dir_fd`` syscalls.

    Returns ``(final_mode, created_dirs)``. Never follows a symbolic link at any ancestor or at
    the target name itself.
    """
    if not parts:
        raise PathRejected("cannot overwrite a directory")
    created: list[tuple[str, ...]] = []
    tmp_name: str | None = None
    replaced = False
    try:
        with open_confined_dir(root, parts[:-1], create=True, created=created) as parent_fd:
            _verify_target_replaceable(parent_fd, parts[-1])
            metadata = _snapshot_fd_metadata(parent_fd, parts[-1]) if preserve_metadata else None
            tmp_fd, tmp_name = _create_temp_in_dir(parent_fd)
            try:
                with os.fdopen(tmp_fd, "wb") as handle:
                    tmp_fd = -1
                    handle.write(data)
                    if metadata is not None:
                        os.fchmod(handle.fileno(), metadata[0])
                        if metadata[1]:
                            _restore_fd_xattrs(handle.fileno(), metadata[1])
                    handle.flush()
                    os.fsync(handle.fileno())
                    final_mode = os.fstat(handle.fileno()).st_mode
            finally:
                if tmp_fd >= 0:
                    os.close(tmp_fd)
            # Re-verify inside the pinned parent directory immediately before renameat.
            # Even if a concurrent racer swaps the target after this check, POSIX renameat
            # never follows a symlink at the destination — it atomically replaces the link
            # inode inside parent_fd with our regular file.
            _verify_target_replaceable(parent_fd, parts[-1])
            os.replace(tmp_name, parts[-1], src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            replaced = True
            os.fsync(parent_fd)
    except Exception:
        if not replaced:
            if tmp_name is not None:
                with contextlib.suppress(OSError, PathRejected):
                    with open_confined_dir(root, parts[:-1]) as parent_fd:
                        os.unlink(tmp_name, dir_fd=parent_fd)
            remove_created_dirs(root, created)
        raise

    for rel_dir in reversed(created):
        with contextlib.suppress(OSError, PathRejected):
            fsync_confined_dir(root, rel_dir[:-1])
    return final_mode, created


def write_confined_files(
    root: Path,
    files: Sequence[tuple[tuple[str, ...], int, Callable[[], bytes]]],
) -> None:
    """Atomically stage and replace multiple confined files, rolling back all on any error."""
    for parts, _size, _produce in files:
        if not parts:
            raise PathRejected("cannot overwrite a directory")
        st = stat_confined(root, parts)
        if st is not None:
            if stat.S_ISLNK(st.st_mode):
                raise PathRejected(_SYMLINK_ERROR)
            if stat.S_ISDIR(st.st_mode):
                raise PathRejected("cannot overwrite a directory")
            if not stat.S_ISREG(st.st_mode):
                raise PathRejected(_REGULAR_OR_DIR_ERROR)

    # Keep pinned dir_fds per unique parent directory during the batch (falling back to
    # symlink-safe reopen only when a huge batch spans >128 unique directories).
    parent_fds: dict[tuple[str, ...], int] = {}
    staged: list[tuple[tuple[str, ...], str, str]] = []
    created: list[tuple[str, ...]] = []
    try:
        for parts, expected_size, produce in files:
            data = produce()
            if len(data) != expected_size:
                raise OSError(f"{parts[-1]} is not the size it was listed with")
            parent_parts = parts[:-1]
            parent_fd = parent_fds.get(parent_parts)
            close_after = False
            if parent_fd is None:
                with open_confined_dir(root, parent_parts, create=True, created=created) as opened:
                    if len(parent_fds) < 128:
                        parent_fd = os.dup(opened)
                        parent_fds[parent_parts] = parent_fd
                    else:
                        parent_fd = os.dup(opened)
                        close_after = True
            try:
                _verify_target_replaceable(parent_fd, parts[-1])
                tmp_fd, tmp_name = _create_temp_in_dir(parent_fd)
                staged.append((parent_parts, tmp_name, parts[-1]))
                try:
                    with os.fdopen(tmp_fd, "wb") as handle:
                        tmp_fd = -1
                        handle.write(data)
                        handle.flush()
                        os.fsync(handle.fileno())
                finally:
                    if tmp_fd >= 0:
                        os.close(tmp_fd)
            finally:
                if close_after:
                    os.close(parent_fd)

        touched_parents: set[tuple[str, ...]] = set()
        for parent_parts, tmp_name, target_name in staged:
            cached_fd = parent_fds.get(parent_parts)
            if cached_fd is not None:
                _verify_target_replaceable(cached_fd, target_name)
                os.replace(tmp_name, target_name, src_dir_fd=cached_fd, dst_dir_fd=cached_fd)
                touched_parents.add(parent_parts)
            else:
                with open_confined_dir(root, parent_parts) as opened:
                    _verify_target_replaceable(opened, target_name)
                    os.replace(tmp_name, target_name, src_dir_fd=opened, dst_dir_fd=opened)
                    os.fsync(opened)
        for parent_parts in touched_parents:
            os.fsync(parent_fds[parent_parts])
    except BaseException:
        for parent_parts, tmp_name, _target_name in staged:
            cached_fd = parent_fds.get(parent_parts)
            if cached_fd is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name, dir_fd=cached_fd)
            else:
                with contextlib.suppress(OSError, PathRejected):
                    with open_confined_dir(root, parent_parts) as opened:
                        os.unlink(tmp_name, dir_fd=opened)
        for fd in parent_fds.values():
            with contextlib.suppress(OSError):
                os.close(fd)
        parent_fds.clear()
        remove_created_dirs(root, created)
        raise
    finally:
        for fd in parent_fds.values():
            with contextlib.suppress(OSError):
                os.close(fd)


def scan_confined_state(
    root: Path,
    *,
    max_entries: int,
    max_bytes: int,
    exclude_top_level: Collection[str] = (),
) -> tuple[tuple[str, ...], int, int]:
    """Scan ``root`` using ``dir_fd + O_NOFOLLOW`` up to the quota envelope."""
    violations: list[str] = []
    entries = 0
    total_bytes = 0
    excluded = frozenset(exclude_top_level)

    def _walk(dir_fd: int, prefix: str) -> bool:
        nonlocal entries, total_bytes
        try:
            with os.scandir(dir_fd) as children:
                listed = list(children)
        except OSError:
            if len(violations) < 100:
                violations.append(f"{prefix.rstrip('/') or '.'} [unreadable]")
            return False

        for child in listed:
            if not prefix and child.name in excluded:
                continue
            entries += 1
            relative = f"{prefix}{child.name}"
            try:
                metadata = child.stat(follow_symlinks=False)
            except OSError:
                if len(violations) < 100:
                    violations.append(f"{relative} [unreadable]")
                continue
            mode = metadata.st_mode
            if stat.S_ISLNK(mode):
                if len(violations) < 100:
                    violations.append(relative)
            elif stat.S_ISDIR(mode):
                try:
                    child_fd = os.open(child.name, _OPEN_DIR_FLAGS, dir_fd=dir_fd)
                except OSError:
                    if len(violations) < 100:
                        violations.append(f"{relative} [unreadable]")
                else:
                    try:
                        if _walk(child_fd, f"{relative}/"):
                            return True
                    finally:
                        os.close(child_fd)
            elif stat.S_ISREG(mode):
                total_bytes += metadata.st_size
            elif is_special_mode(mode) and len(violations) < 100:
                violations.append(relative)
            if entries > max_entries or total_bytes > max_bytes:
                return True
        return False

    try:
        with open_root_dir(root) as root_fd:
            _walk(root_fd, "")
    except OSError:
        violations.append(". [unreadable]")
    return (
        tuple(sorted(violations, key=lambda item: (item.casefold(), item))),
        entries,
        total_bytes,
    )


def walk_confined_files(
    root: Path,
    *,
    exclude_top_level: Collection[str] = (),
    strict: bool = True,
    read_data: bool = True,
    max_file_bytes: int | None = None,
) -> Iterator[ConfinedFile]:
    """Yield every regular file beneath ``root`` safely via ``dir_fd + O_NOFOLLOW``.

    - When ``strict`` is true, any symlink, special file, or unreadable entry raises
      ``ConfinedSpecialEntryError`` (or ``OSError``).
    - When ``strict`` is false, symlinks, special files, and concurrently vanishing/unreadable
      entries are skipped safely.
    - When ``read_data`` is true, file bytes are read from the exact pinned ``O_NOFOLLOW`` file
      descriptor verified by ``fstat(S_ISREG)``.
    """
    excluded = frozenset(exclude_top_level)

    def _walk(dir_fd: int, prefix: str) -> Iterator[ConfinedFile]:
        with os.scandir(dir_fd) as children:
            listed = sorted(children, key=lambda entry: entry.name)
        for child in listed:
            if not prefix and child.name in excluded:
                continue
            relative = f"{prefix}{child.name}"
            try:
                st = child.stat(follow_symlinks=False)
            except OSError:
                if strict:
                    raise
                continue
            mode = st.st_mode
            if stat.S_ISDIR(mode):
                try:
                    child_fd = os.open(child.name, _OPEN_DIR_FLAGS, dir_fd=dir_fd)
                except OSError as exc:
                    if strict:
                        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EISDIR, errno.ENOENT):
                            raise ConfinedSpecialEntryError(
                                relative, "workspace changed while it was read"
                            ) from exc
                        raise
                    continue
                try:
                    yield from _walk(child_fd, f"{relative}/")
                finally:
                    os.close(child_fd)
            elif stat.S_ISREG(mode):
                if not read_data:
                    yield ConfinedFile(
                        relative_path=relative,
                        size=st.st_size,
                        mode=mode,
                        data=b"",
                    )
                    continue
                try:
                    file_fd = os.open(child.name, _OPEN_FILE_FLAGS, dir_fd=dir_fd)
                except OSError as exc:
                    if strict:
                        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EISDIR, errno.ENOENT):
                            raise ConfinedSpecialEntryError(
                                relative, "workspace changed while it was read"
                            ) from exc
                        raise
                    continue
                try:
                    file_st = os.fstat(file_fd)
                    if not stat.S_ISREG(file_st.st_mode):
                        if strict:
                            raise ConfinedSpecialEntryError(
                                relative, "workspace contains a special file"
                            )
                        continue
                    data, file_st = _read_fd_regular(file_fd, max_bytes=max_file_bytes)
                except PathRejected as exc:
                    if strict:
                        raise ConfinedSpecialEntryError(
                            relative, "workspace contains a special file"
                        ) from exc
                    continue
                finally:
                    os.close(file_fd)
                yield ConfinedFile(
                    relative_path=relative,
                    size=len(data),
                    mode=file_st.st_mode,
                    data=data,
                )
            elif strict:
                raise ConfinedSpecialEntryError(
                    relative, "workspace contains a special or linked file"
                )

    with open_root_dir(root) as root_fd:
        yield from _walk(root_fd, "")


__all__ = [
    "ConfinedEntry",
    "ConfinedFile",
    "ConfinedSpecialEntryError",
    "fsync_confined_dir",
    "is_special_mode",
    "list_confined_dir",
    "open_confined_dir",
    "open_root_dir",
    "parse_relative_parts",
    "parts_under_root",
    "read_confined_file",
    "remove_created_dirs",
    "scan_confined_state",
    "stat_confined",
    "stat_kind_confined",
    "walk_confined_files",
    "write_confined_file",
    "write_confined_files",
]
