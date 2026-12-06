# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The mount list: the application's trees, at the same absolute paths, inside a Run's sandbox.

The sandbox sees nothing it is not given: its Agentspace read-write and each declared layer
read-only, every one at the path the application uses, so no path is translated between the
application's file tools and the sandbox's processes (ADR 0122). A ``volume`` mount is a bind of
the volume's own directory, so the server cannot check a ``subPath`` for links and creates a
missing one as root; the application therefore creates every directory itself, as its own user,
and refuses a path component that is a link before the sandbox is created.
"""

from __future__ import annotations

import stat
from dataclasses import dataclass
from pathlib import Path

from opensandbox.models.sandboxes import PVC, Host, Volume

from dlightrag.adapters.opensandbox.settings import OpenSandboxSettings
from dlightrag.engine.agent.environment.sandbox import SandboxSpec

_AGENTSPACE = "agentspace"


class MountRefused(ValueError):
    """A tree cannot be mounted: no source holds it, or a component of its path is a link."""


@dataclass(frozen=True, slots=True)
class _Source:
    """Where one application path comes from, as the sandbox service is asked for it."""

    #: The application's own directory that holds the source (the volume's mount point), below
    #: which every component is created and checked. ``None`` for a path bound as it stands.
    root: Path | None
    relative: Path
    volume: str | None = None
    host_path: Path | None = None


def _locate(path: Path, settings: OpenSandboxSettings) -> _Source:
    if settings.backend == "host":
        return _Source(root=None, relative=Path(), host_path=path)
    for volume in settings.volumes:
        if path.is_relative_to(volume.root):
            return _Source(
                root=volume.root, relative=path.relative_to(volume.root), volume=volume.name
            )
    for host in settings.hosts:
        if path.is_relative_to(host.root):
            relative = path.relative_to(host.root)
            return _Source(root=host.root, relative=relative, host_path=host.host_root / relative)
    raise MountRefused(f"{path} is in no configured volume or host mount")


def require_mountable(path: Path, settings: OpenSandboxSettings) -> None:
    """Refuse at startup a path no sandbox could be given, rather than at a Run's first process."""
    _locate(path, settings)


def _prepare(source: _Source, path: Path) -> None:
    """Create the directory as the application's user, refusing any link on the way down."""
    if source.root is None:
        # Bound at its own path, so there is no volume root to walk down from: the path as the
        # application holds it must be the path it really is, with no link in any component.
        path.mkdir(parents=True, exist_ok=True)
        if path.resolve(strict=True) != path:
            raise MountRefused(f"{path} has a link in its path")
        return
    current = source.root
    if not current.is_dir():
        raise MountRefused(f"{current} is not mounted in this process")
    for part in source.relative.parts:
        current = current / part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            current.mkdir()
            continue
        if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
            raise MountRefused(f"{current} is a link or not a directory")


def _volume(name: str, path: Path, *, read_only: bool, settings: OpenSandboxSettings) -> Volume:
    source = _locate(path, settings)
    _prepare(source, path)
    mount = str(path)
    if source.host_path is not None:
        return Volume(
            name=name, host=Host(path=str(source.host_path)), mountPath=mount, readOnly=read_only
        )
    sub_path = source.relative.as_posix()
    return Volume(
        name=name,
        # A missing volume is a refusal, never a silently created empty one.
        pvc=PVC(claimName=str(source.volume), createIfNotExists=False),
        mountPath=mount,
        readOnly=read_only,
        subPath=None if sub_path == "." else sub_path,
    )


def build_volumes(spec: SandboxSpec, settings: OpenSandboxSettings) -> list[Volume]:
    """The sandbox's mounts: the Run's Agentspace read-write, then each layer read-only."""
    volumes = [_volume(_AGENTSPACE, spec.workspace, read_only=False, settings=settings)]
    volumes.extend(
        _volume(f"layer-{index}", layer.resolved(), read_only=True, settings=settings)
        for index, layer in enumerate(spec.layers)
        if layer.resolved() not in settings.unmounted
    )
    return volumes


__all__ = ["MountRefused", "build_volumes", "require_mountable"]
