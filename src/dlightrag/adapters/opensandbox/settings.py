# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What the OpenSandbox adapter is configured with, as plain values.

The adapter takes this rather than the application's configuration, so it imports nothing of the
application: composition projects the settings, and the adapter is the only module that knows how
a path of the application becomes a mount of the sandbox.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

#: The metadata key under which a sandbox says what it is.
ROLE_KEY = "dlightrag"


@dataclass(frozen=True, slots=True)
class VolumeSource:
    """A Docker named volume, and the absolute path the application sees it mounted at."""

    name: str
    root: Path


@dataclass(frozen=True, slots=True)
class HostSource:
    """A directory the application sees at ``root`` and the Docker host knows as ``host_root``."""

    root: Path
    host_root: Path


@dataclass(frozen=True, slots=True)
class OpenSandboxSettings:
    """One deployment's sandbox service, and where a sandbox finds the application's trees."""

    url: str
    api_key: str | None
    image: str
    runtime: Literal["docker", "kubernetes"]
    secure_runtime: Literal["kata"] | None
    #: ``volume``: each tree comes from the matching ``volumes`` entry by ``subPath``, or from a
    #: ``hosts`` entry for a tree the host provides. ``host``: each tree is bound at its own path.
    backend: Literal["volume", "host"]
    volumes: tuple[VolumeSource, ...]
    hosts: tuple[HostSource, ...]
    egress_allow: tuple[str, ...]
    #: Declared layers the deployment provides no source for, stated at startup and left out of
    #: every sandbox rather than failing each Run's first process.
    unmounted: frozenset[Path]
    cpu: str
    memory: str
    ttl_seconds: int
    #: What marks a sandbox as this deployment's Agent Run's, so the sweeper lists and kills only
    #: those. A suite that shares a server with a running application names another, which that
    #: application's sweeper does not list.
    role: str = "agent-run"

    @property
    def role_metadata(self) -> dict[str, str]:
        """The metadata every sandbox is created with and the sweeper lists by."""
        return {ROLE_KEY: self.role}

    @property
    def state(self) -> str:
        """The closed value `/health` and a Run's trace report for the sandbox runtime."""
        state = f"opensandbox:{self.runtime}"
        return f"{state}+{self.secure_runtime}" if self.secure_runtime else state


__all__ = ["ROLE_KEY", "HostSource", "OpenSandboxSettings", "VolumeSource"]
