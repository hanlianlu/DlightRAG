# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""OpenSandbox adapter: the only module that imports the ``opensandbox`` SDK (ADR 0122)."""

from dlightrag.adapters.opensandbox.mounts import require_mountable
from dlightrag.adapters.opensandbox.provider import OpenSandboxProvider
from dlightrag.adapters.opensandbox.settings import HostSource, OpenSandboxSettings, VolumeSource
from dlightrag.adapters.opensandbox.sweeper import (
    RunHoldsSandbox,
    SandboxSweeper,
    run_holds_sandbox,
)

__all__ = [
    "HostSource",
    "OpenSandboxProvider",
    "OpenSandboxSettings",
    "RunHoldsSandbox",
    "SandboxSweeper",
    "VolumeSource",
    "require_mountable",
    "run_holds_sandbox",
]
