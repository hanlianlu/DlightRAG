# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Execution modes and the adapter that binds one Run's Agentspace to its sandbox.

A Run's Agent either has an environment or it does not. The kernel defines the seam and ships
one adapter: files are the Agentspace's own, and the Run's processes run in a sandbox built from
the declared layers (ADR 0122). There is no unconfined host path: a deployment that cannot
reach its sandbox service defers the Run rather than running its processes beside the application.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal, Protocol

from dlightrag.engine.agent.environment.agentspace import AgentspaceEnvironment, DirectoryEntry
from dlightrag.engine.agent.environment.layers import DeclaredLayers
from dlightrag.engine.agent.environment.sandbox import (
    CompletedProcess,
    ProcessOutputSink,
    SandboxBinding,
    SandboxProvider,
    SandboxSpec,
)

type ExecutionMode = Literal["disabled", "sandbox"]


class ExecutionEnvironment(Protocol):
    """The filesystem/process operations base tools may request."""

    @property
    def root(self) -> Path: ...

    @property
    def integrity_violations(self) -> tuple[str, ...]: ...

    @property
    def quota_violation(self) -> str | None: ...

    def refresh_integrity(self) -> tuple[str, ...]: ...

    def prepare_process_directories(self) -> tuple[Path, Path]: ...

    def resolve(self, relative: str) -> Path: ...

    def stat_kind(self, path: Path) -> str: ...

    def list_directory(self, path: Path) -> tuple[DirectoryEntry, ...]: ...

    def read_bytes(self, path: Path) -> bytes: ...

    def write_bytes(self, path: Path, data: bytes) -> None: ...

    def write_files(self, files: Sequence[tuple[Path, int, Callable[[], bytes]]]) -> None: ...

    async def run(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path | None = None,
        timeout_seconds: float | None = None,
        on_output: ProcessOutputSink | None = None,
    ) -> CompletedProcess: ...

    async def aclose(self) -> bool:
        """Release the Run's processes: kill its sandbox, if any. The Run settles after this.

        ``True`` when the sandbox is known gone (see ``ProcessSandbox.aclose``).
        """
        ...


class ExecutionEnvironmentAdapter(Protocol):
    """Trusted host seam that binds one already-admitted workspace."""

    @property
    def state(self) -> str:
        """What confines the Agent's processes, as `/health` and a Run's trace report it."""
        ...

    def create(self, workspace: Path, binding: SandboxBinding) -> ExecutionEnvironment: ...

    async def aclose(self) -> None: ...


class SandboxExecutionAdapter:
    """Bind a Run's Agentspace to a sandbox of the deployment's sandbox service.

    The layers are what the sandbox mounts beside the Agentspace, and the service is the only
    thing that starts a process: this adapter never spawns one itself.
    """

    def __init__(self, layers: DeclaredLayers, provider: SandboxProvider) -> None:
        self._layers = layers
        self._provider = provider
        self._closed = False

    @property
    def state(self) -> str:
        return self._provider.state

    def create(self, workspace: Path, binding: SandboxBinding) -> AgentspaceEnvironment:
        if self._closed:
            raise RuntimeError("execution adapter is closed")
        root = workspace.expanduser().resolve()
        layers = self._layers.declared
        sandbox = self._provider.open(SandboxSpec(binding=binding, workspace=root, layers=layers))
        return AgentspaceEnvironment(
            root,
            sandbox=sandbox,
            layer_environment=dict(pair for layer in layers for pair in layer.environment),
        )

    async def aclose(self) -> None:
        """Stop binding Runs and kill every sandbox the provider still holds."""
        self._closed = True
        await self._provider.aclose()


def execution_offered(mode: ExecutionMode) -> bool:
    """Whether an Agent has an environment in this mode: the one rule the door that decides what
    a Run holds and the executor that resolves its adapter both ask."""
    return mode != "disabled"


def resolve_execution_adapter(
    mode: ExecutionMode,
    *,
    layers: DeclaredLayers,
    provider: SandboxProvider | None,
) -> ExecutionEnvironmentAdapter | None:
    """Resolve one mode: an Agent either has an environment or it does not."""
    if not execution_offered(mode):
        return None
    if provider is None:
        raise ValueError("the sandbox execution environment needs a sandbox provider")
    return SandboxExecutionAdapter(layers, provider)


__all__ = [
    "ExecutionEnvironment",
    "ExecutionEnvironmentAdapter",
    "ExecutionMode",
    "SandboxExecutionAdapter",
    "execution_offered",
    "resolve_execution_adapter",
]
