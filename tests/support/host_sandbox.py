# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A fake of the process sandbox port that runs commands on the test host.

The real sandbox is a container of an OpenSandbox server, so a unit test of a tool cannot have one.
This fake keeps what the tools depend on (ordered streaming, exit codes, a timeout that ends the
whole process group, a cancellation that reaps it) and spawns the command here, with the image's
``PATH`` standing in for the sandbox image's own. It confines nothing: it exists to exercise the
file tools and the port, never an isolation property.
"""

from __future__ import annotations

import asyncio
import os
import signal
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from dlightrag.engine.agent.environment.agentspace import AgentspaceEnvironment
from dlightrag.engine.agent.environment.execution import (
    ExecutionEnvironmentAdapter,
    SandboxExecutionAdapter,
)
from dlightrag.engine.agent.environment.layers import DeclaredLayers
from dlightrag.engine.agent.environment.sandbox import (
    CompletedProcess,
    ProcessChunk,
    ProcessOutputSink,
    SandboxSpec,
)
from dlightrag.engine.agent.run.agentspace import RunAgentspace
from dlightrag.engine.agent.run.agentspace import bind_run_agentspace as _bind_run_agentspace

_POST_EXIT_OUTPUT_IDLE_SECONDS = 0.1
_PROCESS_CLEANUP_CEILING_SECONDS = 1.0
_CLOSE_CEILING_SECONDS = _PROCESS_CLEANUP_CEILING_SECONDS + 0.5
#: What the sandbox image sets and a process inherits from it, which a host test stands in for.
_IMAGE_ENVIRONMENT = ("PATH", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "FONTS_DIR")


class HostProcessSandbox:
    """A ``ProcessSandbox`` whose processes are children of the test."""

    def __init__(self) -> None:
        self._spawn_lock = asyncio.Lock()
        self._active: set[asyncio.subprocess.Process] = set()
        self._active_empty = asyncio.Event()
        self._active_empty.set()
        self._closing = False

    async def aclose(self) -> bool:
        """Stop accepting processes, terminate active groups, and await their cleanup."""
        async with self._spawn_lock:
            self._closing = True
            active = tuple(self._active)
        for process in active:
            self._terminate_group(process)
        if not active:
            return True
        try:
            await asyncio.wait_for(
                asyncio.shield(self._active_empty.wait()), timeout=_CLOSE_CEILING_SECONDS
            )
        except TimeoutError:
            for process in active:
                self._terminate_group(process)
            await asyncio.gather(*(process.wait() for process in active), return_exceptions=True)
        return True

    async def run(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
        timeout_seconds: float | None = None,
        on_output: ProcessOutputSink | None = None,
    ) -> CompletedProcess:
        async with self._spawn_lock:
            if self._closing:
                raise RuntimeError("execution environment is closed")
            image = {name: os.environ[name] for name in _IMAGE_ENVIRONMENT if name in os.environ}
            process = await asyncio.create_subprocess_exec(
                *argv,
                cwd=str(cwd),
                env={**image, **env},
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            self._active.add(process)
            self._active_empty.clear()

        async def discard(_chunk: ProcessChunk) -> None:
            return None

        sink = on_output or discard
        process_exited = asyncio.Event()
        output_activity = asyncio.Event()
        last_output_at = asyncio.get_running_loop().time()

        async def pump(
            reader: asyncio.StreamReader | None, stream: Literal["stdout", "stderr"]
        ) -> None:
            nonlocal last_output_at
            if reader is None:
                return
            while chunk := await reader.read(64 * 1024):
                last_output_at = asyncio.get_running_loop().time()
                output_activity.set()
                await sink(ProcessChunk(stream=stream, data=chunk))

        async def wait_and_terminate_descendants() -> int:
            nonlocal last_output_at
            returncode = await process.wait()
            # A successful shell may leave redirected background jobs in its process group.
            # End them before the caller performs its final integrity and quota scan.
            self._terminate_group(process)
            last_output_at = asyncio.get_running_loop().time()
            process_exited.set()
            output_activity.set()
            return returncode

        wait_task = asyncio.create_task(wait_and_terminate_descendants())
        pump_tasks = (
            asyncio.create_task(pump(process.stdout, "stdout")),
            asyncio.create_task(pump(process.stderr, "stderr")),
        )

        def terminate_after_output_failure(task: asyncio.Task[None]) -> None:
            if not task.cancelled() and task.exception() is not None:
                self._terminate_group(process)

        for task in pump_tasks:
            task.add_done_callback(terminate_after_output_failure)

        async def bound_post_exit_output() -> None:
            await process_exited.wait()
            deadline = asyncio.get_running_loop().time() + _PROCESS_CLEANUP_CEILING_SECONDS
            while not all(task.done() for task in pump_tasks):
                now = asyncio.get_running_loop().time()
                remaining = min(
                    _POST_EXIT_OUTPUT_IDLE_SECONDS - (now - last_output_at), deadline - now
                )
                if remaining <= 0:
                    break
                output_activity.clear()
                try:
                    await asyncio.wait_for(output_activity.wait(), timeout=remaining)
                except TimeoutError:
                    break
            for task in pump_tasks:
                if not task.done():
                    task.cancel()

        output_bound_task = asyncio.create_task(bound_post_exit_output())

        async def settle() -> int:
            results = await asyncio.gather(
                wait_task, *pump_tasks, output_bound_task, return_exceptions=True
            )
            process_result = results[0]
            if isinstance(process_result, BaseException):
                raise process_result
            for result in results[1:3]:
                if isinstance(result, BaseException) and not isinstance(
                    result, asyncio.CancelledError
                ):
                    raise result
            return process_result

        settlement = asyncio.create_task(settle())

        def unregister(_task: asyncio.Task[int]) -> None:
            self._active.discard(process)
            if not self._active:
                self._active_empty.set()

        settlement.add_done_callback(unregister)
        try:
            returncode = await asyncio.wait_for(asyncio.shield(settlement), timeout=timeout_seconds)
        except TimeoutError:
            if settlement.done():
                raise
            self._terminate_group(process)
            returncode = await asyncio.shield(settlement)
            if self._closing:
                raise asyncio.CancelledError() from None
            return CompletedProcess(returncode=returncode or -signal.SIGKILL, timed_out=True)
        except BaseException:
            self._terminate_group(process)
            await asyncio.shield(asyncio.gather(settlement, return_exceptions=True))
            raise
        if self._closing:
            raise asyncio.CancelledError
        return CompletedProcess(returncode=returncode or 0)

    @staticmethod
    def _terminate_group(process: object) -> None:
        pid = getattr(process, "pid", None)
        if pid is None:
            return
        for sent in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pid, sent)
            except ProcessLookupError, PermissionError:
                return


class HostSandboxProvider:
    """A ``SandboxProvider`` of host-process sandboxes, which remembers what it was asked to open."""

    state = "opensandbox:docker"

    def __init__(self) -> None:
        self.opened: list[SandboxSpec] = []
        self.sandboxes: list[HostProcessSandbox] = []

    def open(self, spec: SandboxSpec) -> HostProcessSandbox:
        sandbox = HostProcessSandbox()
        self.opened.append(spec)
        self.sandboxes.append(sandbox)
        return sandbox

    async def aclose(self) -> None:
        await asyncio.gather(*(sandbox.aclose() for sandbox in self.sandboxes))


class HostEnvironment(AgentspaceEnvironment):
    """An Agentspace environment whose processes run on the test host."""

    def __init__(self, root: Path, *, layer_environment: Mapping[str, str] | None = None) -> None:
        super().__init__(root, sandbox=HostProcessSandbox(), layer_environment=layer_environment)


def host_adapter(layers: DeclaredLayers | None = None) -> SandboxExecutionAdapter:
    """The adapter an executor or a binder is given, over host-process sandboxes."""
    return SandboxExecutionAdapter(layers or DeclaredLayers(), HostSandboxProvider())


async def bind_run_agentspace(
    *, execution_adapter: ExecutionEnvironmentAdapter | None = None, **binding: Any
) -> RunAgentspace:
    """``bind_run_agentspace`` with host-process sandboxes unless a test brings its own adapter."""
    binding.setdefault("egress", "open")
    return await _bind_run_agentspace(
        execution_adapter=execution_adapter or host_adapter(), **binding
    )


__all__ = [
    "HostEnvironment",
    "HostProcessSandbox",
    "HostSandboxProvider",
    "bind_run_agentspace",
    "host_adapter",
]
