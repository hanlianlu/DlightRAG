# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Run's sandbox, in an OpenSandbox server: the one module that drives the SDK's sandboxes.

One sandbox per Run is created lazily on the first process the Run spawns, shared by every Agent
Session of the Run (Children included), and killed when the Run settles, which is the Agent
Browser's lease model applied to processes (ADR 0032, ADR 0122). The sandbox carries the Run's id
and fencing epoch as metadata, so a sweeper can kill one whose claim is gone, and a TTL renewed
while a process runs or is called is the backstop for a worker that died. If the service reports
the sandbox gone, the next call creates another: files live on the Agentspace volume, so only
background processes are lost.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import signal
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Literal, Protocol
from urllib.parse import urlsplit

from opensandbox import Sandbox
from opensandbox.config import ConnectionConfig
from opensandbox.exceptions import SandboxException
from opensandbox.manager import SandboxManager
from opensandbox.models.execd import ExecutionHandlers, OutputMessage, RunCommandOpts

from dlightrag.adapters.opensandbox.egress import network_policy
from dlightrag.adapters.opensandbox.errors import (
    classify_lifecycle,
    error_code,
    is_missing,
    is_start_failure,
)
from dlightrag.adapters.opensandbox.hardening import hardening_report
from dlightrag.adapters.opensandbox.mounts import MountRefused, build_volumes
from dlightrag.adapters.opensandbox.settings import OpenSandboxSettings
from dlightrag.engine.agent.environment.sandbox import (
    CompletedProcess,
    ProcessChunk,
    ProcessOutputSink,
    SandboxBinding,
    SandboxCommandError,
    SandboxRefused,
    SandboxSpec,
)

logger = logging.getLogger(__name__)

#: The status of a command whose end the service did not state.
_UNSTATED_STATUS = 255

#: How long the adapter waits for the service to answer a create and for the sandbox to be ready: fixed here and not a
#: setting (ADR 0122), and a create that outlasts it is the Run's dependency outage.
_REQUEST_TIMEOUT = timedelta(seconds=60)
_READY_TIMEOUT = timedelta(seconds=60)
_STREAM_INCOMPLETE = "COMMAND_STREAM_INCOMPLETE"
#: The environment variable execd reads its access token from, and the header it expects it in.
_EXECD_ACCESS_ENV = "EXECD_ACCESS_TOKEN"
_EXECD_ACCESS_HEADER = "X-EXECD-ACCESS-TOKEN"
#: execd waits this long (200 ms by default) before it closes each command's stream, and every
#: process call pays it; the server has no setting for it on Kubernetes, so each sandbox is asked.
_EXECD_GRACE_ENV = {"EXECD_API_GRACE_SHUTDOWN": "10ms"}
#: A sandbox is renewed once this share of its TTL is spent, and again this share after a renewal
#: that failed: a retry half a TTL later would be the moment the sandbox expires.
_RENEW_AFTER = 1 / 2
#: The metadata key that says what holds a sandbox, for the sweeper to read.
HOLDER_METADATA = "holder"
_RETRY_AFTER = 1 / 8
_GONE = (
    "The execution environment was restarted, so processes started earlier are gone; the files "
    "in the workspace are kept. Run the command again."
)


class Clock(Protocol):
    """Time as renewals read it, so a test can run a command of two TTLs in no time."""

    def monotonic(self) -> float: ...

    async def sleep(self, seconds: float) -> None: ...


class SystemClock:
    def monotonic(self) -> float:
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


class _Lease:
    """A Run's live sandbox, when its TTL is next renewed, and the task that renews it meanwhile.

    The task exists exactly while a command runs in the sandbox, however many overlap.
    """

    def __init__(self, sandbox: Sandbox, renew_at: float) -> None:
        self.sandbox = sandbox
        self.renew_at = renew_at
        self.commands = 0
        self.keeper: asyncio.Task[None] | None = None


def _forwarder(
    stream: Literal["stdout", "stderr"], sink: ProcessOutputSink | None
) -> Callable[[OutputMessage], Awaitable[None]]:
    """A handler that hands one stream's text to the Run's output sink, in the order it arrives."""

    async def deliver(message: OutputMessage) -> None:
        if sink is not None:
            await sink(ProcessChunk(stream=stream, data=message.text.encode()))

    return deliver


def sandbox_metadata(binding: SandboxBinding, settings: OpenSandboxSettings) -> dict[str, str]:
    """What a sandbox says about whose it is: its role, the Run, and the claim that holds it."""
    return {
        **settings.role_metadata,
        "run_id": binding.run_id,
        "fencing_epoch": str(binding.fencing_epoch),
        HOLDER_METADATA: binding.holder,
    }


class RunSandbox:
    """One Run's sandbox: created on first use, renewed while in use, killed when the Run settles."""

    def __init__(self, provider: OpenSandboxProvider, spec: SandboxSpec) -> None:
        self._provider = provider
        self._spec = spec
        self._ttl = timedelta(seconds=provider.settings.ttl_seconds)
        self._lease: _Lease | None = None
        self._lock = asyncio.Lock()
        self._closed = False

    async def run(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
        timeout_seconds: float | None = None,
        on_output: ProcessOutputSink | None = None,
    ) -> CompletedProcess:
        lease = await self._leased()
        sandbox = lease.sandbox
        execution_id: list[str] = []

        async def started(message: object) -> None:
            execution_id.append(str(getattr(message, "id", "")))

        handlers = ExecutionHandlers(
            on_init=started,
            on_stdout=_forwarder("stdout", on_output),
            on_stderr=_forwarder("stderr", on_output),
            skip_accumulation=True,
        )
        opts = RunCommandOpts(
            working_directory=str(cwd),
            envs=dict(env),
            timeout=None if timeout_seconds is None else timedelta(seconds=timeout_seconds),
        )
        self._begin(lease)
        try:
            execution = await sandbox.commands.run(list(argv), opts=opts, handlers=handlers)
        except asyncio.CancelledError:
            await asyncio.shield(self._interrupt(sandbox, execution_id))
            raise
        except SandboxException as exc:
            logger.warning("A sandbox process call failed in transit", exc_info=True)
            raise await self._transit_failure(lease, exc) from None
        finally:
            self._end(lease)
        if execution.error is not None and execution.error.name == "CommandTimeout":
            return CompletedProcess(returncode=-signal.SIGKILL, timed_out=True)
        # A status the service does not state is a failure, and none that a program gives as an answer (grep's 1).
        return CompletedProcess(
            returncode=_UNSTATED_STATUS if execution.exit_code is None else execution.exit_code
        )

    async def aclose(self) -> bool:
        """Kill the sandbox, if one was created; the TTL and the sweeper are the backstop.

        Whether it is known gone: none was created, the service killed it, or the service says it
        is not there. A kill the service did not confirm leaves the sandbox to its TTL, and says so.
        """
        async with self._lock:
            self._closed = True
            lease, self._lease = self._lease, None
        self._provider.release(self)
        if lease is None:
            return True
        keeper = self._stop_keeping(lease)
        if keeper is not None:
            # Waits for the cancelled task, without taking this call's own cancellation for it.
            await asyncio.gather(keeper, return_exceptions=True)
        try:
            await lease.sandbox.destroy()
        except SandboxException as exc:
            if is_missing(exc):
                return True
            logger.warning("Could not kill the Run's sandbox %s", lease.sandbox.id, exc_info=True)
            return False
        return True

    async def _leased(self) -> _Lease:
        """The Run's sandbox, created on first need and renewed once it is half spent."""
        async with self._lock:
            if self._closed:
                raise RuntimeError("execution environment is closed")
            if self._lease is None:
                self._lease = await self._create()
            elif self._provider.clock.monotonic() >= self._lease.renew_at:
                self._lease = await self._renew(self._lease)
            return self._lease

    def _next_renewal(self, share: float = _RENEW_AFTER) -> float:
        return self._provider.clock.monotonic() + self._ttl.total_seconds() * share

    async def _create(self) -> _Lease:
        settings = self._provider.settings
        try:
            volumes = await asyncio.to_thread(build_volumes, self._spec, settings)
        except MountRefused, OSError:
            logger.warning("A sandbox mount was refused", exc_info=True)
            raise SandboxRefused from None
        policy = network_policy(self._spec.binding.egress, settings.egress_allow)
        # On the Docker runtime each sandbox's execd is published on one address of the Docker host
        # and answers only to a token of its own, which this plaintext variable is the one way to
        # ask for: the server-issued tokens (secureAccess, the signed verifier) are Kubernetes-only
        # (ADR 0122). A Kubernetes server that signs its own access (`[execd] auth_signing_key_file`)
        # refuses a create that sets the variable, so there the sandbox is given none.
        token = secrets.token_urlsafe(32) if settings.runtime == "docker" else None
        env = dict(_EXECD_GRACE_ENV)
        if token is not None:
            env[_EXECD_ACCESS_ENV] = token
        for attempt in (1, 2):
            try:
                sandbox = await Sandbox.create(
                    settings.image,
                    timeout=self._ttl,
                    ready_timeout=_READY_TIMEOUT,
                    env=env,
                    metadata=sandbox_metadata(self._spec.binding, settings),
                    resource={"cpu": settings.cpu, "memory": settings.memory},
                    network_policy=policy,
                    volumes=volumes,
                    connection_config=self._provider.connection(
                        None if token is None else {_EXECD_ACCESS_HEADER: token}
                    ),
                )
            except SandboxException as exc:
                # A published port taken by another sandbox is gone on the next attempt.
                if attempt == 1 and is_start_failure(exc):
                    logger.warning("The sandbox failed to start; creating it once more")
                    continue
                logger.warning("The sandbox service did not create a sandbox", exc_info=True)
                raise classify_lifecycle(exc) from None
            await self._provider.report_hardening(sandbox)
            return _Lease(sandbox, self._next_renewal())
        raise AssertionError("unreachable")  # pragma: no cover - the loop returns or raises

    async def _renew(self, lease: _Lease) -> _Lease:
        """Extend the sandbox's life, or create another if the service no longer has it."""
        try:
            await lease.sandbox.renew(self._ttl)
        except SandboxException as exc:
            if is_missing(exc):
                await self._forget(lease)
                return await self._create()
            logger.warning("The sandbox service did not renew a sandbox", exc_info=True)
            raise classify_lifecycle(exc) from None
        lease.renew_at = self._next_renewal()
        return lease

    async def _forget(self, lease: _Lease) -> None:
        """Let go of a sandbox that can run no more processes, killing it if the service has it.

        A sandbox the service reports gone has nothing to kill; one that is stopped or failed is
        still held there, and would stay until its TTL ended.
        """
        if self._lease is lease:
            self._lease = None
        self._stop_keeping(lease)
        try:
            await lease.sandbox.destroy()
        except SandboxException as exc:
            if not is_missing(exc):
                logger.warning("Could not kill sandbox %s", lease.sandbox.id, exc_info=True)

    def _begin(self, lease: _Lease) -> None:
        """A command starts in the sandbox: the first one starts the task that keeps it renewed."""
        lease.commands += 1
        if lease.keeper is None or lease.keeper.done():
            lease.keeper = asyncio.create_task(self._keep_renewed(lease))

    def _end(self, lease: _Lease) -> None:
        """A command ends: the last one in the sandbox ends the task that renewed it."""
        lease.commands -= 1
        if lease.commands == 0:
            self._stop_keeping(lease)

    @staticmethod
    def _stop_keeping(lease: _Lease) -> asyncio.Task[None] | None:
        keeper, lease.keeper = lease.keeper, None
        if keeper is not None:
            keeper.cancel()
        return keeper

    async def _keep_renewed(self, lease: _Lease) -> None:
        """Renew the sandbox's TTL for as long as a command runs in it.

        Renewing when a call starts is not enough: a command can outlast the TTL, and the service
        would end the sandbox, and the command, under a Run that is still alive. A renewal that
        fails is tried again soon; one the service answers with "gone" ends the task, and the
        command's own failure, and the next call, are how the Run learns of it.
        """
        clock = self._provider.clock
        while True:
            if (wait := lease.renew_at - clock.monotonic()) > 0:
                await clock.sleep(wait)
                continue
            try:
                await lease.sandbox.renew(self._ttl)
            except SandboxException as exc:
                if is_missing(exc):
                    logger.warning("A sandbox with a process running in it is gone")
                    return
                logger.warning("The sandbox service did not renew a running sandbox", exc_info=True)
                lease.renew_at = self._next_renewal(_RETRY_AFTER)
            else:
                lease.renew_at = self._next_renewal()

    async def _interrupt(self, sandbox: Sandbox, execution_id: list[str]) -> None:
        """End the command a cancelled call started, with its descendants."""
        if not execution_id:
            return
        try:
            await sandbox.commands.interrupt(execution_id[0])
        except SandboxException:
            logger.warning("Could not interrupt a cancelled process", exc_info=True)

    async def _transit_failure(self, lease: _Lease, exc: SandboxException) -> Exception:
        """What a process call that broke in transit means: the call's failure, or an outage.

        The command is never retried, because a process call is not replayable. If the service
        itself does not answer the Run defers; if the sandbox is gone the next call creates
        another.
        """
        if error_code(exc) == _STREAM_INCOMPLETE:
            return SandboxCommandError(
                "The process's output ended before it reported a result; it may or may not have "
                "finished."
            )
        try:
            info = await lease.sandbox.get_info()
        except SandboxException as probe:
            if is_missing(probe):
                await self._forget_if_current(lease)
                return SandboxCommandError(_GONE)
            return classify_lifecycle(probe)
        if info.status.state not in {"Running", "Pending"}:
            await self._forget_if_current(lease)
            return SandboxCommandError(_GONE)
        return SandboxCommandError("The process call failed before it completed.")

    async def _forget_if_current(self, lease: _Lease) -> None:
        async with self._lock:
            if self._lease is lease:
                await self._forget(lease)


class OpenSandboxProvider:
    """The deployment's OpenSandbox server, from which each Run opens its own sandbox."""

    def __init__(self, settings: OpenSandboxSettings, *, clock: Clock | None = None) -> None:
        self.settings = settings
        self.clock: Clock = clock or SystemClock()
        #: Held until the Run settles and closes its own, so a shutdown kills what is still open.
        self._sandboxes: set[RunSandbox] = set()
        self._hardening_reported = False

    @property
    def state(self) -> str:
        return self.settings.state

    def open(self, spec: SandboxSpec) -> RunSandbox:
        sandbox = RunSandbox(self, spec)
        self._sandboxes.add(sandbox)
        return sandbox

    def release(self, sandbox: RunSandbox) -> None:
        """Stop holding a sandbox its Run has closed."""
        self._sandboxes.discard(sandbox)

    def connection(self, headers: Mapping[str, str] | None = None) -> ConnectionConfig:
        """A connection of its own to the server; the SDK closes the transport it owns."""
        address = urlsplit(self.settings.url)
        return ConnectionConfig(
            domain=address.netloc,
            protocol="https" if address.scheme == "https" else "http",
            api_key=self.settings.api_key,
            request_timeout=_REQUEST_TIMEOUT,
            headers=dict(headers or {}),
        )

    async def report_hardening(self, sandbox: Sandbox) -> None:
        """Say once per process which in-sandbox layers hold, as the first sandbox's execd reports.

        Not knowing is no reason to refuse a Run: the sandbox is created either way.
        """
        if self._hardening_reported:
            return
        try:
            capabilities = await sandbox.isolation.capabilities()
        except SandboxException:
            logger.info("Could not read a sandbox's hardening state", exc_info=True)
            return
        self._hardening_reported = True
        level, message = hardening_report(capabilities)
        logger.log(level, message)

    async def manager(self) -> SandboxManager:
        """A manager of the server's sandboxes, for the sweeper; the caller closes it."""
        return await SandboxManager.create(connection_config=self.connection())

    async def aclose(self) -> None:
        """Kill every sandbox this process opened and still holds."""
        await asyncio.gather(
            *(sandbox.aclose() for sandbox in tuple(self._sandboxes)), return_exceptions=True
        )


__all__ = [
    "HOLDER_METADATA",
    "Clock",
    "OpenSandboxProvider",
    "RunSandbox",
    "sandbox_metadata",
]
