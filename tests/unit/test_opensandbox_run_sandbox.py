# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Run's sandbox: created on first use, shared, renewed while used, recreated once gone, killed at settlement."""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from opensandbox.exceptions import (
    SandboxApiException,
    SandboxConnectionException,
    SandboxError,
    SandboxInternalException,
)
from opensandbox.models.isolated import HardeningLayerState, HardeningStatus, IsolatedCapabilities

from dlightrag.adapters.opensandbox import OpenSandboxProvider
from dlightrag.adapters.opensandbox import provider as provider_module
from dlightrag.engine.agent.environment.layers import DeclaredLayer
from dlightrag.engine.agent.environment.sandbox import (
    ProcessChunk,
    SandboxBinding,
    SandboxCommandError,
    SandboxRefused,
    SandboxSpec,
    SandboxUnavailable,
)
from tests.support.sandbox_settings import host_settings

_START_FAILED = SandboxApiException(
    "no", status_code=500, error=SandboxError("DOCKER::SANDBOX_START_FAILED", "port taken")
)
_MISSING = SandboxApiException(
    "gone", status_code=404, error=SandboxError("DOCKER::SANDBOX_NOT_FOUND", "gone")
)
_NOT_RUNNING = SandboxApiException(
    "stopped", status_code=409, error=SandboxError("DOCKER::SANDBOX_NOT_RUNNING", "stopped")
)
_TTL = 3600


class _Clock:
    """Time that moves only when a test says so: a sleeper wakes once its time has come."""

    def __init__(self) -> None:
        self.now = 1000.0
        self._sleepers: list[tuple[float, asyncio.Future[None]]] = []

    @property
    def sleeping(self) -> int:
        return sum(1 for _, future in self._sleepers if not future.done())

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._sleepers.append((self.now + seconds, future))
        await future

    async def advance(self, seconds: float) -> None:
        self.now += seconds
        for due, future in self._sleepers:
            if due <= self.now and not future.done():
                future.set_result(None)
        for _ in range(5):  # let what woke run, and what that woke
            await asyncio.sleep(0)


class _Commands:
    def __init__(self, owner: _FakeSandbox) -> None:
        self.owner = owner
        self.interrupted: list[str] = []

    async def run(self, argv: list[str], *, opts: Any, handlers: Any) -> Any:
        self.owner.ran.append((argv, opts))
        if self.owner.run_error is not None:
            raise self.owner.run_error
        await handlers.on_init(SimpleNamespace(id="exec-1"))
        await handlers.on_stdout(SimpleNamespace(text="out\n"))
        await handlers.on_stderr(SimpleNamespace(text="err\n"))
        return SimpleNamespace(error=self.owner.error, exit_code=self.owner.exit_code)

    async def interrupt(self, execution_id: str) -> None:
        self.interrupted.append(execution_id)


class _FakeSandbox:
    created = 0

    def __init__(self, kwargs: dict[str, Any]) -> None:
        type(self).created += 1
        self.id = f"sbx-{type(self).created}"
        self.kwargs = kwargs
        self.ran: list[tuple[list[str], Any]] = []
        self.run_error: Exception | None = None
        self.renew_errors: list[Exception] = []  # one is raised by each renewal, in turn
        self.info_error: Exception | None = None
        self.hardening = HardeningStatus(
            init_mode="pid1",
            cap_drop=HardeningLayerState(state="degraded", message="execd lacks CAP_SETPCAP"),
            seccomp=HardeningLayerState(state="active"),
            landlock=HardeningLayerState(state="disabled", message="landlock not enabled"),
        )
        self.isolation = SimpleNamespace(capabilities=self._capabilities)
        self.state = "Running"
        self.error: Any = None
        self.exit_code = 0
        self.commands = _Commands(self)
        self.renewed: list[timedelta] = []
        self.destroyed = 0

    async def renew(self, ttl: timedelta) -> None:
        if self.renew_errors:
            raise self.renew_errors.pop(0)
        self.renewed.append(ttl)

    async def _capabilities(self) -> IsolatedCapabilities:
        return IsolatedCapabilities(available=True, hardening=self.hardening)

    async def get_info(self) -> Any:
        if self.info_error is not None:
            raise self.info_error
        return SimpleNamespace(status=SimpleNamespace(state=self.state))

    async def destroy(self) -> None:
        self.destroyed += 1


class _Service:
    """Stands in for ``Sandbox``: what ``create`` is asked, and what it answers in turn."""

    def __init__(self) -> None:
        self.sandboxes: list[_FakeSandbox] = []
        self.failures: list[Exception] = []

    async def create(self, image: str, **kwargs: Any) -> _FakeSandbox:
        if self.failures:
            raise self.failures.pop(0)
        sandbox = _FakeSandbox({"image": image, **kwargs})
        self.sandboxes.append(sandbox)
        return sandbox


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> _Service:
    _FakeSandbox.created = 0
    fake = _Service()
    monkeypatch.setattr(provider_module, "Sandbox", fake)
    return fake


def _sandbox(
    tmp_path: Path,
    name: str = "ws",
    *,
    clock: _Clock | None = None,
    provider: OpenSandboxProvider | None = None,
    **settings: Any,
) -> tuple[Any, SandboxSpec]:
    workspace = tmp_path / name
    workspace.mkdir()
    binding = SandboxBinding(run_id="run-7", owner_id="alice", fencing_epoch=5, egress="allowlist")
    spec = SandboxSpec(
        binding=binding,
        workspace=workspace.resolve(),
        layers=(DeclaredLayer(path=tmp_path / "skills", capability="skills"),),
    )
    provider = provider or OpenSandboxProvider(
        host_settings(egress_allow=("pypi.org",), **settings), clock=clock
    )
    return provider.open(spec), spec


async def _run(sandbox: Any, tmp_path: Path, name: str = "ws", **kwargs: Any) -> Any:
    return await sandbox.run(["echo"], env={"A": "1"}, cwd=tmp_path / name, **kwargs)


async def test_the_sandbox_is_created_on_the_first_process_and_shared_by_the_rest(
    service: _Service, tmp_path: Path
) -> None:
    sandbox, spec = _sandbox(tmp_path)
    assert service.sandboxes == []  # nothing is created until a process is asked for

    chunks: list[ProcessChunk] = []

    async def collect(chunk: ProcessChunk) -> None:
        chunks.append(chunk)

    first = await _run(sandbox, tmp_path, on_output=collect, timeout_seconds=9)
    await _run(sandbox, tmp_path)

    (created,) = service.sandboxes
    assert first.returncode == 0 and not first.timed_out
    assert chunks == [ProcessChunk("stdout", b"out\n"), ProcessChunk("stderr", b"err\n")]
    assert len(created.ran) == 2
    argv, opts = created.ran[0]
    assert argv == ["echo"]
    assert opts.envs == {"A": "1"} and opts.timeout == timedelta(seconds=9)
    assert opts.working_directory == str(spec.workspace)
    # It is the Run's: its identity is in the metadata, its egress is a policy, its mounts are the list.
    assert created.kwargs["metadata"] == {
        "dlightrag": "agent-run",
        "run_id": "run-7",
        "fencing_epoch": "5",
        "holder": "run",
    }
    assert created.kwargs["network_policy"].default_action == "deny"
    assert created.kwargs["timeout"] == timedelta(hours=1)
    assert created.kwargs["resource"] == {"cpu": "1", "memory": "2Gi"}
    assert [v.mount_path for v in created.kwargs["volumes"]][0] == str(spec.workspace)
    # On Docker its execd answers only to a token of its own, which the connection to it carries.
    token = created.kwargs["env"]["EXECD_ACCESS_TOKEN"]
    assert len(token) >= 32
    assert created.kwargs["env"]["EXECD_API_GRACE_SHUTDOWN"] == "10ms"
    assert created.kwargs["connection_config"].headers["X-EXECD-ACCESS-TOKEN"] == token


async def test_a_kubernetes_sandbox_is_given_no_token_because_the_server_issues_its_own(
    service: _Service, tmp_path: Path
) -> None:
    """A server that signs access (`[execd] auth_signing_key_file`) refuses a create that sets one."""
    sandbox, _ = _sandbox(tmp_path, runtime="kubernetes")

    await _run(sandbox, tmp_path)

    (created,) = service.sandboxes
    assert created.kwargs["env"] == {"EXECD_API_GRACE_SHUTDOWN": "10ms"}
    assert "X-EXECD-ACCESS-TOKEN" not in created.kwargs["connection_config"].headers


async def test_settling_the_run_kills_its_sandbox_once_and_a_never_used_sandbox_costs_nothing(
    service: _Service, tmp_path: Path
) -> None:
    unused, _ = _sandbox(tmp_path, "unused")
    await unused.aclose()
    assert service.sandboxes == []

    sandbox, _ = _sandbox(tmp_path)
    await _run(sandbox, tmp_path)
    await sandbox.aclose()
    await sandbox.aclose()

    assert [s.destroyed for s in service.sandboxes] == [1]
    with pytest.raises(RuntimeError, match="closed"):
        await _run(sandbox, tmp_path)


async def test_a_start_that_fails_once_is_tried_again_and_twice_defers_the_run(
    service: _Service, tmp_path: Path
) -> None:
    sandbox, _ = _sandbox(tmp_path)
    service.failures = [_START_FAILED]
    await _run(sandbox, tmp_path)
    assert len(service.sandboxes) == 1

    other, _ = _sandbox(tmp_path, "again")
    service.failures = [_START_FAILED, _START_FAILED]
    with pytest.raises(SandboxUnavailable):
        await _run(other, tmp_path, "again")


async def test_a_refusal_or_an_unreachable_service_is_told_apart(
    service: _Service, tmp_path: Path
) -> None:
    sandbox, _ = _sandbox(tmp_path)
    service.failures = [
        SandboxApiException("no", status_code=400, error=SandboxError("VOLUME::PVC_NOT_FOUND"))
    ]
    with pytest.raises(SandboxRefused):
        await _run(sandbox, tmp_path)
    service.failures = [SandboxConnectionException("cannot reach")]
    with pytest.raises(SandboxUnavailable):
        await _run(sandbox, tmp_path)


async def test_a_sandbox_is_renewed_once_half_spent_and_recreated_when_the_service_lost_it(
    service: _Service, tmp_path: Path
) -> None:
    clock = _Clock()
    sandbox, _ = _sandbox(tmp_path, clock=clock)
    await _run(sandbox, tmp_path)
    (first,) = service.sandboxes

    clock.now += 100  # well inside the first half
    await _run(sandbox, tmp_path)
    assert first.renewed == []

    clock.now += 1800  # past it
    await _run(sandbox, tmp_path)
    assert first.renewed == [timedelta(hours=1)]

    clock.now += 3600
    first.renew_errors = [_MISSING]  # expired meanwhile
    await _run(sandbox, tmp_path)
    assert len(service.sandboxes) == 2
    assert first.destroyed == 1  # let go of, and killed if the service still had it
    assert len(service.sandboxes[1].ran) == 1


async def test_a_sandbox_that_is_no_longer_running_is_killed_and_replaced_on_the_next_call(
    service: _Service, tmp_path: Path
) -> None:
    clock = _Clock()
    sandbox, _ = _sandbox(tmp_path, clock=clock)
    await _run(sandbox, tmp_path)
    (first,) = service.sandboxes

    clock.now += _TTL
    first.renew_errors = [_NOT_RUNNING]  # 1.3.1: the container was stopped from outside
    await _run(sandbox, tmp_path)

    assert len(service.sandboxes) == 2 and first.destroyed == 1


async def test_a_sandbox_whose_state_is_not_running_is_killed_not_only_let_go(
    service: _Service, tmp_path: Path
) -> None:
    sandbox, _ = _sandbox(tmp_path)
    await _run(sandbox, tmp_path)
    (first,) = service.sandboxes
    first.run_error = SandboxConnectionException("execd does not answer")
    first.state = "Failed"

    with pytest.raises(SandboxCommandError, match="restarted"):
        await _run(sandbox, tmp_path)

    assert first.destroyed == 1
    await _run(sandbox, tmp_path)
    assert len(service.sandboxes) == 2


class _LongCommands:
    """Commands that end when a test lets them: what a bash command with no timeout is."""

    def __init__(self, sandbox: _FakeSandbox) -> None:
        self.release = asyncio.Event()
        self.started = 0

        async def run(_argv: list[str], *, opts: Any, handlers: Any) -> Any:
            self.started += 1
            await handlers.on_init(SimpleNamespace(id=f"exec-{self.started}"))
            await self.release.wait()
            return SimpleNamespace(error=None, exit_code=0)

        sandbox.commands.run = run  # type: ignore[method-assign]


async def _with_long_commands(
    service: _Service, tmp_path: Path, clock: _Clock
) -> tuple[Any, _FakeSandbox, _LongCommands]:
    sandbox, _ = _sandbox(tmp_path, clock=clock)
    await _run(sandbox, tmp_path)  # creates the sandbox
    (created,) = service.sandboxes
    return sandbox, created, _LongCommands(created)


async def test_a_command_that_outlasts_the_ttl_keeps_its_sandbox_renewed_until_it_ends(
    service: _Service, tmp_path: Path
) -> None:
    clock = _Clock()
    sandbox, created, commands = await _with_long_commands(service, tmp_path, clock)
    command = asyncio.create_task(_run(sandbox, tmp_path))
    await clock.advance(0)
    assert created.renewed == []

    for _ in range(4):  # two TTLs, half a TTL at a time
        await clock.advance(_TTL / 2)
    assert len(created.renewed) == 4
    assert not command.done()

    commands.release.set()
    await command
    assert clock.sleeping == 0  # the last command to end ended the renewals
    await clock.advance(_TTL)
    assert len(created.renewed) == 4


async def test_overlapping_commands_share_one_renewing_task_that_ends_with_the_last(
    service: _Service, tmp_path: Path
) -> None:
    clock = _Clock()
    sandbox, created, commands = await _with_long_commands(service, tmp_path, clock)
    first = asyncio.create_task(_run(sandbox, tmp_path))
    second = asyncio.create_task(_run(sandbox, tmp_path))
    await clock.advance(0)
    assert commands.started == 2 and clock.sleeping == 1

    await clock.advance(_TTL / 2)
    await clock.advance(_TTL / 2)
    assert len(created.renewed) == 2  # one task's, not two's

    commands.release.set()
    await asyncio.gather(first, second)
    assert clock.sleeping == 0


async def test_closing_the_run_cancels_the_renewals_before_it_kills_the_sandbox(
    service: _Service, tmp_path: Path
) -> None:
    clock = _Clock()
    sandbox, created, commands = await _with_long_commands(service, tmp_path, clock)
    command = asyncio.create_task(_run(sandbox, tmp_path))
    await clock.advance(0)
    assert clock.sleeping == 1

    await sandbox.aclose()

    assert clock.sleeping == 0 and created.destroyed == 1
    await clock.advance(_TTL)
    assert created.renewed == []
    commands.release.set()
    await command


async def test_a_cancelled_command_stops_its_renewals(service: _Service, tmp_path: Path) -> None:
    clock = _Clock()
    sandbox, created, _ = await _with_long_commands(service, tmp_path, clock)
    command = asyncio.create_task(_run(sandbox, tmp_path))
    await clock.advance(0)
    assert clock.sleeping == 1

    command.cancel()
    with pytest.raises(asyncio.CancelledError):
        await command
    await clock.advance(0)

    assert clock.sleeping == 0 and created.commands.interrupted == ["exec-1"]


async def test_a_renewal_the_service_fails_is_tried_again_and_one_it_answers_gone_ends_quietly(
    service: _Service, tmp_path: Path
) -> None:
    clock = _Clock()
    sandbox, created, commands = await _with_long_commands(service, tmp_path, clock)
    command = asyncio.create_task(_run(sandbox, tmp_path))
    await clock.advance(0)

    created.renew_errors = [SandboxConnectionException("cannot reach")]
    await clock.advance(_TTL / 2)  # due: fails, and is tried again an eighth of a TTL later
    assert created.renewed == [] and clock.sleeping == 1
    await clock.advance(_TTL / 8)
    assert len(created.renewed) == 1

    created.renew_errors = [_MISSING, _MISSING]
    await clock.advance(
        _TTL / 2
    )  # the service no longer has it: the task ends, the command goes on
    assert clock.sleeping == 0 and not command.done()
    commands.release.set()
    assert (await command).returncode == 0

    await _run(
        sandbox, tmp_path
    )  # the next call finds it gone, as the renewal did, and replaces it
    assert len(service.sandboxes) == 2


async def test_the_first_sandbox_of_a_process_reports_whether_its_hardening_holds(
    service: _Service, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=provider_module.logger.name)
    provider = OpenSandboxProvider(host_settings())  # one process, one provider
    sandbox, _ = _sandbox(tmp_path, provider=provider)
    other, _ = _sandbox(tmp_path, "other", provider=provider)

    await _run(sandbox, tmp_path)
    await _run(other, tmp_path, "other")

    reports = [r for r in caplog.records if r.getMessage().startswith("Sandbox hardening")]
    assert [r.levelno for r in reports] == [logging.INFO]  # once, however many sandboxes
    assert reports[0].getMessage() == (
        "Sandbox hardening, as the image asks for it: init=pid1, "
        "cap_drop=degraded (execd lacks CAP_SETPCAP), seccomp=active, "
        "landlock=disabled (landlock not enabled)"
    )


async def test_a_process_whose_output_stream_broke_fails_that_call_and_is_never_retried(
    service: _Service, tmp_path: Path
) -> None:
    sandbox, _ = _sandbox(tmp_path)
    await _run(sandbox, tmp_path)
    (created,) = service.sandboxes
    created.run_error = SandboxInternalException(
        "cut", error=SandboxError("COMMAND_STREAM_INCOMPLETE")
    )

    with pytest.raises(SandboxCommandError, match="output ended"):
        await _run(sandbox, tmp_path)

    assert len(created.ran) == 2  # the run that failed was not run again


async def test_a_sandbox_that_is_gone_fails_the_call_and_the_next_call_creates_another(
    service: _Service, tmp_path: Path
) -> None:
    sandbox, _ = _sandbox(tmp_path)
    await _run(sandbox, tmp_path)
    (first,) = service.sandboxes
    first.run_error = SandboxConnectionException("execd does not answer")
    first.info_error = _MISSING

    with pytest.raises(SandboxCommandError, match="restarted"):
        await _run(sandbox, tmp_path)
    await _run(sandbox, tmp_path)

    assert len(service.sandboxes) == 2


async def test_a_service_that_does_not_answer_while_a_process_runs_defers_the_run(
    service: _Service, tmp_path: Path
) -> None:
    sandbox, _ = _sandbox(tmp_path)
    await _run(sandbox, tmp_path)
    (created,) = service.sandboxes
    created.run_error = SandboxConnectionException("cannot reach")
    created.info_error = SandboxConnectionException("cannot reach")

    with pytest.raises(SandboxUnavailable):
        await _run(sandbox, tmp_path)


async def test_a_timeout_the_sandbox_enforces_is_a_timed_out_process_and_a_cancel_interrupts_it(
    service: _Service, tmp_path: Path
) -> None:
    sandbox, _ = _sandbox(tmp_path)
    await _run(sandbox, tmp_path)
    (created,) = service.sandboxes
    created.error = SimpleNamespace(name="CommandTimeout")
    created.exit_code = -1

    timed_out = await _run(sandbox, tmp_path, timeout_seconds=1)
    assert timed_out.timed_out is True and timed_out.returncode == -9

    async def hang(_argv: list[str], *, opts: Any, handlers: Any) -> Any:
        await handlers.on_init(SimpleNamespace(id="exec-9"))
        await asyncio.sleep(60)

    created.commands.run = hang  # type: ignore[method-assign]
    task = asyncio.create_task(_run(sandbox, tmp_path))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert created.commands.interrupted == ["exec-9"]
