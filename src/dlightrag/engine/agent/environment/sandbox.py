# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The process sandbox port: where an Agent's processes run, and what they are given.

File operations stay in the application, on the Agentspace volume. Only process execution
crosses this port: a Run's processes (`bash`, Skill scripts, the ``rg`` and ``fd`` children of
the search tools) run in one sandbox per Run, built from the declared layers and the Run's
pinned egress profile, and killed when the Run settles (ADR 0122). The engine names no
sandbox product; an adapter implements the port.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from dlightrag.engine.agent.environment.layers import DeclaredLayer
from dlightrag.engine.dependencies import TransientDependencyError

#: How far a Run's processes may reach out. Both profiles always deny the non-public ranges; the
#: profile only decides what the rest of the network is: ``open`` allows it (the single operator's
#: default), ``allowlist`` denies it except the operator's domains (SaaS).
type EgressProfile = Literal["open", "allowlist"]

#: Where acceptance pins the profile in the Run's input (ADR 0042), so a recovered attempt opens its
#: sandbox with the egress the Run was accepted with whatever the policy has become since.
EGRESS_PROFILE_PIN = "sandbox_egress"


def pinned_egress(prepared_input: Mapping[str, object]) -> EgressProfile:
    """The profile a Run was accepted with. Only an ``open`` pin is open: a Run with no pin, or one
    no profile names, gets ``allowlist``, because a pin that cannot be read must not widen what a
    Run may reach."""
    return "open" if prepared_input.get(EGRESS_PROFILE_PIN) == "open" else "allowlist"


@dataclass(frozen=True, slots=True)
class ProcessChunk:
    """One ordered stdout or stderr byte chunk from a child process."""

    stream: Literal["stdout", "stderr"]
    data: bytes


type ProcessOutputSink = Callable[[ProcessChunk], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class CompletedProcess:
    """One child-process terminal status; output is delivered incrementally."""

    returncode: int
    timed_out: bool = False


#: What holds a sandbox: a Run, whose claim the sweeper checks, or a check, a command a Schedule runs
#: with no Run behind it, which ends its own sandbox and has the service's TTL for the case it never
#: got to.
type SandboxHolder = Literal["run", "check"]


@dataclass(frozen=True, slots=True)
class SandboxBinding:
    """Who a sandbox belongs to: the Run, the claim that holds it, and the egress it was accepted with.

    The sweeper kills a sandbox whose Run no longer holds a live lease at this epoch, so the
    epoch is part of the sandbox's identity and not only its metadata. A check's sandbox names
    itself in ``run_id`` and holds no lease: the sweeper leaves it to its holder.
    """

    run_id: str
    owner_id: str
    fencing_epoch: int
    egress: EgressProfile
    holder: SandboxHolder = "run"


@dataclass(frozen=True, slots=True)
class SandboxSpec:
    """What one Run's sandbox sees: its Agentspace read-write, each declared layer read-only."""

    binding: SandboxBinding
    workspace: Path
    layers: tuple[DeclaredLayer, ...]


class SandboxUnavailable(TransientDependencyError):
    """The sandbox service did not answer, so the Run defers as a dependency outage.

    A process call is not replayable, so the deferral comes with the usual recovery: the next
    attempt settles an interrupted call ``outcome_unknown`` and starts a fresh sandbox.
    """

    def __init__(self) -> None:
        super().__init__("agent_sandbox", "The Agent sandbox service is temporarily unavailable")


class SandboxCommandError(RuntimeError):
    """One process call failed in transit; the model reads it as that call's failure.

    The command is never retried, because a process call is not replayable: the Agent decides.
    """


class SandboxRefused(RuntimeError):
    """The sandbox service refused this deployment's request: configuration, not an outage.

    The text is fixed, because the Agent is not told how its environment is built; the cause is
    logged where the operator reads it.
    """

    def __init__(self) -> None:
        super().__init__("the execution environment could not be started")


class ProcessSandbox(Protocol):
    """One Run's sandbox: created on the first process, shared by the Run's Agent Sessions."""

    async def run(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
        timeout_seconds: float | None = None,
        on_output: ProcessOutputSink | None = None,
    ) -> CompletedProcess: ...

    async def aclose(self) -> bool:
        """Kill the sandbox, if one was created. Idempotent; the Run settles after it.

        ``True`` when none is left: there never was one, or the service has it gone. ``False`` when
        a kill was not confirmed, which a Run only logs and a check, whose process could still be
        changing its files, does not forgive.
        """
        ...


class SandboxProvider(Protocol):
    """The deployment's sandbox service, from which each Run opens its own sandbox."""

    @property
    def state(self) -> str:
        """What confines the Agent's processes, as `/health` and a Run's trace report it."""
        ...

    def open(self, spec: SandboxSpec) -> ProcessSandbox:
        """Return the Run's sandbox. Nothing is created until its first process."""
        ...

    async def aclose(self) -> None: ...


#: Container-local cache root outside the Agentspace volume, so package-manager caches
#: (such as ``uv`` ephemeral environments, wheel caches, and XDG/pip/npm caches) never
#: drop symlinks or cache churn inside the workspace integrity and quota boundary.
_SANDBOX_CACHE_ROOT = "/tmp/dlightrag-cache"  # noqa: S108 - isolated per-Run sandbox container /tmp outside Agentspace


def process_environment(*, home: Path, tmp: Path) -> dict[str, str]:
    """The environment every Agent process is given, beyond what its sandbox image sets.

    A sandbox starts from the image's own variables (``PATH`` and the interpreter's), so nothing
    of the application's environment can reach it and no deny-list is needed. What is added here
    is only what a process needs to behave the same on every call: a writable ``HOME`` and
    temporary directory inside the Agentspace, container-local cache roots outside the
    Agentspace integrity scan (with ``UV_LINK_MODE=copy`` so ``uv`` never plants symlinks in the
    workspace), and fixed locale, time zone and prompts.
    """
    return {
        "HOME": str(home),
        "TMPDIR": str(tmp),
        "TEMP": str(tmp),
        "TMP": str(tmp),
        "XDG_CACHE_HOME": f"{_SANDBOX_CACHE_ROOT}/xdg",
        "UV_CACHE_DIR": f"{_SANDBOX_CACHE_ROOT}/uv",
        "UV_LINK_MODE": "copy",
        "UV_PYTHON_INSTALL_DIR": f"{_SANDBOX_CACHE_ROOT}/uv-python",
        "UV_TOOL_DIR": f"{_SANDBOX_CACHE_ROOT}/uv-tools",
        "PIP_CACHE_DIR": f"{_SANDBOX_CACHE_ROOT}/pip",
        "NPM_CONFIG_CACHE": f"{_SANDBOX_CACHE_ROOT}/npm",
        "PYTHONPYCACHEPREFIX": f"{_SANDBOX_CACHE_ROOT}/pycache",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
        "TERM": "dumb",
        "NO_COLOR": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


__all__ = [
    "EGRESS_PROFILE_PIN",
    "CompletedProcess",
    "EgressProfile",
    "ProcessChunk",
    "ProcessOutputSink",
    "ProcessSandbox",
    "SandboxBinding",
    "SandboxCommandError",
    "SandboxHolder",
    "SandboxProvider",
    "SandboxRefused",
    "SandboxSpec",
    "SandboxUnavailable",
    "pinned_egress",
    "process_environment",
]
