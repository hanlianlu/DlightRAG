# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Run's processes in a real OpenSandbox server (ADR 0122, slice 1).

Skipped unless an OpenSandbox server is named. The server must run the ``docker`` runtime with
``dns+nft`` egress, and its ``[storage] allowed_host_paths`` must allow the directory named by
``OPENSANDBOX_TEST_HOST_ROOT``, which the Docker daemon must be able to bind (a path
Docker Desktop shares). The sandbox image defaults to ``dlightrag:local``, the application's own.

    OPENSANDBOX_TEST_URL=http://127.0.0.1:8090
    OPENSANDBOX_TEST_API_KEY=...
    OPENSANDBOX_TEST_HOST_ROOT=/Users/me/opensandbox-test
    OPENSANDBOX_TEST_IMAGE=dlightrag:local   (optional)

(The suite hides every ``DLIGHTRAG_*`` variable, which is why these are not named that way.)

Its sandboxes carry a role of their own, not the application's ``agent-run``, so the sweeper of an
application running against the same server does not list them and kill them as orphans.

The tests use the ``host`` backend, which binds each tree at its own path, as a natively running
application does. The named-volume backend differs only in how a mount is described, which the
unit tests pin.
"""

from __future__ import annotations

import os
import shlex
import shutil
import sys
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from opensandbox.models.sandboxes import SandboxFilter

from dlightrag.adapters.opensandbox import (
    OpenSandboxProvider,
    SandboxSweeper,
)
from dlightrag.engine.agent.environment.execution import (
    ExecutionEnvironment,
    SandboxExecutionAdapter,
)
from dlightrag.engine.agent.environment.layers import DeclaredLayer, DeclaredLayers
from dlightrag.engine.agent.environment.sandbox import (
    ProcessChunk,
    SandboxBinding,
    process_environment,
)
from tests.support.sandbox_settings import host_settings

_URL = os.environ.get("OPENSANDBOX_TEST_URL")
_API_KEY = os.environ.get("OPENSANDBOX_TEST_API_KEY")
_HOST_ROOT = os.environ.get("OPENSANDBOX_TEST_HOST_ROOT")
_IMAGE = os.environ.get("OPENSANDBOX_TEST_IMAGE", "dlightrag:local")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (_URL and _HOST_ROOT),
        reason="no OpenSandbox server named (OPENSANDBOX_TEST_URL / _HOST_ROOT)",
    ),
]

_DATA_ENV = "SHARED_DATA_DIR"
_ROLE = "integration-test"


class _World:
    """The trees a Run's sandbox is built from, under one directory the Docker daemon can bind."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.corpus = root / "corpus"
        self.data = root / "data"
        self.skills = root / "skills"
        self.workspace = root / "agentspaces" / "run" / "epochs" / "1" / "workspace"
        for tree in (self.corpus, self.data, self.skills, self.workspace):
            tree.mkdir(parents=True)
            tree.chmod(0o777)
        (self.corpus / "secret.txt").write_text("the corpus")
        (self.data / "manifest.json").write_text("{}")
        for tree in (self.corpus, self.data, self.skills):
            tree.chmod(0o755)
        self.provider = OpenSandboxProvider(
            host_settings(
                url=str(_URL).rstrip("/"),
                api_key=_API_KEY,
                image=_IMAGE,
                backend="host",
                egress_allow=("pypi.org",),
                role=_ROLE,
            )
        )
        self.adapter = SandboxExecutionAdapter(
            DeclaredLayers(
                forbidden=(self.corpus,),
                declared=(
                    DeclaredLayer(path=self.skills, capability="skills"),
                    DeclaredLayer(
                        path=self.data,
                        capability="data",
                        environment=((_DATA_ENV, str(self.data)),),
                    ),
                ),
            ),
            self.provider,
        )

    def environment(self, *, run_id: str | None = None, epoch: int = 1) -> ExecutionEnvironment:
        binding = SandboxBinding(
            run_id=run_id or f"it-{uuid.uuid4()}",
            owner_id="owner",
            fencing_epoch=epoch,
            egress="open",
        )
        return self.adapter.create(self.workspace, binding)


@pytest.fixture
async def world(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_World]:
    root = Path(str(_HOST_ROOT)) / f"it-{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True)
    world = _World(root.resolve())
    # What the application's process holds, none of which may reach a sandbox.
    monkeypatch.setenv("DLIGHTRAG_TEST_SECRET", "app-secret-value")
    try:
        yield world
    finally:
        await world.adapter.aclose()
        shutil.rmtree(root, ignore_errors=True)


async def _sh(environment: ExecutionEnvironment, script: str, **kwargs: object) -> tuple[int, str]:
    home, tmp = environment.prepare_process_directories()
    out: list[str] = []

    async def collect(chunk: ProcessChunk) -> None:
        out.append(chunk.data.decode())

    completed = await environment.run(
        ["/bin/bash", "--noprofile", "--norc", "-c", script],
        env=process_environment(home=home, tmp=tmp),
        on_output=collect,
        **kwargs,  # type: ignore[arg-type]
    )
    return completed.returncode, "".join(out)


async def test_the_sandbox_sees_the_workspace_and_the_declared_layers_and_nothing_else(
    world: _World,
) -> None:
    environment = world.environment()

    code, out = await _sh(environment, f"pwd; echo from-sandbox > note.txt; ls {world.data}")
    assert code == 0, out
    assert out.splitlines()[0] == str(world.workspace)
    assert "manifest.json" in out
    # A file the Agent wrote is the application's to read, at the path the application uses.
    assert (world.workspace / "note.txt").read_text() == "from-sandbox\n"

    # The corpus working directory and the project tree are not in the sandbox at all.
    for tree in (world.corpus, Path.cwd()):
        code, out = await _sh(environment, f"test -e {tree}; echo exists=$?")
        assert "exists=1" in out, f"{tree} is visible: {out}"
    assert (world.corpus / "secret.txt").exists()


async def test_a_data_layer_is_read_only_and_names_itself(world: _World) -> None:
    environment = world.environment()

    code, out = await _sh(
        environment,
        f'cat "${_DATA_ENV}/manifest.json"; echo x > "${_DATA_ENV}/planted.json"; echo write=$?',
    )

    assert "{}" in out
    assert "write=0" not in out and "Read-only file system" in out
    assert not (world.data / "planted.json").exists()
    code, out = await _sh(environment, f'echo "${_DATA_ENV}"')
    assert out.strip() == str(world.data)


async def test_grep_and_find_run_the_images_rg_and_fd_in_the_sandbox(world: _World) -> None:
    """The search tools name no path: they run what the image's PATH finds, over the mounted Agentspace."""
    from dlightrag.engine.agent.environment.access import AccessScheduler
    from dlightrag.engine.agent.tools.files import FindArgs, GrepArgs, find_tool, grep_tool
    from tests.support.tool_helpers import tool_runtime

    environment = world.environment()
    (world.workspace / "notes").mkdir()
    (world.workspace / "notes" / "a.txt").write_text("a needle in a haystack\n")
    scheduler = AccessScheduler()

    grep = await grep_tool(environment, scheduler).execute(
        GrepArgs(pattern="needle"), tool_runtime(tool_name="grep")
    )
    find = await find_tool(environment, scheduler).execute(
        FindArgs(pattern="*.txt"), tool_runtime(tool_name="find")
    )

    assert grep.is_error is False and "notes/a.txt:1:a needle in a haystack" in grep.text_content
    assert find.is_error is False and find.text_content == "notes/a.txt"


async def test_the_applications_environment_never_reaches_the_sandbox(world: _World) -> None:
    environment = world.environment()

    code, out = await _sh(environment, "env")

    assert code == 0
    assert "app-secret-value" not in out
    assert "DLIGHTRAG_" not in out
    assert str(_API_KEY or "no-key") not in out


async def test_a_built_in_skill_script_runs_in_the_image_and_writes_the_workspace(
    world: _World,
) -> None:
    """The charts Skill's renderer: node, resvg and the fonts of the application's own image."""
    environment = world.environment()
    option = '{"xAxis":{"type":"category","data":["a","b"]},"yAxis":{},"series":[{"type":"bar","data":[1,2]}]}'

    code, out = await _sh(environment, f"printf '%s' '{option}' | echarts-render - chart.png")

    assert code == 0, out
    assert (world.workspace / "chart.png").read_bytes().startswith(b"\x89PNG")


async def test_a_non_public_destination_is_refused_and_the_fallback_does_not_exist(
    world: _World,
) -> None:
    environment = world.environment()
    probe = (
        "import socket, sys\n"
        "for host, port in (('169.254.169.254', 80), ('10.0.0.1', 80), "
        "('host.docker.internal', int(sys.argv[1]))):\n"
        "    s = socket.socket(); s.settimeout(3)\n"
        "    try:\n"
        "        s.connect((host, port)); print(host, 'CONNECTED')\n"
        "    except OSError as e:\n"
        "        print(host, 'REFUSED', type(e).__name__)\n"
        "    finally:\n"
        "        s.close()\n"
    )
    server_port = str(_URL).rsplit(":", 1)[-1].strip("/")

    code, out = await _sh(environment, f"python -c {_quote(probe)} {server_port}")

    assert code == 0, out
    assert "CONNECTED" not in out
    assert out.count("REFUSED") == 3


async def test_output_streams_in_order_and_exit_codes_and_timeouts_are_reported(
    world: _World,
) -> None:
    environment = world.environment()

    code, out = await _sh(environment, "echo one; echo two >&2; exit 7")
    assert code == 7
    assert sorted(out.split()) == ["one", "two"]

    home, tmp = environment.prepare_process_directories()
    completed = await environment.run(
        ["sleep", "30"], env=process_environment(home=home, tmp=tmp), timeout_seconds=2
    )
    assert completed.timed_out is True

    # Not in the application's PATH, so it proves the process ran in the image, not beside the app.
    code, out = await _sh(environment, "command -v rg fd")
    assert code == 0 and "rg" in out and "fd" in out
    assert str(Path(sys.executable)) not in out


async def test_the_sandbox_dies_with_the_run_and_the_sweeper_kills_one_nothing_holds(
    world: _World,
) -> None:
    async with await world.provider.manager() as manager:

        async def mine(run_id: str) -> list[str]:
            listed = await manager.list_sandbox_infos(
                SandboxFilter(metadata={"run_id": run_id}, states=["Pending", "Running"])
            )
            return [info.id for info in listed.sandbox_infos]

        settled = f"it-{uuid.uuid4()}"
        environment = world.environment(run_id=settled)
        await _sh(environment, "true")
        assert len(await mine(settled)) == 1
        await environment.aclose()
        assert await mine(settled) == []

        abandoned = f"it-{uuid.uuid4()}"
        orphan = world.environment(run_id=abandoned)
        await _sh(orphan, "true")

        async def holds(run_id: str, _epoch: int) -> bool:
            return run_id != abandoned

        assert await SandboxSweeper(world.provider, holds).sweep_once() >= 1
        assert await mine(abandoned) == []


def _quote(script: str) -> str:
    return shlex.quote(script)
