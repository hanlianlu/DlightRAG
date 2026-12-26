# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Sandbox process environment keeps package caches out of the workspace integrity scan."""

from __future__ import annotations

from pathlib import Path

from dlightrag.engine.agent.environment.access import AccessScheduler
from dlightrag.engine.agent.environment.sandbox import process_environment
from dlightrag.engine.agent.tools.files import BashArgs, bash_tool
from tests.support.host_sandbox import HostEnvironment
from tests.support.tool_helpers import tool_runtime


def test_process_environment_places_uv_and_xdg_caches_outside_workspace(tmp_path: Path) -> None:
    workspace = (tmp_path / "workspace").resolve()
    home = workspace / "tmp" / "home"
    tmp = workspace / "tmp"

    env = process_environment(home=home, tmp=tmp)

    assert env["HOME"] == str(home)
    assert env["TMPDIR"] == str(tmp)
    assert env["TEMP"] == str(tmp)
    assert env["TMP"] == str(tmp)
    assert env["UV_LINK_MODE"] == "copy"

    for key in (
        "UV_CACHE_DIR",
        "XDG_CACHE_HOME",
        "PIP_CACHE_DIR",
        "NPM_CONFIG_CACHE",
        "PYTHONPYCACHEPREFIX",
        "UV_PYTHON_INSTALL_DIR",
        "UV_TOOL_DIR",
    ):
        value = Path(env[key])
        assert value.is_absolute(), f"{key} must be absolute: {value}"
        assert not value.is_relative_to(workspace), f"{key} must sit outside workspace: {value}"


async def test_bash_receives_external_cache_dirs_without_workspace_integrity_violations(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env = HostEnvironment(workspace)
    tool = bash_tool(env, AccessScheduler())

    result = await tool.execute(
        BashArgs(command='printf "%s|%s|%s" "$UV_CACHE_DIR" "$XDG_CACHE_HOME" "$UV_LINK_MODE"'),
        tool_runtime(),
    )

    assert result.is_error is False, result.text_content
    first_line = result.text_content.splitlines()[0]
    uv_cache, xdg_cache, link_mode = first_line.split("|")
    assert link_mode == "copy"
    assert not Path(uv_cache).is_relative_to(env.root)
    assert not Path(xdg_cache).is_relative_to(env.root)
    assert env.integrity_violations == ()
