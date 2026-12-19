# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The shell runs the command it is given, and a read past EOF says where the file ends."""

from pathlib import Path

import pytest

from dlightrag.engine.agent.environment.access import (
    AccessScheduler,
)
from dlightrag.engine.agent.tools.files import BashArgs, ReadArgs, bash_tool, read_tool
from tests.support.host_sandbox import HostEnvironment
from tests.support.tool_helpers import tool_runtime


def _env(root: Path) -> tuple[HostEnvironment, AccessScheduler]:
    root.mkdir()
    return HostEnvironment(root), AccessScheduler()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        "cd {elsewhere} && printf ok > made.txt",
        "TARGET={elsewhere}; cd $TARGET && printf ok > made.txt",
    ],
)
async def test_bash_does_not_judge_a_cd_by_its_text(tmp_path: Path, command: str) -> None:
    """The sandbox decides what a command can reach: a `cd` to an absolute path, or one through a
    variable, is run, and a refusal never taught the model to prefix its commands with `pwd`."""
    env, scheduler = _env(tmp_path / "workspace")
    elsewhere = tmp_path / "read-only-layer"
    elsewhere.mkdir()

    result = await bash_tool(env, scheduler).execute(
        BashArgs(command=command.format(elsewhere=elsewhere)), tool_runtime()
    )

    assert result.is_error is False, result.text_content
    assert (elsewhere / "made.txt").read_text(encoding="utf-8") == "ok"


@pytest.mark.asyncio
async def test_bash_starts_every_call_in_the_workspace_root(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path / "workspace")
    (env.root / "scripts").mkdir()
    tool = bash_tool(env, scheduler)

    await tool.execute(BashArgs(command="cd scripts"), tool_runtime())
    result = await tool.execute(BashArgs(command="pwd"), tool_runtime())

    assert str(env.root) in result.text_content
    assert "scripts" not in result.text_content


@pytest.mark.asyncio
async def test_read_past_eof_returns_a_notice_with_the_line_count(tmp_path: Path) -> None:
    env, scheduler = _env(tmp_path / "workspace")
    (env.root / "note.txt").write_text("one\ntwo\n", encoding="utf-8")

    result = await read_tool(env, scheduler).execute(
        ReadArgs(path="note.txt", offset=10), tool_runtime()
    )

    assert result.is_error is False
    assert "past the end" in result.text_content
    assert "2 lines" in result.text_content
    assert result.text_content != ""
