# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The shell runs the command it is given, and a read past EOF says where the file ends."""

from pathlib import Path

import pytest

from dlightrag.engine.agent.environment.access import (
    AccessScheduler,
)
from dlightrag.engine.agent.tools import files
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
@pytest.mark.parametrize(
    "command",
    [
        "grep absent /dev/null",
        "printf 'a\\n' | grep -q b",
        "printf a > x; printf b > y; diff x y",
        "test -f missing",
        "true\n[ -d missing ]",
    ],
)
async def test_bash_reads_a_status_of_one_as_the_last_programs_answer(
    tmp_path: Path, command: str
) -> None:
    env, scheduler = _env(tmp_path / "workspace")

    result = await bash_tool(env, scheduler).execute(BashArgs(command=command), tool_runtime())

    assert result.is_error is False, result.text_content
    assert "exit 1" in result.text_content


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["false", "cd . && grep absent /dev/null", "grep a missing"])
async def test_bash_still_reports_a_failure(tmp_path: Path, command: str) -> None:
    env, scheduler = _env(tmp_path / "workspace")

    result = await bash_tool(env, scheduler).execute(BashArgs(command=command), tool_runtime())

    assert result.is_error is True, result.text_content


@pytest.mark.parametrize(
    ("script", "answer"),
    [
        ("egrep a f", True),
        ("fgrep a f", True),
        ("rg -n 'a|b' src", True),
        ("cmp a b;", True),
        ("LC_ALL=C grep a f 2>&1\n", True),
        ("grep a f 2>/dev/null | sort | grep b", True),
        ("cd x && ls\ngrep a f", True),
        ("# look for it\ngrep '#define' a#b.c  # here\n", True),
        ("grep -r a \\\n  src", True),
        ("grep -c '|' table.md; echo ===; grep ';' f", True),
        ("cat > f <<EOF\nx\nEOF\ngrep a f", True),
        ("cat f |\n  grep a", True),
        # another command may have ended the script
        ("make && cat log | grep error", False),
        ("make && cat log || grep error log", False),
        ("make || grep error log", False),
        ("make &&\ngrep error log", False),
        ("cd x || { exit 1; }; grep a f", False),
        ("python3 -c 'raise SystemExit(1)' `echo a | grep a`", False),
        ("diff <(sort a | uniq) <(sort b)", False),
        ("grep a f && echo found", False),
        ("make && test -f out", False),
        ("test -f x & false", False),
        ("grep a f; false", False),
        ("echo a#b; false", False),
        ("git grep a", False),
        ("./test", False),
        ("(cd x; grep a f)", False),
        ("x=$(false; test -f a)", False),
        ("if true; then grep a f; fi", False),
        ("set -e\ncd x\ngrep a f", False),
        ("cd x || exit 1; grep a f", False),
        ("grep 'open f", False),
        ("grep '(' f; false", False),
        ("", False),
    ],
)
def test_the_status_of_a_script_is_read_from_its_last_simple_command(
    script: str, answer: bool
) -> None:
    assert files._exit_one_is_an_answer(script) is answer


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
