# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for answer prompt composition."""

from pathlib import Path

from dlightrag.application.answer.prompts.agent import agent_control_prompt
from tests.support.modules import prompt_of
from tests.support.tool_shapes import ToolShape


def test_answer_system_prompt_omits_forbidden_clauses() -> None:
    """Prompt must NOT ask LLM to generate ### References (code-built) or JSON output."""
    prompt = agent_control_prompt(())

    assert "### References" not in prompt
    assert '"answer"' not in prompt
    assert '"references"' not in prompt


def test_the_system_prompt_says_where_the_date_is_and_names_no_tool_for_it(tmp_path: Path) -> None:
    """The date and time ride in the request, after the conversation; a Run with no shell is
    pointed at no clock it cannot read, and one with a shell is told it can read the time now."""
    without_a_shell = prompt_of(ToolShape(), tmp_path)
    with_a_shell = prompt_of(ToolShape(environment=True), tmp_path)

    for prompt in (without_a_shell, with_a_shell):
        assert "current date and time are stated in `<run_context>` on your request" in prompt
        assert "UTC" not in prompt
    assert "date -u" not in without_a_shell and "bash" not in without_a_shell
    assert with_a_shell.count("`date -u` in the shell reads them now") == 1
