# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Standalone independence, doc/runtime parity, and direct dependency contracts for chart-render
and the non-vertical built-in Skills."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path

from tests.support.source_tree import REPO_ROOT, source_text, syntax_tree

_CHART_RENDER = REPO_ROOT / "chart-render"
_CHART_SCRIPTS = ("echarts_render.py", "html_report.py")
#: Workspace Python packages explicitly promised to Runs by charts, interactive-html, and
#: office-documents Skills; each must be a direct dependency in pyproject.toml, never transitive.
_PROMISED_WORKSPACE_PACKAGES = ("fpdf2", "openpyxl", "pandas", "python-docx", "python-pptx")


def test_chart_render_scripts_import_standalone_without_dlightrag() -> None:
    """The container copies chart-render/ to /usr/local/lib/echarts-render/ without dlightrag."""
    for name in _CHART_SCRIPTS:
        module = Path(name).stem
        code = (
            "import importlib, sys; "
            f"sys.path.insert(0, {str(_CHART_RENDER)!r}); "
            "assert 'dlightrag' not in sys.modules; "
            f"importlib.import_module({module!r}); "
            "assert 'dlightrag' not in sys.modules"
        )
        completed = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, (
            f"chart-render/{name} failed standalone `python -I` import:\n"
            f"stdout: {completed.stdout}\nstderr: {completed.stderr}"
        )


def test_chart_render_scripts_contain_no_assert_statements() -> None:
    """`-O` strips `assert`; CLI scripts must use explicit validation and errors instead."""
    offenders = [
        f"chart-render/{name}:{node.lineno}"
        for name in _CHART_SCRIPTS
        for node in ast.walk(syntax_tree(_CHART_RENDER / name))
        if isinstance(node, ast.Assert)
    ]
    assert not offenders, f"Unexpected `assert` in standalone chart-render script(s): {offenders}"


def test_interactive_html_fragment_doc_matches_runtime_rail_breakpoint() -> None:
    runtime_js = source_text(_CHART_RENDER / "report/runtime.js")
    fragment_md = source_text(
        REPO_ROOT
        / "src/dlightrag/engine/agent/builtin_skills/interactive-html/references/fragment.md"
    )
    runtime_match = re.search(
        r"RAIL_QUERY\s*=\s*['\"]\(min-width:\s*([0-9]+rem)\)['\"]", runtime_js
    )
    assert runtime_match is not None, (
        "RAIL_QUERY breakpoint not found in chart-render/report/runtime.js"
    )
    breakpoint = runtime_match.group(1)

    assert breakpoint in fragment_md, (
        f"interactive-html/references/fragment.md does not match runtime.js RAIL_QUERY ({breakpoint})"
    )


def test_pyproject_explicitly_declares_workspace_packages_promised_by_skills() -> None:
    config = tomllib.loads(source_text(REPO_ROOT / "pyproject.toml"))
    declared = {
        re.split(r"[<>=!~;\[\s]", dep, maxsplit=1)[0].strip().lower()
        for dep in config["project"]["dependencies"]
    }
    missing = [pkg for pkg in _PROMISED_WORKSPACE_PACKAGES if pkg not in declared]
    assert not missing, (
        f"Workspace package(s) promised by built-in Skills are not direct dependencies in "
        f"pyproject.toml: {missing}"
    )
