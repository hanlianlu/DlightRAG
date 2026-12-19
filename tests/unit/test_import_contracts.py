# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The import contracts that list modules by hand name every module they are about (ADR 0128).

import-linter and the wheel gate read a `forbidden` contract's `source_modules` as written, so a module added next to
the listed ones sits outside the contract until someone lists it, and nothing fails. These tests read the contracts
from `pyproject.toml` and compare them with the packages on disk: a new kernel module or a new Module file that
declares tools, which a contract does not name, fails here.
"""

import ast
import pkgutil
import tomllib
from pathlib import Path

import dlightrag.agent_modules
import dlightrag.engine.agent

_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"
_KERNEL_CONTRACT = "agent-kernel-below-the-run-layer"
_TOOLS_CONTRACT = "tools-below-agent"
_MODULES_ROOT = "dlightrag.agent_modules."
_DECLARATION = "ToolDeclaration"


def _source_modules(contract_id: str) -> set[str]:
    config = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    (contract,) = (
        contract
        for contract in config["tool"]["importlinter"]["contracts"]
        if contract["id"] == contract_id
    )
    assert contract["type"] == "forbidden", contract_id
    return set(contract["source_modules"])


def test_the_kernel_contract_names_every_engine_agent_module_but_run() -> None:
    kernel = {
        f"{dlightrag.engine.agent.__name__}.{module.name}"
        for module in pkgutil.iter_modules(dlightrag.engine.agent.__path__)
        if module.name != "run"
    }

    assert _source_modules(_KERNEL_CONTRACT) == kernel


def _declares_tools(path: Path) -> bool:
    "Whether the file builds a ``ToolDeclaration``, whatever it is named."
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return any(
        isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == _DECLARATION)
            or (isinstance(node.func, ast.Attribute) and node.func.attr == _DECLARATION)
        )
        for node in ast.walk(tree)
    )


def _tool_files(root: Path) -> set[str]:
    """Every Module file that declares tools: a ``tools`` module, or any file that builds a ``ToolDeclaration``."""
    files: set[str] = set()
    for package in pkgutil.iter_modules([str(root)]):
        if not package.ispkg:
            continue
        for path in (root / package.name).glob("*.py"):
            if path.stem == "__init__":
                continue
            if path.stem == "tools" or _declares_tools(path):
                files.add(f"{_MODULES_ROOT}{package.name}.{path.stem}")
    return files


def test_the_tools_contract_names_every_agent_module_file_that_declares_tools() -> None:
    tools = _tool_files(Path(dlightrag.agent_modules.__path__[0]))
    assert tools, "no Module declares tools: the discovery found nothing"

    listed = {
        module for module in _source_modules(_TOOLS_CONTRACT) if module.startswith(_MODULES_ROOT)
    }

    assert listed == tools
