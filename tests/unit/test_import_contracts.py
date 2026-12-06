# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The import contracts that list modules by hand name every module they are about (ADR 0128).

import-linter and the wheel gate read a `forbidden` contract's `source_modules` as written, so a module added next to
the listed ones sits outside the contract until someone lists it, and nothing fails. These tests read the contracts
from `pyproject.toml` and compare them with the packages on disk: a new kernel module or a new Module's `tools`
module that a contract does not name fails here.
"""

import pkgutil
import tomllib
from pathlib import Path

import dlightrag.agent_modules
import dlightrag.engine.agent

_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"
_KERNEL_CONTRACT = "agent-kernel-below-the-run-layer"
_TOOLS_CONTRACT = "tools-below-agent"
_MODULES_ROOT = "dlightrag.agent_modules."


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


def test_the_tools_contract_names_the_tools_module_of_every_agent_module() -> None:
    root = Path(dlightrag.agent_modules.__path__[0])
    tools = {
        f"{_MODULES_ROOT}{package.name}.tools"
        for package in pkgutil.iter_modules([str(root)])
        if package.ispkg
        and any(
            module.name == "tools" for module in pkgutil.iter_modules([str(root / package.name)])
        )
    }
    assert tools, "no Module has a tools module: the discovery found nothing"

    listed = {
        module for module in _source_modules(_TOOLS_CONTRACT) if module.startswith(_MODULES_ROOT)
    }

    assert listed == tools
