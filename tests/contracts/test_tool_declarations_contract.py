# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Shift-Left contracts on every built-in ToolDeclaration and persistent user-visible write tool.

1. Every built-in tool's Pydantic input model forbids unknown arguments (`extra="forbid"`,
   `additionalProperties: false`) so typos or renamed parameters fail fast instead of being silently
   dropped.
2. Known read-only tools declare `read_only=True` so parallel read batches are never serialized.
3. Every user-visible persistent tool write surface enforces ADR 0046 `refuse_reproduction`.
4. `artifacts/tools.py` derives HTML classification from `artifacts/publication.py` rather than
   duplicating a partial `{".html", ".htm"}` suffix set.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import cast

from dlightrag.agent_modules.human_wait.tools import ask_user_declaration
from dlightrag.engine.agent.run.tool_loading import load_tools_declaration
from dlightrag.engine.agent.tools.contracts import ToolDeclaration
from tests.support.modules import declared
from tests.support.source_tree import REPO_ROOT, syntax_tree
from tests.support.tool_shapes import EVERYTHING, SHAPES

#: Read-only tools whose parallel execution must stay unlocked.
_REQUIRED_READ_ONLY = {
    "get_goal",
    "list_schedules",
    "load_tools",
    "memory_lookup",
    "read_resource",
    "view",
    "read_corpus_passage",
    "mcp_list_resources",
    "mcp_list_resource_templates",
    "mcp_read_resource",
}

#: User-visible persistent tool surfaces that must call ADR 0046 `refuse_reproduction`.
_PROTECTED_TEXT_WRITE_SURFACES = (
    "src/dlightrag/agent_modules/artifacts/publication.py",
    "src/dlightrag/agent_modules/conversations/messages.py",
    "src/dlightrag/agent_modules/human_wait/tools.py",
    "src/dlightrag/agent_modules/profile_memory/tools.py",
    "src/dlightrag/agent_modules/schedules/flag.py",
    "src/dlightrag/agent_modules/schedules/own.py",
    "src/dlightrag/agent_modules/schedules/tools.py",
)


def _all_builtin_declarations(tmp_path: Path) -> dict[str, ToolDeclaration]:
    found: dict[str, ToolDeclaration] = {}
    for shape in (EVERYTHING, *SHAPES.values()):
        for declaration in declared(shape, tmp_path):
            if declaration.name.startswith("mcp__"):
                continue
            found[declaration.name] = declaration
    found["ask_user"] = ask_user_declaration()
    found["load_tools"] = load_tools_declaration()
    return found


def test_every_builtin_tool_input_model_forbids_extra_arguments(tmp_path: Path) -> None:
    declarations = _all_builtin_declarations(tmp_path)
    assert len(declarations) >= 35, f"expected >=35 built-in tools, got {len(declarations)}"

    offenders: list[str] = []
    for name, declaration in sorted(declarations.items()):
        model = declaration.input_model
        extra = model.model_config.get("extra")
        schema = model.model_json_schema()
        additional = schema.get("additionalProperties")
        if extra != "forbid" or additional is not False:
            offenders.append(
                f"{name} ({model.__module__}.{model.__name__}): "
                f"extra={extra!r}, additionalProperties={additional!r}"
            )
        defs: object = schema.get("$defs")
        if isinstance(defs, dict):
            for def_name, def_schema in sorted(cast(dict[str, object], defs).items()):
                if not isinstance(def_schema, dict):
                    continue
                typed_def = cast(dict[str, object], def_schema)
                if (
                    typed_def.get("type") == "object"
                    and typed_def.get("additionalProperties") is not False
                ):
                    offenders.append(
                        f"{name}.$defs.{def_name} ({model.__module__}.{model.__name__}): "
                        f"additionalProperties={typed_def.get('additionalProperties')!r}"
                    )

    assert not offenders, (
        "Add `model_config = ConfigDict(extra='forbid')` to these tool input models:\n  "
        + "\n  ".join(offenders)
    )


def test_read_only_tools_declare_read_only_true(tmp_path: Path) -> None:
    declarations = _all_builtin_declarations(tmp_path)
    missing = sorted(
        name
        for name in _REQUIRED_READ_ONLY
        if name not in declarations or not declarations[name].read_only
    )
    assert not missing, f"Read-only tool(s) missing `read_only=True`: {missing}"


def test_persistent_user_visible_tools_enforce_protected_text_gate() -> None:
    missing: list[str] = []
    for relative in _PROTECTED_TEXT_WRITE_SURFACES:
        tree = syntax_tree(REPO_ROOT / relative)
        calls_refuse = any(
            isinstance(node, ast.Call)
            and (
                (isinstance(node.func, ast.Name) and node.func.id == "refuse_reproduction")
                or (
                    isinstance(node.func, ast.Attribute) and node.func.attr == "refuse_reproduction"
                )
            )
            for node in ast.walk(tree)
        )
        if not calls_refuse:
            missing.append(relative)

    assert not missing, (
        "These user-visible persistent tool write surfaces omit `refuse_reproduction` "
        f"(ADR 0046): {missing}"
    )


def test_artifacts_tools_do_not_duplicate_partial_html_suffix_set() -> None:
    """`.xhtml`/`.xht` must follow the exact same HTML presentation rule as `.html`/`.htm`."""
    tree = syntax_tree(REPO_ROOT / "src/dlightrag/agent_modules/artifacts/tools.py")
    html_suffixes = {".html", ".htm"}
    offenders: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Set, ast.Tuple, ast.List)) and any(
            isinstance(elt, ast.Constant)
            and isinstance(elt.value, str)
            and elt.value.casefold() in html_suffixes
            for elt in node.elts
        ):
            offenders.append(node.lineno)
    assert not offenders, (
        "src/dlightrag/agent_modules/artifacts/tools.py defines a literal HTML suffix "
        f"collection at line(s) {sorted(offenders)}; use `is_html_path` from publication.py instead"
    )
