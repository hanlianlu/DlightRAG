# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""No test passes something else off as a class the code under it reads.

A stand-in answers whatever it is asked, or lacks what the class gained since it was written, and
a type checker sees neither once it is cast to the class. ``tests.support.run_session`` makes a
real ``RunSession``, so no test needs a cast or a spec'd mock to hand an executor one.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.support.source_tree import REPO_ROOT, python_files, syntax_tree

#: Each class with a real builder for tests, and the module that holds it.
_BUILT = {"RunSession": "tests.support.run_session"}


def _name(node: ast.expr) -> str | None:
    """The bare name an expression says: ``x``, ``pkg.x`` or the string ``"x"``."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.rsplit(".", 1)[-1]
    return None


def _passed_off(tree: ast.Module) -> list[tuple[int, str, str]]:
    """``(line, class, how)`` for each cast to a built class, and each mock given it as its spec."""
    found: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        called = _name(node.func)
        if called == "cast" and node.args and (name := _name(node.args[0])) in _BUILT:
            found.append((node.lineno, name, f"casts something to {name}"))
        elif called == "create_autospec" and node.args and (name := _name(node.args[0])) in _BUILT:
            found.append((node.lineno, name, f"makes a mock of {name}"))
        for keyword in node.keywords:
            if keyword.arg in ("spec", "spec_set") and (name := _name(keyword.value)) in _BUILT:
                found.append((node.lineno, name, f"makes a mock of {name}"))
    return found


def test_no_test_stands_something_in_for_a_class_it_can_build() -> None:
    wrong = [
        f"{path.relative_to(REPO_ROOT)}:{line} {how}; build one with `{_BUILT[name]}`, and read "
        "what the Run emitted from the store it was given"
        for path in python_files(REPO_ROOT / "tests")
        if path != Path(__file__).resolve()
        for line, name, how in _passed_off(syntax_tree(path))
    ]

    assert not wrong, "\n".join(wrong)


def test_the_check_sees_each_way_of_standing_in() -> None:
    source = """
cast(RunSession, session)
typing.cast("RunSession", session)
cast("coordinator.RunSession", session)
MagicMock(spec=RunSession)
create_autospec(RunSession)
cast(Any, session)
MagicMock(spec=RunStore)
"""

    assert [line for line, _, _ in _passed_off(ast.parse(source))] == [2, 3, 4, 5, 6]
