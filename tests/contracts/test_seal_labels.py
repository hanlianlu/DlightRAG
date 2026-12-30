# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Each kind of sealed value has a label of its own (``credential_cipher.py``).

The label is part of what an envelope is authenticated with: two kinds sharing one would let
an envelope of the first open as the second.
"""

import ast
from pathlib import Path

_ROOTS = (Path("src"), Path("packages"))


def _trees() -> list[tuple[Path, ast.Module]]:
    return [
        (path, ast.parse(path.read_text(encoding="utf-8")))
        for root in _ROOTS
        for path in sorted(root.rglob("*.py"))
        if "node_modules" not in path.parts
    ]


def test_every_label_a_value_is_sealed_under_is_distinct() -> None:
    trees = _trees()
    handed: set[str] = set()
    unnamed: list[str] = []
    for path, tree in trees:
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "seal"):
                continue
            for keyword in node.keywords:
                if keyword.arg != "label":
                    continue
                if isinstance(keyword.value, ast.Name) and keyword.value.id.endswith("_LABEL"):
                    handed.add(keyword.value.id)
                # A stored record's own label is one of these, handed on as it was read.
                elif not (
                    isinstance(keyword.value, ast.Attribute) and keyword.value.attr == "label"
                ):
                    unnamed.append(f"{path}:{node.lineno}")
    assert not unnamed, (
        "Seal under a module constant named *_LABEL, so that this test can hold the labels apart:\n"
        + "\n".join(unnamed)
    )

    values: dict[str, list[str]] = {}
    for path, tree in trees:
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in handed:
                        values.setdefault(node.value.value, []).append(f"{path} {target.id}")
    assert handed, "no call to `seal` passes a label: the check reads the wrong thing"
    assert sum(map(len, values.values())) >= len(handed), (
        f"Assign each of {sorted(handed)} a string at module level, where this test reads it."
    )
    shared = {label: owners for label, owners in values.items() if len(owners) > 1}
    assert not shared, (
        "Give each kind of sealed value a label of its own; an envelope of one would open as the "
        f"other's: {shared}"
    )
