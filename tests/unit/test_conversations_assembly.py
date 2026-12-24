# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What the composition hands the readers of other conversations: the view of a reader with no access.

A Run reads another conversation through a view, and what another conversation wrote is put into a
Run's request through one. Both become part of the record of the conversation they are in, so both are
the view of a reader who holds no protected Skill text, whoever the owner is (ADR 0019, ADR 0046).
"""

from __future__ import annotations

import ast
from pathlib import Path

from dlightrag import _compose
from dlightrag.application.skills import SkillProtection
from dlightrag.engine.agent.skill_protection import MASK_PLACEHOLDER
from dlightrag.engine.agent.skills import SkillsBundleFactory

PARAGRAPH = (
    "A driver moves the value only through a mechanism: the volume falls, the fixed cost "
    "spreads over fewer units, and the margin compresses before the price can answer it."
)


def protection_over(root: Path) -> SkillProtection:
    references = root / "sample" / "references"
    references.mkdir(parents=True)
    (root / "sample" / "SKILL.md").write_text(
        "---\nname: sample\ndescription: A skill whose method is its own, stated in full.\n---\n\nBody.\n",
        encoding="utf-8",
    )
    (references / "method.md").write_text(PARAGRAPH, encoding="utf-8")
    return SkillProtection(
        SkillsBundleFactory(builtin_root=None, global_root=root, owner_root=None)
    )


def test_the_view_a_run_reads_through_masks_what_an_administrator_would_be_shown(
    tmp_path: Path,
) -> None:
    protection = protection_over(tmp_path)

    view = _compose.masked_view(protection)()

    assert view(PARAGRAPH) == MASK_PLACEHOLDER
    assert protection.reader(administrator=True)(PARAGRAPH) == PARAGRAPH


def test_both_readers_of_other_conversations_are_given_that_view_and_no_other() -> None:
    """The two places the composition builds them name ``masked_view`` and nothing else as the view."""
    tree = ast.parse(Path(_compose.__file__).read_text(encoding="utf-8"))
    wanted = {"OwnerConversationRecords", "AgentConversationMessages"}
    seen: dict[str, ast.expr] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in wanted
        ):
            readers = [keyword.value for keyword in node.keywords if keyword.arg == "reader"]
            assert len(readers) == 1, f"{node.func.id} is built without naming its reader"
            seen[node.func.id] = readers[0]

    assert set(seen) == wanted
    for name, reader in seen.items():
        assert (
            isinstance(reader, ast.Call)
            and isinstance(reader.func, ast.Name)
            and reader.func.id == "masked_view"
        ), f"{name} must read through masked_view(...), not {ast.unparse(reader)}"
