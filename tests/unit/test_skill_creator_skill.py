# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Built-in skill-creator Skill: documented tier precedence, tools and constraints match skills.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from dlightrag.engine.agent.skills import (
    _MAX_REQUIRED_READ_WHEN_CHARS,
    _REQUIRED_READ_KEYS,
    PublishSkillInput,
    SkillCatalog,
    builtin_skills_root,
    delete_skill_declaration,
    load_skill_declaration,
    publish_skill_declaration,
    publish_skill_tool,
    set_skill_enabled_declaration,
)
from tests.support.tool_helpers import tool_runtime


def _catalog() -> SkillCatalog:
    return SkillCatalog.discover(builtin_root=builtin_skills_root())


def _write_skill(directory: Path, *, name: str, description: str, body: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n",
        encoding="utf-8",
    )


def test_skill_creator_is_builtin_and_names_real_skill_tools() -> None:
    catalog = _catalog()
    skill = next(item for item in catalog.metadata if item.name == "skill-creator")
    hub = catalog.read("skill-creator")

    assert skill.source == "builtin"
    assert skill.description.startswith("Use when")
    for declaration in (
        publish_skill_declaration(),
        delete_skill_declaration(),
        set_skill_enabled_declaration(),
        load_skill_declaration(),
    ):
        assert f"`{declaration.name}" in hub


def test_skill_creator_tier_precedence_and_constraints_match_runtime_contract() -> None:
    hub = _catalog().read("skill-creator")

    # ADR 0046: builtin > global > owner, conflict not override.
    assert "内置 > 运营者全局 > 用户" in hub
    assert "内置 < 运营者全局 < 用户" not in hub
    assert "同名的全局或内置技能会重新出现" not in hub
    assert "用户的同名覆盖" not in hub
    assert "冲突而非覆盖" in hub

    # Documented frontmatter constraints match skills.py constants.
    assert f"{_MAX_REQUIRED_READ_WHEN_CHARS} 字以内" in hub
    for key in sorted(_REQUIRED_READ_KEYS):
        assert f"`{key}`" in hub
    assert "不能是 `SKILL.md`" in hub
    assert "50 词以内" in hub


@pytest.mark.asyncio
async def test_runtime_tier_precedence_matches_skill_creator_documentation(tmp_path: Path) -> None:
    """Confirm the documented builtin > global > owner rule matches SkillCatalog and publish_skill."""
    global_root = tmp_path / "global"
    owner_root = tmp_path / "owner"
    _write_skill(
        global_root / "charts",
        name="charts",
        description="Global charts conflict.",
        body="# Global charts",
    )
    _write_skill(
        global_root / "team-review",
        name="team-review",
        description="Use when reviewing team deliverables.",
        body="# Team review (global)",
    )
    _write_skill(
        owner_root / "team-review",
        name="team-review",
        description="Use when reviewing personal deliverables.",
        body="# Team review (owner)",
    )
    _write_skill(
        owner_root / "my-routine",
        name="my-routine",
        description="Use when running my routine.",
        body="# My routine",
    )

    catalog = SkillCatalog.discover(
        builtin_root=builtin_skills_root(),
        global_root=global_root,
        owner_root=owner_root,
    )
    sources = {skill.name: skill.source for skill in catalog.metadata}
    assert sources["charts"] == "builtin"
    assert sources["team-review"] == "global"
    assert sources["my-routine"] == "owner"

    reserved = frozenset(skill.name for skill in catalog.metadata if skill.source != "owner")
    tool = publish_skill_tool(owner_root, reserved=reserved)
    result = await tool.execute(
        PublishSkillInput(
            name="charts",
            files={"SKILL.md": "---\nname: charts\ndescription: Use when testing.\n---\n# Body\n"},
        ),
        tool_runtime(tool_name="publish_skill"),
    )
    assert result.is_error is True
    assert "already served by a built-in or operator Skill" in result.text_content
