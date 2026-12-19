# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Built-in council Skill: autonomous recipe metadata that cannot widen child tools."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from dlightrag.agent_modules.artifacts.tools import AttachArtifactArgs
from dlightrag.engine.agent.skills import SkillCatalog, SkillsBundle, builtin_skills_root
from dlightrag.engine.agent.tools.contracts import AgentTool
from tests.support.modules import composed_tools, corpus_hosts, registry_of, run_services
from tests.support.tool_helpers import tool_runtime
from tests.support.tool_shapes import ToolShape


async def _retrieve(_query: str) -> object:
    return object()


def _catalog() -> SkillCatalog:
    return SkillCatalog.discover(builtin_root=builtin_skills_root())


def test_council_skill_is_packaged_builtin_with_autonomous_metadata() -> None:
    catalog = _catalog()
    council = next(skill for skill in catalog.metadata if skill.name == "council")
    contribution = catalog.contribution(workspace=True)

    assert council.source == "builtin"
    assert council.description.startswith("Use when")
    assert "only when the user" not in council.description.lower()
    assert "permission" not in council.description.lower()
    assert contribution is not None
    rendered = str(contribution.messages[0]["content"])
    assert f"council: {council.description} (builtin)" in rendered
    assert "# Council" not in rendered


def test_council_catalog_presence_does_not_widen_child_tools() -> None:
    empty = SkillsBundle()
    bundled = SkillsBundle(builtin_root=builtin_skills_root())
    registry = registry_of(ToolShape(environment=True, skills="load"), Path())

    def child_tools(skills: SkillsBundle | None) -> list[AgentTool]:
        return composed_tools(
            run_services(
                hosts=corpus_hosts(_retrieve),
                environment=MagicMock(),
                artifacts_root=Path("/unused/artifacts"),
                skills=skills,
            ),
            registry=registry,
            child=True,
        )

    without_skills = child_tools(None)
    with_council = child_tools(bundled)
    without_names = {tool.name for tool in without_skills}
    with_names = {tool.name for tool in with_council}

    assert {tool.name for tool in empty.tools(child=True)} == set()
    assert {tool.name for tool in bundled.tools(child=True)} == {"load_skill"}
    assert with_names - without_names == {"load_skill"}
    # A catalog widens only how Skills are read. What a Child never holds is the Run's
    # authority — its roster, durable memory, and publication — rather than side
    # effects, which its own workspace tools provide (ADR 0025).
    assert (
        not {
            "spawn_agent",
            "memory_remember",
            "memory_forget",
            "memory_undo",
            "attach_artifact",
            "publish_skill",
            "delete_skill",
            "set_skill_enabled",
        }
        & with_names
    )


@pytest.mark.asyncio
async def test_composition_hands_the_publication_gate_the_skills_it_must_protect(
    tmp_path: Path,
) -> None:
    """The wiring itself: composition is where the gate's set comes from, so it is tested here.

    Every test of the gate hands the set in by hand, so all of them would pass with this line
    cut. This one composes the real tools and copies a shipped Skill's document out.
    """
    bundle = SkillsBundle(builtin_root=builtin_skills_root())
    catalog = bundle.catalog()
    assert catalog is not None
    document = builtin_skills_root().joinpath("charts", "SKILL.md").read_bytes()
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "chart.md").write_bytes(document)
    tools = {
        tool.name: tool
        for tool in composed_tools(
            run_services(
                hosts=corpus_hosts(_retrieve),
                environment=MagicMock(),
                artifacts_root=artifacts,
                protected_digests=catalog.protected_digests(),
            ),
            registry=registry_of(ToolShape(environment=True), Path()),
        )
    }

    result = await tools["attach_artifact"].execute(
        AttachArtifactArgs(path="chart.md"), tool_runtime(tool_name="attach_artifact")
    )

    assert result.is_error is True
    assert "protected_content" in result.text_content
