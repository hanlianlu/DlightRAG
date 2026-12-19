# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The one-load Skill kit (ADR 0066 decision 3.1): a declared kit becomes workspace files in one call.

The contract is a declaration, not a destination: a Skill's frontmatter names one kit directory,
and ``materialize_skill`` writes exactly that directory's shipped files into the same workspace
path. These tests pin what the safety claims mean: the whole kit or a named refusal (nothing
partial), the declaration as the only destination (no arbitrary write), idempotence, discovery
refusing a kit it cannot honour, path confinement, and a packaged Skill's own kit.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from dlightrag.engine.agent.environment.access import (
    AccessScheduler,
)
from dlightrag.engine.agent.skill_subject import SubjectDeclaration, SubjectPreparation
from dlightrag.engine.agent.skills import (
    MaterializeSkillInput,
    PublishSkillInput,
    SkillCatalog,
    SkillsBundle,
    materialize_skill_tool,
    publish_skill_tool,
)
from tests.support.host_sandbox import HostEnvironment
from tests.support.skills import SEALED_SKILL, sealed_skills_root
from tests.support.tool_helpers import tool_runtime


def _write_skill(
    root: Path,
    name: str,
    *,
    frontmatter: str,
    files: dict[str, str],
) -> Path:
    """One Skill directory whose SKILL.md carries ``frontmatter`` and whose files are ``files``."""
    target = root / name
    target.mkdir(parents=True)
    (target / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: reference\n{frontmatter}---\nbody\n",
        encoding="utf-8",
    )
    for relative, content in files.items():
        (target / relative).parent.mkdir(parents=True, exist_ok=True)
        (target / relative).write_text(content, encoding="utf-8")
    return target


def _kit_skill(root: Path, *, name: str = "kit-skill") -> Path:
    """A well-formed Skill holding two plain files in its declared ``scripts`` kit."""
    return _write_skill(
        root,
        name,
        frontmatter="kit: scripts\n",
        files={"scripts/one.py": "print('one')\n", "scripts/two.py": "print('two')\n"},
    )


def _materialize_tool(catalog: SkillCatalog, workspace: Path):
    return materialize_skill_tool(
        lambda: catalog,
        environment=HostEnvironment(workspace),
        scheduler=AccessScheduler(),
    )


@pytest.mark.asyncio
async def test_one_call_materializes_the_whole_declared_kit(tmp_path: Path) -> None:
    """The declaration is the destination, below the Skill's own directory in the workspace."""
    global_root = tmp_path / "global"
    skill = _kit_skill(global_root)
    one, two = (
        (skill / "scripts" / "one.py").read_bytes(),
        (skill / "scripts" / "two.py").read_bytes(),
    )
    catalog = SkillCatalog.discover(global_root=global_root)
    workspace = tmp_path / "workspace"
    tool = _materialize_tool(catalog, workspace)

    result = await tool.execute(
        MaterializeSkillInput(name="kit-skill"), tool_runtime(tool_name="materialize_skill")
    )

    assert not result.is_error, result.text_content
    laid = workspace / "skills" / "kit-skill" / "scripts"
    assert (laid / "one.py").read_bytes() == one
    assert (laid / "two.py").read_bytes() == two
    kit = catalog.read_kit("kit-skill")
    assert kit.directory == "scripts" and kit.destination == "skills/kit-skill/scripts"
    assert [file.relative for file in kit.files] == ["scripts/one.py", "scripts/two.py"]
    assert kit.digest in result.text_content
    # The receipt is the directory, the count and the size; it lists no file.
    assert "into skills/kit-skill/scripts/: 2 files, 26 bytes" in result.text_content
    assert "scripts/one.py" not in result.text_content
    assert result.text_content.count("sha256") == 1  # the kit's, not one per file
    inventory = result.effects.workspace_inventory
    assert inventory is not None
    assert [record.relative_path for record in inventory.upserts] == [
        "skills/kit-skill/scripts/one.py",
        "skills/kit-skill/scripts/two.py",
    ]


@pytest.mark.asyncio
async def test_a_second_call_reports_what_is_already_current_and_writes_nothing(
    tmp_path: Path,
) -> None:
    """Idempotence is per file: the shipped bytes are the test, not a timestamp."""
    global_root = tmp_path / "global"
    _kit_skill(global_root)
    catalog = SkillCatalog.discover(global_root=global_root)
    workspace = tmp_path / "workspace"
    tool = _materialize_tool(catalog, workspace)
    runtime = tool_runtime(tool_name="materialize_skill")

    first = await tool.execute(MaterializeSkillInput(name="kit-skill"), runtime)
    second = await tool.execute(MaterializeSkillInput(name="kit-skill"), runtime)

    assert not first.is_error and not second.is_error
    assert "2 written, 0 already current" in first.text_content
    assert "0 written, 2 already current" in second.text_content
    assert second.effects.workspace_inventory is None


@pytest.mark.asyncio
async def test_a_kit_whose_sibling_cannot_be_read_is_refused_whole(
    tmp_path: Path, monkeypatch
) -> None:
    """A listed sibling that is not readable fails the kit before anything is written."""
    global_root = tmp_path / "global"
    _kit_skill(global_root)
    catalog = SkillCatalog.discover(global_root=global_root)
    workspace = tmp_path / "workspace"
    tool = _materialize_tool(catalog, workspace)
    original = SkillCatalog.read_bytes

    def fail_on_second(self, name: str, relative_path: str = "SKILL.md") -> bytes:
        if relative_path.endswith("two.py"):
            raise FileNotFoundError("two.py was removed after listing")
        return original(self, name, relative_path)

    monkeypatch.setattr(SkillCatalog, "read_bytes", fail_on_second)

    result = await tool.execute(
        MaterializeSkillInput(name="kit-skill"), tool_runtime(tool_name="materialize_skill")
    )

    assert result.is_error
    assert "kit_missing" in result.text_content and "two.py" in result.text_content
    assert not (workspace / "skills").exists()


@pytest.mark.asyncio
async def test_a_write_failure_rolls_the_kit_back_and_names_the_entry(tmp_path: Path) -> None:
    """Complete kit or nothing: a write that fails after its siblings leaves none of them."""

    class FailingSecondWrite(HostEnvironment):
        def write_bytes(self, path: Path, data: bytes) -> None:
            if path.name == "two.py":
                raise OSError("no space left on device")
            super().write_bytes(path, data)

    global_root = tmp_path / "global"
    _kit_skill(global_root)
    catalog = SkillCatalog.discover(global_root=global_root)
    workspace = tmp_path / "workspace"
    tool = materialize_skill_tool(
        lambda: catalog,
        environment=FailingSecondWrite(workspace),
        scheduler=AccessScheduler(),
    )

    result = await tool.execute(
        MaterializeSkillInput(name="kit-skill"), tool_runtime(tool_name="materialize_skill")
    )

    assert result.is_error
    assert "scripts/two.py" in result.text_content
    assert not (workspace / "skills").exists()


@pytest.mark.asyncio
async def test_a_symlinked_workspace_destination_is_refused_and_writes_nothing_outside(
    tmp_path: Path,
) -> None:
    """The declaration is a workspace path and meets the same no-link rule the file tools do."""
    global_root = tmp_path / "global"
    _kit_skill(global_root)
    catalog = SkillCatalog.discover(global_root=global_root)
    outside = tmp_path / "outside"
    outside.mkdir()
    workspace = tmp_path / "workspace"
    tool = _materialize_tool(catalog, workspace)
    # The environment scanned an empty workspace; the link appears after it, so the refusal is
    # the path rule (a link is never followed) and not the envelope latch.
    (workspace / "skills" / "kit-skill").mkdir(parents=True)
    os.symlink(outside, workspace / "skills" / "kit-skill" / "scripts")

    result = await tool.execute(
        MaterializeSkillInput(name="kit-skill"), tool_runtime(tool_name="materialize_skill")
    )

    assert result.is_error
    assert "symbolic link" in result.text_content
    assert list(outside.iterdir()) == []


@pytest.mark.asyncio
async def test_a_skill_that_declares_no_kit_says_so(tmp_path: Path) -> None:
    """Absent kit and broken kit are different answers."""
    global_root = tmp_path / "global"
    _write_skill(global_root, "plain", frontmatter="", files={"ref.md": "text\n"})
    catalog = SkillCatalog.discover(global_root=global_root)
    tool = _materialize_tool(catalog, tmp_path / "workspace")

    result = await tool.execute(
        MaterializeSkillInput(name="plain"), tool_runtime(tool_name="materialize_skill")
    )

    assert result.is_error
    assert "declares no kit" in result.text_content


def test_a_kit_cannot_be_told_where_to_write() -> None:
    """The arguments are the Skill name and its subject: the declaration fixes every destination."""
    assert set(MaterializeSkillInput.model_json_schema()["properties"]) == {"name", "subject"}
    with pytest.raises(ValidationError):
        MaterializeSkillInput(name="kit-skill", path="tmp/elsewhere")  # type: ignore[call-arg]


def test_a_kit_path_that_escapes_the_skill_is_not_served(tmp_path: Path) -> None:
    """A traversal in the declaration is refused where the declaration is read."""
    global_root = tmp_path / "global"
    _write_skill(
        global_root,
        "escaping",
        frontmatter="kit: ../elsewhere\n",
        files={"scripts/one.py": "x\n"},
    )
    catalog = SkillCatalog.discover(global_root=global_root)
    assert [skill.name for skill in catalog.metadata] == []


@pytest.mark.asyncio
async def test_a_published_skill_kit_is_validated_with_its_payload(tmp_path: Path) -> None:
    """Publishing checks the kit it declares by the rule discovery applies, and a valid one is served."""
    owner_root = tmp_path / "owners"

    def hub(kit: str) -> str:
        return f"---\nname: review\ndescription: Review plans.\n{kit}---\nbody\n"

    valid = publish_skill_tool(owner_root)
    published = await valid.execute(
        PublishSkillInput(
            name="review",
            files={
                "SKILL.md": hub("kit: scripts\n"),
                "scripts/one.py": "print('one')\n",
                "scripts/engine/__init__.py": "",
                "scripts/engine/rules/limits.py": "LIMIT = 7\n",
            },
        ),
        tool_runtime(tool_name="publish_skill"),
    )
    assert not published.is_error, published.text_content
    served = SkillCatalog.discover(owner_root=owner_root)
    assert [file.name for file in served.read_kit("review").files] == [
        "engine/__init__.py",
        "engine/rules/limits.py",
        "one.py",
    ]

    deep = publish_skill_tool(tmp_path / "deep-owners")
    refused_deep = await deep.execute(
        PublishSkillInput(
            name="review",
            files={
                "SKILL.md": hub("kit: scripts\n"),
                "scripts/one.py": "print('one')\n",
                "scripts/a/b/c/two.py": "print('two')\n",
            },
        ),
        tool_runtime(tool_name="publish_skill"),
    )
    assert refused_deep.is_error
    assert "'scripts/a/b/c/two.py' is 4 levels below the kit directory" in refused_deep.text_content

    empty = publish_skill_tool(tmp_path / "empty-owners")
    refused_empty = await empty.execute(
        PublishSkillInput(
            name="review",
            files={"SKILL.md": hub("kit: scripts\n"), "references/one.md": "text\n"},
        ),
        tool_runtime(tool_name="publish_skill"),
    )
    assert refused_empty.is_error
    assert "kit_unavailable: the declared kit 'scripts' carries no files" in (
        refused_empty.text_content
    )


@pytest.mark.asyncio
async def test_a_packaged_kit_materializes_every_script(tmp_path: Path) -> None:
    """A packaged kit: every shipped script, byte for byte, in one call (ADR 0066 decision 3.1)."""
    catalog = SkillCatalog.discover(builtin_root=sealed_skills_root())
    scripts = sealed_skills_root().joinpath(SEALED_SKILL, "scripts")
    shipped = {
        path.name: path.read_bytes()
        for path in sorted(scripts.iterdir(), key=lambda item: item.name)
        if path.is_file()
    }
    workspace = tmp_path / "workspace"
    tool = _materialize_tool(catalog, workspace)

    result = await tool.execute(
        MaterializeSkillInput(name=SEALED_SKILL),
        tool_runtime(tool_name="materialize_skill"),
    )

    assert not result.is_error, result.text_content
    for name, content in shipped.items():
        written = (workspace / "skills" / SEALED_SKILL / "scripts" / name).read_bytes()
        assert written == content, name
    kit = catalog.read_kit(SEALED_SKILL)
    assert {file.name for file in kit.files} == set(shipped)
    assert kit.digest in result.text_content


def test_a_child_gets_the_skill_read_but_not_the_kit_write(tmp_path: Path) -> None:
    """The kit is the Run's construction work: the parent materializes, a Child only loads."""
    global_root = tmp_path / "global"
    _kit_skill(global_root)
    bundle = SkillsBundle(global_root=global_root)
    parent = {tool.name for tool in bundle.tools(child=False)}
    child = {tool.name for tool in bundle.tools(child=True)}
    assert "materialize_skill" in parent
    assert "materialize_skill" not in child


# ---- a Skill about one subject (ADR 0107) -----------------------------------------------------------

_SUBJECT = "kit: scripts\nsubject:\n  kind: widget\n  prepare: get_ready\n  record: artifacts/widget.json\n"


def _subject_skill(root: Path) -> Path:
    return _write_skill(
        root, "widget-skill", frontmatter=_SUBJECT, files={"scripts/one.py": "print('one')\n"}
    )


class _Preparer:
    """A preparation that records what it was asked and whether the kit was already in the workspace."""

    def __init__(self, workspace: Path, *, error: Exception | None = None) -> None:
        self.workspace = workspace
        self.error = error
        self.asked: list[dict[str, str]] = []
        self.kit_present: list[bool] = []

    async def __call__(self, subject: Mapping[str, str]) -> SubjectPreparation:
        self.asked.append(dict(subject))
        self.kit_present.append(
            (self.workspace / "skills" / "widget-skill" / "scripts" / "one.py").exists()
        )
        if self.error is not None:
            raise self.error
        return SubjectPreparation(status="ready", text="the widget is ready", detail={"seen": 3})


def _subject_tool(tmp_path: Path, preparers: Mapping[str, Any]):
    global_root = tmp_path / "global"
    if not global_root.exists():
        _subject_skill(global_root)
        _kit_skill(global_root)
    catalog = SkillCatalog.discover(global_root=global_root)
    return materialize_skill_tool(
        lambda: catalog,
        environment=HostEnvironment(tmp_path / "workspace"),
        scheduler=AccessScheduler(),
        preparers=preparers,
    )


@pytest.mark.asyncio
async def test_a_declared_subject_is_prepared_once_before_the_kit_and_recorded(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    prepare = _Preparer(workspace)
    tool = _subject_tool(tmp_path, {"get_ready": prepare})

    result = await tool.execute(
        MaterializeSkillInput(name="widget-skill", subject={"id": "W-1"}),
        tool_runtime(tool_name="materialize_skill"),
    )

    assert not result.is_error, result.text_content
    assert prepare.asked == [{"id": "W-1"}] and prepare.kit_present == [False]
    first, second, third = result.text_content.splitlines()[:3]
    assert first == (
        "prepared the widget for Agent Skill 'widget-skill' (get_ready: ready); the outcome is in "
        "artifacts/widget.json:"
    )
    assert second == "the widget is ready" and third.startswith("materialized Agent Skill")
    record = json.loads((workspace / "artifacts" / "widget.json").read_text(encoding="utf-8"))
    assert datetime.fromisoformat(record.pop("at")).tzinfo is not None
    assert record == {
        "kind": "widget",
        "subject": {"id": "W-1"},
        "prepare": "get_ready",
        "status": "ready",
        "detail": {"seen": 3},
    }
    inventory = result.effects.workspace_inventory
    assert inventory is not None
    assert [item.relative_path for item in inventory.upserts] == [
        "skills/widget-skill/scripts/one.py",
        "artifacts/widget.json",
    ]


@pytest.mark.asyncio
async def test_a_subject_is_asked_for_when_declared_and_refused_when_not_and_nothing_is_written(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    prepare = _Preparer(workspace)
    unusable = _Preparer(workspace, error=ValueError("id: it names no widget"))
    runtime = tool_runtime(tool_name="materialize_skill")

    missing = await _subject_tool(tmp_path, {"get_ready": prepare}).execute(
        MaterializeSkillInput(name="widget-skill"), runtime
    )
    extra = await _subject_tool(tmp_path, {"get_ready": prepare}).execute(
        MaterializeSkillInput(name="kit-skill", subject={"id": "W-1"}), runtime
    )
    refused = await _subject_tool(tmp_path, {"get_ready": unusable}).execute(
        MaterializeSkillInput(name="widget-skill", subject={"id": "?"}), runtime
    )

    assert missing.is_error and "subject_required" in missing.text_content
    assert "the Skill's own text spells them" in missing.text_content
    assert extra.is_error and "subject_unexpected" in extra.text_content
    assert refused.is_error and "subject_invalid: id: it names no widget" in refused.text_content
    assert prepare.asked == [] and unusable.asked == [{"id": "?"}]
    assert not (workspace / "skills").exists() and not (workspace / "artifacts").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("held", ["none", "broken"])
async def test_a_run_without_the_preparation_or_with_a_broken_one_still_gets_its_kit(
    tmp_path: Path, held: str
) -> None:
    workspace = tmp_path / "workspace"
    preparers = (
        {} if held == "none" else {"get_ready": _Preparer(workspace, error=RuntimeError("x"))}
    )
    tool = _subject_tool(tmp_path, preparers)

    result = await tool.execute(
        MaterializeSkillInput(name="widget-skill", subject={"id": "W-1"}),
        tool_runtime(tool_name="materialize_skill"),
    )

    status = "not_offered" if held == "none" else "failed"
    assert not result.is_error and f"(get_ready: {status})" in result.text_content
    assert "state in the answer how old it is" in result.text_content
    assert (workspace / "skills" / "widget-skill" / "scripts" / "one.py").is_file()
    record = json.loads((workspace / "artifacts" / "widget.json").read_text(encoding="utf-8"))
    assert record["status"] == status


@pytest.mark.asyncio
async def test_only_the_parents_kit_tool_is_bound_to_the_preparations(tmp_path: Path) -> None:
    global_root = tmp_path / "global"
    _subject_skill(global_root)
    workspace = tmp_path / "workspace"
    prepare = _Preparer(workspace)
    bundle = SkillsBundle(global_root=global_root)
    held: dict[str, Any] = {
        "environment": HostEnvironment(workspace),
        "scheduler": AccessScheduler(),
        "subject_preparers": {"get_ready": prepare},
    }

    parent = {tool.name: tool for tool in bundle.tools(child=False, **held)}
    child = {tool.name for tool in bundle.tools(child=True, **held)}
    await parent["materialize_skill"].execute(
        MaterializeSkillInput(name="widget-skill", subject={"id": "W-1"}),
        tool_runtime(tool_name="materialize_skill"),
    )

    assert "materialize_skill" not in child
    assert prepare.asked == [{"id": "W-1"}]


@pytest.mark.parametrize(
    "frontmatter",
    [
        _SUBJECT.replace("kind: widget", "kind: Widget"),
        _SUBJECT.replace("prepare: get_ready", "prepare: get-ready"),
        _SUBJECT.replace("artifacts/widget.json", "../widget.json"),
        _SUBJECT + "  extra: x\n",
        _SUBJECT.replace("  record: artifacts/widget.json\n", ""),
        _SUBJECT.replace("kit: scripts\n", ""),
    ],
)
def test_a_subject_declaration_is_served_only_when_it_is_well_formed(
    tmp_path: Path, frontmatter: str
) -> None:
    root = tmp_path / "global"
    _subject_skill(root)
    _write_skill(
        root, "odd-skill", frontmatter=frontmatter, files={"scripts/one.py": "print('one')\n"}
    )

    served = {skill.name: skill for skill in SkillCatalog.discover(global_root=root).metadata}

    assert served["widget-skill"].subject == SubjectDeclaration(
        kind="widget", prepare="get_ready", record="artifacts/widget.json"
    )
    assert "odd-skill" not in served
