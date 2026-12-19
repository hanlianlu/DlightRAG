# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Skill's kit is a directory tree (ADR 0066 decision 3.1).

A kit is the code a Skill runs, copied under the layout it has in the Skill: a package beside its
entry scripts, and the templates and catalogs the package reads. These tests pin the two halves of
that: a nested kit lands whole, with its tree intact, and runs from the copy; and each bound of the
tree is one named refusal, so a kit stays the code a Skill runs and never a payload channel.
"""

from __future__ import annotations

import os
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from dlightrag.engine.agent import skills as skills_module
from dlightrag.engine.agent.environment.access import AccessScheduler
from dlightrag.engine.agent.environment.sandbox import process_environment
from dlightrag.engine.agent.skills import (
    MaterializeSkillInput,
    SkillCatalog,
    materialize_skill_tool,
)
from tests.support.host_sandbox import HostEnvironment
from tests.support.tool_helpers import tool_runtime

#: A package beside its entry script, with the templates and catalogs it reads: the shape that made a
#: flat kit unclean. ``engine/rules/limits.py`` sits at the deepest level a kit may go.
_PACKAGE_KIT = {
    "scripts/run.py": "from engine import report\nprint(report.render())\n",
    "scripts/engine/__init__.py": "",
    "scripts/engine/report.py": (
        "import json\n"
        "from pathlib import Path\n"
        "from engine.rules.limits import LIMIT\n"
        "\n"
        "_KIT = Path(__file__).resolve().parent.parent\n"
        "\n"
        "def render() -> str:\n"
        "    rate = json.loads((_KIT / 'catalogs' / 'rates.json').read_text())['rate']\n"
        "    return (_KIT / 'templates' / 'page.txt').read_text().format(total=rate * LIMIT)\n"
    ),
    "scripts/engine/rules/__init__.py": "",
    "scripts/engine/rules/limits.py": "LIMIT = 7\n",
    "scripts/templates/page.txt": "total={total}\n",
    "scripts/catalogs/rates.json": '{"rate": 3}\n',
}


def _write_skill(root: Path, name: str, files: dict[str, str]) -> Path:
    """One Skill whose SKILL.md declares ``kit: scripts`` and whose files are ``files``."""
    target = root / name
    target.mkdir(parents=True)
    (target / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: reference\nkit: scripts\n---\nbody\n", encoding="utf-8"
    )
    for relative, content in files.items():
        (target / relative).parent.mkdir(parents=True, exist_ok=True)
        (target / relative).write_text(content, encoding="utf-8")
    return target


class _Output:
    """One command's merged output, collected the way the file tools collect it."""

    def __init__(self) -> None:
        self.chunks: list[str] = []

    async def feed(self, chunk: Any) -> None:
        self.chunks.append(chunk.data.decode())

    @property
    def text(self) -> str:
        return "".join(self.chunks)


@pytest.mark.asyncio
async def test_a_nested_kit_lands_in_its_layout_and_its_package_imports_there(
    tmp_path: Path,
) -> None:
    """The kit is copied whole, and the package imports from the copy as ``python3 scripts/run.py``.

    The command goes through the environment's process port: the script's directory is
    ``sys.path[0]``, so the sibling package imports with no ``PYTHONPATH``, which a process's
    environment never carries.
    """
    global_root = tmp_path / "global"
    _write_skill(global_root, "pkg-skill", _PACKAGE_KIT)
    catalog = SkillCatalog.discover(global_root=global_root)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    environment = HostEnvironment(workspace)
    tool = materialize_skill_tool(
        lambda: catalog, environment=environment, scheduler=AccessScheduler()
    )
    runtime = tool_runtime(tool_name="materialize_skill")

    result = await tool.execute(MaterializeSkillInput(name="pkg-skill"), runtime)

    assert not result.is_error, result.text_content
    laid = workspace / "skills" / "pkg-skill"
    for relative, content in _PACKAGE_KIT.items():
        assert (laid / relative).read_text(encoding="utf-8") == content, relative
    kit = catalog.read_kit("pkg-skill")
    assert [file.name for file in kit.files] == sorted(
        relative.removeprefix("scripts/") for relative in _PACKAGE_KIT
    )
    assert f"{len(kit.files)} files" in result.text_content
    inventory = result.effects.workspace_inventory
    assert inventory is not None
    assert {record.relative_path for record in inventory.upserts} == {
        f"skills/pkg-skill/{relative}" for relative in _PACKAGE_KIT
    }

    home, tmp = environment.prepare_process_directories()
    output = _Output()
    completed = await environment.run(
        [sys.executable, "skills/pkg-skill/scripts/run.py"],
        env=process_environment(home=home, tmp=tmp),
        on_output=output.feed,
    )

    assert completed.returncode == 0, output.text
    assert output.text.strip() == "total=21"
    # The run left bytecode beside the package: the kit is still current, and the bytecode is not it.
    again = await tool.execute(MaterializeSkillInput(name="pkg-skill"), runtime)
    assert f"0 written, {len(kit.files)} already current" in again.text_content


@pytest.mark.asyncio
async def test_a_workspace_file_where_a_subdirectory_goes_refuses_the_kit_before_any_write(
    tmp_path: Path,
) -> None:
    """A subdirectory's destination is checked with the kit directory's, before the first write."""
    global_root = tmp_path / "global"
    _write_skill(global_root, "pkg-skill", _PACKAGE_KIT)
    catalog = SkillCatalog.discover(global_root=global_root)
    workspace = tmp_path / "workspace"
    scripts = workspace / "skills" / "pkg-skill" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "engine").write_text("not a directory\n", encoding="utf-8")
    tool = materialize_skill_tool(
        lambda: catalog,
        environment=HostEnvironment(workspace),
        scheduler=AccessScheduler(),
    )

    result = await tool.execute(
        MaterializeSkillInput(name="pkg-skill"), tool_runtime(tool_name="materialize_skill")
    )

    assert result.is_error
    assert "'skills/pkg-skill/scripts/engine' is a file in the workspace" in result.text_content
    assert not (scripts / "run.py").exists()
    assert (scripts / "engine").read_text(encoding="utf-8") == "not a directory\n"


@pytest.mark.asyncio
async def test_a_write_failure_in_a_subdirectory_restores_the_whole_tree(tmp_path: Path) -> None:
    """Complete kit or nothing holds for the files of a subdirectory too."""

    class FailingLimits(HostEnvironment):
        def write_bytes(self, path: Path, data: bytes) -> None:
            if path.name == "limits.py":
                raise OSError("no space left on device")
            super().write_bytes(path, data)

    global_root = tmp_path / "global"
    _write_skill(global_root, "pkg-skill", _PACKAGE_KIT)
    catalog = SkillCatalog.discover(global_root=global_root)
    workspace = tmp_path / "workspace"
    tool = materialize_skill_tool(
        lambda: catalog, environment=FailingLimits(workspace), scheduler=AccessScheduler()
    )

    result = await tool.execute(
        MaterializeSkillInput(name="pkg-skill"), tool_runtime(tool_name="materialize_skill")
    )

    assert result.is_error
    assert "scripts/engine/rules/limits.py" in result.text_content
    assert list(workspace.rglob("*")) == []


def test_a_subdirectory_that_ships_no_file_is_left_out_and_not_refused(tmp_path: Path) -> None:
    """An empty directory, or one holding only bytecode, ships nothing: it is not a defect."""
    global_root = tmp_path / "global"
    skill = _write_skill(global_root, "pkg-skill", {"scripts/one.py": "print('one')\n"})
    (skill / "scripts" / "empty").mkdir()
    (skill / "scripts" / "stale" / "__pycache__").mkdir(parents=True)
    (skill / "scripts" / "stale" / "__pycache__" / "x.cpython-314.pyc").write_bytes(b"\0")

    catalog = SkillCatalog.discover(global_root=global_root)

    assert [entry.name for entry in catalog.metadata] == ["pkg-skill"]
    assert [file.relative for file in catalog.read_kit("pkg-skill").files] == ["scripts/one.py"]


def test_a_packaged_skill_that_is_not_a_directory_on_disk_walks_by_the_same_rule(
    tmp_path: Path,
) -> None:
    """A Skill read out of an archive has no ``Path``: its tree is listed through the resource API."""
    archive = tmp_path / "skills.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(
            "pkg-skill/SKILL.md", "---\nname: pkg-skill\ndescription: x\nkit: scripts\n---\nbody\n"
        )
        for relative, content in _PACKAGE_KIT.items():
            bundle.writestr(f"pkg-skill/{relative}", content)
        bundle.writestr("pkg-skill/scripts/engine/__pycache__/report.pyc", "bytecode")

    catalog = SkillCatalog.discover(builtin_root=zipfile.Path(archive))

    assert sorted(file.relative for file in catalog.read_kit("pkg-skill").files) == sorted(
        _PACKAGE_KIT
    )


def test_the_kit_at_exactly_its_bounds_is_served(tmp_path: Path) -> None:
    """The bounds are inclusive: 128 files, 32 directories, and an entry 3 levels below the kit."""
    files = {f"scripts/d{number:02d}/x.py": "x\n" for number in range(30)}
    files["scripts/engine/rules/limits.py"] = "LIMIT = 7\n"
    files.update({f"scripts/top_{number:03d}.py": "x\n" for number in range(128 - len(files))})
    assert len(files) == 128
    global_root = tmp_path / "global"
    _write_skill(global_root, "full-skill", files)

    catalog = SkillCatalog.discover(global_root=global_root)

    assert [entry.name for entry in catalog.metadata] == ["full-skill"]
    assert len(catalog.read_kit("full-skill").files) == 128


# ---- each bound refuses the tree, and names itself ---------------------------------------------------


def _too_deep(skill: Path) -> None:
    (skill / "scripts" / "a" / "b" / "c").mkdir(parents=True)
    (skill / "scripts" / "a" / "b" / "c" / "deep.py").write_text("x\n", encoding="utf-8")


def _too_many_files(skill: Path) -> None:
    for number in range(128):
        (skill / "scripts" / f"extra_{number:03d}.py").write_text("x\n", encoding="utf-8")


def _too_many_directories(skill: Path) -> None:
    for number in range(33):
        (skill / "scripts" / f"extra{number:02d}").mkdir()


def _symlinked_file(skill: Path) -> None:
    os.symlink(skill / "scripts" / "run.py", skill / "scripts" / "link.py")


def _symlinked_directory(skill: Path) -> None:
    os.symlink(skill / "scripts" / "engine", skill / "scripts" / "linked")


def _symlinked_out_of_the_skill(skill: Path) -> None:
    outside = skill.parent / "outside"
    outside.mkdir()
    (outside / "x.py").write_text("x\n", encoding="utf-8")
    os.symlink(outside, skill / "scripts" / "linked")


def _hidden_file(skill: Path) -> None:
    (skill / "scripts" / ".secret.py").write_text("x\n", encoding="utf-8")


def _hidden_directory(skill: Path) -> None:
    (skill / "scripts" / ".cache").mkdir()
    (skill / "scripts" / ".cache" / "x.py").write_text("x\n", encoding="utf-8")


def _name_that_is_not_a_relative_posix_path(skill: Path) -> None:
    (skill / "scripts" / "templates" / "x\\..\\escape.py").write_text("x\n", encoding="utf-8")


_BOUNDS: list[tuple[str, Callable[[Path], None], str]] = [
    ("depth", _too_deep, "kit_extra: 'scripts/a/b/c/deep.py' is 4 levels below the kit directory"),
    ("file count", _too_many_files, "kit_extra: the kit carries more than 128 files"),
    (
        "directory count",
        _too_many_directories,
        "kit_extra: the kit carries more than 32 directories",
    ),
    ("symlinked file", _symlinked_file, "kit_extra: 'scripts/link.py' is a symlink"),
    ("symlinked directory", _symlinked_directory, "kit_extra: 'scripts/linked' is a symlink"),
    (
        "symlink out of the Skill",
        _symlinked_out_of_the_skill,
        "kit_extra: 'scripts/linked' is a symlink",
    ),
    ("hidden file", _hidden_file, "kit_extra: 'scripts/.secret.py' is hidden"),
    ("hidden directory", _hidden_directory, "kit_extra: 'scripts/.cache' is hidden"),
    (
        "path escape",
        _name_that_is_not_a_relative_posix_path,
        "kit_extra: 'scripts/templates/x\\..\\escape.py' is not a skill-relative POSIX path",
    ),
]


@pytest.mark.parametrize(
    ("damage", "refusal"),
    [(bound[1], bound[2]) for bound in _BOUNDS],
    ids=[bound[0] for bound in _BOUNDS],
)
def test_each_bound_refuses_the_tree_and_names_itself(
    tmp_path: Path, damage: Callable[[Path], None], refusal: str
) -> None:
    """The walk is one rule: ``read_kit`` states the refusal, and discovery stops serving the Skill.

    The Skill is served until its tree is damaged, so the same catalog shows what a Run's
    ``materialize_skill`` would be told of the live tree.
    """
    global_root = tmp_path / "global"
    skill = _write_skill(global_root, "pkg-skill", _PACKAGE_KIT)
    served = SkillCatalog.discover(global_root=global_root)
    assert [entry.name for entry in served.metadata] == ["pkg-skill"]

    damage(skill)

    with pytest.raises(ValueError) as refused:
        served.read_kit("pkg-skill")
    assert refusal in str(refused.value)
    assert [entry.name for entry in SkillCatalog.discover(global_root=global_root).metadata] == []


def test_the_byte_bounds_count_the_files_of_subdirectories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One file's size and the kit's total are measured over the whole tree."""
    global_root = tmp_path / "global"
    _write_skill(
        global_root,
        "pkg-skill",
        {"scripts/one.py": "1234\n", "scripts/engine/big.py": "123456789\n"},
    )
    catalog = SkillCatalog.discover(global_root=global_root)

    monkeypatch.setattr(skills_module, "_MAX_KIT_FILE_BYTES", 8)
    with pytest.raises(ValueError, match="kit_oversized: 'scripts/engine/big.py' is 10 bytes"):
        catalog.read_kit("pkg-skill")

    monkeypatch.setattr(skills_module, "_MAX_KIT_FILE_BYTES", 8 * 1024 * 1024)
    monkeypatch.setattr(skills_module, "_MAX_KIT_BYTES", 12)
    with pytest.raises(ValueError, match="kit_oversized: the kit is over 12 bytes"):
        catalog.read_kit("pkg-skill")
