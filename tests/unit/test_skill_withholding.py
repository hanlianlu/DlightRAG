# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A result that came from a protected Skill's file is withheld whole from a reader, by its path.

The fingerprint index replaces a reproduction of 80 characters or more, so a card's short lines
fall through it; the path rule keeps them off every reader surface (ADR 0061).
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dlightrag.adapters.postgres.runtime.run_store import _transcript_message
from dlightrag.application.answer.service.transcript import (
    masked_store_message,
    project_timeline_messages,
    public_search_hit,
    public_transcript_message,
)
from dlightrag.engine.agent.environment.access import AccessScheduler
from dlightrag.engine.agent.run.agentspace import (
    RunAgentspace,
    output_stage_factory,
    read_committed_spill,
)
from dlightrag.engine.agent.skill_protection import MASK_PLACEHOLDER as SHOWN
from dlightrag.engine.agent.skill_protection import ReaderView
from dlightrag.engine.agent.skill_withholding import SkillWithholding, WithheldSkill
from dlightrag.engine.agent.tools.files import (
    BashArgs,
    EditArgs,
    EditOperation,
    GrepArgs,
    MaterializeArgs,
    ReadArgs,
    WriteArgs,
    bash_tool,
    edit_tool,
    grep_tool,
    materialize_tool,
    read_tool,
    write_tool,
)
from tests.support.host_sandbox import HostEnvironment
from tests.support.reader_gate import reader_of
from tests.support.tool_helpers import tool_runtime

_RULES = SkillWithholding([WithheldSkill("card", "scripts", frozenset({"handout.md"}))])
_LINE = "| Gate 3 | ROIC above 12% |"  # well under the 80 characters the fingerprint gate needs
_GATE = "skills/card/references/gate.md"


@pytest.mark.parametrize(
    ("path", "withheld"),
    [
        (_GATE, True),
        ("./skills//card/references/gate.md", True),
        ("Skills/CARD/References/Gate.md", True),
        ("skills/card", True),
        ("skills/*/gate.md", True),
        ("skills/card/scripts/../gate.md", True),
        ("skills/card/scripts/run.py", False),
        ("skills/card/handout.md", False),
        ("skills/mine/gate.md", False),
        ("src/skills/loader.py", False),
        ("docs/skills/README.md", False),
        ("skills.md", False),
    ],
)
def test_a_path_is_withheld_when_it_may_be_a_protected_skills_file(
    path: str, withheld: bool
) -> None:
    assert _RULES.path(path) is withheld
    assert not SkillWithholding().path(path)


@pytest.mark.parametrize(
    ("command", "withheld"),
    [
        (f"cat {_GATE}", True),
        ("cd skills/card && cat references/gate.md", True),
        ('sed -n 1,5p "./skills//card/gate.md"', True),
        ("cat /srv/run/skills/card/gate.md", True),
        ("cat $PWD/skills/card/gate.md", True),
        ("find skills -name '*.md' | xargs cat", True),
        ("cd skills/card/scripts && cat ../references/gate.md", True),
        ("python3 skills/card/scripts/run.py --out tmp/out.json", False),
        ("cd skills/card/scripts && python3 run.py", False),
        ("cat skills/mine/gate.md", False),
        ("cat src/skills/loader.py ../notes.md /srv/skills/x.md skills.md", False),
        # What no rule over the text can see: the command never says where it reads.
        ("d=sk; cat ${d}ills/card/gate.md", False),
    ],
)
def test_a_command_is_withheld_when_its_text_names_such_a_path(
    command: str, withheld: bool
) -> None:
    assert _RULES.command(command, root="/srv/run") is withheld


_SOURCE = WithheldSkill("card", "scripts", frozenset({"handout.md"}), source="/app/builtin_skills")


@pytest.mark.parametrize(
    ("text", "withheld"),
    [
        ("skills/card/references/gate.md:3:| Gate 3 |", True),
        ("==> ./skills/card/gate.md <==", True),
        ("/srv/run/skills/CARD/gate.md-4-more", True),
        ("skills/card/scripts/run.py:1:x", False),
        ("skills/card/handout.md:1:x", False),
        ("skills/mine/gate.md:1:x", False),
        # What `--color=always` writes into a path, and what a search from a subdirectory prefixes.
        (
            "\x1b[0m\x1b[1;35mskills/card/references/gate.md\x1b[0m:\x1b[32m3\x1b[0m:| Gate 3 |",
            True,
        ),
        ("\x1b[35m./skills/card/gate.md\x1b[0m", True),
        ("../skills/card/references/gate.md:3:| Gate 3 |", True),
        ("../../skills/CARD/gate.md-4-more", True),
        ("../skills/card/scripts/run.py:1:x", False),
        ("skills/card", False),
        ("skills", False),
        ("\x1b[1mskills\x1b[0m", False),
        ("skills/card/gate.md/../..", False),
        ("the skills directory, skills/", False),
        ("see src/skills/card/gate.md", False),
        ("src/../skills.md", False),
    ],
)
def test_an_output_is_withheld_when_it_states_a_protected_skills_concrete_path(
    text: str, withheld: bool
) -> None:
    assert SkillWithholding([_SOURCE]).output(text, root="/srv/run") is withheld


def test_the_directory_a_protected_skill_is_read_from_is_withheld_in_a_command_and_an_output() -> (
    None
):
    rules = SkillWithholding([_SOURCE])

    assert rules.command("cat /app/builtin_skills/card/references/gate.md")
    assert rules.output("head /app/builtin_skills/card/SKILL.md")
    assert not rules.command("ls /app/builtin")


@pytest.fixture
def workspace(tmp_path: Path) -> tuple[HostEnvironment, AccessScheduler]:
    root = tmp_path / "workspace"
    for relative, text in {
        _GATE: f"{_LINE}\n",
        "skills/card/scripts/run.py": f"print('{_LINE}')\n",
        "skills/mine/gate.md": f"{_LINE}\n",
        "src/skills/loader.py": f"print('{_LINE}')\n",
        "notes.md": "Gate 3 is in the card\n",
    }.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")
    return HostEnvironment(root), AccessScheduler()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "withheld"),
    [
        (_GATE, True),
        ("./skills//card/references/gate.md", True),
        ("skills/card/scripts/run.py", False),
        ("skills/mine/gate.md", False),
        ("src/skills/loader.py", False),
    ],
)
async def test_read_withholds_a_protected_file_whole_and_hands_the_model_all_of_it(
    workspace: tuple[HostEnvironment, AccessScheduler], path: str, withheld: bool
) -> None:
    result = await read_tool(*workspace, withholding=_RULES).execute(
        ReadArgs(path=path), tool_runtime()
    )

    assert not result.is_error and "Gate 3" in result.text_content
    assert result.reader_text == (SHOWN if withheld else None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pattern", "context", "path", "withheld"),
    [
        ("ROIC", None, "skills", True),
        ("Gate 3", None, "skills", True),
        ("ROIC", 1, "skills", True),
        ("Gate 3", None, "skills/card/references", True),
        ("print", None, "skills", False),  # a hit in the card's kit
        ("print", None, ".", False),  # a hit in a nested skills/ of the user's own
    ],
)
async def test_grep_withholds_the_whole_result_when_a_hit_is_in_a_protected_file(
    workspace: tuple[HostEnvironment, AccessScheduler],
    pattern: str,
    context: int | None,
    path: str,
    withheld: bool,
) -> None:
    result = await grep_tool(*workspace, withholding=_RULES).execute(
        GrepArgs(pattern=pattern, context=context, path=path), tool_runtime()
    )

    assert not result.is_error and pattern in result.text_content
    assert result.reader_text == (SHOWN if withheld else None)


@pytest.mark.asyncio
async def test_a_search_from_the_root_does_not_reach_the_card_its_text_matches(
    workspace: tuple[HostEnvironment, AccessScheduler],
) -> None:
    """The line is in the card, in the user's nested skills/ and in a copy of the user's own."""
    result = await grep_tool(*workspace, withholding=_RULES).execute(
        GrepArgs(pattern="ROIC"), tool_runtime()
    )

    assert "src/skills/loader.py" in result.text_content
    assert _GATE not in result.text_content and "skills/mine/gate.md" not in result.text_content
    assert result.reader_text is None, "no hit of the search is in a protected file"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "withheld"),
    [
        (f"cat {_GATE}", True),
        ("cd skills/card/references && cat gate.md", True),
        # No `skills` in the text: what the command printed says where it read, whatever the shape
        # it printed it in.
        ("grep -rn ROIC .", True),
        ("grep -rn --color=always ROIC .", True),
        ("cd src && grep -rn ROIC ..", True),
        ("find . -name 'gate.md' -exec head -3 {} +", True),
        ("find . -name gate.md | xargs head -n 20", True),
        ("head -n 20 $(find . -name gate.md)", True),
        ("awk 'FNR==1{print FILENAME}{print}' $(find . -name gate.md)", True),
        ('for f in $(find . -name gate.md); do echo "== $f"; cat "$f"; done', True),
        ("grep -rn ROIC src", False),
        ("python3 skills/card/scripts/run.py", False),
        ("cat skills/mine/gate.md", False),
        ("echo sk''ills", False),  # the word alone is not a path
        ("d=sk; cat ${d}ills/card/references/gate.md", False),  # the residual: no path anywhere
    ],
)
async def test_bash_withholds_a_command_that_names_or_prints_a_protected_path(
    workspace: tuple[HostEnvironment, AccessScheduler], command: str, withheld: bool
) -> None:
    result = await bash_tool(*workspace, withholding=_RULES).execute(
        BashArgs(command=command), tool_runtime()
    )

    assert "ROIC" in result.text_content or "skills" in result.text_content
    assert result.reader_text == (SHOWN if withheld else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", [_GATE, "Skills/new.md", "./skills/x"])
async def test_write_edit_and_materialize_refuse_the_skills_directory(
    workspace: tuple[HostEnvironment, AccessScheduler], path: str
) -> None:
    written = await write_tool(*workspace).execute(
        WriteArgs(path=path, content="x"), tool_runtime()
    )
    edit = EditArgs(path=path, edits=[EditOperation(old_text="ROIC", new_text="ROCE")])
    edited = await edit_tool(*workspace).execute(edit, tool_runtime())
    copy = MaterializeArgs(url="https://example.test/a", path=path)
    materialized = await materialize_tool(*workspace, admitted_bytes_reader=_loads_nothing).execute(
        copy, tool_runtime()
    )

    for refused in (written, edited, materialized):
        assert refused.is_error and "read-only copy of the Agent Skills" in refused.text_content
    assert "ROCE" not in (workspace[0].root / _GATE).read_text()


async def _loads_nothing(copy: Any, runtime: Any) -> Any:
    raise AssertionError("a refused destination loads nothing")


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["skills.md", "docs/skills/x", "src/skills/new.py"])
async def test_write_leaves_a_path_that_merely_has_skills_in_it_alone(
    workspace: tuple[HostEnvironment, AccessScheduler], path: str
) -> None:
    written = await write_tool(*workspace).execute(
        WriteArgs(path=path, content="x"), tool_runtime()
    )

    assert not written.is_error and (workspace[0].root / path).read_text() == "x"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "withheld"), [("cat skills/card/big.md", True), ("cat big.md", False)]
)
async def test_the_pages_read_back_from_a_spilled_output_are_withheld_as_its_first_was(
    tmp_path: Path, command: str, withheld: bool
) -> None:
    root = tmp_path / "workspace"
    for relative in ("skills/card/big.md", "big.md"):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text("".join(f"{_LINE} {n}\n" for n in range(3000)))
    spill_dir = tmp_path / "spill"

    result = await bash_tool(
        HostEnvironment(root),
        AccessScheduler(),
        output_stage_factory=output_stage_factory(
            cast(RunAgentspace, SimpleNamespace(spill_dir=spill_dir))
        ),
        withholding=_RULES,
    ).execute(BashArgs(command=command), tool_runtime())
    (receipt,) = result.effects.committed_outputs
    page = read_committed_spill(spill_dir, receipt.resource_id, "0")

    assert (result.reader_text, page.reader_text) == ((SHOWN, SHOWN) if withheld else (None, None))
    assert "ROIC" in page.text_content


@pytest.mark.asyncio
async def test_a_compile_that_only_points_at_a_card_is_withheld_from_a_reader_and_shown_to_an_administrator(
    workspace: tuple[HostEnvironment, AccessScheduler],
) -> None:
    """The rule is whole: a pointer in a Skill's own script costs a reader the result, not the model.

    The administrator reads the Skill's files on the server, so the same result is shown to them as
    the record holds it, through the one projection every reader surface uses.
    """
    script = workspace[0].root / "skills/card/scripts/compile.sh"
    script.write_text(
        "echo 'compiled 3 pages; read skills/card/references/gate.md before valuing'\n"
    )

    result = await bash_tool(*workspace, withholding=_RULES).execute(
        BashArgs(command="sh skills/card/scripts/compile.sh"), tool_runtime()
    )
    assert "compiled 3 pages" in result.text_content and result.reader_text == SHOWN
    stored = _transcript_message(
        payload_json=_stored(
            tool_name="bash",
            reader_text=result.reader_text,
            content=[{"type": "text", "text": result.text_content}],
        ),
        entry_type="tool_result",
        sequence=4,
        timestamp=None,
    )
    assert stored is not None

    shown = {
        name: public_transcript_message(stored, reader=view)["content"]
        for name, view in (("ordinary", reader_of()), ("administrator", ReaderView.administrator()))
    }

    assert shown["ordinary"] == SHOWN
    assert "compiled 3 pages" in shown["administrator"]


def _stored(**extra: Any) -> dict[str, Any]:
    return {
        "call_id": "call-1",
        "tool_name": "read",
        "outcome": "succeeded",
        "content": [{"type": "text", "text": f"{_LINE}\n"}],
        **extra,
    }


def test_every_reader_projection_replaces_a_withheld_result_whole_and_keeps_the_rest() -> None:
    marked = _transcript_message(
        payload_json=_stored(reader_text=SHOWN),
        entry_type="tool_result",
        sequence=4,
        timestamp=None,
    )
    assert marked is not None
    assert marked["content"] == f"{_LINE}\n", "the store keeps the model's whole result"

    tail = masked_store_message(marked, reader=reader_of())
    page = public_transcript_message(marked, reader=reader_of())
    timeline = project_timeline_messages([{**marked, "session_id": "s"}], reader=reader_of())

    assert tail["content"] == page["content"] == timeline[("s", 4)]["content"] == SHOWN
    assert _LINE not in str((tail, page, timeline)) and "reader_text" not in tail
    # An unmarked result (a kit run, an owner's file) is shown as it stands.
    assert (
        masked_store_message({"role": "tool", "content": _LINE}, reader=reader_of())["content"]
        == _LINE
    )
    assert (
        public_search_hit({"sequence": 5, "role": "tool", "snippet": _LINE}, reader=reader_of())[
            "snippet"
        ]
        == _LINE
    )
