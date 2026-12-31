# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The reading of a sealed page before it is delivered (ADR 0138): what an attach decides."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from dlightrag.agent_modules.artifacts.module import ArtifactsModule
from dlightrag.agent_modules.artifacts.reading import NO_READER, SecondReader
from dlightrag.agent_modules.artifacts.tools import AttachArtifactArgs
from dlightrag.application.answer.execution.driver import AgentRunDriver
from dlightrag.engine.agent.environment.access import AccessScheduler
from dlightrag.engine.agent.run.contract import (
    ENVIRONMENT,
    NO_FACTS,
    TOOL_USAGE,
    Hosts,
    RunFacts,
    Shape,
    bill_tool_usage,
)
from dlightrag.engine.agent.sealed_artifact import Reader, SealedArtifact
from dlightrag.engine.agent.tools.contracts import AgentTool, ToolResult, ToolRuntime
from dlightrag.engine.ai.capacity import CONTEXT_POLICY
from tests.support.host_sandbox import HostEnvironment
from tests.support.modules import PROFILE, run_services
from tests.support.scripted_model import USED, Reply, ScriptedModel
from tests.support.tool_helpers import recording_tool_runtime, tool_runtime

_BRIEF = "Find what is wrong with the report."
_PAGE = """<!doctype html><html><head><style>.off{display:none}</style>
<script>var boot = "words of the runtime";</script></head><body>
<section data-page="judgement"><h2>The shares are worth 136</h2>
<p>Less than a <b>tenth</b> of the price 284.53.</p></section>
<section data-page="workings" class="off"><h2>Workings</h2>
<details><summary>Basis</summary><p>Folded evidence.</p></details></section>
<section data-page="company" hidden><h2>The company</h2></section>
<script type="application/json" id="chart-1">{"title": "Words of a chart script"}</script>
</body></html>
"""
_QUOTING = {
    "words": "Less than a tenth of the price",
    "wrong": "136 is 48% of 284.53",
    "right": "less than half of the price",
}
_STRANGER = {"words": "words the page does not hold", "wrong": "no", "right": "no"}
_STOPPING = {"points": [_QUOTING], "retold": "The price is too high. Sell."}


def _workspace(tmp_path: Path) -> Path:
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "report.html").write_text(_PAGE, encoding="utf-8")
    (root / "case.json").write_text('{"case": 1}', encoding="utf-8")
    (tmp_path / "reader.md").write_text(_BRIEF, encoding="utf-8")
    (tmp_path / "gate.py").write_text(
        "import json\nprint(json.dumps({'claim': 'sealed', 'sealed': True, 'reasons': []}))\n",
        encoding="utf-8",
    )
    return root


def _attach_tool(
    tmp_path: Path,
    model: ScriptedModel | None,
    *,
    run_id: str = "run-1",
    trace: dict | None = None,
    briefs: tuple[str, ...] = ("reader.md",),
    scripts: dict[str, str] | None = None,
) -> AgentTool:
    """The tool as the Module binds it, over a Skill whose sealed ``case.json`` declares its readers."""
    hosts = Hosts.of() if model is None else Hosts.of(SecondReader(model, PROFILE))
    run = run_services(
        facts=RunFacts(owner_id="owner", run_id=run_id, session_id="session"),
        trace={} if trace is None else trace,
        hosts=hosts,
        access=AccessScheduler(),
        environment=HostEnvironment(tmp_path),
        artifacts_root=tmp_path / "artifacts",
        sealed_artifacts=(
            SealedArtifact(
                skill="sealed-report",
                name="case.json",
                gate=tmp_path / "gate.py",
                readers=tuple(
                    Reader(
                        tmp_path / brief,
                        tmp_path / scripts[brief] if scripts and brief in scripts else None,
                    )
                    for brief in briefs
                ),
            ),
        ),
    )
    bound = ArtifactsModule(available=True).bind(NO_FACTS, Shape(frozenset({ENVIRONMENT})), run)
    return bound.tools["attach_artifact"]()


async def _attach(
    tool: AgentTool, runtime: ToolRuntime | None = None, *, path: str = "report.html"
) -> ToolResult:
    arguments = AttachArtifactArgs(path=path, sources=["case.json"])
    return await tool.execute(arguments, runtime or tool_runtime())


def _published(result: ToolResult) -> bool:
    return not result.is_error and "artifact_attachment" in (result.details or {})


def _first_line(root: Path) -> str:
    return (root / "reading.md").read_text(encoding="utf-8").partition("\n")[0]


@pytest.mark.asyncio
async def test_the_first_attach_of_a_sealed_page_is_stopped_by_what_a_second_reader_found(
    tmp_path: Path,
) -> None:
    root = _workspace(tmp_path)
    model = ScriptedModel(_STOPPING)
    trace: dict = {}
    updates: list[ToolResult] = []

    result = await _attach(
        _attach_tool(tmp_path, model, trace=trace), recording_tool_runtime(updates)
    )

    assert result.is_error and result.details is None
    assert result.facts == {"review_returned": True}
    assert not any(update.details for update in updates)  # no file is recorded as attached
    for words in (*_QUOTING.values(), "The price is too high. Sell.", "reads it once more"):
        assert words in result.text_content
    assert _STRANGER["words"] not in result.text_content
    (asked,) = model.asked
    # what it reasons over a whole report is output too: it has the room every turn of a Run has
    assert asked.max_tokens == CONTEXT_POLICY.output_allowance(PROFILE, input_tokens=0)
    system, question = (message["content"] for message in asked.messages)
    assert system == _BRIEF and asked.tools == ()
    for words in ("worth 136", "Workings", "Folded evidence", "The company"):
        assert words in question
    assert "Words of a chart script" not in question and "words of the runtime" not in question
    assert result.text_content in (root / "reading.md").read_text(encoding="utf-8")
    assert result.effects.workspace_inventory is not None
    assert [fact.relative_path for fact in result.effects.workspace_inventory.upserts] == [
        "artifacts/reading.md"
    ]
    assert trace[TOOL_USAGE] == USED


@pytest.mark.asyncio
async def test_the_readers_read_side_by_side_and_each_ones_points_are_all_told(
    tmp_path: Path,
) -> None:
    _workspace(tmp_path)
    (tmp_path / "argument.md").write_text("Find what does not follow.", encoding="utf-8")
    argued = {"words": "Folded evidence", "wrong": "it settles nothing", "right": "leave it out"}
    told = {
        _BRIEF: _STOPPING,
        "Find what does not follow.": {
            "points": [
                {**_QUOTING, "words": "a tenth of the price", "wrong": "of which day"},
                argued,
            ],
            "retold": "Sell, for the price is too high.",
        },
    }
    model = ScriptedModel(lambda asked: told[asked.system])
    briefs = ("reader.md", "argument.md")

    result = await _attach(_attach_tool(tmp_path, model, briefs=briefs))

    assert result.is_error and "(3):" in result.text_content
    for wrong in (_QUOTING["wrong"], "of which day", "it settles nothing"):
        assert result.text_content.count(wrong) == 1
    assert "Sell, for the price is too high." in result.text_content
    assert {asked.system for asked in model.asked} == set(told)


@pytest.mark.asyncio
async def test_a_reader_that_gives_no_answer_leaves_what_the_other_found(tmp_path: Path) -> None:
    _workspace(tmp_path)
    (tmp_path / "argument.md").write_text("Find what does not follow.", encoding="utf-8")
    gone = RuntimeError("the provider is not there")
    model = ScriptedModel(lambda asked: _STOPPING if asked.system == _BRIEF else gone)
    briefs = ("argument.md", "reader.md")

    result = await _attach(_attach_tool(tmp_path, model, briefs=briefs))

    assert result.is_error and _QUOTING["wrong"] in result.text_content
    assert "argument.md" in result.text_content


@pytest.mark.asyncio
async def test_the_mended_page_is_read_once_more_by_the_first_reader_and_then_goes_out_unread(
    tmp_path: Path,
) -> None:
    root = _workspace(tmp_path)
    (tmp_path / "argument.md").write_text("Find what does not follow.", encoding="utf-8")
    model = ScriptedModel(lambda _asked: _STOPPING)
    tool = _attach_tool(tmp_path, model, briefs=("reader.md", "argument.md"))
    assert (await _attach(tool)).is_error
    assert _first_line(root).startswith("<!-- reading 1,")

    (root / "case.json").write_text('{"case": 2}', encoding="utf-8")  # mended and sealed again
    again = await _attach(tool)
    assert again.is_error and "This is the last reading" in again.text_content
    assert [asked.system for asked in model.asked][2:] == [_BRIEF]
    named = _first_line(root)
    assert named.startswith("<!-- reading 2,")

    for case in ('{"case": 3}', '{"case": 4}'):
        (root / "case.json").write_text(case, encoding="utf-8")
        assert _published(await _attach(tool))
    assert len(model.asked) == 3
    assert _first_line(root) != named  # it names the sealed artifact that went out


@pytest.mark.asyncio
async def test_a_page_attached_again_as_it_was_goes_out_with_what_the_readers_said_of_it(
    tmp_path: Path,
) -> None:
    _workspace(tmp_path)
    model = ScriptedModel(_STOPPING)
    tool = _attach_tool(tmp_path, model)
    assert (await _attach(tool)).is_error
    assert _published(await _attach(tool)) and len(model.asked) == 1


@pytest.mark.asyncio
async def test_a_replayed_call_is_stopped_again_without_a_second_question(tmp_path: Path) -> None:
    _workspace(tmp_path)
    model = ScriptedModel(_STOPPING)
    tool = _attach_tool(tmp_path, model)
    runtime = tool_runtime()

    first = await _attach(tool, runtime)
    replayed = await _attach(tool, runtime)

    assert replayed.is_error and replayed.text_content == first.text_content
    assert len(model.asked) == 1


@pytest.mark.asyncio
async def test_a_later_run_reads_again_only_where_the_sealed_artifact_is_another(
    tmp_path: Path,
) -> None:
    root = _workspace(tmp_path)
    model = ScriptedModel(_STOPPING)
    await _attach(_attach_tool(tmp_path, model))

    assert _published(await _attach(_attach_tool(tmp_path, model, run_id="run-2")))
    assert len(model.asked) == 1

    (root / "case.json").write_text('{"case": "another"}', encoding="utf-8")
    assert (await _attach(_attach_tool(tmp_path, model, run_id="run-3"))).is_error
    assert len(model.asked) == 2


@pytest.mark.asyncio
async def test_a_reading_that_finds_nothing_lets_the_page_go_out(tmp_path: Path) -> None:
    _workspace(tmp_path)
    model = ScriptedModel({"points": [], "retold": "The price is too high. Sell."})
    tool = _attach_tool(tmp_path, model)

    result = await _attach(tool)

    assert _published(result)
    assert "nothing stopped them" in result.text_content
    assert "The price is too high. Sell." in result.text_content
    assert _published(await _attach(tool))
    assert len(model.asked) == 1


@pytest.mark.asyncio
async def test_points_that_all_quote_nothing_on_the_page_are_asked_for_again(
    tmp_path: Path,
) -> None:
    _workspace(tmp_path)
    model = ScriptedModel({"points": [_STRANGER], "retold": "Sell."}, _STOPPING)

    result = await _attach(_attach_tool(tmp_path, model))

    assert result.is_error and _QUOTING["wrong"] in result.text_content
    assert len(model.asked) == 2


@pytest.mark.asyncio
async def test_a_quote_that_is_not_on_the_page_costs_no_second_question_and_no_other_point(
    tmp_path: Path,
) -> None:
    _workspace(tmp_path)
    model = ScriptedModel(
        {"points": [_STRANGER, _QUOTING], "retold": "The price is too high. Sell."}
    )

    result = await _attach(_attach_tool(tmp_path, model))

    assert result.is_error and len(model.asked) == 1
    stopped, _, apart = result.text_content.partition("do not stand on the page")
    assert "(1):" in stopped and _QUOTING["wrong"] in stopped and _STRANGER["words"] not in stopped
    # what it quoted loosely is told apart, and goes on counting
    assert f'2. "{_STRANGER["words"]}"' in apart


@pytest.mark.parametrize(
    ("printed", "quoted"),
    [
        (
            "Margin fell \u221221.2% in \u201cQ3\u201d \u2014 management\u2019s 2025\u20132026 view.",
            'Margin fell -21.2% in "Q3" - management\'s 2025-2026 view.',
        ),
        ("（2025\u20102026）收入：１００，利润；20！", "(2025-2026)收入:100,利润;20!"),
    ],
)
@pytest.mark.asyncio
async def test_a_quote_is_found_whatever_marks_the_page_or_the_reader_writes_it_with(
    tmp_path: Path, printed: str, quoted: str
) -> None:
    root = _workspace(tmp_path)
    (root / "report.html").write_text(
        f"<!doctype html><html><body><section data-page='judgement'><p>{printed}</p></section></body></html>",
        encoding="utf-8",
    )
    model = ScriptedModel(
        {"points": [{"words": quoted, "wrong": "off by ten", "right": "x"}], "retold": "Sell."}
    )

    result = await _attach(_attach_tool(tmp_path, model))

    assert result.is_error and "off by ten" in result.text_content
    assert "do not stand on the page" not in result.text_content and len(model.asked) == 1


@pytest.mark.asyncio
async def test_a_page_goes_out_where_no_quote_of_a_reader_is_on_it_however_often_it_is_asked(
    tmp_path: Path,
) -> None:
    from dlightrag.engine.agent.inquiry import REPAIRS

    _workspace(tmp_path)
    model = ScriptedModel(*([{"points": [_STRANGER], "retold": "Sell."}] * (1 + REPAIRS)))

    result = await _attach(_attach_tool(tmp_path, model))

    assert _published(result) and NO_READER in result.text_content


@pytest.mark.asyncio
async def test_a_partial_reader_pass_discloses_the_unread_brief_and_keeps_a_second_reading(
    tmp_path: Path,
) -> None:
    root = _workspace(tmp_path)
    (tmp_path / "argument.md").write_text("Find what does not follow.", encoding="utf-8")
    failed = RuntimeError("timeout")
    call_count = 0

    def reply(asked):
        nonlocal call_count
        call_count += 1
        if asked.system == _BRIEF and call_count <= 2:
            return failed
        if asked.system == _BRIEF:
            return _STOPPING
        return {"points": [], "retold": "Sell because the price is high."}

    model = ScriptedModel(reply)
    tool = _attach_tool(tmp_path, model, briefs=("reader.md", "argument.md"))

    # Reading 1: reader.md fails while argument.md returns no points -> fail-open delivery,
    # but explicitly discloses that reader.md gave no answer instead of claiming all readers passed.
    first = await _attach(tool)
    assert _published(first)
    assert "only partly read" in first.text_content
    assert "reader.md" in first.text_content
    assert "from first to last and nothing stopped them" not in first.text_content
    record_text = (root / "reading.md").read_text(encoding="utf-8")
    assert record_text.startswith("<!-- reading 1,")
    assert "reader.md" in record_text

    # Re-attaching the exact same sealed artifact does not re-read.
    same = await _attach(tool)
    assert _published(same) and len(model.asked) == 2

    # Editing and sealing a new artifact within the same Run still gets reading 2 (not exhausted!).
    (root / "case.json").write_text('{"case": 2}', encoding="utf-8")
    second = await _attach(tool)
    assert second.is_error and _QUOTING["wrong"] in second.text_content
    assert _first_line(root).startswith("<!-- reading 2,")


@pytest.mark.parametrize(
    "replies",
    [None, (RuntimeError("the provider is not there"),), ("No answer in shape.",)],
    ids=["no-model", "provider", "shape"],
)
@pytest.mark.asyncio
async def test_a_page_goes_out_as_before_where_no_second_reader_is_to_be_had(
    tmp_path: Path, replies: tuple[Reply, ...] | None
) -> None:
    root = _workspace(tmp_path)
    model = None if replies is None else ScriptedModel(*replies)

    result = await _attach(_attach_tool(tmp_path, model))

    assert _published(result)
    assert NO_READER in result.text_content
    assert not (root / "reading.md").exists()


@pytest.mark.asyncio
async def test_only_an_html_page_that_ships_with_the_sealed_artifact_is_read(
    tmp_path: Path,
) -> None:
    root = _workspace(tmp_path)
    (root / "report.md").write_text("Less than a tenth of the price.", encoding="utf-8")
    model = ScriptedModel(_STOPPING)
    tool = _attach_tool(tmp_path, model)

    assert _published(await _attach(tool, path="report.md"))
    alone = await tool.execute(AttachArtifactArgs(path="report.html"), tool_runtime())
    assert _published(alone)

    assert model.asked == []
    child = Shape(frozenset({ENVIRONMENT}), child=True)
    assert ArtifactsModule(available=True).declare(NO_FACTS, child).tools == ()


@pytest.mark.asyncio
async def test_the_runs_usage_takes_in_what_its_tools_billed() -> None:
    """The Session records the turns of agents only, so a tool's own call is added from the trace."""
    trace: dict = {}
    bill_tool_usage(trace, {"input_tokens": 7, "output_tokens": 2})
    bill_tool_usage(trace, {"input_tokens": 1})
    driver = object.__new__(AgentRunDriver)
    driver._operations = [{"usage": {"input_tokens": 100}}]  # pyright: ignore[reportPrivateUsage]
    driver._prepared = SimpleNamespace(trace=trace)  # type: ignore[assignment]  # pyright: ignore[reportPrivateUsage]
    driver._active_usage_floor = None  # pyright: ignore[reportPrivateUsage]
    driver._context = SimpleNamespace(  # type: ignore[assignment]  # pyright: ignore[reportPrivateUsage]
        session=SimpleNamespace(owner_id="owner", run_id="run"),
        store=SimpleNamespace(list_child_sessions=AsyncMock(return_value=())),
    )

    usage = await driver.partial_usage()

    assert usage is not None
    assert usage["usage_details"] == {"input_tokens": 108, "output_tokens": 2}
    assert usage["inclusive_usage_details"] == usage["usage_details"]


_NUMBERS_BRIEF = "Find the number its own reason does not carry."
_STATES = """\
import json, sys

for name, value in json.loads(open(sys.argv[1], encoding="utf-8").read()).items():
    print(f"- `{name}` {value}\\n  Reason: 照上一年 for {name}.")
"""
_WITH_NUMBERS = {
    "briefs": ("reader.md", "numbers.md"),
    "scripts": {"numbers.md": "numbers.py"},
}
_FAULTED = {
    "points": [{"words": "`growth` 3%", "wrong": "`growth` is not carried", "right": "a filing"}],
    "retold": "The numbers are given.",
}
_SILENT = {"points": [], "retold": "Sell, the page says."}


def _numbers_workspace(tmp_path: Path, script: str = _STATES) -> Path:
    root = _workspace(tmp_path)
    (tmp_path / "numbers.md").write_text(_NUMBERS_BRIEF, encoding="utf-8")
    (tmp_path / "numbers.py").write_text(script, encoding="utf-8")
    _type(root, growth="3%", margin="20%", payout="40%")
    return root


def _type(root: Path, **numbers: str) -> None:
    (root / "case.json").write_text(json.dumps(numbers), encoding="utf-8")


@pytest.mark.asyncio
async def test_a_reader_with_a_script_is_given_what_it_prints_of_the_sealed_artifact(
    tmp_path: Path,
) -> None:
    root = _numbers_workspace(tmp_path)
    model = ScriptedModel(lambda asked: _FAULTED if asked.system == _NUMBERS_BRIEF else _SILENT)

    result = await _attach(_attach_tool(tmp_path, model, **_WITH_NUMBERS))

    given = {asked.system: asked.text for asked in model.asked}
    assert given[_NUMBERS_BRIEF].startswith("- `growth` 3%\n  Reason: 照上一年 for growth.")
    assert "worth 136" in given[_BRIEF] and "worth 136" not in given[_NUMBERS_BRIEF]
    # its quote stands in what it was given, not on the page
    assert result.is_error and "mend: a filing" in result.text_content
    assert "do not stand on the page" not in result.text_content
    # the argument is retold by the reader of the page
    assert "Sell, the page says." in result.text_content
    assert "The numbers are given." not in result.text_content
    kept = (root / "reading-numbers.md").read_text(encoding="utf-8")
    assert kept.endswith(given[_NUMBERS_BRIEF] + "\n")
    assert result.effects.workspace_inventory is not None
    assert [fact.relative_path for fact in result.effects.workspace_inventory.upserts] == [
        "artifacts/reading-numbers.md",
        "artifacts/reading.md",
    ]


@pytest.mark.parametrize(
    "second", [_SILENT, RuntimeError("the provider is not there")], ids=["silent", "unread"]
)
@pytest.mark.asyncio
async def test_a_number_that_moved_without_a_point_stops_the_second_attach_once(
    tmp_path: Path, second: Reply
) -> None:
    root = _numbers_workspace(tmp_path)
    replies: dict[str, Reply] = {_BRIEF: _SILENT, _NUMBERS_BRIEF: _FAULTED}
    model = ScriptedModel(lambda asked: replies[asked.system])
    tool = _attach_tool(tmp_path, model, **_WITH_NUMBERS)
    assert (await _attach(tool)).is_error

    replies[_BRIEF] = second
    _type(root, growth="4%", margin="25%", tax_rate="21%")  # payout is gone
    result = await _attach(tool)

    assert result.is_error
    assert "No point of a reader stopped it. This is the last reading" in result.text_content
    for moved in (
        "- `margin`\n  was: 20%\n  now: 25%",
        "- `payout`\n  was: 40%\n  now: (not there)",
        "- `tax_rate`\n  was: (not there)\n  now: 21%",
    ):
        assert moved in result.text_content
    assert "- `growth`" not in result.text_content  # a point had named it
    assert [asked.system for asked in model.asked][2:] == [_BRIEF]

    _type(root, growth="5%", margin="30%", tax_rate="25%")
    assert _published(await _attach(tool)) and len(model.asked) == 3


@pytest.mark.asyncio
async def test_a_number_a_point_had_named_may_move(tmp_path: Path) -> None:
    root = _numbers_workspace(tmp_path)
    model = ScriptedModel(lambda asked: _FAULTED if asked.system == _NUMBERS_BRIEF else _SILENT)
    tool = _attach_tool(tmp_path, model, **_WITH_NUMBERS)
    assert (await _attach(tool)).is_error

    _type(root, growth="4%", margin="20%", payout="40%")
    result = await _attach(tool)

    assert _published(result) and "nothing stopped them" in result.text_content


@pytest.mark.parametrize(
    "script",
    ["raise SystemExit('no such field')", "pass", "print('word ' * 3_000_000)"],
    ids=["fails", "prints-nothing", "too-long"],
)
@pytest.mark.asyncio
async def test_a_script_that_makes_no_text_leaves_the_other_readers_points(
    tmp_path: Path, script: str
) -> None:
    root = _numbers_workspace(tmp_path, script)
    model = ScriptedModel(_STOPPING)

    result = await _attach(_attach_tool(tmp_path, model, **_WITH_NUMBERS))

    assert result.is_error and _QUOTING["wrong"] in result.text_content
    assert "no answer came back from numbers.md" in result.text_content
    assert [asked.system for asked in model.asked] == [_BRIEF]
    assert (root / "reading-numbers.md").exists() == script.startswith("print")


@pytest.mark.asyncio
async def test_moved_detection_uses_exact_identifiers_in_points_only(tmp_path: Path) -> None:
    """Prefix-overlapping names (`operating.revenue` vs `operating.revenue.cloud`) and short names
    (`pe`, `ev`) appearing in boilerplate or `retold` never falsely suppress movement detection."""
    root = _numbers_workspace(tmp_path)
    _type(
        root,
        **{
            "operating.revenue": "100",
            "operating.revenue.cloud": "40",
            "pe": "15x",
            "ev": "120",
        },
    )
    faulted = {
        "points": [
            {
                "words": "`operating.revenue.cloud` 40",
                "wrong": "`operating.revenue.cloud` is off",
                "right": "verify cloud revenue",
            }
        ],
        # Mentions `pe` and `ev` in `retold` (and boilerplate contains "never", "type", "kept"),
        # NOT in any reader point.
        "retold": "The pe and ev multiples look high; operating.revenue looks fine.",
    }
    replies: dict[str, Reply] = {_BRIEF: _SILENT, _NUMBERS_BRIEF: faulted}
    model = ScriptedModel(lambda asked: replies[asked.system])
    tool = _attach_tool(tmp_path, model, **_WITH_NUMBERS)
    assert (await _attach(tool)).is_error

    replies[_BRIEF] = _SILENT
    _type(
        root,
        **{
            "operating.revenue": "110",
            "operating.revenue.cloud": "45",
            "pe": "18x",
            "ev": "135",
        },
    )
    result = await _attach(tool)

    assert result.is_error
    assert "- `operating.revenue`\n  was: 100\n  now: 110" in result.text_content
    assert "- `pe`\n  was: 15x\n  now: 18x" in result.text_content
    assert "- `ev`\n  was: 120\n  now: 135" in result.text_content
    assert "- `operating.revenue.cloud`" not in result.text_content


@pytest.mark.parametrize(
    ("text", "name", "expected"),
    [
        ("指标operating.revenue变化", "operating.revenue", True),
        ("将wacc改为9%", "wacc", True),
        ("wacc的假设偏低", "wacc", True),
        ("scenarios[0].revenue", "revenue", False),
        ("scenarios[0]/revenue", "revenue", False),
        ("operating.revenue.cloud", "operating.revenue", False),
        ("毛利率偏高", "毛利率", False),
    ],
)
def test_names_identifier_handles_cjk_boundaries_and_bracket_member_access(
    text: str, name: str, expected: bool
) -> None:
    from dlightrag.agent_modules.artifacts.reading import _names_identifier

    assert _names_identifier(text, name) is expected
