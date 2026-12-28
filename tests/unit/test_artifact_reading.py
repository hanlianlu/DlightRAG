# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The reading of a sealed page before it is delivered (ADR 0138): what an attach decides."""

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
from dlightrag.engine.agent.sealed_artifact import SealedArtifact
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
_PARTIAL_STOPPING = {"points": [_QUOTING, _STRANGER], "retold": "The price is too high. Sell."}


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
                readers=tuple(tmp_path / brief for brief in briefs),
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
async def test_the_readers_read_side_by_side_and_what_two_of_them_name_is_told_once(
    tmp_path: Path,
) -> None:
    _workspace(tmp_path)
    (tmp_path / "argument.md").write_text("Find what does not follow.", encoding="utf-8")
    argued = {"words": "Folded evidence", "wrong": "it settles nothing", "right": "leave it out"}
    told = {
        _BRIEF: _STOPPING,
        "Find what does not follow.": {
            "points": [{**_QUOTING, "words": "a tenth of the price"}, argued],
            "retold": "Sell, for the price is too high.",
        },
    }
    model = ScriptedModel(lambda asked: told[asked.system])
    briefs = ("reader.md", "argument.md")

    result = await _attach(_attach_tool(tmp_path, model, briefs=briefs))

    assert result.is_error and "(2):" in result.text_content
    assert result.text_content.count(_QUOTING["wrong"]) == 1
    assert "it settles nothing" in result.text_content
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
async def test_a_partial_ungrounded_point_triggers_a_repair_turn_instead_of_being_silently_dropped(
    tmp_path: Path,
) -> None:
    _workspace(tmp_path)
    repaired_second = {
        "words": "Folded evidence.",
        "wrong": "contradicts the header",
        "right": "align with header",
    }
    model = ScriptedModel(
        _PARTIAL_STOPPING,
        {"points": [_QUOTING, repaired_second], "retold": "The price is too high. Sell."},
    )

    result = await _attach(_attach_tool(tmp_path, model))

    assert result.is_error and "(2):" in result.text_content
    assert _QUOTING["wrong"] in result.text_content
    assert repaired_second["wrong"] in result.text_content
    assert len(model.asked) == 2
    # The repair prompt names the unquoted phrase so the model can fix it rather than dropping it.
    repair_prompt = model.asked[1].messages[-1]["content"]
    assert _STRANGER["words"] in repair_prompt


@pytest.mark.asyncio
async def test_unicode_minus_dashes_and_curly_quotes_match_ascii_quotes_without_repair(
    tmp_path: Path,
) -> None:
    root = _workspace(tmp_path)
    (root / "report.html").write_text(
        "<!doctype html><html><body><section data-page='judgement'>"
        "<p>Margin fell \u221221.2% in \u201cQ3\u201d \u2014 management\u2019s 2025\u20132026 view.</p>"
        "</section></body></html>",
        encoding="utf-8",
    )
    ascii_point = {
        "words": 'Margin fell -21.2% in "Q3" - management\'s 2025-2026 view.',
        "wrong": "actual decline was -12.1%",
        "right": "state -12.1%",
    }
    model = ScriptedModel({"points": [ascii_point], "retold": "Negative margin swing."})

    result = await _attach(_attach_tool(tmp_path, model))

    assert result.is_error and "actual decline was -12.1%" in result.text_content
    assert len(model.asked) == 1


@pytest.mark.asyncio
async def test_fullwidth_cjk_punctuation_and_unicode_hyphens_match_ascii_without_repair(
    tmp_path: Path,
) -> None:
    root = _workspace(tmp_path)
    (root / "report.html").write_text(
        "<!doctype html><html><body><section data-page='judgement'>"
        "<p>（2025\u20102026\u20112027\u20122028\u20152029）收入：100，利润；20！增长？</p>"
        "</section></body></html>",
        encoding="utf-8",
    )
    ascii_point = {
        "words": "(2025-2026-2027-2028-2029)收入:100,利润;20!增长?",
        "wrong": "numbers swapped",
        "right": "verify revenue and profit",
    }
    model = ScriptedModel({"points": [ascii_point], "retold": "Mismatch in Chinese table."})

    result = await _attach(_attach_tool(tmp_path, model))

    assert result.is_error and "numbers swapped" in result.text_content
    assert len(model.asked) == 1


@pytest.mark.asyncio
async def test_exhausted_repairs_preserve_grounded_points_instead_of_discarding_all(
    tmp_path: Path,
) -> None:
    """When a reader returns grounded errors alongside an ungrounded quote and fails to fix the
    ungrounded quote across all repair turns, the verified grounded points still stop the attach."""
    from dlightrag.engine.agent.inquiry import REPAIRS

    _workspace(tmp_path)
    model = ScriptedModel(*([_PARTIAL_STOPPING] * (1 + REPAIRS)))

    result = await _attach(_attach_tool(tmp_path, model))

    assert result.is_error and "(1):" in result.text_content
    assert _QUOTING["wrong"] in result.text_content
    assert _STRANGER["words"] not in result.text_content
    assert len(model.asked) == 1 + REPAIRS

    # If every single point is ungrounded across all retries, no grounded point exists -> fail-open.
    all_bad = tmp_path / "all_bad"
    all_bad.mkdir()
    _workspace(all_bad)
    bad_only = ScriptedModel(*([{"points": [_STRANGER], "retold": "Sell."}] * (1 + REPAIRS)))
    open_result = await _attach(_attach_tool(all_bad, bad_only))
    assert _published(open_result) and NO_READER in open_result.text_content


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
