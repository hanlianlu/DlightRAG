# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""``html-report build``: what it refuses, what it warns about, and the document it writes."""

import json
import re
from pathlib import Path
from typing import Any

import echarts_render
import html_report
import pytest
from PIL import Image

from tests.support.chart_tools import require_png_tools
from tests.support.report_examples import examples

_ROWS = [
    {"region": "华东", "quarter": "2023Q1", "revenue": 10, "profit": 1},
    {"region": "华东", "quarter": "2023Q2", "revenue": 12, "profit": 2},
    {"region": "华北", "quarter": "2023Q1", "revenue": 8, "profit": 1},
    {"region": "华北", "quarter": "2023Q2", "revenue": 9, "profit": 1},
]
_OPTION: dict[str, Any] = {
    "title": {"text": "季度销售额", "subtext": "单位：万元 · 来源：内部销售数据"},
    "dataset": {"source": _ROWS},
    "xAxis": {"type": "category"},
    "yAxis": {"type": "value"},
    "series": [{"type": "bar", "seriesBy": "region", "encode": {"x": "quarter", "y": "revenue"}}],
}
_REGION = '<div class="slicer" data-slicer="region" data-field="region" data-label="地区"></div>'
_SPREAD = (
    '<div class="slicer" data-slicer="spread" data-type="slider" data-label="利差" data-min="-1" '
    'data-max="2" data-step="0.25" data-value="0.5" data-unit="pp"></div>'
)
_CHIPS = (
    '<div class="slicer" data-slicer="scenario" data-all="false" '
    'data-values=\'["基准","乐观"]\'></div>'
)
_METRIC = (
    '<div class="slicer" data-slicer="metric" data-type="metric" data-label="指标" '
    'data-options=\'[{"label":"销售额","y":"revenue"},{"label":"利润","y":"profit"}]\'></div>'
)


def chart(chart_id: str = "sales", option: dict[str, Any] | None = None, **block: Any) -> str:
    """A figure and its JSON block, as an author writes them."""
    spec = {"option": option if option is not None else _OPTION, **block}
    return (
        f'<figure class="chart" data-chart="{chart_id}"></figure>\n'
        f'<script type="application/json" id="chart-{chart_id}">{json.dumps(spec, ensure_ascii=False)}</script>\n'
    )


def report(*parts: str) -> str:
    return (
        '<header class="report-head"><h1>销售报告</h1></header>\n<main>\n'
        + "\n".join(parts)
        + "\n</main>\n"
    )


class Build:
    """The outcome of one build: exit code, what it printed and where it wrote."""

    def __init__(self, code: int, out: str, err: str, path: Path) -> None:
        self.code, self.out, self.err, self.path = code, out, err, path

    @property
    def errors(self) -> list[str]:
        return [
            line
            for line in self.err.splitlines()
            if line.startswith("html-report: ") and "warning:" not in line
        ]

    @property
    def warnings(self) -> list[str]:
        return [line for line in self.err.splitlines() if line.startswith("html-report: warning: ")]

    @property
    def document(self) -> str:
        return self.path.read_text(encoding="utf-8")


@pytest.fixture
def build(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    def run(source: str, *flags: str) -> Build:
        fragment, out = tmp_path / "report.src.html", tmp_path / "out" / "report.html"
        fragment.write_text(source, encoding="utf-8")
        code = html_report.main(["build", str(fragment), str(out), *flags])
        captured = capsys.readouterr()
        return Build(code, captured.out, captured.err, out)

    return run


def failed(result: Build, *needles: str) -> None:
    """A refusal: exit 1, no document, only ``html-report:`` lines, naming what to fix."""
    assert result.code == 1, result.err
    assert not result.path.exists()
    assert result.errors, result.err
    assert 0 < len(result.errors) <= 10
    assert all(
        line.startswith("html-report: ")
        for line in result.err.splitlines()
        if "warning:" not in line
    )
    for needle in needles:
        assert needle in "\n".join(result.errors), f"{needle!r} not in {result.errors}"


def warned(result: Build, *needles: str) -> None:
    """A warning: the build still succeeds, and the warning names what to change."""
    assert result.code == 0, result.err
    assert result.path.exists()
    for needle in needles:
        assert needle in "\n".join(result.warnings), f"{needle!r} not in {result.warnings}"


# ---- a valid fragment, and the document it becomes ---------------------------------------------


def test_a_valid_fragment_builds_and_prints_one_summary_line(build) -> None:
    result = build(report(_REGION, _METRIC, chart("sales", filters=["region"])))

    assert result.code == 0, result.err
    assert re.fullmatch(
        r"html-report: wrote \S+ \(\d+\.\d MiB, 1 page, 1 charts, 2 slicers, \d+ warnings\)\n",
        result.out,
    )
    assert result.out.count("\n") == 1


def test_the_document_is_complete_utf8_with_the_runtime_before_the_fragment(build) -> None:
    result = build(report(chart()))
    document = result.document

    assert document.startswith("<!doctype html>")
    assert '<meta charset="utf-8">' in document
    assert '<html lang="zh-CN">' in document
    assert "<title>销售报告</title>" in document
    assert result.path.read_bytes().decode("utf-8") == document
    assert document.index("window.Report") < document.index('data-chart="sales"')
    assert document.index("<style>") < document.index("<script>")
    assert document.count('id="chart-sales"') == 1
    assert "季度销售额" in document


def test_echarts_is_inlined_exactly_once(build) -> None:
    library = echarts_render.echarts_library().read_text(encoding="utf-8")
    marker = library[200:320]
    document = build(report(chart("a"), chart("b"))).document

    assert document.count(marker) == 1
    # Two head scripts (ECharts and the runtime), the fragment the report carries, and one JSON
    # block per chart.
    assert document.count("<script") == len(re.findall(r"</script>", document)) == 2 + 1 + 2


def test_an_end_tag_inside_inlined_text_cannot_end_its_script(
    build, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    library = tmp_path / "echarts.min.js"
    library.write_text("var echarts={};/* </script><b>x</b> */", encoding="utf-8")
    monkeypatch.setattr(echarts_render, "echarts_library", lambda: library)

    # The node check needs the real library, so the shape of the document is what is tested.
    text = html_report._escape_script(library.read_text(encoding="utf-8"))

    assert "</script" not in text
    assert "<\\/script><b>x</b>" in text


def test_data_embedded_in_the_runtime_cannot_end_its_script() -> None:
    runtime = html_report._runtime()

    assert "</script" not in runtime
    assert echarts_render.embed_json({"x": "</script><b>"}) == '{"x": "\\u003c/script>\\u003cb>"}'


def test_the_title_is_the_option_or_the_first_heading(build) -> None:
    assert "<title>用我的标题</title>" in build(report(chart()), "--title", "用我的标题").document
    assert "<title>销售报告</title>" in build(report(chart())).document
    assert "<title>Report</title>" in build("<main>" + chart() + "</main>").document


def test_an_english_report_is_marked_english(build) -> None:
    document = build(
        '<header class="report-head"><h1>Sales</h1></header>'
        + chart(
            option={**_OPTION, "title": {"text": "Revenue", "subtext": "Unit: USD · Source: ERP"}}
        )
    ).document

    assert '<html lang="en">' in document


def test_a_declared_language_tag_is_written_and_read_back(build, check) -> None:
    """Any BCP-47 tag is declared on the document and `check` rebuilds it from that declaration."""
    built = build(report(chart()), "--lang", "ja-JP")

    assert '<html lang="ja-JP">' in built.document
    result = check(built.path)
    assert result.code == 0, result.err
    assert "is the toolkit's report" in result.out


def test_an_invalid_language_tag_is_refused(build) -> None:
    with pytest.raises(SystemExit):
        build(report(chart()), "--lang", "english!")


def test_a_declared_language_overrides_what_the_fragment_looks_like(build) -> None:
    """A caller that knows the reader declares the language; the fragment's own words do not decide.

    A case projected for a Chinese reader is one page of Chinese chrome around quoted English prose,
    so the Han share is low and the inference would mark an English page. `--lang zh-CN` is the
    caller's answer: the document, the runtime's labels and the previews follow the reader.
    """
    english_body = (
        '<header class="report-head"><h1>Volvo — annual review</h1>'
        '<p class="lede">HOLD at 17% confidence; the model value is 15.83 a share</p></header>'
        + '<section class="kpis"><div class="kpi"><b>17.0%</b><span>信心</span></div></section>'
        + chart(option={**_OPTION, "title": {"text": "价格与价值", "subtext": "单位：瑞典克朗/股"}})
    )
    assert '<html lang="zh-CN">' in build(english_body, "--lang", "zh-CN").document
    assert '<html lang="en">' in build(report(chart()), "--lang", "en").document


def test_a_report_over_the_artifact_limit_is_refused(
    build, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(html_report, "_MAX_BYTES", 1024)

    failed(build(report(chart())), "20 MiB")


@pytest.mark.parametrize("example", sorted(examples()))
def test_the_toolkit_adds_no_footer_credit_watermark_or_timestamp(build, example: str) -> None:
    fragment = examples()[example].read_text(encoding="utf-8")
    document = build(fragment).document

    # The body is the author's fragment in one wrapper, with nothing before or after it.
    assert (
        document.split("<body>", 1)[1]
        == f'\n<div class="report">\n{fragment}\n</div>\n</body>\n</html>\n'
    )
    # What the toolkit writes itself, its stylesheet and runtime, says nothing a reader would see
    # as a credit, a disclaimer, a notice or a stamp: the same table the build warns by.
    chrome = (html_report._REPORT / "report.css").read_text("utf-8") + html_report._runtime()
    assert "<footer" not in chrome
    for family, rule in html_report._BOILERPLATE_RULES:
        assert not rule.search(chrome), family
    assert not re.search(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", chrome)


# ---- the source the report carries ---------------------------------------------------------------


@pytest.fixture
def extract(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """Run ``html-report source``, with the outcome shaped like a build's."""

    def run(report: Path, out: str | Path = "-") -> Build:
        target = tmp_path / "src.html" if str(out) == "-" else Path(out)
        code = html_report.main(["source", str(report), str(out)])
        captured = capsys.readouterr()
        return Build(code, captured.out, captured.err, target)

    return run


def test_source_writes_back_the_fragment_the_report_was_built_from(
    build, extract, tmp_path
) -> None:
    fragment = report(_REGION, chart(filters=["region"]))
    built = build(fragment)
    out = tmp_path / "report.src.html"

    result = extract(built.path, out)

    assert result.code == 0, result.err
    # The fragment holds JSON blocks, so their end tags are the case a naive carrier would break on.
    assert "</script>" in fragment
    assert out.read_text(encoding="utf-8") == fragment
    assert "7432" not in result.out  # the summary is bytes, not the fragment


def test_the_report_rebuilt_from_its_own_source_is_the_same_document(
    build, extract, tmp_path
) -> None:
    built = build(report(_REGION, chart(filters=["region"])), "--title", "销售报告")
    out = tmp_path / "report.src.html"
    extract(built.path, out)

    again = build(out.read_text(encoding="utf-8"), "--title", "销售报告")

    assert again.document == built.document
    assert again.document.count('id="report-source"') == 1


def test_source_writes_to_standard_output_when_the_path_is_a_dash(build, extract) -> None:
    fragment = report(chart())

    result = extract(build(fragment).path, "-")

    assert result.code == 0, result.err
    assert result.out == fragment


def test_source_says_which_title_the_report_was_built_with(build, extract, tmp_path) -> None:
    built = build(report(chart()), "--title", "用我的标题")

    assert "用我的标题" in extract(built.path, tmp_path / "s.html").err


def test_error_a_document_that_carries_no_source(build, extract, tmp_path) -> None:
    built = build(report(chart()))
    stripped = re.sub(
        r'<script type="application/json" id="report-source">.*?</script>',
        "",
        built.document,
        flags=re.DOTALL,
    )
    assert stripped != built.document
    path = tmp_path / "stripped.html"
    path.write_text(stripped, encoding="utf-8")

    failed(extract(path, tmp_path / "s.html"), "carries no report-source block", "not in it")


@pytest.mark.parametrize(
    ("change", "needle"),
    [
        ('"sha256": "', '"sha256": "0'),
        ('"format": 1', '"format": 2'),
        ('"codec": "zlib+base64"', '"codec": "lzma"'),
        ('"source": "', '"source": "!!'),
    ],
)
def test_error_a_source_block_this_build_cannot_trust(
    build, extract, tmp_path, change: str, needle: str
) -> None:
    built = build(report(chart()))
    assert change in built.document, change
    path = tmp_path / "tampered.html"
    path.write_text(built.document.replace(change, needle, 1), encoding="utf-8")

    failed(extract(path, tmp_path / "s.html"), "report-source block")


# ---- check: the finished report ----------------------------------------------------------------


def refused(result: Build, *needles: str) -> None:
    """A ``check`` refusal: exit 1, a named reason, and no rewrite of the report."""
    assert result.code == 1, result.out
    assert result.errors, result.err
    for needle in needles:
        assert needle in "\n".join(result.errors), f"{needle!r} not in {result.errors}"


@pytest.fixture
def check(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """Run ``html-report check``, with the outcome shaped like a build's."""

    def run(report: Path) -> Build:
        code = html_report.main(["check", str(report)])
        captured = capsys.readouterr()
        return Build(code, captured.out, captured.err, report)

    return run


def test_check_passes_a_report_built_from_its_fragment(build, check) -> None:
    built = build(report(chart()))

    result = check(built.path)

    assert result.code == 0, result.err
    assert "is the toolkit's report (1 charts, 0 slicers, 1 page)" in result.out


def test_check_refuses_a_hand_written_page(tmp_path: Path, check) -> None:
    page = tmp_path / "report.html"
    page.write_text("<html><body><h1>Hand written</h1><svg></svg></body></html>", encoding="utf-8")

    refused(check(page), "carries no report-source block")


def test_check_refuses_a_report_edited_after_the_build(build, check) -> None:
    built = build(report(chart()))
    built.path.write_text(built.document + "\n<!-- patched -->", encoding="utf-8")

    refused(check(built.path), "edited after it was built")


def test_check_accepts_a_report_built_with_a_declared_language(build, check) -> None:
    """The declared language is what the document says about itself, so `check` reads it back.

    A Chinese page around quoted English prose infers `en` from its Han share; a rebuild that
    ignored the page's own `<html lang>` would report it as edited after a legitimate build.
    """
    built = build(
        '<header class="report-head"><h1>Sales</h1></header>'
        + '<p class="note">quoted English prose, as sources carry it</p>'
        + chart(),
        "--lang",
        "zh-CN",
    )
    assert '<html lang="zh-CN">' in built.document

    result = check(built.path)

    assert result.code == 0, result.err
    assert "is the toolkit's report" in result.out


def test_check_refuses_a_report_with_no_chart(build, check) -> None:
    built = build(report("<p>No chart.</p>"))

    refused(check(built.path), "carries no chart")


def test_build_warns_when_the_fragment_declares_no_chart(build) -> None:
    """A chartless fragment is legitimate, so build warns; the Skill's check is what refuses it."""
    result = build(report("<p>No chart.</p>"))

    assert result.code == 0, result.err
    warned(result, "declares no chart")


# ---- --preview ---------------------------------------------------------------------------------


def test_a_missing_rasteriser_skips_previews_without_losing_the_report(
    build: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report is the deliverable and the preview is an aid: the aid may fail, the report ships.

    A machine without resvg lost the entire document -- the rasteriser runs after every chart has
    been drawn, so the traceback took the report with it even though the report needs no rasteriser.
    This test does not require png tools: it makes them fail on purpose.
    """
    folder = tmp_path / "preview"

    def no_rasteriser(*_args: Any, **_kwargs: Any) -> str:
        raise echarts_render.RenderError("resvg is not on PATH; scripts/install-chart-tools.sh")

    monkeypatch.setattr(echarts_render, "rasterize", no_rasteriser)

    result = build(report(chart("sales")), "--preview", str(folder))

    assert result.code == 0, result.err
    assert "previews skipped" in result.err
    assert result.path.exists()  # the report is written; only the previews were skipped
    assert result.path.stat().st_size > 0


def test_preview_writes_each_chart_at_360_and_900(build, tmp_path: Path) -> None:
    require_png_tools()
    folder = tmp_path / "preview"
    result = build(
        report(
            chart("sales"),
            chart(
                "mix",
                option={
                    **_OPTION,
                    "series": [
                        {"type": "pie", "encode": {"itemName": "region", "value": "revenue"}}
                    ],
                },
            ),
        ),
        "--preview",
        str(folder),
    )

    assert result.code == 0, result.err
    assert sorted(p.name for p in folder.iterdir()) == [
        "mix-360.png",
        "mix-900.png",
        "sales-360.png",
        "sales-900.png",
    ]
    narrow, wide = Image.open(folder / "sales-360.png"), Image.open(folder / "sales-900.png")
    assert (narrow.width, wide.width) == (720, 900)
    assert all(p.stat().st_size < 150_000 for p in folder.iterdir())


def test_preview_is_light_by_default_and_dark_on_request(build, tmp_path: Path) -> None:
    require_png_tools()
    palette = json.loads((Path(html_report.__file__).parent / "palette.json").read_text("utf-8"))

    def corner(flag: tuple[str, ...]) -> tuple[int, int, int]:
        folder = tmp_path / f"p{len(flag)}"
        build(report(chart()), "--preview", str(folder), *flag)
        return Image.open(folder / "sales-900.png").convert("RGB").getpixel((1, 1))  # type: ignore[return-value]

    def rgb(hex_colour: str) -> tuple[int, ...]:
        return tuple(int(hex_colour[i : i + 2], 16) for i in (1, 3, 5))

    assert corner(()) == rgb(palette["light"]["roles"]["surface"])
    assert corner(("--preview-dark",)) == rgb(palette["dark"]["roles"]["surface"])


# ---- errors: each one refuses the build and says what to change ---------------------------------


def test_error_invalid_json_in_a_chart_block(build) -> None:
    source = report(
        '<figure class="chart" data-chart="x"></figure>\n<script type="application/json" id="chart-x">\n{"option": {"series": [}\n</script>'
    )

    failed(build(source), 'chart "x" (line 5, column 24)', "not valid", "Expecting value")


def test_error_nan_is_not_a_json_value(build) -> None:
    block = json.dumps({"option": _OPTION}).replace('"revenue": 10', '"revenue": NaN', 1)
    source = report(
        '<figure class="chart" data-chart="x"></figure>\n<script type="application/json" id="chart-x">'
        + block
        + "</script>"
    )

    failed(build(source), "NaN is not a JSON value; write null")


def test_error_a_chart_block_without_a_figure(build) -> None:
    source = report(
        chart("sales") + '<script type="application/json" id="chart-orphan">{"option": {}}</script>'
    )

    failed(build(source), 'id="chart-orphan"', "has no <figure", 'data-chart="orphan"')


def test_error_a_figure_without_a_block(build) -> None:
    source = report(chart("sales") + '<figure class="chart" data-chart="lonely"></figure>')

    failed(build(source), 'data-chart="lonely"', 'id="chart-lonely"')


@pytest.mark.parametrize(
    ("body", "needle"),
    [
        (chart("a") + '<figure data-chart="a"></figure>', 'duplicate chart id "a"'),
        (
            chart("a") + '<script type="application/json" id="chart-a">{"option": {}}</script>',
            'duplicate block id "chart-a"',
        ),
        (
            '<section data-page="p"><table></table></section><section data-page="p"><table></table></section>',
            'duplicate page id "p"',
        ),
        (_REGION + _REGION, 'duplicate slicer id "region"'),
    ],
)
def test_error_duplicate_ids(build, body: str, needle: str) -> None:
    failed(
        build(report(chart("sales", filters=["region"]) if "region" in body else "", body)), needle
    )


@pytest.mark.parametrize("kind", ["custom", "map"])
def test_error_a_series_type_that_cannot_be_drawn(build, kind: str) -> None:
    option = {**_OPTION, "series": [{"type": kind, "data": [1]}]}

    failed(build(report(chart(option=option))), 'chart "sales"', f'"{kind}"', "cannot be drawn")


def test_error_an_option_echarts_cannot_draw_names_the_chart_width_and_its_message(build) -> None:
    option = {
        "xAxis": {"type": "nonexistent"},
        "yAxis": {},
        "series": [{"type": "bar", "data": [1, 2]}],
    }

    failed(
        build(report(chart(option=option))),
        'chart "sales" at 360px',
        "ECharts cannot draw it",
        "xAxis.nonexistent",
    )


def test_error_the_drawing_check_runs_for_every_state_of_the_first_filter(build) -> None:
    # Only the 华北 rows hold a field the second series reads, so only that state fails to draw.
    rows = [
        {"region": "华东", "quarter": "Q1", "v": 1, "marker": None},
        {"region": "华北", "quarter": "Q1", "v": 2, "marker": 5},
    ]
    option = {
        "dataset": {"source": rows},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value"},
        "series": [
            {
                "type": "bar",
                "seriesBy": "region",
                "encode": {"x": "quarter", "y": "v"},
                "markLine": {"data": [{"type": "no-such-kind"}]},
            }
        ],
    }
    source = report(_REGION, chart("sales", option=option, filters=["region"]))

    failed(build(source), 'chart "sales"', "ECharts cannot draw it")


def test_error_a_chart_with_no_data(build) -> None:
    option = {
        "xAxis": {"type": "category"},
        "yAxis": {},
        "series": [{"type": "bar"}],
        "dataset": {"source": []},
    }

    failed(build(report(chart(option=option))), 'chart "sales" has no data', "dataset.source")


def test_error_a_filter_naming_an_undeclared_slicer(build) -> None:
    failed(
        build(report(chart(filters=["area"]))),
        'chart "sales" lists filter "area"',
        'data-slicer="area"',
    )


def test_error_a_slicer_field_that_no_filtered_chart_has(build) -> None:
    source = report(
        '<div class="slicer" data-slicer="region" data-field="area"></div>',
        chart(filters=["region"]),
    )

    failed(
        build(source), 'slicer "region"', 'field "area"', 'chart "sales"', "the rows have region"
    )


# ---- every chart says what it does about a slicer that could narrow it ---------------------------


def test_error_a_chart_that_neither_lists_nor_exempts_a_slicer_whose_field_it_draws(build) -> None:
    """The omission the contract exists for: the chart draws "region" and says nothing about it."""
    result = build(report(_REGION, chart()))

    failed(
        result,
        'chart "sales"',
        'field "region"',
        'slicer "region"',
        '"filters" does not list it',
        '"unfiltered": ["region"]',
    )
    assert re.search(r'chart "sales" \(line \d+\)', "\n".join(result.errors)), result.errors


def test_a_chart_that_lists_the_slicer_or_names_it_unfiltered_builds(build) -> None:
    obeying = chart("trend", filters=["region"])
    listed = build(report(_REGION, obeying, chart("mix", filters=["region"])))
    exempt = build(report(_REGION, obeying, chart("mix", unfiltered=["region"])))
    written = build(report(_REGION, obeying, chart("mix", unfiltered={"region": "全国口径"})))

    assert [listed.code, exempt.code, written.code] == [0, 0, 0]
    assert listed.warnings == [] and exempt.warnings == [] and written.warnings == []


def test_no_obligation_when_the_rows_carry_no_field_the_slicer_filters(build) -> None:
    """A chart aggregated before it was written down owes the slicer nothing: there is no field."""
    totals = {
        **_OPTION,
        "dataset": {"source": [{"quarter": "2023Q1", "revenue": 18}]},
        "series": [{"type": "bar", "encode": {"x": "quarter", "y": "revenue"}}],
    }

    result = build(
        report(_REGION, chart("trend", filters=["region"]), chart("totals", option=totals))
    )

    assert result.code == 0, result.err
    assert result.warnings == []


def test_a_slicer_inside_a_page_reaches_only_that_page(build) -> None:
    """A control inside a page cannot be worked from another, so a chart there owes it nothing."""
    same = build(
        report(
            f'<section data-page="trend">{_REGION}{chart()}</section>',
            '<section data-page="detail"><table></table></section>',
        )
    )
    failed(same, 'chart "sales"', '"filters" does not list it')

    other = build(
        report(
            f'<section data-page="trend">{_REGION}{chart("trend", filters=["region"])}</section>',
            f'<section data-page="detail">{chart("detail")}</section>',
        )
    )
    assert other.code == 0, other.err
    assert other.warnings == []


@pytest.mark.parametrize(
    ("block", "needle"),
    [
        ({"unfiltered": ["region"], "filters": ["region"]}, 'both "filters" and "unfiltered"'),
        ({"unfiltered": ["nowhere"]}, "no slicer declares it"),
        ({"unfiltered": ["metric"]}, "could never have reached it"),
        ({"unfiltered": "region"}, "must be a list of slicer ids"),
        ({"unfiltered": {"region": "  "}}, "must say something"),
    ],
)
def test_error_an_unfiltered_entry_that_says_nothing_useful(
    build, block: dict[str, Any], needle: str
) -> None:
    failed(build(report(_REGION, _METRIC, chart(**block))), 'chart "sales"', needle)


@pytest.mark.parametrize(
    ("series", "needle"),
    [
        (
            {"type": "bar", "seriesBy": "area", "encode": {"x": "quarter", "y": "revenue"}},
            'field "area" in seriesBy',
        ),
        ({"type": "bar", "encode": {"x": "season", "y": "revenue"}}, 'field "season" in encode.x'),
        ({"type": "bar", "encode": {"x": "quarter", "y": "revenu"}}, 'field "revenu" in encode.y'),
    ],
)
def test_error_a_field_the_series_names_that_no_row_has(
    build, series: dict[str, Any], needle: str
) -> None:
    option = {**_OPTION, "series": [series]}

    failed(build(report(chart(option=option))), 'chart "sales": series 0', needle, "the rows have")


def test_error_the_metric_slicer_options_are_checked_for_every_encoded_field(build) -> None:
    metric = _METRIC.replace('"y":"profit"', '"y":"margin"')
    option = {
        **_OPTION,
        "series": [
            {"type": "bar", "seriesBy": "region", "encode": {"x": "quarter", "y": "{metric}"}}
        ],
    }

    failed(
        build(report(metric, chart(option=option, filters=["metric"]))),
        'field "margin" in encode.y',
    )


def test_error_metric_without_a_metric_slicer(build) -> None:
    option = {
        **_OPTION,
        "series": [
            {"type": "bar", "seriesBy": "region", "encode": {"x": "quarter", "y": "{metric}"}}
        ],
    }

    failed(build(report(chart(option=option))), "uses {metric} but lists no metric slicer")


@pytest.mark.parametrize(
    ("markup", "needle"),
    [
        ('<img src="https://example.com/a.png">', 'src="https://example.com/a.png"'),
        ('<a href="https://example.com">x</a>', 'href="https://example.com"'),
        (
            '<div style="background:url(https://example.com/a.png)"></div>',
            "url(https://example.com/a.png)",
        ),
        (
            "<style>@import 'https://example.com/a.css';</style>",
            "@import https://example.com/a.css",
        ),
        ('<link rel="stylesheet" href="a.css">', "<link>"),
        ('<iframe src="data:text/html,x"></iframe>', "<iframe>"),
        ('<object data="data:text/html,x"></object>', "<object>"),
        ('<embed src="data:text/html,x">', "<embed>"),
        ('<form action="#"><input></form>', "<form>"),
        ('<a href="#x" download>x</a>', "<a download>"),
        ('<script src="https://example.com/a.js"></script>', "<script src"),
    ],
)
def test_error_markup_the_sandbox_refuses(build, markup: str, needle: str) -> None:
    failed(build(report(chart(), markup)), needle)


@pytest.mark.parametrize(
    "call",
    [
        "localStorage.getItem('a')",
        "sessionStorage.setItem('a', 1)",
        "document.cookie = 'a=1'",
        "fetch('/x')",
        "new XMLHttpRequest()",
        "new WebSocket('wss://x')",
        "window.open('/x')",
        "alert('hi')",
        "confirm('sure?')",
        "prompt('name?')",
        "eval('1+1')",
        "new Function('return 1')",
        "importScripts('a.js')",
        "navigator.sendBeacon('/x')",
    ],
)
def test_error_a_script_calls_what_the_sandbox_refuses(build, call: str) -> None:
    failed(
        build(report(chart(), f"<script>\nReport.ready(() => {{ {call}; }});\n</script>")),
        "which the sandbox refuses",
    )


def test_a_longer_word_that_ends_in_a_refused_call_is_the_authors_own_function(build) -> None:
    """`prefetch(` is not `fetch(` and `retrieval()` is not `eval(`: the refusal starts at a name."""
    result = build(
        report(
            chart(),
            "<script>\n"
            "function prefetch(id) { return id; }\n"
            "function retrieval() { return prefetch(1); }\n"
            "Report.ready(() => { retrieval(); });\n"
            "</script>",
        )
    )

    assert result.code == 0, result.err


def test_error_an_unknown_palette(build) -> None:
    failed(
        build(report(chart(option={**_OPTION, "palette": "neon"}))),
        '"palette" must be one of categorical',
    )


@pytest.mark.parametrize(
    ("slicer", "needle"),
    [
        ('<div class="slicer" data-slicer="s"></div>', "needs data-field"),
        ('<div class="slicer" data-slicer="s" data-type="metric"></div>', "needs data-options"),
        (
            '<div class="slicer" data-slicer="s" data-field="region" data-mode="both"></div>',
            'data-mode "both"',
        ),
        (
            '<div class="slicer" data-slicer="s" data-field="region" data-values="[oops"></div>',
            "data-values is not valid JSON",
        ),
    ],
)
def test_error_a_malformed_slicer(build, slicer: str, needle: str) -> None:
    failed(build(report(slicer, chart())), 'slicer "s"', needle)


@pytest.mark.parametrize(
    ("attributes", "needle"),
    [
        ('data-max="2" data-step="0.25"', "needs numbers in data-min, data-max and data-step"),
        ('data-min="x" data-max="2" data-step="0.25"', "needs numbers in data-min"),
        ('data-min="0" data-max="0" data-step="1"', "data-max 0 must be above data-min 0"),
        ('data-min="0" data-max="2" data-step="0"', "data-step 0 must be above 0"),
        ('data-min="0" data-max="2" data-step="3"', "no more than the range (2)"),
        (
            'data-min="0" data-max="2" data-step="1" data-value="5"',
            "data-value 5 is outside data-min..data-max",
        ),
        (
            'data-min="0" data-max="2" data-step="1" data-value="x"',
            'data-value "x" is not a number',
        ),
    ],
)
def test_error_a_malformed_slider(build, attributes: str, needle: str) -> None:
    slicer = f'<div class="slicer" data-slicer="s" data-type="slider" {attributes}></div>'

    failed(build(report(slicer, chart())), 'slicer "s"', needle)


def test_error_a_chart_that_lists_a_slider_in_filters(build) -> None:
    failed(
        build(report(_SPREAD, chart(filters=["spread"]))),
        'chart "sales" lists slider "spread"',
        "filters no rows",
        "{spread}",
    )


def test_a_filter_with_values_and_no_field_serves_a_script_or_a_token(build) -> None:
    script = "<script>Report.ready(() => Report.slicer('scenario').value());</script>"

    assert build(report(_CHIPS, chart(), script)).warnings == []


def test_error_a_chart_that_lists_a_filter_with_no_field(build) -> None:
    failed(
        build(report(_CHIPS, chart(filters=["scenario"]))),
        'chart "sales" lists slicer "scenario"',
        "no data-field",
    )


@pytest.mark.parametrize("slicer_id", ["a", "b", "c", "d", "e", "value"])
def test_error_a_slicer_named_like_an_echarts_placeholder(build, slicer_id: str) -> None:
    slicer = f'<div class="slicer" data-slicer="{slicer_id}" data-field="region"></div>'

    failed(build(report(slicer, chart(filters=[slicer_id]))), "template placeholders", "longer id")


def test_error_a_dataset_from_a_block_that_is_missing(build) -> None:
    option = {**_OPTION, "dataset": {"from": "nowhere"}}

    failed(build(report(chart(option=option))), 'dataset.from "nowhere"', 'id="data-nowhere"')


def test_a_dataset_can_be_shared_by_name(build) -> None:
    option = {**_OPTION, "dataset": {"from": "sales"}}
    block = f'<script type="application/json" id="data-sales">{json.dumps(_ROWS, ensure_ascii=False)}</script>'
    result = build(report(chart("a", option=option), chart("b", option=option), block))

    assert result.code == 0, result.err
    assert not result.warnings


def test_at_most_ten_error_lines_are_printed(build) -> None:
    figures = "".join(f'<figure data-chart="c{n}"></figure>' for n in range(14))
    result = build(report(figures))

    failed(result)
    assert len(result.err.splitlines()) == 10
    assert "and 5 more problems" in result.err


# ---- warnings: the build still succeeds --------------------------------------------------------


def test_warning_a_chart_without_a_title_or_a_subtitle(build) -> None:
    option = {k: v for k, v in _OPTION.items() if k != "title"}
    option_no_sub = {**_OPTION, "title": {"text": "季度销售额"}}

    warned(build(report(chart("a", option=option))), 'chart "a" has no title.text')
    warned(
        build(report(chart("b", option=option_no_sub))),
        'chart "b" has no title.subtext',
        "the unit and the source",
    )


def test_warning_more_series_than_colour_alone_tells_apart(build) -> None:
    def drawn(count: int) -> Any:
        rows = [{"region": f"区{n}", "quarter": "Q1", "revenue": n} for n in range(count)]
        return build(report(chart(option={**_OPTION, "dataset": {"source": rows}})))

    warned(drawn(7), "draws 7 series", "colour alone", "其他")
    assert not drawn(6).warnings


def test_warning_two_value_axes(build) -> None:
    option = {**_OPTION, "yAxis": [{"type": "value"}, {"type": "value"}]}

    warned(build(report(chart(option=option))), "two value axes")


def test_warning_a_vertical_bar_chart_with_long_or_many_labels_says_the_runtime_lays_it_down(
    build,
) -> None:
    long = [{"k": "新能源汽车及零部件制造", "v": 1}, {"k": "半导体", "v": 2}]
    option = {
        "title": _OPTION["title"],
        "dataset": {"source": long},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value"},
        "series": [{"type": "bar", "encode": {"x": "k", "y": "v"}}],
    }
    many = {**option, "dataset": {"source": [{"k": f"类{n}", "v": n} for n in range(9)]}}

    warned(
        build(report(chart(option=option))),
        "lays it out horizontally on narrow widths",
    )
    warned(build(report(chart(option=many))), "lays it out horizontally")
    assert not build(report(chart(option=option, orient="keep"))).warnings


def test_warning_a_page_with_no_chart_and_no_table(build) -> None:
    pages = '<section data-page="a">words</section><section data-page="b">' + chart() + "</section>"

    warned(build(report(pages)), 'page "a"', "no chart and no table")


def test_warning_a_single_page_that_declares_data_page(build) -> None:
    warned(
        build(report('<section data-page="only">' + chart() + "</section>")),
        "only one section declares data-page",
        "at least two",
    )


@pytest.mark.parametrize(
    "script",
    [
        "const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg');",
        "const c = document.createElement('canvas'); c.getContext('2d');",
        "function niceTicks(min, max) { return []; }",
        "const x = canvas.getContext('2d');",
    ],
)
def test_warning_hand_drawing_in_an_author_script(build, script: str) -> None:
    warned(
        build(report(chart(), f"<script>{script}</script>")),
        "use an ECharts chart: the runtime draws, themes and resizes it",
    )


def test_warning_a_canvas_element_in_the_markup(build) -> None:
    result = build(
        report(
            chart(),
            "<script>document.body.insertAdjacentHTML('beforeend', '<canvas></canvas>')</script>",
        )
    )

    warned(result, "use an ECharts chart")


@pytest.mark.parametrize(
    "css",
    [
        "<style>.small { font-size: 10px; }</style>",
        "<style>.small { font-size: 0.5rem; }</style>",
        '<p style="font-size: 9px">tiny</p>',
    ],
)
def test_warning_text_under_11px_set_by_author_css(build, css: str) -> None:
    warned(build(report(chart(), css)), "text under 11px")


def test_the_example_text_sizes_at_or_over_11px_are_not_warned_about(build) -> None:
    assert not build(
        report(chart(), "<style>.a { font-size: 11px } .b { font-size: 0.875rem }</style>")
    ).warnings


def test_warning_a_slicer_or_a_data_block_nothing_uses(build) -> None:
    warned(
        build(report(_SPREAD, chart())),
        'slicer "spread"',
        "is used by nothing",
        '"filters"',
        "{spread}",
        "Report.slicer('spread')",
    )
    block = '<script type="application/json" id="data-spare">[{"a": 1}]</script>'
    warned(build(report(chart(), block)), 'data block "spare" is used by no chart')


@pytest.mark.parametrize("how", ["filters", "token", "script"])
def test_a_slicer_is_in_use_when_a_chart_lists_it_its_token_is_written_or_a_script_names_it(
    build, how: str
) -> None:
    title = {"text": "利差 {spread}", "subtext": "单位：万元 · 来源：内部销售数据"}
    parts = {
        "filters": (_REGION, chart(filters=["region"])),
        "token": (_SPREAD, chart(option={**_OPTION, "title": title})),
        "script": (
            _SPREAD,
            chart(),
            "<script>Report.ready(() => Report.slicer('spread'));</script>",
        ),
    }[how]

    assert build(report(*parts)).warnings == []


def test_warning_a_listed_slicer_that_moves_no_row_the_chart_draws(build) -> None:
    """The one value the slicer offers is the one every row already has: nothing can move."""
    option = {
        **_OPTION,
        "dataset": {"source": [{"region": "华东", "quarter": "2023Q1", "revenue": 10}]},
        "series": [{"type": "bar", "encode": {"x": "quarter", "y": "revenue"}}],
    }

    warned(
        build(report(_REGION, chart(option=option, filters=["region"]))),
        'chart "sales" lists "region"',
        "draws the same",
        'drop it from "filters"',
    )


def test_no_warning_when_the_filter_moves_a_row_the_chart_draws(build) -> None:
    option = {**_OPTION, "series": [{"type": "bar", "encode": {"x": "quarter", "y": "revenue"}}]}

    assert build(report(_REGION, chart(option=option, filters=["region"]))).warnings == []


@pytest.mark.parametrize(
    ("state", "name"),
    [
        (None, "sales-900.png"),
        ({"region": "华东"}, "sales-900@region=华东.png"),
        ({"region": ["华东", "华北"]}, "sales-900@region=华东+华北.png"),
        ({"metric": "销售额"}, "sales-900@metric=销售额.png"),
        ({"region": "2023 Q1/华东"}, "sales-900@region=2023_Q1_华东.png"),
    ],
)
def test_a_preview_is_named_for_the_state_it_was_drawn_in(
    state: dict[str, Any] | None, name: str
) -> None:
    assert html_report._preview_name({"id": "sales", "width": 900, "state": state}) == name


def test_preview_draws_each_chart_again_at_a_non_default_slicer_state(
    build, tmp_path: Path
) -> None:
    require_png_tools()
    folder = tmp_path / "preview"
    result = build(report(_REGION, chart(filters=["region"])), "--preview", str(folder))

    assert result.code == 0, result.err
    assert sorted(p.name for p in folder.iterdir()) == [
        "sales-360.png",
        "sales-900.png",
        "sales-900@region=华东.png",
    ]


def test_warnings_do_not_fail_the_build_and_are_counted_in_the_summary(build) -> None:
    option = {k: v for k, v in _OPTION.items() if k != "title"}
    result = build(report(chart(option=option)))

    assert result.code == 0
    assert len(result.warnings) == 2
    assert "2 warnings" in result.out


def test_chart_all_points_flag_is_accepted_when_boolean_and_refused_otherwise(build) -> None:
    ok = build(report(chart(allPoints=True)))
    assert ok.code == 0, ok.err
    assert ok.warnings == []

    bad = build(report(chart(allPoints="yes")))
    assert bad.code == 1
    assert any("allPoints" in line for line in bad.errors), bad.err


@pytest.mark.parametrize("name", sorted(examples()))
def test_each_golden_example_builds_without_a_warning_and_stays_small_enough_to_read(
    build, name: str
) -> None:
    example = examples()[name]
    result = build(example.read_text(encoding="utf-8"))

    assert result.code == 0, result.err
    assert result.warnings == []
    assert example.stat().st_size < 12 * 1024


# ---- validation of digits, tips, sources, explore, scenario, whatif, security & seriesBy --------


@pytest.mark.parametrize("bad_digits", [-1, 21, 1.5, True, "2", None])
def test_error_invalid_chart_digits(build, bad_digits: Any) -> None:
    failed(build(report(chart(digits=bad_digits))), '"digits" must be an integer between 0 and 20')


def test_valid_chart_digits_and_tips_pass(build) -> None:
    ok_digits = build(report(chart(digits=2)))
    assert ok_digits.code == 0, ok_digits.err
    ok_tips = build(report(chart(tips=[["2023Q1", ["Revenue", "18"]], None])))
    assert ok_tips.code == 0, ok_tips.err


@pytest.mark.parametrize(
    ("bad_tips", "needle"),
    [
        ({"2023Q1": "18"}, '"tips" must be a list'),
        ([[]], "tips[0] must be null or a list"),
        ([[123, ["Revenue", "18"]]], "tips[0][0]"),
        ([["2023Q1", "Revenue: 18"]], "tips[0][1] must be a [label, value] pair"),
        ([["2023Q1", ["Revenue", 18]]], "tips[0][1] must be a [label, value] pair"),
    ],
)
def test_error_invalid_chart_tips(build, bad_tips: Any, needle: str) -> None:
    failed(build(report(chart(tips=bad_tips))), needle)


@pytest.mark.parametrize(
    ("sources_block", "needle"),
    [
        ('<script type="application/json" id="sources">{bad</script>', "sources block"),
        ('<script type="application/json" id="sources">[]</script>', "must be a JSON object"),
        (
            '<script type="application/json" id="sources">{"s1": "bad"}</script>',
            'entry "s1" must be an object',
        ),
        (
            '<script type="application/json" id="sources">{"s1": {"documents": "x"}}</script>',
            'entry "s1".documents must be a list',
        ),
        (
            '<script type="application/json" id="sources">{"s1": {"documents": [{"published": "2026-01-01"}]}}</script>',
            'non-empty "url" string',
        ),
    ],
)
def test_error_invalid_sources_json_block(build, sources_block: str, needle: str) -> None:
    failed(build(report(chart(), sources_block)), needle)


def test_valid_sources_block_passes(build) -> None:
    sources_block = (
        '<script type="application/json" id="sources">'
        '{"s1": {"text": "Annual report", "documents": [{"url": "https://example.org/r.pdf"}], "quote": "10"}}'
        "</script>"
    )
    res = build(report(chart(), sources_block))
    assert res.code == 0, res.err


def test_explore_block_valid_passes_build_and_check(build, check) -> None:
    valid_explore = (
        '<div data-explore><script type="application/json">'
        + json.dumps(
            {
                "inputs": [{"id": "margin", "levels": [10, 20, 30], "start": 1}],
                "results": [{"weight": 1, "rows": [80, 100, 125]}],
                "figures": ["Value"],
            }
        )
        + "</script></div>"
    )
    built = build(report(chart(), valid_explore))
    assert built.code == 0, built.err
    assert check(built.path).code == 0


@pytest.mark.parametrize(
    ("explore_markup", "needles"),
    [
        (
            "<div data-explore></div>",
            ("[data-explore]", 'needs a <script type="application/json">'),
        ),
        (
            '<div data-explore><script type="application/json">{bad</script></div>',
            ("[data-explore]", "not valid"),
        ),
        (
            '<div data-explore><script type="application/json">'
            + json.dumps(
                {
                    "inputs": [{"id": "margin", "levels": [10, 20, 30], "start": 1}],
                    "results": [{"weight": 1, "rows": [80]}],
                }
            )
            + "</script></div>",
            ("[data-explore]", "results[0].rows needs 3 numbers"),
        ),
    ],
)
def test_error_invalid_explore_block_is_refused(
    build, explore_markup: str, needles: tuple[str, ...]
) -> None:
    failed(build(report(chart(), explore_markup)), *needles)


def test_valid_scenario_and_whatif_blocks_pass(build) -> None:
    valid_scenario = (
        '<div data-scenario><script type="application/json">'
        + json.dumps(
            {
                "inputs": [{"label": "Growth", "stops": ["Low", "High"], "base": 0}],
                "base_label": "base",
                "names": ["Value"],
                "readout": [["80"], ["120"]],
            }
        )
        + "</script></div>"
    )
    valid_whatif = (
        '<table data-whatif data-label="Margin" data-base="1">'
        "<thead><tr><th>Margin</th><th>Value</th></tr></thead>"
        "<tbody><tr><td>10%</td><td>80</td></tr><tr><td>20%</td><td>100</td></tr></tbody></table>"
    )
    assert build(report(chart(), valid_scenario, valid_whatif)).code == 0


@pytest.mark.parametrize(
    ("markup", "needles"),
    [
        (
            '<div data-scenario><script type="application/json">'
            + json.dumps(
                {
                    "inputs": [{"label": "Growth", "stops": ["Only"], "base": 0}],
                    "names": ["Value"],
                    "readout": [["80"]],
                }
            )
            + "</script></div>",
            ("[data-scenario]", "at least two strings"),
        ),
        (
            '<div data-scenario><script type="application/json">'
            + json.dumps(
                {
                    "inputs": [{"label": "Growth", "stops": ["Low", "High"], "base": 0}],
                    "names": ["Value"],
                    "readout": [["80"]],
                }
            )
            + "</script></div>",
            ("[data-scenario]", '"readout" must hold 2 rows'),
        ),
        (
            '<table data-whatif data-label="Margin">'
            "<thead><tr><th>Margin</th><th>Value</th></tr></thead>"
            "<tbody><tr><td>10%</td><td>80</td></tr></tbody></table>",
            ("table[data-whatif]", "at least two body rows"),
        ),
        (
            '<table data-whatif data-label="Margin" data-base="5">'
            "<thead><tr><th>Margin</th><th>Value</th></tr></thead>"
            "<tbody><tr><td>10%</td><td>80</td></tr><tr><td>20%</td><td>100</td></tr></tbody></table>",
            ("data-base 5 is outside 0..1",),
        ),
    ],
)
def test_error_invalid_scenario_and_whatif_blocks_are_refused(
    build, markup: str, needles: tuple[str, ...]
) -> None:
    failed(build(report(chart(), markup)), *needles)


@pytest.mark.parametrize(
    ("bad_markup", "needle"),
    [
        (chart("../../pwn"), 'chart id "../../pwn"'),
        (chart("a/b"), 'chart id "a/b"'),
        (
            '<div class="slicer" data-slicer="../evil" data-field="region"></div>' + chart(),
            'slicer id "../evil"',
        ),
    ],
)
def test_error_unsafe_chart_or_slicer_ids_blocked_against_preview_traversal(
    build, bad_markup: str, needle: str, tmp_path: Path
) -> None:
    failed(build(report(bad_markup)), needle)
    with pytest.raises(html_report.ReportError):
        html_report._confined_preview_path(tmp_path / "preview", "../../escape.png")
    with pytest.raises(html_report.ReportError):
        html_report._confined_preview_path(tmp_path / "preview", "chart\x00.png")


def test_srcset_checks_every_candidate_and_allows_multiple_data_urls(build) -> None:
    bypass = '<img srcset="data:image/png;base64,AAA 1x, https://evil.example/track.png 2x">'
    failed(build(report(chart(), bypass)), 'srcset="https://evil.example/track.png"')

    nested_parens_bypass = (
        '<img srcset="data:image/png;base64,AAAA 1x ((a), https://evil.com/exfil.png 2x">'
    )
    failed(build(report(chart(), nested_parens_bypass)), 'srcset="https://evil.com/exfil.png"')

    allowed = '<img srcset="data:image/png;base64,AAA 1x, data:image/png;base64,BBB 2x">'
    assert build(report(chart(), allowed)).code == 0


@pytest.mark.parametrize(
    "script_type",
    [
        "text/ecmascript",
        "application/ecmascript",
        "text/javascript1.5",
        "application/x-javascript",
        "text/javascript; charset=utf-8",
    ],
)
def test_all_executable_js_mime_types_are_checked_by_sandbox_preflight(
    build, script_type: str
) -> None:
    markup = f'<script type="{script_type}">fetch("/secret");</script>'
    failed(build(report(chart(), markup)), 'uses "fetch("', "which the sandbox refuses")


@pytest.mark.parametrize("series_type", ["pie", "funnel"])
def test_error_series_by_rejected_on_pie_and_funnel(build, series_type: str) -> None:
    option = {
        **_OPTION,
        "series": [
            {
                "type": series_type,
                "seriesBy": "region",
                "encode": {"itemName": "quarter", "value": "revenue"},
            }
        ],
    }
    failed(build(report(chart(option=option))), "uses seriesBy")
