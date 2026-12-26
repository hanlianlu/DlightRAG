# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Chromium coverage for how a long report reads and what its figures open: the section index of a page, the measure of
its prose, the wide tables that become cards on a phone, a figure that opens the source it rests on, and a slider over values
someone worked out beforehand. Each is a primitive of the report design system (``chart-render/report``), found in the built
document in the product's artifact sandbox, as a long report of many sections, tables and figures uses them.
"""

import json
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Any

import html_report
import pytest
from PIL import Image
from playwright.sync_api import Browser

from tests.e2e import report_probe as probe
from tests.e2e.report_frame import ReportPage

pytestmark = pytest.mark.e2e

_LINE = "这一段文字足够长，用来在整栏宽度下排成不止一行，并且全篇以中文书写。" * 6

# What a case page is made of, reduced: three pages of four sections each (the third has only two), prose in every
# section, a table of four columns, a table of two, and a table with a merged cell.
_SECTIONS = """
<section data-{kind}="{name}" data-title="{title}">
{blocks}
</section>
"""


def _page(name: str, title: str, sections: int) -> str:
    blocks = []
    for at in range(1, sections + 1):
        blocks.append(
            f"""<h2>{title}第{at}节</h2>
<p>{_LINE}</p>
<ul><li>{_LINE}</li></ul>
<div class="callout" data-kind="insight"><p>{_LINE}</p></div>
<table><thead><tr><th>期间</th><th>收入（百万美元）</th><th>EBIT（百万美元）</th><th>利润率</th></tr></thead>
<tbody>
<tr><td>2026E</td><td class="num">79,600.0</td><td class="num">10,252.4</td><td class="num">12.9%</td></tr>
<tr><td>2027E</td><td class="num">83,100.0</td><td class="num">11,009.9</td><td class="num">13.2%</td></tr>
<tr><td>含<b>粗体</b>与标签 <span class="tag">T</span></td><td class="num">1.0</td><td class="num">2.0</td><td class="num">3.0%</td></tr>
</tbody></table>
<table><thead><tr><th>项目</th><th>数值</th></tr></thead>
<tbody><tr><td>一个并不很长的项目名称</td><td class="num">12.5%</td></tr></tbody></table>
<table><thead><tr><th>合并</th><th>表头</th><th>三列</th></tr></thead>
<tbody><tr><td colspan="2">跨两列的单元格</td><td class="num">1</td></tr></tbody></table>"""
        )
    return _SECTIONS.format(kind="page", name=name, title=title, blocks="\n".join(blocks))


_REPORT = (
    '<header class="report-head"><h1>长报告</h1><p class="lede">一句结论。</p></header>\n'
    "<main data-measure data-index>\n"
    + _page("memo", "备忘录", 4)
    + _page("model", "模型", 5)
    + _page("brief", "附录", 2)
    + "\n</main>\n"
)


@pytest.fixture(scope="module")
def report(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("reading")
    source, out = folder / "reading.src.html", folder / "reading.html"
    source.write_text(_REPORT, encoding="utf-8")
    assert html_report.main(["build", str(source), str(out)]) == 0
    return out


@pytest.fixture
def open_report(browser: Browser) -> Iterator[Any]:
    opened: list[ReportPage] = []

    def open_(path: Path, width: int, **kwargs: Any) -> ReportPage:
        page = ReportPage(browser, path, width=width, **kwargs)
        opened.append(page)
        return page

    yield open_
    for page in opened:
        page.close()


def settle(page: ReportPage, ms: int = 900) -> None:
    page.page.wait_for_timeout(ms)


def current(page: ReportPage) -> list[str]:
    "The text of the index links marked as the section in view, on the page that shows."
    return page.eval(
        "() => [...document.querySelectorAll('[data-page]:not([hidden]) .page-index a[aria-current]')]"
        ".map((a) => a.textContent)"
    )


# ---- the section index ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("width", "form"), [(1440, "rail"), (1280, "strip"), (768, "strip"), (390, "strip")]
)
def test_a_page_with_sections_has_an_index_as_a_rail_on_a_wide_screen_and_a_strip_under_the_tabs_on_a_narrow_one(
    report: Path, open_report, width: int, form: str
) -> None:
    page = open_report(report, width)

    facts = page.eval(
        """() => {
          const nav = document.querySelector('[data-page]:not([hidden]) .page-index');
          return {
            form: nav.getAttribute('data-form'),
            label: nav.getAttribute('aria-label'),
            links: [...nav.querySelectorAll('a')].map((a) => a.textContent),
            report: document.querySelector('.report').getAttribute('data-indexed'),
            landmark: nav.tagName,
          };
        }"""
    )

    assert facts["form"] == form
    assert facts["report"] == form
    assert facts["landmark"] == "NAV"
    assert facts["label"] == "本页小节"
    assert facts["links"] == [f"备忘录第{n}节" for n in (1, 2, 3, 4)]


def test_a_page_with_too_few_sections_has_no_index(report: Path, open_report) -> None:
    page = open_report(report, 1440)
    page.frame.click('button[role="tab"][data-tab="brief"]')
    settle(page, 300)

    assert page.eval("() => document.querySelectorAll('[data-page=brief] .page-index').length") == 0
    # And what the page holds stays where the author put it.
    assert (
        page.eval("() => document.querySelectorAll('[data-page=brief] > .page-body').length") == 0
    )


def test_the_rail_stays_in_view_while_the_page_scrolls_and_never_covers_the_text(
    report: Path, open_report
) -> None:
    page = open_report(report, 1440)

    page.eval("() => window.scrollTo(0, 1500)")
    settle(page, 300)
    boxes = page.eval(
        """() => {
          const nav = document.querySelector('[data-page]:not([hidden]) .page-index').getBoundingClientRect();
          const tabs = document.querySelector('.tabs').getBoundingClientRect();
          const body = document.querySelector('[data-page]:not([hidden]) .page-body').getBoundingClientRect();
          return {navTop: nav.top, navRight: nav.right, tabsBottom: tabs.bottom, bodyLeft: body.left};
        }"""
    )

    assert boxes["navTop"] >= boxes["tabsBottom"]
    assert boxes["navTop"] <= boxes["tabsBottom"] + 40
    assert boxes["navRight"] <= boxes["bodyLeft"]


@pytest.mark.parametrize("width", [768, 390])
def test_the_strip_is_pinned_under_the_tabs_and_leaves_the_headings_it_jumps_to_clear_of_both(
    report: Path, open_report, width: int
) -> None:
    page = open_report(report, width)

    page.frame.click('[data-page=memo] .page-index a:has-text("备忘录第3节")')
    settle(page)
    boxes = page.eval(
        """() => {
          const strip = document.querySelector('[data-page=memo] .page-index').getBoundingClientRect();
          const tabs = document.querySelector('.tabs').getBoundingClientRect();
          const heading = [...document.querySelectorAll('[data-page=memo] h2')].find((h) => h.textContent.includes('第3节'));
          return {stripTop: strip.top, stripBottom: strip.bottom, tabsBottom: tabs.bottom, heading: heading.getBoundingClientRect().top};
        }"""
    )

    assert boxes["stripTop"] == pytest.approx(boxes["tabsBottom"], abs=1.5)
    assert boxes["heading"] >= boxes["stripBottom"]
    assert boxes["heading"] <= boxes["stripBottom"] + 40


def test_a_link_jumps_to_its_section_moves_focus_there_and_marks_it_current(
    report: Path, open_report
) -> None:
    page = open_report(report, 1440)
    assert current(page) == ["备忘录第1节"]

    page.frame.click('[data-page=memo] .page-index a:has-text("备忘录第4节")')
    settle(page)

    assert current(page) == ["备忘录第4节"]
    assert page.eval(
        "() => document.activeElement.tagName + ':' + document.activeElement.textContent"
    ) == ("H2:备忘录第4节")
    # The heading stands below the bars that stick to the top, not under them.
    assert page.eval(
        "() => [...document.querySelectorAll('[data-page=memo] h2')][3].getBoundingClientRect().top"
    ) >= page.eval("() => document.querySelector('.tabs').getBoundingClientRect().bottom")


def test_the_section_in_view_follows_the_scroll_and_the_last_one_is_current_at_the_end(
    report: Path, open_report
) -> None:
    page = open_report(report, 390)

    page.eval(
        "() => window.scrollTo(0, [...document.querySelectorAll('[data-page=memo] h2')][2].getBoundingClientRect().top + scrollY - 100)"
    )
    settle(page, 500)
    assert current(page) == ["备忘录第3节"]

    page.eval("() => window.scrollTo(0, document.documentElement.scrollHeight)")
    settle(page, 500)
    assert current(page) == ["备忘录第4节"]

    page.eval("() => window.scrollTo(0, 0)")
    settle(page, 500)
    assert current(page) == ["备忘录第1节"]


def test_the_index_is_reached_and_used_by_keyboard_and_named_for_a_screen_reader(
    report: Path, open_report
) -> None:
    page = open_report(report, 390)

    link = page.frame.locator('[data-page=memo] .page-index a:has-text("备忘录第2节")')
    link.focus()
    assert probe.focus_ring(page)["width"] == 2  # type: ignore[index]
    page.page.keyboard.press("Enter")
    settle(page)

    assert current(page) == ["备忘录第2节"]
    assert page.eval("() => document.activeElement.textContent") == "备忘录第2节"
    # The list is a list of links, and the one in view says so.
    assert (
        page.eval(
            "() => document.querySelector('[data-page=memo] .page-index a[aria-current]').getAttribute('aria-current')"
        )
        == "location"
    )
    assert (
        page.eval(
            "() => document.querySelectorAll('[data-page=memo] .page-index ol > li > a').length"
        )
        == 4
    )


def test_each_page_has_its_own_index_and_a_hidden_page_has_none_in_view(
    report: Path, open_report
) -> None:
    page = open_report(report, 1440)

    page.frame.click('button[role="tab"][data-tab="model"]')
    settle(page, 300)

    assert page.eval(
        "() => [...document.querySelectorAll('[data-page]:not([hidden]) .page-index a')].map((a) => a.textContent)"
    ) == [f"模型第{n}节" for n in (1, 2, 3, 4, 5)]


def test_the_index_follows_the_colour_mode_and_keeps_its_contrast(
    report: Path, open_report
) -> None:
    for scheme in ("light", "dark"):
        page = open_report(report, 1440, scheme=scheme)  # type: ignore[arg-type]
        assert probe.failing_text(page) == []


def test_the_index_is_not_printed_and_the_page_prints_whole(report: Path, open_report) -> None:
    page = open_report(report, 1440)

    page.page.emulate_media(media="print")
    settle(page, 400)

    assert (
        page.eval("() => getComputedStyle(document.querySelector('.page-index')).display") == "none"
    )
    assert (
        page.eval("() => getComputedStyle(document.querySelector('[data-page]')).display")
        == "block"
    )
    assert (
        page.eval("() => document.querySelector('.report').getBoundingClientRect().width") <= 1120
    )


# ---- the measure of the prose -----------------------------------------------------------------------------------


def test_a_line_of_prose_runs_no_wider_than_forty_chinese_characters_and_a_table_or_card_keeps_the_column(
    report: Path, open_report
) -> None:
    page = open_report(report, 1440)

    widths = page.eval(
        """() => {
          const page = document.querySelector('[data-page=memo]');
          const em = parseFloat(getComputedStyle(page.querySelector('p')).fontSize);
          const w = (el) => el.getBoundingClientRect().width;
          const column = w(page.querySelector('.page-body'));
          return {
            em, column,
            p: w(page.querySelector('.page-body p')),
            ul: w(page.querySelector('.page-body > ul')),
            callout: w(page.querySelector('.callout')),
            lede: w(document.querySelector('.report-head .lede')),
            table: w(page.querySelector('.table-wrap')),
          };
        }"""
    )

    assert widths["p"] == pytest.approx(40 * widths["em"], abs=1)
    assert widths["ul"] == pytest.approx(40 * widths["em"], abs=1)
    assert widths["callout"] <= 40 * widths["em"] + 1
    # The tables fill the column, which the rail did not make narrower than the report's own column.
    assert widths["table"] == pytest.approx(widths["column"], abs=1)
    assert widths["column"] >= 1072 - 1


def test_a_container_that_asks_for_no_measure_keeps_the_whole_column(
    tmp_path: Path, open_report
) -> None:
    source, out = tmp_path / "plain.src.html", tmp_path / "plain.html"
    source.write_text(
        f'<header class="report-head"><h1>短报告</h1></header>\n<main><p>{_LINE}</p></main>\n',
        encoding="utf-8",
    )
    assert html_report.main(["build", str(source), str(out)]) == 0
    page = open_report(out, 1440)

    assert page.eval("() => document.querySelector('main p').getBoundingClientRect().width") == (
        pytest.approx(
            page.eval("() => document.querySelector('main').getBoundingClientRect().width"), abs=1
        )
    )


# ---- the wide tables --------------------------------------------------------------------------------------------


def _rows(page: ReportPage, header: str) -> dict[str, Any]:
    "What the table of the memo page that has a column headed `header` is, and how it is laid out."
    return page.eval(
        """(header) => {
          const th = [...document.querySelectorAll('[data-page=memo] thead th')].find((x) => x.textContent.includes(header));
          const wrap = th.closest('.table-wrap');
          const table = wrap.querySelector('table');
          const row = table.tBodies[0].rows[0];
          const cell = row.cells[1];
          const label = getComputedStyle(cell, '::before');
          return {
            rows: wrap.hasAttribute('data-rows'),
            tableDisplay: getComputedStyle(table).display,
            rowDisplay: getComputedStyle(row).display,
            headerClipped: getComputedStyle(table.tHead).position === 'absolute',
            label: cell.getAttribute('data-label'),
            labels: [...row.cells].map((c) => c.getAttribute('data-label')),
            shown: label.content,
            numeric: getComputedStyle(cell).fontVariantNumeric,
            overflow: wrap.scrollWidth - wrap.clientWidth,
            roles: [table.getAttribute('role'), table.tHead.getAttribute('role'), row.getAttribute('role'), cell.getAttribute('role'), table.tHead.rows[0].cells[0].getAttribute('role')],
          };
        }""",
        header,
    )


def test_on_a_phone_each_row_of_a_wide_table_is_a_card_with_every_cell_under_its_column_name(
    report: Path, open_report
) -> None:
    page = open_report(report, 390)

    facts = _rows(page, "EBIT")

    assert facts["rows"] is True
    assert facts["rowDisplay"] == "block"
    assert facts["tableDisplay"] == "block"
    assert facts["headerClipped"] is True
    assert facts["labels"] == ["期间", "收入（百万美元）", "EBIT（百万美元）", "利润率"]
    assert "收入" in facts["shown"]
    assert facts["roles"] == ["table", "rowgroup", "row", "cell", "columnheader"]
    # A number is still a tabular figure, and nothing sticks out of the card.
    assert "tabular-nums" in facts["numeric"]
    assert facts["overflow"] <= 0
    assert probe.spills(page) == []


def test_a_cell_with_marks_in_it_keeps_its_text_and_marks_together_in_one_value(
    report: Path, open_report
) -> None:
    page = open_report(report, 390)

    cell = page.eval(
        """() => {
          const row = document.querySelector('[data-page=memo] table').tBodies[0].rows[2];
          const first = row.cells[0];
          return {kids: [...first.children].map((c) => c.className), text: first.textContent, columns: getComputedStyle(first).gridTemplateColumns.split(' ').length};
        }"""
    )

    assert cell["kids"] == ["cell-value"]
    assert cell["text"] == "含粗体与标签 T"
    assert cell["columns"] == 2


def test_on_a_wider_screen_the_same_table_is_a_table_and_when_printed_too(
    report: Path, open_report
) -> None:
    page = open_report(report, 768)
    facts = _rows(page, "EBIT")
    assert facts["tableDisplay"] == "table"
    assert facts["rowDisplay"] == "table-row"
    assert facts["headerClipped"] is False

    page = open_report(report, 390)
    page.page.emulate_media(media="print")
    settle(page, 300)
    facts = _rows(page, "EBIT")
    assert facts["tableDisplay"] == "table"
    assert facts["rowDisplay"] == "table-row"


def test_the_head_of_a_column_of_figures_stands_over_them(report: Path, open_report) -> None:
    ends = open_report(report, 1280).eval(
        """() => {
          const table = document.querySelector('[data-page=memo] table');
          const right = (el) => {
            const range = document.createRange();
            range.selectNodeContents(el);
            return Math.round(range.getBoundingClientRect().right);
          };
          return [...table.tHead.rows[0].cells].map((head, at) => [right(head), right(table.tBodies[0].rows[0].cells[at])]);
        }"""
    )

    # the first column holds names and starts at the left; the other three hold figures and end where their heads do
    assert all(abs(head - figure) <= 1 for head, figure in ends[1:])


def test_a_table_of_two_columns_stays_a_table_and_a_merged_cell_keeps_its_table(
    report: Path, open_report
) -> None:
    page = open_report(report, 390)

    pair = _rows(page, "数值")
    merged = _rows(page, "三列")

    assert pair["rows"] is False
    assert pair["tableDisplay"] == "table"
    assert pair["overflow"] <= 0
    assert merged["rows"] is False
    assert merged["tableDisplay"] == "table"


def test_a_phone_never_scrolls_sideways_in_either_colour_mode(report: Path, open_report) -> None:
    for scheme in ("light", "dark"):
        page = open_report(report, 390, scheme=scheme)  # type: ignore[arg-type]
        assert probe.spills(page) == []
        assert probe.failing_text(page) == []
        assert page.observed.clean(), page.observed


# ---- a figure that opens its source -----------------------------------------------------------------------------

_HOSTILE = "<img src=x onerror=alert(1)> as filed & </script>"
_ADDRESS = "https://example.org/filing?table=4&page=2"
_SOURCES = {
    "s1": {
        "text": _HOSTILE,
        "documents": [{"url": _ADDRESS, "published": "2026-02-13", "retrieved": "2026-10-23"}],
        "quote": "<b>twenty-six analysts</b>",
    },
    "s2": {"text": "a second source", "documents": [{"url": "repo:scripts/a.py@abc123"}]},
}


@pytest.fixture(scope="module")
def sourced(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("sourced")
    source, out = folder / "sourced.src.html", folder / "sourced.html"
    register = json.dumps(_SOURCES).replace("<", "\\u003c")
    source.write_text(
        '<header class="report-head"><h1>有出处的报告</h1></header>\n<main>\n'
        '<p>收入 <span class="src" data-src="s1">79,600</span>，利润 <span class="src" data-src="s2">12.9%</span>，'
        '无出处 <span class="src" data-src="s9">3</span>。</p>\n'
        "<table><thead><tr><th>项目</th><th>数值</th></tr></thead><tbody>"
        '<tr><td>收入</td><td class="num"><span class="src" data-src="s1">79,600</span></td></tr></tbody></table>\n'
        "</main>\n"
        f'<script type="application/json" id="sources">{register}</script>\n',
        encoding="utf-8",
    )
    assert html_report.main(["build", str(source), str(out)]) == 0
    return out


def _open(page: ReportPage, index: int = 0) -> None:
    page.frame.locator(".src-open").nth(index).click()
    page.page.wait_for_timeout(250)


def test_a_marked_figure_is_a_button_and_a_mark_that_names_no_entry_stays_a_figure(
    sourced: Path, open_report
) -> None:
    page = open_report(sourced, 1280)

    facts = page.eval(
        """() => ({
          buttons: [...document.querySelectorAll('button.src-open')].map((b) => [b.textContent, b.getAttribute('aria-expanded'), b.getAttribute('aria-haspopup')]),
          plain: document.querySelector('[data-src=s9]').querySelectorAll('button').length,
        })"""
    )

    assert facts["buttons"] == [
        ["79,600", "false", "dialog"],
        ["12.9%", "false", "dialog"],
        ["79,600", "false", "dialog"],
    ]
    assert facts["plain"] == 0


def test_a_source_is_set_as_text_whatever_the_case_typed(sourced: Path, open_report) -> None:
    page = open_report(sourced, 1280)

    _open(page)
    facts = page.eval(
        """() => {
          const pop = document.querySelector('.source-pop');
          return {
            text: pop.querySelector('.source-text').textContent,
            quote: pop.querySelector('.source-quote').textContent,
            url: pop.querySelector('.source-url').textContent,
            tag: pop.querySelector('.source-url').tagName,
            days: pop.querySelector('.source-days').textContent,
            injected: pop.querySelectorAll('.source-text *, .source-quote *, img').length,
            links: pop.querySelectorAll('a').length,
          };
        }"""
    )

    assert facts["text"] == _HOSTILE
    assert facts["quote"] == "<b>twenty-six analysts</b>"
    assert facts["url"] == _ADDRESS and facts["tag"] == "CODE" and facts["links"] == 0
    assert "2026-02-13" in facts["days"] and "2026-10-23" in facts["days"]
    assert facts["injected"] == 0
    assert page.violations() == [] and page.observed.clean(), page.observed


def test_a_source_opens_by_enter_closes_by_escape_and_focus_returns_to_the_figure(
    sourced: Path, open_report
) -> None:
    page = open_report(sourced, 1280)
    figure = page.frame.locator(".src-open").first
    figure.focus()

    page.page.keyboard.press("Enter")
    page.page.wait_for_timeout(250)
    assert page.eval("() => document.querySelector('.source-pop').matches(':popover-open')")
    assert page.eval("() => document.activeElement.className") == "source-pop"
    assert figure.get_attribute("aria-expanded") == "true"

    page.page.keyboard.press("Escape")
    page.page.wait_for_timeout(250)
    assert not page.eval("() => document.querySelector('.source-pop').matches(':popover-open')")
    assert figure.get_attribute("aria-expanded") == "false"
    assert page.eval("() => document.activeElement === document.querySelector('.src-open')")


def test_opening_another_figure_replaces_the_source_and_pressing_the_same_one_closes_it(
    sourced: Path, open_report
) -> None:
    page = open_report(sourced, 1280)

    _open(page, 0)
    _open(page, 1)
    assert (
        page.eval("() => document.querySelector('.source-pop .source-text').textContent")
        == "a second source"
    )
    assert page.eval(
        "() => [...document.querySelectorAll('.src-open')].map((b) => b.getAttribute('aria-expanded'))"
    ) == [
        "false",
        "true",
        "false",
    ]
    _open(page, 1)
    assert not page.eval("() => document.querySelector('.source-pop').matches(':popover-open')")


def test_on_a_phone_a_source_is_a_sheet_along_the_bottom_that_keeps_its_contrast(
    sourced: Path, open_report
) -> None:
    for scheme in ("light", "dark"):
        page = open_report(sourced, 390, scheme=scheme)  # type: ignore[arg-type]
        _open(page)

        box = page.eval(
            """() => {
              const r = document.querySelector('.source-pop').getBoundingClientRect();
              return {left: r.left, right: r.right, bottom: r.bottom, vw: innerWidth, vh: innerHeight,
                      sheet: document.querySelector('.source-pop').getAttribute('data-sheet')};
            }"""
        )
        assert box["sheet"] == "true" and box["left"] >= 0 and box["right"] <= box["vw"]
        assert box["bottom"] <= box["vh"] + 1
        assert probe.failing_text(page) == [], scheme


def test_run_on_its_own_an_http_address_is_a_link_and_any_other_address_stays_text(
    sourced: Path, browser: Browser
) -> None:
    context = browser.new_context(viewport={"width": 1280, "height": 800})
    try:
        page = context.new_page()
        page.goto(sourced.resolve().as_uri())
        page.wait_for_function("document.documentElement.dataset.reportReady === 'true'")
        page.locator(".src-open").nth(0).click()
        link = page.locator(".source-pop a.source-url")
        assert link.get_attribute("href") == _ADDRESS
        assert link.get_attribute("rel") == "noopener noreferrer"
        assert link.get_attribute("target") == "_blank"
        page.locator(".src-open").nth(1).click()
        assert page.locator(".source-pop a").count() == 0
        assert (
            page.locator(".source-pop code.source-url").text_content() == "repo:scripts/a.py@abc123"
        )
    finally:
        context.close()


# ---- a slider over values worked out beforehand -------------------------------------------------------------------

_WHAT_IF = """
<table data-whatif data-label="收入水平" data-base="2" data-base-label="基准">
<thead><tr><th>水平</th><th>每股价值</th><th>较基准</th></tr></thead>
<tbody>
<tr><td class="num">0.90×</td><td class="num">190.00</td><td class="num">−34.00</td></tr>
<tr><td class="num">0.95×</td><td class="num">207.00</td><td class="num">−17.00</td></tr>
<tr><td class="num">1.00×</td><td class="num">224.00</td><td class="num">0.00</td></tr>
<tr><td class="num">1.05×</td><td class="num">241.00</td><td class="num">+17.00</td></tr>
<tr><td class="num">1.10×</td><td class="num">258.00</td><td class="num">+34.00</td></tr>
</tbody></table>
"""


@pytest.fixture(scope="module")
def whatif(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("whatif")
    source, out = folder / "whatif.src.html", folder / "whatif.html"
    source.write_text(
        f'<header class="report-head"><h1>假设试算</h1></header>\n<main>\n<details><summary>数据表</summary>{_WHAT_IF}</details>\n</main>\n',
        encoding="utf-8",
    )
    assert html_report.main(["build", str(source), str(out)]) == 0
    return out


def _readout(page: ReportPage) -> list[str]:
    return page.eval(
        "() => [document.querySelector('.whatif .slicer-value').textContent, "
        "...[...document.querySelectorAll('.whatif .whatif-readout .kpi b')].map((d) => d.textContent)]"
    )


def test_a_slider_over_a_table_starts_at_the_base_and_reads_each_row_in_the_tables_own_words(
    whatif: Path, open_report
) -> None:
    page = open_report(whatif, 1280)
    assert _readout(page) == ["1.00×", "224.00", "0.00"]
    page.frame.locator(".whatif input").focus()

    page.page.keyboard.press("Home")
    seen = [_readout(page)]
    for _ in range(4):
        page.page.keyboard.press("ArrowRight")
        seen.append(_readout(page))

    assert seen == [
        ["0.90×", "190.00", "−34.00"],
        ["0.95×", "207.00", "−17.00"],
        ["1.00×", "224.00", "0.00"],
        ["1.05×", "241.00", "+17.00"],
        ["1.10×", "258.00", "+34.00"],
    ]
    # The row the slider is at is marked in the table, which is still there for a reader who cannot slide.
    assert (
        page.eval(
            "() => document.querySelector('table[data-whatif] tr[data-current] td').textContent"
        )
        == "1.10×"
    )
    assert page.eval(
        "() => document.querySelector('.whatif input').getAttribute('aria-valuetext')"
    ) == ("1.10×, 每股价值 258.00, 较基准 +34.00")


def test_inputs_that_act_together_read_out_each_combination_and_need_no_chart(
    tmp_path: Path, open_report
) -> None:
    source, out = tmp_path / "scenario.src.html", tmp_path / "scenario.html"
    scenario = {
        "base_label": "基准",
        "names": ["每股价值"],
        "inputs": [
            {"label": "收入", "stops": ["低", "中", "高"], "base": 1},
            {"label": "利润率", "stops": ["20%", "30%"], "base": 0},
        ],
        "readout": [["低 20%"], ["低 30%"], ["中 20%"], ["中 30%"], ["高 20%"], ["高 30%"]],
    }
    source.write_text(
        '<header class="report-head"><h1>情景</h1></header>\n<main><div data-scenario>'
        f'<script type="application/json">{json.dumps(scenario, ensure_ascii=False)}</script></div></main>\n',
        encoding="utf-8",
    )
    assert html_report.main(["build", str(source), str(out)]) == 0

    page = open_report(out, 1280)
    said = "() => document.querySelector('[data-scenario] .kpi b').textContent"
    seen = [page.eval(said)]
    for slider, key in ((1, "End"), (0, "Home"), (0, "End")):
        page.frame.locator("[data-scenario] input").nth(slider).focus()
        page.page.keyboard.press(key)
        seen.append(page.eval(said))
    assert seen == ["中 20%", "中 30%", "低 30%", "高 30%"]


def test_the_slider_names_its_base_and_reset_puts_it_back(whatif: Path, open_report) -> None:
    page = open_report(whatif, 390)
    reset = page.frame.locator(".whatif .slicer-reset")

    assert page.eval("() => document.querySelector('.whatif .whatif-base').textContent") == "基准"
    assert not page.eval(
        "() => document.querySelector('.whatif .slicer-reset').classList.contains('on')"
    )
    page.frame.locator(".whatif input").focus()
    page.page.keyboard.press("End")
    assert page.eval(
        "() => document.querySelector('.whatif .slicer-reset').classList.contains('on')"
    )
    reset.click()

    assert _readout(page) == ["1.00×", "224.00", "0.00"]
    assert probe.spills(page) == []


def test_the_slider_shows_the_label_the_table_gives_and_keeps_the_mineral_floors(
    whatif: Path, open_report
) -> None:
    for scheme in ("light", "dark"):
        page = open_report(whatif, 1280, scheme=scheme)  # type: ignore[arg-type]
        assert (
            page.eval("() => document.querySelector('.whatif .slicer-label').textContent")
            == "收入水平"
        )
        assert probe.failing_text(page) == [], scheme


# ---- the Escape that closes a popover is the popover's ----------------------------------------------------------------
#
# The product's frame hands an Escape to the product, which leaves the enlarged view. The report's popover takes the Escape that
# closes it (``preventDefault``), and the frame does not read that press as the reader leaving; the next one is.


def _press(page: ReportPage, key: str) -> None:
    page.page.keyboard.press(key)
    page.page.wait_for_timeout(120)


def test_escape_closes_an_open_popover_and_the_frame_does_not_leave_for_it(
    sourced: Path, open_report
) -> None:
    page = open_report(sourced, 1280)
    page.frame.locator(".src-open").first.focus()
    _press(page, "Enter")
    assert page.eval("() => document.querySelector('.source-pop').matches(':popover-open')")

    _press(page, "Escape")

    assert not page.eval("() => document.querySelector('.source-pop').matches(':popover-open')")
    assert page.eval("() => document.activeElement === document.querySelector('.src-open')")
    assert page.escapes() == 0


def test_with_no_popover_open_escape_leaves_as_it_always_did(sourced: Path, open_report) -> None:
    page = open_report(sourced, 1280)
    page.frame.locator("h1").click()

    _press(page, "Escape")
    assert page.escapes() == 1
    _press(page, "Escape")
    assert page.escapes() == 2


def test_the_next_escape_after_the_popover_closed_leaves(sourced: Path, open_report) -> None:
    page = open_report(sourced, 1280)
    page.frame.locator(".src-open").first.focus()
    _press(page, "Enter")

    _press(page, "Escape")
    _press(page, "Escape")

    assert page.escapes() == 1


def test_an_escape_the_sheet_on_a_phone_took_does_not_leave_either(
    sourced: Path, open_report
) -> None:
    page = open_report(sourced, 390)
    page.frame.locator(".src-open").first.focus()
    _press(page, "Enter")

    _press(page, "Escape")

    assert not page.eval("() => document.querySelector('.source-pop').matches(':popover-open')")
    assert page.escapes() == 0


def test_a_page_that_handles_every_escape_holds_the_reader_for_one_press_and_no_longer(
    sourced: Path, open_report
) -> None:
    page = open_report(sourced, 1280)
    page.eval(
        "() => document.addEventListener('keydown', (e) => { if (e.key === 'Escape') e.preventDefault(); })"
    )
    page.frame.locator("h1").click()

    _press(page, "Escape")
    assert page.escapes() == 0
    _press(page, "Escape")
    assert page.escapes() == 1
    # And the count starts again after the one that left: the first of the next two is still the page's.
    _press(page, "Escape")
    assert page.escapes() == 1
    _press(page, "Escape")
    assert page.escapes() == 2


def test_a_key_or_a_press_between_two_handled_escapes_makes_the_second_the_pages_again(
    sourced: Path, open_report
) -> None:
    page = open_report(sourced, 1280)
    page.eval(
        "() => document.addEventListener('keydown', (e) => { if (e.key === 'Escape') e.preventDefault(); })"
    )
    page.frame.locator("h1").click()

    _press(page, "Escape")
    _press(page, "a")
    _press(page, "Escape")
    page.frame.locator("h1").click()
    _press(page, "Escape")

    assert page.escapes() == 0


# ---- the slider is a slider ----------------------------------------------------------------------------------------


def _above_the_handle(page: ReportPage, handle: dict[str, float]) -> tuple[int, int, int]:
    "The pixel 13 above the handle's centre: the handle is 20 wide, so its ring (2 off it, 2 thick) is 12 to 14 out."
    frame_box = page.page.locator("#artifact").bounding_box()
    assert frame_box is not None
    shot = Image.open(BytesIO(page.page.screenshot())).convert("RGB")
    return shot.getpixel(
        (round(frame_box["x"] + handle["x"]), round(frame_box["y"] + handle["y"] - 13))
    )  # type: ignore[return-value]


def test_the_sliders_ring_is_round_its_handle_and_the_control_has_no_box_of_its_own(
    whatif: Path, open_report
) -> None:
    for scheme in ("light", "dark"):
        page = open_report(whatif, 1280, scheme=scheme)  # type: ignore[arg-type]
        page.frame.locator(".whatif input").focus()
        page.page.keyboard.press("ArrowRight")
        page.page.wait_for_timeout(200)

        own = page.eval(
            """() => {
              const style = getComputedStyle(document.querySelector('.whatif input'));
              return [style.outlineStyle, style.borderTopWidth, style.borderRadius === '0px'];
            }"""
        )
        handle = page.eval(
            """() => {
              const input = document.querySelector('.whatif input');
              const r = input.getBoundingClientRect();
              const ratio = Number(input.style.getPropertyValue('--ratio'));
              const thumb = 20;
              return {x: r.left + thumb / 2 + (r.width - thumb) * ratio, y: r.top + r.height / 2, offset: r.top};
            }"""
        )
        ringed = _above_the_handle(page, handle)
        page.page.keyboard.press("Tab")
        page.page.wait_for_timeout(200)
        unringed = _above_the_handle(page, handle)

        assert own[0] == "none" and own[1] == "0px"
        assert ringed != unringed, scheme
        assert probe.focus_ring(page) is not None


def test_the_slider_marks_each_stop_and_the_base_and_names_the_two_ends_and_the_base(
    whatif: Path, open_report
) -> None:
    page = open_report(whatif, 1280)

    facts = page.eval(
        """() => {
          const w = document.querySelector('.whatif');
          const input = w.querySelector('input');
          const ticks = [...w.querySelectorAll('.whatif-tick')].map((t) => Number(t.style.getPropertyValue('--at')));
          return {
            ticks, base: w.querySelectorAll('.whatif-tick-base').length,
            baseAt: Number(w.querySelector('.whatif-tick-base').style.getPropertyValue('--at')),
            ends: [...w.querySelectorAll('.slicer-ends > span')].map((s) => s.textContent),
            track: input.getBoundingClientRect().height,
            labelled: input.getAttribute('aria-labelledby'), type: input.type,
            min: input.min, max: input.max, step: input.step,
          };
        }"""
    )

    assert facts["ticks"] == [0, 0.25, 0.5, 0.75, 1]
    assert facts["base"] == 1 and facts["baseAt"] == 0.5
    assert facts["ends"] == ["0.90×", "基准", "1.10×"]
    assert facts["type"] == "range" and (facts["min"], facts["max"], facts["step"]) == (
        "0",
        "4",
        "1",
    )
    assert facts["labelled"]


def test_the_slider_moves_a_stop_at_a_time_by_the_arrow_keys_and_to_its_ends_by_home_and_end(
    whatif: Path, open_report
) -> None:
    page = open_report(whatif, 1280)
    page.frame.locator(".whatif input").focus()

    stops = []
    for key in ("Home", "ArrowRight", "ArrowRight", "ArrowLeft", "End", "ArrowLeft"):
        page.page.keyboard.press(key)
        stops.append(page.eval("() => document.querySelector('.whatif .slicer-value').textContent"))

    assert stops == ["0.90×", "0.95×", "1.00×", "0.95×", "1.10×", "1.05×"]
    assert page.eval(
        "() => document.querySelector('.whatif input').getAttribute('aria-valuetext')"
    ) == ("1.05×, 每股价值 241.00, 较基准 +17.00")
    assert page.eval(
        "() => document.querySelector('.whatif input').getAttribute('aria-labelledby')"
    ) == (page.eval("() => document.querySelector('.whatif .slicer-label').id"))


def test_the_readings_under_the_slider_stand_on_one_line_each_name_beside_its_figure(
    whatif: Path, open_report
) -> None:
    lines = """() => {
      const box = (el) => el.getBoundingClientRect();
      const cards = [...document.querySelectorAll('.whatif-readout .kpi')];
      return {
        rows: new Set(cards.map((c) => Math.round(box(c).top))).size,
        beside: cards.every((c) => box(c.querySelector('span')).right <= box(c.querySelector('b')).left),
        count: cards.length,
        height: Math.round(box(document.querySelector('.whatif-readout')).height),
      };
    }"""
    desktop = open_report(whatif, 1280).eval(lines)

    assert desktop["count"] == 2 and desktop["rows"] == 1 and desktop["beside"]
    assert desktop["height"] <= 32  # a line of text, not a strip of cards
    assert open_report(whatif, 390).eval(lines)["beside"]
