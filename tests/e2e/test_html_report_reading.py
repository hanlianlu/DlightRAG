# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Chromium coverage for how a long report reads and what its figures open: the section index of a page, the measure of
its prose, the wide tables that become cards on a phone, a figure that opens the source it rests on, a slider over values
someone worked out beforehand, the reader's own numbers over a grid of them (`[data-explore]`) and the bar charts written as
tables (`table.bars`). Each is a primitive of the report design system (``chart-render/report``), found in the built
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
from playwright.sync_api import Browser, FloatRect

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
    ("width", "form"), [(1440, "rail"), (1100, "rail"), (1024, "strip"), (390, "strip")]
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


@pytest.mark.parametrize("width", [1440, 390])
def test_a_page_left_halfway_opens_where_it_was_left_and_an_unread_one_at_its_first_line(
    report: Path, open_report, width: int
) -> None:
    page = open_report(report, width)

    def choose(tab: str) -> dict[str, float]:
        page.frame.click(f'button[role="tab"][data-tab="{tab}"]')
        settle(page, 300)
        return page.eval(
            """() => {
              const shown = document.querySelector('[data-page]:not([hidden])');
              const bars = [...document.querySelectorAll('.tabs, .page-index[data-form=strip]')].filter((e) => e.offsetParent);
              return {
                y: window.scrollY,
                heading: shown.querySelector('h2').getBoundingClientRect().top,
                under: Math.max(...bars.map((e) => e.getBoundingClientRect().bottom)),
              };
            }"""
        )

    page.eval("() => window.scrollTo(0, 1500)")
    settle(page, 200)

    unread = choose("model")
    assert unread["under"] <= unread["heading"] <= unread["under"] + 40
    page.eval("() => window.scrollTo(0, 900)")
    settle(page, 200)
    assert choose("memo")["y"] == pytest.approx(1500, abs=1)
    assert choose("model")["y"] == pytest.approx(900, abs=1)
    # the tab of the page in view takes the reader back to its start
    assert choose("model")["y"] == pytest.approx(unread["y"], abs=1)


@pytest.mark.parametrize("width", [1440, 390])
def test_a_reader_past_the_head_is_not_thrown_back_above_the_tabs(
    report: Path, open_report, width: int
) -> None:
    page = open_report(report, width)

    def choose(tab: str) -> None:
        page.frame.click(f'button[role="tab"][data-tab="{tab}"]')
        settle(page, 300)

    # the first page is left at the head of the document, then the reader goes deep into another
    choose("model")
    page.eval("() => window.scrollTo(0, 1500)")
    settle(page, 200)
    choose("memo")

    tabs = page.eval("() => document.querySelector('.tabs').getBoundingClientRect().top")
    heading = page.eval(
        "() => document.querySelector('[data-page=memo] h2').getBoundingClientRect().top"
    )
    assert tabs == pytest.approx(0, abs=1)
    assert 0 < heading < 200


# ---- links within the report ------------------------------------------------------------------------------------


_LINKED = (
    '<header class="report-head"><h1>链接</h1></header>\n<main data-index>\n'
    '<section data-page="first" data-title="判断">'
    + f"<p>{_LINE}</p>" * 8
    + '<p><a class="jump" href="#there">看依据</a></p>'
    + '<p><a href="#there">另一个链接</a></p>'
    + f"<p>{_LINE}</p>" * 20
    + "</section>\n"
    '<section data-page="second" data-title="依据">'
    + "".join(f"<h2>第{at}节</h2>" + f"<p>{_LINE}</p>" * 6 for at in (1, 2, 3))
    + '<details><summary>明细</summary><p id="there">依据在这里</p></details>'
    + f"<p>{_LINE}</p>" * 20
    + "</section>\n</main>\n"
)


@pytest.fixture(scope="module")
def linked(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("linked")
    source, out = folder / "linked.src.html", folder / "linked.html"
    source.write_text(_LINKED, encoding="utf-8")
    assert html_report.main(["build", str(source), str(out)]) == 0
    return out


def _standing(page: ReportPage) -> dict[str, Any]:
    return page.eval(
        """() => ({
          page: document.querySelector('[data-page]:not([hidden])').dataset.page,
          y: Math.round(scrollY),
          entries: history.length,
        })"""
    )


@pytest.mark.parametrize("link", ["看依据", "另一个链接"])
def test_back_after_a_link_returns_to_where_it_stood_and_forward_goes_there_again(
    linked: Path, open_report, link: str
) -> None:
    # the product's sandbox, which refuses a URL through its history
    page = open_report(linked, 1440)
    page.frame.locator(f'a:has-text("{link}")').scroll_into_view_if_needed()
    settle(page, 200)
    before = _standing(page)

    page.frame.click(f'a:has-text("{link}")')
    settle(page)
    there = _standing(page)
    assert there["page"] == "second"
    assert page.eval("() => document.querySelector('details').open")
    assert page.eval(
        "() => document.getElementById('there').getBoundingClientRect().top"
    ) < page.eval("() => innerHeight")

    # the browser's own button, pressed on the page that frames the report
    page.page.evaluate("() => history.back()")
    settle(page)
    back = _standing(page)
    assert (back["page"], back["y"]) == ("first", pytest.approx(before["y"], abs=1))

    page.page.evaluate("() => history.forward()")
    settle(page)
    again = _standing(page)
    assert (again["page"], again["y"]) == ("second", pytest.approx(there["y"], abs=1))
    assert page.observed.clean(), page.observed


def test_neither_a_tab_nor_an_index_link_writes_an_entry_of_the_history(
    linked: Path, open_report
) -> None:
    page = open_report(linked, 1440)
    entries = _standing(page)["entries"]

    page.frame.click('button[role="tab"][data-tab="second"]')
    settle(page, 300)
    page.frame.click('[data-page=second] .page-index a:has-text("第3节")')
    settle(page)
    page.frame.click('button[role="tab"][data-tab="first"]')
    settle(page, 300)

    assert _standing(page)["entries"] == entries
    assert page.eval("() => location.hash") == "#first"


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


# ---- a table of years, and print ---------------------------------------------------------------------------------


def _exhibit(heads: list[str]) -> str:
    cells = "".join(f"<th>{head}</th>" for head in heads)
    row = "".join('<td class="num">1,234,567.0</td>' for _ in heads[1:])
    return (
        '<figure class="exhibit"><table><thead><tr>'
        f"{cells}</tr></thead><tbody><tr><td>营业收入</td>{row}</tr></tbody></table></figure>"
    )


@pytest.mark.parametrize(("width", "columns"), [(390, 6), (1000, 14)])
def test_a_wide_record_opens_at_its_latest_a_forecast_at_its_last_reported_year_and_others_at_the_start(
    tmp_path: Path, open_report, width: int, columns: int
) -> None:
    """Wherever it opens, the names of its rows are in view: scrolled to the last years a statement without them is a
    block of figures."""
    years = ["项目", *[str(2010 + at) for at in range(columns)]]
    ahead = ["项目", "2024", "2025", "2026 年四季度", *[f"{2027 + at}E" for at in range(columns)]]
    other = ["项目", *[f"指标{at}" for at in range(columns)]]
    source, out = tmp_path / "years.src.html", tmp_path / "years.html"
    tables = "".join(_exhibit(heads) for heads in (years, other, ahead))
    source.write_text(f"<main>{tables}</main>", encoding="utf-8")
    assert html_report.main(["build", str(source), str(out)]) == 0

    page = open_report(out, width)
    settle(page, 300)
    stands = page.eval(
        """() => [...document.querySelectorAll('.table-wrap')].map((wrap) => ({
          room: wrap.scrollWidth - wrap.clientWidth, left: wrap.scrollLeft, fade: wrap.dataset.overflow,
          names: wrap.querySelector('tbody td').getBoundingClientRect().left - wrap.getBoundingClientRect().left,
          first: [...wrap.querySelectorAll('thead th')].slice(1).find((head) => head.getBoundingClientRect().left
            >= wrap.querySelector('tbody td').getBoundingClientRect().right - 1).textContent,
        }))"""
    )

    assert [table["room"] > 1 for table in stands] == [True] * 3
    assert stands[0]["left"] == pytest.approx(stands[0]["room"], abs=1)
    assert stands[0]["fade"] == "start"
    assert (stands[1]["left"], stands[1]["fade"]) == (0, "end")
    assert (stands[2]["first"], stands[2]["fade"]) == ("2025", "start end")
    assert [table["names"] for table in stands] == [pytest.approx(0, abs=1)] * 3


def test_a_table_shown_whole_opens_at_its_left_end_with_the_names_of_its_rows(
    tmp_path: Path, open_report
) -> None:
    "A statement of a report read top to bottom is read from its first year on."
    heads = ["项目", *[str(2010 + at) for at in range(8)], *[f"{2018 + at}E" for at in range(8)]]
    source, out = tmp_path / "whole.src.html", tmp_path / "whole.html"
    whole = _exhibit(heads).replace("<table>", "<table data-whole>")
    source.write_text(f"<main>{whole}</main>", encoding="utf-8")
    assert html_report.main(["build", str(source), str(out)]) == 0

    for width in (1280, 390):
        page = open_report(out, width)
        settle(page, 300)
        room, left, names = page.eval(
            """() => {
              const wrap = document.querySelector('.table-wrap');
              const cell = wrap.querySelector('tbody td').getBoundingClientRect();
              return [wrap.scrollWidth - wrap.clientWidth, wrap.scrollLeft,
                      cell.left - wrap.getBoundingClientRect().left];
            }"""
        )
        assert room > 1 and left == 0, (width, room, left)
        assert names == pytest.approx(0, abs=1)


_DRAWN = """() => {
  const boxes = [...document.querySelectorAll('.chart-body svg')].map((svg) => {
    const drawing = svg.getBoundingClientRect();
    const card = svg.closest('figure').getBoundingClientRect();
    return {left: drawing.left, right: drawing.right, top: drawing.top, bottom: drawing.bottom,
            room: card.width, inside: drawing.left >= card.left - 1 && drawing.right <= card.right + 1};
  });
  return {
    charts: boxes.length,
    outside: boxes.filter((box) => !box.inside).length,
    short: boxes.filter((box) => box.right - box.left < box.room * 0.8).length,
    over: boxes.filter((a, at) => boxes.slice(at + 1).some((b) =>
      a.left < b.right - 1 && b.left < a.right - 1 && a.top < b.bottom - 1 && b.top < a.bottom - 1)).length,
  };
}"""


@pytest.mark.parametrize("width", [700, 390])
def test_printed_from_a_narrow_window_every_chart_is_drawn_at_the_width_of_its_card(
    tmp_path: Path, browser: Browser, width: int
) -> None:
    years = {
        "xAxis": {"type": "category", "data": ["2024", "2025", "2026E"]},
        "yAxis": {"type": "value"},
        "series": [_line("收入", [3, 5, 8])],
    }
    source, out = tmp_path / "printed.src.html", tmp_path / "printed.html"
    source.write_text(
        '<main><section data-page="a" data-title="甲"><div class="columns" data-columns="2">'
        + _figure("left", years)
        + _figure("right", years)
        + '</div></section><section data-page="b" data-title="乙">'
        + _figure("unread", years)
        + "</section></main>",
        encoding="utf-8",
    )
    assert html_report.main(["build", str(source), str(out)]) == 0

    # A real print, on its own: the media is emulated by no test double, and no frame runs before the page is taken.
    context = browser.new_context(viewport={"width": width, "height": 900})
    try:
        page = context.new_page()
        page.goto(out.as_uri())
        page.wait_for_function("() => document.documentElement.dataset.reportReady === 'true'")
        page.evaluate(
            f"() => matchMedia('print').addEventListener('change', (e) => {{ if (e.matches) window.printed = ({_DRAWN})(); }})"
        )
        page.pdf(format="A4")
        printed = page.evaluate("() => window.printed")
    finally:
        context.close()

    # the chart of the page never read is drawn too
    assert printed == {"charts": 3, "outside": 0, "short": 0, "over": 0}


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
    # The tables fill the column, which on this screen is as wide beside the rail as without it.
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


# ---- explore: the reader's own numbers, and the bar charts of a table ------------------------------------------------

# Two results over growth (1, 2, 3) and margin (10, 20, 30): base is 10 growth + 5 margin, the other twice that. At the
# block's own weights the result at (growth, margin, chance) is 121 (1 + chance) (10 growth + 5 margin) / 120.
_GRID = [10 * g + 5 * m for g in (1, 2, 3) for m in (10, 20, 30)]
_COMPARE = 180


def _value(growth: float, margin: float, chance: float = 0.3) -> float:
    return 121 * (1 + chance) * (10 * growth + 5 * margin) / 120


def _margin_at_compare(growth: float, chance: float = 0.3) -> float:
    return (_COMPARE * 120 / (121 * (1 + chance)) - 10 * growth) / 5


def _years(factor: int) -> list[list[int]]:
    return [[factor * m, factor * m + 1] for m in (10, 20, 30)]


_EXPLORE = {
    "title": "自定义假设",
    "hint": "向右为更乐观",
    "inputs": [
        {
            "id": "growth",
            "label": "增长",
            "levels": [1, 2, 3],
            "start": 1,
            "format": {"suffix": " 倍"},
            "ends": ["每股 133", "每股 184"],
            "say": ["增长放缓。", "照我们的预测。", "增长加快。"],
        },
        {
            "id": "margin",
            "label": "利润率",
            "levels": [10, 20, 30],
            "start": 1,
            "format": {"suffix": "%"},
            "ends": ["每股 92", "每股 223"],
            "say": ["利润率下行。", "照我们的预测。", "利润率上行。"],
        },
    ],
    "chance": {
        "id": "chance",
        "label": "乐观情景的概率",
        "of": 1,
        "from": 0.1,
        "to": 0.5,
        "ends": ["每股 133", "每股 182"],
    },
    "results": [
        {"weight": 0.7, "mean": 121, "start": 120, "rows": _GRID},
        {"weight": 0.3, "mean": 242, "start": 240, "rows": [2 * v for v in _GRID]},
    ],
    "figures": ["自定义假设下的每股价值", "较现价", "对应评级"],
    "compare": _COMPARE,
    "calls": [{"below": 150, "text": "回避"}, {"below": 200, "text": "持有"}, {"text": "买入"}],
    "bar": {
        "end": 300,
        "ticks": [0, 100, 200, 300],
        "marks": [
            {"at": 157.3, "label": "我们的每股价值", "tone": "own"},
            {"at": _COMPARE, "label": "现价", "tone": "price"},
        ],
    },
    "note": "每股价值升至 200 以上转为买入。",
    "solve": "margin",
    "charts": [
        {
            "chart": "years",
            "series": "预测",
            "inputs": ["margin"],
            "lead": [None, 5],
            "rows": _years(1),
        },
        {
            "chart": "years",
            "series": "加权",
            "inputs": ["margin"],
            "of": "mix",
            "rows": [_years(1), _years(2)],
            "lead": [None, None],
        },
        {"chart": "years", "series": "现价隐含", "solved": 0, "lead": [None, None]},
        {
            "chart": "plane",
            "series": "等于现价",
            "contour": {"x": "growth", "y": "margin", "target": "compare"},
        },
        {
            "chart": "plane",
            "series": "买入线",
            "contour": {"x": "growth", "y": "margin", "target": 200},
        },
        {
            "chart": "plane",
            "series": "自定义",
            "point": {"x": "growth", "y": "margin"},
            "drag": True,
        },
        {"chart": "curve", "series": "读者概率", "curve": {"x": "margin"}},
        {"chart": "curve", "series": "必然乐观", "curve": {"x": "margin"}, "chance": 1},
        {"chart": "curve", "series": "所在位置", "point": {"x": "margin", "y": "result"}},
    ],
    "settings": [
        {"label": "现价隐含假设", "to": {"growth": 3, "margin": 25}},
        {"label": "仅调整利润率", "solve": "margin"},
        {"label": "仅调整概率", "solve": "chance"},
        {"label": "恢复我们的预测", "to": "start"},
    ],
}


def _figure(chart_id: str, option: dict[str, Any]) -> str:
    block = json.dumps(
        {"option": {"title": {"text": chart_id, "subtext": "单位：元"}, **option}},
        ensure_ascii=False,
    )
    return (
        f'<figure class="chart" data-chart="{chart_id}"></figure>\n'
        f'<script type="application/json" id="chart-{chart_id}">{block}</script>'
    )


def _line(name: str, data: list[Any], **extra: Any) -> dict[str, Any]:
    return {"name": name, "type": "line", "data": data, **extra}


def _values(x: str, y: str) -> dict[str, Any]:
    bounds = {"growth": (1, 3), "margin": (10, 30)}
    axes: dict[str, dict[str, Any]] = {
        "xAxis": {"type": "value", "name": x},
        "yAxis": {"type": "value", "name": y},
    }
    for key, name in (("xAxis", x), ("yAxis", y)):
        if name in bounds:
            axes[key] |= {"min": bounds[name][0], "max": bounds[name][1]}
    return axes


_PLOT = "\n".join(f'<i class="tick" style="--at:{at}%"></i>' for at in (25, 50, 75)) + (
    '<i class="line" data-line="own" style="--at:40%"></i><i class="line" data-line="price" style="--at:88%"></i>'
)


def _bar_row(name: str, small: str, to: float, value: str, gap: str, own: bool = False) -> str:
    return (
        f'<tr{" class=own" if own else ""}><th scope="row"><b>{name}</b><em>概率 20%</em><small>{small}</small></th>'
        f'<td class="plot">{_PLOT}<i class="bar" style="--to:{to}%"></i><span class="value" style="--at:{to}%">{value}</span></td>'
        f"<td>{gap}</td></tr>"
    )


_BARS = (
    '<table class="bars">'
    "<caption><strong>假设变动后的每股价值</strong> <small>美元</small>"
    '<p class="legend"><span><i data-key="changed"></i>假设变动后</span><span><i data-key="own"></i>我们的预测</span>'
    '<span><i data-key="price"></i>现价</span></p></caption>'
    '<thead><tr><th></th><th class="plot"><span class="mark" data-line="own" data-side="start" style="--at:40%">我们的每股价值<b>127.62</b></span>'
    '<span class="mark" data-line="price" data-side="start" style="--at:88%">现价<b>284.53</b></span></th><th>较现价</th></tr></thead>'
    "<tbody>"
    + _bar_row("我们的预测", "", 40, "127.62", "−55%", own=True)
    + f'<tr class="group"><th scope="rowgroup">市场观点成立的情形</th><td class="plot">{_PLOT}</td><td></td></tr>'
    + _bar_row("增长不消耗现金", "每年 67 亿 → 0，这是一句比较长的说明文字。", 66, "210.97", "−26%")
    + _bar_row("另加软件与利润率均达区间上限", "软件每年增长 9.7%", 100, "290.57", "+2%")
    + "</tbody>"
    '<tfoot><tr><td></td><td class="plot ticks"><span style="--at:0%">0</span><span style="--at:50%">150</span><span style="--at:100%">300</span></td><td></td></tr></tfoot>'
    "</table>"
)
_TORNADO = (
    '<table class="bars" data-kind="range">'
    "<caption><strong>单项假设的敏感性</strong> <small>每股价值，美元</small></caption>"
    '<thead><tr><th></th><th class="plot"><span class="mark" data-line="own" data-side="end" style="--at:50%">我们的每股价值<b>127.62</b></span></th></tr></thead>'
    '<tbody><tr><th scope="row"><b>2030 年软件收入</b></th><td class="plot">'
    '<i class="line" data-line="own" style="--at:50%"></i>'
    '<i class="bar" data-side="low" style="--from:0%;--to:50%"></i><i class="bar" data-side="high" style="--from:50%;--to:100%"></i>'
    '<span class="end" data-end="low" style="--at:0%"><b>97.89</b>36,500</span><span class="end" data-end="high" style="--at:100%"><b>156.96</b>47,500</span>'
    "</td></tr></tbody>"
    '<tfoot><tr><td></td><td class="plot ticks"><span style="--at:0%">97</span><span style="--at:100%">157</span></td></tr></tfoot>'
    "</table>"
)
_YEARS = {
    "xAxis": {"type": "category", "data": ["2024", "2025", "2026E", "2027E"]},
    "yAxis": {"type": "value"},
    "series": [
        _line("已披露", [3, 5, None, None]),
        _line("预测", [None, 5, 20, 21]),
        _line("加权", []),
        _line("现价隐含", []),
    ],
}
_PLANE = {
    **_values("growth", "margin"),
    "series": [
        _line("等于现价", [], showSymbol=False),
        _line("买入线", [], showSymbol=False),
        {"name": "历年", "type": "scatter", "data": [[1.5, 15]]},
        {"name": "自定义", "type": "scatter", "symbolSize": 12, "data": [[2, 20]]},
    ],
}
_CURVE = {
    **_values("margin", "value"),
    "series": [
        _line("读者概率", [], showSymbol=False),
        _line("必然乐观", [], showSymbol=False),
        {"name": "所在位置", "type": "scatter", "data": [[20, 157.3]]},
    ],
}
_EXPLORED = (
    '<header class="report-head"><h1>自定义假设</h1></header>\n<main>\n<section><h2>主要分歧</h2>\n<div class="card">\n'
    + _figure("years", _YEARS)
    + _figure("plane", _PLANE)
    + _figure("curve", _CURVE)
    + f'<div data-explore><script type="application/json">{json.dumps(_EXPLORE, ensure_ascii=False)}</script></div>\n'
    + "</div></section>\n<section><h2>风险与反方观点</h2>\n"
    + _BARS
    + _TORNADO
    + "\n</section>\n</main>\n"
)


@pytest.fixture(scope="module")
def explored(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("explored")
    source, out = folder / "explored.src.html", folder / "explored.html"
    source.write_text(_EXPLORED, encoding="utf-8")
    assert html_report.main(["build", str(source), str(out)]) == 0
    return out


_STATE = """() => {
  const block = document.querySelector('.explore');
  return {
    figures: [...block.querySelectorAll('.explore-figure b')].map((b) => b.textContent),
    levels: [...block.querySelectorAll('.explore-level')].map((o) => o.textContent),
    says: [...block.querySelectorAll('.explore-say')].map((p) => p.textContent),
    positions: [...block.querySelectorAll('input[type=range]')].map((i) => Number(i.value)),
    disabled: [...block.querySelectorAll('.explore-setting')].filter((b) => b.disabled).map((b) => b.textContent),
  };
}"""


def explore_state(page: ReportPage) -> dict[str, Any]:
    return page.eval(_STATE)


def series(page: ReportPage, chart_id: str, name: str) -> list[Any]:
    return page.eval(
        "([id, name]) => Report.chart(id).instance.getOption().series.find((s) => s.name === name).data",
        [chart_id, name],
    )


def press_setting(page: ReportPage, label: str) -> None:
    page.frame.locator(f'.explore-setting:has-text("{label}")').click()
    page.page.wait_for_timeout(120)


def drive(page: ReportPage, control: int, key: str) -> None:
    page.frame.locator(".explore input[type=range]").nth(control).focus()
    page.page.keyboard.press(key)
    page.page.wait_for_timeout(120)


def test_the_block_builds_its_parts_in_order_at_the_start(explored: Path, open_report) -> None:
    page = open_report(explored, 1440)

    parts = page.eval(
        """() => [...document.querySelector('.explore').children].map((c) => c.tagName === 'SCRIPT' ? 'script' : c.className)"""
    )
    assert parts == [
        "script",
        "explore-head",
        "explore-inputs",
        "explore-figures",
        "explore-bar",
        "explore-note",
        "explore-status",
    ]
    head = page.eval(
        """() => ({
          title: document.querySelector('.explore-head h3 span').textContent,
          hint: document.querySelector('.explore-head h3 small').textContent,
          buttons: [...document.querySelectorAll('.explore-setting')].map((b) => b.textContent),
          names: [...document.querySelectorAll('.explore-figure span')].map((s) => s.textContent),
          ends: [...document.querySelectorAll('.explore-ends')].map((e) => e.textContent),
          note: document.querySelector('.explore-note').textContent,
          marks: [...document.querySelectorAll('.explore-bar .mark')].map((m) => m.textContent),
          columns: getComputedStyle(document.querySelector('.explore-inputs')).gridTemplateColumns.split(' ').filter((c) => c !== '0px').length,
        })"""
    )
    assert head["title"] == "自定义假设" and head["hint"] == "向右为更乐观"
    assert head["buttons"] == ["现价隐含假设", "仅调整利润率", "仅调整概率", "恢复我们的预测"]
    assert head["names"] == ["自定义假设下的每股价值", "较现价", "对应评级"]
    assert head["ends"][0] == "1 倍每股 1333 倍每股 184"
    assert head["ends"][2].startswith("10%") and "50%" in head["ends"][2]
    assert head["note"] == "每股价值升至 200 以上转为买入。"
    assert head["marks"] == ["我们的每股价值157.30", "现价180.00"]
    assert head["columns"] == 3
    state = explore_state(page)
    assert state["figures"] == ["157.30", "−13%", "持有"]
    assert state["levels"] == ["2 倍", "20%", "30%"]
    assert state["says"] == ["照我们的预测。", "照我们的预测。", ""]
    assert state["positions"] == [1, 1, 0.3]
    assert page.violations() == [] and page.observed.clean(), page.observed


def test_a_moved_slider_reads_out_its_level_its_line_and_the_three_figures(
    explored: Path, open_report
) -> None:
    page = open_report(explored, 1440)

    drive(page, 1, "End")

    state = explore_state(page)
    assert state["figures"] == [f"{_value(2, 30):.2f}", "+24%", "买入"]
    assert state["levels"][1] == "30%" and state["says"][1] == "利润率上行。"
    assert (
        page.eval(
            "() => document.querySelectorAll('.explore input[type=range]')[1].getAttribute('aria-valuetext')"
        )
        == f"30%, 自定义假设下的每股价值 {_value(2, 30):.2f}, 较现价 +24%, 对应评级 买入"
    )
    # The arrow keys move a hundredth of the track, so a slider looks continuous; reaching the start again is exact.
    drive(page, 1, "ArrowLeft")
    assert explore_state(page)["positions"][1] == pytest.approx(1.98)
    for _ in range(3):
        drive(page, 1, "Home")
        drive(page, 0, "ArrowRight")
    assert explore_state(page)["positions"][0] == pytest.approx(1.06)
    drive(page, 2, "End")
    assert explore_state(page)["levels"][2] == "50%"
    assert explore_state(page)["figures"][0] == f"{_value(2.06, 10, 0.5):.2f}"


def test_each_kind_of_setting_names_levels_solves_one_number_or_goes_back(
    explored: Path, open_report
) -> None:
    page = open_report(explored, 1440)

    press_setting(page, "现价隐含假设")
    assert explore_state(page)["positions"] == [2, 1.5, 0.3]
    assert explore_state(page)["figures"][0] == f"{_value(3, 25):.2f}"

    drive(page, 0, "Home")
    press_setting(page, "仅调整利润率")
    state = explore_state(page)
    assert state["positions"][0] == 0, "the other numbers stay where the reader has them"
    assert state["figures"] == ["180.00", "持平", "持有"]

    press_setting(page, "恢复我们的预测")
    press_setting(page, "仅调整概率")
    state = explore_state(page)
    assert state["positions"][:2] == [1, 1]
    assert state["figures"][:2] == ["180.00", "持平"]
    assert state["positions"][2] == pytest.approx(_COMPARE / _value(2, 20, 0) - 1)

    # Where nothing inside the levels reaches the price, the button says so by being off, at that moment only.
    drive(page, 0, "Home")
    drive(page, 2, "Home")
    drive(page, 1, "Home")
    assert explore_state(page)["disabled"] == ["仅调整利润率", "仅调整概率"]
    drive(page, 2, "End")
    drive(page, 0, "End")
    assert explore_state(page)["disabled"] == ["仅调整概率"]
    press_setting(page, "恢复我们的预测")
    assert explore_state(page) == explore_state(open_report(explored, 1440))


def test_each_kind_of_entry_moves_its_series_of_a_real_chart(explored: Path, open_report) -> None:
    page = open_report(explored, 1440)

    assert series(page, "years", "预测") == [None, 5, 20, 21]
    assert series(page, "years", "加权") == [None, None, pytest.approx(26), pytest.approx(27)]
    for name, target in (("等于现价", _COMPARE), ("买入线", 200)):
        points = series(page, "plane", name)
        assert len(points) > 10
        assert all(_value(x, y) == pytest.approx(target) for x, y in points), name
        assert (points[0][0], points[-1][0]) == (1, 3), name
    assert series(page, "plane", "自定义") == [[2, 20]]
    assert series(page, "curve", "读者概率") == [
        [m, pytest.approx(_value(2, m))] for m in (10, 20, 30)
    ]
    assert series(page, "curve", "必然乐观") == [
        [m, pytest.approx(_value(2, m, 1))] for m in (10, 20, 30)
    ]
    assert series(page, "curve", "所在位置") == [[20, pytest.approx(157.3)]]
    # What the reader set follows into every one of them.
    drive(page, 1, "End")
    assert series(page, "years", "预测") == [None, 5, 30, 31]
    assert series(page, "plane", "自定义") == [[2, 30]]
    assert series(page, "curve", "所在位置") == [[30, pytest.approx(_value(2, 30))]]
    drive(page, 2, "End")
    assert series(page, "years", "加权") == [None, None, pytest.approx(45), pytest.approx(46)]
    assert all(
        _value(x, y, 0.5) == pytest.approx(_COMPARE) for x, y in series(page, "plane", "等于现价")
    )


def test_the_solved_marks_meet_the_row_exactly_when_the_result_is_the_price(
    explored: Path, open_report
) -> None:
    page = open_report(explored, 1440)
    implied = series(page, "years", "现价隐含")
    at_price = _margin_at_compare(2)
    assert implied == [None, None, pytest.approx(at_price), pytest.approx(at_price + 1)]
    assert series(page, "years", "预测")[2] != implied[2]

    # The marks are the reader's other numbers' own: where the reader has the solved number does not move them.
    drive(page, 1, "Home")
    assert series(page, "years", "现价隐含") == implied
    press_setting(page, "仅调整利润率")

    assert explore_state(page)["figures"][1] == "持平"
    assert series(page, "years", "预测")[2:] == pytest.approx(series(page, "years", "现价隐含")[2:])

    # And there are none while nothing reaches the price.
    drive(page, 0, "Home")
    drive(page, 2, "Home")
    assert series(page, "years", "现价隐含") == []


def _handle_box(page: ReportPage) -> FloatRect:
    handle = page.frame.locator(".explore-handle")
    handle.scroll_into_view_if_needed()
    page.page.wait_for_timeout(120)
    box = handle.bounding_box()
    assert box
    return box


def _pixel_of(page: ReportPage, x: float, y: float) -> tuple[float, float]:
    "Where the plane draws (x, y), in the host page's own pixels."
    local = page.eval(
        "([x, y]) => Report.chart('plane').instance.convertToPixel({seriesIndex: 3}, [x, y])",
        [x, y],
    )
    body = page.frame.locator('figure[data-chart="plane"] .chart-body').bounding_box()
    assert body
    return body["x"] + local[0], body["y"] + local[1]


@pytest.mark.parametrize("width", [1440, 390])
def test_the_point_is_dragged_on_the_plane_and_both_sliders_follow(
    explored: Path, open_report, width: int
) -> None:
    page = open_report(explored, width)
    box = _handle_box(page)
    centre = (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    assert centre == pytest.approx(_pixel_of(page, 2, 20), abs=1)

    page.page.mouse.move(*centre)
    page.page.mouse.down()
    page.page.mouse.move(*_pixel_of(page, 2.5, 25), steps=5)
    page.page.mouse.up()
    page.page.wait_for_timeout(200)

    state = explore_state(page)
    assert state["positions"][:2] == pytest.approx([1.5, 1.5], abs=0.05)
    assert float(state["figures"][0]) == pytest.approx(_value(2.5, 25), abs=2)
    moved = _handle_box(page)
    assert (moved["x"] + moved["width"] / 2, moved["y"] + moved["height"] / 2) == pytest.approx(
        _pixel_of(page, 2.5, 25), abs=4
    )
    # A drag past the plot stops at the ends of the levels.
    moved_centre = (moved["x"] + moved["width"] / 2, moved["y"] + moved["height"] / 2)
    page.page.mouse.move(*moved_centre)
    page.page.mouse.down()
    page.page.mouse.move(moved_centre[0] + 2000, moved_centre[1] - 2000, steps=3)
    page.page.mouse.up()
    page.page.wait_for_timeout(200)
    assert explore_state(page)["positions"][:2] == [2, 2]


def test_the_point_is_moved_by_the_arrow_keys_when_focused(explored: Path, open_report) -> None:
    page = open_report(explored, 1440)
    handle = page.frame.locator(".explore-handle")
    handle.focus()
    assert probe.focus_ring(page)["width"] == 2  # type: ignore[index]

    for key in ("ArrowRight", "ArrowRight", "ArrowUp", "ArrowDown", "ArrowDown", "ArrowLeft"):
        page.page.keyboard.press(key)
        page.page.wait_for_timeout(100)

    # Right is up the levels of x, up is up the levels of y: each a hundredth of its track.
    assert explore_state(page)["positions"][:2] == pytest.approx([1.02, 0.98])
    name = handle.get_attribute("aria-label")
    assert (
        name and "增长 2 倍" in name and "利润率 20%" in name and "自定义假设下的每股价值" in name
    )
    assert page.eval("() => document.querySelector('.explore-status').textContent").startswith(
        "自定义假设下的每股价值"
    )


def test_a_change_of_mode_and_of_width_keeps_what_the_reader_set(
    explored: Path, open_report
) -> None:
    page = open_report(explored, 1440)
    drive(page, 1, "End")

    page.switch_color_mode("dark")
    page.page.wait_for_timeout(400)
    page.page.set_viewport_size({"width": 768, "height": 900})
    page.page.wait_for_timeout(600)

    assert series(page, "years", "预测") == [None, 5, 30, 31]
    assert series(page, "plane", "自定义") == [[2, 30]]
    box = _handle_box(page)
    assert (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2) == pytest.approx(
        _pixel_of(page, 2, 30), abs=1
    )


def test_printed_the_block_keeps_what_the_reader_set_and_drops_its_buttons_and_handle(
    explored: Path, open_report
) -> None:
    page = open_report(explored, 1440)
    drive(page, 1, "End")

    page.page.emulate_media(media="print")
    page.page.wait_for_timeout(600)

    shown = page.eval(
        """() => {
          const of = (s) => getComputedStyle(document.querySelector(s));
          return {
            actions: of('.explore-actions').display,
            handle: of('.explore-handle').display,
            bar: of('.explore-bar i.bar').printColorAdjust,
            tables: of('table.bars').display,
          };
        }"""
    )
    assert shown == {"actions": "none", "handle": "none", "bar": "exact", "tables": "block"}
    # Paginated printing misplaces positioned children of a grid cell, so the marks of a plot are all in the flow.
    assert page.eval(
        "() => [...new Set([...document.querySelectorAll(':is(table.bars, .explore-bar) .plot > *')].map((e) => getComputedStyle(e).position))]"
    ) == ["static"]
    assert series(page, "years", "预测") == [None, 5, 30, 31]
    assert explore_state(page)["figures"][0] == f"{_value(2, 30):.2f}"


@pytest.mark.parametrize("width", [1440, 768, 390])
def test_neither_block_nor_table_spills_and_their_words_keep_their_contrast(
    explored: Path, open_report, width: int
) -> None:
    for scheme in ("light", "dark"):
        page = open_report(explored, width, scheme=scheme)  # type: ignore[arg-type]
        assert probe.spills(page) == [], scheme
        assert probe.failing_text(page) == [], scheme
        # Nothing to reach the price with is off, and still readable.
        for control in (0, 1, 2):
            drive(page, control, "Home")
        assert probe.spills(page) == [], scheme
        assert probe.failing_text(page) == [], scheme
        assert page.observed.clean(), page.observed


def test_on_a_phone_the_figures_stand_above_the_sliders_and_stay_in_sight_while_they_are_moved(
    explored: Path, open_report
) -> None:
    page = open_report(explored, 390)
    stands = """() => {
      const box = (selector) => document.querySelector(selector).getBoundingClientRect();
      return {figures: box('.explore-figures'), first: box('.explore-input'), title: box('.explore-head'),
              stack: parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--stack')) || 0};
    }"""

    facts = page.eval(stands)
    assert facts["title"]["bottom"] <= facts["figures"]["top"]
    assert facts["figures"]["bottom"] <= facts["first"]["top"]

    page.frame.locator(".explore input[type=range]").last.evaluate(
        "(input) => input.scrollIntoView({block: 'center'})"
    )
    settle(page, 300)
    facts = page.eval(stands)
    assert facts["figures"]["top"] == pytest.approx(facts["stack"], abs=1.5)

    wide = open_report(explored, 1440)
    facts = wide.eval(stands)
    assert facts["figures"]["top"] >= facts["first"]["bottom"]


def test_the_slider_is_reached_and_named_for_a_screen_reader(explored: Path, open_report) -> None:
    page = open_report(explored, 390)
    page.frame.locator(".explore input[type=range]").first.focus()

    assert probe.focus_ring(page)["width"] == 2  # type: ignore[index]
    assert page.eval(
        "() => [...document.querySelectorAll('.explore input[type=range]')].map((i) => i.labels[0].textContent)"
    ) == ["增长", "利润率", "乐观情景的概率"]


def test_on_a_phone_the_inputs_are_one_column_and_the_assumption_has_a_row_above_its_plot(
    explored: Path, open_report
) -> None:
    page = open_report(explored, 390)

    facts = page.eval(
        """() => {
          const box = (el) => el.getBoundingClientRect();
          const row = document.querySelector('table.bars tbody tr');
          const [name, plot, gap] = row.children;
          return {
            columns: getComputedStyle(document.querySelector('.explore-inputs')).gridTemplateColumns.split(' ').length,
            above: box(name).bottom <= box(plot).top + 1,
            beside: box(plot).right <= box(gap).left && Math.abs(box(plot).top - box(gap).top) < box(plot).height,
            head: getComputedStyle(document.querySelector('table.bars thead th:first-child')).display,
            group: getComputedStyle(document.querySelector('table.bars tr.group .plot')).display,
          };
        }"""
    )

    assert facts == {"columns": 1, "above": True, "beside": True, "head": "none", "group": "none"}


def test_the_bars_stand_on_their_percentages_with_every_value_outside_them(
    explored: Path, open_report
) -> None:
    for width in (1440, 390):
        page = open_report(explored, width)
        facts = page.eval(
            """() => [...document.querySelectorAll('table.bars')].flatMap((table) =>
              [...table.querySelectorAll('tbody tr:not(.group)')].map((row) => {
                const cell = row.querySelector('.plot');
                // Positions are of the plot's column; the columns beside it are the room for the values.
                const columns = getComputedStyle(cell).gridTemplateColumns.split(' ').map(parseFloat);
                const range = columns.length === 3;
                const left = cell.getBoundingClientRect().left + (range ? columns[0] : 0);
                const share = (x) => (x - left) / columns[range ? 1 : 0];
                const bars = [...row.querySelectorAll('i.bar')].map((b) => b.getBoundingClientRect());
                const words = [...row.querySelectorAll('.value, .end')].map((w) => w.getBoundingClientRect());
                return {
                  from: share(bars[0].left), to: share(bars[bars.length - 1].right),
                  clear: words.every((w) => bars.every((b) => w.right <= b.left + 1 || w.left >= b.right - 1)),
                  inside: words.every((w) => w.left >= table.getBoundingClientRect().left && w.right <= table.getBoundingClientRect().right),
                };
              }))"""
        )
        assert [(round(r["from"], 2), round(r["to"], 2)) for r in facts] == [
            (0, 0.4),
            (0, 0.66),
            (0, 1),
            (0, 1),
        ], width
        assert all(r["clear"] and r["inside"] for r in facts), width


def test_without_script_the_block_takes_no_room_and_the_tables_still_read(
    explored: Path, browser: Browser
) -> None:
    context = browser.new_context(
        viewport={"width": 1440, "height": 900}, java_script_enabled=False
    )
    try:
        page = context.new_page()
        page.goto(explored.resolve().as_uri())
        assert (
            page.locator("[data-explore]").evaluate("(e) => e.getBoundingClientRect().height") == 0
        )
        assert page.locator("table.bars").first.bounding_box()["height"] > 100  # type: ignore[index]
        assert page.locator("table.bars .value").first.is_visible()
    finally:
        context.close()


def test_a_block_that_cannot_be_read_says_why_and_the_page_stands(
    tmp_path: Path, open_report
) -> None:
    broken_block = (
        "<div data-explore>"
        '<script type="application/json">'
        '{"inputs": [{"id": "a", "levels": [1, 1], "start": 0}], "results": [{}]}'
        "</script></div>"
    )
    source, out = tmp_path / "broken.src.html", tmp_path / "broken.html"
    source.write_text(
        f'<header class="report-head"><h1>坏的</h1></header>\n<main>{broken_block}'
        "<p>后面的正文。</p></main>\n",
        encoding="utf-8",
    )
    # Build-time validation refuses malformed [data-explore] configs up front.
    assert html_report.main(["build", str(source), str(out)]) == 1

    # Even if a corrupted block reaches the browser directly, the runtime isolates the error
    # in place and keeps the rest of the report readable.
    valid_source = tmp_path / "valid.src.html"
    valid_source.write_text(
        '<header class="report-head"><h1>坏的</h1></header>\n<main>'
        '<div id="slot"></div><p>后面的正文。</p></main>\n',
        encoding="utf-8",
    )
    assert html_report.main(["build", str(valid_source), str(out)]) == 0
    out.write_text(
        out.read_text(encoding="utf-8").replace('<div id="slot"></div>', broken_block),
        encoding="utf-8",
    )

    page = open_report(out, 1280)

    said = page.eval("() => document.querySelector('[data-explore] .chart-error').textContent")
    assert said.startswith("这一块无法显示") and "inputs[0].levels" in said
    assert page.frame.locator("main p").is_visible()
    assert page.observed.clean(), page.observed
