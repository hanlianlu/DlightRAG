# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for deterministic binary resource conversion and OOXML preflight."""

from __future__ import annotations

import asyncio
import io
import json
import os
import socket
import tomllib
import zipfile
from collections.abc import Sequence
from pathlib import Path

import openpyxl
import pytest
from docx import Document
from openpyxl.drawing.image import Image as XLImage
from PIL import Image
from pptx import Presentation
from pptx.util import Inches

from dlightrag.engine.agent.run.resources.models import ResourceInput
from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
from dlightrag.engine.documents.converters import (
    ConvertedResource,
    DocumentConversionError,
    UnsafeArchiveError,
    convert_resource,
    is_convertible,
)
from dlightrag.engine.documents.converters import (
    _validate_archive_sizes as validate_archive_sizes,
)

_FIXTURES = Path(__file__).parent / "fixtures" / "resources"

_MIB = 1024 * 1024


def _png(color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buffer, "PNG")
    return buffer.getvalue()


def _docx_bytes(*, heading: str, body: str, image: bytes | None = None) -> bytes:
    document = Document()
    document.add_heading(heading, level=1)
    document.add_paragraph(body)
    if image is not None:
        document.add_picture(io.BytesIO(image))
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _pptx_bytes(*, title: str, image: bytes | None = None) -> bytes:
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[5])
    title_shape = slide.shapes.title
    assert title_shape is not None
    title_shape.text = title
    if image is not None:
        slide.shapes.add_picture(io.BytesIO(image), Inches(1), Inches(1))
    buffer = io.BytesIO()
    presentation.save(buffer)
    return buffer.getvalue()


def _xlsx_bytes(
    *,
    sheet_title: str,
    cells: dict[str, str | int | float],
    image: bytes | None = None,
    image_cell: str = "B2",
) -> bytes:
    workbook = openpyxl.Workbook()
    worksheet = workbook.active
    assert worksheet is not None
    worksheet.title = sheet_title
    for coordinate, value in cells.items():
        worksheet[coordinate] = value
    if image is not None:
        worksheet.add_image(XLImage(io.BytesIO(image)), image_cell)
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


async def test_html_conversion_yields_semantic_text() -> None:
    content = (_FIXTURES / "sample.html").read_bytes()

    result = await convert_resource(content, filename="sample.html", declared_mime="text/html")

    assert isinstance(result, ConvertedResource)
    assert "Acme Quarterly Summary" in result.text
    assert "Revenue" in result.text
    assert "<h1>" not in result.text
    assert result.visuals == ()


async def test_the_header_of_an_inline_xbrl_page_is_not_its_text() -> None:
    "A browser shows none of it, and it stands before the first page of every report filed in the format."
    page = (
        b"<html><body><div style='display:none'><ix:header><ix:hidden>0000901832 false</ix:hidden>\n"
        b"<ix:resources><xbrli:context>2025-12-31</xbrli:context></ix:resources></ix:header></div>"
        b"<p>FORM <ix:nonNumeric name='dei:DocumentType'>20-F</ix:nonNumeric></p></body></html>"
    )
    converted = await convert_resource(page, filename="report.htm", declared_mime=None)
    assert converted.text.strip() == "FORM 20-F"


def _chart(points: Sequence[object]) -> bytes:
    data = {"option": {"title": {"text": "Price", "subtext": "USD"}}, "tips": points}
    return (
        b'<html><body><p>Up two thirds in three years.</p><figure class="chart" data-chart="p"></figure>'
        b'<script type="application/json" id="chart-p">' + json.dumps(data).encode() + b"</script>"
        b'<script type="application/json" id="sources">{"s1": "not for the reader"}</script></body></html>'
    )


async def test_a_chart_of_a_built_report_is_read_as_the_figures_it_draws() -> None:
    "Who reads a page's words sees whether a sentence and the chart beside it agree."
    points = [["2024", ["Close", "100"], ["Market", "90"]], ["2025", ["Close", "<142>"]]]
    text = (await convert_resource(_chart(points), filename="report.html", declared_mime=None)).text
    assert "Price, USD" in text and "| 2024 | 100 | 90 |" in text and "| 2025 | <142> |" in text
    assert "not for the reader" not in text
    # a price a week for years is one week in so many, and the last
    weeks = [[f"w{n}", ["Close", str(n)]] for n in range(261)]
    text = (await convert_resource(_chart(weeks), filename="report.html", declared_mime=None)).text
    assert "(261 points, one in 11)" in text and "| w260 | 260 |" in text
    assert text.count("| w") == 24
    # a complete partition (such as a distribution histogram) keeps every bin so totals sum to 100%
    bins = [[f"b{n}", ["Share", "2.5%"]] for n in range(40)]
    full_chart = _chart(bins).replace(b'"tips":', b'"allPoints": true, "tips":')
    text = (await convert_resource(full_chart, filename="report.html", declared_mime=None)).text
    assert "(40 points" not in text
    assert text.count("| b") == 40
    # non-boolean allPoints is ignored rather than disabling downsampling
    bad_flag_chart = _chart(bins).replace(b'"tips":', b'"allPoints": "yes", "tips":')
    bad_text = (
        await convert_resource(bad_flag_chart, filename="report.html", declared_mime=None)
    ).text
    assert "(40 points, one in 2)" in bad_text
    # data that is not the builder's is no table and no failure
    broken = _chart(points).replace(b'"option"', b'"other"')
    assert (
        "Close"
        not in (await convert_resource(broken, filename="report.html", declared_mime=None)).text
    )


async def test_html_conversion_strips_interactive_ui_chrome_elements() -> None:
    page = (
        "<html><body>"
        '<p class="note" data-ui-chrome>点击标题展开正文、图表和来源<span>（嵌套提示）</span></p>'
        "<h3>3 个分项问题与结论 <small data-ui-chrome>点击展开论证与证据</small></h3>"
        "<p>正文结论保留完整。</p>"
        "</body></html>"
    ).encode()
    converted = await convert_resource(page, filename="report.html", declared_mime="text/html")
    assert "点击标题展开" not in converted.text
    assert "嵌套提示" not in converted.text
    assert "点击展开论证与证据" not in converted.text
    assert "3 个分项问题与结论" in converted.text
    assert "正文结论保留完整。" in converted.text


async def test_ui_chrome_stripper_handles_html5_optional_end_tags_case_cdata_and_encodings() -> (
    None
):
    from dlightrag.engine.documents.converters import _strip_ui_chrome

    # HTML5 unclosed <p> inside/before sibling <p>, stray end tag, and uppercase attribute
    page = (
        b"<html><body>"
        b"<p data-ui-chrome>unclosed hint<p>SURVIVED-AFTER-P"
        b"<div DATA-UI-CHROME><p>nested a<p>nested b</span></div>"
        b"<p>SURVIVED-AFTER-DIV</p>"
        b"</body></html>"
    )
    converted = await convert_resource(page, filename="report.html", declared_mime="text/html")
    assert "unclosed hint" not in converted.text
    assert "nested a" not in converted.text
    assert "nested b" not in converted.text
    assert "SURVIVED-AFTER-P" in converted.text
    assert "SURVIVED-AFTER-DIV" in converted.text

    # CDATA sections outside stripped elements survive intact
    cdata_doc = b"<svg><small data-ui-chrome>drop</small><text><![CDATA[keep & 1]]></text></svg>"
    stripped_cdata, _ = _strip_ui_chrome(cdata_doc, charset=None)
    assert b"drop" not in stripped_cdata
    assert b"<![CDATA[keep & 1]]>" in stripped_cdata

    # Non-UTF-8 HTML (GBK) with data-ui-chrome decodes and strips cleanly without replacement chars
    gbk_with_chrome = (
        '<html><head><meta charset="gbk"></head><body>'
        "<small data-ui-chrome>点击展开</small><p>中文财报数据完整保留</p>"
        "</body></html>"
    ).encode("gbk")
    gbk_converted = await convert_resource(
        gbk_with_chrome, filename="gbk.html", declared_mime="text/html; charset=gbk"
    )
    assert "点击展开" not in gbk_converted.text
    assert "中文财报数据完整保留" in gbk_converted.text

    # Plain prose mentioning "data-ui-chrome" without the attribute passes raw bytes through intact
    latin1_no_attr = (
        '<html><head><meta charset="iso-8859-1"></head><body><p>café data-ui-chrome note</p></body></html>'
    ).encode("iso-8859-1")
    raw_out, raw_charset = _strip_ui_chrome(latin1_no_attr, charset="iso-8859-1")
    assert raw_out == latin1_no_attr
    assert raw_charset == "iso-8859-1"
    latin1_converted = await convert_resource(
        latin1_no_attr, filename="latin1.html", declared_mime="text/html; charset=iso-8859-1"
    )
    assert "café data-ui-chrome note" in latin1_converted.text


async def test_csv_conversion_yields_table_rows() -> None:
    content = (_FIXTURES / "sample.csv").read_bytes()

    result = await convert_resource(content, filename="sample.csv", declared_mime="text/csv")

    assert "Widget" in result.text
    assert "1200" in result.text


async def test_pdf_conversion_extracts_text() -> None:
    content = (_FIXTURES / "sample.pdf").read_bytes()

    result = await convert_resource(content, filename="report.pdf", declared_mime="application/pdf")

    assert "Quarterly Revenue Report" in result.text
    assert "subscription" in result.text


async def test_docx_image_becomes_visual_handle_without_base64() -> None:
    content = _docx_bytes(
        heading="Master Agreement",
        body="Total liability is capped at fees paid.",
        image=_png((220, 20, 20)),
    )

    result = await convert_resource(content, filename="contract.docx", declared_mime=DOCX_MIME)

    assert "Total liability" in result.text
    assert "data:image" not in result.text
    assert "base64" not in result.text
    assert len(result.visuals) == 1
    visual = result.visuals[0]
    assert visual.media_type == "image/png"
    assert visual.data.startswith(b"\x89PNG")
    assert visual.handle_id not in result.text  # No invented inline placement.
    assert visual.origin_part == "word/media/image1.png"
    assert visual.anchor is None


async def test_pptx_image_becomes_visual_handle() -> None:
    content = _pptx_bytes(title="Roadmap Milestones", image=_png((0, 180, 0)))

    result = await convert_resource(content, filename="deck.pptx", declared_mime=PPTX_MIME)

    assert "Roadmap Milestones" in result.text
    assert "data:image" not in result.text
    assert len(result.visuals) == 1
    assert result.visuals[0].data.startswith(b"\x89PNG")


async def test_xlsx_image_carries_sheet_and_cell_anchor() -> None:
    content = _xlsx_bytes(
        sheet_title="Financials",
        cells={"A1": "Revenue", "B1": 1200},
        image=_png((10, 10, 220)),
        image_cell="B2",
    )

    result = await convert_resource(content, filename="model.xlsx", declared_mime=XLSX_MIME)

    assert "Revenue" in result.text
    assert "data:image" not in result.text
    assert len(result.visuals) == 1
    visual = result.visuals[0]
    assert visual.anchor == "Financials!B2"
    assert visual.data.startswith(b"\x89PNG")


async def test_conversion_performs_no_network_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked_connect(*args: object, **kwargs: object) -> None:
        raise AssertionError("conversion attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", _blocked_connect)
    html = b'<html><body><p>See <img src="https://evil.example/x.png"></p></body></html>'

    result = await convert_resource(html, filename="page.html", declared_mime="text/html")

    assert isinstance(result, ConvertedResource)


def test_is_convertible_routing() -> None:
    assert is_convertible("a.docx", None)
    assert is_convertible(None, XLSX_MIME)
    assert is_convertible("data.CSV", None)
    assert not is_convertible("notes.txt", "text/plain")
    assert not is_convertible(None, "application/json")


async def test_unconvertible_resource_is_rejected() -> None:
    with pytest.raises(DocumentConversionError):
        await convert_resource(b"plain", filename="notes.txt", declared_mime="text/plain")


def test_archive_entry_count_limit() -> None:
    sizes = [(0, 0)] * 10_001

    with pytest.raises(UnsafeArchiveError):
        validate_archive_sizes(sizes)


def test_archive_per_entry_size_limit() -> None:
    sizes = [(1024, 1024), (200 * _MIB, 4096)]

    with pytest.raises(UnsafeArchiveError):
        validate_archive_sizes(sizes)


def test_archive_total_size_limit() -> None:
    sizes = [(90 * _MIB, 90 * _MIB) for _ in range(6)]

    with pytest.raises(UnsafeArchiveError):
        validate_archive_sizes(sizes)


def test_archive_expansion_ratio_limit() -> None:
    sizes = [(50 * _MIB, 1024)]

    with pytest.raises(UnsafeArchiveError):
        validate_archive_sizes(sizes)


def test_archive_within_limits_is_accepted() -> None:
    validate_archive_sizes([(1024, 512), (2048, 1024)])


async def test_real_ratio_bomb_docx_is_rejected() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", b"\x00" * (2 * _MIB))
    bomb = buffer.getvalue()

    with pytest.raises(UnsafeArchiveError):
        await convert_resource(bomb, filename="bomb.docx", declared_mime=DOCX_MIME)


async def test_eight_concurrent_conversions_do_not_cross_contaminate() -> None:
    payloads = [
        _docx_bytes(
            heading=f"Report {index}",
            body=f"Marker token unique-{index}.",
            image=_png((index * 20 % 256, 30, 200)),
        )
        for index in range(8)
    ]

    results = await asyncio.gather(
        *(
            convert_resource(payload, filename=f"r{index}.docx", declared_mime=DOCX_MIME)
            for index, payload in enumerate(payloads)
        )
    )

    for index, result in enumerate(results):
        assert f"unique-{index}" in result.text
        other_markers = [f"unique-{other}" for other in range(8) if other != index]
        assert not any(marker in result.text for marker in other_markers)
        assert len(result.visuals) == 1


def test_markitdown_extras_are_selected_only() -> None:
    dependencies = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"][
        "dependencies"
    ]
    markitdown = [dep for dep in dependencies if dep.startswith("markitdown")]

    assert len(markitdown) == 1
    extras = set(markitdown[0].split("[", 1)[1].split("]", 1)[0].split(","))
    assert extras == {"pdf", "docx", "pptx", "xlsx"}
    assert "all" not in markitdown[0]
    assert any(dep.startswith("pypdfium2") for dep in dependencies)
    assert any(dep.startswith("openpyxl") for dep in dependencies)


def test_no_forbidden_binary_reader_extras_in_lock() -> None:
    lock = Path("uv.lock").read_text(encoding="utf-8")

    forbidden = [
        "azure-ai-documentintelligence",
        "easyocr",
        "pytesseract",
        "pydub",
        "speechrecognition",
        "youtube-transcript-api",
        "xlrd",
    ]
    present = [name for name in forbidden if f'name = "{name}"' in lock]
    assert present == []


async def test_registry_read_routes_docx_to_visual_handle() -> None:
    content = _docx_bytes(
        heading="Master Agreement",
        body="Total liability is capped.",
        image=_png((200, 10, 10)),
    )
    async with ResourceRegistry() as registry:
        resource_id = registry.register(
            ResourceInput(filename="contract.docx", content=content, declared_mime=DOCX_MIME)
        )
        result = await registry.read(resource_id, max_window_tokens=1_000)

    assert "Total liability" in result.content
    assert "data:image" not in result.content
    assert len(result.visual_handles) == 1
    assert result.visual_handles[0].handle_id not in result.content
    assert "package part word/media/image1.png" in (result.visual_handles[0].label or "")


async def test_registry_read_surfaces_xlsx_cell_anchor_label() -> None:
    content = _xlsx_bytes(
        sheet_title="Financials",
        cells={"A1": "Revenue", "B1": 1200},
        image=_png((10, 10, 220)),
        image_cell="B2",
    )
    async with ResourceRegistry() as registry:
        resource_id = registry.register(
            ResourceInput(filename="model.xlsx", content=content, declared_mime=XLSX_MIME)
        )
        result = await registry.read(resource_id, max_window_tokens=1_000)

    assert len(result.visual_handles) == 1
    assert result.visual_handles[0].label == "Financials!B2"


async def test_registry_text_resource_has_no_visual_handles() -> None:
    async with ResourceRegistry() as registry:
        resource_id = registry.register(
            ResourceInput(filename="notes.txt", content=b"plain notes", declared_mime="text/plain")
        )
        result = await registry.read(resource_id, max_window_tokens=1_000)

    assert result.content == "plain notes"
    assert result.visual_handles == ()


async def test_html_is_converted_in_the_charset_its_media_type_declares() -> None:
    """The transport's charset beats the document's own ``<meta charset>``.

    A rendered page is serialized as UTF-8 whatever its meta still says, and a server
    that declares UTF-8 in its Content-Type means it, as a browser reads it.
    """
    page = '<html><head><meta charset="iso-8859-1"></head><body><p>café</p></body></html>'.encode()

    declared = await convert_resource(
        page, filename="page.html", declared_mime="text/html; charset=utf-8"
    )

    assert "café" in declared.text


@pytest.mark.parametrize(
    "declared", ["application/pdf; charset=binary", "text/html; charset=nonsense"]
)
async def test_a_charset_no_codec_knows_is_no_charset_at_all(declared: str) -> None:
    page = b"<html><body><p>plain ascii</p></body></html>"

    converted = await convert_resource(page, filename="page.html", declared_mime=declared)

    assert "plain ascii" in converted.text


def test_the_conversion_path_disables_model_telemetry_once(monkeypatch) -> None:
    """The ONNX runtime's telemetry worker must never start: it races its own teardown."""
    import onnxruntime

    from dlightrag.engine.documents import converters

    calls: list[bool] = []
    monkeypatch.setattr(onnxruntime, "disable_telemetry_events", lambda: calls.append(True))
    monkeypatch.setattr(converters, "_MODEL_TELEMETRY_DISABLED", False)
    monkeypatch.delenv("ORT_DISABLE_TELEMETRY", raising=False)

    converters.disable_model_telemetry()
    converters.disable_model_telemetry()

    assert calls == [True]
    assert os.environ["ORT_DISABLE_TELEMETRY"] == "1", "an ONNX runtime here reports nothing"
