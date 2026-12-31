# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Deterministic document conversion with OOXML preflight.

Only HTML, CSV, PDF, DOCX, PPTX, and XLSX are admitted. PDF, DOCX and XLSX text
use firecrawl-anydoc 0.2.5 with local OCR rejection; a PDF it refuses whole is read
page by page (:func:`_convert_pdf_pages`). MarkItDown runs with
plugins disabled and never fetches the network: DlightRAG hands it admitted bytes
and explicit :class:`StreamInfo`. A fresh converter is built per call so no
mutable state is shared between concurrent conversions. OOXML archives pass a
central-directory size preflight before any converter opens them, so a zip bomb
is rejected without decompressing attack-sized data. DOCX images come from typed asset occurrences independently of Markdown;
incumbent Office images are replaced with compact handles;
XLSX images are pulled from the workbook with their sheet/cell anchor.

Callers with no Run use it as the Resource Registry does. A failure raises
:class:`DocumentConversionError`; one refused for a limit, the deadline, cancellation or an
unsafe archive is its :class:`ConversionRefusedError`, which no caller retries.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import codecs
import html
import io
import json
import os
import re
import time
import zipfile
from collections.abc import Container
from dataclasses import dataclass, replace
from html.parser import HTMLParser
from importlib.metadata import PackageNotFoundError, version
from itertools import groupby
from pathlib import Path
from threading import Event
from types import ModuleType
from typing import Any

import openpyxl
from bs4 import UnicodeDammit
from markdown_it import MarkdownIt
from openpyxl.utils import get_column_letter

from dlightrag.engine.documents.charset import declared_charset
from dlightrag.engine.documents.docx_assets import (
    AssetBindingError,
    bind_docx_fallback_images,
    docx_asset_occurrences,
)
from dlightrag.engine.documents.pdf import (
    PageUnreadable,
    PdfUnreadable,
    count_pages,
    cut_pages,
    read_pages,
)

# Physical archive-safety limits. These are internal decompression bounds, not
# the public attachment-size quotas, so an OOXML file that is admissible by byte
# size can still be rejected here if its internal expansion looks like a bomb.
_MAX_OOXML_ENTRIES = 10_000
_MAX_OOXML_ENTRY_BYTES = 100 * 1024 * 1024
_MAX_OOXML_TOTAL_BYTES = 512 * 1024 * 1024
_MAX_OOXML_EXPANSION_RATIO = 100
#: The header of an inline XBRL document (a listed company's annual report): contexts, units and hidden facts for a machine,
#: which the standard has no browser show. It stands before the first page of the report and can be as long as dozens of them.
_INLINE_XBRL_HEADER = re.compile(rb"<ix:header\b.*?</ix:header\s*>", re.DOTALL | re.IGNORECASE)
#: The data of a chart of a page that ``html-report`` built (``chart-render/html_report.py``): a script the browser draws.
_REPORT_CHART = re.compile(
    rb'<script type="application/json" id="chart-[^"]+">(.*?)</script>', re.DOTALL
)
#: The rows a chart is told in at the most: of a longer one, a price a week for years, one in so many and the last.
_CHART_ROWS = 24
#: Complete partitions (such as a probability distribution histogram) keep every bin up to this cap.
_CHART_ALL_ROWS = 100
#: HTML void elements that carry no closing tag, for stripping interactive-only `data-ui-chrome` blocks.
_HTML_VOID_TAGS = frozenset(
    "area base br col embed hr img input link meta param source track wbr".split()
)
#: HTML5 block tags whose start tag implicitly closes an open `<p>`.
_HTML_P_CLOSING_TAGS = frozenset(
    (
        "address article aside blockquote details dialog dd div dl dt fieldset figcaption figure "
        "footer form h1 h2 h3 h4 h5 h6 header hgroup hr li main nav ol p pre section table ul"
    ).split()
)
#: One conversion's budget, shared across preflight, candidate and (at most one)
#: fallback. It is an adoption/start-work deadline, not a native thread kill.
MAX_CONVERSION_SECONDS = 120.0
_ANYDOC_VERSION = "0.2.5"
#: The converter a text names that was made page by page (:func:`_convert_pdf_pages`): its lines say which page they are of.
PDF_PAGES = "pypdfium2"

_DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
_XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


class DocumentConversionError(Exception):
    """Raised when an admitted document cannot be converted deterministically."""

    def __init__(
        self,
        message: str,
        *,
        converter: str = "markitdown",
        converter_version: str | None = None,
        fallback_reason: str | None = None,
    ) -> None:
        super().__init__(message)
        self.converter = converter
        self.converter_version = converter_version or version(
            "dlightrag" if converter == "resource-host" else converter
        )
        self.fallback_reason = fallback_reason


class ConversionRefusedError(DocumentConversionError):
    """Terminal refusal for a resource, deadline, cancellation or archive-safety limit; never retry."""


class ConversionLimitError(ConversionRefusedError):
    """Terminal conversion resource/deadline/cancellation refusal; never retry."""


class UnsafeArchiveError(ConversionRefusedError):
    """Raised when an OOXML archive exceeds a physical decompression limit."""

    def __init__(self, message: str) -> None:
        super().__init__(message, converter="resource-host")


@dataclass(frozen=True)
class ExtractedVisual:
    """An image pulled out of a converted resource with its anchor and bytes."""

    handle_id: str
    anchor: str | None
    media_type: str
    data: bytes
    origin_part: str | None = None


@dataclass(frozen=True)
class ConvertedResource:
    """Deterministic text view plus the visuals extracted from one resource."""

    text: str
    visuals: tuple[ExtractedVisual, ...]
    extraction_status: str = "usable_text_unverified_coverage"
    converter: str = "markitdown"
    converter_version: str = version("markitdown")
    fallback_reason: str | None = None
    known_ocr_pages: tuple[int, ...] = ()
    known_page_count: int | None = None
    note: str | None = None


@dataclass(frozen=True)
class _ConversionBudget:
    deadline: float
    cancelled: Event

    def check(self, *, converter: str = "resource-host") -> None:
        if self.cancelled.is_set() or time.monotonic() >= self.deadline:
            raise ConversionLimitError("conversion total budget exhausted", converter=converter)


@dataclass(frozen=True)
class _Route:
    extension: str
    mimetype: str
    is_ooxml: bool
    is_xlsx: bool


_ROUTES: dict[str, _Route] = {
    ".html": _Route(".html", "text/html", False, False),
    ".htm": _Route(".htm", "text/html", False, False),
    ".csv": _Route(".csv", "text/csv", False, False),
    ".pdf": _Route(".pdf", "application/pdf", False, False),
    ".docx": _Route(".docx", _DOCX_MIME, True, False),
    ".pptx": _Route(".pptx", _PPTX_MIME, True, False),
    ".xlsx": _Route(".xlsx", _XLSX_MIME, True, True),
}
_MIME_TO_ROUTE: dict[str, _Route] = {route.mimetype: route for route in _ROUTES.values()}
#: The formats a converter turns into text, by file extension (without the dot).
CONVERTED_EXTENSIONS: frozenset[str] = frozenset(route[1:] for route in _ROUTES)


def _resolve_route(filename: str | None, declared_mime: str | None) -> _Route | None:
    if filename:
        suffix = Path(filename).suffix.lower()
        route = _ROUTES.get(suffix)
        if route is not None:
            return route
    if declared_mime:
        return _MIME_TO_ROUTE.get(declared_mime.split(";", 1)[0].strip().lower())
    return None


def conversion_format(filename: str | None, declared_mime: str | None) -> str | None:
    """The admitted converter format (without a dot), using conversion's route precedence."""
    route = _resolve_route(filename, declared_mime)
    return route.extension[1:] if route is not None else None


def is_convertible(filename: str | None, declared_mime: str | None) -> bool:
    """Return whether an admitted suffix/MIME pair routes to a binary converter."""
    return conversion_format(filename, declared_mime) is not None


async def convert_resource(
    content: bytes,
    *,
    filename: str | None,
    declared_mime: str | None,
    deadline: float | None = None,
) -> ConvertedResource:
    """Convert admitted binary *content* to text and extracted visuals off-loop.

    ``deadline``, a ``time.monotonic()`` instant, can only shorten this conversion's
    budget, so several conversions can share one: a conversion that starts after it
    is refused like one that runs past it.
    """
    route = _resolve_route(filename, declared_mime)
    if route is None:
        raise DocumentConversionError("resource type is not an admitted binary format")
    budget_end = time.monotonic() + MAX_CONVERSION_SECONDS
    budget = _ConversionBudget(
        budget_end if deadline is None else min(budget_end, deadline), Event()
    )
    charset = _known_charset(declared_mime)
    work = asyncio.create_task(asyncio.to_thread(_convert_sync, content, route, budget, charset))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        # Cancellation cannot stop native work. Signal no more parser starts or
        # output adoption, then consume repeated cancellation requests until the
        # worker is joined. The caller-facing Registry task remains cancelled.
        budget.cancelled.set()
        current = asyncio.current_task()
        while current is not None and current.cancelling():
            current.uncancel()
        while not work.done():
            try:
                await asyncio.shield(work)
            except asyncio.CancelledError:
                budget.cancelled.set()
                while current is not None and current.cancelling():
                    current.uncancel()
        return work.result()


def _known_charset(declared_mime: str | None) -> str | None:
    """The charset a declared media type names, when Python can decode with it.

    The HTML specification gives the transport's charset precedence over a document's own
    ``<meta charset>``, and the serialized DOM of a rendered page is UTF-8 whatever its
    meta says. A name no codec knows, such as ``binary`` on a PDF, is no charset at all.
    """
    name = declared_charset(declared_mime)
    if name is None:
        return None
    try:
        codecs.lookup(name)
    except LookupError:
        return None
    return name


def _convert_sync(
    content: bytes, route: _Route, budget: _ConversionBudget, charset: str | None
) -> ConvertedResource:
    budget.check()
    if route.is_ooxml:
        _preflight_ooxml(content)
    budget.check()
    if route.extension in {".docx", ".pdf", ".xlsx"}:
        return _convert_anydoc(content, route, budget, charset)
    if route.mimetype == "text/html":
        content = _INLINE_XBRL_HEADER.sub(b"", content)
        content, charset = _strip_ui_chrome(content, charset)
        content = _REPORT_CHART.sub(_chart_table, content)
    budget.check()
    result = _convert_markitdown(content, route, charset)
    budget.check()
    return result


class _UiChromeStripper(HTMLParser):
    """Remove elements marked `data-ui-chrome` (interactive click hints) from HTML text extraction."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.parts: list[str] = []
        self.stripped = False
        self._skip_stack: list[str] = []

    def _unwind_implicit_p(self, tag_lower: str) -> None:
        if self._skip_stack and self._skip_stack[-1] == "p" and tag_lower in _HTML_P_CLOSING_TAGS:
            self._skip_stack.pop()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_lower = tag.lower()
        self._unwind_implicit_p(tag_lower)
        if self._skip_stack:
            if tag_lower not in _HTML_VOID_TAGS:
                self._skip_stack.append(tag_lower)
            return
        if any(name.lower() == "data-ui-chrome" for name, _ in attrs):
            self.stripped = True
            if tag_lower not in _HTML_VOID_TAGS:
                self._skip_stack.append(tag_lower)
            return
        raw = self.get_starttag_text()
        if raw is not None:
            self.parts.append(raw)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_lower = tag.lower()
        self._unwind_implicit_p(tag_lower)
        if self._skip_stack:
            return
        if any(name.lower() == "data-ui-chrome" for name, _ in attrs):
            self.stripped = True
            return
        raw = self.get_starttag_text()
        if raw is not None:
            self.parts.append(raw)

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if self._skip_stack:
            for depth in range(len(self._skip_stack) - 1, -1, -1):
                if self._skip_stack[depth] == tag_lower:
                    del self._skip_stack[depth:]
                    return
            return
        self.parts.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        if not self._skip_stack:
            self.parts.append(data)

    def handle_entityref(self, name: str) -> None:
        if not self._skip_stack:
            self.parts.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if not self._skip_stack:
            self.parts.append(f"&#{name};")

    def handle_comment(self, data: str) -> None:
        if not self._skip_stack:
            self.parts.append(f"<!--{data}-->")

    def handle_decl(self, decl: str) -> None:
        if not self._skip_stack:
            self.parts.append(f"<!{decl}>")

    def handle_pi(self, data: str) -> None:
        if not self._skip_stack:
            self.parts.append(f"<?{data}>")

    def unknown_decl(self, data: str) -> None:
        if not self._skip_stack:
            head = data.lstrip().split("[", 1)[0].split(None, 1)[0].lower() if data.strip() else ""
            close = "]>" if head in {"if", "else", "endif"} else "]]>"
            self.parts.append(f"<![{data}{close}")


def _decode_html_markup(content: bytes, charset: str | None) -> str:
    if charset is not None:
        return content.decode(charset, errors="replace")
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return UnicodeDammit(content, is_html=True).unicode_markup or content.decode(
            "utf-8", errors="replace"
        )


def _strip_ui_chrome(content: bytes, charset: str | None) -> tuple[bytes, str | None]:
    """Drop interactive-only `data-ui-chrome` elements before HTML-to-Markdown conversion."""
    if b"data-ui-chrome" not in content.lower():
        return content, charset
    stripper = _UiChromeStripper()
    stripper.feed(_decode_html_markup(content, charset))
    stripper.close()
    if not stripper.stripped:
        return content, charset
    return "".join(stripper.parts).encode("utf-8"), "utf-8"


def _chart_table(chart: re.Match[bytes]) -> bytes:
    """A built report's chart as a table, its title over the figures its tooltip shows at each point, so that who reads the
    page's words reads what it draws. Nothing where its data is not the builder's."""
    try:
        data: Any = json.loads(chart[1])
        title: dict[str, Any] = data["option"].get("title") or {}
        points: list[tuple[str, dict[str, Any]]] = [
            (str(at), dict(shown)) for at, *shown in data.get("tips") or ()
        ]
    except KeyError, TypeError, ValueError, AttributeError:
        return b""
    limit = _CHART_ALL_ROWS if data.get("allPoints") is True else _CHART_ROWS
    step = -(-len(points) // limit) or 1
    kept = points[::-step][::-1]
    names = list(dict.fromkeys(name for _, shown in kept for name in shown))
    rows = [["", *names], *([at, *(shown.get(name, "") for name in names)] for at, shown in kept)]
    title_parts: tuple[Any, Any] = (title.get("text"), title.get("subtext"))
    heading = ", ".join(str(part) for part in title_parts if part)
    if step > 1:
        heading += f" ({len(points)} points, one in {step})"
    body = "".join(
        f"<tr>{''.join(f'<td>{html.escape(str(cell))}</td>' for cell in row)}</tr>" for row in rows
    )
    table = f"<table>{body}</table>" if points else ""
    return f"<p>{html.escape(heading)}</p>{table}".encode()


def _load_anydoc() -> ModuleType:
    # A different distribution/version is configuration failure, not fallback.
    try:
        installed = version("firecrawl-anydoc")
    except PackageNotFoundError as exc:
        raise RuntimeError("required firecrawl-anydoc distribution is missing") from exc
    if installed != _ANYDOC_VERSION:
        raise RuntimeError("qualified firecrawl-anydoc 0.2.5 is required")
    import anydoc

    return anydoc


def _convert_anydoc(
    content: bytes, route: _Route, budget: _ConversionBudget, charset: str | None
) -> ConvertedResource:
    engine = "firecrawl-anydoc"
    budget.check(converter=engine)
    reason: str | None = None
    candidate: ModuleType | None = None
    takes: Container[
        int
    ] = ()  # the pages of a refused PDF that the converter would take without the others
    try:
        candidate = _load_anydoc()
    except (ImportError, OSError) as exc:
        if isinstance(exc, OSError) and exc.errno == 12:
            raise MemoryError("native initialization exhausted memory") from exc
        reason = f"firecrawl-anydoc@{_ANYDOC_VERSION}:init:{type(exc).__name__}"
    else:
        budget.check(converter=engine)
        try:
            text = candidate.to_markdown_bytes(content, format=route.extension[1:], ocr="reject")
            budget.check(converter=engine)
            note = None
            visuals: tuple[ExtractedVisual, ...] = ()
            if route.extension == ".docx":
                document = candidate.to_document(content, format="docx")
                budget.check(converter=engine)
                occurrences, note = docx_asset_occurrences(document, content)
                visuals = tuple(
                    ExtractedVisual(
                        handle_id=f"vis-{index + 1}",
                        anchor=None,  # Package membership is not physical placement.
                        media_type=media,
                        data=data,
                        origin_part=part,
                    )
                    for index, (part, media, data) in enumerate(occurrences)
                )
            elif route.is_xlsx:
                # Text display values and anchored source images are independent.
                # No structured candidate parse (it supplies no XLSX assets), no
                # formula evaluation, external fetch or Office-page rendering.
                try:
                    visuals = tuple(_extract_xlsx_visuals(content))
                except MemoryError:
                    raise
                except Exception as exc:  # never adopt text without required assets
                    budget.check(converter=engine)
                    raise DocumentConversionError(
                        "XLSX source image extraction failed", converter=engine
                    ) from exc
        except AssetBindingError as exc:
            raise ConversionLimitError(
                "candidate asset verification refused", converter=engine
            ) from exc
        except candidate.ResourceLimitError as exc:
            raise ConversionLimitError(
                "native conversion resource limit", converter=engine
            ) from exc
        except (
            candidate.MalformedError,
            candidate.MissingPartError,
            candidate.NeedsOcrError,
            candidate.UnsupportedError,
        ) as exc:
            if isinstance(exc, candidate.UnsupportedError) and route.extension != ".pdf":
                budget.check(converter=engine)
                return ConvertedResource(
                    text="",
                    visuals=(),
                    extraction_status="known_incomplete",
                    converter=engine,
                    converter_version=_ANYDOC_VERSION,
                    note="Candidate cannot represent this source; no partial output was adopted.",
                )
            reason = f"firecrawl-anydoc@{_ANYDOC_VERSION}:parse:{type(exc).__name__}"
            if isinstance(exc, candidate.NeedsOcrError):  # only a PDF's pages are ever asked for
                takes = set(range(1, exc.page_count + 1)) - set(exc.pages)
        except candidate.EncryptedError as exc:
            raise DocumentConversionError("encrypted document", converter=engine) from exc
        else:
            budget.check(converter=engine)
            return ConvertedResource(
                text=text,
                visuals=visuals,
                converter=engine,
                converter_version=_ANYDOC_VERSION,
                extraction_status="known_incomplete"
                if note
                else ("usable_text_unverified_coverage" if text.strip() else "no_extracted_text"),
                note=note,
            )
    # Only reached after candidate import/native work has ended. No empty retry,
    # reverse loop, speculative parse or renewed time allowance.
    budget.check(converter=engine)
    try:
        if route.extension == ".pdf":
            result = _convert_pdf_pages(content, budget, candidate, takes)
        else:
            result = _convert_markitdown(content, route, charset)
    except DocumentConversionError as exc:
        exc.fallback_reason = reason
        raise
    budget.check()
    return replace(result, fallback_reason=reason)


def _convert_pdf_pages(
    content: bytes, budget: _ConversionBudget, candidate: ModuleType | None, takes: Container[int]
) -> ConvertedResource:
    """A PDF its converter refuses whole, made into text a part at a time.

    One page it would rather recognise makes it refuse the document: a scanned signature page, or a font whose
    characters it does not trust, as all the pages of a bank's annual report can have. The pages it ``takes`` go
    back to it, each run of them as one PDF, and come out with their tables. Of every other page the text is the
    words it holds, which are those a reader could copy out of it; a page that holds none is named.
    """
    try:
        pages = count_pages(content)
        words: list[str] = []
        try:
            for page in read_pages(content):
                budget.check(converter=PDF_PAGES)
                words.append(page.replace("\r\n", "\n").strip())
        except PageUnreadable:
            words += [""] * (pages - len(words))  # nor are the pages after it read
        parts: list[str] = []
        silent: list[int] = []
        for taken, run in groupby(range(1, pages + 1), key=takes.__contains__):
            numbers = list(run)
            budget.check(converter=PDF_PAGES)
            laid_out = _anydoc_pages(candidate, content, numbers) if candidate and taken else None
            if laid_out is not None:
                parts.append(f"<!-- pages {numbers[0]}-{numbers[-1]} -->\n{laid_out}")
                continue
            parts += [f"<!-- page {n} -->\n{words[n - 1]}" for n in numbers if words[n - 1]]
            silent += [n for n in numbers if not words[n - 1]]
    except PdfUnreadable as exc:
        raise DocumentConversionError("the PDF cannot be opened", converter=PDF_PAGES) from exc
    return ConvertedResource(
        text="\n\n".join(parts),
        visuals=(),
        converter=PDF_PAGES,
        converter_version=version(PDF_PAGES),
        extraction_status="known_incomplete" if silent else "usable_text_unverified_coverage",
        known_ocr_pages=tuple(silent),
        known_page_count=pages,
        note=(
            "The converter refused this PDF whole, so it was read in parts: after `<!-- page N -->` "
            "come the words that page holds, with no table laid out; after `<!-- pages N-M -->`, "
            "those pages as converted. Where words are missing or garbled, view the page."
            if parts
            else "No page of this PDF holds words: it is a scan, or blank. View its pages."
        ),
    )


def _anydoc_pages(candidate: ModuleType, content: bytes, numbers: list[int]) -> str | None:
    """These pages of a PDF, counted from 1, as the converter lays them out; None where it refuses them too."""
    part = cut_pages(content, [number - 1 for number in numbers])
    try:
        return candidate.to_markdown_bytes(part, format="pdf", ocr="reject").strip() or None
    except candidate.ConvertError:
        return None


def disable_model_telemetry() -> None:
    """Load the conversion stack without the ONNX runtime's telemetry client.

    MarkItDown's file-type detector runs on an ONNX runtime that carries Microsoft's 1DS
    telemetry: its uploader reports the runtime's own model metadata and this machine's
    identifiers to a service the reader never asked for, and its HTTP worker races the runtime's
    teardown and aborts the process. Both switches are set before the runtime initialises, so no
    uploader, event, or persistent device identifier is created at all.
    """
    # Read while the runtime initialises, so it is set before the import below, and set rather
    # than defaulted so an inherited value cannot turn it back on. It comes first so a concurrent
    # conversion that finds this done still finds the switch on.
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    global _MODEL_TELEMETRY_DISABLED
    if _MODEL_TELEMETRY_DISABLED:
        return
    _MODEL_TELEMETRY_DISABLED = True  # pyright: ignore[reportConstantRedefinition]
    import onnxruntime  # pyright: ignore[reportMissingTypeStubs]

    onnxruntime_mod: Any = onnxruntime
    onnxruntime_mod.disable_telemetry_events()


_MODEL_TELEMETRY_DISABLED = False


def _convert_markitdown(
    content: bytes, route: _Route, charset: str | None = None
) -> ConvertedResource:
    # Imported here, not with the module: MarkItDown brings a file-type detector and an ONNX
    # runtime, and a server that converts nothing must not carry them.
    disable_model_telemetry()
    from markitdown import MarkItDown, StreamInfo

    # One converter per call: registered converters and detector are never shared
    # across threads, so concurrent conversions cannot cross-contaminate.
    try:
        converter = MarkItDown(enable_plugins=False)
        result = converter.convert_stream(
            io.BytesIO(content),
            stream_info=StreamInfo(
                mimetype=route.mimetype, extension=route.extension, charset=charset
            ),
            keep_data_uris=True,
        )
    except MemoryError:
        raise
    except Exception as exc:  # surface any converter failure uniformly
        raise DocumentConversionError("resource conversion failed") from exc

    text, embedded = _extract_embedded_visuals(result.markdown)
    visuals = list(embedded)
    if route.is_xlsx:
        visuals.extend(_extract_xlsx_visuals(content))
    note = None
    if route.extension == ".docx":
        try:
            parts, note = bind_docx_fallback_images(
                content, [(v.media_type, v.data) for v in visuals]
            )
        except AssetBindingError as exc:
            raise ConversionLimitError("fallback asset verification refused") from exc
        visuals = [replace(v, origin_part=part) for v, part in zip(visuals, parts, strict=True)]
    return ConvertedResource(
        text=text,
        visuals=tuple(visuals),
        extraction_status="known_incomplete"
        if note
        else ("usable_text_unverified_coverage" if text.strip() else "no_extracted_text"),
        note=note,
    )


def _preflight_ooxml(content: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            infos = archive.infolist()
            if len({info.filename for info in infos}) != len(infos):
                raise UnsafeArchiveError("ambiguous duplicate OOXML entries")
            if any(info.flag_bits & 1 for info in infos):
                raise UnsafeArchiveError("encrypted OOXML entries are not admitted")
            sizes = [(info.file_size, info.compress_size) for info in infos]
    except zipfile.BadZipFile as exc:
        raise DocumentConversionError(
            "resource is not a valid OOXML archive", converter="resource-host"
        ) from exc
    _validate_archive_sizes(sizes)


def _validate_archive_sizes(sizes: list[tuple[int, int]]) -> None:
    """Reject zip-bomb shapes from central-directory ``(uncompressed, compressed)`` sizes."""
    if len(sizes) > _MAX_OOXML_ENTRIES:
        raise UnsafeArchiveError("OOXML archive has too many entries")
    total_uncompressed = 0
    total_compressed = 0
    for uncompressed, compressed in sizes:
        if uncompressed > _MAX_OOXML_ENTRY_BYTES:
            raise UnsafeArchiveError("OOXML entry exceeds the per-entry size limit")
        total_uncompressed += uncompressed
        total_compressed += compressed
    if total_uncompressed > _MAX_OOXML_TOTAL_BYTES:
        raise UnsafeArchiveError("OOXML total uncompressed size exceeds the limit")
    if total_compressed > 0 and total_uncompressed / total_compressed > _MAX_OOXML_EXPANSION_RATIO:
        raise UnsafeArchiveError("OOXML expansion ratio exceeds the limit")


def _extract_embedded_visuals(text: str) -> tuple[str, list[ExtractedVisual]]:
    """Replace base64 image nodes with compact handles using markdown-it tokens."""
    parser = MarkdownIt("zero").enable("image")
    visuals: list[ExtractedVisual] = []
    for token in parser.parse(text):
        if token.type != "inline" or not token.children:
            continue
        for child in token.children:
            if child.type != "image":
                continue
            src = child.attrGet("src")
            if not isinstance(src, str) or not src.startswith("data:"):
                continue
            decoded = _decode_data_uri(src)
            if decoded is None:
                continue
            media_type, data = decoded
            handle_id = f"vis-{len(visuals) + 1}"
            visuals.append(
                ExtractedVisual(
                    handle_id=handle_id,
                    anchor=(child.content[:256] or None),
                    media_type=media_type,
                    data=data,
                )
            )
            text = text.replace(src, f"visual://{handle_id}", 1)
    return text, visuals


def _decode_data_uri(uri: str) -> tuple[str, bytes] | None:
    header, _, payload = uri[len("data:") :].partition(",")
    if not payload:
        return None
    parameters = header.split(";")
    if "base64" not in parameters[1:]:
        return None
    media_type = parameters[0] or "application/octet-stream"
    try:
        data = base64.b64decode(payload, validate=True)
    except binascii.Error, ValueError:
        return None
    return media_type, data


def _extract_xlsx_visuals(content: bytes) -> list[ExtractedVisual]:
    workbook = openpyxl.load_workbook(io.BytesIO(content), keep_links=False)
    visuals: list[ExtractedVisual] = []
    for worksheet in workbook.worksheets:
        for image in getattr(worksheet, "_images", []):
            data = image._data()
            visuals.append(
                ExtractedVisual(
                    handle_id=f"vis-{len(visuals) + 1}",
                    anchor=_xlsx_anchor(worksheet.title, image),
                    media_type=f"image/{(image.format or 'png').lower()}",
                    data=data,
                )
            )
    workbook.close()
    return visuals


def _xlsx_anchor(sheet_title: str, image: object) -> str | None:
    marker = getattr(getattr(image, "anchor", None), "_from", None)
    if marker is None:
        return None
    cell = f"{get_column_letter(marker.col + 1)}{marker.row + 1}"
    return f"{sheet_title}!{cell}"


__all__ = [
    "CONVERTED_EXTENSIONS",
    "MAX_CONVERSION_SECONDS",
    "ConversionLimitError",
    "ConversionRefusedError",
    "ConvertedResource",
    "DocumentConversionError",
    "ExtractedVisual",
    "UnsafeArchiveError",
    "conversion_format",
    "convert_resource",
    "is_convertible",
]
