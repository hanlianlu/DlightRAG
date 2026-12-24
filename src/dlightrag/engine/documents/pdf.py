# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""PDFs opened with PDFium: their pages counted, read for their words, drawn, or cut into a PDF.

PDFium is not thread-safe, even across independent documents. Two threads in it at once end the
process, or leave it unable to open any document from then on. So this is the one module that
imports it (contract ``pdfium-behind-one-lock``): every call into it holds the process's lock, and
none of its objects leave here. The lock is given up between the pages a document is read by, so a
long report keeps nobody waiting for more than a page of it. Pages are counted from 0.
"""

from __future__ import annotations

import ctypes
import io
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pypdfium2 import PdfDocument

_PDFIUM = threading.Lock()


class PdfUnreadable(Exception):
    """The bytes are no PDF that PDFium reads."""


class PageUnreadable(PdfUnreadable):
    """The document opens and this page of it does not: what the page holds is not known."""

    def __init__(self, number: int) -> None:
        super().__init__(f"page {number + 1} cannot be read")


class NoSuchPage(Exception):
    """The document has no page of that number."""

    def __init__(self, pages: int) -> None:
        super().__init__(f"the document has {pages} pages")
        self.pages = pages


@contextmanager
def _opened(content: bytes) -> Iterator[PdfDocument]:
    """A document, opened and closed under the lock; what is done with it takes the lock itself."""
    # The library carries a rendering engine: a process that opens no PDF does not pay for it.
    import pypdfium2 as pdfium

    try:
        with _PDFIUM:
            document = pdfium.PdfDocument(content)
        try:
            yield document
        finally:
            with _PDFIUM:
                document.close()
    except pdfium.PdfiumError as error:
        raise PdfUnreadable(str(error)) from error


def count_pages(content: bytes) -> int:
    """How many pages the document has."""
    with _opened(content) as document, _PDFIUM:
        return len(document)


def read_pages(content: bytes, *, past_edges: bool = False) -> Iterator[str]:
    """The words each page shows, in order: no figure is read and nothing is recognised.

    With ``past_edges``, those too that a page holds outside what it shows, which can still be
    copied out of the file. A page that fails raises ``PageUnreadable`` after the pages before it.
    """
    import pypdfium2 as pdfium

    with _opened(content) as document:
        with _PDFIUM:
            pages = len(document)
        for number in range(pages):
            try:
                with _PDFIUM:
                    page = document[number]
                    try:
                        text = page.get_textpage()
                        words = text.get_text_range() if past_edges else text.get_text_bounded()
                    finally:
                        page.close()
            # The library steps over a character without text by calling itself: a page that
            # begins with a thousand of them ends in the interpreter's own limit.
            except (pdfium.PdfiumError, ctypes.ArgumentError, RecursionError) as error:
                raise PageUnreadable(number) from error
            yield words


def cut_pages(content: bytes, numbers: Sequence[int]) -> bytes:
    """A PDF of these pages alone, in the order given."""
    import pypdfium2 as pdfium

    with _opened(content) as document, _PDFIUM:
        part = pdfium.PdfDocument.new()
        try:
            part.import_pages(document, list(numbers))
            part.save(cut := io.BytesIO())
        finally:
            part.close()
    return cut.getvalue()


def draw_page(content: bytes, number: int, scale: Callable[[float, float], float]) -> bytes:
    """One page as a PNG. ``scale`` is told the page's width and height in points and says how
    many pixels a point takes, or raises where the page is not to be drawn."""
    with _opened(content) as document, _PDFIUM:
        if not 0 <= number < len(document):
            raise NoSuchPage(len(document))
        page = document[number]
        try:
            # PDFium accepts a fractional scale; its Python annotation says int.
            bitmap = page.render(scale=scale(*page.get_size()))  # pyright: ignore[reportArgumentType]
            try:
                with bitmap.to_pil() as image:
                    image.save(drawn := io.BytesIO(), format="PNG")
            finally:
                bitmap.close()
        finally:
            page.close()
    return drawn.getvalue()


__all__ = [
    "NoSuchPage",
    "PageUnreadable",
    "PdfUnreadable",
    "count_pages",
    "cut_pages",
    "draw_page",
    "read_pages",
]
