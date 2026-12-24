# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""PDFs are opened in one place, one call at a time, whichever thread asks."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from dlightrag.engine.documents.pdf import (
    NoSuchPage,
    PageUnreadable,
    PdfUnreadable,
    count_pages,
    cut_pages,
    draw_page,
    read_pages,
)
from tests.support.document_gold import pdf

PAGES = [f"page {number} total {number * 52}" for number in range(6)]


def _words(content: bytes) -> list[str]:
    return [words.strip() for words in read_pages(content)]


def test_threads_that_read_pdfs_side_by_side_each_get_their_own_words() -> None:
    """PDFium left to several threads ends the process, or opens no document from then on."""
    files = [pdf([([f"{line} of file {name}"], 0) for line in PAGES]) for name in range(4)]
    alone = [_words(file) for file in files]
    assert alone[3][5] == "page 5 total 260 of file 3"

    def work(turn: int) -> bool:
        which = turn % len(files)
        if turn % 5 == 0:
            draw_page(files[which], 0, lambda _width, _height: 0.5)
        return _words(files[which]) == alone[which] and count_pages(files[which]) == len(PAGES)

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(work, range(400)))


def test_pages_are_cut_in_the_order_asked_and_a_page_that_is_not_there_is_told() -> None:
    whole = pdf([([line], 0) for line in PAGES])
    assert _words(cut_pages(whole, [4, 1])) == [PAGES[4], PAGES[1]]
    with pytest.raises(NoSuchPage, match="has 6 pages"):
        draw_page(whole, 6, lambda _width, _height: 1.0)


@pytest.mark.parametrize(
    "content",
    [
        pdf([(["first"], 0)]).replace(b"/Count 1", b"/Count 2"),
        # pypdfium2 calls itself once for each leading character that has no text
        pdf([(["first"], 0), (["\x02" * 1_500], 0)]),
    ],
    ids=["not there", "beyond the interpreter's depth"],
)
def test_a_page_that_cannot_be_read_is_told_after_the_words_before_it(content: bytes) -> None:
    pages = read_pages(content, past_edges=True)
    assert next(pages).strip() == "first"
    with pytest.raises(PageUnreadable, match="page 2 cannot be read"):
        next(pages)


@pytest.mark.parametrize("content", [b"", b"%PDF-1.7\nand no more of it"])
def test_bytes_that_are_no_pdf_are_unreadable(content: bytes) -> None:
    with pytest.raises(PdfUnreadable):
        count_pages(content)
    with pytest.raises(PdfUnreadable):
        list(read_pages(content))
