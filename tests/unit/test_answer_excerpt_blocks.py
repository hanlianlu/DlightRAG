# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for citation-labelled evidence rendering: headings and labels."""

from dataclasses import replace
from typing import Any

from dlightrag.agent_modules.web_search.tools import web_evidence
from dlightrag.engine.agent.run.contract import EvidenceBacking
from dlightrag.engine.agent.run.wrappers import resource_evidence
from dlightrag.engine.agent.tool_content import (
    ToolResourceAttachmentPart,
    ToolTextPart,
    VisualSource,
)
from dlightrag.engine.agent.tools.contracts import (
    EvidenceSourceFact,
    ToolEffects,
    ToolResult,
)
from dlightrag.engine.evidence.citations.indexer import CitationIndexer
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.evidence.model import CORPUS, PassageItem, SourceRef, VisualRef
from dlightrag.engine.evidence.render import (
    build_excerpt_lane_blocks,
    build_image_label,
)
from dlightrag.engine.web_sources.contracts import (
    WebSearchHit,
)
from tests.support.evidence import passages


def _heading_and_label(item: PassageItem) -> tuple[str, str]:
    indexer = CitationIndexer()
    indexer.build_index([item])
    heading, passage = build_excerpt_lane_blocks([item], indexer=indexer, image_blocks_by_key={})
    return heading["text"], passage["text"].split("\n", 1)[0]


def _corpus_passage(**row: Any) -> PassageItem:
    (item,) = passages([{"chunk_id": "c1", "reference_id": "1", "content": "Body", **row}])
    return item


def test_a_corpus_heading_describes_the_document_and_keeps_its_storage_from_the_model() -> None:
    """Live knowledge-base results printed `/app/dlightrag_storage/...` locators, the
    `local://` source uri and the stored file name in every heading. Citations need
    them; the model needs what describes the document."""
    row = {
        "file_path": "Macroeconomics (2017, Pearson).pdf",
        "_workspace": "hlyu",
        "metadata": {
            "author": "Blanchard",
            "region": "EU",
            "source_uri": "local://hlyu/Macroeconomics%20%282017%2C%20Pearson%29.pdf",
            "source_download_locator": (
                "/app/dlightrag_storage/corpus/hlyu/__local_sources__/"
                "Macroeconomics (2017, Pearson).pdf"
            ),
            "source_file_name": "Macroeconomics__2017__Pearson_.pdf",
        },
    }

    assert _heading_and_label(_corpus_passage(**row)) == (
        "### Document [1] [workspace: hlyu]: Macroeconomics (2017, Pearson).pdf "
        "(author: Blanchard, region: EU)",
        "[1-1] Macroeconomics (2017, Pearson).pdf",
    )


def test_a_web_heading_names_the_page_by_its_whole_title_and_links_it() -> None:
    """A title is no path: `2026/9/21-2026/9/27` once left `27】...` as the page's name.
    The address stays, since an answer links it; acquisition bookkeeping, the page's
    remote picture and the request's own workspace do not."""
    (page,) = web_evidence(
        [
            WebSearchHit(
                url="https://news.example/bonds",
                title="Bond weekly 2026/9/21-2026/9/27",
                text="Body",
                published_date="2026-09-28",
                image_url="https://news.example/logo.png",
            )
        ],
        lambda _url: "res-1",
    ).items
    assert isinstance(page, PassageItem)

    assert _heading_and_label(replace(page, reference_id="1")) == (
        "### Document [1]: Bond weekly 2026/9/21-2026/9/27 [resource: res-1] "
        "(source uri: https://news.example/bonds, published date: 2026-09-28)",
        "[1-1] Bond weekly 2026/9/21-2026/9/27",
    )


def test_a_viewed_page_is_headed_by_its_document_alone_after_a_child_merge() -> None:
    """A viewed page's exact origin printed in the heading as a dict repr once a child's
    evidence merged it into the parent. The heading names the document and nothing about how
    its pixels were reached."""
    source = VisualSource("res-1", "pdf_page", page=3)
    result = ToolResult(
        parts=(
            ToolTextPart("[resource: res-1 | q3.pdf, physical page 3]"),
            ToolResourceAttachmentPart(
                resource_id="res-view-1",
                safe_name="q3.pdf, physical page 3",
                media_type="image/png",
                content_digest="a" * 64,
                size_bytes=3,
                source=source,
            ),
        ),
        effects=ToolEffects(
            evidence_sources=(EvidenceSourceFact("res-1", "web_attachment", "res-1", "q3.pdf"),)
        ),
    )
    child = EvidenceLedger()
    child.add(resource_evidence(EvidenceBacking("view", visual=True), result), carried_by_tool=True)
    parent = EvidenceLedger()
    parent.merge_child_state(child.durable_state(), child_session_id="c", parent_call_id="p")

    _labels, text = parent.take_admitted_text(budget_tokens=1_000_000)

    assert "### Document [1]: q3.pdf" in text.splitlines()
    assert "visual source" not in text and "content digest" not in text


def test_only_an_address_an_answer_may_link_is_shown() -> None:
    row: dict[str, Any] = {
        "file_path": "q3.pdf",
        "_workspace": "finance",
        "metadata": {"source_uri": "http://10.0.0.7/reports/q3.pdf"},
    }
    assert _heading_and_label(_corpus_passage(**row))[0] == (
        "### Document [1] [workspace: finance]: q3.pdf"
    )
    row["metadata"] = {"source_uri": "https://example.com/reports/q3.pdf"}
    assert _heading_and_label(_corpus_passage(**row))[0] == (
        "### Document [1] [workspace: finance]: q3.pdf "
        "(source uri: https://example.com/reports/q3.pdf)"
    )


def _chunk(
    *,
    page: int | None = None,
    title: str = "",
    sidecar: tuple[str, str | None] | None = None,
) -> PassageItem:
    visual = None if sidecar is None else VisualRef(sidecar_type=sidecar[0], sidecar_id=sidecar[1])
    return PassageItem(
        "c1",
        "1",
        "",
        SourceRef(CORPUS, "paper.pdf", metadata=(("title", title),) if title else ()),
        page=page,
        visual=visual,
    )


class TestBuildImageLabel:
    def test_basic_label_with_citation_and_page(self) -> None:
        chunk = _chunk(page=7, title="My Report")
        result = build_image_label(cite_tag="[1-2]", chunk=chunk, filename="report.pdf")
        assert '[1-2] "My Report" Page 7' == result

    def test_label_with_vlm_drawing_sidecar(self) -> None:
        chunk = _chunk(page=3, sidecar=("drawing", "im-hash-abc123def456"))
        result = build_image_label(cite_tag="[1-1]", chunk=chunk, filename="paper.pdf")
        assert "(VLM drawing: im-hash-abc123def456)" in result
        assert "[1-1]" in result

    def test_label_with_drawing_sidecar_no_id(self) -> None:
        chunk = _chunk(sidecar=("drawing", None))
        result = build_image_label(cite_tag="[1-1]", chunk=chunk, filename="paper.pdf")
        assert "(VLM-generated drawing)" in result

    def test_label_with_other_sidecar_type(self) -> None:
        chunk = _chunk(sidecar=("custom_visual", None))
        result = build_image_label(cite_tag="[1-1]", chunk=chunk, filename="paper.pdf")
        assert "(sidecar: custom_visual)" in result

    def test_label_falls_back_to_filename(self) -> None:
        result = build_image_label(cite_tag="", chunk=_chunk(), filename="photo.jpg")
        assert "photo.jpg" == result
