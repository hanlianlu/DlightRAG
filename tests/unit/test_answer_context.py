# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for answer-context packing with one shared image budget."""

from typing import Any

from dlightrag.application.answer.synthesis_context import (
    AnswerContextPacker,
    PackedAnswerContext,
)
from dlightrag.engine.agent.run.images import RunImageBudget
from dlightrag.engine.evidence.model import GraphItem, PassageItem
from tests.support.evidence import admission

_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)


def _sent(chunk: PassageItem) -> bool | None:
    return None if chunk.visual is None else chunk.visual.sent


def _budget(*, max_images: int, max_total_bytes: int = 24_000_000) -> RunImageBudget:
    return RunImageBudget(
        max_images=max_images,
        max_total_bytes=max_total_bytes,
        max_bytes_per_image=3_000_000,
        max_pixels=40_000_000,
        max_px=1536,
        min_px=1024,
        quality=89,
        min_quality=79,
    )


def _chunks(packed: PackedAnswerContext) -> list[PassageItem]:
    return [item for item in packed.admission.items if isinstance(item, PassageItem)]


def _graph(packed: PackedAnswerContext, kind: str) -> list[dict[str, object]]:
    return [
        dict(item.row)
        for item in packed.admission.items
        if isinstance(item, GraphItem) and item.kind == kind
    ]


def test_packer_skips_image_only_chunks_when_image_budget_is_exhausted() -> None:
    contexts: dict[str, Any] = {
        "chunks": [
            {
                "chunk_id": "visual-1",
                "reference_id": "1",
                "file_path": "/docs/figures.pdf",
                "content": "",
                "image_data": _PNG_B64,
            },
            {
                "chunk_id": "text-1",
                "reference_id": "2",
                "file_path": "/docs/report.pdf",
                "content": "Revenue grew 15%.",
            },
        ],
        "entities": [{"entity_name": "Figure", "description": "Skipped", "source_id": "visual-1"}],
        "relationships": [],
    }

    packed = AnswerContextPacker().pack(admission(**contexts), image_budget=_budget(max_images=0))

    assert [c.chunk_id for c in _chunks(packed)] == ["text-1"]
    assert packed.image_blocks_by_key == {}
    assert packed.trace["answer_context_images_skipped"] == 1
    assert _graph(packed, "entity") == [
        {"entity_name": "Figure", "description": "Skipped", "source_id": "visual-1"}
    ]


def test_packer_keeps_text_when_chunk_image_does_not_fit() -> None:
    contexts: dict[str, Any] = {
        "chunks": [
            {
                "chunk_id": "mixed-1",
                "reference_id": "1",
                "file_path": "/docs/report.pdf",
                "content": "The chart shows revenue growth.",
                "image_data": _PNG_B64,
            },
        ],
        "entities": [{"entity_name": "Revenue", "description": "Growth", "source_id": "mixed-1"}],
        "relationships": [],
    }

    packed = AnswerContextPacker().pack(admission(**contexts), image_budget=_budget(max_images=0))

    assert [c.chunk_id for c in _chunks(packed)] == ["mixed-1"]
    assert packed.image_blocks_by_key == {}
    assert _chunks(packed)[0].text == "The chart shows revenue growth."
    assert _sent(_chunks(packed)[0]) is False
    assert packed.trace["answer_context_images_skipped"] == 1
    assert _graph(packed, "entity")[0]["entity_name"] == "Revenue"


def test_packer_keeps_fitting_image_blocks_by_context_key() -> None:
    contexts: dict[str, Any] = {
        "chunks": [
            {
                "chunk_id": "visual-1",
                "reference_id": "1",
                "file_path": "/docs/figures.pdf",
                "content": "",
                "image_data": _PNG_B64,
            },
        ],
        "entities": [],
        "relationships": [],
    }

    packed = AnswerContextPacker().pack(admission(**contexts), image_budget=_budget(max_images=1))

    assert [c.chunk_id for c in _chunks(packed)] == ["visual-1"]
    assert packed.image_blocks_by_key["visual-1"]["type"] == "image_url"
    assert _sent(_chunks(packed)[0]) is True
    assert packed.trace["answer_context_images_sent"] == 1


def test_packer_uses_one_shared_budget_for_every_source() -> None:
    """Attachment and knowledge-base visuals draw from the same single budget."""
    attachment = {
        "chunk_id": "attachment-visual",
        "reference_id": "attachment_doc",
        "file_path": "upload.pdf",
        "content": "Uploaded figure",
        "image_data": _PNG_B64,
        "metadata": {"source_type": "web_attachment"},
    }
    rag = {
        "chunk_id": "rag-visual",
        "reference_id": "rag-doc",
        "file_path": "workspace.pdf",
        "content": "Workspace figure",
        "image_data": _PNG_B64,
        "metadata": {"source_type": "file"},
    }

    packed = AnswerContextPacker().pack(
        admission([attachment, rag]),
        image_budget=_budget(max_images=1),
    )

    # A single image slot is shared, so exactly one visual is transported.
    assert packed.trace["answer_context_images_sent"] == 1
    assert packed.trace["answer_context_images_skipped"] == 1
    assert "answer_context_composer_images_sent" not in packed.trace
    assert "answer_context_rag_images_sent" not in packed.trace
    # Both chunks keep their text regardless of image budget.
    assert [row.chunk_id for row in _chunks(packed)] == [
        "attachment-visual",
        "rag-visual",
    ]


def test_federated_same_chunk_id_keeps_distinct_image_blocks() -> None:
    contexts: dict[str, Any] = {
        "chunks": [
            {
                "chunk_id": "shared-hash",
                "reference_id": "1",
                "file_path": "/legal/report.pdf",
                "content": "Legal figure",
                "image_data": _PNG_B64,
                "_workspace": "legal",
            },
            {
                "chunk_id": "shared-hash",
                "reference_id": "2",
                "file_path": "/finance/report.pdf",
                "content": "Finance figure",
                "image_data": _PNG_B64,
                "_workspace": "finance",
            },
        ],
        "entities": [],
        "relationships": [],
    }

    packed = AnswerContextPacker().pack(admission(**contexts), image_budget=_budget(max_images=2))

    assert set(packed.image_blocks_by_key) == {
        "legal:shared-hash",
        "finance:shared-hash",
    }
    assert packed.trace["answer_context_images_sent"] == 2


def test_packer_retains_mix_graph_independently_of_chunk_sources() -> None:
    contexts: dict[str, Any] = {
        "chunks": [
            {
                "chunk_id": "kept",
                "reference_id": "1",
                "file_path": "/docs/report.pdf",
                "content": "Kept text.",
            },
        ],
        "entities": [
            {"entity_name": "No source", "description": "corpus synthesis"},
            {"entity_name": "Other source", "description": "graph", "source_id": "missing"},
            {
                "entity_name": "Multi source",
                "description": "merged graph",
                "source_id": "missing,also-missing",
            },
        ],
        "relationships": [
            {"src_id": "A", "tgt_id": "B", "description": "no source"},
            {"src_id": "C", "tgt_id": "D", "description": "other", "source_id": "missing"},
            {
                "src_id": "E",
                "tgt_id": "F",
                "description": "multi",
                "source_id": "kept,missing",
            },
        ],
    }

    packed = AnswerContextPacker().pack(admission(**contexts), image_budget=_budget(max_images=1))

    assert _graph(packed, "entity") == contexts["entities"]
    assert _graph(packed, "relationship") == contexts["relationships"]
    assert packed.trace["answer_context_input_chunks"] == 1
    assert packed.trace["answer_context_chunks"] == 1
