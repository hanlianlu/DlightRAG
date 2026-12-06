# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The typed Evidence model: its corpus mapping, its public projection and its durable codec."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest

from dlightrag.agent_modules.corpus.evidence import corpus_evidence
from dlightrag.engine.evidence.codec import graph_from_json, item_to_json, passage_from_json
from dlightrag.engine.evidence.model import (
    CORPUS,
    WEB_ATTACHMENT,
    WEB_SEARCH,
    ChildLineage,
    GraphItem,
    PassageItem,
    Provenance,
    SourceRef,
    VisualRef,
)
from dlightrag.engine.evidence.public import public_contexts
from dlightrag.engine.rag.retrieval.results import RetrievalContexts


def _chunk(chunk_id: str, **extra: Any) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "reference_id": "1",
        "full_doc_id": "doc-a",
        "file_path": "/corpus/a.pdf",
        "content": "text",
        "page_number": 3,
        "_workspace": "docs",
        "metadata": {"title": "A", "source_uri": "local://docs/a.pdf", "author": "Ann"},
        **extra,
    }


def _ordered(value: object) -> str:
    """Serialized without sorting, so the order a payload's keys come in is part of the check."""
    return json.dumps(value, ensure_ascii=False)


def test_a_corpus_chunk_maps_to_a_passage_and_its_pixels() -> None:
    contexts: RetrievalContexts = {
        "chunks": [
            _chunk(
                "c1",
                image_data="AAAA",
                image_mime_type="image/png",
                relevance_score=0.5,
                sidecar={"type": "drawing", "id": "im-1", "path": "ignored"},
                rerank_score=0.9,
                bm25_profile="english",
            ),
            {"chunk_id": "", "content": "has no identity"},
        ],
        "entities": [{"entity_name": "Ann", "_workspace": "docs"}],
        "relationships": [{"src_id": "Ann", "tgt_id": "Bob", "_workspace": "docs"}],
    }

    admission = corpus_evidence(contexts)

    passage, entity, relationship = admission.items
    assert isinstance(passage, PassageItem)
    assert (passage.chunk_id, passage.reference_id, passage.text, passage.page) == (
        "c1",
        "1",
        "text",
        3,
    )
    assert passage.source == SourceRef(
        CORPUS,
        "/corpus/a.pdf",
        "doc-a",
        (("title", "A"), ("source_uri", "local://docs/a.pdf"), ("author", "Ann")),
    )
    assert passage.provenance == Provenance("docs")
    assert passage.visual == VisualRef("image/png", True, False, "drawing", "im-1", None)
    assert passage.relevance == 0.5
    assert admission.pixels == {"docs:c1": "AAAA"}
    assert isinstance(entity, GraphItem) and entity.kind == "entity" and entity.workspace == "docs"
    assert isinstance(relationship, GraphItem) and relationship.kind == "relationship"


def test_a_chunk_without_a_picture_has_no_visual() -> None:
    (passage,) = corpus_evidence({"chunks": [_chunk("c1", image_data=None)]}).items
    assert isinstance(passage, PassageItem) and passage.visual is None


def test_the_public_row_has_the_keys_and_the_order_the_payload_always_had() -> None:
    items = corpus_evidence(
        {
            "chunks": [
                _chunk("c1", image_data="AAAA", image_mime_type="image/png", relevance_score=0.5)
            ]
        }
    ).items

    (row,) = public_contexts(items)["chunks"]

    assert _ordered(row) == _ordered(
        {
            "chunk_id": "c1",
            "reference_id": "1",
            "file_path": "a.pdf",
            "content": "text",
            "page_number": 3,
            "image_mime_type": "image/png",
            "relevance_score": 0.5,
            "metadata": {"title": "A", "author": "Ann"},
            "_workspace": "docs",
            "image_url": "/images/docs/c1?size=full",
            "thumbnail_url": "/images/docs/c1?size=thumb",
        }
    )


def test_a_reader_without_the_workspace_gets_no_picture() -> None:
    items = corpus_evidence(
        {"chunks": [_chunk("c1", image_data="AAAA", image_mime_type="image/png")]}
    ).items

    (row,) = public_contexts(items, visual_workspaces=set())["chunks"]

    assert "image_url" not in row and "thumbnail_url" not in row and "image_mime_type" not in row


def test_a_web_passage_is_stated_as_the_chunk_the_payload_always_called_it() -> None:
    item = PassageItem(
        chunk_id="webchunk-1",
        reference_id="2",
        text="Spring tides.",
        source=SourceRef(
            WEB_SEARCH,
            "Tides/North Channel",
            "web-abc",
            (
                ("resource_kind", "web"),
                ("admission_origin", "search"),
                ("acquisition", "exa_search"),
                ("source_uri", "https://tides.example.org/a"),
                ("source_download_locator", "https://tides.example.org/a"),
                ("title", "Tides/North Channel"),
                ("published_date", None),
                ("resource_id", "res-1"),
            ),
        ),
    )

    (row,) = public_contexts([item])["chunks"]

    assert _ordered(row) == _ordered(
        {
            "chunk_id": "webchunk-1",
            "reference_id": "2",
            "file_path": "North Channel",
            "content": "Spring tides.",
            "metadata": {
                "source_type": "web_search",
                "resource_kind": "web",
                "admission_origin": "search",
                "acquisition": "exa_search",
                "title": "Tides/North Channel",
                "published_date": None,
                "resource_id": "res-1",
            },
            "_workspace": "__web_search__",
        }
    )


def test_an_attachment_belongs_to_the_attachment_pseudo_workspace() -> None:
    item = PassageItem("c", "1", "x", SourceRef(WEB_ATTACHMENT, "memo.txt"))
    assert public_contexts([item])["chunks"][0]["_workspace"] == "__attachment__"


def test_a_graph_row_is_stated_as_returned_plus_the_child_it_came_through() -> None:
    row = {"entity_name": "Ann", "source_id": "c1", "_workspace": "docs"}
    plain = GraphItem.of("entity", row)
    merged = replace(plain, provenance=Provenance("docs", ChildLineage("child-1", "call-1")))

    contexts = public_contexts([plain, merged, GraphItem.of("relationship", {"src_id": "A"})])

    assert contexts["entities"][0] == row
    assert _ordered(contexts["entities"][1]) == _ordered(
        {**row, "_child_lineage": {"child_session_id": "child-1", "parent_call_id": "call-1"}}
    )
    assert contexts["relationships"] == [{"src_id": "A"}]


def test_headings_alone_carry_no_claim_unless_a_picture_backs_them() -> None:
    source = SourceRef(CORPUS, "a.pdf")
    heading = PassageItem("c", "1", "## Title\n\n### Part", source)
    assert heading.claimless
    assert not replace(heading, text="## Title\nbody").claimless
    assert not replace(heading, visual=VisualRef(pixels=True)).claimless
    assert not replace(heading, chunk_id="").claimless


def test_an_item_survives_a_durable_round_trip_without_its_pixels() -> None:
    visual = VisualRef("image/png", True, True, "drawing", "im-1", False)
    item = PassageItem(
        chunk_id="c1",
        reference_id="2",
        text="text",
        source=SourceRef(CORPUS, "/a.pdf", "doc-a", (("title", "A"), ("n", 3))),
        page=4,
        relevance=0.25,
        visual=visual,
        provenance=Provenance("docs", ChildLineage("child-1", "call-1")),
    )

    stored = json.loads(json.dumps(item_to_json(item)))
    restored = passage_from_json(stored)

    assert restored == replace(item, visual=replace(visual, pixels=False))
    assert stored["source"]["metadata"] == {"title": "A", "n": 3}
    graph = GraphItem(
        "relationship",
        {"src_id": "A", "_workspace": "docs"},
        Provenance("docs", item.provenance.child),
    )
    assert graph_from_json(json.loads(json.dumps(item_to_json(graph)))) == graph


@pytest.mark.parametrize("damage", ["missing", "wrong type"])
def test_a_malformed_document_is_refused(damage: str) -> None:
    stored = item_to_json(PassageItem("c", "1", "x", SourceRef(CORPUS, "a")))
    if damage == "missing":
        del stored["text"]
    else:
        stored["page"] = "3"
    with pytest.raises(ValueError):
        passage_from_json(stored)


def test_a_source_records_each_metadata_name_once() -> None:
    with pytest.raises(ValueError, match="once"):
        SourceRef(CORPUS, "a.pdf", metadata=(("title", "A"), ("author", "Ann"), ("title", "B")))
