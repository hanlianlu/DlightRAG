# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Unit tests for transport-neutral cited-image projection."""

from typing import Any

from dlightrag.engine.evidence.citations.media import evidence_images_from_sources


def _source(chunk_attrs: dict[str, Any]) -> Any:
    chunk = type("C", (), chunk_attrs)()
    return type(
        "S",
        (),
        {"id": "s1", "title": "Doc", "workspace": "default", "chunks": [chunk]},
    )()


def test_a_cited_chunk_with_an_image_is_projected_with_its_urls() -> None:
    sources = [
        _source(
            {
                "chunk_id": "c1",
                "chunk_idx": 1,
                "image_url": "/img/c1",
                "thumbnail_url": "/img/c1/thumb",
            }
        )
    ]
    images = evidence_images_from_sources(sources)

    assert images == [
        {
            "id": "c1",
            "chunk_id": "c1",
            "source_ref": "s1-1",
            "url": "/img/c1",
            "thumbnail_url": "/img/c1/thumb",
            "label": "Doc",
        }
    ]


def test_gallery_label_includes_cited_page() -> None:
    sources = [
        _source(
            {
                "chunk_id": "c1",
                "chunk_idx": 1,
                "page_number": 7,
                "image_url": "/img/c1",
                "thumbnail_url": "/img/c1/thumb",
            }
        )
    ]

    images = evidence_images_from_sources(sources)

    assert images[0]["label"] == "Doc · Page 7"


def test_gallery_label_falls_back_to_title_without_page() -> None:
    sources = [
        _source(
            {
                "chunk_id": "c1",
                "chunk_idx": 1,
                "image_url": "/img/c1",
                "thumbnail_url": "/img/c1/thumb",
            }
        )
    ]

    images = evidence_images_from_sources(sources)

    assert images[0]["label"] == "Doc"


def test_same_chunk_id_in_two_workspaces_keeps_both_images() -> None:
    legal_chunk = type(
        "C",
        (),
        {
            "chunk_id": "shared-hash",
            "chunk_idx": 1,
            "image_url": "/images/legal/shared-hash?size=full",
            "thumbnail_url": "/images/legal/shared-hash?size=thumb",
        },
    )()
    finance_chunk = type(
        "C",
        (),
        {
            "chunk_id": "shared-hash",
            "chunk_idx": 1,
            "image_url": "/images/finance/shared-hash?size=full",
            "thumbnail_url": "/images/finance/shared-hash?size=thumb",
        },
    )()
    sources = [
        type(
            "S",
            (),
            {"id": "1", "title": "Legal", "workspace": "legal", "chunks": [legal_chunk]},
        )(),
        type(
            "S",
            (),
            {
                "id": "2",
                "title": "Finance",
                "workspace": "finance",
                "chunks": [finance_chunk],
            },
        )(),
    ]
    images = evidence_images_from_sources(sources)

    assert [image["id"] for image in images] == [
        "legal:shared-hash",
        "finance:shared-hash",
    ]
    assert [image["chunk_id"] for image in images] == ["shared-hash", "shared-hash"]


def test_cited_chunk_without_any_url_is_excluded() -> None:
    sources = [
        _source(
            {
                "chunk_id": "c2",
                "chunk_idx": 1,
                "image_url": None,
                "thumbnail_url": None,
            }
        )
    ]

    images = evidence_images_from_sources(sources)

    assert images == []
