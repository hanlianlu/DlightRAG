# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for the LightRAG mix retrieval backend."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from dlightrag.engine.rag.retrieval.lightrag_backend import LightRAGMixBackend
from dlightrag.engine.rag.retrieval.provenance import hydrate_lightrag_chunk_provenance


def _write_image(path: Path) -> None:
    Image.new("RGB", (2, 2), "white").save(path)


def _stores(
    *,
    raw_chunks: list[dict[str, Any] | None] | None = None,
    full_doc: dict[str, Any] | None = None,
) -> MagicMock:
    stores = MagicMock()
    stores.context_chunks_by_ids = AsyncMock(return_value=[])
    stores.get_text_chunks = AsyncMock(return_value=list(raw_chunks or []))
    stores.get_full_docs = AsyncMock(side_effect=lambda doc_ids: [full_doc for _ in doc_ids])
    stores.get_full_doc = AsyncMock(return_value=full_doc)
    return stores


async def test_backend_queries_lightrag_hybrid_and_naive_in_parallel() -> None:
    lightrag = MagicMock()

    async def aquery_data(query: str, *, param: Any) -> dict[str, Any]:
        assert query == "question"
        if param.mode == "hybrid":
            return {
                "status": "success",
                "data": {
                    "chunks": [{"id": "kg1", "content": "kg alpha", "file_path": "/docs/a.pdf"}],
                    "entities": [{"entity_name": "Alpha"}],
                    "relationships": [{"src_id": "Alpha", "tgt_id": "Beta"}],
                    "references": [{"reference_id": "3", "file_path": "/docs/a.pdf"}],
                },
            }
        assert param.mode == "naive"
        return {
            "status": "success",
            "data": {
                "chunks": [
                    {
                        "id": "vec1",
                        "content": "vec beta",
                        "file_path": "/docs/b.pdf",
                        "reference_id": "1",
                    }
                ],
                "entities": [],
                "relationships": [],
                "references": [{"reference_id": "1", "file_path": "/docs/b.pdf"}],
            },
        }

    lightrag.aquery_data = AsyncMock(side_effect=aquery_data)
    stores = _stores(raw_chunks=[None])

    backend = LightRAGMixBackend(lightrag=lightrag, stores=stores)
    legs = await backend.aretrieve_legs(
        "question",
        mode="mix",
        top_k=5,
        hl_keywords=("revenue growth",),
        ll_keywords=("Alpha",),
    )

    assert lightrag.aquery_data.await_count == 2
    params_by_mode = {
        call.kwargs["param"].mode: call.kwargs["param"]
        for call in lightrag.aquery_data.await_args_list
    }
    assert set(params_by_mode) == {"hybrid", "naive"}
    assert params_by_mode["hybrid"].hl_keywords == ["revenue growth"]
    assert params_by_mode["hybrid"].ll_keywords == ["Alpha"]
    assert params_by_mode["hybrid"].only_need_context is False
    assert params_by_mode["hybrid"].include_references is False
    assert params_by_mode["naive"].hl_keywords == []
    assert params_by_mode["naive"].ll_keywords == []
    assert legs.result.contexts["entities"] == [{"entity_name": "Alpha"}]
    assert legs.result.contexts["relationships"] == [{"src_id": "Alpha", "tgt_id": "Beta"}]
    assert [c["chunk_id"] for c in legs.kg_chunks] == ["kg1"]
    assert [c["chunk_id"] for c in legs.vector_chunks] == ["vec1"]
    # KG reference_id seed is preserved and vector-only file gets a distinct non-colliding id.
    assert legs.kg_chunks[0]["reference_id"] == "3"
    assert legs.vector_chunks[0]["reference_id"] != "3"
    assert legs.vector_chunks[0]["reference_id"]
    assert legs.result.trace["lightrag_kg_chunk_count"] == 1
    assert legs.result.trace["lightrag_vector_chunk_count"] == 1
    stores.get_text_chunks.assert_not_awaited()


async def test_backend_survives_single_leg_failure_and_propagates_refusals() -> None:
    from dlightrag.engine.ai.bindings import ConnectionRevokedError

    lightrag = MagicMock()

    async def partial_fail(_query: str, *, param: Any) -> dict[str, Any]:
        if param.mode == "hybrid":
            raise RuntimeError("kg timeout")
        return {
            "status": "success",
            "data": {
                "chunks": [{"id": "vec1", "content": "dense hit", "file_path": "/docs/a.pdf"}],
                "references": [{"reference_id": "1", "file_path": "/docs/a.pdf"}],
            },
        }

    lightrag.aquery_data = AsyncMock(side_effect=partial_fail)
    backend = LightRAGMixBackend(lightrag=lightrag, stores=_stores())

    legs = await backend.aretrieve_legs("question", top_k=5)

    assert [c["chunk_id"] for c in legs.vector_chunks] == ["vec1"]
    assert legs.kg_chunks == []
    assert legs.result.trace["lightrag_kg_error_type"] == "RuntimeError"

    async def revoked_fail(_query: str, *, param: Any) -> dict[str, Any]:
        if param.mode == "hybrid":
            raise ConnectionRevokedError("revoked")
        return {"status": "success", "data": {"chunks": []}}

    lightrag.aquery_data = AsyncMock(side_effect=revoked_fail)
    with pytest.raises(ConnectionRevokedError):
        await backend.aretrieve_legs("question", top_k=5)


async def test_query_embedding_scope_deduplicates_parallel_hybrid_and_naive_embeddings() -> None:
    import asyncio
    from types import SimpleNamespace

    from dlightrag.engine.ai.bindings import pinned_to
    from dlightrag.engine.ai.settings import EmbeddingSettings
    from dlightrag.engine.rag.lightrag.models import build_lightrag_embedding
    from dlightrag.engine.rag.retrieval.filtering import query_embedding_scope

    embedded_batches: list[list[str]] = []

    async def embed_texts(texts: list[str], *, context: str = "document") -> list[list[float]]:
        assert context == "query"
        embedded_batches.append(list(texts))
        await asyncio.sleep(0)
        return [[float(len(text)), 1.0] for text in texts]

    embedder = SimpleNamespace(
        embed_texts=embed_texts,
        supports_asymmetric=True,
        fingerprint="fp-1",
    )
    fn = build_lightrag_embedding(
        EmbeddingSettings(model="test-embed", dim=2, max_token_size=8192),
        embedder,
    )

    with pinned_to("sha256:rev1"):
        async with query_embedding_scope():
            hybrid_vec, naive_vec = await asyncio.gather(
                fn(["shared query", "ll kw", "hl kw"], context="query"),
                fn(["shared query"], context="query"),
            )

    assert len(embedded_batches) == 1
    assert embedded_batches[0] == ["shared query", "ll kw", "hl kw"]
    assert hybrid_vec[0].tolist() == naive_vec[0].tolist()


async def test_backend_mirrors_single_sided_keywords_to_avoid_empty_kg_side() -> None:
    lightrag = MagicMock()
    lightrag.aquery_data = AsyncMock(
        return_value={
            "status": "success",
            "data": {"chunks": [], "entities": [], "relationships": []},
        }
    )
    backend = LightRAGMixBackend(lightrag=lightrag, stores=_stores())

    await backend.aretrieve_legs("question", hl_keywords=("supply chain risk",))
    hybrid_param = next(
        call.kwargs["param"]
        for call in lightrag.aquery_data.await_args_list
        if call.kwargs["param"].mode == "hybrid"
    )
    assert hybrid_param.hl_keywords == ["supply chain risk"]
    assert hybrid_param.ll_keywords == ["supply chain risk"]

    lightrag.aquery_data.reset_mock()
    await backend.aretrieve_legs("question", ll_keywords=("NVDA",))
    hybrid_param = next(
        call.kwargs["param"]
        for call in lightrag.aquery_data.await_args_list
        if call.kwargs["param"].mode == "hybrid"
    )
    assert hybrid_param.hl_keywords == ["NVDA"]
    assert hybrid_param.ll_keywords == ["NVDA"]


async def test_query_embedding_scope_isolates_sibling_when_leader_cancels() -> None:
    import asyncio

    from dlightrag.engine.rag.retrieval.filtering import (
        deduplicated_query_embeddings,
        query_embedding_scope,
    )

    started = asyncio.Event()
    release = asyncio.Event()
    cancelled_batch = False
    call_count = 0

    async def embed_batch(texts: list[str]) -> list[list[float]]:
        nonlocal call_count, cancelled_batch
        call_count += 1
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled_batch = True
            raise
        return [[float(len(t)), 1.0] for t in texts]

    async with query_embedding_scope():
        leader = asyncio.create_task(deduplicated_query_embeddings("ns", ["hello"], embed_batch))
        await started.wait()
        sibling = asyncio.create_task(deduplicated_query_embeddings("ns", ["hello"], embed_batch))
        await asyncio.sleep(0)

        # Cancelling the leader must NOT abort or poison the uncancelled sibling.
        leader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await leader
        assert cancelled_batch is False
        release.set()
        assert await sibling == [[5.0, 1.0]]
        assert call_count == 1

    # When ALL waiters cancel, the background task is cancelled and evicted from cache.
    started.clear()
    release.clear()
    cancelled_batch = False
    async with query_embedding_scope():
        only = asyncio.create_task(deduplicated_query_embeddings("ns", ["world"], embed_batch))
        await started.wait()
        only.cancel()
        with pytest.raises(asyncio.CancelledError):
            await only
        await asyncio.sleep(0)
        assert cancelled_batch is True


async def test_backend_forwards_chunk_top_k_to_lightrag_query_param() -> None:
    lightrag = MagicMock()
    lightrag.aquery_data = AsyncMock(
        return_value={"data": {"chunks": [], "entities": [], "relationships": []}}
    )
    stores = _stores()

    backend = LightRAGMixBackend(lightrag=lightrag, stores=stores)
    await backend.aretrieve("question", top_k=60, chunk_top_k=30)

    param = lightrag.aquery_data.await_args.kwargs["param"]
    assert param.top_k == 60
    assert param.chunk_top_k == 30


async def test_backend_forwards_query_token_caps_to_lightrag_query_param() -> None:
    lightrag = MagicMock()
    lightrag.aquery_data = AsyncMock(
        return_value={"data": {"chunks": [], "entities": [], "relationships": []}}
    )
    stores = _stores()

    backend = LightRAGMixBackend(
        lightrag=lightrag,
        stores=stores,
        max_entity_tokens=111,
        max_relation_tokens=222,
        max_total_tokens=333,
    )
    await backend.aretrieve("question", top_k=60, chunk_top_k=30)

    param = lightrag.aquery_data.await_args.kwargs["param"]
    assert param.max_entity_tokens == 111
    assert param.max_relation_tokens == 222
    assert param.max_total_tokens == 333


async def test_provenance_hydrates_image_chunks_from_lightrag_text_chunks(tmp_path: Path) -> None:
    image_path = tmp_path / "page.png"
    _write_image(image_path)
    lightrag = MagicMock()
    lightrag.aquery_data = AsyncMock(
        return_value={
            "data": {
                "chunks": [{"id": "img1", "content": "visual", "file_path": str(image_path)}],
                "entities": [],
                "relationships": [],
            }
        }
    )
    stores = _stores(
        raw_chunks=[
            {
                "id": "img1",
                "content": "visual",
                "file_path": str(image_path),
                "sidecar": {"page_number": 3},
            }
        ]
    )

    backend = LightRAGMixBackend(lightrag=lightrag, stores=stores)
    result = await backend.aretrieve("question")
    await hydrate_lightrag_chunk_provenance(stores, result.contexts["chunks"])

    chunk = result.contexts["chunks"][0]
    assert chunk["chunk_id"] == "img1"
    assert chunk["image_data"]
    assert chunk["page_number"] == 3


async def test_provenance_hydrates_text_chunk_page_from_lightrag_block_sidecar(
    tmp_path: Path,
) -> None:
    parsed_dir = tmp_path / "sample.parsed"
    parsed_dir.mkdir()
    (parsed_dir / "sample.blocks.jsonl").write_text(
        json.dumps(
            {
                "type": "content",
                "blockid": "block-1",
                "content": "body",
                "positions": [{"type": "bbox", "anchor": 1, "range": [1, 2, 3, 4]}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    lightrag = MagicMock()
    lightrag.aquery_data = AsyncMock(
        return_value={
            "data": {
                "chunks": [{"id": "txt1", "content": "alpha", "file_path": "/docs/a.pdf"}],
                "entities": [],
                "relationships": [],
            }
        }
    )
    stores = _stores(
        raw_chunks=[
            {
                "id": "txt1",
                "content": "alpha",
                "file_path": "/docs/a.pdf",
                "full_doc_id": "doc-1",
                "sidecar": {
                    "type": "block",
                    "id": "block-1",
                    "refs": [{"type": "block", "id": "block-1"}],
                },
            }
        ],
        full_doc={"sidecar_location": parsed_dir.as_uri()},
    )

    backend = LightRAGMixBackend(lightrag=lightrag, stores=stores)
    result = await backend.aretrieve("question")
    await hydrate_lightrag_chunk_provenance(stores, result.contexts["chunks"])

    assert result.contexts["chunks"][0]["page_number"] == 1
    assert "page_idx" not in result.contexts["chunks"][0]
    assert "bbox" not in result.contexts["chunks"][0]
    assert result.contexts["chunks"][0]["full_doc_id"] == "doc-1"


async def test_sidecar_provenance_index_loading_runs_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import threading

    parsed_dir = tmp_path / "sample.parsed"
    parsed_dir.mkdir()
    (parsed_dir / "sample.blocks.jsonl").write_text(
        json.dumps(
            {
                "type": "content",
                "blockid": "block-1",
                "content": "body",
                "positions": [{"type": "bbox", "anchor": 1, "range": [1, 2, 3, 4]}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loop_thread = threading.get_ident()
    load_threads: list[int] = []
    real_to_thread = asyncio.to_thread

    async def to_thread(func, *args, **kwargs):  # noqa: ANN001, ANN202
        def observed():
            if getattr(func, "__name__", "") == "_load_sidecar_artifact_index":
                load_threads.append(threading.get_ident())
            return func(*args, **kwargs)

        return await real_to_thread(observed)

    monkeypatch.setattr(asyncio, "to_thread", to_thread)
    stores = _stores(
        raw_chunks=[
            {
                "id": "txt1",
                "content": "alpha",
                "file_path": "/docs/a.pdf",
                "full_doc_id": "doc-1",
                "sidecar": {
                    "type": "block",
                    "id": "block-1",
                    "refs": [{"type": "block", "id": "block-1"}],
                },
            }
        ],
        full_doc={"sidecar_location": parsed_dir.as_uri()},
    )

    chunks = [{"chunk_id": "txt1", "content": "alpha", "file_path": "/docs/a.pdf"}]
    await hydrate_lightrag_chunk_provenance(stores, chunks, include_image_data=False)

    assert chunks[0]["page_number"] == 1
    assert load_threads and loop_thread not in load_threads


async def test_provenance_hydrates_multimodal_chunk_page_from_sidecar_item(
    tmp_path: Path,
) -> None:
    """Table/drawing/equation chunks reference a modality item id, not a block;
    provenance is recovered via the item's ``blockid`` in ``*.tables.json``."""
    parsed_dir = tmp_path / "sample.parsed"
    parsed_dir.mkdir()
    (parsed_dir / "sample.blocks.jsonl").write_text(
        json.dumps(
            {
                "type": "content",
                "blockid": "block-9",
                "content": "<table>…</table>",
                "positions": [{"type": "bbox", "anchor": "1", "range": [1, 2, 3, 4]}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (parsed_dir / "sample.tables.json").write_text(
        json.dumps({"version": "1.0", "tables": {"tb-1": {"id": "tb-1", "blockid": "block-9"}}}),
        encoding="utf-8",
    )

    lightrag = MagicMock()
    lightrag.aquery_data = AsyncMock(
        return_value={
            "data": {
                "chunks": [
                    {"id": "doc-1-mm-table-000", "content": "[Table Name] X", "file_path": "/d.pdf"}
                ],
                "entities": [],
                "relationships": [],
            }
        }
    )
    stores = _stores(
        raw_chunks=[
            {
                "id": "doc-1-mm-table-000",
                "content": "[Table Name] X",
                "file_path": "/d.pdf",
                "full_doc_id": "doc-1",
                "sidecar": {
                    "type": "table",
                    "id": "tb-1",
                    "refs": [{"type": "table", "id": "tb-1"}],
                },
            }
        ],
        full_doc={"sidecar_location": parsed_dir.as_uri()},
    )

    backend = LightRAGMixBackend(lightrag=lightrag, stores=stores)
    result = await backend.aretrieve("question")
    await hydrate_lightrag_chunk_provenance(stores, result.contexts["chunks"])

    chunk = result.contexts["chunks"][0]
    assert chunk["page_number"] == 1
    assert "page_idx" not in chunk
    assert "bbox" not in chunk


async def test_provenance_hydrates_v150_drawing_sidecar_from_drawings_json(
    tmp_path: Path,
) -> None:
    """LightRAG 1.5 visual chunks carry sidecar={type,id,refs} with no path field.
    The image path must be resolved from drawings.json in the parsed artifact dir."""
    parsed_dir = tmp_path / "sample.parsed"
    assets_dir = parsed_dir / "sample.blocks.assets"
    assets_dir.mkdir(parents=True)
    image_path = assets_dir / "img-0001.png"
    _write_image(image_path)

    (parsed_dir / "sample.drawings.json").write_text(
        json.dumps(
            {
                "drawings": {
                    "im-hash-0001": {
                        "id": "im-hash-0001",
                        "img_path": "sample.blocks.assets/img-0001.png",
                        "format": "png",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    lightrag = MagicMock()
    lightrag.aquery_data = AsyncMock(
        return_value={
            "data": {
                "chunks": [{"id": "mm1", "content": "visual", "file_path": "/docs/report.pdf"}],
                "entities": [],
                "relationships": [],
            }
        }
    )
    stores = _stores(
        raw_chunks=[
            {
                "id": "mm1",
                "content": "visual",
                "file_path": "/docs/report.pdf",
                "full_doc_id": "doc-1",
                "sidecar": {
                    "type": "drawing",
                    "id": "im-hash-0001",
                    "refs": [{"type": "drawing", "id": "im-hash-0001"}],
                },
            }
        ],
        full_doc={"sidecar_location": parsed_dir.as_uri()},
    )

    backend = LightRAGMixBackend(lightrag=lightrag, stores=stores)
    result = await backend.aretrieve("question")
    await hydrate_lightrag_chunk_provenance(stores, result.contexts["chunks"])

    chunk = result.contexts["chunks"][0]
    assert chunk["chunk_id"] == "mm1"
    assert chunk["image_data"]
    assert chunk["image_mime_type"] == "image/png"
    # file_path should be remapped from the sidecar asset path to the document path
    assert chunk["file_path"] == "/docs/report.pdf"
    assert result.contexts["chunks"][0]["image_data"]


async def test_provenance_rejects_drawing_sidecar_image_path_outside_artifact_dir(
    tmp_path: Path,
) -> None:
    parsed_dir = tmp_path / "sample.parsed"
    parsed_dir.mkdir()
    outside = tmp_path / "outside.png"
    _write_image(outside)

    (parsed_dir / "sample.drawings.json").write_text(
        json.dumps(
            {
                "drawings": {
                    "im-hash-0001": {
                        "id": "im-hash-0001",
                        "img_path": "../outside.png",
                        "format": "png",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    lightrag = MagicMock()
    lightrag.aquery_data = AsyncMock(
        return_value={
            "data": {
                "chunks": [{"id": "mm1", "content": "visual", "file_path": "/docs/report.pdf"}],
                "entities": [],
                "relationships": [],
            }
        }
    )
    stores = _stores(
        raw_chunks=[
            {
                "id": "mm1",
                "content": "visual",
                "file_path": "/docs/report.pdf",
                "full_doc_id": "doc-1",
                "sidecar": {
                    "type": "drawing",
                    "id": "im-hash-0001",
                    "refs": [{"type": "drawing", "id": "im-hash-0001"}],
                },
            }
        ],
        full_doc={"sidecar_location": parsed_dir.as_uri()},
    )

    backend = LightRAGMixBackend(lightrag=lightrag, stores=stores)
    result = await backend.aretrieve("question")
    await hydrate_lightrag_chunk_provenance(stores, result.contexts["chunks"])

    assert result.contexts["chunks"][0]["image_data"] is None
