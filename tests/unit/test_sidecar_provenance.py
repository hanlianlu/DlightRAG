# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for multimodal sidecar provenance resolution."""

import json
from pathlib import Path

import pytest

from dlightrag.engine.rag.corpus.ingestion.sidecar_provenance import (
    SidecarArtifactIndex,
    is_multimodal_sidecar,
)


def _mm_sidecar(kind: str, item_id: str) -> dict[str, object]:
    return {"type": kind, "id": item_id, "refs": [{"type": kind, "id": item_id}]}


def _block_ids(artifact_dir: Path, sidecar: dict[str, object]) -> list[str]:
    return SidecarArtifactIndex.load(artifact_dir).block_ids_for_multimodal_item(sidecar)


def _write_items(path: Path, root_key: str, items: dict[str, dict[str, object]]) -> None:
    path.write_text(
        json.dumps({"version": "1.0", root_key: items}, ensure_ascii=False),
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("sidecar", "expected"),
    [
        ({"type": "table"}, True),
        ({"type": "drawing"}, True),
        ({"type": "equation"}, True),
        ({"type": "block"}, False),
        ({}, False),
    ],
)
def test_is_multimodal_sidecar(sidecar: dict[str, object], expected: bool) -> None:
    assert is_multimodal_sidecar(sidecar) is expected


@pytest.mark.parametrize(
    ("kind", "filename", "root_key", "item_id"),
    [
        ("table", "doc.tables.json", "tables", "tb-doc-0001"),
        ("drawing", "doc.drawings.json", "drawings", "im-doc-0001"),
        ("equation", "doc.equations.json", "equations", "eq-doc-0001"),
    ],
)
def test_block_ids_for_multimodal_item_resolves_blockid(
    tmp_path: Path, kind: str, filename: str, root_key: str, item_id: str
) -> None:
    _write_items(tmp_path / filename, root_key, {item_id: {"id": item_id, "blockid": "block-7"}})

    assert _block_ids(tmp_path, _mm_sidecar(kind, item_id)) == ["block-7"]


def test_block_ids_for_multimodal_item_returns_empty_for_missing_item(tmp_path: Path) -> None:
    _write_items(tmp_path / "doc.tables.json", "tables", {"tb-1": {"blockid": "block-1"}})

    assert _block_ids(tmp_path, _mm_sidecar("table", "tb-absent")) == []


def test_block_ids_for_multimodal_item_ignores_non_multimodal_sidecar(tmp_path: Path) -> None:
    _write_items(tmp_path / "doc.tables.json", "tables", {"tb-1": {"blockid": "block-1"}})

    assert _block_ids(tmp_path, {"type": "block", "id": "block-1"}) == []


def test_block_ids_for_multimodal_item_tolerates_missing_or_bad_file(tmp_path: Path) -> None:
    # No file at all.
    assert _block_ids(tmp_path, _mm_sidecar("table", "tb-1")) == []

    # Unparseable file is skipped rather than raising.
    (tmp_path / "doc.tables.json").write_text("{ not json", encoding="utf-8")
    assert _block_ids(tmp_path, _mm_sidecar("table", "tb-1")) == []


def test_sidecar_artifact_index_lru_caches_by_dir_mtime_and_bounds_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from dlightrag.engine.rag.corpus.ingestion import sidecar_provenance as module

    SidecarArtifactIndex.clear_cache()
    parse_calls = 0
    real_load_blocks = SidecarArtifactIndex._load_blocks

    def counted_load_blocks(self: SidecarArtifactIndex, artifact_dir: Path) -> None:
        nonlocal parse_calls
        parse_calls += 1
        real_load_blocks(self, artifact_dir)

    monkeypatch.setattr(SidecarArtifactIndex, "_load_blocks", counted_load_blocks)

    artifact = tmp_path / "doc-a.parsed"
    artifact.mkdir()
    (artifact / "doc.blocks.jsonl").write_text(
        json.dumps({"blockid": "b1", "positions": [{"anchor": 2}]}) + "\n",
        encoding="utf-8",
    )

    first = SidecarArtifactIndex.load(artifact)
    second = SidecarArtifactIndex.load(artifact)
    assert first is second
    assert parse_calls == 1
    assert first.block_provenance["b1"].page_number == 2

    # Bumping directory mtime_ns invalidates the cached entry and reparses.
    stat = artifact.stat()
    os.utime(artifact, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    third = SidecarArtifactIndex.load(artifact)
    assert third is not first
    assert parse_calls == 2

    # In-place modification of a sidecar file invalidates the cache even when directory mtime_ns
    # is unchanged (the common POSIX case for in-place writes).
    dir_stat_before = artifact.stat()
    blocks_file = artifact / "doc.blocks.jsonl"
    blocks_file.write_text(
        json.dumps({"blockid": "b1", "positions": [{"anchor": 7}]}) + "\n",
        encoding="utf-8",
    )
    file_stat = blocks_file.stat()
    os.utime(blocks_file, ns=(file_stat.st_atime_ns, file_stat.st_mtime_ns + 1_000_000))
    os.utime(artifact, ns=(dir_stat_before.st_atime_ns, dir_stat_before.st_mtime_ns))
    fourth = SidecarArtifactIndex.load(artifact)
    assert fourth is not third
    assert fourth.block_provenance["b1"].page_number == 7
    assert parse_calls == 3

    # Bounded LRU eviction caps cache entries at _SIDECAR_INDEX_CACHE_MAX_ENTRIES.
    monkeypatch.setattr(module, "_SIDECAR_INDEX_CACHE_MAX_ENTRIES", 3)
    SidecarArtifactIndex.clear_cache()
    dirs = []
    for i in range(5):
        d = tmp_path / f"dir-{i}"
        d.mkdir()
        dirs.append(d)
        SidecarArtifactIndex.load(d)
    assert SidecarArtifactIndex.cache_size() == 3
    SidecarArtifactIndex.clear_cache()
