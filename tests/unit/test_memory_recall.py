# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Frozen RRF cases.

Recall over stored records runs against PostgreSQL in tests/integration/test_memory_pg.py.
"""

from dlightrag_memory import MemoryProvenance, MemoryRecord
from dlightrag_memory.fusion import rrf_fuse
from dlightrag_memory.memory import _fused
from dlightrag_memory.ports import SearchCandidate


def test_rrf_fusion_is_rank_based_and_deterministic() -> None:
    scores = rrf_fuse([["a", "b"], ["b", "a"]], k=60)

    assert scores == {"a": 1 / 61 + 1 / 62, "b": 1 / 61 + 1 / 62}
    assert scores["a"] == scores["b"]


def test_rrf_rewards_consensus_rank() -> None:
    scores = rrf_fuse([["a", "b", "c"], ["a", "c", "b"], ["a", "b", "c"]], k=60)

    assert scores["a"] > scores["b"] > scores["c"]


def test_rrf_deduplicates_ids_within_one_leg() -> None:
    scores = rrf_fuse([["a", "a", "b"]], k=60)

    assert scores == {"a": 1 / 61, "b": 1 / 62}


def _record(memory_id: str, body: str) -> MemoryRecord:
    return MemoryRecord(
        owner_id="owner",
        memory_id=memory_id,
        kind="fact",
        body=body,
        provenance=MemoryProvenance(origin_kind="answer_run", origin_id="run-1"),
    )


def test_fused_treats_per_language_sparse_rankings_as_distinct_rrf_legs() -> None:
    # A small Chinese BM25 index produces lower raw scores than a large English index;
    # ranking each language index separately in RRF ensures rank-1 Chinese is not buried
    # beneath lower-ranked English hits with larger raw scores.
    zh_top = _record("zh-1", "喜欢用深色图表")
    en_top = _record("en-1", "Prefers concise summaries.")
    en_second = _record("en-2", "Uses Python for analytics.")

    ranked = _fused(
        [
            SearchCandidate(record=en_top, leg="sparse", score=12.0, ranking="sparse:en"),
            SearchCandidate(record=en_second, leg="sparse", score=9.5, ranking="sparse:en"),
            SearchCandidate(record=zh_top, leg="sparse", score=0.4, ranking="sparse:zh"),
            SearchCandidate(record=zh_top, leg="dense", score=0.92),
            SearchCandidate(record=en_top, leg="dense", score=0.80),
        ]
    )

    assert [record.memory_id for record in ranked] == ["zh-1", "en-1", "en-2"]
