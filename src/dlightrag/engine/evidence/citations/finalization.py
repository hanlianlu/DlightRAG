# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Shared answer finalization for citation-aware transports."""

from collections.abc import Iterable
from dataclasses import dataclass, field

from dlightrag.engine.evidence.citations.contracts import SourceReference
from dlightrag.engine.evidence.model import EvidenceItem, PassageItem

from .indexer import CitationIndexer
from .processor import CitationProcessor
from .source_builder import build_sources


@dataclass
class FinalizedAnswer:
    """Citation-processed answer plus projected sources."""

    answer: str
    sources: list[SourceReference]
    cited_chunks: dict[str, list[str]] = field(default_factory=dict[str, list[str]])


def finalize_answer(answer_text: str, items: Iterable[EvidenceItem]) -> FinalizedAnswer:
    """Clean citation markers and return only cited sources.

    The passages a Run holds both validate citation markers and construct internal
    sources; graph items name documents without being one, so no marker resolves to them.
    Transport adapters project separate public payloads.
    """
    passages = [item for item in items if isinstance(item, PassageItem) and item.chunk_id]
    indexer = CitationIndexer()
    indexer.build_index(passages)
    all_sources = build_sources(passages, indexer=indexer)

    if not answer_text:
        return FinalizedAnswer(answer=answer_text, sources=[], cited_chunks={})

    # Clean the text even when the Run retrieved nothing. An empty index resolves
    # no marker, so a follow-up turn cannot keep citation markers that the model
    # copied out of the conversation history: the contract is that a run without
    # evidence answers without citations, and a kept marker would render as a
    # badge that opens no source.
    result = CitationProcessor(
        passages,
        available_sources=all_sources,
        indexer=indexer,
    ).process(answer_text)
    return FinalizedAnswer(
        answer=result.answer,
        sources=result.sources,
        cited_chunks=result.cited_chunks,
    )


__all__ = ["FinalizedAnswer", "finalize_answer"]
