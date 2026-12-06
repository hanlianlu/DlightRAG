"""Citation processor -- validates inline markers and projects cited sources."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

from dlightrag.engine.evidence.citations.contracts import SourceReference
from dlightrag.engine.evidence.model import PassageItem

from .indexer import CitationIndexer
from .parser import (
    claimless_chunk_ids,
    clean_invalid_citations,
    extract_cited_chunks,
)
from .source_builder import build_sources
from .syntax import parse_citations

logger = logging.getLogger(__name__)


@dataclass
class CitationResult:
    """Output of citation processing."""

    answer: str
    sources: list[SourceReference]
    cited_chunks: dict[str, list[str]] = field(default_factory=dict[str, list[str]])


class CitationProcessor:
    """Process a raw LLM answer and a Run's passages into enriched citations."""

    def __init__(
        self,
        passages: Sequence[PassageItem],
        available_sources: list[SourceReference],
        *,
        indexer: CitationIndexer | None = None,
    ) -> None:
        self._passages = passages
        self._available_sources = available_sources
        self._indexer = indexer or CitationIndexer()
        if indexer is None:
            self._indexer.build_index(passages)
        self._claimless_chunks = claimless_chunk_ids(passages)

    def process(self, answer_text: str) -> CitationResult:
        """Clean citations, extract chunks, build source references."""
        document = parse_citations(answer_text)
        cleaned = clean_invalid_citations(
            self._indexer, document, claimless_chunks=self._claimless_chunks
        )
        cited_chunks = extract_cited_chunks(
            self._indexer, document, claimless_chunks=self._claimless_chunks
        )
        sources = self._filter_cited_sources(cited_chunks)

        return CitationResult(
            answer=cleaned,
            sources=sources,
            cited_chunks=cited_chunks,
        )

    def _filter_cited_sources(self, cited_chunks: dict[str, list[str]]) -> list[SourceReference]:
        """Build SourceReference list with ChunkSnippet details."""
        if not cited_chunks or not self._available_sources:
            return []

        sources = build_sources(
            self._passages,
            indexer=self._indexer,
            cited_chunks=cited_chunks,
            source_catalog=self._available_sources,
        )
        missing = set(cited_chunks) - {source.id for source in sources}
        for ref_id in sorted(missing):
            logger.warning("Cited ref_id=%s not in available_sources or contexts", ref_id)
        return sources
