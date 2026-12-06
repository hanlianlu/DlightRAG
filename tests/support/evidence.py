# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Evidence for tests, made from the retrieval-shaped rows a test already writes.

A row goes through the production corpus mapping, so a test that builds Evidence this way
exercises the mapping too, and states its data in the shape retrieval returns it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from dlightrag.agent_modules.corpus.evidence import corpus_evidence
from dlightrag.engine.evidence.citations.indexer import CitationIndexer
from dlightrag.engine.evidence.ledger import EvidenceDelta, EvidenceLedger
from dlightrag.engine.evidence.model import Admission, EvidenceItem, GraphItem, PassageItem


def admission(
    chunks: Sequence[Mapping[str, Any]] = (),
    entities: Sequence[Mapping[str, Any]] = (),
    relationships: Sequence[Mapping[str, Any]] = (),
) -> Admission:
    """What the corpus hands the ledger for these retrieval rows."""
    return corpus_evidence(
        {
            "chunks": [dict(row) for row in chunks],
            "entities": [dict(row) for row in entities],
            "relationships": [dict(row) for row in relationships],
        }
    )


def passages(rows: Iterable[Mapping[str, Any]]) -> list[PassageItem]:
    """The passages these retrieval-shaped chunk rows map to."""
    return [item for item in admission(list(rows)).items if isinstance(item, PassageItem)]


def index(indexer: CitationIndexer, rows: Iterable[Mapping[str, Any]]) -> CitationIndexer:
    """Build ``indexer`` over the passages of these rows."""
    indexer.build_index(passages(rows))
    return indexer


def items(
    chunks: Sequence[Mapping[str, Any]] = (),
    entities: Sequence[Mapping[str, Any]] = (),
    relationships: Sequence[Mapping[str, Any]] = (),
) -> tuple[EvidenceItem, ...]:
    return admission(chunks, entities, relationships).items


def graph(items: Sequence[EvidenceItem]) -> list[GraphItem]:
    return [item for item in items if isinstance(item, GraphItem)]


def evidence(contexts: Mapping[str, Sequence[Mapping[str, Any]]]) -> tuple[EvidenceItem, ...]:
    """The Evidence the corpus makes of one retrieval result's ``contexts``."""
    return corpus_evidence(
        {key: [dict(row) for row in rows] for key, rows in contexts.items()}
    ).items


def add_rows(
    ledger: EvidenceLedger, rows: Iterable[Mapping[str, Any]], *, carried: bool = False
) -> EvidenceDelta:
    """Admit retrieval-shaped chunk rows to ``ledger``."""
    return ledger.add(admission(list(rows)), carried_by_tool=carried)
