# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Storage-neutral Product Document visibility contracts and the bounded over-fetch window."""

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, TypeGuard

from dlightrag.engine.rag.retrieval.metadata_fields import (
    INGEST_FINALIZATION_COMPLETE_FIELD,
)
from dlightrag.engine.rag.retrieval.models import MetadataScope

MAX_VISIBILITY_CANDIDATES = 20_000


class VisibleDocumentLookup(Protocol):
    """Resolve strict document eligibility for caller-supplied identities.

    Implementations must treat a missing row, NULL, and false as unpublished.
    When a metadata scope is supplied, its predicate is an additional required
    match. This port deliberately has no operation that lists the corpus.
    """

    async def is_visible(self, doc_id: str) -> bool: ...

    async def visible_subset(
        self,
        doc_ids: Sequence[str],
        *,
        scope: MetadataScope | None = None,
    ) -> frozenset[str]:
        """Return publication-and-scope matches from one caller-bounded id set."""
        ...


def ingest_finalization_complete(metadata: object) -> TypeGuard[Mapping[str, Any]]:
    """Return true only for the exact DlightRAG publication marker value."""
    return (
        isinstance(metadata, Mapping) and metadata.get(INGEST_FINALIZATION_COMPLETE_FIELD) is True
    )


def bounded_visibility_candidate_limit(requested_k: int) -> int:
    """Bound the over-fetch window of a search correlated to visible metadata afterwards."""
    limit = max(0, int(requested_k))
    return min(max(limit * 4, limit), MAX_VISIBILITY_CANDIDATES)


__all__ = [
    "MAX_VISIBILITY_CANDIDATES",
    "VisibleDocumentLookup",
    "bounded_visibility_candidate_limit",
    "ingest_finalization_complete",
]
