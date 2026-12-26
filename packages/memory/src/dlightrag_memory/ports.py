# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Storage-neutral ports: text embedding, BM25 languages and candidate shapes.

``TextEmbedder`` keeps dense recall optional and backend-independent;
``NullEmbedder`` is the zero-configuration default for standalone hosts
(sparse + exact legs only). ``vector_space`` names the space an embedder writes
in, the identity every stored vector carries. ``BM25Languages`` decides which
language each fact is indexed under; ``ChineseAndEnglish`` is the standalone
default. ``SearchCandidate`` is the leg-tagged candidate a storage adapter
returns in per-leg rank order. PostgreSQL-specific connection and migration
shapes live in ``_storage.pg``, not here.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Literal, Protocol, runtime_checkable

from dlightrag_memory.models import MemoryRecord

type Vector = Sequence[float]

#: Marks a fingerprint as a vector space; what an embedder stated before it existed does not carry it.
_SPACE_PREFIX = "space:"


def vector_space(model: str, dim: int) -> str:
    """The identity of the space an embedder's vectors are in: its model and dimension.

    A vector from another model of the same dimension raises no error where it is compared,
    so this pair, and nothing about where the model is served from, is what two vectors must
    share to be compared. A second account or a gateway for the same model keeps the space.
    """
    return f"{_SPACE_PREFIX}{model}@{dim}"


class TextEmbedder(Protocol):
    """Produce one embedding space for memory bodies.

    ``embedding_fingerprint`` is the space's ``vector_space``; an adapter
    stores it with every vector so a model change invalidates the dense index
    instead of silently comparing across spaces. An embedder whose space can
    change mid-process reports the space an ``embed_*`` call starts in: the
    adapter reads the fingerprint and starts the call with nothing between,
    so the vector it stores is in the space it recorded. ``dim`` is ``0``
    where there is no space to embed in. ``embed_query`` raises
    ``EmbeddingUnavailableError`` where the embedder is out of reach by its
    configuration (no credentials), so recall serves without the dense leg;
    ``embed_documents`` raises what it was given, since a write does not go on
    without its vector. ``relevance_floor`` is the
    cosine similarity at or above which a query and a remembered fact are
    related in this space; ``None`` means the model is uncalibrated, so dense
    similarity alone never makes a fact relevant.
    """

    @property
    def embedding_fingerprint(self) -> str: ...

    @property
    def relevance_floor(self) -> float | None: ...

    @property
    def dim(self) -> int: ...

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Vector]: ...

    async def embed_query(self, text: str) -> Vector: ...


@runtime_checkable
class ChangingEmbedder(Protocol):
    """An embedder whose space can change, or appear, after the store is built: it says when.

    The subscriber must be quick; it runs wherever the embedder learns of the change.
    """

    def on_change(self, subscriber: Callable[[], None]) -> None: ...


class NullEmbedder:
    """The zero-configuration embedder: dense recall stays off."""

    dim = 0

    @property
    def embedding_fingerprint(self) -> str:
        return "none"

    @property
    def relevance_floor(self) -> float | None:
        return None

    async def aclose(self) -> None:
        return None

    async def embed_documents(self, texts: Sequence[str]) -> Sequence[Vector]:
        raise RuntimeError("NullEmbedder produces no vectors; disable the dense leg")

    async def embed_query(self, text: str) -> Vector:
        raise RuntimeError("NullEmbedder produces no vectors; disable the dense leg")


class BM25Languages(Protocol):
    """Which language a text is indexed under, and each language's analyzer.

    ``text_configs`` maps every language ``language_of`` returns to a PostgreSQL
    text search configuration, so each language keeps its own stopwords and
    stemming. It always holds ``simple``, the language of what fits no other.
    """

    @property
    def text_configs(self) -> Mapping[str, str]: ...

    def language_of(self, text: str) -> str: ...


_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
_LATIN = re.compile(r"[A-Za-z]")


class ChineseAndEnglish:
    """The standalone default: Chinese by its script, else English, else simple."""

    text_configs: Mapping[str, str] = MappingProxyType(
        {"zh": "public.jiebacfg", "en": "english", "simple": "simple"}
    )

    def language_of(self, text: str) -> str:
        if _CJK.search(text):
            return "zh"
        return "en" if _LATIN.search(text) else "simple"


SearchLeg = Literal["dense", "sparse", "exact"]


class SearchCandidate:
    """One matching record, the leg that matched it, and that leg's own score.

    ``ranking`` optionally names a finer-grained ranking bucket inside ``leg``
    (for example ``sparse:en`` vs ``sparse:zh`` across separate BM25 partial
    indexes) so RRF fuses each index's rank order without comparing raw scores
    across incompatible scales.
    """

    __slots__ = ("record", "leg", "score", "ranking")

    def __init__(
        self,
        *,
        record: MemoryRecord,
        leg: SearchLeg,
        score: float,
        ranking: str | None = None,
    ) -> None:
        self.record = record
        self.leg = leg
        self.score = score
        self.ranking = ranking


__all__ = [
    "BM25Languages",
    "ChangingEmbedder",
    "ChineseAndEnglish",
    "NullEmbedder",
    "SearchCandidate",
    "SearchLeg",
    "TextEmbedder",
    "Vector",
    "vector_space",
]
