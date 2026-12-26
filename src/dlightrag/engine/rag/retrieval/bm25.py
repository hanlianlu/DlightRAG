# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Language-aware BM25 profile routing and result fusion."""

import asyncio
import logging
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from dlightrag.engine.rag.retrieval.filtering import current_filter_stats
from dlightrag.engine.rag.retrieval.fusion import (
    format_bm25_top,
    rrf_fuse,
)
from dlightrag.engine.rag.retrieval.language import (
    BM25_FALLBACK_LANGUAGE,
    BM25LanguageClassifier,
    normalize_language_code,
)
from dlightrag.engine.rag.retrieval.models import (
    ContextRow,
    MetadataScope,
)
from dlightrag.engine.rag.retrieval.ports import BM25ProfileSearch

logger = logging.getLogger(__name__)
_PROFILE_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LANGUAGE_CODE_RE = re.compile(r"[a-z]{2,8}")
_CJK_SPAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_LATIN_SPAN_RE = re.compile(r"[A-Za-z]{2,}")
_MAX_PROFILES_PER_QUERY = 6


@dataclass(frozen=True)
class BM25Profile:
    """One language bucket and backend text configuration."""

    name: str
    text_config: str
    languages: tuple[str, ...] = ()
    fallback: bool = False

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        if not _PROFILE_NAME_RE.fullmatch(name):
            raise ValueError(f"unsafe BM25 profile name: {self.name!r}")
        text_config = str(self.text_config).strip()
        if not text_config:
            raise ValueError("BM25 text_config cannot be empty")
        normalized_languages = tuple(
            code for language in self.languages if (code := normalize_language_code(language))
        )
        invalid_languages = [
            language
            for language in normalized_languages
            if not _LANGUAGE_CODE_RE.fullmatch(language)
        ]
        if invalid_languages:
            raise ValueError(f"unsafe BM25 language code: {invalid_languages[0]!r}")
        if self.fallback and normalized_languages:
            raise ValueError("BM25 fallback profile must not declare languages")
        if not self.fallback and len(normalized_languages) != 1:
            raise ValueError("BM25 language profiles must declare exactly one language")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "text_config", text_config)
        object.__setattr__(self, "languages", normalized_languages)

    @property
    def language_bucket(self) -> str | None:
        return None if self.fallback or not self.languages else self.languages[0]


BM25_PROFILE_FALLBACK = BM25Profile(name="simple", text_config="simple", fallback=True)


def profiles_from_config(config_profiles: Iterable[Any]) -> tuple[BM25Profile, ...]:
    return tuple(
        BM25Profile(
            name=profile.name,
            text_config=profile.text_config,
            languages=tuple(profile.languages),
            fallback=profile.fallback,
        )
        for profile in config_profiles
    )


def profile_languages(profiles: Iterable[BM25Profile]) -> tuple[str, ...]:
    """Return the language buckets routed by non-fallback profiles."""
    return tuple(
        language for profile in profiles if not profile.fallback for language in profile.languages
    )


def _positive_bm25_rows(rows: list[ContextRow]) -> list[ContextRow]:
    """Drop non-positive, NULL, or non-finite score rows so misses never pollute RRF."""
    kept: list[ContextRow] = []
    for row in rows:
        if "score" not in row:
            kept.append(row)
            continue
        score = row.get("score")
        if (
            score is None
            or isinstance(score, bool)
            or not isinstance(score, int | float)
            or not math.isfinite(float(score))
            or float(score) <= 0.0
        ):
            continue
        kept.append(row)
    return kept


class ProfiledBM25Search:
    """Select multilingual language profiles and fuse per-index rankings via RRF."""

    def __init__(
        self,
        searcher: BM25ProfileSearch,
        *,
        workspace: str,
        profiles: tuple[BM25Profile, ...],
        top_k: int = 40,
        max_profiles: int = _MAX_PROFILES_PER_QUERY,
    ) -> None:
        if not any(profile.fallback for profile in profiles):
            raise ValueError("At least one BM25 profile must be marked fallback")
        if max_profiles < 1:
            raise ValueError("max_profiles must be positive")
        self._searcher = searcher
        self._workspace = workspace
        self._profiles = profiles
        self._top_k = top_k
        self._max_profiles = max_profiles
        self._language_classifier = BM25LanguageClassifier(profile_languages(profiles))

    async def _discover_active_languages(self) -> tuple[str, ...]:
        finder = getattr(self._searcher, "active_languages", None)
        if finder is None:
            return ()
        try:
            languages = await finder()
        except Exception:
            logger.debug(
                "Workspace BM25 active-language discovery failed for %s",
                self._workspace,
                exc_info=True,
            )
            return ()
        return tuple(code for raw in languages if (code := normalize_language_code(str(raw))))

    async def search(
        self,
        query: str,
        *,
        scope: MetadataScope | None,
        top_k: int | None = None,
    ) -> list[ContextRow]:
        if scope is not None and not scope:
            logger.info(
                "[BM25] search: workspace=%s query=%r profiles=none candidate_scope=0 "
                "top_k=%s returned=0 top=none",
                self._workspace,
                query,
                top_k or self._top_k,
            )
            return []
        limit = self._top_k if top_k is None else top_k
        active_languages = await self._discover_active_languages()
        profiles = self._profiles_for_query(query, active_languages=active_languages)
        raw_rankings = await asyncio.gather(
            *(
                self._searcher.search_profile(
                    query,
                    profile_name=profile.name,
                    language=profile.language_bucket,
                    scope=scope,
                    limit=int(limit),
                )
                for profile in profiles
            )
        )
        language_rankings: list[list[ContextRow]] = []
        fallback_rankings: list[list[ContextRow]] = []
        seen_by_language_indexes: set[str] = set()
        for profile, raw_ranking in zip(profiles, raw_rankings, strict=True):
            filtered = _positive_bm25_rows(raw_ranking)
            if not filtered:
                continue
            if profile.fallback:
                fallback_rankings.append(filtered)
            else:
                language_rankings.append(filtered)
                for row in filtered:
                    cid = row.get("chunk_id")
                    if cid:
                        seen_by_language_indexes.add(str(cid))

        # Deduplicate chunks already returned by language-specific indexes out of the global
        # ``simple`` fallback leg so ``simple`` contributes only chunks missed by language-specific
        # analyzers and never double-votes Latin/English chunks over CJK in bilingual RRF.
        rankings: list[list[ContextRow]] = list(language_rankings)
        for fallback_ranking in fallback_rankings:
            deduped = (
                [
                    row
                    for row in fallback_ranking
                    if not row.get("chunk_id")
                    or str(row["chunk_id"]) not in seen_by_language_indexes
                ]
                if seen_by_language_indexes
                else fallback_ranking
            )
            if deduped:
                rankings.append(deduped)
        if not rankings:
            result: list[ContextRow] = []
        elif len(rankings) == 1:
            result = rankings[0][: int(limit)]
        else:
            result = rrf_fuse(rankings)[: int(limit)]
        stats = current_filter_stats()
        if stats is not None:
            stats.bm25_strategy = True
            if scope is not None and scope.candidate_count_exact:
                shortfall = max(0, min(int(limit), scope.candidate_count) - len(result))
                if shortfall:
                    stats.bm25_candidate_shortfall = shortfall
        logger.info(
            "[BM25] search: workspace=%s query=%r profiles=%s candidate_scope=%s "
            "top_k=%d returned=%d top=%s",
            self._workspace,
            query,
            ",".join(profile.name for profile in profiles) or "none",
            f"{scope.render_candidate_count()}chunk" if scope is not None else "all",
            int(limit),
            len(result),
            format_bm25_top(result),
        )
        return result

    def _detect_query_languages(self, query: str) -> tuple[str, ...]:
        """Detect primary query language plus secondary scripts in bilingual queries."""
        detected: list[str] = []
        primary = self._language_classifier.detect(query)
        if primary != BM25_FALLBACK_LANGUAGE:
            detected.append(primary)
        cjk_spans = _CJK_SPAN_RE.findall(query)
        latin_spans = _LATIN_SPAN_RE.findall(query)
        if cjk_spans and latin_spans:
            for fragment in (" ".join(cjk_spans), " ".join(latin_spans)):
                secondary = self._language_classifier.detect(fragment)
                if secondary != BM25_FALLBACK_LANGUAGE and secondary not in detected:
                    detected.append(secondary)
        return tuple(detected)

    def _profiles_for_query(
        self,
        query: str,
        *,
        active_languages: Iterable[str] = (),
    ) -> tuple[BM25Profile, ...]:
        """Select detected language(s), simple fallback, and active workspace buckets.

        Mirrors Profile Memory's multilingual pattern so a query in one language
        still matches chunks in the workspace's other language buckets as well as
        numeric tables, tickers, code blocks, and identifiers in ``simple``.
        """
        language_profiles = tuple(
            profile for profile in self._profiles if not profile.fallback and profile.languages
        )
        fallback_profiles = tuple(profile for profile in self._profiles if profile.fallback)
        selected: list[BM25Profile] = []

        if language_profiles:
            for language in self._detect_query_languages(query):
                selected.extend(
                    profile for profile in language_profiles if language in profile.languages
                )

        # Always include the fallback (`simple`) index so exact identifiers,
        # tickers, numeric tables, and `simple`-labeled chunks are never dropped.
        selected.extend(fallback_profiles)

        if language_profiles and active_languages:
            active_set = {
                code for raw in active_languages if (code := normalize_language_code(str(raw)))
            }
            for profile in language_profiles:
                if any(language in active_set for language in profile.languages):
                    selected.append(profile)

        deduped = tuple(dict.fromkeys(selected))
        return deduped[: self._max_profiles]


__all__ = [
    "BM25_PROFILE_FALLBACK",
    "BM25Profile",
    "ProfiledBM25Search",
    "profile_languages",
    "profiles_from_config",
]
