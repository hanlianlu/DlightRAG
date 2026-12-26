# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What an Answer executor is handed: the persistence it reads and writes, the retrieval it calls,
and the settings it is configured with.

These are the ports and values the executor and the modules it is made of share, so they live
below all of them: no module of Answer imports the executor.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from dlightrag.application.answer.highlights import SemanticHighlightSettings
from dlightrag.application.answer.records.routing import AnswerRoutingStore
from dlightrag.engine.agent.run.children.persistence import AgentRunStore
from dlightrag.engine.agent.run.children.subagents import DEFAULT_CHILD_CONCURRENCY
from dlightrag.engine.agent.run.execution.lineage import LineageResourceStore
from dlightrag.engine.agent.run.execution.restore import RestoreStore
from dlightrag.engine.agent.run.lanes import LaneStore
from dlightrag.engine.agent.run.published_artifacts import PublicationLimits
from dlightrag.engine.ai.bindings import Bindings
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.rag.retrieval.models import MetadataFilter, RetrievalOptions
from dlightrag.engine.rag.retrieval.results import RetrievalResult
from dlightrag.engine.runtime.records import RunFetchedResource
from dlightrag.engine.runtime.settlements import ArtifactAttachmentUpdate
from dlightrag.engine.runtime.subscription import EventReader


class ArtifactReader(Protocol):
    """Read Answer-owned artifact metadata without owning blob bytes."""

    async def list_run_artifacts(self, *, owner_id: str, run_id: str) -> tuple[Any, ...]: ...
    async def list_artifact_attachments(
        self, *, owner_id: str, run_id: str
    ) -> tuple[ArtifactAttachmentUpdate, ...]: ...
    async def list_fetched_resources(
        self, *, owner_id: str, run_id: str
    ) -> tuple[RunFetchedResource, ...]: ...


class AnswerExecutionStore(
    ArtifactReader,
    AnswerRoutingStore,
    EventReader,
    AgentRunStore,
    LineageResourceStore,
    LaneStore,
    RestoreStore,
    Protocol,
):
    """Answer execution persistence, including required child operations."""

    async def branch_loaded_skills(
        self, *, owner_id: str, session_id: str, run_id: str
    ) -> tuple[str, ...]:
        """The Skills the Runs before ``run_id``, on the branch of its Session it continues, loaded,
        in the order each was last loaded."""
        ...

    async def session_skill_records(
        self, *, owner_id: str, run_id: str, session_id: str
    ) -> tuple[tuple[tuple[str, Mapping[str, Any]], ...], ...]:
        """What the Runs before ``run_id``, on the branch of its Session it continues, recorded."""
        ...


type WorkspaceWarmer = Callable[[Sequence[str]], None]


class RawRetrieval(Protocol):
    async def __call__(
        self,
        query: str,
        *,
        bindings: Bindings,
        workspaces: Sequence[str],
        conversation_history: Sequence[Mapping[str, object]] | None = None,
        retrieval: RetrievalOptions = RetrievalOptions(),
        bm25_query: str | None = None,
        filters: MetadataFilter | None = None,
        hl_keywords: Sequence[str] = (),
        ll_keywords: Sequence[str] = (),
        skip_planning: bool = False,
        query_images: Sequence[Mapping[str, Any]] = (),
        image_descriptions: Sequence[str] = (),
        model_profile: ModelProfile | None = None,
    ) -> RetrievalResult: ...


class CorpusPassageReader(Protocol):
    async def __call__(
        self,
        *,
        workspaces: Sequence[str],
        chunk_id: str | None = None,
        workspace: str | None = None,
        full_doc_id: str | None = None,
        chunk_order_index: int | None = None,
        window: int = 2,
    ) -> RetrievalResult: ...


@dataclass(frozen=True, slots=True)
class AnswerExecutorSettings:
    default_top_k: int
    default_chunk_top_k: int
    semantic_highlights: SemanticHighlightSettings
    publication: PublicationLimits = PublicationLimits()
    child_guidance_timeout_seconds: int = 300
    child_concurrency: int = DEFAULT_CHILD_CONCURRENCY
    lineage_adoption: bool = True


__all__ = [
    "AnswerExecutionStore",
    "AnswerExecutorSettings",
    "ArtifactReader",
    "RawRetrieval",
    "WorkspaceWarmer",
]
