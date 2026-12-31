# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The knowledge-base search and deep-reading tools, and where their evidence lands.

Each tool answers one narrow request per call and returns only how much new
evidence arrived; the passages themselves land in the run's ledger, and the
Runtime then freezes that run's newly admitted evidence into the Tool result the
model reads back, so a passage reaches the model once, where it arrived.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dlightrag.agent_modules.corpus.evidence import corpus_evidence
from dlightrag.engine.agent.tools.contracts import (
    AgentTool,
    ToolDeclaration,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.ai.bindings import ConnectionRevokedError
from dlightrag.engine.dependencies import TransientDependencyError
from dlightrag.engine.evidence.citations.indexer import CitationIndexer
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.rag.retrieval.models import MetadataFilter
from dlightrag.engine.rag.retrieval.results import (
    RetrievalResult,
)


class KnowledgeRetrieval(Protocol):
    """Typed corpus retrieval contract: hosts must honor structured search arguments."""

    async def __call__(
        self,
        query: str,
        /,
        *,
        workspaces: tuple[str, ...] | None = None,
        filters: MetadataFilter | None = None,
        hl_keywords: tuple[str, ...] = (),
        ll_keywords: tuple[str, ...] = (),
    ) -> RetrievalResult: ...


class PassageReader(Protocol):
    """Typed corpus passage expansion contract."""

    async def __call__(
        self,
        *,
        chunk_id: str | None = None,
        workspace: str | None = None,
        full_doc_id: str | None = None,
        chunk_order_index: int | None = None,
        window: int = 2,
    ) -> RetrievalResult: ...


_CITATION_RE = re.compile(r"^\[?\s*(\d+)\s*-\s*(\d+)\s*\]?$")
_MAX_PASSAGE_WINDOW = 10


def _normalize_string_tuple(value: Any) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return (stripped,) if stripped else None
    if isinstance(value, Sequence):
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in cast(Sequence[object], value):
            if not isinstance(item, str):
                raise ValueError("must contain strings")
            stripped = item.strip()
            if not stripped or stripped in seen:
                continue
            seen.add(stripped)
            cleaned.append(stripped)
        return tuple(cleaned) or None
    return value


class SearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(
        min_length=1,
        description=(
            "One concrete unresolved question or fact to search for, in natural "
            "language. Search one angle per call rather than combining several."
        ),
    )
    workspaces: tuple[str, ...] | None = Field(
        default=None,
        description=(
            "Optional subset of the conversation's authorized workspaces to search. "
            "Omit to search all selected workspaces."
        ),
    )
    filters: MetadataFilter | None = Field(
        default=None,
        description=(
            "Optional structured document metadata filter (filename, file_extension, "
            "title, author, creation_date_from, creation_date_to, custom)."
        ),
    )
    hl_keywords: tuple[str, ...] | None = Field(
        default=None,
        description=(
            "Optional high-level conceptual or thematic keywords for knowledge-graph "
            "relationship retrieval."
        ),
    )
    ll_keywords: tuple[str, ...] | None = Field(
        default=None,
        description=(
            "Optional low-level specific entities, identifiers, tickers, or terms "
            "for knowledge-graph entity retrieval."
        ),
    )

    @field_validator("workspaces", "hl_keywords", "ll_keywords", mode="before")
    @classmethod
    def _clean_string_list(cls, value: Any) -> Any:
        return _normalize_string_tuple(value)


class ReadCorpusPassageInput(BaseModel):
    """Identify one corpus chunk to expand into its surrounding document window."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    citation: str | None = Field(
        default=None,
        description=(
            "Citation marker of a previously returned corpus passage (e.g. '1-2' or '[1-2]') "
            "to expand its surrounding chunks automatically."
        ),
    )
    chunk_id: str | None = Field(
        default=None,
        description="Chunk identifier to expand around.",
    )
    workspace: str | None = Field(
        default=None,
        description="Authorized workspace name containing the document.",
    )
    full_doc_id: str | None = Field(
        default=None,
        description="Document identifier when addressing by chunk_order_index.",
    )
    chunk_order_index: int | None = Field(
        default=None,
        ge=0,
        description="0-based chunk position inside full_doc_id.",
    )
    window: int = Field(
        default=2,
        ge=0,
        le=_MAX_PASSAGE_WINDOW,
        description=(
            "Number of adjacent chunks before and after the target chunk to return "
            "(default 2, max 10)."
        ),
    )

    @field_validator("citation", "chunk_id", "workspace", "full_doc_id", mode="before")
    @classmethod
    def _empty_to_none(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @model_validator(mode="after")
    def _require_target(self) -> ReadCorpusPassageInput:
        has_doc_pos = self.full_doc_id is not None and self.chunk_order_index is not None
        if not (self.citation or self.chunk_id or has_doc_pos):
            raise ValueError(
                "Provide citation (e.g. '1-2'), chunk_id, or both full_doc_id and "
                "chunk_order_index."
            )
        if self.citation is not None and _CITATION_RE.match(self.citation) is None:
            raise ValueError("citation must have the form '<ref>-<chunk>' such as '1-2'")
        return self


@dataclass(frozen=True, slots=True)
class _ResolvedPassageTarget:
    chunk_id: str | None
    workspace: str | None
    full_doc_id: str | None
    chunk_order_index: int | None
    window: int


def knowledge_base_search_declaration() -> ToolDeclaration:
    # Mechanics only. Workspaces are created at runtime and each request selects its
    # own, while a tool definition is provider prefix-cache input the Run pins at
    # acceptance, so no workspace name or content claim belongs in this text.
    return ToolDeclaration(
        "search_knowledge_base",
        "Search the knowledge-base workspaces selected for this conversation. Each "
        "passage it returns names the document it came from. Use read_corpus_passage "
        "to expand surrounding pages or tables around a returned passage.",
        SearchInput,
        read_only=True,
    )


def read_corpus_passage_declaration() -> ToolDeclaration:
    return ToolDeclaration(
        "read_corpus_passage",
        "Read adjacent chunks surrounding a passage returned by search_knowledge_base "
        "(expanding chunk_order_index +/- window) to inspect full tables, surrounding "
        "pages, or continued context from the same document.",
        ReadCorpusPassageInput,
        read_only=True,
    )


def knowledge_base_search_tool(
    *,
    retrieve: KnowledgeRetrieval,
    evidence: EvidenceLedger,
    trace: dict[str, Any],
) -> AgentTool:
    async def execute(raw: BaseModel, runtime: ToolRuntime) -> ToolResult:
        args = raw if isinstance(raw, SearchInput) else SearchInput.model_validate(raw)
        await runtime.emit_update(ToolResult.text("", subject=args.query))
        return await _search_corpus(retrieve, args, evidence, trace, runtime)

    return knowledge_base_search_declaration().bind(execute)


def read_corpus_passage_tool(
    *,
    read_passage: PassageReader | None,
    evidence: EvidenceLedger,
    trace: dict[str, Any],
) -> AgentTool:
    async def execute(raw: BaseModel, runtime: ToolRuntime) -> ToolResult:
        args = (
            raw
            if isinstance(raw, ReadCorpusPassageInput)
            else ReadCorpusPassageInput.model_validate(raw)
        )
        subject = args.citation or args.chunk_id or f"{args.full_doc_id}#{args.chunk_order_index}"
        await runtime.emit_update(ToolResult.text("", subject=subject))
        return await _read_corpus_passage(read_passage, args, evidence, trace, runtime)

    return read_corpus_passage_declaration().bind(execute)


async def _search_corpus(
    retrieve: KnowledgeRetrieval,
    args: SearchInput,
    evidence: EvidenceLedger,
    trace: dict[str, Any],
    runtime: ToolRuntime,
) -> ToolResult:
    filters = args.filters if args.filters is not None and not args.filters.is_empty() else None
    try:
        if (
            args.workspaces is None
            and filters is None
            and args.hl_keywords is None
            and args.ll_keywords is None
        ):
            result = await retrieve(args.query)
        else:
            result = await retrieve(
                args.query,
                workspaces=args.workspaces,
                filters=filters,
                hl_keywords=args.hl_keywords or (),
                ll_keywords=args.ll_keywords or (),
            )
    except ConnectionRevokedError, TransientDependencyError:
        # Typed outcomes keep their kind: a revoked Connection ends the Run, an outage defers it.
        raise
    except ValueError as exc:
        return ToolResult.text(str(exc), is_error=True)
    except Exception as exc:
        raise RuntimeError("knowledge-base search failed") from exc
    await runtime.in_source_order()
    delta = evidence.add(corpus_evidence(result.contexts))
    await evidence.aflush_images()
    retrievals = trace.setdefault("knowledge_base_retrievals", [])
    if isinstance(retrievals, list):
        cast(list[dict[str, Any]], retrievals).append({**result.trace, "query": args.query})
    content = f"Knowledge base added {delta.new_chunks} new passages."
    if delta.dropped_rows:
        content += f" Dropped {delta.dropped_rows} unusable evidence item(s)."
    searched = _searched_workspaces(result.trace, result.contexts.get("chunks") or ())
    return ToolResult.text(
        f"{content} {searched}" if searched else content,
        # The query is already the row's bounded subject; repeating it here would put the
        # model's own words on a reader surface through a second carrier (ADR 0046).
        facts={
            "new_chunks": delta.new_chunks,
            "dropped_rows": delta.dropped_rows,
        },
    )


def _resolve_passage_target(
    args: ReadCorpusPassageInput,
    evidence: EvidenceLedger,
) -> _ResolvedPassageTarget | ToolResult:
    """Resolve citation markers or ledger chunk ids to concrete corpus coordinates."""
    chunk_id = args.chunk_id
    workspace = args.workspace
    full_doc_id = args.full_doc_id
    chunk_order_index = args.chunk_order_index

    if args.citation is not None:
        match = _CITATION_RE.match(args.citation)
        if match is None:
            return ToolResult.text(
                f"Citation {args.citation!r} must have the form '<ref>-<chunk>' such as '1-2'.",
                is_error=True,
            )
        ref_id, chunk_idx = match.group(1), int(match.group(2))
        indexer = CitationIndexer()
        indexer.build_index(evidence.passages)
        resolved_chunk_id = indexer.get_chunk_id(ref_id, chunk_idx)
        if resolved_chunk_id is None:
            return ToolResult.text(
                f"Citation [{ref_id}-{chunk_idx}] was not found in this run's evidence.",
                is_error=True,
            )
        passage = next(
            (
                item
                for item in evidence.passages
                if item.reference_id == ref_id and item.chunk_id == resolved_chunk_id
            ),
            None,
        )
        if passage is None or passage.source.request_owned:
            return ToolResult.text(
                f"Citation [{ref_id}-{chunk_idx}] is not a knowledge-base corpus passage.",
                is_error=True,
            )
        chunk_id = passage.chunk_id
        resolved_workspace = passage.provenance.workspace
        if (
            workspace is not None
            and resolved_workspace is not None
            and workspace != resolved_workspace
        ):
            return ToolResult.text(
                f"Workspace {workspace!r} does not match citation [{ref_id}-{chunk_idx}] "
                f"(workspace {resolved_workspace!r}).",
                is_error=True,
            )
        workspace = resolved_workspace or workspace
        full_doc_id = full_doc_id or passage.source.document_id
    elif chunk_id is not None and (workspace is None or full_doc_id is None):
        passage = next(
            (
                item
                for item in evidence.passages
                if item.chunk_id == chunk_id and not item.source.request_owned
            ),
            None,
        )
        if passage is not None:
            workspace = workspace or passage.provenance.workspace
            full_doc_id = full_doc_id or passage.source.document_id

    return _ResolvedPassageTarget(
        chunk_id=chunk_id,
        workspace=workspace,
        full_doc_id=full_doc_id,
        chunk_order_index=chunk_order_index,
        window=args.window,
    )


async def _read_corpus_passage(
    read_passage: PassageReader | None,
    args: ReadCorpusPassageInput,
    evidence: EvidenceLedger,
    trace: dict[str, Any],
    runtime: ToolRuntime,
) -> ToolResult:
    if read_passage is None:
        return ToolResult.text(
            "Corpus passage expansion is not configured for this run.",
            is_error=True,
        )
    # Wait for earlier batch calls to settle their passages into the ledger before resolving
    # citation markers or chunk ids against ``evidence.passages``.
    await runtime.in_source_order()
    target = _resolve_passage_target(args, evidence)
    if isinstance(target, ToolResult):
        return target
    try:
        result = await read_passage(
            chunk_id=target.chunk_id,
            workspace=target.workspace,
            full_doc_id=target.full_doc_id,
            chunk_order_index=target.chunk_order_index,
            window=target.window,
        )
    except ConnectionRevokedError, TransientDependencyError:
        raise
    except ValueError as exc:
        return ToolResult.text(str(exc), is_error=True)
    except Exception as exc:
        raise RuntimeError("corpus passage read failed") from exc
    chunks = result.contexts.get("chunks") or ()
    delta = evidence.add(corpus_evidence(result.contexts))
    await evidence.aflush_images()
    reads = trace.setdefault("corpus_passage_reads", [])
    if isinstance(reads, list):
        cast(list[dict[str, Any]], reads).append(
            {
                **result.trace,
                "chunk_id": target.chunk_id,
                "workspace": target.workspace,
                "full_doc_id": target.full_doc_id,
                "chunk_order_index": target.chunk_order_index,
                "window": target.window,
            }
        )
    if not chunks:
        return ToolResult.text(
            "No published corpus passage matched that target.",
            facts={
                "new_chunks": 0,
                "dropped_rows": delta.dropped_rows,
                "returned_chunks": 0,
            },
        )
    content = f"Read {len(chunks)} corpus passage(s) (added {delta.new_chunks} new passages)."
    if delta.dropped_rows:
        content += f" Dropped {delta.dropped_rows} unusable evidence item(s)."
    return ToolResult.text(
        content,
        facts={
            "new_chunks": delta.new_chunks,
            "dropped_rows": delta.dropped_rows,
            "returned_chunks": len(chunks),
        },
    )


def _searched_workspaces(trace: Mapping[str, Any], chunks: Sequence[Mapping[str, Any]]) -> str:
    """Each workspace the search covered and what it gave, as the retrieval trace has it.

    The tool's description names no workspace (its text is cached and pinned while
    workspaces come and go), so the scope reaches the model in the results instead,
    with the workspaces that hold nothing and the ones whose search failed.
    """
    workspaces = [str(workspace) for workspace in trace.get("workspaces") or ()]
    if not workspaces:
        return ""
    per_workspace = trace.get("per_workspace")
    if isinstance(per_workspace, Mapping):
        traces: Mapping[str, Any] = cast(Mapping[str, Any], per_workspace)
        raw_counts = trace.get("per_workspace_chunk_count")
        counts: Mapping[str, Any] = (
            cast(Mapping[str, Any], raw_counts) if isinstance(raw_counts, Mapping) else {}
        )
    else:
        traces, counts = {workspaces[0]: trace}, {workspaces[0]: len(chunks)}
    parts = [
        f"{workspace} (no published documents)"
        if isinstance(traces.get(workspace), Mapping) and traces[workspace].get("workspace_empty")
        else f"{workspace} ({counts.get(workspace, 0)} passages)"
        for workspace in workspaces
    ]
    parts.extend(
        f"{workspace} (search failed)" for workspace in trace.get("failed_workspaces") or ()
    )
    return f"Searched {', '.join(parts)}."


__all__ = [
    "KnowledgeRetrieval",
    "PassageReader",
    "ReadCorpusPassageInput",
    "SearchInput",
    "knowledge_base_search_declaration",
    "knowledge_base_search_tool",
    "read_corpus_passage_declaration",
    "read_corpus_passage_tool",
]
