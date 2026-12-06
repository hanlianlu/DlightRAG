# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The knowledge-base search tool, and where its evidence lands.

The tool answers one narrow question per call and returns only how much new
evidence arrived; the passages themselves land in the run's ledger, and the
Runtime then freezes that run's newly admitted evidence into the Tool result the
model reads back, so a passage reaches the model once, where it arrived.
"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from dlightrag.agent_modules.corpus.evidence import corpus_evidence
from dlightrag.engine.agent.tools.contracts import (
    AgentTool,
    ToolDeclaration,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.ai.bindings import ConnectionRevokedError
from dlightrag.engine.dependencies import TransientDependencyError
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.rag.retrieval.results import (
    RetrievalResult,
)

KnowledgeRetrieval = Callable[[str], Awaitable[RetrievalResult]]


class SearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(
        min_length=1,
        description=(
            "One concrete unresolved question or fact to search for, in natural "
            "language. Search one angle per call rather than combining several."
        ),
    )


def knowledge_base_search_declaration() -> ToolDeclaration:
    # Mechanics only. Workspaces are created at runtime and each request selects its
    # own, while a tool definition is provider prefix-cache input the Run pins at
    # acceptance, so no workspace name or content claim belongs in this text.
    return ToolDeclaration(
        "search_knowledge_base",
        "Search the knowledge-base workspaces selected for this conversation. Each "
        "passage it returns names the document it came from.",
        SearchInput,
        read_only=True,
    )


def knowledge_base_search_tool(
    *,
    retrieve: KnowledgeRetrieval,
    evidence: EvidenceLedger,
    trace: dict[str, Any],
) -> AgentTool:
    async def execute(raw: BaseModel, runtime: ToolRuntime) -> ToolResult:
        args = SearchInput.model_validate(raw)
        await runtime.emit_update(ToolResult.text("", subject=args.query))
        return await _search_corpus(retrieve, args.query, evidence, trace, runtime)

    return knowledge_base_search_declaration().bind(execute)


async def _search_corpus(
    retrieve: KnowledgeRetrieval,
    query: str,
    evidence: EvidenceLedger,
    trace: dict[str, Any],
    runtime: ToolRuntime,
) -> ToolResult:
    try:
        result = await retrieve(query)
    except ConnectionRevokedError, TransientDependencyError:
        # Typed outcomes keep their kind: a revoked Connection ends the Run, an outage defers it.
        raise
    except Exception as exc:
        raise RuntimeError("knowledge-base search failed") from exc
    await runtime.in_source_order()
    delta = evidence.add(corpus_evidence(result.contexts))
    await evidence.aflush_images()
    retrievals = trace.setdefault("knowledge_base_retrievals", [])
    if isinstance(retrievals, list):
        retrievals.append({**result.trace, "query": query})
    content = f"Knowledge base added {delta.new_chunks} new passages."
    if delta.dropped_rows:
        content += f" Dropped {delta.dropped_rows} unusable evidence item(s)."
    searched = _searched_workspaces(result.trace, result.contexts.get("chunks") or ())
    return ToolResult.text(
        f"{content} {searched}" if searched else content,
        # The query is already the row's bounded subject; repeating it here would put the
        # model's own words on a reader surface through a second carrier (ADR 0061).
        facts={
            "new_chunks": delta.new_chunks,
            "dropped_rows": delta.dropped_rows,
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
        traces: Mapping[str, Any] = per_workspace
        counts = trace.get("per_workspace_chunk_count") or {}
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
    "SearchInput",
    "knowledge_base_search_declaration",
    "knowledge_base_search_tool",
]
