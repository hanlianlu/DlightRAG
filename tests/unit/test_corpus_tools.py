# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Unit tests for upgraded corpus search and deep-reading passage expansion tools."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from dlightrag.adapters.postgres.corpus.corpus_chunks import PGCorpusChunkStore
from dlightrag.agent_modules.corpus.evidence import corpus_evidence
from dlightrag.agent_modules.corpus.module import CorpusHost, CorpusModule
from dlightrag.agent_modules.corpus.tools import (
    ReadCorpusPassageInput,
    SearchInput,
    knowledge_base_search_declaration,
    knowledge_base_search_tool,
    read_corpus_passage_declaration,
    read_corpus_passage_tool,
)
from dlightrag.engine.agent.run.contract import EVERY_REQUEST, NO_FACTS, Hosts, Shape
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.rag.retrieval.models import MetadataFilter
from dlightrag.engine.rag.retrieval.results import RetrievalResult
from tests.support.modules import run_services
from tests.support.tool_helpers import recording_tool_runtime


def test_search_input_accepts_backward_compatible_query_and_structured_parameters() -> None:
    bare = SearchInput(query="revenue growth")
    assert bare.query == "revenue growth"
    assert bare.workspaces is None
    assert bare.filters is None
    assert bare.hl_keywords is None
    assert bare.ll_keywords is None

    rich = SearchInput.model_validate(
        {
            "query": "Q4 gross margin",
            "workspaces": [" finance ", "finance", "legal"],
            "filters": {"filename": "10-K.pdf", "file_extension": ".pdf"},
            "hl_keywords": ["margin trends", "profitability"],
            "ll_keywords": ["NVDA", "Q4"],
        }
    )
    assert rich.workspaces == ("finance", "legal")
    assert rich.filters is not None
    assert rich.filters.filename == "10-K.pdf"
    assert rich.filters.file_extension == "pdf"
    assert rich.hl_keywords == ("margin trends", "profitability")
    assert rich.ll_keywords == ("NVDA", "Q4")


async def test_search_tool_forwards_structured_parameters_when_host_accepts_them() -> None:
    captured: list[dict[str, Any]] = []

    async def rich_retrieve(
        query: str,
        *,
        workspaces: tuple[str, ...] | None = None,
        filters: MetadataFilter | None = None,
        hl_keywords: tuple[str, ...] = (),
        ll_keywords: tuple[str, ...] = (),
    ) -> RetrievalResult:
        captured.append(
            {
                "query": query,
                "workspaces": workspaces,
                "filters": filters,
                "hl_keywords": hl_keywords,
                "ll_keywords": ll_keywords,
            }
        )
        return RetrievalResult(trace={"workspaces": list(workspaces or ("finance",))})

    tool = knowledge_base_search_tool(retrieve=rich_retrieve, evidence=EvidenceLedger(), trace={})
    await tool.execute(
        SearchInput(
            query="Q4 margin",
            workspaces=("finance",),
            filters=MetadataFilter(author="Analyst"),
            hl_keywords=("margins",),
            ll_keywords=("Q4",),
        ),
        recording_tool_runtime([]),
    )

    assert len(captured) == 1
    assert captured[0]["query"] == "Q4 margin"
    assert captured[0]["workspaces"] == ("finance",)
    assert captured[0]["filters"] == MetadataFilter(author="Analyst")
    assert captured[0]["hl_keywords"] == ("margins",)
    assert captured[0]["ll_keywords"] == ("Q4",)


async def test_search_tool_never_silently_drops_structured_parameters() -> None:
    seen: list[str] = []

    async def bare_retrieve(query: str) -> RetrievalResult:
        seen.append(query)
        return RetrievalResult(trace={"workspaces": ["default"]})

    tool = knowledge_base_search_tool(
        retrieve=bare_retrieve,  # type: ignore[arg-type]
        evidence=EvidenceLedger(),
        trace={},
    )
    # Query-only calls still work cleanly.
    plain = await tool.execute(SearchInput(query="hello"), recording_tool_runtime([]))
    assert not plain.is_error
    assert seen == ["hello"]

    # Passing structured parameters to a callback that does not accept them fails loudly instead
    # of silently dropping the filter/workspace constraint.
    with pytest.raises(RuntimeError, match="knowledge-base search failed"):
        await tool.execute(
            SearchInput(query="hello", workspaces=("default",), hl_keywords=("greeting",)),
            recording_tool_runtime([]),
        )


async def test_read_corpus_passage_waits_for_in_source_order_before_reading_ledger() -> None:
    from dataclasses import replace

    from tests.support.tool_helpers import tool_runtime

    ledger = EvidenceLedger()
    ordered: list[str] = []

    async def settle_earlier_search() -> None:
        ordered.append("in_source_order")
        ledger.add(
            corpus_evidence(
                {
                    "chunks": [
                        {
                            "chunk_id": "chunk-10",
                            "reference_id": "1",
                            "file_path": "/docs/report.pdf",
                            "full_doc_id": "doc-1",
                            "content": "Seed chunk",
                            "_workspace": "finance",
                        }
                    ],
                    "entities": [],
                    "relationships": [],
                }
            )
        )

    async def reader(**kwargs: Any) -> RetrievalResult:
        ordered.append(f"read:{kwargs['chunk_id']}")
        return RetrievalResult(
            contexts={
                "chunks": [
                    {
                        "chunk_id": "chunk-11",
                        "reference_id": "1",
                        "file_path": "/docs/report.pdf",
                        "full_doc_id": "doc-1",
                        "content": "Neighbor",
                        "_workspace": "finance",
                    }
                ],
                "entities": [],
                "relationships": [],
            }
        )

    tool = read_corpus_passage_tool(read_passage=reader, evidence=ledger, trace={})
    runtime = replace(
        tool_runtime(tool_name="read_corpus_passage"), _in_source_order=settle_earlier_search
    )
    result = await tool.execute(ReadCorpusPassageInput(citation="[1-1]", window=1), runtime)

    assert not result.is_error
    assert ordered == ["in_source_order", "read:chunk-10"]


async def test_corpus_module_omits_read_corpus_passage_when_unsupported() -> None:
    from dlightrag.engine.agent.run.contract import Door

    module = CorpusModule(passage_reading=False)
    admitted = await module.admit(
        Door(
            owner_id="u",
            caller=None,
            person_started=True,
            web_search=False,
            model_guidance="",
            egress="open",
        )
    )
    assert admitted.pin is not None
    declared = module.declare(admitted.pin, Shape(held=frozenset({"corpus"})))
    assert [t.declaration.name for t in declared.tools] == [
        knowledge_base_search_declaration().name
    ]

    run = run_services(hosts=Hosts.of(CorpusHost(AsyncMock())))
    bound = module.bind(admitted.pin, Shape(held=frozenset({"corpus"})), run)
    assert set(bound.tools) == {"search_knowledge_base"}


def test_read_corpus_passage_input_validation() -> None:
    with pytest.raises(ValidationError):
        ReadCorpusPassageInput()

    with pytest.raises(ValidationError):
        ReadCorpusPassageInput(full_doc_id="doc-1")

    with pytest.raises(ValidationError):
        ReadCorpusPassageInput(citation="not-a-citation")

    with pytest.raises(ValidationError):
        ReadCorpusPassageInput(chunk_id="c1", window=11)

    parsed = ReadCorpusPassageInput(citation="[1-2]", window=3)
    assert parsed.citation == "[1-2]"
    assert parsed.window == 3


async def test_read_corpus_passage_resolves_citation_from_ledger_and_admits_neighbors() -> None:
    ledger = EvidenceLedger()
    ledger.add(
        corpus_evidence(
            {
                "chunks": [
                    {
                        "chunk_id": "chunk-10",
                        "reference_id": "1",
                        "file_path": "/docs/report.pdf",
                        "full_doc_id": "doc-1",
                        "content": "Table header row",
                        "page_number": 4,
                        "_workspace": "finance",
                    }
                ],
                "entities": [],
                "relationships": [],
            }
        )
    )
    reader = AsyncMock(
        return_value=RetrievalResult(
            contexts={
                "chunks": [
                    {
                        "chunk_id": "chunk-9",
                        "reference_id": "1",
                        "file_path": "/docs/report.pdf",
                        "full_doc_id": "doc-1",
                        "content": "Preceding note",
                        "page_number": 4,
                        "_workspace": "finance",
                    },
                    {
                        "chunk_id": "chunk-10",
                        "reference_id": "1",
                        "file_path": "/docs/report.pdf",
                        "full_doc_id": "doc-1",
                        "content": "Table header row",
                        "page_number": 4,
                        "_workspace": "finance",
                    },
                    {
                        "chunk_id": "chunk-11",
                        "reference_id": "1",
                        "file_path": "/docs/report.pdf",
                        "full_doc_id": "doc-1",
                        "content": "Table totals row: $42B",
                        "page_number": 5,
                        "_workspace": "finance",
                    },
                ],
                "entities": [],
                "relationships": [],
            },
            trace={"workspace": "finance", "passage_read": True},
        )
    )
    trace: dict[str, Any] = {}
    tool = read_corpus_passage_tool(read_passage=reader, evidence=ledger, trace=trace)

    result = await tool.execute(
        ReadCorpusPassageInput(citation="[1-1]", window=1),
        recording_tool_runtime([]),
    )

    reader.assert_awaited_once_with(
        chunk_id="chunk-10",
        workspace="finance",
        full_doc_id="doc-1",
        chunk_order_index=None,
        window=1,
    )
    assert not result.is_error
    assert result.facts == {"new_chunks": 2, "dropped_rows": 0, "returned_chunks": 3}
    assert {p.chunk_id for p in ledger.passages} == {"chunk-9", "chunk-10", "chunk-11"}
    assert len(trace["corpus_passage_reads"]) == 1


async def test_search_tool_returns_error_result_on_value_error() -> None:
    async def rejecting_retrieve(query: str, **_kwargs: Any) -> RetrievalResult:
        del query
        raise ValueError("Filter 'author' conflicts with this conversation's fixed filter")

    tool = knowledge_base_search_tool(
        retrieve=rejecting_retrieve, evidence=EvidenceLedger(), trace={}
    )
    result = await tool.execute(
        SearchInput(query="revenue", filters=MetadataFilter(author="Bob")),
        recording_tool_runtime([]),
    )

    assert result.is_error is True
    assert "conflicts with this conversation's fixed filter" in result.text_content


async def test_read_corpus_passage_rejects_mismatched_workspace_for_citation() -> None:
    ledger = EvidenceLedger()
    ledger.add(
        corpus_evidence(
            {
                "chunks": [
                    {
                        "chunk_id": "chunk-10",
                        "reference_id": "1",
                        "file_path": "/docs/report.pdf",
                        "full_doc_id": "doc-1",
                        "content": "Table header row",
                        "_workspace": "finance",
                    }
                ],
                "entities": [],
                "relationships": [],
            }
        )
    )
    reader = AsyncMock(return_value=RetrievalResult())
    tool = read_corpus_passage_tool(read_passage=reader, evidence=ledger, trace={})

    mismatched = await tool.execute(
        ReadCorpusPassageInput(citation="[1-1]", workspace="legal", window=1),
        recording_tool_runtime([]),
    )
    assert mismatched.is_error is True
    assert "does not match citation [1-1]" in mismatched.text_content
    reader.assert_not_awaited()

    matched = await tool.execute(
        ReadCorpusPassageInput(citation="[1-1]", workspace="finance", window=1),
        recording_tool_runtime([]),
    )
    assert matched.is_error is False
    reader.assert_awaited_once_with(
        chunk_id="chunk-10",
        workspace="finance",
        full_doc_id="doc-1",
        chunk_order_index=None,
        window=1,
    )


def test_intersect_metadata_filters_preserves_and_tightens_default_constraints() -> None:
    from datetime import datetime

    from dlightrag.application.answer.execution.assembly import _intersect_metadata_filters

    fixed = MetadataFilter(
        author="Alice",
        creation_date_from=datetime(2023, 1, 1),
        creation_date_to=datetime(2025, 12, 31),
        custom={"tenant": "acme"},
    )
    # Orthogonal tool filters merge without dropping any fixed field.
    narrowed = _intersect_metadata_filters(
        fixed,
        MetadataFilter(
            file_extension="pdf",
            creation_date_from=datetime(2020, 1, 1),  # attempt to relax lower bound
            creation_date_to=datetime(2024, 6, 30),  # valid tightening of upper bound
            custom={"region": "eu"},
        ),
    )
    assert narrowed is not None
    assert narrowed.author == "Alice"
    assert narrowed.file_extension == "pdf"
    assert narrowed.creation_date_from == datetime(2023, 1, 1)
    assert narrowed.creation_date_to == datetime(2024, 6, 30)
    assert narrowed.custom == {"tenant": "acme", "region": "eu"}

    # Equivalent case-folded value succeeds.
    same = _intersect_metadata_filters(
        fixed, MetadataFilter(author="  alice ", custom={"tenant": "ACME"})
    )
    assert same is not None and same.author == "Alice"

    # Conflicting scalar, custom key, or disjoint date range raises ValueError.
    with pytest.raises(ValueError, match="author"):
        _intersect_metadata_filters(fixed, MetadataFilter(author="Bob"))
    with pytest.raises(ValueError, match="tenant"):
        _intersect_metadata_filters(fixed, MetadataFilter(custom={"tenant": "other"}))
    with pytest.raises(ValueError, match="creation_date"):
        _intersect_metadata_filters(fixed, MetadataFilter(creation_date_from=datetime(2026, 1, 1)))


async def test_read_corpus_passage_supports_doc_and_chunk_order_index() -> None:
    reader = AsyncMock(
        return_value=RetrievalResult(
            contexts={
                "chunks": [
                    {
                        "chunk_id": "chunk-5",
                        "reference_id": "1",
                        "file_path": "/docs/filing.pdf",
                        "full_doc_id": "doc-7",
                        "content": "Footnote 12",
                        "_workspace": "legal",
                    }
                ],
                "entities": [],
                "relationships": [],
            }
        )
    )
    tool = read_corpus_passage_tool(read_passage=reader, evidence=EvidenceLedger(), trace={})

    result = await tool.execute(
        ReadCorpusPassageInput(
            workspace="legal",
            full_doc_id="doc-7",
            chunk_order_index=5,
            window=2,
        ),
        recording_tool_runtime([]),
    )

    assert not result.is_error
    reader.assert_awaited_once_with(
        chunk_id=None,
        workspace="legal",
        full_doc_id="doc-7",
        chunk_order_index=5,
        window=2,
    )


async def test_corpus_module_declares_and_binds_both_tools_every_request() -> None:
    module = CorpusModule()
    declared = module.declare(NO_FACTS, Shape(held=frozenset({"corpus"})))

    assert [(t.declaration.name, t.group) for t in declared.tools] == [
        (knowledge_base_search_declaration().name, EVERY_REQUEST),
        (read_corpus_passage_declaration().name, EVERY_REQUEST),
    ]

    # Even a host constructed without read_passage binds both tools cleanly.
    run = run_services(hosts=Hosts.of(CorpusHost(AsyncMock())))
    bound = module.bind(NO_FACTS, Shape(held=frozenset({"corpus"})), run)
    assert set(bound.tools) == {"search_knowledge_base", "read_corpus_passage"}
    unconfigured = await bound.tools["read_corpus_passage"]().execute(
        ReadCorpusPassageInput(chunk_id="c1"),
        recording_tool_runtime([]),
    )
    assert unconfigured.is_error


async def test_pg_corpus_chunk_store_read_chunk_window_enforces_visibility() -> None:
    queries: list[tuple[str, tuple[Any, ...]]] = []
    conn = AsyncMock()

    async def fetchrow(sql: str, *args: Any) -> dict[str, Any]:
        queries.append((sql, args))
        return {
            "id": "c-5",
            "tokens": 100,
            "content": "center",
            "chunk_order_index": 5,
            "full_doc_id": "doc-1",
            "file_path": "/a.pdf",
            "llm_cache_list": "[]",
            "heading": "{}",
            "sidecar": "{}",
            "create_time": 10,
            "update_time": 10,
        }

    async def fetch(sql: str, *args: Any) -> list[dict[str, Any]]:
        queries.append((sql, args))
        return [
            {
                "id": f"c-{idx}",
                "tokens": 100,
                "content": f"body-{idx}",
                "chunk_order_index": idx,
                "full_doc_id": "doc-1",
                "file_path": "/a.pdf",
                "llm_cache_list": "[]",
                "heading": "{}",
                "sidecar": "{}",
                "create_time": 10,
                "update_time": 10,
            }
            for idx in (3, 4, 5, 6, 7)
        ]

    conn.fetchrow.side_effect = fetchrow
    conn.fetch.side_effect = fetch

    async def run_with_retry(op: Any, **_kwargs: Any) -> Any:
        return await op(conn)

    lightrag = SimpleNamespace(
        text_chunks=SimpleNamespace(
            db=SimpleNamespace(_run_with_retry=run_with_retry),
            workspace="finance",
        )
    )
    store = PGCorpusChunkStore(lightrag)

    rows = await store.read_chunk_window(chunk_id="c-5", window=2)

    assert [row["id"] for row in rows] == ["c-3", "c-4", "c-5", "c-6", "c-7"]
    assert len(queries) == 2
    # Both anchor lookup and window read enforce ADR 0008 fail-closed visibility.
    assert "_dlightrag_finalization_complete" in queries[0][0]
    assert "_dlightrag_finalization_complete" in queries[1][0]
    assert queries[1][1] == ("finance", "doc-1", 3, 7)


async def test_workspace_rag_aread_passage_hydrates_enriches_and_tags_workspace() -> None:
    from unittest.mock import MagicMock

    from dlightrag.engine.rag.workspace.workspace_rag import WorkspaceRag

    rag = WorkspaceRag.__new__(WorkspaceRag)
    rag._initialized = True
    rag.workspace_id = "finance"
    rag._metadata_index = AsyncMock()
    rag._metadata_index.has_visible_documents.return_value = True
    rag._metadata_index.get_many.return_value = {
        "doc-1": {
            "filename": "annual.pdf",
            "title": "Annual Report",
            "source_uri": "local://finance/annual.pdf",
        }
    }
    rag._lightrag_stores = MagicMock()
    rag._lightrag_stores.read_chunk_window = AsyncMock(
        return_value=[
            {
                "id": "c-1",
                "content": "Section 1",
                "file_path": "/docs/annual.pdf",
                "full_doc_id": "doc-1",
                "chunk_order_index": 1,
                "sidecar": {"page_number": 3},
            },
            {
                "id": "c-2",
                "content": "Section 2",
                "file_path": "/docs/annual.pdf",
                "full_doc_id": "doc-1",
                "chunk_order_index": 2,
                "sidecar": {"page_number": 4},
            },
        ]
    )
    rag._lightrag_stores.get_text_chunks = AsyncMock(return_value=[None, None])
    rag._lightrag_stores.get_full_docs = AsyncMock(return_value=[None])

    result = await rag.aread_passage(chunk_id="c-1", window=1)

    chunks = result.contexts["chunks"]
    assert [c["chunk_id"] for c in chunks] == ["c-1", "c-2"]
    assert [c["page_number"] for c in chunks] == [3, 4]
    assert all(c["_workspace"] == "finance" for c in chunks)
    assert all(c["metadata"]["title"] == "Annual Report" for c in chunks)
    assert chunks[0]["reference_id"] == chunks[1]["reference_id"] == "1"
    assert result.trace["passage_read"] is True
    assert result.trace["returned_chunk_count"] == 2
