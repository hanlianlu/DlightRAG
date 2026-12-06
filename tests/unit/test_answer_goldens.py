# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Golden records of whole Answers, driven at the executor layer (ADR 0124, step 0).

Each case drives real Runs through ``AnswerExecutor`` on a scripted provider and records every
model request, the retrieval calls, what the client saw and the canonical Answer result. A fresh
run must equal the checked-in record exactly: a refactor under the executor that changes a byte
sent to a provider, or a field of the public result, fails here and names where.

Retrieval is a fixed ``RetrievalResult`` at the ``engine.rag`` boundary, so what the planner and
extract models of retrieval would send is not recorded; the arguments retrieval was called with
are. Re-record a case, once the change is decided to be intended, with
``DLIGHTRAG_UPDATE_GOLDENS=1 uv run pytest tests/unit/test_answer_goldens.py``. All data is
synthetic.
"""

from __future__ import annotations

import json
import re
import struct
import zlib
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from dlightrag.agent_modules.connections.tools import MCP_READ_RESOURCE
from dlightrag.application.retrieval._answer_projection import project_answer_retrieval
from dlightrag.application.retrieval.execution import canonical_retrieval_result
from dlightrag.application.retrieval.service import (
    RetrievalService,
    RetrievalSettings,
    RetrieveProjection,
    retrieval_response_payload,
)
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.messages import AssistantTurn, ToolCall
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.rag.retrieval.results import RetrievalResult
from dlightrag.engine.web_sources.contracts import (
    WebExtractResult,
    WebSearchHit,
    WebSearchRequest,
    WebSearchResult,
)
from tests.support.answer_driver import (
    ANSWER_PROFILE,
    CONNECTION_TOOL,
    ROOMY_PROFILE,
    WORKSPACE,
    Script,
    ScriptedRetrieval,
    WorkerLost,
    answer_world,
    golden_document,
    remembered,
)
from tests.support.model_connections import StaticRerankers, static_source
from tests.support.model_provider import ProviderRequest

GOLDENS = Path(__file__).resolve().parent.parent / "fixtures" / "answer_goldens"
QUESTION = "How many vessel calls did the harbor log in the first quarter?"
#: A 1x1 PNG, the figure of the harbor ledger's second chunk.
_PNG_1X1 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)


def _png(width: int, height: int) -> bytes:
    """A valid grey PNG, for a case that attaches a picture the Run really opens."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    rows = b"".join(b"\x00" + b"\x80" * width for _ in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


#: A continuation summary in the schema the summarizer is asked for.
SUMMARY = (
    "## Goal\nCount the first-quarter vessel calls.\n\n## Constraints & Preferences\n- (none)\n\n"
    "## Progress\n### Done\n- [x] Searched the January ledger.\n### In Progress\n"
    "- [ ] Search February.\n### Blocked\n- (none)\n\n## Key Decisions\n"
    "- **Search by month**: the ledger is kept monthly.\n\n## Next Steps\n"
    "1. Search February, then answer.\n\n## Critical Context\n- (none)"
)


def _chunk(
    chunk_id: str, reference: str, doc: str, name: str, content: str, page: int, **extra: Any
) -> dict[str, Any]:
    """One chunk row as retrieval returns it, from a document of the ``docs`` workspace."""
    return {
        "chunk_id": chunk_id,
        "reference_id": reference,
        "full_doc_id": doc,
        "file_path": f"/corpus/{name}",
        "content": content,
        "page_number": page,
        "_workspace": WORKSPACE,
        "metadata": {
            "source_uri": f"local://{WORKSPACE}/{name}",
            "source_download_locator": f"/corpus/{name}",
            "title": name.rsplit(".", 1)[0].replace("_", " ").title(),
        },
        **extra,
    }


def harbor_retrieval() -> RetrievalResult:
    """What retrieval returns for the harbor question: two documents, a figure, and graph rows."""
    return RetrievalResult(
        contexts={
            "chunks": [
                _chunk(
                    "chunk-ledger-1",
                    "1",
                    "doc-ledger",
                    "harbor_ledger.pdf",
                    "The harbor authority logged 412 vessel calls in the first quarter.",
                    3,
                    relevance_score=0.91,
                ),
                _chunk(
                    "chunk-ledger-2",
                    "1",
                    "doc-ledger",
                    "harbor_ledger.pdf",
                    "Figure 2 charts vessel calls by month, peaking in March.",
                    4,
                    image_data=_PNG_1X1,
                    image_mime_type="image/png",
                    relevance_score=0.83,
                ),
                _chunk(
                    "chunk-survey-1",
                    "2",
                    "doc-survey",
                    "dredging_survey.docx",
                    "Dredging of the north channel finished in February.",
                    1,
                    relevance_score=0.77,
                ),
            ],
            "entities": [
                {
                    "entity_name": "Harbor Authority",
                    "entity_type": "organization",
                    "description": "Operates the port and keeps the vessel-call ledger.",
                    "source_id": "chunk-ledger-1",
                    "file_path": "/corpus/harbor_ledger.pdf",
                    "_workspace": WORKSPACE,
                }
            ],
            "relationships": [
                {
                    "src_id": "Harbor Authority",
                    "tgt_id": "North Channel",
                    "description": "Commissioned the dredging of the channel.",
                    "keywords": "dredging, channel",
                    "weight": 1.0,
                    "source_id": "chunk-survey-1",
                    "file_path": "/corpus/dredging_survey.docx",
                    "_workspace": WORKSPACE,
                }
            ],
        },
        trace={"retrieval_mode": "mix", "chunk_candidates": 9},
    )


def calls(*requests: ToolCall) -> AssistantTurn:
    """A model turn that asks for tools."""
    return AssistantTurn(
        text="",
        tool_calls=requests,
        stop_reason="tool_use",
        usage_details={"input_tokens": 120, "output_tokens": 15},
    )


def says(text: str) -> AssistantTurn:
    """A model turn that ends the Run with its answer."""
    return AssistantTurn(
        text=text,
        tool_calls=(),
        stop_reason="stop",
        usage_details={"input_tokens": 180, "output_tokens": 40},
    )


type Case = Callable[[pytest.MonkeyPatch, Path], Awaitable[dict[str, Any]]]


async def fast_with_evidence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Fast, retrieval returning text chunks (one with an image), entities and relationships; the
    answer cites two real markers and one no excerpt carries."""
    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="fast",
        retrieval=ScriptedRetrieval(harbor_retrieval()),
        script=[
            "The harbor logged 412 vessel calls in the first quarter [1-1], "
            "peaking in March [1-2]. Dredging ended in February [9-9]."
        ],
        max_images=2,
    )
    await world.run(QUESTION, run_id="run-1")
    return world.golden("fast_with_evidence", fast_with_evidence.__doc__ or "")


async def fast_no_evidence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Fast, retrieval returning nothing: the answer is general knowledge and carries the notice."""
    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="fast",
        retrieval=ScriptedRetrieval(RetrievalResult()),
        script=["Dredging usually runs in winter, when traffic is lightest."],
    )
    await world.run("When does channel dredging usually happen?", run_id="run-1")
    return world.golden("fast_no_evidence", fast_no_evidence.__doc__ or "")


async def fast_with_compaction(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Fast, four earlier turns whose history no longer fits the window this Run is accepted
    under, so it compacts before retrieval and answers from the summary and the retained tail.
    The first attempt at compaction keeps too much to shorten anything and is retried with a
    shorter tail. The earlier turns were accepted under a roomier model and are not recorded."""
    notes = " ".join(
        f"Note {n}: the harbor ledger entry for berth {n} was reconciled." for n in range(1, 170)
    )
    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="fast",
        retrieval=ScriptedRetrieval(harbor_retrieval()),
        script=[
            *[notes] * 4,
            "## Goal\nKeep the berth reconciliation notes.\n\n## Progress\nThe first note was read.",
            "The ledger shows 412 vessel calls [1-1].",
        ],
        profile=ROOMY_PROFILE,
    )
    for turn in range(1, 5):
        await world.run(
            f"Read out the berth notes, part {turn}.", run_id=f"run-{turn}", record=False
        )
    world.profile = ANSWER_PROFILE
    await world.run("How many vessel calls did the harbor log?", run_id="run-5")
    return world.golden("fast_with_compaction", fast_with_compaction.__doc__ or "")


async def research_corpus_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Research, one knowledge-base search and then the answer."""
    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="research",
        retrieval=ScriptedRetrieval(harbor_retrieval()),
        script=[
            calls(ToolCall("call-1", "search_knowledge_base", {"query": "vessel calls Q1"})),
            says("The harbor logged 412 vessel calls in the first quarter [1-1]."),
        ],
    )
    await world.run(QUESTION, run_id="run-1")
    return world.golden("research_corpus_only", research_corpus_only.__doc__ or "")


class _TideSearch:
    """A public web search provider that knows one page."""

    async def search(self, request: WebSearchRequest) -> WebSearchResult:
        hit = WebSearchHit(
            url="https://tides.example.org/north-channel",
            title="North Channel tide tables",
            text="Spring tides in the north channel reach 4.2 metres in March.",
            published_date="2026-02-10",
        )
        return WebSearchResult(hits=(hit,), provider="exa", cost_dollars=0.005)

    async def extract(self, url: str) -> WebExtractResult:
        raise NotImplementedError

    async def aclose(self) -> None:
        return None


async def research_web(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Research, one web search against a stub provider and then the answer."""
    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="research",
        retrieval=ScriptedRetrieval(),
        web_search={"exa": lambda _key: _TideSearch()},
        script=[
            calls(ToolCall("call-1", "search_web", {"query": "north channel spring tide march"})),
            says("Spring tides in the north channel reach 4.2 metres in March [1-1]."),
        ],
    )
    await world.run("How high are spring tides in the north channel?", run_id="run-1")
    return world.golden("research_web", research_web.__doc__ or "")


async def research_resources(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Research, an attachment read through ``read_resource`` by the handle the request printed."""

    def read_the_memo(request: ProviderRequest) -> AssistantTurn:
        (handle,) = set(re.findall(r"\[resource: (res-[0-9a-f]+)\]", json.dumps(request.messages)))
        return calls(ToolCall("call-1", "read_resource", {"resource_id": handle}))

    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="research",
        retrieval=ScriptedRetrieval(),
        script=[read_the_memo, says("The memo says berth 7 reopens on 3 April [1-1].")],
    )
    memo = world.attach(
        "berth_memo.txt", "text/plain", b"Berth 7 reopens on 3 April after the quay repair.\n"
    )
    await world.run(
        "What does the attached memo say about berth 7?", run_id="run-1", attachments=[memo]
    )
    return world.golden("research_resources", research_resources.__doc__ or "")


async def research_child(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Research, one Child Session spawned to search the knowledge base, waited for, and its
    evidence merged into the parent's answer. Requests are recorded per agent: the parent's and
    the Child's run concurrently, so only the order within each is fixed."""

    def wait_for_the_child(request: ProviderRequest) -> AssistantTurn:
        child = set(re.findall(r"Child ([0-9a-f-]{36}) \[running\]", json.dumps(request.messages)))
        return calls(ToolCall("call-2", "wait_subagent", {"child_session_id": child.pop()}))

    objective = "Find how many vessel calls the harbor logged in the first quarter."
    spawn = calls(
        ToolCall(
            "call-1",
            "spawn_agent",
            {
                "children": [
                    {
                        "objective": objective,
                        "context": "isolated",
                        "tools": ["search_knowledge_base"],
                    }
                ]
            },
        )
    )
    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="research",
        retrieval=ScriptedRetrieval(harbor_retrieval()),
        script=Script(
            {
                "parent": [
                    spawn,
                    wait_for_the_child,
                    says("The harbor logged 412 vessel calls in the first quarter [1-1]."),
                ],
                "child": [
                    calls(ToolCall("call-c1", "search_knowledge_base", {"query": "vessel calls"})),
                    says("The ledger records 412 vessel calls in the first quarter [1-1]."),
                ],
            },
            route=lambda request: (
                "parent" if any(tool.name == "spawn_agent" for tool in request.tools) else "child"
            ),
        ),
    )
    await world.run(QUESTION, run_id="run-1")
    return world.golden("research_child", research_child.__doc__ or "")


async def research_compaction(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Research under a window that puts the compaction trigger at 14,000 tokens: two searches
    each return about 3,500 tokens of passages, so the Run compacts before its third request.
    The retained tail is first asked to keep both exchanges, then fewer, so the summarizer is
    called until the summary covers the first one; the answer rests on that summary and the
    second exchange."""

    def ledger(month: str, first_berth: int) -> RetrievalResult:
        lines = (
            f"Berth {n} logged one vessel call in {month}."
            for n in range(first_berth, first_berth + 330)
        )
        text = " ".join(lines)
        chunk = _chunk(f"chunk-{month.lower()}", "1", "doc-ledger", "harbor_ledger.pdf", text, 3)
        return RetrievalResult(contexts={"chunks": [chunk], "entities": [], "relationships": []})

    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="research",
        profile=replace(ANSWER_PROFILE, context_window_tokens=62_192),
        retrieval=ScriptedRetrieval(ledger("January", 1), ledger("February", 331)),
        script=[
            calls(ToolCall("call-1", "search_knowledge_base", {"query": "January vessel calls"})),
            calls(ToolCall("call-2", "search_knowledge_base", {"query": "February vessel calls"})),
            *[SUMMARY] * 3,
            says("The harbor logged 412 vessel calls in the first quarter [1-1]."),
        ],
    )
    await world.run(QUESTION, run_id="run-1")
    return world.golden("research_compaction", research_compaction.__doc__ or "")


async def retrieve(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """The ``/retrieve`` projection of the harbor retrieval result, as it is stored and then read
    back for a reader who may open every workspace, one who may open none, and one who is given
    no download links."""
    service = RetrievalService(
        pool=Mock(),
        planners=Mock(),
        schema_lookup=AsyncMock(),
        image_preparer=AsyncMock(),
        projector=project_answer_retrieval,
        settings=RetrievalSettings(
            default_top_k=10, default_chunk_top_k=20, timeout_seconds=30.0, query_image_limit=0
        ),
        telemetry=NOOP_TELEMETRY,
        bindings=static_source(),
        model_profile_for_role=lambda _bindings, _role: ModelProfile(context_window_tokens=200_000),
        rerankers=StaticRerankers(),
    )
    stored = canonical_retrieval_result(harbor_retrieval())
    readers = {
        "everything": RetrieveProjection(
            downloadable_workspaces=None, visual_workspaces=None, include_download_links=True
        ),
        "no_workspace": RetrieveProjection(
            downloadable_workspaces=frozenset(),
            visual_workspaces=frozenset(),
            include_download_links=True,
        ),
        "no_links": RetrieveProjection(downloadable_workspaces=None, visual_workspaces=None),
    }
    return golden_document(
        "retrieve",
        retrieve.__doc__ or "",
        stored=stored,
        responses={
            name: retrieval_response_payload(service.project_stored(stored, projection))
            for name, projection in readers.items()
        },
    )


async def fast_crash_recovery(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Fast, the worker lost right after retrieval returned and before the generation request,
    so the turn it reserved stays reserved. The Run is claimed again at the next fencing epoch,
    retrieves again and sends its one request."""

    def lose_the_worker(call: int) -> None:
        if call == 1:
            world.lose_worker()
            raise WorkerLost

    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="fast",
        retrieval=ScriptedRetrieval(harbor_retrieval(), after_call=lose_the_worker),
        script=["The harbor logged 412 vessel calls in the first quarter [1-1]."],
        max_images=2,
    )
    lost = await world.run(QUESTION, run_id="run-1", fails=True)
    assert lost.requests == {}, "the worker was lost before its generation request"
    await world.run(QUESTION, run_id="run-1", recovered=True)
    return world.golden("fast_crash_recovery", fast_crash_recovery.__doc__ or "")


async def research_child_restored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> dict[str, Any]:
    """Research, a Child Session that searches the knowledge base (one passage is a figure) and
    whose evidence is merged into the parent's. The parent then searches again and the worker is
    lost while that retrieval returns. The Run is claimed again at the next fencing epoch and its
    Evidence ledger is restored from the last durable snapshot (the merged rows, whose pictures
    are not durable). The search is not replayed, since its outcome is unknown; the Child's
    completion reaches the parent as one more turn, and the answer cites the restored rows."""

    def wait_for_the_child(request: ProviderRequest) -> AssistantTurn:
        child = set(re.findall(r"Child ([0-9a-f-]{36}) \[running\]", json.dumps(request.messages)))
        return calls(ToolCall("call-2", "wait_subagent", {"child_session_id": child.pop()}))

    def lose_the_worker(call: int) -> None:
        if call == 2:
            world.lose_worker()

    objective = "Find how many vessel calls the harbor logged in the first quarter."
    spawn = calls(
        ToolCall(
            "call-1",
            "spawn_agent",
            {
                "children": [
                    {
                        "objective": objective,
                        "context": "isolated",
                        "tools": ["search_knowledge_base"],
                    }
                ]
            },
        )
    )
    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="research",
        retrieval=ScriptedRetrieval(harbor_retrieval(), after_call=lose_the_worker),
        script=Script(
            {
                "parent": [
                    spawn,
                    wait_for_the_child,
                    calls(
                        ToolCall("call-3", "search_knowledge_base", {"query": "vessel calls again"})
                    ),
                    says(
                        "The search did not report back; the Child's ledger entry says 412 [1-1]."
                    ),
                    says("The harbor logged 412 vessel calls in the first quarter [1-1]."),
                ],
                "child": [
                    calls(ToolCall("call-c1", "search_knowledge_base", {"query": "vessel calls"})),
                    says("The ledger records 412 vessel calls in the first quarter [1-1]."),
                ],
            },
            route=lambda request: (
                "parent" if any(tool.name == "spawn_agent" for tool in request.tools) else "child"
            ),
        ),
    )
    await world.run(QUESTION, run_id="run-1", fails=True)
    await world.run(QUESTION, run_id="run-1", recovered=True)
    return world.golden("research_child_restored", research_child_restored.__doc__ or "")


async def research_web_and_view(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Research, a web search and a ``view`` of an attached figure in one turn, then the answer
    cites the page and the viewed picture."""

    def search_and_view(request: ProviderRequest) -> AssistantTurn:
        (handle,) = set(re.findall(r"\[resource: (res-[0-9a-f]+)\]", json.dumps(request.messages)))
        return calls(
            ToolCall("call-1", "search_web", {"query": "north channel spring tide march"}),
            ToolCall("call-2", "view", {"resource_id": handle}),
        )

    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="research",
        retrieval=ScriptedRetrieval(),
        web_search={"exa": lambda _key: _TideSearch()},
        script=[
            search_and_view,
            says(
                "Spring tides in the north channel reach 4.2 metres in March [1-1]; "
                "the attached figure shows the tide gauge [2-1]."
            ),
        ],
        profile=replace(ANSWER_PROFILE, supports_images=True),
        max_images=2,
    )
    figure = world.attach("tide_gauge.png", "image/png", _png(64, 48))
    await world.run(
        "How high are spring tides in the north channel, and what does the attached figure show?",
        run_id="run-1",
        attachments=[figure],
    )
    return world.golden("research_web_and_view", research_web_and_view.__doc__ or "")


async def fast_with_memory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Fast, the owner's memory on and one fact recalled: the request carries the block last,
    after the question, and the Session keeps the question and the answer alone."""
    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="fast",
        retrieval=ScriptedRetrieval(harbor_retrieval()),
        script=["The harbor logged 412 vessel calls in the first quarter [1-1]."],
        recalled=[remembered("The owner wants every figure stated in a short sentence.")],
    )
    await world.run(QUESTION, run_id="run-1", observe_session=True)
    return world.golden("fast_with_memory", fast_with_memory.__doc__ or "")


async def fast_with_current_image(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> dict[str, Any]:
    """Fast, a picture attached to the question: it is budgeted with the retrieved figure, sent
    ahead of the evidence, and retrieval is told one picture came with the question."""
    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="fast",
        retrieval=ScriptedRetrieval(harbor_retrieval()),
        script=["The attached gauge matches the March peak [1-2]."],
        profile=replace(ANSWER_PROFILE, supports_images=True),
        max_images=2,
    )
    figure = world.attach("tide_gauge.png", "image/png", _png(64, 48))
    await world.run(
        "Does the attached gauge match the harbor ledger's March figure?",
        run_id="run-1",
        attachments=[figure],
    )
    return world.golden("fast_with_current_image", fast_with_current_image.__doc__ or "")


async def fast_followup_history(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """A Research turn that searched and answered, then a Fast turn in the same Session: Fast's
    request and its retrieval plan carry the conversation alone, the earlier search left out."""
    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="research",
        retrieval=ScriptedRetrieval(harbor_retrieval()),
        script=[
            calls(ToolCall("call-1", "search_knowledge_base", {"query": "vessel calls Q1"})),
            says("The harbor logged 412 vessel calls in the first quarter [1-1]."),
            "March was the peak month [1-2].",
        ],
    )
    await world.run(QUESTION, run_id="run-1", record=False)
    await world.run("Which month was the peak?", run_id="run-2", mode="fast")
    return world.golden("fast_followup_history", fast_followup_history.__doc__ or "")


def _provider_drops(_request: ProviderRequest) -> str:
    raise RuntimeError("the provider connection dropped")


async def fast_failed_turn_history(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> dict[str, Any]:
    """Fast, the provider fails the first turn. The question stays on the Lane; the next turn
    continues it, so it is in that turn's history, and the one after no longer carries it."""
    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="fast",
        retrieval=ScriptedRetrieval(harbor_retrieval()),
        script=[
            _provider_drops,
            "The harbor logged 412 vessel calls in the first quarter [1-1].",
            "March was the peak month [1-2].",
        ],
    )
    await world.run(QUESTION, run_id="run-1", fails=True, observe_session=True)
    await world.run(QUESTION, run_id="run-2")
    await world.run("Which month was the peak?", run_id="run-3", observe_session=True)
    return world.golden("fast_failed_turn_history", fast_failed_turn_history.__doc__ or "")


async def fast_retrieval_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Fast, retrieval raises on the first attempt: the Run fails with the public kind it fails
    with, the Session is not faulted and its Lane is free, and the next Run answers."""

    def backend_down(call: int) -> None:
        if call == 1:
            raise RuntimeError("the retrieval backend is down")

    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="fast",
        retrieval=ScriptedRetrieval(harbor_retrieval(), after_call=backend_down),
        script=["The harbor logged 412 vessel calls in the first quarter [1-1]."],
    )
    await world.run(QUESTION, run_id="run-1", fails=True, observe_session=True)
    await world.run(QUESTION, run_id="run-2", observe_session=True)
    return world.golden("fast_retrieval_raises", fast_retrieval_raises.__doc__ or "")


async def fast_crash_after_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> dict[str, Any]:
    """Fast, the worker lost while its model call was in flight, after its request was
    committed. The Run is claimed again at the next fencing epoch: retrieval is not asked
    again, the very same request is sent, and the answer is finalized against the evidence that
    request was built from, the figure it was shown and its address included."""

    def lose_the_worker(_request: ProviderRequest) -> str:
        world.lose_worker()
        raise WorkerLost

    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="fast",
        retrieval=ScriptedRetrieval(harbor_retrieval()),
        script=[
            lose_the_worker,
            "The harbor logged 412 vessel calls in the first quarter [1-1], "
            "peaking in March [1-2]. Dredging ended in February [9-9].",
        ],
        max_images=2,
    )
    lost = await world.run(QUESTION, run_id="run-1", fails=True)
    resumed = await world.run(QUESTION, run_id="run-1", recovered=True)
    assert lost.outcome == "lease_lost" and len(lost.retrieval_calls) == 1
    assert resumed.retrieval_calls == [], "the request was committed: nothing is retrieved again"
    assert resumed.requests == lost.requests, "the very request that was committed is sent again"
    return world.golden("fast_crash_after_commit", fast_crash_after_commit.__doc__ or "")


async def fast_compaction_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Fast, four earlier turns whose history no longer fits, and the model that would summarize
    them drops every attempt. The Run fails with the compaction kind and nothing is retrieved or
    answered; the Session is not faulted, no compaction was recorded, and its Lane is free."""
    notes = " ".join(
        f"Note {n}: the harbor ledger entry for berth {n} was reconciled." for n in range(1, 170)
    )
    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="fast",
        retrieval=ScriptedRetrieval(harbor_retrieval()),
        script=[*[notes] * 4, _provider_drops, _provider_drops],
        profile=ROOMY_PROFILE,
    )
    for turn in range(1, 5):
        await world.run(
            f"Read out the berth notes, part {turn}.", run_id=f"run-{turn}", record=False
        )
    world.profile = ANSWER_PROFILE
    await world.run(
        "How many vessel calls did the harbor log?",
        run_id="run-5",
        fails=True,
        observe_session=True,
    )
    return world.golden("fast_compaction_fails", fast_compaction_fails.__doc__ or "")


def _provider_overflows(_request: ProviderRequest) -> str:
    raise RuntimeError("prompt is too long: 250000 tokens > 200000 maximum")


async def fast_overflow_compacts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Fast, the model refuses a request its own estimate said fit: the history is compacted
    and the question is asked again. Nothing was retrieved before the refusal that is kept, so
    retrieval runs again; the answer says it is general knowledge, and the client is told to
    discard what it was shown of the refused attempt before it is shown the answer."""
    notes = " ".join(
        f"Note {n}: the harbor ledger entry for berth {n} was reconciled." for n in range(1, 170)
    )
    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="fast",
        retrieval=ScriptedRetrieval(RetrievalResult()),
        script=[
            *[notes] * 3,
            _provider_overflows,
            "## Goal\nKeep the berth reconciliation notes.\n\n## Progress\nThe first note was read.",
            "Dredging usually runs in winter, when traffic is lightest.",
        ],
    )
    for turn in range(1, 4):
        await world.run(
            f"Read out the berth notes, part {turn}.", run_id=f"run-{turn}", record=False
        )
    await world.run("When does channel dredging usually happen?", run_id="run-4")
    return world.golden("fast_overflow_compacts", fast_overflow_compacts.__doc__ or "")


async def research_connections(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Research with one enabled Connection that offers resources. The parent's request carries
    its tools and the Connection's reference message. Of three Children, spawned one after
    another, the one holding the Connection's tool and the one holding a resource tool inherit
    that message, and the one holding only the knowledge base is told nothing of Connections."""

    def spawn(call_id: str, objective: str, tool: str) -> AssistantTurn:
        child = {"objective": objective, "context": "isolated", "tools": [tool]}
        return calls(ToolCall(call_id, "spawn_agent", {"children": [child]}))

    def wait(call_id: str) -> Callable[[ProviderRequest], AssistantTurn]:
        def wait_for_the_latest(request: ProviderRequest) -> AssistantTurn:
            running = re.findall(r"Child ([0-9a-f-]{36}) \[running\]", json.dumps(request.messages))
            return calls(ToolCall(call_id, "wait_subagent", {"child_session_id": running[-1]}))

        return wait_for_the_latest

    def lane(request: ProviderRequest) -> str:
        names = {tool.name for tool in request.tools}
        if "spawn_agent" in names:
            return "parent"
        if CONNECTION_TOOL in names:
            return "connection"
        return "resource" if MCP_READ_RESOURCE in names else "plain"

    world = answer_world(
        monkeypatch,
        tmp_path,
        mode="research",
        retrieval=ScriptedRetrieval(harbor_retrieval()),
        script=Script(
            {
                "parent": [
                    spawn("call-1", "Search the connected workspace.", CONNECTION_TOOL),
                    wait("call-2"),
                    spawn("call-3", "List the connected resources.", MCP_READ_RESOURCE),
                    wait("call-4"),
                    spawn("call-5", "Search the knowledge base.", "search_knowledge_base"),
                    wait("call-6"),
                    says("None of the Children found a ledger page outside the knowledge base."),
                ],
                "connection": [says("The workspace holds no ledger page.")],
                "resource": [says("The workspace offers no resources.")],
                "plain": [says("The ledger is in the knowledge base [1-1].")],
            },
            route=lane,
        ),
        connections=True,
    )
    await world.run(QUESTION, run_id="run-1")
    return world.golden("research_connections", research_connections.__doc__ or "")


#: In the order the ADR lists them.
CASES: dict[str, Case] = {
    "fast_with_evidence": fast_with_evidence,
    "fast_no_evidence": fast_no_evidence,
    "fast_with_compaction": fast_with_compaction,
    "research_corpus_only": research_corpus_only,
    "research_web": research_web,
    "research_resources": research_resources,
    "research_child": research_child,
    "research_compaction": research_compaction,
    "retrieve": retrieve,
    "fast_crash_recovery": fast_crash_recovery,
    "research_child_restored": research_child_restored,
    "research_web_and_view": research_web_and_view,
    "fast_with_memory": fast_with_memory,
    "fast_with_current_image": fast_with_current_image,
    "fast_followup_history": fast_followup_history,
    "fast_failed_turn_history": fast_failed_turn_history,
    "fast_retrieval_raises": fast_retrieval_raises,
    "research_connections": research_connections,
    "fast_crash_after_commit": fast_crash_after_commit,
    "fast_compaction_fails": fast_compaction_fails,
    "fast_overflow_compacts": fast_overflow_compacts,
}


def first_difference(expected: Any, actual: Any, path: str = "") -> str | None:
    """Where two JSON values first differ, as a path and the two values, or None if they agree."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(expected.keys() | actual.keys()):
            if key not in actual:
                return f"{path}/{key}: recorded, but this run has none"
            if key not in expected:
                return f"{path}/{key}: this run has it, the record has none"
            if found := first_difference(expected[key], actual[key], f"{path}/{key}"):
                return found
        return None
    if isinstance(expected, list) and isinstance(actual, list):
        for index, (left, right) in enumerate(zip(expected, actual, strict=False)):
            if found := first_difference(left, right, f"{path}/{index}"):
                return found
        if len(expected) != len(actual):
            return f"{path}: {len(expected)} recorded, {len(actual)} in this run"
        return None
    if expected != actual:
        return f"{path}: recorded {str(expected)[:300]!r}, this run {str(actual)[:300]!r}"
    return None


@pytest.mark.parametrize("case", CASES)
async def test_the_answer_matches_its_golden_record(
    case: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, update_goldens: bool
) -> None:
    actual = await CASES[case](monkeypatch, tmp_path)
    path = GOLDENS / f"{case}.json"
    if update_goldens:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(actual, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
    assert path.is_file(), f"{path} is missing: record it with DLIGHTRAG_UPDATE_GOLDENS=1"
    expected = json.loads(path.read_text(encoding="utf-8"))
    difference = first_difference(expected, actual)
    assert difference is None, f"{case} differs from its record at {difference}"


def test_every_record_belongs_to_a_case() -> None:
    assert {path.stem for path in GOLDENS.glob("*.json")} == set(CASES)
