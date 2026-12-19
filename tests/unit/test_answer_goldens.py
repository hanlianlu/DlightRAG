# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Golden records of whole Answers, driven at the executor layer (ADR 0124).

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
    WORKSPACE,
    Script,
    ScriptedRetrieval,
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


async def corpus_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """One knowledge-base search and then the answer."""
    world = answer_world(
        monkeypatch,
        tmp_path,
        retrieval=ScriptedRetrieval(harbor_retrieval()),
        script=[
            calls(ToolCall("call-1", "search_knowledge_base", {"query": "vessel calls Q1"})),
            says("The harbor logged 412 vessel calls in the first quarter [1-1]."),
        ],
    )
    await world.run(QUESTION, run_id="run-1")
    return world.golden("corpus_only", corpus_only.__doc__ or "")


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


async def web(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """One web search against a stub provider and then the answer."""
    world = answer_world(
        monkeypatch,
        tmp_path,
        retrieval=ScriptedRetrieval(),
        web_search={"exa": lambda _key: _TideSearch()},
        script=[
            calls(ToolCall("call-1", "search_web", {"query": "north channel spring tide march"})),
            says("Spring tides in the north channel reach 4.2 metres in March [1-1]."),
        ],
    )
    await world.run("How high are spring tides in the north channel?", run_id="run-1")
    return world.golden("web", web.__doc__ or "")


async def resources(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """An attachment read through ``read_resource`` by the handle the request printed."""

    def read_the_memo(request: ProviderRequest) -> AssistantTurn:
        (handle,) = set(re.findall(r"\[resource: (res-[0-9a-f]+)\]", json.dumps(request.messages)))
        return calls(ToolCall("call-1", "read_resource", {"resource_id": handle}))

    world = answer_world(
        monkeypatch,
        tmp_path,
        retrieval=ScriptedRetrieval(),
        script=[read_the_memo, says("The memo says berth 7 reopens on 3 April [1-1].")],
    )
    memo = world.attach(
        "berth_memo.txt", "text/plain", b"Berth 7 reopens on 3 April after the quay repair.\n"
    )
    await world.run(
        "What does the attached memo say about berth 7?", run_id="run-1", attachments=[memo]
    )
    return world.golden("resources", resources.__doc__ or "")


async def child(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """One Child Session spawned to search the knowledge base, waited for, and its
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
    return world.golden("child", child.__doc__ or "")


async def compaction(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """A window that puts the compaction trigger at 14,000 tokens: two searches
    each return about 3,500 tokens of passages, so the Run compacts before its third request.
    The retained tail is first asked to keep both exchanges, then fewer: a tail that keeps the
    whole history asks the summarizer for nothing, and the first that leaves the first exchange
    outside it has the summary written; the answer rests on that summary and the second
    exchange."""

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
        profile=replace(ANSWER_PROFILE, context_window_tokens=29_192),
        retrieval=ScriptedRetrieval(ledger("January", 1), ledger("February", 331)),
        script=[
            calls(ToolCall("call-1", "search_knowledge_base", {"query": "January vessel calls"})),
            calls(ToolCall("call-2", "search_knowledge_base", {"query": "February vessel calls"})),
            SUMMARY,
            says("The harbor logged 412 vessel calls in the first quarter [1-1]."),
        ],
    )
    await world.run(QUESTION, run_id="run-1")
    return world.golden("compaction", compaction.__doc__ or "")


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


async def child_restored(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """A Child Session that searches the knowledge base (one passage is a figure) and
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
    return world.golden("child_restored", child_restored.__doc__ or "")


async def web_and_view(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """A web search and a ``view`` of an attached figure in one turn, then the answer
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
    return world.golden("web_and_view", web_and_view.__doc__ or "")


async def connections(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """One enabled Connection that offers resources. The parent's request carries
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
    return world.golden("connections", connections.__doc__ or "")


async def memory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """A Run whose owner's memory is on and holds a fact and an experience scoped to a Skill the
    Session has already loaded. The request carries both after the question they were recalled
    for, and before the date; the Session, shown as it stands when the Run ends, holds the
    question and the answer and none of what was recalled."""
    scoped = replace(
        remembered("A report needs a header."),
        memory_id="memory-2",
        kind="experience",
        scope="report-writing",
    )
    world = answer_world(
        monkeypatch,
        tmp_path,
        retrieval=ScriptedRetrieval(harbor_retrieval()),
        script=[
            calls(ToolCall("call-1", "search_knowledge_base", {"query": "vessel calls"})),
            says("The harbor logged 412 vessel calls in the first quarter [1-1]."),
        ],
        recalled=[remembered("The owner wants short sentences."), scoped],
    )
    world.store.loaded_skills = ("report-writing",)
    await world.run(QUESTION, run_id="run-1", observe_session=True)
    return world.golden("memory", memory.__doc__ or "")


#: In the order the ADR lists them.
CASES: dict[str, Case] = {
    "corpus_only": corpus_only,
    "web": web,
    "resources": resources,
    "child": child,
    "compaction": compaction,
    "retrieve": retrieve,
    "child_restored": child_restored,
    "web_and_view": web_and_view,
    "connections": connections,
    "memory": memory,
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
