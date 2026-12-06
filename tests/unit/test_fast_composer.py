# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The request Fast composes: evidence packing, image budgets, capacity and the clock."""

from typing import Any

import pytest

from dlightrag.agent_modules.profile_memory.memory import reserved_auto_recall_text
from dlightrag.application.answer.errors import CurrentImagePayloadError
from dlightrag.application.answer.fast.composer import FastComposer, FastRequest
from dlightrag.engine.agent.run.errors import RunInputOverflowError
from dlightrag.engine.agent.session.fold import PriorTurns
from dlightrag.engine.ai.capacity import (
    CONTEXT_POLICY_REVISION,
    ContextPolicy,
    ModelProfile,
)
from dlightrag.engine.evidence.citations.finalization import finalize_answer
from dlightrag.engine.evidence.citations.indexer import CitationIndexer
from dlightrag.engine.evidence.model import EvidenceItem
from dlightrag.engine.evidence.public import public_contexts
from tests.support.evidence import admission
from tests.unit.conftest import answer_image_policy, answer_model_profile

type RetrievalContexts = dict[str, list[dict[str, Any]]]

_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)


async def _generate(
    composer: FastComposer, query: str, contexts: RetrievalContexts, **options: Any
) -> tuple[tuple[EvidenceItem, ...], FastRequest]:
    """Compose the request over the Evidence the corpus makes of retrieval-shaped ``contexts``."""
    request = composer.compose(query, admission(**contexts), **options)
    return request.items, request


def _prepare(composer: FastComposer, query: str, contexts: RetrievalContexts, **options: Any):
    return composer.compose(query, admission(**contexts), **options)


def _image_block(payload: str = _PNG_B64) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{payload}"}}


def _source_metadata(file_path: str, **extra: object) -> dict[str, object]:
    file_name = file_path.rsplit("/", 1)[-1]
    return {
        "source_uri": f"local://default/{file_name}",
        "source_download_locator": file_path,
        **extra,
    }


def _text_contexts() -> RetrievalContexts:
    return {
        "chunks": [
            {
                "chunk_id": "c1",
                "reference_id": "1",
                "file_path": "/docs/report.pdf",
                "content": "Revenue grew 15%.",
                "page_number": 3,
                "_workspace": "default",
                "metadata": _source_metadata("/docs/report.pdf"),
            },
        ],
        "entities": [
            {
                "entity_name": "Revenue",
                "entity_type": "Metric",
                "description": "Total revenue",
                "source_id": "c1",
            },
        ],
        "relationships": [],
    }


def _image_contexts() -> RetrievalContexts:
    return {
        "chunks": [
            {
                "chunk_id": "c1",
                "reference_id": "1",
                "file_path": "/docs/chart.pdf",
                "content": "Chart showing growth",
                "page_number": 1,
                "image_data": _PNG_B64,
                "_workspace": "default",
                "metadata": _source_metadata("/docs/chart.pdf"),
            },
        ],
        "entities": [],
        "relationships": [],
    }


def _multi_doc_contexts() -> RetrievalContexts:
    return {
        "chunks": [
            {
                "chunk_id": "c1",
                "reference_id": "1",
                "file_path": "/docs/report.pdf",
                "content": "Revenue data.",
                "page_number": 3,
                "image_data": _PNG_B64,
                "_workspace": "default",
                "metadata": _source_metadata("/docs/report.pdf", title="2025 Annual Report"),
            },
            {
                "chunk_id": "c2",
                "reference_id": "1",
                "file_path": "/docs/report.pdf",
                "content": "Expenses data.",
                "page_number": 7,
                "image_data": _PNG_B64,
                "_workspace": "default",
                "metadata": _source_metadata("/docs/report.pdf"),
            },
            {
                "chunk_id": "c3",
                "reference_id": "2",
                "file_path": "/docs/other.pdf",
                "content": "Other info.",
                "page_number": 1,
                "_workspace": "default",
                "metadata": _source_metadata("/docs/other.pdf"),
            },
        ],
        "entities": [],
        "relationships": [],
    }


def _capacity_contexts(
    count: int,
    *,
    graph_source: str | None = None,
) -> RetrievalContexts:
    chunks = [
        {
            "chunk_id": f"capacity-{index}",
            "reference_id": "1",
            "file_path": "/docs/capacity.pdf",
            "content": f"CAPACITY-MARKER-{index}",
            "_workspace": "default",
            "metadata": _source_metadata("/docs/capacity.pdf"),
        }
        for index in range(1, count + 1)
    ]
    source = graph_source or (str(chunks[0]["chunk_id"]) if chunks else "")
    return {
        "chunks": chunks,
        "entities": [
            {
                "entity_name": "Capacity",
                "description": "Graph context remains corpus-level during tail admission.",
                "source_id": source,
                "_workspace": "default",
            }
        ],
        "relationships": [
            {
                "src_id": "Capacity",
                "tgt_id": "Reserve",
                "description": "Uses",
                "source_id": source,
                "_workspace": "default",
            }
        ],
    }


def _capacity_marker_count(messages: object) -> int:
    rendered = repr(messages)
    return sum(rendered.count(f"CAPACITY-MARKER-{index}") for index in range(1, 10))


def _capacity_composer() -> FastComposer:
    return FastComposer(
        image_policy=answer_image_policy(),
        model_profile=ModelProfile(context_window_tokens=101, max_input_tokens=100),
        context_policy=ContextPolicy(
            requested_output_reserve_tokens=0,
            dynamic_context_reserve_tokens=40,
            minimum_input_tokens=0,
        ),
    )


# ---------------------------------------------------------------------------
# TestFastComposerPolicy
# ---------------------------------------------------------------------------


class TestFastComposerPolicy:
    """Evidence packing, image budgets, and citation cleanup on the one path."""

    @pytest.mark.asyncio
    async def test_images_are_sent_when_the_policy_allows_them(self) -> None:
        synth = FastComposer(
            image_policy=answer_image_policy(max_images=6),
            model_profile=answer_model_profile(),
        )

        _, request = await _generate(synth, "describe", _image_contexts())

        user_content = request.messages[1]["content"]
        assert any(item.get("type") == "image_url" for item in user_content)
        assert any(item.get("type") == "text" for item in user_content)

    @pytest.mark.asyncio
    async def test_current_images_share_the_final_serializer_budget_and_trace(self) -> None:
        synth = FastComposer(
            image_policy=answer_image_policy(max_images=3),
            model_profile=answer_model_profile(),
        )
        current_images = [_image_block(), _image_block()]

        _, request = await _generate(
            synth,
            "describe",
            _image_contexts(),
            conversation_history=PriorTurns(
                [{"role": "user", "content": "Earlier text-only question"}]
            ),
            current_images=current_images,
        )

        messages = request.messages
        image_blocks = [
            block
            for message in messages
            for block in (message["content"] if isinstance(message.get("content"), list) else [])
            if block.get("type") == "image_url"
        ]
        current_message = messages[-1]["content"]
        assert len(image_blocks) == 3
        assert [block["text"] for block in current_message if block.get("type") == "text"][:2] == [
            "[current image 1]",
            "[current image 2]",
        ]
        assert (
            sum(
                "## Question\ndescribe" in str(block.get("text", ""))
                for message in messages
                for block in (
                    message["content"] if isinstance(message.get("content"), list) else []
                )
            )
            == 1
        )
        assert request.trace["answer_images_current"] == 2
        assert request.trace["answer_images_rag"] == 1
        assert request.trace["answer_images_total"] == 3

    @pytest.mark.asyncio
    async def test_fast_states_the_clock_in_its_own_request(self) -> None:
        # Fast has no tools, so nothing in its environment can tell it what "now" is.
        # The clock therefore rides in the current request's own message — before the
        # question that may depend on it, and never in the system prompt, which has to
        # stay byte-stable for a provider prefix cache to reuse earlier turns.
        synth = FastComposer(
            image_policy=answer_image_policy(max_images=2),
            model_profile=answer_model_profile(),
        )

        _, request = await _generate(synth, "describe", _image_contexts())

        messages = request.messages
        assert "Current time" not in str(messages[0]["content"])
        assert "states the current time in UTC" in str(messages[0]["content"])
        blocks = messages[-1]["content"]
        clock_index = next(
            index
            for index, block in enumerate(blocks)
            if block.get("type") == "text" and str(block["text"]).startswith("Current time: ")
        )
        question_index = next(
            index
            for index, block in enumerate(blocks)
            if block.get("type") == "text" and "## Question" in str(block["text"])
        )
        assert clock_index < question_index
        assert str(blocks[clock_index]["text"]).endswith(" UTC.")

    def test_history_measure_uses_the_exact_current_image_serializer(self) -> None:
        synth = FastComposer(
            image_policy=answer_image_policy(max_images=2),
            model_profile=answer_model_profile(),
        )
        current_images = [_image_block(), _image_block()]

        measured = synth.history_input_measure(
            "question",
            current_images=current_images,
        )([])
        prepared = _prepare(
            synth,
            "question",
            {"chunks": [], "entities": [], "relationships": []},
            current_images=current_images,
        )

        assert measured == prepared.trace["answer_input_tokens"]
        assert [
            block["type"]
            for block in prepared.messages[-1]["content"]
            if block.get("type") in {"text", "image_url"}
        ][:4] == ["text", "image_url", "text", "image_url"]

    @pytest.mark.asyncio
    async def test_current_images_are_all_or_error_before_provider_output(self) -> None:
        synth = FastComposer(
            image_policy=answer_image_policy(max_images=1),
            model_profile=answer_model_profile(),
        )

        with pytest.raises(CurrentImagePayloadError, match="current_image_2"):
            await _generate(
                synth,
                "describe",
                {"chunks": [], "entities": [], "relationships": []},
                current_images=[_image_block(), _image_block()],
            )

    @pytest.mark.asyncio
    async def test_each_call_gets_a_fresh_budget_from_one_policy(self) -> None:
        policy = answer_image_policy(max_images=1)
        synth = FastComposer(
            image_policy=policy,
            model_profile=answer_model_profile(),
        )

        _, first = await _generate(synth, "describe", _image_contexts())
        _, second = await _generate(synth, "describe", _image_contexts())

        assert first.trace["answer_images_total"] == 1
        assert second.trace["answer_images_total"] == 1
        assert policy.max_images == 1

    @pytest.mark.asyncio
    async def test_image_budget_omission_is_not_reported_as_capacity_drop(self) -> None:
        synth = FastComposer(
            image_policy=answer_image_policy(max_images=0),
            model_profile=answer_model_profile(),
        )
        contexts: RetrievalContexts = {
            "chunks": [
                {
                    "chunk_id": "visual-only",
                    "reference_id": "1",
                    "file_path": "/docs/figures.pdf",
                    "content": "",
                    "image_data": _PNG_B64,
                    "_workspace": "default",
                    "metadata": _source_metadata("/docs/figures.pdf"),
                },
                *_text_contexts()["chunks"],
            ],
            "entities": [],
            "relationships": [],
        }

        packed, request = await _generate(synth, "q", contexts)

        assert [c["chunk_id"] for c in public_contexts(packed)["chunks"]] == ["c1"]
        trace = request.trace
        assert trace["answer_context_images_skipped"] == 1
        assert trace["answer_retrieved_chunk_count"] == 2
        assert trace["answer_capacity_admitted_chunk_count"] == 1
        assert trace["answer_capacity_dropped_chunk_count"] == 0


# ---------------------------------------------------------------------------
# TestFastComposerCapacity
# ---------------------------------------------------------------------------


class TestFastComposerCapacity:
    def test_history_measure_grows_when_memory_is_reserved(self) -> None:
        synth = FastComposer(
            image_policy=answer_image_policy(),
            model_profile=answer_model_profile(),
        )
        empty = synth.history_input_measure("query")
        reserved = synth.history_input_measure("query", memory_text=reserved_auto_recall_text())
        assert reserved([]) > empty([])

    def test_fast_prompt_projects_accepted_episodic_summary_before_tail(self) -> None:
        synth = FastComposer(
            image_policy=answer_image_policy(),
            model_profile=answer_model_profile(),
        )

        prepared = _prepare(
            synth,
            "question",
            _text_contexts(),
            conversation_history=PriorTurns(
                [{"role": "user", "content": "recent turn"}],
                episodic_summary="older accepted turns",
            ),
        )

        contents = [message.get("content") for message in prepared.messages]
        assert contents.index("older accepted turns") < contents.index("recent turn")

    def test_evidence_capacity_uses_the_full_residual_model_input(self) -> None:
        synth = FastComposer(
            image_policy=answer_image_policy(),
            model_profile=ModelProfile(
                context_window_tokens=10_000,
                max_input_tokens=9_000,
                max_output_tokens=1_000,
            ),
        )

        prepared = _prepare(synth, "question", _text_contexts(), conversation_history=PriorTurns())

        assert prepared.trace["answer_input_limit_tokens"] == 9_000
        assert prepared.trace["context_policy_revision"] == CONTEXT_POLICY_REVISION
        assert prepared.trace["answer_evidence_capacity_tokens"] == 9_000 - (
            prepared.trace["answer_input_tokens"] - prepared.trace["answer_evidence_tokens"]
        )
        assert prepared.trace["answer_evidence_capacity_tokens"] > 6_000

    def test_empty_retrieval_context_remains_no_context(self) -> None:
        synth = FastComposer(
            image_policy=answer_image_policy(),
            model_profile=answer_model_profile(),
        )
        contexts: RetrievalContexts = {"chunks": [], "entities": [], "relationships": []}

        prepared = _prepare(synth, "question", contexts)

        assert prepared.items == ()
        assert not prepared.ledger.items
        assert prepared.trace["answer_no_context"] is True
        clock, question = prepared.messages[-1]["content"]
        assert str(clock["text"]).startswith("Current time: ")
        assert question["text"] == "## Question\nquestion"

    def test_oversized_single_chunk_is_removed_whole_without_mutating_input(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import dlightrag.application.answer.fast.composer as answer_module

        contexts = _capacity_contexts(1)
        original_content = contexts["chunks"][0]["content"]
        monkeypatch.setattr(
            answer_module,
            "estimate_messages_tokens",
            lambda messages: 90 + 20 * _capacity_marker_count(messages),
        )
        synth = _capacity_composer()

        prepared = _prepare(synth, "question", contexts, conversation_history=PriorTurns())

        assert public_contexts(prepared.items)["chunks"] == []
        assert prepared.trace["answer_retrieved_chunk_count"] == 1
        assert prepared.trace["answer_capacity_admitted_chunk_count"] == 0
        assert prepared.trace["answer_capacity_dropped_chunk_count"] == 1
        assert contexts["chunks"][0]["content"] == original_content

    @pytest.mark.parametrize(
        ("fixed_tokens", "expected_ids"),
        [(50, ["capacity-1", "capacity-2"]), (70, ["capacity-1"])],
    )
    def test_exact_tail_admission_drops_one_or_multiple_whole_chunks(
        self,
        monkeypatch: pytest.MonkeyPatch,
        fixed_tokens: int,
        expected_ids: list[str],
    ) -> None:
        import dlightrag.application.answer.fast.composer as answer_module

        contexts = _capacity_contexts(3, graph_source="capacity-3")
        original_chunks = [dict(chunk) for chunk in contexts["chunks"]]
        monkeypatch.setattr(
            answer_module,
            "estimate_messages_tokens",
            lambda messages: fixed_tokens + 20 * _capacity_marker_count(messages),
        )

        prepared = _prepare(_capacity_composer(), "question", contexts)

        assert [
            chunk["chunk_id"] for chunk in public_contexts(prepared.items)["chunks"]
        ] == expected_ids
        assert [chunk["content"] for chunk in public_contexts(prepared.items)["chunks"]] == [
            chunk["content"] for chunk in original_chunks[: len(expected_ids)]
        ]
        indexer = CitationIndexer()
        indexer.build_index(prepared.ledger.passages)
        assert indexer.get_max_chunk_idx("1") == len(expected_ids)
        assert indexer.get_chunk_id("1", len(expected_ids)) == expected_ids[-1]
        assert indexer.get_chunk_id("1", len(expected_ids) + 1) is None
        finalized = finalize_answer("Grounded in the first survivor [1-1].", prepared.items)
        assert len(finalized.sources) == 1
        assert finalized.sources[0].cited_chunk_ids == ["capacity-1"]
        assert public_contexts(prepared.items)["entities"][0]["source_id"] == "capacity-3"
        assert public_contexts(prepared.items)["relationships"][0]["source_id"] == "capacity-3"
        assert prepared.trace["answer_retrieved_chunk_count"] == 3
        assert prepared.trace["answer_capacity_admitted_chunk_count"] == len(expected_ids)
        assert prepared.trace["answer_capacity_dropped_chunk_count"] == 3 - len(expected_ids)
        assert contexts["chunks"] == original_chunks

    def test_exact_boundary_fit_does_not_drop_a_chunk(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import dlightrag.application.answer.fast.composer as answer_module

        contexts = _capacity_contexts(3)
        monkeypatch.setattr(
            answer_module,
            "estimate_messages_tokens",
            lambda messages: 40 + 20 * _capacity_marker_count(messages),
        )

        prepared = _prepare(_capacity_composer(), "question", contexts)

        assert prepared.trace["answer_input_tokens"] == 100
        assert prepared.trace["answer_capacity_admitted_chunk_count"] == 3
        assert prepared.trace["answer_capacity_dropped_chunk_count"] == 0

    def test_image_block_does_not_change_exact_text_capacity(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import dlightrag.engine.evidence.render as excerpts_module

        monkeypatch.setattr(excerpts_module, "build_image_label", lambda **_kwargs: "")
        policy = ContextPolicy(
            requested_output_reserve_tokens=0,
            dynamic_context_reserve_tokens=0,
            minimum_input_tokens=0,
        )
        plain_contexts = _text_contexts()
        image_contexts: RetrievalContexts = {
            key: [dict(item) for item in value] for key, value in plain_contexts.items()
        }
        image_contexts["chunks"][0]["image_data"] = _PNG_B64
        probe = FastComposer(
            image_policy=answer_image_policy(max_images=6),
            model_profile=ModelProfile(context_window_tokens=10_000),
            context_policy=policy,
        )

        plain = _prepare(probe, "question", plain_contexts)
        with_image = _prepare(probe, "question", image_contexts)

        assert with_image.trace["answer_context_images_sent"] == 1
        assert with_image.trace["answer_input_tokens"] == plain.trace["answer_input_tokens"]
        exact_input = with_image.trace["answer_input_tokens"]
        exact_synth = FastComposer(
            image_policy=answer_image_policy(max_images=6),
            model_profile=ModelProfile(
                context_window_tokens=exact_input + 1,
                max_input_tokens=exact_input,
            ),
            context_policy=policy,
        )
        exact = _prepare(exact_synth, "question", image_contexts)
        assert [chunk["chunk_id"] for chunk in public_contexts(exact.items)["chunks"]] == ["c1"]
        assert exact.trace["answer_capacity_dropped_chunk_count"] == 0

    def test_non_chunk_context_overflow_after_all_chunks_are_removed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import dlightrag.application.answer.fast.composer as answer_module

        contexts = _capacity_contexts(2)
        monkeypatch.setattr(answer_module, "estimate_messages_tokens", lambda _messages: 101)

        with pytest.raises(RunInputOverflowError, match="retained non-chunk context"):
            _prepare(_capacity_composer(), "question", contexts)

        assert [chunk["chunk_id"] for chunk in contexts["chunks"]] == [
            "capacity-1",
            "capacity-2",
        ]

    def test_pinned_history_is_not_locally_trimmed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import dlightrag.application.answer.fast.composer as answer_module

        monkeypatch.setattr(answer_module, "fast_answer_prompt", lambda: "SYS")

        contexts: RetrievalContexts = {
            "chunks": [
                {
                    "chunk_id": "rag-1",
                    "reference_id": "rag-doc",
                    "file_path": "rag.pdf",
                    "content": "workspace evidence",
                    "metadata": {
                        "source_uri": "file:///rag.pdf",
                        "source_download_locator": "rag.pdf",
                    },
                    "_workspace": "default",
                }
            ],
            "entities": [],
            "relationships": [],
        }
        original_chunks = [dict(contexts["chunks"][0])]
        # A window whose input budget only fits recent history plus fixed input.
        synth = FastComposer(
            image_policy=answer_image_policy(),
            model_profile=answer_model_profile(context_window_tokens=500),
        )

        history = PriorTurns(
            [
                {"role": "user", "content": "OLD-HISTORY " + ("old " * 1_000)},
                {"role": "assistant", "content": "old answer " * 60},
                {"role": "user", "content": "RECENT-HISTORY follow-up"},
                {"role": "assistant", "content": "recent answer"},
            ]
        )

        with pytest.raises(RunInputOverflowError):
            _prepare(
                synth,
                "current question",
                contexts,
                conversation_history=history,
            )

        assert len(history) == 4
        assert contexts["chunks"] == original_chunks


# ---------------------------------------------------------------------------
# TestFastEvidence: the request Fast sends, rendered by the Evidence ledger
# ---------------------------------------------------------------------------


def _request_blocks(request: FastRequest) -> list[str]:
    """Fast's request message, one entry per block: a text block's text or ``<image>``."""
    content = request.messages[-1]["content"]
    return [block["text"] if block["type"] == "text" else "<image>" for block in content]


class TestFastEvidence:
    @pytest.mark.asyncio
    async def test_excerpts_group_by_document_with_each_image_beside_its_label(self) -> None:
        synth = FastComposer(
            image_policy=answer_image_policy(max_images=6),
            model_profile=answer_model_profile(),
        )

        _, request = await _generate(synth, "compare", _multi_doc_contexts())

        blocks = _request_blocks(request)
        assert blocks[:10] == [
            "## Knowledge-base evidence",
            "### Document [1] [workspace: default]: report.pdf (title: 2025 Annual Report)",
            '[1-1] "2025 Annual Report" Page 3',
            "<image>",
            "[1-1] report.pdf, Page 3\nRevenue data.",
            "[1-2] Page 7",
            "<image>",
            "[1-2] report.pdf, Page 7\nExpenses data.",
            "### Document [2] [workspace: default]: other.pdf",
            "[2-1] other.pdf, Page 1\nOther info.",
        ]
        assert blocks[10].startswith("Current time: ")
        assert blocks[11:] == ["## Question\ncompare"]

    @pytest.mark.asyncio
    async def test_graph_evidence_leads_the_excerpts_and_names_its_documents(self) -> None:
        contexts = _text_contexts()
        contexts["entities"][0]["_workspace"] = "default"
        synth = FastComposer(
            image_policy=answer_image_policy(),
            model_profile=answer_model_profile(),
        )

        _, request = await _generate(synth, "query", contexts)

        blocks = _request_blocks(request)
        assert blocks[:2] == [
            "## Knowledge graph evidence\n## Entities\n"
            "- **Revenue** (Metric): Total revenue (from [1])",
            "## Knowledge-base evidence",
        ]

    @pytest.mark.asyncio
    async def test_the_model_cites_the_numbers_it_is_shown_and_the_answer_resolves_them(
        self,
    ) -> None:
        """Retrieval numbers documents by how many chunks cite them; the ledger numbers them
        by first appearance. Fast once labelled retrieval rows from the ledger's index, so
        whenever the orders differed no excerpt carried a marker, and the answer resolved
        markers against a numbering the model never saw."""
        contexts: RetrievalContexts = {
            "chunks": [
                {
                    "chunk_id": chunk_id,
                    "reference_id": reference_id,
                    "file_path": f"/docs/{name}",
                    "content": content,
                    "page_number": page,
                    "_workspace": "default",
                    "metadata": _source_metadata(f"/docs/{name}"),
                }
                for chunk_id, reference_id, name, content, page in (
                    ("a1", "2", "report.pdf", "Revenue grew.", 3),
                    ("b1", "1", "other.pdf", "Other one.", 1),
                    ("b2", "1", "other.pdf", "Other two.", 2),
                )
            ],
            "entities": [],
            "relationships": [],
        }
        synth = FastComposer(
            image_policy=answer_image_policy(),
            model_profile=answer_model_profile(),
        )

        answer_contexts, request = await _generate(synth, "q", contexts)

        blocks = _request_blocks(request)
        assert blocks[1:6] == [
            "### Document [1] [workspace: default]: report.pdf",
            "[1-1] report.pdf, Page 3\nRevenue grew.",
            "### Document [2] [workspace: default]: other.pdf",
            "[2-1] other.pdf, Page 1\nOther one.",
            "[2-2] other.pdf, Page 2\nOther two.",
        ]
        finalized = finalize_answer("Revenue grew [1-1]; other two [2-2].", answer_contexts)
        assert [source.cited_chunk_ids for source in finalized.sources] == [["a1"], ["b2"]]


@pytest.mark.asyncio
async def test_a_row_no_store_can_hold_spends_none_of_the_image_budget() -> None:
    """A dropped row's picture must not take the slot a kept row's picture needs.

    Evidence drops a row whose text PostgreSQL cannot store. Packing once ran first,
    so the dropped row spent the only image slot: the trace counted one image sent
    while the request carried none, and the kept row's picture was skipped.
    """
    unstorable = dict(_image_contexts()["chunks"][0], chunk_id="nul", content="Chart\x00 data")
    kept = dict(_image_contexts()["chunks"][0], chunk_id="kept")
    synth = FastComposer(
        image_policy=answer_image_policy(max_images=1),
        model_profile=answer_model_profile(),
    )

    answer_contexts, request = await _generate(
        synth, "describe", {"chunks": [unstorable, kept], "entities": [], "relationships": []}
    )

    assert [row["chunk_id"] for row in public_contexts(answer_contexts)["chunks"]] == ["kept"]
    assert _request_blocks(request).count("<image>") == 1
    assert request.trace["answer_images_rag"] == 1


def test_fast_packing_keeps_current_and_historical_admissions_in_chunk_budget():
    policy = answer_image_policy(max_images=2)
    budget = policy.new_budget()
    current = budget.add_user_image(_image_block(), label="current")
    historical = budget.add_user_image(_image_block(), label="retained")
    assert current is not None and historical is not None and budget.count == 2
    synthesizer = FastComposer(image_policy=policy, model_profile=answer_model_profile())
    prepared = _prepare(
        synthesizer,
        "Compare images",
        _image_contexts(),
        conversation_history=PriorTurns([{"role": "user", "content": [historical]}]),
        current_images=[current],
        image_budget=budget,
    )
    blocks = [
        block
        for message in prepared.messages
        for block in (message["content"] if isinstance(message.get("content"), list) else ())
        if block.get("type") == "image_url"
    ]
    assert len(blocks) == 2  # No third slot for a corpus image; text remains usable.
    assert budget.count == 2  # Packing does not readmit the same current/history images.
    assert "Chart showing growth" in str(prepared.messages)
