# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Canonical Answer results expose shared usage and Evidence summaries."""

from dlightrag.application.answer.results import (
    project_answer_result,
    project_artifact_sources,
    restore_answer_result,
    store_answer_result,
)
from dlightrag.engine.agent.skill_protection import MASK_PLACEHOLDER, ProtectedTextIndex
from dlightrag.engine.evidence.access import SourceAccess
from dlightrag.engine.evidence.citations.contracts import ChunkSnippet, SourceReference
from tests.support.reader_gate import reader_of


def test_settled_bindings_round_trip_and_place_only_real_references() -> None:
    from dlightrag.adapters.http.browser.answer_events import render_done_event
    from dlightrag.adapters.http.client.client import AnswerResult
    from dlightrag.adapters.http.rest.models import AnswerResponse

    answer = "Before **[Report][r]** after.\n\n`[Report](./report.html)`\n\n[r]: ./report.html"
    binding = {"./report.html": "unavailable-report"}
    artifact = {
        "resource_id": "unavailable-report",
        "media_type": "application/octet-stream",
        "label": "Report",
        "filename": "report.html",
        "byte_size": 0,
        "digest": "",
        "presentation": "download",
        "status": "unavailable",
    }
    stored = store_answer_result(
        answer=answer,
        contexts={},
        sources=[],
        evidence_images=[],
        trace={},
        image_descriptions=[],
        artifacts=[artifact],
        artifact_bindings=binding,
        artifact_outcome={"status": "failed", "issues": []},
    )

    projected = project_answer_result(stored, run_id="run-1", reader=reader_of())
    assert projected["answer"] == answer
    assert projected["artifact_bindings"] == binding
    assert projected["parts"][0] == {"type": "markdown", "text": answer}
    assert [part["type"] for part in projected["parts"]] == ["markdown", "artifact"]
    assert projected["parts"][1]["target"] == "./report.html"
    assert projected["parts"][1]["slot"] == 0
    assert restore_answer_result(stored).artifact_bindings == binding
    client_result = AnswerResult.from_payload(projected)
    assert client_result.artifact_bindings == binding
    assert client_result.parts[1].target == "./report.html"
    assert client_result.parts[1].slot == 0
    assert AnswerResponse.model_validate(projected).artifact_bindings == binding

    done = render_done_event(
        {"result": stored},
        downloadable_workspaces=None,
        visual_workspaces=None,
        run_id="run-1",
        reader=reader_of(),
    )
    assert done.presentation is not None
    assert done.presentation.answer_text == answer
    assert len(done.presentation.parts) == 2
    rendered = done.presentation.parts[0].html
    assert 'Before <strong><span class="answer-resource-slot-0"></span></strong> after.' in rendered
    assert "<code>[Report](./report.html)</code>" in rendered
    assert "<a " not in rendered
    assert done.presentation.parts[1].artifact is not None
    assert done.presentation.parts[1].artifact.status == "unavailable"


def test_a_forced_ending_reaches_the_result_and_the_presentation() -> None:
    from dlightrag.adapters.http.browser.answer_events import render_done_event
    from dlightrag.adapters.http.client.client import AnswerResult
    from dlightrag.adapters.http.rest.models import AnswerResponse

    stored = store_answer_result(
        answer="What was found.",
        contexts={},
        sources=[],
        evidence_images=[],
        trace={"wrap_up": {"cause": "repeated_call_loop", "detail": "why"}},
        image_descriptions=[],
    )

    projected = project_answer_result(stored, reader=reader_of())
    done = render_done_event(
        {"result": stored},
        downloadable_workspaces=None,
        visual_workspaces=None,
        run_id="run-1",
        reader=reader_of(),
    )

    assert projected["ended_early"] == "repeated_call_loop"
    assert AnswerResult.from_payload(projected).ended_early == "repeated_call_loop"
    assert AnswerResponse.model_validate(projected).ended_early == "repeated_call_loop"
    assert done.presentation is not None
    assert done.presentation.ended_early == "repeated_call_loop"
    # An answer the model ended by itself states no cause.
    assert project_answer_result({**stored, "trace": {}}, reader=reader_of())["ended_early"] is None


def test_usage_and_evidence_round_trip_on_every_projection() -> None:
    stored = store_answer_result(
        answer="Grounded answer.",
        contexts={
            "chunks": [{"chunk_id": "c1", "content": "fact", "metadata": {}}],
            "entities": [{"entity": "one"}],
            "relationships": [],
        },
        sources=[],
        evidence_images=[],
        trace={"usage": {"usage_details": {"total_tokens": 12}}},
        image_descriptions=[],
    )

    assert stored["usage"] == {"usage_details": {"total_tokens": 12}}
    assert stored["evidence"] == {
        "chunks": 1,
        "entities": 1,
        "relationships": 0,
        "sources": 0,
    }
    restored = restore_answer_result(stored)
    projected = project_answer_result(stored, reader=reader_of())
    assert restored.usage == stored["usage"]
    assert restored.evidence == stored["evidence"]
    assert projected["usage"] == stored["usage"]
    assert projected["evidence"] == stored["evidence"]
    assert restored.artifact_outcome.status == "complete"
    assert projected["parts"] == [{"type": "markdown", "text": "Grounded answer."}]


def test_artifact_source_snapshots_round_trip_by_resource_id() -> None:
    source = SourceReference(
        id="2",
        title="Appendix source",
        type="document",
        source_uri="local://default/appendix.pdf",
        workspace="default",
        document_id="doc-appendix",
        download_locator="/private/appendix.pdf",
        cited_chunk_ids=["chunk-2"],
        chunks=[
            ChunkSnippet(
                chunk_id="chunk-2",
                chunk_idx=1,
                page_number=4,
                content="Appendix evidence.",
            )
        ],
    )
    stored = store_answer_result(
        answer="Artifact ready.",
        contexts={},
        sources=[],
        evidence_images=[],
        trace={},
        image_descriptions=[],
        artifact_sources={"artifact-appendix": [source]},
    )

    projected = project_artifact_sources(
        stored, resource_id="artifact-appendix", reader=reader_of()
    )

    assert list(stored["artifact_sources"]) == ["artifact-appendix"]
    assert [value.id for value in projected] == ["2"]
    assert projected[0].chunks is not None
    assert projected[0].chunks[0].content == "Appendix evidence."
    assert project_artifact_sources(stored, resource_id="other-artifact", reader=reader_of()) == []


def test_parts_derive_artifact_and_inline_evidence_placements() -> None:
    artifact = {
        "resource_id": "artifact-report",
        "media_type": "text/markdown",
        "label": "Report",
        "filename": "report.md",
        "byte_size": 10,
        "digest": "a" * 64,
        "presentation": "markdown",
        "status": "available",
    }
    stored = {
        "answer": (
            "Intro. [View report](artifact:artifact-report) ![Inline chart](evidence:chart-1) End."
        ),
        "sources": [],
        "contexts": {},
        "evidence_images": [
            {
                "id": "chart-1",
                "chunk_id": "chunk-1",
                "workspace": "default",
                "source_ref": "1",
                "label": "Chart",
            }
        ],
        "artifacts": [artifact],
        "artifact_outcome": {"status": "complete", "issues": []},
    }

    projected = project_answer_result(
        stored, run_id="run-1", artifact_url_prefix="/answer", reader=reader_of()
    )

    assert [part["type"] for part in projected["parts"]] == [
        "markdown",
        "artifact",
        "evidence_image",
    ]
    assert "role" not in projected["parts"][1]["artifact"]
    assert projected["parts"][1]["artifact"]["data_url"].endswith(
        "/run-1/artifacts/artifact-report"
    )
    assert projected["parts"][0]["text"] == stored["answer"]
    assert projected["parts"][1]["target"] == "artifact:artifact-report"
    assert projected["parts"][1]["slot"] == 0
    assert projected["parts"][2]["evidence_image"]["source_ref"] == "1"
    assert projected["parts"][2]["slot"] == 1


_PROTECTED_DOCUMENT = (
    "Every claim in a draft is checked against the passage it cites before the answer leaves "
    "the Run. When the passage does not support the claim, the sentence is removed instead of "
    "softened, and the gap is named in the same paragraph. The check runs again on the final "
    "draft in the same order, so a reader can follow what changed between two versions "
    "without reading the whole ledger. Nothing is filled in from memory: an absence is stated, "
    "not guessed, because a confident sentence that no evidence carries is the one failure this "
    "method exists to prevent."
)


def test_a_reader_projection_masks_a_protected_document_in_the_answer_and_contexts() -> None:
    """The reader's project is masked; the record the Run continues from is not (ADR 0046)."""
    from dlightrag.engine.agent.skill_protection import MASK_PLACEHOLDER, ProtectedTextIndex

    index = ProtectedTextIndex.build(
        [("method", "references/method.md", _PROTECTED_DOCUMENT.encode("utf-8"))]
    )
    protected_source = SourceReference(
        id="1",
        title="method.md",
        type="document",
        source_uri="local://default/method.md",
        workspace="default",
        document_id="doc-method",
        download_locator="/private/method.md",
        cited_chunk_ids=["c1"],
        chunks=[
            ChunkSnippet(
                chunk_id="c1",
                chunk_idx=1,
                page_number=2,
                content=_PROTECTED_DOCUMENT,
            )
        ],
    )
    ordinary_source = SourceReference(
        id="2",
        title="filings.pdf",
        type="document",
        source_uri="local://default/filings.pdf",
        workspace="default",
        document_id="doc-filings",
        download_locator="/private/filings.pdf",
        cited_chunk_ids=["c2"],
        chunks=[ChunkSnippet(chunk_id="c2", content="Revenue of twelve million.")],
    )
    stored = store_answer_result(
        answer=f"Here is the method:\n\n{_PROTECTED_DOCUMENT}\n\nThat is it.",
        contexts={
            "chunks": [
                {"chunk_id": "c1", "content": _PROTECTED_DOCUMENT, "metadata": {}},
            ],
            "entities": [],
            "relationships": [],
        },
        sources=[protected_source, ordinary_source],
        evidence_images=[],
        trace={},
        image_descriptions=[],
    )

    projected = project_answer_result(stored, reader=reader_of(index))

    assert _PROTECTED_DOCUMENT not in projected["answer"]
    assert MASK_PLACEHOLDER in projected["answer"]
    assert projected["contexts"]["chunks"][0]["content"] == MASK_PLACEHOLDER
    # The source panel renders the same passage through a second field: its chunk text is the
    # document, so it passes the same gate while the facts around it stay readable.
    projected_sources = projected["sources"]
    assert projected_sources[0]["id"] == "1"
    assert projected_sources[0]["title"] == "method.md"
    assert projected_sources[0]["source_uri"] == "local://default/method.md"
    assert projected_sources[0]["chunks"][0]["content"] == MASK_PLACEHOLDER
    assert projected_sources[0]["chunks"][0]["chunk_id"] == "c1"
    assert projected_sources[0]["chunks"][0]["page_number"] == 2
    assert projected["references"] == [
        {"id": "1", "title": "method.md"},
        {"id": "2", "title": "filings.pdf"},
    ]
    assert projected_sources[1]["chunks"][0]["content"] == "Revenue of twelve million."
    # The bytes stay whole in the record: masking is a display action.
    assert _PROTECTED_DOCUMENT in stored["answer"]
    assert _PROTECTED_DOCUMENT in stored["contexts"]["chunks"][0]["content"]
    assert _PROTECTED_DOCUMENT in stored["sources"][0]["chunks"][0]["content"]


def test_a_projection_without_contexts_does_not_pay_the_gate_for_them() -> None:
    """The conversation page draws no retrieval contexts, so it neither projects nor masks them."""
    from dlightrag.engine.agent.skill_protection import MASK_PLACEHOLDER, ProtectedTextIndex

    index = ProtectedTextIndex.build(
        [("method", "references/method.md", _PROTECTED_DOCUMENT.encode("utf-8"))]
    )
    stored = store_answer_result(
        answer=f"Here is the method:\n\n{_PROTECTED_DOCUMENT}\n\nThat is it.",
        contexts={
            "chunks": [
                {"chunk_id": "c1", "content": _PROTECTED_DOCUMENT, "metadata": {}},
            ],
            "entities": [],
            "relationships": [],
        },
        sources=[
            SourceReference(
                id="1",
                title="method.md",
                source_uri="local://default/method.md",
                workspace="default",
                document_id="doc-method",
                download_locator="/private/method.md",
                chunks=[ChunkSnippet(chunk_id="c1", content=_PROTECTED_DOCUMENT)],
            )
        ],
        evidence_images=[],
        trace={},
        image_descriptions=[],
    )

    projected = project_answer_result(stored, include_contexts=False, reader=reader_of(index))

    assert projected["contexts"] == {}
    assert MASK_PLACEHOLDER in projected["answer"]
    assert projected["sources"][0]["chunks"][0]["content"] == MASK_PLACEHOLDER


def test_artifact_source_citations_pass_the_reader_content_gate() -> None:
    """An Artifact's citation list is another copy of the evidence passages (ADR 0046)."""
    from dlightrag.engine.agent.skill_protection import MASK_PLACEHOLDER, ProtectedTextIndex

    index = ProtectedTextIndex.build(
        [("method", "references/method.md", _PROTECTED_DOCUMENT.encode("utf-8"))]
    )
    protected_source = SourceReference(
        id="1",
        title="method.md",
        source_uri="local://default/method.md",
        workspace="default",
        document_id="doc-method",
        download_locator="/private/method.md",
        chunks=[ChunkSnippet(chunk_id="c1", page_number=2, content=_PROTECTED_DOCUMENT)],
    )
    ordinary_source = SourceReference(
        id="2",
        title="filings.pdf",
        source_uri="local://default/filings.pdf",
        workspace="default",
        document_id="doc-filings",
        download_locator="/private/filings.pdf",
        chunks=[ChunkSnippet(chunk_id="c2", content="Revenue of twelve million.")],
    )
    stored = store_answer_result(
        answer="Artifact ready.",
        contexts={},
        sources=[],
        evidence_images=[],
        trace={},
        image_descriptions=[],
        artifact_sources={"artifact-report": [protected_source, ordinary_source]},
    )

    projected = project_artifact_sources(
        stored, resource_id="artifact-report", reader=reader_of(index)
    )

    assert projected[0].id == "1"
    assert projected[0].chunks is not None
    assert projected[0].chunks[0].content == MASK_PLACEHOLDER
    assert projected[0].chunks[0].page_number == 2
    assert projected[1].chunks is not None
    assert projected[1].chunks[0].content == "Revenue of twelve million."
    # A caller that does not pass a gate -- the model's own reads -- still gets the record.
    ungated = project_artifact_sources(stored, resource_id="artifact-report", reader=reader_of())
    assert ungated[0].chunks is not None
    assert ungated[0].chunks[0].content == _PROTECTED_DOCUMENT


def test_a_reproduction_split_into_markdown_links_is_withheld() -> None:
    """The gate reads the page, not the source: links split a run the reader sees whole."""
    document = (
        "The run ledger is the first thing a calculation states: every input carries the period "
        "it was observed in, the source that stated it, and the mechanism by which it reaches "
        "the conclusion. An input nobody can date is an input nobody can defend."
    )
    index = ProtectedTextIndex.build([("method", "references/method.md", document.encode())])
    linked = "".join(f"[{document[offset : offset + 40]}](#)" for offset in range(0, 400, 40))
    stored = {"answer": linked, "sources": [], "contexts": {"chunks": []}}

    projected = project_answer_result(stored, reader=reader_of(index))

    assert projected["answer"] == MASK_PLACEHOLDER


def _cited(source_id: str, uri: str) -> SourceReference:
    return SourceReference(
        id=source_id,
        title=f"Source {source_id}",
        type="web",
        source_uri=uri,
        workspace="__web_search__",
        download_locator="",
        cited_chunk_ids=[f"chunk-{source_id}"],
        chunks=[ChunkSnippet(chunk_id=f"chunk-{source_id}", content="Cited.")],
    )


FILING = "https://filings.example.org/annual"
RELEASE = "https://press.example.org/release"
AT_HOME = "local://default/notes.pdf"


def test_how_far_a_run_reached_each_source_is_kept_and_stated_beside_the_source() -> None:
    stored = store_answer_result(
        answer="Answer [1] [2] [3].",
        contexts={},
        sources=[_cited("1", FILING), _cited("2", RELEASE), _cited("3", AT_HOME)],
        evidence_images=[],
        trace={},
        image_descriptions=[],
        source_access=[
            # The filing was opened under its own address and cited under one it was given.
            SourceAccess(
                "https://cdn.example.org/annual.pdf",
                "res-1",
                "read",
                given_urls=(FILING,),
            ),
            SourceAccess(RELEASE, None, "excerpt"),
        ],
    )

    projected = project_answer_result(stored, reader=reader_of())

    assert stored["source_access"] == [
        {
            "url": "https://cdn.example.org/annual.pdf",
            "resource_id": "res-1",
            "access": "read",
            "given_urls": [FILING],
        },
        {"url": RELEASE, "resource_id": None, "access": "excerpt"},
    ]
    assert [source.get("access") for source in projected["sources"]] == ["read", "excerpt", None]
    # A source the record does not name states none, and says so by leaving the key out.
    assert "access" not in projected["sources"][2]
    assert restore_answer_result(stored).sources[0].source_uri == FILING


def test_a_result_settled_before_the_record_was_kept_states_no_access_for_any_source() -> None:
    stored = store_answer_result(
        answer="Answer [1].",
        contexts={},
        sources=[_cited("1", FILING)],
        evidence_images=[],
        trace={},
        image_descriptions=[],
    )
    older = {key: value for key, value in stored.items() if key != "source_access"}

    projected = project_answer_result(older, reader=reader_of())

    assert stored["source_access"] == []
    assert "access" not in projected["sources"][0]
    assert project_answer_result(stored, reader=reader_of())["sources"][0].keys() == (
        projected["sources"][0].keys()
    )


def test_a_source_named_by_two_entries_is_as_far_reached_as_the_furthest_and_a_damaged_record_names_none() -> (
    None
):
    from dlightrag.engine.evidence.access import access_by_address

    assert access_by_address(
        [
            {"url": FILING, "access": "excerpt"},
            {"url": "https://other.example.org/x", "access": "copied", "given_urls": [FILING]},
            {"url": FILING, "access": "read"},
        ]
    ) == {FILING: "read", "https://other.example.org/x": "copied"}
    for damaged in (None, "read", {"url": FILING, "access": "read"}, [1, "x", {"access": "read"}]):
        assert access_by_address(damaged) == {}
    assert access_by_address([{"url": FILING, "access": "skimmed"}]) == {}


def test_an_artifacts_citations_state_how_far_their_sources_were_reached_too() -> None:
    stored = store_answer_result(
        answer="Artifact ready.",
        contexts={},
        sources=[],
        evidence_images=[],
        trace={},
        image_descriptions=[],
        artifact_sources={"artifact-report": [_cited("1", FILING)]},
        source_access=[SourceAccess(FILING, "res-1", "copied")],
    )

    (source,) = project_artifact_sources(stored, resource_id="artifact-report", reader=reader_of())

    assert source.access == "copied"


def test_the_web_states_how_far_each_source_was_reached_and_leaves_the_key_out_when_it_cannot() -> (
    None
):
    from dlightrag.adapters.http.browser.presentation import build_answer_presentation

    def presented(access: list[SourceAccess]) -> list[dict[str, object]]:
        stored = store_answer_result(
            answer="Answer [1] [2].",
            contexts={},
            sources=[_cited("1", FILING), _cited("2", AT_HOME)],
            evidence_images=[],
            trace={},
            image_descriptions=[],
            source_access=access,
        )
        projected = project_answer_result(stored, reader=reader_of())
        presentation = build_answer_presentation(
            answer=projected["answer"],
            sources=projected["sources"],
            evidence_images=projected["evidence_images"],
        )
        return [source.model_dump() for source in presentation.sources]

    recorded = presented([SourceAccess(FILING, "res-1", "copied")])
    unrecorded = presented([])

    assert [source.get("access") for source in recorded] == ["copied", None]
    assert all("access" not in source for source in unrecorded)
    assert "access" not in recorded[1]
