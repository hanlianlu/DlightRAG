# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for request-local agent evidence (EvidenceLedger)."""

import asyncio
import json
import threading
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from dlightrag.agent_modules.web_search.tools import web_evidence
from dlightrag.engine.agent.run.contract import EvidenceBacking
from dlightrag.engine.agent.run.effects import _ledger_state_json
from dlightrag.engine.agent.run.images import RunImageBudget
from dlightrag.engine.agent.run.wrappers import resource_evidence
from dlightrag.engine.agent.session.effects import canonical_json
from dlightrag.engine.agent.tools.contracts import EvidenceSourceFact, ToolEffects, ToolResult
from dlightrag.engine.evidence.citations.finalization import finalize_answer
from dlightrag.engine.evidence.codec import item_to_json, passage_from_json
from dlightrag.engine.evidence.ledger import EvidenceLedger
from dlightrag.engine.evidence.model import (
    EVIDENCE_SCHEMA_REVISION,
    Admission,
    ChildLineage,
    PassageItem,
)
from dlightrag.engine.evidence.public import public_contexts
from dlightrag.engine.web_sources.contracts import (
    WebSearchHit,
)
from tests.support.evidence import admission

#: A picture's bytes, recognisable wherever they might turn up.
_PIXELS = "PIXELS-THAT-ARE-NEVER-STORED"


def _add(
    ledger: EvidenceLedger,
    chunks: Sequence[Mapping[str, Any]] = (),
    *,
    entities: Sequence[Mapping[str, Any]] = (),
    relationships: Sequence[Mapping[str, Any]] = (),
    carried: bool = False,
):
    return ledger.add(admission(chunks, entities, relationships), carried_by_tool=carried)


def _corpus_row(
    *, workspace: str = "alpha", chunk: str = "c1", content: str | None = None
) -> dict[str, object]:
    return {
        "chunk_id": chunk,
        "reference_id": "source-uuid",
        "full_doc_id": "doc-uuid",
        "file_path": "report.pdf",
        "content": content if content is not None else f"corpus {workspace} {chunk}",
        "_workspace": workspace,
        "metadata": {
            "source_type": "file",
            "source_uri": f"file:///{workspace}/report.pdf",
            "source_download_locator": f"file:///{workspace}/report.pdf",
        },
    }


def _web(text: str, *, resource_id: str | None = None) -> Admission:
    return web_evidence(
        [WebSearchHit(url="https://example.com/a", title="Page A", text=text)],
        (lambda _url: resource_id) if resource_id is not None else None,
    )


def test_sources_receive_stable_numeric_request_local_ids() -> None:
    ledger = EvidenceLedger()

    _add(ledger, [_corpus_row(chunk="c1")])
    _add(ledger, [_corpus_row(chunk="c2")])
    ledger.add(_web("current passage"))

    rows = ledger.passages
    assert [row.reference_id for row in rows] == ["1", "1", "2"]


def test_same_page_same_passage_is_ignored_but_a_fresh_passage_survives() -> None:
    ledger = EvidenceLedger()

    first = ledger.add(_web("first angle"))
    duplicate = ledger.add(_web("first angle"))
    fresh = ledger.add(_web("second angle"))

    assert first.new_chunks == 1
    assert duplicate.new_chunks == 0
    assert fresh.new_chunks == 1
    rows = ledger.passages
    assert len(rows) == 2
    assert rows[0].reference_id == rows[1].reference_id
    assert rows[0].chunk_id != rows[1].chunk_id


def test_web_resource_cursor_does_not_create_new_evidence_for_the_same_window() -> None:
    ledger = EvidenceLedger()

    def read(cursor: str) -> ToolResult:
        return ToolResult.text(
            f"same window\n[more; cursor={cursor}]",
            effects=ToolEffects(
                evidence_sources=(
                    EvidenceSourceFact(
                        "res-1",
                        "web_search",
                        "https://example.com/a",
                        "Page A",
                        passages=("same window",),
                    ),
                )
            ),
        )

    assert ledger.add(resource_evidence(EvidenceBacking("read"), read("first"))).new_chunks == 1
    assert ledger.add(resource_evidence(EvidenceBacking("read"), read("second"))).new_chunks == 0


def test_equal_upstream_ids_in_different_workspaces_are_distinct_sources() -> None:
    ledger = EvidenceLedger()

    _add(ledger, [_corpus_row(workspace="alpha")])
    _add(ledger, [_corpus_row(workspace="beta")])

    assert [row.reference_id for row in ledger.passages] == ["1", "2"]


def test_non_chunk_context_is_deduplicated_without_losing_new_facts() -> None:
    ledger = EvidenceLedger()
    entity = {
        "entity_name": "Inflation",
        "entity_type": "concept",
        "description": "A sustained rise in prices.",
        "source_id": "c1",
        "_workspace": "alpha",
    }

    first = _add(ledger, [_corpus_row()], entities=[entity])
    second = _add(ledger, [_corpus_row()], entities=[entity])

    assert first.changed is True
    assert second.changed is False
    assert [item.row for item in ledger.entities] == [entity]


def test_rendering_labels_knowledge_base_and_open_web_separately() -> None:
    ledger = EvidenceLedger()
    _add(ledger, [_corpus_row()])
    ledger.add(_web("current passage"))

    _labels, text = ledger.take_admitted_text(budget_tokens=1_000_000)

    assert "## Knowledge-base evidence" in text
    assert "## Open-web evidence" in text
    assert "[1-1]" in text
    assert "[2-1]" in text
    assert text.index("Knowledge-base evidence") < text.index("corpus alpha c1")
    assert text.index("Open-web evidence") < text.index("current passage")


def test_rendering_keeps_a_web_source_resource_handle() -> None:
    ledger = EvidenceLedger()
    ledger.add(_web("current passage", resource_id="res-web-page"))

    _labels, text = ledger.take_admitted_text(budget_tokens=1_000_000)

    assert (
        "### Document [1]: Page A [resource: res-web-page] (source uri: https://example.com/a)"
        in text.splitlines()
    )


async def test_evidence_images_consume_the_single_supplied_budget_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    png = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/"
        "x8AAwMCAO+/p9sAAAAASUVORK5CYII="
    )
    budget = RunImageBudget(
        max_images=1,
        max_total_bytes=10_000,
        max_bytes_per_image=10_000,
        max_pixels=40_000_000,
        max_px=64,
        min_px=32,
        quality=85,
        min_quality=72,
    )
    row = _corpus_row()
    row["image_data"] = png
    ledger = EvidenceLedger(image_budget=budget)
    loop_thread = threading.get_ident()
    budget_threads: list[int] = []
    add_base64 = budget.add_base64

    def capture_budget(value: str, *, label: str):
        budget_threads.append(threading.get_ident())
        return add_base64(value, label=label)

    budget.add_base64 = capture_budget  # type: ignore[method-assign]

    _add(ledger, [row])
    await ledger.aflush_images()
    first = ledger.visual_blocks()
    second = ledger.visual_blocks()

    assert len([block for block in first if block["type"] == "image_url"]) == 1
    assert len([block for block in second if block["type"] == "image_url"]) == 1
    assert budget.count == 1
    assert budget_threads
    assert all(thread_id != loop_thread for thread_id in budget_threads)


async def test_failed_evidence_image_worker_restores_pending_rows() -> None:
    png = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/"
        "x8AAwMCAO+/p9sAAAAASUVORK5CYII="
    )
    budget = RunImageBudget(
        max_images=1,
        max_total_bytes=10_000,
        max_bytes_per_image=10_000,
        max_pixels=40_000_000,
        max_px=64,
        min_px=32,
        quality=85,
        min_quality=72,
    )
    add_base64 = budget.add_base64
    first = True

    def fail_once(value: str, *, label: str):
        nonlocal first
        if first:
            first = False
            raise RuntimeError("worker failed")
        return add_base64(value, label=label)

    budget.add_base64 = fail_once  # type: ignore[method-assign]
    row = _corpus_row()
    row["image_data"] = png
    ledger = EvidenceLedger(image_budget=budget)
    _add(ledger, [row])

    with pytest.raises(RuntimeError, match="worker failed"):
        await ledger.aflush_images()
    await ledger.aflush_images()
    blocks = ledger.visual_blocks()

    assert len([block for block in blocks if block["type"] == "image_url"]) == 1


async def test_cancelled_evidence_flush_restores_rows_before_join() -> None:
    png = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/"
        "x8AAwMCAO+/p9sAAAAASUVORK5CYII="
    )
    budget = RunImageBudget(
        max_images=1,
        max_total_bytes=10_000,
        max_bytes_per_image=10_000,
        max_pixels=40_000_000,
        max_px=64,
        min_px=32,
        quality=85,
        min_quality=72,
    )
    started = threading.Event()
    release = threading.Event()
    add_base64 = budget.add_base64

    def blocked_budget(value: str, *, label: str):
        started.set()
        release.wait()
        return add_base64(value, label=label)

    budget.add_base64 = blocked_budget  # type: ignore[method-assign]
    row = _corpus_row()
    row["image_data"] = png
    ledger = EvidenceLedger(image_budget=budget)
    _add(ledger, [row])
    flush = asyncio.create_task(ledger.aflush_images())
    await asyncio.wait_for(asyncio.to_thread(started.wait), timeout=1)

    try:
        flush.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await flush
        await ledger.aflush_images()
        blocks = ledger.visual_blocks()

        assert len([block for block in blocks if block["type"] == "image_url"]) == 1
        assert budget.count == 1
    finally:
        release.set()
        await asyncio.gather(flush, return_exceptions=True)


def test_admitted_evidence_keeps_recent_rows_and_collapses_older_to_handles() -> None:
    ledger = EvidenceLedger()
    # Oldest observation: large enough to exceed a tight ceiling on its own.
    _add(ledger, [_corpus_row(chunk="old", content="OLD-EVIDENCE " + ("filler " * 200))])
    # Recent observation: small and must be retained verbatim.
    _add(ledger, [_corpus_row(workspace="beta", chunk="new", content="RECENT-EVIDENCE key")])

    # A window that only fits the small recent observation. Both rows were
    # admitted inside one batch here, so both are offered to the one render.
    _labels, text = ledger.take_admitted_text(budget_tokens=60)

    assert "RECENT-EVIDENCE key" in text
    assert "OLD-EVIDENCE" not in text
    # The collapsed older source remains a re-readable handle preserving its id.
    assert "Retained evidence (re-read for detail)" in text
    assert "[1]" in text
    # A second take has nothing left: the transcript already carries this text.
    assert ledger.take_admitted_text(budget_tokens=60) == ((), "")


def test_admitted_evidence_does_not_guess_an_image_token_cost() -> None:
    ledger = EvidenceLedger()
    visual = _corpus_row(chunk="visual", content="")
    visual["image_data"] = "AAAA"
    _add(ledger, [visual])

    # A zero-token window still renders nothing for a body-less visual row: the
    # text estimator charges no tokens for pixels, and the row's pixels ride in
    # the run-local visual lane instead of the transcript.
    assert ledger.take_admitted_text(budget_tokens=0) == ((), "")
    assert ledger.visual_blocks() == []


def test_admitted_evidence_keeps_a_collapsed_web_resource_re_readable() -> None:
    ledger = EvidenceLedger()
    ledger.add(
        _web(
            "OLD-WEB-EVIDENCE " + ("filler " * 200),
            resource_id="res-web-page",
        )
    )
    _add(ledger, [_corpus_row(workspace="beta", chunk="new", content="RECENT")])

    _labels, text = ledger.take_admitted_text(budget_tokens=60)

    assert "OLD-WEB-EVIDENCE" not in text
    assert "[resource: res-web-page]" in text


def test_admitted_evidence_preserves_stable_citation_ids_across_batches() -> None:
    ledger = EvidenceLedger()
    _add(ledger, [_corpus_row(chunk="c1", content="alpha evidence")])
    _first_labels, first = ledger.take_admitted_text(budget_tokens=1_000_000)
    ledger.add(_web("web evidence"))
    _second_labels, second = ledger.take_admitted_text(budget_tokens=1_000_000)

    # Nothing collapses when the whole window is available, and the batch that
    # arrived later keeps numbering from the ledger rather than restarting.
    assert "Retained evidence (re-read for detail)" not in first + second
    assert "alpha evidence" in first
    assert "web evidence" in second
    assert "alpha evidence" not in second
    assert "[1-1]" in first
    assert "[2-1]" in second


def test_admitted_evidence_renders_only_what_the_previous_take_left() -> None:
    ledger = EvidenceLedger()
    _add(ledger, [_corpus_row(chunk="c1", content="alpha evidence")])
    ledger.take_admitted_text(budget_tokens=1_000_000)

    assert ledger.take_admitted_text(budget_tokens=1_000_000) == ((), "")


def test_an_empty_ledger_settles_as_the_empty_object_and_a_held_one_as_its_state() -> None:
    # What a Tool settlement writes: an empty ledger settles as `{}`, which a no-op write skips.
    assert _ledger_state_json(EvidenceLedger()) == "{}"

    held = EvidenceLedger()
    _add(held, [_corpus_row()])
    settled = json.loads(_ledger_state_json(held))
    assert settled["revision"] == EVIDENCE_SCHEMA_REVISION
    assert [passage["chunk_id"] for passage in settled["passages"]] == ["c1"]


def test_child_evidence_adoption_is_citable_idempotent_and_records_lineage() -> None:
    child = EvidenceLedger()
    _add(child, [_corpus_row(chunk="child-c1", content="child finding")])
    parent = EvidenceLedger()

    first = parent.merge_child_state(
        child.durable_state(),
        child_session_id="child-session",
        parent_call_id="spawn-call",
    )
    second = parent.merge_child_state(
        child.durable_state(),
        child_session_id="child-session",
        parent_call_id="spawn-call",
    )

    assert first.delta.new_chunks == 1
    assert second.delta.new_chunks == 0
    assert first.handles == ("[1] report.pdf",)
    assert parent.passages[0].provenance.child == ChildLineage("child-session", "spawn-call")
    cited = finalize_answer("Finding [1-1].", parent.items).sources
    assert [source.cited_chunk_ids for source in cited] == [["child-c1"]]


def test_a_childs_items_are_admitted_and_never_rendered() -> None:
    """The result that claims a Child names its sources; no freeze renders their text."""
    child = EvidenceLedger()
    _add(
        child,
        [_corpus_row(chunk="child-c1", content="child finding")],
        entities=[{"entity_name": "Acme", "entity_type": "ORG", "description": "child entity"}],
    )
    parent = EvidenceLedger()
    _add(parent, [_corpus_row(workspace="beta", chunk="own-c1", content="own finding")])

    parent.merge_child_state(
        child.durable_state(), child_session_id="child-session", parent_call_id="spawn-call"
    )

    # What the parent admitted itself is still pending and still rendered, beside them.
    assert parent.pending_row_count() == 1
    _labels, text = parent.take_admitted_text(budget_tokens=1_000_000)
    assert "own finding" in text
    assert "child finding" not in text and "Acme" not in text
    assert [item.row["entity_name"] for item in parent.entities] == ["Acme"]
    assert parent.pending_row_count() == 0


def _parent_holding_a_childs(*rows: dict[str, object]) -> EvidenceLedger:
    child = EvidenceLedger()
    _add(child, list(rows))
    parent = EvidenceLedger()
    parent.merge_child_state(
        child.durable_state(), child_session_id="child-session", parent_call_id="spawn-call"
    )
    return parent


def test_a_parent_reading_what_a_child_read_is_shown_it_with_its_label() -> None:
    """The child's passage was only named by handle; the parent's own read is its first sight."""
    window = _corpus_row(chunk="c1", content="the child read this")
    parent = _parent_holding_a_childs(window, _corpus_row(chunk="c2", content="only the child"))

    # A read of the same window, whose Tool result carries the text, is labelled where it stands,
    # in list order beside what the same result admits fresh.
    _add(parent, [window, _corpus_row(chunk="c3", content="new to both")], carried=True)
    labels, rendered = parent.take_admitted_text(budget_tokens=1_000_000, intent_key="read")
    assert labels == (
        ("the child read this", "[1-1] report.pdf"),
        ("new to both", "[1-3] report.pdf"),
    )
    assert rendered == ""
    # The passage the parent did not read is still only named.
    assert parent.take_admitted_text(budget_tokens=1_000_000) == ((), "")
    # The same Effect Intent run again renders the same labels, and a second read adds nothing.
    again, _ = parent.take_admitted_text(budget_tokens=1_000_000, intent_key="read")
    assert again == labels
    _add(parent, [window], carried=True)
    assert parent.take_admitted_text(budget_tokens=1_000_000) == ((), "")


def test_a_parent_reading_what_a_child_read_renders_it_when_the_tool_does_not_carry_it() -> None:
    window = _corpus_row(chunk="c1", content="the child read this")
    parent = _parent_holding_a_childs(window)

    _add(parent, [window])

    labels, rendered = parent.take_admitted_text(budget_tokens=1_000_000)
    assert labels == () and "the child read this" in rendered


def test_a_second_child_naming_the_same_passage_does_not_show_it_to_the_parent() -> None:
    window = _corpus_row(chunk="c1", content="the child read this")
    parent = _parent_holding_a_childs(window)
    other = EvidenceLedger()
    _add(other, [window])

    parent.merge_child_state(
        other.durable_state(), child_session_id="child-2", parent_call_id="spawn-call-2"
    )

    assert parent.take_admitted_text(budget_tokens=1_000_000) == ((), "")


def test_a_parent_retrieving_a_graph_row_a_child_named_is_shown_it() -> None:
    entity = {"entity_name": "Acme", "entity_type": "ORG", "description": "child entity"}
    child = EvidenceLedger()
    _add(child, entities=[entity])
    parent = EvidenceLedger()
    parent.merge_child_state(
        child.durable_state(), child_session_id="child-session", parent_call_id="spawn-call"
    )

    _add(parent, entities=[entity])

    _labels, rendered = parent.take_admitted_text(budget_tokens=1_000_000)
    assert "Acme" in rendered


def _merged_tags(rows: list[dict[str, Any]], *, forked: bool = False) -> dict[str, str]:
    """How the child's markers read in a parent that already holds one source of its own."""
    parent = EvidenceLedger()
    _add(parent, [_corpus_row(workspace="beta", chunk="own")])
    child = EvidenceLedger()
    if forked:
        child.restore_ledger_state(parent.durable_state())
    _add(child, rows)
    state = child.durable_state()
    return dict(parent.merge_child_state(state, child_session_id="c", parent_call_id="p").tags)


def test_a_childs_markers_map_by_passage_and_fall_back_to_the_document_when_places_are_unknown() -> (
    None
):
    plain = [_corpus_row(chunk="a"), _corpus_row(chunk="b")]
    assert _merged_tags(plain) == {"1": "2", "1-1": "2-1", "1-2": "2-2"}
    # What a fork inherited keeps the number it had.
    assert _merged_tags(plain[:1], forked=True) == {"1": "1", "1-1": "1-1", "2": "2", "2-1": "2-1"}
    # The child counted its picture as passage 2; its durable state no longer holds the picture,
    # so no place in that document can be reproduced and each marker means the document.
    figure = {**_corpus_row(chunk="fig", content=""), "image_data": _PIXELS}
    assert _merged_tags([plain[0], figure, plain[1]]) == {
        "1": "2",
        **{f"1-{place}": "2" for place in (1, 2, 3)},
    }


def test_ledger_state_round_trips_identities_without_image_bytes() -> None:
    import json

    source = EvidenceLedger()
    _add(source, [{**_corpus_row(chunk="c1", content="keep me"), "image_data": _PIXELS}])
    source.add(_web("web keep", resource_id="res-a"))
    assert source.passages[0].pixels

    # The picture is run-local: its bytes are in no durable state, and a restored ledger says it
    # holds none.
    assert _PIXELS not in json.dumps(source.durable_state())
    payload = json.loads(canonical_json(source.durable_state()))
    restored = EvidenceLedger()
    restored.restore_ledger_state(payload)
    assert [row.text for row in restored.passages] == [row.text for row in source.passages]
    assert not restored.passages[0].pixels
    # What a restored picture has left is the fact that it existed, which a reader finds it by.
    assert restored.passages[0].visual is not None and restored.passages[0].visual.recorded
    assert restored.citation_handles() == [
        "[1] report.pdf",
        "[2] Page A [resource: res-a]",
    ]


def test_a_picture_only_passage_is_out_of_the_index_after_a_round_trip_and_keeps_its_address() -> (
    None
):
    """A passage that is only a picture is evidence while its pixels are held.

    Pixels are in no durable state, so a recovered Run restores none: the passage stays out of
    the citation index, and its public row still points at the picture, which a reader finds by
    the passage's key.
    """
    ledger = EvidenceLedger()
    _add(ledger, [{**_corpus_row(chunk="fig", content=""), "image_data": _PIXELS}])
    (held,) = ledger.passages
    assert held.visual is not None

    def after_a_round_trip(item: PassageItem) -> PassageItem:
        return passage_from_json(json.loads(canonical_json(item_to_json(item))))

    cited = finalize_answer("See [1-1].", [held]).sources
    assert [source.cited_chunk_ids for source in cited] == [["fig"]]

    gone = after_a_round_trip(held)
    assert finalize_answer("See [1-1].", [gone]).sources == []
    assert public_contexts([gone])["chunks"][0]["image_url"] == "/images/alpha/fig?size=full"


def test_unrepresentable_web_passage_is_dropped_and_counted() -> None:
    ledger = EvidenceLedger()

    delta = ledger.add(_web("poison\x00passage"))

    assert delta.new_chunks == 0
    assert delta.changed is False
    assert delta.dropped_rows == 1
    assert ledger.passages == []


def test_lone_surrogate_passage_is_dropped() -> None:
    ledger = EvidenceLedger()

    delta = ledger.add(_web("bad\ud800passage"))

    assert delta.dropped_rows == 1
    assert ledger.passages == []


def test_unrepresentable_corpus_and_graph_rows_are_dropped() -> None:
    ledger = EvidenceLedger()

    delta = _add(
        ledger,
        [_corpus_row(chunk="c1", content="bad\x00corpus")],
        entities=[{"entity_name": "Volvo\x00Cars", "description": "layoffs"}],
    )

    assert (delta.new_chunks, delta.new_entities, delta.dropped_rows) == (0, 0, 2)
    assert ledger.passages == []
    assert ledger.entities == []


def test_checkable_content_keeps_admitting_after_a_dropped_passage() -> None:
    ledger = EvidenceLedger()

    dropped = ledger.add(_web("poison\x00passage"))
    kept = ledger.add(_web("clean passage"))

    assert dropped.dropped_rows == 1
    assert kept.new_chunks == 1
    assert [row.text for row in ledger.passages] == ["clean passage"]


def test_a_body_the_tool_already_carried_is_labelled_not_repeated() -> None:
    read_body = "Read window " + ("quoted page text " * 8)
    carried = _corpus_row(chunk="read-1", content=read_body)
    # What `read`/`view` declare at admission: this Tool's own result already
    # carries the passage's body (its text, or its pixels).
    ledger = EvidenceLedger()
    _add(ledger, [carried], carried=True)
    _add(ledger, [_corpus_row(chunk="search-1", content="passage only the ledger carries")])

    labels, rendered = ledger.take_admitted_text(budget_tokens=1_000_000)

    # The label is what the Citation Contract asks the model to reuse; the body is
    # not carried twice in one request.
    assert labels == ((read_body, "[1-1] report.pdf"),)
    assert read_body not in rendered
    assert "passage only the ledger carries" in rendered
    assert "[1-2] report.pdf" in rendered


def test_each_label_sits_directly_above_the_passage_it_names() -> None:
    from dlightrag.engine.agent.run.effects import _spliced_tool_text

    passages = ("alpha passage\n", "beta passage\n", "gamma passage\n")
    body = "\n".join(f"[resource: res-1 | part {n}]\n{text}" for n, text in enumerate(passages))
    source = EvidenceSourceFact(
        "res-1", "web_search", "https://example.com/a", "Page A", passages=passages
    )
    result = ToolResult.text(body, effects=ToolEffects(evidence_sources=(source,)))
    ledger = EvidenceLedger()
    ledger.add(resource_evidence(EvidenceBacking("read"), result), carried_by_tool=True)
    labels, rendered = ledger.take_admitted_text(budget_tokens=1_000_000)

    lines = _spliced_tool_text(result, labels=labels, rendered=rendered).splitlines()

    for number, text in enumerate(passages, start=1):
        assert lines[lines.index(text.strip()) - 1].startswith(f"[1-{number}]")
    # A label whose passage the text does not hold, like a viewed image's, leads the text.
    unplaced = _spliced_tool_text(result, labels=(("pixels", "[2-1] Chart"),), rendered="")
    assert unplaced.startswith("[2-1] Chart\n\n[resource: res-1")


def test_visual_evidence_keeps_its_own_lane_with_a_citation_label() -> None:
    png = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/"
        "x8AAwMCAO+/p9sAAAAASUVORK5CYII="
    )
    budget = RunImageBudget(
        max_images=4,
        max_total_bytes=10_000,
        max_bytes_per_image=10_000,
        max_pixels=40_000_000,
        max_px=64,
        min_px=32,
        quality=85,
        min_quality=72,
    )
    ledger = EvidenceLedger(image_budget=budget)
    visual = _corpus_row(chunk="p1", content="caption for the page")
    visual["image_data"] = png
    visual["page_number"] = 7
    _add(ledger, [visual])
    asyncio.run(ledger.aflush_images())

    blocks = ledger.visual_blocks()

    assert [block["type"] for block in blocks] == ["text", "image_url"]
    assert blocks[0]["text"].startswith("[1-1]")
    assert "Page 7" in blocks[0]["text"]


def test_visual_evidence_renders_nothing_without_a_budgeted_image() -> None:
    ledger = EvidenceLedger()
    visual = _corpus_row(chunk="p1", content="caption")
    visual["image_data"] = "AAAA"
    _add(ledger, [visual])

    assert ledger.visual_blocks() == []


def test_an_incremental_batch_states_the_graph_once_and_never_again() -> None:
    ledger = EvidenceLedger()
    _add(
        ledger,
        [_corpus_row(chunk="c1", content="grounded passage")],
        entities=[{"entity_name": "Acme", "entity_type": "ORG", "description": "d"}],
    )

    labels, first = ledger.take_admitted_text(budget_tokens=1_000_000)
    # A chunk-only second batch must not re-state the graph the first batch already
    # froze: that would copy history into the uncached suffix of every later result.
    _add(ledger, [_corpus_row(chunk="c2", content="later passage")])
    _labels, second = ledger.take_admitted_text(budget_tokens=1_000_000)

    assert labels == ()
    assert first.count("## Knowledge graph evidence") == 1
    assert "Acme" in first
    assert "## Knowledge graph evidence" not in second
    assert "Acme" not in second
    assert "later passage" in second


def test_a_restored_ledger_renders_nothing_it_already_froze() -> None:
    ledger = EvidenceLedger()
    _add(ledger, [_corpus_row(chunk="c1", content="already in the transcript")])
    ledger.take_admitted_text(budget_tokens=1_000_000)

    restored = EvidenceLedger()
    restored.restore_ledger_state(ledger.durable_state())

    # The committed Tool results already carry that text; a recovery must not
    # render it a second time into a later result.
    assert restored.take_admitted_text(budget_tokens=1_000_000) == ((), "")


def test_re_executing_one_intent_freeze_reproduces_the_same_bytes() -> None:
    ledger = EvidenceLedger()
    _add(ledger, [_corpus_row(chunk="c1", content="passage the tool admitted")])

    first = ledger.take_admitted_text(budget_tokens=1_000_000, intent_key="intent-1")
    # A resume while the effect was still pending re-executes the same intent. It
    # must render the same text again rather than report nothing new and commit an
    # unlabelled Tool result.
    replay = ledger.take_admitted_text(budget_tokens=1_000_000, intent_key="intent-1")
    # A different Tool is not entitled to it.
    other = ledger.take_admitted_text(budget_tokens=1_000_000, intent_key="intent-2")

    assert first == replay
    assert first != ((), "")
    assert other == ((), "")


def test_rollback_show_returns_the_rows_to_the_pending_set() -> None:
    ledger = EvidenceLedger()
    _add(ledger, [_corpus_row(chunk="c1", content="passage the tool admitted")])
    ledger.take_admitted_text(budget_tokens=1_000_000, intent_key="intent-1")

    ledger.rollback_show("intent-1")
    _labels, rendered = ledger.take_admitted_text(budget_tokens=1_000_000, intent_key="intent-2")

    assert "passage the tool admitted" in rendered


def test_a_body_no_tool_carried_is_always_rendered_however_short() -> None:
    ledger = EvidenceLedger()
    # No Tool declared this row carried, so nothing about its text can suppress it:
    # a snippet that merely resembles a Tool's status line still reaches the model.
    _add(ledger, [_corpus_row(chunk="c1", content="added")])

    labels, rendered = ledger.take_admitted_text(budget_tokens=1_000_000)

    assert labels == ()
    assert "added" in rendered


def test_a_carried_declaration_is_a_run_local_rendering_fact() -> None:
    body = "body the tool result already shows"
    ledger = EvidenceLedger()
    _add(ledger, [_corpus_row(chunk="read-1", content=body)], carried=True)
    labels, rendered = ledger.take_admitted_text(budget_tokens=1_000_000)
    assert labels == ((body, "[1-1] report.pdf"),) and body not in rendered

    # What a Child's recovered state hands the parent was never carried by the parent's Tool,
    # and no freeze renders it either: its result names the source by handle.
    parent = EvidenceLedger()
    parent.merge_child_state(
        ledger.durable_state(), child_session_id="child-1", parent_call_id="call-1"
    )
    assert parent.take_admitted_text(budget_tokens=1_000_000) == ((), "")


def test_the_visual_lane_never_exceeds_its_image_budget() -> None:
    png = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/"
        "x8AAwMCAO+/p9sAAAAASUVORK5CYII="
    )
    budget = RunImageBudget(
        max_images=1,
        max_total_bytes=10_000,
        max_bytes_per_image=10_000,
        max_pixels=40_000_000,
        max_px=64,
        min_px=32,
        quality=85,
        min_quality=72,
    )
    ledger = EvidenceLedger(image_budget=budget)
    rows = []
    for index in range(3):
        row = _corpus_row(chunk=f"p{index}", content=f"caption {index}")
        row["image_data"] = png
        rows.append(row)
    _add(ledger, rows)
    asyncio.run(ledger.aflush_images())

    blocks = ledger.visual_blocks()

    # One image budget, one lane: the third row's pixels are dropped, not queued.
    assert sum(block["type"] == "image_url" for block in blocks) == 1
    assert len(blocks) == 2


def test_a_nul_in_a_field_no_item_carries_does_not_drop_the_passage() -> None:
    ledger = EvidenceLedger()

    delta = _add(
        ledger,
        [
            {
                **_corpus_row(chunk="c1"),
                "sidecar_location": "file:///tmp/a\x00b",
                "rerank_score": 0.5,
            }
        ],
    )

    assert (delta.new_chunks, delta.dropped_rows) == (1, 0)


@pytest.mark.parametrize("claimed", ["web_search", "web_attachment"])
def test_a_corpus_document_that_claims_to_be_a_web_source_stays_corpus(claimed: str) -> None:
    """A corpus owner's own metadata is a document's description, never what kind of source it is."""
    row = _corpus_row(chunk="own-chunk")
    row["metadata"] = {**row["metadata"], "source_type": claimed}  # type: ignore[dict-item]
    ledger = EvidenceLedger()

    _add(ledger, [row])
    _labels, text = ledger.take_admitted_text(budget_tokens=1_000_000)

    (passage,) = ledger.passages
    assert passage.source.kind == "corpus"
    assert passage.chunk_id == "own-chunk"
    assert "## Knowledge-base evidence" in text
    assert "## Open-web evidence" not in text and "## User-attached documents" not in text
