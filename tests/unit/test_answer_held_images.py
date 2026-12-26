# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a Run looked at reaches the Answer, through the one placement grammar it already had.

A Run holds the images it read -- screenshots, and the pictures it viewed on the pages it
fetched. Before this, an Answer could only ever draw an Evidence Image that retrieval had selected
for a cited corpus chunk, so on an empty corpus a Run could read a dozen photographs and place none
of them: the Model's only remaining move was to describe the pictures in prose, which is what one
reported Answer did three turns in a row. These tests pin the rule that closed that gap, and pin it
at the two seams that decide it: what the Run admits, and how a transport addresses it.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dlightrag.adapters.http.browser.presentation import build_answer_presentation
from dlightrag.application.answer.results import project_answer_result, store_answer_result
from dlightrag.engine.agent.run.execution.restore import RestoreStore, hold_placed_images
from dlightrag.engine.agent.run.resources.lineage import (
    LINEAGE_ADOPTION_KIND,
    LineageResourceBytes,
)
from dlightrag.engine.agent.run.resources.registry import ResourceEffectOwner
from dlightrag.engine.agent.tools.contracts import ResourceAttachmentBytes
from dlightrag.engine.evidence.citations.media import (
    held_evidence_images,
    held_image_placement,
    placed_image_ids,
)
from dlightrag.engine.runtime.coordinator import RunSession
from dlightrag.engine.runtime.records import RunFetchedResource
from tests.support.reader_gate import reader_of

_RUN_ID = "0199a0a0-0000-7000-8000-0000000000aa"
#: The id a `view` call advertises: the resource whose bytes a reader's request is answered from --
#: the picture itself, or the rendered representation of a document. It is in the Run's manifest,
#: which is what makes it placeable at all.
#: The id a `view` call advertises for the pixels it prepared, and the id a screenshot carries.
#: Both are durable Run resources; neither is in the Resource registry, which is the point.
_VIEWED = "res-view-fedcba9876543210"
_SHOT = "res-shot-0123456789abcdef"


def _held(answer: str, *held: str, **kwargs: Any) -> list[dict[str, Any]]:
    """What the Answer places of the images the Run holds."""
    return held_evidence_images(placed_image_ids(answer, **kwargs), held=held, run_id=_RUN_ID)


def _stored(answer: str, images: list[dict[str, Any]]) -> dict[str, Any]:
    return store_answer_result(
        answer=answer,
        contexts={},
        sources=[],
        evidence_images=images,
        trace={},
        image_descriptions=[],
    )


def test_a_placed_held_image_becomes_evidence_and_an_unplaced_one_does_not() -> None:
    """Placement is the whole selection rule: the Model names what the reader should see.

    A Run holds every image on every page it read -- logos, thumbnails, furniture -- so admitting
    them all would bury the Answer. An image the Model only looked at costs the reader nothing, and
    one it names is admitted.
    """
    answer = f"Today's picture:\n\n![Rotation Station](evidence:{_VIEWED})\n"

    images = _held(answer, _VIEWED)

    assert [image["id"] for image in images] == [_VIEWED]
    assert images[0]["resource_id"] == _VIEWED
    assert images[0]["workspace"] == ""
    assert images[0]["chunk_id"] == ""


def test_every_held_resource_id_the_answer_names_is_admitted() -> None:
    """A viewed picture and a screenshot are both Resources the Run holds, and both are placeable.

    An earlier cut admitted only ids the Resource registry knew; tool attachments are durable
    resources the registry is never told about, so that gate denied the Answer exactly the images
    the Agent had gone and looked at -- and screenshots permanently, because recovery skips their
    rows when it rebuilds the registry. Whether the bytes exist, and whether this reader may have
    them, is the run-resource route's question, answered against the Run's own rows.
    """
    placed = f"![Viewed](evidence:{_VIEWED})\n![Shot](evidence:{_SHOT})"

    images = _held(placed, _VIEWED, _SHOT)

    assert [image["id"] for image in images] == sorted([_SHOT, _VIEWED])
    assert {image["resource_id"] for image in images} == {_SHOT, _VIEWED}


def test_an_id_named_twice_is_admitted_once() -> None:
    """The same picture placed twice is one Evidence Image with two placements."""
    answer = f"![a](evidence:{_VIEWED})\n\n![b](evidence:{_VIEWED})"

    assert [image["id"] for image in _held(answer, _VIEWED)] == [_VIEWED]


def test_a_marker_the_answer_never_places_admits_nothing() -> None:
    """No marker, no image: an Answer that describes its pictures admits none of them."""
    assert _held("I looked at twelve photographs of the Pantanal.", _VIEWED) == []


def test_a_held_image_is_addressed_on_the_run_resource_route() -> None:
    """The reader gets the bytes the Model looked at, from the route that already serves them.

    Nothing is copied and no second registry is built: the same resource id the Run holds is the
    address the browser asks for, which is also why a surface that serves no such route (MCP keeps
    its calls cookie-free) is left with no address rather than an invented one.
    """
    answer = f"![Shot](evidence:{_VIEWED})"
    stored = _stored(answer, _held(answer, _VIEWED))

    web = project_answer_result(
        stored,
        run_id=_RUN_ID,
        artifact_url_prefix="/web/api/answer",
        run_resource_prefix="/web/api/runs",
        reader=reader_of(),
    )
    assert web["evidence_images"][0]["url"] == f"/web/api/runs/{_RUN_ID}/resources/{_VIEWED}"

    cookieless = project_answer_result(stored, run_id=_RUN_ID, reader=reader_of())
    assert cookieless["evidence_images"][0]["url"] == ""

    # Both provenances keep working: a corpus image is still addressed under its own chunk.
    corpus = _stored("", [])
    corpus["evidence_images"] = [
        {
            "id": "chunk-1",
            "chunk_id": "chunk-1",
            "workspace": "default",
            "source_ref": "1",
            "label": "Page 3",
        }
    ]
    projected = project_answer_result(
        corpus, image_url_prefix="/web/api/images", reader=reader_of()
    )
    assert projected["evidence_images"][0]["url"] == "/web/api/images/default/chunk-1?size=full"


def test_the_web_presentation_places_a_held_image_inline() -> None:
    """End of the path: the marker becomes an inline picture, not a dangling token.

    This is the assertion the reported Answer would have failed. Its turns named pictures in prose
    because a run-held image had no id to name and no route to address; here the same shape of
    answer comes out as one markdown part carrying an inline Evidence Image placement.
    """
    answer = (
        f"## Today\n\n![Rotation Station](evidence:{_VIEWED})\n\nthe wind farm at Tehachapi Pass."
    )
    stored = _stored(answer, _held(answer, _VIEWED))
    projected = project_answer_result(
        stored,
        run_id=_RUN_ID,
        artifact_url_prefix="/web/api/answer",
        run_resource_prefix="/web/api/runs",
        reader=reader_of(),
    )

    presentation = build_answer_presentation(
        answer=projected["answer"],
        sources=projected["sources"],
        evidence_images=projected["evidence_images"],
        artifacts=projected["artifacts"],
        artifact_outcome=projected["artifact_outcome"],
    )

    inline = [part for part in presentation.parts if part.type == "evidence_image" and part.inline]
    assert len(inline) == 1
    image = inline[0].evidence_image
    assert image is not None
    assert image.id == _VIEWED
    assert image.label == "Rotation Station"
    assert image.url == f"/web/api/runs/{_RUN_ID}/resources/{_VIEWED}"
    # Placed inline, so the default Visual Evidence strip does not repeat it below the Answer.
    assert presentation.evidence_images == []


def test_the_tool_advertises_exactly_the_syntax_the_answer_accepts() -> None:
    """The two halves are wired to each other, and this is where a break would show.

    The result of a `view` or a screenshot tells the Model how to place the picture, and the Answer
    stage decides what it may place. If either side drifts -- a different scheme, a label that is
    not the one the reader sees, an id nothing can resolve -- the Model writes a marker that
    resolves to nothing and the reader gets a literal ``![...](...)`` in the Answer. That failure is
    silent, which is why the seam is asserted rather than assumed.
    """
    advertised = held_image_placement(_VIEWED, "Rotation Station")

    assert advertised == f"To show the reader this image: ![Rotation Station](evidence:{_VIEWED})"
    assert [image["id"] for image in _held(advertised, _VIEWED)] == [_VIEWED]


def test_an_id_retrieval_already_claimed_is_not_claimed_again_as_a_held_image() -> None:
    """One ``evidence:`` namespace, two provenances, and the corpus keeps what it claimed.

    A cited chunk's id and a Run-held Resource id are drawn from the same marker syntax, so a
    projection that let both admit one id would carry two records for it -- last one wins -- and
    address the corpus figure on the run-resource route, which answers not-found. A picture that
    rendered inline before would stop rendering, so the split is asserted rather than assumed.
    """
    answer = f"![Page 3](evidence:chunk-9)\n\n![Shot](evidence:{_SHOT})"
    cited = [{"id": "chunk-9", "chunk_id": "chunk-9", "workspace": "default"}]

    held = _held(answer, _SHOT, "chunk-9", cited=cited)

    assert [image["id"] for image in held] == [_SHOT]
    assert "chunk-9" not in {image["id"] for image in held}


def test_an_id_the_run_holds_no_image_for_is_dropped_and_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The Model writes these ids itself, and can write one that names nothing.

    A record for it would be addressed on the run-resource route, which answers not-found, so the
    reader would get a broken image where the Model meant a picture. No record, and one warning
    that names the Run and the ids, is the whole of it.
    """
    invented = "res-view-00000000000000000000000000000000"
    answer = f"![Real](evidence:{_VIEWED})\n\n![Invented](evidence:{invented})"

    with caplog.at_level(logging.WARNING, logger="dlightrag.engine.evidence.citations.media"):
        images = _held(answer, _VIEWED)

    assert [image["id"] for image in images] == [_VIEWED]
    [record] = caplog.records
    assert _RUN_ID in record.getMessage()
    assert invented in record.getMessage()
    assert _VIEWED not in record.getMessage()


def test_an_id_retrieval_claimed_is_not_logged_as_one_the_run_lacks(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Retrieval's own ids are the corpus's to place, so they are no mistake of the Model's."""
    answer = "![Page 3](evidence:chunk-9)"
    cited = [{"id": "chunk-9", "chunk_id": "chunk-9", "workspace": "default"}]

    with caplog.at_level(logging.WARNING, logger="dlightrag.engine.evidence.citations.media"):
        assert _held(answer, cited=cited) == []

    assert caplog.records == []


def test_a_dropped_id_leaves_the_reader_the_alt_text_and_no_broken_image() -> None:
    """With no record, the marker is no placement: the Web presentation draws no slot for it.

    The browser then gets an ``<img>`` with an alt and no source, which reads as its alt text, where
    an image with a source the route cannot serve would have shown a broken-image icon.
    """
    answer = "![Rotation Station](evidence:res-view-00000000000000000000000000000000)"
    stored = _stored(answer, _held(answer, _VIEWED))
    projected = project_answer_result(
        stored,
        run_id=_RUN_ID,
        artifact_url_prefix="/web/api/answer",
        run_resource_prefix="/web/api/runs",
        reader=reader_of(),
    )

    assert projected["evidence_images"] == []
    assert [part["type"] for part in projected["parts"]] == ["markdown"]

    presentation = build_answer_presentation(
        answer=projected["answer"],
        sources=projected["sources"],
        evidence_images=projected["evidence_images"],
        artifacts=projected["artifacts"],
        artifact_outcome=projected["artifact_outcome"],
    )

    assert [part.type for part in presentation.parts] == ["markdown"]
    assert presentation.parts[0].html is not None
    assert 'alt="Rotation Station"' in presentation.parts[0].html
    assert "src=" not in presentation.parts[0].html


class _Rows:
    """What the store says this Run holds, and how often it was asked."""

    def __init__(self, *rows: tuple[str, str, str]) -> None:
        self.reads = 0
        self._rows = tuple(
            RunFetchedResource(
                resource_id=resource_id,
                ordinal=0,
                digest="digest",
                filename=resource_id,
                mime_type=mime_type,
                source_locator=resource_id.encode(),
                capabilities={"resource_kind": kind},
            )
            for resource_id, mime_type, kind in rows
        )

    async def list_fetched_resources(
        self, *, owner_id: str, run_id: str
    ) -> tuple[RunFetchedResource, ...]:
        assert (owner_id, run_id) == ("owner", _RUN_ID)
        self.reads += 1
        return self._rows


class _EarlierTurns:
    """What the Session's earlier turns held, and what this Run recorded of it as its own."""

    def __init__(self, *held: tuple[str, str, str]) -> None:
        self.asked: list[str] = []
        self.recorded: list[tuple[ResourceAttachmentBytes, ResourceEffectOwner | None]] = []
        self._held = {
            resource_id: LineageResourceBytes(
                resource_id=resource_id,
                origin_run_id="an-earlier-run",
                filename="screenshot",
                media_type=mime_type,
                content=resource_id.encode(),
                resource_kind=kind,
            )
            for resource_id, mime_type, kind in held
        }

    async def load(self, resource_id: str) -> LineageResourceBytes | None:
        self.asked.append(resource_id)
        return self._held.get(resource_id)

    async def record(
        self, resources: tuple[ResourceAttachmentBytes, ...], owner: ResourceEffectOwner | None
    ) -> None:
        self.recorded.extend((resource, owner) for resource in resources)


async def _hold(rows: _Rows, *placed: str, lineage: _EarlierTurns | None = None) -> frozenset[str]:
    session = cast(RunSession, SimpleNamespace(owner_id="owner", run_id=_RUN_ID))
    return await hold_placed_images(cast(RestoreStore, rows), session, placed, lineage=lineage)


async def test_a_run_holds_the_images_its_tools_attached_or_it_adopted() -> None:
    """The rows are the ones the run-resource route reads, whichever Session of the Run wrote them.

    A viewed picture, a screenshot, a Child's attachment and an adopted image all count; a fetched
    page's image, a document and a conversion do not, and neither does an image nobody placed.
    """
    rows = _Rows(
        ("res-view-1", "image/png", "tool_attachment"),
        ("res-shot-1", "image/jpeg", "tool_attachment"),
        ("att_model_1", "IMAGE/WEBP", "tool_attachment"),
        ("res-adopted", "image/png", LINEAGE_ADOPTION_KIND),
        ("res-unplaced", "image/png", "tool_attachment"),
        ("res-pdf", "application/pdf", "tool_attachment"),
        ("res-web-image", "image/png", "web"),
        ("res-asset", "image/png", "conversion_asset"),
    )
    placed = ("res-view-1", "res-shot-1", "att_model_1", "res-adopted")

    held = await _hold(rows, *placed, "res-pdf", "res-web-image", "res-asset", "res-invented")

    assert held == set(placed)


async def test_an_image_of_an_earlier_turn_becomes_this_runs_own_where_its_answer_places_it() -> (
    None
):
    """An Answer is kept with what it shows, so the Run that shows an image holds it.

    What could be placed in its own turn can be placed later, under the id it always had; the rest
    of what an earlier turn held is no more an image to place here than it was there.
    """
    earlier = _EarlierTurns(
        ("res-shot-1", "image/png", "tool_attachment"),
        ("res-view-2", "image/jpeg", LINEAGE_ADOPTION_KIND),
        ("res-pdf", "application/pdf", "tool_attachment"),
        ("res-web-image", "image/png", "web"),
        ("artifact-chart", "image/png", "published_artifact"),
    )
    rows = _Rows(("res-view-own", "image/png", "tool_attachment"))
    of_earlier_turns = ("res-shot-1", "res-view-2", "res-pdf", "res-web-image", "artifact-chart")

    held = await _hold(rows, "res-view-own", *of_earlier_turns, "res-invented", lineage=earlier)

    assert held == {"res-view-own", "res-shot-1", "res-view-2"}
    # What this Run holds is not looked for elsewhere.
    assert "res-view-own" not in earlier.asked
    assert [
        (row.resource_id, row.mime_type, row.content, row.resource_kind, owner)
        for row, owner in earlier.recorded
    ] == [
        ("res-shot-1", "image/png", b"res-shot-1", LINEAGE_ADOPTION_KIND, None),
        ("res-view-2", "image/jpeg", b"res-view-2", LINEAGE_ADOPTION_KIND, None),
    ]


async def test_an_answer_that_places_no_image_reads_nothing() -> None:
    rows, earlier = _Rows(("res-view-1", "image/png", "tool_attachment")), _EarlierTurns()

    assert await _hold(rows, lineage=earlier) == frozenset()

    assert (rows.reads, earlier.asked) == (0, [])
