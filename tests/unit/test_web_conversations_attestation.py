# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The history surface carries the Attestation record the live Answer published.

The record was derived for the Artifact list, the presentation and the byte routes, and the
conversation-history listing -- what a browser loads when a conversation is reopened -- arrived
without it, so a reader who came back saw a card that said nothing about whether any Skill stood
behind the file. These pin the two seams that close that: the projection stamps the record its
caller derived, and the route derives for exactly the turns that published something.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dlightrag.adapters.http.browser import conversations as projection
from dlightrag.adapters.http.browser.routes import conversations as route
from dlightrag.application.provenance import (
    ArtifactAttestation,
    MissingRead,
    RunAttestationCache,
    stamp_when_publishing,
)
from tests.support.reader_gate import reader_of


def _attested() -> ArtifactAttestation:
    return ArtifactAttestation(
        status="attested", skill="sealed-report", verifier="scripts/validate_model.py"
    )


def _turn(
    run_id: str, *, status: str = "succeeded", result: Any = None, trimmed: bool = False
) -> Any:
    return SimpleNamespace(
        turn_id=f"turn-{run_id}",
        run=SimpleNamespace(
            run_id=run_id,
            status=status,
            result=result,
            events_trimmed_at="2026-10-15T00:00:00Z" if trimmed else None,
        ),
    )


def _page(*turns: Any, independent: bool = False) -> Any:
    return SimpleNamespace(
        conversation=SimpleNamespace(independent=independent),
        turns=turns,
        commands=(),
        messages=(),
        next_cursor=None,
        fetched_rows=len(turns),
    )


def test_the_projection_stamps_the_record_its_caller_derived(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run absent from the records map renders as before; a run present in it is stamped."""
    seen: list[dict[str, Any]] = []

    def capture(turn: Any, **kwargs: Any) -> Any:
        seen.append({"run_id": turn.run.run_id, **kwargs})
        return SimpleNamespace(turn_id=turn.turn_id)

    monkeypatch.setattr(projection, "project_conversation_turn", capture)
    monkeypatch.setattr(projection, "_head_summary", lambda *_, **__: SimpleNamespace())
    # The transport model is built from the turns this test stands in for; recording the call is the
    # assertion, so the model itself is not the subject here.
    built: list[Any] = []
    monkeypatch.setattr(
        projection, "ConversationHistory", lambda **kwargs: built.append(kwargs) or kwargs
    )

    projection.project_conversation_history(
        _page(_turn("run-1"), _turn("run-2")),
        attestations={"run-1": _attested()},
        reader=reader_of(),
    )
    assert [turn.turn_id for turn in built[0]["turns"]] == ["turn-run-1", "turn-run-2"]

    assert [entry["run_id"] for entry in seen] == ["run-1", "run-2"]
    assert seen[0]["attestation"] == _attested()
    assert seen[1]["attestation"] is None


@pytest.mark.asyncio
async def test_the_route_derives_only_for_runs_that_published_artifacts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One derivation per Artifact-publishing Run: a page of chatter costs nothing."""
    derived: list[str] = []

    cache = RunAttestationCache()

    async def fake_attestation(**kwargs: Any) -> ArtifactAttestation:
        derived.append(kwargs["run_id"])
        assert kwargs["records_pruned"] is True  # the caller's own trim knowledge travels
        assert kwargs["cache"] is cache
        return _attested()

    monkeypatch.setattr(route, "run_attestation", fake_attestation)
    monkeypatch.setattr(route, "owner_id_from_user", lambda _: "owner-1")
    monkeypatch.setattr(
        route,
        "get_application",
        lambda _: SimpleNamespace(
            config=SimpleNamespace(), runs=SimpleNamespace(), attestation_cache=cache
        ),
    )
    request = SimpleNamespace(state=SimpleNamespace(user_context=None))
    page = _page(
        _turn("published", result={"artifacts": [{"resource_id": "r1"}]}, trimmed=True),
        _turn("chatter", result={"answer": "no artifacts"}),
        _turn("queued", status="running", result=None),
        _turn("nothing-published", result={}),
    )

    # Stand-ins for the request and the page: this test is about which Runs are derived for.
    records = await route._turn_attestations(cast(Any, request), cast(Any, page))

    assert derived == ["published"]
    assert records == {"published": _attested()}


def test_a_reopened_conversation_shows_the_reads_the_live_answer_showed() -> None:
    """The history projection stamps through the one seam, so a skipped read survives a reload.

    A Skill that declares no verifier publishes no record, except that this Run left a declared
    read unread: the reader who comes back is owed the same line the live Answer drew.
    """
    projected = {"artifacts": [{"resource_id": "r1", "status": "available"}]}
    skipped = ArtifactAttestation(
        status="unattested",
        skill="interactive-html",
        reason="skill_has_no_verifier_contract",
        required_reads_missing=(
            MissingRead(
                skill="interactive-html",
                paths=("references/example-brief.html",),
                when="before writing the fragment",
            ),
        ),
    )

    marked = stamp_when_publishing(projected, attestation=skipped)
    quiet = stamp_when_publishing(
        projected, attestation=replace(skipped, required_reads_missing=())
    )

    assert marked["artifacts"][0]["attestation"]["required_reads_missing"] == [
        {
            "skill": "interactive-html",
            "paths": ["references/example-brief.html"],
            "when": "before writing the fragment",
        }
    ]
    assert quiet["artifacts"][0]["attestation"] is None


def test_the_history_states_whether_the_conversation_began_independent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(projection, "project_conversation_turn", lambda turn, **_: turn)
    monkeypatch.setattr(projection, "_head_summary", lambda *_, **__: SimpleNamespace())
    built: list[Any] = []
    monkeypatch.setattr(
        projection, "ConversationHistory", lambda **kwargs: built.append(kwargs) or kwargs
    )

    for independent in (True, False):
        projection.project_conversation_history(
            _page(_turn("run-1"), independent=independent), reader=reader_of()
        )

    assert [fields["independent"] for fields in built] == [True, False]


def test_the_web_shows_a_message_and_the_title_it_came_from_through_the_readers_view() -> None:
    from datetime import UTC, datetime

    from dlightrag.application.web_conversations.models import (
        ConversationHead,
        ConversationHistoryPage,
        ConversationMessage,
    )
    from dlightrag.engine.agent.skill_protection import MASK_PLACEHOLDER, ReaderView
    from tests.unit.test_conversation_transcript import INDEX, PROTECTED

    now = datetime(2026, 12, 1, tzinfo=UTC)
    page = ConversationHistoryPage(
        conversation=ConversationHead(
            principal_id="owner",
            conversation_id="6f1c0c1e-3b0a-4c43-9d57-1f1f6f0b7a11",
            content_revision=3,
            title="T",
            created_at=now,
            updated_at=now,
            agent_session_id="6f1c0c1e-3b0a-4c43-9d57-1f1f6f0b7a11",
            agent_lane_id="main",
        ),
        turns=(),
        commands=(),
        messages=(
            ConversationMessage(
                message_id="m-1",
                sequence=2,
                direction="received",
                other_conversation_id=None,
                other_title=f"About {PROTECTED}",
                text=f"I read: {PROTECTED}",
                wake=False,
                chain_step=1,
                created_at=now,
            ),
        ),
        next_cursor=None,
        fetched_rows=1,
    )

    masked = projection.project_conversation_history(
        page, reader=ReaderView(mask=INDEX.mask, index=INDEX)
    )
    whole = projection.project_conversation_history(page, reader=ReaderView.administrator())

    (shown,) = masked.messages
    assert PROTECTED not in shown.text and MASK_PLACEHOLDER in shown.text
    assert shown.other_title is not None and PROTECTED not in shown.other_title
    assert PROTECTED in whole.messages[0].text
