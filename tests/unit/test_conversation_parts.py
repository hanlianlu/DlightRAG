# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a conversation holds besides its record and workspace, as a Run reads it (ADR 0019, ADR 0046).

The files its turns published, the sources its answers cite, its notes and its goal are read from
the same history the Web shows its owner, through the masked reader view; nothing of another owner's
is there, and what is gone from the history is not listed.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from dlightrag.agent_modules.conversations.records import (
    ArtifactReference,
    ConversationGoal,
    ConversationNote,
    ConversationPurpose,
    ConversationSchedule,
)
from dlightrag.application.web_conversations.transcript import OwnerConversationRecords
from tests.support.conversations import NoActivity, NoArtifacts, directory_of
from tests.unit.test_conversation_transcript import (
    CONVERSATION,
    PROTECTED,
    READER,
    FakeStore,
    turn,
)


def artifact(resource_id: str, filename: str, size: int, *, status: str = "available") -> dict:
    return {
        "resource_id": resource_id,
        "filename": filename,
        "media_type": "application/pdf",
        "byte_size": size,
        "status": status,
    }


def source(
    title: str | None,
    uri: str,
    *,
    kind: str | None = "web",
    cited: int = 1,
    workspace: str = "__web_search__",
) -> dict:
    return {
        "id": uri,
        "title": title,
        "type": kind,
        "source_uri": uri,
        "workspace": workspace,
        "cited_chunk_ids": [f"c{number}" for number in range(cited)],
        "chunks": [
            {"chunk_id": f"c{number}", "content": f"text {number}"} for number in range(cited)
        ],
    }


class HeldArtifacts:
    """Published Artifact bytes by Run and resource, which records what it was asked for."""

    def __init__(self, held: dict[tuple[str, str], bytes]) -> None:
        self.held = held
        self.asked: list[tuple[str, str, str]] = []

    async def read(self, *, owner_id: str, run_id: str, resource_id: str) -> bytes | None:
        self.asked.append((owner_id, run_id, resource_id))
        return self.held.get((run_id, resource_id))


def records(
    turns: list[Any],
    *,
    notes: tuple[ConversationNote, ...] = (),
    purpose: ConversationPurpose | None = None,
    artifacts: Any = None,
) -> OwnerConversationRecords:
    return OwnerConversationRecords(
        directory=directory_of(
            owner="owner", conversation=CONVERSATION, notes=notes, purpose=purpose
        ),
        store=FakeStore(turns, []),
        artifacts=artifacts or NoArtifacts(),
        activity=NoActivity(),
        reader=lambda: READER,
    )


async def listed(found: OwnerConversationRecords) -> dict[str, Any]:
    reading = await found.read(owner_id="owner", conversation_id=CONVERSATION, excluding=None)
    assert reading is not None
    return {part.path: part for part in await reading.parts()}


async def test_the_files_its_turns_published_are_listed_by_turn_under_the_names_the_owner_downloads() -> (
    None
):
    parts = await listed(
        records(
            [
                turn(
                    1,
                    "q",
                    "a",
                    stored={
                        "artifacts": [
                            artifact("r1", "report.pdf", 10),
                            artifact("r2", "report.pdf", 20),
                            artifact("r3", "../up/escape.pdf", 30),
                            artifact("r4", "gone.pdf", 40, status="unavailable"),
                        ]
                    },
                ),
                turn(2, "q", "a", stored={"artifacts": [artifact("r5", "report.pdf", 50)]}),
                turn(3, "q", None, status="failed", error="no"),
            ]
        )
    )

    assert {path: part.size for path, part in parts.items()} == {
        "published/turn-1/report.pdf": 10,
        "published/turn-1/report-2.pdf": 20,
        "published/turn-1/up escape.pdf": 30,
        "published/turn-2/report.pdf": 50,
    }
    first = parts["published/turn-1/report.pdf"]
    assert first.text is None and first.artifact == ArtifactReference(
        run_id="00000000-0000-4000-8000-000000000001", resource_id="r1"
    )


async def test_a_published_file_is_read_by_the_owner_that_asks_and_only_while_it_is_available() -> (
    None
):
    run = "00000000-0000-4000-8000-000000000001"
    artifacts = HeldArtifacts({(run, "r1"): b"%PDF"})
    found = records(
        [turn(1, "q", "a", stored={"artifacts": [artifact("r1", "a.pdf", 4)]})],
        artifacts=artifacts,
    )

    assert (
        await found.artifact_bytes(owner_id="owner", artifact=ArtifactReference(run, "r1"))
        == b"%PDF"
    )
    assert artifacts.asked == [("owner", run, "r1")]
    assert (
        await found.artifact_bytes(owner_id="owner", artifact=ArtifactReference(run, "r9")) is None
    )


async def test_the_sources_are_a_block_for_each_turn_that_cited_any_with_nothing_of_their_text() -> (
    None
):
    parts = await listed(
        records(
            [
                turn(
                    1,
                    "q",
                    "a",
                    stored={
                        "sources": [
                            source("Annual | report", "https://example.test/a", cited=2),
                            source(None, "corpus/b.pdf", kind="document", workspace="research"),
                            source(
                                "Brief",
                                "attachment/c.pdf",
                                kind="document",
                                workspace="__attachment__",
                            ),
                            source(PROTECTED, "https://example.test/c"),
                        ],
                        "source_access": [
                            {
                                "url": "https://example.test/a",
                                "resource_id": "r1",
                                "access": "read",
                            },
                            {
                                "url": "https://example.test/c",
                                "resource_id": None,
                                "access": "excerpt",
                            },
                        ],
                    },
                ),
                turn(2, "q", "a"),
                turn(3, "q", "a", stored={"sources": [source("Later", "https://example.test/d")]}),
            ]
        )
    )

    text = parts["sources.md"].text
    assert text is not None
    assert text.startswith(
        "# Sources\n\nEach line: title | address | kind | cited passages | reach."
    )
    assert "\n\n## Turn 1\n\n" in text
    assert (
        "- Annual / report | https://example.test/a | web | 2 cited passages | read in full" in text
    )
    assert (
        "- (untitled) | corpus/b.pdf | document | 1 cited passage | "
        "workspace document (retrieved passages; no read level)\n"
    ) in text
    assert (
        "- Brief | attachment/c.pdf | document | 1 cited passage | attachment (no read level)\n"
        in text
    )
    assert "https://example.test/c | web | 1 cited passage | excerpt only" in text
    assert "https://example.test/d | web | 1 cited passage | not recorded" in text
    assert "## Turn 2" not in text and "## Turn 3" in text
    assert PROTECTED not in text and "text 0" not in text
    assert parts["sources.md"].size == len(text.encode())


async def test_a_conversation_that_cited_nothing_has_no_sources_part() -> None:
    parts = await listed(records([turn(1, "q", "a")]))
    assert parts == {}


async def test_the_goal_and_the_schedule_that_opened_a_conversation_are_stated() -> None:
    purpose = ConversationPurpose(
        goal=ConversationGoal(
            objective=f"Finish {PROTECTED}",
            phase="blocked",
            max_rounds=8,
            rounds_started=3,
            blocked_reason="The source is behind a login",
        ),
        schedule=ConversationSchedule(
            name="Weekly | review",
            cron="0 9 * * 1",
            run_at=None,
            zone="Europe/Paris",
            state="paused",
            pause_reason="Quota reached",
            target="new_conversation",
        ),
    )
    once = ConversationPurpose(
        goal=None,
        schedule=ConversationSchedule(
            name="One-off",
            cron=None,
            run_at=datetime(2026, 12, 24, 8, 30, tzinfo=UTC),
            zone="UTC",
            state="active",
            pause_reason=None,
            target="same_conversation",
        ),
    )

    text = (await listed(records([turn(1, "q", "a")], purpose=purpose)))["goal.md"].text
    assert text is not None
    assert "# Goal\nObjective: Finish " in text and PROTECTED not in text
    assert "Status: blocked; 3 of 8 rounds started" in text
    assert "Blocked because: The source is behind a login" in text
    assert "Name: Weekly / review" in text
    assert 'Runs: on cron "0 9 * * 1" (Europe/Paris); each Fire opens a new conversation' in text
    assert "State: paused (Quota reached)" in text

    alone = (await listed(records([turn(1, "q", "a")], purpose=once)))["goal.md"].text
    assert alone is not None and "# Goal" not in alone
    assert "Runs: once at 2026-12-24 08:30Z; each Fire continues one conversation" in alone
    assert "State: active" in alone


async def test_the_notes_are_listed_through_the_reader_view_and_a_note_that_is_not_text_is_only_named() -> (
    None
):
    parts = await listed(
        records(
            [turn(1, "q", "a")],
            notes=(
                ConversationNote("notes/plan.md", f"- {PROTECTED}\n- next".encode()),
                ConversationNote("notes/raw.bin", b"\xff\xfe\x00"),
                ConversationNote("notes/sub/idea.md", b"idea"),
            ),
        )
    )

    assert sorted(parts) == ["notes/plan.md", "notes/raw.bin", "notes/sub/idea.md"]
    plan = parts["notes/plan.md"]
    assert plan.text is not None and PROTECTED not in plan.text and "- next" in plan.text
    assert plan.size == len(plan.text.encode())
    assert parts["notes/raw.bin"].text is None and parts["notes/raw.bin"].size == 3
    assert parts["notes/sub/idea.md"].text == "idea"


async def test_a_conversation_the_owner_does_not_have_is_not_opened_to_read() -> None:
    found = records([turn(1, "q", "a", stored={"sources": [source("S", "https://example.test")]})])

    for owner, conversation in (("someone-else", CONVERSATION), ("owner", "not-there")):
        assert (
            await found.read(owner_id=owner, conversation_id=conversation, excluding=None) is None
        )


async def test_a_result_settled_before_the_record_says_not_recorded_of_a_page_and_still_names_a_document() -> (
    None
):
    parts = await listed(
        records(
            [
                turn(
                    1,
                    "q",
                    "a",
                    stored={
                        "sources": [
                            source("Page", "https://example.test/old"),
                            source(
                                "Report", "corpus/old.pdf", kind="document", workspace="research"
                            ),
                        ]
                    },
                )
            ]
        )
    )

    text = parts["sources.md"].text
    assert text is not None
    assert "- Page | https://example.test/old | web | 1 cited passage | not recorded\n" in text
    assert "corpus/old.pdf | document | 1 cited passage | workspace document (" in text
