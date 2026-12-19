# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A conversation's record as text, the way every reader is shown it (ADR 0019, ADR 0061)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID

from dlightrag.agent_modules.conversations.records import ConversationDirectory
from dlightrag.application.runs import RunView
from dlightrag.application.web_conversations.models import (
    CONVERSATION_HISTORY_PAGE_MAX_LIMIT,
    ConversationCommand,
    ConversationHead,
    ConversationHistoryCursor,
    ConversationHistoryPage,
    ConversationHistoryPageRequest,
    LinkedTurn,
)
from dlightrag.application.web_conversations.transcript import (
    OwnerConversationRecords,
    render_transcript,
)
from dlightrag.engine.agent.skill_protection import (
    MASK_PLACEHOLDER,
    ProtectedTextIndex,
    ReaderView,
)
from dlightrag.engine.runtime.contracts import RunStatus
from tests.support.conversations import NoActivity, NoArtifacts

BASE = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
CONVERSATION = "6f1c0c1e-3b0a-4c43-9d57-1f1f6f0b7a11"
PROTECTED = (
    "The run ledger is the first thing a calculation states: every input carries the period "
    "it was observed in, the source that stated it, and the mechanism by which it reaches "
    "the conclusion. An input nobody can date is an input nobody can defend."
)
INDEX = ProtectedTextIndex.build([("skill", "references/method.md", PROTECTED.encode())])
READER = ReaderView(mask=INDEX.mask, index=INDEX)
ADMINISTRATOR = ReaderView.administrator()


def turn(
    number: int,
    query: str,
    answer: str | None,
    *,
    status: RunStatus = "succeeded",
    error: str | None = None,
    attachments: list[dict[str, Any]] | None = None,
    stored: dict[str, Any] | None = None,
) -> LinkedTurn:
    created = BASE + timedelta(hours=number)
    request: dict[str, Any] = {"query": query}
    if attachments:
        request["attachments"] = attachments
    return LinkedTurn(
        turn_id=f"turn-{number}",
        turn_number=number,
        submission_id="00000000-0000-4000-8000-000000000099",
        created_at=created,
        run=RunView(
            run_id=f"00000000-0000-4000-8000-{number:012d}",
            run_kind="answer",
            lane="query",
            submitted_by="owner",
            access_scope_kind="owner",
            access_scope_id="owner",
            status=status,
            phase=None,
            durable_progress_version=1,
            next_event_sequence=1,
            events_trimmed_at=None,
            cancel_requested=False,
            result=None if answer is None else {"answer": answer, **(stored or {})},
            error_kind=None,
            error_message=error,
            created_at=created,
            started_at=None,
            finished_at=None,
            request=request,
        ),
    )


def command(sequence: int, name: str, text: str, result: str) -> ConversationCommand:
    return ConversationCommand(
        command_id=f"command-{sequence}",
        sequence=sequence,
        name=name,
        input=text,
        result=result,
        tone="success",
        created_at=BASE + timedelta(hours=sequence),
    )


def test_a_record_is_the_turns_and_commands_in_the_order_the_conversation_took_them() -> None:
    text = render_transcript(
        "Gold",
        [turn(1, "price of gold?", "About [1] 2,000."), turn(3, "and silver?", "Less.")],
        [command(2, "goal", "win", "Goal created.")],
        reader=READER,
    )

    assert text.splitlines()[0] == "# Gold"
    assert [line for line in text.splitlines() if line.startswith("## ")] == [
        "## Turn 1 - 2026-12-01 10:00Z",
        "## Command 2 - 2026-12-01 11:00Z",
        "## Turn 3 - 2026-12-01 12:00Z",
    ]
    assert "User:\nprice of gold?\n\nAnswer:\nAbout [1] 2,000." in text
    assert "/goal win\n\nGoal created." in text
    assert text.endswith("Less.\n")


def test_a_turn_with_no_answer_says_why_and_a_goal_round_reads_as_its_objective() -> None:
    goal_prompt = '<goal_round>\nObjective: "ship it"\nRound: 2/8\nmore'
    text = render_transcript(
        None,
        [
            turn(1, "q", None, status="failed", error="the model was unreachable"),
            turn(2, "q", None, status="running"),
            turn(3, "q", None, status="cancelled"),
            turn(4, goal_prompt, "done"),
            turn(
                5,
                "see",
                "ok",
                attachments=[
                    {
                        "digest": "d" * 64,
                        "filename": "a.pdf",
                        "mime_type": "application/pdf",
                        "ordinal": 0,
                        "byte_size": 1,
                    }
                ],
            ),
        ],
        [],
        reader=READER,
    )

    assert text.startswith("# Untitled conversation\n")
    assert "Answer:\n(failed: the model was unreachable)" in text
    assert "Answer:\n(not finished)" in text and "Answer:\n(cancelled)" in text
    assert "User:\nGoal round 2/8: ship it" in text
    assert "Attached: a.pdf" in text


def test_a_protected_skills_text_is_replaced_in_every_passage_for_a_reader_and_whole_for_an_administrator() -> (
    None
):
    turns = [
        turn(1, f"explain: {PROTECTED}", f"Per the card, {PROTECTED} So be it.", status="succeeded")
    ]
    commands = [command(2, "goal", PROTECTED, f"Goal: {PROTECTED}")]

    shown = render_transcript(f"About {PROTECTED}", turns, commands, reader=READER)
    recorded = render_transcript(f"About {PROTECTED}", turns, commands, reader=ADMINISTRATOR)

    assert PROTECTED not in shown and MASK_PLACEHOLDER in shown
    assert shown.count(MASK_PLACEHOLDER) >= 4
    assert "So be it." in shown
    assert recorded.count(PROTECTED) >= 4


def test_the_same_rows_give_the_same_lines_and_a_longer_conversation_only_adds_to_the_end() -> None:
    first = [turn(1, "a", "A"), turn(2, "b", "B")]
    longer = [*first, turn(3, "c", "C")]

    before = render_transcript("T", first, [], reader=READER).splitlines()
    again = render_transcript("T", first, [], reader=READER).splitlines()
    after = render_transcript("T", longer, [], reader=READER).splitlines()

    assert before == again
    assert after[: len(before)] == before and len(after) > len(before)


class FakeStore:
    """The history pages the Web reads, newest first, as the store pages them."""

    def __init__(self, turns: list[LinkedTurn], commands: list[ConversationCommand]) -> None:
        self.turns = turns
        self.commands = commands
        self.requests: list[int | None] = []

    async def history_page(
        self, principal_id: str, conversation_id: str, *, page: ConversationHistoryPageRequest
    ) -> ConversationHistoryPage | None:
        if principal_id != "owner" or conversation_id != CONVERSATION:
            return None
        before = page.cursor.before_sequence if page.cursor is not None else None
        merged = sorted(
            [(item.turn_number, item) for item in self.turns]
            + [(item.sequence, item) for item in self.commands],
            key=lambda pair: pair[0],
            reverse=True,
        )
        merged = [pair for pair in merged if before is None or pair[0] < before]
        kept = merged[: page.limit]
        self.requests.append(page.limit)
        chronological = list(reversed(kept))
        return ConversationHistoryPage(
            conversation=ConversationHead(
                principal_id="owner",
                conversation_id=CONVERSATION,
                content_revision=1,
                title="Paged",
                created_at=BASE,
                updated_at=BASE,
                agent_session_id=CONVERSATION,
                agent_lane_id="main",
            ),
            turns=tuple(item for _, item in chronological if isinstance(item, LinkedTurn)),
            commands=tuple(
                item for _, item in chronological if isinstance(item, ConversationCommand)
            ),
            next_cursor=(
                ConversationHistoryCursor(
                    conversation_id=UUID(CONVERSATION),
                    before_sequence=kept[-1][0],
                )
                if len(merged) > page.limit
                else None
            ),
            fetched_rows=len(kept),
        )


async def test_every_page_of_the_history_is_read_and_the_record_is_the_whole_of_it() -> None:
    count = CONVERSATION_HISTORY_PAGE_MAX_LIMIT + 30
    store = FakeStore(
        [turn(number, f"q{number}", f"a{number}") for number in range(1, count + 1)], []
    )
    records = OwnerConversationRecords(
        directory=AsyncMock(spec=ConversationDirectory),
        store=store,
        artifacts=NoArtifacts(),
        activity=NoActivity(),
        reader=lambda: READER,
    )

    text = await records.transcript(owner_id="owner", conversation_id=CONVERSATION)

    assert text is not None
    assert [line for line in text.splitlines() if line.startswith("## Turn")][0].startswith(
        "## Turn 1 "
    )
    assert text.count("\n## Turn ") == count
    assert f"a{count}" in text and store.requests == [CONVERSATION_HISTORY_PAGE_MAX_LIMIT] * 2


async def test_a_conversation_the_owner_does_not_have_has_no_record() -> None:
    store = FakeStore([turn(1, "q", "a")], [])
    records = OwnerConversationRecords(
        directory=AsyncMock(spec=ConversationDirectory),
        store=store,
        artifacts=NoArtifacts(),
        activity=NoActivity(),
        reader=lambda: READER,
    )

    assert await records.transcript(owner_id="someone-else", conversation_id=CONVERSATION) is None
    assert await records.transcript(owner_id="owner", conversation_id="not-there") is None


async def test_the_record_is_shown_through_the_reader_view_the_composition_hands_it() -> None:
    store = FakeStore([turn(1, "q", f"see {PROTECTED}")], [])

    def records(view: ReaderView) -> OwnerConversationRecords:
        return OwnerConversationRecords(
            directory=AsyncMock(spec=ConversationDirectory),
            store=store,
            artifacts=NoArtifacts(),
            activity=NoActivity(),
            reader=lambda: view,
        )

    masked = await records(READER).transcript(owner_id="owner", conversation_id=CONVERSATION)
    assert masked is not None and PROTECTED not in masked and MASK_PLACEHOLDER in masked


# ------------------------------------------------------------------------------ the messages


def message(sequence: int, text: str, *, title: str | None, direction: str = "received") -> Any:
    from dlightrag.application.web_conversations.models import ConversationMessage

    return ConversationMessage(
        message_id=f"message-{sequence}",
        sequence=sequence,
        direction=direction,  # type: ignore[arg-type]
        other_conversation_id=CONVERSATION,
        other_title=title,
        text=text,
        wake=False,
        chain_step=1,
        created_at=BASE + timedelta(hours=sequence),
    )


def test_a_message_and_the_title_of_the_conversation_it_came_from_are_shown_as_a_reader_is_shown_them() -> (
    None
):
    held = [message(2, f"I read: {PROTECTED}", title=f"Notes on {PROTECTED}")]

    masked = render_transcript("T", [turn(1, "q", "a")], [], reader=READER, messages=held)
    whole = render_transcript("T", [turn(1, "q", "a")], [], reader=ADMINISTRATOR, messages=held)

    assert PROTECTED not in masked and MASK_PLACEHOLDER in masked
    assert PROTECTED in whole
    sent = render_transcript(
        "T",
        [],
        [],
        reader=READER,
        messages=[message(3, PROTECTED, title=PROTECTED, direction="sent")],
    )
    assert PROTECTED not in sent


def test_a_long_message_is_cut_in_the_record_and_says_how_much_the_web_holds_more() -> None:
    from dlightrag.application.web_conversations.transcript import MESSAGE_RECORD_CHARS

    record = render_transcript(
        "T", [], [], reader=READER, messages=[message(2, "§" * 30_000, title="Other")]
    )

    assert record.count("§") == MESSAGE_RECORD_CHARS
    assert f"[{30_000 - MESSAGE_RECORD_CHARS} more characters of this message" in record
    short = render_transcript("T", [], [], reader=READER, messages=[message(2, "brief", title="O")])
    assert "more characters" not in short


def test_a_message_that_asked_for_a_turn_is_not_said_to_have_started_one() -> None:
    woke = message(2, "go", title="Other")
    object.__setattr__(woke, "wake", True)

    record = render_transcript("T", [], [], reader=READER, messages=[woke])

    assert "(it asked for a turn here)" in record
    assert "started a turn" not in record
