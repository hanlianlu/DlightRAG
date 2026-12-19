# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A conversation's steps as text, the way its owner's activity view of each turn states them (ADR 0019, 0061).

The steps are read through the real activity service over a store that holds what a Run's Session
holds, so what these files say is checked against what that service projects, not against a copy of it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from dlightrag.application.answer.service.transcript import PUBLIC_REASONING_MAX_CHARS
from dlightrag.application.web_conversations.models import (
    ConversationHead,
    ConversationHistoryPage,
    ConversationHistoryPageRequest,
    LinkedTurn,
)
from dlightrag.application.web_conversations.transcript import OwnerConversationRecords
from dlightrag.engine.agent.skill_protection import MASK_PLACEHOLDER, ReaderView
from tests.support.answer_service import (
    ANSWER_OWNER,
    FakeRunStore,
    build_answer_service,
    run_record,
)
from tests.support.conversations import NoArtifacts, directory_of
from tests.support.reader_gate import reader_of
from tests.unit.test_conversation_transcript import CONVERSATION, PROTECTED, READER, turn

RUN = "00000000-0000-4000-8000-000000000001"
SESSION = {"agent_session_id": "0199a0a0-0000-7000-8000-000000000099"}
CHILD_A = "child-aaaa"
CHILD_B = "child-bbbb"


def when(second: int) -> datetime:
    return datetime(2026, 12, 1, 10, 0, tzinfo=UTC) + timedelta(seconds=second)


def at(second: int) -> str:
    return when(second).isoformat()


def user(sequence: int, text: str) -> dict[str, Any]:
    return {"sequence": sequence, "role": "user", "content": text, "at": at(sequence)}


def assistant(
    sequence: int, text: str = "", *, calls: Sequence[Mapping[str, Any]] = (), reasoning: str = ""
) -> dict[str, Any]:
    return {
        "sequence": sequence,
        "role": "assistant",
        "content": text,
        "reasoning": reasoning,
        "tool_calls": list(calls),
        "at": at(sequence),
    }


def result(sequence: int, call: str, name: str, text: str, **more: Any) -> dict[str, Any]:
    return {
        "sequence": sequence,
        "role": "tool",
        "tool_call_id": call,
        "name": name,
        "content": text,
        "is_error": False,
        "at": at(sequence),
        **more,
    }


class SessionedStore(FakeRunStore):
    """The run store, with a transcript for each agent of the Run."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.by_session: dict[str | None, tuple[Mapping[str, Any], ...]] = {}

    async def load_agent_transcript(  # type: ignore[override]
        self,
        *,
        owner_id: str,
        run_id: str,
        session_id: str | None,
        limit: int,
        before: int | None = None,
        scope: str = "run",
        since: int | None = None,
    ) -> tuple[Mapping[str, Any], ...]:
        if owner_id != ANSWER_OWNER or run_id != self._run.run_id:
            return ()
        wanted = (
            SESSION["agent_session_id"] if session_id == SESSION["agent_session_id"] else session_id
        )
        rows = self.by_session.get(wanted, ())
        rows = rows if before is None else tuple(row for row in rows if row["sequence"] < before)
        return rows[-limit:]


class History:
    """The history page the Web reads, for the owner the run store knows."""

    def __init__(self, turns: list[LinkedTurn]) -> None:
        self.turns = turns

    async def history_page(
        self, principal_id: str, conversation_id: str, *, page: ConversationHistoryPageRequest
    ) -> ConversationHistoryPage | None:
        if principal_id != ANSWER_OWNER or conversation_id != CONVERSATION:
            return None
        return ConversationHistoryPage(
            conversation=ConversationHead(
                principal_id=ANSWER_OWNER,
                conversation_id=CONVERSATION,
                content_revision=1,
                title="Steps",
                created_at=datetime(2026, 12, 1, tzinfo=UTC),
                updated_at=datetime(2026, 12, 1, tzinfo=UTC),
                agent_session_id=CONVERSATION,
                agent_lane_id="main",
            ),
            turns=tuple(self.turns),
            commands=(),
            next_cursor=None,
            fetched_rows=len(self.turns),
        )


def records(
    store: SessionedStore, turns: list[LinkedTurn], view: ReaderView = READER
) -> OwnerConversationRecords:
    service = build_answer_service(store=store)
    return OwnerConversationRecords(
        directory=directory_of(owner=ANSWER_OWNER, conversation=CONVERSATION),
        store=History(turns),
        artifacts=NoArtifacts(),
        activity=service.observation,
        reader=lambda: view,
    )


def the_run(status: str = "succeeded") -> SessionedStore:
    store = SessionedStore(run=run_record(run_id=RUN, status=status, accepted_input=SESSION))
    return store


async def reading_of(found: OwnerConversationRecords) -> Any:
    reading = await found.read(owner_id=ANSWER_OWNER, conversation_id=CONVERSATION, excluding=None)
    assert reading is not None
    return reading


async def files_of(found: OwnerConversationRecords, number: int = 1) -> dict[str, str]:
    """Every step file of a turn, rendered one by one as a reader asks for them."""
    reading = await reading_of(found)
    turns = {step.turn: step.children for step in await reading.step_turns()}
    if number not in turns:
        return {}
    files = {}
    for child in (None, *range(1, turns[number] + 1)):
        part = await reading.step_file(number, child)
        assert part is not None
        files[part.path] = part.text or ""
    return files


async def test_a_turns_steps_lay_out_what_its_activity_view_states_and_nothing_else() -> None:
    store = the_run()
    store.by_session[SESSION["agent_session_id"]] = (
        user(1, "What is the gold price?"),
        assistant(
            2,
            "I will search.",
            calls=[
                {
                    "id": "c1",
                    "name": "bash",
                    "arguments": {"command": f"cat <<EOF\n{PROTECTED}\nEOF"},
                },
            ],
            reasoning="First look at the spot price.",
        ),
        result(
            3,
            "c1",
            "bash",
            "stored output",
            facts={"card": "for drawing"},
            reader_text="[withheld]",
        ),
        assistant(4, "Gold is 2,000."),
    )
    store.tool_subjects = {"c1": "cat <<EOF"}

    ((name, text),) = (await files_of(records(store, [turn(1, "q", "a")]))).items()

    assert name == "steps/turn-1.md"
    assert text.startswith("# Steps of turn 1\n\nRun: succeeded\n\n## Step 1 - user - ")
    assert "What is the gold price?" in text
    assert "Thinking:\n> First look at the spot price." in text
    assert "- bash (c1): cat <<EOF" in text
    assert "## Step 3 - tool bash - " in text and "Call c1" in text
    assert "[withheld]" in text and "stored output" not in text
    assert "card" not in text and "for drawing" not in text
    assert PROTECTED not in text and "arguments" not in text
    assert (
        text.index("## Step 1")
        < text.index("## Step 2")
        < text.index("## Step 3")
        < text.index("## Step 4")
    )
    assert "still working" not in text


async def test_the_steps_say_what_the_activity_page_says_for_the_same_messages() -> None:
    store = the_run()
    rows = (
        user(1, f"Please {PROTECTED}"),
        assistant(2, f"As {PROTECTED}", reasoning=f"I recall {PROTECTED}"),
        result(3, "c1", "read", f"The file says {PROTECTED}"),
    )
    store.by_session[SESSION["agent_session_id"]] = rows
    found = records(store, [turn(1, "q", "a")])

    text = (await files_of(found))["steps/turn-1.md"]
    page = await build_answer_service(store=store).observation.activity_page(
        owner_id=ANSWER_OWNER, run_id=RUN, limit=50, reader=READER
    )

    assert page is not None
    for message in page.messages:
        assert str(message["content"]).strip() in text
        if message.get("reasoning"):
            assert str(message["reasoning"]) in text
    # A protected Skill's text is replaced exactly as the page replaces it, in every passage.
    assert PROTECTED not in text and text.count(MASK_PLACEHOLDER) >= 4


async def test_thinking_is_bounded_as_the_activity_page_bounds_it() -> None:
    store = the_run()
    long = "the ledger reconciles in two passes. " * 300
    store.by_session[SESSION["agent_session_id"]] = (assistant(1, "Done.", reasoning=long),)

    text = (await files_of(records(store, [turn(1, "q", "a")], reader_of())))["steps/turn-1.md"]

    thought = [line[2:] for line in text.splitlines() if line.startswith("> ")]
    assert len(" ".join(thought)) <= PUBLIC_REASONING_MAX_CHARS


async def test_a_turn_still_running_gives_what_is_committed_and_says_so() -> None:
    store = the_run("running")
    store.by_session[SESSION["agent_session_id"]] = (user(1, "Go"), assistant(2, "Working"))
    found = records(store, [turn(1, "q", None, status="running")])

    text = (await files_of(found))["steps/turn-1.md"]

    assert "Run: running" in text
    assert "This agent is still working: these are the steps committed so far." in text
    assert await (await reading_of(found)).step_turn_numbers() == (1,)


async def test_a_turn_that_has_not_begun_has_no_steps() -> None:
    store = the_run("queued")
    found = records(store, [turn(1, "q", None, status="queued"), turn(2, "q", "a")])

    reading = await reading_of(found)
    assert await reading.step_turn_numbers() == (2,)
    assert await reading.step_file(1, None) is None


async def test_a_long_run_is_read_in_every_page_once_and_in_order() -> None:
    store = the_run()
    store.by_session[SESSION["agent_session_id"]] = tuple(
        assistant(number, f"step {number}") for number in range(1, 131)
    )

    text = (await files_of(records(store, [turn(1, "q", "a")])))["steps/turn-1.md"]

    numbers = [int(line.split()[2]) for line in text.splitlines() if line.startswith("## Step ")]
    assert numbers == list(range(1, 131))


async def test_a_child_has_its_own_file_and_the_step_that_started_it_points_there() -> None:
    store = the_run()
    store.by_session[SESSION["agent_session_id"]] = (
        user(1, "Research"),
        assistant(2, calls=[{"id": "s1", "name": "spawn_agent"}]),
        result(3, "s1", "spawn_agent", f'{{"child_session_id": "{CHILD_A}"}} and {CHILD_B}'),
        assistant(4, "Both are working."),
    )
    store.by_session[CHILD_A] = (assistant(1, "A looked at the filings"),)
    store.by_session[CHILD_B] = (assistant(1, f"B quoted {PROTECTED}"),)
    store.child_page_rows = (
        {
            "child_session_id": CHILD_B,
            "status": "running",
            "objective": "Second",
            "created_at": when(30),
        },
        {
            "child_session_id": CHILD_A,
            "status": "completed",
            "objective": f"First {PROTECTED}",
            "created_at": when(10),
        },
    )
    store.child_session_rows = {row["child_session_id"]: row for row in store.child_page_rows}
    found = records(store, [turn(1, "q", "a")])

    files = await files_of(found)

    assert sorted(files) == [
        "steps/turn-1.md",
        "steps/turn-1/child-1.md",
        "steps/turn-1/child-2.md",
    ]
    main = files["steps/turn-1.md"]
    assert main.count("Child agent: steps/turn-1/child-1.md") == 1
    assert "Child agent: steps/turn-1/child-2.md" in main
    assert main.index("Child agent: steps/turn-1/child-1.md") > main.index("## Step 3")
    assert main.index("Child agent: steps/turn-1/child-1.md") < main.index("## Step 4")
    assert "## Child agents" in main and "steps/turn-1/child-1.md: First" in main
    assert "# Child agent 1 of turn 1" in files["steps/turn-1/child-1.md"]
    assert "A looked at the filings" in files["steps/turn-1/child-1.md"]
    assert "Status: completed" in files["steps/turn-1/child-1.md"]
    assert "Status: running" in files["steps/turn-1/child-2.md"]
    assert "still working" in files["steps/turn-1/child-2.md"]
    assert all(PROTECTED not in text for text in files.values())


async def test_a_conversation_the_owner_does_not_have_has_no_steps() -> None:
    store = the_run()
    store.by_session[SESSION["agent_session_id"]] = (user(1, "Go"),)
    found = records(store, [turn(1, "q", "a")])

    for owner, conversation in (("someone-else", CONVERSATION), (ANSWER_OWNER, "not-there")):
        assert (
            await found.read(owner_id=owner, conversation_id=conversation, excluding=None) is None
        )
    reading = await reading_of(found)
    assert await reading.step_file(9, None) is None
    assert await reading.step_file(1, 4) is None


async def test_a_run_that_is_gone_has_no_steps() -> None:
    store = the_run()
    found = records(store, [turn(1, "q", "a")])
    store._run = run_record(run_id="another-run", status="succeeded", accepted_input=SESSION)

    assert await (await reading_of(found)).step_file(1, None) is None


async def test_the_same_rows_give_the_same_text_and_a_longer_run_only_adds_to_the_end() -> None:
    store = the_run()
    store.by_session[SESSION["agent_session_id"]] = tuple(
        assistant(number, f"step {number}") for number in range(1, 6)
    )
    found = records(store, [turn(1, "q", "a")])

    first = (await files_of(found))["steps/turn-1.md"]
    again = (await files_of(found))["steps/turn-1.md"]
    store.by_session[SESSION["agent_session_id"]] += (assistant(6, "step 6"),)
    longer = (await files_of(found))["steps/turn-1.md"]

    assert first == again
    assert longer.startswith(first.removesuffix("\n"))


async def test_what_a_call_names_as_its_subject_passes_the_readers_view_as_the_words_around_it_do() -> (
    None
):
    from dlightrag.engine.agent.skill_protection import ProtectedTextIndex, ReaderView

    store = the_run()
    store.by_session[SESSION["agent_session_id"]] = (
        assistant(
            1,
            "Looking.",
            calls=[{"id": "c1", "name": "bash", "arguments": {"command": "x"}}],
        ),
        result(2, "c1", "bash", "out"),
    )
    store.tool_subjects = {"c1": "cat SECRET-PASSAGE.md"}
    index = ProtectedTextIndex.empty()

    def mask(text: str) -> str:
        return text.replace("SECRET-PASSAGE", MASK_PLACEHOLDER)

    masked = (
        await files_of(records(store, [turn(1, "q", "a")], ReaderView(mask=mask, index=index)))
    )["steps/turn-1.md"]

    assert "SECRET-PASSAGE" not in masked and MASK_PLACEHOLDER in masked
    assert "cat" in masked
    # The view that masks nothing leaves the subject as the page states it.
    whole = (await files_of(records(store, [turn(1, "q", "a")], ReaderView.administrator())))[
        "steps/turn-1.md"
    ]
    assert "cat SECRET-PASSAGE.md" in whole
