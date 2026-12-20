# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What an Answer Run is given of the world around its question, through the real executor.

The owner's memory (where it may be used and where it may not), the conversation, the pictures and
the caller's own history reach the agent, and the knowledge-base tool it searches with, by wiring
that no unit of its own can see: each case here drives a Run over the scripted provider of
``tests/support/answer_driver.py`` and reads what the provider was sent and what retrieval was
asked. No model or retrieval service is called.
"""

from __future__ import annotations

import datetime
import json
from dataclasses import replace
from pathlib import Path

import pytest

from dlightrag.engine.agent.session.ids import SessionId
from dlightrag.engine.ai.messages import ToolCall
from tests.support.answer_driver import (
    ANSWER_PROFILE,
    SESSION_ID,
    AnswerWorld,
    ScriptedRetrieval,
    answer_world,
    remembered,
)
from tests.unit.test_answer_goldens import (  # pyright: ignore[reportPrivateUsage]
    QUESTION,
    _png,
    calls,
    harbor_retrieval,
    says,
)

#: The clock line inside the Run's own `<run_context>` block on its user turn.
_CLOCK = "Current date and time, when this Run began:"
_FACT = "The owner wants short sentences."
_EXPERIENCE = "A report needs a header."


def _texts(world: AnswerWorld, *, request: int = 0) -> list[str]:
    """What the Run's ``request``-th model call was sent, message by message."""
    return [
        str(message["content"]) for message in world.runs[-1].requests["main"][request].messages
    ]


async def _session_text(world: AnswerWorld) -> str:
    """Everything the Session durably holds, as one string."""
    snapshot = await world.repository.load(SessionId(SESSION_ID))
    return " ".join(repr(entry) for entry in snapshot.entries)


async def test_a_run_is_sent_what_the_owners_memory_recalls_and_the_session_keeps_none_of_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The recalled block follows the transcript: after the question it is recalled for, before the
    date. It is context for this Run, never a turn of the conversation, so the Session never holds
    it, and the system prompt does not state it."""
    world = answer_world(
        monkeypatch,
        tmp_path,
        retrieval=ScriptedRetrieval(),
        script=[says("Short.")],
        recalled=[remembered(_FACT)],
    )

    record = await world.run(QUESTION, run_id="run-1")

    texts = _texts(world)
    (memory_at,) = [at for at, text in enumerate(texts) if _FACT in text]
    (question_at,) = [at for at, text in enumerate(texts) if text.startswith(QUESTION)]
    # Run-start memory rides inside `<run_context>` on THIS Run's own user turn (never ahead of
    # prior conversation where query changes would bust cross-Run cache, and never after a
    # tool_result), while UserMessageEntry.content stays clean for readers.
    assert memory_at == question_at > 0
    assert _CLOCK in texts[question_at]
    assert "<run_context>" in texts[question_at]
    assert _FACT not in texts[0]
    snapshot = await world.repository.load(SessionId(SESSION_ID))
    user_contents = [getattr(entry, "content", "") for entry in snapshot.entries]
    assert all(_FACT not in str(content) for content in user_contents)
    assert record.result is not None
    trace = record.result["trace"]
    assert trace["memory_recall_record_count"] == 1 and trace["memory_recall_chars"] > 0


@pytest.mark.parametrize(
    ("zone", "stated"),
    [
        (
            "Asia/Shanghai",
            "Saturday 2026-03-14 17:26 Asia/Shanghai (UTC+08:00), which is "
            "Saturday 2026-03-14 09:26 UTC",
        ),
        (None, "Saturday 2026-03-14 09:26 UTC"),
    ],
)
async def test_the_zone_a_request_named_is_the_one_the_runs_clock_states(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, zone: str | None, stated: str
) -> None:
    """From the accepted input to the model's request: one line, last, in the owner's time and UTC."""
    world = answer_world(
        monkeypatch, tmp_path, retrieval=ScriptedRetrieval(), script=[says("Fine.")]
    )

    await world.run(QUESTION, run_id="run-1", timezone=zone)

    texts = _texts(world)
    assert f"{_CLOCK} {stated}." in texts[-1]
    assert "<run_context>" in texts[-1]
    assert sum(_CLOCK in text for text in texts) == 1


async def test_the_runs_clock_is_the_instant_its_row_says_it_began_not_when_it_was_assembled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A Run claimed again after its worker was lost is assembled again, hours later: its request
    states the instant its row began it, which is the same words in every attempt."""
    world = answer_world(
        monkeypatch, tmp_path, retrieval=ScriptedRetrieval(), script=[says("Fine.")]
    )

    await world.run(
        QUESTION,
        run_id="run-1",
        began=datetime.datetime(
            2026, 12, 19, 7, 5, 59, tzinfo=datetime.timezone(datetime.timedelta(hours=8))
        ),
    )

    # The executor's clock, which the suite freezes at 2026-03-14, is not the one stated.
    assert f"{_CLOCK} Friday 2026-12-18 23:05 UTC." in _texts(world)[-1]


@pytest.mark.parametrize(
    "why",
    ["the owner turned memory off before the Run was accepted", "the deployment holds no memory"],
)
async def test_memory_is_not_recalled_where_it_may_not_be_used(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, why: str
) -> None:
    """A store that holds the record is not enough: the Run recalls only where the owner's memory
    is on for it and the process composes it."""
    holds_records = why.startswith("the owner")
    world = answer_world(
        monkeypatch,
        tmp_path,
        retrieval=ScriptedRetrieval(),
        script=[says("Short.")],
        recalled=[remembered(_FACT)] if holds_records else None,
    )
    # The pin the Run was accepted with: on for the second case (nothing to recall from), off for
    # the first, whose store still holds the record.
    world.memory = not holds_records

    record = await world.run(QUESTION, run_id="run-1")

    assert not any(_FACT in text for text in _texts(world))
    assert record.result is not None
    assert record.result["trace"]["memory_recall_record_count"] == 0


@pytest.mark.parametrize("loaded", [(), ("report-writing",), ("source-research",)])
async def test_a_run_recalls_a_scoped_experience_once_its_session_has_loaded_that_skill(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, loaded: tuple[str, ...]
) -> None:
    """A Run does not load the Skill again in a follow-up, and its Session still has."""
    scoped = replace(
        remembered(_EXPERIENCE),
        memory_id="memory-2",
        kind="experience",
        scope="report-writing",
    )
    world = answer_world(
        monkeypatch,
        tmp_path,
        retrieval=ScriptedRetrieval(harbor_retrieval()),
        script=[says("The harbor logged 412 vessel calls in the first quarter [1-1].")],
        recalled=[remembered(_FACT), scoped],
    )
    world.store.loaded_skills = loaded

    await world.run(QUESTION, run_id="run-1")

    sent = json.dumps([request.messages for request in world.provider.requests])
    assert _FACT in sent
    assert (_EXPERIENCE in sent) is ("report-writing" in loaded)


async def test_the_knowledge_base_is_searched_with_the_current_picture_its_description_and_the_callers_history(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Retrieval is asked for what the question means where it was asked: the conversation a
    stateless caller sent with it, the pictures attached to it, and what each was described as
    when the Run was accepted."""
    earlier = [
        {"role": "user", "content": "What is the harbor's busiest month?"},
        {"role": "assistant", "content": "January was busiest."},
    ]
    world = answer_world(
        monkeypatch,
        tmp_path,
        retrieval=ScriptedRetrieval(harbor_retrieval()),
        script=[
            calls(ToolCall("call-1", "search_knowledge_base", {"query": "the figure's berths"})),
            says("The figure shows berth 3 [1-1]."),
        ],
        profile=replace(ANSWER_PROFILE, supports_images=True),
        max_images=2,
    )
    figure = world.attach("berths.png", "image/png", _png(64, 48))

    await world.run(
        "Which berth does the attached figure show?",
        run_id="run-1",
        attachments=[figure],
        history=earlier,
        image_descriptions=["a chart of berth occupancy"],
    )

    (asked,) = world.retrieval.calls
    assert asked["query"] == "the figure's berths"
    assert asked["conversation_history"] == earlier
    assert asked["query_images"] == 1
    assert asked["image_descriptions"] == ["a chart of berth occupancy"]


async def test_a_stateless_callers_history_and_summary_reach_the_first_request_of_a_new_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """REST and MCP send the conversation with the question. A Session that holds none answers
    from it; once the Session holds turns of its own, what a caller sends is not read."""
    earlier = [
        {"role": "user", "content": "What is the harbor's busiest month?"},
        {"role": "assistant", "content": "January was busiest."},
    ]
    world = answer_world(
        monkeypatch,
        tmp_path,
        retrieval=ScriptedRetrieval(),
        script=[says("Counting."), says("Still counting.")],
    )

    await world.run(
        QUESTION,
        run_id="run-1",
        history=earlier,
        episodic_summary="The owner studies harbor throughput.",
    )
    first = _texts(world)
    assert first[1:4] == [
        "The owner studies harbor throughput.",
        "What is the harbor's busiest month?",
        "January was busiest.",
    ]
    assert first[4].startswith(QUESTION)
    assert "<run_context>" in first[4]

    await world.run(
        "And the second quarter?",
        run_id="run-2",
        history=[{"role": "user", "content": "A different conversation entirely."}],
    )
    second = " ".join(_texts(world))
    assert "A different conversation entirely." not in second
    assert "What is the harbor's busiest month?" not in second
    assert QUESTION in second and "Counting." in second
