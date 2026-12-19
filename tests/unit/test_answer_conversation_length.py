# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A conversation that outgrows the model's window, and how each way of outgrowing it ends.

Every Answer Run is the agent's, and most turns of a conversation call no tool. A conversation of
such turns must compact like any other and go on; a request the provider refuses as too long, with
nothing earlier left to summarize, ends once and says so, in its own public kind; and a compaction
that cannot be made says that. The real executor over a scripted provider
(``tests/support/answer_driver.py``): no model is called.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from dlightrag.engine.agent.run.errors import (
    ANSWER_COMPACTION_FAILED,
    ANSWER_COMPACTION_FAILED_MESSAGE,
    ANSWER_CONTEXT_OVERFLOW,
    ANSWER_CONTEXT_OVERFLOW_MESSAGE,
    ANSWER_INPUT_OVERFLOW,
    ANSWER_OUTPUT_TRUNCATED,
)
from dlightrag.engine.agent.session.entries import CompactionEntry
from dlightrag.engine.agent.session.ids import SessionId
from dlightrag.engine.ai.messages import AssistantTurn, ToolCall
from dlightrag.engine.rag.retrieval.results import RetrievalResult
from tests.support.answer_driver import (
    ANSWER_PROFILE,
    SESSION_ID,
    AnswerWorld,
    Script,
    ScriptedRetrieval,
    answer_world,
)
from tests.support.model_provider import ProviderRequest
from tests.unit.test_answer_goldens import (  # pyright: ignore[reportPrivateUsage]
    QUESTION,
    SUMMARY,
    _chunk,
    calls,
)

#: About 4,500 tokens of answer a turn: the profile's trigger is 12,000 and its hard input limit
#: about 72,000, so the history crosses the trigger in three turns and the hard limit in fifteen.
_LONG = "The quarterly figures, restated line by line for the reader. " * 300


def _plain_answer(turn: int) -> AssistantTurn:
    return AssistantTurn(
        text=f"Answer {turn}. {_LONG}",
        tool_calls=(),
        stop_reason="stop",
        usage_details={"input_tokens": 1000, "output_tokens": 4000},
    )


def _refused_as_too_long(_request: ProviderRequest) -> AssistantTurn:
    raise RuntimeError("prompt is too long: 250000 tokens > 200000 maximum")


def _provider_drops(_request: ProviderRequest) -> str:
    raise RuntimeError("the provider connection dropped")


def _summaries_apart(script: dict[str, list[Any]]) -> Script:
    """Route the summarizer, which asks for no tool, to its own steps, so a case does not have to
    know at which request a conversation first crosses the trigger."""
    return Script(script, route=lambda request: "main" if request.tools else "summary")


async def _compactions(world: AnswerWorld) -> list[CompactionEntry]:
    snapshot = await world.repository.load(SessionId(SESSION_ID))
    return [entry for entry in snapshot.entries if isinstance(entry, CompactionEntry)]


async def test_a_conversation_answered_without_tools_compacts_past_the_trigger_and_goes_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Twenty turns of about 4,500 tokens each reach the hard input limit at the fifteenth if
    nothing is ever summarized; none of them calls a tool, so the boundary is a turn's question."""
    turns = 20
    world = answer_world(
        monkeypatch,
        tmp_path,
        retrieval=ScriptedRetrieval(),
        script=_summaries_apart(
            {"main": [_plain_answer(n) for n in range(turns)], "summary": [SUMMARY] * turns}
        ),
    )

    outcomes = [
        (await world.run(f"Question {n}: restate it.", run_id=f"run-{n}")).outcome
        for n in range(turns)
    ]

    assert outcomes == ["completed"] * turns
    compactions = await _compactions(world)
    assert compactions, "no turn of the conversation was ever summarized"
    last = world.runs[-1].requests["main"][-1]
    sent = " ".join(str(message["content"]) for message in last.messages)
    # The summary stands in for the early turns; the question being answered is stated once.
    assert "Count the first-quarter vessel calls." in sent
    assert "Question 0:" not in sent and "Answer 0." not in sent
    assert sent.count(f"Question {turns - 1}:") == 1


async def test_a_conversation_of_turns_with_and_without_tools_compacts_the_same_way(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every other turn searches the knowledge base: the boundary is a question or an exchange."""
    turns = 14
    searches = ScriptedRetrieval(
        *[RetrievalResult(contexts={"chunks": [], "entities": [], "relationships": []})] * turns
    )
    main: list[Any] = []
    for n in range(turns):
        if n % 2:
            main.append(calls(ToolCall(f"call-{n}", "search_knowledge_base", {"query": f"q{n}"})))
        main.append(_plain_answer(n))
    world = answer_world(
        monkeypatch,
        tmp_path,
        retrieval=searches,
        script=_summaries_apart({"main": main, "summary": [SUMMARY] * turns}),
    )

    outcomes = [
        (await world.run(f"Question {n}: restate it.", run_id=f"run-{n}")).outcome
        for n in range(turns)
    ]

    assert outcomes == ["completed"] * turns
    assert await _compactions(world)


async def test_an_overflow_on_a_first_turn_ends_as_the_overflow_and_not_as_a_compaction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """There is no history to summarize, so compaction cannot help, and saying it failed misleads."""
    world = answer_world(
        monkeypatch,
        tmp_path,
        retrieval=ScriptedRetrieval(),
        script=[_refused_as_too_long],
    )

    record = await world.run(QUESTION, run_id="run-1", fails=True, observe_session=True)

    assert record.outcome == f"failed:{ANSWER_CONTEXT_OVERFLOW}"
    assert record.session is not None
    assert record.session["faulted"] is False and record.session["lane_free"] is True
    # Nothing was summarized, and the request the provider refused was not sent again.
    assert sum(len(requests) for requests in record.requests.values()) == 1


async def test_an_overflow_with_nothing_left_to_compact_ends_as_the_overflow_it_was(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A conversation whose earlier turns fit the retained tail has nothing to summarize either,
    and the earlier turn stays what it was."""
    world = answer_world(
        monkeypatch,
        tmp_path,
        retrieval=ScriptedRetrieval(),
        script=[_plain_answer(0), _refused_as_too_long],
    )
    await world.run("Question 0: restate it.", run_id="run-0")

    record = await world.run(
        "Question 1: and again.", run_id="run-1", fails=True, observe_session=True
    )

    assert record.outcome == f"failed:{ANSWER_CONTEXT_OVERFLOW}"
    assert record.session is not None
    assert record.session["faulted"] is False and record.session["lane_free"] is True
    assert sum(len(requests) for requests in record.requests.values()) == 1
    assert not await _compactions(world)


async def test_a_turn_the_output_limit_ended_before_any_answer_ends_as_that_and_is_not_asked_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A first turn has nothing to summarize to leave the model more room, so the Run says the
    model ran out of output, once, and the Session is left usable."""
    cut_off = AssistantTurn(
        text="",
        tool_calls=(),
        stop_reason="length",
        usage_details={"input_tokens": 1000, "output_tokens": 8192},
    )
    world = answer_world(
        monkeypatch,
        tmp_path,
        retrieval=ScriptedRetrieval(),
        script=[cut_off, _plain_answer(0)],
    )

    record = await world.run(QUESTION, run_id="run-1", fails=True, observe_session=True)

    assert record.outcome == f"failed:{ANSWER_OUTPUT_TRUNCATED}"
    assert record.session is not None
    assert record.session["faulted"] is False and record.session["lane_free"] is True
    assert sum(len(requests) for requests in record.requests.values()) == 1


async def test_a_request_found_over_the_input_limit_before_it_is_sent_ends_by_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No model is asked: the Run says its input is over the limit, as acceptance would have said it,
    and not that it failed."""
    world = answer_world(monkeypatch, tmp_path, retrieval=ScriptedRetrieval(), script=[])

    record = await world.run("restate this " * 40_000, run_id="run-1", fails=True)

    assert record.outcome == f"failed:{ANSWER_INPUT_OVERFLOW}"
    assert not world.provider.requests


async def test_a_compaction_that_fails_on_every_attempt_ends_as_the_compaction_that_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The reader is told in static words; the operator's log keeps what each attempt raised."""

    def ledger(month: str, first_berth: int) -> RetrievalResult:
        text = " ".join(
            f"Berth {n} logged one vessel call in {month}."
            for n in range(first_berth, first_berth + 330)
        )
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
            _provider_drops,
        ],
    )

    with caplog.at_level("WARNING"):
        record = await world.run(QUESTION, run_id="run-1", fails=True, observe_session=True)

    assert record.outcome == f"failed:{ANSWER_COMPACTION_FAILED}"
    assert record.session is not None and record.session["faulted"] is False
    attempts = [
        message
        for message in (entry.getMessage() for entry in caplog.records)
        if "could not compact" in message
    ]
    assert len(attempts) == 1
    # Two tails kept the whole history and asked the summarizer nothing; the third was asked, and
    # the summarizer failed: the one failure the kernel ends the Run with names all three.
    assert "attempt 1 (RetainedTailHoldsEverything)" in attempts[0]
    assert "attempt 2 (RetainedTailHoldsEverything)" in attempts[0]
    assert "attempt 3 (RuntimeError): the provider connection dropped" in attempts[0]


def test_the_two_kinds_say_in_static_words_what_the_reader_can_do() -> None:
    assert "new conversation" in ANSWER_CONTEXT_OVERFLOW_MESSAGE
    assert "new conversation" in ANSWER_COMPACTION_FAILED_MESSAGE
    assert ANSWER_CONTEXT_OVERFLOW_MESSAGE != ANSWER_COMPACTION_FAILED_MESSAGE
