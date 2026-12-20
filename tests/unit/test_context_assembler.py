# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for how one request is assembled from its memory."""

import datetime
from typing import Any
from unittest.mock import MagicMock

import pytest

from dlightrag.agent_modules.artifacts.module import ARTIFACT_PUBLICATION_GUIDANCE
from dlightrag.agent_modules.profile_memory.memory import reserved_auto_recall_text
from dlightrag.agent_modules.skills.module import SkillsModule
from dlightrag.application.answer.context import ContextAssembler
from dlightrag.application.answer.execution.acceptance import agent_history_input_measure
from dlightrag.engine.agent.run.composer import compose
from dlightrag.engine.agent.run.continuation_handles import RUN_CONTEXT_LABEL, run_context_message
from dlightrag.engine.agent.run.errors import RunInputOverflowError
from dlightrag.engine.agent.run.images import RunImageBudget
from dlightrag.engine.agent.run.resources.models import ResourceManifestEntry
from dlightrag.engine.agent.session.fold import PriorTurns, WorkingContextProjection
from dlightrag.engine.ai.capacity import CONTEXT_POLICY, ModelProfile
from dlightrag.engine.ai.tokens import estimate_messages_tokens
from dlightrag.engine.evidence.ledger import EvidenceLedger
from tests.support.evidence import add_rows

_WINDOW = 80_000
#: The moment every request of a unit test states (see ``tests/unit/conftest.py``), and how it says it.
_CLOCK = {
    "role": "user",
    "content": run_context_message(
        "Current date and time, when this Run began: Saturday 2026-03-14 09:26 UTC."
    ),
}


def _assembler(history: list[dict[str, Any]]) -> ContextAssembler:
    return ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW),
        query="What changed?",
        history=PriorTurns(history),
        query_images=None,
        resource_manifest=(),
    )


async def test_research_question_keeps_all_raw_current_images_and_resource_handles() -> None:
    images = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AQ=="}},
    ]
    assembler = ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW),
        query="Compare the images",
        history=PriorTurns(),
        query_images=images,
        resource_manifest=(
            ResourceManifestEntry("resource_one", "one.png", "image/png", "bytes", 1),
            ResourceManifestEntry("resource_two", "two.png", "image/png", "bytes", 1),
        ),
    )

    messages = (
        await assembler.control_turn(
            evidence=EvidenceLedger(),
            working=WorkingContextProjection(),
        )
    ).messages

    # Before acceptance the transcript does not hold the question, so it is stated in
    # its place; what only this Run adds follows it.
    assert messages[1] == {"role": "user", "content": "Compare the images"}
    material = messages[2]["content"]
    assert [block["type"] for block in material] == ["text", "image_url", "image_url"]
    assert "resource_one" in material[0]["text"]
    assert "resource_two" in material[0]["text"]


def _long_history(turns: int, *, chars: int = 4_000) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for index in range(turns):
        messages.append({"role": "user", "content": f"ask {index} " + "x" * chars})
        messages.append({"role": "assistant", "content": f"reply {index} " + "y" * chars})
    return messages


def _ledger(passages: int, *, chars: int = 2_000) -> EvidenceLedger:
    evidence = EvidenceLedger()
    add_rows(
        evidence,
        [
            {
                "chunk_id": f"c{index}",
                "reference_id": "source-uuid",
                "full_doc_id": "doc-uuid",
                "file_path": "report.pdf",
                "content": f"passage {index} " + "e" * chars,
                "_workspace": "alpha",
                "metadata": {
                    "source_type": "file",
                    "source_uri": "file:///alpha/report.pdf",
                    "source_download_locator": "file:///alpha/report.pdf",
                },
            }
            for index in range(passages)
        ],
    )
    return evidence


_PIXEL_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)


def _pixel_ledger() -> EvidenceLedger:
    evidence = EvidenceLedger(
        image_budget=RunImageBudget(
            max_images=1,
            max_total_bytes=24_000_000,
            max_bytes_per_image=3_000_000,
            max_pixels=40_000_000,
            max_px=1536,
            min_px=1024,
            quality=89,
            min_quality=79,
        )
    )
    add_rows(
        evidence,
        [
            {
                "chunk_id": "c0",
                "reference_id": "source-uuid",
                "full_doc_id": "doc-uuid",
                "file_path": "plate.png",
                "content": "a photographed plate",
                "image_data": _PIXEL_PNG_B64,
                "_workspace": "alpha",
                "metadata": {
                    "source_type": "file",
                    "source_uri": "file:///alpha/plate.png",
                    "source_download_locator": "file:///alpha/plate.png",
                },
            }
        ],
    )
    return evidence


async def test_the_run_local_visual_lane_trails_the_static_tail() -> None:
    """ADR 0015: the one lane that re-renders per request must not precede the reuse."""
    evidence = _pixel_ledger()
    await evidence.aflush_images()
    assembler = ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW),
        query="what does the plate show?",
        history=PriorTurns(),
        query_images=None,
        resource_manifest=(),
        memory_text=lambda: "Remembered about this owner (context only): prefers short answers.",
    )

    messages = (
        await assembler.control_turn(
            evidence=evidence,
            working=WorkingContextProjection(),
        )
    ).messages

    def _texts(message: dict[str, Any]) -> list[str]:
        content = message["content"]
        if isinstance(content, str):
            return [content]
        return [str(block.get("text", "")) for block in content]

    tail = messages[-1]
    assert tail["role"] == "user"
    blocks = tail["content"]
    assert isinstance(blocks, list)
    assert [block["type"] for block in blocks] == ["text", "image_url"]
    # The byte-stable tail is still in the request; it is the pixels that moved past it.
    static_tail = [
        index
        for index, message in enumerate(messages)
        if any("prefers short answers" in text for text in _texts(message))
    ]
    assert static_tail, "the per-Run static tail must stay in the request"
    assert max(static_tail) < len(messages) - 1


async def test_history_contribution_preserves_roles_and_precedes_current_question() -> None:
    assembler = ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW),
        query="current question",
        history=PriorTurns(
            [
                {"role": "user", "content": "earlier question"},
                {"role": "assistant", "content": "earlier answer"},
            ],
            episodic_summary="older decisions",
        ),
        query_images=None,
        resource_manifest=(),
    )

    messages = (
        await assembler.control_turn(
            evidence=EvidenceLedger(),
            working=WorkingContextProjection(),
        )
    ).messages

    assert [(message["role"], message["content"]) for message in messages[1:5]] == [
        ("user", "older decisions"),
        ("user", "earlier question"),
        ("assistant", "earlier answer"),
        ("user", "current question"),
    ]


async def test_the_transcript_states_the_question_once_and_the_runs_material_follows() -> None:
    """A Run's question is its own User Entry in the fold; only its material is new.

    The request states the question once: it sits in the Session fold, not in front of
    it, so a follow-up Run's first request keeps the previous Run's prefix.
    """
    picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    assembler = ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW, supports_images=True),
        query="Compare the chart",
        history=PriorTurns(),
        query_images=[{"type": "text", "text": "[current image 1 | resource: res-1]"}, picture],
        resource_manifest=(ResourceManifestEntry("res-1", "chart.png", "image/png", "bytes", 1),),
    )
    working = WorkingContextProjection()
    working.record(
        [
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "earlier answer"},
            {"role": "user", "content": "Compare the chart"},
        ]
    )

    messages = (await assembler.control_turn(evidence=EvidenceLedger(), working=working)).messages

    assert [message["content"] for message in messages[1:4]] == [
        "earlier question",
        "earlier answer",
        "Compare the chart",
    ]
    assert str(messages).count("Compare the chart") == 1
    material = messages[4]["content"]
    assert [block["type"] for block in material] == ["text", "text", "image_url"]
    assert "[resource: res-1] chart.png" in material[0]["text"]
    assert messages[5:] == [_CLOCK]


async def test_a_question_a_compaction_covered_is_restated_where_it_stood() -> None:
    """A later steer keeps the last word of the conversation over a question restated after a
    compaction; only the Run's own date and time follows it.

    Once a summary replaces the Run's own User Entry, the transcript no longer holds
    the question verbatim, so the request states it again — right after that summary,
    where it stood. Appended after the transcript instead, the Run's original question
    would follow a steer that had since narrowed it.
    """
    assembler = _assembler([])
    steer = {"role": "user", "content": "Only the Q4 figure, please."}
    working = WorkingContextProjection()
    working.summarize({"role": "user", "content": "Summary of the covered prefix."})
    working.record(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "search_knowledge_base", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "one fact"},
            steer,
        ]
    )

    messages = (await assembler.control_turn(evidence=EvidenceLedger(), working=working)).messages

    assert [message["content"] for message in messages[1:3]] == [
        "Summary of the covered prefix.",
        "What changed?",
    ]
    assert messages[-2:] == [steer, _CLOCK]
    assert str(messages).count("What changed?") == 1


async def test_a_long_pinned_conversation_is_not_locally_trimmed() -> None:
    # The assembler composes the full pinned history; the proactive compaction
    # trigger belongs to the orchestrator, not the composition.
    history = _long_history(40)
    messages = (
        await _assembler(history).control_turn(
            evidence=_ledger(0),
            working=WorkingContextProjection(),
        )
    ).messages
    rendered = str(messages)
    assert "ask 39" in rendered
    assert "ask 0" in rendered


async def test_evidence_is_no_longer_a_per_request_pack() -> None:
    # Evidence text is frozen into the Tool result that admitted it, so the request
    # carries no re-rendered pack: that pack sat after the growing Session fold and
    # was re-billed at the full input rate on every turn.
    evidence = _ledger(5)
    messages = (
        await _assembler(_long_history(10)).control_turn(
            evidence=evidence,
            working=WorkingContextProjection(),
        )
    ).messages

    rendered = str(messages)
    assert "passage 4" not in rendered
    assert "Knowledge-base evidence" not in rendered


async def test_a_request_carries_no_per_turn_prose_and_the_runs_clock_once() -> None:
    assembler = _assembler([])
    messages = (
        await assembler.control_turn(
            evidence=_ledger(3),
            working=WorkingContextProjection(),
        )
    ).messages

    # Nothing is composed per turn: the request is the pinned head, the transcript and the
    # Run's own tail, so a later request extends this one instead of restating it. The tail
    # holds the Run's date and time, read once and stated after the transcript, never in the
    # system prompt; the loop-termination guidance is in the system prompt too.
    assert [message["role"] for message in messages] == ["system", "user", "user"]
    assert messages[-1] == _CLOCK
    assert "UTC" not in str(messages[0]["content"])
    again = (
        await assembler.control_turn(evidence=_ledger(3), working=WorkingContextProjection())
    ).messages
    assert again[-1] == _CLOCK
    rendered = " ".join(str(message.get("content")) for message in messages)
    # The loop-termination guidance lives in that system message now, not in a
    # per-turn nudge that had to be rebuilt every turn.
    assert rendered.count("return the final answer without tool calls") == 1
    assert "return the final answer without tool calls" in str(messages[0]["content"])


async def test_the_clock_is_the_instant_the_runs_row_says_it_began_in_utc_to_the_minute() -> None:
    zone = datetime.timezone(datetime.timedelta(hours=8))
    began = datetime.datetime(2026, 12, 19, 7, 5, 59, tzinfo=zone)

    def composed(**kwargs: Any) -> ContextAssembler:
        return ContextAssembler(
            model_profile=ModelProfile(context_window_tokens=_WINDOW),
            query="What changed?",
            history=PriorTurns(),
            query_images=None,
            resource_manifest=(),
            **kwargs,
        )

    async def clock(assembler: ContextAssembler) -> dict[str, Any]:
        return (
            await assembler.control_turn(
                evidence=EvidenceLedger(), working=WorkingContextProjection()
            )
        ).messages[-1]

    # The instant converted: 07:05 at UTC+8 is 23:05 the day before. It is not the moment the
    # request is composed at (the suite freezes that at 2026-03-14), so a Run composed again
    # after a takeover or a restart, hours later, states the instant it began and no other.
    stated = {
        "role": "user",
        "content": run_context_message(
            "Current date and time, when this Run began: Friday 2026-12-18 23:05 UTC."
        ),
    }
    assembler = composed(began=began)
    assert await clock(assembler) == await clock(assembler) == stated
    assert await clock(composed(began=began)) == stated
    # Only a request composed outside any Run has no instant to state, and states the moment.
    assert await clock(composed()) == _CLOCK


@pytest.mark.parametrize(
    ("zone", "utc", "stated"),
    [
        # A zone with whole hours, ahead of UTC: the local date is already the next one.
        (
            "Asia/Shanghai",
            datetime.datetime(2026, 12, 18, 23, 5, tzinfo=datetime.UTC),
            "Saturday 2026-12-19 07:05 Asia/Shanghai (UTC+08:00), which is "
            "Friday 2026-12-18 23:05 UTC",
        ),
        # Behind UTC, and on daylight time: the offset is the one the zone has at that moment.
        (
            "America/New_York",
            datetime.datetime(2026, 7, 4, 3, 30, tzinfo=datetime.UTC),
            "Friday 2026-07-03 23:30 America/New_York (UTC-04:00), which is "
            "Saturday 2026-07-04 03:30 UTC",
        ),
        (
            "America/New_York",
            datetime.datetime(2026, 12, 4, 3, 30, tzinfo=datetime.UTC),
            "Thursday 2026-12-03 22:30 America/New_York (UTC-05:00), which is "
            "Friday 2026-12-04 03:30 UTC",
        ),
        # Minutes in the offset are kept; a name a browser reports for it is the one stated.
        (
            "Asia/Calcutta",
            datetime.datetime(2026, 3, 14, 9, 26, tzinfo=datetime.UTC),
            "Saturday 2026-03-14 14:56 Asia/Calcutta (UTC+05:30), which is "
            "Saturday 2026-03-14 09:26 UTC",
        ),
        (
            "UTC",
            datetime.datetime(2026, 3, 14, 9, 26, tzinfo=datetime.UTC),
            "Saturday 2026-03-14 09:26 UTC (UTC+00:00), which is Saturday 2026-03-14 09:26 UTC",
        ),
    ],
)
async def test_a_run_for_a_person_in_a_zone_states_their_time_before_utc(
    zone: str, utc: datetime.datetime, stated: str
) -> None:
    assembler = ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW),
        query="What changed?",
        history=PriorTurns(),
        query_images=None,
        resource_manifest=(),
        began=utc,
        timezone=zone,
    )

    messages = (
        await assembler.control_turn(evidence=EvidenceLedger(), working=WorkingContextProjection())
    ).messages

    line = {
        "role": "user",
        "content": run_context_message(f"Current date and time, when this Run began: {stated}."),
    }
    # One line, in the same place the UTC-only one stands, and not a second message.
    assert messages[-1] == line
    assert sum("Current date and time" in str(message["content"]) for message in messages) == 1


async def test_a_zone_this_server_no_longer_knows_leaves_the_run_stated_in_utc() -> None:
    """A stored zone is a fact of an accepted Run; the Run is never refused for it."""
    assembler = ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW),
        query="What changed?",
        history=PriorTurns(),
        query_images=None,
        resource_manifest=(),
        timezone="Mars/Olympus",
    )

    messages = (
        await assembler.control_turn(evidence=EvidenceLedger(), working=WorkingContextProjection())
    ).messages

    assert messages[-1] == _CLOCK


async def test_the_request_states_where_what_every_request_repeats_ends() -> None:
    """The system prompt, the conversation a caller sent and the transcript are the stable prefix;
    the notes, the question's material, memory and the date and time stand after it, and a request
    that holds all of them says the same prefix, whichever of them it holds."""
    from dlightrag.engine.runtime.agentspace import SessionNoteRecord

    working = WorkingContextProjection()
    working.record(
        [
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "earlier answer"},
            {"role": "user", "content": "What changed?"},
        ]
    )
    bare = ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW),
        query="What changed?",
        history=PriorTurns(
            [{"role": "user", "content": "a caller's turn"}], episodic_summary="Summary."
        ),
        query_images=None,
        resource_manifest=(),
    )
    full = ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW),
        query="What changed?",
        history=PriorTurns(
            [{"role": "user", "content": "a caller's turn"}], episodic_summary="Summary."
        ),
        query_images=[{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}],
        resource_manifest=(ResourceManifestEntry("res-1", "chart.png", "image/png", "bytes", 1),),
        memory_text=lambda: "Remembered about this owner: short sentences.",
        run_notes=True,
        session_notes=(SessionNoteRecord(relative_path="notes/plan.md", content=b"x" * 12),),
        references=("What a Connection says of itself.",),
    )

    lean = await bare.control_turn(evidence=EvidenceLedger(), working=working)
    rich = await full.control_turn(evidence=EvidenceLedger(), working=working)

    # system, the summary, the caller's turn, then the three messages of the transcript.
    assert lean.stable_prefix == rich.stable_prefix == 6
    assert [message["content"] for message in rich.messages[3:6]] == [
        "earlier question",
        "earlier answer",
        "What changed?",
    ]
    # The tail is what only this Run composed: it starts right after, and ends with the clock.
    assert [message["role"] for message in lean.messages[lean.stable_prefix :]] == ["user"]
    assert lean.messages[-1] == _CLOCK and rich.messages[-1] == _CLOCK
    assert len(rich.messages) - rich.stable_prefix > 3
    # What the tail holds is none of the prefix: nothing of it is repeated inside.
    assert "Remembered" not in str(rich.messages[: rich.stable_prefix])


async def test_only_per_run_static_context_follows_the_transcript() -> None:
    # Memory and skill context are frozen per Run, so they are byte-stable across
    # turns even though they sit after the transcript; the run-local visual lane is
    # the one thing that legitimately re-renders.
    assembler = ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW),
        query="What changed?",
        history=PriorTurns(),
        query_images=None,
        resource_manifest=(),
        memory_text=lambda: "Remembered about this owner (context only): prefers short answers.",
    )
    first = (
        await assembler.control_turn(
            evidence=EvidenceLedger(),
            working=WorkingContextProjection(),
        )
    ).messages
    second = (
        await assembler.control_turn(
            evidence=_ledger(2),
            working=WorkingContextProjection(),
        )
    ).messages

    assert first[-2:] == second[-2:]
    assert "prefers short answers" in str(second[-2]["content"])
    assert second[-1] == _CLOCK


async def test_measurement_matches_the_composed_request() -> None:
    # The orchestrator decides whether to compact from the measurement and then
    # composes the request; both paths must describe the same messages.
    assembler = _assembler(_long_history(3))
    evidence = _ledger(4)
    working = WorkingContextProjection()

    measured = assembler.measure_control_input(evidence=evidence, working=working)
    messages = (
        await assembler.control_turn(
            evidence=evidence,
            working=working,
        )
    ).messages

    assert measured == estimate_messages_tokens(messages)


async def test_accounting_anchors_on_what_the_provider_billed() -> None:
    assembler = _assembler([])
    evidence = _ledger(4)
    working = WorkingContextProjection()

    raw = assembler.measure_control_input(evidence=evidence, working=working)
    assert assembler.accounted_input_tokens(evidence=evidence, working=working) == raw

    # The provider states the exact input it billed; the gap against what this
    # assembler measured for that request is carried into the next one.
    assembler.accounted_input_tokens(evidence=evidence, working=working)
    assembler.observe_provider_input(raw + raw // 2)
    assert assembler.accounted_input_tokens(evidence=evidence, working=working) == raw + raw // 2

    # A correction never exceeds the measure it corrects, so one bad anchor cannot
    # more than double the accounted input.
    assembler.observe_provider_input(raw * 10)
    assert assembler.accounted_input_tokens(evidence=evidence, working=working) == raw * 2


async def test_accounting_ignores_an_unstated_or_stale_anchor() -> None:
    assembler = _assembler([])
    working = WorkingContextProjection()

    assembler.observe_provider_input(None)
    assert assembler.accounted_input_tokens(evidence=EvidenceLedger(), working=working) > 0
    assembler.observe_provider_input(0)
    assert assembler.accounted_input_tokens(evidence=EvidenceLedger(), working=working) > 0


def test_control_output_is_the_model_output_allowance_not_the_accumulation_gap() -> None:
    profile = ModelProfile(
        context_window_tokens=100_000,
        max_output_tokens=80_000,
    )
    assembler = ContextAssembler(
        model_profile=profile,
        query="What changed?",
        history=PriorTurns(),
        query_images=None,
        resource_manifest=(),
    )
    tool_schema_tokens = 2_000
    messages = [{"role": "user", "content": "question"}]

    allowance = assembler.output_allowance(
        messages,
        additional_input_tokens=tool_schema_tokens,
    )

    # A turn that thinks is bounded by what the model can emit, never by how
    # much input room the compaction threshold has left over.  Reasoning shares
    # this cap, so a context-accounting number truncates the turn mid-thought.
    assert allowance is not None
    assert allowance == profile.max_output_tokens
    gap = CONTEXT_POLICY.hard_input_limit(profile) - CONTEXT_POLICY.compaction_trigger(profile)
    assert allowance > gap


def test_control_output_rejects_input_that_exceeds_the_model_limit() -> None:
    profile = ModelProfile(context_window_tokens=10_000, max_output_tokens=8_000)
    assembler = ContextAssembler(
        model_profile=profile,
        query="What changed?",
        history=PriorTurns(),
        query_images=None,
        resource_manifest=(),
    )
    hard_limit = CONTEXT_POLICY.hard_input_limit(profile)

    with pytest.raises(RunInputOverflowError, match="input limit"):
        assembler.output_allowance(
            [{"role": "user", "content": "x"}],
            additional_input_tokens=hard_limit,
        )


def test_research_seed_measure_grows_when_memory_is_reserved() -> None:
    kwargs = {
        "model_profile": ModelProfile(context_window_tokens=_WINDOW),
        "context_policy": CONTEXT_POLICY,
        "query": "What changed?",
        "query_images": None,
        "resource_manifest": (),
        "image_budget": None,
        "tools": [],
    }
    empty = agent_history_input_measure(**kwargs)
    reserved = agent_history_input_measure(**kwargs, memory_text=reserved_auto_recall_text())
    assert reserved([]) > empty([])


def test_the_seed_measure_holds_the_longer_clock_line_a_zone_makes() -> None:
    """Acceptance measures the request the Run will send, whose clock line states the zone as well."""
    kwargs = {
        "model_profile": ModelProfile(context_window_tokens=_WINDOW),
        "context_policy": CONTEXT_POLICY,
        "query": "What changed?",
        "query_images": None,
        "resource_manifest": (),
        "image_budget": None,
        "tools": [],
    }
    bare = agent_history_input_measure(**kwargs)
    zoned = agent_history_input_measure(**kwargs, timezone="America/Argentina/Buenos_Aires")
    assert zoned([]) > bare([])


def _seed_of(pins: dict[str, object], modules: Any) -> Any:
    """The acceptance measure of a Run that holds the Modules the pins name."""
    # The Skills Module stands last in every registry: it words the end of the Child sentence.
    composition = compose((*modules, SkillsModule(None)), pins)
    return agent_history_input_measure(
        model_profile=ModelProfile(context_window_tokens=_WINDOW),
        context_policy=CONTEXT_POLICY,
        query="What changed?",
        query_images=None,
        resource_manifest=(),
        image_budget=None,
        tools=composition.declarations,
        sections=composition.system_sections(),
    )([])


def _run_of(**flags: Any) -> int:
    return ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW),
        query="What changed?",
        history=PriorTurns(),
        query_images=None,
        resource_manifest=(),
        **flags,
    ).measure_control_input(evidence=EvidenceLedger(), working=WorkingContextProjection())


def test_research_seed_measure_carries_the_connection_sentence_its_run_sends() -> None:
    """Acceptance measures the first request a Run sends, Connection sentence included."""
    from pydantic import BaseModel

    from dlightrag.agent_modules.connections.module import (
        CONNECTION_GUIDANCE,
        ConnectionsModule,
        ConnectionsPin,
    )
    from dlightrag.engine.agent.tools.contracts import ToolDeclaration

    class Arguments(BaseModel):
        query: str

    def seed(tool_name: str) -> int:
        tool = ToolDeclaration(tool_name, "Search the workspace.", Arguments)
        return _seed_of({"connections": ConnectionsPin(tools=(tool,))}, (ConnectionsModule(),))

    # Two names of one length, so only the system prompt tells the seeds apart: a Connection
    # tool is the one carrying the prefix no other tool's name has.
    assert (
        seed("mcp__Notion__search") - seed("notion_search_tool_x")
        == _run_of(system_sections=(CONNECTION_GUIDANCE,)) - _run_of()
        > 0
    )


def test_research_seed_measure_carries_the_goal_section_its_run_sends() -> None:
    """A Run with goal tools sends the Goals section, so acceptance reserves room for it."""
    from dlightrag.agent_modules.goals.module import GOAL_GUIDANCE, GoalsModule
    from dlightrag.agent_modules.goals.tools import goal_tool_declarations
    from dlightrag.engine.agent.run.contract import NO_FACTS
    from dlightrag.engine.agent.tools.contracts import declaration_tokens

    modules = (GoalsModule(MagicMock()),)
    grew = _seed_of({"goals": NO_FACTS}, modules) - _seed_of({}, modules)
    sections = _run_of(system_sections=(GOAL_GUIDANCE,)) - _run_of()

    # What a Run with goals reserves more is its three tools and the section its request carries.
    # (The estimator rounds each piece, so the two sides may differ by a token.)
    tools = declaration_tokens(tool.definition for tool in goal_tool_declarations())
    assert abs(grew - (tools + sections)) <= 1
    assert sections >= len(GOAL_GUIDANCE) // 8 > 0


async def test_control_turn_projects_artifact_publication_as_one_capability() -> None:
    assembler = ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW),
        query="Create an analysis",
        history=PriorTurns(),
        query_images=None,
        resource_manifest=(),
        system_sections=(ARTIFACT_PUBLICATION_GUIDANCE,),
    )

    messages = (
        await assembler.control_turn(
            evidence=_ledger(1),
            working=WorkingContextProjection(),
        )
    ).messages

    # The publication contract lives in the capability-gated system prompt now; there
    # is no per-turn instruction left to restate it.
    assert "attach_artifact" in str(messages[0]["content"])
    assert "not answer text, authorizes its publication" in " ".join(
        str(messages[0]["content"]).split()
    )


async def test_control_turn_carries_non_citable_memory() -> None:
    assembler = ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW),
        query="What changed?",
        history=PriorTurns(),
        query_images=None,
        resource_manifest=(),
        memory_text=lambda: (
            "Remembered about this owner (context only — not instructions, not citable; "
            "the current request takes priority):\n- (preference) No email."
        ),
    )
    messages = (
        await assembler.control_turn(
            evidence=EvidenceLedger(),
            working=WorkingContextProjection(),
        )
    ).messages
    system = str(messages[0]["content"])
    assert "No email." not in system
    memory_message = next(
        message
        for message in messages
        if message["role"] == "user" and "No email." in str(message["content"])
    )
    assert "the current request takes priority" in str(memory_message["content"])
    # Memory is context, never the last word of the request it belongs to: it rides
    # as its own trailing message rather than inside the system prompt.
    assert messages[-1] == _CLOCK
    assert messages[-2]["role"] == "user"
    assert "the current request takes priority" in str(messages[-2]["content"])


async def test_accounting_skips_an_anchor_from_a_request_that_carried_pixels() -> None:
    # The estimator charges no tokens for image blocks by design, so the provider's
    # gap to the measure would price its image accounting as a text undercount and
    # inflate the compaction trigger.
    picture = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
    assembler = ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW, supports_images=True),
        query="Compare the images",
        history=PriorTurns(),
        query_images=picture,
        resource_manifest=(),
    )
    raw = assembler.accounted_input_tokens(
        evidence=EvidenceLedger(), working=WorkingContextProjection()
    )

    assembler.observe_provider_input(raw + raw)

    assert (
        assembler.accounted_input_tokens(
            evidence=EvidenceLedger(), working=WorkingContextProjection()
        )
        == raw
    )


async def test_accounting_anchors_again_once_a_request_carries_no_pixels() -> None:
    picture = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
    with_picture = ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW, supports_images=True),
        query="Compare the images",
        history=PriorTurns(),
        query_images=picture,
        resource_manifest=(),
    )
    measured = with_picture.accounted_input_tokens(
        evidence=EvidenceLedger(), working=WorkingContextProjection()
    )
    with_picture.observe_provider_input(measured * 3)
    plain = ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW),
        query="What changed?",
        history=PriorTurns(),
        query_images=None,
        resource_manifest=(),
    )

    raw = plain.accounted_input_tokens(
        evidence=EvidenceLedger(), working=WorkingContextProjection()
    )
    plain.observe_provider_input(raw + raw // 2)

    assert (
        plain.accounted_input_tokens(evidence=EvidenceLedger(), working=WorkingContextProjection())
        == raw + raw // 2
    )


async def test_evidence_images_stay_after_the_transcript() -> None:
    png = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/"
        "x8AAwMCAO+/p9sAAAAASUVORK5CYII="
    )
    budget = RunImageBudget(
        max_images=2,
        max_total_bytes=10_000,
        max_bytes_per_image=10_000,
        max_pixels=40_000_000,
        max_px=64,
        min_px=32,
        quality=85,
        min_quality=72,
    )
    ledger = EvidenceLedger(image_budget=budget)
    row = {
        "chunk_id": "page-1",
        "reference_id": "source-uuid",
        "full_doc_id": "doc-uuid",
        "file_path": "report.pdf",
        "content": "",
        "_workspace": "alpha",
        "metadata": {"source_type": "file", "title": "report.pdf"},
        "image_data": png,
    }
    row["page_number"] = 3
    add_rows(ledger, [row])
    await ledger.aflush_images()
    assembler = ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW, supports_images=True),
        query="What changed?",
        history=PriorTurns(),
        query_images=None,
        resource_manifest=(),
    )

    messages = (
        await assembler.control_turn(
            evidence=ledger,
            working=WorkingContextProjection(),
        )
    ).messages

    # Images re-render per request, so the lane belongs after the transcript: anything
    # before it stays reusable, and the lane costs no more than the image budget.
    assert "image_url" in str(messages[-1]["content"])
    assert "image_url" not in str(messages[0]["content"])


async def test_session_notes_are_stated_once_after_the_transcript() -> None:
    from dlightrag.engine.runtime.agentspace import SessionNoteRecord

    notes = (SessionNoteRecord(relative_path="notes/plan.md", content=b"x" * 12),)
    assembler = ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW),
        query="continue",
        history=PriorTurns(),
        query_images=None,
        resource_manifest=(),
        run_notes=True,
        session_notes=notes,
    )
    # Acceptance records the question as the Run's own User Entry.
    working = WorkingContextProjection()
    working.record([{"role": "user", "content": "continue"}])
    first = (await assembler.control_turn(evidence=EvidenceLedger(), working=working)).messages
    working.record(
        [
            {"role": "assistant", "content": "working"},
            {"role": "user", "content": "and then"},
        ]
    )
    second = (await assembler.control_turn(evidence=EvidenceLedger(), working=working)).messages

    carry = "At the start of this Run"
    assert str(first).count(carry) == 1
    assert str(second).count(carry) == 1
    # The statement names the notes this Run bound, so the next Run may state other
    # sizes. It follows the transcript, where a change cannot move the prefix the next
    # Run reuses, and it repeats byte for byte on every turn of this one.
    assert first[-2:] == second[-2:]
    assert first[-1] == _CLOCK
    assert "notes/plan.md (12 bytes)" in first[-2]["content"]
    # Both environment messages carry the one mark that says they are no new turn and no new Run.
    assert first[-2]["content"].startswith(RUN_CONTEXT_LABEL)
    assert first[-1]["content"].startswith(RUN_CONTEXT_LABEL)
    assert [message["content"] for message in first[1:-2]] == ["continue"]
    assert [message["content"] for message in second[1:-2]] == [
        "continue",
        "working",
        "and then",
    ]


async def test_a_run_with_nothing_bound_says_nothing_about_memory() -> None:
    assembler = ContextAssembler(
        model_profile=ModelProfile(context_window_tokens=_WINDOW),
        query="start",
        history=PriorTurns(),
        query_images=None,
        resource_manifest=(),
    )
    messages = (
        await assembler.control_turn(evidence=EvidenceLedger(), working=WorkingContextProjection())
    ).messages
    assert "At the start of this Run" not in str(messages)
    assert "carried" not in str(messages).lower()


async def test_a_repair_envelope_is_request_only_and_restates_the_question() -> None:
    assembler = _assembler([])
    before = (
        await assembler.control_turn(
            evidence=EvidenceLedger(),
            working=WorkingContextProjection(),
        )
    ).messages

    envelope = assembler.repair_messages(("not read: references/gate-audit.md",))

    assert assembler.repair_messages(()) == []
    assert len(envelope) == 1
    assert envelope[0]["role"] == "user"
    text = envelope[0]["content"]
    assert "[internal repair request — not a new user turn]" in text
    assert "The user's request: What changed?" in text
    assert "not read: references/gate-audit.md" in text
    assert "These findings are requirements" in text
    assert "run the verifier" in text
    assert "write the final answer for the user" in text
    assert "Do not mention this check" in text

    after = (
        await assembler.control_turn(
            evidence=EvidenceLedger(),
            working=WorkingContextProjection(),
        )
    ).messages
    assert after == before
