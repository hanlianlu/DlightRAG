# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Automatic checkpoint compaction parsing and projection contracts."""

from datetime import UTC, datetime
from typing import Any

import pytest

from dlightrag.engine.agent.run.compaction import (
    _MAX_DURABLE_HANDLES,
    CompactionCoordinator,
    CompactionUnavailable,
    parse_compaction_summary,
)
from dlightrag.engine.agent.run.continuation_handles import (
    MAX_NAMED_SESSION_NOTES,
    MAX_SPILL_HANDLES,
)
from dlightrag.engine.agent.session.effects import ToolResultEntry
from dlightrag.engine.agent.session.entries import (
    AssistantMessageEntry,
    SessionEntry,
    ToolResultMessageEntry,
    UserMessageEntry,
)
from dlightrag.engine.agent.session.fold import project_session_messages
from dlightrag.engine.agent.session.ids import (
    AttemptId,
    EntryId,
    IntentId,
    LaneId,
    SessionId,
)
from dlightrag.engine.agent.session.memory import MemoryAgentSessionRepository
from dlightrag.engine.agent.session.projection import CompactionSummary, render_compaction_summary
from dlightrag.engine.agent.session.registers import LaneHead, LaneState, SetRegister
from dlightrag.engine.agent.session.transactions import (
    RegisterExpectation,
    SessionTransaction,
    TransactionCommit,
)
from dlightrag.engine.ai.capacity import ContextPolicy, ModelProfile
from dlightrag.engine.ai.fingerprints import ModelInvocationFingerprint
from dlightrag.engine.ai.messages import AssistantTurn, ToolCall
from dlightrag.engine.ai.providers.openai_response import response_input
from dlightrag.engine.ai.replay import bind_provider_replay, messages_for_model
from tests.support.session_turns import commit_tool_exchanges, commit_turn


def test_compaction_summary_parser_preserves_typed_sections() -> None:
    summary = parse_compaction_summary(
        """## Goal
Ship the runtime.

## Constraints & Preferences
No generic workflow.

## Progress
Done: Runtime.

## Key Decisions
Total state.

## Next Steps
Review.

## Critical Context
Recovery uses the same interpreter.
"""
    )
    assert summary.goal == "Ship the runtime."
    assert summary.constraints_preferences == "No generic workflow."
    assert summary.progress == "Done: Runtime."
    assert summary.decisions == "Total state."
    assert summary.next_steps == "Review."
    assert summary.critical_context == "Recovery uses the same interpreter."


def test_compaction_summary_requires_a_goal() -> None:
    with pytest.raises(ValueError, match="goal"):
        parse_compaction_summary("## Progress\nNothing")


def test_unknown_compaction_sections_are_not_silently_dropped() -> None:
    summary = parse_compaction_summary("## Goal\nShip.\n\n## Extra\nKeep this.")
    assert "## Extra" in summary.critical_context
    assert "Keep this." in summary.critical_context


@pytest.mark.asyncio
async def test_compaction_removes_or_retains_whole_response_tool_exchanges() -> None:
    store = MemoryAgentSessionRepository[None]()
    session_id = SessionId.new()
    root = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        content="question",
    )

    fingerprint = ModelInvocationFingerprint("openai", "gpt-test", None, "response")

    def native_items(label: str) -> list[dict[str, object]]:
        return [
            {
                "id": f"rs-{label}",
                "type": "reasoning",
                "status": "completed",
                "summary": [{"type": "summary_text", "text": f"reason {label}"}],
            },
            {
                "id": f"fc-{label}",
                "type": "function_call",
                "status": "completed",
                "call_id": f"call-{label}",
                "name": "lookup",
                "arguments": f'{{"value":"{label}"}}',
            },
        ]

    def assistant(parent: EntryId, label: str) -> AssistantMessageEntry:
        bound = bind_provider_replay(
            AssistantTurn(
                text="",
                stop_reason="tool_use",
                tool_calls=(ToolCall(f"call-{label}", "lookup", {"value": label}),),
                provider_state={"response_replay": {"v": 1, "items": native_items(label)}},
            ),
            fingerprint,
        )
        return AssistantMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            parent_entry_id=parent,
            timestamp=datetime.now(UTC),
            content="",
            stop_reason="tool_use",
            tool_calls=bound.tool_calls,
            provider_state=bound.provider_state,
        )

    def result(parent: EntryId, label: str) -> ToolResultMessageEntry:
        return ToolResultMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            parent_entry_id=parent,
            timestamp=datetime.now(UTC),
            result=ToolResultEntry.text(
                tool_name="lookup",
                call_id=f"call-{label}",
                outcome="succeeded",
                text=f"result {label}",
            ),
            intent_id=IntentId.new(),
            source_index=0,
            contract_version=1,
            input_schema_digest="a" * 64,
            replay_policy="never",
            attempt_id=AttemptId.new(),
            effective_input_digest=("b" if label == "old" else "c") * 64,
        )

    old_call = assistant(root.entry_id, "old")
    old_result = result(old_call.entry_id, "old")
    new_call = assistant(old_result.entry_id, "new")
    new_result = result(new_call.entry_id, "new")
    head = LaneHead(LaneId.main(), new_result.entry_id)
    state = LaneState(LaneId.main())
    committed = await store.transact(
        session_id=session_id,
        fencing_epoch=1,
        transaction=SessionTransaction.from_parts(
            entries=[root, old_call, old_result, new_call, new_result],
            register_writes=[SetRegister(head), SetRegister(state)],
            expectations=[
                RegisterExpectation(head.ref, None),
                RegisterExpectation(state.ref, None),
            ],
        ),
    )
    assert isinstance(committed, TransactionCommit)

    async def stream_model(**_kwargs):
        yield "## Goal\nKeep the newest complete exchange."

    coordinator = CompactionCoordinator(
        model_profile=ModelProfile(context_window_tokens=100_000),
        context_policy=ContextPolicy(retained_tail_tokens=0),
        stream_model=stream_model,
    )
    snapshot = await store.load(session_id)
    projection, _outcome = await coordinator.prepare(
        snapshot,
        tail_target_tokens=0,
        accounted_before=100,
        trace={},
    )
    canonical = project_session_messages(snapshot.tree.ancestry(), projection)
    prepared = messages_for_model(canonical, fingerprint)
    wire = response_input(prepared)

    assert projection.covered_through_entry_id == old_result.entry_id
    assert "reason old" not in str(canonical)
    assert "call-old" not in str(canonical)
    assert "result old" not in str(canonical)
    assert canonical[1]["provider_state"] == new_call.provider_state
    assert wire[1:] == [
        *native_items("new"),
        {
            "type": "function_call_output",
            "call_id": "call-new",
            "output": "result new",
        },
    ]


@pytest.mark.asyncio
async def test_coordinator_compacts_the_exchanges_before_the_newest_without_a_baseline_register() -> (
    None
):
    store = MemoryAgentSessionRepository[None]()

    session_id = SessionId.new()
    _question, ((_old_call, old_result), (new_call, _new_result)) = await commit_tool_exchanges(
        store, session_id, "question " * 200
    )

    async def stream_model(**_kwargs):
        yield "## Goal\nPreserve the old turn."

    coordinator = CompactionCoordinator(
        model_profile=ModelProfile(context_window_tokens=100_000),
        context_policy=ContextPolicy(
            requested_output_reserve_tokens=1_000,
            dynamic_context_reserve_tokens=1_000,
            retained_tail_tokens=0,
        ),
        stream_model=stream_model,
    )
    snapshot = await store.load(session_id)
    projection, outcome = await coordinator.prepare(
        snapshot,
        tail_target_tokens=0,
        accounted_before=100,
        trace={},
    )

    assert projection.covered_through_entry_id == old_result.entry_id
    assert projection.first_retained_entry_id == new_call.entry_id
    assert outcome.covered_through_sequence == snapshot.tree.ancestry()[2].sequence


@pytest.mark.asyncio
async def test_compaction_keeps_the_runs_source_handles_re_readable() -> None:
    """A compacted transcript loses the passages it showed; their handles stay.

    The former framework field had no authority once temporary Tool Arguments were
    deleted, and the pair was deliberately emptied. The Evidence ledger is the record
    of what the run actually admitted, so handles come from there instead.
    """
    store = MemoryAgentSessionRepository[None]()

    session_id = SessionId.new()
    await commit_tool_exchanges(store, session_id, "question " * 200)

    async def stream_model(**_kwargs):
        yield "## Goal\nPreserve the old turn."

    coordinator = CompactionCoordinator(
        model_profile=ModelProfile(context_window_tokens=100_000),
        context_policy=ContextPolicy(
            requested_output_reserve_tokens=1_000,
            dynamic_context_reserve_tokens=1_000,
            retained_tail_tokens=0,
        ),
        stream_model=stream_model,
    )
    projection, _outcome = await coordinator.prepare(
        await store.load(session_id),
        tail_target_tokens=0,
        accounted_before=100,
        durable_handles=("[1] report.pdf", "[1] report.pdf", "  ", "[2] memo.docx"),
        trace={},
    )

    assert projection.summary is not None
    summary = CompactionSummary.from_canonical_json(projection.summary)
    # Deduplicated, blank-free, and ordered as the ledger admitted them.
    assert summary.durable_handles == ["[1] report.pdf", "[2] memo.docx"]
    assert "durable handles (re-readable, not evidence)" in render_compaction_summary(
        projection.summary
    )


def test_the_spill_share_leaves_room_for_evidence_under_the_summary_cap() -> None:
    """Two numbers in two modules decide whether Evidence can be starved.

    Raising the spill share to the summary's whole cap would make a retrieval-heavy
    Run's citation handles silently disappear, which is the failure the reserved
    share exists to prevent, so the relationship is asserted rather than assumed.
    """
    assert MAX_SPILL_HANDLES + 1 <= _MAX_DURABLE_HANDLES


@pytest.mark.asyncio
async def test_the_summary_carries_the_bounded_deduplicated_run_notes() -> None:
    """One coordinator call is where a note list becomes committed continuation memory.

    The orchestrator test records the argument and the compose test bounds the
    lines, so without this the field could stop accepting notes and every test
    would stay green — the hole the spill handle test was written to close.
    """
    store = MemoryAgentSessionRepository[None]()

    session_id = SessionId.new()
    await commit_tool_exchanges(store, session_id, "question " * 200)

    async def stream_model(**_kwargs):
        yield "## Goal\nKeep working from the notes."

    coordinator = CompactionCoordinator(
        model_profile=ModelProfile(context_window_tokens=100_000),
        context_policy=ContextPolicy(
            requested_output_reserve_tokens=1_000,
            dynamic_context_reserve_tokens=1_000,
            retained_tail_tokens=0,
        ),
        stream_model=stream_model,
    )
    notes = [f"[note] notes/{index}.md (12 bytes)" for index in range(MAX_NAMED_SESSION_NOTES + 4)]
    projection, _outcome = await coordinator.prepare(
        await store.load(session_id),
        tail_target_tokens=0,
        accounted_before=100,
        run_notes=(*notes, "  ", notes[0]),
        trace={},
    )

    summary_json = projection.summary
    assert summary_json is not None
    summary = CompactionSummary.from_canonical_json(summary_json)
    assert summary.run_notes == notes[:MAX_NAMED_SESSION_NOTES]
    assert "Session notes (re-readable, not evidence):" in render_compaction_summary(summary_json)


@pytest.mark.asyncio
async def test_a_prefix_with_no_complete_exchange_is_unavailable_not_a_failure() -> None:
    """Unavailability is a property of the Session, so the Run keeps going.

    Measured live: a Run whose retained tail was one oversized exchange was over the
    trigger again, and the projection's whole uncovered prefix held no exchange start,
    so every attempt — three of them, each with a smaller tail — failed identically and
    the Run died. Nothing about retrying could have helped, and the request was inside
    the hard input limit, so the honest answer is "no compaction is possible".
    """
    store = MemoryAgentSessionRepository[None]()

    session_id = SessionId.new()
    await commit_turn(store, session_id, "current question")
    summarized = False

    async def stream_model(**_kwargs):
        nonlocal summarized
        summarized = True
        yield "## Goal\nnever reached"

    coordinator = CompactionCoordinator(
        model_profile=ModelProfile(context_window_tokens=100_000),
        context_policy=ContextPolicy(retained_tail_tokens=0),
        stream_model=stream_model,
    )

    with pytest.raises(CompactionUnavailable):
        await coordinator.prepare(
            await store.load(session_id),
            tail_target_tokens=0,
            accounted_before=100,
            trace={},
        )
    assert summarized is False


@pytest.mark.asyncio
async def test_tier1_micro_compaction_elides_old_large_tool_results_without_llm() -> None:
    """Tier-1 micro-compaction reclaims large pre-tail ToolResults with zero LLM calls,
    keeps load_skill and the retained tail verbatim, and falls through to Tier-2 once exhausted."""
    from dlightrag.engine.agent.session.registers import (
        ContextProjectionRegister,
        decode_register,
    )

    store = MemoryAgentSessionRepository[None]()
    session_id = SessionId.new()
    root = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        content="analyze filings",
    )

    def _assistant(parent: EntryId, call_id: str, tool_name: str) -> AssistantMessageEntry:
        return AssistantMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            parent_entry_id=parent,
            timestamp=datetime.now(UTC),
            content=f"calling {tool_name}",
            stop_reason="tool_use",
            tool_calls=(ToolCall(call_id, tool_name, {"q": call_id}),),
        )

    def _tool_result(
        parent: EntryId,
        call_id: str,
        tool_name: str,
        text: str,
        *,
        facts: dict[str, object] | None = None,
    ) -> ToolResultMessageEntry:
        return ToolResultMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            parent_entry_id=parent,
            timestamp=datetime.now(UTC),
            result=ToolResultEntry.text(
                tool_name=tool_name,
                call_id=call_id,
                outcome="succeeded",
                text=text,
                facts=facts,
            ),
            intent_id=IntentId.new(),
            source_index=0,
            contract_version=1,
            input_schema_digest="a" * 64,
            replay_policy="replayable",
            attempt_id=AttemptId.new(),
            effective_input_digest="b" * 64,
        )

    # 1) protected tools (load_skill, get_goal, memory_lookup — must NOT be elided even though large)
    skill_asst = _assistant(root.entry_id, "c-skill", "load_skill")
    skill_res = _tool_result(skill_asst.entry_id, "c-skill", "load_skill", "SKILL RULE " * 400)
    goal_asst = _assistant(skill_res.entry_id, "c-goal", "get_goal")
    goal_res = _tool_result(goal_asst.entry_id, "c-goal", "get_goal", "GOAL CRITERIA " * 200)
    mem_asst = _assistant(goal_res.entry_id, "c-mem", "memory_lookup")
    mem_res = _tool_result(mem_asst.entry_id, "c-mem", "memory_lookup", "USER PREF " * 200)
    # 2) two large pre-tail read/search results (eligible for Tier-1 elision)
    old1_asst = _assistant(mem_res.entry_id, "c-old1", "read")
    old1_res = _tool_result(
        old1_asst.entry_id,
        "c-old1",
        "read",
        "FILING TABLE ROW " * 600,
        facts={"path": "workspace/10k.txt"},
    )
    old2_asst = _assistant(old1_res.entry_id, "c-old2", "search_web")
    old2_res = _tool_result(old2_asst.entry_id, "c-old2", "search_web", "SEARCH SNIPPET " * 600)
    # 3) recent tail exchange (must remain verbatim)
    tail_asst = _assistant(old2_res.entry_id, "c-tail", "read")
    tail_res = _tool_result(tail_asst.entry_id, "c-tail", "read", "RECENT TAIL DATA " * 80)

    entries = (
        root,
        skill_asst,
        skill_res,
        goal_asst,
        goal_res,
        mem_asst,
        mem_res,
        old1_asst,
        old1_res,
        old2_asst,
        old2_res,
        tail_asst,
        tail_res,
    )
    head = LaneHead(LaneId.main(), tail_res.entry_id)
    state = LaneState(LaneId.main())
    committed = await store.transact(
        session_id=session_id,
        fencing_epoch=1,
        transaction=SessionTransaction.from_parts(
            entries=list(entries),
            register_writes=[SetRegister(head), SetRegister(state)],
            expectations=[
                RegisterExpectation(head.ref, None),
                RegisterExpectation(state.ref, None),
            ],
        ),
    )
    assert isinstance(committed, TransactionCommit)

    llm_calls = 0

    async def stream_model(**_kwargs):
        nonlocal llm_calls
        llm_calls += 1
        yield "## Goal\nAnalyze filings.\n\n## Progress\nRead 10-K."

    profile = ModelProfile(context_window_tokens=16_000)
    policy = ContextPolicy(
        requested_output_reserve_tokens=1_000,
        dynamic_context_reserve_tokens=1_000,
        retained_tail_tokens=600,
    )
    from dlightrag.agent_modules.goals.tools import get_goal_declaration
    from dlightrag.agent_modules.profile_memory.tools import lookup_declaration
    from dlightrag.engine.agent.session.plan import AgentRunPlan
    from dlightrag.engine.agent.skills import load_skill_declaration

    plan = AgentRunPlan.from_tools(
        (load_skill_declaration(), get_goal_declaration(), lookup_declaration()),
        model_role="query",
        context_policy_revision="test",
    )
    protected_tools = frozenset(tool.name for tool in plan.tools if not tool.compactable)
    assert protected_tools == frozenset({"load_skill", "get_goal", "memory_lookup"})
    coordinator = CompactionCoordinator(
        model_profile=profile,
        context_policy=policy,
        stream_model=stream_model,
        protected_tools=protected_tools,
    )
    trigger = policy.compaction_trigger(profile)

    # First compaction: Tier-1 handles it with 0 LLM calls.
    trace: dict[str, object] = {}
    projection, outcome = await coordinator.prepare(
        await store.load(session_id),
        tail_target_tokens=600,
        accounted_before=trigger + 500,
        trace=trace,
    )
    assert llm_calls == 0
    assert outcome.micro is True
    assert outcome.call is None
    assert outcome.elided_count == 2
    assert set(projection.elided_entry_ids) == {old1_res.entry_id, old2_res.entry_id}
    assert skill_res.entry_id not in projection.elided_entry_ids
    assert goal_res.entry_id not in projection.elided_entry_ids
    assert mem_res.entry_id not in projection.elided_entry_ids
    assert tail_res.entry_id not in projection.elided_entry_ids

    # Register serialization round-trips elided_entry_ids cleanly.
    reg = ContextProjectionRegister(lane_id=LaneId.main(), projection=projection)
    decoded = decode_register(kind="context_projection", payload=reg.canonical_payload())
    assert isinstance(decoded, ContextProjectionRegister)
    assert decoded.projection == projection

    # Folded prompt replaces only elided results with stubs and keeps tool_call_id pairing intact.
    snapshot = await store.load(session_id)
    messages = project_session_messages(snapshot.graph.ancestry(), projection)
    by_call_id = {m["tool_call_id"]: m for m in messages if m.get("role") == "tool"}
    assert "SKILL RULE" in by_call_id["c-skill"]["content"]
    assert "GOAL CRITERIA" in by_call_id["c-goal"]["content"]
    assert "USER PREF" in by_call_id["c-mem"]["content"]
    assert "RECENT TAIL DATA" in by_call_id["c-tail"]["content"]
    assert "elided to free context" in by_call_id["c-old1"]["content"]
    assert "path=workspace/10k.txt" in by_call_id["c-old1"]["content"]
    assert "elided to free context" in by_call_id["c-old2"]["content"]

    # Commit the Tier-1 projection, then trigger compaction again: no un-elided large pre-tail
    # results remain, so it must fall through to Tier-2 LLM summarization and prune covered elisions.
    committed2 = await store.transact(
        session_id=session_id,
        fencing_epoch=1,
        transaction=SessionTransaction.from_parts(
            entries=[],
            register_writes=[SetRegister(reg)],
            expectations=[RegisterExpectation(reg.ref, None)],
        ),
    )
    assert isinstance(committed2, TransactionCommit)
    projection2, outcome2 = await coordinator.prepare(
        await store.load(session_id),
        tail_target_tokens=600,
        accounted_before=trigger + 500,
        trace=trace,
    )
    assert llm_calls == 1
    assert outcome2.micro is False
    assert projection2.summary is not None
    assert projection2.covered_through_sequence > 0
    # Because the two elided stubs are now tiny, they fit in the 600-token tail and must remain
    # listed in elided_entry_ids so they never un-elide.
    assert set(projection2.elided_entry_ids) == {old1_res.entry_id, old2_res.entry_id}

    # With a tighter tail (200 tokens), Tier-2 covers old1 and old2 and prunes their elision ids.
    projection3, outcome3 = await coordinator.prepare(
        await store.load(session_id),
        tail_target_tokens=200,
        accounted_before=trigger + 500,
        trace=trace,
    )
    assert llm_calls == 2
    assert outcome3.micro is False
    assert projection3.summary is not None
    assert projection3.elided_entry_ids == ()


@pytest.mark.asyncio
async def test_tier1_micro_compaction_falls_through_when_savings_cannot_clear_trigger() -> None:
    """If accounted_before is so far over trigger that Tier-1 would still leave the prompt over
    trigger, skip Tier-1 and fall straight through to Tier-2 in a single prefix break."""
    store = MemoryAgentSessionRepository[None]()
    session_id = SessionId.new()
    root = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        content="q",
    )
    old_asst = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        parent_entry_id=root.entry_id,
        timestamp=datetime.now(UTC),
        content="a1",
        stop_reason="tool_use",
        tool_calls=(ToolCall("c-1", "read", {"path": "a.txt"}),),
    )
    old_res = ToolResultMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        parent_entry_id=old_asst.entry_id,
        timestamp=datetime.now(UTC),
        result=ToolResultEntry.text(
            tool_name="read", call_id="c-1", outcome="succeeded", text="X" * 3_000
        ),
        intent_id=IntentId.new(),
        source_index=0,
        contract_version=1,
        input_schema_digest="a" * 64,
        replay_policy="replayable",
        attempt_id=AttemptId.new(),
        effective_input_digest="b" * 64,
    )
    old2_asst = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        parent_entry_id=old_res.entry_id,
        timestamp=datetime.now(UTC),
        content="a1b",
        stop_reason="tool_use",
        tool_calls=(ToolCall("c-1b", "read", {"path": "a2.txt"}),),
    )
    old2_res = ToolResultMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        parent_entry_id=old2_asst.entry_id,
        timestamp=datetime.now(UTC),
        result=ToolResultEntry.text(
            tool_name="read", call_id="c-1b", outcome="succeeded", text="Z" * 3_000
        ),
        intent_id=IntentId.new(),
        source_index=0,
        contract_version=1,
        input_schema_digest="a" * 64,
        replay_policy="replayable",
        attempt_id=AttemptId.new(),
        effective_input_digest="d" * 64,
    )
    tail_asst = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        parent_entry_id=old2_res.entry_id,
        timestamp=datetime.now(UTC),
        content="a2",
        stop_reason="tool_use",
        tool_calls=(ToolCall("c-2", "read", {"path": "b.txt"}),),
    )
    tail_res = ToolResultMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        parent_entry_id=tail_asst.entry_id,
        timestamp=datetime.now(UTC),
        result=ToolResultEntry.text(
            tool_name="read", call_id="c-2", outcome="succeeded", text="Y" * 200
        ),
        intent_id=IntentId.new(),
        source_index=0,
        contract_version=1,
        input_schema_digest="a" * 64,
        replay_policy="replayable",
        attempt_id=AttemptId.new(),
        effective_input_digest="c" * 64,
    )
    head = LaneHead(LaneId.main(), tail_res.entry_id)
    state = LaneState(LaneId.main())
    committed = await store.transact(
        session_id=session_id,
        fencing_epoch=1,
        transaction=SessionTransaction.from_parts(
            entries=[root, old_asst, old_res, old2_asst, old2_res, tail_asst, tail_res],
            register_writes=[SetRegister(head), SetRegister(state)],
            expectations=[
                RegisterExpectation(head.ref, None),
                RegisterExpectation(state.ref, None),
            ],
        ),
    )
    assert isinstance(committed, TransactionCommit)

    llm_calls = 0

    async def stream_model(**_kwargs):
        nonlocal llm_calls
        llm_calls += 1
        yield "## Goal\nContinue work."

    profile = ModelProfile(context_window_tokens=16_000)
    policy = ContextPolicy(
        requested_output_reserve_tokens=1_000,
        dynamic_context_reserve_tokens=1_000,
        retained_tail_tokens=300,
    )
    coordinator = CompactionCoordinator(
        model_profile=profile,
        context_policy=policy,
        stream_model=stream_model,
    )
    trigger = policy.compaction_trigger(profile)

    # Way over trigger (+10,000): eliding 3,000 chars (~750 tokens) cannot clear trigger.
    projection, outcome = await coordinator.prepare(
        await store.load(session_id),
        tail_target_tokens=300,
        accounted_before=trigger + 10_000,
        trace={},
    )
    assert llm_calls == 1
    assert outcome.micro is False
    assert projection.summary is not None


@pytest.mark.asyncio
async def test_tier1_micro_compaction_respects_custom_non_compactable_tool_declaration() -> None:
    """Any custom ToolDeclaration(compactable=False) pinned in AgentRunPlan is protected
    from Tier-1 elision without hardcoding its name in compaction.py."""
    from pydantic import BaseModel

    from dlightrag.engine.agent.session.plan import AgentRunPlan
    from dlightrag.engine.agent.tools.contracts import ToolDeclaration

    class _Args(BaseModel):
        q: str

    custom_decl = ToolDeclaration(
        "load_custom_policy",
        "Load custom policy instructions.",
        _Args,
        compactable=False,
    )
    regular_decl = ToolDeclaration("read", "Read file.", _Args, read_only=True)
    plan = AgentRunPlan.from_tools(
        (custom_decl, regular_decl),
        model_role="query",
        context_policy_revision="test",
    )
    restored_plan = AgentRunPlan.from_payload(plan.canonical_payload())
    protected_tools = frozenset(tool.name for tool in restored_plan.tools if not tool.compactable)
    assert protected_tools == frozenset({"load_custom_policy"})

    store = MemoryAgentSessionRepository[None]()
    session_id = SessionId.new()
    root = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        content="analyze",
    )

    def _assistant(parent: EntryId, call_id: str, tool_name: str) -> AssistantMessageEntry:
        return AssistantMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            parent_entry_id=parent,
            timestamp=datetime.now(UTC),
            content=f"calling {tool_name}",
            stop_reason="tool_use",
            tool_calls=(ToolCall(call_id, tool_name, {"q": call_id}),),
        )

    def _tool_result(
        parent: EntryId, call_id: str, tool_name: str, text: str
    ) -> ToolResultMessageEntry:
        return ToolResultMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            parent_entry_id=parent,
            timestamp=datetime.now(UTC),
            result=ToolResultEntry.text(
                tool_name=tool_name, call_id=call_id, outcome="succeeded", text=text
            ),
            intent_id=IntentId.new(),
            source_index=0,
            contract_version=1,
            input_schema_digest="a" * 64,
            replay_policy="replayable",
            attempt_id=AttemptId.new(),
            effective_input_digest="b" * 64,
        )

    custom_asst = _assistant(root.entry_id, "c-custom", "load_custom_policy")
    custom_res = _tool_result(
        custom_asst.entry_id, "c-custom", "load_custom_policy", "CUSTOM RULE " * 400
    )
    old1_asst = _assistant(custom_res.entry_id, "c-old1", "read")
    old1_res = _tool_result(old1_asst.entry_id, "c-old1", "read", "DATA ROW " * 600)
    old2_asst = _assistant(old1_res.entry_id, "c-old2", "read")
    old2_res = _tool_result(old2_asst.entry_id, "c-old2", "read", "MORE DATA " * 600)
    tail_asst = _assistant(old2_res.entry_id, "c-tail", "read")
    tail_res = _tool_result(tail_asst.entry_id, "c-tail", "read", "TAIL " * 60)

    head = LaneHead(LaneId.main(), tail_res.entry_id)
    state = LaneState(LaneId.main())
    committed = await store.transact(
        session_id=session_id,
        fencing_epoch=1,
        transaction=SessionTransaction.from_parts(
            entries=[
                root,
                custom_asst,
                custom_res,
                old1_asst,
                old1_res,
                old2_asst,
                old2_res,
                tail_asst,
                tail_res,
            ],
            register_writes=[SetRegister(head), SetRegister(state)],
            expectations=[
                RegisterExpectation(head.ref, None),
                RegisterExpectation(state.ref, None),
            ],
        ),
    )
    assert isinstance(committed, TransactionCommit)

    async def stream_model(**_kwargs):
        yield "## Goal\nShould not be called."

    profile = ModelProfile(context_window_tokens=16_000)
    policy = ContextPolicy(
        requested_output_reserve_tokens=1_000,
        dynamic_context_reserve_tokens=1_000,
        retained_tail_tokens=600,
    )
    coordinator = CompactionCoordinator(
        model_profile=profile,
        context_policy=policy,
        stream_model=stream_model,
        protected_tools=protected_tools,
    )
    trigger = policy.compaction_trigger(profile)
    projection, outcome = await coordinator.prepare(
        await store.load(session_id),
        tail_target_tokens=600,
        accounted_before=trigger + 500,
        trace={},
    )
    assert outcome.micro is True
    assert custom_res.entry_id not in projection.elided_entry_ids
    assert set(projection.elided_entry_ids) == {old1_res.entry_id, old2_res.entry_id}


@pytest.mark.asyncio
async def test_tier1_micro_compaction_requires_ten_percent_post_elision_headroom() -> None:
    """When eliding old tool results only barely dips under trigger without 10% headroom,
    Tier-1 declines so Tier-2 summarizes once instead of busting cache turn after turn."""
    store = MemoryAgentSessionRepository[None]()
    session_id = SessionId.new()
    now = datetime(2026, 4, 10, 12, 0, tzinfo=UTC)
    root = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=now,
        parent_entry_id=None,
        content="Start",
    )
    asst1 = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=now,
        parent_entry_id=root.entry_id,
        content="",
        tool_calls=(ToolCall(id="c1", name="read", arguments={}),),
        stop_reason="tool_use",
    )
    # ~1,200 tokens (< 10% headroom of ~11,000 trigger once subtracted from trigger + 500)
    res1 = ToolResultMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=now,
        parent_entry_id=asst1.entry_id,
        result=ToolResultEntry.text(
            tool_name="read", call_id="c1", outcome="succeeded", text="WORD " * 600
        ),
        intent_id=IntentId.new(),
        source_index=0,
        contract_version=1,
        input_schema_digest="a" * 64,
        replay_policy="replayable",
        attempt_id=AttemptId.new(),
        effective_input_digest="b" * 64,
    )
    asst2 = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=now,
        parent_entry_id=res1.entry_id,
        content="",
        tool_calls=(ToolCall(id="c2", name="read", arguments={}),),
        stop_reason="tool_use",
    )
    res2 = ToolResultMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=now,
        parent_entry_id=asst2.entry_id,
        result=ToolResultEntry.text(
            tool_name="read", call_id="c2", outcome="succeeded", text="TAIL " * 60
        ),
        intent_id=IntentId.new(),
        source_index=0,
        contract_version=1,
        input_schema_digest="a" * 64,
        replay_policy="replayable",
        attempt_id=AttemptId.new(),
        effective_input_digest="b" * 64,
    )
    head = LaneHead(LaneId.main(), res2.entry_id)
    state = LaneState(LaneId.main())
    committed = await store.transact(
        session_id=session_id,
        fencing_epoch=1,
        transaction=SessionTransaction.from_parts(
            entries=[root, asst1, res1, asst2, res2],
            register_writes=[SetRegister(head), SetRegister(state)],
            expectations=[
                RegisterExpectation(head.ref, None),
                RegisterExpectation(state.ref, None),
            ],
        ),
    )
    assert isinstance(committed, TransactionCommit)

    summarized = False

    async def stream_model(**_kwargs):
        nonlocal summarized
        summarized = True
        yield "## Goal\nSummary after declining thin micro-compaction."

    profile = ModelProfile(context_window_tokens=16_000)
    policy = ContextPolicy(
        requested_output_reserve_tokens=1_000,
        dynamic_context_reserve_tokens=1_000,
        retained_tail_tokens=600,
    )
    coordinator = CompactionCoordinator(
        model_profile=profile,
        context_policy=policy,
        stream_model=stream_model,
    )
    trigger = policy.compaction_trigger(profile)
    projection, outcome = await coordinator.prepare(
        await store.load(session_id),
        tail_target_tokens=600,
        accounted_before=trigger + 500,
        trace={},
    )
    assert outcome.micro is False
    assert summarized is True
    assert projection.summary is not None


def test_fit_summary_slice_scales_linearly_in_o_s(monkeypatch: pytest.MonkeyPatch) -> None:
    """_fit_summary_slice accumulates unit token costs once each (O(S)), never re-folding from 0."""
    from dlightrag.engine.agent.run import compaction as compaction_mod

    now = datetime(2026, 4, 10, 12, 0, tzinfo=UTC)
    session_id = SessionId.new()
    entries: list[SessionEntry] = []
    parent_id: EntryId | None = None
    for i in range(40):
        entry = UserMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=now,
            parent_entry_id=parent_id,
            content=f"Turn {i} content " * 10,
            sequence=i + 1,
        )
        entries.append(entry)
        parent_id = entry.entry_id

    total_messages_estimated = 0
    real_estimator = compaction_mod.estimate_messages_tokens

    def counting_estimator(messages: list[dict[str, Any]]) -> int:
        nonlocal total_messages_estimated
        total_messages_estimated += len(messages)
        return real_estimator(messages)

    monkeypatch.setattr(compaction_mod, "estimate_messages_tokens", counting_estimator)

    async def stream_model(**_kwargs):
        yield "## Goal\nUnused."

    coordinator = CompactionCoordinator(
        model_profile=ModelProfile(context_window_tokens=200_000),
        context_policy=ContextPolicy(),
        stream_model=stream_model,
    )
    selected = coordinator._fit_summary_slice(
        entries,
        previous_summary=None,
    )
    assert selected is not None
    assert len(selected) == 40
    # O(S): each of the 40 entries was estimated once, never quadratically (40*41/2 = 820).
    assert total_messages_estimated <= 45


def test_fit_summary_slice_computes_superseded_questions_once() -> None:
    """Superseded unanswered user questions are excluded from _fit_summary_slice token totals."""
    now = datetime(2026, 4, 10, 12, 0, tzinfo=UTC)
    session_id = SessionId.new()
    # Two huge unanswered user turns followed by a compact answered turn.
    # Under superseded_questions(target), u1 is superseded (u2 precedes last_question u3 and stays).
    u1 = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=now,
        parent_entry_id=None,
        content="SUPERSEDED " * 4_000,
        sequence=1,
    )
    u2 = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=now,
        parent_entry_id=u1.entry_id,
        content="Short second question",
        sequence=2,
    )
    u3 = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=now,
        parent_entry_id=u2.entry_id,
        content="Short third question",
        sequence=3,
    )
    a3 = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=now,
        parent_entry_id=u3.entry_id,
        content="Short answer",
        stop_reason="stop",
        sequence=4,
    )

    async def stream_model(**_kwargs):
        yield "## Goal\nUnused."

    # Tight budget (~4,000 tokens): would reject u1 (~8,000+ tokens) if u1 weren't recognized as
    # superseded across the whole target!
    coordinator = CompactionCoordinator(
        model_profile=ModelProfile(context_window_tokens=10_000),
        context_policy=ContextPolicy(
            requested_output_reserve_tokens=1_000,
            dynamic_context_reserve_tokens=1_000,
        ),
        stream_model=stream_model,
    )
    selected = coordinator._fit_summary_slice(
        [u1, u2, u3, a3],
        previous_summary=None,
    )
    assert selected is not None
    assert [entry.sequence for entry in selected] == [1, 2, 3, 4]


@pytest.mark.asyncio
async def test_tier1_micro_compaction_caps_headroom_at_16k_and_records_trace_on_event_loop() -> (
    None
):
    """On a 1M-context model, Tier-1 headroom caps at 16,384 (not 10% = 90k) and trace updates on loop."""
    import threading

    store = MemoryAgentSessionRepository[None]()
    session_id = SessionId.new()
    now = datetime(2026, 4, 10, 12, 0, tzinfo=UTC)
    root = UserMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=now,
        parent_entry_id=None,
        content="Start",
    )
    prev = root.entry_id
    entries: list[SessionEntry] = [root]
    # Two large ~12k-token tool results (~24k total freed: > 16,384 capped headroom, << 90k uncapped!)
    for idx in (1, 2):
        asst = AssistantMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=now,
            parent_entry_id=prev,
            content="",
            tool_calls=(ToolCall(id=f"c{idx}", name="read", arguments={}),),
            stop_reason="tool_use",
        )
        res = ToolResultMessageEntry(
            entry_id=EntryId.new(),
            session_id=session_id,
            timestamp=now,
            parent_entry_id=asst.entry_id,
            result=ToolResultEntry.text(
                tool_name="read", call_id=f"c{idx}", outcome="succeeded", text="TOKEN " * 8_000
            ),
            intent_id=IntentId.new(),
            source_index=0,
            contract_version=1,
            input_schema_digest="a" * 64,
            replay_policy="replayable",
            attempt_id=AttemptId.new(),
            effective_input_digest="b" * 64,
        )
        entries.extend([asst, res])
        prev = res.entry_id
    tail_asst = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=now,
        parent_entry_id=prev,
        content="",
        tool_calls=(ToolCall(id="ctail", name="read", arguments={}),),
        stop_reason="tool_use",
    )
    tail_res = ToolResultMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=now,
        parent_entry_id=tail_asst.entry_id,
        result=ToolResultEntry.text(
            tool_name="read", call_id="ctail", outcome="succeeded", text="tail"
        ),
        intent_id=IntentId.new(),
        source_index=0,
        contract_version=1,
        input_schema_digest="a" * 64,
        replay_policy="replayable",
        attempt_id=AttemptId.new(),
        effective_input_digest="b" * 64,
    )
    entries.extend([tail_asst, tail_res])
    head = LaneHead(LaneId.main(), tail_res.entry_id)
    state = LaneState(LaneId.main())
    assert isinstance(
        await store.transact(
            session_id=session_id,
            fencing_epoch=1,
            transaction=SessionTransaction.from_parts(
                entries=entries,
                register_writes=[SetRegister(head), SetRegister(state)],
                expectations=[
                    RegisterExpectation(head.ref, None),
                    RegisterExpectation(state.ref, None),
                ],
            ),
        ),
        TransactionCommit,
    )

    main_thread = threading.current_thread().ident
    mutating_threads: list[int | None] = []

    class _ThreadCheckingList(list[Any]):
        def append(self, item: Any) -> None:
            mutating_threads.append(threading.current_thread().ident)
            super().append(item)

    trace: dict[str, Any] = {"compactions": _ThreadCheckingList()}

    async def stream_model(**_kwargs):
        raise AssertionError("Tier-1 should succeed under capped 16,384 headroom")
        yield ""

    profile = ModelProfile(context_window_tokens=1_000_000)
    policy = ContextPolicy(
        requested_output_reserve_tokens=8_000,
        dynamic_context_reserve_tokens=8_000,
        retained_tail_tokens=600,
    )
    coordinator = CompactionCoordinator(
        model_profile=profile,
        context_policy=policy,
        stream_model=stream_model,
    )
    trigger = policy.compaction_trigger(profile)
    projection, outcome = await coordinator.prepare(
        await store.load(session_id),
        tail_target_tokens=600,
        accounted_before=trigger + 500,
        trace=trace,
    )
    assert outcome.micro is True
    assert len(projection.elided_entry_ids) == 2
    assert mutating_threads == [main_thread]


def test_fit_summary_slice_enforces_budget_when_compaction_starts_is_empty() -> None:
    """Even with no compaction start boundaries, oversized target slices must return None."""
    session_id = SessionId.new()
    now = datetime(2026, 4, 10, 12, 0, tzinfo=UTC)
    # A standalone AssistantMessageEntry has empty compaction_starts(target).
    oversized = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=now,
        parent_entry_id=None,
        content="word " * 8_000,
        stop_reason="stop",
        sequence=1,
    )
    small = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=now,
        parent_entry_id=None,
        content="short reply",
        stop_reason="stop",
        sequence=1,
    )

    async def stream_model(**_kwargs: Any):
        yield ""

    coordinator = CompactionCoordinator(
        model_profile=ModelProfile(context_window_tokens=6_000),
        context_policy=ContextPolicy(
            requested_output_reserve_tokens=1_000,
            dynamic_context_reserve_tokens=1_000,
        ),
        stream_model=stream_model,
    )
    assert coordinator._fit_summary_slice([oversized], previous_summary=None) is None
    fitted = coordinator._fit_summary_slice([small], previous_summary=None)
    assert fitted == (small,)
