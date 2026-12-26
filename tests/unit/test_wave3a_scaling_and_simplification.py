# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Targeted unit tests for Wave 3A kernel runtime scaling, child concurrency, and simplification."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from dlightrag.application.answer.execution.driver import (
    AgentRunDriver,
    RunContext,
    validate_pinned_agent_run_plan,
)
from dlightrag.engine.agent.run.children.persistence import InMemoryChildStore
from dlightrag.engine.agent.run.children.runner import run_child_session
from dlightrag.engine.agent.run.children.subagents import (
    AskParentInput,
    ChildContextSnapshot,
    ChildOutcome,
    ChildRequest,
    SpawnAgentInput,
    SubagentHost,
    _many_result,
    child_guidance_tools,
)
from dlightrag.engine.agent.run.effects import (
    FetchedResourceBuffer,
    RunRuntimeEffects,
)
from dlightrag.engine.agent.session.effects import ToolResultEntry
from dlightrag.engine.agent.session.entries import (
    AssistantMessageEntry,
    DeliveryWarningEntry,
    ToolResultMessageEntry,
)
from dlightrag.engine.agent.session.graph import AgentSessionGraph
from dlightrag.engine.agent.session.ids import (
    AttemptId,
    EntryId,
    IntentId,
    LaneId,
    OperationId,
    SessionId,
)
from dlightrag.engine.agent.session.memory import MemoryAgentSessionRepository
from dlightrag.engine.agent.session.operation import (
    OperationCompleted,
    OperationMeta,
    ToolBatchItem,
    ToolBatchReady,
    ToolEffectPending,
)
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.session.registers import (
    OperationMetaRegister,
    RegisterRef,
    RequestSnapshot,
    ToolArguments,
)
from dlightrag.engine.agent.session.runtime import (
    AgentSessionEvent,
    AgentSessionRuntime,
    CompletionGateDecision,
    RuntimeContext,
)
from dlightrag.engine.agent.shell_parse import (
    segment_command_name,
    shell_words,
    split_shell_segments,
    strip_ansi,
    unwrap_command_tokens,
)
from dlightrag.engine.agent.skill_delivery import (
    DeliveryLedger,
    executes_verifier,
)
from dlightrag.engine.agent.skill_reads import merge_tool_events
from dlightrag.engine.agent.tools.contracts import AgentTool, ToolResult
from dlightrag.engine.ai.messages import AssistantTurn, ToolCall
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.evidence.ledger import EvidenceLedger
from tests.support.evidence import add_rows
from tests.support.modules import subagent_tools_of
from tests.support.tool_helpers import tool_runtime
from tests.unit.conftest import answer_model_profile
from tests.unit.test_agent_session_runtime import _Effects
from tests.unit.test_subagents import (
    _child_orchestrator,
    _context_snapshot,
    _durable_dispatch,
    _FakeSession,
)


class _Args(BaseModel):
    value: str = "x"


async def _noop_execute(_args: BaseModel, _runtime: Any) -> ToolResult:
    return ToolResult.text("ok")


def _tool(
    name: str = "lookup",
    *,
    read_only: bool = True,
    replay_policy: str = "replayable",
) -> AgentTool:
    return AgentTool(
        name=name,
        description=f"Tool {name}.",
        input_model=_Args,
        execute=_noop_execute,
        read_only=read_only,
        replay_policy=replay_policy,  # type: ignore[arg-type]
    )


def _plan(*tools: AgentTool) -> AgentRunPlan:
    return AgentRunPlan.from_tools(
        tools,
        model_role="query",
        context_policy_revision="wave3a-test",
    )


# ---------------------------------------------------------------------------
# 1. Unified shell_parse.py
# ---------------------------------------------------------------------------


def test_shell_parse_handles_quotes_heredocs_redirects_wrappers_and_ansi() -> None:
    assert strip_ansi("\x1b[31merror\x1b[0m \x1b]0;window title\x07ok") == "error ok"

    cmd = (
        "FOO=1 env BAR=2 nice -n 5 timeout 30 uv run python scripts/verify.py --flag 'a;b' "
        "2>&1 | tee out.log && cat <<'EOF'\n"
        "not a && command\n"
        "EOF\n"
        "echo done"
    )
    segments = split_shell_segments(cmd)
    assert len(segments) == 4
    assert segments[0].terminator == "|"
    assert segments[1].terminator == "&&"
    assert segments[2].terminator == "\n"
    assert segments[3].terminator == ""
    assert segment_command_name(segments[0].text) == "python"
    assert unwrap_command_tokens(segments[0].text)[:2] == [
        "python",
        "scripts/verify.py",
    ]
    assert "scripts/verify.py" in shell_words(segments[0].text)
    assert segment_command_name(segments[1].text) == "tee"
    assert segment_command_name(segments[2].text) == "cat"
    assert segment_command_name(segments[3].text) == "echo"

    # Non-quoted heredoc body is still skipped as a single segment.
    heredoc = "python3 - <<EOF\nimport sys\nsys.exit(0)\nEOF\nrm -f tmp"
    segs = split_shell_segments(heredoc)
    assert [segment_command_name(s.text) for s in segs] == ["python3", "rm"]

    # Verifier check uses unified parser cleanly across wrappers & exit-preserving chains.
    assert executes_verifier("env FOO=1 uv run python scripts/verify.py report.md", "verify.py")
    assert not executes_verifier("python scripts/verify.py || true", "verify.py")


# ---------------------------------------------------------------------------
# 2. RequestSnapshot, AgentRunPlan, OperationMeta, ToolArguments caching
# ---------------------------------------------------------------------------


def test_request_snapshot_and_plan_memoize_deserialized_views(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = _tool("lookup", read_only=True, replay_policy="replayable")
    plan = _plan(tool)
    canonical = plan.canonical_json()
    digest = plan.digest
    tools_by_name = plan.tools_by_name
    assert plan.canonical_json() is canonical
    assert plan.digest is digest
    assert plan.tools_by_name is tools_by_name
    assert plan.read_only_tools == frozenset({"lookup"})
    assert plan.repeat_guards["lookup"] == "failed_until_mutation"

    snapshot = RequestSnapshot.from_values(
        operation_id=OperationId.new(),
        turn_number=1,
        plan_digest=plan.digest,
        model_role="query",
        messages=[{"role": "user", "content": "hello"}],
        tools=[{"name": "lookup", "description": "d", "parameters": {}}],
        tool_choice="auto",
        max_tokens=1024,
    )
    meta = OperationMeta(
        operation_id=OperationId.new(),
        lane_id=LaneId.main(),
        idempotency_key="k1",
        acceptance_digest="a" * 64,
        plan_json=plan.canonical_json(),
        plan_digest=plan.digest,
    )
    decoded_plan = meta.plan

    args = ToolArguments(IntentId.new(), '{"value":"ok"}')

    # Once populated, repeated reads must not touch json.loads at all.
    def _forbid_loads(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("json.loads must not be called on cached views")

    monkeypatch.setattr(json, "loads", _forbid_loads)
    assert snapshot.messages == [{"role": "user", "content": "hello"}]
    assert snapshot.tools == [{"name": "lookup", "description": "d", "parameters": {}}]
    assert snapshot.defined_tools == frozenset({"lookup"})
    assert meta.plan is decoded_plan
    assert args.arguments == {"value": "ok"}


# ---------------------------------------------------------------------------
# 3. Incremental AgentSessionGraph & terminal operation_meta slimming
# ---------------------------------------------------------------------------


async def test_incremental_graph_updates_and_terminal_operation_meta_slimming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = _tool("lookup", read_only=True, replay_policy="replayable")
    plan = _plan(tool)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    turns = [
        AssistantTurn(
            text="",
            tool_calls=(ToolCall(f"c{i}", "lookup", {"value": str(i)}),),
            stop_reason="tool_use",
        )
        for i in range(6)
    ] + [AssistantTurn(text="final answer", tool_calls=(), stop_reason="stop")]
    effects = _Effects(turns)
    runtime = AgentSessionRuntime(
        repository=store,
        effects=effects,
        tools=[tool],
        fencing_epoch=1,
        holder="run",
    )
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="op-inc",
        content="question",
        plan=plan,
    )
    # Prime the cached snapshot graph before forbidding full O(N) rebuilds.
    initial_view = await runtime.restore(
        session_id=session_id,
        operation_id=accepted.operation_id,
    )
    assert len(initial_view.context.snapshot.graph.ancestry()) == 1

    orig_from_entries = AgentSessionGraph.from_entries

    def _forbid_rebuild(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("O(N) AgentSessionGraph.from_entries must not run on append commits")

    monkeypatch.setattr(AgentSessionGraph, "from_entries", staticmethod(_forbid_rebuild))
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    monkeypatch.setattr(AgentSessionGraph, "from_entries", orig_from_entries)

    assert isinstance(final.state, OperationCompleted)
    assert len(final.context.snapshot.graph.ancestry()) == len(final.context.snapshot.entries)
    authoritative = await store.load(session_id)
    assert [e.entry_id for e in final.context.snapshot.graph.ancestry()] == [
        e.entry_id for e in authoritative.graph.ancestry()
    ]

    # Terminal operation_meta plan_json is slimmed to "{}" while digests & idempotency stay intact.
    meta_record = next(
        r
        for r in authoritative.registers
        if r.ref == RegisterRef("operation_meta", accepted.operation_id.value)
    )
    assert isinstance(meta_record.value, OperationMetaRegister)
    assert meta_record.value.meta.plan_json == "{}"
    assert meta_record.value.meta.plan_digest == plan.digest

    # Idempotent replay against slimmed terminal operation_meta still succeeds.
    replayed = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="op-inc",
        content="question",
        plan=plan,
    )
    assert replayed.created is False
    assert replayed.operation_id == accepted.operation_id


# ---------------------------------------------------------------------------
# 4. Merged provider txn & skipped ToolEffectPending for read-only replayable
# ---------------------------------------------------------------------------


async def test_merged_provider_txn_and_skipped_pending_barrier_for_read_only_replayable() -> None:
    ro_replay = _tool("ro_replay", read_only=True, replay_policy="replayable")
    ro_never = _tool("ro_never", read_only=True, replay_policy="never")
    mut_replay = _tool("mut_replay", read_only=False, replay_policy="replayable")
    plan = _plan(ro_replay, ro_never, mut_replay)

    # Purely read-only + replayable batch: merged request+attempt1 & zero ToolEffectPending.
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    events: list[AgentSessionEvent] = []

    async def collect(event: AgentSessionEvent) -> None:
        events.append(event)

    effects = _Effects(
        [
            AssistantTurn(
                text="",
                tool_calls=(
                    ToolCall("c0", "ro_replay", {"value": "0"}),
                    ToolCall("c1", "ro_replay", {"value": "1"}),
                ),
                stop_reason="tool_use",
            ),
            AssistantTurn(text="done", tool_calls=(), stop_reason="stop"),
        ]
    )
    runtime = AgentSessionRuntime(
        repository=store,
        effects=effects,
        tools=[ro_replay, ro_never, mut_replay],
        fencing_epoch=1,
        holder="run",
        event_sink=collect,
    )
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="ro-skip",
        content="q",
        plan=plan,
    )
    final = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(final.state, OperationCompleted)

    req_events = [e for e in events if e.kind == "provider_request_committed"]
    att_events = [e for e in events if e.kind == "provider_attempt_started"]
    assert len(req_events) == len(att_events) == 2
    assert [e.commit_sequence for e in req_events] == [e.commit_sequence for e in att_events]
    assert not any(e.kind == "tool_intent_committed" for e in events)

    # Mutating or replay_policy="never" tools MUST still commit ToolEffectPending before call.
    for tool_name in ("ro_never", "mut_replay"):
        store2 = MemoryAgentSessionRepository[dict[str, Any]]()
        events2: list[AgentSessionEvent] = []

        async def collect2(
            event: AgentSessionEvent, sink: list[AgentSessionEvent] = events2
        ) -> None:
            sink.append(event)

        rt2 = AgentSessionRuntime(
            repository=store2,
            effects=_Effects(
                [
                    AssistantTurn(
                        text="",
                        tool_calls=(ToolCall("c0", tool_name, {"value": "0"}),),
                        stop_reason="tool_use",
                    ),
                    AssistantTurn(text="done", tool_calls=(), stop_reason="stop"),
                ]
            ),
            tools=[ro_replay, ro_never, mut_replay],
            fencing_epoch=1,
            holder="run",
            event_sink=collect2,
        )
        sid2 = SessionId.new()
        acc2 = await rt2.accept(
            session_id=sid2,
            lane_id=LaneId.main(),
            idempotency_key=f"barrier-{tool_name}",
            content="q",
            plan=plan,
        )
        await rt2.drive(session_id=sid2, operation_id=acc2.operation_id)
        assert sum(1 for e in events2 if e.kind == "tool_intent_committed") == 1


async def test_read_only_replayable_crash_recovers_from_tool_batch_ready() -> None:
    ro_replay = _tool("ro_replay", read_only=True, replay_policy="replayable")
    plan = _plan(ro_replay)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    first = _Effects(
        [
            AssistantTurn(
                text="",
                tool_calls=(ToolCall("c0", "ro_replay", {"value": "0"}),),
                stop_reason="tool_use",
            )
        ],
        crash_tool=True,
    )
    rt1 = AgentSessionRuntime(
        repository=store, effects=first, tools=[ro_replay], fencing_epoch=1, holder="run"
    )
    sid = SessionId.new()
    acc = await rt1.accept(
        session_id=sid, lane_id=LaneId.main(), idempotency_key="ro-crash", content="q", plan=plan
    )
    with pytest.raises(asyncio.CancelledError):
        await rt1.drive(session_id=sid, operation_id=acc.operation_id)

    crashed = await rt1.restore(session_id=sid, operation_id=acc.operation_id)
    assert isinstance(crashed.state, ToolBatchReady)
    assert not isinstance(crashed.state, ToolEffectPending)

    second = _Effects([AssistantTurn(text="recovered", tool_calls=(), stop_reason="stop")])
    rt2 = AgentSessionRuntime(
        repository=store, effects=second, tools=[ro_replay], fencing_epoch=1, holder="run"
    )
    final = await rt2.drive(session_id=sid, operation_id=acc.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assert first.tool_attempts[0] != second.tool_attempts[0]


# ---------------------------------------------------------------------------
# 5. EvidenceLedger generation dirty counter skips untouched serialization
# ---------------------------------------------------------------------------


async def test_evidence_ledger_generation_skips_untouched_tool_hashing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = EvidenceLedger()
    assert ledger.generation == 0
    add_rows(
        ledger,
        [{"chunk_id": "c1", "reference_id": "doc.pdf", "file_path": "doc.pdf", "content": "fact"}],
    )
    assert ledger.generation == 1
    gen_after_add = ledger.generation
    _ = ledger.items
    _ = ledger.citation_handles()
    assert ledger.generation == gen_after_add

    # Drive RunRuntimeEffects over two non-evidence calls; only the first persists the dirty state.
    import dlightrag.engine.agent.run.effects as effects_mod

    serialize_calls = 0
    real_ledger_json = effects_mod._ledger_state_json

    def _counting_ledger_json(ev: EvidenceLedger) -> str:
        nonlocal serialize_calls
        serialize_calls += 1
        return real_ledger_json(ev)

    monkeypatch.setattr(effects_mod, "_ledger_state_json", _counting_ledger_json)

    noop_tool = _tool("noop", read_only=True, replay_policy="replayable")
    prepared = SimpleNamespace(
        tools=(noop_tool,),
        model_profile=answer_model_profile(),
        trace={"tool_observations": []},
        evidence=ledger,
    )
    session = SimpleNamespace(
        owner_id="owner",
        run_id="run-1",
        worker_id="w1",
        fencing_epoch=1,
        check_cancelled=AsyncMock(),
        enter_phase=AsyncMock(),
        emit_token=AsyncMock(),
        emit_tool_event=AsyncMock(),
    )
    orch = SimpleNamespace(record_settlement=MagicMock(), bind_child_context=MagicMock())
    effects = RunRuntimeEffects(
        orchestrator=orch,  # type: ignore[arg-type]
        telemetry=NOOP_TELEMETRY,
        prepared=prepared,  # type: ignore[arg-type]
        session=session,  # type: ignore[arg-type]
        session_id=SessionId.new(),
        fetched_buffer=FetchedResourceBuffer(),
        persist_child_intent=None,
    )
    ctx = SimpleNamespace(
        session_id=SessionId.new(),
        lane_id=LaneId.main(),
        operation_id=OperationId.new(),
        snapshot=SimpleNamespace(entries=()),
    )

    async def _run_once() -> Any:
        item = ToolBatchItem(
            source_index=0,
            call_id="c1",
            tool_name="noop",
            disposition="executable",
            result_entry_id=EntryId.new(),
            intent_id=IntentId.new(),
            replay_policy="replayable",
            contract_version=1,
            input_schema_digest=noop_tool.input_schema_digest,
            effective_input_digest="0" * 64,
            read_only=True,
        )
        return await effects.execute_tool(
            ctx,  # type: ignore[arg-type]
            item,
            {"value": "a"},
            AttemptId.new(),
            AsyncMock(),
            AsyncMock(),
        )

    first = await _run_once()
    assert serialize_calls == 1
    assert first.host_delta is not None and len(first.host_delta.evidence) == 1

    # Untouched evidence: serialization & SHA-256 hashing are skipped completely!
    second = await _run_once()
    assert serialize_calls == 1
    assert second.host_delta is not None and second.host_delta.evidence == ()

    # Mutating evidence bumps generation and triggers persistence again.
    add_rows(
        ledger,
        [{"chunk_id": "c2", "reference_id": "doc.pdf", "file_path": "doc.pdf", "content": "more"}],
    )
    third = await _run_once()
    assert serialize_calls == 2
    assert third.host_delta is not None and len(third.host_delta.evidence) == 1


# ---------------------------------------------------------------------------
# 6. Isolated child zero-transcript snapshot & skipped duplicate persist
# ---------------------------------------------------------------------------


async def test_isolated_child_receives_zero_transcript_snapshot_and_skips_duplicate_persist() -> (
    None
):
    parent_id = SessionId.new()
    full_snapshot = ChildContextSnapshot.from_values(
        parent_session_id=parent_id,
        parent_entry_id=EntryId.new(),
        depth=0,
        messages=[
            {"role": "user", "content": "huge parent transcript " * 500},
            {"role": "assistant", "content": "huge reply " * 500},
        ],
        evidence_state={"contexts": {"chunks": [{"chunk_id": "c1", "content": "heavy"}]}},
    )
    persisted: list[dict[str, Any]] = []
    backing = InMemoryChildStore()

    async def capture_persist(**kwargs: Any) -> bool:
        persisted.append(kwargs)
        await backing.persist_child(**kwargs)
        return True

    async def fake_run(
        child_id: SessionId,
        request: ChildRequest,
        _call_id: str,
        snapshot: ChildContextSnapshot,
    ) -> ChildOutcome:
        if request.context == "isolated":
            assert snapshot.messages == []
            assert snapshot.evidence_state == {}
        else:
            assert len(snapshot.messages) == 2
            assert snapshot.evidence_state != {}
        return ChildOutcome(status="succeeded", summary="ok", child_session_id=child_id.value)

    host = SubagentHost(
        parent_session_id=parent_id,
        run_id=SessionId.new().value,
        owner_id="owner",
        store=InMemoryChildStore(children=backing.children, on_persist=capture_persist),
        prepare_dispatch=_durable_dispatch,
        run_child=fake_run,
        context_snapshot=full_snapshot,
    )
    spawn = subagent_tools_of(host)[0]
    await spawn.execute(
        SpawnAgentInput(
            children=(
                ChildRequest(objective="isolated job", context="isolated"),
                ChildRequest(objective="parent job", context="parent"),
            )
        ),
        tool_runtime(call_id="mix-call", tool_name="spawn_agent"),
    )
    await asyncio.gather(*host.tasks.values())

    by_obj = {row["objective"]: row for row in persisted}
    assert by_obj["isolated job"]["context_snapshot"]["messages"] == []
    assert by_obj["isolated job"]["context_snapshot"]["evidence_state"] == {}
    assert by_obj["isolated job"]["context_snapshot"]["parent_entry_id"] == (
        full_snapshot.parent_entry_id.value
    )
    assert len(by_obj["parent job"]["context_snapshot"]["messages"]) == 2
    assert by_obj["parent job"]["context_snapshot"]["evidence_state"] != {}

    # run_child_session skips redundant persist_child when envelope already persisted at spawn.
    child_id = SessionId.new()
    child_orch = _child_orchestrator(
        AsyncMock(return_value=AssistantTurn(text="done", tool_calls=(), stop_reason="stop"))
    )
    req = ChildRequest(objective="already persisted", context="isolated")
    iso_snap = ChildContextSnapshot.from_values(
        parent_session_id=parent_id,
        parent_entry_id=EntryId.new(),
        depth=0,
        messages=[],
    )
    prepared = child_orch.prepare_child_session(
        req, context_snapshot=iso_snap, child_session_id=child_id.value, admit_images=False
    )
    child_plan = AgentRunPlan.from_tools(
        prepared.tools,
        model_role=req.model_role,
        context_policy_revision="wave3a-test",
    )
    from dlightrag.engine.agent.run.children.runner import _child_agent_plan

    exact_plan = _child_agent_plan(prepared, req)
    assert child_plan.tools == exact_plan.tools
    persist_spy = AsyncMock(return_value=True)
    child_store = InMemoryChildStore(
        children={
            child_id.value: {
                "child_session_id": child_id.value,
                "parent_session_id": parent_id.value,
                "parent_call_id": "call-1",
                "status": "running",
                "fencing_epoch": 0,
                "context_snapshot": iso_snap.canonical_payload(),
                "plan": exact_plan.canonical_payload(),
                "host_state": {},
            }
        },
        on_persist=persist_spy,
    )
    repo = MemoryAgentSessionRepository[Any]()
    outcome = await run_child_session(
        orchestrator=child_orch,
        telemetry=NOOP_TELEMETRY,
        repository=repo,
        session=_FakeSession(run_id=parent_id.value),  # type: ignore[arg-type]
        fetched_buffer=FetchedResourceBuffer(),
        child_id=child_id,
        request=req,
        parent_call_id="call-1",
        parent_session_id=parent_id,
        context_snapshot=iso_snap,
        child_store=child_store,
    )
    assert outcome.status == "succeeded"
    persist_spy.assert_not_awaited()


# ---------------------------------------------------------------------------
# 7. ask_parent releases semaphore slot under max_concurrency=1
# ---------------------------------------------------------------------------


async def test_ask_parent_releases_concurrency_slot_for_queued_sibling() -> None:
    parent_id = SessionId.new()
    child_a_parked = asyncio.Event()
    reply_ready = asyncio.Event()
    sibling_finished = asyncio.Event()

    async def load_status(*, child_session_id: str, **_kwargs: Any) -> dict[str, Any]:
        return {"child_session_id": child_session_id, "operation_id": "op-1", "fencing_epoch": 1}

    async def create_guidance(**kwargs: Any) -> dict[str, Any]:
        return {
            **kwargs,
            "status": "pending",
            "expires_at": datetime.now(UTC) + timedelta(seconds=30),
        }

    async def wait_guidance(**kwargs: Any) -> dict[str, Any]:
        child_a_parked.set()
        await reply_ready.wait()
        return {
            "request_id": kwargs["request_id"],
            "status": "replied",
            "reply": "proceed",
            "reply_origin": "parent",
        }

    store = InMemoryChildStore(
        on_load_child_status=load_status,
        on_create_guidance=create_guidance,
        on_wait_guidance=wait_guidance,
    )
    host: SubagentHost

    async def run_child(
        child_id: SessionId,
        request: ChildRequest,
        _call_id: str,
        _snapshot: ChildContextSnapshot,
    ) -> ChildOutcome:
        if request.objective == "asker":
            ask_tool = child_guidance_tools(host=host)[0]
            res = await ask_tool.execute(
                AskParentInput(question="need hint"),
                tool_runtime(tool_name="ask_parent", execution_scope=child_id.value),
            )
            return ChildOutcome(
                status="succeeded", summary=res.text_content, child_session_id=child_id.value
            )
        sibling_finished.set()
        return ChildOutcome(
            status="succeeded", summary="sibling ok", child_session_id=child_id.value
        )

    host = SubagentHost(
        parent_session_id=parent_id,
        run_id=SessionId.new().value,
        owner_id="owner",
        max_concurrency=1,
        store=store,
        prepare_dispatch=_durable_dispatch,
        run_child=run_child,
        context_snapshot=_context_snapshot(parent_id),
    )
    spawn = subagent_tools_of(host)[0]
    await spawn.execute(
        SpawnAgentInput(
            children=(ChildRequest(objective="asker"), ChildRequest(objective="sibling"))
        ),
        tool_runtime(call_id="slot-test", tool_name="spawn_agent"),
    )
    await asyncio.wait_for(child_a_parked.wait(), timeout=2)
    # With max_concurrency=1, sibling MUST run and finish while asker is parked in ask_parent!
    await asyncio.wait_for(sibling_finished.wait(), timeout=2)
    reply_ready.set()
    outcomes = await asyncio.wait_for(asyncio.gather(*host.tasks.values()), timeout=2)
    assert sorted(o.status for o in outcomes) == ["succeeded", "succeeded"]
    assert host.semaphore()._value == 1  # pyright: ignore[reportPrivateUsage]
    assert host._held_slots == set()  # pyright: ignore[reportPrivateUsage]


# ---------------------------------------------------------------------------
# 8. Multi-child wake="all" bounded summary injection
# ---------------------------------------------------------------------------


def test_many_result_caps_oversized_multi_child_batch_with_read_subagent_pointer() -> None:
    verbose = "Detailed finding paragraph. " * 400  # ~11,200 chars each
    outcomes = tuple(
        ChildOutcome(
            status="succeeded",
            summary=verbose if i < 14 else f"Short summary {i}.",
            handles=(f"[{i + 1}] source-{i}.pdf",),
            child_session_id=f"child-{i}",
        )
        for i in range(16)
    )
    result = _many_result(outcomes)
    text = result.text_content
    # Combined size stays bounded well below the 156KB raw input.
    assert len(text) < 42_000
    # Short children stay 100% intact.
    assert "Short summary 14." in text
    assert "Short summary 15." in text
    # Truncated verbose children carry explicit read_subagent pointers.
    assert 'read_subagent(child_session_id="child-0")' in text
    # Every child's citation handles remain intact.
    for i in range(16):
        assert f"- merged [{i + 1}] source-{i}.pdf" in text

    # Single-child results are never truncated.
    single = _many_result(
        (ChildOutcome(status="succeeded", summary="X" * 50_000, child_session_id="solo"),)
    )
    assert "X" * 50_000 in single.text_content
    assert "read_subagent" not in single.text_content


# ---------------------------------------------------------------------------
# 9. Reclaim bash-verifier preservation via ancestry & unified merge_tool_events
# ---------------------------------------------------------------------------


def test_reclaim_restores_long_bash_verifier_from_session_ancestry() -> None:
    session_id = SessionId.new()
    # Command exceeds event command_preview truncation so event payload alone drops verifier name.
    long_command = f"echo {'padding_' * 40} && python scripts/verify_report.py artifacts/out.md"
    call_id = "call-bash-verify"
    assistant = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        content="",
        tool_calls=(ToolCall(call_id, "bash", {"command": long_command}),),
        stop_reason="tool_use",
    )
    tool_result = ToolResultMessageEntry(
        entry_id=EntryId.new(),
        session_id=session_id,
        timestamp=datetime.now(UTC),
        parent_entry_id=assistant.entry_id,
        result=ToolResultEntry.text(
            tool_name="bash",
            call_id=call_id,
            outcome="succeeded",
            text="VERIFIED OK",
            facts={"exit_code": 0},
        ),
        intent_id=IntentId.new(),
        source_index=0,
        contract_version=1,
        input_schema_digest="0" * 64,
        replay_policy="never",
        attempt_id=AttemptId.new(),
        effective_input_digest="0" * 64,
    )
    events = [
        (
            "tool_end",
            {
                "call_id": call_id,
                "tool_name": "bash",
                "outcome": "succeeded",
                "facts": {"exit_code": 0, "command_preview": long_command[:120]},
            },
        )
    ]
    merged = merge_tool_events(events)
    assert len(merged) == 1 and merged[0].call_id == call_id and merged[0].outcome == "succeeded"

    ledger = DeliveryLedger()
    ledger.record_load(skill="test-skill", verifier="verify_report.py", required_reads=())
    ledger.restore_run(events, ancestry=(assistant, tool_result))
    ledger.record_attachment("res-1")
    preview = ledger.preview()
    assert preview is not None
    assert preview.lines() == ()


# ---------------------------------------------------------------------------
# 10. Domain-neutral CompletionGate & single prepare_run + cached pins
# ---------------------------------------------------------------------------


async def test_completion_gate_retries_and_rewrites_without_skill_coupling() -> None:
    tool = _tool("lookup")
    plan = _plan(tool)
    store = MemoryAgentSessionRepository[dict[str, Any]]()
    calls = 0

    class _CustomGate:
        async def evaluate(
            self, context: RuntimeContext, entry: AssistantMessageEntry
        ) -> CompletionGateDecision:
            nonlocal calls
            del context
            calls += 1
            if calls == 1:
                return CompletionGateDecision(
                    warning_findings=("Missing executive summary.",),
                    rewritten_content=f"[DRAFT] {entry.content}",
                )
            return CompletionGateDecision(
                warning_findings=(),
                rewritten_content=f"[VERIFIED] {entry.content}",
            )

    effects = _Effects(
        [
            AssistantTurn(
                text="First draft.",
                tool_calls=(),
                stop_reason="stop",
                provider_state={"responses": {"id": "resp-1"}},
            ),
            AssistantTurn(
                text="Revised answer.",
                tool_calls=(),
                stop_reason="stop",
                provider_state={"responses": {"id": "resp-2"}},
            ),
        ]
    )
    runtime = AgentSessionRuntime(
        repository=store,
        effects=effects,
        tools=[tool],
        fencing_epoch=1,
        holder="run",
        completion_gate=_CustomGate(),
    )
    sid = SessionId.new()
    acc = await runtime.accept(
        session_id=sid, lane_id=LaneId.main(), idempotency_key="gate-op", content="q", plan=plan
    )
    final = await runtime.drive(session_id=sid, operation_id=acc.operation_id)
    assert isinstance(final.state, OperationCompleted)
    assert calls == 2
    entries = (await store.load(sid)).entries
    assert any(isinstance(e, DeliveryWarningEntry) for e in entries)
    assistants = [e for e in entries if isinstance(e, AssistantMessageEntry)]
    assert [a.content for a in assistants] == ["[DRAFT] First draft.", "[VERIFIED] Revised answer."]
    # Rewritten assistant entries drop replay payload so stateless replay remains valid.
    assert all(a.provider_state is None for a in assistants)


async def test_driver_open_prepares_once_and_caches_plan_pin_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = _tool("lookup")
    plan = _plan(tool)
    prepare_calls = 0
    validate_calls = 0
    connection_checks = 0
    captured_initial_memory: list[str] = []

    import dlightrag.application.answer.execution.driver as driver_mod

    real_validate = validate_pinned_agent_run_plan

    def _counting_validate(req: Any, tools: Any) -> None:
        nonlocal validate_calls
        validate_calls += 1
        real_validate(req, tools)

    monkeypatch.setattr(driver_mod, "validate_pinned_agent_run_plan", _counting_validate)
    monkeypatch.setattr(driver_mod, "session_scopes", AsyncMock(return_value=()))
    monkeypatch.setattr(
        driver_mod,
        "recall_memory",
        AsyncMock(return_value=driver_mod.Recalled(text="Remembered fact.", records=1, chars=16)),
    )

    class _FakeOrchestrator:
        subagent_host = None

        def bind_subagents(self, **_kwargs: Any) -> None:
            pass

        def bind_recall(self, *, initial_memory: str = "", recall_skill: Any = None) -> None:
            del initial_memory, recall_skill

        def set_initial_memory(self, initial_memory: str) -> None:
            captured_initial_memory.append(initial_memory)

        def prepare_run(self, *_args: Any, **_kwargs: Any) -> Any:
            nonlocal prepare_calls
            prepare_calls += 1
            return SimpleNamespace(
                tools=[tool],
                evidence=EvidenceLedger(),
                model_profile=answer_model_profile(),
                trace={"tool_observations": []},
                context=SimpleNamespace(run_context_block=lambda: ""),
            )

        def restore_delivery_record(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    repo = MemoryAgentSessionRepository[Any]()
    sid = SessionId.new()
    canonical = await repo.load(sid)

    class _FakeBindings:
        def chat(self, _role: Any) -> object:
            nonlocal connection_checks
            connection_checks += 1
            return object()

    store = SimpleNamespace(
        read_event_page=AsyncMock(return_value=()),
        session_skill_records=AsyncMock(return_value=()),
        upsert_child_session=AsyncMock(return_value=True),
        claim_child_session=AsyncMock(return_value=1),
        heartbeat_child_session=AsyncMock(return_value=True),
        load_child_session=AsyncMock(return_value=None),
        list_child_sessions=AsyncMock(return_value=()),
        load_agent_transcript=AsyncMock(return_value=()),
        finish_child_session=AsyncMock(return_value=True),
        request_child_cancellation=AsyncMock(return_value=True),
        release_child_sessions=AsyncMock(return_value=True),
        enqueue_child_control=AsyncMock(return_value={"outcome": "queued"}),
        continue_child_session=AsyncMock(return_value={"outcome": "accepted"}),
        reply_child_guidance=AsyncMock(return_value={"outcome": "replied"}),
        create_child_guidance=AsyncMock(return_value=None),
        load_child_guidance=AsyncMock(return_value=None),
        wait_for_child_guidance=AsyncMock(return_value=None),
        expire_child_guidance=AsyncMock(return_value=True),
        list_pending_child_guidance=AsyncMock(return_value=()),
        load_pending_agent_controls=AsyncMock(return_value=()),
        acknowledge_agent_controls=AsyncMock(return_value=True),
    )
    ctx = RunContext(
        session=SimpleNamespace(
            owner_id="owner",
            run_id="run-1",
            worker_id="w1",
            fencing_epoch=1,
            execution=SimpleNamespace(fencing_epoch=1, workspace_store=None),
            check_cancelled=AsyncMock(),
        ),  # type: ignore[arg-type]
        request=SimpleNamespace(
            query="hello",
            agent_run_plan=plan,
            context_policy_revision="wave3a-test",
            continuation_kind=None,
        ),  # type: ignore[arg-type]
        plan=plan,
        bindings=_FakeBindings(),  # type: ignore[arg-type]
        run=SimpleNamespace(
            orchestrator=_FakeOrchestrator(),
            history=None,
            query_images=None,
            registry=None,
        ),  # type: ignore[arg-type]
        repository=repo,
        session_id=sid,
        lane_id=LaneId.main(),
        canonical_snapshot=canonical,
        attachments=SimpleNamespace(snapshots={}, admissions={}),  # type: ignore[arg-type]
        lineage=None,
        store=store,  # type: ignore[arg-type]
        blob_store=SimpleNamespace(),  # type: ignore[arg-type]
        telemetry=NOOP_TELEMETRY,
        memory=None,
        may_recall=True,
    )
    driver = AgentRunDriver(
        ctx,
        agent_browser=None,
        fetched_buffer=FetchedResourceBuffer(),
    )
    claimed = SimpleNamespace(
        bound=None, notes=SimpleNamespace(records=(), degraded_reason=None), plane=None
    )
    await driver._open(claimed)  # type: ignore[arg-type]  # pyright: ignore[reportPrivateUsage]
    assert prepare_calls == 1
    assert validate_calls == 1
    assert captured_initial_memory == ["Remembered fact."]

    # Repeated per-effect _validate_pins checks connection every time but hashes plan once.
    for _ in range(5):
        driver._validate_pins()  # pyright: ignore[reportPrivateUsage]
    assert connection_checks == 5
    assert validate_calls == 1


def test_shell_parse_skips_comments_and_unwraps_multiline_quoted_and_heredoc_segments() -> None:
    """Comments at token boundaries are skipped; multiline quotes & heredocs verify cleanly."""
    cmd = (
        "# comment with 'unclosed quote and && fake\n"
        "echo foo#bar # trailing comment with ; and || fake\n"
        'python3 scripts/verify.py --note "line 1\nline 2" report.md\n'
        "python3 scripts/verify.py <<'EOF'\n"
        "unmatched ' quote in body\n"
        "EOF"
    )
    segments = split_shell_segments(cmd)
    assert len(segments) == 3
    assert unwrap_command_tokens(segments[0].text, strict=True) == ["echo", "foo#bar"]
    assert unwrap_command_tokens(segments[1].text, strict=True) == [
        "python3",
        "scripts/verify.py",
        "--note",
        "line 1\nline 2",
        "report.md",
    ]
    assert unwrap_command_tokens(segments[2].text, strict=True)[:2] == [
        "python3",
        "scripts/verify.py",
    ]
    assert executes_verifier(
        'python3 scripts/verify.py --note "line 1\nline 2" report.md',
        "verify.py",
    )
    assert executes_verifier(
        "# verify run\npython3 scripts/verify.py report.md # done",
        "verify.py",
    )


async def test_release_slot_while_waiting_reacquires_on_ordinary_exceptions_only() -> None:
    """Ordinary exceptions re-acquire the semaphore; aborting exceptions exit without blocking."""
    from dlightrag.engine.agent.session.runtime import (
        AgentOperationCancelled,
        OperationEffectFailed,
    )
    from dlightrag.engine.dependencies import TransientDependencyError
    from dlightrag.engine.runtime.coordinator import LeaseLostError, RunCancellationObserved

    host = SubagentHost(max_concurrency=1)
    sem = host.semaphore()

    # 1) Ordinary exception (caught by _run_effect -> failed ToolResult): slot MUST be re-acquired!
    await sem.acquire()
    host._held_slots.add("child-ord")  # noqa: SLF001
    with pytest.raises(ValueError, match="ordinary"):
        async with host.release_slot_while_waiting("child-ord"):
            assert "child-ord" not in host._held_slots  # noqa: SLF001
            assert sem._value == 1  # noqa: SLF001
            raise ValueError("ordinary")
    assert "child-ord" in host._held_slots  # noqa: SLF001
    assert sem._value == 0  # noqa: SLF001
    host._held_slots.discard("child-ord")  # noqa: SLF001
    sem.release()

    # 2) Every aborting exception skips re-acquire and leaves _held_slots clear without blocking.
    aborting: tuple[BaseException, ...] = (
        asyncio.CancelledError(),
        LeaseLostError(),
        RunCancellationObserved(),
        AgentOperationCancelled(RuntimeError("cancelled")),
        TransientDependencyError("database", "down"),
        OperationEffectFailed("runtime_fault", "boom"),
    )
    for exc in aborting:
        await sem.acquire()
        host._held_slots.add("child-abort")  # noqa: SLF001
        with pytest.raises(type(exc)):
            async with host.release_slot_while_waiting("child-abort"):
                # Another waiter takes the released slot; abort MUST NOT deadlock waiting for it!
                await sem.acquire()
                raise exc
        assert "child-abort" not in host._held_slots  # noqa: SLF001
        assert sem._value == 0  # noqa: SLF001
        sem.release()
