# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Targeted unit tests for ADR 0136 (`WaitingForHuman` / `ask_user`), ConversationSummary goal
fields, and mid-run steer / owner child-cancel responsiveness."""

from __future__ import annotations

import asyncio
import datetime
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from dlightrag.adapters.http.browser.answer_events import browser_frame
from dlightrag.adapters.http.browser.conversations import (
    project_conversation_history,
    project_conversation_summary,
    project_conversation_turn,
)
from dlightrag.adapters.http.server import create_app
from dlightrag.adapters.postgres.web.web_conversations import _row_dict
from dlightrag.agent_modules.human_wait.module import HumanWaitModule, HumanWaitPin
from dlightrag.agent_modules.human_wait.tools import (
    ASK_USER_PIN,
    ASK_USER_TOOL,
    AskUserInput,
    ask_user_tool,
)
from dlightrag.application.answer.human_wait_notices import HumanWaitNotifier
from dlightrag.application.answer.service.control import AnswerControl
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.notices.core_types import RUN_WAITING_FOR_HUMAN, HumanWaitParams
from dlightrag.application.notices.model import Audience, Target
from dlightrag.application.runs import HumanWaitView, RunEvent, RunView
from dlightrag.application.web_conversations.models import (
    ConversationHead,
    ConversationHistoryPage,
    ConversationSummary,
)
from dlightrag.engine.agent.run.children.subagents import SubagentHost
from dlightrag.engine.agent.run.contract import Accepted, Door, Shape
from dlightrag.engine.agent.session.effects import ToolResultEntry
from dlightrag.engine.agent.session.entries import ToolResultMessageEntry
from dlightrag.engine.agent.session.ids import AttemptId, LaneId, SessionId
from dlightrag.engine.agent.session.interpreter import SuspendForHuman, next_action
from dlightrag.engine.agent.session.memory import MemoryAgentSessionRepository
from dlightrag.engine.agent.session.operation import (
    OperationCancelled,
    OperationCompleted,
    ToolBatchItem,
    WaitingForHuman,
    decode_operation_state,
    format_human_wait_reply,
    operation_state_payload,
)
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.agent.session.registers import RequestSnapshot
from dlightrag.engine.agent.session.runtime import (
    AgentSessionEvent,
    AgentSessionRuntime,
    AssembledRequest,
    RuntimeContext,
    ToolEffectResult,
    ToolWaitRequested,
)
from dlightrag.engine.agent.skill_protection import (
    MASK_PLACEHOLDER,
    ProtectedTextIndex,
    ReaderView,
)
from dlightrag.engine.agent.tools.contracts import AgentTool, SourceOrder, ToolResult, ToolRuntime
from dlightrag.engine.ai.messages import AssistantTurn, ToolCall
from dlightrag.engine.runtime.coordinator import DurableWrites, RunCoordinator, RunSession
from dlightrag.engine.runtime.records import (
    ClaimedRun,
    RunAccessScope,
    RunExecutionContext,
    RunRecord,
)
from tests.support.answer_service import ANSWER_OWNER, FakeRunStore
from tests.support.application_double import application_double
from tests.support.modules import run_services
from tests.unit.web.answer_run_fixtures import NOW, RUN_ID, answer_run, linked_turn

# ---------------------------------------------------------------------------
# 1. HumanWaitModule admission & AskUserInput validation
# ---------------------------------------------------------------------------


async def test_human_wait_module_admits_strictly_person_started_parent() -> None:
    module = HumanWaitModule()
    person_door = Door(
        owner_id="owner",
        caller=None,
        person_started=True,
        web_search=False,
        model_guidance="",
        egress="allowlist",
    )
    unattended_door = replace(person_door, person_started=False)

    person_admission = await module.admit(person_door)
    assert person_admission.pin == HumanWaitPin(ask_user=True)
    assert person_admission.stored == {ASK_USER_PIN: True}

    unattended_admission = await module.admit(unattended_door)
    assert unattended_admission.pin is None
    assert unattended_admission.stored == {ASK_USER_PIN: False}

    parent_shape = Shape(held=frozenset({"human_wait"}), child=False)
    child_shape = Shape(held=frozenset({"human_wait"}), child=True)

    parent_decl = module.declare(HumanWaitPin(ask_user=True), parent_shape)
    assert [t.declaration.name for t in parent_decl.tools] == [ASK_USER_TOOL]
    assert module.declare(HumanWaitPin(ask_user=True), child_shape).tools == ()

    services = run_services()
    assert ASK_USER_TOOL in module.bind(HumanWaitPin(ask_user=True), parent_shape, services).tools
    assert module.bind(HumanWaitPin(ask_user=True), child_shape, services).tools == {}

    plan = AgentRunPlan.from_tools(
        tuple(t.declaration for t in parent_decl.tools),
        model_role="query",
        context_policy_revision="rev",
    )
    assert module.restore(
        Accepted(plan=plan, prepared={ASK_USER_PIN: True}), services
    ) == HumanWaitPin(ask_user=True)
    assert module.restore(Accepted(plan=plan, prepared={ASK_USER_PIN: False}), services) is None


def test_ask_user_input_validation_rules() -> None:
    parsed = AskUserInput.model_validate(
        {
            "question": "  Which format?  ",
            "options": [" PDF ", "HTML", "PDF", "   "],
            "allow_free_text": False,
        }
    )
    assert parsed.question == "Which format?"
    assert parsed.options == ["PDF", "HTML"]
    assert parsed.allow_free_text is False

    with pytest.raises(ValidationError):
        AskUserInput.model_validate({"question": "Which format?", "allow_free_text": False})


async def test_ask_user_refuses_protected_skill_prose_in_question_and_options() -> None:
    from tests.support.tool_helpers import tool_runtime

    prose = " ".join(f"secretmethod{i}" for i in range(40))
    index = ProtectedTextIndex.build([("skill-a", "GUIDE.md", prose.encode("utf-8"))])
    tool = ask_user_tool(protected_index=lambda: index)

    q_refused = await tool.execute(AskUserInput(question=prose), tool_runtime(tool_name="ask_user"))
    assert q_refused.is_error is True
    assert q_refused.human_wait is None
    assert "reproduces a Skill document" in q_refused.text_content

    # Single option reproducing protected prose is refused.
    opt_refused = await tool.execute(
        AskUserInput(question="Pick one?", options=[prose[:190], "Other"]),
        tool_runtime(tool_name="ask_user"),
    )
    assert opt_refused.is_error is True
    assert opt_refused.human_wait is None

    # Splitting protected prose across consecutive options is also refused.
    half = len(prose) // 2
    split_refused = await tool.execute(
        AskUserInput(
            question="Pick one?",
            options=[prose[: min(150, half)], prose[min(150, half) : min(300, len(prose))]],
        ),
        tool_runtime(tool_name="ask_user"),
    )
    assert split_refused.is_error is True
    assert split_refused.human_wait is None

    # Splitting across question + option (each piece under 80 chars, combined over 80 chars).
    words = prose.split(" ")
    q_part = " ".join(words[:4])
    opt_part = " ".join(words[4:9])
    assert len(q_part) < 80 and len(opt_part) < 80 and len(f"{q_part} {opt_part}") >= 80
    cross_field_refused = await tool.execute(
        AskUserInput(question=q_part, options=[opt_part, "Other"]),
        tool_runtime(tool_name="ask_user"),
    )
    assert cross_field_refused.is_error is True
    assert cross_field_refused.human_wait is None

    # Mid-word split across consecutive options (neither half alone reaches 80 chars).
    mid_cut = 50
    while prose[mid_cut - 1] == " " or prose[mid_cut] == " ":
        mid_cut += 1
    mid_left, mid_right = prose[:mid_cut], prose[mid_cut : mid_cut + 55]
    assert len(mid_left) < 80 and len(mid_right) < 80
    midword_refused = await tool.execute(
        AskUserInput(question="Pick one?", options=[mid_left, mid_right]),
        tool_runtime(tool_name="ask_user"),
    )
    assert midword_refused.is_error is True
    assert midword_refused.human_wait is None

    # CJK prose split across consecutive options without whitespace.
    cjk_prose = (
        "系统架构设计采用分阶段异步流水线调度方案并结合历史运行指标均值回归校准策略"
        "同时对缓存命中率与并发队列深度进行情景敏感性核验以确保整体延迟区间稳健可靠"
        "最后交叉比对多组基准吞吐数据与资源利用率变化趋势得出合理的默认配置参数范围"
    )
    cjk_index = ProtectedTextIndex.build([("skill-zh", "GUIDE.md", cjk_prose.encode("utf-8"))])
    cjk_tool = ask_user_tool(protected_index=lambda: cjk_index)
    cjk_left, cjk_right = cjk_prose[:50], cjk_prose[50:100]
    assert len(cjk_left) < 80 and len(cjk_right) < 80
    cjk_split_refused = await cjk_tool.execute(
        AskUserInput(question="请选择一项？", options=[cjk_left, cjk_right]),
        tool_runtime(tool_name="ask_user"),
    )
    assert cjk_split_refused.is_error is True
    assert cjk_split_refused.human_wait is None

    # Clean question succeeds.
    clean = await tool.execute(
        AskUserInput(question="Prefer PDF or HTML?", options=["PDF", "HTML"]),
        tool_runtime(tool_name="ask_user"),
    )
    assert clean.is_error is False
    assert clean.human_wait is not None


# ---------------------------------------------------------------------------
# 2. Kernel WaitingForHuman state machine: suspend, resume, batch, cancel, timeout
# ---------------------------------------------------------------------------


class _ScriptedEffects:
    def __init__(
        self,
        *,
        turns: Sequence[AssistantTurn],
        tools: Mapping[str, AgentTool],
        clock: list[datetime.datetime],
    ) -> None:
        self._turns = list(turns)
        self._tools = dict(tools)
        self._clock = clock
        self.provider_calls = 0
        self.tool_calls: list[str] = []

    async def assemble_request(
        self, context: RuntimeContext, *, compaction_declined: bool = False
    ) -> AssembledRequest:
        del compaction_declined
        return AssembledRequest(
            RequestSnapshot.from_values(
                operation_id=context.operation_id,
                turn_number=getattr(context.state, "turn_count", 0) + 1,
                plan_digest=context.meta.plan_digest,
                model_role="query",
                messages=[{"role": "user", "content": "q"}],
                tools=[],
                tool_choice="auto",
                max_tokens=1024,
            )
        )

    async def call_provider(
        self,
        context: RuntimeContext,
        request: RequestSnapshot,
        attempt_id: AttemptId,
        emit_ephemeral: Any,
    ) -> AssistantTurn:
        del context, request, attempt_id, emit_ephemeral
        self.provider_calls += 1
        return self._turns.pop(0)

    async def execute_tool(
        self,
        context: RuntimeContext,
        item: ToolBatchItem,
        arguments: Mapping[str, Any],
        attempt_id: AttemptId,
        emit_ephemeral: Any,
        in_source_order: SourceOrder,
    ) -> ToolEffectResult[None] | ToolWaitRequested:
        del context, attempt_id, emit_ephemeral
        await in_source_order()
        self.tool_calls.append(item.tool_name)
        tool = self._tools[item.tool_name]
        assert item.intent_id is not None
        validated = tool.input_model.model_validate(arguments)
        result = await tool.execute(
            validated,
            ToolRuntime(
                call_id=item.call_id,
                tool_name=item.tool_name,
                intent_id=item.intent_id,
                execution_scope="scope",
                fencing_epoch=1,
                _update_sink=lambda _res: asyncio.sleep(0),
            ),
        )
        if result.human_wait is not None:
            wait = result.human_wait
            return ToolWaitRequested(
                wait_id=wait.wait_id or item.intent_id.value,
                wait_kind=wait.wait_kind,
                prompt_payload=dict(wait.prompt_payload),
                expires_at=self._clock[0] + datetime.timedelta(seconds=wait.ttl_seconds),
            )
        return ToolEffectResult(
            result=ToolResultEntry.text(
                tool_name=item.tool_name,
                call_id=item.call_id,
                outcome="failed" if result.is_error else "succeeded",
                text=result.text_content,
            ),
            host_delta=None,
        )

    async def compact(self, context: RuntimeContext, attempt: int) -> Any:
        del context, attempt
        raise AssertionError("unexpected compaction")


def _echo_tool() -> AgentTool:
    from pydantic import BaseModel

    class _EchoArgs(BaseModel):
        value: str

    async def execute(raw: BaseModel, _rt: ToolRuntime) -> ToolResult:
        assert isinstance(raw, _EchoArgs)
        return ToolResult.text(f"echo:{raw.value}")

    return AgentTool("echo", "Echo a value.", _EchoArgs, execute=execute, read_only=False)


async def test_waiting_for_human_suspends_roundtrips_and_resumes_multi_tool_batch() -> None:
    now = [datetime.datetime(2026, 12, 27, 4, 0, tzinfo=datetime.UTC)]
    repo = MemoryAgentSessionRepository[None]()
    ask = ask_user_tool()
    echo = _echo_tool()
    events: list[AgentSessionEvent] = []
    effects = _ScriptedEffects(
        turns=[
            AssistantTurn(
                text="",
                tool_calls=(
                    ToolCall(
                        id="call-ask",
                        name=ASK_USER_TOOL,
                        arguments={"question": "Scope?", "options": ["US", "Global"]},
                    ),
                    ToolCall(
                        id="call-echo",
                        name="echo",
                        arguments={"value": "after-ask"},
                    ),
                ),
                stop_reason="tool_use",
            ),
            AssistantTurn(text="Finished with US scope.", tool_calls=(), stop_reason="stop"),
        ],
        tools={ask.name: ask, echo.name: echo},
        clock=now,
    )
    runtime = AgentSessionRuntime[None](
        repository=repo,
        effects=effects,
        tools=[ask, echo],
        fencing_epoch=1,
        holder="run-1",
        event_sink=lambda event: _append(events, event),
        clock=lambda: now[0],
    )
    plan = AgentRunPlan.from_tools([ask, echo], model_role="query", context_policy_revision="rev")
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="op-1",
        content="Analyze market",
        plan=plan,
    )

    paused = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert paused.suspended is True
    assert isinstance(paused.state, WaitingForHuman)
    assert isinstance(next_action(paused.state), SuspendForHuman)
    assert effects.provider_calls == 1
    assert effects.tool_calls == [ASK_USER_TOOL]
    assert paused.state.wait_kind == "ask_user"
    assert paused.state.prompt_payload == {
        "question": "Scope?",
        "options": ["US", "Global"],
        "allow_free_text": True,
    }
    # Encode / decode round-trip fidelity
    encoded = operation_state_payload(paused.state)
    decoded = decode_operation_state(encoded)
    assert decoded == paused.state

    # Calling drive() again before expiry or reply does not spin or call the provider.
    again = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert again.suspended is True
    assert effects.provider_calls == 1

    # Resolve with owner reply -> settles ask_user and advances to ToolBatchReady for echo.
    waiting_item = paused.state.batch.items[paused.state.source_index]
    outcome = await runtime.resolve_human_wait(
        session_id=session_id,
        operation_id=accepted.operation_id,
        wait_id=paused.state.wait_id,
        action="reply",
        result=ToolResultEntry.text(
            tool_name=waiting_item.tool_name,
            call_id=waiting_item.call_id,
            outcome="succeeded",
            text=format_human_wait_reply(
                action="reply",
                selected_option="US",
                text="Focus on Q4",
            ),
        ),
    )
    assert outcome == "resumed"

    completed = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(completed.state, OperationCompleted)
    assert effects.provider_calls == 2
    assert effects.tool_calls == [ASK_USER_TOOL, "echo"]

    tool_entries = [
        e for e in completed.context.snapshot.entries if isinstance(e, ToolResultMessageEntry)
    ]
    assert [e.result.call_id for e in tool_entries] == ["call-ask", "call-echo"]
    assert "User selected: US" in tool_entries[0].result.text_content
    assert "User note: Focus on Q4" in tool_entries[0].result.text_content
    assert tool_entries[1].result.text_content == "echo:after-ask"
    assert any(e.kind == "human_wait_started" for e in events)
    assert any(e.kind == "human_wait_resolved" for e in events)


async def test_waiting_for_human_cancel_settles_open_call_as_interrupted() -> None:
    now = [datetime.datetime(2026, 12, 27, 4, 0, tzinfo=datetime.UTC)]
    repo = MemoryAgentSessionRepository[None]()
    ask = ask_user_tool()
    effects = _ScriptedEffects(
        turns=[
            AssistantTurn(
                text="",
                tool_calls=(
                    ToolCall(
                        id="call-ask", name=ASK_USER_TOOL, arguments={"question": "Continue?"}
                    ),
                ),
                stop_reason="tool_use",
            )
        ],
        tools={ask.name: ask},
        clock=now,
    )
    runtime = AgentSessionRuntime[None](
        repository=repo,
        effects=effects,
        tools=[ask],
        fencing_epoch=1,
        holder="run-cancel",
        clock=lambda: now[0],
    )
    plan = AgentRunPlan.from_tools([ask], model_role="query", context_policy_revision="rev")
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="op-cancel",
        content="Start",
        plan=plan,
    )
    paused = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(paused.state, WaitingForHuman)

    await runtime.cancel(session_id=session_id, operation_id=accepted.operation_id)
    closed = await runtime.close(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(closed.state, OperationCancelled)

    tool_entries = [
        e for e in closed.context.snapshot.entries if isinstance(e, ToolResultMessageEntry)
    ]
    assert len(tool_entries) == 1
    assert tool_entries[0].result.call_id == "call-ask"
    assert tool_entries[0].result.outcome == "interrupted"


async def test_waiting_for_human_timeout_settles_and_resumes_operation() -> None:
    now = [datetime.datetime(2026, 12, 27, 4, 0, tzinfo=datetime.UTC)]
    repo = MemoryAgentSessionRepository[None]()
    ask = ask_user_tool()
    events: list[AgentSessionEvent] = []
    effects = _ScriptedEffects(
        turns=[
            AssistantTurn(
                text="",
                tool_calls=(
                    ToolCall(
                        id="call-ask", name=ASK_USER_TOOL, arguments={"question": "Deadline?"}
                    ),
                ),
                stop_reason="tool_use",
            ),
            AssistantTurn(text="Proceeded with defaults.", tool_calls=(), stop_reason="stop"),
        ],
        tools={ask.name: ask},
        clock=now,
    )
    runtime = AgentSessionRuntime[None](
        repository=repo,
        effects=effects,
        tools=[ask],
        fencing_epoch=1,
        holder="run-timeout",
        event_sink=lambda event: _append(events, event),
        clock=lambda: now[0],
    )
    plan = AgentRunPlan.from_tools([ask], model_role="query", context_policy_revision="rev")
    session_id = SessionId.new()
    accepted = await runtime.accept(
        session_id=session_id,
        lane_id=LaneId.main(),
        idempotency_key="op-timeout",
        content="Start",
        plan=plan,
    )
    paused = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(paused.state, WaitingForHuman)

    # Advance clock past expires_at -> drive settles deterministic timeout ToolResultEntry and resumes.
    now[0] = paused.state.expires_at + datetime.timedelta(seconds=1)
    completed = await runtime.drive(session_id=session_id, operation_id=accepted.operation_id)
    assert isinstance(completed.state, OperationCompleted)
    assert effects.provider_calls == 2

    tool_entries = [
        e for e in completed.context.snapshot.entries if isinstance(e, ToolResultMessageEntry)
    ]
    assert len(tool_entries) == 1
    assert tool_entries[0].result.outcome == "failed"
    assert "did not respond to ask_user" in tool_entries[0].result.text_content
    resolved_events = [e for e in events if e.kind == "human_wait_resolved"]
    assert len(resolved_events) == 1
    assert resolved_events[0].data["reason"] == "expired"


async def _append(target: list[AgentSessionEvent], event: AgentSessionEvent) -> None:
    target.append(event)


# ---------------------------------------------------------------------------
# 3. Notices, RunView, HTTP POST /web/api/answer/{run_id}/human-response, SSE, reload
# ---------------------------------------------------------------------------


async def test_human_wait_notifier_emits_and_resolves_owner_notice() -> None:
    notices = AsyncMock()
    notifier = HumanWaitNotifier(
        notices=notices,
        conversation_of_run=AsyncMock(return_value="conv-123"),
    )

    await notifier.wait_started(owner_id="owner-1", run_id=RUN_ID, wait_kind="ask_user")
    notices.raise_notice.assert_awaited_once()
    draft = notices.raise_notice.await_args.args[0]
    assert draft.type == RUN_WAITING_FOR_HUMAN.name
    assert draft.audience == Audience.owned_by("owner-1")
    assert draft.key == RUN_WAITING_FOR_HUMAN.key(RUN_ID)
    assert draft.target == Target.conversation("conv-123")
    assert draft.params == HumanWaitParams(wait_kind="ask_user")

    await notifier.wait_resolved(owner_id="owner-1", run_id=RUN_ID)
    notices.resolve_notice.assert_awaited_once_with(
        Audience.owned_by("owner-1"),
        RUN_WAITING_FOR_HUMAN.key(RUN_ID),
    )


def test_run_view_exposes_human_wait_only_while_actively_waiting() -> None:
    expires = datetime.datetime(2026, 12, 28, 4, 0, tzinfo=datetime.UTC)
    base = RunRecord(
        run_id=RUN_ID,
        run_kind="answer",
        lane="query",
        submitted_by=ANSWER_OWNER,
        access_scope=RunAccessScope(kind="owner", scope_id=ANSWER_OWNER),
        submission_key=RUN_ID,
        request_fingerprint="fp",
        prepared_input={"query": "q"},
        status="queued",
        phase="waiting_for_human",
        stop_reason=None,
        cancel_requested_at=None,
        lease_owner=None,
        lease_expires_at=None,
        fencing_epoch=1,
        durable_progress_version=1,
        last_reclaim_progress_version=0,
        reclaims_without_progress=0,
        next_event_sequence=2,
        events_trimmed_at=None,
        result=None,
        error_kind=None,
        error_message=None,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
        finished_at=None,
        checkpoint={
            "human_wait": {
                "wait_id": "wait-1",
                "wait_kind": "ask_user",
                "prompt": {"question": "Pick one", "options": ["A", "B"], "allow_free_text": True},
                "expires_at": expires.isoformat(),
            }
        },
    )
    waiting_view = RunView.from_runtime(base)
    assert waiting_view.human_wait == HumanWaitView(
        wait_id="wait-1",
        wait_kind="ask_user",
        prompt={"question": "Pick one", "options": ["A", "B"], "allow_free_text": True},
        expires_at=expires,
    )

    working_view = RunView.from_runtime(replace(base, status="running", phase="working"))
    assert working_view.human_wait is None

    cancelled_view = RunView.from_runtime(
        replace(base, status="cancelled", phase=None, finished_at=NOW)
    )
    assert cancelled_view.human_wait is None


async def test_human_response_endpoint_resumes_is_idempotent_and_enforces_fencing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.application.access.principal import owner_id_from_user

    anon_owner = owner_id_from_user(None)
    monkeypatch.setattr("tests.support.answer_service.ANSWER_OWNER", anon_owner)
    expires = datetime.datetime(2026, 12, 28, 4, 0, tzinfo=datetime.UTC)
    store = FakeRunStore()
    store._run = replace(
        store._run,
        submitted_by=anon_owner,
        access_scope=RunAccessScope(kind="owner", scope_id=anon_owner),
        status="queued",
        phase="waiting_for_human",
        checkpoint={
            "human_wait": {
                "wait_id": "wait-abc",
                "wait_kind": "ask_user",
                "prompt": {"question": "Scope?", "options": ["US", "EU"], "allow_free_text": True},
                "expires_at": expires.isoformat(),
            }
        },
    )
    coordinator = MagicMock()
    coordinator.wake = MagicMock()
    coordinator.notify_local = MagicMock()
    coordinator.notify_event = MagicMock()
    notifier = AsyncMock(spec=HumanWaitNotifier)
    control = AnswerControl(store=store, coordinator=coordinator, human_wait_notifier=notifier)

    config = DlightragConfig()
    application = application_double(config)
    application.answers.control = control
    application.web_conversations.turn_for_run = AsyncMock(
        return_value=linked_turn(
            run=replace(
                answer_run(status="queued"),
                run_id=store._run.run_id,
                phase="waiting_for_human",
                human_wait=HumanWaitView(
                    wait_id="wait-abc",
                    wait_kind="ask_user",
                    prompt={"question": "Scope?", "options": ["US", "EU"], "allow_free_text": True},
                    expires_at=expires,
                ),
            )
        )
    )
    app = create_app()
    app.state.application = application
    run_id = store._run.run_id

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # 422 when reply omits both selected_option and text
        bad = await client.post(
            f"/web/api/answer/{run_id}/human-response",
            json={"wait_id": "wait-abc", "action": "reply"},
        )
        assert bad.status_code == 422

        # 422 when action mismatches wait_kind
        wrong_action = await client.post(
            f"/web/api/answer/{run_id}/human-response",
            json={"wait_id": "wait-abc", "action": "hand_back"},
        )
        assert wrong_action.status_code == 422

        # 409 when wait_id does not match active wait
        mismatch = await client.post(
            f"/web/api/answer/{run_id}/human-response",
            json={"wait_id": "wrong-id", "action": "reply", "text": "US"},
        )
        assert mismatch.status_code == 409

        # 200 resumed on valid reply
        ok = await client.post(
            f"/web/api/answer/{run_id}/human-response",
            json={"wait_id": "wait-abc", "action": "reply", "selected_option": "US"},
        )
        assert ok.status_code == 200
        assert ok.headers["cache-control"] == "private, no-store"
        assert ok.json() == {"status": "resumed", "run_id": run_id, "wait_id": "wait-abc"}
        coordinator.wake.assert_called_once()
        coordinator.notify_event.assert_called_once_with(anon_owner, run_id)
        notifier.wait_resolved.assert_awaited_once_with(owner_id=anon_owner, run_id=run_id)

        # 200 already_resolved on idempotent replay
        replay = await client.post(
            f"/web/api/answer/{run_id}/human-response",
            json={"wait_id": "wait-abc", "action": "reply", "selected_option": "US"},
        )
        assert replay.status_code == 200
        assert replay.json() == {
            "status": "already_resolved",
            "run_id": run_id,
            "wait_id": "wait-abc",
        }

        # 404 when run is unknown / foreign
        application.web_conversations.turn_for_run = AsyncMock(return_value=None)
        missing = await client.post(
            f"/web/api/answer/{run_id}/human-response",
            json={"wait_id": "wait-abc", "action": "reply", "text": "hi"},
        )
        assert missing.status_code == 404


async def test_sse_and_reload_projections_render_and_mask_human_wait() -> None:
    secret = "Secret confidential skill sentence that must never leak verbatim."
    reader = ReaderView(
        mask=lambda text: text.replace(secret, MASK_PLACEHOLDER),
        index=ProtectedTextIndex.empty(),
    )
    expires = datetime.datetime(2026, 12, 28, 4, 0, tzinfo=datetime.UTC)

    wait_event = RunEvent(
        sequence=5,
        event_type="human_wait",
        payload={
            "wait_id": "w-1",
            "wait_kind": "ask_user",
            "prompt": {
                "question": f"Confirm {secret}",
                "options": ["Yes", "No"],
                "allow_free_text": True,
            },
            "expires_at": expires.isoformat(),
        },
        created_at=NOW,
    )
    frame = await browser_frame(wait_event, reader=reader)
    assert "event: human_wait\n" in frame
    data_line = next(line for line in frame.splitlines() if line.startswith("data: "))
    parsed = json.loads(data_line.removeprefix("data: "))
    assert parsed["type"] == "human_wait"
    assert parsed["wait_id"] == "w-1"
    assert parsed["wait_kind"] == "ask_user"
    assert parsed["prompt"]["options"] == ["Yes", "No"]
    assert secret not in parsed["prompt"]["question"]
    assert MASK_PLACEHOLDER in parsed["prompt"]["question"]

    resolved_event = RunEvent(
        sequence=6,
        event_type="human_wait_resolved",
        payload={"wait_id": "w-1", "wait_kind": "ask_user", "action": "reply"},
        created_at=NOW,
    )
    resolved_frame = await browser_frame(resolved_event, reader=reader)
    assert "event: human_wait_resolved\n" in resolved_frame
    resolved_data = json.loads(
        next(
            line for line in resolved_frame.splitlines() if line.startswith("data: ")
        ).removeprefix("data: ")
    )
    assert resolved_data == {
        "type": "human_wait_resolved",
        "wait_id": "w-1",
        "wait_kind": "ask_user",
        "action": "reply",
    }

    # Reload projection on ConversationTurn and ConversationHistory restores human_wait
    waiting_turn = linked_turn(
        run=replace(
            answer_run(status="queued"),
            phase="waiting_for_human",
            human_wait=HumanWaitView(
                wait_id="w-1",
                wait_kind="ask_user",
                prompt={"question": f"Confirm {secret}", "options": ["Yes"]},
                expires_at=expires,
            ),
        )
    )
    projected_turn = project_conversation_turn(waiting_turn, reader=reader)
    assert projected_turn.human_wait is not None
    assert projected_turn.human_wait.wait_id == "w-1"
    assert secret not in projected_turn.human_wait.prompt["question"]

    history = project_conversation_history(
        ConversationHistoryPage(
            conversation=ConversationHead(
                principal_id="owner",
                conversation_id="conv-1",
                content_revision=1,
                title="Test",
                created_at=NOW,
                updated_at=NOW,
                agent_session_id="sess-1",
                agent_lane_id="main",
                goal_phase="active",
                goal_objective=f"Track {secret}",
            ),
            turns=(waiting_turn,),
            next_cursor=None,
            fetched_rows=1,
        ),
        reader=reader,
    )
    assert history.human_wait is not None
    assert history.human_wait.wait_id == "w-1"
    assert history.conversation.goal_phase == "active"
    assert history.conversation.goal_objective is not None
    assert secret not in history.conversation.goal_objective


# ---------------------------------------------------------------------------
# 4. ConversationSummary goal_phase & goal_objective
# ---------------------------------------------------------------------------


def test_conversation_summary_projects_goal_phase_and_masks_objective() -> None:
    secret = "Protected proprietary methodology line that must stay masked."
    reader = ReaderView(
        mask=lambda text: text.replace(secret, MASK_PLACEHOLDER),
        index=ProtectedTextIndex.empty(),
    )

    summary = ConversationSummary(
        conversation_id="conv-goal",
        title="Portfolio review",
        created_at=NOW,
        updated_at=NOW,
        goal_phase="blocked",
        goal_objective=f"Complete {secret}",
    )
    projected = project_conversation_summary(summary, reader=reader)
    assert projected.goal_phase == "blocked"
    assert projected.goal_objective is not None
    assert secret not in projected.goal_objective
    assert MASK_PLACEHOLDER in projected.goal_objective

    # PG row unpacking handles both active goal arrays and NULL goal_summary.
    row_with_goal = _row_dict(
        {
            "conversation_id": "conv-goal",
            "title": "Portfolio review",
            "created_at": NOW,
            "updated_at": NOW,
            "forked_from_conversation_id": None,
            "forked_from_title": None,
            "schedule_id": None,
            "schedule_name": None,
            "_goal_summary": ["active", "Ship weekly digest"],
        }
    )
    assert row_with_goal["goal_phase"] == "active"
    assert row_with_goal["goal_objective"] == "Ship weekly digest"

    row_without_goal = _row_dict(
        {
            "conversation_id": "conv-plain",
            "title": "Plain",
            "created_at": NOW,
            "updated_at": NOW,
            "forked_from_conversation_id": None,
            "forked_from_title": None,
            "schedule_id": None,
            "schedule_name": None,
            "_goal_summary": None,
        }
    )
    assert row_without_goal["goal_phase"] is None
    assert row_without_goal["goal_objective"] is None


# ---------------------------------------------------------------------------
# 5. Mid-run Steer waking parent waiting on children & Owner Child-Cancel
# ---------------------------------------------------------------------------


async def test_steer_wakes_parent_subagent_wait_and_owner_child_cancel_cancels_live_task() -> None:
    store = FakeRunStore()
    coordinator = RunCoordinator(
        store=AsyncMock(),
        executors={"answer": AsyncMock()},
        query_worker_concurrency=1,
        corpus_mutation_worker_concurrency=1,
    )
    run_record = replace(store._run, started_at=NOW)
    claimed = ClaimedRun(
        run=run_record,
        execution=RunExecutionContext(
            owner_id=ANSWER_OWNER,
            run_id=run_record.run_id,
            worker_id="w-1",
            lease_owner="w-1",
            fencing_epoch=1,
        ),
    )
    session = RunSession(
        store=AsyncMock(),
        claimed=claimed,
        broker=coordinator._broker,
        writes=DurableWrites(),
    )
    host = SubagentHost()
    session.register_wake_callback(host.notify_parent)
    session.register_child_cancel_callback(host.cancel_local_task)
    coordinator._sessions[store._run.run_id] = session

    # Start a long-running child task registered in SubagentHost._tasks
    child_cancelled = asyncio.Event()

    async def slow_child() -> None:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            child_cancelled.set()
            raise

    child_task = asyncio.create_task(slow_child())
    host.tasks["child-1"] = cast(Any, child_task)

    # Parent is parked in host.wait_for_activity() waiting on running child.
    waiter = asyncio.create_task(host.wait_for_activity())
    await asyncio.sleep(0)
    assert not waiter.done()

    control = AnswerControl(store=store, coordinator=coordinator)
    receipt = await control.steer(
        owner_id=ANSWER_OWNER,
        run_id=store._run.run_id,
        instruction="Change focus right now",
    )
    assert receipt is not None
    # Parent wait wakes immediately without waiting for slow_child!
    await asyncio.wait_for(waiter, timeout=1.0)

    # Owner child-cancel signals and cancels the live in-process child asyncio.Task immediately!
    store.cancel_child_session_by_owner = AsyncMock(  # type: ignore[method-assign]
        return_value={"outcome": "cancellation_requested", "status": "cancelling"}
    )
    cancel_receipt = await control.child(
        owner_id=ANSWER_OWNER,
        run_id=store._run.run_id,
        child_session_id="child-1",
        action="cancel",
        idempotency_key="cancel-key-1",
    )
    assert cancel_receipt is not None
    assert cancel_receipt.outcome == "cancellation_requested"
    await asyncio.wait_for(child_cancelled.wait(), timeout=1.0)
    await asyncio.gather(child_task, return_exceptions=True)


# ---------------------------------------------------------------------------
# 6. Regression tests: pre-emit notice order, correction cancel, clock-skew wait,
#    live browser takeover hand_back coordination, and goal_objective ReaderView masking
# ---------------------------------------------------------------------------


async def test_human_response_hand_back_releases_active_in_process_live_browser_takeover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /human-response with action='hand_back' releases an active Live Browser seat cleanly."""
    from dlightrag.application.access.principal import owner_id_from_user
    from tests.unit.test_web_live_browser import FakeSession

    anon_owner = owner_id_from_user(None)
    monkeypatch.setattr("tests.support.answer_service.ANSWER_OWNER", anon_owner)
    store = FakeRunStore()
    store._run = replace(
        store._run,
        submitted_by=anon_owner,
        access_scope=RunAccessScope(kind="owner", scope_id=anon_owner),
        status="running",
        phase="working",
    )
    coordinator = MagicMock()
    control = AnswerControl(store=store, coordinator=coordinator)

    config = DlightragConfig()
    application = application_double(config)
    application.answers.control = control
    application.web_conversations.turn_for_run = AsyncMock(
        return_value=linked_turn(
            run=replace(answer_run(status="running"), run_id=store._run.run_id)
        )
    )
    live_session = FakeSession()
    await live_session.take_control()
    assert live_session.control == "human"
    application.live_browser.open = AsyncMock(return_value=live_session)

    app = create_app()
    app.state.application = application
    run_id = store._run.run_id

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post(
            f"/web/api/answer/{run_id}/human-response",
            json={"wait_id": "browser-takeover:123", "action": "hand_back"},
        )
    assert res.status_code == 200
    assert res.json() == {
        "status": "resumed",
        "run_id": run_id,
        "wait_id": "browser-takeover:123",
    }
    assert live_session.control == "agent"


async def test_rename_conversation_and_accepted_answer_mask_goal_objective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both PATCH /conversations/{id} and accepted_answer pass ReaderView to mask goal_objective."""
    from types import SimpleNamespace

    from dlightrag.adapters.http.browser.routes import chat as chat_routes
    from dlightrag.adapters.http.browser.routes import conversations as conv_routes
    from dlightrag.application.web_conversations.service import WebAnswerSubmission

    secret = "Top secret protected skill phrase for ADR 0046 masking check."
    reader = ReaderView(
        mask=lambda text: text.replace(secret, MASK_PLACEHOLDER),
        index=ProtectedTextIndex.empty(),
    )
    monkeypatch.setattr(conv_routes, "request_reader", AsyncMock(return_value=reader))
    monkeypatch.setattr(chat_routes, "request_reader", AsyncMock(return_value=reader))
    summary = ConversationSummary(
        conversation_id="00000000-0000-7000-8000-000000000010",
        title="Renamed",
        created_at=NOW,
        updated_at=NOW,
        goal_phase="active",
        goal_objective=f"Execute {secret}",
    )

    config = DlightragConfig()
    application = application_double(config)
    application.web_conversations.rename = AsyncMock(return_value=summary)
    application.web_conversations.run_external_sources = AsyncMock(return_value={})
    app = create_app()
    app.state.application = application

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.patch(
            "/web/api/conversations/00000000-0000-7000-8000-000000000010",
            json={"title": "Renamed"},
        )
    assert res.status_code == 200
    body = res.json()
    assert body["goal_phase"] == "active"
    assert secret not in body["goal_objective"]
    assert MASK_PLACEHOLDER in body["goal_objective"]

    fake_request = SimpleNamespace(
        app=app,
        state=SimpleNamespace(user_context=None),
    )
    submission = WebAnswerSubmission(
        conversation=summary,
        turn_id="turn-1",
        turn_number=1,
        submission_id="sub-1",
        created_at=NOW,
        run=answer_run(status="queued"),
    )
    projected = await chat_routes.accepted_answer(cast(Any, fake_request), submission)
    assert projected.conversation.goal_objective is not None
    assert secret not in projected.conversation.goal_objective
    assert MASK_PLACEHOLDER in projected.conversation.goal_objective


async def test_driver_notice_pre_emit_correction_cancel_and_clock_skew_expiry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Driver emits wait_started BEFORE SSE human_wait, cancels correction waits, and absorbs clock skew."""
    from types import SimpleNamespace

    from dlightrag.application.answer.execution.driver import AgentRunDriver, RunContext
    from dlightrag.engine.agent.run.effects import FetchedResourceBuffer
    from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
    from dlightrag.engine.runtime.errors import RunExecutionError

    order: list[str] = []
    now_ref = [datetime.datetime(2026, 12, 27, 4, 0, tzinfo=datetime.UTC)]
    repo = MemoryAgentSessionRepository[Any]()
    ask = ask_user_tool()
    plan = AgentRunPlan.from_tools([ask], model_role="query", context_policy_revision="rev")

    emitted_events: list[tuple[str, Mapping[str, Any]]] = []

    async def fake_emit_tool_event(event_type: str, payload: Mapping[str, Any]) -> None:
        order.append(f"sse:{event_type}")
        emitted_events.append((event_type, payload))

    async def on_started(kind: str) -> None:
        order.append(f"notice_started:{kind}")

    resolved_ids: list[str] = []

    async def on_resolved(wait_id: str) -> None:
        order.append("notice_resolved")
        resolved_ids.append(wait_id)

    sid = SessionId.new()
    canonical = await repo.load(sid)
    session = SimpleNamespace(
        owner_id="owner",
        run_id="run-wait-1",
        worker_id="w1",
        fencing_epoch=1,
        cancel_requested=False,
        execution=SimpleNamespace(fencing_epoch=1, workspace_store=None),
        enter_phase=AsyncMock(),
        emit_tool_event=fake_emit_tool_event,
        check_cancelled=AsyncMock(),
    )
    ctx = RunContext(
        session=cast(Any, session),
        request=cast(
            Any,
            SimpleNamespace(
                query="start",
                agent_run_plan=plan,
                context_policy_revision="rev",
                continuation_kind=None,
            ),
        ),
        plan=plan,
        bindings=cast(Any, SimpleNamespace(chat=lambda _role: object())),
        run=cast(
            Any,
            SimpleNamespace(
                orchestrator=SimpleNamespace(
                    subagent_host=None,
                    bind_recall=lambda **_kw: None,
                    set_initial_memory=lambda _t: None,
                    restore_delivery_record=lambda *_a, **_kw: None,
                    restore_runtime_snapshot=lambda *_a, **_kw: None,
                ),
                history=None,
                query_images=None,
                registry=None,
            ),
        ),
        repository=repo,
        session_id=sid,
        lane_id=LaneId.main(),
        canonical_snapshot=canonical,
        attachments=cast(Any, SimpleNamespace(snapshots={}, admissions={})),
        lineage=None,
        store=cast(Any, SimpleNamespace()),
        blob_store=cast(Any, SimpleNamespace()),
        telemetry=NOOP_TELEMETRY,
        memory=None,
        may_recall=False,
    )
    driver = AgentRunDriver(
        ctx,
        agent_browser=None,
        fetched_buffer=FetchedResourceBuffer(),
        on_human_wait_started=on_started,
        on_human_wait_resolved=on_resolved,
        now=lambda: now_ref[0],
    )

    # 1) Pre-emit ordering: notice_started MUST run strictly before sse:human_wait.
    effects = _ScriptedEffects(
        turns=[
            AssistantTurn(
                text="",
                tool_calls=(
                    ToolCall(id="call-ask-1", name=ASK_USER_TOOL, arguments={"question": "Pick?"}),
                ),
                stop_reason="tool_use",
            ),
            AssistantTurn(text="Continued after expiry.", tool_calls=(), stop_reason="stop"),
        ],
        tools={ask.name: ask},
        clock=now_ref,
    )
    from dlightrag.engine.agent.run.execution.operations import run_tool_event_sink

    base_sink = run_tool_event_sink(cast(Any, session), on_human_wait_resolved=on_resolved)

    async def sink(event: AgentSessionEvent) -> None:
        if event.kind == "human_wait_started":
            await on_started("ask_user")
        await base_sink(event)

    runtime = AgentSessionRuntime[Any](
        repository=repo,
        effects=effects,
        tools=[ask],
        fencing_epoch=1,
        holder="run-wait-1",
        event_sink=sink,
        clock=lambda: now_ref[0],
    )
    driver._runtime = runtime
    driver._prepared = cast(
        Any, SimpleNamespace(context=SimpleNamespace(run_context_block=lambda: ""))
    )

    # 2) Clock-skew grace wait: expires_at is only 0.05s in the future -> driver sleeps locally
    # and settles expiry instead of returning HumanWaitPause!
    async def advancing_sleep(delay: float) -> None:
        now_ref[0] = now_ref[0] + datetime.timedelta(seconds=delay)

    monkeypatch.setattr(asyncio, "sleep", advancing_sleep)
    monkeypatch.setattr("dlightrag.agent_modules.human_wait.tools.DEFAULT_ASK_USER_TTL_SECONDS", 1)
    # Build a 1-second ask_user tool so expires_at - now == 1s <= 5s grace window.
    short_ask = ask_user_tool()
    effects._tools[short_ask.name] = short_ask

    controls = cast(Any, SimpleNamespace(poll=AsyncMock(return_value=())))
    paused = await driver._take_operations_to_their_end(controls)
    assert paused is None
    assert order.index("notice_started:ask_user") < order.index("sse:human_wait")
    assert "notice_resolved" in order

    # 3) Publication correction: if model calls ask_user during driver.correct(), the operation
    # is cancelled & closed cleanly (no unpaired tool_calls left behind!) before raising.
    effects._turns.append(
        AssistantTurn(
            text="",
            tool_calls=(
                ToolCall(id="call-corr-ask", name=ASK_USER_TOOL, arguments={"question": "Fix?"}),
            ),
            stop_reason="tool_use",
        )
    )
    # Use normal long TTL so correction suspends into WaitingForHuman instead of expiring locally.
    monkeypatch.setattr(
        "dlightrag.agent_modules.human_wait.tools.DEFAULT_ASK_USER_TTL_SECONDS", 86_400
    )
    effects._tools[ASK_USER_TOOL] = ask_user_tool()

    with pytest.raises(RunExecutionError, match="cannot suspend for human input"):
        await driver.correct("Fix publication formatting")

    snap = await repo.load(sid)
    corr_results = [
        e
        for e in snap.entries
        if isinstance(e, ToolResultMessageEntry) and e.result.call_id == "call-corr-ask"
    ]
    assert len(corr_results) == 1
    assert corr_results[0].result.outcome == "interrupted"
    assert len(resolved_ids) >= 2
