# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Durable asynchronous Child Agent lifecycle tests."""

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import AsyncMock, MagicMock

import pytest

from dlightrag.application.answer.context import ContextAssembler
from dlightrag.engine.agent.run.children.persistence import InMemoryChildStore
from dlightrag.engine.agent.run.children.runner import run_child_session
from dlightrag.engine.agent.run.children.subagents import (
    AskParentInput,
    ChildContextSnapshot,
    ChildControlInput,
    ChildOutcome,
    ChildRequest,
    SpawnAgentInput,
    SubagentHost,
    child_guidance_tools,
    child_session_id,
)
from dlightrag.engine.agent.run.composer import child_forbidden_tools
from dlightrag.engine.agent.run.contract import EvidenceBacking
from dlightrag.engine.agent.run.effects import FetchedResourceBuffer, _with_admitted_evidence
from dlightrag.engine.agent.run.orchestrator import RunOrchestrator
from dlightrag.engine.agent.run.resources.models import ResourceInput
from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
from dlightrag.engine.agent.run.wrappers import ledger_backed
from dlightrag.engine.agent.session.fold import PriorTurns, WorkingContextProjection
from dlightrag.engine.agent.session.ids import EntryId, IntentId, OperationId, SessionId
from dlightrag.engine.agent.session.memory import MemoryAgentSessionRepository
from dlightrag.engine.agent.tools.contracts import ToolResult
from dlightrag.engine.ai.messages import AssistantTurn
from dlightrag.engine.ai.scheduler import ModelScheduler, model_call_scope
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.evidence.citations.finalization import finalize_answer
from dlightrag.engine.evidence.ledger import ChildMerge, EvidenceDelta, EvidenceLedger
from dlightrag.engine.public_http import PublicHttpFetch
from dlightrag.engine.runtime.coordinator import LeaseLostError, RunCancellationObserved
from tests.support.dns import public_dns
from tests.support.evidence import add_rows
from tests.support.in_memory_session_repository import NoHostUpdate
from tests.support.modules import (
    ACCEPTED,
    PORTLESS_MODULES,
    composed_tools,
    corpus_hosts,
    registry_of,
    run_services,
    subagent_declarations_of,
    subagent_tools_of,
)
from tests.support.resources import call, tools
from tests.support.tool_helpers import tool_runtime
from tests.support.tool_shapes import EVERYTHING
from tests.unit.conftest import answer_model_profile


def _spawn_input(objective: str) -> SpawnAgentInput:
    return SpawnAgentInput(children=(ChildRequest(objective=objective),))


def _context_snapshot(parent_id: SessionId | None = None) -> ChildContextSnapshot:
    return ChildContextSnapshot.from_values(
        parent_session_id=parent_id or SessionId.new(),
        parent_entry_id=EntryId.new(),
        depth=0,
        messages=[{"role": "user", "content": "parent question"}],
    )


async def _retrieve(_query: str) -> object:
    raise RuntimeError("unused")


def _durable_dispatch(
    _child_id: SessionId,
    _request: ChildRequest,
    _snapshot: ChildContextSnapshot,
) -> dict[str, Any]:
    return {
        "plan": {"schema_version": 2, "tools": []},
        "budget": {"provider_attempt_limit": 2},
        "host_state": {"dispatch_version": 3},
    }


def test_child_identity_uses_durable_intent_not_provider_call_id() -> None:
    run_id = SessionId.new().value
    parent_id = SessionId.new()
    first = child_session_id(
        run_id=run_id,
        parent_session_id=parent_id,
        parent_intent_id=IntentId.new(),
    )
    second = child_session_id(
        run_id=run_id,
        parent_session_id=parent_id,
        parent_intent_id=IntentId.new(),
    )
    assert first != second


async def test_ask_parent_persists_correlates_and_waits_without_provider_polling() -> None:
    parent_id = SessionId.new()
    child_id = SessionId.new().value
    operation_id = SessionId.new().value
    stored: dict[str, Any] = {}

    async def load_child(**_kwargs: Any) -> dict[str, Any]:
        return {"operation_id": operation_id, "fencing_epoch": 7}

    async def create(**kwargs: Any) -> dict[str, Any]:
        stored.update(kwargs)
        return {
            **kwargs,
            "status": "pending",
            "expires_at": datetime.now(UTC) + timedelta(seconds=30),
        }

    async def wait(**_kwargs: Any) -> dict[str, Any]:
        return {**stored, "status": "replied", "reply": "Prioritize the official report."}

    async def expire(**_kwargs: Any) -> bool:
        raise AssertionError("a prompt reply must not expire")

    host = SubagentHost(
        parent_session_id=parent_id,
        owner_id="owner",
        run_id=SessionId.new().value,
        store=InMemoryChildStore(
            on_load_child=load_child,
            on_create_guidance=create,
            on_wait_guidance=wait,
            on_load_guidance=lambda **_kwargs: wait(),
            on_expire_guidance=expire,
        ),
    )
    tool = child_guidance_tools(host=host)[0]
    result = await tool.execute(
        AskParentInput(question="Which source?"),
        tool_runtime(tool_name="ask_parent", execution_scope=child_id),
    )

    assert "Prioritize the official report" in result.text_content
    assert stored["child_session_id"] == child_id
    assert stored["child_operation_id"] == operation_id
    assert stored["parent_session_id"] == parent_id.value
    assert stored["child_fencing_epoch"] == 7


async def test_ask_parent_expiry_race_with_reply_does_not_treat_false_as_lease_loss() -> None:
    parent_id = SessionId.new()
    child_id = SessionId.new().value
    operation_id = SessionId.new().value
    expired_at = datetime.now(UTC) - timedelta(seconds=1)

    async def load_child(**_kwargs: Any) -> dict[str, Any]:
        return {"operation_id": operation_id, "fencing_epoch": 3}

    async def create(**kwargs: Any) -> dict[str, Any]:
        return {
            **kwargs,
            "status": "pending",
            "expires_at": expired_at,
        }

    async def expire(**_kwargs: Any) -> bool:
        return False

    async def load_guidance(**_kwargs: Any) -> dict[str, Any]:
        return {
            "status": "replied",
            "reply": "Use the report.",
            "reply_origin": "user",
            "expires_at": expired_at,
        }

    host = SubagentHost(
        parent_session_id=parent_id,
        owner_id="owner",
        run_id=SessionId.new().value,
        store=InMemoryChildStore(
            on_load_child=load_child,
            on_create_guidance=create,
            on_wait_guidance=AsyncMock(side_effect=AssertionError("reply race must not wait")),
            on_load_guidance=load_guidance,
            on_expire_guidance=expire,
        ),
    )
    result = await child_guidance_tools(host=host)[0].execute(
        AskParentInput(question="Which source?"),
        tool_runtime(tool_name="ask_parent", execution_scope=child_id),
    )

    assert "Use the report" in result.text_content
    assert result.is_error is False


async def test_ask_parent_expiry_false_while_pending_is_lease_loss() -> None:
    parent_id = SessionId.new()
    child_id = SessionId.new().value
    operation_id = SessionId.new().value
    expired_at = datetime.now(UTC) - timedelta(seconds=1)

    async def load_child(**_kwargs: Any) -> dict[str, Any]:
        return {"operation_id": operation_id, "fencing_epoch": 3}

    async def create(**kwargs: Any) -> dict[str, Any]:
        return {**kwargs, "status": "pending", "expires_at": expired_at}

    async def expire(**_kwargs: Any) -> bool:
        return False

    async def load_guidance(**kwargs: Any) -> dict[str, Any]:
        return {
            "request_id": kwargs["request_id"],
            "status": "pending",
            "expires_at": expired_at,
        }

    host = SubagentHost(
        parent_session_id=parent_id,
        owner_id="owner",
        run_id=SessionId.new().value,
        store=InMemoryChildStore(
            on_load_child=load_child,
            on_create_guidance=create,
            on_wait_guidance=AsyncMock(side_effect=AssertionError("lost fence must not wait")),
            on_load_guidance=load_guidance,
            on_expire_guidance=expire,
        ),
    )
    with pytest.raises(LeaseLostError):
        await child_guidance_tools(host=host)[0].execute(
            AskParentInput(question="Which source?"),
            tool_runtime(tool_name="ask_parent", execution_scope=child_id),
        )


async def test_ask_parent_wait_does_not_hold_model_scheduler_active() -> None:
    scheduler = ModelScheduler(max_concurrency=1)
    waiting = asyncio.Event()
    release = asyncio.Event()
    parent_id = SessionId.new()
    child_id = SessionId.new().value
    operation_id = SessionId.new().value

    async def load_child(**_kwargs: Any) -> dict[str, Any]:
        return {"operation_id": operation_id, "fencing_epoch": 1}

    async def create(**kwargs: Any) -> dict[str, Any]:
        return {
            **kwargs,
            "status": "pending",
            "expires_at": datetime.now(UTC) + timedelta(seconds=30),
        }

    async def wait(**_kwargs: Any) -> dict[str, Any]:
        waiting.set()
        await release.wait()
        return {
            "status": "replied",
            "reply": "ok",
            "reply_origin": "parent",
            "expires_at": datetime.now(UTC) + timedelta(seconds=30),
        }

    host = SubagentHost(
        parent_session_id=parent_id,
        owner_id="owner",
        run_id=SessionId.new().value,
        store=InMemoryChildStore(
            on_load_child=load_child,
            on_create_guidance=create,
            on_wait_guidance=wait,
            on_load_guidance=wait,
            on_expire_guidance=AsyncMock(side_effect=AssertionError("wait path must not expire")),
        ),
    )

    async def _ask() -> Any:
        return await child_guidance_tools(host=host)[0].execute(
            AskParentInput(question="Which source?"),
            tool_runtime(tool_name="ask_parent", execution_scope=child_id),
        )

    asked = asyncio.create_task(_ask())
    await waiting.wait()
    assert scheduler._active == 0

    other_ran = asyncio.Event()

    async def other() -> str:
        other_ran.set()
        return "ok"

    with model_call_scope("other-run"):
        assert await asyncio.wait_for(scheduler.run(other), timeout=1) == "ok"
    assert other_ran.is_set()
    release.set()
    result = await asked
    assert "ok" in result.text_content


async def test_has_running_children_ignores_sparse_precreate_rows() -> None:
    parent_id = SessionId.new()
    sparse = {
        "child_session_id": SessionId.new().value,
        "status": "running",
        "context_snapshot": {},
        "parent_call_id": "sparse",
        "objective": "not yet reconstructible",
        "context": "isolated",
        "model_role": "query",
    }
    full = {
        "child_session_id": SessionId.new().value,
        "status": "running",
        "parent_call_id": "full",
        "objective": "inspect",
        "context": "isolated",
        "model_role": "query",
        "context_snapshot": {
            "parent_session_id": parent_id.value,
            "parent_entry_id": EntryId.new().value,
            "depth": 0,
            "messages": [],
        },
    }

    async def list_sparse(**_kwargs: Any) -> tuple[dict[str, Any], ...]:
        return (sparse,)

    async def list_mixed(**_kwargs: Any) -> tuple[dict[str, Any], ...]:
        return (sparse, full)

    sparse_host = SubagentHost(
        parent_session_id=parent_id,
        owner_id="owner",
        run_id=SessionId.new().value,
        store=InMemoryChildStore(on_list_children=list_sparse),
    )
    mixed_host = SubagentHost(
        parent_session_id=parent_id,
        owner_id="owner",
        run_id=SessionId.new().value,
        store=InMemoryChildStore(on_list_children=list_mixed),
    )

    assert await sparse_host.has_running_children() is False
    assert await mixed_host.has_running_children() is True


@pytest.mark.parametrize("asker", ["the waited child", "a sibling"])
async def test_wait_subagent_wakes_on_pending_question_without_settling(asker: str) -> None:
    parent_id = SessionId.new()
    request_id = SessionId.new().value
    parked = asyncio.Event()
    asked = asyncio.Event()
    known_child: dict[str, str] = {}

    async def run_child(
        restored_id: SessionId,
        _request: ChildRequest,
        _call_id: str,
        _snapshot: ChildContextSnapshot,
    ) -> ChildOutcome:
        parked.set()
        await asyncio.Event().wait()
        return ChildOutcome(
            status="succeeded", summary="unused", child_session_id=restored_id.value
        )

    async def list_guidance(**_kwargs: Any) -> tuple[dict[str, Any], ...]:
        child_id = known_child.get("id") if asker == "the waited child" else "a-sibling-session"
        if not asked.is_set() or child_id is None:
            return ()
        return (
            {
                "request_id": request_id,
                "child_session_id": child_id,
                "question": "Which source?",
            },
        )

    host = SubagentHost(
        parent_session_id=parent_id,
        run_id=SessionId.new().value,
        owner_id="owner",
        store=InMemoryChildStore(on_list_guidance=list_guidance),
        prepare_dispatch=_durable_dispatch,
        run_child=run_child,
        context_snapshot=_context_snapshot(parent_id),
    )
    tools = {tool.name: tool for tool in subagent_tools_of(host)}
    spawned = await tools["spawn_agent"].execute(
        _spawn_input("investigate"),
        tool_runtime(call_id="wait-wake", tool_name="spawn_agent"),
    )
    assert spawned.details is not None
    spawned_id = str(spawned.details["children"][0]["child_session_id"])
    known_child["id"] = spawned_id
    await parked.wait()

    async def wait_for_child() -> Any:
        return await tools["wait_subagent"].execute(
            ChildControlInput(child_session_id=spawned_id),
            tool_runtime(tool_name="wait_subagent"),
        )

    waiter = asyncio.create_task(wait_for_child())
    await asyncio.sleep(0.01)
    assert not waiter.done()
    asked.set()
    host.notify_parent()
    waited = await asyncio.wait_for(waiter, timeout=2)

    assert "running" in waited.text_content.lower()
    assert request_id in waited.text_content
    assert "Which source?" in waited.text_content
    assert not host.tasks[spawned_id].done()
    await host.stop(cancel=False)


async def test_message_subagent_cannot_reauthorize_cancelled_children() -> None:
    captured: dict[str, Any] = {}

    async def continue_child(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"outcome": "reauthorization_required"}

    child_id = SessionId.new().value
    host = SubagentHost(
        parent_session_id=SessionId.new(),
        run_id=SessionId.new().value,
        owner_id="owner",
        store=InMemoryChildStore(
            children={child_id: {"child_session_id": child_id, "status": "cancelled"}},
            on_continue_child=continue_child,
        ),
    )
    tool = next(item for item in subagent_tools_of(host) if item.name == "message_subagent")
    result = await tool.execute(
        tool.input_model(child_session_id=child_id, content="retry cancelled work"),
        tool_runtime(tool_name="message_subagent"),
    )

    assert captured["reauthorize_user_cancelled"] is False
    assert captured["origin"] == "parent"
    assert "reauthorization_required" in result.text_content


async def test_message_subagent_routes_running_to_steer_and_settled_to_continue() -> None:
    calls: list[str] = []

    async def steer_child(**_kwargs: Any) -> dict[str, Any]:
        calls.append("steer")
        if len(calls) == 1:
            return {"outcome": "queued", "control_sequence": 1}
        return {"outcome": "terminal_child"}

    async def continue_child(**_kwargs: Any) -> dict[str, Any]:
        calls.append("continue")
        return {"outcome": "accepted", "operation_id": "op-2"}

    host = SubagentHost(
        parent_session_id=SessionId.new(),
        run_id=SessionId.new().value,
        owner_id="owner",
        store=InMemoryChildStore(
            children={"child-1": {"child_session_id": "child-1", "status": "running"}},
            on_steer_child=steer_child,
            on_continue_child=continue_child,
        ),
    )
    tool = next(item for item in subagent_tools_of(host) if item.name == "message_subagent")
    first = await tool.execute(
        tool.input_model(child_session_id="child-1", content="focus on 10-K"),
        tool_runtime(tool_name="message_subagent"),
    )
    second = await tool.execute(
        tool.input_model(child_session_id="child-1", content="follow up on patents"),
        tool_runtime(tool_name="message_subagent"),
    )

    assert calls == ["steer", "steer", "continue"]
    assert '"outcome":"queued"' in first.text_content
    assert '"outcome":"accepted"' in second.text_content


def test_subagent_cancel_is_never_replayed_without_durable_reconciliation() -> None:
    tools = {tool.name: tool for tool in subagent_tools_of(SubagentHost())}
    assert tools["cancel_subagent"].replay_policy == "never"


def test_child_outcome_durable_payload_round_trips_evidence_state() -> None:
    evidence_state = _child_evidence_state("finding")
    outcome = ChildOutcome(
        status="succeeded",
        summary="finding",
        handles=("[1] report.pdf",),
        usage={"input_tokens": 8},
        child_session_id="child-1",
        evidence_state=evidence_state,
    )

    assert ChildOutcome.from_durable_payload(outcome.durable_payload()) == outcome
    invalid = outcome.durable_payload()
    invalid["evidence_state"] = []
    with pytest.raises(ValueError, match="evidence state"):
        ChildOutcome.from_durable_payload(invalid)


async def test_notification_identity_tracks_child_operation_not_only_session() -> None:
    parent_id = SessionId.new()
    child_id = SessionId.new().value
    parent_intent_id = IntentId.new().value
    evidence_state = _child_evidence_state("finding", chunk_id="e1")
    operation = {"id": "operation-1"}

    async def list_children(**_kwargs: Any) -> tuple[dict[str, Any], ...]:
        outcome = ChildOutcome(
            status="succeeded",
            summary=operation["id"],
            child_session_id=child_id,
            operation_id=operation["id"],
            evidence_state=evidence_state,
            usage={"input_tokens": 3},
        )
        return (
            {
                "child_session_id": child_id,
                "parent_call_id": "call",
                "parent_intent_id": parent_intent_id,
                "status": "succeeded",
                "host_state": {"terminal_outcome": outcome.durable_payload()},
            },
        )

    host = SubagentHost(
        parent_session_id=parent_id,
        run_id=SessionId.new().value,
        owner_id="owner",
        store=InMemoryChildStore(on_list_children=list_children),
    )
    ledger = _parent_ledger(host)
    seen: set[str] = set()
    first = await host.completed_dispatch_notifications(seen=seen)
    seen.add(first[0][0])
    replay = await host.completed_dispatch_notifications(seen=seen)
    operation["id"] = "operation-2"
    continued = await host.completed_dispatch_notifications(seen=seen)

    assert first and not replay and continued
    assert first[0][0] != continued[0][0]
    assert len(ledger.passages) == 1


async def test_a_result_the_parent_has_read_is_not_sent_to_it_again() -> None:
    parent_id = SessionId.new()
    parent_intent_id = IntentId.new().value
    rows = {
        name: {
            "child_session_id": name,
            "parent_call_id": "call",
            "parent_intent_id": parent_intent_id,
            "status": "succeeded",
            "host_state": {
                "terminal_outcome": ChildOutcome(
                    status="succeeded", summary=f"{name} found it", child_session_id=name
                ).durable_payload()
            },
        }
        for name in ("child-a", "child-b")
    }

    async def list_children(**_kwargs: Any) -> tuple[dict[str, Any], ...]:
        return tuple(rows.values())

    async def load_child(*, child_session_id: str, **_kwargs: Any) -> dict[str, Any]:
        return rows[child_session_id]

    host = SubagentHost(
        parent_session_id=parent_id,
        run_id=SessionId.new().value,
        owner_id="owner",
        store=InMemoryChildStore(on_list_children=list_children, on_load_child=load_child),
    )
    wait_tool = subagent_tools_of(host)[1]

    async def pending() -> str:
        notifications = await host.completed_dispatch_notifications(seen=set())
        return " ".join(content for _key, content in notifications)

    # Both settled and unread: the parent that ends its turn is sent both.
    before = await pending()
    assert "child-a found it" in before and "child-b found it" in before

    # Reading one result does not send it again; the unread one still arrives.
    await wait_tool.execute(
        ChildControlInput(child_session_id="child-a"), tool_runtime(tool_name="wait_subagent")
    )
    after_one = await pending()
    assert "child-a found it" not in after_one and "child-b found it" in after_one

    await wait_tool.execute(
        ChildControlInput(child_session_id="child-b"), tool_runtime(tool_name="wait_subagent")
    )
    assert await pending() == ""


async def test_a_notified_result_is_not_sent_again_when_a_sibling_continues() -> None:
    parent_intent_id = IntentId.new().value
    operations = {"child-a": "a-1", "child-b": "b-1", "child-c": "c-1"}

    def row(name: str) -> dict[str, Any]:
        return {
            "child_session_id": name,
            "parent_call_id": "call",
            "parent_intent_id": parent_intent_id,
            "status": "succeeded",
            "host_state": {
                "terminal_outcome": ChildOutcome(
                    status="succeeded",
                    summary=f"{name} found it",
                    child_session_id=name,
                    operation_id=operations[name],
                ).durable_payload()
            },
        }

    async def list_children(**_kwargs: Any) -> tuple[dict[str, Any], ...]:
        return tuple(row(name) for name in operations)

    async def load_child(*, child_session_id: str, **_kwargs: Any) -> dict[str, Any]:
        return row(child_session_id)

    host = SubagentHost(
        parent_session_id=SessionId.new(),
        run_id=SessionId.new().value,
        owner_id="owner",
        store=InMemoryChildStore(on_list_children=list_children, on_load_child=load_child),
    )
    wait_tool = subagent_tools_of(host)[1]
    seen: set[str] = set()

    ((notification_id, content),) = await host.completed_dispatch_notifications(seen=seen)
    assert all(f"{name} found it" in content for name in operations)
    # A notification the parent has not taken is still owed to it.
    assert await host.completed_dispatch_notifications(seen=set()) == ((notification_id, content),)

    # The parent takes it, continues one child and reads that child's new result.
    seen.add(notification_id)
    host.note_notification_accepted(notification_id)
    operations["child-a"] = "a-2"
    await wait_tool.execute(
        ChildControlInput(child_session_id="child-a"), tool_runtime(tool_name="wait_subagent")
    )

    assert await host.completed_dispatch_notifications(seen=seen) == ()


class _Roster:
    """The durable roster a Host persists to, settles through and reads back."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}

    async def persist(self, **kwargs: Any) -> bool:
        self.rows[kwargs["child_session_id"]] = {
            "child_session_id": kwargs["child_session_id"],
            "parent_call_id": kwargs["parent_call_id"],
            "parent_intent_id": kwargs["parent_intent_id"],
            "status": "running",
            "objective": kwargs["objective"],
            "context": kwargs["context_mode"],
            "model_role": kwargs["model_role"],
            "tools": kwargs["tools"],
            "context_snapshot": kwargs["context_snapshot"],
            "host_state": dict(kwargs["host_state"]),
        }
        return True

    async def finish_child(self, **kwargs: Any) -> bool:
        row = self.rows[kwargs["child_session_id"]]
        row["status"] = kwargs["status"]
        row["host_state"]["terminal_outcome"] = kwargs["outcome"]
        return True

    async def list_children(self, **_kwargs: Any) -> tuple[dict[str, Any], ...]:
        return tuple(self.rows.values())

    async def load_child(self, *, child_session_id: str, **_kwargs: Any) -> dict[str, Any] | None:
        return self.rows.get(child_session_id)


class _Fleet:
    """A parent's Host over a roster, with children that settle when the test releases them."""

    def __init__(self, *names: str, merge_evidence: Any = None) -> None:
        self.names = names
        self.release = {name: asyncio.Event() for name in names}
        self.evidence_state = {
            "contexts": {
                "chunks": [{"chunk_id": "c1", "content": "finding"}],
                "entities": [],
                "relationships": [],
            }
        }
        self.ids: dict[str, str] = {}
        self.parent_id = SessionId.new()
        self.run_id = SessionId.new().value
        self.roster = _Roster()
        self.merge_evidence = merge_evidence
        self._start()

    def _start(self) -> None:
        self.host = SubagentHost(
            parent_session_id=self.parent_id,
            run_id=self.run_id,
            owner_id="owner",
            store=InMemoryChildStore(
                on_persist=self.roster.persist,
                on_finish_child=self.roster.finish_child,
                on_list_children=self.roster.list_children,
                on_load_child=self.roster.load_child,
            ),
            prepare_dispatch=_durable_dispatch,
            run_child=self._run_child,
            context_snapshot=_context_snapshot(self.parent_id),
            merge_evidence=self.merge_evidence,
        )
        self.tools = {tool.name: tool for tool in subagent_tools_of(self.host)}

    async def restart(self) -> None:
        """A new process over the same roster, its running children rebuilt from their rows."""
        await self.host.stop(cancel=False)
        self._start()
        await self.host.restore_pending()

    async def _run_child(
        self,
        child_id: SessionId,
        request: ChildRequest,
        _call_id: str,
        _snapshot: ChildContextSnapshot,
    ) -> ChildOutcome:
        await self.release[request.objective].wait()
        return ChildOutcome(
            status="succeeded",
            summary=f"{request.objective} found it",
            child_session_id=child_id.value,
            evidence_state=self.evidence_state,
        )

    async def spawn(self, wake: Literal["all", "each"] = "all") -> None:
        spawned = await self.tools["spawn_agent"].execute(
            SpawnAgentInput(
                children=tuple(ChildRequest(objective=name) for name in self.names), wake=wake
            ),
            tool_runtime(call_id="split", tool_name="spawn_agent"),
        )
        assert spawned.details is not None
        self.ids = {
            name: child["child_session_id"]
            for name, child in zip(self.names, spawned.details["children"], strict=True)
        }

    async def settle(self, name: str) -> None:
        self.release[name].set()
        await self.host.tasks[self.ids[name]]

    async def call(self, tool: str, name: str) -> Any:
        return await self.tools[tool].execute(
            ChildControlInput(child_session_id=self.ids[name]), tool_runtime(tool_name=tool)
        )


def _reported(result: Any) -> list[tuple[str, str]]:
    """The (child id, status) pairs a tool result reports, in order."""
    return [(child["child_session_id"], child["status"]) for child in result.details["children"]]


async def test_wait_hands_over_what_a_sibling_settled_once_and_then_blocks_again() -> None:
    merge_evidence = MagicMock(return_value=ChildMerge(EvidenceDelta(), ("[1] finding",), {}))
    fleet = _Fleet("main", "early", "late", merge_evidence=merge_evidence)
    await fleet.spawn()
    main, early, late = (fleet.ids[name] for name in fleet.names)

    # A sibling settled while the parent was not waiting: the wait returns at once, with
    # the waited child's state first and the sibling's result after it.
    await fleet.settle("early")
    first = await asyncio.wait_for(fleet.call("wait_subagent", "main"), timeout=2)
    assert _reported(first) == [(main, "running"), (early, "succeeded")]
    assert "early found it" in first.text_content and "[1] finding" in first.text_content
    merge_evidence.assert_any_call(fleet.evidence_state, early, "split")

    # The result came with that wait, so the next one blocks: the wake the settled sibling
    # left behind brings nothing new.
    second = asyncio.create_task(fleet.call("wait_subagent", "main"))
    await asyncio.sleep(0.01)
    assert not second.done()

    # A sibling that settles meanwhile wakes it, and only that sibling comes with it.
    await fleet.settle("late")
    woken = await asyncio.wait_for(second, timeout=2)
    assert _reported(woken) == [(main, "running"), (late, "succeeded")]
    assert "early found it" not in woken.text_content

    third = asyncio.create_task(fleet.call("wait_subagent", "main"))
    await asyncio.sleep(0.01)
    assert not third.done()

    # The parent ends its turn once the waited child settles: nothing it was handed is
    # sent again, and a result it asks for is still its to read.
    await fleet.settle("main")
    final = await asyncio.wait_for(third, timeout=2)
    assert _reported(final) == [(main, "succeeded")]
    assert await fleet.host.completed_dispatch_notifications(seen=set()) == ()
    explicit = await fleet.call("wait_subagent", "early")
    assert "early found it" in explicit.text_content


async def test_wait_hands_over_a_sibling_that_settled_with_the_waited_child() -> None:
    fleet = _Fleet("main", "other")
    await fleet.spawn()
    main, other = fleet.ids["main"], fleet.ids["other"]

    waiter = asyncio.create_task(fleet.call("wait_subagent", "main"))
    await asyncio.sleep(0.01)
    fleet.release["other"].set()
    fleet.release["main"].set()
    waited = await asyncio.wait_for(waiter, timeout=2)

    # What the wait took from the roster reaches the parent in the same result, so the
    # evidence it merged never arrives without the result it belongs to, and nothing is
    # left to send when the parent ends its turn.
    assert _reported(waited) == [(main, "succeeded"), (other, "succeeded")]
    assert await fleet.host.completed_dispatch_notifications(seen=set()) == ()


async def test_all_resumes_the_parent_once_every_child_has_settled() -> None:
    fleet = _Fleet("first", "second")
    await fleet.spawn()

    await fleet.settle("first")
    assert await fleet.host.completed_dispatch_notifications(seen=set()) == ()

    await fleet.settle("second")
    ((_notification_id, content),) = await fleet.host.completed_dispatch_notifications(seen=set())
    assert "first found it" in content and "second found it" in content


async def test_each_resumes_the_parent_as_children_settle_and_never_twice() -> None:
    fleet = _Fleet("first", "second", "third")
    await fleet.spawn(wake="each")
    second, third = fleet.ids["second"], fleet.ids["third"]
    seen: set[str] = set()

    async def resumption() -> str | None:
        """What the Run resumes the parent with next, taken as its park loop takes it."""
        notifications = await fleet.host.completed_dispatch_notifications(seen=seen)
        if not notifications:
            return None
        notification_id, content = notifications[0]
        seen.add(notification_id)
        fleet.host.note_notification_accepted(notification_id)
        return content

    assert await resumption() is None

    # A child settles while two run: the parent is resumed with it and told who still runs.
    await fleet.settle("first")
    content = await resumption()
    assert content is not None
    assert "first found it" in content and f"Still running: {second}, {third}." in content
    assert await resumption() is None

    # The next one comes alone, with what is left running.
    await fleet.settle("second")
    content = await resumption()
    assert content is not None
    assert "second found it" in content and "first found it" not in content
    assert f"Still running: {third}." in content

    # The last one comes alone and leaves nothing running.
    await fleet.settle("third")
    content = await resumption()
    assert content is not None
    assert "third found it" in content and "second found it" not in content
    assert "Still running" not in content
    assert await resumption() is None


async def test_a_restarted_host_does_not_take_an_accepted_each_notification_again() -> None:
    fleet = _Fleet("first", "second")
    await fleet.spawn(wake="each")
    seen: set[str] = set()

    await fleet.settle("first")
    ((first_id, _content),) = await fleet.host.completed_dispatch_notifications(seen=seen)
    seen.add(first_id)
    fleet.host.note_notification_accepted(first_id)

    # The accepted keys are the Session's; what the parent had read is the process's.
    await fleet.restart()
    assert await fleet.host.completed_dispatch_notifications(seen=seen) == ()

    await fleet.settle("second")
    ((second_id, content),) = await fleet.host.completed_dispatch_notifications(seen=seen)
    assert second_id != first_id and "second found it" in content


def test_parent_tools_include_spawn_and_child_omits_it() -> None:
    run = run_services(hosts=corpus_hosts(_retrieve), subagent_host=SubagentHost())
    parent = composed_tools(run)
    child = composed_tools(run, child=True)
    controls = {
        "wait_subagent",
        "read_subagent",
        "cancel_subagent",
        "message_subagent",
        "reply_subagent",
    }
    assert {"spawn_agent", *controls} <= {tool.name for tool in parent}
    assert {"search_knowledge_base", "read_corpus_passage", "ask_parent"} == {
        tool.name for tool in child
    }
    assert not ({"spawn_agent"} | controls) & {tool.name for tool in child}


async def test_spawn_many_runs_children_in_parallel() -> None:
    started = 0
    both_started = asyncio.Event()

    async def run_child(
        child_id: SessionId,
        request: ChildRequest,
        _call_id: str,
        _snapshot: ChildContextSnapshot,
    ) -> ChildOutcome:
        nonlocal started
        started += 1
        if started == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=1)
        return ChildOutcome(
            status="succeeded",
            summary=request.objective,
            child_session_id=child_id.value,
        )

    parent_id = SessionId.new()
    host = SubagentHost(
        parent_session_id=parent_id,
        run_id=SessionId.new().value,
        run_child=run_child,
        context_snapshot=_context_snapshot(parent_id),
    )
    result = await subagent_tools_of(host)[0].execute(
        SpawnAgentInput(
            children=(
                ChildRequest(objective="one"),
                ChildRequest(objective="two"),
            )
        ),
        tool_runtime(call_id="parallel", tool_name="spawn_agent"),
    )

    assert result.details is not None
    child_ids = [item["child_session_id"] for item in result.details["children"]]
    outcomes = await asyncio.gather(*(host.tasks[child_id] for child_id in child_ids))
    assert [outcome.summary for outcome in outcomes] == ["one", "two"]
    await host.stop(cancel=False)


@pytest.mark.parametrize(
    ("wake", "host_state"),
    [("all", {"dispatch_version": 3}), ("each", {"dispatch_version": 3, "wake": "each"})],
)
async def test_async_spawn_persists_full_envelope_before_returning_handles(
    wake: Literal["all", "each"], host_state: dict[str, Any]
) -> None:
    release = asyncio.Event()
    persisted: list[dict[str, Any]] = []
    backing = InMemoryChildStore()

    async def persist(**kwargs: Any) -> bool:
        persisted.append(kwargs)
        await backing.persist_child(**kwargs)
        return True

    async def run_child(
        child_id: SessionId,
        _request: ChildRequest,
        _call_id: str,
        _snapshot: ChildContextSnapshot,
    ) -> ChildOutcome:
        await release.wait()
        return ChildOutcome(
            status="succeeded",
            summary="late result",
            child_session_id=child_id.value,
            operation_id="operation-1",
        )

    parent_id = SessionId.new()
    host = SubagentHost(
        parent_session_id=parent_id,
        run_id=SessionId.new().value,
        owner_id="owner",
        store=InMemoryChildStore(
            children=backing.children,
            on_persist=persist,
        ),
        prepare_dispatch=_durable_dispatch,
        run_child=run_child,
        context_snapshot=_context_snapshot(parent_id),
    )
    spawn = subagent_tools_of(host)[0]
    result = await spawn.execute(
        SpawnAgentInput(
            children=(ChildRequest(objective="investigate"), ChildRequest(objective="compare")),
            wake=wake,
        ),
        tool_runtime(call_id="async-call", tool_name="spawn_agent"),
    )

    assert result.details is not None
    child_id = result.details["children"][0]["child_session_id"]
    assert result.details["children"][0]["status"] == "running"
    assert child_id in host.tasks and not host.tasks[child_id].done()
    assert persisted[0]["parent_intent_id"]
    assert persisted[0]["context_snapshot"]["parent_entry_id"]
    assert persisted[0]["objective"] == "investigate"
    assert persisted[0]["plan"] == {"schema_version": 2, "tools": []}
    assert persisted[0]["budget"] == {"provider_attempt_limit": 2}
    # The choice is stored with every child, beside what the dispatch already kept, and
    # the default adds nothing.
    assert [call["host_state"] for call in persisted] == [host_state, host_state]

    release.set()
    wait_tool = next(tool for tool in subagent_tools_of(host) if tool.name == "wait_subagent")
    waited = await wait_tool.execute(
        ChildControlInput(child_session_id=child_id),
        tool_runtime(tool_name="wait_subagent"),
    )
    assert "late result" in waited.text_content
    await host.stop(cancel=False)


async def test_async_restore_reconstructs_a_pending_child_from_durable_envelope() -> None:
    parent_id = SessionId.new()
    child_id = SessionId.new()
    snapshot = _context_snapshot(parent_id)
    row: dict[str, Any] = {
        "child_session_id": child_id.value,
        "parent_session_id": parent_id.value,
        "parent_call_id": "call-restart",
        "parent_intent_id": IntentId.new().value,
        "status": "running",
        "objective": "resume",
        "context": "isolated",
        "model_role": "query",
        "tools": None,
        "context_snapshot": snapshot.canonical_payload(),
    }

    async def list_children(**_kwargs: Any) -> tuple[dict[str, Any], ...]:
        return (row,)

    async def run_child(
        restored_id: SessionId,
        request: ChildRequest,
        call_id: str,
        restored_snapshot: ChildContextSnapshot,
    ) -> ChildOutcome:
        assert restored_id == child_id
        assert request.objective == "resume"
        assert call_id == "call-restart"
        assert restored_snapshot == snapshot
        row["status"] = "succeeded"
        return ChildOutcome(
            status="succeeded",
            summary="recovered",
            child_session_id=restored_id.value,
            operation_id="operation-recovered",
        )

    host = SubagentHost(
        parent_session_id=parent_id,
        run_id=SessionId.new().value,
        owner_id="owner",
        store=InMemoryChildStore(
            on_list_children=list_children,
            on_load_child=AsyncMock(return_value=None),
            on_finish_child=AsyncMock(return_value=True),
        ),
        run_child=run_child,
    )

    await host.restore_pending()
    await host.wait_for_activity()

    assert host.outcomes[child_id.value].summary == "recovered"
    await host.stop(cancel=False)


async def test_async_child_exception_terminalizes_without_failing_sibling() -> None:
    finished: dict[str, str] = {}

    async def run_child(
        child_id: SessionId,
        request: ChildRequest,
        _call_id: str,
        _snapshot: ChildContextSnapshot,
    ) -> ChildOutcome:
        if request.objective == "fails":
            raise RuntimeError("provider exploded")
        return ChildOutcome(
            status="succeeded",
            summary="sibling survived",
            child_session_id=child_id.value,
            operation_id=f"operation-{request.objective}",
        )

    async def finish_child(**kwargs: Any) -> bool:
        finished[kwargs["child_session_id"]] = kwargs["status"]
        return True

    parent_id = SessionId.new()
    host = SubagentHost(
        parent_session_id=parent_id,
        run_id=SessionId.new().value,
        owner_id="owner",
        store=InMemoryChildStore(
            on_persist=AsyncMock(return_value=True),
            on_finish_child=finish_child,
        ),
        prepare_dispatch=_durable_dispatch,
        run_child=run_child,
        context_snapshot=_context_snapshot(parent_id),
    )
    result = await subagent_tools_of(host)[0].execute(
        SpawnAgentInput(
            children=(ChildRequest(objective="fails"), ChildRequest(objective="survives"))
        ),
        tool_runtime(call_id="siblings", tool_name="spawn_agent"),
    )
    assert result.details is not None
    child_ids = [item["child_session_id"] for item in result.details["children"]]
    await asyncio.gather(*(host.tasks[child_id] for child_id in child_ids))

    assert sorted(finished.values()) == ["failed", "succeeded"]
    assert any(outcome.summary == "sibling survived" for outcome in host.outcomes.values())
    await host.stop(cancel=False)


async def test_process_detach_does_not_terminalize_child_as_cancelled() -> None:
    started = asyncio.Event()

    async def run_child(
        child_id: SessionId,
        _request: ChildRequest,
        _call_id: str,
        _snapshot: ChildContextSnapshot,
    ) -> ChildOutcome:
        started.set()
        await asyncio.Event().wait()
        return ChildOutcome(status="succeeded", summary="unused", child_session_id=child_id.value)

    finish = AsyncMock(return_value=True)
    parent_id = SessionId.new()
    host = SubagentHost(
        parent_session_id=parent_id,
        run_id=SessionId.new().value,
        store=InMemoryChildStore(
            on_persist=AsyncMock(return_value=True),
            on_finish_child=finish,
        ),
        prepare_dispatch=_durable_dispatch,
        run_child=run_child,
        context_snapshot=_context_snapshot(parent_id),
    )
    await subagent_tools_of(host)[0].execute(
        _spawn_input("survive restart"),
        tool_runtime(call_id="detach", tool_name="spawn_agent"),
    )
    await started.wait()

    await host.stop(cancel=False)

    finish.assert_not_awaited()


def test_child_contracts_keep_what_recovery_compares() -> None:
    tools = {tool.name: tool for tool in subagent_tools_of(SubagentHost())}

    assert set(tools) == {
        "spawn_agent",
        "wait_subagent",
        "cancel_subagent",
        "message_subagent",
        "reply_subagent",
        "read_subagent",
    }
    # A recovery compares replay policy, read-only, contract version and schema digest,
    # not a tool's wording.
    assert all(tool.contract_version == 5 for tool in tools.values())
    assert tools["spawn_agent"].input_schema_digest == (
        "e732c7b963ba78aeede7951e544eb6d6128990d64e7f57f8b2483a60d93ef5b8"
    )


def test_child_request_validates_optional_max_turns_bounds() -> None:
    from dlightrag.engine.agent.run.children.subagents import (
        MAX_CHILD_MAX_TURNS,
        ChildRequest,
    )

    assert ChildRequest(objective="default budget").max_turns is None
    assert ChildRequest(objective="bounded", max_turns=8).max_turns == 8
    with pytest.raises(ValueError):
        ChildRequest(objective="zero", max_turns=0)
    with pytest.raises(ValueError):
        ChildRequest(objective="excessive", max_turns=MAX_CHILD_MAX_TURNS + 1)


def test_child_request_title_round_trips_through_dispatch_host_state() -> None:
    from dlightrag.engine.agent.run.children.subagents import (
        ChildRequest,
        _dispatch_from_row,
        _with_dispatch_state,
    )

    parent_id = SessionId.new()
    child_id = SessionId.new()
    envelope = _with_dispatch_state(
        {"host_state": {"existing": True}},
        wake="all",
        max_turns=None,
        title="  Patent & LOE Audit  ",
    )
    assert envelope["host_state"] == {"existing": True, "title": "Patent & LOE Audit"}

    host = SubagentHost(parent_session_id=parent_id, run_id=SessionId.new().value)
    restored = _dispatch_from_row(
        host,
        {
            "child_session_id": child_id.value,
            "parent_call_id": "call-1",
            "objective": "You are a research sub-session...",
            "context": "isolated",
            "model_role": "query",
            "tools": None,
            "host_state": envelope["host_state"],
            "context_snapshot": {
                "parent_session_id": parent_id.value,
                "parent_entry_id": EntryId.new().value,
                "depth": 0,
                "messages": [],
                "attachment_occurrences": [],
                "evidence_state": {},
            },
        },
    )
    assert restored is not None
    _, request, _, _ = restored
    assert request == ChildRequest(
        title="Patent & LOE Audit",
        objective="You are a research sub-session...",
    )


def test_spawn_agent_names_the_authority_a_child_never_holds(tmp_path: Path) -> None:
    forbidden = child_forbidden_tools(registry_of(EVERYTHING, tmp_path))
    declarations = subagent_declarations_of()
    description = declarations[0].description
    controls = {declaration.name for declaration in declarations}

    # The table is the rule; the description says it in words, and the two must agree.
    assert forbidden - controls
    for name in forbidden - controls:
        assert name in description


async def test_spawn_checks_parent_cancellation_before_starting_children() -> None:
    cancelled = AsyncMock(side_effect=RunCancellationObserved)
    runner = AsyncMock()
    host = SubagentHost(
        parent_session_id=SessionId.new(),
        run_id=SessionId.new().value,
        check_cancelled=cancelled,
        run_child=runner,
    )

    with pytest.raises(asyncio.CancelledError):
        await subagent_tools_of(host)[0].execute(
            _spawn_input("must not start"), tool_runtime(tool_name="spawn_agent")
        )

    cancelled.assert_awaited()
    runner.assert_not_awaited()


async def test_spawn_propagates_parent_cancel_and_finishes_persisted_child() -> None:
    finish = AsyncMock()

    async def run_child(
        _child_id: SessionId,
        _request: ChildRequest,
        _call_id: str,
        _snapshot: ChildContextSnapshot,
    ) -> ChildOutcome:
        raise RunCancellationObserved

    parent_id = SessionId.new()
    host = SubagentHost(
        parent_session_id=parent_id,
        run_id=SessionId.new().value,
        store=InMemoryChildStore(
            on_persist=AsyncMock(),
            on_finish_child=finish,
        ),
        prepare_dispatch=_durable_dispatch,
        run_child=run_child,
        context_snapshot=_context_snapshot(parent_id),
    )
    result = await subagent_tools_of(host)[0].execute(
        _spawn_input("cancel in flight"), tool_runtime(tool_name="spawn_agent")
    )
    assert result.details is not None
    child_id = result.details["children"][0]["child_session_id"]

    with pytest.raises(asyncio.CancelledError):
        await host.tasks[child_id]

    assert finish.await_args is not None
    assert finish.await_args.kwargs["status"] == "cancelled"


async def test_cancel_tool_joins_a_known_in_process_child() -> None:
    started = asyncio.Event()

    async def sleeper() -> ChildOutcome:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    task = asyncio.create_task(sleeper())
    await started.wait()
    host = SubagentHost(tasks={"child-1": task})

    cancel_tool = next(tool for tool in subagent_tools_of(host) if tool.name == "cancel_subagent")
    result = await cancel_tool.execute(
        ChildControlInput(child_session_id="child-1"),
        tool_runtime(tool_name="cancel_subagent"),
    )

    assert task.cancelled()
    assert "[cancelled]" in result.text_content
    assert host.outcomes["child-1"].status == "cancelled"


async def test_terminal_persisted_spawn_replay_never_reenters_child_execution() -> None:
    persist = AsyncMock()
    finish = AsyncMock()
    run_child = AsyncMock()
    evidence_state = _child_evidence_state("persisted finding")

    async def load_child(**kwargs: Any) -> dict[str, Any]:
        child_id = kwargs["child_session_id"]
        return {
            "status": "succeeded",
            "summary": "Persisted child finding.",
            "parent_call_id": "call-1",
            "host_state": {
                "terminal_outcome": {
                    "status": "succeeded",
                    "summary": "Persisted child finding.",
                    "handles": ["[1] report.pdf"],
                    "usage": {"input_tokens": 8},
                    "child_session_id": child_id,
                    "evidence_state": evidence_state,
                }
            },
        }

    parent_id = SessionId.new()
    host = SubagentHost(
        parent_session_id=parent_id,
        run_id=str(SessionId.new().value),
        owner_id="owner",
        store=InMemoryChildStore(
            on_load_child=load_child,
            on_persist=persist,
            on_finish_child=finish,
        ),
        prepare_dispatch=_durable_dispatch,
        run_child=run_child,
        context_snapshot=_context_snapshot(parent_id),
    )
    ledger = _parent_ledger(host)
    spawn, _status, wait = subagent_tools_of(host)[:3]
    runtime = tool_runtime(call_id="call-1", tool_name="spawn_agent")
    waits: list[Any] = []
    for _ in range(2):
        spawned = await spawn.execute(_spawn_input("what happened?"), runtime)
        assert spawned.details is not None
        child_id = spawned.details["children"][0]["child_session_id"]
        assert (await host.tasks[child_id]).summary == "Persisted child finding."
        waits.append(
            await wait.execute(
                ChildControlInput(child_session_id=child_id),
                tool_runtime(tool_name="wait_subagent"),
            )
        )

    handles: list[list[str]] = []
    for waited in waits:
        assert "Persisted child finding." in waited.text_content
        assert waited.details is not None
        assert waited.details["inclusive_usage"] == {"input_tokens": 8}
        handles.append(waited.details["children"][0]["evidence_handles"])
    # Adoption is idempotent: the replayed finding enters the parent ledger once,
    # labelled with the call that dispatched it, and both reads cite it identically.
    (row,) = ledger.passages
    assert row.provenance.child is not None
    assert row.provenance.child.parent_call_id == "call-1"
    assert handles[0] == handles[1] == ledger.citation_handles()
    run_child.assert_not_awaited()
    finish.assert_not_awaited()


@pytest.mark.parametrize("path", ["notification", "wait", "cancel"])
async def test_every_adoption_path_labels_child_evidence_with_the_dispatching_call(
    path: str,
) -> None:
    parent_id = SessionId.new()
    child_id = child_session_id(
        run_id="run", parent_session_id=parent_id, parent_intent_id=IntentId.new()
    ).value
    evidence_state = _child_evidence_state("finding")
    outcome = ChildOutcome(
        status="succeeded",
        summary="Child finding.",
        child_session_id=child_id,
        evidence_state=evidence_state,
    )
    row = {
        "child_session_id": child_id,
        "parent_call_id": "call-dispatch",
        "parent_intent_id": "intent-1",
        "status": "succeeded",
        "host_state": {"terminal_outcome": outcome.durable_payload()},
    }
    merge_evidence = MagicMock(return_value=ChildMerge(EvidenceDelta(), ("[1] finding",), {}))

    async def load_child(**_kwargs: Any) -> dict[str, Any]:
        return row

    async def list_children(**_kwargs: Any) -> tuple[dict[str, Any], ...]:
        return (row,)

    host = SubagentHost(
        parent_session_id=parent_id,
        run_id="run",
        owner_id="owner",
        store=InMemoryChildStore(on_load_child=load_child, on_list_children=list_children),
        merge_evidence=merge_evidence,
    )
    if path == "notification":
        assert await host.completed_dispatch_notifications(seen=set())
    else:
        tool = {"wait": 1, "cancel": 2}[path]
        await subagent_tools_of(host)[tool].execute(
            ChildControlInput(child_session_id=child_id),
            tool_runtime(call_id="call-control", tool_name=f"{path}_subagent"),
        )

    merge_evidence.assert_called_once_with(evidence_state, child_id, "call-dispatch")


def _source_row(name: str, chunk: str, content: str = "finding") -> dict[str, Any]:
    uri = f"file:///alpha/{name}"
    return {
        "chunk_id": chunk,
        "reference_id": name,
        "file_path": name,
        "content": content,
        "_workspace": "alpha",
        "metadata": {"source_uri": uri, "source_download_locator": uri},
    }


async def _claim(
    child: EvidenceLedger, report: str, own: list[dict[str, Any]]
) -> tuple[ToolResult, EvidenceLedger]:
    """What a parent holding ``own`` is told when it claims a Child that read ``child``'s sources."""
    outcome = ChildOutcome(
        status="succeeded",
        summary=report,
        child_session_id="child-1",
        evidence_state=child.durable_state(),
    )
    row = {
        "child_session_id": "child-1",
        "parent_call_id": "call-dispatch",
        "status": "succeeded",
        "host_state": {"terminal_outcome": outcome.durable_payload()},
    }

    async def load_child(**_kwargs: Any) -> dict[str, Any]:
        return row

    host = SubagentHost(
        parent_session_id=SessionId.new(),
        run_id="run",
        owner_id="owner",
        store=InMemoryChildStore(on_load_child=load_child),
    )
    ledger = _parent_ledger(host)
    add_rows(ledger, own)
    claimed = await subagent_tools_of(host)[1].execute(
        ChildControlInput(child_session_id="child-1"), tool_runtime(tool_name="wait_subagent")
    )
    claimed = _with_admitted_evidence(
        claimed, evidence=ledger, budget_tokens=1_000_000, intent_key="claim"
    )
    return claimed, ledger


async def test_a_childs_sources_reach_its_parent_as_handles_in_the_result_that_claims_them() -> (
    None
):
    """The parent's context gets the report and one handle per source, never the sources' text."""
    sources = 20
    child = EvidenceLedger()
    add_rows(
        child,
        [
            _source_row(f"report-{n}.pdf", f"c{n}", f"SOURCE-BODY-{n} " + "finding " * 1_000)
            for n in range(sources)
        ],
    )
    claimed, ledger = await _claim(child, "The reports agree [1-1].", own=[])

    # The freeze every Tool result goes through renders nothing of the child's sources, and the
    # claiming result stays the size of its report and its handles however long the sources are.
    text = claimed.text_content
    assert text.startswith("Child child-1 [succeeded]: The reports agree [1-1].")
    assert [line for line in text.splitlines() if line.startswith("- merged [")] == [
        f"- merged [{n + 1}] report-{n}.pdf" for n in range(sources)
    ]
    assert "SOURCE-BODY" not in text
    assert len(text) < 2_000

    # A later, unrelated Tool result carries none of it, and its sources stay citable.
    later = _with_admitted_evidence(
        ToolResult.text("Wrote 12 bytes."),
        evidence=ledger,
        budget_tokens=1_000_000,
        intent_key="write",
    )
    assert later.text_content == "Wrote 12 bytes."
    cited = finalize_answer("Reports [3-1] and [20].", ledger.items).sources
    assert [source.cited_chunk_ids for source in cited] == [["c2"], ["c19"]]


async def test_a_childs_read_documents_reach_its_parent_with_a_handle_it_can_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What a child read with `read_resource` is named by the handle the parent reads it by."""

    async def fetch(url: str, **_kwargs: object) -> PublicHttpFetch:
        return PublicHttpFetch(b"North site: water at the inlet.", url, "text/plain", 200)

    monkeypatch.setattr("dlightrag.engine.agent.run.resources.registry.fetch_public_http", fetch)
    monkeypatch.setattr("dlightrag.engine.network_admission.socket.getaddrinfo", public_dns)
    async with ResourceRegistry() as registry:
        uploaded = registry.register(ResourceInput(filename="report-1.txt", content=b"Q1 up."))
        read, _ = tools(registry)
        child = EvidenceLedger()
        child_read = ledger_backed(read, child, EvidenceBacking("read"))
        await call(child_read, resource_id=uploaded)
        await call(child_read, url="https://example.com/north")

        claimed, _ = await _claim(child, "Both read [1-1][2-1].", own=[])

        lines = [
            line for line in claimed.text_content.splitlines() if line.startswith("- merged [")
        ]
        assert len(lines) == 2
        assert lines[0].startswith("- merged [1] report-1.txt [resource: res-")
        # The parent reads each source again by the handle on its line.
        handles = [line.rsplit("[resource: ", 1)[1].removesuffix("]") for line in lines]
        assert "Q1 up." in (await call(read, resource_id=handles[0])).text_content
        assert "water at the inlet" in (await call(read, resource_id=handles[1])).text_content


async def test_a_childs_report_is_read_under_its_parents_numbering_when_claimed() -> None:
    """Both ledgers number what they hold from 1, so a child's own `[1-1]` would name the
    parent's first source: the claimed report says what the child meant, or nothing."""
    child = EvidenceLedger()
    add_rows(child, [_source_row("a.pdf", "a1"), _source_row("b.pdf", "b1")])
    own = [_source_row("own.pdf", "own-1"), _source_row("own.pdf", "own-2")]
    report = "Up [1-1]. Done [2-1], per the survey [2]. Unsupported [1-2][9-1]."

    claimed, ledger = await _claim(child, report, own=own)

    text = claimed.text_content
    claimed_report = "Up [2-1]. Done [3-1], per the survey [3]. Unsupported."
    assert text.startswith(f"Child child-1 [succeeded]: {claimed_report}\n")
    cited = finalize_answer(claimed_report, ledger.items).sources
    assert [source.cited_chunk_ids for source in cited] == [["a1"], ["b1"]]
    # What the child's `[1-2]` would have cited, had it stayed as written: the parent's own passage.
    kept = finalize_answer("Unsupported [1-2].", ledger.items).sources
    assert [source.cited_chunk_ids for source in kept] == [["own-2"]]


async def test_wait_reports_child_outcome_and_usage() -> None:
    backing = InMemoryChildStore()
    persist = AsyncMock(side_effect=backing.persist_child)
    finish = AsyncMock(side_effect=backing.finish_child)

    async def run_child(
        child_id: SessionId,
        _request: ChildRequest,
        _call_id: str,
        _snapshot: ChildContextSnapshot,
    ) -> ChildOutcome:
        return ChildOutcome(
            status="succeeded",
            summary="Child summary.",
            handles=("[1] Page A [resource: res-a]",),
            usage={"input_tokens": 12, "output_tokens": 4},
            child_session_id=child_id.value,
        )

    parent_id = SessionId.new()
    host = SubagentHost(
        parent_session_id=parent_id,
        run_id=str(SessionId.new().value),
        owner_id="owner",
        store=InMemoryChildStore(
            children=backing.children,
            on_persist=persist,
            on_finish_child=finish,
        ),
        prepare_dispatch=_durable_dispatch,
        run_child=run_child,
        context_snapshot=_context_snapshot(parent_id),
    )
    spawn, _status, wait = subagent_tools_of(host)[:3]
    spawned = await spawn.execute(
        _spawn_input("summarize filings"),
        tool_runtime(call_id="call-9", tool_name="spawn_agent"),
    )
    assert spawned.details is not None
    child_id = spawned.details["children"][0]["child_session_id"]
    await host.tasks[child_id]
    result = await wait.execute(
        ChildControlInput(child_session_id=child_id), tool_runtime(tool_name="wait_subagent")
    )

    assert "Child summary." in result.text_content
    assert "[1] Page A [resource: res-a]" in result.text_content
    assert result.details is not None
    assert result.details["inclusive_usage"] == {"input_tokens": 12, "output_tokens": 4}
    assert result.details["children"][0]["status"] == "succeeded"
    persist.assert_awaited()
    assert finish.call_args is not None
    assert finish.call_args.kwargs["status"] == "succeeded"


async def test_wait_adopts_child_evidence_into_the_parent() -> None:
    adopted = MagicMock(return_value=ChildMerge(EvidenceDelta(), ("[2] child source",), {}))
    child_state = {
        "contexts": {
            "chunks": [{"chunk_id": "c1", "content": "finding"}],
            "entities": [],
            "relationships": [],
        }
    }

    async def run_child(
        child_id: SessionId,
        _request: ChildRequest,
        _call_id: str,
        _snapshot: ChildContextSnapshot,
    ) -> ChildOutcome:
        return ChildOutcome(
            status="succeeded",
            summary="Child summary.",
            child_session_id=child_id.value,
            evidence_state=child_state,
        )

    parent_id = SessionId.new()
    host = SubagentHost(
        parent_session_id=parent_id,
        run_id=str(SessionId.new().value),
        owner_id="owner",
        run_child=run_child,
        context_snapshot=_context_snapshot(parent_id),
        merge_evidence=adopted,
    )
    spawn, _status, wait = subagent_tools_of(host)[:3]
    spawned = await spawn.execute(
        _spawn_input("find source"),
        tool_runtime(call_id="call-adopt", tool_name="spawn_agent"),
    )
    assert spawned.details is not None
    child_id = spawned.details["children"][0]["child_session_id"]
    await host.tasks[child_id]
    result = await wait.execute(
        ChildControlInput(child_session_id=child_id), tool_runtime(tool_name="wait_subagent")
    )

    assert "[2] child source" in result.text_content
    adopted.assert_called_once_with(child_state, child_id, "call-adopt")


async def test_failed_child_is_recorded_failed() -> None:
    finish = AsyncMock()

    async def run_child(
        child_id: SessionId,
        _request: ChildRequest,
        _call_id: str,
        _snapshot: ChildContextSnapshot,
    ) -> ChildOutcome:
        return ChildOutcome(
            status="failed", summary="provider down", child_session_id=child_id.value
        )

    parent_id = SessionId.new()
    host = SubagentHost(
        parent_session_id=parent_id,
        run_id=str(SessionId.new().value),
        owner_id="owner",
        store=InMemoryChildStore(
            on_persist=AsyncMock(),
            on_finish_child=finish,
        ),
        prepare_dispatch=_durable_dispatch,
        run_child=run_child,
        context_snapshot=_context_snapshot(parent_id),
    )
    spawned = await subagent_tools_of(host)[0].execute(
        _spawn_input("x"),
        tool_runtime(call_id="call-err", tool_name="spawn_agent"),
    )
    assert spawned.details is not None
    child_id = spawned.details["children"][0]["child_session_id"]

    assert (await host.tasks[child_id]).status == "failed"
    assert finish.call_args is not None
    assert finish.call_args.kwargs["status"] == "failed"


async def test_a_child_that_cannot_be_prepared_leaves_none_of_its_siblings_persisted() -> None:
    persist = AsyncMock()
    parent_id = SessionId.new()

    def prepare(
        child_id: SessionId, request: ChildRequest, snapshot: ChildContextSnapshot
    ) -> dict[str, Any]:
        if request.objective == "second":
            raise ValueError("this child cannot be prepared")
        return _durable_dispatch(child_id, request, snapshot)

    host = SubagentHost(
        parent_session_id=parent_id,
        run_id=str(SessionId.new().value),
        owner_id="owner",
        store=InMemoryChildStore(on_persist=persist),
        prepare_dispatch=prepare,
        run_child=AsyncMock(),
        context_snapshot=_context_snapshot(parent_id),
    )
    spawn = subagent_tools_of(host)[0]

    with pytest.raises(ValueError, match="cannot be prepared"):
        await spawn.execute(
            SpawnAgentInput(
                children=(ChildRequest(objective="first"), ChildRequest(objective="second"))
            ),
            tool_runtime(call_id="call-two", tool_name="spawn_agent"),
        )

    persist.assert_not_awaited()
    assert host.tasks == {}


@dataclass
class _FakeSession:
    fencing_epoch = 1
    run_id: str
    owner_id: str = "owner"
    execution: Any = field(default_factory=lambda: SimpleNamespace(fencing_epoch=1))

    async def check_cancelled(self) -> None:
        return None

    async def enter_phase(self, _phase: str) -> None:
        return None

    async def emit_tool_event(self, _event_type: str, _payload: object) -> None:
        return None


def _child_orchestrator(
    model_func: Any,
    *,
    retrieve_func: Any = None,
    subagent_host: SubagentHost | None = None,
) -> RunOrchestrator:
    profile = answer_model_profile()

    async def retrieve(_query: str) -> Any:
        raise RuntimeError("child should not search in this test")

    return RunOrchestrator(
        modules=PORTLESS_MODULES,
        accepted=ACCEPTED,
        hosts=corpus_hosts(retrieve_func or retrieve),
        context_factory=ContextAssembler,
        model_func=model_func,
        telemetry=NOOP_TELEMETRY,
        model_profile=profile,
        subagent_host=SubagentHost() if subagent_host is None else subagent_host,
    )


def _child_evidence_state(text: str, *, chunk_id: str = "c1") -> dict[str, Any]:
    """The durable Evidence a Child that read one passage leaves behind."""
    child = EvidenceLedger()
    add_rows(child, [{"chunk_id": chunk_id, "content": text}])
    return child.durable_state()


def _parent_ledger(host: SubagentHost) -> EvidenceLedger:
    """The ledger of a parent Run whose orchestrator merges ``host``'s Child outcomes."""

    async def model(**_kwargs: object) -> AssistantTurn:
        raise AssertionError("the parent's model is not called")

    return _child_orchestrator(model, subagent_host=host).prepare_run("parent question").evidence


async def test_child_session_persists_and_replays_without_rerun() -> None:
    calls = {"n": 0}

    async def model(**_kwargs: object) -> AssistantTurn:
        calls["n"] += 1
        return AssistantTurn(
            text="Persisted child summary.",
            tool_calls=(),
            stop_reason="stop",
            usage_details={"input_tokens": 3, "output_tokens": 2},
        )

    orchestrator = _child_orchestrator(model)
    repository = MemoryAgentSessionRepository[NoHostUpdate]()
    parent_id = SessionId.new()
    child_id = SessionId.deterministic(run_id=str(parent_id.value), name="child:test:1")
    session = _FakeSession(run_id=str(parent_id.value))

    first = await run_child_session(
        telemetry=NOOP_TELEMETRY,
        orchestrator=orchestrator,
        repository=repository,  # type: ignore[arg-type]
        session=session,  # type: ignore[arg-type]
        fetched_buffer=FetchedResourceBuffer(),
        child_id=child_id,
        request=ChildRequest(objective="summarize filings"),
        parent_call_id="call-1",
        parent_session_id=parent_id,
        context_snapshot=_context_snapshot(parent_id),
        persist_child_runtime=AsyncMock(),
        claim_child=AsyncMock(return_value=1),
    )
    assert first.status == "succeeded"
    assert first.summary == "Persisted child summary."
    assert first.usage == {"input_tokens": 3, "output_tokens": 2}
    assert calls["n"] == 1
    snapshot = await repository.load(child_id)
    assert snapshot.commit_sequence >= 2
    assert [entry.entry_type for entry in snapshot.entries] == [
        "user_message",
        "assistant_message",
    ]
    assert any(record.ref.kind == "operation_state" for record in snapshot.registers)

    second = await run_child_session(
        telemetry=NOOP_TELEMETRY,
        orchestrator=orchestrator,
        repository=repository,  # type: ignore[arg-type]
        session=session,  # type: ignore[arg-type]
        fetched_buffer=FetchedResourceBuffer(),
        child_id=child_id,
        request=ChildRequest(objective="summarize filings"),
        parent_call_id="call-1",
        parent_session_id=parent_id,
        context_snapshot=_context_snapshot(parent_id),
        persist_child_runtime=AsyncMock(),
        claim_child=AsyncMock(return_value=1),
    )
    assert second.summary == first.summary
    assert second.usage == first.usage
    assert second.handles == first.handles
    assert second.status == first.status
    assert calls["n"] == 1


async def test_child_continuation_accepts_a_new_operation_in_the_same_session() -> None:
    calls = {"n": 0}

    async def model(**_kwargs: object) -> AssistantTurn:
        calls["n"] += 1
        return AssistantTurn(text=f"answer {calls['n']}", tool_calls=(), stop_reason="stop")

    orchestrator = _child_orchestrator(model)
    repository = MemoryAgentSessionRepository[NoHostUpdate]()
    parent_id = SessionId.new()
    child_id = SessionId.deterministic(run_id=parent_id.value, name="child:continuation")
    snapshot = _context_snapshot(parent_id)
    row: dict[str, Any] = {}

    async def persist(**kwargs: Any) -> bool:
        row.setdefault("plan", kwargs["plan"])
        return True

    async def load(**_kwargs: Any) -> dict[str, Any]:
        return dict(row)

    initial_key = f"child-session:{child_id.value}"
    row.update(
        operation_key=initial_key,
        operation_id=OperationId.deterministic(idempotency_key=initial_key).value,
    )
    first = await run_child_session(
        telemetry=NOOP_TELEMETRY,
        orchestrator=orchestrator,
        repository=repository,  # type: ignore[arg-type]
        session=_FakeSession(run_id=parent_id.value),  # type: ignore[arg-type]
        fetched_buffer=FetchedResourceBuffer(),
        child_id=child_id,
        request=ChildRequest(objective="initial objective"),
        parent_call_id="call-1",
        parent_session_id=parent_id,
        context_snapshot=snapshot,
        persist_child_runtime=persist,
        claim_child=AsyncMock(return_value=1),
        load_child=load,
    )

    continuation_key = "continuation-one"
    row.update(
        operation_key=continuation_key,
        operation_id=OperationId.deterministic(idempotency_key=continuation_key).value,
    )
    second = await run_child_session(
        telemetry=NOOP_TELEMETRY,
        orchestrator=orchestrator,
        repository=repository,  # type: ignore[arg-type]
        session=_FakeSession(run_id=parent_id.value),  # type: ignore[arg-type]
        fetched_buffer=FetchedResourceBuffer(),
        child_id=child_id,
        request=ChildRequest(objective="follow-up objective"),
        parent_call_id="call-1",
        parent_session_id=parent_id,
        context_snapshot=snapshot,
        persist_child_runtime=persist,
        claim_child=AsyncMock(return_value=1),
        load_child=load,
    )

    current = await repository.load(child_id)
    assert first.operation_id != second.operation_id
    assert second.operation_id == row["operation_id"]
    assert calls["n"] == 2
    assert [
        getattr(entry, "content", None)
        for entry in current.entries
        if entry.entry_type == "user_message"
    ] == ["initial objective", "follow-up objective"]
    assert row["plan"]


async def test_child_renews_its_lease_while_a_provider_call_is_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "dlightrag.engine.agent.run.children.runner._CHILD_LEASE_HEARTBEAT_SECONDS", 0.005
    )

    renewed = asyncio.Event()

    async def heartbeat(
        *, owner_id: str, run_id: str, child_session_id: str, child_fencing_epoch: int
    ) -> bool:
        renewed.set()
        return True

    async def model(**_kwargs: object) -> AssistantTurn:
        await asyncio.wait_for(renewed.wait(), 1)
        return AssistantTurn(text="renewed child", tool_calls=(), stop_reason="stop")

    parent_id = SessionId.new()
    child_id = SessionId.deterministic(run_id=str(parent_id.value), name="child:renew")
    renew_child = AsyncMock(side_effect=heartbeat)
    outcome = await run_child_session(
        telemetry=NOOP_TELEMETRY,
        orchestrator=_child_orchestrator(model),
        repository=MemoryAgentSessionRepository[NoHostUpdate](),  # type: ignore[arg-type]
        session=_FakeSession(run_id=str(parent_id.value)),  # type: ignore[arg-type]
        fetched_buffer=FetchedResourceBuffer(),
        child_id=child_id,
        request=ChildRequest(objective="wait for a slow provider"),
        parent_call_id="call-renew",
        parent_session_id=parent_id,
        context_snapshot=_context_snapshot(parent_id),
        persist_child_runtime=AsyncMock(),
        claim_child=AsyncMock(return_value=1),
        renew_child=renew_child,
    )

    assert outcome.status == "succeeded"
    assert renew_child.await_count >= 1
    assert renew_child.await_args is not None
    assert renew_child.await_args.kwargs == {
        "owner_id": "owner",
        "run_id": parent_id.value,
        "child_session_id": child_id.value,
        "child_fencing_epoch": 1,
    }


async def test_a_child_tool_settlement_promotes_the_parent_runs_notes() -> None:
    """A Child writes into the parent Run's working copy, so it promotes the same plane.

    ADR 0019 promotes at Tool settlement, and a Child's settlements are its own: without
    this, a note a Child writes reaches memory only if the parent happens to settle
    another Tool afterwards.
    """
    from dlightrag.engine.ai.messages import ToolCall

    class _Plane:
        def __init__(self) -> None:
            self.calls = 0

        async def reconcile(self) -> str | None:
            self.calls += 1
            return None

    calls = {"n": 0}

    async def model(**_kwargs: object) -> AssistantTurn:
        calls["n"] += 1
        if calls["n"] == 1:
            return AssistantTurn(
                text="",
                tool_calls=(
                    ToolCall(
                        id="search-notes",
                        name="search_knowledge_base",
                        arguments={"query": "anything"},
                    ),
                ),
                stop_reason="tool_use",
            )
        return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

    async def retrieve(_query: str) -> Any:
        return MagicMock(
            contexts={"chunks": [], "entities": [], "relationships": []},
            trace={},
        )

    plane = _Plane()
    parent_id = SessionId.new()
    child_id = SessionId.deterministic(run_id=str(parent_id.value), name="child:notes:1")
    outcome = await run_child_session(
        telemetry=NOOP_TELEMETRY,
        orchestrator=_child_orchestrator(model, retrieve_func=retrieve),
        repository=MemoryAgentSessionRepository[NoHostUpdate](),  # type: ignore[arg-type]
        session=_FakeSession(run_id=str(parent_id.value)),  # type: ignore[arg-type]
        fetched_buffer=FetchedResourceBuffer(),
        child_id=child_id,
        request=ChildRequest(objective="write a note"),
        parent_call_id="call-notes",
        parent_session_id=parent_id,
        context_snapshot=_context_snapshot(parent_id),
        persist_child_runtime=AsyncMock(),
        claim_child=AsyncMock(return_value=1),
        session_notes=plane,  # type: ignore[arg-type]
    )

    assert outcome.status == "succeeded"
    assert plane.calls == 1


@pytest.mark.parametrize(
    ("max_turns", "note"),
    [
        (1, "[Child stopped at its 1-turn ceiling; collected evidence handles remain attached.]"),
        (
            None,
            "[Child stopped for repeating the same calls; collected evidence handles remain attached.]",
        ),
    ],
)
async def test_a_childs_report_says_when_it_was_made_to_answer(
    max_turns: int | None, note: str
) -> None:
    from dlightrag.engine.ai.messages import ToolCall

    calls = 0

    async def model(**kwargs: Any) -> AssistantTurn:
        nonlocal calls
        calls += 1
        if kwargs.get("tool_choice") == "none":
            return AssistantTurn(text="what I found", tool_calls=(), stop_reason="stop")
        # The corpus is down, so the identical search fails and every retry is refused.
        search = ToolCall(f"search-{calls}", "search_knowledge_base", {"query": "anything"})
        return AssistantTurn(text="", tool_calls=(search,), stop_reason="tool_use")

    parent_id = SessionId.new()
    outcome = await run_child_session(
        telemetry=NOOP_TELEMETRY,
        orchestrator=_child_orchestrator(model),
        repository=MemoryAgentSessionRepository[NoHostUpdate](),  # type: ignore[arg-type]
        session=_FakeSession(run_id=str(parent_id.value)),  # type: ignore[arg-type]
        fetched_buffer=FetchedResourceBuffer(),
        child_id=SessionId.deterministic(run_id=str(parent_id.value), name="child:wrap:1"),
        request=ChildRequest(objective="search", max_turns=max_turns),
        parent_call_id="call-wrap",
        parent_session_id=parent_id,
        context_snapshot=_context_snapshot(parent_id),
        persist_child_runtime=AsyncMock(),
        claim_child=AsyncMock(return_value=1),
    )

    assert outcome.status == "succeeded"
    assert outcome.summary == f"what I found\n\n{note}"


async def test_child_selects_parent_context_and_an_inherited_tool_subset() -> None:
    async def model(**_kwargs: object) -> AssistantTurn:
        return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

    orchestrator = _child_orchestrator(model)
    orchestrator.prepare_run(
        "parent question",
        conversation_history=PriorTurns(
            [
                {"role": "user", "content": "older question"},
                {"role": "assistant", "content": "older answer"},
            ]
        ),
    )
    child = orchestrator.prepare_child_session(
        ChildRequest(
            objective="focused",
            context="parent",
            tools=("search_knowledge_base",),
        ),
        context_snapshot=ChildContextSnapshot.from_values(
            parent_session_id=SessionId.new(),
            parent_entry_id=EntryId.new(),
            depth=0,
            messages=[
                {"role": "user", "content": "older question"},
                {"role": "assistant", "content": "older answer"},
                {"role": "user", "content": "parent question"},
            ],
        ),
    )

    messages = (
        await child.context.control_turn(
            evidence=child.evidence,
            working=WorkingContextProjection(),
        )
    ).messages

    assert [tool.name for tool in child.tools] == ["search_knowledge_base", "ask_parent"]
    assert any(message.get("content") == "older answer" for message in messages)
    assert any(message.get("content") == "parent question" for message in messages)


async def test_cancelled_child_closes_pending_intent_before_terminal() -> None:
    from dlightrag.engine.agent.session.entries import ToolResultMessageEntry
    from dlightrag.engine.agent.session.operation import OperationCancelled
    from dlightrag.engine.agent.session.registers import OperationStateRegister
    from dlightrag.engine.ai.messages import ToolCall

    async def model(**_kwargs: object) -> AssistantTurn:
        return AssistantTurn(
            text="",
            tool_calls=(
                ToolCall(
                    id="search-cancelled",
                    name="search_knowledge_base",
                    arguments={"query": "cancel me"},
                ),
            ),
            stop_reason="tool_use",
        )

    async def cancel_during_search(_query: str) -> Any:
        raise asyncio.CancelledError

    parent_id = SessionId.new()
    child_id = SessionId.deterministic(run_id=str(parent_id.value), name="pending-cancel")
    repository = MemoryAgentSessionRepository[NoHostUpdate]()
    outcome = await run_child_session(
        telemetry=NOOP_TELEMETRY,
        orchestrator=_child_orchestrator(model, retrieve_func=cancel_during_search),
        repository=repository,  # type: ignore[arg-type]
        session=_FakeSession(run_id=str(parent_id.value)),  # type: ignore[arg-type]
        fetched_buffer=FetchedResourceBuffer(),
        child_id=child_id,
        request=ChildRequest(objective="cancel while searching"),
        parent_call_id="call-pending",
        parent_session_id=parent_id,
        context_snapshot=_context_snapshot(parent_id),
        persist_child_runtime=AsyncMock(),
        claim_child=AsyncMock(return_value=1),
    )
    assert outcome.status == "cancelled"

    snapshot = await repository.load(child_id)
    result = next(entry for entry in snapshot.entries if isinstance(entry, ToolResultMessageEntry))
    assert result.result.call_id == "search-cancelled"
    assert result.result.outcome == "outcome_unknown"
    state = next(
        record.value.state
        for record in snapshot.registers
        if isinstance(record.value, OperationStateRegister)
    )
    assert isinstance(state, OperationCancelled)


async def test_parent_cancel_marks_the_child_cancelled() -> None:
    async def model(**_kwargs: object) -> AssistantTurn:
        raise AssertionError("cancelled child must not call the model")

    class _CancelSession(_FakeSession):
        async def check_cancelled(self) -> None:
            raise RunCancellationObserved

    parent_id = SessionId.new()
    with pytest.raises(RunCancellationObserved):
        await run_child_session(
            telemetry=NOOP_TELEMETRY,
            orchestrator=_child_orchestrator(model),
            repository=MemoryAgentSessionRepository[NoHostUpdate](),  # type: ignore[arg-type]
            session=_CancelSession(run_id=str(parent_id.value)),  # type: ignore[arg-type]
            fetched_buffer=FetchedResourceBuffer(),
            child_id=SessionId.deterministic(run_id=str(parent_id.value), name="c"),
            request=ChildRequest(objective="stop"),
            parent_call_id="call-c",
            parent_session_id=parent_id,
            context_snapshot=_context_snapshot(parent_id),
            persist_child_runtime=AsyncMock(),
            claim_child=AsyncMock(return_value=1),
        )


class _Controls:
    """A parent's Host over a roster and the store's controls, which answer as scripted."""

    def __init__(self, *children: str, other_parent: tuple[str, ...] = ()) -> None:
        self.parent_id = SessionId.new()
        self.rows = {
            child: {"child_session_id": child, "parent_session_id": self.parent_id.value}
            for child in children
        }
        self.rows.update(
            {
                child: {"child_session_id": child, "parent_session_id": SessionId.new().value}
                for child in other_parent
            }
        )
        self.receipt: dict[str, Any] = {"outcome": "queued"}
        self.questions: list[dict[str, Any]] = []
        self.guidance: dict[str, dict[str, Any]] = {}
        self.stored: list[str] = []

    async def list_children(self, **_kwargs: Any) -> tuple[dict[str, Any], ...]:
        return tuple(self.rows.values())

    async def load_child(self, *, child_session_id: str, **_kwargs: Any) -> dict[str, Any] | None:
        return self.rows.get(child_session_id)

    async def load_guidance(self, *, request_id: str, **_kwargs: Any) -> dict[str, Any] | None:
        return self.guidance.get(request_id)

    async def list_guidance(self, **_kwargs: Any) -> tuple[dict[str, Any], ...]:
        return tuple(self.questions)

    async def load_transcript(self, **_kwargs: Any) -> tuple[dict[str, Any], ...]:
        return ()

    async def control(self, **kwargs: Any) -> dict[str, Any]:
        self.stored.append(kwargs.get("child_session_id") or kwargs["request_id"])
        return self.receipt

    def tool(self, name: str) -> Any:
        host = SubagentHost(
            parent_session_id=self.parent_id,
            run_id=SessionId.new().value,
            owner_id="owner",
            store=InMemoryChildStore(
                on_list_children=self.list_children,
                on_load_child=self.load_child,
                on_load_transcript=self.load_transcript,
                on_load_guidance=self.load_guidance,
                on_list_guidance=self.list_guidance,
                on_steer_child=self.control,
                on_continue_child=self.control,
                on_reply_guidance=self.control,
            ),
        )
        return next(tool for tool in subagent_tools_of(host) if tool.name == name)

    async def call(self, name: str, target: str) -> Any:
        tool = self.tool(name)
        if name == "reply_subagent":
            arguments = tool.input_model(request_id=target, content="use the filing")
        elif name == "message_subagent":
            arguments = tool.input_model(child_session_id=target, content="look again")
        else:
            arguments = tool.input_model(child_session_id=target)
        return await tool.execute(arguments, tool_runtime(tool_name=name))


_CHILD_TOOLS = [
    "wait_subagent",
    "cancel_subagent",
    "message_subagent",
    "read_subagent",
]


@pytest.mark.parametrize("name", _CHILD_TOOLS)
async def test_a_child_id_the_run_never_issued_is_refused_with_the_ids_it_did(name: str) -> None:
    controls = _Controls("child-a", "child-b", other_parent=("stranger",))

    result = await controls.call(name, "child-x")

    assert result.is_error
    assert (
        result.text_content
        == "Unknown child session child-x. This Run's children: child-a, child-b."
    )
    assert controls.stored == []


@pytest.mark.parametrize("name", _CHILD_TOOLS)
async def test_a_run_without_children_says_where_a_child_id_comes_from(name: str) -> None:
    result = await _Controls().call(name, "child-x")

    assert result.is_error
    assert result.text_content == (
        "Unknown child session child-x. This Run has no children yet; "
        "spawn_agent returns a child's id."
    )


async def test_the_refusal_lists_sixteen_children_and_counts_the_rest() -> None:
    children = tuple(f"child-{number:02d}" for number in range(20))

    result = await _Controls(*children).call("wait_subagent", "child-x")

    assert result.is_error
    assert result.text_content == (
        f"Unknown child session child-x. This Run's children: {', '.join(children[:16])} "
        "and 4 more."
    )


async def test_a_host_without_a_roster_lists_the_children_it_started() -> None:
    host = SubagentHost(
        outcomes={"child-a": ChildOutcome(status="succeeded", summary="done")},
        parent_call_ids={"child-a": "call", "child-b": "call"},
    )
    wait_tool = next(tool for tool in subagent_tools_of(host) if tool.name == "wait_subagent")

    result = await wait_tool.execute(
        ChildControlInput(child_session_id="child-x"), tool_runtime(tool_name="wait_subagent")
    )

    assert result.is_error
    assert (
        result.text_content
        == "Unknown child session child-x. This Run's children: child-a, child-b."
    )


async def test_a_child_the_store_does_not_know_is_refused_not_relayed() -> None:
    controls = _Controls("child-a")
    controls.receipt = {"outcome": "unknown_child"}

    # Another parent's child is in the roster, so only the store can tell it is not ours.
    controls.rows["child-b"] = {"child_session_id": "child-b", "parent_session_id": "elsewhere"}
    result = await controls.call("message_subagent", "child-b")

    assert controls.stored == ["child-b"]
    assert result.is_error
    assert result.text_content == "Unknown child session child-b. This Run's children: child-a."


async def test_a_known_child_still_gets_the_store_receipt() -> None:
    controls = _Controls("child-a")
    controls.receipt = {"outcome": "queued"}

    result = await controls.call("message_subagent", "child-a")

    assert not result.is_error
    assert result.text_content == '{"outcome":"queued"}'


async def test_a_reply_to_a_request_nobody_asked_is_refused_with_the_waiting_ones() -> None:
    controls = _Controls("child-a")
    controls.questions = [{"request_id": "req-1"}, {"request_id": "req-2"}]

    result = await controls.call("reply_subagent", "req-x")

    assert result.is_error
    assert result.text_content == (
        "Unknown guidance request req-x. Questions waiting for a reply: req-1, req-2."
    )
    assert controls.stored == []


async def test_a_reply_with_no_question_waiting_says_so() -> None:
    result = await _Controls("child-a").call("reply_subagent", "req-x")

    assert result.is_error
    assert result.text_content == (
        "Unknown guidance request req-x. No child question is waiting for a reply."
    )


async def test_a_reply_the_store_does_not_know_is_refused_not_relayed() -> None:
    controls = _Controls("child-a")
    controls.guidance["req-1"] = {"request_id": "req-1", "status": "pending"}
    controls.receipt = {"outcome": "unknown_request"}

    result = await controls.call("reply_subagent", "req-1")

    assert controls.stored == ["req-1"]
    assert result.is_error
    assert result.text_content.startswith("Unknown guidance request req-1.")


async def test_replaying_a_reply_that_was_taken_returns_the_original_receipt() -> None:
    controls = _Controls("child-a")
    # The question is no longer pending, but the request is still the Run's.
    controls.guidance["req-1"] = {"request_id": "req-1", "status": "replied"}
    controls.receipt = {"outcome": "replied", "request_id": "req-1", "child_session_id": "child-a"}

    result = await controls.call("reply_subagent", "req-1")

    assert not result.is_error
    assert '"outcome":"replied"' in result.text_content
