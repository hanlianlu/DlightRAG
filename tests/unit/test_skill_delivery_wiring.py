# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The three places a Run's delivery record is wired, each held through the path a Run assembles.

The record's rules are the ledger's, tested over a ledger alone. What the ledger cannot test is that
the Run connects it: the Session's earlier Runs are restored into it, the Skills Module hands the
load tool its shown-set, and a Child Session's settlements are recorded as a Child's.
"""

import hashlib
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

from dlightrag.engine.agent.run import orchestrator as orchestrator_module
from dlightrag.engine.agent.run.children import runner as child_runner
from dlightrag.engine.agent.run.children.runner import run_child_session
from dlightrag.engine.agent.run.children.subagents import ChildRequest
from dlightrag.engine.agent.run.effects import FetchedResourceBuffer, RunRuntimeEffects
from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
from dlightrag.engine.agent.session.ids import OperationId, SessionId
from dlightrag.engine.agent.skill_delivery import DeliveryLedger
from dlightrag.engine.agent.skill_reads import Activation
from dlightrag.engine.agent.tools.contracts import ToolResult
from dlightrag.engine.ai.messages import AssistantTurn
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.runtime.settlements import EffectHostUpdate
from tests.support.answer_service import (
    FakeRunStore,
    answer_run_request,
    build_answer_executor,
    build_answer_service,
)
from tests.support.host_sandbox import HostEnvironment
from tests.support.in_memory_session_repository import MemoryAgentSessionRepository
from tests.support.modules import composed_tools, registry_of, run_services
from tests.support.run_rig import run_rig
from tests.support.tool_helpers import tool_runtime
from tests.support.tool_shapes import ToolShape
from tests.unit.test_subagent_recovery import _FakeSession
from tests.unit.test_subagents import _child_orchestrator, _context_snapshot

_BODY = "---\nname: reviewed\ndescription: reference\n---\nthe body\n"


def _skills_root(tmp_path: Path) -> None:
    (tmp_path / "global" / "reviewed").mkdir(parents=True)
    (tmp_path / "global" / "reviewed" / "SKILL.md").write_text(_BODY, encoding="utf-8")


async def test_the_skills_module_hands_the_load_tool_the_shown_set_of_the_runs_ledger(
    tmp_path: Path,
) -> None:
    """A load that finds the Session already handed this SKILL.md over sends the file list, not the text."""
    _skills_root(tmp_path)
    shape = ToolShape(skills="load")
    factory = shape.skills_factory(tmp_path)
    assert factory is not None
    ledger = DeliveryLedger()
    # The Session's earlier Run handed this SKILL.md over.
    digest = hashlib.sha256(_BODY.encode()).hexdigest()
    ledger.record.activate(Activation("reviewed", "global", digest, body=True))
    run = run_services(
        delivery_ledger=ledger,
        skills=factory("owner"),
        environment=HostEnvironment(tmp_path / "workspace"),
    )
    tools = {tool.name: tool for tool in composed_tools(run, registry=registry_of(shape, tmp_path))}
    load = tools["load_skill"]

    async def call() -> ToolResult:
        result = await load.execute(
            load.input_model.model_validate({"name": "reviewed"}),
            tool_runtime(tool_name="load_skill"),
        )
        # What the Runtime does when the call settles.
        ledger.record_call(tool_name="load_skill", facts=result.facts, failed=result.is_error)
        return result

    first = await call()

    assert "--- reviewed/SKILL.md ---" not in first.text_content
    assert "not sent again" in first.text_content


async def test_a_run_starts_from_the_records_of_the_sessions_earlier_runs_and_its_branch_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Run driver restores what the Session recorded, and says where its branch's compaction kept the context from, if it had one."""
    earlier = [
        (
            "tool_end",
            {
                "call_id": "e1",
                "tool_name": "load_skill",
                "facts": Activation("reviewed", "owner", "c" * 64, body=True).facts(),
            },
        )
    ]
    restored: list[dict[str, Any]] = []
    restore = orchestrator_module.RunOrchestrator.restore_delivery_record

    def spy(self: Any, events: Any, **keywords: Any) -> None:
        restored.append(keywords)
        restore(self, events, **keywords)

    monkeypatch.setattr(orchestrator_module.RunOrchestrator, "restore_delivery_record", spy)
    async with ResourceRegistry() as registry:
        rig = run_rig(tmp_path=tmp_path, registry=registry)
        rig.collaborators["store"].session_skill_records = AsyncMock(return_value=(earlier,))
        executor = build_answer_executor(
            **rig.collaborators,
            modules=registry_of(ToolShape(environment=True), tmp_path),
        )
        store = FakeRunStore()
        service = build_answer_service(
            store=store, modules=registry_of(ToolShape(environment=True), tmp_path)
        )
        await service.runs.create(request=answer_run_request(), owner_id="owner-1", caller=None)

        await rig.run(executor, store.created[0]["prepared_input"])

    (keywords,) = restored
    assert keywords["session_runs"] == (earlier,)
    assert keywords["retained_from"] is None
    rig.collaborators["store"].session_skill_records.assert_awaited_once()


async def test_a_child_sessions_settlements_are_recorded_as_a_childs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a Child loads is not what the Session's own model was handed."""
    built: list[RunRuntimeEffects] = []

    class Recording(RunRuntimeEffects):
        def __init__(self, **keywords: Any) -> None:
            super().__init__(**keywords)
            built.append(self)

    monkeypatch.setattr(child_runner, "RunRuntimeEffects", Recording)

    async def model(**_kwargs: Any) -> AssistantTurn:
        return AssistantTurn(text="done", tool_calls=(), stop_reason="stop")

    orchestrator = _child_orchestrator(model)
    parent, child = SessionId.new(), SessionId.new()
    repository = MemoryAgentSessionRepository[EffectHostUpdate]()
    row: dict[str, Any] = {}

    async def persist(**keywords: Any) -> None:
        row.setdefault("plan", keywords["plan"])

    async def load(**_keywords: Any) -> dict[str, Any]:
        return {
            **row,
            "operation_key": "initial",
            "operation_id": OperationId.deterministic(idempotency_key="initial").value,
        }

    await run_child_session(
        telemetry=NOOP_TELEMETRY,
        orchestrator=orchestrator,
        repository=repository,
        session=cast(Any, _FakeSession(run_id=parent.value)),
        fetched_buffer=FetchedResourceBuffer(),
        child_id=child,
        request=ChildRequest(objective="look"),
        parent_call_id="call",
        parent_session_id=parent,
        context_snapshot=_context_snapshot(parent),
        persist_child_runtime=persist,
        claim_child=AsyncMock(return_value=1),
        load_child=load,
    )

    (effects,) = built
    assert effects._child_session_id == child.value
