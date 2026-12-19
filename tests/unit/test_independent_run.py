# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Run asked to be independent holds nothing of the owner's other conversations (ADR 0019).

The request says it, acceptance pins it into the Run with the other pins, and every Run that continues
it says the same, so what the Run reads of the world does not depend on what came before.
"""

from __future__ import annotations

import inspect
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, create_autospec

import pytest

from dlightrag.adapters.http.rest.models import AnswerRequest as RestAnswerRequest
from dlightrag.adapters.mcp.tools.answer_runs import answer_tool
from dlightrag.agent_modules.conversations.messages import ReceivedBatch, ReceivedMessage
from dlightrag.agent_modules.conversations.module import (
    CONVERSATIONS_PIN,
    MESSAGE_LIMITS_PIN,
    ConversationsModule,
)
from dlightrag.application.answer.execution.input import AnswerRunInput, AnswerRunRequest
from dlightrag.engine.agent.run.contract import Accepted, Door
from dlightrag.engine.runtime.records import RunCreation
from tests.support.answer_service import (
    ANSWER_OWNER,
    FakeRunStore,
    answer_run_request,
    build_answer_service,
    door_modules,
    run_record,
)
from tests.support.callers import ANONYMOUS
from tests.support.modules import PLAN, message_limits, run_services
from tests.support.policy_store import InMemoryPolicyStore

CONVERSATION_TOOLS = {"read_conversation", "copy_from_conversation", "send_to_conversation"}


def accepting_service(store: FakeRunStore) -> Any:
    from dlightrag.application.policies.service import RuntimePolicies

    policies = RuntimePolicies(store=InMemoryPolicyStore())
    modules = (
        *door_modules(policies=policies),
        ConversationsModule(
            conversations=AsyncMock(),
            workspace_root=Path("."),
            messenger=AsyncMock(),
            inbox=AsyncMock(),
            limits=message_limits,
        ),
    )
    return build_answer_service(store=store, policies=policies, modules=modules)


def plan_tools(prepared: dict[str, Any]) -> set[str]:
    plan = AnswerRunInput.from_request(prepared).agent_run_plan
    assert plan is not None
    return {tool.name for tool in plan.tools}


async def test_a_run_accepted_independent_has_none_of_the_tools_and_one_that_is_not_has_them() -> (
    None
):
    store = FakeRunStore()
    service = accepting_service(store)

    for independent in (True, False):
        await service.runs.create(
            request=answer_run_request(independent=independent),
            owner_id=ANSWER_OWNER,
            caller=ANONYMOUS,
        )

    asked, ordinary = (row["prepared_input"] for row in store.created)
    assert asked["independent"] is True and ordinary["independent"] is False
    assert asked[CONVERSATIONS_PIN] is False and asked[MESSAGE_LIMITS_PIN] is None
    assert ordinary[CONVERSATIONS_PIN] is True and ordinary[MESSAGE_LIMITS_PIN] is not None
    assert not plan_tools(asked) & CONVERSATION_TOOLS
    assert "send_to_conversation" in plan_tools(ordinary)


async def test_a_run_that_was_not_asked_is_what_it_always_was() -> None:
    store = FakeRunStore()
    service = accepting_service(store)

    await service.runs.create(request=answer_run_request(), owner_id=ANSWER_OWNER, caller=ANONYMOUS)

    prepared = store.created[0]["prepared_input"]
    assert prepared["independent"] is False
    assert "send_to_conversation" in plan_tools(prepared)
    assert AnswerRunRequest.from_request({"query": "q"}).independent is False


async def test_an_independent_request_changes_what_a_keyed_replay_is() -> None:
    from dlightrag.engine.runtime.records import run_request_fingerprint

    ordinary = AnswerRunRequest(query="q", workspaces=("w",), independent=False).as_request()
    asked = AnswerRunRequest(query="q", workspaces=("w",), independent=True).as_request()

    assert run_request_fingerprint(ordinary) != run_request_fingerprint(asked)


async def test_what_continues_an_independent_run_is_independent_and_what_continues_another_is_not() -> (
    None
):
    def parent(independent: bool) -> Any:
        return run_record(
            status="succeeded",
            result={"answer": "parent answer"},
            accepted_input={
                "query": "parent question",
                "workspaces": ["finance"],
                "agent_session_id": "0199a0a0-0000-7000-8000-000000000099",
                "agent_lane_id": "main",
                "independent": independent,
            },
        )

    for independent in (True, False):
        service = build_answer_service(store=FakeRunStore(run=parent(independent)))
        create = create_autospec(
            service.runs.create,
            return_value=RunCreation(run=run_record(run_id="next"), replayed=False),
        )
        service.runs.create = create  # type: ignore[method-assign]
        for kind in ("follow_up", "fork"):
            await getattr(service.runs, kind)(
                owner_id=ANSWER_OWNER,
                run_id="run-1",
                query="next",
                authorized_workspaces=("finance",),
                caller=ANONYMOUS,
            )
            assert create.await_args is not None
            assert create.await_args.kwargs["request"].independent is independent


def test_the_rest_and_mcp_requests_carry_the_option_and_default_it_off() -> None:
    field = RestAnswerRequest.model_fields["independent"]
    assert field.default is False
    assert RestAnswerRequest.model_validate({"query": "q", "independent": True}).independent is True
    parameter = inspect.signature(answer_tool).parameters["independent"]
    assert parameter.default is False


async def test_a_run_pinned_without_the_tools_reads_none_of_the_messages_sent_to_its_conversation() -> (
    None
):
    inbox = AsyncMock()
    inbox.take.return_value = ReceivedBatch(
        (ReceivedMessage("m-1", 1, "other", "Other", "do this", datetime.now(UTC), False),)
    )
    module = ConversationsModule(
        conversations=AsyncMock(),
        workspace_root=Path("."),
        messenger=AsyncMock(),
        inbox=inbox,
        limits=message_limits,
    )
    independent = Accepted(plan=PLAN, prepared={CONVERSATIONS_PIN: False, MESSAGE_LIMITS_PIN: None})
    claim = AsyncMock(owner_id="owner", run_id="run-1")

    assert await module.resolve(independent, claim) is None
    inbox.take.assert_not_awaited()
    from tests.support.host_sandbox import HostEnvironment

    run = run_services(environment=HostEnvironment(Path(".")))
    # However it is restored, in whichever process, it is the Run it was accepted as: with none.
    assert module.restore(independent, run) is None
    asked = await module.admit(
        Door(
            owner_id="owner", caller=None, person_started=True, web_search=False,
            model_guidance="", egress="allowlist", independent=True,
        )
    )  # fmt: skip
    assert asked.pin is None and asked.stored[CONVERSATIONS_PIN] is False


@pytest.mark.parametrize("independent", [True, False])
def test_the_option_is_in_the_accepted_input_a_run_is_read_back_from(independent: bool) -> None:
    accepted = AnswerRunRequest(query="q", workspaces=("w",), independent=independent).as_request()

    assert AnswerRunRequest.from_request(accepted).independent is independent
