# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Run is pinned to whether its Agent may register, over a real owner switch and Run store.

Acceptance reads the owner's switch once, under the deployment's allowance, and stores it with the
Run and with the Run's plan. What execution offers a Run accepted so is observed through the
tools its model is offered, in ``tests/unit/test_agent_account_registration.py``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dlightrag.adapters.postgres.answer.agent_accounts import (
    PGAgentAccountSettingsStore,
    PGAgentAccountStore,
)
from dlightrag.adapters.postgres.runtime.run_blob_store import PGRunBlobStore
from dlightrag.adapters.postgres.runtime.run_store import PGRunStore
from dlightrag.agent_modules.agent_browser.module import BrowserModule
from dlightrag.application.agent_accounts import AgentAccounts
from dlightrag.application.answer.execution.input import AnswerRunInput
from dlightrag.application.answer.service import Answers, build_answers
from dlightrag.application.answer.service.contracts import AnswerRequest
from dlightrag.application.policies.service import (
    RuntimePolicies,
)
from dlightrag.engine.agent.run.agent_browser.accounts import (
    MAY_REGISTER_PIN,
)
from dlightrag.engine.agent.session.plan import AgentToolPlan
from tests.integration.run_runtime_pg_harness import isolated_run_runtime
from tests.integration.test_answer_run_api_pg import (
    _Capabilities,
    _CapabilityView,
    _Resources,
    _Retrieval,
    _StoreScheduler,
)
from tests.support.callers import ANONYMOUS as _ANON
from tests.support.model_connections import static_source
from tests.support.modules import registry_of, replacing
from tests.support.pg import skip_without_postgres
from tests.support.tool_shapes import ToolShape

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture(autouse=True)
async def _postgres() -> None:
    await skip_without_postgres()


@dataclass
class Deployment:
    """Run acceptance over a scratch database, for a deployment that may or may not allow the
    Agent to register."""

    runs: PGRunStore
    accounts: AgentAccounts
    service: Answers

    async def accept(self, owner: str) -> dict[str, Any]:
        """Accept a Research Run for ``owner`` and read back what was stored for it."""
        created = await self.service.runs.create(
            request=AnswerRequest(query="Find it", workspaces=("default",), mode="research"),
            owner_id=owner,
            caller=_ANON,
        )
        record = await self.runs.get_run(owner_id=owner, run_id=created.run.run_id)
        assert record is not None and record.prepared_input is not None
        return dict(record.prepared_input)

    def planned(self, prepared: dict[str, Any]) -> AgentToolPlan:
        """The browser tool as the Run's accepted plan holds it."""
        plan = AnswerRunInput.from_prepared_input(prepared).agent_run_plan
        assert plan is not None
        return next(tool for tool in plan.tools if tool.name == "browser")


def actions(plan: AgentToolPlan) -> set[str]:
    return set(plan.definition["parameters"]["properties"]["action"]["enum"])


async def deployment(allowed: bool) -> AsyncIterator[Deployment]:
    async with isolated_run_runtime("registration_pin") as (runs, pool):
        accounts_store = PGAgentAccountStore(pool=pool)
        accounts = AgentAccounts(
            directory=accounts_store,
            settings_store=PGAgentAccountSettingsStore(pool=pool),
            available=True,
            registration_allowed=allowed,
        )
        # Acceptance plans with what this deployment holds Runs with, as production wires it.
        modules = replacing(
            registry_of(ToolShape(browser="plain"), Path()),
            BrowserModule(available=True, mailbox=False, may_register=accounts.may_register),
        )
        service = build_answers(
            store=runs,
            blob_store=PGRunBlobStore(pool=pool),
            coordinator=cast(Any, _StoreScheduler(runs)),
            retrieval=cast(Any, _Retrieval()),
            capabilities=cast(Any, _Capabilities()),
            capability_view=cast(Any, _CapabilityView()),
            models=cast(Any, SimpleNamespace(query_image_describer=lambda _bindings: None)),
            resources=cast(Any, _Resources()),
            bindings=static_source(),
            modules=modules,
            policies=RuntimePolicies(store=runs),
            child_roster_cursor_secret=b"registration-pin-child-roster-test",
            protected_skill_documents=lambda: frozenset(),
        )
        yield Deployment(runs, accounts, service)


@pytest.fixture
async def allowing() -> AsyncIterator[Deployment]:
    async for web in deployment(True):
        yield web


@pytest.fixture
async def forbidding() -> AsyncIterator[Deployment]:
    async for web in deployment(False):
        yield web


async def test_a_run_is_pinned_to_the_owners_switch_as_it_stood_when_it_was_accepted(
    allowing: Deployment,
) -> None:
    first = await allowing.accept("alice")
    await allowing.accounts.set_sign_ups(owner_id="alice", enabled=False)
    second = await allowing.accept("alice")
    await allowing.accounts.set_sign_ups(owner_id="alice", enabled=True)

    # An owner who has not chosen has sign-ups on, and one who turned them off before
    # acceptance gets a plan without register, though login stays.
    assert (first[MAY_REGISTER_PIN], second[MAY_REGISTER_PIN]) == (True, False)
    assert actions(allowing.planned(first)) >= {"register", "login"}
    assert "register" not in actions(allowing.planned(second))
    assert "login" in actions(allowing.planned(second))
    # The switch is each owner's own.
    other = await allowing.accept("bob")
    assert other[MAY_REGISTER_PIN] is True


async def test_a_deployment_that_does_not_allow_registration_pins_every_run_to_login_alone(
    forbidding: Deployment,
) -> None:
    accepted = await forbidding.accept("alice")

    assert accepted[MAY_REGISTER_PIN] is False
    assert "register" not in actions(forbidding.planned(accepted))
    assert "login" in actions(forbidding.planned(accepted))
    # The owner's own switch is theirs to set, and the deployment is still the ceiling.
    await forbidding.accounts.set_sign_ups(owner_id="alice", enabled=True)
    assert (await forbidding.accept("alice"))[MAY_REGISTER_PIN] is False
