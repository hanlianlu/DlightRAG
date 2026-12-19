# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The sandbox egress profile is a Runtime Policy, read at the door and pinned into the Run (ADR 0042)."""

from __future__ import annotations

from dlightrag.application.policies.service import SANDBOX_EGRESS, RuntimePolicies
from dlightrag.engine.agent.environment.sandbox import EGRESS_PROFILE_PIN, pinned_egress
from tests.support.answer_service import FakeRunStore, answer_run_request, build_answer_service
from tests.support.callers import signed_in
from tests.support.policy_store import InMemoryPolicyStore

_ANALYST = signed_in("analyst@example.com")
_ALLOWLIST_FOR_THE_ANALYST = {
    "default": "open",
    "rules": [{"claim": "email", "value": "analyst@example.com", "then": "allowlist"}],
}


async def test_the_profile_is_open_until_an_administrator_writes_one_for_a_caller() -> None:
    policies = RuntimePolicies(store=InMemoryPolicyStore())
    assert await policies.sandbox_egress(_ANALYST) == "open"

    await policies.write(SANDBOX_EGRESS, _ALLOWLIST_FOR_THE_ANALYST, "admin")

    assert await policies.sandbox_egress(_ANALYST) == "allowlist"
    assert await policies.sandbox_egress(signed_in("someone@example.com")) == "open"


async def test_an_accepted_run_keeps_the_profile_it_was_accepted_with() -> None:
    policies = RuntimePolicies(store=InMemoryPolicyStore())
    store = FakeRunStore()
    service = build_answer_service(store=store, policies=policies)
    await service.runs.create(request=answer_run_request(), owner_id="owner", caller=_ANALYST)

    await policies.write(SANDBOX_EGRESS, _ALLOWLIST_FOR_THE_ANALYST, "admin")
    await service.runs.create(
        request=answer_run_request(query="again"),
        owner_id="owner",
        caller=_ANALYST,
    )

    first, second = (row["prepared_input"] for row in store.created)
    assert first[EGRESS_PROFILE_PIN] == "open"
    assert second[EGRESS_PROFILE_PIN] == "allowlist"
    # A recovered attempt reads the pin, never the policy, so the earlier edit changes nothing for it.
    assert pinned_egress(first) == "open"
    assert pinned_egress(second) == "allowlist"
