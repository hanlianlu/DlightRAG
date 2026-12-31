# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Obsolete Answer pins fail per Run, not at process startup."""

from dataclasses import replace
from unittest.mock import AsyncMock
from uuid import uuid7

import pytest

from dlightrag._compose import _compose
from dlightrag.adapters.postgres.core._pool import pg_pool
from dlightrag.application.answer.execution.input import (
    AnswerRunInput,
    PinnedModelProfile,
    model_reasoning_settings,
    new_resource_identity,
)
from dlightrag.engine.ai.capacity import CONTEXT_POLICY_REVISION, ModelProfile
from dlightrag.engine.ai.fingerprints import model_invocation_fingerprint
from dlightrag.engine.ai.settings import CHAT_MODEL_SELECTORS
from dlightrag.engine.evidence.model import EVIDENCE_SCHEMA_REVISION
from dlightrag.engine.runtime.errors import RunSchemaError
from dlightrag.engine.runtime.records import Succeeded
from tests.integration import test_answer_run_coordinator_pg as coordinator_pg
from tests.integration.test_answer_run_coordinator_pg import _wait_for_status
from tests.support.application_parts import ApplicationParts
from tests.support.model_connections import StaticBindings
from tests.support.plans import agent_run_plan
from tests.unit.test_application import _CLOSE_ORDER

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
store = coordinator_pg.store


@pytest.mark.parametrize("incompatibility", ["four_pins", "reasoning", "policy", "plan"])
async def test_incompatible_answer_does_not_block_startup_or_new_run(
    store, test_config, monkeypatch, incompatibility
):
    monkeypatch.setattr(
        "dlightrag.adapters.postgres.runtime.run_store.PGRunStore", lambda **kw: store
    )
    from dlightrag.application.answer.execution.executor import AnswerExecutor
    from dlightrag.engine.runtime.coordinator import RunCoordinator

    components = _compose(test_config)
    assert isinstance(components.coordinator, RunCoordinator)
    executor = components.coordinator._executors["answer"]
    assert isinstance(executor, AnswerExecutor)
    effects = AsyncMock(return_value=Succeeded(result={"answer": "current model result"}))
    executor._execute = effects
    bindings = StaticBindings()
    pins = tuple(
        PinnedModelProfile(
            role=role,
            fingerprint=model_invocation_fingerprint(bindings.options(role)),
            profile=ModelProfile(context_window_tokens=100_000),
            reasoning_settings=model_reasoning_settings(bindings.options(role)),
        )
        for role in CHAT_MODEL_SELECTORS
    )
    current = AnswerRunInput(
        query="new",
        workspaces=("default",),
        pinned_models=pins,
        context_policy_revision=CONTEXT_POLICY_REVISION,
        model_bindings_revision="sha256:test",
        evidence_schema_revision=EVIDENCE_SCHEMA_REVISION,
        idempotency_fingerprint="new-request",
        resource_identity=new_resource_identity(),
        agent_session_id=str(uuid7()),
        agent_lane_id="main",
        agent_run_plan=agent_run_plan(),
    )
    old = replace(current, query="old", idempotency_fingerprint="old-request")
    match incompatibility:
        case "four_pins":
            old = replace(old, pinned_models=pins[:-1])
        case "reasoning":
            old = replace(
                old, pinned_models=(*pins[:-1], replace(pins[-1], reasoning_settings=None))
            )
        case "policy":
            old = replace(old, context_policy_revision="obsolete")
    stored = old.as_request()
    if incompatibility == "plan":
        # A Plan an earlier revision of the Plan schema wrote.
        stored["agent_run_plan"] = {**stored["agent_run_plan"], "schema_version": 3}
    creation = await store.create_run(owner_id="owner-alpha", prepared_input=stored)
    parts = ApplicationParts()
    application = parts.application(test_config)
    application._components = replace(
        application._components,
        validate_active_runs=components.validate_active_runs,
        coordinator=components.coordinator,
    )
    try:
        await application.astart()
        assert application.health.is_ready is True
        failed = await _wait_for_status(
            store, owner_id="owner-alpha", run_id=creation.run.run_id, status="failed"
        )
        assert (
            failed.error_kind == "incompatible_answer_run"
            and "Start a new Run" in failed.error_message
        )
        effects.assert_not_awaited()
        accepted = await store.create_run(
            owner_id="owner-alpha", prepared_input=current.as_request()
        )
        components.coordinator.wake()
        await _wait_for_status(
            store, owner_id="owner-alpha", run_id=accepted.run.run_id, status="succeeded"
        )
        effects.assert_awaited_once()
    finally:
        await application.aclose()
        await components.models.aclose()
        # The composed Run settlement reads the queued turns through the process-wide pool, which
        # this test's stand-in Application never closes as a real one does at shutdown. Left open it
        # outlives this test's event loop, and the next suite that binds the pool inherits it dead.
        await pg_pool.close()


@pytest.mark.parametrize(
    "error", [RunSchemaError("run schema unavailable"), RuntimeError("storage read failed")]
)
async def test_active_run_storage_failure_still_aborts_startup(
    store, test_config, monkeypatch, error
):
    monkeypatch.setattr(
        "dlightrag.adapters.postgres.runtime.run_store.PGRunStore", lambda **kw: store
    )
    components = _compose(test_config)
    original_requirements = store.iter_active_run_requirements

    async def broken_requirements():
        # Fail while reading storage, not in the operation-owned Answer validator.
        async for requirement in original_requirements():
            yield requirement
        raise error

    monkeypatch.setattr(store, "iter_active_run_requirements", broken_requirements)
    parts = ApplicationParts()
    application = parts.application(test_config)
    application._components = replace(
        application._components, validate_active_runs=components.validate_active_runs
    )
    try:
        with pytest.raises(type(error), match=str(error)):
            await application.astart()
        assert parts.recorder.closed() == _CLOSE_ORDER
        assert application.health.is_closed is True
        assert application.health.is_ready is False
        assert "coordinator:start" not in parts.recorder.started()
    finally:
        await application.aclose()
        await components.models.aclose()
