# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Five public child selectors preserve objectives and effective model bindings."""

from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError

from dlightrag.application.answer.capabilities import RequestModelContext
from dlightrag.application.answer.client_contracts import AnswerEffort
from dlightrag.application.answer.execution.contracts import AnswerExecutorSettings
from dlightrag.application.answer.execution.input import (
    PinnedModelProfile,
    child_model_guidance,
    model_reasoning_settings,
    new_resource_identity,
)
from dlightrag.application.policies.service import (
    AGENT_EFFORT_CEILING,
    RuntimePolicies,
)
from dlightrag.engine.agent.run.agent_browser.run import (
    RunBrowsing,
)
from dlightrag.engine.agent.run.children.runner import (
    bound_child_dispatch_preparer,
    run_child_session,
)
from dlightrag.engine.agent.run.children.subagents import (
    ChildRequest,
    SpawnAgentInput,
    SubagentHost,
)
from dlightrag.engine.agent.run.contract import Accepted
from dlightrag.engine.agent.run.effects import FetchedResourceBuffer
from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
from dlightrag.engine.agent.run.tool_loading import load_tools_declaration
from dlightrag.engine.agent.session.fold import PriorTurns
from dlightrag.engine.agent.session.ids import OperationId, SessionId
from dlightrag.engine.agent.session.memory import MemoryAgentSessionRepository
from dlightrag.engine.agent.session.plan import AgentRunPlan
from dlightrag.engine.ai.bindings import ConnectionRevokedError
from dlightrag.engine.ai.capacity import (
    ModelCapabilityError,
    ModelProfile,
)
from dlightrag.engine.ai.fingerprints import model_invocation_fingerprint
from dlightrag.engine.ai.messages import AssistantTurn
from dlightrag.engine.ai.reasoning import (
    ReasoningLevel,
    ReasoningProfile,
    best_effort_reasoning_profile,
    merge_reasoning_kwargs,
    resolve_reasoning,
)
from dlightrag.engine.ai.settings import (
    CHAT_MODEL_SELECTORS,
    ModelSettings,
)
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.rag.retrieval.models import (
    RetrievalOptions,
)
from dlightrag.engine.runtime.settlements import EffectHostUpdate
from tests.support.answer_service import build_answer_executor
from tests.support.assembly import assembled
from tests.support.callers import ANONYMOUS as _ANON
from tests.support.model_connections import StaticBindings, StaticBindingsSource
from tests.support.modules import ACCEPTED, registry_of, subagent_tools_of
from tests.support.policy_store import InMemoryPolicyStore
from tests.support.tool_shapes import ToolShape
from tests.unit.test_answer_model_runtime import _runtime
from tests.unit.test_subagents import _context_snapshot, _FakeSession


@pytest.mark.parametrize("role", CHAT_MODEL_SELECTORS)
def test_spawn_accepts_five_selectors_with_arbitrary_objective(role):
    objective = "Write a sonnet about an imaginary clock, then critique its rhythm."
    args = SpawnAgentInput.model_validate(
        {"children": [{"objective": objective, "model_role": role}]}
    )
    assert args.children[0].objective == objective
    assert args.children[0].model_role == role


def test_spawn_rejects_unknown_selector_and_defaults_to_query():
    assert ChildRequest(objective="Anything").model_role == "query"
    with pytest.raises(ValidationError):
        ChildRequest.model_validate({"objective": "Anything", "model_role": "strongest"})


def _bindings() -> StaticBindings:
    """A revision whose ``keyword`` selector has no model of its own, so it answers the default."""
    return StaticBindings(
        ModelSettings(model="general", api_key="fake", reasoning="low"),
        query=ModelSettings(model="strongest", api_key="fake", reasoning="high"),
        extract=ModelSettings(
            model="routine", api_key="fake", reasoning="low", agentic_reasoning="medium"
        ),
        vlm=ModelSettings(model="visual", api_key="fake", agentic_reasoning="max"),
    )


#: Every level named, as an endpoint the catalogue does not know is taken to have.
_EVERY_LEVEL = best_effort_reasoning_profile("openrouter")


def _pins(bindings: StaticBindings, reasoning: ReasoningProfile | None = _EVERY_LEVEL):
    return tuple(
        PinnedModelProfile(
            role=role,
            fingerprint=model_invocation_fingerprint(bindings.options(role)),
            profile=ModelProfile(
                context_window_tokens=100_000,
                max_output_tokens=64_000,
                supports_images=role == "vlm",
                reasoning=reasoning,
            ),
            reasoning_settings=model_reasoning_settings(bindings.options(role)),
        )
        for role in CHAT_MODEL_SELECTORS
    )


def test_runtime_default_is_not_query_and_an_unset_selector_inherits_the_default():
    runtime = _runtime()
    bindings = _bindings()
    with patch("dlightrag.application.answer.model_runtime.ToolModel") as wrapper:
        for role in ("default", "query", "keyword", "vlm", "extract"):
            runtime.lease_tool_model(bindings, role).release()  # type: ignore[arg-type]
        built = [call.args[0] for call in wrapper.call_args_list]

    # The keyword override lacks its own auth, so it resolves to the default's complete settings
    # and leases the default's client instead of building another.
    assert [(s.model, s.effective_agentic_reasoning) for s in built] == [
        ("general", "low"),
        ("strongest", "high"),
        ("visual", "max"),
        ("routine", "medium"),
    ]


def test_spawn_guidance_uses_serialized_effective_profiles_not_tier_guarantees():
    pins = _pins(_bindings())
    restored = tuple(PinnedModelProfile.from_json(pin.as_json()) for pin in pins)
    assert restored == pins
    guidance = child_model_guidance(restored, effort_ceiling="max")
    tool = subagent_tools_of(SubagentHost(model_guidance=guidance))[0]
    assert tool.contract_version == 5
    assert tool.input_model is SpawnAgentInput
    assert "default: general-purpose tier below query" in tool.description
    assert "query: preferred strongest reasoning tier" in tool.description
    assert "model=general; images=False" in tool.description
    assert "model=visual; images=True" in tool.description
    assert "agentic_reasoning_request=medium" in tool.description
    assert "not a universal capability guarantee" in tool.description
    narrowed = tuple(
        replace(pin, profile=replace(pin.profile, supports_images=False))
        if pin.role == "vlm"
        else pin
        for pin in pins
    )
    assert "model=visual; images=False" in child_model_guidance(narrowed, effort_ceiling="max")


#: What the spawn tool told the model before ceilings existed, for these pins, to the byte.
_GUIDANCE_WITHOUT_A_CEILING = (
    "Model selectors are recommendations, not task categories or permissions; objectives are unrestricted. query is the default selector. Effective configured capabilities follow (tiers are intent, not guarantees):\n"
    "extract: routine extraction, normalization and structured work; model=routine; images=False; context_tokens=100000; agentic_reasoning_request=medium; agentic_reasoning_effective=medium.\n"
    "keyword: lightweight keywords, labels and query rewriting; model=general; images=False; context_tokens=100000; agentic_reasoning_request=low; agentic_reasoning_effective=low.\n"
    "query: preferred strongest reasoning tier: hardest research, planning, evidence adjudication and final review; model=strongest; images=False; context_tokens=100000; agentic_reasoning_request=high; agentic_reasoning_effective=high.\n"
    "vlm: visual evidence, images, charts and document pages; not inherently cheap or fast; model=visual; images=True; context_tokens=100000; agentic_reasoning_request=max; agentic_reasoning_effective=max.\n"
    "default: general-purpose tier below query: ordinary analysis, synthesis, drafting and routine review; model=general; images=False; context_tokens=100000; agentic_reasoning_request=low; agentic_reasoning_effective=low.\n"
    "Reasoning max is a configured request level, not a universal capability guarantee. Image support follows the effective profile, not the vlm label. All selectors use the supported tool-calling wrapper; provider rejection is explicit."
)


def test_spawn_guidance_without_a_ceiling_is_the_text_it_always_was():
    assert (
        child_model_guidance(_pins(_bindings()), effort_ceiling="max")
        == _GUIDANCE_WITHOUT_A_CEILING
    )


@pytest.mark.parametrize("ceiling", ["low", "high"])
def test_spawn_guidance_under_a_ceiling_adds_one_sentence_naming_it(ceiling):
    lines = _GUIDANCE_WITHOUT_A_CEILING.split("\n")
    sentence = (
        f"This Run's effort ceiling is {ceiling}: the agentic_reasoning values listed are what "
        f"each role is configured with, and a sub-agent runs at no higher than {ceiling}, "
        "except a role that sets its own reasoning options."
    )

    guidance = child_model_guidance(_pins(_bindings()), effort_ceiling=ceiling)

    # The configured values stay as they are and the sentence comes after the roles it qualifies.
    assert guidance.split("\n") == [*lines[:-1], sentence, lines[-1]]


async def _prepared_executor(
    monkeypatch,
    agent_effort: ReasoningLevel | None = None,
    *,
    registry: ResourceRegistry | None = None,
    browsing: RunBrowsing | None = None,
    settings: AnswerExecutorSettings | None = None,
    effort_ceiling: AnswerEffort = "max",
    bindings: StaticBindings | None = None,
    reasoning: ReasoningProfile | None = _EVERY_LEVEL,
    accepted: Accepted = ACCEPTED,
):
    bindings = bindings or _bindings()
    pins = _pins(bindings, reasoning)
    profiles = {cast(Any, pin.role): pin.profile for pin in pins}
    models = RequestModelContext(
        extract=profiles["extract"], query=profiles["query"], vlm=profiles["vlm"]
    )
    provider = AsyncMock()
    provider.complete_tool_turn.return_value = AssistantTurn(
        text="a sonnet", tool_calls=(), stop_reason="stop"
    )
    monkeypatch.setattr("dlightrag.engine.ai.providers.get_provider", lambda *a, **kw: provider)
    runtime = _runtime()
    executor = (
        build_answer_executor() if settings is None else build_answer_executor(settings=settings)
    )
    executor._models = runtime
    cast(Any, executor._capabilities).request_model_context.return_value = models
    executor._resources.resolve = AsyncMock(
        return_value=SimpleNamespace(
            models=models,
            current_images=[],
            injected_tools=[],
            resource_manifest=(),
            web_sources=None,
            registry=registry,
            image_budget=None,
            query_images=None,
            current_image_count=0,
        )
    )
    run = await assembled(
        executor,
        bindings=bindings,
        workspaces=["test"],
        retrieval=RetrievalOptions(),
        filters=None,
        resources=None,
        pinned_image_descriptions=(),
        projected_history=PriorTurns(),
        model_profiles=profiles,
        resource_identity=new_resource_identity(),
        pinned_models=pins,
        agent_effort=agent_effort,
        effort_ceiling=effort_ceiling,
        browsing=browsing,
        accepted=accepted,
    )
    assert run.orchestrator is not None
    return executor, run.orchestrator, provider, pins


@pytest.mark.parametrize("role", CHAT_MODEL_SELECTORS)
async def test_selected_binding_survives_durable_continuation_and_recovery(monkeypatch, role):
    executor, orchestrator, provider, pins = await _prepared_executor(monkeypatch)
    parent, child = SessionId.new(), SessionId.new()
    context = _context_snapshot(parent)
    repo = MemoryAgentSessionRepository[EffectHostUpdate]()
    row = {}

    async def persist(**kw):
        row.setdefault("plan", kw["plan"])
        row["model_role"] = kw["model_role"]

    async def run(key, objective):
        row.update(
            operation_key=key, operation_id=OperationId.deterministic(idempotency_key=key).value
        )
        return await run_child_session(
            telemetry=NOOP_TELEMETRY,
            orchestrator=orchestrator,
            repository=repo,
            session=cast(Any, _FakeSession(run_id=parent.value)),
            fetched_buffer=FetchedResourceBuffer(),
            child_id=child,
            request=ChildRequest(
                objective=objective, model_role=role, tools=("search_knowledge_base",)
            ),
            parent_call_id="call",
            parent_session_id=parent,
            context_snapshot=context,
            persist_child_runtime=persist,
            claim_child=AsyncMock(return_value=1),
            load_child=AsyncMock(side_effect=lambda **kw: dict(row)),
        )

    try:
        assert (await run("first", "Compose a sonnet")).status == "succeeded"
        assert row["model_role"] == role
        chosen = next(pin for pin in pins if pin.role == role)
        assert row["plan"]["model_identity"]["model"] == chosen.fingerprint.model
        assert row["plan"]["model_identity"]["reasoning_settings"] == chosen.reasoning_settings
        assert row["plan"]["model_profile"]["supports_images"] == (role == "vlm")
        assert (await run("continue", "Critique its rhythm")).status == "succeeded"
        call_count = provider.complete_tool_turn.await_count
        first_runtime = executor._models
        # Rebuild all process-local model/orchestration objects around the same durable repository.
        executor, orchestrator, recovered_provider, recovered_pins = await _prepared_executor(
            monkeypatch
        )
        assert recovered_pins == pins
        await first_runtime.aclose()
        assert (await run("continue", "Critique its rhythm")).status == "succeeded"
        assert provider.complete_tool_turn.await_count == call_count == 2
        recovered_provider.complete_tool_turn.assert_not_awaited()
        assert "a sonnet" in str(provider.complete_tool_turn.call_args.args[0])
        assert provider.complete_tool_turn.call_args.args[1] == chosen.fingerprint.model
        assert provider.complete_tool_turn.call_args.kwargs[
            "model_kwargs"
        ] == merge_reasoning_kwargs(
            {},
            resolve_reasoning(
                chosen.profile.reasoning, cast(Any, chosen.reasoning_settings)["agentic"]
            ),
        )
        assert {tool["definition"]["name"] for tool in row["plan"]["tools"]} <= {
            "search_knowledge_base",
            "ask_parent",
        }
        # A fresh operation after process restart still dispatches the selected model.
        assert (await run("after-restart", "Revise the sonnet")).status == "succeeded"
        recovered_provider.complete_tool_turn.assert_awaited_once()
        assert recovered_provider.complete_tool_turn.call_args.args[1] == chosen.fingerprint.model
        assert (
            recovered_provider.complete_tool_turn.call_args.kwargs["model_kwargs"]
            == (provider.complete_tool_turn.call_args.kwargs["model_kwargs"])
        )
    finally:
        await executor._models.aclose()


async def test_nonvisual_selected_model_rejects_image_inputs_without_provider_io(monkeypatch):
    executor, orchestrator, provider, _ = await _prepared_executor(monkeypatch)
    import base64
    import io
    import json

    from PIL import Image

    from tests.unit.conftest import answer_image_policy

    pixels = io.BytesIO()
    Image.new("RGB", (32, 32), "blue").save(pixels, format="PNG")
    policy = answer_image_policy(max_images=1)
    image = policy.new_budget().add_base64(
        base64.b64encode(pixels.getvalue()).decode(), label="generated user image"
    )
    assert image is not None
    orchestrator._image_budget = policy.new_budget()
    parent = SessionId.new()
    context = replace(
        _context_snapshot(parent),
        messages_json=json.dumps([{"role": "user", "content": [image]}]),
    )
    try:
        with pytest.raises(ValueError, match="inherited images"):
            orchestrator.prepare_child_session(
                ChildRequest(objective="Inspect pixels", context="parent", model_role="default"),
                context_snapshot=context,
            )
        visual = orchestrator.prepare_child_session(
            ChildRequest(objective="Inspect pixels", context="parent", model_role="vlm"),
            context_snapshot=context,
        )
        assert visual.model_profile.supports_images
        assert orchestrator._image_budget.count == 1
        from dlightrag.engine.agent.run.errors import RunInputOverflowError

        with pytest.raises(RunInputOverflowError, match="image budget"):
            orchestrator.prepare_child_session(
                ChildRequest(objective="View again", context="parent", model_role="vlm"),
                context_snapshot=context,
            )
        with pytest.raises(ModelCapabilityError, match="image inputs"):
            await executor._models.live_tool_model(_bindings(), "default")(
                messages=context.messages,
                tools=[],
                model_profile=ModelProfile(context_window_tokens=100_000),
            )
        provider.complete_tool_turn.assert_not_awaited()
    finally:
        await executor._models.aclose()


@pytest.mark.parametrize("ceiling", ["low", "high", "max"])
async def test_acceptance_and_execution_share_pinned_five_model_spawn_guidance(
    monkeypatch, ceiling
):
    """The text is pinned with the Agent Plan and compared at execution, so the two ends must
    render it alike under every ceiling: a Run accepted under one is executed under the same."""
    from dlightrag.application.answer.execution.input import AnswerRunInput
    from tests.support.answer_service import ANSWER_OWNER, answer_run_request, build_answer_service

    bindings = _bindings()
    pins = _pins(bindings)
    policies = RuntimePolicies(store=InMemoryPolicyStore())
    await policies.write(AGENT_EFFORT_CEILING, {"default": ceiling}, "admin")
    service = build_answer_service(
        policies=policies, modules=registry_of(ToolShape(environment=True), Path())
    )
    service.runs._bindings = StaticBindingsSource(bindings)
    cast(Any, service.runs._capabilities).current_profiles = lambda _bindings: {
        pin.role: pin.profile for pin in pins
    }
    await service.runs.create(request=answer_run_request(), owner_id=ANSWER_OWNER, caller=_ANON)
    accepted = AnswerRunInput.from_request(
        cast(Any, service.runs._store).created[0]["prepared_input"]
    )
    assert accepted.pinned_models == pins
    assert accepted.effort_ceiling == ceiling
    assert accepted.agent_run_plan is not None
    accepted_spawn = next(
        tool for tool in accepted.agent_run_plan.tools if tool.name == "spawn_agent"
    )
    executor, orchestrator, _, _ = await _prepared_executor(monkeypatch, effort_ceiling=ceiling)
    try:
        parent = orchestrator.prepare_run("parent")
        runtime_spawn = next(tool for tool in parent.tools if tool.name == "spawn_agent")
        assert accepted_spawn.definition == asdict(runtime_spawn.definition)
        # Not vacuous: a ceiling is in the text both ends compared, and no ceiling leaves it be.
        assert (f"effort ceiling is {ceiling}" in runtime_spawn.definition.description) == (
            ceiling != "max"
        )
        assert accepted_spawn.input_schema_digest == runtime_spawn.input_schema_digest
        assert accepted_spawn.contract_version == runtime_spawn.contract_version == 5
    finally:
        await executor._models.aclose()


async def test_a_child_checks_the_connection_of_its_own_role_before_each_effect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.engine.agent.run.children import runner as research_children

    run = AsyncMock()
    monkeypatch.setattr(research_children, "run_child_session", run)
    checked: list[str] = []
    runner = research_children.bound_child_runner(
        orchestrator=cast(Any, None),
        telemetry=NOOP_TELEMETRY,
        repository=cast(Any, None),
        session=cast(Any, None),
        fetched_buffer=cast(Any, None),
        parent_session_id=SessionId.new(),
        persist_child_runtime=cast(Any, None),
        claim_child=cast(Any, None),
        renew_child=cast(Any, None),
        validate_child_pins=checked.append,
    )

    request = ChildRequest(objective="View", context="parent", model_role="vlm")
    await runner(SessionId.new(), request, "call-1", cast(Any, None))

    # The check the Child's effects make is for the Child's role, not the Run's answering one.
    cast(Any, run.await_args).kwargs["validate_pins"]()
    assert checked == ["vlm"]


async def test_a_child_on_a_revoked_role_fails_alone_where_its_run_loads_tools(monkeypatch):
    """Composing a Child asks no key: the parent's call that spawns it goes on, and the Child
    fails at its own."""
    bindings = _bindings()
    loader = AgentRunPlan.from_tools(
        (load_tools_declaration(),), model_role="query", context_policy_revision="x"
    )
    executor, orchestrator, provider, _ = await _prepared_executor(
        monkeypatch, bindings=bindings, accepted=replace(ACCEPTED, plan=loader)
    )
    bindings.fail_with = ConnectionRevokedError("revoked")
    bindings.fail_roles = frozenset({"extract"})
    parent, child = SessionId.new(), SessionId.new()
    context = _context_snapshot(parent)
    request = ChildRequest(
        objective="Read it", model_role="extract", tools=("search_knowledge_base",)
    )
    row: dict[str, Any] = {
        "operation_key": "first",
        "operation_id": OperationId.deterministic(idempotency_key="first").value,
    }

    async def persist(**kw):
        row.update(plan=kw["plan"], model_role=kw["model_role"])

    try:
        # What ``spawn_agent`` makes of the request inside the parent's own call.
        bound_child_dispatch_preparer(orchestrator)(child, request, context)
        outcome = await run_child_session(
            telemetry=NOOP_TELEMETRY,
            orchestrator=orchestrator,
            repository=MemoryAgentSessionRepository[EffectHostUpdate](),
            session=cast(Any, _FakeSession(run_id=parent.value)),
            fetched_buffer=FetchedResourceBuffer(),
            child_id=child,
            request=request,
            parent_call_id="call",
            parent_session_id=parent,
            context_snapshot=context,
            persist_child_runtime=persist,
            claim_child=AsyncMock(return_value=1),
            load_child=AsyncMock(side_effect=lambda **_: dict(row)),
        )
    finally:
        await executor._models.aclose()

    assert outcome.status == "failed"
    provider.complete_tool_turn.assert_not_awaited()
