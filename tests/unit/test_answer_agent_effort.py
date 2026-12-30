# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""One accepted run may re-level its own answering agent and nothing else.

How far it may go is the ceiling pinned with the run (tests/unit/test_agent_effort_ceiling.py);
what a caller is offered and what the trace states are held here.
"""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from dlightrag.adapters.http.rest.models import AnswerRequest
from dlightrag.application.answer.client_contracts import (
    ANSWER_EFFORT_LEVELS,
    AnswerEffort,
    AnswerRequestContract,
    normalize_answer_effort,
)
from dlightrag.application.answer.execution.input import AnswerRunRequest, PinnedModelProfile
from dlightrag.application.policies.service import (
    AGENT_EFFORT_CEILING,
    RuntimePolicies,
)
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.reasoning import ReasoningLevel
from dlightrag.engine.ai.settings import ModelSettings
from tests.support.answer_service import FakeRunStore
from tests.support.callers import ANONYMOUS as _ANON
from tests.support.model_connections import static_source
from tests.support.policy_store import InMemoryPolicyStore
from tests.unit.test_answer_model_runtime import _runtime
from tests.unit.test_child_model_roles import _bindings, _prepared_executor


def test_the_three_levels_are_the_only_accepted_efforts():
    assert ANSWER_EFFORT_LEVELS == ("low", "high", "max")
    for level in ANSWER_EFFORT_LEVELS:
        assert normalize_answer_effort(level) == level
    assert normalize_answer_effort(" High ") == "high"
    # No choice at all is spelled as an absent or empty value, never as a level.
    assert normalize_answer_effort(None) is None
    assert normalize_answer_effort("") is None
    # An unsupported level is refused instead of being silently downgraded.
    for value in ["xhigh", "medium", "off", 3, ["low"]]:
        with pytest.raises(ValueError, match="effort"):
            normalize_answer_effort(value)


def test_every_public_transport_accepts_only_the_three_levels():
    for effort in ANSWER_EFFORT_LEVELS:
        assert (
            AnswerRequestContract.model_validate({"query": "q", "effort": effort}).effort == effort
        )
        assert AnswerRequest.model_validate({"query": "q", "effort": effort}).effort == effort
    with pytest.raises(ValidationError):
        AnswerRequest.model_validate({"query": "q", "effort": "xhigh"})


def test_one_run_carries_its_choice_through_the_accepted_input():
    request = AnswerRunRequest.from_request({"query": "q", "effort": "max"})
    assert request.effort == "max"
    assert request.as_request()["effort"] == "max"
    # An unsupported level never reaches an accepted run.
    with pytest.raises(ValueError, match="effort"):
        AnswerRunRequest.from_request({"query": "q", "effort": "medium"})


def _levels(runtime: Any) -> set[tuple[str, ReasoningLevel | None]]:
    """The model and agentic level of every tool model the runtime holds a client for."""
    return {
        (entry.client.settings.model, entry.client.settings.effective_agentic_reasoning)
        for entry in runtime._tool_models._clients.values()
    }


def test_re_leveling_the_answering_model_never_touches_another_role_or_run():
    runtime = _runtime()
    bindings = _bindings()

    with (
        runtime.lease_tool_model(bindings, "query") as deployment,
        runtime.lease_tool_model(bindings, "query", agentic_reasoning="max") as re_leveled,
        runtime.lease_tool_model(bindings, "query") as again,
    ):
        assert deployment is not re_leveled
        assert deployment.settings.effective_agentic_reasoning == "high"
        assert re_leveled.settings.effective_agentic_reasoning == "max"
        # The same role at the deployment default is still the original wrapper.
        assert again is deployment
    # Children keep their own configured levels: no other role gained an override.
    assert _levels(runtime) == {("strongest", "high"), ("strongest", "max")}


async def test_one_run_binds_the_re_leveled_model_while_children_keep_theirs(monkeypatch):
    executor, orchestrator, _provider, _pins = await _prepared_executor(
        monkeypatch, agent_effort="max"
    )

    runtime = executor._models
    bindings = _bindings()
    # The model the Run holds looks its client up at each call: this one is the re-leveled one.
    with (
        cast(Any, orchestrator)._model_func._lease() as bound,
        runtime.lease_tool_model(bindings, "query", agentic_reasoning="max") as re_leveled,
        runtime.lease_tool_model(bindings, "query") as deployment,
        runtime.lease_tool_model(bindings, "default") as default,
    ):
        assert bound is re_leveled
        assert bound.settings.effective_agentic_reasoning == "max"
        # Only the answering role of this run was re-leveled; every other role (and the
        # same role for any other run) still reads the deployment default.
        assert bound is not deployment
        assert default.settings.effective_agentic_reasoning == "low"
    assert ("general", "max") not in _levels(runtime)


def test_the_offer_names_only_levels_the_answering_model_can_express():
    """A ladder that stops below a level never advertises it.

    Otherwise the control promises a level reasoning resolution would have to
    clamp, and the run reads as the caller's choice while running at another one.
    """
    from dlightrag.application.answer.client_contracts import offered_answer_efforts
    from dlightrag.engine.ai.reasoning import ReasoningLevels, ReasoningProfile

    def profile(levels: ReasoningLevels) -> ModelProfile:
        return ModelProfile(
            context_window_tokens=100_000,
            max_output_tokens=8_000,
            reasoning=ReasoningProfile("openai", levels),
        )

    gemini_like = profile(
        ReasoningLevels(
            off="none", minimal=None, low="low", medium="medium", high="high", xhigh=None, max=None
        )
    )
    every_level = profile(
        ReasoningLevels(
            off="none",
            minimal="minimal",
            low="low",
            medium="medium",
            high="high",
            xhigh="xhigh",
            max="max",
        )
    )
    no_reasoning = ModelProfile(context_window_tokens=100_000, reasoning=None)

    # A best-effort (uncatalogued) endpoint maps every level, so it offers all three.
    assert offered_answer_efforts(every_level) == ("low", "high", "max")
    # A model whose ladder stops at `high` offers two, and never the level it cannot be.
    assert offered_answer_efforts(gemini_like) == ("low", "high")
    # A model that states no effort at all offers nothing: no picker, no valid choice.
    assert offered_answer_efforts(no_reasoning) == ()


async def test_the_offer_states_the_levels_and_the_deployment_default():
    """One call states both, so a control cannot mark a default it does not offer."""
    from dlightrag.engine.ai.reasoning import ReasoningLevels, ReasoningProfile
    from tests.support.answer_service import build_answer_service as answer_service

    every_level = ModelProfile(
        context_window_tokens=100_000,
        max_output_tokens=8_000,
        reasoning=ReasoningProfile(
            "openai",
            ReasoningLevels(
                off="none",
                minimal=None,
                low="low",
                medium=None,
                high="high",
                xhigh=None,
                max="max",
            ),
        ),
    )
    without_max = replace(
        every_level,
        reasoning=ReasoningProfile(
            "openai",
            ReasoningLevels(
                off="none", minimal=None, low="low", medium=None, high="high", xhigh=None, max=None
            ),
        ),
    )

    async def offer(
        profile: ModelProfile,
        *,
        configured: ReasoningLevel | None = None,
        ceiling: str = "max",
        **settings: Any,
    ):
        policies = RuntimePolicies(store=InMemoryPolicyStore())
        await policies.write(AGENT_EFFORT_CEILING, {"default": ceiling}, "admin")
        service = cast(Any, answer_service(policies=policies))
        service.runs._capabilities.current_profiles = lambda _bindings: {"query": profile}
        service.runs._bindings = static_source(
            ModelSettings(model="test", agentic_reasoning=configured, **settings)
        )
        return await service.runs.agent_effort_offer(_ANON)

    # The deployment's own level is the default only where the model can express it.
    assert (await offer(every_level, configured="high")).default == "high"
    assert (await offer(without_max, configured="max")).default is None
    assert (await offer(every_level, configured="xhigh")).default is None
    assert (await offer(every_level)).default is None
    assert (await offer(without_max)).levels == ("low", "high")

    # A role that owns its reasoning through raw provider fields applies no typed level
    # at all, so it offers none and marks no default — the control hides.
    # Configuration validation makes these two mutually exclusive, so a role in this
    # state necessarily configures no typed level.
    raw = await offer(
        every_level,
        agentic_model_kwargs={"chat_template_kwargs": {"enable_thinking": True}},
    )
    assert raw.levels == ()
    assert raw.default is None

    # A ceiling takes the levels above it away, and the default is the level a Run that
    # chose nothing will run at: the deployment's own, lowered to the ceiling, and a model
    # left on its provider's level is held to it. Where the ceiling makes a level nameable
    # that the deployment's own was not (`xhigh`), it is the one the control marks.
    for configured, default in [
        ("max", "high"),
        ("xhigh", "high"),
        ("high", "high"),
        ("low", "low"),
        (None, "high"),
    ]:
        under_high = await offer(every_level, configured=configured, ceiling="high")
        assert (under_high.levels, under_high.default) == (("low", "high"), default)
    assert (await offer(every_level, configured="max", ceiling="low")).default == "low"
    # A model that offers nothing at or below the ceiling offers nothing to choose, though
    # its Runs still run, at its lowest level.
    only_high = replace(
        every_level,
        reasoning=ReasoningProfile(
            "openai",
            ReasoningLevels(
                off="none", minimal=None, low=None, medium=None, high="high", xhigh=None, max=None
            ),
        ),
    )
    floor = await offer(only_high, configured="high", ceiling="low")
    assert (floor.levels, floor.default) == ((), None)


@pytest.mark.asyncio
async def test_a_raw_kwargs_role_admits_the_effort_and_ignores_it():
    """A caller's preference never fails a run over a deployment configuration fact."""
    from tests.support.answer_service import answer_run_request as service_request
    from tests.support.answer_service import build_answer_service as answer_service

    store = FakeRunStore()
    service = answer_service(
        store=store,
        models=MagicMock(
            model_settings=MagicMock(
                return_value=ModelSettings(
                    model="test",
                    agentic_model_kwargs={"chat_template_kwargs": {"enable_thinking": True}},
                )
            ),
        ),
    )

    creation = await service.runs.create(
        request=service_request(effort="max"),
        owner_id="owner-1",
        caller=_ANON,
    )

    assert creation.run.run_id
    # The choice stays auditable on the accepted input even though nothing applied it.
    assert store.created[0]["prepared_input"]["effort"] == "max"


def test_the_run_trace_states_what_was_chosen_and_what_actually_ran():
    """The stored effort alone would misreport every ending but the applied one.

    `max` below the model's ladder runs as `xhigh`; a role that owns its reasoning
    through raw kwargs takes no typed level; a model that names no level has nothing to
    clamp to.
    """
    from dlightrag.application.answer.execution.finish import agent_effort_trace
    from dlightrag.engine.ai.reasoning import ReasoningLevels, ReasoningProfile

    clamped = ModelProfile(
        context_window_tokens=100_000,
        max_output_tokens=8_000,
        reasoning=ReasoningProfile(
            "openai",
            ReasoningLevels(
                off="none",
                minimal=None,
                low="low",
                medium=None,
                high="high",
                xhigh="xhigh",
                max=None,
            ),
        ),
    )
    no_levels = ModelProfile(
        context_window_tokens=100_000,
        max_output_tokens=8_000,
        reasoning=ReasoningProfile(
            "openai",
            ReasoningLevels(
                off="none",
                minimal=None,
                low=None,
                medium=None,
                high=None,
                xhigh=None,
                max=None,
            ),
        ),
    )

    # Nothing chosen and no ceiling: nothing to state.
    assert agent_effort_trace(None, "max", clamped) is None
    assert agent_effort_trace("max", "max", clamped) == {
        "requested": "max",
        "ceiling": "max",
        "effective": "xhigh",
    }
    assert agent_effort_trace("high", "max", clamped) == {
        "requested": "high",
        "ceiling": "max",
        "effective": "high",
    }
    assert agent_effort_trace("max", "max", no_levels) == {
        "requested": "max",
        "ceiling": "max",
        "effective": None,
        "ignored": "no_level",
    }
    assert agent_effort_trace("max", "max", clamped, ("chat_template_kwargs",)) == {
        "requested": "max",
        "ceiling": "max",
        "effective": None,
        "ignored": "raw_kwargs",
    }


def test_the_run_trace_states_the_ceiling_and_what_it_did():
    """A ceiling that lowered the Run says so, one that held it back says what ran instead,
    and one the model could not go under says that too."""
    from dlightrag.application.answer.execution.finish import agent_effort_trace
    from dlightrag.engine.ai.reasoning import ReasoningLevels, ReasoningProfile

    def profile(**levels: str | None) -> ModelProfile:
        every = (
            dict.fromkeys(("off", "minimal", "low", "medium", "high", "xhigh", "max"), None)
            | levels
        )
        return ModelProfile(
            context_window_tokens=100_000,
            max_output_tokens=8_000,
            reasoning=ReasoningProfile("openai", ReasoningLevels(**every)),  # type: ignore[arg-type]
        )

    ladder = profile(off="none", low="low", high="high", max="max")

    # A choice above the ceiling ran at the ceiling's level.
    assert agent_effort_trace("max", "low", ladder) == {
        "requested": "max",
        "ceiling": "low",
        "effective": "low",
    }
    # The deployment's own level, lowered, is stated though nobody chose anything.
    assert agent_effort_trace(None, "low", ladder, (), "high") == {
        "requested": None,
        "ceiling": "low",
        "effective": "low",
    }
    # A model left on its provider's level runs at the ceiling's.
    assert agent_effort_trace(None, "high", ladder, (), None) == {
        "requested": None,
        "ceiling": "high",
        "effective": "high",
    }
    # A ceiling the deployment's own level is already under changes nothing, and says so.
    assert agent_effort_trace(None, "high", ladder, (), "low") == {
        "requested": None,
        "ceiling": "high",
        "effective": "low",
    }
    # A model that offers nothing at or below the ceiling runs at its lowest level.
    only_high = profile(off="none", high="high", max="max")
    assert agent_effort_trace("max", "low", only_high) == {
        "requested": "max",
        "ceiling": "low",
        "effective": "high",
        "above_ceiling": True,
    }
    # Neither a role that owns its reasoning nor a model that names no level can be held to
    # a ceiling, and each says so.
    assert agent_effort_trace(None, "low", ladder, ("chat_template_kwargs",)) == {
        "requested": None,
        "ceiling": "low",
        "effective": None,
        "ignored": "raw_kwargs",
    }
    assert agent_effort_trace(None, "low", profile(off="none"), (), "high") == {
        "requested": None,
        "ceiling": "low",
        "effective": None,
        "ignored": "no_level",
    }


@pytest.mark.parametrize("reasoning", [None, "only_off"])
@pytest.mark.parametrize("ceiling", ["low", "max"])
def test_a_choice_a_model_cannot_express_never_reaches_its_turn(
    reasoning: str | None, ceiling: AnswerEffort
) -> None:
    """A level handed to such a model fails the turn that sends it, so none is handed on, and the
    trace says the choice was ignored."""
    from dlightrag.application.answer.execution.assembly import _agent_reasoning_request
    from dlightrag.application.answer.execution.finish import agent_effort_trace
    from dlightrag.engine.ai.reasoning import (
        ReasoningLevels,
        ReasoningProfile,
        resolve_reasoning,
    )

    levels = ReasoningLevels(
        off="none", minimal=None, low=None, medium=None, high=None, xhigh=None, max=None
    )
    profile = ModelProfile(
        context_window_tokens=100_000,
        max_output_tokens=8_000,
        reasoning=None if reasoning is None else ReasoningProfile("openai", levels),
    )
    pin = SimpleNamespace(profile=profile, agentic_reasoning=None)

    level = _agent_reasoning_request(
        cast("PinnedModelProfile", pin), chosen="high", ceiling=ceiling, owns_reasoning=False
    )

    assert level is None
    assert resolve_reasoning(profile.reasoning, level) is None
    assert agent_effort_trace("high", ceiling, profile) == {
        "requested": "high",
        "ceiling": ceiling,
        "effective": None,
        "ignored": "no_level",
    }
