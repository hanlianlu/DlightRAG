# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""One budget rule for the model calls an Answer Run is accepted and executed under."""

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

from dlightrag.agent_modules.profile_memory.memory import reserved_auto_recall_text
from dlightrag.application.answer.capabilities import RequestModelContext
from dlightrag.application.answer.execution.acceptance import (
    FAST_GENERATION,
    FAST_PLANNER,
    RESEARCH_PLANNER,
    RESEARCH_SEED,
    ROUTER,
    AnswerHistoryBudget,
    ResearchSeed,
    accept_history,
    reserved_memory_text,
    worst_case_recall_block,
)
from dlightrag.application.answer.execution.input import AnswerRunInput
from dlightrag.application.answer.fast.composer import FastComposer
from dlightrag.application.answer.mode import ModeResource
from dlightrag.application.answer.router import AnswerModeRouter
from dlightrag.engine.agent.run.contract import Accepted
from dlightrag.engine.agent.run.errors import RunInputOverflowError
from dlightrag.engine.agent.run.history import (
    HistoryProjectionOverflowError,
    HistoryProjectionTarget,
    project_history,
)
from dlightrag.engine.agent.session.fold import PriorTurns
from dlightrag.engine.ai.capacity import CONTEXT_POLICY, ModelProfile
from dlightrag.engine.ai.settings import CHAT_MODEL_SELECTORS, ChatModelSelector
from dlightrag.engine.ai.tokens import estimate_messages_tokens
from dlightrag.engine.evidence.model import Admission
from dlightrag.engine.rag.retrieval.models import (
    RetrievalOptions,
)
from dlightrag.engine.rag.retrieval.planner import RetrievalPlanner
from tests.support.assembly import assembled
from tests.support.callers import ANONYMOUS as _ANON
from tests.support.model_connections import static_source
from tests.support.plans import fast_run_plan
from tests.unit.conftest import answer_image_policy
from tests.unit.test_answer_executor import _executor
from tests.unit.test_answer_service import _Capabilities, _request, _service, _Store

_EXTRACT = ModelProfile(context_window_tokens=64_000, max_output_tokens=8_000)
_QUERY = ModelProfile(context_window_tokens=200_000, max_output_tokens=16_000)
_KEYWORD = ModelProfile(context_window_tokens=48_000, max_output_tokens=4_000)
_SCHEMA = {"author": {"type": "string"}}
_HISTORY = [
    {"role": "user", "content": "What did the filing say about revenue?"},
    {"role": "assistant", "content": "Revenue grew eleven percent year over year."},
]


def _profiles(**overrides: ModelProfile) -> dict[ChatModelSelector, ModelProfile]:
    profiles: dict[ChatModelSelector, ModelProfile] = {
        role: ModelProfile(context_window_tokens=128_000) for role in CHAT_MODEL_SELECTORS
    }
    profiles.update({"extract": _EXTRACT, "query": _QUERY, "keyword": _KEYWORD})
    profiles.update(cast(dict[ChatModelSelector, ModelProfile], overrides))
    return profiles


class _Planner:
    """A real planner serializer that records how each call asked for it."""

    def __init__(self, profile: ModelProfile, calls: list[tuple[ModelProfile, dict[str, Any]]]):
        self._profile = profile
        self._calls = calls
        self._planner = RetrievalPlanner(model_profile=profile)

    def history_input_measure(self, query: str, **kwargs: Any) -> Any:
        self._calls.append((self._profile, {"query": query, **kwargs}))
        return self._planner.history_input_measure(query, **kwargs)


class _Planning:
    def __init__(self) -> None:
        self.calls: list[tuple[ModelProfile, dict[str, Any]]] = []

    def planner_for(self, bindings: Any, model_profile: ModelProfile | None = None) -> Any:
        assert model_profile is not None
        return _Planner(model_profile, self.calls)

    async def schema_for(self, workspaces: Sequence[str]) -> dict[str, Any]:
        del workspaces
        return dict(_SCHEMA)

    def warm(self, workspaces: Sequence[str]) -> None:
        del workspaces


def _budget(
    planning: _Planning,
    *,
    profiles: Mapping[ChatModelSelector, ModelProfile] | None = None,
    memory_text: str = "",
) -> AnswerHistoryBudget:
    return AnswerHistoryBudget(
        query="Summarize the filing",
        profiles=profiles or _profiles(),
        planner_for=lambda profile: planning.planner_for(None, profile),
        schema=dict(_SCHEMA),
        answer_image_policy=lambda _profile: answer_image_policy(),
        image_descriptions=("Image 1: a revenue chart",),
        memory_text=memory_text,
    )


def test_fast_calls_are_measured_on_their_own_models_with_the_full_reserve() -> None:
    planning = _Planning()

    planner, generation = _budget(planning, memory_text="remembered").fast_targets()

    assert (planner.name, planner.profile) == (FAST_PLANNER, _EXTRACT)
    assert (generation.name, generation.profile) == (FAST_GENERATION, _QUERY)
    assert all(
        target.proactive_compaction and target.require_full_dynamic_reserve
        for target in (planner, generation)
    )
    # Fast plans without preserving the query, over the schema retrieval uses.
    assert planning.calls == [
        (
            _EXTRACT,
            {
                "query": "Summarize the filing",
                "schema": _SCHEMA,
                "current_image_descriptions": ["Image 1: a revenue chart"],
                "preserve_query": None,
            },
        )
    ]
    # The reserved memory block is part of what generation sends.
    without_memory = _budget(_Planning()).fast_targets()[1]
    assert generation.measure_input([], "") > without_memory.measure_input([], "")


def test_research_plans_preserving_the_query_and_only_its_seed_compacts() -> None:
    planning = _Planning()
    seed = ResearchSeed(
        tools=(), sections=(), query_images=None, resource_manifest=(), image_budget=None
    )

    planner, first_request = _budget(planning).research_targets(seed)

    assert (planner.name, planner.profile, planner.proactive_compaction) == (
        RESEARCH_PLANNER,
        _EXTRACT,
        False,
    )
    assert (first_request.name, first_request.profile) == (RESEARCH_SEED, _QUERY)
    assert first_request.proactive_compaction
    assert not first_request.require_full_dynamic_reserve
    assert planning.calls[0][1]["preserve_query"] is True


async def test_routing_is_measured_on_the_keyword_model_exactly_as_it_is_sent() -> None:
    sent: list[list[dict[str, Any]]] = []

    async def keyword_model(**kwargs: Any) -> str:
        sent.append(kwargs["messages"])
        return '{"mode":"fast"}'

    resources = (ModeResource(role="image"), ModeResource(role="document"))
    budget = _budget(_Planning())

    target = budget.router_target(
        resources=resources, valid_modes=("fast", "research"), web_search=True
    )
    await AnswerModeRouter(keyword_model).choose(
        query=budget.query,
        history=_HISTORY,
        resources=resources,
        web_search=True,
        valid_modes=("fast", "research"),
    )

    assert (target.name, target.profile) == (ROUTER, _KEYWORD)
    assert target.measure_input(_HISTORY, "") == estimate_messages_tokens(sent[0])
    assert "images: True" in sent[0][-1]["content"]
    assert "tools: search_knowledge_base,search_web" in sent[0][-1]["content"]


def test_a_routing_call_that_cannot_fit_resolves_auto_to_research() -> None:
    # The routing request alone is over a hundred tokens; the keyword model that
    # routes cannot take it, however large the answering model is. Nothing can
    # choose a mode then, so ``auto`` resolves to Research instead of refusing.
    budget = _budget(
        _Planning(),
        profiles=_profiles(keyword=ModelProfile(context_window_tokens=64)),
    )

    accepted = accept_history(
        budget,
        history=_HISTORY,
        requested_mode="auto",
        allowed_modes=frozenset({"fast", "research"}),
        research=ResearchSeed(
            tools=(), sections=(), query_images=None, resource_manifest=(), image_budget=None
        ),
        mode_resources=(),
        web_search=False,
    )

    assert accepted.valid_modes == frozenset({"research"})
    assert list(accepted.history) == _HISTORY


def test_an_explicit_fast_request_that_cannot_hold_its_reserve_names_the_planner() -> None:
    budget = _budget(
        _Planning(),
        profiles=_profiles(extract=ModelProfile(context_window_tokens=30_000)),
    )

    with pytest.raises(RunInputOverflowError, match=f"^{FAST_PLANNER} fixed input"):
        accept_history(
            budget,
            history=(),
            requested_mode="fast",
            allowed_modes=frozenset({"fast"}),
            research=None,
            mode_resources=(),
            web_search=False,
        )


@pytest.mark.parametrize(
    ("recorded", "reserves"),
    [
        pytest.param({"profile_memory_enabled": True}, True, id="memory-on"),
        pytest.param({}, True, id="memory-unrecorded"),
        pytest.param({"profile_memory_enabled": False}, False, id="memory-off"),
    ],
)
def test_execution_reserves_the_memory_acceptance_recorded(
    recorded: dict[str, Any], reserves: bool
) -> None:
    accepted = reserved_memory_text(enabled=recorded.get("profile_memory_enabled", True))

    assert accepted == (reserved_auto_recall_text() if reserves else "")
    assert worst_case_recall_block(recorded) == accepted


class _DistinctProfileCapabilities(_Capabilities):
    def current_profiles(self, bindings: Any) -> dict[ChatModelSelector, ModelProfile]:
        return _profiles()

    def answer_image_policy(self, profile: ModelProfile, /) -> Any:
        del profile
        return answer_image_policy()

    async def pinned_answer_context(self, models: RequestModelContext, /) -> tuple[Any, None]:
        return models, None


#: Fast holds the whole dynamic reserve with no history at all, and the reserve is now a
#: 60,000-token floor. A 64,000-token window leaves a hard input limit of 56,000 and is
#: refused admission; these profiles afford it, as every shipped one does.
_FAST_EXTRACT = ModelProfile(context_window_tokens=200_000, max_output_tokens=16_000)
_FAST_QUERY = ModelProfile(context_window_tokens=200_000, max_output_tokens=16_000)


class _AffordableFastCapabilities(_DistinctProfileCapabilities):
    """The distinct-profile fixture with an extract and query call that can hold the reserve."""

    def current_profiles(self, bindings: Any) -> dict[ChatModelSelector, ModelProfile]:
        return _profiles(extract=_FAST_EXTRACT, query=_FAST_QUERY)


async def test_acceptance_and_execution_measure_the_fast_requests_actually_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each side's Fast targets measure the requests the planner and answer model get.

    Both sides build their targets with one method, so comparing them with each other
    proves nothing; each is compared with what the real planner and the real Fast
    composer send for the same history, as the routing test does.
    """
    built: list[tuple[HistoryProjectionTarget, ...]] = []
    fast_targets = AnswerHistoryBudget.fast_targets

    def recording_fast_targets(self: AnswerHistoryBudget) -> tuple[HistoryProjectionTarget, ...]:
        targets = fast_targets(self)
        built.append(targets)
        return targets

    monkeypatch.setattr(AnswerHistoryBudget, "fast_targets", recording_fast_targets)
    planning = _Planning()
    capabilities = _AffordableFastCapabilities()
    store = _Store()

    async def memory_on(**_kwargs: Any) -> tuple[bool, int]:
        return True, 1

    service = _service(
        store=store,
        retrieval=planning,
        capabilities=capabilities,
        memory_capability=memory_on,
    )
    await service.runs.create(request=_request(mode="fast"), owner_id="owner-1", caller=_ANON)
    prepared = store.created[0]["prepared_input"]
    accepted = AnswerRunInput.from_prepared_input(prepared)

    executor = _executor()
    executor._planning = planning
    executor._capabilities = cast(Any, capabilities)
    pinned: dict[ChatModelSelector, ModelProfile] = {
        cast(ChatModelSelector, pin.role): pin.profile for pin in accepted.pinned_models
    }
    executor._resources.resolve = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(
            models=capabilities.request_model_context(static_source().head(), pinned),
            current_images=[],
            resource_manifest=(),
            web_sources=None,
            registry=None,
            image_budget=None,
            query_images=None,
            current_image_count=0,
        )
    )
    run = await assembled(
        executor,
        bindings=cast(Any, static_source().head()),
        query=accepted.query,
        workspaces=list(accepted.workspaces),
        retrieval=RetrievalOptions(),
        filters=None,
        resources=None,
        pinned_image_descriptions=accepted.image_descriptions,
        worst_case_memory=worst_case_recall_block(prepared),
        projected_history=PriorTurns(),
        model_profiles=pinned,
        resource_identity=accepted.resource_identity,
        pinned_models=accepted.pinned_models,
        accepted=Accepted(plan=fast_run_plan()),
    )

    summary = "Earlier conversation: the filing is for 2025."
    # The owner's standing memory block is what both sides reserve for generation.
    memory = worst_case_recall_block(prepared)
    assert memory
    planner_sent: list[list[dict[str, Any]]] = []

    async def planner_model(**kwargs: Any) -> str:
        planner_sent.append(kwargs["messages"])
        return '{"standalone_query": "Summarize the filing", "filters": {}}'

    await RetrievalPlanner(llm_func=planner_model, model_profile=pinned["extract"]).plan(
        accepted.query,
        conversation_history=_HISTORY,
        schema=dict(_SCHEMA),
        current_image_descriptions=list(accepted.image_descriptions) or None,
    )
    answer_sent = [
        FastComposer(
            image_policy=answer_image_policy(),
            model_profile=pinned["query"],
        )
        .compose(
            accepted.query,
            Admission(),
            conversation_history=PriorTurns(_HISTORY, episodic_summary=summary),
            memory_text=memory,
        )
        .messages
    ]

    accepted_targets, executed_targets = built
    assert run.fast is not None and executed_targets is run.fast.targets
    for planner, generation in (accepted_targets, executed_targets):
        assert (planner.name, generation.name) == (FAST_PLANNER, FAST_GENERATION)
        assert planner.measure_input(_HISTORY, summary) == estimate_messages_tokens(planner_sent[0])
        assert generation.measure_input(_HISTORY, summary) == estimate_messages_tokens(
            answer_sent[0]
        )


def _no_input(messages: list[dict[str, Any]], projected_summary: str = "") -> int:
    """A target that measures no history, for tests about the acceptance limit alone."""
    del messages, projected_summary
    return 0


def test_fast_refuses_a_profile_that_cannot_hold_the_dynamic_reserve() -> None:
    """Fast keeps its full reserve with no history, so the reserve's floor decides admission.

    A 64,000-token window leaves a 48,000-token hard input limit against the 40,000-token
    reserve this profile keeps — every profile keeps at least the flat charge it had before the
    reserve became a floor — so the Fast envelope is negative and an explicit Fast request is
    refused rather than served with a shrunk reserve. A caller resolves that by asking for
    Research or choosing a larger model; the same window's Research trigger keeps 8,000 tokens
    of history, which is why Research still serves it.
    """
    small = ModelProfile(context_window_tokens=64_000, max_output_tokens=16_000)
    target = HistoryProjectionTarget(
        FAST_PLANNER,
        small,
        _no_input,
        proactive_compaction=True,
        require_full_dynamic_reserve=True,
    )

    assert CONTEXT_POLICY.hard_input_limit(small) == 48_000
    assert CONTEXT_POLICY.dynamic_context_reserve(small) == 40_000
    assert target.acceptance_limit(CONTEXT_POLICY) == -12_000
    with pytest.raises(HistoryProjectionOverflowError, match="acceptance limit is -12000"):
        project_history([], targets=(target,))

    research = HistoryProjectionTarget(
        RESEARCH_PLANNER,
        small,
        _no_input,
        proactive_compaction=True,
    )
    assert research.acceptance_limit(CONTEXT_POLICY) == 8_000
