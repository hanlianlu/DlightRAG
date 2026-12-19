# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""One budget rule for the model calls an Answer Run is accepted under."""

from collections.abc import Mapping
from typing import Any, cast

import pytest

from dlightrag.agent_modules.profile_memory.memory import reserved_auto_recall_text
from dlightrag.application.answer.execution.acceptance import (
    AGENT_SEED,
    PLANNER,
    AgentSeed,
    AnswerHistoryBudget,
    accept_history,
    reserved_memory_text,
)
from dlightrag.engine.agent.run.errors import RunInputOverflowError
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.settings import CHAT_MODEL_SELECTORS, ChatModelSelector
from dlightrag.engine.rag.retrieval.planner import RetrievalPlanner

_EXTRACT = ModelProfile(context_window_tokens=64_000, max_output_tokens=8_000)
_QUERY = ModelProfile(context_window_tokens=200_000, max_output_tokens=16_000)
_SCHEMA = {"author": {"type": "string"}}
_HISTORY = [
    {"role": "user", "content": "What did the filing say about revenue?"},
    {"role": "assistant", "content": "Revenue grew eleven percent year over year."},
]


def _profiles(**overrides: ModelProfile) -> dict[ChatModelSelector, ModelProfile]:
    profiles: dict[ChatModelSelector, ModelProfile] = {
        role: ModelProfile(context_window_tokens=128_000) for role in CHAT_MODEL_SELECTORS
    }
    profiles.update({"extract": _EXTRACT, "query": _QUERY})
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


def _budget(
    planning: _Planning,
    *,
    profiles: Mapping[ChatModelSelector, ModelProfile] | None = None,
    memory_text: str = "",
    timezone: str | None = None,
) -> AnswerHistoryBudget:
    return AnswerHistoryBudget(
        query="Summarize the filing",
        profiles=profiles or _profiles(),
        planner_for=lambda profile: planning.planner_for(None, profile),
        schema=dict(_SCHEMA),
        image_descriptions=("Image 1: a revenue chart",),
        memory_text=memory_text,
        timezone=timezone,
    )


def _seed() -> AgentSeed:
    return AgentSeed(
        tools=(), sections=(), query_images=None, resource_manifest=(), image_budget=None
    )


def test_the_planner_and_the_agents_first_request_are_measured_on_their_own_models() -> None:
    planning = _Planning()

    planner, first_request = _budget(planning).targets(_seed())

    assert (planner.name, planner.profile, planner.proactive_compaction) == (
        PLANNER,
        _EXTRACT,
        False,
    )
    assert (first_request.name, first_request.profile) == (AGENT_SEED, _QUERY)
    # Only the agent's own request compacts ahead of its trigger.
    assert first_request.proactive_compaction
    # The planner is measured over the schema retrieval uses, and keeps the query as stated.
    assert planning.calls == [
        (
            _EXTRACT,
            {
                "query": "Summarize the filing",
                "schema": _SCHEMA,
                "current_image_descriptions": ["Image 1: a revenue chart"],
            },
        )
    ]


def test_the_reserved_memory_block_is_part_of_what_the_agents_first_request_sends() -> None:
    with_memory = _budget(_Planning(), memory_text="remembered").targets(_seed())[1]
    without_memory = _budget(_Planning()).targets(_seed())[1]

    assert with_memory.measure_input([], "") > without_memory.measure_input([], "")


def test_the_zone_a_request_named_is_part_of_what_the_agents_first_request_sends() -> None:
    zoned = _budget(_Planning(), timezone="America/Argentina/Buenos_Aires").targets(_seed())[1]
    bare = _budget(_Planning()).targets(_seed())[1]

    # The clock line states the owner's time as well as UTC, so the request is the longer for it.
    assert zoned.measure_input([], "") > bare.measure_input([], "")


@pytest.mark.parametrize(
    ("recorded", "reserves"),
    [
        pytest.param({"profile_memory_enabled": True}, True, id="memory-on"),
        pytest.param({}, True, id="memory-unrecorded"),
        pytest.param({"profile_memory_enabled": False}, False, id="memory-off"),
    ],
)
def test_acceptance_reserves_the_memory_it_recorded(
    recorded: dict[str, Any], reserves: bool
) -> None:
    accepted = reserved_memory_text(enabled=recorded.get("profile_memory_enabled", True))

    assert accepted == (reserved_auto_recall_text() if reserves else "")


def test_the_newest_history_every_call_accepts_is_kept() -> None:
    accepted = accept_history(_budget(_Planning()), history=_HISTORY, seed=_seed())

    assert [dict(message) for message in accepted.history] == _HISTORY
    assert accepted.episodic_summary == ""


def test_a_caller_summary_travels_with_the_accepted_history() -> None:
    budget = _budget(_Planning())
    budget = AnswerHistoryBudget(
        query=budget.query,
        profiles=budget.profiles,
        planner_for=budget.planner_for,
        schema=budget.schema,
        episodic_summary="Earlier conversation: the filing is for 2025.",
    )

    accepted = accept_history(budget, history=_HISTORY, seed=_seed())

    assert accepted.episodic_summary == "Earlier conversation: the filing is for 2025."


def test_a_request_whose_fixed_part_cannot_fit_a_call_is_refused_by_that_calls_name() -> None:
    tiny = ModelProfile(context_window_tokens=1_100, max_output_tokens=100)
    budget = _budget(_Planning(), profiles=_profiles(extract=tiny))

    with pytest.raises(RunInputOverflowError, match=f"^{PLANNER} fixed input"):
        accept_history(budget, history=_HISTORY, seed=_seed())


def test_the_agents_first_request_that_cannot_fit_is_refused_by_its_name() -> None:
    tiny = ModelProfile(context_window_tokens=1_100, max_output_tokens=100)
    budget = _budget(_Planning(), profiles=_profiles(query=tiny))

    with pytest.raises(RunInputOverflowError, match=f"^{AGENT_SEED} fixed input"):
        accept_history(budget, history=_HISTORY, seed=_seed())
