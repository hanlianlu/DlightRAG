# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The zone of whoever asks: a request names it, the Run keeps it, and the Runs nobody submits take it.

It is a fact of the turn, so nothing here is a setting: no owner holds one, and a request that names
none is stated in UTC alone.
"""

from __future__ import annotations

import inspect
from typing import Any
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch

import pytest
from pydantic import ValidationError

from dlightrag.adapters.http.rest.models import AnswerRequest as RestAnswerRequest
from dlightrag.adapters.http.rest.routes.answer_runs import _service_request
from dlightrag.adapters.mcp import server as mcp_server
from dlightrag.adapters.mcp.contracts import AnswerInput
from dlightrag.adapters.mcp.tools.answer_runs import answer_tool
from dlightrag.application.answer.client_contracts import (
    AnswerRequestContract,
    normalize_answer_timezone,
    normalize_reported_timezone,
)
from dlightrag.application.answer.execution.input import AnswerRunInput, AnswerRunRequest
from dlightrag.application.answer.records.envelope import accepted_input_envelope
from dlightrag.engine.runtime.records import RunCreation, run_request_fingerprint
from tests.support.answer_service import (
    ANSWER_OWNER,
    FakeRunStore,
    answer_run_request,
    build_answer_service,
    run_record,
)
from tests.support.callers import ANONYMOUS


def test_a_zone_is_an_iana_name_as_the_database_spells_it() -> None:
    for name in ("Asia/Shanghai", "America/New_York", "UTC", "Europe/London"):
        assert normalize_answer_timezone(name) == name
    # What browsers report for zones whose current name is another: known, as the image lacks them.
    for legacy in ("Asia/Calcutta", "Asia/Saigon", "Europe/Kiev", "Asia/Katmandu"):
        assert normalize_answer_timezone(legacy) == legacy
    assert normalize_answer_timezone(" Asia/Tokyo ") == "Asia/Tokyo"
    # No zone is spelled as an absent, empty or blank value.
    assert normalize_answer_timezone(None) is None
    assert normalize_answer_timezone("") is None
    assert normalize_answer_timezone("  ") is None
    # Anything else is refused and never guessed at: offsets, abbreviations, other case, a path.
    for refused in ("Mars/Olympus", "+08:00", "CST", "GMT+8", "asia/shanghai", "../etc/passwd", 8):
        with pytest.raises(ValueError, match="timezone"):
            normalize_answer_timezone(refused)


def test_every_public_transport_accepts_a_zone_and_refuses_what_is_none() -> None:
    for model in (AnswerRequestContract, RestAnswerRequest, AnswerInput):
        assert model.model_validate({"query": "q", "timezone": "Asia/Shanghai"}).timezone == (
            "Asia/Shanghai"
        )
        assert model.model_validate({"query": "q"}).timezone is None
        with pytest.raises(ValidationError):
            model.model_validate({"query": "q", "timezone": "Mars/Olympus"})
        with pytest.raises(ValidationError):
            model.model_validate({"query": "q", "timezone": "x" * 65})
        # Empty and blank are no zone given, the same as none: not a refusal on one transport and
        # an omission on another.
        for blank in ("", "  "):
            assert model.model_validate({"query": "q", "timezone": blank}).timezone is None
    assert inspect.signature(answer_tool).parameters["timezone"].default is None


def test_the_rest_request_is_projected_with_its_zone() -> None:
    body = RestAnswerRequest.model_validate({"query": "q", "timezone": "Europe/Paris"})

    assert _service_request(body, [], workspaces=["w"]).timezone == "Europe/Paris"
    assert (
        _service_request(
            RestAnswerRequest.model_validate({"query": "q"}), [], workspaces=["w"]
        ).timezone
        is None
    )


async def test_the_mcp_answer_tool_passes_its_zone_to_the_run() -> None:
    application = MagicMock()
    application.config.answer.generation.max_attachments = 6
    application.answers.runs.create = AsyncMock(
        return_value=RunCreation(run=run_record(), replayed=False)
    )
    with (
        patch.object(mcp_server, "_ensure_application", AsyncMock(return_value=application)),
        patch.object(
            mcp_server, "_resolve_authorized_query_workspaces", AsyncMock(return_value=["w"])
        ),
        patch.object(mcp_server, "_owner_id", return_value=ANSWER_OWNER),
        patch.object(mcp_server, "_run_descriptor", return_value={}),
        patch("dlightrag.adapters.mcp.tools.answer_runs.current_request_scope"),
    ):
        # Called as a function, a parameter with no argument holds its Field, so the rest are named.
        await answer_tool(query="q", attachments=[], history=None, timezone="Asia/Shanghai")

    awaited = application.answers.runs.create.await_args
    assert awaited is not None and awaited.kwargs["request"].timezone == "Asia/Shanghai"


async def test_a_zone_is_pinned_with_the_run_and_kept_in_the_record_that_outlives_it() -> None:
    store = FakeRunStore()
    service = build_answer_service(store=store)

    for zone in ("Asia/Shanghai", None):
        await service.runs.create(
            request=answer_run_request(timezone=zone), owner_id=ANSWER_OWNER, caller=ANONYMOUS
        )

    zoned, bare = store.created
    # The execution input holds it, and says none where there is none.
    assert zoned["prepared_input"]["timezone"] == "Asia/Shanghai"
    assert bare["prepared_input"]["timezone"] is None
    assert AnswerRunInput.from_request(zoned["prepared_input"]).timezone == "Asia/Shanghai"
    assert AnswerRunInput.from_request(bare["prepared_input"]).timezone is None
    # The terminal-surviving record carries it where a zone was named, and has no key where not.
    assert zoned["envelope"].accepted_input["timezone"] == "Asia/Shanghai"
    assert "timezone" not in bare["envelope"].accepted_input
    assert accepted_input_envelope({"timezone": "Asia/Tokyo"})["timezone"] == "Asia/Tokyo"


async def test_acceptance_measures_the_request_the_run_will_send_in_the_zone_it_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.application.answer.service import runs

    budgets: list[Any] = []
    accept_history = runs.accept_history

    def spy(budget: Any, **kwargs: Any) -> Any:
        budgets.append(budget)
        return accept_history(budget, **kwargs)

    monkeypatch.setattr(runs, "accept_history", spy)
    service = build_answer_service(store=FakeRunStore())

    for zone in ("Asia/Shanghai", None):
        await service.runs.create(
            request=answer_run_request(timezone=zone), owner_id=ANSWER_OWNER, caller=ANONYMOUS
        )

    assert [budget.timezone for budget in budgets] == ["Asia/Shanghai", None]


def test_another_zone_is_another_request_for_a_keyed_replay() -> None:
    def fingerprint(zone: str | None) -> str:
        return run_request_fingerprint(
            AnswerRunRequest(query="q", workspaces=("w",), timezone=zone).as_request()
        )

    assert fingerprint("Asia/Shanghai") != fingerprint("America/New_York")
    assert fingerprint("Asia/Shanghai") != fingerprint(None)
    assert fingerprint("Asia/Shanghai") == fingerprint("Asia/Shanghai")


async def test_what_continues_a_run_is_asked_from_the_zone_its_parent_was() -> None:
    def parent(zone: str | None) -> Any:
        accepted: dict[str, Any] = {
            "query": "parent question",
            "workspaces": ["finance"],
            "agent_session_id": "0199a0a0-0000-7000-8000-000000000099",
            "agent_lane_id": "main",
        }
        if zone is not None:
            accepted["timezone"] = zone
        return run_record(
            status="succeeded", result={"answer": "parent answer"}, accepted_input=accepted
        )

    for zone in ("Asia/Shanghai", None):
        service = build_answer_service(store=FakeRunStore(run=parent(zone)))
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
            assert create.await_args.kwargs["request"].timezone == zone


def test_a_zone_a_browser_reports_is_dropped_where_this_server_does_not_know_it() -> None:
    assert normalize_reported_timezone("Asia/Shanghai") == "Asia/Shanghai"
    assert normalize_reported_timezone(" Asia/Calcutta ") == "Asia/Calcutta"
    for unknown in ("Etc/Unknown", "Mars/Olympus", "+08:00", "CST", "asia/shanghai"):
        assert normalize_reported_timezone(unknown) is None
    for none in (None, "", "  "):
        assert normalize_reported_timezone(none) is None
    # What is no text is no browser's report, and stays a refusal.
    with pytest.raises(ValueError, match="timezone"):
        normalize_reported_timezone(8)
