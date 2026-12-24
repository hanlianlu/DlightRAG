# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""An inquiry through its own interface: a question, a model that keeps to a script, and what comes of it."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

import pytest
from pydantic import BaseModel, ConfigDict

from dlightrag.engine.agent.inquiry import InquiryFailed, InquiryUnanswered, inquire
from dlightrag.engine.agent.session import runtime as session_runtime
from dlightrag.engine.agent.session.runtime import AgentOperationCancelled
from dlightrag.engine.agent.tools.contracts import (
    AgentTool,
    ToolDeclaration,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.ai.messages import AssistantTurn
from dlightrag.engine.dependencies import ProviderUnavailableError
from tests.support.scripted_model import ScriptedModel, call

PAGES = {1: "ACME PLC. Annual report", 2: "Total assets 900"}


class Assets(BaseModel):
    model_config = ConfigDict(strict=True)

    quote: str
    value: int


class OpenPage(BaseModel):
    page: int


ANSWER = {"quote": "Total assets 900", "value": 900}


async def _open(arguments: BaseModel, _runtime: ToolRuntime) -> ToolResult:
    page = OpenPage.model_validate(arguments.model_dump()).page
    if page not in PAGES:
        raise ValueError(f"the report has no page {page}")
    return ToolResult.text(PAGES[page])


OPEN_PAGE = ToolDeclaration("open_page", "Read one page.", OpenPage, read_only=True).bind(_open)


def printed(answer: Assets) -> int:
    if answer.quote not in PAGES[2]:
        raise ValueError(f"the report does not print {answer.quote!r}")
    return answer.value


async def asked(
    model: ScriptedModel,
    *,
    tools: Sequence[AgentTool] = (OPEN_PAGE,),
    settle: Callable[[Assets], int] = printed,
    **limits: int,
) -> int:
    return await inquire(
        model,
        system="Read the report.",
        question="What are its total assets?",
        answer=Assets,
        settle=settle,
        tools=tools,
        **limits,
    )


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(session_runtime, "_retry_backoff_seconds", lambda **_: 0.0)


async def test_the_model_looks_and_then_answers_in_the_shape_every_request_states() -> None:
    model = ScriptedModel([call("open_page", page=1), call("open_page", page=2)], ANSWER)
    assert await asked(model) == 900
    assert model.asked[-1].shown == list(PAGES.values())
    for request in model.asked:
        assert request.structured_output is not None and request.structured_output.schema is Assets
        assert [tool.name for tool in request.tools] == ["open_page"]
        assert request.tool_choice == "auto"


async def test_an_answer_that_is_refused_goes_back_with_the_reason_after_all_that_was_said() -> (
    None
):
    "A provider's prompt cache keeps the longest front two requests share."
    model = ScriptedModel(
        call("open_page", page=2),
        ANSWER | {"quote": "Assets 900"},
        ANSWER | {"value": "900"},
        "```json\n" + json.dumps(ANSWER) + "\n```",
    )
    assert await asked(model) == 900
    for earlier, later in zip(model.asked, model.asked[1:], strict=False):
        assert later.messages[: len(earlier.messages)] == earlier.messages
    unprinted, unfit = model.asked[-1].errors
    assert "the report does not print 'Assets 900'" in unprinted
    assert "does not fit its schema: value: Input should be a valid integer" in unfit


async def test_a_reply_cut_off_at_its_limit_is_no_answer_however_whole_it_looks() -> None:
    model = ScriptedModel(AssistantTurn(json.dumps(ANSWER), (), "length"), ANSWER)
    assert await asked(model, tools=()) == 900
    assert "cut off at its output limit" in model.asked[-1].errors[0]


async def test_an_answer_never_put_right_is_no_answer_and_says_what_was_wrong_last() -> None:
    model = ScriptedModel(ANSWER | {"quote": "Assets 900"})
    with pytest.raises(InquiryUnanswered, match="does not print 'Assets 900'"):
        await asked(model, tools=(), repairs=2)
    assert len(model.asked) == 3


async def test_the_last_turn_is_one_without_tools_and_looks_that_never_end_are_no_answer() -> None:
    model = ScriptedModel(call("open_page", page=1), call("open_page", page=2), ANSWER)
    assert await asked(model, max_turns=2) == 900
    assert [request.tool_choice for request in model.asked] == ["auto", "auto", "none"]

    looking = ScriptedModel(*[call("open_page", page=n) for n in (1, 2, 1)])
    with pytest.raises(InquiryUnanswered, match="2-turn ceiling"):
        await asked(looking, max_turns=2)


async def test_a_look_that_fails_is_told_and_the_question_goes_on() -> None:
    model = ScriptedModel(call("open_page", page=9), call("open_page", page=2), ANSWER)
    assert await asked(model) == 900
    assert "the report has no page 9" in model.asked[-1].errors[0]


class _Refusal(Exception):
    "A provider's refusal of a request, as its SDK raises one."

    def __init__(self, status_code: int, message: str = "no") -> None:
        super().__init__(message)
        self.status_code = status_code


async def test_a_question_that_could_not_be_put_is_told_from_one_without_an_answer() -> None:
    for refusal, said in (
        (_Refusal(402), "HTTP 402"),
        (_Refusal(400, "maximum context length is 100 tokens"), "over its context window"),
    ):
        refused = ScriptedModel(refusal)
        with pytest.raises(InquiryFailed, match=said):
            await asked(refused)
        assert len(refused.asked) == 1

    assert await asked(ScriptedModel(ConnectionError("down"), ANSWER)) == 900
    down = ScriptedModel(ConnectionError("down"))
    with pytest.raises(ProviderUnavailableError):
        await asked(down)
    assert len(down.asked) == 2


async def test_a_host_that_stops_the_model_ends_the_question_with_its_own_reason() -> None:
    spent = AgentOperationCancelled(RuntimeError("the day's calls are spent"))
    model = ScriptedModel(call("open_page", page=2), spent)
    with pytest.raises(AgentOperationCancelled, match="the day's calls are spent"):
        await asked(model)
    assert len(model.asked) == 2


async def test_a_defect_of_the_caller_is_no_refusal_of_the_answer() -> None:
    def broken(answer: Assets) -> int:
        return {}[answer.quote]

    with pytest.raises(KeyError):
        await asked(ScriptedModel(ANSWER), settle=broken)
