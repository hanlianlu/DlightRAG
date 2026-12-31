# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A request that still names an Answer mode, as every Run of the release before this one could.

The upgrade notes (Operations, "Upgrading From The Previous Release") promise where it is refused
and where it is read past, so a caller of the old release knows which of its requests still work.
"""

from typing import cast

import pytest
from mcp.types import CallToolResult
from pydantic import ValidationError

from dlightrag.adapters.http.rest.models import AnswerRequest as RestAnswerRequest
from dlightrag.adapters.http.schedules import ScheduleEdit, ScheduleInput
from dlightrag.adapters.mcp import server as mcp_server
from dlightrag.adapters.mcp.contracts import AnswerInput
from dlightrag.agent_modules.schedules.tools import CreateScheduleArgs, UpdateScheduleArgs
from tests.unit.test_web_answer_requests import (  # pyright: ignore[reportPrivateUsage]
    _parsed_timezone,  # pyright: ignore[reportPrivateUsage]
)


def test_rest_and_mcp_answer_inputs_refuse_a_mode() -> None:
    for model in (RestAnswerRequest, AnswerInput):
        with pytest.raises(ValidationError):
            model.model_validate({"query": "q", "mode": "fast"})


async def test_the_mcp_answer_tool_offers_no_mode_and_the_server_rejects_the_argument() -> None:
    tool = next(tool for tool in await mcp_server.mcp_app.list_tools() if tool.name == "answer")

    assert "mode" not in tool.input_schema["properties"]
    rejected = cast(
        CallToolResult, await mcp_server.mcp_app.call_tool("answer", {"query": "q", "mode": "fast"})
    )
    assert rejected.is_error is True
    assert "Unexpected argument(s) for answer: mode" in str(rejected.content)


async def test_the_web_refuses_a_mode_in_json_and_reads_past_it_in_a_form() -> None:
    json_status, _ = await _parsed_timezone(json_body={"mode": "fast"})
    form_status, _ = await _parsed_timezone(form={"mode": "fast"})

    assert (json_status, form_status) == (422, 200)


def test_a_schedule_made_or_edited_over_http_refuses_a_mode() -> None:
    new = {
        "name": "n",
        "prompt": "p",
        "workspaces": ["w"],
        "zone": "UTC",
        "cron": "0 9 * * *",
    }
    for model, body in ((ScheduleInput, new), (ScheduleEdit, {"name": "n"})):
        model.model_validate(body)
        with pytest.raises(ValidationError):
            model.model_validate({**body, "mode": "fast"})


def test_the_arguments_of_the_agents_schedule_tools_refuse_a_mode() -> None:
    with pytest.raises(ValidationError):
        CreateScheduleArgs.model_validate(
            {
                "name": "n",
                "prompt": "p",
                "when": {"zone": "UTC", "cron": "0 9 * * *"},
                "mode": "fast",
            }
        )
    with pytest.raises(ValidationError):
        UpdateScheduleArgs.model_validate({"schedule_id": "s", "name": "n", "mode": "fast"})
