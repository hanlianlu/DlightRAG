# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Responses wire of a load (ADR 0137): the exact ``tools`` and ``input`` sent, and what a
load the model made is once it has come in."""

import json
from typing import Any

import httpx2
import pytest

from dlightrag.engine.agent.run.tool_loading import (
    OnDemandTools,
    load_tools_declaration,
    place_loaded,
)
from dlightrag.engine.ai.messages import (
    AssistantTurn,
    ToolCall,
    ToolDefinition,
    tool_call_message,
)
from dlightrag.engine.ai.providers.openai_response import (
    _validate_finalized_item,
    response_input,
)
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import ModelSettings
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.ai.tool_loading import can_load_tools
from dlightrag.engine.ai.tool_model import ToolModel
from tests.unit.test_provider_attachment_contract import (
    _openai_response_json,
    bind_mock_http,
)

_SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}}}
_ALPHA = ToolDefinition("alpha", "Alpha does one thing.", _SCHEMA)
_PLAIN = ToolDefinition("plain", "Plain does another.", _SCHEMA)
_LOADER = load_tools_declaration().definition
_QUESTION = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
_FUNCTION_ALPHA = {
    "type": "function",
    "name": "alpha",
    "description": "Alpha does one thing.",
    "parameters": _SCHEMA,
    "strict": False,
}


def _settings(**overrides: Any) -> ModelSettings:
    values = {
        "model": "deepseek-flash",
        "base_url": "https://api.deepseek.com",
        "api_family": "response",
        "api_key": "test-key",
        **overrides,
    }
    return ModelSettings(**values)


@pytest.mark.parametrize(
    ("overrides", "can"),
    [
        ({}, True),
        ({"api_family": "chat_completion"}, False),
        ({"base_url": "https://gateway.example/v1"}, False),
        ({"model": "deepseek-v4-pro"}, False),
    ],
)
def test_only_a_compared_model_on_its_vendors_responses_wire_loads(
    overrides: dict[str, Any], can: bool
) -> None:
    assert can_load_tools(_settings(**overrides)) is can


def _search_call(call_id: str, *names: str, item_id: str = "tsc_1") -> dict[str, Any]:
    return {
        "id": item_id,
        "type": "tool_search_call",
        "execution": "client",
        "call_id": call_id,
        "status": "completed",
        "arguments": {"names": list(names)},
    }


def _completed(*output: dict[str, Any]) -> dict[str, Any]:
    return {**_openai_response_json(), "output": list(output)}


def _sse(response: dict[str, Any], *, deltas: bool) -> bytes:
    (item,) = response["output"]
    events: list[dict[str, Any]] = [
        {"type": "response.output_item.added", "output_index": 0, "item": item}
    ]
    if deltas:
        # A wire may stream the arguments as it does a function's, in the model's own spelling.
        events += [
            {
                "type": "response.function_call_arguments.delta",
                "item_id": item["id"],
                "output_index": 0,
                "delta": json.dumps(item["arguments"], indent=1),
            },
        ]
    events += [
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": response},
    ]
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(event | {'sequence_number': number})}\n\n"
        for number, event in enumerate(events)
    ).encode()


async def _turn(
    response: dict[str, Any],
    *,
    messages: list[dict[str, Any]] = _QUESTION,
    streamed: bool = False,
    deltas: bool = False,
) -> tuple[AssistantTurn, dict[str, Any]]:
    """One turn of the real model over ``response``, and the request body it sent."""
    bodies: list[dict[str, Any]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        if not streamed:
            return httpx2.Response(200, json=response)
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(response, deltas=deltas),
        )

    model = ToolModel(
        _settings(), scheduler=ModelScheduler(max_concurrency=1), telemetry=NOOP_TELEMETRY
    )
    bind_mock_http(model._provider, answer)

    async def discard(_text: str) -> None:
        return None

    try:
        if streamed:
            turn = await model.stream_turn(
                messages=messages, tools=[_PLAIN, _LOADER], emit_text=discard
            )
        else:
            turn = await model(messages=messages, tools=[_PLAIN, _LOADER])
    finally:
        await model.aclose()
    return turn, bodies[0]


def _answered(turn: AssistantTurn, *results: str, error: bool = False) -> list[dict[str, Any]]:
    """The transcript a turn's calls leave, each answered with ``results``."""
    return [
        {
            "role": "assistant",
            "content": turn.text,
            "tool_calls": [tool_call_message(call) for call in turn.tool_calls],
            "provider_state": turn.provider_state,
        },
        *(
            {"role": "tool", "tool_call_id": call.id, "content": said, "is_error": error}
            for call, said in zip(turn.tool_calls, results, strict=True)
        ),
    ]


@pytest.mark.parametrize(
    ("streamed", "deltas"),
    [(False, False), (True, False), (True, True)],
    ids=["whole", "streamed", "streamed with argument deltas"],
)
async def test_a_load_comes_in_as_an_ordinary_call_and_goes_back_in_the_wires_form(
    streamed: bool, deltas: bool
) -> None:
    turn, first = await _turn(
        _completed(_search_call("call_load", "alpha")), streamed=streamed, deltas=deltas
    )

    assert first["tools"] == [
        {
            "type": "function",
            "name": "plain",
            "description": "Plain does another.",
            "parameters": _SCHEMA,
            "strict": False,
        },
        {
            "type": "tool_search",
            "execution": "client",
            "description": _LOADER.description,
            "parameters": _LOADER.parameters,
        },
    ]
    assert first["input"] == [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    assert turn.tool_calls == (ToolCall("call_load", "load_tools", {"names": ["alpha"]}),)
    stored = turn.provider_state["payload"]["response_replay"]["items"]  # type: ignore[index]
    assert stored == [
        {
            "type": "function_call",
            "call_id": "call_load",
            "name": "load_tools",
            "arguments": '{"names":["alpha"]}',
            "status": "completed",
        }
    ]
    # An older release reads what is stored: it is one of the three types it replays.
    for item in stored:
        _validate_finalized_item(item)

    transcript = [*_QUESTION, *_answered(turn, "Loaded: alpha.")]
    _next, second = await _turn(
        _openai_response_json(), messages=place_loaded(transcript, OnDemandTools((_ALPHA,)))
    )

    assert second["input"][2:] == [
        {
            "type": "tool_search_call",
            "call_id": "call_load",
            "execution": "client",
            "arguments": {"names": ["alpha"]},
        },
        {
            "type": "tool_search_output",
            "call_id": "call_load",
            "execution": "client",
            "tools": [_FUNCTION_ALPHA],
        },
    ]
    assert second["tools"] == first["tools"]


def _plain_load(call_id: str, names: list[str], said: str, *, error: bool) -> list[dict[str, Any]]:
    turn = AssistantTurn("", (ToolCall(call_id, "load_tools", {"names": names}),), "tool_use")
    return _answered(turn, said, error=error)


def _as_plain_call(call_id: str, names: list[str], said: str) -> list[dict[str, Any]]:
    return [
        {
            "type": "function_call",
            "call_id": call_id,
            "name": "load_tools",
            "arguments": json.dumps({"names": names}, separators=(",", ":")),
        },
        {"type": "function_call_output", "call_id": call_id, "output": said},
    ]


def test_a_load_that_brings_nothing_stays_a_call_with_its_words() -> None:
    loads = [
        ("c1", ["alpha"], "Loaded: alpha.", False),
        # Loaded twice, declared already, no such name, and no longer held by the Session.
        ("c2", ["alpha"], "Loaded: alpha.", False),
        ("c3", ["plain"], "Declared already, call it: plain.", False),
        ("c4", ["nope"], "Not in the list: nope.", True),
        ("c5", ["gone"], "Loaded: gone.", False),
    ]
    messages = [*_QUESTION]
    for call_id, names, said, error in loads:
        messages += _plain_load(call_id, names, said, error=error)

    items = response_input(place_loaded(messages, OnDemandTools((_ALPHA,))))[2:]

    assert [item["type"] for item in items[:2]] == ["tool_search_call", "tool_search_output"]
    assert items[2:] == [
        item
        for call_id, names, said, _error in loads[1:]
        for item in _as_plain_call(call_id, names, said)
    ]


def test_with_no_loader_the_same_history_is_plain_calls_only() -> None:
    messages = [*_QUESTION, *_plain_load("c1", ["alpha"], "Loaded: alpha.", error=False)]

    assert response_input(place_loaded(messages, OnDemandTools()))[2:] == _as_plain_call(
        "c1", ["alpha"], "Loaded: alpha."
    )
