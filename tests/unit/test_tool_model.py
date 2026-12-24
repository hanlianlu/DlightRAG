# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for the optional query-role tool model."""

import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, nullcontext
from typing import Any, cast
from unittest.mock import AsyncMock

import httpx2
import pytest
from pydantic import BaseModel

from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.messages import AssistantTurn, ToolDefinition
from dlightrag.engine.ai.providers.base import is_provider_thinking_history_rejection
from dlightrag.engine.ai.reasoning import ReasoningLevels, ReasoningProfile
from dlightrag.engine.ai.replay import bind_provider_replay
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import ModelSettings
from dlightrag.engine.ai.structured import StructuredOutput
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.ai.tool_model import ToolModel
from tests.unit.test_gemini_interactions import _bind as _bind_gemini
from tests.unit.test_gemini_interactions import _Gemini, _streamed_text
from tests.unit.test_provider_attachment_contract import _HttpCapture, bind_mock_http


async def test_ai_tool_model_accepts_settings_and_owns_provider(monkeypatch) -> None:
    provider = AsyncMock()
    provider.complete_tool_turn.return_value = AssistantTurn(
        text="done",
        tool_calls=(),
        stop_reason="stop",
    )
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: provider,
    )
    model = ToolModel(
        ModelSettings(
            provider="openai",
            model="query-model",
            model_kwargs={"reasoning": {"enabled": False}},
            agentic_model_kwargs={"reasoning": {"enabled": True}},
        ),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )

    turn = await model(messages=[{"role": "user", "content": "q"}], tools=[])
    await model.aclose()

    assert turn.text == "done"
    assert provider.complete_tool_turn.await_args.kwargs["model_kwargs"] == {
        "reasoning": {"enabled": True}
    }
    assert provider.complete_tool_turn.await_args.kwargs["max_tokens"] is None
    provider.aclose.assert_awaited_once()


@pytest.mark.parametrize("marks", [True, False])
async def test_only_a_wire_that_caches_by_marker_is_told_where_the_stable_prefix_ends(
    monkeypatch, marks: bool
) -> None:
    """A wire that caches by the bytes it is sent is sent nothing new: its request is what it was."""
    provider = AsyncMock()
    provider.marks_cache_prefix = marks
    provider.complete_tool_turn.return_value = AssistantTurn(
        text="done", tool_calls=(), stop_reason="stop"
    )
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: provider,
    )
    model = ToolModel(
        ModelSettings(provider="anthropic", model="query-model"),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )

    await model(messages=[{"role": "user", "content": "q"}], tools=[], stable_prefix=1)

    assert ("stable_prefix" in provider.complete_tool_turn.await_args.kwargs) is marks
    if marks:
        assert provider.complete_tool_turn.await_args.kwargs["stable_prefix"] == 1


async def test_tool_model_routes_streaming_turns_through_the_provider(monkeypatch) -> None:
    provider = AsyncMock()

    async def complete_streaming(*_args: object, **kwargs: Any) -> AssistantTurn:
        await kwargs["emit_text"]("live")
        return AssistantTurn(text="live", tool_calls=(), stop_reason="stop")

    provider.complete_tool_turn_streaming.side_effect = complete_streaming
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: provider,
    )
    model = ToolModel(
        _query_settings(), scheduler=ModelScheduler(max_concurrency=1), telemetry=NOOP_TELEMETRY
    )
    emitted: list[str] = []

    async def emit_text(text: str) -> None:
        emitted.append(text)

    turn = await model.stream_turn(
        messages=[{"role": "user", "content": "q"}],
        tools=[],
        emit_text=emit_text,
    )

    assert turn.text == "live"
    assert emitted == ["live"]
    provider.complete_tool_turn_streaming.assert_awaited_once()
    provider.complete_tool_turn.assert_not_awaited()


async def test_stream_turn_forwards_reasoning_deltas_to_the_provider(monkeypatch) -> None:
    provider = AsyncMock()

    async def complete_streaming(*_args: object, **kwargs: Any) -> AssistantTurn:
        await kwargs["emit_text"]("live")
        await kwargs["emit_reasoning"]("thinking")
        return AssistantTurn(text="live", reasoning="thinking", tool_calls=(), stop_reason="stop")

    provider.complete_tool_turn_streaming.side_effect = complete_streaming
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: provider,
    )
    model = ToolModel(
        _query_settings(), scheduler=ModelScheduler(max_concurrency=1), telemetry=NOOP_TELEMETRY
    )
    emitted: list[str] = []
    reasoned: list[str] = []

    async def emit_text(text: str) -> None:
        emitted.append(text)

    async def emit_reasoning(text: str) -> None:
        reasoned.append(text)

    turn = await model.stream_turn(
        messages=[{"role": "user", "content": "q"}],
        tools=[],
        emit_text=emit_text,
        emit_reasoning=emit_reasoning,
    )

    assert turn.reasoning == "thinking"
    assert emitted == ["live"]
    assert reasoned == ["thinking"]
    kwargs = provider.complete_tool_turn_streaming.await_args.kwargs
    assert kwargs["emit_text"] is emit_text
    assert kwargs["emit_reasoning"] is emit_reasoning


async def test_stream_turn_omits_an_absent_reasoning_callback(monkeypatch) -> None:
    provider = AsyncMock()
    provider.complete_tool_turn_streaming.return_value = AssistantTurn(
        text="live", tool_calls=(), stop_reason="stop"
    )
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: provider,
    )
    model = ToolModel(
        _query_settings(), scheduler=ModelScheduler(max_concurrency=1), telemetry=NOOP_TELEMETRY
    )

    async def emit_text(text: str) -> None:
        del text

    await model.stream_turn(
        messages=[{"role": "user", "content": "q"}],
        tools=[],
        emit_text=emit_text,
    )

    assert "emit_reasoning" not in provider.complete_tool_turn_streaming.await_args.kwargs


async def test_tool_model_error_states_what_failed(monkeypatch) -> None:
    class Observation:
        updates: list[dict[str, object]] = []

        def update(self, **kwargs: object) -> None:
            self.updates.append(kwargs)

    class Telemetry:
        observation = Observation()
        observations: list[tuple[str, dict[str, Any]]] = []

        def trace(self, **_kwargs: Any):
            return nullcontext()

        @asynccontextmanager
        async def observe(self, name: str, **kwargs: Any):
            self.observations.append((name, kwargs))
            yield self.observation

    provider = AsyncMock()
    provider.complete_tool_turn.side_effect = RuntimeError("echoed secret tool transcript")
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: provider,
    )
    model = ToolModel(
        _query_settings(),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=Telemetry(),
    )

    with pytest.raises(RuntimeError, match="secret tool transcript"):
        await model(messages=[{"role": "user", "content": "secret"}], tools=[])

    assert Telemetry.observation.updates == [
        {
            "level": "ERROR",
            "status_message": "echoed secret tool transcript",
            "error_type": "RuntimeError",
        }
    ]
    assert Telemetry.observations[0][0] == "generate-agent-turn"
    assert Telemetry.observations[0][1]["metadata"]["api_family"] == "chat_completion"


def _query_settings(
    *,
    model_kwargs: dict[str, object] | None = None,
    agentic_model_kwargs: dict[str, object] | None = None,
) -> ModelSettings:
    return ModelSettings(
        provider="openai",
        model="query-model",
        api_key="key",
        model_kwargs=model_kwargs or {},
        agentic_model_kwargs=agentic_model_kwargs or {},
    )


async def test_tool_model_passes_provider_settings_and_agentic_options(monkeypatch) -> None:
    seen: dict[str, object] = {}
    provider = AsyncMock()
    provider.complete_tool_turn.return_value = AssistantTurn(
        text="done",
        tool_calls=(),
        stop_reason="stop",
    )

    def get_provider(name: str, **kwargs):
        seen.update({"provider": name, **kwargs})
        return provider

    monkeypatch.setattr("dlightrag.engine.ai.providers.get_provider", get_provider)
    settings = ModelSettings(
        provider="openai",
        model="default-model",
        api_key="default-key",
        model_kwargs={"thinking": {"type": "disabled"}},
        agentic_model_kwargs={"thinking": {"type": "enabled"}},
    )

    model = ToolModel(
        settings, scheduler=ModelScheduler(max_concurrency=1), telemetry=NOOP_TELEMETRY
    )
    await model(messages=[{"role": "user", "content": "q"}], tools=[])

    assert seen["provider"] == "openai"
    assert seen["api_key"] == "default-key"
    assert seen["api_family"] == "chat_completion"
    await_args = provider.complete_tool_turn.await_args
    assert await_args is not None
    assert await_args.kwargs["model_kwargs"] == {"thinking": {"type": "enabled"}}


async def test_query_tool_model_owns_query_role_provider_and_closes_it(monkeypatch) -> None:
    provider = AsyncMock()
    provider.complete_tool_turn.return_value = AssistantTurn(
        text="done",
        tool_calls=(),
        stop_reason="stop",
    )
    seen: dict[str, object] = {}

    def get_provider(name: str, **kwargs):
        seen.update({"provider": name, **kwargs})
        return provider

    monkeypatch.setattr("dlightrag.engine.ai.providers.get_provider", get_provider)
    settings = ModelSettings(
        provider="openai",
        model="query-model",
        api_key="query-key",
        temperature=0.2,
        model_kwargs={"enable_thinking": False},
        agentic_model_kwargs={"enable_thinking": True},
    )
    model = ToolModel(
        settings, scheduler=ModelScheduler(max_concurrency=1), telemetry=NOOP_TELEMETRY
    )
    tool = ToolDefinition(name="search", description="Search.", parameters={"type": "object"})

    turn = await model(
        messages=[{"role": "user", "content": "q"}],
        tools=[tool],
        tool_choice="required",
        max_tokens=4096,
    )
    await model.aclose()

    assert turn.text == "done"
    assert seen["provider"] == "openai"
    assert seen["api_key"] == "query-key"
    provider.complete_tool_turn.assert_awaited_once_with(
        [{"role": "user", "content": "q"}],
        "query-model",
        tools=[tool],
        tool_choice="required",
        temperature=0.2,
        max_tokens=4096,
        model_kwargs={"enable_thinking": True},
    )
    assert settings.model_kwargs == {"enable_thinking": False}
    provider.aclose.assert_awaited_once()


async def test_query_tool_model_streams_final_text_through_owned_provider(monkeypatch) -> None:
    provider = AsyncMock()
    seen: dict[str, object] = {}

    async def tokens():
        yield "final "
        yield "answer"

    def stream_tool_text(*args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        return tokens()

    provider.stream_tool_text = stream_tool_text
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: provider,
    )
    model = ToolModel(
        _query_settings(), scheduler=ModelScheduler(max_concurrency=1), telemetry=NOOP_TELEMETRY
    )
    messages = [{"role": "user", "content": "answer now"}]

    output = [token async for token in model.stream_text(messages=messages)]

    assert output == ["final ", "answer"]
    assert seen["args"] == (messages, "query-model")
    assert seen["kwargs"] == {
        "temperature": None,
        "max_tokens": None,
        "model_kwargs": {},
        "usage_holder": {},
    }


def _wire_for(model: ToolModel, provider: str, api_family: str) -> Any:
    """Replace only the HTTP transport under the model's own provider client."""
    if provider == "gemini":
        gemini = _Gemini(_streamed_text("summary"))
        _bind_gemini(model._provider, gemini)
        return gemini
    capture = _HttpCapture("openai_response" if api_family == "response" else provider)
    bind_mock_http(model._provider, capture.handler)
    return capture


def _sent(wire: Any) -> dict[str, Any]:
    return wire.bodies[-1] if isinstance(wire, _Gemini) else wire.body


async def test_stream_text_turns_reasoning_off_under_an_explicit_cap() -> None:
    model = ToolModel(
        _query_settings(), scheduler=ModelScheduler(max_concurrency=1), telemetry=NOOP_TELEMETRY
    )
    wire = _wire_for(model, "openai", "chat_completion")
    try:
        output = [
            token
            async for token in model.stream_text(
                messages=[{"role": "user", "content": "summarize"}],
                model_kwargs={"max_tokens": 4000},
                reasoning="off",
                model_profile=ModelProfile(
                    context_window_tokens=100_000,
                    max_output_tokens=64_000,
                    reasoning=ReasoningProfile(
                        format="openrouter",
                        levels=ReasoningLevels(
                            off="none",
                            minimal="minimal",
                            low="low",
                            medium="medium",
                            high="high",
                            xhigh=None,
                            max=None,
                        ),
                    ),
                ),
            )
        ]
    finally:
        await model.aclose()

    assert "".join(output)
    body = _sent(wire)
    assert body["max_tokens"] == 4000
    assert body["reasoning"] == {"effort": "none"}


@pytest.mark.parametrize(
    ("provider", "api_family", "limit"),
    [
        pytest.param("openai", "chat_completion", ("max_tokens",), id="chat"),
        pytest.param("openai", "response", ("max_output_tokens",), id="response"),
        pytest.param("anthropic", "chat_completion", ("max_tokens",), id="anthropic"),
        pytest.param(
            "gemini", "interactions", ("generation_config", "max_output_tokens"), id="gemini"
        ),
    ],
)
async def test_compactions_output_cap_reaches_each_wire_as_its_output_limit(
    provider: str, api_family: str, limit: tuple[str, ...]
) -> None:
    settings = ModelSettings.model_validate(
        {
            "provider": provider,
            "model": "summary-model",
            "api_key": "test-key",
            "api_family": api_family,
            "max_retries": 0,
        }
    )
    model = ToolModel(
        settings, scheduler=ModelScheduler(max_concurrency=1), telemetry=NOOP_TELEMETRY
    )
    wire = _wire_for(model, provider, api_family)
    try:
        output = [
            token
            async for token in model.stream_text(
                messages=[{"role": "user", "content": "summarize"}],
                model_kwargs={"max_tokens": 4000},
            )
        ]
    finally:
        await model.aclose()

    assert "".join(output)
    sent: Any = _sent(wire)
    for key in limit:
        sent = sent[key]
    assert sent == 4000


async def test_a_summary_that_comes_back_empty_is_an_error_after_one_call(monkeypatch) -> None:
    provider = AsyncMock()
    call_count = 0

    async def empty_tokens():
        if False:
            yield ""

    def stream_tool_text(*_args, **_kwargs):
        nonlocal call_count
        call_count += 1
        return empty_tokens()

    provider.stream_tool_text = stream_tool_text
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: provider,
    )
    model = ToolModel(
        _query_settings(), scheduler=ModelScheduler(max_concurrency=1), telemetry=NOOP_TELEMETRY
    )

    with pytest.raises(RuntimeError, match="empty compaction summary"):
        _ = [
            token
            async for token in model.stream_text(
                messages=[{"role": "user", "content": "answer now"}]
            )
        ]

    # The caller that asked for the summary counts the failure and may ask again; this call is one.
    assert call_count == 1


async def test_tool_model_stream_abandonment_closes_provider_iterator(monkeypatch) -> None:
    finalized = asyncio.Event()
    provider = AsyncMock()

    def stream_tool_text(*_args, **_kwargs):
        async def tokens():
            try:
                yield "first"
                yield "second"
            finally:
                finalized.set()

        return tokens()

    provider.stream_tool_text = stream_tool_text
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: provider,
    )
    model = ToolModel(
        _query_settings(), scheduler=ModelScheduler(max_concurrency=1), telemetry=NOOP_TELEMETRY
    )
    stream = model.stream_text(messages=[{"role": "user", "content": "answer now"}])

    assert await anext(stream) == "first"
    await cast(AsyncGenerator[str], stream).aclose()

    assert finalized.is_set()


#: What Claude 5+ says of a replayed thinking block that no longer follows from its history, as
#: the Messages API states it and as OpenRouter wraps the provider's own error body.
_REFUSED_THINKING = {
    "type": "error",
    "error": {
        "type": "invalid_request_error",
        "message": "messages.1.content.0: Invalid `signature` in `thinking` block. "
        "The block is bound to a different conversation.",
    },
}
_WRAPPED_REFUSED_THINKING = {
    "error": {
        "message": "Provider returned error",
        "code": 400,
        "metadata": {"raw": json.dumps(_REFUSED_THINKING), "provider_name": "Anthropic"},
    }
}


class _RefusingWire(_HttpCapture):
    """Answers the first ``refusals`` requests with the thinking refusal, the rest normally."""

    def __init__(self, provider: str, *, refusals: int) -> None:
        super().__init__(provider)
        self.refusals = refusals

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        answer = super().handler(request)
        if len(self.requests) > self.refusals:
            return answer
        body = _REFUSED_THINKING if self.provider == "anthropic" else _WRAPPED_REFUSED_THINKING
        return httpx2.Response(400, json=body)


def _claude_model(
    provider: str, model: str, *, refusals: int, api_family: str = "chat_completion"
) -> tuple[ToolModel, _RefusingWire]:
    tool_model = ToolModel(
        ModelSettings.model_validate(
            {
                "provider": provider,
                "model": model,
                "api_family": api_family,
                "api_key": "test-key",
                "max_retries": 0,
                "base_url": "https://openrouter.ai/api/v1"
                if provider == "openai"
                else "https://gateway.example",
            }
        ),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )
    wire = _RefusingWire(
        "openai_response" if api_family == "response" else provider, refusals=refusals
    )
    bind_mock_http(tool_model._provider, wire.handler)
    return tool_model, wire


def _history_with_thinking(model: ToolModel) -> list[dict[str, Any]]:
    if model.settings.api_family == "response":
        reasoning = {"id": "rs-1", "type": "reasoning", "summary": [], "encrypted_content": "sig-1"}
        answer = {
            "id": "msg-0",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "a1", "annotations": []}],
        }
        state: dict[str, Any] = {"response_replay": {"v": 1, "items": [reasoning, answer]}}
    elif model.settings.provider == "openai":
        state = {
            "reasoning_details": [{"type": "reasoning.text", "text": "t", "signature": "sig-1"}]
        }
    else:
        state = {"thinking_blocks": [{"type": "thinking", "thinking": "t", "signature": "sig-1"}]}
    turn = bind_provider_replay(
        AssistantTurn(text="a1", tool_calls=(), stop_reason="stop", provider_state=state),
        model.fingerprint,
    )
    return [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "provider_state": turn.provider_state},
        {"role": "user", "content": "q2"},
    ]


_CLAUDE_5_ROUTES = [
    pytest.param("openai", "anthropic/claude-opus-5.6", "chat_completion", id="openrouter"),
    pytest.param("openai", "anthropic/claude-opus-5.6", "response", id="openrouter-responses"),
    pytest.param("anthropic", "claude-opus-5-6", "chat_completion", id="gateway"),
]


@pytest.mark.parametrize(("provider", "name", "api_family"), _CLAUDE_5_ROUTES)
async def test_a_refused_thinking_history_is_sent_once_more_without_it(
    provider: str, name: str, api_family: str, caplog: pytest.LogCaptureFixture
) -> None:
    model, wire = _claude_model(provider, name, refusals=1, api_family=api_family)
    try:
        with caplog.at_level("WARNING", logger="dlightrag.engine.ai.tool_model"):
            turn = await model(messages=_history_with_thinking(model), tools=[])
    finally:
        await model.aclose()

    first, second = (json.dumps(request["body"]) for request in wire.requests)
    assert "sig-1" in first
    assert "sig-1" not in second
    assert turn.provider_state is not None
    # Marked although this turn carries no thinking of its own.
    assert turn.provider_state["_dlightrag_replay"]["restarts_thinking"] is True
    assert [
        record.getMessage() for record in caplog.records if "thinking" in record.getMessage()
    ] == [
        f"The provider refused the replayed thinking of {name}; "
        "sending the request once more without it"
    ]


@pytest.mark.parametrize(("provider", "name", "api_family"), _CLAUDE_5_ROUTES)
async def test_a_second_thinking_refusal_is_raised_as_it_is(
    provider: str, name: str, api_family: str
) -> None:
    model, wire = _claude_model(provider, name, refusals=2, api_family=api_family)
    try:
        with pytest.raises(Exception, match="400") as raised:
            await model(messages=_history_with_thinking(model), tools=[])
    finally:
        await model.aclose()

    assert is_provider_thinking_history_rejection(raised.value) is True
    assert len(wire.requests) == 2


async def test_only_a_model_that_binds_thinking_is_sent_a_refused_request_again() -> None:
    model, wire = _claude_model("openai", "anthropic/claude-opus-4.6", refusals=1)
    try:
        with pytest.raises(Exception, match="400"):
            await model(messages=_history_with_thinking(model), tools=[])
    finally:
        await model.aclose()

    assert len(wire.requests) == 1


async def test_a_compaction_summary_recovers_from_a_refused_thinking_history() -> None:
    model, wire = _claude_model("openai", "anthropic/claude-opus-5.6", refusals=1)
    try:
        output = [
            token async for token in model.stream_text(messages=_history_with_thinking(model))
        ]
    finally:
        await model.aclose()

    assert "".join(output)
    assert [("sig-1" in json.dumps(request["body"])) for request in wire.requests] == [True, False]


class _Reply(BaseModel):
    label: str


_REPLY = StructuredOutput(name="reply", schema=_Reply)
_LOOKUP = ToolDefinition(name="lookup", description="Look up.", parameters={"type": "object"})


def _structured_model(
    monkeypatch, provider: AsyncMock, *, transport: str = "auto", model: str = "compat"
) -> ToolModel:
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: provider,
    )
    return ToolModel(
        ModelSettings(provider="openai", model=model, structured_output=transport),  # type: ignore[arg-type]
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )


def _states_the_schema(messages: list[dict[str, Any]]) -> bool:
    return messages[0]["role"] == "system" and messages[0]["content"].endswith(
        json.dumps(_REPLY.json_schema())
    )


@pytest.mark.parametrize(
    ("tools", "tool_choice", "sent"),
    [
        ([_LOOKUP], "auto", None),
        ([_LOOKUP], "none", "json_object"),
        ([], "auto", "json_object"),
    ],
)
async def test_a_json_object_tool_turn_asks_for_json_only_when_it_can_call_no_tool(
    monkeypatch, tools: list[ToolDefinition], tool_choice: str, sent: str | None
) -> None:
    provider = AsyncMock()
    provider.complete_tool_turn.return_value = AssistantTurn(
        text="{}", tool_calls=(), stop_reason="stop"
    )
    model = _structured_model(monkeypatch, provider, transport="json_object")

    turn = await model(
        messages=[{"role": "system", "content": "Pick."}, {"role": "user", "content": "q"}],
        tools=tools,
        tool_choice=cast(Any, tool_choice),
        structured_output=_REPLY,
    )

    request = provider.complete_tool_turn.await_args
    assert _states_the_schema(request.args[0])
    assert request.kwargs.get("response_format") == (None if sent is None else {"type": sent})
    assert turn.call is not None
    assert turn.call.response_format == sent


async def test_a_tool_turn_resends_a_refused_schema_once_and_remembers_it(monkeypatch) -> None:
    class _Refusal(Exception):
        status_code = 400

    answer = AssistantTurn(text="{}", tool_calls=(), stop_reason="stop")
    provider = AsyncMock()
    provider.complete_tool_turn.side_effect = [
        _Refusal("Invalid `signature` in `thinking` block"),
        _Refusal("This response_format type is unavailable now"),
        answer,
        answer,
        answer,
    ]
    model = _structured_model(monkeypatch, provider, model="claude-sonnet-5-6")

    for _ in range(2):
        await model(
            messages=[{"role": "user", "content": "q"}],
            tools=[_LOOKUP],
            tool_choice="none",
            structured_output=_REPLY,
        )

    requests = provider.complete_tool_turn.await_args_list
    assert [request.kwargs["response_format"]["type"] for request in requests] == [
        "json_schema",
        "json_schema",
        "json_object",
        "json_object",
    ]
    assert [_states_the_schema(request.args[0]) for request in requests] == [
        False,
        False,
        True,
        True,
    ]
    # A request without Tools is another one: what was refused beside them says nothing of it.
    await model(messages=[{"role": "user", "content": "q"}], tools=[], structured_output=_REPLY)
    alone = provider.complete_tool_turn.await_args_list[-1]
    assert alone.kwargs["response_format"]["type"] == "json_schema"
