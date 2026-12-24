# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for AI-owned completion streaming behavior."""

import asyncio
import json
from contextlib import asynccontextmanager, nullcontext
from datetime import date, datetime
from typing import Annotated, Any, Literal
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, Field

from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.completion import CompletionModel
from dlightrag.engine.ai.fingerprints import model_invocation_fingerprint
from dlightrag.engine.ai.reasoning import ReasoningLevels, ReasoningProfile
from dlightrag.engine.ai.response_policy import ResponseRequestError
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import ModelSettings
from dlightrag.engine.ai.structured import StructuredOutput
from dlightrag.engine.ai.structured_transport import StructuredTransport
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY


class RecordingObservation:
    def __init__(self) -> None:
        self.updates: list[dict[str, Any]] = []

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)


class RecordingTelemetry:
    def __init__(self) -> None:
        self.observation = RecordingObservation()
        self.calls: list[dict[str, Any]] = []

    def trace(self, **_kwargs: Any):
        return nullcontext()

    @asynccontextmanager
    async def observe(self, name: str, **_kwargs: Any):
        self.calls.append({"name": name, **_kwargs})
        yield self.observation


async def test_response_family_uses_response_reasoning_shape_in_completion_requests(
    monkeypatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class Provider:
        async def complete(self, **kwargs: Any) -> str:
            calls.append(kwargs)
            return "answer"

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: Provider(),
    )
    model = CompletionModel(
        ModelSettings(
            provider="openai",
            model="deepseek-flash",
            api_family="response",
            reasoning="high",
            model_kwargs={"top_p": 0.9},
        ),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )
    profile = ModelProfile(
        context_window_tokens=128_000,
        max_output_tokens=8_000,
        reasoning=ReasoningProfile(
            format="deepseek",
            levels=ReasoningLevels(
                off="disabled",
                minimal=None,
                low="low",
                medium=None,
                high="high",
                xhigh=None,
                max="max",
            ),
        ),
    )

    result = await model(
        messages=[{"role": "user", "content": "hi"}],
        model_profile=profile,
    )

    assert result == "answer"
    assert calls[0]["model_kwargs"] == {
        "top_p": 0.9,
        "reasoning": {"effort": "high"},
    }


@pytest.mark.parametrize(
    "field",
    [
        "model",
        "input",
        "messages",
        "instructions",
        "tools",
        "tool_choice",
        "previous_response_id",
        "conversation",
        "store",
        "background",
        "truncation",
        "stream",
        "stream_options",
        "reasoning",
        "text",
        "response_format",
        "max_output_tokens",
        "max_tokens",
        "temperature",
    ],
)
async def test_response_family_rejects_product_owned_raw_model_kwargs(
    monkeypatch,
    field: str,
) -> None:
    class Provider:
        complete = AsyncMock(return_value="answer")

        async def aclose(self) -> None:
            return None

    provider = Provider()
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: provider,
    )
    model = CompletionModel(
        ModelSettings(
            provider="openai",
            model="model",
            api_family="response",
            model_kwargs={field: "override"},
        ),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )

    with pytest.raises(ResponseRequestError, match=field):
        await model(messages=[{"role": "user", "content": "hi"}])

    provider.complete.assert_not_awaited()


async def test_provider_error_text_is_redacted_when_sensitive_capture_is_disabled(
    monkeypatch,
) -> None:
    class Provider:
        async def complete(self, **_kwargs: Any) -> str:
            raise RuntimeError("upstream echoed secret prompt fragment")

        async def aclose(self) -> None:
            return None

    telemetry = RecordingTelemetry()
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: Provider(),
    )
    model = CompletionModel(
        ModelSettings(provider="openai", model="model"),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=telemetry,
    )

    with pytest.raises(RuntimeError, match="secret prompt fragment"):
        await model(messages=[{"role": "user", "content": "secret"}])

    assert telemetry.observation.updates == [
        {
            "level": "ERROR",
            "status_message": "upstream echoed secret prompt fragment",
            "error_type": "RuntimeError",
        }
    ]


async def test_stream_records_ttft_usage_cost_and_text(monkeypatch) -> None:
    class Provider:
        def stream(self, **kwargs: Any):
            holder = kwargs["usage_holder"]
            assert "usage_holder" not in kwargs["model_kwargs"]

            async def tokens():
                yield "hel"
                yield "lo"
                holder["usage_details"] = {"prompt_tokens": 5, "completion_tokens": 2}
                holder["cost_details"] = {"total": 0.001}

            return tokens()

        async def aclose(self) -> None:
            return None

    telemetry = RecordingTelemetry()
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: Provider(),
    )
    model = CompletionModel(
        ModelSettings(provider="openai", model="stream-model"),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=telemetry,
    )

    usage_holder: dict[str, Any] = {}
    stream = await model(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hi"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,SECRET"},
                    },
                ],
            }
        ],
        stream=True,
        usage_holder=usage_holder,
    )
    result = [token async for token in stream]

    assert result == ["hel", "lo"]
    assert "SECRET" not in str(telemetry.calls[0]["input"])
    assert "[image omitted]" in str(telemetry.calls[0]["input"])
    assert usage_holder == {
        "usage_details": {"prompt_tokens": 5, "completion_tokens": 2},
        "cost_details": {"total": 0.001},
    }
    assert isinstance(telemetry.observation.updates[0]["completion_start_time"], datetime)
    assert telemetry.observation.updates[1] == {
        "output": {"text_length": 5, "text": "hello"},
        "usage_details": {"prompt_tokens": 5, "completion_tokens": 2},
        "cost_details": {"total": 0.001},
    }


async def test_stream_propagates_cancellation_without_false_error(monkeypatch) -> None:
    class Provider:
        def stream(self, **_kwargs: Any):
            async def tokens():
                yield "first"
                raise asyncio.CancelledError

            return tokens()

        async def aclose(self) -> None:
            return None

    telemetry = RecordingTelemetry()
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: Provider(),
    )
    model = CompletionModel(
        ModelSettings(provider="openai", model="stream-model"),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=telemetry,
    )
    stream = await model(messages=[{"role": "user", "content": "hi"}], stream=True)

    with pytest.raises(asyncio.CancelledError):
        _ = [token async for token in stream]

    assert not any(update.get("level") == "ERROR" for update in telemetry.observation.updates)
    assert telemetry.observation.updates[1]["output"] == {
        "text_length": 5,
        "text": "first",
    }


async def test_stream_consumer_abandonment_closes_provider_iterator(monkeypatch) -> None:
    finalized = asyncio.Event()

    class Provider:
        def stream(self, **_kwargs: Any):
            async def tokens():
                try:
                    yield "first"
                    yield "second"
                finally:
                    finalized.set()

            return tokens()

        async def aclose(self) -> None:
            return None

    telemetry = RecordingTelemetry()
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: Provider(),
    )
    model = CompletionModel(
        ModelSettings(provider="openai", model="stream-model"),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=telemetry,
    )
    stream = await model(messages=[{"role": "user", "content": "hi"}], stream=True)

    assert await anext(stream) == "first"
    await stream.aclose()

    assert finalized.is_set()
    assert telemetry.observation.updates[-1]["output"] == {
        "text_length": 5,
        "text": "first",
    }


class _Verdict(BaseModel):
    label: str


_VERDICT_OUTPUT = StructuredOutput(name="verdict", schema=_Verdict)


def _transport(settings: ModelSettings) -> StructuredTransport:
    return StructuredTransport(settings, model_invocation_fingerprint(settings))


def test_auto_openai_compat_prefers_json_schema() -> None:
    settings = ModelSettings(
        provider="openai",
        model="compat",
        base_url="https://openrouter.ai/api/v1",
        structured_output="auto",
    )
    fmt = _transport(settings).response_format(_VERDICT_OUTPUT)
    assert fmt["type"] == "json_schema"


def test_explicit_json_object_stays_json_object() -> None:
    settings = ModelSettings(
        provider="openai",
        model="compat",
        structured_output="json_object",
    )
    assert _transport(settings).response_format(_VERDICT_OUTPUT) == {"type": "json_object"}


_SCHEMA_SENTENCE = "Reply with one JSON object that fits this JSON Schema:\n"


def _stated_schema(message: dict[str, Any]) -> dict[str, Any]:
    """The schema a JSON-mode request spells out in its system message."""
    assert message["role"] == "system"
    return json.loads(message["content"].split(_SCHEMA_SENTENCE, 1)[1])


async def _sent_request(
    monkeypatch,
    *,
    transport: str = "auto",
    reply: StructuredOutput | None = None,
    stream: bool = False,
    messages: list[dict[str, Any]] | None = None,
    **request: Any,
) -> dict[str, Any]:
    """The keywords the provider is called with for one request."""
    seen: dict[str, Any] = {}

    class Provider:
        async def complete(self, **kwargs: Any) -> str:
            seen.update(kwargs)
            return "{}"

        async def stream(self, **kwargs: Any):
            seen.update(kwargs)
            yield "{}"

    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: Provider(),
    )
    model = CompletionModel(
        ModelSettings(provider="openai", model="compat", structured_output=transport),  # type: ignore[arg-type]
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )
    messages = messages or [
        {"role": "system", "content": "Pick a label."},
        {"role": "user", "content": "q"},
    ]
    if reply is not None:
        request["structured_output"] = reply
    if stream:
        async for _ in await model(messages, stream=True, **request):
            pass
    else:
        await model(messages, **request)
    return seen


@pytest.mark.parametrize("stream", [False, True])
async def test_a_json_object_request_states_the_reply_schema(monkeypatch, stream: bool) -> None:
    seen = await _sent_request(
        monkeypatch,
        transport="json_object",
        stream=stream,
        # The prompt naming JSON itself does not excuse the schema.
        messages=[
            {"role": "system", "content": "Pick a label as JSON."},
            {"role": "user", "content": "q"},
        ],
        reply=_VERDICT_OUTPUT,
    )

    system, user = seen["messages"]
    assert system["content"].startswith("Pick a label as JSON.\n" + _SCHEMA_SENTENCE)
    assert _stated_schema(system) == _VERDICT_OUTPUT.json_schema()
    assert user["content"] == "q"
    assert seen["response_format"] == {"type": "json_object"}


async def test_a_json_object_request_with_no_reply_contract_only_says_json(monkeypatch) -> None:
    seen = await _sent_request(monkeypatch, response_format={"type": "json_object"})

    assert seen["messages"][0]["content"] == "Pick a label.\nRespond with JSON."


class _Cash(BaseModel):
    kind: Literal["cash"] = "cash"
    amount: float


class _Debt(BaseModel):
    kind: Literal["debt"] = "debt"
    amount: float


class _Holding(BaseModel):
    """One holding."""

    title: str = ""
    default: int | None = None


class _Node(BaseModel):
    children: list[_Node] = Field(default_factory=list)


class _Book(BaseModel):
    position: Annotated[_Cash | _Debt, Field(discriminator="kind")]
    main: _Holding = Field(description="The main one.")
    root: _Node = Field(description="Where it starts.")


async def _sent_schema(monkeypatch, schema: type[BaseModel]) -> dict[str, Any]:
    seen = await _sent_request(monkeypatch, reply=StructuredOutput(name="book", schema=schema))
    return seen["response_format"]["json_schema"]["schema"]


async def test_a_strict_schema_writes_a_discriminated_union_as_any_of(monkeypatch) -> None:
    schema = await _sent_schema(monkeypatch, _Book)

    assert schema["properties"]["position"] == {
        "anyOf": [{"$ref": "#/$defs/_Cash"}, {"$ref": "#/$defs/_Debt"}]
    }
    assert schema["$defs"]["_Cash"] == {
        "type": "object",
        "properties": {"kind": {"type": "string", "const": "cash"}, "amount": {"type": "number"}},
        "required": ["kind", "amount"],
        "additionalProperties": False,
    }


async def test_a_strict_schema_drops_annotations_and_keeps_properties_so_named(
    monkeypatch,
) -> None:
    schema = await _sent_schema(monkeypatch, _Holding)

    assert schema == {
        "description": "One holding.",
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "default": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        },
        "required": ["title", "default"],
        "additionalProperties": False,
    }


class _Bounded(BaseModel):
    share: float = Field(description="Its share.", ge=0, le=1)
    names: list[str] = Field(max_length=3)
    day: date


async def test_a_strict_schema_says_a_bound_and_does_not_constrain_to_it(monkeypatch) -> None:
    schema = await _sent_schema(monkeypatch, _Bounded)

    assert schema["properties"] == {
        "share": {"type": "number", "description": "Its share. (minimum: 0, maximum: 1)"},
        "names": {
            "type": "array",
            "items": {"type": "string"},
            "description": "(maxItems: 3)",
        },
        "day": {"type": "string", "description": "(format: date)"},
    }


async def test_a_strict_schema_puts_no_keyword_beside_a_ref(monkeypatch) -> None:
    schema = await _sent_schema(monkeypatch, _Book)

    main = schema["properties"]["main"]
    assert main["description"] == "The main one."
    assert main["required"] == ["title", "default"]
    # A definition that contains itself cannot be written out in place.
    assert schema["properties"]["root"] == {"$ref": "#/$defs/_Node"}


async def test_a_strict_schema_of_a_recursive_model_is_an_object_at_its_root(monkeypatch) -> None:
    schema = await _sent_schema(monkeypatch, _Node)

    assert schema["type"] == "object"
    assert schema["properties"]["children"]["items"] == {"$ref": "#/$defs/_Node"}
    assert schema["$defs"]["_Node"]["required"] == ["children"]


_DEEPSEEK_JSON_SCHEMA_TYPE_ERROR = (
    "Error code: 400 - {'error': {'message': 'This response_format type is unavailable now', "
    "'type': 'invalid_request_error', 'param': None, 'code': 'invalid_request_error'}}"
)


async def test_json_schema_failure_retries_json_object_with_system_hint(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []

    class Provider:
        async def complete(self, **kwargs: Any) -> str:
            calls.append(kwargs)
            if kwargs.get("response_format", {}).get("type") == "json_schema":
                raise RuntimeError(_DEEPSEEK_JSON_SCHEMA_TYPE_ERROR)
            return "{}"

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: Provider(),
    )
    model = CompletionModel(
        ModelSettings(
            provider="openai",
            model="compat",
            base_url="https://openrouter.ai/api/v1",
            structured_output="auto",
        ),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )
    await model(
        messages=[{"role": "system", "content": "Pick a label."}],
        structured_output=_VERDICT_OUTPUT,
    )
    assert calls[0]["response_format"]["type"] == "json_schema"
    assert calls[0]["messages"][0]["content"] == "Pick a label."
    assert calls[1]["response_format"] == {"type": "json_object"}
    assert (
        _stated_schema(calls[1]["messages"][0])
        == calls[0]["response_format"]["json_schema"]["schema"]
    )


async def test_json_schema_unrelated_failure_is_not_retried(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []

    class Provider:
        async def complete(self, **kwargs: Any) -> str:
            calls.append(kwargs)
            raise RuntimeError("context length exceeded")

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: Provider(),
    )
    model = CompletionModel(
        ModelSettings(
            provider="openai",
            model="compat",
            base_url="https://openrouter.ai/api/v1",
            structured_output="auto",
        ),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )

    with pytest.raises(RuntimeError, match="context length exceeded"):
        await model(
            messages=[{"role": "system", "content": "Pick a label."}],
            structured_output=_VERDICT_OUTPUT,
        )

    assert len(calls) == 1
    assert calls[0]["response_format"]["type"] == "json_schema"


async def test_stream_retries_json_object_when_json_schema_type_is_unavailable(
    monkeypatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class Provider:
        def stream(self, **kwargs: Any):
            calls.append(kwargs)

            async def tokens():
                if kwargs.get("response_format", {}).get("type") == "json_schema":
                    raise RuntimeError(_DEEPSEEK_JSON_SCHEMA_TYPE_ERROR)
                yield "{"
                yield "}"

            return tokens()

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: Provider(),
    )
    model = CompletionModel(
        ModelSettings(
            provider="openai",
            model="compat",
            base_url="https://openrouter.ai/api/v1",
            structured_output="auto",
        ),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )
    stream = await model(
        messages=[{"role": "system", "content": "Pick a label."}],
        structured_output=_VERDICT_OUTPUT,
        stream=True,
    )
    result = [token async for token in stream]

    assert result == ["{", "}"]
    assert calls[0]["response_format"]["type"] == "json_schema"
    assert calls[1]["response_format"] == {"type": "json_object"}
    assert _stated_schema(calls[1]["messages"][0]) == _VERDICT_OUTPUT.json_schema()


async def test_json_schema_type_rejection_does_not_poison_other_endpoints(
    monkeypatch,
) -> None:
    calls: list[tuple[str, str]] = []

    class Provider:
        async def complete(self, **kwargs: Any) -> str:
            calls.append((kwargs["model"], kwargs["response_format"]["type"]))
            if kwargs.get("response_format", {}).get("type") == "json_schema":
                if kwargs["model"] == "broken":
                    raise RuntimeError(_DEEPSEEK_JSON_SCHEMA_TYPE_ERROR)
            return "{}"

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: Provider(),
    )
    broken = CompletionModel(
        ModelSettings(
            provider="openai",
            model="broken",
            base_url="https://api.deepseek.com",
            structured_output="auto",
        ),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )
    healthy = CompletionModel(
        ModelSettings(
            provider="openai",
            model="healthy",
            base_url="https://openrouter.ai/api/v1",
            structured_output="auto",
        ),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )
    messages = [{"role": "system", "content": "Pick a label."}]

    await broken(messages=messages, structured_output=_VERDICT_OUTPUT)
    await healthy(messages=messages, structured_output=_VERDICT_OUTPUT)

    assert calls == [
        ("broken", "json_schema"),
        ("broken", "json_object"),
        ("healthy", "json_schema"),
    ]


async def test_schema_validation_rejection_retries_without_being_remembered(
    monkeypatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class Provider:
        async def complete(self, **kwargs: Any) -> str:
            calls.append(kwargs)
            if kwargs.get("response_format", {}).get("type") == "json_schema":
                raise RuntimeError("Invalid schema for response_format 'verdict'")
            return "{}"

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: Provider(),
    )
    settings = ModelSettings(
        provider="openai",
        model="compat",
        base_url="https://api.openai.com/v1",
        structured_output="auto",
    )
    model = CompletionModel(
        settings, scheduler=ModelScheduler(max_concurrency=1), telemetry=NOOP_TELEMETRY
    )
    messages = [{"role": "system", "content": "Pick a label."}]

    await model(messages=messages, structured_output=_VERDICT_OUTPUT)
    await model(messages=messages, structured_output=_VERDICT_OUTPUT)

    # A schema complaint earns one retry each time, but no standing capability
    # verdict: the endpoint keeps getting a chance to serve the strict schema.
    assert [call["response_format"]["type"] for call in calls] == [
        "json_schema",
        "json_object",
        "json_schema",
        "json_object",
    ]


async def test_remembered_rejection_is_reused_across_instances_and_modes(
    monkeypatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class Provider:
        async def complete(self, **kwargs: Any) -> str:
            calls.append(kwargs)
            if kwargs.get("response_format", {}).get("type") == "json_schema":
                raise RuntimeError(_DEEPSEEK_JSON_SCHEMA_TYPE_ERROR)
            return "{}"

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: Provider(),
    )
    common = {"provider": "openai", "model": "compat", "base_url": "https://api.deepseek.com"}
    auto = CompletionModel(
        ModelSettings(**common, structured_output="auto"),  # type: ignore[arg-type]
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )
    explicit = CompletionModel(
        ModelSettings(**common, structured_output="json_schema"),  # type: ignore[arg-type]
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )
    messages = [{"role": "system", "content": "Pick a label."}]

    await auto(messages=messages, structured_output=_VERDICT_OUTPUT)
    await explicit(messages=messages, structured_output=_VERDICT_OUTPUT)

    # The first call learns the endpoint's transport; later calls skip the 400.
    assert [call["response_format"]["type"] for call in calls] == [
        "json_schema",
        "json_object",
        "json_object",
    ]
    assert _stated_schema(calls[2]["messages"][0]) == _VERDICT_OUTPUT.json_schema()
