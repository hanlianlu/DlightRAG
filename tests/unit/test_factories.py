# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for the AI model factories and the profile each endpoint resolves to."""

import asyncio
from contextlib import asynccontextmanager, nullcontext
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from dlightrag.engine.ai.catalog import model_profile_for
from dlightrag.engine.ai.completion import CompletionModel
from dlightrag.engine.ai.providers.base import CompletionOutput
from dlightrag.engine.ai.scheduler import ModelScheduler, model_call_scope
from dlightrag.engine.ai.settings import (
    EmbeddingSettings,
    ModelSettings,
)
from dlightrag.engine.ai.structured import StructuredOutput
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.ai.tool_model import ToolModel


class DemoPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str


DEMO_STRUCTURED_OUTPUT = StructuredOutput(name="demo_plan", schema=DemoPlan)


class CapturingProvider:
    def __init__(self, seen: dict[str, Any]) -> None:
        self.seen = seen

    async def complete(self, **kwargs: Any) -> str:
        self.seen.update(kwargs)
        return '{"answer": "ok"}'

    def stream(self, **kwargs: Any):  # pragma: no cover - not used
        raise AssertionError("stream should not be called")

    async def aclose(self) -> None:
        return None


def _capture_provider(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: CapturingProvider(seen),
    )
    return seen


def test_model_profiles_resolve_independently_per_endpoint() -> None:
    default = ModelSettings(
        model="google/gemini-4-hydrogen", base_url="https://openrouter.ai/api/v1"
    )
    extract = ModelSettings(
        model="deepseek-flash", base_url="https://api.deepseek.com", api_key=None
    )
    query = ModelSettings(model="private-query", base_url="http://localhost:8888/v1", api_key=None)

    assert model_profile_for(default).max_output_tokens == 943_718
    assert model_profile_for(extract).max_output_tokens == 384_000
    query_profile = model_profile_for(query)
    assert query_profile.context_window_tokens == 1_048_576
    assert query_profile.max_input_tokens is None


def test_api_family_separates_invocations_but_not_catalogue_endpoints() -> None:
    from dlightrag.engine.ai.fingerprints import (
        model_endpoint_fingerprint,
        model_invocation_fingerprint,
    )

    chat = ModelSettings(
        provider="openai",
        model="model-a",
        base_url="HTTPS://API.EXAMPLE.COM:443/v1/../v1/?token=secret",
        api_family="chat_completion",
    )
    response = ModelSettings(
        provider="openai",
        model="model-a",
        base_url="https://api.example.com/v1",
        api_family="response",
    )

    chat_endpoint = model_endpoint_fingerprint(chat.provider, chat.model, chat.base_url)
    response_endpoint = model_endpoint_fingerprint(
        response.provider,
        response.model,
        response.base_url,
    )
    chat_invocation = model_invocation_fingerprint(chat)
    response_invocation = model_invocation_fingerprint(response)

    assert chat_endpoint == response_endpoint
    assert chat_invocation != response_invocation
    assert chat_invocation.endpoint == chat_endpoint
    assert response_invocation.endpoint == response_endpoint
    assert chat_invocation.api_family == "chat_completion"
    assert response_invocation.api_family == "response"
    assert chat_endpoint.endpoint_fingerprint is not None
    assert "example.com" not in chat_endpoint.endpoint_fingerprint


def test_chat_models_pass_api_family_to_provider_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: list[str] = []

    def provider_factory(*_args: Any, **kwargs: Any) -> object:
        received.append(kwargs["api_family"])
        return object()

    monkeypatch.setattr("dlightrag.engine.ai.providers.get_provider", provider_factory)
    settings = ModelSettings(model="model-a", api_family="response")

    CompletionModel(settings, scheduler=ModelScheduler(max_concurrency=1), telemetry=NOOP_TELEMETRY)
    ToolModel(settings, scheduler=ModelScheduler(max_concurrency=1), telemetry=NOOP_TELEMETRY)

    assert received == ["response", "response"]


async def test_ai_completion_model_owns_provider_telemetry_and_lifecycle(monkeypatch) -> None:
    class Provider:
        closed = False

        async def complete(self, **kwargs: Any) -> CompletionOutput:
            assert kwargs["model"] == "model-a"
            return CompletionOutput("answer", usage_details={"input_tokens": 3})

        async def aclose(self) -> None:
            self.closed = True

    class Observation:
        updates: list[dict[str, Any]] = []

        def update(self, **kwargs: Any) -> None:
            self.updates.append(kwargs)

    class Telemetry:
        observation = Observation()
        observations: list[dict[str, Any]] = []

        def trace(self, **_kwargs: Any):
            return nullcontext()

        @asynccontextmanager
        async def observe(self, name: str, **kwargs: Any):
            assert name == "generate-completion"
            self.observations.append(kwargs)
            yield self.observation

    provider = Provider()
    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: provider,
    )
    model = CompletionModel(
        ModelSettings(
            provider="openai",
            model="model-a",
            api_key="key",
            api_family="response",
        ),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=Telemetry(),
    )

    result = await model(messages=[{"role": "user", "content": "question"}])
    await model.aclose()

    assert result == "answer"
    assert provider.closed is True
    assert Telemetry.observations[0]["metadata"]["api_family"] == "response"
    assert Telemetry.observation.updates == [
        {
            "output": {"text_length": 6, "text": "answer"},
            "usage_details": {"input_tokens": 3},
            "cost_details": None,
        }
    ]


async def test_embedding_settings_build_the_voyage_model() -> None:
    from dlightrag.engine.ai import embedding
    from dlightrag.engine.ai.providers.embed_providers import VoyageEmbedProvider

    settings = EmbeddingSettings(
        provider="voyage",
        model="voyage-multimodal-3.5",
        api_key="embed-key",
        dim=1024,
        input_modality="multimodal",
    ).model_copy(update={"timeout": 45})
    model = embedding.create_embedding_model(
        settings,
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )

    assert settings.timeout == 45
    assert isinstance(model.provider, VoyageEmbedProvider)
    assert model.base_url == "https://api.voyageai.com/v1"
    assert model.fingerprint.endpoint_fingerprint is not None
    assert model.dim == 1024
    await model.aclose()


async def test_structured_output_uses_openai_json_schema(monkeypatch) -> None:
    seen = _capture_provider(monkeypatch)
    model = CompletionModel(
        ModelSettings(provider="openai", model="gpt-5.4-mini", api_key="sk-test"),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )

    await model(
        messages=[{"role": "user", "content": "hi"}],
        structured_output=DEMO_STRUCTURED_OUTPUT,
    )

    response_format = seen["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "demo_plan"
    assert response_format["json_schema"]["strict"] is True


async def test_structured_output_auto_prefers_json_schema_for_compatible_endpoint(
    monkeypatch,
) -> None:
    seen = _capture_provider(monkeypatch)
    model = CompletionModel(
        ModelSettings(
            provider="openai",
            model="deepseek-flash",
            api_key="sk-test",
            base_url="https://api.deepseek.com",
        ),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )

    await model(
        messages=[{"role": "user", "content": "hi"}],
        structured_output=DEMO_STRUCTURED_OUTPUT,
    )

    response_format = seen["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "demo_plan"
    assert response_format["json_schema"]["strict"] is True


async def test_explicit_json_schema_overrides_custom_endpoint(monkeypatch) -> None:
    seen = _capture_provider(monkeypatch)
    model = CompletionModel(
        ModelSettings(
            provider="openai",
            model="schema-model",
            api_key="sk-test",
            base_url="https://llm.example.test/v1",
            structured_output="json_schema",
        ),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )

    await model(
        messages=[{"role": "user", "content": "hi"}],
        structured_output=DEMO_STRUCTURED_OUTPUT,
    )

    assert seen["response_format"]["type"] == "json_schema"
    assert seen["response_format"]["json_schema"]["name"] == "demo_plan"


@pytest.mark.parametrize(
    ("provider", "model_name"),
    [("anthropic", "claude-sonnet-5-5"), ("gemini", "gemini-4-hydrogen")],
)
async def test_native_provider_auto_uses_json_schema(
    monkeypatch,
    provider,
    model_name,
) -> None:
    seen = _capture_provider(monkeypatch)
    model = CompletionModel(
        ModelSettings(provider=provider, model=model_name, api_key="sk-test"),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
    )

    await model(
        messages=[{"role": "user", "content": "hi"}],
        structured_output=DEMO_STRUCTURED_OUTPUT,
    )

    assert seen["response_format"]["type"] == "json_schema"
    assert seen["response_format"]["json_schema"]["name"] == "demo_plan"


async def test_openai_strict_schema_failure_retries_json_object(monkeypatch) -> None:
    seen: list[dict[str, Any]] = []
    fallback_started = asyncio.Event()
    release_fallback = asyncio.Event()
    ordinary_started = asyncio.Event()

    class Provider:
        async def complete(self, **kwargs: Any) -> str:
            seen.append(kwargs)
            response_format = kwargs["response_format"]
            if response_format is None:
                ordinary_started.set()
                return "ordinary"
            if response_format["type"] == "json_schema":
                raise RuntimeError("strict schemas unsupported")
            fallback_started.set()
            await release_fallback.wait()
            return '{"answer": "ok"}'

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(
        "dlightrag.engine.ai.providers.get_provider",
        lambda *_args, **_kwargs: Provider(),
    )
    scheduler = ModelScheduler(max_concurrency=1)
    model = CompletionModel(
        ModelSettings(provider="openai", model="local-model", api_key="sk-test"),
        scheduler=scheduler,
        telemetry=NOOP_TELEMETRY,
    )

    async def structured_request() -> str:
        with model_call_scope("run-a"):
            return await model(
                messages=[{"role": "user", "content": "hi"}],
                structured_output=DEMO_STRUCTURED_OUTPUT,
            )

    async def ordinary_request() -> str:
        with model_call_scope("run-b"):
            return await model(messages=[{"role": "user", "content": "other"}])

    structured = asyncio.create_task(structured_request())
    await fallback_started.wait()
    ordinary = asyncio.create_task(ordinary_request())
    await asyncio.sleep(0)
    assert not ordinary_started.is_set()

    release_fallback.set()
    assert await structured == '{"answer": "ok"}'
    assert await ordinary == "ordinary"

    assert [call["response_format"]["type"] for call in seen[:2]] == [
        "json_schema",
        "json_object",
    ]
    assert seen[2]["response_format"] is None
