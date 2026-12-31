# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for provider ABC, registry, and concrete implementations."""

import ast
import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import pytest
from openai import APIStatusError

import dlightrag
from dlightrag.engine.ai.messages import ToolDefinition
from dlightrag.engine.ai.providers import (
    _PROVIDER_CLASSES,  # pyright: ignore[reportPrivateUsage]
    get_provider,
    provider_for,
)
from dlightrag.engine.ai.providers.anthropic_native import AnthropicProvider
from dlightrag.engine.ai.providers.base import (
    CACHE_LIFETIME,
    CACHE_LIFETIME_HOUR,
    CompletionOutput,
    CompletionProvider,
    is_provider_thinking_history_rejection,
    provider_cache_hit_tokens,
    provider_cache_lifetime,
    provider_cache_write_tokens,
    provider_input_tokens,
    provider_status_code,
    provider_usage_buckets,
    usage_counters,
    usage_to_dict,
)
from dlightrag.engine.ai.providers.base import (
    is_provider_reasoning_rejection as provider_reasoning_rejection,
)
from dlightrag.engine.ai.providers.openai_compatible import (
    _openai_tool_messages,
)
from dlightrag.engine.ai.providers.openai_response import ResponseStatusError
from dlightrag.engine.ai.settings import ModelSettings
from dlightrag.engine.dependencies import ProviderUnavailableError
from tests.support.source_tree import python_files, syntax_tree

#: What a tool turn's breakpoint says on an endpoint that keeps an entry an hour; the other
#: requests an adapter sends keep the default five minutes, which is the bare ``ephemeral``.
_HOUR_MARKER = {"type": "ephemeral", "ttl": "1h"}
_LOOKUP = ToolDefinition(name="lookup", description="Look up.", parameters={"type": "object"})
_REPLY_SCHEMA = {"type": "object", "properties": {"label": {"type": "string"}}}
_REPLY_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "reply", "schema": _REPLY_SCHEMA, "strict": True},
}


def _openai_error_response(status_code: int) -> httpx2.Response:
    """Build the HTTP response type used by the OpenAI SDK transport."""
    return httpx2.Response(
        status_code,
        request=httpx2.Request("POST", "https://t/v1"),
    )


class TestCompletionProviderABC:
    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            cast(Any, CompletionProvider)(api_key="k", timeout=10.0, max_retries=1)


class TestProviderRegistry:
    @pytest.mark.parametrize("provider_name", ["openai", "anthropic", "gemini"])
    def test_get_provider_returns_completion_provider(self, provider_name: str):
        p = get_provider(provider_name, api_key="test-key")
        assert isinstance(p, CompletionProvider)

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="Unknown provider"):
            get_provider("unknown_provider")

    def test_error_message_lists_available(self):
        with pytest.raises(ValueError, match="openai"):
            get_provider("bad")

    def test_response_family_is_bound_only_to_the_openai_provider(self):
        provider = get_provider("openai", api_key="test-key", api_family="response")

        assert cast(Any, provider)._api_family == "response"
        with pytest.raises(ValueError, match="requires the openai provider"):
            get_provider("anthropic", api_key="test-key", api_family="response")

    @pytest.mark.parametrize(
        ("provider_name", "api_family", "sdk"),
        [
            ("openai", "chat_completion", "openai_compatible.AsyncOpenAI"),
            ("openai", "response", "openai_compatible.AsyncOpenAI"),
            ("anthropic", "chat_completion", "anthropic_native.AsyncAnthropic"),
        ],
    )
    def test_provider_for_applies_every_client_option_from_settings(
        self,
        provider_name: str,
        api_family: str,
        sdk: str,
    ) -> None:
        settings = ModelSettings(
            provider=cast(Any, provider_name),
            model="model-a",
            api_key="test-key",
            base_url="https://gateway.example/v1",
            api_family=cast(Any, api_family),
            timeout=12.5,
            max_retries=5,
            request_headers={"X-Gateway-Key": "gateway-key"},
        )
        provider = provider_for(settings)
        with patch(f"dlightrag.engine.ai.providers.{sdk}") as client_class:
            cast(Any, provider)._get_client()

        assert cast(Any, provider)._api_family == api_family
        http_client = client_class.call_args.kwargs["http_client"]
        client_class.assert_called_once_with(
            api_key="test-key",
            base_url="https://gateway.example/v1",
            timeout=12.5,
            max_retries=5,
            default_headers={"X-Gateway-Key": "gateway-key"},
            http_client=http_client,
        )
        # A redirect never carries the Connection's credential headers to another host.
        assert http_client.follow_redirects is False

    @pytest.mark.parametrize(
        ("api_family", "path"),
        [("chat_completion", "/chat/completions"), ("response", "/responses")],
    )
    @pytest.mark.parametrize(
        ("base_url", "strict_root"),
        [
            ("https://api.deepseek.com", "https://api.deepseek.com/beta"),
            ("https://api.deepseek.com/v1", "https://api.deepseek.com/beta"),
            ("https://api.deepseek.com/beta", "https://api.deepseek.com/beta"),
            ("https://gateway.example/v1", "https://gateway.example/v1"),
        ],
    )
    async def test_only_a_strict_schema_request_to_deepseek_goes_to_beta(
        self,
        monkeypatch: pytest.MonkeyPatch,
        base_url: str,
        strict_root: str,
        api_family: str,
        path: str,
    ) -> None:
        sent: list[tuple[str, str]] = []
        pools: list[httpx2.AsyncClient] = []

        def refuse(request: httpx2.Request) -> httpx2.Response:
            sent.append((str(request.url), request.headers["authorization"]))
            return httpx2.Response(400, json={"error": {"message": "recorded"}})

        def pool(**kwargs: Any) -> httpx2.AsyncClient:
            pools.append(httpx2.AsyncClient(transport=httpx2.MockTransport(refuse), **kwargs))
            return pools[-1]

        monkeypatch.setattr(
            "dlightrag.engine.ai.providers.openai_compatible.DefaultAsyncHttpxClient", pool
        )
        provider = cast(
            Any,
            get_provider(
                "openai",
                api_key="test-key",
                base_url=base_url,
                api_family=cast(Any, api_family),
                max_retries=0,
            ),
        )
        strict = {
            "type": "json_schema",
            "json_schema": {"name": "reply", "schema": {"type": "object"}, "strict": True},
        }
        messages = [{"role": "user", "content": "json"}]

        for response_format in (strict, {"type": "json_object"}, None):
            with pytest.raises(APIStatusError):
                await provider.complete(messages, "m", response_format=response_format)
            with pytest.raises(APIStatusError):
                async for _ in provider.stream(messages, "m", response_format=response_format):
                    pass
            with pytest.raises(APIStatusError):
                await provider.complete_tool_turn(
                    messages, "m", tools=[_LOOKUP], response_format=response_format
                )
        await provider.aclose()

        assert [url for url, _ in sent] == [
            *[strict_root + path] * 3,
            *[base_url + path] * 6,
        ]
        assert {credential for _, credential in sent} == {"Bearer test-key"}
        # The copy shares the Connection's one pool, which closing the provider closes.
        assert len(pools) == 1
        assert pools[0].is_closed

    def test_the_gemini_client_does_not_follow_a_redirect(self) -> None:
        provider = get_provider("gemini", api_key="test-key", api_family="interactions")

        client = cast(Any, provider)._get_client()

        assert client._api_client._async_httpx_client.follow_redirects is False

    def test_nothing_but_provider_for_builds_a_provider_from_settings(self) -> None:
        package = Path(dlightrag.__file__).resolve().parent
        registry = package / "engine" / "ai" / "providers" / "__init__.py"
        # The registry's own factory, and every provider class it knows.
        factories = {"get_provider"} | {
            qualified.rsplit(".", 1)[1] for qualified in _PROVIDER_CLASSES.values()
        }
        builders = sorted(
            f"{path.relative_to(package)}: {name}"
            for path in python_files(package)
            if path != registry
            for node in ast.walk(syntax_tree(path))
            if isinstance(node, ast.Call)
            and (
                name := (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else node.func.attr
                    if isinstance(node.func, ast.Attribute)
                    else ""
                )
            )
            in factories
        )

        assert builders == []


class TestAnthropicProvider:
    async def test_a_tool_turn_keeps_effort_and_reply_schema_beside_its_tools(self) -> None:
        p = get_provider("anthropic", api_key="test-key")
        create = AsyncMock(side_effect=RuntimeError("recorded"))

        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = create
            with pytest.raises(RuntimeError, match="recorded"):
                await p.complete_tool_turn(
                    [{"role": "user", "content": "q"}],
                    "claude-sonnet-5-6",
                    tools=[_LOOKUP],
                    model_kwargs={"output_config": {"effort": "high"}},
                    response_format=_REPLY_FORMAT,
                )

        assert create.await_args is not None
        request = create.await_args.kwargs
        assert request["output_config"] == {
            "format": {"type": "json_schema", "schema": _REPLY_SCHEMA},
            "effort": "high",
        }
        assert [tool["name"] for tool in request["tools"]] == ["lookup"]

    @pytest.mark.parametrize("entrypoint", ["complete", "complete_tool_turn"])
    async def test_a_reply_anthropic_could_not_hold_to_its_schema_is_discarded(
        self, entrypoint: str
    ) -> None:
        p = get_provider("anthropic", api_key="test-key")
        response = SimpleNamespace(
            content=[SimpleNamespace(type="tool_use", id="c1", name="lookup", input={})],
            stop_reason="schema_enforcement_failed",
            usage=None,
        )
        options = {"tools": [_LOOKUP]} if entrypoint == "complete_tool_turn" else {}

        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=response)
            with pytest.raises(ProviderUnavailableError):
                await getattr(p, entrypoint)(
                    [{"role": "user", "content": "q"}],
                    "claude-sonnet-5-6",
                    response_format=_REPLY_FORMAT,
                    **options,
                )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("entrypoint", ["stream", "complete_tool_turn_streaming"])
    async def test_a_streamed_reply_anthropic_could_not_hold_to_its_schema_fails(
        self, entrypoint: str
    ) -> None:
        async def events():
            yield SimpleNamespace(
                type="content_block_delta",
                index=0,
                delta=SimpleNamespace(type="text_delta", text='{"label":'),
            )
            yield SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason="schema_enforcement_failed"),
                usage=SimpleNamespace(output_tokens=3),
            )

        async def emit_text(_text: str) -> None:
            return None

        p = get_provider("anthropic", api_key="test-key")
        messages = [{"role": "user", "content": "q"}]
        billed: dict[str, Any] = {}

        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=events())
            with pytest.raises(ProviderUnavailableError):
                if entrypoint == "stream":
                    async for _ in p.stream(
                        messages,
                        "claude-sonnet-5-6",
                        response_format=_REPLY_FORMAT,
                        usage_holder=billed,
                    ):
                        pass
                else:
                    await p.complete_tool_turn_streaming(
                        messages, "claude-sonnet-5-6", tools=[_LOOKUP], emit_text=emit_text
                    )

        if entrypoint == "stream":
            assert billed["usage_details"] == {"output_tokens": 3}

    def test_a_configured_temperature_is_refused_for_anthropic(self) -> None:
        with pytest.raises(ValueError, match="temperature is not supported for anthropic"):
            ModelSettings(provider="anthropic", model="claude-sonnet-5-6", temperature=1.0)

    def test_client_honours_the_configured_base_url(self):
        p = get_provider("anthropic", api_key="test-key", base_url="https://proxy.example/v1")
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            cast(Any, p)._get_client()
        assert sdk.call_args.kwargs["base_url"] == "https://proxy.example/v1"

    @pytest.mark.asyncio
    async def test_complete_extracts_system_message(self):
        p = get_provider("anthropic", api_key="test-key")
        mock_response = MagicMock()
        mock_response.content = [MagicMock(type="text", text="reply")]
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as MockSDK:
            MockSDK.return_value.messages.create = AsyncMock(return_value=mock_response)
            cast(Any, p)._client = None
            result = await p.complete(
                [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "hi"},
                ],
                "claude-sonnet-5-6",
            )
            call_kwargs = MockSDK.return_value.messages.create.call_args[1]
            assert call_kwargs["system"] == [
                {"type": "text", "text": "You are helpful.", "cache_control": {"type": "ephemeral"}}
            ]
            assert call_kwargs["messages"] == [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}
                    ],
                }
            ]
        assert result == "reply"

    @pytest.mark.asyncio
    async def test_every_request_marks_the_prefix_anthropic_may_cache(self):
        """Anthropic caches nothing it is not told to, so the Tool set, the system block and the last
        block of the growing transcript each carry a breakpoint — and nothing else does."""
        p = get_provider("anthropic", api_key="test-key")
        tool = ToolDefinition(
            name="search_web",
            description="Search the open web.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
        )
        response = SimpleNamespace(
            content=[],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=8, output_tokens=3),
        )
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as MockSDK:
            MockSDK.return_value.messages.create = AsyncMock(return_value=response)
            cast(Any, p)._client = None
            await p.complete_tool_turn(
                [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "one"},
                    {"role": "assistant", "content": "looking"},
                    {"role": "user", "content": "two"},
                ],
                "claude-sonnet-5-6",
                tools=[tool],
            )

        request = MockSDK.return_value.messages.create.call_args[1]
        marker = _HOUR_MARKER
        # The system breakpoint covers the Tools as well, so it outlives the transcript beneath it.
        assert request["system"] == [
            {"type": "text", "text": "You are helpful.", "cache_control": marker}
        ]
        assert request["tools"][-1]["cache_control"] == marker
        assert request["messages"][-1] == {
            "role": "user",
            "content": [{"type": "text", "text": "two", "cache_control": marker}],
        }
        assert "cache_control" not in request["messages"][-2]["content"][0]

    @pytest.mark.asyncio
    async def test_a_request_without_tools_or_a_system_message_marks_only_its_transcript(self):
        p = get_provider("anthropic", api_key="test-key")
        response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="reply")],
            stop_reason="end_turn",
            usage=None,
        )
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as MockSDK:
            MockSDK.return_value.messages.create = AsyncMock(return_value=response)
            cast(Any, p)._client = None
            await p.complete([{"role": "user", "content": "hi"}], "claude-sonnet-5-6")

        request = MockSDK.return_value.messages.create.call_args[1]
        assert "system" not in request
        assert "tools" not in request
        assert request["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}

    @staticmethod
    def _a_run_request() -> tuple[list[dict[str, Any]], int]:
        """What a Run sends: the system prompt, the question, two tool calls and their results (the
        transcript), then the tail it composes for this request alone. The prefix is the first five."""
        call = {"type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "You are DlightRAG."},
            {"role": "user", "content": "What changed?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", **call}, {"id": "c2", **call}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "first result"},
            {"role": "tool", "tool_call_id": "c2", "content": "second result"},
            {"role": "user", "content": "Notes this Run holds."},
            {"role": "user", "content": "Remembered about this owner."},
            {"role": "user", "content": "Current date and time, when this Run began: Monday."},
        ]
        return messages, 5

    @pytest.mark.asyncio
    async def test_a_tool_turn_marks_the_end_of_the_stable_prefix_and_nothing_after_it(self):
        """The breakpoint goes on the last block that stays the same from one request to the next
        (Anthropic's guidance for a prompt with a varying suffix): the transcript's last tool
        result. The tail a Run composes for one request alone stands after it, unmarked, so the next
        request reads the transcript back instead of writing the tail again. The earlier one is
        where the previous request ended: the question, before the assistant turn that called."""
        p = cast(AnthropicProvider, get_provider("anthropic", api_key="test-key"))
        assert p.marks_cache_prefix is True
        tool = ToolDefinition(
            name="lookup",
            description="Look it up.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
        )
        response = SimpleNamespace(
            content=[],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=8, output_tokens=3),
        )
        messages, stable_prefix = self._a_run_request()
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=response)
            cast(Any, p)._client = None
            await p.complete_tool_turn(
                messages, "claude-sonnet-5-6", tools=[tool], stable_prefix=stable_prefix
            )

        request = sdk.return_value.messages.create.call_args[1]
        marker = _HOUR_MARKER
        sent = request["messages"]
        # The two results are one user message; its last block, the second result, is the mark.
        assert sent[2]["content"][0]["tool_use_id"] == "c1"
        assert "cache_control" not in sent[2]["content"][0]
        assert sent[2]["content"][1]["tool_use_id"] == "c2"
        assert sent[2]["content"][1]["cache_control"] == marker
        assert [message["role"] for message in sent] == [
            "user",
            "assistant",
            "user",
            "user",
            "user",
            "user",
        ]
        # The question stands before the assistant turn and carries the earlier breakpoint; the
        # turn itself and the three messages of the tail carry none.
        assert sent[0]["content"][-1]["cache_control"] == marker
        for message in [sent[1], *sent[3:]]:
            assert "cache_control" not in json.dumps(message)
        # With the Tool set and the system block, the four the API allows.
        assert request["system"][0]["cache_control"] == marker
        assert request["tools"][-1]["cache_control"] == marker
        assert json.dumps(request).count("cache_control") == 4

    @pytest.mark.asyncio
    async def test_a_streaming_tool_turn_marks_the_stable_prefix_too(self):
        p = cast(AnthropicProvider, get_provider("anthropic", api_key="test-key"))

        async def fake_stream():
            yield SimpleNamespace(
                type="message_start", message=SimpleNamespace(usage=SimpleNamespace(input_tokens=5))
            )
            yield SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason="end_turn"),
                usage=SimpleNamespace(output_tokens=1),
            )

        async def emit_text(_text: str) -> None:
            return None

        messages, stable_prefix = self._a_run_request()
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=fake_stream())
            cast(Any, p)._client = None
            await p.complete_tool_turn_streaming(
                messages,
                "claude-sonnet-5-6",
                tools=[],
                emit_text=emit_text,
                stable_prefix=stable_prefix,
            )

        sent = sdk.return_value.messages.create.call_args[1]["messages"]
        assert sent[0]["content"][-1]["cache_control"] == _HOUR_MARKER
        assert sent[2]["content"][-1]["cache_control"] == _HOUR_MARKER
        assert "cache_control" not in json.dumps([sent[1], *sent[3:]])

    @pytest.mark.asyncio
    async def test_a_prefix_that_ends_where_no_breakpoint_can_sit_is_marked_at_the_block_before(
        self,
    ):
        """An assistant turn that is only thinking holds nothing Anthropic accepts a marker on."""
        p = cast(AnthropicProvider, get_provider("anthropic", api_key="test-key"))
        response = SimpleNamespace(
            content=[],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=8, output_tokens=3),
        )
        messages = [
            {"role": "user", "content": "Question."},
            {
                "role": "assistant",
                "content": "",
                "provider_state": {
                    "thinking_blocks": [
                        {"type": "thinking", "thinking": "Hm.", "signature": "signed"}
                    ]
                },
            },
            {"role": "user", "content": "The tail."},
        ]
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=response)
            cast(Any, p)._client = None
            await p.complete_tool_turn(messages, "claude-sonnet-5-6", tools=[], stable_prefix=2)

        sent = sdk.return_value.messages.create.call_args[1]["messages"]
        assert sent[0]["content"][-1]["cache_control"] == _HOUR_MARKER
        assert "cache_control" not in json.dumps(sent[1:])

    @pytest.mark.asyncio
    async def test_a_request_that_states_no_prefix_is_marked_on_its_last_message(self):
        p = cast(AnthropicProvider, get_provider("anthropic", api_key="test-key"))
        response = SimpleNamespace(
            content=[],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=8, output_tokens=3),
        )
        messages, _ = self._a_run_request()
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=response)
            cast(Any, p)._client = None
            await p.complete_tool_turn(messages, "claude-sonnet-5-6", tools=[])

        sent = sdk.return_value.messages.create.call_args[1]["messages"]
        assert sent[-1]["content"][-1]["cache_control"] == _HOUR_MARKER
        assert "cache_control" not in json.dumps(sent[:-1])

    @pytest.mark.asyncio
    async def test_complete_preserves_token_limit_stop_reason(self):
        p = get_provider("anthropic", api_key="test-key")
        response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="partial")],
            stop_reason="max_tokens",
            usage=None,
        )
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=response)
            cast(Any, p)._client = None
            result = await p.complete(
                [{"role": "user", "content": "hi"}],
                "claude-sonnet-5-6",
            )

        assert result == "partial"
        assert result.stop_reason == "length"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stop_reason", ["max_tokens", "model_context_window_exceeded"])
    async def test_a_tool_stream_cut_off_before_its_input_is_length_not_an_empty_call(
        self, stop_reason
    ):
        p = get_provider("anthropic", api_key="test-key")

        async def fake_stream():
            yield SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(usage=SimpleNamespace(input_tokens=5)),
            )
            yield SimpleNamespace(
                type="content_block_start",
                index=0,
                content_block=SimpleNamespace(type="tool_use", id="call-1", name="ls", input={}),
            )
            yield SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason=stop_reason),
                usage=SimpleNamespace(output_tokens=7),
            )

        async def emit_text(text: str) -> None:
            del text

        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=fake_stream())
            cast(Any, p)._client = None
            turn = await p.complete_tool_turn_streaming(
                [{"role": "user", "content": "q"}],
                "claude-sonnet-5-6",
                tools=[],
                emit_text=emit_text,
            )

        assert turn.stop_reason == "length"
        assert [call.id for call in turn.tool_calls] == ["call-1"]

    @pytest.mark.asyncio
    async def test_complete_defaults_max_tokens(self):
        p = get_provider("anthropic", api_key="test-key")
        mock_response = MagicMock()
        mock_response.content = [MagicMock(type="text", text="ok")]
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as MockSDK:
            MockSDK.return_value.messages.create = AsyncMock(return_value=mock_response)
            cast(Any, p)._client = None
            await p.complete([{"role": "user", "content": "hi"}], "claude-sonnet-5-6")
            call_kwargs = MockSDK.return_value.messages.create.call_args[1]
            assert call_kwargs["max_tokens"] == 8192

    @pytest.mark.asyncio
    async def test_complete_tool_turn_converts_tools_history_and_response(self):
        p = get_provider("anthropic", api_key="test-key")
        tool = ToolDefinition(
            name="search_web",
            description="Search the open web.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
        )
        response = SimpleNamespace(
            content=[
                SimpleNamespace(
                    type="thinking",
                    thinking="Need another source.",
                    signature="anthropic-signature",
                ),
                SimpleNamespace(
                    type="tool_use",
                    id="call-2",
                    name="search_web",
                    input={"query": "inflation"},
                ),
            ],
            stop_reason="tool_use",
            usage=SimpleNamespace(input_tokens=8, output_tokens=3),
        )
        messages = [
            {
                "role": "assistant",
                "content": "",
                "provider_state": {
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "Previous thought.",
                            "signature": "previous-signature",
                        }
                    ]
                },
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "search_web",
                            "arguments": '{"query":"prices"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call-1",
                "name": "search_web",
                "content": "price evidence",
                "is_error": False,
            },
        ]

        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            create = AsyncMock(return_value=response)
            sdk.return_value.messages.create = create
            cast(Any, p)._client = None
            turn = await p.complete_tool_turn(
                messages,
                "claude-sonnet-5-6",
                tools=[tool],
                tool_choice="required",
            )

        await_args = create.await_args
        assert await_args is not None
        request = await_args.kwargs
        assert request["tools"] == [
            {
                "name": "search_web",
                "description": "Search the open web.",
                "input_schema": tool.parameters,
                "cache_control": _HOUR_MARKER,
            }
        ]
        assert request["tool_choice"] == {"type": "any"}
        assert request["messages"] == [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "Previous thought.",
                        "signature": "previous-signature",
                    },
                    {
                        "type": "tool_use",
                        "id": "call-1",
                        "name": "search_web",
                        "input": {"query": "prices"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call-1",
                        "content": "price evidence",
                        "is_error": False,
                        "cache_control": _HOUR_MARKER,
                    }
                ],
            },
        ]
        assert turn.stop_reason == "tool_use"
        assert turn.reasoning == "Need another source."
        assert turn.provider_state == {
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "Need another source.",
                    "signature": "anthropic-signature",
                }
            ]
        }
        assert turn.tool_calls[0].arguments == {"query": "inflation"}
        assert turn.usage_details == {"input_tokens": 8, "output_tokens": 3}

    @pytest.mark.asyncio
    async def test_complete_tool_turn_streaming_preserves_text_thinking_and_tool_calls(self):
        p = get_provider("anthropic", api_key="test-key")

        async def fake_stream():
            yield SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(usage=SimpleNamespace(input_tokens=5)),
            )
            yield SimpleNamespace(
                type="content_block_start",
                index=0,
                content_block=SimpleNamespace(type="thinking", thinking="", signature=""),
            )
            yield SimpleNamespace(
                type="content_block_delta",
                index=0,
                delta=SimpleNamespace(type="thinking_delta", thinking="Think."),
            )
            yield SimpleNamespace(
                type="content_block_delta",
                index=0,
                delta=SimpleNamespace(type="signature_delta", signature="signed"),
            )
            yield SimpleNamespace(
                type="content_block_start",
                index=1,
                content_block=SimpleNamespace(type="text", text="Draft "),
            )
            yield SimpleNamespace(
                type="content_block_delta",
                index=1,
                delta=SimpleNamespace(type="text_delta", text="answer"),
            )
            yield SimpleNamespace(
                type="content_block_start",
                index=2,
                content_block=SimpleNamespace(
                    type="tool_use", id="call-1", name="search_web", input={}
                ),
            )
            yield SimpleNamespace(
                type="content_block_delta",
                index=2,
                delta=SimpleNamespace(type="input_json_delta", partial_json='{"query":'),
            )
            yield SimpleNamespace(
                type="content_block_delta",
                index=2,
                delta=SimpleNamespace(type="input_json_delta", partial_json='"inflation"}'),
            )
            yield SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason="tool_use"),
                usage=SimpleNamespace(output_tokens=7),
            )

        emitted: list[str] = []

        async def emit_text(text: str) -> None:
            emitted.append(text)

        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=fake_stream())
            cast(Any, p)._client = None
            turn = await p.complete_tool_turn_streaming(
                [{"role": "user", "content": "latest inflation"}],
                "claude-sonnet-5-6",
                tools=[],
                emit_text=emit_text,
            )

        assert emitted == ["Draft ", "answer"]
        assert turn.text == "Draft answer"
        assert turn.reasoning == "Think."
        assert turn.tool_calls[0].arguments == {"query": "inflation"}
        assert turn.provider_state == {
            "thinking_blocks": [{"type": "thinking", "thinking": "Think.", "signature": "signed"}]
        }
        assert turn.usage_details == {"input_tokens": 5, "output_tokens": 7}
        # A streaming turn marks its prefix like any other.
        streamed = sdk.return_value.messages.create.call_args[1]
        assert streamed["messages"][-1]["content"][-1]["cache_control"] == _HOUR_MARKER

    @pytest.mark.asyncio
    async def test_complete_tool_turn_streaming_publishes_thinking_deltas(self):
        p = get_provider("anthropic", api_key="test-key")

        async def fake_stream():
            yield SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(
                    usage=SimpleNamespace(input_tokens=5),
                    model="claude-sonnet-5-6",
                ),
            )
            yield SimpleNamespace(
                type="content_block_start",
                index=0,
                content_block=SimpleNamespace(type="thinking", thinking="", signature=""),
            )
            for piece in ("Weigh ", "the evidence."):
                yield SimpleNamespace(
                    type="content_block_delta",
                    index=0,
                    delta=SimpleNamespace(type="thinking_delta", thinking=piece),
                )
            yield SimpleNamespace(
                type="content_block_delta",
                index=0,
                delta=SimpleNamespace(type="signature_delta", signature="signed"),
            )
            yield SimpleNamespace(
                type="content_block_start",
                index=1,
                content_block=SimpleNamespace(type="text", text=""),
            )
            yield SimpleNamespace(
                type="content_block_delta",
                index=1,
                delta=SimpleNamespace(type="text_delta", text="Answer"),
            )
            yield SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason="end_turn"),
                usage=SimpleNamespace(output_tokens=7),
            )

        emitted_text: list[str] = []
        emitted_reasoning: list[str] = []

        async def emit_text(text: str) -> None:
            emitted_text.append(text)

        async def emit_reasoning(text: str) -> None:
            emitted_reasoning.append(text)

        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=fake_stream())
            cast(Any, p)._client = None
            turn = await p.complete_tool_turn_streaming(
                [{"role": "user", "content": "latest inflation"}],
                "claude-sonnet-5-6",
                tools=[],
                emit_text=emit_text,
                emit_reasoning=emit_reasoning,
            )

        assert emitted_text == ["Answer"]
        assert emitted_reasoning == ["Weigh ", "the evidence."]
        assert turn.text == "Answer"
        assert turn.reasoning == "Weigh the evidence."

    @pytest.mark.asyncio
    async def test_complete_routes_thinking_to_top_level(self):
        p = get_provider("anthropic", api_key="test-key")
        mock_response = MagicMock()
        mock_response.content = [MagicMock(type="text", text="thought")]
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as MockSDK:
            MockSDK.return_value.messages.create = AsyncMock(return_value=mock_response)
            cast(Any, p)._client = None
            await p.complete(
                [{"role": "user", "content": "hi"}],
                "claude-sonnet-5-6",
                model_kwargs={"thinking": {"type": "enabled", "budget_tokens": 1024}},
            )
            call_kwargs = MockSDK.return_value.messages.create.call_args[1]
            assert call_kwargs["thinking"] == {"type": "enabled", "budget_tokens": 1024}
            assert "extra_body" not in call_kwargs

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model",
        [
            "claude-sonnet-5-6",
            "claude-opus-5-6",
            "claude-fable-5-2",
            "anthropic.claude-sonnet-5-6-v1:0",
        ],
    )
    async def test_tool_turn_attaches_drop_block_and_beta_header_for_claude_5_models(
        self, model: str
    ) -> None:
        p = get_provider("anthropic", api_key="test-key")
        response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="ok")],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=10, output_tokens=2),
        )
        thinking_input = {"type": "adaptive"}
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=response)
            cast(Any, p)._client = None
            await p.complete_tool_turn(
                [{"role": "user", "content": "hi"}],
                model,
                tools=[],
                model_kwargs={"thinking": thinking_input, "output_config": {"effort": "high"}},
            )
            call_kwargs = sdk.return_value.messages.create.call_args[1]

        assert call_kwargs["thinking"] == {
            "type": "adaptive",
            "block_binding": {"prefix_mismatch_behavior": "drop_block"},
        }
        assert call_kwargs["extra_headers"] == {
            "anthropic-beta": "thinking-binding-controls-2026-08-01"
        }
        # Caller dict is never mutated in place.
        assert thinking_input == {"type": "adaptive"}

    @pytest.mark.asyncio
    async def test_streaming_tool_turn_attaches_drop_block_and_merges_existing_beta_header(
        self,
    ) -> None:
        p = get_provider(
            "anthropic",
            api_key="test-key",
            request_headers={"Anthropic-Beta": "context-1m-2025-08-07"},
        )

        async def fake_stream():
            yield SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(
                    usage=SimpleNamespace(input_tokens=5),
                    model="claude-fable-5-2",
                    input_transformations=[],
                ),
            )
            yield SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason="end_turn"),
                usage=SimpleNamespace(output_tokens=2),
            )

        async def emit_text(_text: str) -> None:
            return None

        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=fake_stream())
            cast(Any, p)._client = None
            await p.complete_tool_turn_streaming(
                [{"role": "user", "content": "hi"}],
                "claude-fable-5-2",
                tools=[],
                emit_text=emit_text,
                model_kwargs={"thinking": {"type": "adaptive"}},
            )
            call_kwargs = sdk.return_value.messages.create.call_args[1]

        assert call_kwargs["thinking"] == {
            "type": "adaptive",
            "block_binding": {"prefix_mismatch_behavior": "drop_block"},
        }
        assert call_kwargs["extra_headers"] == {
            "anthropic-beta": "context-1m-2025-08-07,thinking-binding-controls-2026-08-01"
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model", "base_url", "thinking"),
        [
            # Older Claude 4.x / 3.x models never receive block_binding or the beta header.
            ("claude-opus-4-6", None, {"type": "enabled", "budget_tokens": 2048}),
            ("claude-sonnet-4-5-20250929", None, {"type": "adaptive"}),
            ("claude-3-7-sonnet-20250219", None, {"type": "enabled", "budget_tokens": 2048}),
            # Non-Anthropic gateways never receive Anthropic-only beta controls.
            ("claude-sonnet-5-6", "https://gateway.example/v1", {"type": "adaptive"}),
            ("claude-fable-5-2", "https://api.deepseek.com/anthropic", {"type": "adaptive"}),
            # Disabled thinking never attaches block_binding.
            ("claude-sonnet-5-6", None, {"type": "disabled"}),
        ],
    )
    async def test_drop_block_is_omitted_for_older_models_gateways_and_disabled_thinking(
        self,
        model: str,
        base_url: str | None,
        thinking: dict[str, Any],
    ) -> None:
        p = get_provider("anthropic", api_key="test-key", base_url=base_url)
        response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="ok")],
            stop_reason="end_turn",
            usage=None,
        )
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=response)
            cast(Any, p)._client = None
            await p.complete_tool_turn(
                [{"role": "user", "content": "hi"}],
                model,
                tools=[],
                model_kwargs={"thinking": dict(thinking)},
            )
            call_kwargs = sdk.return_value.messages.create.call_args[1]

        assert call_kwargs["thinking"] == thinking
        assert "extra_headers" not in call_kwargs

    @pytest.mark.asyncio
    async def test_single_shot_complete_attaches_drop_block_when_replaying_thinking_blocks(
        self,
    ) -> None:
        p = get_provider("anthropic", api_key="test-key")
        response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="ok")],
            stop_reason="end_turn",
            usage=None,
        )
        messages = [
            {"role": "user", "content": "q1"},
            {
                "role": "assistant",
                "content": "a1",
                "provider_state": {
                    "thinking_blocks": [{"type": "thinking", "thinking": "t1", "signature": "sig1"}]
                },
            },
            {"role": "user", "content": "q2"},
        ]
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=response)
            cast(Any, p)._client = None
            await p.complete(
                messages,
                "claude-opus-5-6",
                model_kwargs={"thinking": {"type": "adaptive"}},
            )
            call_kwargs = sdk.return_value.messages.create.call_args[1]

        assert call_kwargs["thinking"] == {
            "type": "adaptive",
            "block_binding": {"prefix_mismatch_behavior": "drop_block"},
        }
        assert call_kwargs["extra_headers"] == {
            "anthropic-beta": "thinking-binding-controls-2026-08-01"
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model", "base_url", "bound"),
        [
            # These models think adaptively with no `thinking` stated, so it can be stated.
            ("claude-opus-5-6", None, True),
            ("claude-opus-4-6", None, False),
            ("claude-opus-5-6", "https://gateway.example/v1", False),
        ],
    )
    async def test_a_tool_turn_with_no_reasoning_level_states_adaptive_thinking_to_bind(
        self, model: str, base_url: str | None, bound: bool
    ) -> None:
        p = get_provider("anthropic", api_key="test-key", base_url=base_url)
        response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="ok")],
            stop_reason="end_turn",
            usage=None,
        )
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=response)
            cast(Any, p)._client = None
            await p.complete_tool_turn([{"role": "user", "content": "hi"}], model, tools=[])
            call_kwargs = sdk.return_value.messages.create.call_args[1]

        if bound:
            assert call_kwargs["thinking"] == {
                "type": "adaptive",
                "block_binding": {"prefix_mismatch_behavior": "drop_block"},
            }
            assert call_kwargs["extra_headers"] == {
                "anthropic-beta": "thinking-binding-controls-2026-08-01"
            }
        else:
            assert "thinking" not in call_kwargs
            assert "extra_headers" not in call_kwargs

    @pytest.mark.asyncio
    @pytest.mark.parametrize("replays", [True, False])
    async def test_a_single_shot_call_with_no_reasoning_level_binds_only_replayed_thinking(
        self, replays: bool
    ) -> None:
        p = get_provider("anthropic", api_key="test-key")
        response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="ok")],
            stop_reason="end_turn",
            usage=None,
        )
        answer: dict[str, Any] = {"role": "assistant", "content": "a1"}
        if replays:
            answer["provider_state"] = {
                "thinking_blocks": [{"type": "thinking", "thinking": "", "signature": "sig"}]
            }
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=response)
            cast(Any, p)._client = None
            await p.complete(
                [{"role": "user", "content": "q1"}, answer, {"role": "user", "content": "q2"}],
                "claude-opus-5-6",
            )
            call_kwargs = sdk.return_value.messages.create.call_args[1]

        assert ("thinking" in call_kwargs) is replays
        assert ("extra_headers" in call_kwargs) is replays

    @pytest.mark.asyncio
    async def test_caller_explicit_block_binding_is_respected_with_beta_header(self) -> None:
        p = get_provider("anthropic", api_key="test-key")
        response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="ok")],
            stop_reason="end_turn",
            usage=None,
            input_transformations=[
                SimpleNamespace(
                    type="thinking_dropped",
                    path="messages.1.content.0",
                    reason="prefix_binding_mismatch",
                )
            ],
        )
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=response)
            cast(Any, p)._client = None
            await p.complete_tool_turn(
                [{"role": "user", "content": "hi"}],
                "claude-sonnet-5-6",
                tools=[],
                model_kwargs={
                    "thinking": {
                        "type": "adaptive",
                        "block_binding": {"prefix_mismatch_behavior": "error"},
                    }
                },
            )
            call_kwargs = sdk.return_value.messages.create.call_args[1]

        assert call_kwargs["thinking"] == {
            "type": "adaptive",
            "block_binding": {"prefix_mismatch_behavior": "error"},
        }
        assert call_kwargs["extra_headers"] == {
            "anthropic-beta": "thinking-binding-controls-2026-08-01"
        }

    @pytest.mark.asyncio
    async def test_streaming_empty_delta_transformations_do_not_clobber_message_start_drops(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        p = get_provider("anthropic", api_key="test-key")

        async def fake_stream():
            yield SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(
                    usage=SimpleNamespace(input_tokens=5),
                    model="claude-opus-5-6",
                    input_transformations=[
                        SimpleNamespace(
                            type="thinking_dropped",
                            path="messages.1.content.0",
                            reason="prefix_binding_mismatch",
                        )
                    ],
                ),
            )
            yield SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason="end_turn"),
                usage=SimpleNamespace(output_tokens=2),
                input_transformations=[],
            )

        async def emit_text(_text: str) -> None:
            return None

        with (
            caplog.at_level("WARNING"),
            patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk,
        ):
            sdk.return_value.messages.create = AsyncMock(return_value=fake_stream())
            cast(Any, p)._client = None
            await p.complete_tool_turn_streaming(
                [{"role": "user", "content": "hi"}],
                "claude-opus-5-6",
                tools=[],
                emit_text=emit_text,
                model_kwargs={"thinking": {"type": "adaptive"}},
            )

        assert "dropped 1 mismatched thinking block(s)" in caplog.text

    @pytest.mark.asyncio
    async def test_json_object_response_format_is_rejected(self):
        p = get_provider("anthropic", api_key="test-key")
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as MockSDK:
            cast(Any, p)._client = None
            with pytest.raises(ValueError, match="json_schema"):
                await p.complete(
                    [{"role": "user", "content": "hi"}],
                    "claude-sonnet-5-6",
                    response_format={"type": "json_object"},
                )
            MockSDK.return_value.messages.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_json_schema_response_format_uses_output_config(self):
        p = get_provider("anthropic", api_key="test-key")
        mock_response = MagicMock()
        mock_response.content = [MagicMock(type="text", text='{"answer": "ok"}')]
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as MockSDK:
            MockSDK.return_value.messages.create = AsyncMock(return_value=mock_response)
            cast(Any, p)._client = None
            await p.complete(
                [{"role": "user", "content": "hi"}],
                "claude-sonnet-5-6",
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "demo_plan", "schema": schema, "strict": True},
                },
            )
            call_kwargs = MockSDK.return_value.messages.create.call_args[1]
            assert call_kwargs["output_config"] == {
                "format": {"type": "json_schema", "schema": schema}
            }
            assert "system" not in call_kwargs

    @pytest.mark.asyncio
    async def test_json_schema_and_reasoning_effort_share_output_config(self):
        p = get_provider("anthropic", api_key="test-key")
        mock_response = MagicMock()
        mock_response.content = [MagicMock(type="text", text='{"answer": "ok"}')]
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as MockSDK:
            MockSDK.return_value.messages.create = AsyncMock(return_value=mock_response)
            cast(Any, p)._client = None
            await p.complete(
                [{"role": "user", "content": "hi"}],
                "claude-opus-5-6",
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "demo_plan", "schema": schema, "strict": True},
                },
                model_kwargs={
                    "thinking": {"type": "adaptive"},
                    "output_config": {"effort": "high"},
                },
            )
            call_kwargs = MockSDK.return_value.messages.create.call_args[1]
            assert call_kwargs["thinking"] == {"type": "adaptive"}
            assert call_kwargs["output_config"] == {
                "format": {"type": "json_schema", "schema": schema},
                "effort": "high",
            }

    @pytest.mark.asyncio
    async def test_complete_converts_https_image_url(self):
        p = get_provider("anthropic", api_key="test-key")
        mock_response = MagicMock()
        mock_response.content = [MagicMock(type="text", text="ok")]
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as MockSDK:
            MockSDK.return_value.messages.create = AsyncMock(return_value=mock_response)
            cast(Any, p)._client = None
            await p.complete(
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": "https://example.com/chart.png"},
                            },
                            {"type": "text", "text": "describe"},
                        ],
                    }
                ],
                "claude-sonnet-5-6",
            )
            call_kwargs = MockSDK.return_value.messages.create.call_args[1]
            assert call_kwargs["messages"][0]["content"][0] == {
                "type": "image",
                "source": {"type": "url", "url": "https://example.com/chart.png"},
            }

    @pytest.mark.asyncio
    async def test_complete_handles_thinking_blocks_and_usage(self):
        p = get_provider("anthropic", api_key="test-key")
        mock_response = MagicMock()
        mock_response.content = [
            MagicMock(type="thinking", thinking="let me think"),
            MagicMock(type="text", text="answer"),
        ]
        mock_response.usage = SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            cache_read_input_tokens=3,
            cache_creation=SimpleNamespace(ephemeral_5m_input_tokens=7),
        )
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as MockSDK:
            MockSDK.return_value.messages.create = AsyncMock(return_value=mock_response)
            cast(Any, p)._client = None
            result = await p.complete(
                [{"role": "user", "content": "hi"}],
                "claude-sonnet-5-6",
                model_kwargs={"thinking": {"type": "enabled", "budget_tokens": 1024}},
            )
        assert result == "answer"
        assert result.reasoning == "let me think"
        assert result.usage_details == {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_input_tokens": 3,
            "cache_creation.ephemeral_5m_input_tokens": 7,
        }

    @pytest.mark.asyncio
    async def test_stream_merges_message_start_and_delta_usage(self):
        p = get_provider("anthropic", api_key="test-key")
        holder: dict[str, Any] = {}

        async def fake_stream():
            yield SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(usage=SimpleNamespace(input_tokens=10, output_tokens=0)),
            )
            yield SimpleNamespace(
                type="content_block_delta",
                delta=SimpleNamespace(type="text_delta", text="hi"),
            )
            yield SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason="end_turn"),
                usage=SimpleNamespace(output_tokens=6),
            )

        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as MockSDK:
            MockSDK.return_value.messages.create = AsyncMock(return_value=fake_stream())
            cast(Any, p)._client = None
            tokens = [
                t
                async for t in cast(Any, p).stream(
                    [{"role": "user", "content": "hi"}],
                    "claude-sonnet-5-6",
                    usage_holder=holder,
                )
            ]

        assert tokens == ["hi"]
        assert holder == {"usage_details": {"input_tokens": 10, "output_tokens": 6}}

    async def test_stream_tool_text_replays_native_tool_history(self):

        p = get_provider("anthropic", api_key="test-key")

        async def fake_stream():
            yield SimpleNamespace(
                type="content_block_delta",
                delta=SimpleNamespace(type="text_delta", text="final "),
            )
            yield SimpleNamespace(
                type="content_block_delta",
                delta=SimpleNamespace(type="text_delta", text="answer"),
            )
            yield SimpleNamespace(type="message_stop")

        messages = [
            {
                "role": "assistant",
                "content": "",
                "provider_state": {
                    "thinking_blocks": [
                        {
                            "type": "thinking",
                            "thinking": "thought",
                            "signature": "signature",
                        }
                    ]
                },
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "search", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call-1",
                "name": "search",
                "content": "evidence",
                "is_error": False,
            },
        ]
        with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
            create = AsyncMock(return_value=fake_stream())
            sdk.return_value.messages.create = create
            cast(Any, p)._client = None
            tokens = [
                token
                async for token in p.stream_tool_text(
                    messages,
                    "claude-sonnet-5-6",
                )
            ]

        assert tokens == ["final ", "answer"]
        await_args = create.await_args
        assert await_args is not None
        assert await_args.kwargs["messages"][0]["content"][0]["signature"] == "signature"
        assert await_args.kwargs["messages"][1]["content"][0]["type"] == "tool_result"


def _response_event(event_type: str, **values: Any) -> SimpleNamespace:
    return SimpleNamespace(type=event_type, **values)


class _ResponseEventStream(AsyncIterator[Any]):
    def __init__(self, events: list[SimpleNamespace]) -> None:
        self._events = iter(events)
        self.closed = False

    def __aiter__(self) -> _ResponseEventStream:
        return self

    async def __anext__(self) -> Any:
        try:
            return next(self._events)
        except StopIteration as exc:
            raise StopAsyncIteration from exc

    async def close(self) -> None:
        self.closed = True


class _BlockingResponseEventStream(AsyncIterator[Any]):
    def __init__(self) -> None:
        self._emitted = False
        self._blocked = asyncio.Event()
        self.closed = False

    def __aiter__(self) -> _BlockingResponseEventStream:
        return self

    async def __anext__(self) -> Any:
        if not self._emitted:
            self._emitted = True
            return _response_event("response.output_text.delta", delta="partial")
        await self._blocked.wait()
        raise StopAsyncIteration

    async def close(self) -> None:
        self.closed = True


class TestOpenAICompatibleProvider:
    async def test_complete_returns_content(self):
        p = get_provider("openai", api_key="test-key")
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="hello"))]
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(return_value=mock_response)
            result = await p.complete([{"role": "user", "content": "hi"}], "gpt-5.4-mini")
        assert result == "hello"

    @pytest.mark.asyncio
    async def test_complete_preserves_token_limit_stop_reason(self):
        p = get_provider("openai", api_key="test-key")
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="partial", model_extra=None),
                    finish_reason="length",
                )
            ],
            usage=None,
        )
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(return_value=response)
            result = await p.complete([{"role": "user", "content": "hi"}], "gpt-5.4-mini")

        assert result == "partial"
        assert result.stop_reason == "length"

    @pytest.mark.asyncio
    async def test_a_tool_turn_the_output_limit_cut_off_is_length_with_its_calls(self):
        p = get_provider("openai", api_key="test-key")
        function = SimpleNamespace(name="write", arguments='{"path":"a.md","content":"Hel')
        message = SimpleNamespace(
            content=None,
            tool_calls=[SimpleNamespace(id="call-1", type="function", function=function)],
            model_extra=None,
        )
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="length")],
            usage=None,
        )
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(return_value=response)
            turn = await p.complete_tool_turn(
                [{"role": "user", "content": "q"}],
                "mimo-v2.6-flash",
                tools=[],
            )

        assert turn.stop_reason == "length"
        assert [call.id for call in turn.tool_calls] == ["call-1"]

    @pytest.mark.parametrize(
        ("response_format", "expected_text"),
        [
            (None, None),
            ({"type": "json_object"}, {"format": {"type": "json_object"}}),
        ],
    )
    async def test_response_complete_maps_plain_text_and_json_object_formats(
        self,
        response_format: dict[str, Any] | None,
        expected_text: dict[str, Any] | None,
    ) -> None:
        p = get_provider(
            "openai",
            api_key="test-key",
            api_family="response",
        )
        response = SimpleNamespace(
            status="completed",
            output=[
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="output_text", text="answer")],
                )
            ],
            usage=None,
        )
        with patch.object(p, "_get_client") as mock_client:
            create = AsyncMock(return_value=response)
            mock_client.return_value.responses.create = create
            result = await p.complete(
                [{"role": "user", "content": "hi"}],
                "gpt-5.4",
                response_format=response_format,
            )

        assert result == "answer"
        await_args = create.await_args
        assert await_args is not None
        if expected_text is None:
            assert "text" not in await_args.kwargs
        else:
            assert await_args.kwargs["text"] == expected_text

    @pytest.mark.asyncio
    async def test_response_complete_maps_token_limit_and_nested_usage(self):
        p = get_provider(
            "openai",
            api_key="test-key",
            api_family="response",
        )
        response = SimpleNamespace(
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="max_output_tokens"),
            output=[
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="output_text", text="partial")],
                )
            ],
            usage=SimpleNamespace(
                input_tokens=4,
                input_tokens_details=SimpleNamespace(cached_tokens=3),
                output_tokens=2,
            ),
        )
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.responses.create = AsyncMock(return_value=response)
            result = await p.complete([{"role": "user", "content": "hi"}], "gpt-5.4")

        assert result == "partial"
        assert result.stop_reason == "length"
        assert result.usage_details == {
            "input_tokens": 4,
            "input_tokens_details.cached_tokens": 3,
            "output_tokens": 2,
        }

    @pytest.mark.parametrize(
        ("status", "output", "incomplete_reason", "message"),
        [
            ("failed", [], None, "failed"),
            ("cancelled", [], None, "unsupported status"),
            ("incomplete", [], "content_filter", "incomplete"),
            ("completed", [], None, "without text"),
            (
                "completed",
                [
                    SimpleNamespace(
                        type="message",
                        content=[SimpleNamespace(type="refusal", refusal="no")],
                    )
                ],
                None,
                "refused",
            ),
        ],
    )
    async def test_response_complete_rejects_non_output_terminal_states(
        self,
        status: str,
        output: list[SimpleNamespace],
        incomplete_reason: str | None,
        message: str,
    ) -> None:
        p = get_provider(
            "openai",
            api_key="test-key",
            api_family="response",
        )
        response = SimpleNamespace(
            status=status,
            error=SimpleNamespace(code="provider_error") if status == "failed" else None,
            incomplete_details=(
                SimpleNamespace(reason=incomplete_reason) if incomplete_reason else None
            ),
            output=output,
            usage=None,
        )
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.responses.create = AsyncMock(return_value=response)
            with pytest.raises(ResponseStatusError, match=message):
                await p.complete([{"role": "user", "content": "hi"}], "gpt-5.4")

    @pytest.mark.asyncio
    async def test_response_tool_turn_preserves_invalid_arguments_for_local_rejection(self):
        p = get_provider(
            "openai",
            api_key="test-key",
            api_family="response",
        )
        response = SimpleNamespace(
            status="completed",
            output=[
                SimpleNamespace(
                    id="fc-item",
                    type="function_call",
                    status="completed",
                    call_id="call-1",
                    name="lookup",
                    arguments='{"value":',
                )
            ],
            usage=None,
        )
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.responses.create = AsyncMock(return_value=response)
            turn = await p.complete_tool_turn(
                [{"role": "user", "content": "hi"}],
                "gpt-5.4",
                tools=[],
            )

        assert turn.stop_reason == "tool_use"
        assert turn.tool_calls[0].id == "call-1"
        assert turn.tool_calls[0].id != "fc-item"
        assert turn.tool_calls[0].arguments == {}
        assert turn.tool_calls[0].argument_error is not None

    @pytest.mark.asyncio
    async def test_response_streaming_tool_turn_reconciles_final_items_without_duplication(self):
        p = get_provider("openai", api_key="test-key", api_family="response")
        message = SimpleNamespace(
            id="msg-1",
            type="message",
            status="completed",
            role="assistant",
            content=[SimpleNamespace(type="output_text", text="Checking.")],
        )
        call = SimpleNamespace(
            id="fc-item-1",
            type="function_call",
            status="completed",
            call_id="call-1",
            name="lookup",
            arguments='{"value":"one"}',
        )
        response = SimpleNamespace(
            status="completed",
            output=[message, call],
            usage=SimpleNamespace(input_tokens=4, output_tokens=3),
        )
        stream = _ResponseEventStream(
            [
                _response_event("response.output_text.delta", delta=""),
                _response_event("response.output_text.delta", delta="Check"),
                _response_event("response.output_text.delta", delta="ing."),
                _response_event("response.output_item.done", output_index=0, item=message),
                _response_event(
                    "response.function_call_arguments.delta",
                    output_index=1,
                    item_id="fc-item-1",
                    delta='{"value":',
                ),
                _response_event(
                    "response.function_call_arguments.delta",
                    output_index=1,
                    item_id="fc-item-1",
                    delta='"one"}',
                ),
                _response_event(
                    "response.function_call_arguments.done",
                    output_index=1,
                    item_id="fc-item-1",
                    name="lookup",
                    arguments='{"value":"one"}',
                ),
                _response_event("response.output_item.done", output_index=1, item=call),
                _response_event("response.completed", response=response),
            ]
        )
        emitted: list[str] = []

        async def emit_text(text: str) -> None:
            emitted.append(text)

        with patch.object(p, "_get_client") as mock_client:
            create = AsyncMock(return_value=stream)
            mock_client.return_value.responses.create = create
            turn = await p.complete_tool_turn_streaming(
                [{"role": "user", "content": "hi"}],
                "gpt-5.4",
                tools=[],
                emit_text=emit_text,
            )

        assert emitted == ["", "Check", "ing."]
        assert turn.text == "Checking."
        assert turn.tool_calls[0].arguments == {"value": "one"}
        assert turn.usage_details == {"input_tokens": 4, "output_tokens": 3}
        assert turn.provider_state is not None
        replay = turn.provider_state["response_replay"]
        assert replay["items"][1]["arguments"] == '{"value":"one"}'
        assert stream.closed is True
        assert create.await_args is not None
        assert create.await_args.kwargs["stream"] is True
        mock_client.return_value.chat.completions.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_response_streaming_tool_turn_publishes_reasoning_deltas(self):
        p = get_provider("openai", api_key="test-key", api_family="response")
        message = SimpleNamespace(
            id="msg-1",
            type="message",
            status="completed",
            role="assistant",
            content=[SimpleNamespace(type="output_text", text="Answer")],
        )
        response = SimpleNamespace(
            status="completed",
            output=[message],
            usage=SimpleNamespace(input_tokens=1, output_tokens=2),
        )
        stream = _ResponseEventStream(
            [
                _response_event("response.reasoning_summary_text.delta", delta="Check "),
                _response_event("response.reasoning_text.delta", delta="the page."),
                _response_event("response.output_text.delta", delta="Answer"),
                _response_event("response.output_item.done", output_index=0, item=message),
                _response_event("response.completed", response=response),
            ]
        )
        emitted_text: list[str] = []
        emitted_reasoning: list[str] = []

        async def emit_text(text: str) -> None:
            emitted_text.append(text)

        async def emit_reasoning(text: str) -> None:
            emitted_reasoning.append(text)

        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.responses.create = AsyncMock(return_value=stream)
            turn = await p.complete_tool_turn_streaming(
                [{"role": "user", "content": "hi"}],
                "gpt-5.4",
                tools=[],
                emit_text=emit_text,
                emit_reasoning=emit_reasoning,
            )

        assert emitted_text == ["Answer"]
        assert emitted_reasoning == ["Check ", "the page."]
        assert turn.text == "Answer"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("entrypoint", ["stream", "stream_tool_text"])
    async def test_response_text_stream_entrypoints_share_terminal_usage(
        self, entrypoint: str
    ) -> None:
        p = get_provider("openai", api_key="test-key", api_family="response")
        message = SimpleNamespace(
            id="msg-1",
            type="message",
            status="completed",
            role="assistant",
            content=[SimpleNamespace(type="output_text", text="hello")],
        )
        response = SimpleNamespace(
            status="completed",
            output=[message],
            usage=SimpleNamespace(input_tokens=4, output_tokens=1),
        )
        stream = _ResponseEventStream(
            [
                _response_event("response.output_text.delta", delta="hel"),
                _response_event("response.output_text.delta", delta="lo"),
                _response_event("response.output_item.done", output_index=0, item=message),
                _response_event("response.completed", response=response),
            ]
        )
        holder: dict[str, Any] = {}
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.responses.create = AsyncMock(return_value=stream)
            method = getattr(p, entrypoint)
            tokens = [
                token
                async for token in method(
                    [{"role": "user", "content": "hi"}],
                    "gpt-5.4",
                    usage_holder=holder,
                )
            ]

        assert tokens == ["hel", "lo"]
        assert holder == {"usage_details": {"input_tokens": 4, "output_tokens": 1}}
        assert stream.closed is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("events", "message"),
        [
            ([_response_event("error", code="bad", message="provider broke")], "provider broke"),
            ([], "terminal"),
            (
                [
                    _response_event(
                        "response.failed",
                        response=SimpleNamespace(
                            status="failed",
                            error=SimpleNamespace(code="provider_error"),
                            output=[],
                            usage=None,
                        ),
                    )
                ],
                "failed",
            ),
            (
                [
                    _response_event(
                        "response.incomplete",
                        response=SimpleNamespace(
                            status="incomplete",
                            incomplete_details=SimpleNamespace(reason="content_filter"),
                            output=[],
                            usage=None,
                        ),
                    )
                ],
                "incomplete",
            ),
            (
                [
                    _response_event(
                        "response.cancelled",
                        response=SimpleNamespace(
                            status="cancelled",
                            output=[],
                            usage=None,
                        ),
                    )
                ],
                "cancelled",
            ),
            (
                [
                    _response_event(
                        "response.output_item.done",
                        output_index=0,
                        item=SimpleNamespace(
                            id="msg-1",
                            type="message",
                            status="completed",
                            role="assistant",
                            content=[SimpleNamespace(type="refusal", refusal="no")],
                        ),
                    ),
                    _response_event(
                        "response.completed",
                        response=SimpleNamespace(
                            status="completed",
                            output=[
                                SimpleNamespace(
                                    id="msg-1",
                                    type="message",
                                    status="completed",
                                    role="assistant",
                                    content=[SimpleNamespace(type="refusal", refusal="no")],
                                )
                            ],
                            usage=None,
                        ),
                    ),
                ],
                "refused",
            ),
        ],
    )
    async def test_response_stream_rejects_error_failed_or_missing_terminal(
        self, events: list[SimpleNamespace], message: str
    ) -> None:
        p = get_provider("openai", api_key="test-key", api_family="response")
        stream = _ResponseEventStream(events)
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.responses.create = AsyncMock(return_value=stream)
            with pytest.raises(ResponseStatusError, match=message):
                _ = [
                    token
                    async for token in p.stream([{"role": "user", "content": "hi"}], "gpt-5.4")
                ]
        assert stream.closed is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("entrypoint", ["stream", "stream_tool_text"])
    async def test_response_text_stream_close_closes_the_http_stream(self, entrypoint: str) -> None:
        p = get_provider("openai", api_key="test-key", api_family="response")
        stream = _BlockingResponseEventStream()
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.responses.create = AsyncMock(return_value=stream)
            method = getattr(p, entrypoint)
            tokens = method([{"role": "user", "content": "hi"}], "gpt-5.4")
            assert await anext(tokens) == "partial"
            await tokens.aclose()

        assert stream.closed is True

    @pytest.mark.asyncio
    async def test_response_stream_cancellation_closes_the_http_stream(self):
        p = get_provider("openai", api_key="test-key", api_family="response")
        stream = _BlockingResponseEventStream()
        emitted = asyncio.Event()

        async def emit_text(_text: str) -> None:
            emitted.set()

        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.responses.create = AsyncMock(return_value=stream)
            task = asyncio.create_task(
                p.complete_tool_turn_streaming(
                    [{"role": "user", "content": "hi"}],
                    "gpt-5.4",
                    tools=[],
                    emit_text=emit_text,
                )
            )
            await asyncio.wait_for(emitted.wait(), timeout=1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert stream.closed is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("api_family", ["chat_completion", "response"])
    async def test_a_tool_turn_sends_the_reply_schema_beside_its_tools(
        self, api_family: str
    ) -> None:
        p = get_provider("openai", api_key="test-key", api_family=cast(Any, api_family))
        create = AsyncMock(side_effect=RuntimeError("recorded"))

        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = create
            mock_client.return_value.responses.create = create
            with pytest.raises(RuntimeError, match="recorded"):
                await p.complete_tool_turn(
                    [{"role": "user", "content": "q"}],
                    "m",
                    tools=[_LOOKUP],
                    response_format=_REPLY_FORMAT,
                )

        assert create.await_args is not None
        request = create.await_args.kwargs
        assert [tool.get("function", tool)["name"] for tool in request["tools"]] == ["lookup"]
        if api_family == "response":
            assert request["text"]["format"] == {
                "type": "json_schema",
                **_REPLY_FORMAT["json_schema"],
            }
        else:
            assert request["response_format"] == _REPLY_FORMAT

    @pytest.mark.asyncio
    async def test_complete_tool_turn_sends_tools_and_normalizes_calls(self):
        p = get_provider("openai", api_key="test-key")
        function = SimpleNamespace(name="search_web", arguments='{"query":"inflation"}')
        tool_call = SimpleNamespace(id="call-1", type="function", function=function)
        message = SimpleNamespace(
            content=None,
            tool_calls=[tool_call],
            model_extra={
                "reasoning_content": "Need current evidence.",
                "reasoning_details": [{"type": "reasoning.encrypted", "data": "opaque"}],
            },
        )
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
            usage=SimpleNamespace(prompt_tokens=4, completion_tokens=2),
        )
        tool = ToolDefinition(
            name="search_web",
            description="Search the open web.",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        )

        with patch.object(p, "_get_client") as mock_client:
            create = AsyncMock(return_value=response)
            mock_client.return_value.chat.completions.create = create
            turn = await p.complete_tool_turn(
                [{"role": "user", "content": "latest inflation"}],
                "mimo-v2.6-flash",
                tools=[tool],
                tool_choice="required",
            )

        await_args = create.await_args
        assert await_args is not None
        request = await_args.kwargs
        assert request["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": "search_web",
                    "description": "Search the open web.",
                    "parameters": tool.parameters,
                    "strict": False,
                },
            }
        ]
        assert request["tool_choice"] == "required"
        assert turn.stop_reason == "tool_use"
        assert turn.text == ""
        assert turn.reasoning == "Need current evidence."
        assert turn.provider_state == {
            "reasoning_content": "Need current evidence.",
            "reasoning_details": [{"type": "reasoning.encrypted", "data": "opaque"}],
        }
        assert turn.tool_calls[0].id == "call-1"
        assert turn.tool_calls[0].name == "search_web"
        assert turn.tool_calls[0].arguments == {"query": "inflation"}
        assert turn.tool_calls[0].argument_error is None
        assert turn.usage_details == {"prompt_tokens": 4, "completion_tokens": 2}

        replay = {
            "role": "assistant",
            "content": "",
            "tool_calls": [],
            "provider_state": turn.provider_state,
        }
        with patch.object(p, "_get_client") as replay_client:
            replay_client.return_value.chat.completions.create = AsyncMock(
                return_value=SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="done", tool_calls=None, model_extra=None
                            ),
                            finish_reason="stop",
                        )
                    ],
                    usage=None,
                )
            )
            await p.complete_tool_turn([replay], "mimo-v2.6-flash", tools=[])
        replay_args = replay_client.return_value.chat.completions.create.await_args
        assert replay_args is not None
        replay_message = replay_args.kwargs["messages"][0]
        assert "provider_state" not in replay_message
        assert replay_message["reasoning_content"] == "Need current evidence."
        assert replay_message["reasoning_details"] == [
            {"type": "reasoning.encrypted", "data": "opaque"}
        ]

    @pytest.mark.asyncio
    async def test_complete_tool_turn_preserves_bad_arguments_for_the_loop_to_reject(self):
        p = get_provider("openai", api_key="test-key")
        function = SimpleNamespace(name="search_web", arguments='{"query":')
        message = SimpleNamespace(
            content=None,
            tool_calls=[SimpleNamespace(id="call-1", type="function", function=function)],
            model_extra=None,
        )
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
            usage=None,
        )

        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(return_value=response)
            turn = await p.complete_tool_turn(
                [{"role": "user", "content": "q"}],
                "mimo-v2.6-flash",
                tools=[],
            )

        assert turn.tool_calls[0].arguments == {}
        assert turn.tool_calls[0].argument_error is not None

    @pytest.mark.asyncio
    async def test_complete_tool_turn_maps_plain_text_stop(self):
        p = get_provider("openai", api_key="test-key")
        message = SimpleNamespace(content="final answer", tool_calls=None, model_extra=None)
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=None,
        )

        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(return_value=response)
            turn = await p.complete_tool_turn(
                [{"role": "user", "content": "q"}],
                "mimo-v2.6-flash",
                tools=[],
            )

        assert turn.stop_reason == "stop"
        assert turn.text == "final answer"
        assert turn.tool_calls == ()

    @pytest.mark.asyncio
    async def test_complete_tool_turn_streaming_accumulates_fragmented_calls(self):
        p = get_provider("openai", api_key="test-key")

        async def fake_stream():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content="Draft ",
                            model_extra={"reasoning_content": "Think."},
                            tool_calls=None,
                        ),
                        finish_reason=None,
                    )
                ],
                usage=None,
            )
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            model_extra=None,
                            tool_calls=[
                                SimpleNamespace(
                                    index=0,
                                    id="call-1",
                                    function=SimpleNamespace(
                                        name="search_web", arguments='{"query":'
                                    ),
                                )
                            ],
                        ),
                        finish_reason=None,
                    )
                ],
                usage=None,
            )
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            model_extra=None,
                            tool_calls=[
                                SimpleNamespace(
                                    index=0,
                                    id=None,
                                    function=SimpleNamespace(name=None, arguments='"inflation"}'),
                                )
                            ],
                        ),
                        finish_reason="tool_calls",
                    )
                ],
                usage=None,
            )
            yield SimpleNamespace(
                choices=[], usage=SimpleNamespace(prompt_tokens=4, completion_tokens=3)
            )

        emitted: list[str] = []

        async def emit_text(text: str) -> None:
            emitted.append(text)

        with patch.object(p, "_open_stream", AsyncMock(return_value=fake_stream())):
            turn = await p.complete_tool_turn_streaming(
                [{"role": "user", "content": "latest inflation"}],
                "mimo-v2.6-flash",
                tools=[],
                emit_text=emit_text,
            )

        assert emitted == ["Draft "]
        assert turn.text == "Draft "
        assert turn.reasoning == "Think."
        assert turn.stop_reason == "tool_use"
        assert turn.tool_calls[0].id == "call-1"
        assert turn.tool_calls[0].arguments == {"query": "inflation"}
        assert turn.usage_details == {"prompt_tokens": 4, "completion_tokens": 3}

    @pytest.mark.asyncio
    async def test_complete_tool_turn_streaming_publishes_reasoning_deltas(self):
        p = get_provider("openai", api_key="test-key")

        def chunk(*, content: str | None, reasoning: str | None, finish_reason: str | None = None):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=content,
                            model_extra=(
                                None if reasoning is None else {"reasoning_content": reasoning}
                            ),
                            tool_calls=None,
                        ),
                        finish_reason=finish_reason,
                    )
                ],
                usage=None,
            )

        async def fake_stream():
            yield chunk(content=None, reasoning="Think ")
            yield chunk(content=None, reasoning="again.")
            yield chunk(content="Answer", reasoning=None, finish_reason="stop")
            yield SimpleNamespace(choices=[], usage=None)

        emitted_text: list[str] = []
        emitted_reasoning: list[str] = []

        async def emit_text(text: str) -> None:
            emitted_text.append(text)

        async def emit_reasoning(text: str) -> None:
            emitted_reasoning.append(text)

        with patch.object(p, "_open_stream", AsyncMock(return_value=fake_stream())):
            turn = await p.complete_tool_turn_streaming(
                [{"role": "user", "content": "q"}],
                "mimo-v2.6-flash",
                tools=[],
                emit_text=emit_text,
                emit_reasoning=emit_reasoning,
            )

        assert emitted_text == ["Answer"]
        assert emitted_reasoning == ["Think ", "again."]
        assert turn.text == "Answer"
        assert turn.reasoning == "Think again."

    @pytest.mark.asyncio
    async def test_stream_captures_usage_and_cost_from_final_chunk(self):
        p = get_provider("openai", api_key="test-key")
        holder: dict[str, Any] = {}

        async def _fake_stream():
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="he", model_extra=None))],
                usage=None,
            )
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="llo", model_extra=None),
                        finish_reason="stop",
                    )
                ],
                usage=None,
            )
            # Final usage-only chunk (empty choices), as sent with include_usage.
            yield SimpleNamespace(
                choices=[],
                usage=SimpleNamespace(
                    prompt_tokens=5, completion_tokens=2, total_tokens=7, cost=0.0012
                ),
            )

        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(
                return_value=_fake_stream()
            )
            stream = cast(Any, p).stream(
                [{"role": "user", "content": "hi"}], "gpt", usage_holder=holder
            )
            chunks = [c async for c in stream]

        assert chunks == ["he", "llo"]
        assert holder == {
            "usage_details": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            "cost_details": {"total": 0.0012},
        }

    @pytest.mark.asyncio
    async def test_stream_falls_back_when_stream_options_unsupported(self):
        from openai import BadRequestError

        p = get_provider("openai", api_key="test-key")
        holder: dict[str, Any] = {}
        calls: list[dict[str, Any]] = []

        async def _fake_stream():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="hi", model_extra=None),
                        finish_reason="stop",
                    )
                ],
                usage=None,
            )

        async def _create(**kwargs: Any):
            calls.append(kwargs)
            if "stream_options" in kwargs:
                raise BadRequestError(
                    "stream_options unsupported",
                    response=_openai_error_response(400),
                    body=None,
                )
            return _fake_stream()

        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = _create
            stream = cast(Any, p).stream(
                [{"role": "user", "content": "hi"}], "gpt", usage_holder=holder
            )
            chunks = [c async for c in stream]

        assert chunks == ["hi"]
        assert len(calls) == 2
        assert "stream_options" in calls[0]
        assert "stream_options" not in calls[1]
        assert holder == {}  # the fallback stream carries no usage

    @pytest.mark.parametrize(
        ("message", "body"),
        (
            ("invalid parameter: stream_options", None),
            ("stream_options is not permitted", None),
            (
                "Request validation failed",
                {
                    "detail": [
                        {
                            "loc": ["body", "stream_options"],
                            "msg": "extra inputs are not permitted",
                        }
                    ]
                },
            ),
        ),
    )
    @pytest.mark.asyncio
    async def test_stream_falls_back_for_explicit_stream_options_rejections(
        self,
        message: str,
        body: dict[str, Any] | None,
    ):
        from openai import BadRequestError

        p = get_provider("openai", api_key="test-key")
        calls: list[dict[str, Any]] = []

        async def _fake_stream():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="hi", model_extra=None),
                        finish_reason="stop",
                    )
                ],
                usage=None,
            )

        async def _create(**kwargs: Any):
            calls.append(kwargs)
            if "stream_options" in kwargs:
                raise BadRequestError(
                    message,
                    response=_openai_error_response(400),
                    body=body,
                )
            return _fake_stream()

        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = _create
            chunks = [
                chunk
                async for chunk in cast(Any, p).stream(
                    [{"role": "user", "content": "hi"}],
                    "gpt",
                )
            ]

        assert chunks == ["hi"]
        assert len(calls) == 2

    @pytest.mark.asyncio
    async def test_stream_falls_back_for_422_stream_options_validation(self):
        from openai import UnprocessableEntityError

        p = get_provider("openai", api_key="test-key")
        calls: list[dict[str, Any]] = []

        async def _fake_stream():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="hi", model_extra=None),
                        finish_reason="stop",
                    )
                ],
                usage=None,
            )

        async def _create(**kwargs: Any):
            calls.append(kwargs)
            if "stream_options" in kwargs:
                raise UnprocessableEntityError(
                    "Request validation failed",
                    response=_openai_error_response(422),
                    body={
                        "detail": [
                            {
                                "loc": ["body", "stream_options"],
                                "msg": "extra inputs are not permitted",
                            }
                        ]
                    },
                )
            return _fake_stream()

        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = _create
            chunks = [
                chunk
                async for chunk in cast(Any, p).stream(
                    [{"role": "user", "content": "hi"}],
                    "gpt",
                )
            ]

        assert chunks == ["hi"]
        assert len(calls) == 2

    @pytest.mark.asyncio
    async def test_stream_does_not_retry_provider_content_inspection_error(self):
        from openai import BadRequestError

        p = get_provider("openai", api_key="test-key")
        calls: list[dict[str, Any]] = []
        error_body = {
            "error": {
                "message": "Provider returned error",
                "code": 400,
                "metadata": {
                    "raw": (
                        'data: {"error":{"code":"data_inspection_failed",'
                        '"message":"Input text data may contain inappropriate content."}}'
                    ),
                    "provider_name": "Alibaba",
                },
            }
        }

        async def _create(**kwargs: Any):
            calls.append(kwargs)
            raise BadRequestError(
                "Provider returned error",
                response=_openai_error_response(400),
                body=error_body,
            )

        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = _create
            stream = cast(Any, p).stream([{"role": "user", "content": "hi"}], "qwen")
            with pytest.raises(BadRequestError, match="Provider returned error"):
                _ = [chunk async for chunk in stream]

        assert len(calls) == 1
        assert "stream_options" in calls[0]

    @pytest.mark.asyncio
    async def test_stream_does_not_retry_on_non_badrequest_error(self):
        p = get_provider("openai", api_key="test-key")
        calls: list[dict[str, Any]] = []

        async def _create(**kwargs: Any):
            calls.append(kwargs)
            raise RuntimeError("network down")

        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = _create
            stream = cast(Any, p).stream([{"role": "user", "content": "hi"}], "gpt")
            with pytest.raises(RuntimeError, match="network down"):
                _ = [c async for c in stream]

        assert len(calls) == 1  # genuine errors are not retried

    @pytest.mark.asyncio
    async def test_complete_returns_usage_and_cost_metadata(self):
        p = get_provider("openai", api_key="test-key")
        usage = SimpleNamespace(
            prompt_tokens=4,
            completion_tokens=3,
            total_tokens=7,
            cost=0.002,
        )
        mock_response = SimpleNamespace(usage=usage)
        mock_response.choices = [MagicMock(message=MagicMock(content="hello"))]

        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(return_value=mock_response)
            result = await p.complete([{"role": "user", "content": "hi"}], "gpt-5.4-mini")

        assert isinstance(result, CompletionOutput)
        assert result == "hello"
        assert result.usage_details == {
            "prompt_tokens": 4,
            "completion_tokens": 3,
            "total_tokens": 7,
        }
        assert result.cost_details == {"total": 0.002}

    @pytest.mark.asyncio
    async def test_complete_captures_provider_extra_token_counters(self):
        # DeepSeek-style flat counters arrive as SDK ``model_extra`` fields.
        class _Usage:
            model_extra = {"prompt_cache_hit_tokens": 8, "prompt_cache_miss_tokens": 2}

            def __init__(self) -> None:
                self.prompt_tokens = 10
                self.completion_tokens = 5
                self.total_tokens = 15

        p = get_provider("openai", api_key="test-key")
        mock_response = SimpleNamespace(usage=_Usage())
        mock_response.choices = [MagicMock(message=MagicMock(content="hi"))]
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(return_value=mock_response)
            result = await p.complete([{"role": "user", "content": "hi"}], "deepseek-flash")
        assert result.usage_details == {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "prompt_cache_hit_tokens": 8,
            "prompt_cache_miss_tokens": 2,
        }

    @pytest.mark.asyncio
    async def test_complete_flattens_nested_token_details(self):
        # OpenAI/Azure/Zhipu-style nested detail objects are flattened.
        p = get_provider("openai", api_key="test-key")
        usage = SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            prompt_tokens_details=SimpleNamespace(cached_tokens=80),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=20),
        )
        mock_response = SimpleNamespace(usage=usage)
        mock_response.choices = [MagicMock(message=MagicMock(content="hi"))]
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(return_value=mock_response)
            result = await p.complete([{"role": "user", "content": "hi"}], "gpt-5.4-mini")
        assert result.usage_details == {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "prompt_tokens_details.cached_tokens": 80,
            "completion_tokens_details.reasoning_tokens": 20,
        }

    @pytest.mark.asyncio
    async def test_complete_routes_model_kwargs_to_extra_body(self):
        p = get_provider("openai", api_key="test-key")
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="ok"))]
        with patch.object(p, "_get_client") as mock_client:
            create_mock = AsyncMock(return_value=mock_response)
            mock_client.return_value.chat.completions.create = create_mock
            await p.complete(
                [{"role": "user", "content": "hi"}],
                "gpt-5.4-mini",
                model_kwargs={"enable_thinking": True},
            )
            call_kwargs = create_mock.call_args[1]
            assert call_kwargs["extra_body"] == {"enable_thinking": True}

    @pytest.mark.asyncio
    async def test_stream_yields_tokens(self):
        p = get_provider("openai", api_key="test-key")

        async def fake_stream():
            for text, finish in (("hel", None), ("lo", "stop")):
                chunk = MagicMock()
                chunk.choices = [MagicMock(delta=MagicMock(content=text), finish_reason=finish)]
                yield chunk

        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(return_value=fake_stream())
            tokens = []
            async for t in cast(Any, p).stream([{"role": "user", "content": "hi"}], "gpt-5.4-mini"):
                tokens.append(t)
        assert tokens == ["hel", "lo"]

    @pytest.mark.asyncio
    async def test_stream_tool_text_replays_reasoning_state(self):
        p = get_provider("openai", api_key="test-key")

        async def fake_stream():
            for text, finish in (("final ", None), ("answer", "stop")):
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content=text, model_extra=None),
                            finish_reason=finish,
                        )
                    ],
                    usage=None,
                )

        messages = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [],
                "provider_state": {
                    "reasoning_content": "thought",
                    "reasoning_details": [{"type": "reasoning.encrypted", "data": "opaque"}],
                },
            },
            {
                "role": "tool",
                "tool_call_id": "call-1",
                "name": "search",
                "content": "evidence",
                "is_error": False,
            },
        ]
        with patch.object(p, "_get_client") as client:
            create = AsyncMock(return_value=fake_stream())
            client.return_value.chat.completions.create = create
            tokens = [
                token
                async for token in p.stream_tool_text(
                    messages,
                    "mimo-v2.6-flash",
                )
            ]

        assert tokens == ["final ", "answer"]
        first_request = create.await_args_list[0].kwargs
        replayed = first_request["messages"][0]
        assert "provider_state" not in replayed
        assert replayed["reasoning_content"] == "thought"
        assert replayed["reasoning_details"][0]["data"] == "opaque"


class TestGeminiProvider:
    @pytest.mark.asyncio
    async def test_aclose_closes_async_client(self):
        p = get_provider("gemini", api_key="test-key")
        mock_client = MagicMock()
        mock_client.aio.aclose = AsyncMock()
        cast(Any, p)._client = mock_client
        await p.aclose()
        mock_client.aio.aclose.assert_awaited_once()
        assert cast(Any, p)._client is None

    @pytest.mark.asyncio
    async def test_streaming_tool_turn_publishes_thought_summary_deltas(self):
        from tests.unit.test_gemini_interactions import (
            _CREATED,
            _bind,
            _completed,
            _delta,
            _Gemini,
            _sse,
            _start,
            _stop,
        )

        events = [
            _CREATED,
            _start(
                0,
                {
                    "signature": "",
                    "summary": [{"text": "Page 2 holds ", "type": "text"}],
                    "type": "thought",
                },
            ),
            _delta(0, type="thought_summary", content={"type": "text", "text": "the table."}),
            _delta(0, type="thought_signature", signature="signed"),
            _stop(0),
            _start(1, {"content": [{"text": "Answer", "type": "text"}], "type": "model_output"}),
            _stop(1),
            _completed(),
        ]
        provider = get_provider("gemini", api_key="test-key")
        _bind(provider, _Gemini(_sse(*events)))
        emitted_text: list[str] = []
        emitted_reasoning: list[str] = []

        async def emit_text(text: str) -> None:
            emitted_text.append(text)

        async def emit_reasoning(text: str) -> None:
            emitted_reasoning.append(text)

        try:
            turn = await provider.complete_tool_turn_streaming(
                [{"role": "user", "content": "q"}],
                "gemini-4-neon",
                tools=[],
                emit_text=emit_text,
                emit_reasoning=emit_reasoning,
            )
        finally:
            await provider.aclose()

        assert emitted_text == ["Answer"]
        assert emitted_reasoning == ["Page 2 holds ", "the table."]
        assert turn.text == "Answer"
        assert turn.reasoning == "Page 2 holds the table."


async def test_empty_tool_calls_arrays_are_stripped_for_strict_endpoints():
    messages = [
        {"role": "assistant", "content": "text", "tool_calls": []},
        {
            "role": "assistant",
            "content": "tools",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"},
                }
            ],
        },
    ]

    converted = _openai_tool_messages(messages)

    assert "tool_calls" not in converted[0]
    assert converted[1]["tool_calls"] == messages[1]["tool_calls"]


def test_provider_status_code_reads_the_rejection_without_prompt_text() -> None:
    """A status code classifies a rejection and carries no prompt content."""

    class BadRequest(Exception):
        def __init__(self, message: str) -> None:
            super().__init__(message)
            self.status_code = 400

    assert provider_status_code(BadRequest("max_tokens is too large")) == 400

    # SDK wrappers hide the status behind a cause, and httpx behind a response.
    try:
        raise ValueError("wrapped") from BadRequest("max_tokens is too large")
    except ValueError as wrapped:
        assert provider_status_code(wrapped) == 400

    response = SimpleNamespace(status_code=429)

    class RateLimited(Exception):
        def __init__(self) -> None:
            super().__init__("slow down")
            self.response = response

    assert provider_status_code(RateLimited()) == 429

    # Absent, non-HTTP, and non-error statuses classify nothing.
    assert provider_status_code(ValueError("just bad")) is None

    class Ok(Exception):
        def __init__(self) -> None:
            super().__init__("fine")
            self.status_code = 200

    class Misdeclared(Exception):
        def __init__(self) -> None:
            super().__init__("fine")
            self.status_code = "400"

    assert provider_status_code(Ok()) is None
    assert provider_status_code(Misdeclared()) is None


class TestProviderUsageDialects:
    """One fact — the prompt a provider billed — read from each provider's counters."""

    def test_a_total_counter_is_the_billed_prompt_including_its_cache(self) -> None:
        # DeepSeek and OpenAI state the total, and the hit is a subset of it.
        assert (
            provider_input_tokens(
                {
                    "prompt_tokens": 47_442,
                    "prompt_cache_hit_tokens": 0,
                    "prompt_cache_miss_tokens": 47_442,
                }
            )
            == 47_442
        )
        assert provider_cache_hit_tokens({"prompt_tokens": 47_442}) is None

    @pytest.mark.parametrize("cached_tokens", [0, 9_000])
    def test_response_cache_hits_are_a_subset_of_total_input(self, cached_tokens: int) -> None:
        usage = usage_counters(
            {"input_tokens": 10_000, "input_tokens_details": {"cached_tokens": cached_tokens}}
        )

        assert provider_input_tokens(usage) == 10_000
        assert provider_cache_hit_tokens(usage) == cached_tokens

    def test_anthropic_excludes_its_cache_siblings_from_the_input_counter(self) -> None:
        usage = {
            "input_tokens": 1_000,
            "cache_read_input_tokens": 9_000,
            "cache_creation_input_tokens": 500,
        }

        assert provider_input_tokens(usage) == 10_500
        assert provider_cache_hit_tokens(usage) == 9_000

    def test_an_unstated_prompt_is_unknown_rather_than_zero(self) -> None:
        assert provider_input_tokens(None) is None
        assert provider_input_tokens({}) is None
        assert provider_input_tokens({"completion_tokens": 12}) is None

    def test_a_reported_zero_hit_is_a_measured_miss(self) -> None:
        assert provider_cache_hit_tokens({"prompt_cache_hit_tokens": 0}) == 0

    def test_a_recorded_usage_record_yields_the_counters_it_wraps(self) -> None:
        """A Run's usage record is not the provider's payload, but it is a usage shape.

        The record nests the counters under ``usage_details`` with child and inclusive
        breakdowns beside them; a Session Entry can hold one, and a reader that took it for provider
        counters failed the Run.
        """
        record = {
            "usage_details": {"prompt_tokens": 18_211, "prompt_cache_hit_tokens": 384},
            "child_usage_details": {"prompt_tokens": 900},
            "inclusive_usage_details": {"prompt_tokens": 19_111},
        }

        assert usage_counters(record) == {"prompt_tokens": 18_211, "prompt_cache_hit_tokens": 384}
        assert provider_input_tokens(usage_counters(record)) == 18_211
        assert provider_cache_hit_tokens(usage_counters(record)) == 384

    @pytest.mark.parametrize(
        ("usage", "expected"),
        [
            # A total counter already includes whatever the cache served.
            (
                {
                    "prompt_tokens": 673,
                    "completion_tokens": 39,
                    "total_tokens": 712,
                    "prompt_tokens_details.cached_tokens": 512,
                },
                {"input": 673, "cache_read_input_tokens": 512, "output": 39, "total": 712},
            ),
            # Anthropic states its cache siblings beside input_tokens, so the
            # prompt is the sum and the cache read and write are named subsets of it.
            (
                {
                    "input_tokens": 100,
                    "cache_creation_input_tokens": 61,
                    "cache_read_input_tokens": 512,
                    "output_tokens": 39,
                },
                {
                    "input": 673,
                    "cache_read_input_tokens": 512,
                    "cache_write_input_tokens": 61,
                    "output": 39,
                    "total": 712,
                },
            ),
            # OpenAI states its write inside the prompt it counts, on either of its wires.
            (
                {
                    "prompt_tokens": 673,
                    "completion_tokens": 39,
                    "total_tokens": 712,
                    "prompt_tokens_details.cached_tokens": 512,
                    "prompt_tokens_details.cache_write_tokens": 61,
                },
                {
                    "input": 673,
                    "cache_read_input_tokens": 512,
                    "cache_write_input_tokens": 61,
                    "output": 39,
                    "total": 712,
                },
            ),
            (
                {
                    "input_tokens": 673,
                    "output_tokens": 39,
                    "total_tokens": 712,
                    "input_tokens_details.cached_tokens": 512,
                    "input_tokens_details.cache_write_tokens": 61,
                },
                {
                    "input": 673,
                    "cache_read_input_tokens": 512,
                    "cache_write_input_tokens": 61,
                    "output": 39,
                    "total": 712,
                },
            ),
        ],
    )
    def test_the_cache_read_is_inside_the_prompt_the_registry_describes(
        self, usage: dict[str, int], expected: dict[str, int]
    ) -> None:
        """`gen_ai.usage.input_tokens` "SHOULD include all types of input tokens".

        The exclusive count a price table prices at the uncached rate stays
        derivable — ``input - cache_read_input_tokens`` — but it is not a key the
        wire redefines, because a consumer that sums ``input`` across spans must
        get the prompt total.
        """
        buckets = provider_usage_buckets(usage)

        assert buckets == expected
        assert buckets["cache_read_input_tokens"] < buckets["input"]
        assert buckets["input"] - buckets["cache_read_input_tokens"] == 161
        # The write is a subset of the prompt too, so it joins neither sum.
        assert buckets.get("cache_write_input_tokens", 0) <= buckets["input"]
        assert buckets["total"] == buckets["input"] + buckets["output"]

    def test_the_lifetime_of_a_cached_prefix_is_what_the_calls_own_writes_say(self) -> None:
        """An hour only where the call was billed for a write at one."""
        hour = {"cache_creation_input_tokens": 9, "cache_creation.ephemeral_1h_input_tokens": 9}
        assert provider_cache_lifetime(hour) == CACHE_LIFETIME_HOUR
        assert provider_cache_lifetime({"cache_creation.ephemeral_1h_input_tokens": 0}) == (
            CACHE_LIFETIME
        )
        assert provider_cache_lifetime({"cache_creation.ephemeral_5m_input_tokens": 9}) == (
            CACHE_LIFETIME
        )
        assert provider_cache_lifetime({"prompt_tokens": 9}) == CACHE_LIFETIME
        assert provider_cache_lifetime(None) == CACHE_LIFETIME

    def test_a_usage_record_flattens_the_lifetimes_the_writes_were_given(self) -> None:
        """What Anthropic reports of a call whose breakpoints asked for an hour."""
        usage = SimpleNamespace(
            input_tokens=20,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=100,
            cache_creation=SimpleNamespace(
                ephemeral_5m_input_tokens=0, ephemeral_1h_input_tokens=100
            ),
            output_tokens=3,
        )
        counters = usage_to_dict(usage)
        assert counters is not None
        assert provider_cache_write_tokens(counters) == 100
        assert provider_cache_lifetime(counters) == CACHE_LIFETIME_HOUR

    def test_a_provider_that_states_no_write_or_a_zero_one_carries_no_write_key(self) -> None:
        assert provider_cache_write_tokens({"prompt_tokens": 100}) is None
        assert provider_cache_write_tokens(None) is None
        assert "cache_write_input_tokens" not in provider_usage_buckets(
            {"input_tokens": 10, "cache_creation_input_tokens": 0, "output_tokens": 1}
        )

    def test_a_measured_miss_carries_no_cache_read_key(self) -> None:
        buckets = provider_usage_buckets(
            {
                "prompt_tokens": 3911,
                "completion_tokens": 254,
                "total_tokens": 4165,
                "prompt_cache_hit_tokens": 0,
                "prompt_cache_miss_tokens": 3911,
            }
        )

        assert buckets == {"input": 3911, "output": 254, "total": 4165}

    def test_counters_pass_through_and_unstated_usage_stays_unstated(self) -> None:
        assert usage_counters({"prompt_tokens": 4_096}) == {"prompt_tokens": 4_096}
        assert usage_counters({"prompt_tokens": 4_096, "extra": {"deep": 1}}) == {
            "prompt_tokens": 4_096,
            "extra.deep": 1,
        }
        assert usage_counters(None) is None
        assert usage_counters({}) is None


class TestReasoningControlRejection:
    """An endpoint that refuses our reasoning control says so, by name.

    An uncatalogued endpoint resolves to a best-effort, unverified level map, so the
    configured level travels as-is and the provider decides. Without this
    classification that decision reads as "Model provider rejected the request (HTTP
    400)", which cannot be told apart from a bad question or a broken prompt.
    """

    class _Rejection(Exception):
        def __init__(self, message: str, status: int | None = 400) -> None:
            super().__init__(message)
            if status is not None:
                self.status_code = status

    @pytest.mark.parametrize(
        "message",
        [
            # DeepSeek/OpenAI dialects name the parameter they refused.
            "Error code: 400 - Unsupported value: 'reasoning_effort' does not support 'max'",
            "400 invalid_request_error: unknown parameter 'thinking'",
            # Gemini and vLLM-shaped refusals name their own control.
            "422 Unprocessable Entity: thinking_config.thinking_level must be one of LOW, HIGH",
            "400 Bad Request: enable_thinking is not supported by this model",
            # Anthropic's adaptive thinking rides in output_config.
            "400 invalid_request_error: output_config: unexpected field",
            # A bare control name still counts, beside rejection wording.
            "400 invalid_request_error: reasoning is not allowed for this model",
        ],
    )
    def test_a_refused_control_classifies(self, message: str) -> None:
        assert provider_reasoning_rejection(self._Rejection(message)) is True

    @pytest.mark.parametrize(
        ("message", "status"),
        [
            # A rejection of something else is not this failure.
            ("400 Unsupported value: 'temperature' does not support 0.9", 400),
            ("400 prompt is too long: 300000 tokens > 200000 maximum", 400),
            # The words alone are not a refusal: usage prose reports reasoning tokens.
            ("reasoning tokens: 512", None),
            ("reasoning_effort: max", 400),
            # A 5xx is not a verdict about the request's shape.
            ("400 unsupported parameter: reasoning_effort", 503),
            # Our own echo fields carry reasoning *data*; complaining about one of them
            # means our replay is wrong, not that the endpoint lacks the level.
            ("400 invalid_request_error: reasoning_content is missing in assistant message", 400),
            ("400 invalid reasoning_details signature", 400),
            # Anthropic preserved-thinking history / signature / block-binding errors must
            # NEVER be misclassified as unsupported reasoning-effort controls.
            (
                "Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error', "
                "'message': 'messages.3.content.0: Invalid `signature` in `thinking` block'}}",
                400,
            ),
            (
                "400 invalid_request_error: `thinking` or `redacted_thinking` blocks in the "
                "latest assistant message cannot be modified.",
                400,
            ),
            (
                "400 invalid_request_error: thinking block failed conversation check "
                "(prefix mismatch)",
                400,
            ),
            (
                "400 invalid_request_error: Invalid signature in thinking block. "
                "The block is bound to a different conversation.",
                400,
            ),
            (
                "400 invalid_request_error: thinking block_binding verification failed",
                400,
            ),
            (
                "400 invalid_request_error: messages.1.content.0: Expected `thinking` or "
                "`redacted_thinking`, but found `tool_use`.",
                400,
            ),
            (
                "400 invalid_request_error: redacted_thinking block cannot be modified",
                400,
            ),
            (
                "400 invalid_request_error: Unexpected value(s) "
                "'thinking-binding-controls-2026-08-01' for the 'anthropic-beta' header",
                400,
            ),
        ],
    )
    def test_everything_else_stays_unclassified(self, message: str, status: int | None) -> None:
        assert provider_reasoning_rejection(self._Rejection(message, status)) is False


class TestThinkingHistoryRejection:
    """A Claude 5+ refusal of replayed thinking is told apart by its message, at status 400."""

    _Rejection = TestReasoningControlRejection._Rejection

    @pytest.mark.parametrize(
        "message",
        [
            "Error code: 400 - messages.3.content.0: The block is bound to a different "
            "conversation.",
            "400 invalid_request_error: messages.3.content.0: Invalid `signature` in "
            "`thinking` block",
            # OpenRouter's wrapper: the provider's own error body, escaped inside its message.
            "Error code: 400 - {'error': {'message': 'Provider returned error', 'metadata': "
            """{'raw': '{"message":"Invalid \\`signature\\` in \\`thinking\\` block"}'}}}""",
        ],
    )
    def test_a_refused_history_classifies_anywhere_in_the_chain(self, message: str) -> None:
        refusal = self._Rejection(message)
        wrapped = RuntimeError("the gateway failed")
        wrapped.__cause__ = refusal

        assert is_provider_thinking_history_rejection(refusal) is True
        assert is_provider_thinking_history_rejection(wrapped) is True

    @pytest.mark.parametrize(
        ("message", "status"),
        [
            ("400 the block is bound to a different conversation", 429),
            ("the block is bound to a different conversation", None),
            ("400 thinking blocks in the latest assistant message cannot be modified", 400),
            ("400 invalid reasoning_details signature", 400),
            ("400 prompt is too long: 300000 tokens > 200000 maximum", 400),
        ],
    )
    def test_everything_else_does_not(self, message: str, status: int | None) -> None:
        assert is_provider_thinking_history_rejection(self._Rejection(message, status)) is False


class TestOpenAIResponseStatelessOptimizations:
    """Stateless OpenAI Responses optimizations stay provider-scoped and never cede control plane."""

    @staticmethod
    def _completed_reasoning_response() -> SimpleNamespace:
        return SimpleNamespace(
            status="completed",
            model="gpt-5.4",
            output=[
                SimpleNamespace(
                    id="rs-1",
                    type="reasoning",
                    status="completed",
                    summary=[SimpleNamespace(type="summary_text", text="Checking.")],
                    encrypted_content="enc-opaque-blob-1",
                ),
                SimpleNamespace(
                    id="msg-1",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[SimpleNamespace(type="output_text", text="done")],
                ),
            ],
            usage=None,
        )

    @pytest.mark.asyncio
    async def test_official_openai_responses_emits_prompt_cache_key_and_encrypted_reasoning(
        self,
    ) -> None:
        from dlightrag.engine.ai.providers.openai_compatible import OpenAICompatibleProvider
        from dlightrag.engine.ai.providers.openai_response import response_input

        p = get_provider("openai", api_key="test-key", api_family="response")
        assert isinstance(p, OpenAICompatibleProvider)
        assert p.supports_prompt_cache_key is True
        create = AsyncMock(return_value=self._completed_reasoning_response())
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.responses.create = create
            turn = await p.complete_tool_turn(
                [{"role": "user", "content": "hi"}],
                "gpt-5.4",
                tools=[],
                model_kwargs={"reasoning": {"effort": "high"}},
                prompt_cache_key="dl-session-key-123",
            )

        assert create.await_args is not None
        kwargs = create.await_args.kwargs
        assert kwargs["store"] is False
        assert kwargs["background"] is False
        assert kwargs["truncation"] == "disabled"
        assert kwargs["prompt_cache_key"] == "dl-session-key-123"
        assert kwargs["prompt_cache_retention"] == "24h"
        assert kwargs["include"] == ["reasoning.encrypted_content"]
        assert "previous_response_id" not in kwargs
        assert "context_management" not in kwargs
        assert "conversation" not in kwargs

        # Encrypted reasoning item round-trips verbatim back into stateless replay.
        replayed = response_input(
            [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": turn.text,
                    "provider_state": turn.provider_state,
                },
                {"role": "user", "content": "next"},
            ]
        )
        assert replayed[1]["type"] == "reasoning"
        assert replayed[1]["encrypted_content"] == "enc-opaque-blob-1"

    @pytest.mark.asyncio
    async def test_official_openai_responses_retention_gates_by_model_and_falls_back_on_400(
        self,
    ) -> None:
        from openai import BadRequestError

        from dlightrag.engine.ai.providers.openai_compatible import OpenAICompatibleProvider

        p = get_provider("openai", api_key="test-key", api_family="response")
        assert isinstance(p, OpenAICompatibleProvider)
        # Legacy GPT-4o / o-series models omit prompt_cache_retention to avoid guaranteed 400s.
        create = AsyncMock(return_value=self._completed_reasoning_response())
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.responses.create = create
            await p.complete_tool_turn(
                [{"role": "user", "content": "hi"}],
                "gpt-4o",
                tools=[],
                prompt_cache_key="dl-session-key-123",
            )
        assert create.await_args is not None
        assert create.await_args.kwargs["prompt_cache_key"] == "dl-session-key-123"
        assert "prompt_cache_retention" not in create.await_args.kwargs

        # One-shot non-tool completions omit 24h retention even on GPT-6 models.
        create_oneshot = AsyncMock(return_value=self._completed_reasoning_response())
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.responses.create = create_oneshot
            await p.complete([{"role": "user", "content": "hi"}], "gpt-6.3-astra")
        assert create_oneshot.await_args is not None
        assert "prompt_cache_retention" not in create_oneshot.await_args.kwargs

        # If an org ZDR policy or snapshot rejects prompt_cache_retention with 400, retry without it.
        rejected = BadRequestError(
            "prompt_cache_retention is not supported under Zero Data Retention",
            response=_openai_error_response(400),
            body={
                "error": {
                    "message": "prompt_cache_retention is not supported under Zero Data Retention",
                    "param": "prompt_cache_retention",
                }
            },
        )
        create_fallback = AsyncMock(side_effect=[rejected, self._completed_reasoning_response()])
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.responses.create = create_fallback
            turn = await p.complete_tool_turn(
                [{"role": "user", "content": "hi"}],
                "gpt-6.3-astra",
                tools=[],
                prompt_cache_key="dl-session-key-123",
            )
        assert turn.text == "done"
        assert create_fallback.await_count == 2
        assert create_fallback.await_args_list[0].kwargs["prompt_cache_retention"] == "24h"
        assert "prompt_cache_retention" not in create_fallback.await_args_list[1].kwargs

    @pytest.mark.asyncio
    async def test_official_openai_chat_emits_prompt_cache_key_retention_and_fallback(
        self,
    ) -> None:
        from openai import BadRequestError

        from dlightrag.engine.ai.providers.openai_compatible import OpenAICompatibleProvider

        p = get_provider("openai", api_key="test-key", api_family="chat_completion")
        assert isinstance(p, OpenAICompatibleProvider)
        assert p.supports_prompt_cache_key is True
        assert p.marks_cache_prefix is False
        ok = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="ok", tool_calls=None, model_extra=None),
                    finish_reason="stop",
                )
            ],
            usage=None,
            model="gpt-6.3-astra",
        )
        rejected = BadRequestError(
            "prompt_cache_retention is unsupported",
            response=_openai_error_response(400),
            body={"error": {"param": "prompt_cache_retention", "message": "unsupported"}},
        )
        create = AsyncMock(side_effect=[rejected, ok])
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = create
            turn = await p.complete_tool_turn(
                [{"role": "user", "content": "hi"}],
                "gpt-6.3-astra",
                tools=[],
                prompt_cache_key="dl-chat-key-456",
            )
        assert turn.text == "ok"
        assert create.await_count == 2
        first_kwargs = create.await_args_list[0].kwargs
        second_kwargs = create.await_args_list[1].kwargs
        assert first_kwargs["prompt_cache_key"] == "dl-chat-key-456"
        assert first_kwargs["prompt_cache_retention"] == "24h"
        assert second_kwargs["prompt_cache_key"] == "dl-chat-key-456"
        assert "prompt_cache_retention" not in second_kwargs

    @pytest.mark.asyncio
    async def test_official_openai_chat_streaming_falls_back_on_retention_rejection(
        self,
    ) -> None:
        from openai import BadRequestError

        from dlightrag.engine.ai.providers.openai_compatible import OpenAICompatibleProvider

        p = get_provider("openai", api_key="test-key", api_family="chat_completion")
        assert isinstance(p, OpenAICompatibleProvider)
        rejected = BadRequestError(
            "prompt_cache_retention is not supported under ZDR",
            response=_openai_error_response(400),
            body={"error": {"param": "prompt_cache_retention", "message": "not supported"}},
        )

        async def ok_stream():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="ok", tool_calls=None, model_extra=None),
                        finish_reason="stop",
                    )
                ],
                usage=None,
                model="gpt-6.3-astra",
            )

        emitted: list[str] = []

        async def emit_text(text: str) -> None:
            emitted.append(text)

        create = AsyncMock(side_effect=[rejected, ok_stream()])
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = create
            turn = await p.complete_tool_turn_streaming(
                [{"role": "user", "content": "hi"}],
                "gpt-6.3-astra",
                tools=[],
                emit_text=emit_text,
                prompt_cache_key="dl-stream-key-789",
            )
        assert turn.text == "ok"
        assert emitted == ["ok"]
        assert create.await_count == 2
        assert create.await_args_list[0].kwargs["prompt_cache_retention"] == "24h"
        assert "prompt_cache_retention" not in create.await_args_list[1].kwargs
        assert create.await_args_list[1].kwargs["prompt_cache_key"] == "dl-stream-key-789"
        assert create.await_args_list[1].kwargs["stream_options"] == {"include_usage": True}

    @pytest.mark.asyncio
    async def test_openrouter_uses_session_id_and_explicit_cache_control_where_needed(
        self,
    ) -> None:
        from dlightrag.engine.ai.providers.openai_compatible import OpenAICompatibleProvider

        # OpenRouter Responses uses extra_body["session_id"], never OpenAI-only fields.
        p_resp = get_provider(
            "openai",
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            api_family="response",
        )
        assert isinstance(p_resp, OpenAICompatibleProvider)
        assert p_resp.supports_prompt_cache_key is True
        assert p_resp.marks_cache_prefix is False
        create_resp = AsyncMock(return_value=self._completed_reasoning_response())
        with patch.object(p_resp, "_get_client") as mock_client:
            mock_client.return_value.responses.create = create_resp
            await p_resp.complete_tool_turn(
                [{"role": "user", "content": "hi"}],
                "openai/gpt-6.3-astra",
                tools=[],
                model_kwargs={"reasoning": {"effort": "high"}},
                prompt_cache_key="dl-session-key-123",
            )
        assert create_resp.await_args is not None
        resp_kwargs = create_resp.await_args.kwargs
        assert "prompt_cache_key" not in resp_kwargs
        assert "prompt_cache_retention" not in resp_kwargs
        assert "include" not in resp_kwargs
        assert resp_kwargs["extra_body"]["session_id"] == "dl-session-key-123"
        assert resp_kwargs["store"] is False
        assert resp_kwargs["truncation"] == "disabled"

        # OpenRouter Chat Completions: anthropic/* and qwen/* receive explicit cache_control
        # plus session_id; deepseek/* receives session_id only (implicit caching).
        p_chat = get_provider(
            "openai",
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            api_family="chat_completion",
        )
        assert isinstance(p_chat, OpenAICompatibleProvider)
        assert p_chat.supports_prompt_cache_key is True
        assert p_chat.marks_cache_prefix is True
        ok = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="ok", tool_calls=None, model_extra=None),
                    finish_reason="stop",
                )
            ],
            usage=None,
            model="anthropic/claude-opus-5.6",
        )
        # 1) Stable prefix covers full request -> system breakpoint + top-level cache_control.
        create_chat = AsyncMock(return_value=ok)
        with patch.object(p_chat, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = create_chat
            await p_chat.complete_tool_turn(
                [
                    {"role": "system", "content": "System rules."},
                    {"role": "user", "content": "Question."},
                ],
                "anthropic/claude-opus-5.6",
                tools=[],
                stable_prefix=2,
                prompt_cache_key="dl-or-key-1",
            )
        assert create_chat.await_args is not None
        kw = create_chat.await_args.kwargs
        assert kw["extra_body"]["session_id"] == "dl-or-key-1"
        assert kw["extra_body"]["cache_control"] == {"type": "ephemeral"}
        assert kw["messages"][0]["content"] == [
            {"type": "text", "text": "System rules.", "cache_control": {"type": "ephemeral"}}
        ]
        assert "prompt_cache_key" not in kw
        assert "prompt_cache_retention" not in kw

        # 2) Volatile tail trails stable_prefix -> no top-level cache_control; breakpoint stays
        # strictly inside stable_prefix.
        create_volatile = AsyncMock(return_value=ok)
        with patch.object(p_chat, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = create_volatile
            await p_chat.complete_tool_turn(
                [
                    {"role": "system", "content": "System rules."},
                    {"role": "user", "content": "Stable question."},
                    {"role": "user", "content": "Volatile visual lane."},
                ],
                "qwen/qwen4-max",
                tools=[],
                stable_prefix=2,
                prompt_cache_key="dl-or-key-2",
            )
        assert create_volatile.await_args is not None
        kw_vol = create_volatile.await_args.kwargs
        assert kw_vol["extra_body"]["session_id"] == "dl-or-key-2"
        assert "cache_control" not in kw_vol["extra_body"]
        assert kw_vol["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
        assert kw_vol["messages"][1]["content"][0]["cache_control"] == {"type": "ephemeral"}
        assert "cache_control" not in json.dumps(kw_vol["messages"][2])

        # 3) Implicit-cache OpenRouter model (deepseek/*) gets session_id only, no cache_control.
        create_implicit = AsyncMock(return_value=ok)
        with patch.object(p_chat, "_get_client") as mock_client:
            mock_client.return_value.chat.completions.create = create_implicit
            await p_chat.complete_tool_turn(
                [
                    {"role": "system", "content": "System rules."},
                    {"role": "user", "content": "Question."},
                ],
                "deepseek/deepseek-v4.1-flash",
                tools=[],
                stable_prefix=2,
                prompt_cache_key="dl-or-key-3",
            )
        assert create_implicit.await_args is not None
        kw_imp = create_implicit.await_args.kwargs
        assert kw_imp["extra_body"]["session_id"] == "dl-or-key-3"
        assert "cache_control" not in kw_imp["extra_body"]
        assert "cache_control" not in json.dumps(kw_imp["messages"])

    @pytest.mark.asyncio
    async def test_non_official_gateway_omits_openai_specific_cache_and_include_fields(
        self,
    ) -> None:
        from dlightrag.engine.ai.providers.openai_compatible import OpenAICompatibleProvider

        p = get_provider(
            "openai",
            api_key="test-key",
            base_url="https://gateway.example/v1",
            api_family="response",
        )
        assert isinstance(p, OpenAICompatibleProvider)
        assert p.supports_prompt_cache_key is False
        assert p.marks_cache_prefix is False
        create = AsyncMock(return_value=self._completed_reasoning_response())
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.responses.create = create
            await p.complete_tool_turn(
                [{"role": "user", "content": "hi"}],
                "gpt-6.3-astra",
                tools=[],
                model_kwargs={"reasoning": {"effort": "high"}},
                prompt_cache_key="dl-session-key-123",
            )

        assert create.await_args is not None
        kwargs = create.await_args.kwargs
        assert "prompt_cache_key" not in kwargs
        assert "prompt_cache_retention" not in kwargs
        assert "include" not in kwargs
        assert "session_id" not in (kwargs.get("extra_body") or {})
        assert kwargs["store"] is False
        assert kwargs["truncation"] == "disabled"

    @pytest.mark.asyncio
    async def test_off_reasoning_omits_encrypted_reasoning_include(self) -> None:
        p = get_provider("openai", api_key="test-key", api_family="response")
        create = AsyncMock(return_value=self._completed_reasoning_response())
        with patch.object(p, "_get_client") as mock_client:
            mock_client.return_value.responses.create = create
            await p.complete_tool_turn(
                [{"role": "user", "content": "hi"}],
                "gpt-5.4",
                tools=[],
                model_kwargs={"reasoning": {"effort": "none"}},
            )

        assert create.await_args is not None
        assert "include" not in create.await_args.kwargs

    def test_control_plane_and_region_edit_invariants_hold(self) -> None:
        from dlightrag.engine.agent.tools.files import EditArgs, EditOperation
        from dlightrag.engine.ai.response_policy import (
            ResponseRequestError,
            validate_response_extensions,
        )

        # Server-side state and compaction fields remain forbidden from provider kwargs.
        for forbidden in ("previous_response_id", "conversation", "context_management", "store"):
            with pytest.raises(ResponseRequestError, match=forbidden):
                validate_response_extensions({forbidden: "x"})

        # Region-addressed editing (ADR 0122) stays the contract; no unified-diff apply_patch.
        assert {"path", "edits"} <= set(EditArgs.model_fields)
        op_fields = set(EditOperation.model_fields)
        assert {"old_text", "new_text", "symbol", "start_marker", "end_marker"} <= op_fields
        assert "patch" not in op_fields and "patch" not in set(EditArgs.model_fields)


def test_openrouter_explicit_cache_keeps_tool_and_tool_call_messages_wire_compatible() -> None:
    from dlightrag.engine.ai.providers.openai_compatible import _apply_openrouter_explicit_cache

    messages = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Turn 1 user prompt"},
        {
            "role": "assistant",
            "content": "Calling search now.",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "search", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "Large tool result from turn 1"},
        {"role": "assistant", "content": "Intermediate non-tool summary"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-2",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-2", "content": "Large tool result from turn 2"},
        # Volatile trailing message (e.g. visual lane / repair prompt) after stable_prefix=7
        {"role": "user", "content": "Volatile repair instruction"},
    ]

    call_kwargs: dict[str, Any] = {"messages": messages}
    _apply_openrouter_explicit_cache(call_kwargs, stable_prefix=7)
    updated = call_kwargs["messages"]

    # role == "tool" and assistant-with-tool_calls MUST stay plain strings on the wire.
    assert isinstance(updated[2]["content"], str)
    assert isinstance(updated[3]["content"], str)
    assert isinstance(updated[5]["content"], str)
    assert isinstance(updated[6]["content"], str)
    # Breakpoint lands on the last wire-safe message (index 4: tool-call-free assistant).
    assert isinstance(updated[4]["content"], list)
    assert updated[4]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert isinstance(updated[1]["content"], str)
    # Trailing volatile message stays unmarked and top-level auto-cache is omitted.
    assert isinstance(updated[7]["content"], str)
    assert "cache_control" not in (call_kwargs.get("extra_body") or {})

    # When stable_prefix covers all messages (no volatile tail), top-level cache_control is set
    # and tool messages still remain plain strings.
    full_kwargs: dict[str, Any] = {"messages": messages[:7]}
    _apply_openrouter_explicit_cache(full_kwargs, stable_prefix=7)
    assert full_kwargs["extra_body"]["cache_control"] == {"type": "ephemeral"}
    assert isinstance(full_kwargs["messages"][3]["content"], str)
    assert isinstance(full_kwargs["messages"][6]["content"], str)


@pytest.mark.asyncio
async def test_response_stream_ignores_unknown_benign_sse_events(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """New/benign SSE event types added by providers must not abort a live Responses stream."""
    import logging

    p = get_provider("openai", api_key="test-key", api_family="response")
    message = SimpleNamespace(
        id="msg-1",
        type="message",
        status="completed",
        role="assistant",
        content=[SimpleNamespace(type="output_text", text="ok")],
    )
    response = SimpleNamespace(
        status="completed",
        output=[message],
        usage=SimpleNamespace(input_tokens=2, output_tokens=1),
    )
    stream = _ResponseEventStream(
        [
            _response_event("response.keepalive"),
            _response_event("response.output_text.delta", delta="ok"),
            _response_event("response.future_progress.update", percent=50),
            _response_event("response.output_item.done", output_index=0, item=message),
            _response_event("response.completed", response=response),
        ]
    )
    with (
        caplog.at_level(logging.DEBUG, logger="dlightrag.engine.ai.providers.openai_response"),
        patch.object(p, "_get_client") as mock_client,
    ):
        mock_client.return_value.responses.create = AsyncMock(return_value=stream)
        tokens = [token async for token in p.stream([{"role": "user", "content": "hi"}], "gpt-5.4")]

    assert tokens == ["ok"]
    assert "response.keepalive" in caplog.text
    assert "response.future_progress.update" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("events", "expect_retryable"),
    [
        ([], True),
        ([_response_event("error", code="server_error", message="upstream boom")], True),
        ([_response_event("error", code="rate_limit_exceeded", message="slow down")], True),
        ([_response_event("error", code=None, message="stream dropped")], True),
        (
            [
                _response_event(
                    "response.failed",
                    response=SimpleNamespace(
                        status="failed",
                        error=SimpleNamespace(code="server_error"),
                        output=[],
                        usage=None,
                    ),
                )
            ],
            True,
        ),
        (
            [
                _response_event(
                    "response.failed",
                    response=SimpleNamespace(
                        status="failed",
                        error=None,
                        output=[],
                        usage=None,
                    ),
                )
            ],
            True,
        ),
        ([_response_event("error", code="invalid_prompt", message="bad prompt")], False),
        (
            [
                _response_event(
                    "response.failed",
                    response=SimpleNamespace(
                        status="failed",
                        error=SimpleNamespace(code="invalid_prompt"),
                        output=[],
                        usage=None,
                    ),
                )
            ],
            False,
        ),
    ],
)
async def test_response_stream_classifies_transient_vs_client_errors(
    events: list[SimpleNamespace], expect_retryable: bool
) -> None:
    from dlightrag.engine.ai.providers.openai_response import ResponseUnavailableError
    from dlightrag.engine.dependencies import (
        ProviderUnavailableError,
        classify_transient_dependency,
    )

    p = get_provider("openai", api_key="test-key", api_family="response")
    stream = _ResponseEventStream(events)
    with patch.object(p, "_get_client") as mock_client:
        mock_client.return_value.responses.create = AsyncMock(return_value=stream)
        with pytest.raises(ResponseStatusError) as exc_info:
            _ = [token async for token in p.stream([{"role": "user", "content": "hi"}], "gpt-5.4")]

    exc = exc_info.value
    assert isinstance(exc, ResponseUnavailableError) is expect_retryable
    assert isinstance(exc, ProviderUnavailableError) is expect_retryable
    assert classify_transient_dependency(exc, component_hint="providers") == (
        "providers" if expect_retryable else None
    )


@pytest.mark.asyncio
async def test_concurrent_complete_calls_return_isolated_reasoning_without_shared_provider_state() -> (
    None
):
    p = get_provider("openai", api_key="test-key")
    assert not hasattr(p, "last_reasoning")

    first_ready = asyncio.Event()
    second_done = asyncio.Event()

    async def fake_create(**kwargs: Any) -> SimpleNamespace:
        tag = kwargs["messages"][0]["content"]
        if tag == "first":
            first_ready.set()
            await second_done.wait()
            msg = SimpleNamespace(content="ans-1", model_extra={"reasoning_content": "thought-1"})
        else:
            await first_ready.wait()
            msg = SimpleNamespace(content="ans-2", model_extra={"reasoning_content": "thought-2"})
            second_done.set()
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")],
            usage=None,
        )

    with patch.object(p, "_client_for") as mock_client:
        mock_client.return_value.chat.completions.create = AsyncMock(side_effect=fake_create)
        out1, out2 = await asyncio.gather(
            p.complete([{"role": "user", "content": "first"}], "deepseek-reasoner"),
            p.complete([{"role": "user", "content": "second"}], "deepseek-reasoner"),
        )

    assert out1 == "ans-1"
    assert out1.reasoning == "thought-1"
    assert out2 == "ans-2"
    assert out2.reasoning == "thought-2"
    assert not hasattr(p, "last_reasoning")
