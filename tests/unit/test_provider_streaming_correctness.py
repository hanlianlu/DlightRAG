# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Streaming correctness for Anthropic native and OpenAI-compatible providers."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest

from dlightrag.engine.agent.session.entries import AssistantMessageEntry
from dlightrag.engine.agent.session.ids import EntryId, SessionId
from dlightrag.engine.agent.session.provider_failures import provider_failure
from dlightrag.engine.ai.providers import get_provider
from dlightrag.engine.ai.providers.anthropic_native import (
    IncompleteStreamError as AnthropicIncompleteStreamError,
)
from dlightrag.engine.ai.providers.openai_compatible import (
    IncompleteStreamError as OpenAIIncompleteStreamError,
)
from dlightrag.engine.dependencies import ProviderUnavailableError, classify_transient_dependency


@pytest.mark.parametrize("entrypoint", ["complete_tool_turn_streaming", "stream"])
async def test_anthropic_premature_eof_raises_retryable_incomplete_stream_error(
    entrypoint: str,
) -> None:
    provider = get_provider("anthropic", api_key="test-key")

    async def truncated_stream():
        yield SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                usage=SimpleNamespace(input_tokens=5), model="claude-sonnet-5-6"
            ),
        )
        yield SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="text", text="partial"),
        )

    async def emit_text(_text: str) -> None:
        return None

    with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
        sdk.return_value.messages.create = AsyncMock(return_value=truncated_stream())
        cast(Any, provider)._client = None
        with pytest.raises(AnthropicIncompleteStreamError) as raised:
            if entrypoint == "stream":
                _ = [
                    token
                    async for token in provider.stream(
                        [{"role": "user", "content": "hi"}], "claude-sonnet-5-6"
                    )
                ]
            else:
                await provider.complete_tool_turn_streaming(
                    [{"role": "user", "content": "hi"}],
                    "claude-sonnet-5-6",
                    tools=[],
                    emit_text=emit_text,
                )

    assert isinstance(raised.value, ProviderUnavailableError)
    assert classify_transient_dependency(raised.value, component_hint="providers") == "providers"
    failure = provider_failure(raised.value)
    assert getattr(failure, "retryable", False) is True


@pytest.mark.parametrize("entrypoint", ["complete_tool_turn_streaming", "stream"])
async def test_openai_premature_eof_raises_retryable_incomplete_stream_error(
    entrypoint: str,
) -> None:
    provider = get_provider("openai", api_key="test-key")

    async def truncated_stream():
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content="partial", model_extra=None, tool_calls=None),
                    finish_reason=None,
                )
            ],
            usage=None,
        )

    async def emit_text(_text: str) -> None:
        return None

    with patch.object(provider, "_open_stream", AsyncMock(return_value=truncated_stream())):
        with pytest.raises(OpenAIIncompleteStreamError) as raised:
            if entrypoint == "stream":
                _ = [
                    token
                    async for token in provider.stream(
                        [{"role": "user", "content": "hi"}], "gpt-5.4-mini"
                    )
                ]
            else:
                await provider.complete_tool_turn_streaming(
                    [{"role": "user", "content": "hi"}],
                    "gpt-5.4-mini",
                    tools=[],
                    emit_text=emit_text,
                )

    assert isinstance(raised.value, ProviderUnavailableError)
    assert classify_transient_dependency(raised.value, component_hint="providers") == "providers"
    failure = provider_failure(raised.value)
    assert getattr(failure, "retryable", False) is True


@pytest.mark.parametrize("streaming", [False, True])
async def test_anthropic_empty_tool_calls_with_tool_use_stop_reason_normalizes_to_stop(
    streaming: bool,
) -> None:
    provider = get_provider("anthropic", api_key="test-key")

    async def fake_stream():
        yield SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(usage=SimpleNamespace(input_tokens=5)),
        )
        yield SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(type="text", text="No tools after all."),
        )
        yield SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="tool_use"),
            usage=SimpleNamespace(output_tokens=4),
        )
        yield SimpleNamespace(type="message_stop")

    non_streaming = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="No tools after all.")],
        stop_reason="tool_use",
        usage=SimpleNamespace(input_tokens=5, output_tokens=4),
    )

    async def emit_text(_text: str) -> None:
        return None

    with patch("dlightrag.engine.ai.providers.anthropic_native.AsyncAnthropic") as sdk:
        sdk.return_value.messages.create = AsyncMock(
            return_value=fake_stream() if streaming else non_streaming
        )
        cast(Any, provider)._client = None
        if streaming:
            turn = await provider.complete_tool_turn_streaming(
                [{"role": "user", "content": "q"}],
                "claude-sonnet-5-6",
                tools=[],
                emit_text=emit_text,
            )
        else:
            turn = await provider.complete_tool_turn(
                [{"role": "user", "content": "q"}],
                "claude-sonnet-5-6",
                tools=[],
            )

    assert turn.tool_calls == ()
    assert turn.stop_reason == "stop"
    entry = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=SessionId.new(),
        timestamp=datetime.now(UTC),
        content=turn.text,
        stop_reason=turn.stop_reason,
        tool_calls=turn.tool_calls,
    )
    assert entry.stop_reason == "stop"


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("finish_reason", ["tool_calls", "function_call"])
async def test_openai_empty_tool_calls_with_tool_finish_reason_normalizes_to_stop(
    streaming: bool,
    finish_reason: str,
) -> None:
    provider = get_provider("openai", api_key="test-key")

    async def fake_stream():
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content="Done.", model_extra=None, tool_calls=None),
                    finish_reason=finish_reason,
                )
            ],
            usage=None,
        )

    non_streaming = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Done.", tool_calls=[], model_extra=None),
                finish_reason=finish_reason,
            )
        ],
        usage=None,
    )

    async def emit_text(_text: str) -> None:
        return None

    if streaming:
        with patch.object(provider, "_open_stream", AsyncMock(return_value=fake_stream())):
            turn = await provider.complete_tool_turn_streaming(
                [{"role": "user", "content": "q"}],
                "gpt-5.4-mini",
                tools=[],
                emit_text=emit_text,
            )
    else:
        with patch.object(
            provider, "_create_chat_completion", AsyncMock(return_value=non_streaming)
        ):
            turn = await provider.complete_tool_turn(
                [{"role": "user", "content": "q"}],
                "gpt-5.4-mini",
                tools=[],
            )

    assert turn.tool_calls == ()
    assert turn.stop_reason == "stop"
    entry = AssistantMessageEntry(
        entry_id=EntryId.new(),
        session_id=SessionId.new(),
        timestamp=datetime.now(UTC),
        content=turn.text,
        stop_reason=turn.stop_reason,
        tool_calls=turn.tool_calls,
    )
    assert entry.stop_reason == "stop"


async def test_openrouter_streaming_reasoning_details_are_coalesced_by_index_id_type() -> None:
    provider = get_provider("openai", api_key="test-key", base_url="https://openrouter.ai/api/v1")

    def detail_chunk(
        details: list[dict[str, Any]], *, content: str | None = None, finish: str | None = None
    ):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=content,
                        model_extra={"reasoning_details": details},
                        tool_calls=None,
                    ),
                    finish_reason=finish,
                )
            ],
            usage=None,
        )

    async def fake_stream():
        yield detail_chunk(
            [
                {
                    "index": 0,
                    "id": "r1",
                    "type": "reasoning.text",
                    "format": "anthropic-claude-v1",
                    "text": "Step 1. ",
                }
            ]
        )
        yield detail_chunk(
            [
                {
                    "index": 0,
                    "id": "r1",
                    "type": "reasoning.text",
                    "format": "anthropic-claude-v1",
                    "text": "Step 2.",
                }
            ]
        )
        # Continuation delta omitting `id` still coalesces into `(0, "reasoning.text")`.
        yield detail_chunk([{"index": 0, "type": "reasoning.text", "signature": "sig-abc"}])
        yield detail_chunk(
            [{"index": 1, "id": "s1", "type": "reasoning.summary", "summary": "Sum "}]
        )
        yield detail_chunk(
            [{"index": 1, "id": "s1", "type": "reasoning.summary", "summary": "mary."}]
        )
        yield detail_chunk(
            [{"index": 2, "id": "e1", "type": "reasoning.encrypted", "data": "enc-"}]
        )
        yield detail_chunk(
            [{"index": 2, "id": "e1", "type": "reasoning.encrypted", "data": "payload"}],
            content="Answer",
            finish="stop",
        )

    emitted: list[str] = []

    async def emit_text(text: str) -> None:
        emitted.append(text)

    with patch.object(provider, "_open_stream", AsyncMock(return_value=fake_stream())):
        turn = await provider.complete_tool_turn_streaming(
            [{"role": "user", "content": "q"}],
            "anthropic/claude-sonnet-4.5",
            tools=[],
            emit_text=emit_text,
        )

    assert emitted == ["Answer"]
    assert turn.provider_state == {
        "reasoning_details": [
            {
                "index": 0,
                "id": "r1",
                "type": "reasoning.text",
                "format": "anthropic-claude-v1",
                "text": "Step 1. Step 2.",
                "signature": "sig-abc",
            },
            {
                "index": 1,
                "id": "s1",
                "type": "reasoning.summary",
                "summary": "Sum mary.",
            },
            {
                "index": 2,
                "id": "e1",
                "type": "reasoning.encrypted",
                "data": "enc-payload",
            },
        ]
    }


async def test_openai_streaming_tool_calls_deduplicates_repeated_id_and_name_chunks() -> None:
    """Servers that repeat full tool id/name on every delta chunk never duplicate them."""
    provider = get_provider("openai", api_key="test-key")

    async def fake_stream():
        # Call 0 repeats full id="call_123" and name="read" on every argument delta.
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        model_extra=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="call_123",
                                function=SimpleNamespace(name="read", arguments='{"path":'),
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
                                id="call_123",
                                function=SimpleNamespace(name="read", arguments='"notes.md"}'),
                            )
                        ],
                    ),
                    finish_reason=None,
                )
            ],
            usage=None,
        )
        # Call 1 streams incremental name chunks ("data_" + "d") and a cumulative id update.
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        model_extra=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=1,
                                id="call_4",
                                function=SimpleNamespace(name="data_", arguments='{"k":'),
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
                                index=1,
                                id="call_456",
                                function=SimpleNamespace(name="d", arguments='"v"}'),
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage=None,
        )

    async def emit_text(_text: str) -> None:
        return None

    with patch.object(provider, "_open_stream", AsyncMock(return_value=fake_stream())):
        turn = await provider.complete_tool_turn_streaming(
            [{"role": "user", "content": "q"}],
            "mimo-v2.6-flash",
            tools=[],
            emit_text=emit_text,
        )

    assert turn.stop_reason == "tool_use"
    assert len(turn.tool_calls) == 2
    assert (turn.tool_calls[0].id, turn.tool_calls[0].name, turn.tool_calls[0].arguments) == (
        "call_123",
        "read",
        {"path": "notes.md"},
    )
    assert (turn.tool_calls[1].id, turn.tool_calls[1].name, turn.tool_calls[1].arguments) == (
        "call_456",
        "data_d",
        {"k": "v"},
    )
