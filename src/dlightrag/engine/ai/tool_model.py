# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Closeable tool-capable model execution over provider-neutral settings."""

import asyncio
import logging
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import replace
from typing import Any

from dlightrag.engine.ai.capacity import ModelCapabilityError, ModelProfile
from dlightrag.engine.ai.catalog import resolve_model_profile
from dlightrag.engine.ai.fingerprints import model_invocation_fingerprint
from dlightrag.engine.ai.messages import AssistantTurn, ToolChoice, ToolDefinition
from dlightrag.engine.ai.provenance import ModelCall
from dlightrag.engine.ai.providers import provider_for
from dlightrag.engine.ai.providers.base import (
    CompletionProvider,
    is_provider_thinking_history_rejection,
)
from dlightrag.engine.ai.reasoning import (
    ReasoningLevel,
    ResolvedReasoning,
    merge_reasoning_kwargs,
    resolve_reasoning,
)
from dlightrag.engine.ai.replay import (
    bind_provider_replay,
    messages_for_model,
    requires_thinking_prefix_integrity,
    strip_message_thinking_blocks,
)
from dlightrag.engine.ai.response_policy import validate_response_extensions
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import ModelSettings
from dlightrag.engine.ai.structured import StructuredOutput
from dlightrag.engine.ai.structured_transport import StructuredTransport
from dlightrag.engine.ai.telemetry import Telemetry, telemetry_error_message

logger = logging.getLogger(__name__)


class ToolModel:
    """Own one provider for tool turns and final transcript generation."""

    def __init__(
        self,
        settings: ModelSettings,
        *,
        scheduler: ModelScheduler,
        telemetry: Telemetry,
    ) -> None:
        self.settings = settings
        self.fingerprint = model_invocation_fingerprint(settings)
        self._scheduler = scheduler
        self._telemetry = telemetry
        self._agentic_model_kwargs = settings.agentic_model_kwargs_copy()
        self._provider: CompletionProvider = provider_for(settings)
        self._structured = StructuredTransport(settings, self.fingerprint)

    @property
    def supports_prompt_cache_key(self) -> bool:
        return self._provider.supports_prompt_cache_key

    async def __call__(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[ToolDefinition],
        tool_choice: ToolChoice = "auto",
        max_tokens: int | None = None,
        model_profile: ModelProfile | None = None,
        stable_prefix: int | None = None,
        prompt_cache_key: str | None = None,
        structured_output: StructuredOutput | None = None,
    ) -> AssistantTurn:
        """Run one tool-capable turn, whose final answer ``structured_output`` shapes.

        A provider may show the model the schema without holding the reply to it while a tool
        can be called, so the caller validates the final text (``structured_output.parse``).
        """
        asked = time.monotonic()
        return await self._scheduler.run(
            lambda: self._complete_tool_turn(
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_tokens=max_tokens,
                model_profile=model_profile,
                asked=asked,
                stable_prefix=stable_prefix,
                prompt_cache_key=prompt_cache_key,
                structured_output=structured_output,
            )
        )

    async def stream_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[ToolDefinition],
        emit_text: Callable[[str], Awaitable[None]],
        emit_reasoning: Callable[[str], Awaitable[None]] | None = None,
        tool_choice: ToolChoice = "auto",
        max_tokens: int | None = None,
        model_profile: ModelProfile | None = None,
        stable_prefix: int | None = None,
        prompt_cache_key: str | None = None,
    ) -> AssistantTurn:
        """Run one tool-capable turn and forward native provider deltas."""
        asked = time.monotonic()
        return await self._scheduler.run(
            lambda: self._complete_tool_turn(
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_tokens=max_tokens,
                model_profile=model_profile,
                asked=asked,
                emit_text=emit_text,
                emit_reasoning=emit_reasoning,
                stable_prefix=stable_prefix,
                prompt_cache_key=prompt_cache_key,
            )
        )

    async def _complete_tool_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[ToolDefinition],
        tool_choice: ToolChoice,
        max_tokens: int | None,
        model_profile: ModelProfile | None,
        asked: float,
        emit_text: Callable[[str], Awaitable[None]] | None = None,
        emit_reasoning: Callable[[str], Awaitable[None]] | None = None,
        stable_prefix: int | None = None,
        prompt_cache_key: str | None = None,
        structured_output: StructuredOutput | None = None,
    ) -> AssistantTurn:
        # The scheduler starts this the moment it admits the request, so the time since the
        # caller asked is the time the request waited for a slot.
        queued = time.monotonic() - asked
        self._validate_image_inputs(messages, model_profile)
        resolved = self._resolve_reasoning(
            self.settings.effective_agentic_reasoning,
            model_profile,
        )
        model_kwargs = self._merge_model_kwargs(self._agentic_model_kwargs, resolved)
        async with self._telemetry.observe(
            "generate-agent-turn",
            input={"message_count": len(messages)},
            metadata={
                "model": self.fingerprint.model,
                "provider": self.fingerprint.provider,
                "endpoint_fingerprint": self.fingerprint.endpoint_fingerprint,
                "api_family": self.fingerprint.api_family,
                "tool_names": [tool.name for tool in tools],
                "tool_choice": tool_choice,
                **self._reasoning_metadata(resolved),
            },
            model=self.settings.model,
            provider=self.fingerprint.provider,
        ) as observation:
            try:
                provider_method = (
                    self._provider.complete_tool_turn
                    if emit_text is None
                    else self._provider.complete_tool_turn_streaming
                )
                provider_kwargs: dict[str, Any] = {
                    "tools": tools,
                    "tool_choice": tool_choice,
                    "temperature": self.settings.temperature,
                    "max_tokens": max_tokens,
                    "model_kwargs": model_kwargs,
                }
                if emit_text is not None:
                    provider_kwargs["emit_text"] = emit_text
                    if emit_reasoning is not None:
                        provider_kwargs["emit_reasoning"] = emit_reasoning
                if stable_prefix is not None and self._provider.marks_cache_prefix is True:
                    # Only a wire that caches by marker is told where the stable prefix ends: the
                    # others cache by the bytes they are sent and are sent nothing new.
                    provider_kwargs["stable_prefix"] = stable_prefix
                if prompt_cache_key and self._provider.supports_prompt_cache_key is True:
                    provider_kwargs["prompt_cache_key"] = prompt_cache_key
                outbound = messages_for_model(messages, self.fingerprint)
                response_format = (
                    None
                    if structured_output is None
                    else self._structured.response_format(
                        structured_output, beside_tools=bool(tools)
                    )
                )
                restarted = False
                while True:
                    sent_format = self._structured.tool_turn_format(
                        response_format, tools=tools, tool_choice=tool_choice
                    )
                    attempt_kwargs = dict(provider_kwargs)
                    if sent_format is not None:
                        attempt_kwargs["response_format"] = sent_format
                    sent_at = time.monotonic()
                    try:
                        turn = await provider_method(
                            self._structured.messages_for(
                                outbound, response_format, structured_output
                            ),
                            self.settings.model,
                            **attempt_kwargs,
                        )
                        break
                    except Exception as exc:
                        retry = None if restarted else self._without_refused_thinking(messages, exc)
                        if retry is not None:
                            outbound, restarted = retry, True
                            continue
                        fallback = self._structured.json_object_resend(
                            exc,
                            structured_output=structured_output,
                            response_format=sent_format,
                            beside_tools=bool(tools),
                        )
                        if fallback is None:
                            raise
                        response_format = fallback
                took = time.monotonic() - sent_at
                turn = bind_provider_replay(turn, self.fingerprint, restarts_thinking=restarted)
                turn = replace(
                    turn,
                    call=ModelCall.of(
                        self.fingerprint,
                        served_model=turn.served_model,
                        temperature=self.settings.temperature,
                        max_tokens=max_tokens,
                        tool_choice=tool_choice,
                        response_format=sent_format,
                        reasoning=resolved,
                        model_kwargs=model_kwargs,
                        queued_seconds=queued,
                        duration_seconds=took,
                        connection_id=self.settings.connection_id,
                    ),
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                observation.update(
                    level="ERROR",
                    status_message=telemetry_error_message(exc),
                    error_type=type(exc).__name__,
                )
                raise
            observation.update(
                output={
                    "stop_reason": turn.stop_reason,
                    "tool_calls": len(turn.tool_calls),
                    "text_length": len(turn.text),
                },
                usage_details=turn.usage_details,
                cost_details=turn.cost_details,
                response_model=turn.served_model,
            )
            return turn

    def stream_text(
        self,
        *,
        messages: list[dict[str, Any]],
        model_kwargs: dict[str, Any] | None = None,
        reasoning: ReasoningLevel | None = None,
        model_profile: ModelProfile | None = None,
        call_holder: dict[str, Any] | None = None,
    ) -> AsyncGenerator[str]:
        """Stream the compaction summary of a rich tool transcript, in one attempt.

        ``model_kwargs`` are the provider fields of the call (its output cap among them) and
        typed ``reasoning`` is resolved from the pinned profile and owns its provider fields;
        a summary that is empty is an error, which the compaction counts as a failed attempt
        and may ask again of the model. ``call_holder`` receives, under ``call``, the model,
        parameters and timings of the call that produced the text. A stream waits for its slot from the moment it is
        requested, as the scheduler binds its owner then, and every caller reads it at once.
        """
        asked = time.monotonic()
        return self._scheduler.stream(
            lambda: self._stream_text(
                messages=messages,
                model_kwargs=model_kwargs,
                reasoning=reasoning,
                model_profile=model_profile,
                call_holder=call_holder,
                asked=asked,
            )
        )

    async def _stream_text(
        self,
        *,
        messages: list[dict[str, Any]],
        model_kwargs: dict[str, Any] | None = None,
        reasoning: ReasoningLevel | None = None,
        model_profile: ModelProfile | None = None,
        call_holder: dict[str, Any] | None = None,
        asked: float,
    ) -> AsyncGenerator[str]:
        # The scheduler starts this the moment it admits the stream, so the time since the
        # caller asked is the time the stream waited for a slot.
        queued = time.monotonic() - asked
        streamed: list[str] = []
        usage_details: dict[str, int | float] = {}
        cost_details: dict[str, int | float] = {}
        text_length = 0
        # An explicit output cap (compaction's) is the provider's max_tokens, not a raw
        # kwarg that only some wires would accept.
        explicit = None if model_kwargs is None else dict(model_kwargs)
        max_tokens = None if explicit is None else explicit.pop("max_tokens", None)
        resolved = self._resolve_reasoning(
            reasoning if reasoning is not None else self.settings.reasoning,
            model_profile,
        )
        call_kwargs = self._merge_model_kwargs(explicit or {}, resolved)
        self._validate_image_inputs(messages, model_profile)
        prepared_messages = messages_for_model(messages, self.fingerprint)
        # What the wire said answered, kept once the call has ended.
        served_model: str | None = None
        async with self._telemetry.observe(
            "compact-session",
            input={"message_count": len(messages)},
            metadata={
                "model": self.fingerprint.model,
                "provider": self.fingerprint.provider,
                "endpoint_fingerprint": self.fingerprint.endpoint_fingerprint,
                "api_family": self.fingerprint.api_family,
            },
            model=self.settings.model,
            provider=self.fingerprint.provider,
        ) as observation:
            try:
                call_usage: dict[str, Any] = {}
                substantive_text = False
                restarted = False
                while True:
                    sent_at = time.monotonic()
                    stream = self._provider.stream_tool_text(
                        prepared_messages,
                        self.settings.model,
                        temperature=self.settings.temperature,
                        max_tokens=max_tokens,
                        model_kwargs=call_kwargs,
                        usage_holder=call_usage,
                    )
                    try:
                        async with aclosing(stream):
                            async for token in stream:
                                text_length += len(token)
                                substantive_text = substantive_text or bool(token.strip())
                                streamed.append(token)
                                yield token
                        break
                    except Exception as exc:
                        # A refusal comes before any token: a stream that has spoken is not resent.
                        retry = (
                            None
                            if restarted or streamed
                            else self._without_refused_thinking(messages, exc)
                        )
                        if retry is None:
                            raise
                        prepared_messages, restarted = retry, True
                took = time.monotonic() - sent_at
                _accumulate_metrics(usage_details, call_usage.get("usage_details"))
                _accumulate_metrics(cost_details, call_usage.get("cost_details"))
                served_model = call_usage.get("served_model")
                if not substantive_text:
                    raise RuntimeError("The model returned an empty compaction summary")
                if call_holder is not None:
                    call_holder["call"] = ModelCall.of(
                        self.fingerprint,
                        served_model=served_model,
                        temperature=self.settings.temperature,
                        max_tokens=max_tokens,
                        tool_choice=None,
                        response_format=None,
                        reasoning=resolved,
                        model_kwargs=call_kwargs,
                        queued_seconds=queued,
                        duration_seconds=took,
                        connection_id=self.settings.connection_id,
                    )
            except asyncio.CancelledError, GeneratorExit:
                raise
            except BaseException as exc:
                observation.update(
                    level="ERROR",
                    status_message=telemetry_error_message(exc),
                    error_type=type(exc).__name__,
                )
                raise
            finally:
                output: dict[str, Any] = {"text_length": text_length}
                if resolved is not None:
                    output["reasoning"] = [self._reasoning_metadata(resolved)]
                output["text"] = "".join(streamed)
                observation.update(
                    output=output,
                    usage_details=usage_details or None,
                    cost_details=cost_details or None,
                    response_model=served_model,
                )

    def _without_refused_thinking(
        self, messages: list[dict[str, Any]], refusal: Exception
    ) -> list[dict[str, Any]] | None:
        """The request to send once more after a provider refused its replayed thinking, or
        ``None`` for any other failure.

        The refusal names a history this model can no longer be sent, so all of its thinking is
        left out. Claude 5+ only: nothing else binds thinking to the history before it.
        """
        if not (
            requires_thinking_prefix_integrity(self.settings.model)
            and is_provider_thinking_history_rejection(refusal)
        ):
            return None
        logger.warning(
            "The provider refused the replayed thinking of %s; sending the request once more "
            "without it",
            self.settings.model,
        )
        return messages_for_model(
            [strip_message_thinking_blocks(message) for message in messages], self.fingerprint
        )

    def _merge_model_kwargs(
        self,
        raw: dict[str, Any],
        resolved: ResolvedReasoning | None,
    ) -> dict[str, Any]:
        if self.settings.api_family == "response":
            validate_response_extensions(raw)
        return merge_reasoning_kwargs(
            raw,
            resolved,
            api_family=self.settings.api_family,
        )

    def _validate_image_inputs(
        self, messages: list[dict[str, Any]], profile: ModelProfile | None
    ) -> None:
        if (
            profile is not None
            and not profile.supports_images
            and any(
                isinstance(block, dict) and block.get("type") == "image_url"
                for message in messages
                for block in (
                    message["content"] if isinstance(message.get("content"), list) else []
                )
            )
        ):
            raise ModelCapabilityError(role=self.settings.model, capability="image inputs")

    def _resolve_reasoning(
        self,
        requested: ReasoningLevel | None,
        model_profile: ModelProfile | None,
    ) -> ResolvedReasoning | None:
        profile = model_profile or resolve_model_profile(self.fingerprint.endpoint)
        resolved = resolve_reasoning(profile.reasoning, requested)
        if resolved is not None and resolved.requested != resolved.effective:
            logger.info(
                "Clamped reasoning level for %s from %s to %s",
                self.settings.model,
                resolved.requested,
                resolved.effective,
            )
        return resolved

    @staticmethod
    def _reasoning_metadata(resolved: ResolvedReasoning | None) -> dict[str, str]:
        if resolved is None:
            return {}
        return {
            "reasoning_requested": resolved.requested,
            "reasoning_effective": resolved.effective,
        }

    async def aclose(self) -> None:
        """Release the provider SDK client and its connection pools."""
        await self._provider.aclose()


def _accumulate_metrics(
    total: dict[str, int | float],
    current: dict[str, Any] | None,
) -> None:
    for key, value in (current or {}).items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        total[key] = total.get(key, 0) + value


__all__ = ["ToolModel"]
