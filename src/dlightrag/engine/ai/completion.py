# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Provider-owned chat completion lifecycle and telemetry."""

import asyncio
import logging
import time
from collections.abc import AsyncGenerator
from contextlib import aclosing
from datetime import UTC, datetime
from typing import Any

from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.catalog import resolve_model_profile
from dlightrag.engine.ai.fingerprints import model_invocation_fingerprint
from dlightrag.engine.ai.provenance import ModelCall
from dlightrag.engine.ai.providers import provider_for
from dlightrag.engine.ai.reasoning import (
    REASONING_LEVELS,
    ResolvedReasoning,
    merge_reasoning_kwargs,
    resolve_reasoning,
)
from dlightrag.engine.ai.replay import messages_for_model
from dlightrag.engine.ai.response_policy import validate_response_extensions
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import ModelSettings
from dlightrag.engine.ai.structured import StructuredOutput
from dlightrag.engine.ai.structured_transport import StructuredTransport
from dlightrag.engine.ai.telemetry import (
    Telemetry,
    telemetry_error_message,
    telemetry_messages,
)

logger = logging.getLogger(__name__)


def _optional(key: str, value: Any) -> dict[str, Any]:
    """One update keyword, present only when the wire actually stated it.

    A missing counter and a counter of zero are different facts, and an update
    payload that says ``None`` invites a reader to treat an unstated value as a
    measured one. The seam already ignores an absent key.
    """
    return {key: value} if value is not None else {}


class CompletionModel:
    """One closeable messages-first model bound to immutable settings."""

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
        self._provider = provider_for(settings)
        self._structured = StructuredTransport(settings, self.fingerprint)

    async def __call__(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        """Complete one chat request or return a telemetry-owned token stream.

        A stream's caller may pass two holders, both out-parameters and neither a provider
        option: ``usage_holder`` receives the usage and cost the provider stated, and
        ``call_holder`` the model, parameters and timings of the attempt that produced the
        stream, under ``call``. A stream waits for its slot from the moment it is requested, as
        the scheduler binds its owner then, and every caller reads it at once.
        """
        stream = bool(kwargs.pop("stream", False))
        call_holder = kwargs.pop("call_holder", None)
        if stream:
            usage_holder = kwargs.pop("usage_holder", None)
            asked = time.monotonic()
            return self._scheduler.stream(
                lambda: self._stream(
                    messages,
                    kwargs,
                    asked=asked,
                    usage_holder=usage_holder,
                    call_holder=call_holder,
                )
            )
        kwargs.pop("usage_holder", None)
        return await self._scheduler.run(lambda: self._complete(messages, kwargs))

    def _observation_kwargs(
        self,
        messages: list[dict[str, Any]],
        request: dict[str, Any],
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "provider": self.fingerprint.provider,
            "endpoint_fingerprint": self.fingerprint.endpoint_fingerprint,
            "api_family": self.fingerprint.api_family,
        }
        metadata.update(
            {
                key: value
                for key, value in request.items()
                if key not in {"structured_output", "response_format", "model_profile", "reasoning"}
            }
        )
        model_parameters = {
            **(
                {"temperature": self.settings.temperature}
                if self.settings.temperature is not None
                else {}
            ),
            **{
                key: value
                for key, value in metadata.items()
                if isinstance(value, str | int | float | bool)
            },
        }
        return {
            "input": (telemetry_messages(messages)),
            "metadata": metadata or None,
            "model": self.fingerprint.model,
            "provider": self.fingerprint.provider,
            "model_parameters": model_parameters or None,
        }

    def _request_options(
        self,
        request: dict[str, Any],
    ) -> tuple[dict[str, Any], Any, Any, ResolvedReasoning | None]:
        response_format = request.pop("response_format", None)
        max_tokens = request.pop("max_tokens", None)
        structured_output = request.pop("structured_output", None)
        model_profile = request.pop("model_profile", None)
        if model_profile is not None and not isinstance(model_profile, ModelProfile):
            raise TypeError("model_profile must be a ModelProfile")
        requested = request.pop("reasoning", self.settings.reasoning)
        if requested is not None and requested not in REASONING_LEVELS:
            raise ValueError(f"unsupported reasoning level: {requested!r}")
        resolved = resolve_reasoning(
            (model_profile or resolve_model_profile(self.fingerprint.endpoint)).reasoning,
            requested,
        )
        if resolved is not None and resolved.requested != resolved.effective:
            logger.info(
                "Clamped reasoning level for %s from %s to %s",
                self.settings.model,
                resolved.requested,
                resolved.effective,
            )
        if structured_output is not None:
            if not isinstance(structured_output, StructuredOutput):
                raise TypeError("structured_output must be a StructuredOutput")
            response_format = self._structured.response_format(structured_output, response_format)
        raw = {**self.settings.model_kwargs_copy(), **request}
        if self.settings.api_family == "response":
            validate_response_extensions(raw)
        return (
            merge_reasoning_kwargs(
                raw,
                resolved,
                api_family=self.settings.api_family,
            ),
            response_format,
            max_tokens,
            resolved,
        )

    @staticmethod
    def _reasoning_metadata(resolved: ResolvedReasoning | None) -> dict[str, str]:
        if resolved is None:
            return {}
        return {
            "reasoning_requested": resolved.requested,
            "reasoning_effective": resolved.effective,
        }

    def _provider_request(
        self,
        messages: list[dict[str, Any]],
        *,
        structured_output: StructuredOutput | None,
        response_format: dict[str, Any] | None,
        max_tokens: Any,
        model_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """The keywords one attempt calls the provider with, complete or streaming."""
        return {
            "messages": self._structured.messages_for(messages, response_format, structured_output),
            "model": self.settings.model,
            "temperature": self.settings.temperature,
            "max_tokens": max_tokens,
            "response_format": response_format,
            "model_kwargs": model_kwargs,
        }

    async def _complete(
        self,
        messages: list[dict[str, Any]],
        request: dict[str, Any],
    ) -> Any:
        structured_output = request.get("structured_output")
        model_kwargs, response_format, max_tokens, resolved = self._request_options(dict(request))
        observation_kwargs = self._observation_kwargs(
            messages,
            {**request, **self._reasoning_metadata(resolved)},
        )
        async with self._telemetry.observe(
            "generate-completion",
            **observation_kwargs,
        ) as observation:
            prepared = messages_for_model(messages, self.fingerprint)
            try:
                result = await self._provider.complete(
                    **self._provider_request(
                        prepared,
                        structured_output=structured_output,
                        response_format=response_format,
                        max_tokens=max_tokens,
                        model_kwargs=model_kwargs,
                    )
                )
            except Exception as exc:
                fallback = self._structured.json_object_resend(
                    exc,
                    structured_output=structured_output,
                    response_format=response_format,
                )
                if fallback is not None:
                    try:
                        result = await self._provider.complete(
                            **self._provider_request(
                                prepared,
                                structured_output=structured_output,
                                response_format=fallback,
                                max_tokens=max_tokens,
                                model_kwargs=model_kwargs,
                            )
                        )
                    except Exception as fallback_exc:
                        observation.update(
                            level="ERROR",
                            status_message=telemetry_error_message(fallback_exc),
                            error_type=type(fallback_exc).__name__,
                        )
                        raise
                else:
                    observation.update(
                        level="ERROR",
                        status_message=telemetry_error_message(exc),
                        error_type=type(exc).__name__,
                    )
                    raise
            output: dict[str, Any] = {"text_length": len(result), "text": str(result)}
            observation.update(
                output=output,
                usage_details=getattr(result, "usage_details", None),
                cost_details=getattr(result, "cost_details", None),
            )
            return result

    async def _stream(
        self,
        messages: list[dict[str, Any]],
        request: dict[str, Any],
        *,
        asked: float,
        usage_holder: dict[str, Any] | None = None,
        call_holder: dict[str, Any] | None = None,
    ) -> AsyncGenerator[str]:
        # The scheduler starts this the moment it admits the stream, so the time since the
        # caller asked is the time the stream waited for a slot.
        queued = time.monotonic() - asked
        model_kwargs, response_format, max_tokens, resolved = self._request_options(dict(request))
        observation_kwargs = self._observation_kwargs(
            messages,
            {**request, **self._reasoning_metadata(resolved)},
        )
        structured_output = request.get("structured_output")
        # The provider writes into a holder of this call's own. What it states beyond usage and
        # cost, the model that served the request, is the call's and never reaches the caller's
        # usage; the caller's holder receives only the counters.
        provider_holder: dict[str, Any] = {}
        # The response format of the attempt that produced the stream, which a refused strict
        # schema changes to a JSON object.
        sent_format = response_format
        completed = False
        # How long the attempt that produced the stream took, from sending its request to the
        # last chunk read; a refused first attempt does not count towards the fallback's.
        took = 0.0
        chunks: list[str] = []
        text_length = 0
        first_chunk = True
        yielded = False
        async with self._telemetry.observe(
            "generate-completion",
            **observation_kwargs,
        ) as observation:
            prepared = messages_for_model(messages, self.fingerprint)

            def _record_chunk(chunk: str) -> None:
                nonlocal first_chunk, text_length
                if first_chunk:
                    observation.update(completion_start_time=datetime.now(UTC))
                    first_chunk = False
                text_length += len(chunk)
                chunks.append(chunk)

            try:
                sent_at = time.monotonic()
                stream = self._provider.stream(
                    **self._provider_request(
                        prepared,
                        structured_output=structured_output,
                        response_format=response_format,
                        max_tokens=max_tokens,
                        model_kwargs=model_kwargs,
                    ),
                    usage_holder=provider_holder,
                )
                async with aclosing(stream):
                    async for chunk in stream:
                        yielded = True
                        _record_chunk(chunk)
                        yield chunk
                took = time.monotonic() - sent_at
                completed = True
            except asyncio.CancelledError, GeneratorExit:
                raise
            except BaseException as exc:
                fallback = (
                    None
                    if yielded
                    else self._structured.json_object_resend(
                        exc,
                        structured_output=structured_output,
                        response_format=response_format,
                    )
                )
                if fallback is None:
                    observation.update(
                        level="ERROR",
                        status_message=telemetry_error_message(exc),
                        error_type=type(exc).__name__,
                    )
                    raise
                sent_format = fallback
                try:
                    sent_at = time.monotonic()
                    stream = self._provider.stream(
                        **self._provider_request(
                            prepared,
                            structured_output=structured_output,
                            response_format=fallback,
                            max_tokens=max_tokens,
                            model_kwargs=model_kwargs,
                        ),
                        usage_holder=provider_holder,
                    )
                    async with aclosing(stream):
                        async for chunk in stream:
                            yielded = True
                            _record_chunk(chunk)
                            yield chunk
                    took = time.monotonic() - sent_at
                    completed = True
                except asyncio.CancelledError, GeneratorExit:
                    raise
                except BaseException as fallback_exc:
                    observation.update(
                        level="ERROR",
                        status_message=telemetry_error_message(fallback_exc),
                        error_type=type(fallback_exc).__name__,
                    )
                    raise
            finally:
                output: dict[str, Any] = {"text_length": text_length, "text": "".join(chunks)}
                if usage_holder is not None:
                    for counter in ("usage_details", "cost_details"):
                        if counter in provider_holder:
                            usage_holder[counter] = provider_holder[counter]
                if completed and call_holder is not None:
                    call_holder["call"] = ModelCall.of(
                        self.fingerprint,
                        served_model=provider_holder.get("served_model"),
                        temperature=self.settings.temperature,
                        max_tokens=max_tokens,
                        tool_choice=None,
                        response_format=sent_format,
                        reasoning=resolved,
                        model_kwargs=model_kwargs,
                        queued_seconds=queued,
                        duration_seconds=took,
                        connection_id=self.settings.connection_id,
                    )
                observation.update(
                    output=output,
                    **_optional("usage_details", provider_holder.get("usage_details")),
                    **_optional("cost_details", provider_holder.get("cost_details")),
                    # What the server said answered, when the wire stated it. The
                    # non-streaming leg keeps the same fact on the AssistantTurn it
                    # builds; a stream has only the holder to carry it, and a wire
                    # that states nothing says nothing here.
                    **_optional("response_model", provider_holder.get("served_model")),
                )

    async def aclose(self) -> None:
        """Release the provider SDK client and its connection pools."""
        await self._provider.aclose()


__all__ = ["CompletionModel"]
