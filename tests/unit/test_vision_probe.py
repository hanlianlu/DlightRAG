# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for vision probe."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from dlightrag.engine.ai import vision
from dlightrag.engine.ai.providers import get_provider
from dlightrag.engine.ai.vision import probe_image_capability
from tests.unit.test_provider_attachment_contract import _HttpCapture, bind_mock_http


class TestProbeImageCapability:
    async def test_the_anthropic_probe_is_sent_by_the_real_sdk_with_no_sampling(self) -> None:
        capture = _HttpCapture("anthropic")
        provider = get_provider("anthropic", api_key="test-key", max_retries=0)
        bind_mock_http(provider, capture.handler)
        try:
            outcome = await probe_image_capability(provider, model="claude-sonnet-5-6")
        finally:
            await provider.aclose()

        assert outcome.status == "supported"
        assert "temperature" not in capture.body

    async def test_supported_does_not_require_ok_word(self) -> None:
        provider = AsyncMock()
        provider.complete = AsyncMock(return_value="any text, magic word not required")
        outcome = await probe_image_capability(provider, model="m")
        assert outcome.status == "supported"

    async def test_explicit_reject_is_unsupported(self) -> None:
        provider = AsyncMock()
        provider.complete = AsyncMock(
            side_effect=RuntimeError("this model does not support image input")
        )
        outcome = await probe_image_capability(provider, model="m")
        assert outcome.status == "unsupported"
        assert outcome.failure_kind == "explicit_unsupported"

    async def test_transient_error_is_unknown_not_unsupported(self) -> None:
        provider = AsyncMock()
        provider.complete = AsyncMock(side_effect=TimeoutError("upstream 429"))
        outcome = await probe_image_capability(provider, model="m")
        assert outcome.status == "unknown"
        assert outcome.failure_kind is not None

    async def test_a_model_that_never_answers_leaves_the_capability_unknown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def never(*_: object, **__: object) -> str:
            await asyncio.Event().wait()
            return "unreachable"

        monkeypatch.setattr(vision, "_PROBE_SECONDS", 0.01)
        provider = AsyncMock()
        provider.complete = never
        outcome = await probe_image_capability(provider, model="m")
        assert (outcome.status, outcome.failure_kind) == ("unknown", "TimeoutError")

    async def test_openrouter_no_image_endpoint_is_unsupported(self) -> None:
        # OpenRouter reports a text-only model with a 404 whose message differs
        # from the generic markers: "No endpoints found that support image input".
        provider = AsyncMock()
        provider.complete = AsyncMock(
            side_effect=RuntimeError(
                "Error code: 404 - {'error': {'message': "
                "'No endpoints found that support image input', 'code': 404}}"
            )
        )
        outcome = await probe_image_capability(provider, model="m")
        assert outcome.status == "unsupported"
        assert outcome.failure_kind == "explicit_unsupported"

    async def test_openrouter_model_not_found_stays_unknown(self) -> None:
        # A wrong/unavailable slug ("No endpoints found for <model>") is a config
        # error, not a proven text-only capability -- must remain unknown.
        provider = AsyncMock()
        provider.complete = AsyncMock(
            side_effect=RuntimeError(
                "Error code: 404 - {'error': {'message': "
                "'No endpoints found for foo/bar.', 'code': 404}}"
            )
        )
        outcome = await probe_image_capability(provider, model="m")
        assert outcome.status == "unknown"
