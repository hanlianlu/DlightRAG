# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Answer-owned model runtime behavior."""

import asyncio
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from dlightrag.application.answer.model_runtime import (
    AnswerModelRuntime,
    AnswerModelRuntimeClosedError,
    AnswerModelRuntimeSettings,
)
from dlightrag.engine.agent.run.images import RunImagePolicy
from dlightrag.engine.ai.bindings import BrowserStep, ConnectionRevokedError
from dlightrag.engine.ai.capacity import ModelProfile
from dlightrag.engine.ai.client_cache import ClientKey
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import ModelSettings
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from tests.support.model_connections import StaticBindings, StaticPosition


def _policy(profile: ModelProfile) -> RunImagePolicy:
    return RunImagePolicy(
        max_images=3 if profile.supports_images else 0,
        max_total_bytes=3_000_000,
        max_bytes_per_image=1_000_000,
        max_pixels=4_000_000,
        max_px=1536,
        min_px=1024,
        quality=89,
        min_quality=79,
    )


def _runtime(*, vlm_profile: ModelProfile | None = None) -> AnswerModelRuntime:
    return AnswerModelRuntime(
        settings=AnswerModelRuntimeSettings(query_image_limit=3),
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
        vlm_image_policy=_policy,
        vlm_profile=lambda _bindings: (
            vlm_profile or ModelProfile(context_window_tokens=10_000, supports_images=True)
        ),
    )


def _bindings(revision: str = "sha256:a", key: str = "key-1", **roles: ModelSettings):
    return StaticBindings(
        ModelSettings(provider="openai", model="test-model", api_key=key),
        revision=revision,
        **roles,
    )


async def _ask(completion: Any) -> Any:
    """What the model answers: a call through the model its holder keeps."""
    return await cast(Any, completion)()


class _Client:
    """A chat client that says which key it was built with, and whether it was closed."""

    built: list[_Client] = []

    def __init__(self, settings: ModelSettings, **_: object) -> None:
        self.api_key = settings.api_key
        self.closed = False
        _Client.built.append(self)

    async def __call__(self, **_: object) -> str:
        return str(self.api_key)

    async def aclose(self) -> None:
        self.closed = True


async def test_a_client_is_reused_for_one_use_and_key() -> None:
    runtime = _runtime()
    bindings = _bindings()

    with patch("dlightrag.application.answer.model_runtime.CompletionModel", _Client):
        _Client.built.clear()
        first = runtime.vlm_func(bindings)
        second = runtime.vlm_func(bindings)
        assert await _ask(first) == await _ask(second) == "key-1"

    assert len(_Client.built) == 1


async def test_a_rotated_key_gets_the_next_call_a_new_client_and_a_revision_shares_one() -> None:
    runtime = _runtime()

    with patch("dlightrag.application.answer.model_runtime.CompletionModel", _Client):
        _Client.built.clear()
        used = [
            await _ask(runtime.vlm_func(_bindings())),
            # The same revision, whose Connection was rotated: the registry hands out the new key.
            await _ask(runtime.vlm_func(_bindings(key="key-2"))),
            # Another revision that reads the same settings and key shares that client; a Run
            # pinned to it and a Run on the head call one.
            await _ask(runtime.vlm_func(_bindings("sha256:b", key="key-2"))),
            # A Run still on the old key's revision gets a client for it, which retires the new.
            await _ask(runtime.vlm_func(_bindings())),
        ]
        await asyncio.sleep(0)

    assert used == ["key-1", "key-2", "key-2", "key-1"]
    assert [(client.api_key, client.closed) for client in _Client.built] == [
        ("key-1", True),
        ("key-2", True),
        ("key-1", False),
    ]


async def test_a_run_holding_its_tool_model_sees_a_rotation_on_the_next_call() -> None:
    runtime = _runtime()
    bindings = _bindings()
    used: list[str | None] = []

    class Client:
        def __init__(self, settings: ModelSettings, **_: object) -> None:
            self.settings = settings

        async def __call__(self, **_: object) -> str:
            used.append(self.settings.api_key)
            return "turn"

        async def aclose(self) -> None:
            return None

    with patch("dlightrag.application.answer.model_runtime.ToolModel", Client):
        held = runtime.live_tool_model(bindings, "query")
        assert await held() == "turn"
        bindings.roles["query"] = ModelSettings(model="test-model", api_key="rotated")
        assert await held() == "turn"
        bindings.fail_with = ConnectionRevokedError("revoked")
        with pytest.raises(ConnectionRevokedError):
            await held()

    assert used == ["key-1", "rotated"]


async def test_a_held_tool_model_says_whether_its_model_loads_tools_and_takes_no_key() -> None:
    """A Child of a loading Run asks its own model, which it holds as the Run does: composing it
    must not fail the parent's call where the Child's Connection was revoked."""
    runtime = _runtime()
    loads = ModelSettings(
        model="deepseek-flash", base_url="https://api.deepseek.com", api_family="response"
    )
    bindings = _bindings(query=loads)
    bindings.fail_with = ConnectionRevokedError("revoked")

    assert runtime.live_tool_model(bindings, "query").loads_tools is True
    assert runtime.live_tool_model(bindings, "extract").loads_tools is False
    await runtime.aclose()


async def test_close_is_idempotent_and_prevents_recreation() -> None:
    runtime = _runtime()
    bindings = _bindings()
    components = [AsyncMock(), AsyncMock(), AsyncMock()]
    runtime._tool_models.lease(
        ClientKey.of(bindings.chat("query")), lambda: components[0]
    ).release()
    runtime._completions.lease(ClientKey.of(bindings.chat("vlm")), lambda: components[1]).release()
    runtime._web = components[2]

    await runtime.aclose()
    await runtime.aclose()

    for component in components:
        component.aclose.assert_awaited_once()
    with pytest.raises(AnswerModelRuntimeClosedError):
        runtime.lease_tool_model(bindings, "query")
    with pytest.raises(AnswerModelRuntimeClosedError):
        runtime.vlm_func(bindings)
    with pytest.raises(AnswerModelRuntimeClosedError):
        runtime.web_sources(bindings)


def test_the_browser_alone_in_the_extract_chain_is_bound_per_run_and_names_no_hosted_provider() -> (
    None
):
    exa, browser = StaticPosition("exa"), BrowserStep()

    chain = _runtime().web_sources(
        StaticBindings().with_uses(web_search=[exa], web_extract=[exa, browser])
    )
    only_browser = _runtime().web_sources(StaticBindings().with_uses(web_extract=[browser]))
    nothing = _runtime().web_sources(StaticBindings())

    assert chain is not None and chain.search_enabled
    assert only_browser is None and nothing is None


def test_a_chain_of_hosted_extract_alone_is_a_web_source_without_search() -> None:
    chains = _runtime().web_sources(
        StaticBindings().with_uses(web_extract=[StaticPosition("tavily")])
    )

    assert chains is not None and not chains.search_enabled


def test_query_image_describer_follows_vlm_profile() -> None:
    runtime = _runtime()

    with patch(
        "dlightrag.application.answer.model_runtime.CompletionModel", return_value=MagicMock()
    ):
        describer = runtime.query_image_describer(_bindings())

    assert describer._max_images == 3
    assert describer._image_policy.max_images == 3


async def test_query_image_describer_is_disabled_without_vlm_support() -> None:
    runtime = _runtime(
        vlm_profile=ModelProfile(context_window_tokens=10_000, supports_images=False)
    )

    with patch("dlightrag.application.answer.model_runtime.CompletionModel") as create:
        describer = runtime.query_image_describer(_bindings())

    assert describer._max_images == 0
    assert await describer.describe([{"type": "image_url", "image_url": {"url": "data:x"}}]) == []
    create.assert_not_called()


async def test_repeated_cancellation_still_joins_model_shutdown() -> None:
    runtime = _runtime()
    close_started = asyncio.Event()
    release_close = asyncio.Event()
    model = AsyncMock()

    async def close() -> None:
        close_started.set()
        await release_close.wait()

    model.aclose.side_effect = close
    runtime._completions.lease(ClientKey.of(_bindings().chat("query")), lambda: model).release()
    closing = asyncio.create_task(runtime.aclose())
    await close_started.wait()

    closing.cancel()
    await asyncio.sleep(0)
    closing.cancel()
    release_close.set()

    with pytest.raises(asyncio.CancelledError):
        await closing
    model.aclose.assert_awaited_once()
