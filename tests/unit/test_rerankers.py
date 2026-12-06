# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The rerankers of the revisions a process resolves through: one per revision, one breaker per endpoint."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from dlightrag.engine.ai.bindings import Bindings, ConnectionRevokedError, pinned_bindings
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import ModelSettings, RerankSettings
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.rag.retrieval import rerank as rerank_module
from dlightrag.engine.rag.retrieval.rerank import Reranker, Rerankers
from tests.support.model_connections import StaticBindings, StaticBindingsSource


def _rerankers(verdict: list[bool | None] | None = None) -> Rerankers:
    stated = verdict if verdict is not None else [None]

    async def supports_vision(_bindings: object) -> bool | None:
        return stated[0]

    return Rerankers(
        scheduler=ModelScheduler(max_concurrency=1),
        telemetry=NOOP_TELEMETRY,
        supports_vision=supports_vision,
    )


def _hosted(
    revision: str, *, model: str = "rerank-3", key: str = "key", base_url: str | None = None
) -> StaticBindings:
    return StaticBindings(revision=revision).with_uses(
        rerank=RerankSettings(
            strategy="voyage_reranker", model=model, api_key=key, base_url=base_url
        )
    )


async def _resolved(rerankers: Rerankers, bindings: Bindings) -> Reranker:
    lease = await rerankers.resolve(bindings)
    assert lease is not None
    lease.release()
    return lease.client


async def test_a_run_resolves_the_reranker_of_the_revision_it_pinned() -> None:
    rerankers = _rerankers()
    source = StaticBindingsSource(_hosted("sha256:one", model="rerank-3"))
    pinned = await pinned_bindings(source, "sha256:one")

    source.publish(_hosted("sha256:two", model="rerank-4"))
    head = source.head()
    assert head is not None
    kept, moved = await _resolved(rerankers, pinned), await _resolved(rerankers, head)

    assert (kept.model, moved.model) == ("rerank-3", "rerank-4")
    # One per revision: the same Run asking again is handed the one it was.
    assert await _resolved(rerankers, pinned) is kept
    # A revision that turns reranking off has none.
    assert await rerankers.resolve(StaticBindings(revision="sha256:three")) is None
    await rerankers.aclose()


async def test_callers_of_one_endpoint_share_a_breaker_whatever_revision_or_key_they_hold() -> None:
    rerankers = _rerankers()

    first = await _resolved(rerankers, _hosted("sha256:one"))
    another_revision = await _resolved(rerankers, _hosted("sha256:two"))
    rotated = await _resolved(rerankers, _hosted("sha256:one", key="rotated"))
    other_model = await _resolved(rerankers, _hosted("sha256:three", model="rerank-4"))
    other_host = await _resolved(
        rerankers, _hosted("sha256:four", base_url="https://rerank.example")
    )

    assert len({id(item) for item in (first, another_revision, rotated)}) == 3
    assert first.func._breaker is another_revision.func._breaker is rotated.func._breaker
    assert other_model.func._breaker is not first.func._breaker
    assert other_host.func._breaker is not first.func._breaker
    await rerankers.aclose()


async def test_a_reranker_that_fails_to_build_is_built_again_by_the_next_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rerankers = _rerankers()
    build = rerank_module.build_rerank_func
    attempts: list[str] = []

    def flaky(*args: object, **kwargs: object) -> object:
        attempts.append("built")
        if len(attempts) == 1:
            raise RuntimeError("build boom")
        return build(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(rerank_module, "build_rerank_func", flaky)
    bindings = _hosted("sha256:one")

    with pytest.raises(RuntimeError, match="build boom"):
        await rerankers.resolve(bindings)
    reranker = await _resolved(rerankers, bindings)

    assert attempts == ["built", "built"]
    assert await _resolved(rerankers, bindings) is reranker
    await rerankers.aclose()


async def test_a_chat_reranker_reads_images_as_far_as_its_models_vision_verdict_allows() -> None:
    verdict: list[bool | None] = [None]
    rerankers = _rerankers(verdict)
    bindings = StaticBindings(revision="sha256:one").with_uses(
        rerank=RerankSettings(strategy="chat_llm_reranker"),
        scorer=ModelSettings(model="scorer", api_key="key"),
    )

    unknown = await _resolved(rerankers, bindings)
    verdict[0] = False
    text_only = await _resolved(rerankers, bindings)

    assert (unknown.consumes_images, text_only.consumes_images) == (True, False)
    assert text_only is not unknown, "a verdict that moved builds the reranker again"
    assert text_only.model == "scorer"
    await rerankers.aclose()


async def test_a_reranker_a_rotation_replaced_is_closed_once_the_retrieval_holding_it_releases_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    funcs: list[AsyncMock] = []

    def build(*_args: object, **_kwargs: object) -> AsyncMock:
        funcs.append(AsyncMock())
        return funcs[-1]

    monkeypatch.setattr(rerank_module, "build_rerank_func", build)
    rerankers = _rerankers()
    held = await rerankers.resolve(_hosted("sha256:one"))
    rotated = await rerankers.resolve(_hosted("sha256:one", key="rotated"))
    assert held is not None and rotated is not None
    rotated.release()
    await asyncio.sleep(0)

    # The retrieval that began on the old key goes on with it, and only then is it closed.
    funcs[0].aclose.assert_not_awaited()
    held.release()
    await asyncio.sleep(0)
    funcs[0].aclose.assert_awaited_once()
    funcs[1].aclose.assert_not_awaited()
    await rerankers.aclose()


async def test_a_revoked_rerank_connection_retires_the_rerankers_the_process_held_for_its_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    funcs: list[AsyncMock] = []

    def build(*_args: object, **_kwargs: object) -> AsyncMock:
        funcs.append(AsyncMock())
        return funcs[-1]

    monkeypatch.setattr(rerank_module, "build_rerank_func", build)
    rerankers = _rerankers()
    revoked, untouched = _hosted("sha256:one"), _hosted("sha256:two")
    held = await rerankers.resolve(revoked)
    other = await rerankers.resolve(untouched)
    assert held is not None and other is not None
    other.release()

    revoked.fail_rerank = ConnectionRevokedError("revoked")
    with pytest.raises(ConnectionRevokedError):
        await rerankers.resolve(revoked)
    await asyncio.sleep(0)

    # The retrieval that holds it goes on with it, and only then is it closed, keys and all.
    funcs[0].aclose.assert_not_awaited()
    held.release()
    await asyncio.sleep(0)
    funcs[0].aclose.assert_awaited_once()
    funcs[1].aclose.assert_not_awaited()
    await rerankers.aclose()
