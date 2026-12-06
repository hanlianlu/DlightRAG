# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A client is named by what it was built from, and a stream holds its client until it is let go."""

import asyncio
import gc
import sys
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any
from unittest.mock import AsyncMock

import pytest

from dlightrag.engine.ai.client_cache import (
    ClientCache,
    ClientCacheClosedError,
    ClientKey,
    HeldStream,
    Leased,
)
from dlightrag.engine.ai.settings import EmbeddingSettings, ModelSettings


class _Client:
    """A client that says when the cache closed it, for a test to wait on rather than poll, and
    that answers a call with text or, asked to stream, with a stream."""

    def __init__(self) -> None:
        self.closed = asyncio.Event()

    async def __call__(self, *, stream: bool = False) -> Any:
        return _tokens() if stream else "text"

    async def aclose(self) -> None:
        self.closed.set()


async def _tokens() -> AsyncIterator[str]:
    yield "a"
    yield "b"


async def closed(client: _Client) -> None:
    """Wait for the cache to close ``client``, which it does from a task of its own once the last
    lease is released."""
    async with asyncio.timeout(5):
        await client.closed.wait()


def _settings(connection: str, key: str, **options: Any) -> ModelSettings:
    return ModelSettings(model="m", connection_id=connection, api_key=key, **options)


def _key(connection: str, key: str = "key", **options: Any) -> ClientKey:
    return ClientKey.of(_settings(connection, key, **options))


async def test_revisions_that_read_the_same_settings_share_their_clients() -> None:
    cache: ClientCache[_Client] = ClientCache()
    built: list[_Client] = []

    def build() -> _Client:
        built.append(_Client())
        return built[-1]

    # Eight revisions over two Connections, each asked for five uses: forty leases, which are
    # more than the cache keeps if each revision and use were a client of its own.
    for revision in range(8):
        for _use in range(5):
            connection = f"connection-{revision % 2}"
            with cache.lease(_key(connection, f"key-{connection}"), build):
                pass
    await asyncio.sleep(0)

    assert len(built) == 2
    assert not any(client.closed.is_set() for client in built)


@pytest.mark.parametrize(
    "changed",
    [
        {"model": "another"},
        {"temperature": 0.5},
        {"timeout": 30.0},
        {"reasoning": "high"},
        {"agentic_reasoning": "max"},
        {"model_kwargs": {"top_p": 0.9}},
        {"agentic_model_kwargs": {"top_p": 0.9}},
        {"base_url": "https://gateway.test/v1"},
        {"connection_id": "connection-2"},
    ],
)
def test_a_client_is_never_shared_across_what_it_reads_on_a_call(changed: dict[str, Any]) -> None:
    """The model, sampling and options a client reads are in its key: a revision that changes one
    is not served the client another revision built for the old value."""
    base = {"model": "m", "connection_id": "connection-1", "api_key": "key"}
    original, other = (ClientKey.of(ModelSettings(**{**base, **c})) for c in ({}, changed))

    assert other != original
    # It is another client, not the same one under another key: a rotation does not replace it.
    assert other.use != original.use


def test_a_key_and_a_gateway_header_are_the_credentials_and_nothing_else_is() -> None:
    original = _key("connection-1", "key-1")

    rotated = _key("connection-1", "key-2")
    reheadered = _key("connection-1", "key-1", request_headers={"x-gateway": "token"})

    assert original.use == rotated.use == reheadered.use
    assert len({original, rotated, reheadered}) == 3
    # An embedding is keyed the same way: by the settings it was built from, and by its key.
    embedding = EmbeddingSettings(model="e", connection_id="connection-1", api_key="key-1")
    rekeyed = embedding.model_copy(update={"api_key": "key-2"})
    assert ClientKey.of(embedding) != ClientKey.of(rekeyed)
    assert ClientKey.of(embedding).use == ClientKey.of(rekeyed).use


def test_an_unstated_agentic_level_follows_reasoning_and_is_not_a_stated_none() -> None:
    unstated = ModelSettings(model="m", reasoning="high")
    stated_none = ModelSettings(model="m", reasoning="high", agentic_reasoning=None)

    assert unstated.model_dump() == stated_none.model_dump()
    assert ClientKey.of(unstated) != ClientKey.of(stated_none)


def test_a_key_reveals_none_of_the_settings_it_names() -> None:
    settings = ModelSettings(
        model="m", api_key="sk-secret", model_kwargs={"extra_body": {"token": "tok-secret"}}
    )

    shown = repr(ClientKey.of(settings))

    assert "secret" not in shown
    assert "extra_body" not in shown


async def test_a_rotated_key_builds_the_next_call_a_client_and_retires_the_old_after_its_holders() -> (
    None
):
    cache: ClientCache[_Client] = ClientCache()
    old, new = _Client(), _Client()
    first = cache.lease(_key("connection-1", "old"), lambda: old)
    second = cache.lease(_key("connection-1", "old"), lambda: pytest.fail("shared"))

    # The Connection is rotated: the next call, on any revision that names it, builds the client.
    with cache.lease(_key("connection-1", "new"), lambda: new) as rotated:
        assert rotated is new
    with cache.lease(_key("connection-1", "new"), lambda: pytest.fail("shared")) as again:
        assert again is new

    # The calls that began on the old key finish on it; the last of them to finish closes it.
    first.release()
    await asyncio.sleep(0)
    assert not old.closed.is_set()
    second.release()
    await closed(old)
    assert not new.closed.is_set()


async def test_a_stream_never_read_and_dropped_releases_its_lease() -> None:
    cache: ClientCache[_Client] = ClientCache()
    client = _Client()
    stream = cache.lease(_key("connection-1"), lambda: client).hold(_tokens())
    cache.retire(lambda _: True)
    await asyncio.sleep(0)
    assert not client.closed.is_set()

    del stream
    gc.collect()

    await closed(client)


async def test_a_stream_closed_before_it_is_read_releases_its_lease() -> None:
    cache: ClientCache[_Client] = ClientCache()
    client = _Client()
    stream = cache.lease(_key("connection-1"), lambda: client).hold(_tokens())
    cache.retire(lambda _: True)

    async with aclosing(stream):
        pass

    await closed(client)


async def test_a_stream_abandoned_part_way_releases_its_lease() -> None:
    cache: ClientCache[_Client] = ClientCache()
    client = _Client()
    stream = cache.lease(_key("connection-1"), lambda: client).hold(_tokens())
    cache.retire(lambda _: True)
    assert await anext(stream) == "a"
    await asyncio.sleep(0)
    assert not client.closed.is_set()

    del stream
    gc.collect()

    await closed(client)


@pytest.mark.parametrize("fails", [False, True])
async def test_a_stream_that_ends_or_fails_releases_its_lease(fails: bool) -> None:
    cache: ClientCache[_Client] = ClientCache()
    client = _Client()

    async def tokens() -> AsyncIterator[str]:
        yield "a"
        if fails:
            raise RuntimeError("the provider dropped the stream")

    stream = cache.lease(_key("connection-1"), lambda: client).hold(tokens())
    cache.retire(lambda _: True)

    if fails:
        with pytest.raises(RuntimeError):
            [token async for token in stream]
    else:
        assert [token async for token in stream] == ["a"]

    await closed(client)


async def test_a_read_cancelled_mid_stream_releases_its_lease() -> None:
    cache: ClientCache[_Client] = ClientCache()
    client = _Client()
    waiting, never = asyncio.Event(), asyncio.Event()

    async def stalled() -> AsyncIterator[str]:
        yield "a"
        waiting.set()
        await never.wait()
        yield "b"

    stream = cache.lease(_key("connection-1"), lambda: client).hold(stalled())
    cache.retire(lambda _: True)

    async def read() -> list[str]:
        return [token async for token in stream]

    reading = asyncio.create_task(read())
    await waiting.wait()
    reading.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reading

    # The stream is still held here, so it is the cancellation that released the lease.
    await closed(client)
    assert isinstance(stream, HeldStream)


async def test_a_call_whose_stream_is_dropped_unread_leaves_its_client_to_be_closed() -> None:
    cache: ClientCache[_Client] = ClientCache()
    client = _Client()
    key = _key("connection-1")
    call = Leased(lambda: cache.lease(key, lambda: client))
    stream = await call(stream=True)
    assert await call() == "text"
    cache.retire(lambda _: True)
    await asyncio.sleep(0)
    assert not client.closed.is_set()

    del stream
    gc.collect()

    await closed(client)


@pytest.fixture
def unraisables(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """What a finalizer raised and Python swallowed: nothing may be here."""
    seen: list[Any] = []
    monkeypatch.setattr(sys, "unraisablehook", seen.append)
    return seen


async def test_a_lease_dropped_on_another_thread_hands_its_close_to_the_loop(
    unraisables: list[Any],
) -> None:
    cache: ClientCache[_Client] = ClientCache()
    client = _Client()
    held = [cache.lease(_key("connection-1"), lambda: client)]
    cache.retire(lambda _: True)

    # The last reference goes in a worker thread, where no loop runs: the lease is collected there.
    await asyncio.to_thread(held.clear)

    await closed(client)
    assert unraisables == []


def test_a_lease_released_after_its_loop_stopped_is_left_for_aclose(
    unraisables: list[Any],
) -> None:
    cache: ClientCache[_Client] = ClientCache()
    client = _Client()
    held: list[Any] = []

    async def lease_and_retire() -> None:
        held.append(cache.lease(_key("connection-1"), lambda: client))
        cache.retire(lambda _: True)

    asyncio.run(lease_and_retire())
    held.clear()  # the lease is collected with no loop running, and its client is not closed

    assert unraisables == []
    assert not client.closed.is_set()
    asyncio.run(cache.aclose())
    assert client.closed.is_set()


async def test_the_cache_is_bounded_and_closes_the_clients_it_lets_go() -> None:
    cache: ClientCache[AsyncMock] = ClientCache(limit=2)
    clients = [AsyncMock() for _ in range(3)]
    keys = [ClientKey.of(ModelSettings(model=f"m{index}", api_key="k")) for index in range(3)]

    for key, client in zip(keys, clients, strict=True):
        with cache.lease(key, lambda client=client: client) as held:
            assert held is client
    await asyncio.sleep(0)

    clients[0].aclose.assert_awaited_once()
    with cache.lease(keys[1], lambda: pytest.fail("cached")) as held:
        assert held is clients[1]
    await cache.aclose()
    clients[1].aclose.assert_awaited_once()
    clients[2].aclose.assert_awaited_once()


async def test_a_client_the_cache_lets_go_of_is_not_closed_under_a_stream_that_uses_it() -> None:
    cache: ClientCache[AsyncMock] = ClientCache(limit=1)
    streaming, other = AsyncMock(), AsyncMock()

    async def tokens() -> AsyncIterator[str]:
        yield "a"
        yield "b"

    lease = cache.lease(ClientKey.of(ModelSettings(model="m0")), lambda: streaming)
    stream = lease.hold(tokens())
    assert await anext(stream) == "a"
    # Another use evicts the streaming client, which has a reader mid-stream.
    cache.lease(ClientKey.of(ModelSettings(model="m1")), lambda: other).release()
    await asyncio.sleep(0)
    streaming.aclose.assert_not_awaited()

    assert [token async for token in stream] == ["b"]
    await asyncio.sleep(0)
    streaming.aclose.assert_awaited_once()
    other.aclose.assert_not_awaited()


async def test_a_rotation_retires_the_old_key_s_client_once_its_last_lease_is_released() -> None:
    cache: ClientCache[AsyncMock] = ClientCache()
    old, new, elsewhere = AsyncMock(), AsyncMock(), AsyncMock()
    old_key = ClientKey.of(ModelSettings(model="m", api_key="old"))
    new_key = ClientKey.of(ModelSettings(model="m", api_key="new"))

    in_flight = cache.lease(old_key, lambda: old)
    cache.lease(
        ClientKey.of(ModelSettings(model="other", api_key="x")), lambda: elsewhere
    ).release()
    cache.lease(new_key, lambda: new).release()
    await asyncio.sleep(0)

    # The call that began on the old key finishes on it; nothing new can start on it.
    old.aclose.assert_not_awaited()
    in_flight.release()
    in_flight.release()
    await asyncio.sleep(0)
    old.aclose.assert_awaited_once()
    new.aclose.assert_not_awaited()
    elsewhere.aclose.assert_not_awaited()


async def test_a_closed_cache_builds_no_client() -> None:
    cache: ClientCache[AsyncMock] = ClientCache()
    await cache.aclose()

    with pytest.raises(ClientCacheClosedError):
        cache.lease(ClientKey.of(ModelSettings(model="m")), AsyncMock)
