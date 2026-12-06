# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Clients keyed by the settings they were built from and the credentials they hold.

A client reads every setting it was built from on each call and holds its key from construction,
so it is named by a digest of those settings and a digest of the credentials. Every Model Bindings
revision that names the same endpoint, model and options on the same Connection therefore shares
one client, and a revision that changes any of them gets a client of its own. A rotated key is a
new entry that the next call builds, while the old one is retired. A client is lent to a call or a
stream as a lease and is never closed while one is out: what the cache lets go of, by age,
rotation or revocation, it closes once its last lease is released (ADR 0127).
"""

import asyncio
import contextlib
import hashlib
import hmac
import json
import logging
import secrets
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Hashable, Iterable
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Protocol, Self

from dlightrag.engine.ai.settings import EmbeddingSettings, ModelSettings

logger = logging.getLogger(__name__)

#: Clients one cache keeps: a few uses of the head and of the revisions Runs still hold.
DEFAULT_CLIENT_LIMIT = 32

# Digests are comparable inside one process only, so a digest read out of a heap dump or a log
# line does not let anyone test guesses of a key.
_PROCESS_SECRET = secrets.token_bytes(32)


class _Closeable(Protocol):
    async def aclose(self) -> None: ...


def keyed_digest(parts: Iterable[str]) -> str:
    """What changes when any of ``parts`` does, and reveals none of them."""
    return hmac.new(_PROCESS_SECRET, "\0".join(parts).encode(), hashlib.sha256).hexdigest()


def credential_digest(settings: ModelSettings | EmbeddingSettings) -> str:
    """What changes when the key or a gateway header does, and reveals neither."""
    headers = settings.request_headers if isinstance(settings, ModelSettings) else {}
    return keyed_digest(
        [settings.api_key or "", *(f"{name}={value}" for name, value in sorted(headers.items()))]
    )


@dataclass(frozen=True, slots=True)
class ClientKey:
    """One client: a digest of every setting it was built from but its credentials, and a digest
    of the credentials. Both are keyed, so neither reveals a key, a gateway header or a provider
    option that carries one.

    The revision a call is pinned to is no part of it: a revision is only where the settings were
    read from, and two that read the same settings share the client built from them. What a
    client reads on each call (model, sampling, options) is among the settings, so a revision
    that changes one is a client of its own and never borrows another's.
    """

    shape: str
    credentials: str

    @property
    def use(self) -> str:
        """What a rotation replaces within: the same settings under other credentials."""
        return self.shape

    @classmethod
    def of(cls, settings: ModelSettings | EmbeddingSettings) -> ClientKey:
        built_for = settings.model_dump(exclude={"api_key", "request_headers"})
        if isinstance(settings, ModelSettings):
            # A dump cannot tell an agentic level left unstated, which follows ``reasoning``,
            # from one stated as none.
            built_for["effective_agentic_reasoning"] = settings.effective_agentic_reasoning
        body = json.dumps(built_for, sort_keys=True, default=repr)
        return cls(keyed_digest([type(settings).__name__, body]), credential_digest(settings))


class _Keyed(Hashable, Protocol):
    @property
    def use(self) -> Hashable:
        """What a rotation replaces within: a client built for another credential of the same
        use is retired when this one is built."""
        ...


class ClientCacheClosedError(RuntimeError):
    """A client was asked of a cache that was closed: building one now would leave it unclosed."""


@dataclass(eq=False, slots=True)
class _Entry[C: _Closeable]:
    client: C
    leases: int = 0
    retiring: bool = False
    closed: bool = False


class Lease[C: _Closeable]:
    """A client on loan to one call or stream: the cache does not close it until this is released,
    which is idempotent. Used as a context manager, or released explicitly; one dropped unreleased
    is released when it is collected, so a lease nobody holds cannot keep a client open."""

    __slots__ = ("_cache", "_entry", "_held", "client")

    def __init__(self, cache: ClientCache[C, Any], entry: _Entry[C]) -> None:
        self._cache, self._entry, self._held = cache, entry, True
        self.client = entry.client
        entry.leases += 1

    def release(self) -> None:
        if self._held:
            self._held = False
            self._cache._released(self._entry)  # pyright: ignore[reportPrivateUsage]

    def __del__(self) -> None:
        # A finalizer must not raise, and at interpreter shutdown even a log line may fail.
        with contextlib.suppress(Exception):
            self.release()

    def __enter__(self) -> C:
        return self.client

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()

    def hold[T](self, stream: AsyncIterator[T]) -> HeldStream[T]:
        """``stream`` as it is read, holding this lease until it ends, fails, is cancelled, is
        closed or is dropped, whether or not anything ever read it."""
        return HeldStream(stream, self)


class HeldStream[T]:
    """A stream on a client's lease. The lease is released with the stream, not with its first
    read, so a stream that is never started, or is abandoned part way, cannot keep the client
    open: a read that ends, fails or is cancelled releases it, ``aclose`` releases it whatever
    the state, and a stream dropped unclosed lets its lease go with it."""

    __slots__ = ("_lease", "_stream")

    def __init__(self, stream: AsyncIterator[T], lease: Lease[Any]) -> None:
        self._stream, self._lease = stream, lease

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> T:
        try:
            return await anext(self._stream)
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        """Close the stream, and release the lease even where closing it fails."""
        try:
            if (close := getattr(self._stream, "aclose", None)) is not None:
                await close()
        finally:
            self._lease.release()


class ClientCache[C: _Closeable, K: _Keyed = ClientKey]:
    """A bounded, least-recently-used set of clients, lent out as leases.

    The bound is generous next to the distinct settings one deployment holds at once, since
    revisions that agree on them share a client, so a client is evicted only after many other uses
    have gone by. An evicted client, and one a rotation replaced, is retired: it takes no new lease,
    and is closed once the ones it has are released.
    """

    def __init__(self, *, limit: int = DEFAULT_CLIENT_LIMIT) -> None:
        self._limit = limit
        self._clients: OrderedDict[K, _Entry[C]] = OrderedDict()
        self._retired: set[_Entry[C]] = set()
        self._closing: set[asyncio.Task[None]] = set()
        self._closed = False
        # The loop the cache's clients are closed on: the one that first leased from it.
        self._loop: asyncio.AbstractEventLoop | None = None

    def lease(self, key: K, build: Callable[[], C]) -> Lease[C]:
        """The client for ``key``, built if the cache has none, on loan until released."""
        if self._closed:
            raise ClientCacheClosedError("the client cache is closed")
        if self._loop is None or self._loop.is_closed():
            with contextlib.suppress(RuntimeError):
                self._loop = asyncio.get_running_loop()
        entry = self._clients.get(key)
        if entry is not None:
            self._clients.move_to_end(key)
            return Lease(self, entry)
        entry = self._clients[key] = _Entry(build())
        # A rotated key is a new entry, and the old key's client has no more callers coming.
        for stale in [other for other in self._clients if other.use == key.use and other != key]:
            self._retire(self._clients.pop(stale))
        while len(self._clients) > self._limit:
            self._retire(self._clients.popitem(last=False)[1])
        return Lease(self, entry)

    def retire(self, matches: Callable[[K], bool]) -> None:
        """Retire every client whose key ``matches``, as a rotation does: a Connection that was
        revoked has no call coming that would replace its client, so the one it holds, and the
        keys in it, are let go here."""
        for key in [key for key in self._clients if matches(key)]:
            self._retire(self._clients.pop(key))

    def _retire(self, entry: _Entry[C]) -> None:
        entry.retiring = True
        self._retired.add(entry)
        if entry.leases == 0:
            self._close_soon(entry)

    def _released(self, entry: _Entry[C]) -> None:
        entry.leases -= 1
        if entry.retiring and entry.leases == 0 and not entry.closed:
            self._close_soon(entry)

    def _close_soon(self, entry: _Entry[C]) -> None:
        """Close a retired client from a task of the cache's loop. A release can come where that
        loop is not the one running (a finalizer on a worker thread, after the loop stopped, at
        shutdown): from another thread the close is handed to the loop, and where there is no
        loop to hand it to the client stays retired, for ``aclose`` to close. Never raises: it
        runs in finalizers."""
        try:
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            home = self._loop
            if running is not None and (home is None or home.is_closed() or running is home):
                self._close_now(entry)
            elif home is not None and home.is_running():
                home.call_soon_threadsafe(self._close_now, entry)
        except Exception:
            logger.warning("Failed to schedule the close of a client", exc_info=True)

    def _close_now(self, entry: _Entry[C]) -> None:
        if not entry.closed:
            task = asyncio.create_task(_close(entry.client), name="client-retire")
            # Closed only once the close is scheduled, so a close that could not be is not lost.
            entry.closed = True
            self._retired.discard(entry)
            self._closing.add(task)
            task.add_done_callback(self._closing.discard)

    async def aclose(self) -> None:
        """Close every client, leased or not, and the ones already being retired; a cancellation
        is raised once all of them have been given the chance. The cache builds no more."""
        self._closed = True
        entries = [*self._clients.values(), *(e for e in self._retired if not e.closed)]
        self._clients.clear()
        self._retired.clear()
        cancellation: asyncio.CancelledError | None = None
        for entry in entries:
            entry.closed = True
            try:
                await _close(entry.client)
            except asyncio.CancelledError as exc:
                cancellation = cancellation or exc
        if self._closing:
            await asyncio.gather(*self._closing, return_exceptions=True)
        if cancellation is not None:
            raise cancellation


class Leased[C: _Closeable]:
    """A model a holder keeps across calls without keeping its client: every call leases the client
    for the key the revision resolves at that moment, and holds the lease until the call returns or
    its stream ends. So a rotated key reaches the next call, a revoked Connection fails it, and a
    client the cache lets go of is not closed under a call that still uses it."""

    def __init__(self, lease: Callable[[], Lease[C]]) -> None:
        self._lease = lease

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        lease = self._lease()
        try:
            result = await lease.client(*args, **kwargs)  # type: ignore[operator]
        except BaseException:
            lease.release()
            raise
        if hasattr(result, "__aiter__"):
            return lease.hold(result)
        lease.release()
        return result


async def _close(client: _Closeable) -> None:
    try:
        await client.aclose()
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.warning("Failed to close a client", exc_info=True)


__all__ = [
    "DEFAULT_CLIENT_LIMIT",
    "ClientCache",
    "ClientCacheClosedError",
    "ClientKey",
    "HeldStream",
    "Lease",
    "Leased",
    "credential_digest",
    "keyed_digest",
]
