# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Ordered provider failover for public Web search and URL extraction."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace

from dlightrag.engine.ai.bindings import (
    BrowserStep,
    ConnectionRevokedError,
    WebAccount,
    WebPosition,
    WebStep,
)
from dlightrag.engine.ai.client_cache import ClientCache, Lease, keyed_digest
from dlightrag.engine.dependencies import TransientDependencyError
from dlightrag.engine.public_http import public_network_admission
from dlightrag.engine.web_sources.contracts import (
    WebExtractResult,
    WebSearchRequest,
    WebSearchResult,
    WebSourceUnavailable,
)
from dlightrag.engine.web_sources.providers import WEB_PROVIDERS
from dlightrag.engine.web_sources.rotation import KeyedWebSourceAdapter, RotatingWebSource

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class WebAccountKey:
    """One account as the process remembers it: the adapter that calls it, its Connection, the tag
    of its first key, and a keyed digest of the whole pool (a key added behind the first keeps the
    tag, and is still a new pool). Never a key."""

    adapter: str
    connection_id: str
    key_tag: str
    pool: str

    @property
    def use(self) -> tuple[str, str]:
        """What a rotation replaces within: the account's source with the keys it had."""
        return (self.adapter, self.connection_id)

    @classmethod
    def of(cls, adapter: str, account: WebAccount) -> WebAccountKey:
        return cls(adapter, account.connection_id, account.key_tag, keyed_digest(account.keys))


@dataclass(frozen=True, slots=True)
class _Passed:
    """A position the walk passed over: where it stands in the chain, and why."""

    index: int
    failure: WebSourceUnavailable


@dataclass(frozen=True, slots=True)
class _Cooling:
    """A position whose keys are all cooling: its place, when its first key recovers, its source."""

    index: int
    until: float
    provider: RotatingWebSource


class WebSourceService:
    """Run independent, explicitly ordered Search and Extract chains, a position at a time.

    A chain is the list of positions a Model Bindings revision names, and a call walks the one its
    caller holds: the first provider that answers supplies the whole result, so the fallback is
    availability, never a blend of two rankings. A position opens its Connection when the walk
    reaches it, and one that cannot (revoked, or keys the ring cannot open) is unavailable like a
    cooling one: the walk goes on, and the result names the positions it passed over before the
    one that answered.

    One service serves the process, so what a provider's keys refused is remembered for every
    revision that names the same account: a key that is out of credit cools once, and a rotated
    key, which has a new tag, starts fresh. A provider whose keys are all cooling is left alone, and
    the chain reports it as cooling, which keeps one that has run out of credit from being asked on
    every single call.
    """

    def __init__(
        self,
        *,
        build: Mapping[str, Callable[[str], KeyedWebSourceAdapter]] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._build = (
            build
            if build is not None
            else {name: provider.build for name, provider in WEB_PROVIDERS.items()}
        )
        self._clock = clock or time.monotonic
        #: One source per account; its credential pools hold the cooling.
        self._accounts: ClientCache[RotatingWebSource, WebAccountKey] = ClientCache()

    async def search(
        self, positions: Sequence[WebPosition], request: WebSearchRequest
    ) -> WebSearchResult:
        return await self._walk(
            operation="search",
            positions=positions,
            attempt=lambda provider: provider.search(request),
        )

    async def extract(self, positions: Sequence[WebStep], url: str) -> WebExtractResult:
        """Extract ``url`` with the hosted ``positions``, in order.

        A chain that places the Agent Browser between hosted providers asks each run of
        them separately, so the browser sits where the order puts it. A browser step that reaches
        here is one the Run cannot take, and is passed over as unavailable.
        """
        return await self._walk(
            operation="extract",
            positions=positions,
            attempt=lambda provider: provider.extract(url),
        )

    async def _walk[R: (WebSearchResult, WebExtractResult)](
        self,
        *,
        operation: str,
        positions: Sequence[WebStep],
        attempt: Callable[[RotatingWebSource], Awaitable[R]],
    ) -> R:
        """Ask each position's provider in the chain's order and hand back the first answer.

        A position is opened when the walk reaches it, so the ones behind the position that answers
        are never opened. Every position the walk fails to get an answer from is logged once, here,
        with the provider, the operation, the reason and the status it answered with (one
        credential's finer line is the rotation's own): that line is what a dashboard counts and
        what an operator reads when search goes quiet. When every position that could be opened is
        cooling, the one that recovers first is asked anyway, and the chain's order settles a tie:
        that probe is how a top-up or a lifted rate limit is noticed without waiting for a timer
        nobody reads.
        """
        passed: list[_Passed] = []
        cooling: list[_Cooling] = []
        leases: list[Lease[RotatingWebSource]] = []
        asked = False
        try:
            for index, position in enumerate(positions):
                provider = self._open(operation, index, position, leases, passed)
                if provider is None:
                    continue
                until = provider.available_at(operation)
                if until > self._clock():
                    cooling.append(_Cooling(index, until, provider))
                    passed.append(
                        _Passed(index, WebSourceUnavailable(provider.name, operation, "cooling"))
                    )
                    continue
                asked = True
                result = await self._ask(operation, index, provider, attempt, passed)
                if result is not None:
                    return replace(result, degradation=_degradation(passed, index, provider.name))
            if cooling and not asked:
                # Everything that could be opened is out, so exactly one probe goes out. Without it
                # the chain would stay dark until a timer nobody reads expired, and a provider that
                # came back a second after a burst would still be skipped.
                probe = min(cooling, key=lambda item: item.until)
                passed = [item for item in passed if item.index != probe.index]
                result = await self._ask(operation, probe.index, probe.provider, attempt, passed)
                if result is not None:
                    return replace(
                        result, degradation=_degradation(passed, probe.index, probe.provider.name)
                    )
            raise _exhausted(operation, passed)
        finally:
            # The sources were on loan for the walk: a rotation or an eviction meanwhile closes
            # one only now.
            for lease in leases:
                lease.release()

    def _open(
        self,
        operation: str,
        index: int,
        position: WebStep,
        leases: list[Lease[RotatingWebSource]],
        passed: list[_Passed],
    ) -> RotatingWebSource | None:
        """The provider of ``position``, opened now and on loan, or ``None`` where it cannot be:
        a browser step (the Run has none), a Connection that was revoked, or keys the ring cannot
        open. A revoked Connection has no call coming that would replace its source, so the one the
        process holds for it is retired here, keys and all."""
        if isinstance(position, BrowserStep):
            reason = "unavailable"
        else:
            try:
                account = position.account()
            except ConnectionRevokedError:
                account_use = (position.adapter, position.connection_id)
                self._accounts.retire(lambda key: key.use == account_use)
                reason = "revoked"
            except TransientDependencyError:
                reason = "unreadable"
            else:
                lease = self._accounts.lease(
                    WebAccountKey.of(position.adapter, account),
                    lambda: RotatingWebSource(
                        name=position.adapter,
                        secrets=account.keys,
                        build=self._build[position.adapter],
                        clock=self._clock,
                    ),
                )
                leases.append(lease)
                return lease.client
        passed.append(_Passed(index, WebSourceUnavailable(position.adapter, operation, reason)))
        logger.warning(
            "Web %s position unavailable",
            operation,
            extra={"provider": position.adapter, "operation": operation, "reason": reason},
        )
        return None

    async def _ask[R: (WebSearchResult, WebExtractResult)](
        self,
        operation: str,
        index: int,
        provider: RotatingWebSource,
        attempt: Callable[[RotatingWebSource], Awaitable[R]],
        passed: list[_Passed],
    ) -> R | None:
        """The provider's answer, or ``None`` after recording and logging why it gave none."""
        try:
            async with public_network_admission():
                return await attempt(provider)
        except asyncio.CancelledError:
            raise
        except WebSourceUnavailable as exc:
            passed.append(_Passed(index, exc))
            logger.warning(
                "Web %s provider unavailable",
                operation,
                extra={
                    "provider": exc.provider,
                    "operation": operation,
                    "reason": exc.reason,
                    "status": exc.status,
                },
            )
        except Exception as exc:
            passed.append(_Passed(index, WebSourceUnavailable(provider.name, operation, "error")))
            logger.warning(
                "Web %s provider failed",
                operation,
                exc_info=exc,
                extra={"provider": provider.name, "operation": operation, "reason": "error"},
            )
        return None

    async def aclose(self) -> None:
        await self._accounts.aclose()


class WebChains:
    """The Web chains of one Model Bindings revision, for a caller that holds it: its Search chain,
    and the hosted positions of its Extract chain that a step of that chain names."""

    def __init__(self, service: WebSourceService, search: tuple[WebPosition, ...]) -> None:
        self._service = service
        self._search = search

    @property
    def search_enabled(self) -> bool:
        return bool(self._search)

    async def search(self, request: WebSearchRequest) -> WebSearchResult:
        return await self._service.search(self._search, request)

    async def extract(self, url: str, *, positions: tuple[WebStep, ...]) -> WebExtractResult:
        return await self._service.extract(positions, url)


def _degradation(passed: list[_Passed], answered: int, provider: str) -> str | None:
    """What the walk passed over before the position that answered, which is all a reader can use:
    a position behind it was never reached."""
    before = sorted((item for item in passed if item.index < answered), key=lambda item: item.index)
    if not before:
        return None
    failed = ", ".join(f"{item.failure.provider} ({item.failure.reason})" for item in before)
    return f"Provider fallback: {failed}; used {provider}."


def _exhausted(operation: str, passed: list[_Passed]) -> WebSourceUnavailable:
    if not passed:
        return WebSourceUnavailable("none", operation, "not_configured")
    ordered = sorted(passed, key=lambda item: item.index)
    reason = ",".join(f"{item.failure.provider}:{item.failure.reason}" for item in ordered)
    return WebSourceUnavailable("all", operation, reason)


__all__ = ["WebAccountKey", "WebChains", "WebSourceService"]
