# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What the pool sends for a headed lease, and what it refuses to send one for.

The launch options are the whole of the mechanism: the same member launches a headed
Chromium from the same image, so what a lease asks for over the wire is what a test reads.
"""

from __future__ import annotations

import pytest

from dlightrag.adapters.agent_browser.pool import PooledBrowserProvider
from dlightrag.engine.agent.run.agent_browser.contracts import (
    AgentBrowserError,
    BrowserHolder,
)
from tests.support.agent_browser import FakeLeases, launch_recorder

HOLDER = BrowserHolder("owner", "11111111-1111-1111-1111-111111111111", "worker-1", 1)
OTHER = BrowserHolder("owner", "22222222-2222-2222-2222-222222222222", "worker-2", 1)
EGRESS = "http://egress:3128"


def pool(
    leases: FakeLeases, *endpoints: str, headed: tuple[str, ...] = ()
) -> PooledBrowserProvider:
    return PooledBrowserProvider(
        endpoints=endpoints,
        headed_endpoints=headed,
        egress_proxy=EGRESS,
        chromium_sandbox=True,
        connect_timeout_seconds=1.0,
        leases=leases,
    )


@pytest.mark.parametrize(
    ("headed_option", "headless"),
    [pytest.param(False, True, id="headless"), pytest.param(True, False, id="headed")],
)
async def test_a_lease_asks_for_a_display_only_when_it_wants_one(
    headed_option: bool, headless: bool
) -> None:
    leases = FakeLeases()
    async with launch_recorder() as plain, launch_recorder() as displayed:
        provider = pool(leases, plain.endpoint, displayed.endpoint, headed=(displayed.endpoint,))
        try:
            with pytest.raises(AgentBrowserError):
                await provider.lease(HOLDER, wait_seconds=0, headed=headed_option)
        finally:
            await provider.aclose()

    # The lease reached the member of its own kind, and the other was not asked at all.
    asked, left_alone = (displayed, plain) if headed_option else (plain, displayed)
    assert asked.launches == [
        {"headless": headless, "chromiumSandbox": True, "proxy": {"server": EGRESS}}
    ]
    assert left_alone.launches == []


async def test_a_headed_lease_claims_only_a_headed_member() -> None:
    leases = FakeLeases()
    provider = pool(leases, "ws://plain/", "ws://displayed/", headed=("ws://displayed/",))
    provider._connect = _refuse  # pyright: ignore[reportAttributeAccessIssue]
    try:
        with pytest.raises(AgentBrowserError):
            await provider.lease(HOLDER, wait_seconds=0, headed=True)
    finally:
        await provider.aclose()

    # A headless member is never asked to run with a display, and never claimed for one.
    assert leases.claimed == ["ws://displayed/"]


class _OnlyFree(FakeLeases):
    """A lease store in which only ``free`` members are free, recording what each claim asked for."""

    def __init__(self, *free: str) -> None:
        super().__init__()
        self.free = set(free)
        self.asked: list[tuple[str, ...]] = []

    async def claim(self, holder, endpoints, exclude=()):  # type: ignore[no-untyped-def]
        self.asked.append(tuple(endpoints))
        return await super().claim(holder, [e for e in endpoints if e in self.free], exclude)


async def test_a_headless_lease_never_takes_the_headed_member_however_busy_the_others_are() -> None:
    # Every headless member is held; the headed one is free, and is kept for a display.
    leases = _OnlyFree("ws://displayed/")
    provider = pool(leases, "ws://plain/", "ws://displayed/", headed=("ws://displayed/",))
    provider._connect = _refuse  # pyright: ignore[reportAttributeAccessIssue]
    try:
        with pytest.raises(AgentBrowserError) as refused:
            await provider.lease(HOLDER, wait_seconds=0)
        assert refused.value.reason == "busy"
        # The one that is free is the one the headed lease would be given.
        with pytest.raises(AgentBrowserError):
            await provider.lease(OTHER, wait_seconds=0, headed=True)
    finally:
        await provider.aclose()

    assert leases.asked == [("ws://plain/",), ("ws://displayed/",)]
    assert leases.claimed == ["ws://displayed/"]


async def test_a_pool_of_headed_members_alone_serves_no_headless_lease() -> None:
    leases = FakeLeases()
    provider = pool(leases, "ws://displayed/", headed=("ws://displayed/",))
    try:
        with pytest.raises(AgentBrowserError) as refused:
            await provider.lease(HOLDER, wait_seconds=0)
        assert refused.value.reason == "not_configured"
    finally:
        await provider.aclose()

    assert leases.claimed == []


async def test_a_deployment_with_no_headed_member_refuses_a_headed_lease() -> None:
    leases = FakeLeases()
    provider = pool(leases, "ws://pool-1/")
    try:
        with pytest.raises(AgentBrowserError) as refused:
            await provider.lease(HOLDER, wait_seconds=0, headed=True)
        assert refused.value.reason == "not_configured"
        # Nothing was claimed, and nothing was asked of a member.
        assert leases.claimed == []
    finally:
        await provider.aclose()


async def test_a_run_that_asks_for_the_display_twice_leases_it_twice() -> None:
    leases = FakeLeases()
    provider = pool(leases, "ws://plain/", "ws://displayed/", headed=("ws://displayed/",))
    provider._connect = _refuse  # pyright: ignore[reportAttributeAccessIssue]
    try:
        for _ in range(2):
            with pytest.raises(AgentBrowserError):
                await provider.lease(HOLDER, wait_seconds=0, headed=True)
    finally:
        await provider.aclose()

    # No Run has a headed lease to spend: each lease is the Run's own browser, and the pool
    # keeps no record of what it leased before.
    assert leases.claimed == ["ws://displayed/", "ws://displayed/"]


async def _refuse(endpoint: str, *, headed: bool) -> None:
    """A connect that fails, as a member that cannot honor the launch does."""
    raise ConnectionError(f"no browser at {endpoint}")
