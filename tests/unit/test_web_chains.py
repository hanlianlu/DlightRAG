# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Run walks the Web chains of the revision it pinned, and what an account refused is the process's."""

import asyncio
from collections.abc import Callable

import pytest

from dlightrag.engine.ai.bindings import BrowserStep, ConnectionRevokedError
from dlightrag.engine.credential_rotation import DEFAULT_COOLDOWN_SECONDS
from dlightrag.engine.dependencies import TransientDependencyError
from dlightrag.engine.web_sources.contracts import (
    WebExtractResult,
    WebSearchHit,
    WebSearchRequest,
    WebSearchResult,
    WebSourceUnavailable,
)
from dlightrag.engine.web_sources.service import WebSourceService
from tests.support.model_connections import StaticPosition

_REQUEST = WebSearchRequest("q")


class _Adapter:
    """One key's adapter: it answers for its name, or says it is out of credit."""

    def __init__(self, name: str, *, out_of_credit: bool = False) -> None:
        self.name = name
        self.out_of_credit = out_of_credit
        self.calls = 0
        self.closed = False

    async def search(self, request: WebSearchRequest) -> WebSearchResult:
        self.calls += 1
        if self.out_of_credit:
            raise WebSourceUnavailable(self.name, "search", "payment_required", status=402)
        hit = WebSearchHit(f"https://{self.name}.example", "T", "text", acquisition="exa_search")
        return WebSearchResult((hit,), provider=self.name)

    async def extract(self, url: str) -> WebExtractResult:
        self.calls += 1
        if self.out_of_credit:
            raise WebSourceUnavailable(self.name, "extract", "payment_required", status=402)
        return WebExtractResult(url, "text", provider=self.name, acquisition="exa_extract")

    async def aclose(self) -> None:
        self.closed = True


def _service(
    adapters: dict[str, _Adapter], *, clock: Callable[[], float] | None = None
) -> tuple[WebSourceService, list[str]]:
    """A service whose accounts are these adapters: ``name:key`` answers for one key, ``name``
    for any other. The keys it was asked to build are the second result."""
    built: list[str] = []

    def build(name: str) -> Callable[[str], _Adapter]:
        def factory(key: str) -> _Adapter:
            built.append(f"{name}:{key}")
            return adapters.get(f"{name}:{key}") or adapters[name]

        return factory

    names = {label.split(":")[0] for label in adapters}
    return WebSourceService(build={name: build(name) for name in names}, clock=clock), built


async def test_a_revoked_position_is_skipped_and_the_step_says_so() -> None:
    service, built = _service({"exa": _Adapter("exa"), "tavily": _Adapter("tavily")})
    chain = (
        StaticPosition("exa", fail_with=ConnectionRevokedError("revoked")),
        StaticPosition("tavily"),
    )

    result = await service.search(chain, _REQUEST)

    assert result.provider == "tavily"
    assert result.degradation == "Provider fallback: exa (revoked); used tavily."
    assert built == ["tavily:key"], "a revoked account is never built, let alone called"


async def test_a_chain_with_no_position_left_fails_the_call_and_not_the_run() -> None:
    service, _built = _service({"exa": _Adapter("exa"), "tavily": _Adapter("tavily")})
    chain = (
        StaticPosition("exa", fail_with=ConnectionRevokedError("revoked")),
        StaticPosition("tavily", fail_with=TransientDependencyError("providers", "ring")),
    )

    with pytest.raises(WebSourceUnavailable) as refused:
        await service.search(chain, _REQUEST)

    assert "exa:revoked,tavily:unreadable" in str(refused.value)


async def test_cooling_is_shared_by_every_revision_and_a_rotation_starts_fresh() -> None:
    spent, fresh, extra = _Adapter("exa", out_of_credit=True), _Adapter("exa"), _Adapter("exa")
    service, _built = _service(
        {"exa:old": spent, "exa:new": fresh, "exa:extra": extra, "tavily": _Adapter("tavily")},
        clock=lambda: 100.0,
    )

    def revision(*keys: str) -> tuple[StaticPosition, ...]:
        return (StaticPosition("exa", keys, connection_id="account"), StaticPosition("tavily"))

    first = await service.search(revision("old"), _REQUEST)
    # Another revision names the same account with the same key: it is the same account.
    second = await service.search(revision("old"), _REQUEST)

    assert first.degradation == "Provider fallback: exa (exhausted); used tavily."
    assert second.degradation == "Provider fallback: exa (cooling); used tavily."
    assert spent.calls == 1, "the account cooled once, whichever revision asked"

    # The administrator rotated the key: a new tag, and a fresh account that is asked at once.
    rotated = await service.search(revision("new"), _REQUEST)
    assert (rotated.provider, rotated.degradation) == ("exa", None)

    # A key added behind the first one keeps the tag and is a new pool all the same.
    spent.out_of_credit = False
    widened = await service.search(revision("old", "extra"), _REQUEST)
    assert (widened.provider, widened.degradation) == ("exa", None)
    assert spent.calls == 2


async def test_the_accounts_a_service_built_are_closed_with_it() -> None:
    exa = _Adapter("exa")
    service, _built = _service({"exa": exa})
    await service.search((StaticPosition("exa"),), _REQUEST)

    await service.aclose()

    assert exa.closed is True


async def test_a_source_a_rotation_replaced_is_closed_once_the_walk_using_it_has_ended() -> None:
    old, new = _Adapter("exa:old"), _Adapter("exa:new")
    service, _built = _service({"exa:old": old, "exa:new": new})
    position = StaticPosition("exa", keys=("old",))
    answer, gate = old.search, asyncio.Event()

    async def held_open(request: WebSearchRequest) -> WebSearchResult:
        await gate.wait()
        return await answer(request)

    old.search = held_open  # type: ignore[method-assign]
    in_flight = asyncio.create_task(service.search((position,), _REQUEST))
    await asyncio.sleep(0)
    position.keys = ("new",)

    await service.search((position,), _REQUEST)
    await asyncio.sleep(0)
    # The walk that began on the old key finishes on it, and only then is that source closed.
    assert not old.closed
    gate.set()
    await in_flight
    await asyncio.sleep(0)
    assert old.closed and not new.closed
    await service.aclose()


async def test_the_walk_opens_a_position_only_when_it_reaches_it_and_names_what_it_passed_over() -> (
    None
):
    service, built = _service({"exa": _Adapter("exa"), "tavily": _Adapter("tavily")})
    revoked = StaticPosition("tavily", fail_with=ConnectionRevokedError("revoked"))

    answered_first = await service.search((StaticPosition("exa"), revoked), _REQUEST)

    # The position behind the one that answered is never opened, and so is never mentioned.
    assert (answered_first.provider, answered_first.degradation) == ("exa", None)
    assert revoked.opened == 0 and built == ["exa:key"]

    behind = StaticPosition("exa", fail_with=ConnectionRevokedError("revoked"))
    answered_second = await service.search((behind, StaticPosition("tavily")), _REQUEST)

    assert answered_second.degradation == "Provider fallback: exa (revoked); used tavily."
    assert behind.opened == 1


async def test_a_probe_names_only_the_cooling_positions_before_the_one_that_answered() -> None:
    exa, tavily = StaticPosition("exa"), StaticPosition("tavily")

    async def both_cooling(*, exa_recovers: bool = True) -> WebSourceService:
        """Exa cooled first and tavily thirty seconds later, so exa recovers first."""
        now = [100.0]
        adapters = {"exa": _Adapter("exa", out_of_credit=True), "tavily": _Adapter("tavily")}
        service, _built = _service(adapters, clock=lambda: now[0])
        with pytest.raises(WebSourceUnavailable):
            await service.search((exa,), _REQUEST)
        now[0] += 30.0
        adapters["tavily"].out_of_credit = True
        with pytest.raises(WebSourceUnavailable):
            await service.search((tavily,), _REQUEST)
        now[0] += 1.0
        assert DEFAULT_COOLDOWN_SECONDS > 31.0
        adapters["exa"].out_of_credit = not exa_recovers
        adapters["tavily"].out_of_credit = False
        return service

    # Exa recovers first and is asked whichever place it holds, and the note names only the
    # cooling position that stood before it.
    behind = await (await both_cooling()).search((tavily, exa), _REQUEST)
    assert (behind.provider, behind.degradation) == (
        "exa",
        "Provider fallback: tavily (cooling); used exa.",
    )
    ahead = await (await both_cooling()).search((exa, tavily), _REQUEST)
    assert (ahead.provider, ahead.degradation) == ("exa", None)
    # A probe that fails ends the call, and names the probe once beside the position it left alone.
    with pytest.raises(WebSourceUnavailable) as refused:
        await (await both_cooling(exa_recovers=False)).search((exa, tavily), _REQUEST)
    assert refused.value.reason == "exa:exhausted,tavily:cooling"


async def test_a_revoked_connection_retires_the_source_the_process_held_for_it() -> None:
    old = _Adapter("exa:old")
    service, _built = _service({"exa:old": old, "tavily": _Adapter("tavily")})
    account = StaticPosition("exa", keys=("old",))
    await service.search((account,), _REQUEST)
    assert not old.closed

    account.fail_with = ConnectionRevokedError("revoked")
    answered = await service.search((account, StaticPosition("tavily")), _REQUEST)
    await asyncio.sleep(0.01)

    assert answered.degradation == "Provider fallback: exa (revoked); used tavily."
    assert old.closed, "a revoked account's source, and the keys in it, are let go with it"


async def test_a_connection_the_ring_cannot_open_keeps_the_source_for_when_it_is_back() -> None:
    kept = _Adapter("exa:kept")
    service, _built = _service({"exa:kept": kept, "tavily": _Adapter("tavily")})
    account = StaticPosition("exa", keys=("kept",))
    await service.search((account,), _REQUEST)

    account.fail_with = TransientDependencyError("providers", "ring")
    await service.search((account, StaticPosition("tavily")), _REQUEST)
    await asyncio.sleep(0.01)

    assert not kept.closed


async def test_a_browser_step_a_run_cannot_take_is_passed_over_as_unavailable() -> None:
    exa, tavily = _Adapter("exa", out_of_credit=True), _Adapter("tavily")
    service, _built = _service({"exa": exa, "tavily": tavily})

    between = await service.extract(
        (StaticPosition("exa"), BrowserStep(), StaticPosition("tavily")), "u"
    )
    assert between.degradation == (
        "Provider fallback: exa (exhausted), browser (unavailable); used tavily."
    )

    first = await service.extract((BrowserStep(), StaticPosition("tavily")), "u")
    assert first.degradation == "Provider fallback: browser (unavailable); used tavily."

    behind = await service.extract((StaticPosition("tavily"), BrowserStep()), "u")
    assert behind.degradation is None

    with pytest.raises(WebSourceUnavailable) as refused:
        await service.extract((BrowserStep(),), "u")
    assert "browser:unavailable" in str(refused.value)
