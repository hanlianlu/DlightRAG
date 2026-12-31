# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The facts the ``browser`` tool repeats besides the call: how much it cut, and whether
the page it read had gone quiet.

Each one is a signal the agent acts on — wait, scroll, or snapshot again — rather than a
sentence it has to guess from a page that looks empty.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from dlightrag.agent_modules.agent_browser import tools as browser_tools
from dlightrag.agent_modules.agent_browser.tools import (
    DROVE,
    WAITING_FOR_TAKEOVER,
    BrowserToolHost,
    browser_tool,
)
from dlightrag.engine.agent.run.agent_browser.contracts import (
    BrowserHolder,
    DownloadRefusal,
    FoundElements,
    PageEvents,
    PageState,
    SessionState,
)
from dlightrag.engine.agent.run.agent_browser.run import (
    RunAgentBrowser,
)
from dlightrag.engine.agent.run.resources.registry import ResourceRegistry
from tests.support.agent_browser import (
    FakeLease,
    FakeLivePage,
    FakePage,
    FakeProvider,
    browser_settings,
    idle_accounts,
)
from tests.support.dns import public_dns
from tests.support.resources import call
from tests.support.tool_helpers import recording_tool_runtime

HOLDER = BrowserHolder("owner", "11111111-1111-1111-1111-111111111111", "worker-1", 1)
URL = "https://shop.example/"


def host(page: FakePage, *, live: FakeLivePage | None = None, **settings: Any) -> BrowserToolHost:
    provider = FakeProvider(FakeLease(page=page), live=live)
    return BrowserToolHost(
        RunAgentBrowser(provider, HOLDER, browser_settings(**settings)),
        ResourceRegistry(),
        _reads_nothing,
        idle_accounts(),
    )


async def _reads_nothing(request: Any, runtime: Any) -> Any:
    raise AssertionError("the browser tool reads no Resource here")


def _tool(host: BrowserToolHost) -> Any:
    return browser_tool(
        host,
        environment=None,
        scheduler=None,  # pyright: ignore[reportArgumentType]
        spill=None,
        image_preparer=None,
        child=False,
    )


@pytest.fixture(autouse=True)
def _public_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """``shop.example`` is a public host, as the URL check the tool makes requires."""
    monkeypatch.setattr("dlightrag.engine.network_admission.socket.getaddrinfo", public_dns)


async def test_a_page_that_had_not_settled_says_so_and_what_to_do() -> None:
    page = FakePage(
        session=SessionState(url=URL), events=PageEvents(settled=False), snapshot="- text"
    )

    result = await call(_tool(host(page, settle=5.0)), action="navigate", url=URL)

    assert result.is_error is False
    assert "The page had not gone quiet within 5 seconds of this call" in result.text_content
    assert "still loading, so something may be missing" in result.text_content
    assert "Wait, scroll, or snapshot again" in result.text_content
    # The snapshot is still what the call answers with: the signal frames it, never replaces it.
    assert result.text_content.rstrip().endswith("- text")


async def test_the_report_holds_the_refusal_bound_and_says_how_many_it_left_out() -> None:
    page = FakePage(
        session=SessionState(url=URL),
        events=PageEvents(
            refused_downloads=(
                DownloadRefusal("invoice.pdf", "too_large"),
                DownloadRefusal("report.csv", "limit"),
            ),
            omitted_refusals=17,
        ),
        snapshot="- text",
    )

    result = await call(_tool(host(page)), action="navigate", url=URL)

    assert "The download invoice.pdf was not admitted: it exceeds 1048576 bytes." in (
        result.text_content
    )
    assert "The download report.csv was not admitted: one call admits at most 4 downloads." in (
        result.text_content
    )
    # What the bound left out is counted, never a list that reads as all of them.
    assert "(17 more refused download(s) omitted)" in result.text_content


async def test_the_first_call_after_a_person_drove_the_page_says_so_and_asks_it_once() -> None:
    live = FakeLivePage()
    page = FakePage(session=SessionState(url=URL), snapshot="- text")
    tool = _tool(host(page, live=live))

    before = await call(tool, action="navigate", url=URL)
    live.control.take()
    live.control.release()
    after = await call(tool, action="navigate", url=URL)
    again = await call(tool, action="navigate", url=URL)

    # Nobody had driven it, then somebody had: the first call that learns it says so, and
    # the page is the same page — the seat is the agent's again.
    assert DROVE not in before.text_content
    assert DROVE in after.text_content
    assert "snapshot before acting" in after.text_content
    assert DROVE not in again.text_content


async def test_a_call_waits_for_human_takeover_release_and_resumes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(browser_tools, "_TAKEOVER_POLL_SECONDS", 0.01)
    live = FakeLivePage()
    page = FakePage(session=SessionState(url=URL), snapshot="- text")
    tool = _tool(host(page, live=live))
    await call(tool, action="navigate", url=URL)
    live.control.take()

    updates: list[Any] = []
    runtime = recording_tool_runtime(updates, tool_name=tool.name)
    args = tool.input_model.model_validate({"action": "navigate", "url": URL})

    async def release_soon() -> None:
        await asyncio.sleep(0.03)
        live.control.release()

    releaser = asyncio.create_task(release_soon())
    try:
        result = await tool.execute(args, runtime)
    finally:
        await releaser

    assert result.is_error is False
    assert any(WAITING_FOR_TAKEOVER in update.text_content for update in updates)
    assert DROVE in result.text_content


async def test_a_call_waiting_on_takeover_propagates_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(browser_tools, "_TAKEOVER_POLL_SECONDS", 0.01)
    live = FakeLivePage()
    page = FakePage(session=SessionState(url=URL), snapshot="- text")
    tool = _tool(host(page, live=live))
    await call(tool, action="navigate", url=URL)
    visits_before = len(page.visited)
    live.control.take()

    task = asyncio.create_task(call(tool, action="navigate", url=URL))
    await asyncio.sleep(0.03)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(page.visited) == visits_before
    # The drive notice is still unspent for the next call after takeover finishes.
    live.control.release()
    after = await call(tool, action="navigate", url=URL)
    assert DROVE in after.text_content


async def test_a_call_a_person_refused_does_not_spend_the_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(browser_tools, "_TAKEOVER_POLL_SECONDS", 0.01)
    monkeypatch.setattr(browser_tools, "_TAKEOVER_WAIT_SECONDS", 0.03)
    live = FakeLivePage()
    page = FakePage(session=SessionState(url=URL), snapshot="- text")
    tool = _tool(host(page, live=live))
    await call(tool, action="navigate", url=URL)
    live.control.take()

    refused = await call(tool, action="navigate", url=URL)
    live.control.release()
    after = await call(tool, action="navigate", url=URL)

    # The call timed out while the person still held the seat; the notice is still there for the
    # first call that is actually made on the page afterwards.
    assert refused.is_error is True
    assert DROVE in after.text_content


async def test_a_call_that_failed_does_not_spend_the_notice_either() -> None:
    live = FakeLivePage()
    page = FakePage(session=SessionState(url=URL), snapshot="- text")
    tool = _tool(host(page, live=live))
    await call(tool, action="navigate", url=URL)
    live.control.take()
    live.control.release()

    refused = await call(tool, action="wait", seconds=31)
    after = await call(tool, action="navigate", url=URL)

    # A call that answered with an error read nothing of the page, so it spends nothing: the
    # notice is still there for the first call that succeeds after the seat came back.
    assert refused.is_error is True
    assert DROVE not in refused.text_content
    assert DROVE in after.text_content


class _FindingPage(FakePage):
    """A page that answers a find with the limit and the total it was asked for."""

    def __init__(self, *, settled: bool = True) -> None:
        super().__init__(session=SessionState(url=URL))
        self.limits: list[int] = []
        self.settled = settled

    async def find(self, query: str, *, limit: int) -> FoundElements:
        self.limits.append(limit)
        return FoundElements(
            page=PageState(URL, "Shop"),
            events=PageEvents(settled=self.settled),
            lines=tuple(f'line "{query}" {number}' for number in range(min(limit, 3))),
            total=120,
        )


async def test_find_honours_the_limit_the_call_asks_for() -> None:
    page = _FindingPage()
    tool = _tool(host(page))
    await call(tool, action="navigate", url=URL)

    asked = await call(tool, action="find", query="lamp", limit=100)
    await call(tool, action="find", query="lamp")

    assert page.limits == [100, 30]
    assert "120 element(s) match" in asked.text_content


async def test_a_read_that_had_not_settled_says_so_with_what_to_do() -> None:
    page = _FindingPage(settled=False)
    tool = _tool(host(page, settle=5.0))
    await call(tool, action="navigate", url=URL)

    found = await call(tool, action="find", query="lamp")

    # A find is itself a read of the page, so it carries the same signal a snapshot does.
    assert "The page had not gone quiet within 5 seconds of this call" in found.text_content
    assert "snapshot again" in found.text_content


async def test_a_wait_past_one_call_s_stretch_is_refused_in_the_surface_s_words() -> None:
    page = FakePage(session=SessionState(url=URL))
    result = await call(_tool(host(page)), action="wait", seconds=31)

    # It is a sentence the model can act on, not a validation dump, and nothing was waited for.
    assert result.is_error is True
    assert "A single wait is at most 30 seconds" in result.text_content
    assert "Call wait again" in result.text_content
    assert page.visited == [] and page.waits == []


async def test_a_find_past_one_call_s_lines_is_refused_in_the_surface_s_words() -> None:
    page = _FindingPage()
    tool = _tool(host(page))

    refused = await call(tool, action="find", query="lamp", limit=101)

    assert refused.is_error is True
    assert "A single find answers with at most 100 matching lines" in refused.text_content
    # Nothing was searched: the refusal comes before the page is touched at all.
    assert page.limits == []


async def test_a_page_that_settled_or_was_not_waited_for_says_nothing() -> None:
    settled = FakePage(
        session=SessionState(url=URL), events=PageEvents(settled=True), snapshot="- text"
    )
    unmeasured = FakePage(
        session=SessionState(url=URL), events=PageEvents(settled=None), snapshot="- text"
    )

    measured = await call(_tool(host(settled, settle=5.0)), action="navigate", url=URL)
    not_waited = await call(_tool(host(unmeasured, settle=0.0)), action="navigate", url=URL)

    assert "had not gone quiet" not in measured.text_content
    assert "had not gone quiet" not in not_waited.text_content


async def test_takeover_hand_back_captures_snapshot_instead_of_replaying_stale_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    monkeypatch.setattr(browser_tools, "_TAKEOVER_POLL_SECONDS", 0.01)
    live = FakeLivePage()
    page = FakePage(session=SessionState(url=URL), snapshot="- authenticated dashboard")
    notice_events: list[bool] = []

    async def on_wait(waiting: bool) -> None:
        notice_events.append(waiting)

    tool = _tool(replace(host(page, live=live), on_takeover_wait=on_wait))
    await call(tool, action="navigate", url=URL)
    visits_before = len(page.visited)
    live.control.take()

    async def release_on_new_page() -> None:
        await asyncio.sleep(0.03)
        page.session = SessionState(url="https://example.com/dashboard")
        page.visited.append("https://example.com/dashboard")
        live.control.release()

    releaser = asyncio.create_task(release_on_new_page())
    try:
        # Stale pre-takeover action asks to navigate elsewhere; must NOT replay it after hand-back!
        result = await call(tool, action="navigate", url="https://example.com/stale-login")
    finally:
        await releaser

    assert result.is_error is False
    assert page.visited == [URL, "https://example.com/dashboard"]
    assert len(page.visited) == visits_before + 1
    assert page.snapshots == 1
    assert "- authenticated dashboard" in result.text_content
    assert DROVE in result.text_content
    assert "stale" not in result.text_content
    assert "not executed" in result.text_content
    assert notice_events == [True, False]


async def test_takeover_hand_back_snapshot_error_does_not_spend_drive_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.engine.agent.run.agent_browser.contracts import page_failure

    monkeypatch.setattr(browser_tools, "_TAKEOVER_POLL_SECONDS", 0.01)
    monkeypatch.setattr(browser_tools, "_TAKEOVER_WAIT_SECONDS", 1.0)
    live = FakeLivePage()
    page = FakePage(session=SessionState(url=URL), snapshot="- page")
    tool = _tool(host(page, live=live))
    await call(tool, action="navigate", url=URL)
    live.control.take()

    async def release_then_fail() -> None:
        await asyncio.sleep(0.03)
        page.failure = page_failure("timeout", seconds=30)
        live.control.release()

    releaser = asyncio.create_task(release_then_fail())
    try:
        failed = await call(tool, action="navigate", url="https://example.com/stale")
    finally:
        await releaser

    assert failed.is_error is True
    # Drive notice was NOT consumed by the failed snapshot; next successful call still carries it.
    page.failure = None
    recovered = await call(tool, action="snapshot")
    assert recovered.is_error is False
    assert DROVE in recovered.text_content


async def test_takeover_action_skipped_reports_snapshot_frame_even_if_drive_notice_already_consumed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TAKEOVER_ACTION_SKIPPED fires unconditionally on substituted snapshots and frames action=snapshot."""
    monkeypatch.setattr(browser_tools, "_TAKEOVER_POLL_SECONDS", 0.01)
    live = FakeLivePage()
    page = FakePage(session=SessionState(url=URL), snapshot="- current state")
    tool_host = host(page, live=live)
    tool = _tool(tool_host)
    await call(tool, action="navigate", url=URL)
    live.control.take()

    async def release_and_consume_drive_notice() -> None:
        await asyncio.sleep(0.03)
        live.control.release()
        # Simulate a sibling call consuming the single-shot drive notice first.
        assert tool_host.browser.take_drive_notice() is True

    releaser = asyncio.create_task(release_and_consume_drive_notice())
    try:
        result = await call(tool, action="navigate", url="https://shop.example/stale")
    finally:
        await releaser

    assert result.is_error is False
    assert "[browser: snapshot |" in result.text_content
    assert "was not executed" in result.text_content
    assert DROVE not in result.text_content


async def test_takeover_wait_does_not_substitute_snapshot_when_scope_has_no_open_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a scope has no open page yet, waiting for takeover still executes its initial navigate."""
    monkeypatch.setattr(browser_tools, "_TAKEOVER_POLL_SECONDS", 0.01)
    live = FakeLivePage()
    page = FakePage(session=SessionState(url=URL), snapshot="- fresh nav")
    tool_host = host(page, live=live)
    tool = _tool(tool_host)
    # Scope has NOT opened any page yet (current_url is None); live browser is taken over elsewhere.
    await tool_host.browser.with_page("other-scope", lambda p: p.navigate(URL), open_page=True)
    live.control.take()

    async def release_soon() -> None:
        await asyncio.sleep(0.03)
        live.control.release()

    releaser = asyncio.create_task(release_soon())
    try:
        result = await call(tool, action="navigate", url="https://shop.example/first")
    finally:
        await releaser

    assert result.is_error is False
    assert "https://shop.example/first" in page.visited
    assert "was not executed" not in result.text_content


async def test_takeover_substituted_snapshot_never_applies_stale_dialog_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-4: a pre-takeover call with `dialog='accept'` must never pass 'accept' on substituted snapshot."""
    monkeypatch.setattr(browser_tools, "_TAKEOVER_POLL_SECONDS", 0.01)
    live = FakeLivePage()
    page = FakePage(session=SessionState(url=URL), snapshot="- bank confirmation page")
    tool = _tool(host(page, live=live))
    await call(tool, action="navigate", url=URL)
    page.verdicts.clear()
    live.control.take()

    async def release_soon() -> None:
        await asyncio.sleep(0.03)
        live.control.release()

    releaser = asyncio.create_task(release_soon())
    try:
        result = await call(tool, action="click", ref="e1", dialog="accept")
    finally:
        await releaser

    assert result.is_error is False
    assert page.snapshots == 1
    assert page.verdicts == [None]


async def test_upload_catches_oserror_and_path_rejected_cleanly(tmp_path: Any) -> None:
    """P2: `_agentspace_files` returns an error ToolResult instead of raising on OSError/PathRejected."""
    from dlightrag.engine.agent.environment.access import AccessScheduler
    from dlightrag.engine.agent.environment.errors import PathRejected
    from tests.support.host_sandbox import HostEnvironment

    page = FakePage(session=SessionState(url=URL), snapshot="- form")
    env = HostEnvironment(tmp_path)
    (tmp_path / "doc.txt").write_text("hello", encoding="utf-8")

    def boom_read(_path: Any) -> bytes:
        raise OSError(13, "Permission denied")

    env.read_bytes = boom_read  # type: ignore[method-assign]
    tool = browser_tool(
        host(page),
        environment=env,
        scheduler=AccessScheduler(),
        spill=None,
        image_preparer=None,
        child=False,
    )
    result = await call(tool, action="upload", ref="e1", files=["doc.txt"])
    assert result.is_error is True
    assert "Permission denied" in result.text_content

    def boom_stat(_path: Any) -> str:
        raise PathRejected("symlink rejected")

    env.stat_kind = boom_stat  # type: ignore[method-assign]
    rejected = await call(tool, action="upload", ref="e1", files=["doc.txt"])
    assert rejected.is_error is True
    assert "symlink rejected" in rejected.text_content
