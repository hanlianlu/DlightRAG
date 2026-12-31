# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""E2E tests for chat flow: durable run submission, streaming, and reload."""

from typing import Any
from urllib.parse import urlparse

import pytest
from playwright.sync_api import Locator, Page, Route, expect

from dlightrag.adapters.http.browser.answer_events import render_done_event
from dlightrag.adapters.http.browser.events import AnswerProgressEvent
from dlightrag.adapters.http.streaming.answer_stream import sse_frame
from dlightrag.engine.agent.run.phases import PREPARING
from tests.support.reader_gate import reader_of


@pytest.mark.e2e
def test_chat_streams_each_answer_and_appends_each_turn(page):
    """A query streams its answer into a new conversation, and the next query appends.

    The mocked backend accepts a durable run, then replays its progress, token,
    and terminal events; the frontend renders them into the answer.
    """
    page.goto("/web/")
    page.wait_for_selector(".composer-input", timeout=10000)

    page.locator(".composer-input").fill("What is DlightRAG?")
    page.click(".composer-send")

    # After acceptance the composer clears and the unpersisted root route adopts
    # the server-created conversation without replacing the live viewport.
    page.wait_for_function("document.querySelector('.composer-input').value === ''")
    page.wait_for_url("**/web/conversations/*")
    assert page.locator("[aria-current='page']").count() == 1
    # Assert on the same live locator throughout settlement. Waiting for any
    # streaming node and then synchronously reading the first can hit the empty
    # replacement host between Lit's render and its rich-content mount.
    ai_block = page.locator('[class*="aiMessageContent"]').first
    expect(ai_block).to_contain_text("DlightRAG", timeout=15000)

    # One answer at a time: wait for the terminal branch control before submitting
    # the next query.
    page.get_by_role("button", name="Fork").last.wait_for(timeout=10000)
    user_messages = page.locator('[class*="userMessageWrapper"]')
    expect(user_messages).to_have_count(1)

    page.locator(".composer-input").fill("Second query")
    page.click(".composer-send")

    expect(user_messages).to_have_count(2)


@pytest.mark.e2e
def test_terminal_answer_exposes_minimal_agent_branch_controls(page):
    page.goto("/web/")
    page.locator(".composer-input").fill("Show controls")
    page.click(".composer-send")
    page.get_by_role("button", name="Fork").last.wait_for(timeout=10000)

    actions = page.locator('[class*="runActions"]').last
    assert actions.get_by_role("button", name="Fork").is_visible()
    # A Follow-Up appends to the Lane tip, which the composer owns; a settled turn
    # offers only the branch control, whose point is choosing where to branch from.
    assert actions.get_by_role("button", name="Follow up").count() == 0
    assert actions.get_by_role("button", name="Child agents").count() == 0


@pytest.mark.e2e
def test_chat_submit_keeps_open_panel_visible(page):
    """Submitting a query should not dismiss a panel the user already opened."""
    page.goto("/web/")
    page.wait_for_selector(".composer-input", timeout=10000)

    page.click("#files-btn")
    page.wait_for_function("document.querySelector('#panel').classList.contains('open')")

    page.locator(".composer-input").fill("Keep the panel open")
    page.click(".composer-send")

    page.wait_for_function("document.querySelector('.composer-input').value === ''")
    assert page.locator("#panel").evaluate("el => el.classList.contains('open')")
    assert page.locator("body").evaluate("el => el.classList.contains('files-panel-open')")


@pytest.mark.e2e
def test_reloading_recovers_the_answer_from_the_run_not_the_response(page):
    """The 202 response is not the answer; the reloaded page reads the run."""
    page.goto("/web/")
    page.wait_for_selector(".composer-input", timeout=10000)
    page.locator(".composer-input").fill("What is DlightRAG?")
    page.click(".composer-send")
    page.wait_for_function(
        """
        () => Array.from(document.querySelectorAll('[class*="aiMessageContent"]'))
            .some(node => node.textContent.includes('DlightRAG is a durable agent'))
        """,
        timeout=15000,
    )

    page.reload()

    # Nothing from the original response survives a reload, so this text can only
    # have come from the run the conversation still links to.
    page.wait_for_function(
        """
        () => Array.from(document.querySelectorAll('[class*="aiMessageContent"]'))
            .some(node => node.textContent.includes('DlightRAG is a durable agent'))
        """,
        timeout=15000,
    )
    assert page.locator('[class*="userMessageWrapper"]').count() == 1


@pytest.mark.e2e
def test_a_replayed_submission_never_creates_a_second_turn(page, e2e_base_url):
    """Resending one submission id returns the run it already created."""
    page.goto("/web/")
    page.wait_for_selector(".composer-input", timeout=10000)
    page.locator(".composer-input").fill("What is DlightRAG?")
    page.click(".composer-send")
    page.get_by_role("button", name="Fork").last.wait_for(timeout=15000)

    replay = page.evaluate(
        """
        async () => {
          const history = await (await fetch('/web/api/conversations')).json();
          const conversation = history.items[0].conversation_id;
          const turns = await (
            await fetch(`/web/api/conversations/${conversation}/history`)
          ).json();
          const turn = turns.turns[0];
          const csrf = document.cookie
            .split('; ')
            .find((row) => row.startsWith('dlightrag_web_csrf='))
            ?.slice('dlightrag_web_csrf='.length);
          const response = await fetch('/web/api/answer', {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              ...(csrf ? {'X-CSRF-Token': decodeURIComponent(csrf)} : {}),
            },
            body: JSON.stringify({
              query: 'What is DlightRAG?',
              workspaces: ['default'],
              conversation_id: conversation,
              submission_id: turn.submission_id,
            }),
          });
          const descriptor = await response.json();
          const after = await (
            await fetch(`/web/api/conversations/${conversation}/history`)
          ).json();
          return {
            status: response.status,
            runId: descriptor.turn?.answer_run_id,
            originalRunId: turn.answer_run_id,
            turnCount: after.turns.length,
          };
        }
        """
    )

    assert replay["status"] == 202
    assert replay["runId"] == replay["originalRunId"]
    assert replay["turnCount"] == 1


def _progress(sequence: int) -> str:
    """One ``progress`` frame, made by the models and the encoder the server's stream uses."""
    return sse_frame(
        sequence=sequence, event_type="progress", payload=AnswerProgressEvent(phase=PREPARING)
    )


def _token(sequence: int, text: str) -> str:
    return sse_frame(sequence=sequence, event_type="token", payload=text)


_PROGRESS = _progress(1)
_TOKENS = [_token(2, "DlightRAG is a "), _token(3, "agent.")]
_DONE = sse_frame(
    sequence=4,
    event_type="done",
    payload=render_done_event(
        {
            "result": {
                "answer": "DlightRAG is a durable agent.",
                "sources": [],
                "evidence_images": [],
                "artifacts": [],
                "artifact_outcome": {"status": "complete", "issues": []},
            }
        },
        downloadable_workspaces=None,
        visual_workspaces=None,
        reader=reader_of(),
    ).model_dump(mode="json"),
)


def _install_event_transport(
    page: Page,
    slices: list[list[str]],
    service: Any = None,
) -> dict[str, Any]:
    """Serve one run's durable event log as a scripted sequence of dropped connections.

    Each entry is the frames one connection delivers before the transport ends
    without a terminal event. Entries beyond the script repeat the last one, so a
    test can express either separated drops that make progress or a barren stall.
    Serving a terminal frame also records the run's terminal state, because a
    ``done`` event only ever reaches a browser after the run committed it.
    """
    state: dict[str, Any] = {"attempts": 0, "cursors": [], "cancelled": 0}

    def handle(route: Route) -> None:
        index = state["attempts"]
        state["attempts"] = index + 1
        state["cursors"].append(route.request.headers.get("last-event-id"))
        frames = slices[index] if index < len(slices) else slices[-1]
        if service is not None and any("event: done" in frame for frame in frames):
            service.finish_run(urlparse(route.request.url).path.split("/")[4])
        route.fulfill(
            status=200,
            content_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
            body="".join(frames),
        )

    def count_cancel(route: Route) -> None:
        if route.request.method == "DELETE":
            state["cancelled"] += 1
        route.continue_()

    page.route("**/web/api/runs/*/events", handle)
    page.route("**/web/api/runs/*", count_cancel)
    return state


#: How often a stream that stays lost is read before the page asks its reader: at once, then after 0.5, 1, 2, 4, 8 and three
#: times 15 seconds (``frontend/lib/run-controller.ts``).
_READINGS = 9


def _pass_the_pauses(page: Page, done: Locator) -> None:
    """Jump the page's clock, installed before the page was opened, over the pauses between its readings until ``done`` shows."""
    for _ in range(200):
        if done.is_visible():
            return
        page.clock.fast_forward(15_000)
        page.wait_for_timeout(25)
    expect(done).to_be_visible()


def _submit(page: Page, query: str) -> None:
    page.locator(".composer-input").fill(query)
    page.click(".composer-send")
    page.wait_for_function("document.querySelector('.composer-input').value === ''")


@pytest.mark.e2e
def test_navigating_away_from_a_pending_run_detaches_instead_of_blocking(page: Page) -> None:
    """Following a durable run is this tab's business, not the conversation's."""
    page.goto("/web/")
    page.wait_for_selector(".composer-input", timeout=10000)
    # Every attempt delivers a new sequence, so the run stays pending and
    # followed for the whole test instead of exhausting the reconnect budget.
    transport = _install_event_transport(
        page,
        [[_progress(index + 1)] for index in range(200)],
    )

    _submit(page, "What is DlightRAG?")
    page.wait_for_selector(".composer-send.is-stop", timeout=10000)
    conversation_id = page.locator("[aria-current='page']").get_attribute("data-conversation-id")
    assert conversation_id

    # Following must leave the conversation shell usable. New Chat is a route,
    # not an eager database row, and leaving only detaches this tab's reader.
    assert page.locator("#new-conversation-btn").is_enabled()
    page.locator("#new-conversation-btn").click()
    page.wait_for_url("**/web/")
    page.wait_for_selector(".composer-send:not(.is-stop)", timeout=5000)
    assert page.locator("[aria-current='page']").count() == 0
    assert page.locator('[class*="userMessageWrapper"]').count() == 0
    assert transport["cancelled"] == 0
    # The run the conversation owns is untouched and still pending.
    status = page.evaluate(
        "id => fetch(`/web/api/conversations/${id}/history`)"
        ".then(r => r.json()).then(h => h.turns[0].status)",
        conversation_id,
    )
    assert status in ("queued", "running")


@pytest.mark.e2e
def test_a_send_while_a_run_is_live_is_queued_behind_it(page: Page) -> None:
    page.goto("/web/")
    page.wait_for_selector(".composer-input", timeout=10000)
    _install_event_transport(
        page,
        [[_progress(index + 1)] for index in range(200)],
    )

    _submit(page, "Start research")
    page.wait_for_selector(".composer-send.is-stop", timeout=10000)
    page.get_by_role("textbox", name="Message").fill("One more thing")
    page.get_by_role("button", name="Queue", exact=True).click()

    page.wait_for_function("document.querySelector('.composer-input').value === ''")
    page.locator("dl-queue-strip").get_by_role("button", name="1 queued after this run").wait_for(
        timeout=5000
    )


@pytest.mark.e2e
def test_separated_drops_that_make_progress_never_exhaust_the_reconnect_budget(
    page: Page,
    e2e_conversation_service: Any,
) -> None:
    """The budget bounds consecutive barren attempts, not total reconnects."""
    page.clock.install()
    page.goto("/web/")
    page.wait_for_selector(".composer-input", timeout=10000)
    barren: list[list[str]] = [[]] * (_READINGS - 2)
    script = [[_PROGRESS], *barren, *[[token] for token in _TOKENS], *barren, [_DONE]]
    transport = _install_event_transport(page, script, e2e_conversation_service)

    _submit(page, "What is DlightRAG?")

    answered = page.locator(".answer-rich-content").filter(has_text="DlightRAG is a durable agent.")
    _pass_the_pauses(page, answered)
    page.wait_for_selector(".composer-send:not(.is-stop)", timeout=10000)
    answer = page.evaluate(
        """() => Array.from(document.querySelectorAll('[data-run-id]'))
            .map(node => node.textContent).join('')"""
    )
    assert answer.count("DlightRAG is a durable agent.") == 1
    assert transport["attempts"] == len(script)
    # Every reconnect resumed after the last durable sequence it consumed.
    after = len(barren) + 1
    assert transport["cursors"] == [None, *["1"] * after, "2", *["3"] * after]


@pytest.mark.e2e
def test_a_run_still_pending_after_the_budget_offers_an_explicit_reconnect(page: Page) -> None:
    """Exhausting the budget is a recoverable connection error, not a dead spinner."""
    page.clock.install()
    page.goto("/web/")
    page.wait_for_selector(".composer-input", timeout=10000)
    transport = _install_event_transport(page, [[]])

    _submit(page, "What is DlightRAG?")

    _pass_the_pauses(page, page.get_by_role("button", name="Reconnect"))
    page.wait_for_selector(".composer-send:not(.is-stop)", timeout=10000)
    assert transport["attempts"] == _READINGS
    assert transport["cancelled"] == 0


@pytest.mark.e2e
def test_a_second_failed_reconnect_replaces_the_offer_instead_of_stacking_it(
    page: Page,
    e2e_conversation_service: Any,
) -> None:
    """One offer at a time, and a reconnect that succeeds leaves none behind."""
    page.clock.install()
    page.goto("/web/")
    page.wait_for_selector(".composer-input", timeout=10000)
    # Twice the budget strands the run twice; the reading after that delivers the
    # run's terminal event.
    transport = _install_event_transport(
        page, [*([[]] * (2 * _READINGS)), [_PROGRESS, _DONE]], e2e_conversation_service
    )

    _submit(page, "What is DlightRAG?")

    reconnect = page.get_by_role("button", name="Reconnect")
    _pass_the_pauses(page, reconnect)
    reconnect.click()
    page.wait_for_selector(".composer-send.is-stop", timeout=10000)
    _pass_the_pauses(page, page.locator(".composer-send:not(.is-stop)"))
    assert transport["attempts"] == 2 * _READINGS
    expect(reconnect).to_have_count(1)
    expect(
        page.get_by_text("Connection lost while this answer is running.", exact=True)
    ).to_have_count(1)

    reconnect.click()
    page.wait_for_function(
        """
        () => Array.from(document.querySelectorAll('[class*="aiMessageContent"]'))
            .some(node => node.textContent.includes('DlightRAG is a durable agent.'))
        """,
        timeout=20000,
    )
    assert transport["attempts"] == 2 * _READINGS + 1
    expect(page.get_by_role("button", name="Reconnect")).to_have_count(0)
    expect(
        page.get_by_text("Connection lost while this answer is running.", exact=True)
    ).to_have_count(0)


@pytest.mark.e2e
def test_the_chosen_agent_effort_reaches_the_run(
    page: Page,
    e2e_conversation_service: Any,
) -> None:
    """The composer's effort choice is the run's own agent effort, not a local setting.

    The browser route threads it into the accepted run input, so this asserts the
    whole path instead of the control alone: a submission that loses the choice
    would still render, and the run would quietly answer at the deployment default.
    """
    page.goto("/web/")
    page.wait_for_selector(".composer-input", timeout=10000)
    _install_event_transport(
        page,
        [[_progress(index + 1)] for index in range(200)],
    )

    page.click("#composer-effort")
    page.click('[data-effort="max"]')
    _submit(page, "What is DlightRAG?")
    page.wait_for_selector(".composer-send.is-stop", timeout=10000)

    conversation_id = page.locator("[aria-current='page']").get_attribute("data-conversation-id")
    assert conversation_id
    run_id = page.evaluate(
        "id => fetch(`/web/api/conversations/${id}/history`)"
        ".then(r => r.json()).then(h => h.turns[0].answer_run_id)",
        conversation_id,
    )

    assert e2e_conversation_service.requested_effort(run_id) == "max"
