# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Browser coverage for the Web conversation lifecycle shell."""

import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import pytest
from playwright.sync_api import Locator, Page, Route, expect

from tests.e2e.history_wire import history_wire
from tests.e2e.test_source_panel import _open_ready_page, _send_answer_with_sources


@dataclass
class ConversationRouteState:
    conversations: list[dict[str, str | None]] = field(default_factory=list)
    delete_status: int = 204


@dataclass
class AgentAccountsRouteState:
    """What the mocked Agent Accounts routes answer, and what the page asked of them."""

    accounts: list[dict[str, Any]] = field(default_factory=list)
    registration: dict[str, bool] = field(
        default_factory=lambda: {"allowed": True, "enabled": True}
    )
    available: bool = True
    read_status: int = 200
    # (method, path, JSON body) of every request that reached the routes, in order.
    requests: list[tuple[str, str, Any]] = field(default_factory=list)

    def view(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "registration": self.registration,
            "accounts": self.accounts,
        }


def _iso(days_ago: float) -> str:
    return (datetime.now(UTC) - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _agent_account(
    site: str,
    *,
    email: str | None = None,
    username: str | None = None,
    registered_days_ago: float = 10,
    last_used_days_ago: float | None = None,
) -> dict[str, Any]:
    return {
        "site": site,
        "email": email,
        "username": username,
        "created_at": _iso(registered_days_ago),
        "last_used_at": None if last_used_days_ago is None else _iso(last_used_days_ago),
    }


def _wait_for_shell_settled(page: Page) -> None:
    """Wait until the shell grid geometry stops changing.

    Sidebar open/collapse animates via CSS transitions (180ms) and the
    split panel syncs ``--panel-width`` on the following animation frame;
    fixed sleeps race both on loaded CI runners. Wait for the transition to
    be underway, then require the rendered geometry to hold stable across
    three consecutive samples so a not-yet-started transition (identical
    pre-transition samples) can never satisfy the wait.
    """
    signature = (
        "() => {"
        "  const rect = (selector) => {"
        "    const element = document.querySelector(selector);"
        "    if (!element) return '';"
        "    const box = element.getBoundingClientRect();"
        "    return `${box.x},${box.width}`;"
        "  };"
        "  const widthVar = getComputedStyle(document.documentElement)"
        "    .getPropertyValue('--panel-width');"
        "  return [rect('#chat-sidebar'), rect('#composer'), rect('#panel'), widthVar]"
        "    .join(';');"
        "}"
    )
    time.sleep(0.12)
    stable = 0
    previous: str | None = None
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        current = page.evaluate(signature)
        if current == previous:
            stable += 1
            if stable >= 3:
                return
        else:
            stable = 0
        previous = current
        time.sleep(0.05)
    raise AssertionError("shell layout did not settle")


def _assert_surface_owns_viewport_layer(page: Page, selector: str) -> None:
    details = page.locator(selector).evaluate(
        """element => {
            const rect = element.getBoundingClientRect();
            const x = Math.max(0, Math.min(innerWidth - 1, rect.left + rect.width / 2));
            const y = Math.max(0, Math.min(innerHeight - 1, rect.top + rect.height / 2));
            const top = document.elementFromPoint(x, y);
            return {
                contained: rect.left >= -0.5 && rect.top >= -0.5
                    && rect.right <= innerWidth + 0.5 && rect.bottom <= innerHeight + 0.5,
                topmost: top === element || (top !== null && element.contains(top)),
                top: top ? `${top.tagName.toLowerCase()}.${top.className}` : null,
                rect: {x: rect.x, y: rect.y, width: rect.width, height: rect.height},
                viewport: {width: innerWidth, height: innerHeight},
            };
        }"""
    )
    assert details["contained"] is True, details
    assert details["topmost"] is True, details


def _assert_touch_target(locator: Locator) -> None:
    box = locator.bounding_box()
    assert box is not None
    assert box["width"] >= 44, box
    assert box["height"] >= 44, box


def _install_conversation_routes(page: Page) -> ConversationRouteState:
    now = datetime.now(UTC)
    state = ConversationRouteState()

    def summary(conversation_id: str, title: str | None = None) -> dict[str, str | None]:
        offset = timedelta(seconds=len(state.conversations))
        timestamp = (now + offset).isoformat().replace("+00:00", "Z")
        return {
            "conversation_id": conversation_id,
            "title": title,
            "created_at": timestamp,
            "updated_at": timestamp,
        }

    initial = summary(str(uuid4()))
    state.conversations.append(initial)
    page.add_init_script(
        f"""if (location.pathname === '/web/' || location.pathname === '/web') {{
            history.replaceState(
                history.state,
                '',
                '/web/conversations/{initial["conversation_id"]}',
            );
        }}"""
    )

    def handle(route: Route) -> None:
        request = route.request
        path = urlparse(request.url).path
        method = request.method
        if path == "/web/api/conversations" and method == "GET":
            route.fulfill(json={"items": state.conversations, "next_cursor": None})
            return
        if path == "/web/api/conversations" and method == "POST":
            item = summary(str(uuid4()))
            state.conversations.insert(0, item)
            route.fulfill(status=201, json=item)
            return
        if path == "/web/api/conversations" and method == "DELETE":
            if state.delete_status != 204:
                route.fulfill(
                    status=state.delete_status,
                    json={"detail": "Deletion failed"},
                )
                return
            state.conversations.clear()
            route.fulfill(status=204, body="")
            return

        parts = path.split("/")
        conversation_id = parts[4] if len(parts) > 4 else ""
        item = next(
            (row for row in state.conversations if row["conversation_id"] == conversation_id),
            None,
        )
        if item is None:
            route.fulfill(status=404, json={"detail": "Conversation not found"})
            return
        if path.endswith("/history") and method == "GET":
            route.fulfill(json=history_wire(item))
            return
        if method == "PATCH":
            item["title"] = str((request.post_data_json or {})["title"])
            item["updated_at"] = datetime.now(UTC).isoformat().replace("+00:00", "Z")
            route.fulfill(json=item)
            return
        if method == "DELETE":
            if state.delete_status != 204:
                route.fulfill(
                    status=state.delete_status,
                    json={"detail": "Deletion failed"},
                )
                return
            state.conversations.remove(item)
            route.fulfill(status=204, body="")
            return
        route.abort()

    page.route("**/web/api/conversations**", handle)
    _install_agent_accounts_routes(page, AgentAccountsRouteState())
    _install_quiet_settings_routes(page)
    return state


def _install_agent_accounts_routes(
    page: Page, state: AgentAccountsRouteState
) -> AgentAccountsRouteState:
    """Answer the Agent Accounts routes from ``state``; a later install replaces an earlier one."""

    def handle(route: Route) -> None:
        request = route.request
        path = urlparse(request.url).path
        method = request.method
        state.requests.append((method, path, request.post_data_json if request.post_data else None))
        if method == "GET" and path == "/web/api/agent-accounts":
            if state.read_status != 200:
                route.fulfill(status=state.read_status, json={"detail": "unavailable"})
                return
            route.fulfill(json=state.view())
        elif method == "PUT" and path == "/web/api/agent-accounts/settings":
            state.registration["enabled"] = bool(
                (request.post_data_json or {})["registration_enabled"]
            )
            route.fulfill(json=state.view())
        elif method == "DELETE" and path.startswith("/web/api/agent-accounts/"):
            site = path.rsplit("/", 1)[1]
            if not any(account["site"] == site for account in state.accounts):
                route.fulfill(
                    status=404,
                    json={"detail": "No account", "error_type": "not_found", "error_kind": None},
                )
                return
            state.accounts = [account for account in state.accounts if account["site"] != site]
            route.fulfill(json=state.view())
        else:
            route.abort()

    page.route("**/web/api/agent-accounts**", handle)
    return state


def _install_quiet_settings_routes(page: Page) -> None:
    """Connections empty and Profile Memory off, so the other Settings pages have nothing to say."""

    def connections(route: Route) -> None:
        route.fulfill(json={"revision": "0", "connections": [], "presets": []})

    def memory(route: Route) -> None:
        route.fulfill(json={"enabled": False, "active_count": None})

    page.route("**/web/api/connections/mcp", connections)
    page.route("**/web/api/memory/settings", memory)


def _active_id(page: Page) -> str:
    active = page.locator("[aria-current='page']")
    active.wait_for()
    conversation_id = active.get_attribute("data-conversation-id")
    assert conversation_id
    return conversation_id


def _new_conversation(page: Page) -> tuple[str, str]:
    """Create server test data, then exercise direct route navigation to it."""
    previous_id = _active_id(page)
    created = page.evaluate(
        """async () => {
            const response = await fetch('/web/api/conversations', {method: 'POST'});
            return await response.json();
        }"""
    )
    conversation_id = str(created["conversation_id"])
    page.goto(f"/web/conversations/{conversation_id}")
    page.wait_for_function(
        "id => document.querySelector('[aria-current=\"page\"]')?.dataset.conversationId === id",
        arg=conversation_id,
    )
    page.locator("#new-conversation-btn:not([disabled])").wait_for()
    return previous_id, conversation_id


def _open_settings(page: Page) -> Locator:
    trigger = page.get_by_role("button", name="Settings", exact=True)
    if not trigger.is_visible():
        page.get_by_role("button", name="Open conversations").click()
        page.locator("#chat-sidebar").wait_for(state="visible")
    trigger.focus()
    page.keyboard.press("Enter")
    dialog = page.get_by_role("dialog", name="Settings")
    dialog.wait_for()
    return dialog


def _open_settings_page(page: Page, name: str) -> Locator:
    """Open Settings and choose one of its pages by the name of its navigation row."""
    dialog = _open_settings(page)
    dialog.get_by_role("button", name=name, exact=True).click()
    return dialog


def _add_draft_with_image(page: Page, text: str) -> None:
    page.get_by_role("textbox", name="Message").fill(text)
    page.locator("#attachment-input").set_input_files(
        files={
            "name": "draft.png",
            "mimeType": "image/png",
            "buffer": b"\x89PNG\r\n\x1a\n",
        }
    )
    page.wait_for_function("document.querySelector('#thumbnail-strip')?.children.length === 1")


def _open_delete_dialog_with_keyboard(page: Page, conversation_id: str) -> None:
    row = page.locator(f'[data-conversation-id="{conversation_id}"]')
    actions = row.get_by_role("button", name="Conversation actions")
    actions.focus()
    page.keyboard.press("Enter")
    page.get_by_role("menuitem", name="Rename").wait_for()
    page.wait_for_function(
        "document.activeElement?.getAttribute('role') === 'menuitem'"
        " && document.activeElement?.textContent === 'Rename'"
    )
    page.keyboard.press("ArrowDown")
    page.wait_for_function("document.activeElement?.textContent === 'Delete'")
    page.keyboard.press("Enter")
    page.get_by_role("dialog", name="Delete conversation").wait_for()


def _delete_dialog_accessible_description(page: Page) -> str:
    session = page.context.new_cdp_session(page)
    try:
        tree: dict[str, Any] = session.send("Accessibility.getFullAXTree")
    finally:
        session.detach()
    dialog = next(
        node
        for node in tree["nodes"]
        if node.get("role", {}).get("value") == "dialog"
        and node.get("name", {}).get("value") == "Delete conversation"
    )
    return str(dialog.get("description", {}).get("value", ""))


def _text_bottom(page: Page, selector: str) -> float:
    return float(
        page.locator(selector).evaluate(
            """element => {
                const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
                let node = walker.nextNode();
                while (node && !node.textContent?.trim()) node = walker.nextNode();
                if (!node) throw new Error(`No text node in ${element.id || element.className}`);
                const range = document.createRange();
                range.selectNodeContents(node);
                return range.getBoundingClientRect().bottom;
            }"""
        )
    )


@pytest.mark.e2e
def test_new_select_rename_delete_survive_reload(page: Page) -> None:
    state = _install_conversation_routes(page)
    page.goto("/web/")

    active = page.locator("[aria-current='page']")
    active.wait_for()
    initial_id = active.get_attribute("data-conversation-id")
    assert initial_id
    previous_id, first_id = _new_conversation(page)
    assert previous_id == initial_id

    active.get_by_role("button", name="Conversation actions").click()
    page.get_by_role("menuitem", name="Rename").click()
    page.get_by_role("textbox", name="Conversation title").fill("Research notes")
    page.keyboard.press("Enter")
    page.get_by_role("button", name="Research notes", exact=True).wait_for()

    _, second_id = _new_conversation(page)
    assert second_id != first_id
    page.get_by_role("button", name="Research notes", exact=True).click()
    page.wait_for_function(
        "id => document.querySelector('[aria-current=\"page\"]')?.dataset.conversationId === id",
        arg=first_id,
    )
    assert page.locator("[aria-current='page']").get_attribute("data-conversation-id") == first_id

    page.reload()
    page.get_by_role("button", name="Research notes", exact=True).wait_for()
    assert page.locator("[aria-current='page']").get_attribute("data-conversation-id") == first_id

    # A titled conversation names its actions button after its title.
    page.locator("[aria-current='page']").get_by_role(
        "button", name="Actions for Research notes"
    ).click()
    page.get_by_role("menuitem", name="Delete").click()
    page.get_by_role("dialog", name="Delete conversation").get_by_role(
        "button", name="Delete"
    ).click()
    page.wait_for_function(
        'id => !document.querySelector(`[data-conversation-id="${id}"]`)',
        arg=first_id,
    )
    assert all(row["conversation_id"] != first_id for row in state.conversations)
    assert page.locator("[aria-current='page']").get_attribute("data-conversation-id") == second_id


@pytest.mark.e2e
def test_conversation_actions_menu_overlaps_its_row_from_the_end(page: Page) -> None:
    _install_conversation_routes(page)
    page.goto("/web/")
    active = page.locator("[aria-current='page']")
    active.wait_for()

    active.get_by_role("button", name="Conversation actions").click()
    page.get_by_role("menuitem", name="Rename").wait_for()
    geometry = page.evaluate(
        """() => {
            const menu = document.querySelector('.conversation-actions-menu');
            const row = menu.closest('.conversation-row');
            const menuBox = menu.getBoundingClientRect();
            const rowBox = row.getBoundingClientRect();
            return {
                end: rowBox.right - menuBox.right,
                overlap: rowBox.bottom - menuBox.top,
                inset: parseFloat(getComputedStyle(menu).insetInlineEnd),
            };
        }"""
    )
    # The menu's own inset: it hangs over the row's bottom edge, in from its end, by the same measure.
    assert geometry["inset"] > 0
    assert geometry["end"] == pytest.approx(geometry["inset"], abs=0.5)
    assert geometry["overlap"] == pytest.approx(geometry["inset"], abs=0.5)


@pytest.mark.e2e
def test_new_chat_is_an_unpersisted_root_route(page: Page) -> None:
    state = _install_conversation_routes(page)
    page.goto("/web/")
    page.locator("[aria-current='page']").wait_for()

    page.get_by_role("button", name="New chat").click()

    page.wait_for_url("**/web/")
    assert page.locator("[aria-current='page']").count() == 0
    assert len(state.conversations) == 1
    page.get_by_text("Deep work, delegated.").wait_for()


@pytest.mark.e2e
def test_conversation_routes_drive_back_forward_and_direct_reload(page: Page) -> None:
    _install_conversation_routes(page)
    page.goto("/web/")
    first_id = _active_id(page)
    created = page.evaluate(
        """async () => {
            const response = await fetch('/web/api/conversations', {method: 'POST'});
            return await response.json();
        }"""
    )
    second_id = str(created["conversation_id"])
    page.reload()
    page.locator(f'[data-conversation-id="{second_id}"] .conversation-select').click()
    page.wait_for_url(f"**/web/conversations/{second_id}")
    page.locator(f'[data-conversation-id="{first_id}"] .conversation-select').click()
    page.wait_for_url(f"**/web/conversations/{first_id}")

    page.go_back()
    page.wait_for_url(f"**/web/conversations/{second_id}")
    assert _active_id(page) == second_id
    page.go_forward()
    page.wait_for_url(f"**/web/conversations/{first_id}")
    assert _active_id(page) == first_id

    page.reload()
    assert _active_id(page) == first_id


@pytest.mark.e2e
def test_unavailable_route_stays_visible_and_offers_a_recent_conversation(page: Page) -> None:
    state = _install_conversation_routes(page)
    recent_id = str(state.conversations[0]["conversation_id"])

    page.goto("/web/conversations/not-owned")

    page.get_by_text("Conversation unavailable.").wait_for()
    assert page.url.endswith("/web/conversations/not-owned")
    page.get_by_role("button", name="Open recent conversation").click()
    page.wait_for_url(f"**/web/conversations/{recent_id}")
    assert _active_id(page) == recent_id


@pytest.mark.e2e
def test_browser_back_respects_the_shared_draft_guard(page: Page) -> None:
    _install_conversation_routes(page)
    page.goto("/web/")
    conversation_id = _active_id(page)
    page.get_by_role("button", name="New chat").click()
    page.locator(f'[data-conversation-id="{conversation_id}"] .conversation-select').click()
    # Text-only drafts persist per conversation without interrupting Back navigation.
    page.get_by_role("textbox", name="Message").fill("saved per conversation")
    page.go_back()
    page.wait_for_url("**/web/")
    page.wait_for_function("document.querySelector('.composer-input').value === ''")
    assert page.get_by_role("textbox", name="Message").input_value() == ""

    page.locator(f'[data-conversation-id="{conversation_id}"] .conversation-select').click()
    page.wait_for_url(f"**/web/conversations/{conversation_id}")
    page.wait_for_function(
        "document.querySelector('.composer-input').value === 'saved per conversation'"
    )
    assert page.get_by_role("textbox", name="Message").input_value() == "saved per conversation"

    # Staged attachments cannot be persisted across navigation, so Back guards them.
    _add_draft_with_image(page, "keep this route")
    page.go_back()
    dialog = page.get_by_role("dialog", name="Discard draft?")
    dialog.get_by_role("button", name="Keep editing").click()
    page.wait_for_url(f"**/web/conversations/{conversation_id}")
    page.wait_for_timeout(50)  # let the router consume its restoration popstate
    assert page.get_by_role("textbox", name="Message").input_value() == "keep this route"

    page.go_back()
    dialog.get_by_role("button", name="Discard and continue").click()
    page.wait_for_url("**/web/")
    page.wait_for_function("document.querySelector('.composer-input').value === ''")
    assert page.get_by_role("textbox", name="Message").input_value() == ""


@pytest.mark.e2e
def test_workspace_files_panel_survives_conversation_route_changes(page: Page) -> None:
    _install_conversation_routes(page)
    page.goto("/web/")
    page.get_by_role("button", name="Files", exact=True).click()
    page.locator("#panel.open").wait_for()

    page.get_by_role("button", name="New chat").click()

    page.wait_for_url("**/web/")
    assert page.locator("#panel").get_attribute("data-panel-kind") == "files"
    assert page.locator("#panel").evaluate("element => element.classList.contains('open')")


@pytest.mark.e2e
def test_draft_confirmation_and_sidebar_toggle_preserve_the_composer(page: Page) -> None:
    _install_conversation_routes(page)
    page.goto("/web/")
    # The shell redraws the composer while it boots, and a draft typed before that is lost.
    page.locator("[aria-current='page']").wait_for()
    _add_draft_with_image(page, "Unsent draft")

    composer = page.locator("#composer")
    composer_handle = composer.evaluate_handle("node => node")
    page.get_by_role("button", name="Collapse conversations").click()
    assert composer.evaluate("(node, original) => node === original", composer_handle)
    assert page.get_by_role("textbox", name="Message").input_value() == "Unsent draft"

    page.get_by_role("button", name="Open conversations").click()
    page.get_by_role("button", name="New chat").click()
    dialog = page.get_by_role("dialog", name="Discard draft?")
    dialog.get_by_role("button", name="Keep editing").click()
    page.wait_for_function("document.activeElement?.id === 'new-conversation-btn'")
    assert page.get_by_role("textbox", name="Message").input_value() == "Unsent draft"

    page.get_by_role("button", name="New chat").click()
    dialog.get_by_role("button", name="Discard and continue").click()
    page.wait_for_function("document.querySelector('.composer-input').value === ''")
    assert page.get_by_role("textbox", name="Message").input_value() == ""


@pytest.mark.e2e
def test_active_delete_cancel_preserves_draft_selection_and_keyboard_focus(page: Page) -> None:
    _install_conversation_routes(page)
    page.goto("/web/")
    active_id = _active_id(page)
    _add_draft_with_image(page, "draft stays on cancel")

    _open_delete_dialog_with_keyboard(page, active_id)
    dialog = page.get_by_role("dialog", name="Delete conversation")
    dialog.get_by_text("Your unsent draft and attachments will also be discarded.").wait_for()
    assert "Your unsent draft and attachments will also be discarded." in (
        _delete_dialog_accessible_description(page)
    )
    dialog.get_by_role("button", name="Cancel").click()

    page.wait_for_function(
        "id => document.activeElement?.closest('[data-conversation-id]')?.dataset.conversationId === id"
        " && document.activeElement?.getAttribute('aria-label') === 'Conversation actions'",
        arg=active_id,
    )
    assert _active_id(page) == active_id
    assert page.get_by_role("textbox", name="Message").input_value() == "draft stays on cancel"
    assert page.locator("#thumbnail-strip").locator(":scope > *").count() == 1


@pytest.mark.e2e
def test_active_clean_delete_accessible_description_omits_draft_warning(page: Page) -> None:
    _install_conversation_routes(page)
    page.goto("/web/")
    active_id = _active_id(page)

    _open_delete_dialog_with_keyboard(page, active_id)
    description = _delete_dialog_accessible_description(page)
    assert "This conversation and its history will be permanently deleted." in description
    assert "Your unsent draft and attachments will also be discarded." not in description
    page.get_by_role("dialog", name="Delete conversation").get_by_role(
        "button", name="Cancel"
    ).click()


@pytest.mark.e2e
def test_active_delete_success_discards_draft_then_focuses_fallback(page: Page) -> None:
    _install_conversation_routes(page)
    page.goto("/web/")
    fallback_id, deleted_id = _new_conversation(page)
    _add_draft_with_image(page, "draft must not migrate")

    _open_delete_dialog_with_keyboard(page, deleted_id)
    page.get_by_role("dialog", name="Delete conversation").get_by_role(
        "button", name="Delete"
    ).click()

    page.wait_for_function(
        "id => document.querySelector('[aria-current=\"page\"]')?.dataset.conversationId === id",
        arg=fallback_id,
    )
    page.wait_for_function("document.querySelector('#thumbnail-strip')?.children.length === 0")
    page.wait_for_function(
        "id => document.activeElement?.closest('[data-conversation-id]')?.dataset.conversationId === id",
        arg=fallback_id,
    )
    assert page.get_by_role("textbox", name="Message").input_value() == ""
    assert page.locator(f'[data-conversation-id="{deleted_id}"]').count() == 0


@pytest.mark.e2e
def test_active_delete_failure_preserves_draft_selection_and_focus(page: Page) -> None:
    state = _install_conversation_routes(page)
    state.delete_status = 500
    page.goto("/web/")
    active_id = _active_id(page)
    _add_draft_with_image(page, "draft survives failure")

    _open_delete_dialog_with_keyboard(page, active_id)
    page.get_by_role("dialog", name="Delete conversation").get_by_role(
        "button", name="Delete"
    ).click()

    page.get_by_text("Could not delete the conversation.").wait_for()
    page.wait_for_function(
        "id => document.activeElement?.closest('[data-conversation-id]')?.dataset.conversationId === id"
        " && document.activeElement?.getAttribute('aria-label') === 'Conversation actions'",
        arg=active_id,
    )
    assert _active_id(page) == active_id
    assert page.get_by_role("textbox", name="Message").input_value() == "draft survives failure"
    assert page.locator("#thumbnail-strip").locator(":scope > *").count() == 1


@pytest.mark.e2e
def test_inactive_delete_never_touches_active_draft(page: Page) -> None:
    _install_conversation_routes(page)
    page.goto("/web/")
    inactive_id, active_id = _new_conversation(page)
    _add_draft_with_image(page, "active draft remains")

    _open_delete_dialog_with_keyboard(page, inactive_id)
    dialog = page.get_by_role("dialog", name="Delete conversation")
    assert not dialog.get_by_text(
        "Your unsent draft and attachments will also be discarded."
    ).is_visible()
    description = _delete_dialog_accessible_description(page)
    assert "This conversation and its history will be permanently deleted." in description
    assert "Your unsent draft and attachments will also be discarded." not in description
    dialog.get_by_role("button", name="Delete").click()

    page.wait_for_function(
        'id => !document.querySelector(`[data-conversation-id="${id}"]`)',
        arg=inactive_id,
    )
    assert _active_id(page) == active_id
    assert page.get_by_role("textbox", name="Message").input_value() == "active draft remains"
    assert page.locator("#thumbnail-strip").locator(":scope > *").count() == 1


@pytest.mark.e2e
def test_delete_all_conversations_is_quiet_accessible_and_returns_to_new_chat(
    page: Page,
) -> None:
    state = _install_conversation_routes(page)
    page.goto("/web/")
    _new_conversation(page)
    _new_conversation(page)
    assert len(state.conversations) == 3

    settings = _open_settings_page(page, "Conversation Sessions")
    trigger = settings.get_by_role("button", name="Delete all conversations")
    assert settings.get_by_text("Conversations retain 365 days", exact=True).is_visible()
    assert settings.get_by_text("3 conversations", exact=True).is_visible()
    trigger.click()

    dialog = page.get_by_role("dialog", name="Delete all conversations?")
    title = dialog.get_by_role("heading", name="Delete all conversations?")
    actions = dialog.locator(".dl-dialog-actions")
    assert dialog.evaluate(
        """element => {
            const bounds = element.getBoundingClientRect();
            return Math.abs(bounds.left + bounds.width / 2 - innerWidth / 2) < 1
                && Math.abs(bounds.top + bounds.height / 2 - innerHeight / 2) < 1;
        }"""
    )
    assert title.evaluate("element => getComputedStyle(element).textAlign") == "center"
    assert actions.evaluate("element => getComputedStyle(element).justifyContent") == "center"
    assert dialog.locator("p:visible").count() == 0
    dialog.get_by_role("button", name="Cancel").click()
    assert settings.is_visible()
    assert len(state.conversations) == 3
    settings.get_by_role("button", name="Close settings").click()

    _add_draft_with_image(page, "discard this draft")
    settings = _open_settings_page(page, "Conversation Sessions")
    settings.get_by_role("button", name="Delete all conversations").click()
    dialog.get_by_text("Draft and attachments will also be deleted.").wait_for()
    dialog.get_by_role("button", name="Delete all").click()

    page.wait_for_function("() => document.querySelectorAll('[data-conversation-id]').length === 0")
    page.wait_for_function("document.querySelector('.composer-input').value === ''")
    page.wait_for_url("**/web/")
    assert len(state.conversations) == 0
    assert page.locator("[aria-current='page']").count() == 0
    assert page.locator("#thumbnail-strip").locator(":scope > *").count() == 0


@pytest.mark.e2e
def test_delete_all_failure_preserves_conversations_draft_and_theme_tokens(page: Page) -> None:
    state = _install_conversation_routes(page)
    state.delete_status = 500
    page.goto("/web/")
    _new_conversation(page)
    _add_draft_with_image(page, "keep this draft")

    settings = _open_settings_page(page, "Conversation Sessions")
    settings.get_by_role("button", name="Delete all conversations").click()
    dialog = page.get_by_role("dialog", name="Delete all conversations?")
    danger = dialog.get_by_role("button", name="Delete all")
    page.add_style_tag(content=".dl-dialog-actions button { transition: none !important; }")
    for color_mode in ("light", "dark"):
        page.locator("html").evaluate(
            "(element, mode) => { element.dataset.colorMode = mode; }",
            color_mode,
        )
        assert dialog.evaluate(
            """element => {
                const probe = document.createElement('div');
                probe.style.backgroundColor = 'var(--color-bg-surface)';
                document.body.append(probe);
                const expected = getComputedStyle(probe).backgroundColor;
                probe.remove();
                return getComputedStyle(element).backgroundColor === expected;
            }"""
        )
        assert danger.evaluate(
            """element => {
                const probe = document.createElement('div');
                probe.style.backgroundColor = 'var(--color-danger-bg)';
                document.body.append(probe);
                const expected = getComputedStyle(probe).backgroundColor;
                probe.remove();
                return getComputedStyle(element).backgroundColor === expected;
            }"""
        )

    danger.click()
    page.get_by_text("Could not delete conversations.").wait_for()
    assert settings.is_visible()
    assert len(state.conversations) == 2
    assert page.locator("[data-conversation-id]").count() == 2
    assert page.get_by_role("textbox", name="Message").input_value() == "keep this draft"
    assert page.locator("#thumbnail-strip").locator(":scope > *").count() == 1


@pytest.mark.e2e
def test_delete_all_is_keyboard_accessible_and_centered_on_mobile(page: Page) -> None:
    _install_conversation_routes(page)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto("/web/")
    settings = _open_settings_page(page, "Conversation Sessions")

    trigger = settings.get_by_role("button", name="Delete all conversations")
    trigger.focus()
    page.keyboard.press("Enter")
    dialog = page.get_by_role("dialog", name="Delete all conversations?")
    dialog.wait_for()
    bounds = dialog.bounding_box()
    assert bounds is not None
    assert abs(bounds["x"] + bounds["width"] / 2 - 195) < 1
    assert abs(bounds["y"] + bounds["height"] / 2 - 422) < 1
    title = dialog.get_by_role("heading", name="Delete all conversations?")
    assert title.evaluate("element => element.scrollWidth <= element.clientWidth")
    assert (
        dialog.locator(".dl-dialog-actions").evaluate(
            "element => getComputedStyle(element).justifyContent"
        )
        == "center"
    )

    page.keyboard.press("Escape")
    dialog.wait_for(state="hidden")
    expect(trigger).to_be_focused()
    assert settings.is_visible()


@pytest.mark.e2e
def test_desktop_scope_baseline_and_two_panel_geometry(page: Page) -> None:
    _install_conversation_routes(page)
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto("/web/")
    page.locator("[aria-current='page']").wait_for()

    search_scope = page.locator("#workspace-selector")
    closed_panel = page.locator("#panel")
    assert closed_panel.get_attribute("aria-hidden") == "true"
    assert closed_panel.evaluate("element => element.inert") is True
    assert page.get_by_text("Search in:", exact=True).is_visible()
    assert "All workspaces (2)" in search_scope.inner_text()
    active_scope = search_scope.inner_text()

    files_trigger = page.get_by_role("button", name="Files", exact=True)
    files_trigger.click()
    page.locator("#upload-zone").wait_for()
    assert closed_panel.get_attribute("aria-hidden") is None
    assert closed_panel.evaluate("element => element.inert") is False
    expect(
        page.get_by_role("button", name="Files in Default; choose file workspace")
    ).to_be_visible()
    expect(page.get_by_role("heading", name="Files", exact=True)).to_be_visible()
    assert page.get_by_role("button", name="Choose folder").is_visible()
    expect(page.get_by_role("button", name="Choose files")).to_have_count(1)
    assert page.get_by_role("button", name="Upload files").count() == 0
    assert not files_trigger.is_visible()
    page.wait_for_timeout(220)

    new_bottom = _text_bottom(page, "#new-conversation-btn")
    search_bottom = _text_bottom(page, ".topbar-scope-label")
    files_bottom = _text_bottom(page, "[data-ingest-name]")
    assert (
        max(new_bottom, search_bottom, files_bottom) - min(new_bottom, search_bottom, files_bottom)
        <= 1.5
    )

    composer = page.locator("#composer").bounding_box()
    sidebar = page.locator("#chat-sidebar").bounding_box()
    panel = page.locator("#panel").bounding_box()
    assert composer is not None and sidebar is not None and panel is not None
    assert composer["x"] >= sidebar["x"] + sidebar["width"]
    assert composer["x"] + composer["width"] <= panel["x"]

    composer_leading_geometry = page.locator("#query-form").evaluate(
        """form => {
            const button = form.querySelector('.composer-plus');
            const icon = form.querySelector('.composer-plus-icon');
            const formRect = form.getBoundingClientRect();
            const buttonRect = button.getBoundingClientRect();
            const iconRect = icon.getBoundingClientRect();
            const styles = getComputedStyle(form);
            return {
                buttonInset: buttonRect.left - formRect.left,
                expectedButtonInset:
                    parseFloat(styles.borderLeftWidth) + parseFloat(styles.paddingLeft),
                iconInset: iconRect.left - buttonRect.left,
                expectedIconInset: (buttonRect.width - iconRect.width) / 2,
            };
        }"""
    )
    assert composer_leading_geometry["buttonInset"] == pytest.approx(
        composer_leading_geometry["expectedButtonInset"], abs=1
    )
    assert composer_leading_geometry["iconInset"] == pytest.approx(
        composer_leading_geometry["expectedIconInset"], abs=1
    )

    page.get_by_role("button", name="New chat").click()
    page.wait_for_url("**/web/")
    assert search_scope.inner_text() == active_scope


@pytest.mark.e2e
def test_compact_files_panel_and_visible_conversation_scroll_independently(page: Page) -> None:
    _install_conversation_routes(page)
    page.set_viewport_size({"width": 1000, "height": 900})
    page.goto("/web/")
    page.locator("[aria-current='page']").wait_for()
    page.evaluate(
        """async () => {
            const app = document.querySelector('dl-app');
            app.hasMessages = true;
            await app.updateComplete;
            const filler = document.createElement('div');
            filler.style.height = '3000px';
            filler.textContent = 'Scroll probe';
            document.querySelector('#chat-messages')?.append(filler);
            document.querySelector('#chat-area').scrollTop = 0;
        }"""
    )
    chat = page.locator("#chat-area")
    assert chat.evaluate("element => element.scrollHeight > element.clientHeight") is True

    page.get_by_role("button", name="Files", exact=True).click()
    page.locator("#panel.open").wait_for()
    panel = page.locator("#panel-content")
    panel.evaluate(
        """element => {
            const filler = document.createElement('div');
            filler.style.height = '3000px';
            filler.textContent = 'Panel scroll probe';
            element.append(filler);
            element.scrollTop = 0;
        }"""
    )
    assert panel.evaluate("element => element.scrollHeight > element.clientHeight") is True
    panel_bounds = panel.bounding_box()
    assert panel_bounds is not None
    page.mouse.move(panel_bounds["x"] + panel_bounds["width"] / 2, 450)
    page.mouse.wheel(0, 600)
    page.wait_for_function("document.querySelector('#panel-content').scrollTop > 0")

    bounds = chat.bounding_box()
    assert bounds is not None
    page.mouse.move(bounds["x"] + 100, bounds["y"] + bounds["height"] / 2)
    page.mouse.wheel(0, 600)
    page.wait_for_function("document.querySelector('#chat-area').scrollTop > 0")
    page.mouse.click(bounds["x"] + 100, bounds["y"] + bounds["height"] / 2)
    page.wait_for_function("!document.querySelector('#panel').classList.contains('open')")


@pytest.mark.e2e
def test_escape_closes_files_workspace_popover_without_closing_panel(page: Page) -> None:
    _install_conversation_routes(page)
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto("/web/")
    page.locator("[aria-current='page']").wait_for()
    page.get_by_role("button", name="Files", exact=True).click()
    page.locator("#upload-zone").wait_for()

    ingest_target = page.get_by_role("button", name="Files in Default; choose file workspace")
    ingest_target.click()
    page.get_by_role("dialog", name="Select ingest workspace").wait_for()
    page.keyboard.press("Escape")

    assert page.get_by_role("dialog", name="Select ingest workspace").count() == 0
    expect(ingest_target).to_be_focused()
    assert page.locator("#panel").evaluate("element => element.classList.contains('open')") is True


_OPEN = re.compile(r"\bopen\b")


def _open_files_panel(page: Page) -> None:
    page.goto("/web/")
    page.get_by_role("button", name="Files", exact=True).click()
    page.locator("#upload-zone").wait_for()


def _open_sources_panel(page: Page) -> None:
    _open_ready_page(page)
    _send_answer_with_sources(page)
    page.locator("[data-answer-ref]").last.click()
    page.locator('#panel-content [data-ref="1"][data-expanded]').wait_for()


def _attach_a_file(page: Page, _panel: Locator) -> None:
    with page.expect_file_chooser() as chooser_info:
        page.get_by_role("button", name="Attach files").click()
    chooser_info.value.set_files(
        {"name": "notes.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-1.4 notes"}
    )


def _choose_the_dark_theme(page: Page, panel: Locator) -> None:
    page.get_by_role("button", name="Appearance").click()
    expect(panel).to_have_class(_OPEN)
    page.locator("#theme-menu [data-theme-value='dark']").click()
    expect(page.locator("html")).to_have_attribute("data-color-mode", "dark")


@pytest.mark.e2e
@pytest.mark.parametrize("control", ["attach", "theme"])
@pytest.mark.parametrize("kind", ["files", "sources"])
def test_attaching_or_choosing_a_theme_keeps_the_open_panel(
    page: Page, kind: str, control: str
) -> None:
    page.set_viewport_size({"width": 1440, "height": 900})
    (_open_files_panel if kind == "files" else _open_sources_panel)(page)
    panel = page.locator("#panel")

    (_attach_a_file if control == "attach" else _choose_the_dark_theme)(page, panel)

    expect(panel).to_have_class(_OPEN)
    expect(panel).to_have_attribute("data-panel-kind", kind)


@pytest.mark.e2e
def test_only_the_conversation_area_dismisses_an_open_panel(page: Page) -> None:
    """Top-bar chrome must not dismiss the panel; the conversation area must."""
    _install_conversation_routes(page)
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto("/web/")
    page.locator("[aria-current='page']").wait_for()
    page.get_by_role("button", name="Files", exact=True).click()
    page.locator("#upload-zone").wait_for()

    panel = page.locator("#panel")
    is_open = "element => element.classList.contains('open')"

    page.locator("#workspace-selector").click()
    page.get_by_role("dialog", name="Workspaces").wait_for()
    assert panel.evaluate(is_open) is True
    page.keyboard.press("Escape")

    page.locator("#chat-area").click(position={"x": 400, "y": 300})
    assert panel.evaluate(is_open) is False


@pytest.mark.e2e
@pytest.mark.parametrize(
    "viewport",
    [(900, 800), (844, 390), (390, 844), (320, 568)],
    ids=["tablet", "phone-landscape", "phone", "small-phone"],
)
def test_compact_drawers_are_modal_mutually_exclusive_and_restore_focus(
    page: Page, viewport: tuple[int, int]
) -> None:
    _install_conversation_routes(page)
    page.set_viewport_size({"width": viewport[0], "height": viewport[1]})
    page.goto("/web/")
    page.locator("[aria-current='page']").wait_for()

    notification_offer = page.locator("#notify-offer")
    notification_offer.evaluate("element => { element.hidden = false; }")
    assert notification_offer.is_visible()
    open_conversations = page.get_by_role("button", name="Open conversations")
    open_conversations.click()
    sidebar = page.locator("#chat-sidebar")
    assert sidebar.get_attribute("role") == "dialog"
    assert sidebar.get_attribute("aria-modal") == "true"
    page.wait_for_function(
        "document.querySelector('#chat-sidebar')?.getBoundingClientRect().left >= -0.5"
    )
    _assert_surface_owns_viewport_layer(page, "#chat-sidebar")
    sidebar_box = sidebar.bounding_box()
    assert sidebar_box is not None
    if min(viewport) <= 640:
        assert sidebar_box["width"] == pytest.approx(viewport[0], abs=1)
    assert page.locator("dl-chat-feature").evaluate("element => element.inert") is True
    assert notification_offer.evaluate("element => element.inert") is True
    assert (
        notification_offer.evaluate("element => getComputedStyle(element).visibility") == "hidden"
    )
    page.keyboard.press("Escape")
    page.wait_for_function("document.activeElement?.id === 'conversation-sidebar-open'")
    assert notification_offer.evaluate("element => element.inert") is False
    assert notification_offer.is_visible()

    files = page.get_by_role("button", name="Files", exact=True)
    files.click()
    panel = page.locator("#panel")
    assert panel.get_attribute("role") == "dialog"
    assert panel.get_attribute("aria-modal") == "true"
    _assert_surface_owns_viewport_layer(page, "#panel")
    panel_box = panel.bounding_box()
    assert panel_box is not None
    if min(viewport) <= 640:
        assert panel_box["width"] == pytest.approx(viewport[0], abs=1)
    else:
        assert panel_box["width"] == pytest.approx(420, abs=1)
    assert page.locator("dl-chat-feature").evaluate("element => element.inert") is False
    assert page.locator("#chat-messages").evaluate("element => element.inert") is True
    assert page.locator("dl-chat-composer").evaluate("element => element.inert") is True
    assert notification_offer.evaluate("element => element.inert") is True
    assert (
        notification_offer.evaluate("element => getComputedStyle(element).visibility") == "hidden"
    )
    bottoms = [
        _text_bottom(page, "#new-conversation-btn"),
        _text_bottom(page, "[data-ingest-name]"),
    ]
    if viewport[0] > 640:
        bottoms.append(_text_bottom(page, ".topbar-scope-label"))
    assert max(bottoms) - min(bottoms) <= 1.5
    page.keyboard.press("Escape")
    page.wait_for_function("document.activeElement?.id === 'files-btn'")

    if min(viewport) <= 640:
        open_conversations.click()
        page.wait_for_function(
            "document.querySelector('#chat-sidebar')?.getBoundingClientRect().left >= -0.5"
        )
        settings = _open_settings(page)
        page.wait_for_function(
            "document.querySelector('.settings-dialog')?.getBoundingClientRect().left >= -0.5"
        )
        _assert_surface_owns_viewport_layer(page, ".settings-dialog")
        settings_box = settings.bounding_box()
        assert settings_box is not None
        assert settings_box["width"] == pytest.approx(viewport[0], abs=1)


@pytest.mark.e2e
def test_mobile_shell_keeps_primary_actions_reachable(
    page: Page,
) -> None:
    _install_conversation_routes(page)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto("/web/")
    page.locator("[aria-current='page']").wait_for()
    close = page.get_by_role("button", name="Close conversations")
    if close.is_visible():
        close.click()
        expect(page.locator("#chat-sidebar")).to_be_hidden()

    expect(page.locator(".topbar-scope-label")).to_be_hidden()
    files = page.get_by_role("button", name="Files", exact=True)
    expect(files).to_be_visible()
    expect(files.locator(".files-button-label")).to_be_hidden()
    expect(files.locator(".files-button-icon")).to_be_visible()
    for control in (
        page.get_by_role("button", name="Open conversations"),
        page.get_by_role("button", name="Choose search workspaces"),
        files,
        page.get_by_role("button", name="Appearance"),
        page.get_by_role("button", name="Attach files"),
        page.get_by_role("button", name="Send"),
    ):
        _assert_touch_target(control)

    page.get_by_role("button", name="Choose search workspaces").click()
    workspace_popover = page.get_by_role("dialog", name="Workspaces")
    workspace_popover.wait_for()
    for control in workspace_popover.locator("button").all():
        _assert_touch_target(control)
    page.keyboard.press("Escape")

    page.get_by_role("button", name="Appearance").click()
    for control in page.locator("#theme-menu button").all():
        _assert_touch_target(control)
    page.keyboard.press("Escape")

    page.get_by_role("button", name="Open conversations").click()
    page.wait_for_function(
        "document.querySelector('#chat-sidebar')?.getBoundingClientRect().left >= -0.5"
    )
    _assert_surface_owns_viewport_layer(page, "#chat-sidebar")
    actions = page.get_by_role("button", name="Conversation actions").first
    for control in (
        page.get_by_role("button", name="New chat"),
        page.get_by_role("button", name="Close conversations"),
        page.locator(".conversation-select").first,
        actions,
    ):
        _assert_touch_target(control)
    actions.click()
    for control in page.get_by_role("menuitem").all():
        _assert_touch_target(control)
    page.keyboard.press("Escape")

    page.get_by_role("button", name="Close conversations").click()
    page.wait_for_function(
        "document.querySelector('#chat-sidebar')?.getBoundingClientRect().right <= 0.5"
    )

    files.click()
    panel = page.locator("#panel")
    panel.wait_for()
    _assert_surface_owns_viewport_layer(page, "#panel")
    for control in (
        panel.get_by_role("button", name="Close panel"),
        panel.get_by_role("button", name="Choose files"),
        panel.get_by_role("button", name="Choose folder"),
        panel.locator("dl-ingest-target").get_by_role("button"),
    ):
        _assert_touch_target(control)


@pytest.mark.e2e
@pytest.mark.parametrize(
    "viewport",
    [(320, 568), (390, 500), (844, 390)],
    ids=["small-phone", "reduced-height", "phone-landscape"],
)
def test_compact_dynamic_viewport_keeps_shell_and_composer_reachable(
    page: Page, viewport: tuple[int, int]
) -> None:
    _install_conversation_routes(page)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto("/web/")
    page.locator("[aria-current='page']").wait_for()
    close = page.get_by_role("button", name="Close conversations")
    if close.is_visible():
        close.click()
        page.wait_for_function(
            "document.querySelector('#chat-sidebar')?.getBoundingClientRect().right <= 0.5"
        )
    page.get_by_role("textbox", name="Message").focus()

    page.set_viewport_size({"width": viewport[0], "height": viewport[1]})
    page.wait_for_function(
        "size => document.querySelector('#app')?.getBoundingClientRect().height === size.height",
        arg={"height": viewport[1]},
    )
    layout = page.locator("#app").evaluate(
        """element => {
            const rect = node => {
                const box = node.getBoundingClientRect();
                return {
                    width: box.width,
                    height: box.height,
                    top: box.top,
                    right: box.right,
                    bottom: box.bottom,
                };
            };
            return {
                app: rect(element),
                topbar: rect(document.querySelector('.topbar')),
                composer: rect(document.querySelector('#composer')),
                send: rect(document.querySelector('.composer-send')),
            };
        }"""
    )
    assert layout["app"]["width"] == pytest.approx(viewport[0], abs=1), layout
    assert layout["app"]["height"] == pytest.approx(viewport[1], abs=1), layout
    assert layout["topbar"]["top"] >= -0.5, layout
    assert layout["composer"]["bottom"] <= viewport[1] + 0.5, layout
    assert layout["composer"]["top"] >= layout["topbar"]["bottom"], layout
    assert layout["send"]["right"] <= viewport[0] + 0.5, layout
    assert layout["send"]["bottom"] <= viewport[1] + 0.5, layout


@pytest.mark.e2e
def test_resizing_open_files_panel_to_compact_locks_controls_but_not_scroll(page: Page) -> None:
    _install_conversation_routes(page)
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto("/web/")
    page.locator("[aria-current='page']").wait_for()
    page.get_by_role("button", name="Files", exact=True).click()

    page.set_viewport_size({"width": 900, "height": 800})
    page.wait_for_function(
        "document.querySelector('#panel')?.getAttribute('aria-modal') === 'true'"
    )

    assert page.locator("#panel").get_attribute("aria-modal") == "true"
    assert page.locator("dl-chat-feature").evaluate("element => element.inert") is False
    assert page.locator("#chat-messages").evaluate("element => element.inert") is True
    assert page.locator("dl-chat-composer").evaluate("element => element.inert") is True
    outer_split = page.locator("#panel-split").bounding_box()
    primary_app = page.locator(".app-shell").bounding_box()
    panel = page.locator("#panel").bounding_box()
    assert outer_split is not None
    assert primary_app is not None
    assert panel is not None
    assert primary_app["width"] == pytest.approx(outer_split["width"], abs=1)
    assert panel["width"] == pytest.approx(420, abs=1)
    assert panel["x"] > outer_split["x"]


@pytest.mark.e2e
def test_conversation_split_is_pointer_resizable(page: Page) -> None:
    _install_conversation_routes(page)
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto("/web/")
    page.locator("[aria-current='page']").wait_for()
    _wait_for_shell_settled(page)

    split = page.locator("#conversation-split")
    handle = split.get_by_role("separator", name="Resize conversations")
    handle.wait_for(state="visible")
    assert split.get_attribute("disabled") is None
    assert split.get_attribute("data-collapsed") is None
    before = page.locator("#chat-sidebar").evaluate(
        "element => element.getBoundingClientRect().width"
    )
    box = handle.bounding_box()
    assert box is not None and box["width"] >= 1 and box["height"] > 100
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + 120)
    page.mouse.down()
    page.wait_for_function("document.body.hasAttribute('data-resizing')")
    page.mouse.move(box["x"] + 80, box["y"] + 120, steps=8)
    page.mouse.up()
    page.wait_for_function("!document.body.hasAttribute('data-resizing')")
    after = page.locator("#chat-sidebar").evaluate(
        "element => element.getBoundingClientRect().width"
    )
    assert after > before
    assert 240 <= after <= 360
    stored = int(page.evaluate("localStorage.getItem('dlightrag-conversation-sidebar-width')"))
    assert stored == pytest.approx(after, abs=2)


@pytest.mark.e2e
def test_wide_panel_effective_width_tracks_sidebar_and_viewport_transitions(page: Page) -> None:
    _install_conversation_routes(page)
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto("/web/")
    page.locator("[aria-current='page']").wait_for()

    page.get_by_role("button", name="Collapse conversations").click()
    page.wait_for_function("!document.body.classList.contains('conversation-sidebar-open')")
    page.get_by_role("button", name="Files", exact=True).click()
    page.wait_for_function("document.querySelector('#panel')?.classList.contains('open')")
    _wait_for_shell_settled(page)
    assert page.locator(".panel-resize-handle").count() == 0
    split = page.locator("#panel-split")
    handle = split.get_by_role("separator", name="Resize side panel")
    handle_box = handle.bounding_box()
    assert handle_box is not None
    page.mouse.move(handle_box["x"] + handle_box["width"] / 2, 180)
    page.mouse.down()
    page.wait_for_function("document.body.hasAttribute('data-resizing')")
    page.mouse.move(480, 180, steps=8)
    page.mouse.up()
    page.wait_for_function("!document.body.hasAttribute('data-resizing')")

    def shell_geometry() -> dict[str, float]:
        return page.evaluate(
            """() => {
                const rect = selector => document.querySelector(selector).getBoundingClientRect();
                const sidebar = rect('#chat-sidebar');
                const composer = rect('#composer');
                const panel = rect('#panel');
                return {
                    sidebarWidth: sidebar.width,
                    composerX: composer.x,
                    composerWidth: composer.width,
                    composerRight: composer.right,
                    panelX: panel.x,
                    panelWidth: panel.width,
                    effectiveWidth: parseFloat(
                        getComputedStyle(document.documentElement).getPropertyValue('--panel-width')
                    ),
                };
            }"""
        )

    collapsed = shell_geometry()
    assert collapsed["panelWidth"] == pytest.approx(919, abs=1)
    assert collapsed["effectiveWidth"] == pytest.approx(collapsed["panelWidth"], abs=1)
    assert collapsed["composerWidth"] == pytest.approx(520, abs=1)
    assert collapsed["composerRight"] == pytest.approx(collapsed["panelX"], abs=1)
    persisted_collapsed = int(page.evaluate("localStorage.getItem('dlightrag-panel-width')"))
    assert persisted_collapsed == pytest.approx(collapsed["effectiveWidth"], abs=1)

    page.get_by_role("button", name="Open conversations").click()
    page.wait_for_function("document.body.classList.contains('conversation-sidebar-open')")
    _wait_for_shell_settled(page)
    expanded = shell_geometry()
    conversation_divider = 1
    panel_divider = 1
    assert expanded["composerX"] == pytest.approx(
        expanded["sidebarWidth"] + conversation_divider, abs=1
    )
    assert expanded["composerWidth"] == pytest.approx(520, abs=1)
    assert expanded["panelWidth"] == pytest.approx(
        1440
        - expanded["sidebarWidth"]
        - expanded["composerWidth"]
        - conversation_divider
        - panel_divider,
        abs=1,
    )
    assert expanded["composerRight"] == pytest.approx(expanded["panelX"], abs=1)
    assert expanded["effectiveWidth"] == pytest.approx(expanded["panelWidth"], abs=1)
    assert page.evaluate("localStorage.getItem('dlightrag-panel-width')") == str(
        persisted_collapsed
    )

    page.set_viewport_size({"width": 1280, "height": 820})
    _wait_for_shell_settled(page)
    narrower = shell_geometry()
    # The one-pixel owned divider shares subpixels with adjacent tracks.
    assert narrower["composerWidth"] >= 519
    assert narrower["composerRight"] == pytest.approx(narrower["panelX"], abs=1)
    assert narrower["effectiveWidth"] == pytest.approx(narrower["panelWidth"], abs=1)

    page.set_viewport_size({"width": 1440, "height": 900})
    _wait_for_shell_settled(page)
    restored = shell_geometry()
    assert restored["composerWidth"] >= 519
    assert restored["composerRight"] == pytest.approx(restored["panelX"], abs=1)
    assert restored["effectiveWidth"] == pytest.approx(restored["panelWidth"], abs=1)

    page.get_by_role("button", name="Collapse conversations").click()
    page.wait_for_function("!document.body.classList.contains('conversation-sidebar-open')")
    _wait_for_shell_settled(page)
    recollapsed = shell_geometry()
    assert recollapsed["panelWidth"] == pytest.approx(persisted_collapsed, abs=1)
    assert recollapsed["composerWidth"] == pytest.approx(520, abs=1)
    assert recollapsed["composerRight"] == pytest.approx(recollapsed["panelX"], abs=1)

    handle.focus()
    handle.press("ArrowRight")
    page.wait_for_function("localStorage.getItem('dlightrag-panel-width') !== '920'")
    keyboard_resized = shell_geometry()
    assert keyboard_resized["panelWidth"] < recollapsed["panelWidth"]
    persisted_width = int(page.evaluate("localStorage.getItem('dlightrag-panel-width')"))
    assert persisted_width == pytest.approx(keyboard_resized["effectiveWidth"], abs=1)

    # Enter is the window splitter's collapse key: the panel puts itself away and the width it had
    # stays the one it comes back at, so the zero is never stored. The sash leaves with the panel,
    # so focus goes to the control that opens it again, and Enter there brings the width back.
    handle.press("Enter")
    _wait_for_shell_settled(page)
    after_enter = shell_geometry()
    assert after_enter["panelWidth"] == 0
    assert page.evaluate("document.querySelector('#inspector').classList.contains('open')") is False
    assert page.evaluate("localStorage.getItem('dlightrag-panel-width')") == str(persisted_width)
    assert page.evaluate("document.activeElement?.id") == "files-btn"

    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelector('#panel')?.classList.contains('open')")
    _wait_for_shell_settled(page)
    restored_by_enter = shell_geometry()
    assert restored_by_enter["panelWidth"] == pytest.approx(persisted_width, abs=1)
    assert restored_by_enter["effectiveWidth"] == pytest.approx(persisted_width, abs=1)

    page.get_by_role("button", name="Close panel").click()
    page.get_by_role("button", name="Files", exact=True).click()
    page.wait_for_timeout(50)
    reopened = shell_geometry()
    assert reopened["panelWidth"] == pytest.approx(persisted_width, abs=1)


@pytest.mark.e2e
def test_split_panel_supports_touch_resize(page: Page) -> None:
    _install_conversation_routes(page)
    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto("/web/")
    page.locator("[aria-current='page']").wait_for()
    page.get_by_role("button", name="Collapse conversations").click()
    page.get_by_role("button", name="Files", exact=True).click()

    divider = page.locator("#panel-split").get_by_role("separator", name="Resize side panel")
    divider.evaluate(
        """element => element.dispatchEvent(new PointerEvent('pointerdown', {
            bubbles: true, cancelable: true, button: 0,
            clientX: 1020, clientY: 180, pointerId: 1, pointerType: 'touch',
        }))"""
    )
    page.wait_for_function("document.body.hasAttribute('data-resizing')")
    divider.evaluate(
        """element => element.dispatchEvent(new PointerEvent('pointermove', {
            bubbles: true, clientX: 480, clientY: 180,
            pointerId: 1, pointerType: 'touch',
        }))"""
    )
    page.wait_for_timeout(50)
    divider.evaluate(
        """element => element.dispatchEvent(new PointerEvent('pointerup', {
            bubbles: true, clientX: 480, clientY: 180,
            pointerId: 1, pointerType: 'touch',
        }))"""
    )
    page.wait_for_function("!document.body.hasAttribute('data-resizing')")
    panel = page.locator("#panel").bounding_box()
    assert panel is not None
    assert panel["width"] > 800
    assert int(page.evaluate("localStorage.getItem('dlightrag-panel-width')")) > 800


@pytest.mark.e2e
def test_attachment_only_does_not_enable_send(page: Page) -> None:
    _install_conversation_routes(page)
    page.goto("/web/")
    page.locator("[aria-current='page']").wait_for()

    send = page.get_by_role("button", name="Send")
    assert send.is_disabled()
    page.locator("#attachment-input").set_input_files(
        files={
            "name": "only-image.png",
            "mimeType": "image/png",
            "buffer": b"\x89PNG\r\n\x1a\n",
        }
    )
    page.wait_for_function("document.querySelector('#thumbnail-strip')?.children.length === 1")
    assert send.is_disabled()
    page.get_by_role("textbox", name="Message").fill("  ")
    assert send.is_disabled()
    page.get_by_role("textbox", name="Message").fill("Question")
    assert send.is_enabled()


@pytest.mark.e2e
def test_offscreen_history_loads_lazy_thumbnails_and_original_only_on_lightbox(
    page: Page,
    e2e_conversation_service: Any,
) -> None:
    turn_count = 40
    conversation_id = e2e_conversation_service.seed_image_history(turn_count=turn_count)
    thumbnail_requests: list[str] = []
    original_requests: list[str] = []

    def record_image_request(request) -> None:
        path = urlparse(request.url).path
        # Stored bytes are addressed by the run that registered them, never by the
        # conversation, and every kind shares one resource address.
        if not path.startswith("/web/api/runs/") or "/resources/" not in path:
            return
        if path.endswith("/thumbnail"):
            thumbnail_requests.append(path)
        else:
            original_requests.append(path)

    page.on("request", record_image_request)
    page.set_viewport_size({"width": 1440, "height": 720})
    page.goto(f"/web/conversations/{conversation_id}")
    history_buttons = page.locator(
        "#chat-messages button[aria-label^='Open Turn '][aria-label$=', attachment 1']"
    )
    history_images = history_buttons.locator("img")
    page.wait_for_function(
        "count => Array.from(document.querySelectorAll('#chat-messages button'))"
        ".filter(button => button.getAttribute('aria-label')?.startsWith('Open Turn '))"
        ".filter(button => button.getAttribute('aria-label')?.endsWith(', attachment 1')).length === count",
        arg=turn_count,
    )
    page.wait_for_timeout(500)

    assert original_requests == []
    assert 0 < len(thumbnail_requests) < turn_count
    assert (
        history_images.evaluate_all(
            "images => images.filter(image => image.naturalWidth > 0).length"
        )
        > 0
    )
    history_buttons.last.click()
    page.locator("#image-lightbox[aria-hidden='false']").wait_for()
    page.wait_for_function("document.querySelector('#image-lightbox img')?.naturalWidth > 0")

    assert len(original_requests) == 1


@pytest.mark.e2e
def test_pending_document_is_an_unsaved_draft_and_clears_on_switch(page: Page) -> None:
    _install_conversation_routes(page)
    page.goto("/web/")
    page.locator("[aria-current='page']").wait_for()

    # Attaching a document (no text) shows a compact chip in the shared strip.
    page.locator("#attachment-input").set_input_files(
        files={
            "name": "notes.pdf",
            "mimeType": "application/pdf",
            "buffer": b"%PDF-1.4 draft document",
        }
    )
    chip = page.locator('#thumbnail-strip [data-document-attachment="true"]')
    chip.wait_for()
    assert chip.count() == 1

    # Switching conversations must treat the pending document as an unsaved draft.
    page.get_by_role("button", name="New chat").click()
    dialog = page.get_by_role("dialog", name="Discard draft?")
    dialog.wait_for()
    dialog.get_by_role("button", name="Discard and continue").click()

    # Discarding the draft clears the pending document from the strip.
    page.wait_for_function(
        "document.querySelectorAll("
        "'#thumbnail-strip [data-document-attachment=\"true\"]').length === 0"
    )
    assert chip.count() == 0
