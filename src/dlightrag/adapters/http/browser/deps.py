"""FastAPI dependency injection for authenticated browser routes."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

from fastapi import Cookie, HTTPException, Request
from starlette.requests import HTTPConnection

from dlightrag.adapters.http.application import get_application
from dlightrag.application.access.control import AccessDeniedError
from dlightrag.application.access.workspaces import (
    AccessGate,
    WorkspaceRecord,
)
from dlightrag.application.skills import reader_view
from dlightrag.engine.agent.skill_protection import ReaderView

if TYPE_CHECKING:
    from dlightrag.application.live_browser.service import LiveBrowserService
    from dlightrag.application.web_conversations.service import WebConversationService


def get_workspace(
    request: Request,
    dlightrag_workspace: str | None = Cookie(default=None),
) -> str:
    """Read the current workspace from its cookie, else the configured deployment one.

    The cookie is browser state, not a request: one that names no canonical
    workspace falls back to the deployment's rather than failing every route.
    """
    from dlightrag.application.corpus_admin.errors import WorkspaceNameError
    from dlightrag.application.corpus_admin.service import workspace_id_for_name

    if dlightrag_workspace:
        try:
            return workspace_id_for_name(dlightrag_workspace)
        except WorkspaceNameError:
            pass
    return get_application(request).config.deployment.workspace_id


def get_web_conversation_service(request: Request) -> WebConversationService:
    """Return the typed Web service through the Application lifetime guard."""
    return get_application(request).web_conversations


def get_live_browser_service(connection: HTTPConnection) -> LiveBrowserService:
    """Return the typed live browser use case through the Application lifetime guard.

    It is present wherever the Web surface is, whether or not the deployment composes an
    Agent Browser: with none, opening a session is refused as ``not_configured``. The
    connection is the request or the socket, because the live preview is served over both.
    """
    return get_application(connection).live_browser


def web_actor(request: Request) -> str:
    """Who an administrative change is recorded against: the signed-in user's id."""
    user = getattr(request.state, "user_context", None)
    return str(getattr(user, "user_id", None) or "anonymous")


def get_web_access_gate(request: Request) -> AccessGate:
    return AccessGate(
        get_application(request).access_control,
        getattr(request.state, "user_context", None),
    )


async def request_reader(request: Request) -> ReaderView:
    """What the signed-in caller is shown of a protected Skill's text (ADR 0046, ADR 0061).

    The one place a browser surface asks, so a page, a stream and an Inspector read of one caller
    agree: an administrator is shown the record as it stands, anyone else the placeholders.
    """
    application = get_application(request)
    return await reader_view(
        application.skill_protection,
        application.access_control,
        getattr(request.state, "user_context", None),
    )


async def enforce_web_access(request: Request, action: str, workspace: str | None) -> None:
    try:
        await get_web_access_gate(request).check(action, workspace=workspace)
    except AccessDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from None


async def filter_web_workspace_records(
    request: Request,
    action: str,
    records: Sequence[WorkspaceRecord],
) -> list[WorkspaceRecord]:
    return await get_web_access_gate(request).filter_workspace_records(action, records)
