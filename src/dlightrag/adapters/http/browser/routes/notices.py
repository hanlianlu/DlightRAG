# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Web-only routes for the Notices inbox (ADR 0042 §5).

The inbox is Web-only: its reads list the signed-in owner's Notices and, for a caller holding
``deployment_notices.read``, the deployment's, rendered server-side in the reader's locale. Its
writes carry the Web's double-submit CSRF token enforced by ``WebAuthMiddleware``. The page route
``/web/notices/{notice_id}`` loads the application shell and opens the inbox on that Notice.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from dlightrag.adapters.http.browser.app_shell import app_html_response
from dlightrag.adapters.http.browser.deps import get_application
from dlightrag.adapters.http.errors import invalid_request
from dlightrag.application.access.control import AccessSubject
from dlightrag.application.notices.model import TARGET_REF_MAX_CHARS, TargetKind
from dlightrag.application.notices.service import PAGE_DEFAULT, PAGE_MAX, NoticeView
from dlightrag.application.opaque_cursor import format_utc_timestamp

router = APIRouter(prefix="/notices")
page_router = APIRouter()


class MarkAllReadInput(BaseModel):
    """Mark every open Notice up to the newest opening the reader's listing showed as read."""

    model_config = ConfigDict(extra="forbid")

    up_to_opened_seq: int = Field(ge=0)


class MarkTargetReadInput(BaseModel):
    """Mark every open Notice pointing at one viewed target (such as a conversation) as read."""

    model_config = ConfigDict(extra="forbid")

    kind: TargetKind
    ref: str = Field(min_length=1, max_length=TARGET_REF_MAX_CHARS)


def _user(request: Request) -> AccessSubject:
    return getattr(request.state, "user_context", None)


def _parse_cursor(cursor: str | None) -> int | None:
    if cursor is None:
        return None
    if not cursor.isdigit():
        raise invalid_request("cursor must be a positive integer", "query", "cursor")
    value = int(cursor)
    if value <= 0:
        raise invalid_request("cursor must be a positive integer", "query", "cursor")
    return value


def _notice_payload(view: NoticeView) -> dict[str, Any]:
    notice = view.notice
    return {
        "notice_id": notice.notice_id,
        "type": notice.type,
        "audience": str(notice.audience.kind),
        "severity": str(notice.severity),
        "title": view.title,
        "body": view.body,
        "target": None if notice.target is None else notice.target.to_json(),
        "resolution": str(view.resolution),
        "opened_seq": notice.opened_seq,
        "opened_at": format_utc_timestamp(notice.opened_at),
        "last_raised_at": format_utc_timestamp(notice.last_raised_at),
        "occurrences": notice.occurrences,
        "resolved_at": None
        if notice.resolved_at is None
        else format_utc_timestamp(notice.resolved_at),
        "read": view.read,
    }


@page_router.get("/notices", response_class=FileResponse)
async def notices_page() -> FileResponse:
    """Load the Web application and let it open the Notices inbox."""
    return app_html_response("index.html")


@page_router.get("/notices/{notice_id}", response_class=FileResponse)
async def notice_page(notice_id: str) -> FileResponse:
    """Load the Web application and let it open the inbox on this Notice."""
    return app_html_response("index.html")


@router.get("")
async def list_notices(
    request: Request,
    state: Annotated[Literal["open", "resolved"], Query()] = "open",
    locale: Annotated[str, Query(max_length=32)] = "en",
    cursor: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
    limit: Annotated[int, Query(ge=1, le=PAGE_MAX)] = PAGE_DEFAULT,
) -> dict[str, Any]:
    """List the reader's open or resolved Notices, newest opening first, in their locale."""
    before_seq = _parse_cursor(cursor)
    notices_service = get_application(request).notices
    reader = await notices_service.reader(_user(request))
    views, next_before_seq = await notices_service.list_page(
        reader,
        resolved=state == "resolved",
        locale=locale or "en",
        limit=limit,
        before_seq=before_seq,
    )
    return {
        "notices": [_notice_payload(view) for view in views],
        "next_cursor": None if next_before_seq is None else str(next_before_seq),
    }


@router.get("/summary")
async def notices_summary(request: Request) -> dict[str, Any]:
    """Unread open Notice counts by severity for the sidebar badge."""
    notices_service = get_application(request).notices
    reader = await notices_service.reader(_user(request))
    unread = await notices_service.summary(reader)
    return {
        "unread": {
            "action": unread.action,
            "alert": unread.alert,
            "info": unread.info,
        }
    }


@router.post("/read", status_code=status.HTTP_204_NO_CONTENT)
async def mark_all_notices_read(request: Request, body: MarkAllReadInput) -> None:
    """Mark every open Notice up to the newest opening the listing showed as read."""
    notices_service = get_application(request).notices
    reader = await notices_service.reader(_user(request))
    await notices_service.mark_all_read(reader, up_to_seq=body.up_to_opened_seq)


@router.post("/read-target")
async def mark_target_notices_read(request: Request, body: MarkTargetReadInput) -> dict[str, Any]:
    """Mark open Notices pointing at one viewed target as read and return updated unread counts."""
    notices_service = get_application(request).notices
    reader = await notices_service.reader(_user(request))
    unread = await notices_service.mark_target_read(reader, kind=body.kind, ref=body.ref)
    return {
        "unread": {
            "action": unread.action,
            "alert": unread.alert,
            "info": unread.info,
        }
    }


@router.post("/{notice_id}/read", status_code=status.HTTP_204_NO_CONTENT)
async def mark_notice_read(notice_id: str, request: Request) -> None:
    """Mark one Notice read for this reader; 404 if the reader cannot see it."""
    notices_service = get_application(request).notices
    reader = await notices_service.reader(_user(request))
    await notices_service.mark_read(reader, notice_id)


@router.post("/{notice_id}/done", status_code=status.HTTP_204_NO_CONTENT)
async def mark_notice_done(notice_id: str, request: Request) -> None:
    """Resolve a reader-resolved Notice; 409 for a producer-resolved one; 404 if unseen."""
    notices_service = get_application(request).notices
    reader = await notices_service.reader(_user(request))
    await notices_service.done(reader, notice_id)


__all__ = ["page_router", "router"]
