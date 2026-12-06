# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Web-only routes for Web Push subscriptions, service worker, and manifest (ADR 0131 Decision 12).

Writes carry the Web's double-submit CSRF token enforced by ``WebAuthMiddleware``. The service
worker lives at ``/web/sw.js`` so its scope is ``/web/``; the manifest lives at
``/web/manifest.webmanifest`` for iOS Home Screen installation.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from dlightrag.adapters.http.browser.deps import get_application
from dlightrag.adapters.http.browser.static_files import APP_DIR
from dlightrag.adapters.http.errors import invalid_request
from dlightrag.application.access.principal import UserContext
from dlightrag.application.notices.push import PushDisabledError, PushEndpointError

router = APIRouter(prefix="/push")
assets_router = APIRouter()

_NO_CACHE_HEADERS = {
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Pragma": "no-cache",
    "Expires": "0",
}


class PushSubscriptionKeysInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    p256dh: str = Field(min_length=1, max_length=256)
    auth: str = Field(min_length=1, max_length=128)


class PushSubscriptionInput(BaseModel):
    """Browser PushSubscription JSON plus the reader's current locale."""

    model_config = ConfigDict(extra="forbid")

    endpoint: str = Field(min_length=1, max_length=2048)
    keys: PushSubscriptionKeysInput
    locale: str = Field(default="en", max_length=32)


class PushUnsubscribeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    endpoint: str = Field(min_length=1, max_length=2048)


def _user(request: Request) -> UserContext:
    user = getattr(request.state, "user_context", None)
    if isinstance(user, UserContext):
        return user
    return UserContext(user_id="anonymous", auth_mode="none")


def _origin_for_request(request: Request) -> str:
    origin = request.headers.get("Origin")
    if origin:
        return origin
    return f"{request.url.scheme}://{request.url.netloc}"


@assets_router.get("/sw.js", response_class=FileResponse)
async def service_worker() -> FileResponse:
    """Serve the Web Push service worker at ``/web/sw.js`` (scoped to ``/web/``)."""
    path = APP_DIR / "sw.js"
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail="Web service worker is unavailable; run the frontend build",
        )
    return FileResponse(
        path,
        media_type="application/javascript; charset=utf-8",
        headers=_NO_CACHE_HEADERS,
    )


@assets_router.get("/manifest.webmanifest", response_class=FileResponse)
async def web_manifest() -> FileResponse:
    """Serve the Web application manifest for Home Screen installation."""
    path = APP_DIR / "manifest.webmanifest"
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail="Web manifest is unavailable; run the frontend build",
        )
    return FileResponse(
        path,
        media_type="application/manifest+json; charset=utf-8",
        headers={"Cache-Control": "no-cache"},
    )


@router.put("/subscription")
async def put_push_subscription(
    request: Request,
    body: PushSubscriptionInput,
) -> dict[str, Any]:
    """Register or renew the caller's Web Push subscription for this browser."""
    push = get_application(request).push
    try:
        subscription_id = await push.register_subscription(
            user=_user(request),
            endpoint=body.endpoint,
            p256dh=body.keys.p256dh,
            auth=body.keys.auth,
            locale=body.locale,
            origin=_origin_for_request(request),
        )
    except PushDisabledError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    except PushEndpointError as exc:
        raise invalid_request(str(exc), "body", "endpoint") from None
    return {"subscription_id": subscription_id}


@router.delete("/subscription", status_code=status.HTTP_204_NO_CONTENT)
async def delete_push_subscription(
    request: Request,
    body: PushUnsubscribeInput,
) -> None:
    """Remove the caller's Web Push subscription for this browser."""
    push = get_application(request).push
    try:
        await push.unregister_subscription(user=_user(request), endpoint=body.endpoint)
    except PushEndpointError as exc:
        raise invalid_request(str(exc), "body", "endpoint") from None


__all__ = ["assets_router", "router"]
