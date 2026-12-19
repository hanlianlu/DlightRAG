# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Web Push HTTP routes, CSRF enforcement, and static PWA assets (ADR 0131 Decision 12)."""

from __future__ import annotations

import base64
import datetime
import json
import os
from pathlib import Path
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from dlightrag.adapters.http.browser.auth import CSRF_HEADER, WEB_CSRF_COOKIE
from dlightrag.adapters.http.server import create_app
from dlightrag.adapters.web_push import PyWebPushKeyGenerator
from dlightrag.application.config.sections import DEFAULT_PUSH_ENDPOINT_HOSTS, DlightragConfig
from dlightrag.application.notices.core_types import CORE_TYPES
from dlightrag.application.notices.push import PushSendResult, PushService
from dlightrag.application.notices.registry import NoticeRegistry
from dlightrag.application.notices.settings import NoticesSettings
from dlightrag.engine.credential_cipher import CredentialCipher
from tests.support.application_double import application_double
from tests.support.config_helpers import mutate_config
from tests.support.standing import age_of
from tests.unit.test_web_push import (
    _FakeKeyStore,
    _FakeSubStore,
    _RecordingTransport,
    _RoleAccessControl,
)

_SECRET = "test-only-web-push-jwt-key-32!!!"
_TEAM = "https://team.cloudflareaccess.com"
_ALICE = "alice@example.com"


def _make_cipher() -> CredentialCipher:
    key = base64.urlsafe_b64encode(os.urandom(32)).decode("ascii")
    return CredentialCipher(SecretStr(json.dumps({"active": "k1", "keys": {"k1": key}})))


def _sub_keys() -> dict[str, str]:
    priv = ec.generate_private_key(ec.SECP256R1())
    pub = priv.public_key().public_bytes(
        encoding=serialization.Encoding.X962,
        format=serialization.PublicFormat.UncompressedPoint,
    )
    return {
        "p256dh": base64.urlsafe_b64encode(pub).decode("ascii").rstrip("="),
        "auth": base64.urlsafe_b64encode(os.urandom(16)).decode("ascii").rstrip("="),
    }


def _as(email: str, client: AsyncClient | None = None) -> dict[str, str]:
    claims = {
        "iss": _TEAM,
        "sub": email,
        "email": email,
        "exp": datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=1),
    }
    headers = {"Authorization": f"Bearer {jwt.encode(claims, _SECRET, algorithm='HS256')}"}
    if client is not None and (token := client.cookies.get(WEB_CSRF_COOKIE)):
        headers[CSRF_HEADER] = token
    return headers


def _build_app(
    test_config: DlightragConfig,
    *,
    push_enabled: bool = True,
) -> tuple[Any, PushService, _FakeSubStore]:
    mutate_config(test_config, "access.auth_mode", "jwt")
    mutate_config(test_config, "access.jwt_verification_key", _SECRET)

    keys = _FakeKeyStore()
    subs = _FakeSubStore()

    async def settings() -> NoticesSettings:
        return NoticesSettings(push=push_enabled)

    push_service = PushService(
        keys=keys,
        subscriptions=subs,
        registry=NoticeRegistry(CORE_TYPES),
        access=_RoleAccessControl(admin_role=None),
        settings=settings,
        cipher=_make_cipher(),
        transport=_RecordingTransport(PushSendResult(kind="sent")),
        key_generator=PyWebPushKeyGenerator(),
        allowed_hosts=DEFAULT_PUSH_ENDPOINT_HOSTS,
        standing_age=age_of(30),
    )
    app_double = application_double(test_config, push=push_service)
    app = create_app()
    app.state.config = test_config
    app.state.application = app_double
    return app, push_service, subs


@pytest.mark.asyncio
async def test_push_subscription_routes_csrf_and_allowlist(test_config: DlightragConfig) -> None:
    app, push_service, subs = _build_app(test_config, push_enabled=True)
    vapid = await push_service.ensure_vapid_key()
    assert vapid is not None

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="https://test.example.com") as client:
        # Acquire CSRF cookie via a GET.
        get_resp = await client.get("/web/api/notices/summary", headers=_as(_ALICE))
        # Summary may fail if notices wasn't wired; CSRF cookie is still issued on any /web GET.
        assert WEB_CSRF_COOKIE in client.cookies or get_resp.status_code in (200, 500)

        # Acquire CSRF cookie via /web/notices page if needed.
        if WEB_CSRF_COOKIE not in client.cookies:
            await client.get("/web/notices", headers=_as(_ALICE))

        payload = {
            "endpoint": "https://fcm.googleapis.com/fcm/send/dev-1",
            "keys": _sub_keys(),
            "locale": "en",
        }

        # Missing CSRF header is refused (403).
        no_csrf = await client.put(
            "/web/api/push/subscription",
            headers={**_as(_ALICE), "Origin": "https://test.example.com"},
            json=payload,
        )
        assert no_csrf.status_code == 403

        # Valid PUT registers subscription.
        ok = await client.put(
            "/web/api/push/subscription",
            headers={**_as(_ALICE, client), "Origin": "https://test.example.com"},
            json=payload,
        )
        assert ok.status_code == 200
        assert "subscription_id" in ok.json()
        assert len(subs.subs) == 1

        # Disallowed host is refused with 422 and never stored.
        bad = await client.put(
            "/web/api/push/subscription",
            headers={**_as(_ALICE, client), "Origin": "https://test.example.com"},
            json={**payload, "endpoint": "https://evil.example.com/push/1"},
        )
        assert bad.status_code == 422
        assert len(subs.subs) == 1

        # DELETE removes the subscription.
        deleted = await client.request(
            "DELETE",
            "/web/api/push/subscription",
            headers={**_as(_ALICE, client), "Origin": "https://test.example.com"},
            json={"endpoint": payload["endpoint"]},
        )
        assert deleted.status_code == 204
        assert len(subs.subs) == 0


@pytest.mark.asyncio
async def test_push_disabled_returns_503(test_config: DlightragConfig) -> None:
    app, _push_service, _subs = _build_app(test_config, push_enabled=False)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="https://test.example.com") as client:
        await client.get("/web/notices", headers=_as(_ALICE))
        resp = await client.put(
            "/web/api/push/subscription",
            headers={**_as(_ALICE, client), "Origin": "https://test.example.com"},
            json={
                "endpoint": "https://fcm.googleapis.com/fcm/send/dev-1",
                "keys": _sub_keys(),
                "locale": "en",
            },
        )
        assert resp.status_code == 503


@pytest.mark.asyncio
async def test_sw_and_manifest_routes(
    test_config: DlightragConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlightrag.adapters.http.browser.routes import push as push_routes

    (tmp_path / "sw.js").write_text("// sw", encoding="utf-8")
    (tmp_path / "manifest.webmanifest").write_text(
        '{"name":"DlightRAG","start_url":"/web/","scope":"/web/","display":"standalone"}',
        encoding="utf-8",
    )
    monkeypatch.setattr(push_routes, "APP_DIR", tmp_path)

    app, _push_service, _subs = _build_app(test_config, push_enabled=True)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="https://test.example.com") as client:
        sw = await client.get("/web/sw.js")
        assert sw.status_code == 200
        assert "javascript" in sw.headers["content-type"]
        assert "no-store" in sw.headers["cache-control"]

        manifest = await client.get("/web/manifest.webmanifest")
        assert manifest.status_code == 200
        assert "manifest+json" in manifest.headers["content-type"]
        assert manifest.json()["scope"] == "/web/"
