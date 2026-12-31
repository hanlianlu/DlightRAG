# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""CSRF double-submit and origin hardening for state-changing web routes."""

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from starlette.types import Message

from dlightrag.adapters.http.browser.auth import (
    WEB_CSRF_COOKIE,
    WebAuthMiddleware,
    _has_exact_same_origin,
)
from dlightrag.application.config.sections import DlightragConfig

# HS256 wants a key of at least 32 bytes (RFC 7518 section 3.2).
_JWT_KEY = "test-only-csrf-jwt-key-32-bytes-long!"


def _bearer(cfg: DlightragConfig) -> str:
    return jwt.encode(
        {
            "sub": "user-1",
            "iss": "https://issuer.example.com",
            "exp": datetime.now(UTC) + timedelta(minutes=5),
        },
        _JWT_KEY,
        algorithm="HS256",
    )


def _app(cfg: DlightragConfig) -> FastAPI:
    app = FastAPI()
    app.add_middleware(WebAuthMiddleware, config_getter=lambda: cfg)

    @app.get("/web/")
    async def home(request: Request) -> dict[str, str]:
        return {"ok": "get"}

    @app.post("/web/")
    async def mutate(request: Request) -> dict[str, str]:
        return {"ok": "post"}

    @app.post("/web/login")
    async def login_route() -> dict[str, str]:
        return {"ok": "login"}

    return app


def _jwt_config() -> DlightragConfig:
    return DlightragConfig(  # pyright: ignore[reportCallIssue, reportArgumentType]
        access={
            "auth_mode": "jwt",
            "jwt_verification_key": _JWT_KEY,
        },
    )


def _client_with_session(cfg: DlightragConfig) -> tuple[TestClient, str, str]:
    """Return a client, its auth header, and the issued csrf token cookie value."""
    client = TestClient(_app(cfg))
    response = client.get("/web/", headers={"Authorization": f"Bearer {_bearer(cfg)}"})
    assert response.status_code == 200
    csrf_token = client.cookies.get(WEB_CSRF_COOKIE)
    assert csrf_token
    return client, f"Bearer {_bearer(cfg)}", csrf_token


class TestWebCsrfHardening:
    def test_get_issues_the_double_submit_cookie(self) -> None:
        client, _auth, csrf_token = _client_with_session(_jwt_config())
        assert csrf_token

    def test_mutation_without_header_is_rejected(self) -> None:
        client, auth, csrf_token = _client_with_session(_jwt_config())
        response = client.post("/web/", headers={"Authorization": auth})
        assert response.status_code == 403

    def test_mutation_with_matching_token_succeeds(self) -> None:
        client, auth, csrf_token = _client_with_session(_jwt_config())
        response = client.post(
            "/web/",
            headers={"Authorization": auth, "X-CSRF-Token": csrf_token},
        )
        assert response.status_code == 200
        assert response.json() == {"ok": "post"}

    def test_cookieless_scripted_client_is_left_to_bearer_credentials(self) -> None:
        client = TestClient(_app(_jwt_config()))
        response = client.post(
            "/web/", headers={"Authorization": f"Bearer {_bearer(_jwt_config())}"}
        )
        assert response.status_code == 200

    def test_cross_origin_mutation_is_rejected(self) -> None:
        client, auth, csrf_token = _client_with_session(_jwt_config())
        response = client.post(
            "/web/",
            headers={
                "Authorization": auth,
                "X-CSRF-Token": csrf_token,
                "Origin": "https://evil.example.com",
            },
        )
        assert response.status_code == 403
        assert response.json() == {
            "detail": "Cross-origin request rejected",
            "error_type": "auth",
            "error_kind": "cross_origin_rejected",
        }

    def test_same_origin_mutation_succeeds(self) -> None:
        client, auth, csrf_token = _client_with_session(_jwt_config())
        response = client.post(
            "/web/",
            headers={
                "Authorization": auth,
                "X-CSRF-Token": csrf_token,
                "Origin": "http://testserver",
            },
        )
        assert response.status_code == 200

    def test_login_post_rejects_cross_origin_browsers(self) -> None:
        client = TestClient(_app(_jwt_config()))
        response = client.post(
            "/web/login",
            data={"token": "anything", "next": "/web/"},
            headers={"Origin": "https://evil.example.com"},
        )
        assert response.status_code == 403
        assert response.json()["error_kind"] == "cross_origin_rejected"

    def test_logout_post_rejects_cross_origin_browsers(self) -> None:
        client = TestClient(_app(_jwt_config()))
        response = client.post(
            "/web/logout",
            headers={"Origin": "https://evil.example.com"},
        )
        assert response.status_code == 403


class TestWebCsrfInAuthNoneMode:
    @staticmethod
    def _none_app() -> FastAPI:
        cfg = DlightragConfig(  # pyright: ignore[reportCallIssue, reportArgumentType]
            access={"auth_mode": "none"},
        )
        app = FastAPI()
        app.add_middleware(WebAuthMiddleware, config_getter=lambda: cfg)

        @app.get("/web/api/bootstrap")
        async def bootstrap() -> dict[str, str]:
            return {"ok": "bootstrap"}

        @app.post("/web/api/answer")
        async def answer() -> dict[str, str]:
            return {"ok": "answer"}

        @app.post("/web/api/files/upload")
        async def upload() -> dict[str, str]:
            return {"ok": "upload"}

        @app.post("/web/api/workspaces/delete")
        async def delete_workspace() -> dict[str, str]:
            return {"ok": "delete"}

        @app.put("/web/api/runtime-policies/answer")
        async def update_policy() -> dict[str, str]:
            return {"ok": "policy"}

        return app

    def test_cross_origin_mutations_are_rejected_uniformly_in_auth_none_mode(self) -> None:
        client = TestClient(self._none_app())
        for method, path in (
            ("POST", "/web/api/answer"),
            ("POST", "/web/api/files/upload"),
            ("POST", "/web/api/workspaces/delete"),
            ("PUT", "/web/api/runtime-policies/answer"),
        ):
            response = client.request(
                method,
                path,
                headers={"Origin": "https://evil.example.com"},
            )
            assert response.status_code == 403, path
            assert response.json() == {
                "detail": "Cross-origin request rejected",
                "error_type": "auth",
                "error_kind": "cross_origin_rejected",
            }

    def test_cookieless_originless_scripted_requests_remain_allowed_in_auth_none_mode(
        self,
    ) -> None:
        client = TestClient(self._none_app())
        response = client.post("/web/api/answer")
        assert response.status_code == 200
        assert response.json() == {"ok": "answer"}

    def test_browser_double_submit_cookie_enforced_uniformly_in_auth_none_mode(self) -> None:
        client = TestClient(self._none_app())
        assert client.get("/web/api/bootstrap").status_code == 200
        csrf_token = client.cookies.get(WEB_CSRF_COOKIE)
        assert csrf_token

        rejected = client.post("/web/api/answer")
        assert rejected.status_code == 403
        assert rejected.json()["error_kind"] == "cross_origin_rejected"

        accepted = client.post("/web/api/answer", headers={"X-CSRF-Token": csrf_token})
        assert accepted.status_code == 200

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "host_headers",
        [
            [],
            [(b"host", b"invalid:port:value")],
        ],
        ids=["missing-host", "invalid-host"],
    )
    async def test_null_origin_with_missing_or_invalid_host_never_bypasses_same_origin(
        self, host_headers: list[tuple[bytes, bytes]]
    ) -> None:
        """Origin: null with unparseable/missing Host must not pass via None == None."""
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/web/api/answer",
            "raw_path": b"/web/api/answer",
            "query_string": b"",
            "headers": [(b"origin", b"null"), *host_headers],
            "server": None,
        }
        assert _has_exact_same_origin(Request(scope)) is False

        app = self._none_app()
        status_code: int | None = None
        body_chunks: list[bytes] = []

        async def receive() -> Message:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            elif message["type"] == "http.response.body":
                body_chunks.append(message.get("body", b""))

        await app(scope, receive, send)
        assert status_code == 403
        assert json.loads(b"".join(body_chunks)) == {
            "detail": "Cross-origin request rejected",
            "error_type": "auth",
            "error_kind": "cross_origin_rejected",
        }
