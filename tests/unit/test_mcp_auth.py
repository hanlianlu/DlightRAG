# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""MCP 2.0 OAuth resource-server authentication contracts."""

from typing import Any

import jwt
import pytest
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken

from dlightrag.adapters.mcp import auth as mcp_auth
from dlightrag.adapters.mcp import server as mcp_server
from dlightrag.adapters.mcp.server import DlightRAGRequestScopeMiddleware
from dlightrag.application.access.principal import UserContext
from dlightrag.application.access.scope import (
    current_request_scope,
)
from dlightrag.application.config.loading import set_config
from dlightrag.application.config.sections import DlightragConfig


@pytest.mark.asyncio
async def test_mcp_access_token_preserves_identity_claims_and_scopes(
    monkeypatch: pytest.MonkeyPatch,
    test_config: DlightragConfig,
) -> None:
    claims: dict[str, Any] = {
        "sub": "alice",
        "azp": "agent-client",
        "scope": "openid dlightrag:query",
        "exp": 2_000_000_000,
        "groups": ["finance-rag-readers"],
    }
    monkeypatch.setattr(
        mcp_auth,
        "authenticate_bearer_token",
        lambda token, settings: UserContext(user_id="alice", auth_mode="jwt", claims=claims),
    )
    config = test_config.model_copy(
        update={
            "access": test_config.access.model_copy(
                update={"auth_mode": "jwt", "jwt_verification_key": "test-key"}
            )
        }
    )
    set_config(config)
    verifier = mcp_auth.DlightRAGTokenVerifier(config)

    token = await verifier.verify_token("signed-token")

    assert token is not None
    assert token.token == "signed-token"
    assert token.client_id == "agent-client"
    assert token.subject == "alice"
    assert token.scopes == ["openid", "dlightrag:query"]
    assert token.expires_at == 2_000_000_000
    assert token.claims == claims

    auth_token = auth_context_var.set(AuthenticatedUser(token))

    async def capture_scope(ctx: Any) -> None:
        scope = current_request_scope()
        assert scope.user_id == "alice"
        assert scope.auth_mode == "jwt"
        assert scope.claims == claims

    previous = current_request_scope()
    try:
        await DlightRAGRequestScopeMiddleware()(object(), capture_scope)  # type: ignore[arg-type]
        assert current_request_scope() == previous
    finally:
        auth_context_var.reset(auth_token)


@pytest.mark.asyncio
async def test_mcp_request_scope_does_not_boot_application(
    monkeypatch: pytest.MonkeyPatch,
    test_config: DlightragConfig,
) -> None:
    set_config(
        test_config.model_copy(
            update={
                "access": test_config.access.model_copy(
                    update={"auth_mode": "jwt", "jwt_verification_key": "test-key"}
                )
            }
        )
    )

    async def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("request scope must not start Application")

    monkeypatch.setattr(mcp_server, "create_application", _boom)
    token = AccessToken(
        token="signed-token",
        client_id="client",
        scopes=[],
        subject="alice",
        claims={"sub": "alice"},
    )
    auth_token = auth_context_var.set(AuthenticatedUser(token))

    async def capture(_ctx: Any) -> None:
        assert current_request_scope().user_id == "alice"
        assert current_request_scope().auth_mode == "jwt"

    try:
        await DlightRAGRequestScopeMiddleware()(object(), capture)  # type: ignore[arg-type]
    finally:
        auth_context_var.reset(auth_token)


async def test_mcp_request_scope_restores_prior_scope_when_handler_fails(
    test_config: DlightragConfig,
) -> None:
    set_config(
        test_config.model_copy(
            update={
                "access": test_config.access.model_copy(
                    update={"auth_mode": "jwt", "jwt_verification_key": "test-key"}
                )
            }
        )
    )
    token = AccessToken(
        token="signed-token",
        client_id="client",
        scopes=[],
        subject="alice",
        claims={"sub": "alice"},
    )
    auth_token = auth_context_var.set(AuthenticatedUser(token))
    prior = current_request_scope()

    async def fail(ctx: Any) -> None:
        assert current_request_scope().user_id == "alice"
        raise RuntimeError("boom")

    try:
        with pytest.raises(RuntimeError, match="boom"):
            await DlightRAGRequestScopeMiddleware()(object(), fail)  # type: ignore[arg-type]
        assert current_request_scope() == prior
    finally:
        auth_context_var.reset(auth_token)


@pytest.mark.asyncio
async def test_mcp_oauth_requires_exact_resource_audience(test_config: DlightragConfig) -> None:
    signing_secret = "test-signing-secret-at-least-32-bytes"
    config = test_config.model_copy(
        update={
            "access": test_config.access.model_copy(
                update={
                    "auth_mode": "jwt",
                    "jwt_verification_key": signing_secret,
                    "jwt_algorithm": "HS256",
                    "jwt_audience": "api://rest",
                }
            )
        }
    )
    verifier = mcp_auth.DlightRAGTokenVerifier(
        config,
        resource="https://rag.example.com",
    )
    matching = jwt.encode(
        {"sub": "alice", "aud": "https://rag.example.com"},
        signing_secret,
        algorithm="HS256",
    )
    wrong = jwt.encode(
        {"sub": "alice", "aud": "api://rest"},
        signing_secret,
        algorithm="HS256",
    )

    assert await verifier.verify_token(matching) is not None
    assert await verifier.verify_token(wrong) is None


@pytest.mark.asyncio
async def test_verify_bearer_token_async_offloads_jwks_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import threading
    import time

    from dlightrag.application.access import authentication as auth_mod

    loop_thread = threading.get_ident()
    seen_threads: list[int] = []
    ticks = 0

    class _SlowKey:
        key = "secret-key-for-test-at-least-32-bytes"
        algorithm_name = "HS256"

    class _SlowJwkClient:
        def get_signing_key_from_jwt(self, _token: str) -> _SlowKey:
            seen_threads.append(threading.get_ident())
            time.sleep(0.05)
            return _SlowKey()

    monkeypatch.setattr(auth_mod, "_jwks_client", lambda _url: _SlowJwkClient())
    token = jwt.encode(
        {"sub": "bob"},
        "secret-key-for-test-at-least-32-bytes",
        algorithm="HS256",
    )
    settings = auth_mod.AuthenticationSettings(
        mode="jwt",
        jwt_jwks_url="https://idp.example/.well-known/jwks.json",
    )

    async def ticker() -> None:
        nonlocal ticks
        for _ in range(5):
            await asyncio.sleep(0.005)
            ticks += 1

    user, _ = await asyncio.gather(
        auth_mod.verify_bearer_token_async(token, settings),
        ticker(),
    )

    assert user.user_id == "bob"
    assert seen_threads and seen_threads[0] != loop_thread
    assert ticks == 5


@pytest.mark.asyncio
async def test_mcp_request_scope_middleware_fails_closed_without_access_token(
    test_config: DlightragConfig,
) -> None:
    from mcp import MCPError
    from mcp.types import INVALID_REQUEST

    # Even when config transport is "stdio", HTTP requests outside run_stdio() must fail closed.
    set_config(
        test_config.model_copy(
            update={
                "interfaces": test_config.interfaces.model_copy(
                    update={
                        "mcp": test_config.interfaces.mcp.model_copy(update={"transport": "stdio"})
                    }
                ),
                "access": test_config.access.model_copy(
                    update={"auth_mode": "jwt", "jwt_verification_key": "test-key"}
                ),
            }
        )
    )
    called = False

    async def next_handler(_ctx: Any) -> None:
        nonlocal called
        called = True

    with pytest.raises(MCPError) as exc_info:
        await DlightRAGRequestScopeMiddleware()(object(), next_handler)  # type: ignore[arg-type]

    assert exc_info.value.code == INVALID_REQUEST
    assert "Authentication required" in exc_info.value.message
    assert called is False


@pytest.mark.asyncio
async def test_mcp_stdio_transport_allows_fallback_scope_under_jwt_auth(
    monkeypatch: pytest.MonkeyPatch,
    test_config: DlightragConfig,
) -> None:
    set_config(
        test_config.model_copy(
            update={
                "interfaces": test_config.interfaces.model_copy(
                    update={
                        "mcp": test_config.interfaces.mcp.model_copy(update={"transport": "stdio"})
                    }
                ),
                "access": test_config.access.model_copy(
                    update={"auth_mode": "jwt", "jwt_verification_key": "test-key"}
                ),
            }
        )
    )
    observed: list[tuple[bool, str]] = []

    async def fake_run_stdio_async() -> None:
        async def next_handler(_ctx: Any) -> None:
            observed.append((mcp_server._STDIO_TRANSPORT.get(), current_request_scope().user_id))

        await DlightRAGRequestScopeMiddleware()(object(), next_handler)  # type: ignore[arg-type]

    monkeypatch.setattr(mcp_server.mcp_app, "run_stdio_async", fake_run_stdio_async)
    assert mcp_server._STDIO_TRANSPORT.get() is False
    await mcp_server.run_stdio()
    assert observed == [(True, current_request_scope().user_id)]
    assert mcp_server._STDIO_TRANSPORT.get() is False

    # Flag resets even when run_stdio_async raises.
    async def failing_run_stdio_async() -> None:
        assert mcp_server._STDIO_TRANSPORT.get() is True
        raise RuntimeError("stdio closed")

    monkeypatch.setattr(mcp_server.mcp_app, "run_stdio_async", failing_run_stdio_async)
    with pytest.raises(RuntimeError, match="stdio closed"):
        await mcp_server.run_stdio()
    assert mcp_server._STDIO_TRANSPORT.get() is False


@pytest.mark.asyncio
async def test_create_mcp_http_app_refreshes_auth_from_late_set_config(
    test_config: DlightragConfig,
) -> None:
    from httpx import ASGITransport, AsyncClient

    signing_secret = "late-config-mcp-jwt-secret-32-bytes!!"
    jwt_cfg = test_config.model_copy(
        update={
            "interfaces": test_config.interfaces.model_copy(
                update={
                    "mcp": test_config.interfaces.mcp.model_copy(
                        update={
                            "transport": "streamable-http",
                            "allowed_hosts": ("testserver", "localhost:*", "127.0.0.1:*"),
                            "allowed_origins": ("http://testserver",),
                        }
                    )
                }
            ),
            "access": test_config.access.model_copy(
                update={
                    "auth_mode": "jwt",
                    "jwt_verification_key": signing_secret,
                    "jwt_algorithm": "HS256",
                }
            ),
        }
    )
    set_config(jwt_cfg)
    http_app = mcp_server.create_mcp_http_app()

    assert mcp_server.mcp_app.settings.auth is not None
    async with AsyncClient(
        transport=ASGITransport(app=http_app),
        base_url="http://testserver",
    ) as client:
        unauth = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers={"Accept": "application/json, text/event-stream"},
        )
    assert unauth.status_code == 401

    # Reset back to auth_mode="none" so subsequent tests do not inherit jwt auth on mcp_app.
    set_config(test_config)
    mcp_server.create_mcp_http_app()
    assert mcp_server.mcp_app.settings.auth is None
