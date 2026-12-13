# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""HTTP projections of Model Connections: what a body may carry in, and what never comes out."""

from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from dlightrag.adapters.http.browser.routes import model_connections as browser_routes
from dlightrag.adapters.http.errors import install_error_handlers
from dlightrag.adapters.http.rest.routes import model_connections as routes
from dlightrag.application.access.control import AccessAction
from dlightrag.application.access.principal import UserContext
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.errors import (
    ApplicationConflictError,
    ApplicationInputError,
    ApplicationNotFoundError,
)
from dlightrag.application.model_connections.models import (
    LastCheck,
    ModelConnectionsReadOnlyError,
    ModelConnectionView,
    RotationFailure,
    RotationResult,
)
from dlightrag.application.model_connections.uses import ChatUse, WebUse
from tests.support.application_double import application_double

ID = "5f0d6f4e-8c0d-4a38-9b0e-3a1f2c0c9c11"
AT = datetime(2026, 12, 4, tzinfo=UTC)
KEY = "sk-test-0123456789"


def _view(**changes: Any) -> ModelConnectionView:
    fields: dict[str, Any] = {
        "connection_id": ID,
        "name": "DeepSeek",
        "host": "api.deepseek.com",
        "state": "active",
        "secret_version": 1,
        "key_tag": "a1b2c3",
        "last_check": None,
        "created_at": AT,
        "created_by": "admin",
        "updated_at": AT,
        "updated_by": "admin",
    }
    return ModelConnectionView(**{**fields, **changes})


@pytest.fixture
def application(test_config: DlightragConfig) -> Any:
    return application_double(test_config)


def _client(application: Any) -> TestClient:
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(routes.router)
    app.state.application = application
    app.dependency_overrides[routes.get_current_user] = lambda: UserContext(
        user_id="admin", auth_mode="none"
    )
    return TestClient(app)


@pytest.fixture(autouse=True)
def access(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    gate = AsyncMock()
    monkeypatch.setattr(routes, "enforce_access", gate)
    return gate


def test_a_create_carries_the_key_in_and_the_response_never_carries_it_out(
    application: Any, access: AsyncMock
) -> None:
    application.model_connections.create.return_value = _view()

    response = _client(application).post(
        "/models/connections",
        json={
            "name": "DeepSeek",
            "base_url": "https://api.deepseek.com",
            "keys": [KEY],
            "headers": {"X-Gateway": "g-secret"},
        },
    )

    assert response.status_code == 201
    assert response.json()["key_tag"] == "a1b2c3" and response.json()["host"] == "api.deepseek.com"
    assert KEY not in response.text and "g-secret" not in response.text
    access.assert_awaited_once()
    assert access.await_args_list[-1].args[2] == AccessAction.MODELS_MANAGE
    ((), call) = application.model_connections.create.await_args
    assert call["actor"] == "admin" and call["base_url"] == "https://api.deepseek.com"
    assert [key.get_secret_value() for key in call["secret"].keys] == [KEY]
    assert call["secret"].headers["X-Gateway"].get_secret_value() == "g-secret"


@pytest.mark.parametrize(
    "body",
    [
        {"name": "x", "keys": []},
        {"name": "x", "keys": [f"{KEY} with a space"]},
        {"name": "x", "keys": [KEY, KEY]},
        {"name": "x", "keys": [KEY], "headers": {"Host": "evil.example"}},
        {"name": "x", "keys": [KEY], "unknown": 1},
    ],
)
def test_a_body_that_does_not_parse_is_refused_without_repeating_what_was_sent(
    application: Any, body: dict[str, Any]
) -> None:
    response = _client(application).post("/models/connections", json=body)

    assert response.status_code == 422
    assert KEY not in response.text and "evil.example" not in response.text
    assert "Value error" not in response.json()["detail"]
    application.model_connections.create.assert_not_awaited()


def test_a_rotation_names_the_use_to_check_and_returns_each_call_that_failed(
    application: Any,
) -> None:
    check = LastCheck(at=AT, outcome="failed", latency_ms=120, error_class="unauthorized")
    application.model_connections.rotate.return_value = RotationResult(
        _view(secret_version=2, last_check=check),
        (RotationFailure("web.search[0]", "unauthorized"), RotationFailure(None, "timeout")),
    )

    response = _client(application).post(
        f"/models/connections/{ID}/rotate",
        json={"keys": [KEY], "use": {"kind": "web", "adapter": "exa"}},
    )

    assert response.status_code == 200
    assert response.json()["failures"] == [
        {"where": "web.search[0]", "error_class": "unauthorized"},
        {"where": None, "error_class": "timeout"},
    ]
    assert "warning" not in response.json()
    assert response.json()["connection"]["last_check"]["error_class"] == "unauthorized"
    ((_,), call) = application.model_connections.rotate.await_args
    assert call["use"] == WebUse(adapter="exa") and call["actor"] == "admin"


def test_a_check_names_the_wire_to_call_over(application: Any) -> None:
    application.model_connections.check.return_value = _view(
        last_check=LastCheck(at=AT, outcome="ok", latency_ms=80, error_class=None)
    )

    response = _client(application).post(
        f"/models/connections/{ID}/check",
        json={"use": {"kind": "chat", "provider": "openai", "model": "gpt-test"}},
    )

    assert response.status_code == 200 and response.json()["last_check"]["outcome"] == "ok"
    ((_,), call) = application.model_connections.check.await_args
    assert call["use"] == ChatUse(provider="openai", model="gpt-test")


EVERY_ROUTE = [
    ("GET", "/models/connections", None, "list_connections", 200),
    ("POST", "/models/connections", {"name": "New", "keys": [KEY]}, "create", 201),
    ("GET", f"/models/connections/{ID}", None, "read", 200),
    ("PATCH", f"/models/connections/{ID}", {"name": "New"}, "rename", 200),
    ("POST", f"/models/connections/{ID}/rotate", {"keys": [KEY]}, "rotate", 200),
    (
        "POST",
        f"/models/connections/{ID}/check",
        {"use": {"kind": "web", "adapter": "exa"}},
        "check",
        200,
    ),
    ("POST", f"/models/connections/{ID}/retire", None, "retire", 200),
    ("POST", f"/models/connections/{ID}/revoke", None, "revoke", 200),
]


def test_the_cases_below_are_every_route_there_is() -> None:
    routed = {
        (method, route.path)
        for route in routes.router.routes
        if isinstance(route, APIRoute)
        for method in route.methods or ()
    }

    assert routed == {
        (method, path.replace(ID, "{connection_id}")) for method, path, *_ in EVERY_ROUTE
    }


@pytest.mark.parametrize(("method", "path", "body", "service_call", "status"), EVERY_ROUTE)
def test_every_route_needs_the_deployment_wide_model_action(
    application: Any,
    access: AsyncMock,
    method: str,
    path: str,
    body: Any,
    service_call: str,
    status: int,
) -> None:
    service = application.model_connections
    answers: dict[str, Any] = {"list_connections": (), "rotate": RotationResult(_view())}
    getattr(service, service_call).return_value = answers.get(service_call, _view())
    access.side_effect = HTTPException(status_code=403, detail="not an administrator")

    denied = _client(application).request(method, path, json=body)

    assert denied.status_code == 403
    getattr(service, service_call).assert_not_awaited()
    access.side_effect = None
    assert _client(application).request(method, path, json=body).status_code == status
    assert access.await_args_list[-1].args[2] == AccessAction.MODELS_MANAGE


@pytest.mark.parametrize(
    ("failure", "status"),
    [
        (ApplicationNotFoundError("Model Connection not found"), 404),
        (ApplicationConflictError("This Connection is revoked"), 409),
        (ApplicationInputError("A Connection's name is 1 to 120 printable characters"), 422),
        (ModelConnectionsReadOnlyError(), 503),
    ],
)
def test_the_application_errors_keep_their_http_meaning(
    application: Any, failure: Exception, status: int
) -> None:
    application.model_connections.revoke.side_effect = failure

    response = _client(application).post(f"/models/connections/{ID}/revoke")

    assert response.status_code == status
    assert response.json()["detail"] == str(failure)


def test_an_id_that_is_not_a_connections_is_refused_before_the_service(application: Any) -> None:
    response = _client(application).get("/models/connections/not-an-id")

    assert response.status_code == 422
    application.model_connections.read.assert_not_awaited()


def test_rest_and_browser_routers_publish_the_same_connection_surface() -> None:
    def surface(router: Any) -> set[tuple[str, str]]:
        return {
            (route.path, method)
            for route in router.routes
            if isinstance(route, APIRoute)
            for method in route.methods or ()
        }

    assert surface(routes.router) == surface(browser_routes.router)


def test_the_browser_routes_need_the_same_action_and_record_the_signed_in_user(
    application: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = AsyncMock()
    monkeypatch.setattr(browser_routes, "enforce_web_access", gate)
    application.model_connections.retire.return_value = _view(state="retired")
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(browser_routes.router)
    app.state.application = application

    @app.middleware("http")
    async def signed_in(request: Any, call_next: Any) -> Any:
        request.state.user_context = UserContext(user_id="alice", auth_mode="jwt")
        return await call_next(request)

    response = TestClient(app).post(f"/models/connections/{ID}/retire")

    assert response.status_code == 200 and response.json()["state"] == "retired"
    gate.assert_awaited_once()
    assert gate.await_args_list[-1].args[1] == AccessAction.MODELS_MANAGE
    application.model_connections.retire.assert_awaited_once_with(ID, actor="alice")


def test_rotate_route_accepts_granular_key_slots_and_returns_key_tags(application: Any) -> None:
    from dataclasses import replace

    from dlightrag.application.model_connections.models import RotationResult

    multi = replace(_view(), key_tags=("a1b2c3", "d4e5f6", "012345"))
    application.model_connections.rotate.return_value = RotationResult(multi)

    ok = _client(application).post(
        f"/models/connections/{ID}/rotate",
        json={
            "key_slots": [{"keep": "a1b2c3"}, {"replace": "sk-new-second"}, {"keep": "012345"}],
            "keep_headers": True,
        },
    )
    assert ok.status_code == 200
    assert ok.json()["connection"]["key_tags"] == ["a1b2c3", "d4e5f6", "012345"]
    call = application.model_connections.rotate.await_args
    assert call is not None
    assert call.kwargs["secret"] is None
    assert call.kwargs["keep_headers"] is True
    assert len(call.kwargs["key_slots"]) == 3

    for bad_body in (
        {"keys": ["sk-one"], "key_slots": [{"keep": "a1b2c3"}]},
        {"key_slots": []},
        {"key_slots": [{"keep": "not-hex"}]},
        {"key_slots": [{"keep": "a1b2c3"}], "keep_headers": True, "headers": {"X-Org": "a"}},
    ):
        bad = _client(application).post(f"/models/connections/{ID}/rotate", json=bad_body)
        assert bad.status_code == 422
        assert "sk-one" not in bad.text
