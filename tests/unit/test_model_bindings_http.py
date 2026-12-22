# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""HTTP projections of Model Bindings: what a body publishes, and what a refusal says."""

from dataclasses import replace
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from dlightrag.adapters.http.browser.routes import model_bindings as browser_routes
from dlightrag.adapters.http.errors import install_error_handlers
from dlightrag.adapters.http.rest.routes import model_bindings as routes
from dlightrag.application.access.control import AccessAction
from dlightrag.application.access.principal import UserContext
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.errors import ApplicationConflictError
from dlightrag.application.model_connections.bindings import ModelBindings
from dlightrag.application.model_connections.bindings_store import (
    PruneRevisionsResult,
    PublishedBindings,
    RevisionSummary,
)
from dlightrag.application.model_connections.models import ModelConnectionView
from dlightrag.application.model_connections.publication import (
    BindingsView,
    ModelBindingsRejected,
    ModelBindingsRevisionConflict,
    ModelBindingsRevisionInUseError,
    RejectedItem,
)
from tests.support.application_double import application_double
from tests.support.model_connections import Deployment, bindings_document, fake_providers

CHAT, VOYAGE, EXA = (f"5f0d6f4e-8c0d-4a38-9b0e-3a1f2c0c9c{n}" for n in (11, 12, 13))
AT = datetime(2026, 12, 4, tzinfo=UTC)
DOCUMENT = ModelBindings.model_validate(bindings_document(chat=CHAT, voyage=VOYAGE, exa=EXA))
OTHER = "sha256:" + "a" * 64


def _connection() -> ModelConnectionView:
    return ModelConnectionView(
        connection_id=CHAT,
        name="DeepSeek",
        host="api.deepseek.com",
        state="active",
        secret_version=1,
        key_tag="a1b2c3",
        last_check=None,
        created_at=AT,
        created_by="admin",
        updated_at=AT,
        updated_by="admin",
    )


def _head() -> BindingsView:
    return BindingsView(DOCUMENT.revision, DOCUMENT, (_connection(),))


@pytest.fixture
def application(test_config: DlightragConfig) -> Any:
    return application_double(test_config)


@pytest.fixture(autouse=True)
def access(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    gate = AsyncMock()
    monkeypatch.setattr(routes, "enforce_access", gate)
    return gate


@pytest.fixture
async def published(monkeypatch: pytest.MonkeyPatch) -> tuple[Deployment, BindingsView]:
    """A head published for real, over Connections that hold keys and a gateway header."""
    fake_providers(monkeypatch)
    deployment = await Deployment().start()
    view = await deployment.admin.publish(
        deployment.document(), expected_revision=None, actor="admin"
    )
    return deployment, view


def _client(application: Any) -> TestClient:
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(routes.router)
    app.state.application = application
    app.dependency_overrides[routes.get_current_user] = lambda: UserContext(
        user_id="admin", auth_mode="none"
    )
    return TestClient(app)


def test_a_deployment_that_was_never_configured_reads_as_no_revision(application: Any) -> None:
    application.model_bindings.head.return_value = BindingsView(None, None, ())

    response = _client(application).get("/models/bindings")

    assert response.status_code == 200
    assert response.json() == {"revision": None, "document": None, "connections": [], "uses": {}}


def test_the_head_carries_the_document_and_the_connections_it_calls_and_no_secret(
    application: Any, published: tuple[Deployment, BindingsView]
) -> None:
    deployment, view = published
    application.model_bindings.head.return_value = view

    response = _client(application).get("/models/bindings")

    body = response.json()
    assert body["document"]["chat"]["default"]["connection"] == deployment.ids["chat"]
    assert [item["name"] for item in body["connections"]] == ["chat", "voyage", "exa"]
    for value in ("sk-chat-1", "Bearer gw", "sk-voyage", "sk-exa-1", "sk-exa-2"):
        assert value not in response.text


def test_a_publication_carries_the_head_it_was_written_over_and_the_actor(
    application: Any,
) -> None:
    application.model_bindings.publish.return_value = _head()

    response = _client(application).post(
        "/models/bindings/publish",
        json={
            "expected_revision": None,
            "document": bindings_document(chat=CHAT, voyage=VOYAGE, exa=EXA),
        },
    )

    assert response.status_code == 200 and response.json()["revision"] == DOCUMENT.revision
    ((document,), call) = application.model_bindings.publish.await_args
    assert document == DOCUMENT
    assert (call["expected_revision"], call["actor"]) == (None, "admin")


def test_a_refused_publication_names_each_place_that_failed(application: Any) -> None:
    application.model_bindings.publish.side_effect = ModelBindingsRejected(
        [RejectedItem("chat.default", "live_check", "unauthorized")]
    )

    response = _client(application).post(
        "/models/bindings/publish",
        json={
            "expected_revision": None,
            "document": bindings_document(chat=CHAT, voyage=VOYAGE, exa=EXA),
        },
    )

    assert response.status_code == 422
    assert response.json()["results"] == [
        {"where": "chat.default", "step": "live_check", "reason": "unauthorized"}
    ]


def test_a_restore_of_a_revision_whose_connection_is_gone_names_each_place_like_a_publication(
    application: Any, published: tuple[Deployment, BindingsView]
) -> None:
    deployment, head = published
    gone = ModelBindings.model_validate(
        bindings_document(chat=CHAT, voyage=deployment.ids["voyage"], exa=deployment.ids["exa"])
    )
    deployment.bindings_store.published[gone.revision] = PublishedBindings(
        gone.revision, gone, head.revision, AT, "admin"
    )
    application.model_bindings = deployment.admin

    response = _client(application).post(
        "/models/bindings/restore",
        json={"revision": gone.revision, "expected_revision": head.revision},
    )

    assert response.status_code == 422
    assert response.json()["results"] == [
        {"where": where, "step": "validation", "reason": "this Connection does not exist"}
        for where in ("chat.default", "chat.roles.extract")
    ]
    assert deployment.bindings_store.head == head.revision


def test_the_head_says_where_each_connection_is_used_as_the_server_counts_it(
    application: Any,
) -> None:
    off = bindings_document(chat=CHAT, voyage=VOYAGE, exa=EXA)
    off["rerank"]["enabled"] = False
    for document, rerank_is_a_use in (
        (bindings_document(chat=CHAT, voyage=VOYAGE, exa=EXA), True),
        (off, False),
    ):
        bindings = ModelBindings.model_validate(document)
        application.model_bindings.head.return_value = BindingsView(
            bindings.revision, bindings, (_connection(),)
        )

        uses = _client(application).get("/models/bindings").json()["uses"]

        assert uses[CHAT] == ["chat.default", "chat.roles.extract"]
        assert uses[VOYAGE] == (["embedding", "rerank"] if rerank_is_a_use else ["embedding"])
        assert uses[EXA] == ["web.search[0]", "web.extract[0]"]


def test_a_publication_of_what_the_head_already_is_answers_ok_and_says_it_published_nothing(
    application: Any,
) -> None:
    application.model_bindings.publish.return_value = replace(_head(), published=False)

    response = _client(application).post(
        "/models/bindings/publish",
        json={
            "expected_revision": DOCUMENT.revision,
            "document": bindings_document(chat=CHAT, voyage=VOYAGE, exa=EXA),
        },
    )

    assert (response.status_code, response.json()["published"]) == (200, False)
    assert response.json()["revision"] == DOCUMENT.revision


def test_a_head_that_moved_is_a_conflict_of_its_own_kind_and_any_other_409_is_not(
    application: Any,
) -> None:
    body = {
        "expected_revision": None,
        "document": bindings_document(chat=CHAT, voyage=VOYAGE, exa=EXA),
    }
    publish = application.model_bindings.publish

    publish.side_effect = ModelBindingsRevisionConflict(OTHER)
    moved = _client(application).post("/models/bindings/publish", json=body)
    publish.side_effect = ApplicationConflictError("something else is in the way")
    other = _client(application).post("/models/bindings/publish", json=body)

    assert (moved.status_code, moved.json()["error_kind"]) == (409, "bindings_revision_conflict")
    assert (other.status_code, other.json().get("error_kind")) == (409, None)


def test_a_document_the_schema_refuses_is_listed_place_by_place_like_every_other_refusal(
    application: Any,
) -> None:
    document = bindings_document(chat=CHAT, voyage=VOYAGE, exa=EXA)
    document["chat"]["default"]["model"] = ""
    document["embedding"]["dim"] = 0
    document["web"]["search"][0]["adapter"] = "bing"

    response = _client(application).post(
        "/models/bindings/publish", json={"expected_revision": None, "document": document}
    )

    assert response.status_code == 422
    results = {item["where"]: item for item in response.json()["results"]}
    assert {item["step"] for item in results.values()} == {"validation"}
    assert set(results) == {"chat.default.model", "embedding", "web.search[0].adapter"}
    assert "at least 1 character" in results["chat.default.model"]["reason"]
    assert results["embedding"]["reason"].startswith("dim: ")
    application.model_bindings.publish.assert_not_awaited()


def test_a_body_refused_beside_its_document_stays_the_plain_request_refusal(
    application: Any,
) -> None:
    response = _client(application).post(
        "/models/bindings/publish",
        json={"expected_revision": 3, "document": {"chat": "nonsense"}},
    )

    assert response.status_code == 422
    assert "results" not in response.json()


EVERY_ROUTE = [
    ("GET", "/models/bindings", None, "head"),
    ("GET", "/models/bindings/revisions", None, "revisions"),
    ("POST", "/models/bindings/revisions/prune", None, "prune_revisions"),
    ("GET", f"/models/bindings/revisions/{OTHER}", None, "revision"),
    ("DELETE", f"/models/bindings/revisions/{OTHER}", None, "delete_revision"),
    (
        "POST",
        "/models/bindings/publish",
        {
            "expected_revision": None,
            "document": bindings_document(chat=CHAT, voyage=VOYAGE, exa=EXA),
        },
        "publish",
    ),
    ("POST", "/models/bindings/restore", {"revision": OTHER, "expected_revision": None}, "restore"),
]


def test_the_cases_below_are_every_route_there_is() -> None:
    routed = {
        (method, route.path)
        for route in routes.router.routes
        if isinstance(route, APIRoute)
        for method in route.methods or ()
    }

    assert routed == {
        (method, path.replace(OTHER, "{revision}")) for method, path, *_ in EVERY_ROUTE
    }


@pytest.mark.parametrize(("method", "path", "body", "service_call"), EVERY_ROUTE)
def test_every_route_needs_the_deployment_wide_model_action(
    application: Any, access: AsyncMock, method: str, path: str, body: Any, service_call: str
) -> None:
    service = application.model_bindings
    answers: dict[str, Any] = {
        "revisions": (RevisionSummary(OTHER, None, AT, "admin"),),
        "revision": PublishedBindings(DOCUMENT.revision, DOCUMENT, None, AT, "admin"),
        "delete_revision": OTHER,
        "prune_revisions": PruneRevisionsResult(deleted=(OTHER,), kept_in_use=0),
    }
    getattr(service, service_call).return_value = answers.get(service_call, _head())
    access.side_effect = HTTPException(status_code=403, detail="not an administrator")

    assert _client(application).request(method, path, json=body).status_code == 403
    getattr(service, service_call).assert_not_awaited()
    access.side_effect = None
    assert _client(application).request(method, path, json=body).status_code == 200
    assert access.await_args_list[-1].args[2] == AccessAction.MODELS_MANAGE


def test_the_browser_routes_need_the_same_action_and_record_the_signed_in_user(
    application: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = AsyncMock()
    monkeypatch.setattr(browser_routes, "enforce_web_access", gate)
    application.model_bindings.restore.return_value = _head()
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(browser_routes.router)
    app.state.application = application

    @app.middleware("http")
    async def signed_in(request: Any, call_next: Any) -> Any:
        request.state.user_context = UserContext(user_id="alice", auth_mode="jwt")
        return await call_next(request)

    response = TestClient(app).post(
        "/models/bindings/restore", json={"revision": OTHER, "expected_revision": OTHER}
    )

    assert response.status_code == 200
    assert gate.await_args_list[-1].args[1] == AccessAction.MODELS_MANAGE
    application.model_bindings.restore.assert_awaited_once_with(
        OTHER, expected_revision=OTHER, actor="alice"
    )


def test_deleting_an_in_use_revision_answers_409_with_its_own_error_kind(application: Any) -> None:
    application.model_bindings.delete_revision.side_effect = ModelBindingsRevisionInUseError(
        OTHER, "pinned_by_run"
    )

    response = _client(application).delete(f"/models/bindings/revisions/{OTHER}")

    assert response.status_code == 409
    assert response.json()["error_kind"] == "bindings_revision_in_use"
    assert "in-flight Run" in response.json()["detail"]


def test_prune_and_delete_browser_routes_forward_the_signed_in_actor(
    application: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = AsyncMock()
    monkeypatch.setattr(browser_routes, "enforce_web_access", gate)
    application.model_bindings.delete_revision.return_value = OTHER
    application.model_bindings.prune_revisions.return_value = PruneRevisionsResult(
        deleted=(OTHER,), kept_in_use=1
    )
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(browser_routes.router)
    app.state.application = application

    @app.middleware("http")
    async def signed_in(request: Any, call_next: Any) -> Any:
        request.state.user_context = UserContext(user_id="alice", auth_mode="jwt")
        return await call_next(request)

    client = TestClient(app)
    deleted = client.delete(f"/models/bindings/revisions/{OTHER}")
    pruned = client.post("/models/bindings/revisions/prune")

    assert (deleted.status_code, deleted.json()) == (200, {"deleted": OTHER})
    assert (pruned.status_code, pruned.json()) == (200, {"deleted": [OTHER], "kept_in_use": 1})
    application.model_bindings.delete_revision.assert_awaited_once_with(OTHER, actor="alice")
    application.model_bindings.prune_revisions.assert_awaited_once_with(actor="alice")
