# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for the Web conversation lifecycle routes and their failure contract."""

import datetime
import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock
from uuid import UUID

import asyncpg
import pytest
from httpx import ASGITransport, AsyncClient

from dlightrag.adapters.http.server import create_app
from dlightrag.adapters.postgres.web import web_conversations as pg_web
from dlightrag.adapters.postgres.web.conversation_messages import MESSAGES_PAGE
from dlightrag.agent_modules.goals.goal import GOAL_NOT_FOUND, GoalError
from dlightrag.application.answer.accepted_policies import AcceptedPolicies
from dlightrag.application.answer.service.contracts import AgentControlReceipt
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.errors import ApplicationInputError, WorkspaceAccessRevokedError
from dlightrag.application.runs import RunView
from dlightrag.application.web_conversations.models import (
    CommandTone,
    ConversationCommand,
    ConversationCursor,
    ConversationCursorCodec,
    ConversationDeletion,
    ConversationGoal,
    ConversationHead,
    ConversationHistoryCursor,
    ConversationHistoryCursorCodec,
    ConversationHistoryPage,
    ConversationHistoryPageRequest,
    ConversationPage,
    ConversationPageRequest,
    ConversationQueueConflict,
    ConversationSessionBusy,
    ConversationSummary,
    LinkedTurn,
    LiveAnswerRun,
    QueuedMessage,
    SubmissionSeed,
    UnknownConversationCommand,
    WaitingTurn,
    WebRunActivity,
)
from dlightrag.application.web_conversations.service import WebAnswerDelivery
from dlightrag.engine.runtime.records import DeletedSession
from tests.support.answers import answers_double
from tests.support.application_double import application_double
from tests.support.config_helpers import mutate_config
from tests.support.pg_fakes import FakePool
from tests.support.reader_gate import gate_ordinary_readers, protection_of, reader_of
from tests.unit.conftest import answer_capabilities
from tests.unit.web.answer_run_fixtures import fake_answers, web_answer_submission

_CID = "00000000-0000-0000-0000-000000000001"
_MID = "00000000-0000-0000-0000-000000000002"


# ---------------------------------------------------------------------------
# Route-level fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def application(test_config: DlightragConfig) -> Any:
    application = application_double(test_config)
    application.answers.runs.capabilities.return_value = answer_capabilities()
    return application


@pytest.fixture
def conversation_service(application: Any) -> Any:
    """The Application's autospecced WebConversationService, as the routes reach it."""
    service = application.web_conversations
    now = datetime.datetime(2026, 7, 12, tzinfo=datetime.UTC)
    summary = {
        "conversation_id": _CID,
        "title": None,
        "created_at": now,
        "updated_at": now,
    }
    service.create.return_value = summary
    service.cursor_codec = ConversationCursorCodec(b"unit-test-cursor-secret")
    service.list.return_value = ConversationPage(
        items=(
            ConversationSummary(
                conversation_id=_CID,
                title=None,
                created_at=now,
                updated_at=now,
            ),
        ),
        next_cursor=None,
        fetched_rows=1,
    )
    service.history_cursor_codec = ConversationHistoryCursorCodec(
        b"unit-test-history-cursor-secret"
    )
    service.history.return_value = ConversationHistoryPage(
        conversation=ConversationHead(
            principal_id="anonymous",
            conversation_id=_CID,
            content_revision=0,
            title=None,
            created_at=now,
            updated_at=now,
            agent_session_id=_CID,
            agent_lane_id="main",
        ),
        turns=(),
        next_cursor=None,
        fetched_rows=0,
    )
    service.rename.return_value = {**summary, "title": "Renamed chat"}
    service.delete.return_value = True
    service.delete_all.return_value = 2
    service.start_answer.return_value = web_answer_submission(conversation_id=_CID)
    service.thumbnail.return_value = (b"derived-thumbnail", "image/jpeg")
    return service


@pytest.fixture
async def conversation_client(application: Any, conversation_service: Any):
    application.corpora.alist_workspace_records.return_value = [{"workspace": "default"}]
    app = create_app()
    app.state.application = application
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.fixture
async def cookie_conversation_client(
    test_config: DlightragConfig,
    application: Any,
    conversation_service: Any,
):
    mutate_config(test_config, "access.auth_mode", "simple")
    mutate_config(test_config, "access.api_token", "secret-token")
    app = create_app()
    app.state.application = application
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport,
        base_url="https://app.example.com",
        follow_redirects=False,
    ) as client:
        login = await client.post("/web/login", data={"token": "secret-token", "next": "/web/"})
        assert login.status_code == 303
        yield client


# ---------------------------------------------------------------------------
# Lifecycle routes
# ---------------------------------------------------------------------------


async def test_create_ignores_client_identity_and_returns_server_uuid(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    response = await conversation_client.post(
        "/web/api/conversations",
        json={"principal_id": "attacker", "conversation_id": "client-selected"},
    )

    assert response.status_code == 201
    UUID(response.json()["conversation_id"])
    conversation_service.create.assert_awaited_once()
    (user,) = conversation_service.create.await_args.args
    assert user.user_id == "anonymous"


async def test_list_returns_only_service_projection(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    response = await conversation_client.get("/web/api/conversations")

    assert response.status_code == 200
    assert response.json()["next_cursor"] is None
    assert len(response.json()["items"]) == 1
    conversation_service.list.assert_awaited_once()


async def test_list_cursor_round_trips_as_paired_ordering_facts(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    updated_at = datetime.datetime(2026, 7, 12, 3, 4, 5, 123456, tzinfo=datetime.UTC)
    next_cursor = ConversationCursor(updated_at=updated_at, conversation_id=UUID(_CID))
    conversation_service.list.return_value = ConversationPage(
        items=(),
        next_cursor=next_cursor,
        fetched_rows=2,
    )
    first = await conversation_client.get("/web/api/conversations?limit=1")
    token = first.json()["next_cursor"]
    assert isinstance(token, str)

    conversation_service.list.return_value = ConversationPage(
        items=(),
        next_cursor=None,
        fetched_rows=0,
    )
    second = await conversation_client.get(
        "/web/api/conversations",
        params={"limit": 1, "cursor": token},
    )

    assert second.status_code == 200
    request = conversation_service.list.await_args.kwargs["page"]
    assert request == ConversationPageRequest(limit=1, cursor=next_cursor)


@pytest.mark.parametrize(
    ("query", "expected_status"),
    (
        pytest.param("limit=0", 422, id="limit-too-small"),
        pytest.param("limit=101", 422, id="limit-too-large"),
        pytest.param("limit=all", 422, id="limit-not-integer"),
        pytest.param("cursor=not-a-cursor", 422, id="malformed-cursor"),
    ),
)
async def test_invalid_page_inputs_are_422_before_the_service_runs(
    conversation_client: AsyncClient,
    conversation_service: Any,
    query: str,
    expected_status: int,
) -> None:
    response = await conversation_client.get(f"/web/api/conversations?{query}")

    assert response.status_code == expected_status
    conversation_service.list.assert_not_awaited()


async def test_tampered_cursor_is_422_before_the_service_runs(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    cursor = conversation_service.cursor_codec.encode(
        ConversationCursor(
            updated_at=datetime.datetime(2026, 7, 12, tzinfo=datetime.UTC),
            conversation_id=UUID(_CID),
        )
    )
    replacement = "A" if cursor[-1] != "A" else "B"

    response = await conversation_client.get(
        "/web/api/conversations",
        params={"cursor": f"{cursor[:-1]}{replacement}"},
    )

    assert response.status_code == 422
    conversation_service.list.assert_not_awaited()


async def test_history_of_other_principal_is_404(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.history.return_value = None

    response = await conversation_client.get(f"/web/api/conversations/{_CID}/history")

    assert response.status_code == 404


async def test_history_cursor_round_trips_and_cross_conversation_is_422(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    cursor = ConversationHistoryCursor(conversation_id=UUID(_CID), before_sequence=71)
    current = conversation_service.history.return_value
    conversation_service.history.return_value = ConversationHistoryPage(
        conversation=current.conversation,
        turns=(),
        next_cursor=cursor,
        fetched_rows=3,
    )
    first = await conversation_client.get(f"/web/api/conversations/{_CID}/history?limit=2")
    token = first.json()["next_cursor"]
    assert isinstance(token, str)

    conversation_service.history.return_value = ConversationHistoryPage(
        conversation=current.conversation,
        turns=(),
        next_cursor=None,
        fetched_rows=0,
    )
    second = await conversation_client.get(
        f"/web/api/conversations/{_CID}/history",
        params={"limit": 2, "cursor": token},
    )
    assert second.status_code == 200
    assert conversation_service.history.await_args.kwargs["page"] == (
        ConversationHistoryPageRequest(limit=2, cursor=cursor)
    )

    other = conversation_service.history_cursor_codec.encode(
        ConversationHistoryCursor(
            conversation_id=UUID("00000000-0000-0000-0000-000000000002"),
            before_sequence=71,
        )
    )
    conversation_service.history.reset_mock()
    mismatch = await conversation_client.get(
        f"/web/api/conversations/{_CID}/history", params={"cursor": other}
    )
    assert mismatch.status_code == 422
    conversation_service.history.assert_not_awaited()


async def test_tampered_history_cursor_is_422(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    token = conversation_service.history_cursor_codec.encode(
        ConversationHistoryCursor(conversation_id=UUID(_CID), before_sequence=2)
    )
    replacement = "A" if token[-1] != "A" else "B"
    response = await conversation_client.get(
        f"/web/api/conversations/{_CID}/history",
        params={"cursor": f"{token[:-1]}{replacement}"},
    )
    assert response.status_code == 422
    conversation_service.history.assert_not_awaited()


async def test_rename_validates_trimmed_title(conversation_client: AsyncClient) -> None:
    response = await conversation_client.patch(
        f"/web/api/conversations/{_CID}",
        json={"title": "   "},
    )

    assert response.status_code == 422


async def test_rename_normalizes_whitespace(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    response = await conversation_client.patch(
        f"/web/api/conversations/{_CID}",
        json={"title": "  Renamed\n chat  "},
    )

    assert response.status_code == 200
    assert conversation_service.rename.await_args.args[-1] == "Renamed chat"


async def test_delete_returns_204(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    response = await conversation_client.delete(f"/web/api/conversations/{_CID}")

    assert response.status_code == 204
    assert response.content == b""
    conversation_service.delete.assert_awaited_once()


async def test_delete_all_returns_204_when_no_conversations_exist(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.delete_all.return_value = 0

    response = await conversation_client.delete("/web/api/conversations")

    assert response.status_code == 204
    assert response.content == b""
    conversation_service.delete_all.assert_awaited_once()


async def test_delete_has_no_messages_subroute(conversation_client: AsyncClient) -> None:
    response = await conversation_client.delete(f"/web/api/conversations/{_CID}/messages")

    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Cross-origin protection
# ---------------------------------------------------------------------------


_COOKIE_MUTATIONS = (
    pytest.param("POST", "/web/api/conversations", None, "create", 201, id="create"),
    pytest.param(
        "PATCH",
        f"/web/api/conversations/{_CID}",
        {"title": "Renamed chat"},
        "rename",
        200,
        id="rename",
    ),
    pytest.param(
        "DELETE",
        f"/web/api/conversations/{_CID}",
        None,
        "delete",
        204,
        id="delete",
    ),
)


@pytest.mark.parametrize(
    ("method", "path", "body", "service_method", "status_code"), _COOKIE_MUTATIONS
)
async def test_cookie_lifecycle_mutations_accept_exact_same_origin(
    cookie_conversation_client: AsyncClient,
    conversation_service: Any,
    method: str,
    path: str,
    body: dict[str, str] | None,
    service_method: str,
    status_code: int,
) -> None:
    response = await cookie_conversation_client.request(
        method,
        path,
        json=body,
        headers={"Origin": "https://app.example.com"},
    )

    assert response.status_code == status_code
    getattr(conversation_service, service_method).assert_awaited_once()


@pytest.mark.parametrize(
    ("method", "path", "body", "service_method", "_status_code"), _COOKIE_MUTATIONS
)
async def test_cookie_lifecycle_mutations_reject_sibling_origin_before_service(
    cookie_conversation_client: AsyncClient,
    conversation_service: Any,
    method: str,
    path: str,
    body: dict[str, str] | None,
    service_method: str,
    _status_code: int,
) -> None:
    response = await cookie_conversation_client.request(
        method,
        path,
        json=body,
        headers={"Origin": "https://evil.example.com"},
    )

    assert response.status_code == 403
    getattr(conversation_service, service_method).assert_not_awaited()


async def test_cookie_lifecycle_mutation_rejects_missing_origin(
    cookie_conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    response = await cookie_conversation_client.post("/web/api/conversations")

    assert response.status_code == 403
    conversation_service.create.assert_not_awaited()


async def test_bearer_lifecycle_mutation_does_not_require_browser_origin(
    cookie_conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    response = await cookie_conversation_client.post(
        "/web/api/conversations",
        headers={"Authorization": "Bearer secret-token"},
    )

    assert response.status_code == 201
    conversation_service.create.assert_awaited_once()


_WEB_ANSWER_BODY = {
    "query": "hello",
    "conversation_id": _CID,
    "submission_id": "00000000-0000-4000-8000-000000000099",
}


@pytest.mark.parametrize("content_type", ["application/json", "text/plain"])
async def test_cookie_web_answer_accepts_exact_origin_independent_of_content_type(
    cookie_conversation_client: AsyncClient,
    conversation_service: Any,
    content_type: str,
) -> None:
    conversation_service.start_answer.return_value = None

    response = await cookie_conversation_client.post(
        "/web/api/answer",
        content=json.dumps(_WEB_ANSWER_BODY),
        headers={"Content-Type": content_type, "Origin": "https://app.example.com"},
    )

    assert response.status_code == 404
    conversation_service.start_answer.assert_awaited_once()


@pytest.mark.parametrize(
    "origin",
    [
        pytest.param("https://evil.example.com", id="sibling-origin"),
        pytest.param("https://app.example.com/path", id="malformed-origin"),
        pytest.param(None, id="missing-origin"),
    ],
)
async def test_cookie_web_answer_rejects_non_exact_origin_before_service(
    cookie_conversation_client: AsyncClient,
    conversation_service: Any,
    origin: str | None,
) -> None:
    conversation_service.start_answer.return_value = None
    headers = {"Content-Type": "text/plain"}
    if origin is not None:
        headers["Origin"] = origin

    response = await cookie_conversation_client.post(
        "/web/api/answer",
        content=json.dumps(_WEB_ANSWER_BODY),
        headers=headers,
    )

    assert response.status_code == 403
    conversation_service.start_answer.assert_not_awaited()


async def test_bearer_web_answer_does_not_require_browser_origin(
    cookie_conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.start_answer.return_value = None

    response = await cookie_conversation_client.post(
        "/web/api/answer",
        json=_WEB_ANSWER_BODY,
        headers={"Authorization": "Bearer secret-token"},
    )

    assert response.status_code == 404
    conversation_service.start_answer.assert_awaited_once()


@pytest.mark.parametrize(
    ("method", "path"),
    [
        pytest.param("POST", "/web/api/files/upload", id="file-upload"),
        pytest.param(
            "DELETE",
            "/web/api/files?workspace=default&file_path=report.pdf",
            id="file-delete",
        ),
        pytest.param("POST", "/web/api/workspaces/create", id="workspace-create"),
        pytest.param("POST", "/web/api/workspaces/delete", id="workspace-delete"),
    ],
)
async def test_cookie_web_mutations_reject_missing_origin(
    cookie_conversation_client: AsyncClient,
    method: str,
    path: str,
) -> None:
    response = await cookie_conversation_client.request(method, path)

    assert response.status_code == 403


# ---------------------------------------------------------------------------
# Delivery to a live Run
# ---------------------------------------------------------------------------


async def test_the_answer_route_returns_a_queue_receipt(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.start_answer.return_value = WebAnswerDelivery(
        mode="queue", queued=_queued_message(content="continue")
    )

    response = await conversation_client.post(
        "/web/api/answer",
        json={**_WEB_ANSWER_BODY, "delivery": "queue"},
    )

    assert response.status_code == 202
    body = response.json()
    assert body["kind"] == "queue"
    assert body["message"]["content"] == "continue"
    assert conversation_service.start_answer.await_args.kwargs["delivery"] == "queue"


async def test_the_answer_route_returns_a_steer_receipt(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.start_answer.return_value = WebAnswerDelivery(
        mode="steer", steered_run_id="run-live", control_sequence=4
    )

    response = await conversation_client.post(
        "/web/api/answer",
        json={**_WEB_ANSWER_BODY, "delivery": "steer"},
    )

    assert response.status_code == 202
    body = response.json()
    assert (body["kind"], body["run_id"], body["control_sequence"]) == ("steer", "run-live", 4)
    assert body["message"] is None


async def test_the_answer_route_hands_the_browsers_zone_to_the_conversation(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.start_answer.return_value = None

    await conversation_client.post(
        "/web/api/answer", json={**_WEB_ANSWER_BODY, "timezone": "Asia/Shanghai"}
    )
    assert conversation_service.start_answer.await_args.kwargs["timezone"] == "Asia/Shanghai"

    await conversation_client.post("/web/api/answer", json=_WEB_ANSWER_BODY)
    assert conversation_service.start_answer.await_args.kwargs["timezone"] is None

    # A name this server's database does not know, and a blank one, are the browser's to report and
    # not the person's to correct: the answer is accepted and its Run states UTC alone.
    for reported in ("Mars/Olympus", "Etc/Unknown", " "):
        conversation_service.start_answer.reset_mock()
        sent = await conversation_client.post(
            "/web/api/answer", json={**_WEB_ANSWER_BODY, "timezone": reported}
        )
        assert sent.status_code != 422
        assert conversation_service.start_answer.await_args.kwargs["timezone"] is None


async def test_the_answer_route_rejects_an_unknown_delivery(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    response = await conversation_client.post(
        "/web/api/answer",
        json={**_WEB_ANSWER_BODY, "delivery": "later"},
    )

    assert response.status_code == 422
    conversation_service.start_answer.assert_not_awaited()


# ---------------------------------------------------------------------------
# Delivery to a live Run
# ---------------------------------------------------------------------------


#: What the Runtime Policies said when the newest Run of a conversation in these tests was accepted.
_RECORDED = AcceptedPolicies(effort_ceiling="low", active_run_limit=1, sandbox_egress="allowlist")


def _submission_seed(
    conversation_id: str = _CID,
    *,
    parent_run_id: str | None = None,
    policies: AcceptedPolicies | None = _RECORDED,
    timezone: str | None = None,
) -> SubmissionSeed:
    now = datetime.datetime(2026, 7, 12, tzinfo=datetime.UTC)
    return SubmissionSeed(
        head=ConversationHead(
            principal_id="anonymous",
            conversation_id=conversation_id,
            content_revision=0,
            title=None,
            created_at=now,
            updated_at=now,
            agent_session_id=conversation_id,
            agent_lane_id="main",
        ),
        parent_run_id=parent_run_id,
        policies=policies,
        timezone=timezone,
    )


def _delivery_service(store: AsyncMock, answers: Any, workspace_heads: Any = None) -> Any:
    from dlightrag.application.web_conversations.service import WebConversationService

    return WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"unit-test-cursor-secret",
        workspace_heads=workspace_heads,
    )


class _HeadReclaimer:
    """Records what a deletion asked the disk to reclaim and serves optional test bytes."""

    def __init__(self, files: dict[tuple[str, str, str], bytes] | None = None) -> None:
        self.sessions: list[tuple[str, str]] = []
        self.raises: Exception | None = None
        self.files: dict[tuple[str, str, str], bytes] = dict(files or {})

    async def reclaim_session(self, *, owner_id: str, session_id: str) -> None:
        if self.raises is not None:
            raise self.raises
        self.sessions.append((owner_id, session_id))

    async def read_snapshot_file(
        self,
        *,
        owner_id: str,
        session_id: str,
        run_id: str,
        relative_path: str,
        size: int,
        digest: str,
    ) -> bytes | None:
        del owner_id, size, digest
        return self.files.get((session_id, run_id, relative_path))


async def test_a_send_while_a_run_is_live_is_queued() -> None:
    store = AsyncMock()
    store.replay_answer_turn.return_value = None
    store.submission_seed.return_value = _submission_seed()
    store.live_answer_run.return_value = LiveAnswerRun(run_id="run-live", status="running")
    store.append_queued_message.return_value = _queued_message(content="continue")
    answers = answers_double()
    service = _delivery_service(store, answers)

    result = await service.start_answer(
        None,
        conversation_id=_CID,
        submission_id="00000000-0000-4000-8000-000000000099",
        query="continue",
        workspaces=["default"],
    )

    assert isinstance(result, WebAnswerDelivery)
    assert result.mode == "queue"
    assert result.queued is not None and result.queued.content == "continue"
    store.append_queued_message.assert_awaited_once()
    answers.runs.accept.assert_not_awaited()
    answers.control.steer.assert_not_awaited()


async def test_a_steer_delivery_injects_into_the_live_run() -> None:
    store = AsyncMock()
    store.replay_answer_turn.return_value = None
    store.submission_seed.return_value = _submission_seed()
    store.live_answer_run.return_value = LiveAnswerRun(run_id="run-live", status="running")
    answers = answers_double()
    answers.control.steer.return_value = AgentControlReceipt(
        run_id="run-live", control_sequence=4, kind="steer"
    )
    service = _delivery_service(store, answers)

    result = await service.start_answer(
        None,
        conversation_id=_CID,
        submission_id="00000000-0000-4000-8000-000000000099",
        query="not that",
        workspaces=["default"],
        delivery="steer",
    )

    assert isinstance(result, WebAnswerDelivery)
    assert (result.mode, result.steered_run_id, result.control_sequence) == (
        "steer",
        "run-live",
        4,
    )
    assert answers.control.steer.await_args.kwargs["instruction"] == "not that"
    store.append_queued_message.assert_not_awaited()
    answers.runs.accept.assert_not_awaited()


async def test_a_closed_steer_falls_back_to_the_queue() -> None:
    store = AsyncMock()
    store.replay_answer_turn.return_value = None
    store.submission_seed.return_value = _submission_seed()
    store.live_answer_run.return_value = LiveAnswerRun(run_id="run-live", status="running")
    store.append_queued_message.return_value = _queued_message(content="not that")
    answers = answers_double()
    answers.control.steer.return_value = None
    service = _delivery_service(store, answers)

    result = await service.start_answer(
        None,
        conversation_id=_CID,
        submission_id="00000000-0000-4000-8000-000000000099",
        query="not that",
        workspaces=["default"],
        delivery="steer",
    )

    assert isinstance(result, WebAnswerDelivery)
    assert result.mode == "queue"
    store.append_queued_message.assert_awaited_once()
    answers.runs.accept.assert_not_awaited()


async def test_a_send_without_a_live_run_is_accepted() -> None:
    store = AsyncMock()
    store.replay_answer_turn.return_value = None
    store.submission_seed.return_value = _submission_seed()
    store.live_answer_run.return_value = None
    answers = answers_double()
    answers.runs.accept.return_value = None
    service = _delivery_service(store, answers)

    result = await service.start_answer(
        None,
        conversation_id=_CID,
        submission_id="00000000-0000-4000-8000-000000000099",
        query="a new question",
        workspaces=["default"],
    )

    assert result is None
    answers.runs.accept.assert_awaited_once()
    store.append_queued_message.assert_not_awaited()
    answers.control.steer.assert_not_awaited()


async def test_attachments_are_refused_while_a_run_is_live() -> None:
    from types import SimpleNamespace

    store = AsyncMock()
    store.replay_answer_turn.return_value = None
    store.submission_seed.return_value = _submission_seed()
    store.live_answer_run.return_value = LiveAnswerRun(run_id="run-live", status="running")
    answers = answers_double()
    service = _delivery_service(store, answers)
    attachment = SimpleNamespace(
        filename="a.pdf",
        mime_type="application/pdf",
        ordinal=0,
        byte_size=3,
        content_sha256="0" * 64,
        attachment_bytes=b"abc",
    )

    with pytest.raises(ApplicationInputError):
        await service.start_answer(
            None,
            conversation_id=_CID,
            submission_id="00000000-0000-4000-8000-000000000099",
            query="with a file",
            workspaces=["default"],
            attachments=(attachment,),  # type: ignore[arg-type]
        )

    answers.runs.accept.assert_not_awaited()
    store.append_queued_message.assert_not_awaited()


# ---------------------------------------------------------------------------
# Delivering the queued messages after a settled Run
# ---------------------------------------------------------------------------


async def test_a_settled_run_delivers_the_queue_as_one_turn() -> None:
    from types import SimpleNamespace

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-live")
    store.queue_messages.return_value = (
        _queued_message(message_id=_MID, content="first", position=1),
        _queued_message(
            message_id="00000000-0000-0000-0000-000000000003",
            content="second",
            position=2,
        ),
    )
    answers = answers_double()
    answers.runs.accept.return_value = object()
    service = _delivery_service(store, answers)

    delivered = await service.accept_queued_turn(
        "owner-1", parent_run_id="run-live", workspaces=("default",)
    )

    assert delivered is True
    request = answers.runs.accept.await_args.kwargs["request"]
    assert request.parent_run_id == "run-live"
    assert request.agent_session_id == _CID
    assert "answer them together" in request.query
    assert request.query.index("first") < request.query.index("second")
    assert answers.runs.accept.await_args.kwargs["owner_id"] == "owner-1"
    assert answers.runs.accept.await_args.kwargs["caller"] is None
    # Nobody submits it: it is accepted under the values the Run it follows was accepted under.
    assert answers.runs.accept.await_args.kwargs["policies"] == _RECORDED
    from dlightrag.application.web_conversations.models import queued_delivery_digest

    guard = answers.runs.accept.await_args.kwargs["acceptor"].queue_guard
    assert guard is not None
    assert guard.message_ids == (_MID, "00000000-0000-0000-0000-000000000003")
    assert guard.digest == queued_delivery_digest(store.queue_messages.return_value)


async def test_a_run_nobody_submits_is_not_started_where_the_run_it_continues_kept_no_policies() -> (
    None
):
    from types import SimpleNamespace

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-live", policies=None)
    store.queue_messages.return_value = (_queued_message(message_id=_MID, content="first"),)
    store.pending_goal_round.return_value = None
    answers = answers_double()
    service = _delivery_service(store, answers)

    queued = await service.accept_queued_turn(
        "owner-1", parent_run_id="run-live", workspaces=("default",)
    )

    # The reader's words stay where they are, and no Run takes the defaults in their place.
    assert queued is False
    answers.runs.accept.assert_not_awaited()
    first = await service.accept_goal_round_now(
        owner_id="owner-1", conversation_id=_CID, prompt="Round", goal_id="g", goal_revision=1,
        goal_round=1,
    )  # fmt: skip
    assert first is False
    answers.runs.accept.assert_not_awaited()


async def test_the_limit_the_run_it_follows_was_accepted_under_keeps_a_delivery_waiting() -> None:
    from types import SimpleNamespace

    from dlightrag.application.answer.service.contracts import ActiveRunLimitError

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-live")
    store.queue_messages.return_value = (_queued_message(message_id=_MID, content="first"),)
    answers = answers_double()
    answers.runs.accept.side_effect = ActiveRunLimitError(1)
    service = _delivery_service(store, answers)

    delivered = await service.accept_queued_turn(
        "owner-1", parent_run_id="run-live", workspaces=("default",)
    )

    assert delivered is False


async def test_a_goal_round_a_person_starts_reads_the_policies_for_them_and_one_nobody_starts_inherits() -> (
    None
):
    answers = answers_double()
    answers.runs.accept.return_value = object()
    store = AsyncMock()
    store.submission_seed.return_value = _submission_seed(parent_run_id=None, policies=None)
    service = _delivery_service(store, answers)
    from dlightrag.application.access.principal import UserContext
    from dlightrag.application.answer.service.contracts import StartedBy

    person = UserContext(user_id="rita", auth_mode="jwt", claims={"group": "restricted"})

    started = await service.accept_goal_round_now(
        owner_id="owner-1", conversation_id=_CID, prompt="Round", goal_id="g", goal_revision=1,
        goal_round=1, started_by=StartedBy(person),
    )  # fmt: skip

    assert started is True
    accepted = answers.runs.accept.await_args.kwargs
    assert accepted["caller"] is person and accepted["policies"] is None
    # The recovery of a goal whose first round was lost has no one to read them for.
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-0")
    await service.accept_goal_round_now(
        owner_id="owner-1", conversation_id=_CID, prompt="Round again", goal_id="g",
        goal_revision=1, goal_round=2,
    )  # fmt: skip
    accepted = answers.runs.accept.await_args.kwargs
    assert accepted["caller"] is None and accepted["policies"] == _RECORDED


async def test_a_retried_delivery_reuses_the_same_submission_id() -> None:
    from types import SimpleNamespace

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-live")
    store.queue_messages.return_value = (_queued_message(content="first", position=1),)
    answers = answers_double()
    answers.runs.accept.return_value = object()
    service = _delivery_service(store, answers)

    await service.accept_queued_turn("owner-1", parent_run_id="run-live", workspaces=("default",))
    await service.accept_queued_turn("owner-1", parent_run_id="run-live", workspaces=("default",))

    keys = [call.kwargs["idempotency_key"] for call in answers.runs.accept.await_args_list]
    assert keys[0] == keys[1]
    assert str(UUID(keys[0])) == keys[0]


async def test_no_queued_messages_leave_the_settlement_to_the_goal() -> None:
    from types import SimpleNamespace

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.queue_messages.return_value = ()
    answers = answers_double()
    service = _delivery_service(store, answers)

    delivered = await service.accept_queued_turn(
        "owner-1", parent_run_id="run-live", workspaces=("default",)
    )

    assert delivered is False
    answers.runs.accept.assert_not_awaited()


async def test_a_refused_accept_delivers_nothing() -> None:
    from types import SimpleNamespace

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-live")
    store.queue_messages.return_value = (_queued_message(content="first"),)
    answers = answers_double()
    answers.runs.accept.return_value = None
    service = _delivery_service(store, answers)

    delivered = await service.accept_queued_turn(
        "owner-1", parent_run_id="run-live", workspaces=("default",)
    )

    assert delivered is False


# ---------------------------------------------------------------------------
# Starting the turns an owner's limit held back
# ---------------------------------------------------------------------------

_OLDER = "00000000-0000-0000-0000-0000000000a1"
_NEWER = "00000000-0000-0000-0000-0000000000a2"
_THIRD = "00000000-0000-0000-0000-0000000000a3"


def _waiting(conversation_id: str, *, held: bool = True, wake: bool = False) -> WaitingTurn:
    return WaitingTurn(
        conversation_id=conversation_id,
        waiting_since=datetime.datetime(2026, 7, 12, tzinfo=datetime.UTC),
        held=held,
        wake=wake,
    )


def _waiting_world(*waiting: WaitingTurn, wakes: Any = None) -> tuple[Any, Any, Any]:
    """A service whose owner has these conversations held back, each with one queued message and the
    values its newest Run was accepted under."""
    from dlightrag.application.web_conversations.service import WebConversationService

    store = AsyncMock()
    store.waiting_turns.return_value = waiting

    async def seed(owner: str, conversation_id: str, **_: Any) -> SubmissionSeed:
        del owner
        return _submission_seed(conversation_id, parent_run_id="run-0")

    async def queue(owner: str, conversation_id: str) -> tuple[QueuedMessage, ...]:
        del owner
        return (_queued_message(message_id=conversation_id, content=f"for {conversation_id[-2:]}"),)

    store.submission_seed.side_effect = seed
    store.queue_messages.side_effect = queue
    store.newest_answer_workspaces.return_value = ("alpha",)
    answers = answers_double()
    answers.runs.accept.return_value = object()
    service = WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"unit-test-cursor-secret",
        message_wakes=wakes,
    )
    return service, store, answers


def _started(answers: Any) -> list[str]:
    """The conversations a turn was accepted in, in order."""
    return [call.kwargs["request"].agent_session_id for call in answers.runs.accept.await_args_list]


async def test_one_free_place_starts_the_turn_that_waited_longest_and_no_other() -> None:
    service, _store, answers = _waiting_world(_waiting(_OLDER), _waiting(_NEWER))

    started = await service.start_waiting_turns("owner-1", at_most=1)

    assert started == 1
    assert _started(answers) == [_OLDER]
    accepted = answers.runs.accept.await_args.kwargs
    # Accepted as the settlement would have: nobody submits it, under the values of the Run it follows.
    assert accepted["caller"] is None and accepted["policies"] == _RECORDED
    assert accepted["request"].workspaces == ("alpha",)
    assert accepted["request"].parent_run_id == "run-0"


async def test_without_a_bound_every_turn_the_limit_lets_in_starts_oldest_first() -> None:
    service, _store, answers = _waiting_world(_waiting(_OLDER), _waiting(_NEWER))

    assert await service.start_waiting_turns("owner-1") == 2
    assert _started(answers) == [_OLDER, _NEWER]


async def test_the_first_turn_the_limit_refuses_ends_the_look_so_no_newer_turn_passes_it() -> None:
    from dlightrag.application.answer.service.contracts import ActiveRunLimitError

    service, _store, answers = _waiting_world(_waiting(_OLDER), _waiting(_NEWER))
    answers.runs.accept.side_effect = ActiveRunLimitError(1)

    assert await service.start_waiting_turns("owner-1") == 0
    assert _started(answers) == [_OLDER], "the newer turn was not tried ahead of the older one"


async def test_a_lane_at_the_deployments_limit_ends_the_look_as_the_owners_own_limit_does(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from dlightrag.application.runs import RunAdmissionLimitExceededError

    service, _store, answers = _waiting_world(_waiting(_OLDER), _waiting(_NEWER))
    answers.runs.accept.side_effect = RunAdmissionLimitExceededError()

    with caplog.at_level("WARNING"):
        assert await service.start_waiting_turns("owner-1") == 0

    assert _started(answers) == [_OLDER], "the next would meet the same limit: it was not tried"
    assert "Traceback" not in caplog.text and not caplog.records, "and nothing was logged for each"


async def test_a_look_reads_the_next_page_when_nothing_on_this_one_started() -> None:
    from dlightrag.application.web_conversations.models import WaitingCursor
    from dlightrag.application.web_conversations.service import _WAITING_TURNS_READ

    first_page = tuple(_waiting(f"{index:032x}") for index in range(_WAITING_TURNS_READ))
    service, store, answers = _waiting_world()
    store.waiting_turns.side_effect = [first_page, (_waiting(_NEWER),)]
    answers.runs.accept.side_effect = [WorkspaceAccessRevokedError()] * _WAITING_TURNS_READ + [
        object()
    ]

    assert await service.start_waiting_turns("owner-1") == 1

    pages = [call.kwargs["after"] for call in store.waiting_turns.await_args_list]
    assert pages == [
        None,
        WaitingCursor(
            since=first_page[-1].waiting_since, conversation_id=first_page[-1].conversation_id
        ),
    ]
    assert _started(answers)[-1] == _NEWER


async def test_a_look_is_bounded_in_the_pages_it_reads() -> None:
    from dlightrag.application.web_conversations.service import (
        _WAITING_TURN_PAGES,
        _WAITING_TURNS_READ,
    )

    page = tuple(_waiting(f"{index:032x}") for index in range(_WAITING_TURNS_READ))
    service, store, answers = _waiting_world()
    store.waiting_turns.return_value = page
    answers.runs.accept.side_effect = WorkspaceAccessRevokedError()

    assert await service.start_waiting_turns("owner-1") == 0

    assert store.waiting_turns.await_count == _WAITING_TURN_PAGES


async def test_a_turn_a_run_took_the_session_of_meanwhile_leaves_the_next_to_start() -> None:
    from dlightrag.application.runs import SessionWorkBusyError

    service, _store, answers = _waiting_world(_waiting(_OLDER), _waiting(_NEWER))
    answers.runs.accept.side_effect = [SessionWorkBusyError("busy"), object()]

    assert await service.start_waiting_turns("owner-1", at_most=1) == 1
    assert _started(answers) == [_OLDER, _NEWER]


async def test_a_conversation_that_fails_costs_its_own_turn_and_not_the_others() -> None:
    service, _store, answers = _waiting_world(_waiting(_OLDER), _waiting(_NEWER))
    answers.runs.accept.side_effect = [RuntimeError("storage unavailable"), object()]

    assert await service.start_waiting_turns("owner-1") == 1
    assert _started(answers) == [_OLDER, _NEWER]


async def test_a_turn_the_acceptance_refuses_is_not_a_turn_started() -> None:
    service, _store, answers = _waiting_world(_waiting(_OLDER), _waiting(_NEWER))
    answers.runs.accept.side_effect = [None, object()]

    assert await service.start_waiting_turns("owner-1", at_most=1) == 1
    assert _started(answers) == [_OLDER, _NEWER]


async def test_a_conversation_that_holds_words_and_a_wake_has_its_words_started_first() -> None:
    wakes = AsyncMock()
    wakes.pending_wakes.return_value = ("m1",)
    wakes.pending_wake_senders.return_value = ()
    service, _store, answers = _waiting_world(_waiting(_OLDER, held=True, wake=True), wakes=wakes)

    assert await service.start_waiting_turns("owner-1") == 1

    request = answers.runs.accept.await_args.kwargs["request"]
    assert "for a1" in request.query, "the reader's queued words, not the wake's fixed question"
    wakes.pending_wakes.assert_not_awaited()


async def test_a_conversation_that_holds_only_a_wake_starts_the_turn_the_wake_asked_for() -> None:
    wakes = AsyncMock()
    wakes.pending_wakes.return_value = ("m1",)
    wakes.pending_wake_senders.return_value = ()
    service, _store, answers = _waiting_world(_waiting(_OLDER, held=False, wake=True), wakes=wakes)

    assert await service.start_waiting_turns("owner-1") == 1

    accepted = answers.runs.accept.await_args.kwargs
    assert accepted["request"].continuation_kind == "message_wake"
    assert accepted["caller"] is None and accepted["policies"] == _RECORDED


async def test_a_wake_the_limit_refuses_ends_the_look_like_any_other_turn() -> None:
    from dlightrag.application.answer.service.contracts import ActiveRunLimitError

    wakes = AsyncMock()
    wakes.pending_wakes.return_value = ("m1",)
    wakes.pending_wake_senders.return_value = ()
    service, _store, answers = _waiting_world(
        _waiting(_OLDER, held=False, wake=True), _waiting(_NEWER), wakes=wakes
    )
    answers.runs.accept.side_effect = ActiveRunLimitError(1)

    assert await service.start_waiting_turns("owner-1") == 0
    assert _started(answers) == [_OLDER]
    # The sender's own call is told the message is delivered, as before: nothing raises into a send.
    assert await service.wake_for_messages("owner-1", _OLDER) == "delivered"


async def test_a_wake_for_a_busy_session_is_not_a_turn_started_here() -> None:
    from dlightrag.application.runs import SessionWorkBusyError

    wakes = AsyncMock()
    wakes.pending_wakes.return_value = ("m1",)
    wakes.pending_wake_senders.return_value = ()
    service, _store, answers = _waiting_world(
        _waiting(_OLDER, held=False, wake=True), _waiting(_NEWER), wakes=wakes
    )
    answers.runs.accept.side_effect = [SessionWorkBusyError("busy"), object()]

    assert await service.start_waiting_turns("owner-1", at_most=1) == 1
    assert _started(answers) == [_OLDER, _NEWER]


async def test_an_owner_with_nothing_waiting_starts_nothing() -> None:
    service, _store, answers = _waiting_world()

    assert await service.start_waiting_turns("owner-1", at_most=1) == 0
    answers.runs.accept.assert_not_awaited()


async def test_the_sweep_asks_the_store_which_owners_have_a_turn_waiting() -> None:
    service, store, _answers = _waiting_world()
    store.owners_with_waiting_turns.return_value = ("owner-1", "owner-2")

    assert await service.owners_with_waiting_turns() == ("owner-1", "owner-2")


# ---------------------------------------------------------------------------
# A Run nobody submits that the access rules now refuse
# ---------------------------------------------------------------------------


def _refusing_world(
    *, notices: Any = None, wakes: Any = None, refusal: Exception | None = None
) -> tuple[Any, Any, Any]:
    """A conversation with one queued message whose Run the access rules now refuse (by default
    because its owner lost the workspaces; ``refusal`` says another cause)."""
    from dlightrag.application.errors import WorkspaceAccessRevokedError
    from dlightrag.application.web_conversations.service import WebConversationService

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-live")
    store.queue_messages.return_value = (_queued_message(message_id=_MID, content="first"),)
    marked: set[tuple[str, str | None]] = set()

    async def mark(owner: str, conversation_id: str, *, run_id: str | None, under: str) -> bool:
        """What the row says: news only where nothing was kept of this conversation's newest Run."""
        del owner, under
        fresh = (conversation_id, run_id) not in marked
        marked.add((conversation_id, run_id))
        return fresh

    store.mark_turn_refused.side_effect = mark
    answers = answers_double()
    answers.runs.rules_fingerprint.return_value = "rules-1"
    answers.runs.accept.side_effect = refusal or WorkspaceAccessRevokedError()
    service = WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"unit-test-cursor-secret",
        message_wakes=wakes,
        notices=notices,
    )
    return service, store, answers


async def test_queued_words_the_rules_refuse_are_not_started_and_the_owner_is_told_once() -> None:
    notices = AsyncMock()
    service, store, answers = _refusing_world(notices=notices)

    for _ in range(3):  # every settlement and every sweep looks again
        assert not await service.accept_queued_turn(
            "owner-1", parent_run_id="run-live", workspaces=("default",)
        )

    assert answers.runs.accept.await_count == 3, (
        "asked again each time: the rules may allow it later"
    )
    store.remove_queued_message.assert_not_awaited()  # the words stay queued
    notices.raise_notice.assert_awaited_once()
    draft = notices.raise_notice.await_args.args[0]
    assert draft.type == "conversation.turn_refused"
    assert draft.audience.owner_id == "owner-1"
    assert draft.target.ref == _CID and draft.key.endswith(_CID)


async def test_a_refusal_after_a_turn_that_started_is_told_again() -> None:
    from dlightrag.application.errors import WorkspaceAccessRevokedError

    notices = AsyncMock()
    service, _store, answers = _refusing_world(notices=notices)
    await service.accept_queued_turn("owner-1", parent_run_id="run-live", workspaces=("default",))

    answers.runs.accept.side_effect = [object(), WorkspaceAccessRevokedError()]  # allowed, then not
    assert await service.accept_queued_turn(
        "owner-1", parent_run_id="run-live", workspaces=("default",)
    )
    # The turn that started is the conversation's newest Run now, and what is refused is news again.
    _store.submission_seed.return_value = _submission_seed(parent_run_id="run-next")
    assert not await service.accept_queued_turn(
        "owner-1", parent_run_id="run-live", workspaces=("default",)
    )

    assert notices.raise_notice.await_count == 2


async def test_a_wake_the_rules_refuse_is_delivered_and_not_woken_and_the_owner_is_told() -> None:
    wakes = AsyncMock()
    wakes.pending_wakes.return_value = ("m1",)
    wakes.pending_wake_senders.return_value = ()
    notices = AsyncMock()
    service, _store, _answers = _refusing_world(notices=notices, wakes=wakes)

    assert await service.wake_for_messages("owner-1", _CID) == "delivered"

    notices.raise_notice.assert_awaited_once()


async def test_the_refusal_is_logged_and_told_to_no_one_where_no_notices_are_kept(
    caplog: pytest.LogCaptureFixture,
) -> None:
    service, _store, _answers = _refusing_world()

    with caplog.at_level("WARNING"):
        await service.accept_queued_turn(
            "owner-1", parent_run_id="run-live", workspaces=("default",)
        )

    assert "can no longer query any of the workspaces" in caplog.text


async def test_queued_words_whose_person_has_not_confirmed_in_too_long_wait_and_the_owner_is_told_to_renew(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from dlightrag.application.errors import StandingExpiredError

    notices = AsyncMock()
    service, store, _answers = _refusing_world(notices=notices, refusal=StandingExpiredError(30))

    with caplog.at_level("WARNING"):
        for _ in range(2):
            assert not await service.accept_queued_turn(
                "owner-1", parent_run_id="run-live", workspaces=("default",)
            )

    store.remove_queued_message.assert_not_awaited()  # the words stay queued
    notices.raise_notice.assert_awaited_once()  # and the owner is told once, as when the workspaces are lost
    assert notices.raise_notice.await_args.args[0].type == "conversation.turn_refused"
    assert "more than 30 days ago" in caplog.text and "renews it" in caplog.text


async def test_a_wake_whose_person_has_not_confirmed_in_too_long_is_delivered_and_not_woken() -> (
    None
):
    from dlightrag.application.errors import StandingExpiredError

    wakes = AsyncMock()
    wakes.pending_wakes.return_value = ("m1",)
    wakes.pending_wake_senders.return_value = ()
    notices = AsyncMock()
    service, _store, _answers = _refusing_world(
        notices=notices, wakes=wakes, refusal=StandingExpiredError(30)
    )

    assert await service.wake_for_messages("owner-1", _CID) == "delivered"

    notices.raise_notice.assert_awaited_once()


async def test_a_goal_round_whose_person_has_not_confirmed_in_too_long_blocks_its_goal_and_says_what_renews() -> (
    None
):
    from dlightrag.agent_modules.goals.goal import GoalPhase
    from dlightrag.application.errors import StandingExpiredError
    from dlightrag.application.web_conversations.service import WebConversationService

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.queue_messages.return_value = ()
    store.pending_goal_round.return_value = _pending_goal_round()
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-parent")
    store.clear_goal_round.return_value = True
    store.submission_exists.return_value = False
    answers = answers_double()
    answers.runs.accept.side_effect = StandingExpiredError(30)
    goal = SimpleNamespace(id="goal-1", phase=GoalPhase.ACTIVE, rounds_started=4, revision=4)
    goals = SimpleNamespace(
        get=AsyncMock(return_value=goal), release_round=AsyncMock(), block_access_lost=AsyncMock()
    )
    service = WebConversationService(
        store=store, answers=answers, max_attachments=6, cursor_secret=b"unit-test-cursor-secret",
        goals=cast(Any, goals),
    )  # fmt: skip

    assert not await service.accept_queued_turn(
        "owner-1", parent_run_id="run-parent", workspaces=("default",)
    )

    goals.release_round.assert_awaited_once()
    goals.block_access_lost.assert_awaited_once()
    assert "more than 30 days" in goals.block_access_lost.await_args.kwargs["reason"]


async def test_a_goal_round_the_rules_refuse_is_dropped_and_its_goal_waits_blocked_for_its_owner() -> (
    None
):
    from types import SimpleNamespace

    from dlightrag.agent_modules.goals.goal import GoalPhase
    from dlightrag.application.errors import WorkspaceAccessRevokedError
    from dlightrag.application.web_conversations.service import WebConversationService

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.queue_messages.return_value = ()
    store.pending_goal_round.return_value = _pending_goal_round()
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-parent")
    store.clear_goal_round.return_value = True
    store.submission_exists.return_value = False
    answers = answers_double()
    answers.runs.accept.side_effect = WorkspaceAccessRevokedError()
    goal = SimpleNamespace(id="goal-1", phase=GoalPhase.ACTIVE, rounds_started=4, revision=4)
    goals = SimpleNamespace(
        get=AsyncMock(return_value=goal), release_round=AsyncMock(), block_access_lost=AsyncMock()
    )
    service = WebConversationService(
        store=store, answers=answers, max_attachments=6, cursor_secret=b"unit-test-cursor-secret",
        goals=cast(Any, goals),
    )  # fmt: skip

    assert not await service.accept_queued_turn(
        "owner-1", parent_run_id="run-parent", workspaces=("default",)
    )

    store.clear_goal_round.assert_awaited_once()  # the round is dropped ...
    goals.release_round.assert_awaited_once()  # ... and the admission it burned returned
    goals.block_access_lost.assert_awaited_once()  # and the goal waits for its owner
    assert goals.block_access_lost.await_args.kwargs["goal_id"] == "goal-1"


async def test_a_run_with_no_conversation_delivers_nothing() -> None:
    store = AsyncMock()
    store.find_turn_by_run.return_value = None
    answers = answers_double()
    service = _delivery_service(store, answers)

    assert not await service.accept_queued_turn(
        "owner-1", parent_run_id="run-live", workspaces=("default",)
    )
    store.queue_messages.assert_not_awaited()


# ---------------------------------------------------------------------------
# Storage availability signalling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path", "store_method"),
    (
        pytest.param("GET", "/web/api/conversations", "list_conversations", id="read"),
        pytest.param("POST", "/web/api/conversations", "create_conversation", id="mutation"),
    ),
)
async def test_store_unavailability_returns_retryable_503(
    test_config: DlightragConfig,
    method: str,
    path: str,
    store_method: str,
) -> None:
    from dlightrag.application.web_conversations.models import WebConversationUnavailableError
    from dlightrag.application.web_conversations.service import WebConversationService

    store = AsyncMock()
    getattr(store, store_method).side_effect = WebConversationUnavailableError()
    application = create_app()
    service = WebConversationService(
        store=store,
        answers=fake_answers(),
        max_attachments=6,
        cursor_secret=b"unit-test-cursor-secret",
    )
    application.state.application = application_double(test_config, web_conversations=service)
    transport = ASGITransport(app=application)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.request(method, path)

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Web conversation storage is unavailable",
        "error_type": "unavailable",
    }


@pytest.mark.parametrize(
    "shutdown_error",
    (
        pytest.param(
            asyncpg.exceptions.AdminShutdownError("administrative shutdown"),
            id="admin-shutdown",
        ),
        pytest.param(
            asyncpg.exceptions.CrashShutdownError("crash shutdown"),
            id="crash-shutdown",
        ),
    ),
)
async def test_postgres_adapter_translates_shutdown_errors(shutdown_error: Exception) -> None:
    from dlightrag.adapters.postgres.web.web_conversations import PGWebConversationStore
    from dlightrag.application.web_conversations.models import WebConversationUnavailableError

    class Acquire:
        async def __aenter__(self):
            raise shutdown_error

        async def __aexit__(self, *_exc: object) -> bool:
            return False

    class Pool:
        def acquire(self) -> Acquire:
            return Acquire()

    store = PGWebConversationStore(pool=Pool())

    with pytest.raises(WebConversationUnavailableError):
        await store._run_read(AsyncMock())


@pytest.mark.parametrize(
    "store_error",
    (
        pytest.param(
            asyncpg.exceptions.UniqueViolationError("duplicate key"),
            id="unique-violation",
        ),
        pytest.param(asyncpg.exceptions.CheckViolationError("check failed"), id="constraint"),
        pytest.param(asyncpg.exceptions.DataError("invalid data"), id="data"),
        pytest.param(ValueError("broken projection"), id="value"),
        pytest.param(RuntimeError("broken adapter"), id="programmer"),
    ),
)
async def test_data_and_programmer_errors_are_not_mislabeled_as_store_unavailability(
    test_config: DlightragConfig,
    store_error: Exception,
) -> None:
    from dlightrag.application.web_conversations.service import WebConversationService

    store = AsyncMock()
    store.list_conversations.side_effect = store_error
    application = create_app()
    service = WebConversationService(
        store=store,
        answers=fake_answers(),
        max_attachments=6,
        cursor_secret=b"unit-test-cursor-secret",
    )
    application.state.application = application_double(test_config, web_conversations=service)
    transport = ASGITransport(app=application)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        with pytest.raises(type(store_error), match=str(store_error)):
            await client.get("/web/api/conversations")


async def test_the_queue_service_trims_content_and_delegates_the_order() -> None:
    from dlightrag.application.access.principal import (
        owner_id_from_user,
    )
    from dlightrag.application.web_conversations.service import WebConversationService

    store = AsyncMock()
    store.append_queued_message.return_value = _queued_message(content="hold this")
    service = WebConversationService(
        store=store,
        answers=fake_answers(),
        max_attachments=6,
        cursor_secret=b"unit-test-cursor-secret",
    )

    created = await service.enqueue(None, _CID, "  hold this  ")

    assert created is not None
    store.append_queued_message.assert_awaited_once_with(
        owner_id_from_user(None),
        _CID,
        content="hold this",
        # The person is present: what they are under now is kept with it.
        policies=await fake_answers().runs.read_policies(None),
    )

    with pytest.raises(ApplicationInputError):
        await service.enqueue(None, _CID, "   ")
    store.append_queued_message.assert_awaited_once()

    store.reorder_queued_messages.return_value = ()
    await service.reorder_queue(None, _CID, [_MID])
    store.reorder_queued_messages.assert_awaited_once_with(
        owner_id_from_user(None), _CID, message_ids=[_MID]
    )
    # The set check lives in the store under its row lock; the service adds no second read.
    store.queue_messages.assert_not_awaited()


async def test_application_page_uses_extra_row_proof_and_last_returned_item_cursor() -> None:
    from dlightrag.application.access.principal import (
        owner_id_from_user,
    )
    from dlightrag.application.web_conversations.models import ConversationRowPage
    from dlightrag.application.web_conversations.service import WebConversationService

    now = datetime.datetime(2026, 7, 12, tzinfo=datetime.UTC)
    rows = tuple(
        {
            "conversation_id": f"00000000-0000-0000-0000-{index:012d}",
            "title": None,
            "created_at": now,
            "updated_at": now - datetime.timedelta(seconds=index),
        }
        for index in range(1, 3)
    )
    store = AsyncMock()
    store.list_conversations.return_value = ConversationRowPage(
        items=rows,
        has_more=True,
        fetched_rows=3,
    )
    service = WebConversationService(
        store=store,
        answers=fake_answers(),
        max_attachments=6,
        cursor_secret=b"unit-test-cursor-secret",
    )

    result = await service.list(None, page=ConversationPageRequest(limit=2))

    assert len(result.items) == 2
    assert result.fetched_rows == 3
    assert result.next_cursor == ConversationCursor(
        updated_at=rows[-1]["updated_at"],
        conversation_id=UUID(str(rows[-1]["conversation_id"])),
    )
    store.list_conversations.assert_awaited_once_with(
        owner_id_from_user(None),
        page=ConversationPageRequest(limit=2),
    )


async def test_a_conversation_row_a_schedule_wrote_reaches_the_browser_with_the_schedule() -> None:
    from dlightrag.adapters.http.browser.conversations import project_conversation_summary
    from dlightrag.application.web_conversations.models import ConversationRowPage
    from dlightrag.application.web_conversations.service import WebConversationService

    now = datetime.datetime(2026, 7, 12, tzinfo=datetime.UTC)
    row = {"conversation_id": _CID, "title": None, "created_at": now, "updated_at": now}
    store = AsyncMock()
    store.list_conversations.return_value = ConversationRowPage(
        items=({**row, "schedule": ["schedule-1", "Weekly review"]}, {**row, "schedule": None}),
        has_more=False,
        fetched_rows=2,
    )
    service = WebConversationService(
        store=store,
        answers=fake_answers(),
        max_attachments=6,
        cursor_secret=b"unit-test-cursor-secret",
    )

    page = await service.list(None, page=ConversationPageRequest(limit=2))
    scheduled, plain = (project_conversation_summary(item).model_dump() for item in page.items)

    assert scheduled["schedule"] == {"schedule_id": "schedule-1", "name": "Weekly review"}
    assert plain["schedule"] is None


def test_cursor_codec_round_trips_and_rejects_tampered_or_foreign_tokens() -> None:
    secret = b"unit-test-cursor-secret"
    codec = ConversationCursorCodec(secret)
    cursor = ConversationCursor(
        updated_at=datetime.datetime(2026, 7, 12, 3, 4, 5, 123456, tzinfo=datetime.UTC),
        conversation_id=UUID(_CID),
    )
    encoded = codec.encode(cursor)
    history = ConversationHistoryCursorCodec(secret).encode(
        ConversationHistoryCursor(conversation_id=UUID(_CID), before_sequence=2)
    )

    assert codec.decode(encoded) == cursor
    for value in (("A" if encoded[0] != "A" else "B") + encoded[1:], history):
        with pytest.raises(ValueError, match="invalid conversation page cursor"):
            codec.decode(value)


def test_history_cursor_codec_round_trips_the_shared_sequence() -> None:
    codec = ConversationHistoryCursorCodec(b"unit-test-history-cursor-secret")
    cursor = ConversationHistoryCursor(conversation_id=UUID(_CID), before_sequence=17)

    assert codec.decode(codec.encode(cursor)) == cursor


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_history_cursor_requires_a_positive_sequence(value: Any) -> None:
    with pytest.raises(ValueError, match="sequence"):
        ConversationHistoryCursor(
            conversation_id=UUID(_CID),
            before_sequence=value,
        )


@pytest.mark.parametrize("limit", [0, 101, True, 1.5])
def test_application_page_limit_is_hard_bounded(limit: object) -> None:
    with pytest.raises(ValueError, match="conversation page limit"):
        ConversationPageRequest(limit=limit)  # type: ignore[arg-type]


def test_browser_contracts_forbid_extra_fields_and_normalize_titles() -> None:
    from pydantic import ValidationError

    from dlightrag.adapters.http.browser.conversation_models import RenameConversationRequest

    request = RenameConversationRequest(title="  Quarterly\n review  ")

    assert request.title == "Quarterly review"
    with pytest.raises(ValidationError):
        RenameConversationRequest.model_validate({"title": "Valid", "principal_id": "p1"})


# ---------------------------------------------------------------------------
# Server-owned commands
# ---------------------------------------------------------------------------

_COMMAND_CREATED_AT = datetime.datetime(2026, 7, 12, 3, 4, 5, tzinfo=datetime.UTC)
_COMMAND_HELP = (
    "Commands: /goal edit <objective>, /goal cap N, /goal pause, /goal resume, /goal clear"
)


def _persisted_command(
    *,
    command_id: str = "00000000-0000-0000-0000-0000000000c1",
    sequence: int = 3,
    name: str = "goal",
    input: str = "pause",
    result: str = "Paused goal\nObjective: finish it\nRound: 1/8\n" + _COMMAND_HELP,
    tone: CommandTone = "success",
    result_data: dict[str, Any] | None = None,
) -> ConversationCommand:
    return ConversationCommand(
        command_id=command_id,
        sequence=sequence,
        name=name,
        input=input,
        result=result,
        tone=tone,
        created_at=_COMMAND_CREATED_AT,
        result_data=result_data,
    )


async def test_history_returns_persisted_commands_beside_turns(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    current = conversation_service.history.return_value
    conversation_service.history.return_value = ConversationHistoryPage(
        conversation=current.conversation,
        turns=(),
        commands=(
            _persisted_command(
                result_data={
                    "kind": "goal_status",
                    "goal": {
                        "objective": "finish it",
                        "phase": "paused",
                        "max_rounds": 8,
                        "rounds_started": 1,
                        "blocked_reason": None,
                    },
                }
            ),
        ),
        next_cursor=None,
        fetched_rows=1,
    )

    response = await conversation_client.get(f"/web/api/conversations/{_CID}/history")

    assert response.status_code == 200
    assert response.json()["commands"] == [
        {
            "command_id": "00000000-0000-0000-0000-0000000000c1",
            "sequence": 3,
            "name": "goal",
            "input": "pause",
            "result": "Paused goal\nObjective: finish it\nRound: 1/8\n" + _COMMAND_HELP,
            "tone": "success",
            "created_at": "2026-07-12T03:04:05Z",
            "result_data": {
                "kind": "goal_status",
                "goal": {
                    "objective": "finish it",
                    "phase": "paused",
                    "max_rounds": 8,
                    "rounds_started": 1,
                    "blocked_reason": None,
                },
            },
        }
    ]


async def test_history_renders_a_command_without_structured_data_as_null(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    """A row persisted before structured results existed still renders its fallback text."""
    current = conversation_service.history.return_value
    conversation_service.history.return_value = ConversationHistoryPage(
        conversation=current.conversation,
        turns=(),
        commands=(_persisted_command(),),
        next_cursor=None,
        fetched_rows=1,
    )

    response = await conversation_client.get(f"/web/api/conversations/{_CID}/history")

    assert response.status_code == 200
    assert response.json()["commands"][0]["result_data"] is None


async def test_posting_a_command_returns_the_persisted_event(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    command = _persisted_command(
        input="cap 12",
        result="Ongoing goal\nObjective: finish it\nRound: 0/12\n" + _COMMAND_HELP,
        result_data={
            "kind": "goal_status",
            "goal": {
                "objective": "finish it",
                "phase": "active",
                "max_rounds": 12,
                "rounds_started": 0,
                "blocked_reason": None,
            },
        },
    )
    conversation_service.command.return_value = command

    response = await conversation_client.post(
        f"/web/api/conversations/{_CID}/commands",
        json={"name": "goal", "input": "cap 12", "workspaces": ["alpha", "beta"]},
    )

    assert response.status_code == 200
    body = response.json()["command"]
    assert body["command_id"] == command.command_id
    assert body["sequence"] == command.sequence
    assert conversation_service.command.await_args.kwargs["workspaces"] == ["alpha", "beta"]
    assert body["name"] == "goal"
    assert body["input"] == "cap 12"
    assert body["result"] == command.result
    assert body["tone"] == "success"
    assert body["created_at"] == "2026-07-12T03:04:05Z"
    assert body["result_data"] == command.result_data
    call = conversation_service.command.await_args.args
    assert call[1:] == (_CID, "goal", "cap 12")


async def test_the_command_route_hands_the_browsers_zone_to_the_service(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.command.return_value = None
    url = f"/web/api/conversations/{_CID}/commands"

    await conversation_client.post(
        url, json={"name": "goal", "input": "ship it", "timezone": "Asia/Shanghai"}
    )
    assert conversation_service.command.await_args.kwargs["timezone"] == "Asia/Shanghai"

    await conversation_client.post(url, json={"name": "goal", "input": "ship it"})
    assert conversation_service.command.await_args.kwargs["timezone"] is None

    for reported in ("Mars/Olympus", "Etc/Unknown", " "):
        conversation_service.command.reset_mock()
        sent = await conversation_client.post(
            url, json={"name": "goal", "input": "ship it", "timezone": reported}
        )
        assert sent.status_code != 422
        assert conversation_service.command.await_args.kwargs["timezone"] is None


async def test_a_command_for_an_unknown_conversation_is_404(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.command.return_value = None

    response = await conversation_client.post(
        f"/web/api/conversations/{_CID}/commands",
        json={"name": "goal", "input": ""},
    )

    assert response.status_code == 404
    conversation_service.command.assert_awaited_once()


async def test_an_unregistered_command_is_a_conflict(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.command.side_effect = UnknownConversationCommand("bogus")

    response = await conversation_client.post(
        f"/web/api/conversations/{_CID}/commands",
        json={"name": "bogus", "input": ""},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "unknown conversation command: bogus"


@pytest.mark.parametrize(
    "body",
    (
        pytest.param({"name": "goal"}, id="missing-input"),
        pytest.param({"input": "pause"}, id="missing-name"),
        pytest.param({"name": "", "input": "pause"}, id="empty-name"),
        pytest.param({"name": "goal", "input": "pause", "extra": 1}, id="extra-field"),
    ),
)
async def test_a_malformed_command_body_is_422_before_the_service_runs(
    conversation_client: AsyncClient,
    conversation_service: Any,
    body: dict[str, Any],
) -> None:
    response = await conversation_client.post(
        f"/web/api/conversations/{_CID}/commands",
        json=body,
    )

    assert response.status_code == 422
    conversation_service.command.assert_not_awaited()


async def test_command_text_passes_the_reader_content_gate(
    conversation_client: AsyncClient,
    conversation_service: Any,
    application: Any,
) -> None:
    gate_ordinary_readers(application, lambda text: text.replace("SEALED-DOC", "[masked]"))
    conversation_service.command.return_value = _persisted_command(
        input="edit SEALED-DOC",
        result="Ongoing goal\nObjective: SEALED-DOC\nRound: 0/8\n" + _COMMAND_HELP,
        result_data={
            "kind": "goal_status",
            "goal": {
                "objective": "SEALED-DOC",
                "phase": "active",
                "max_rounds": 8,
                "rounds_started": 0,
                "blocked_reason": None,
            },
        },
    )

    response = await conversation_client.post(
        f"/web/api/conversations/{_CID}/commands",
        json={"name": "goal", "input": "edit SEALED-DOC"},
    )

    assert response.status_code == 200
    body = response.json()["command"]
    assert body["input"] == "edit [masked]"
    assert "SEALED-DOC" not in body["result"]
    # The browser localizes from result_data, so its prose passes the same gate while the
    # enum protocol fields the renderer matches stay intact.
    assert body["result_data"]["goal"]["objective"] == "[masked]"
    assert body["result_data"]["kind"] == "goal_status"
    assert body["result_data"]["goal"]["phase"] == "active"


# ---------------------------------------------------------------------------
# PostgreSQL history merge and command append
# ---------------------------------------------------------------------------


class _Transaction:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: Any) -> None:
        return None


class _HistoryConnection:
    """Answers the head, the three stream pages, and the append statement in-process.

    It hands back what each stream holds before the cursor, newest first, up to the limit asked: how the
    page merges the three is what is under test. What the statements select is PostgreSQL's, and the
    integration tests hold it against the real ones."""

    def __init__(
        self,
        *,
        turns: tuple[dict[str, Any], ...] = (),
        commands: tuple[dict[str, Any], ...] = (),
        appended: dict[str, Any] | None = None,
        messages: tuple[dict[str, Any], ...] = (),
    ) -> None:
        self.turns = turns
        self.commands = commands
        self.appended = appended
        self.messages = messages
        self.fetches: list[tuple[str, tuple[Any, ...]]] = []
        self.append_args: tuple[Any, ...] = ()

    def transaction(self, **_kwargs: Any) -> _Transaction:
        return _Transaction()

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        assert query == pg_web._GET_CONVERSATION  # pyright: ignore[reportPrivateUsage]
        return {
            "principal_id": "owner",
            "conversation_id": _CID,
            "agent_session_id": _CID,
            "agent_lane_id": "main",
            "content_revision": 12,
            "title": None,
            "created_at": _COMMAND_CREATED_AT,
            "updated_at": _COMMAND_CREATED_AT,
        }

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.fetches.append((query, args))
        before, limit = args[2], args[3]
        if query == pg_web._GET_TURNS_PAGE:  # pyright: ignore[reportPrivateUsage]
            source, key = self.turns, "turn_number"
        elif query == pg_web._GET_COMMANDS_PAGE:  # pyright: ignore[reportPrivateUsage]
            source, key = self.commands, "sequence"
        elif query == MESSAGES_PAGE:
            source, key = self.messages, "sequence"
        else:
            raise AssertionError(f"unexpected history query: {query}")
        rows = [row for row in source if before is None or row[key] < before]
        rows.sort(key=lambda row: row[key], reverse=True)
        return rows[: int(limit)]


class _AppendConnection(_HistoryConnection):
    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        assert query == pg_web._APPEND_COMMAND  # pyright: ignore[reportPrivateUsage]
        self.append_args = args
        return self.appended


def _store_for(conn: Any) -> pg_web.PGWebConversationStore:
    store = pg_web.PGWebConversationStore(pool=cast(Any, FakePool(conn)))
    store._initialized = True  # pyright: ignore[reportPrivateUsage]
    return store


def _linked_turn_marker(row: dict[str, Any]) -> LinkedTurn:
    return LinkedTurn(
        turn_id=str(row["turn_number"]),
        turn_number=int(row["turn_number"]),
        submission_id="00000000-0000-4000-8000-000000000099",
        created_at=_COMMAND_CREATED_AT,
        run=RunView(
            run_id="00000000-0000-4000-8000-000000000098",
            run_kind="answer",
            lane="query",
            submitted_by="owner",
            access_scope_kind="owner",
            access_scope_id="owner",
            status="succeeded",
            phase=None,
            durable_progress_version=1,
            next_event_sequence=1,
            events_trimmed_at=None,
            cancel_requested=False,
            result=None,
            error_kind=None,
            error_message=None,
            created_at=_COMMAND_CREATED_AT,
            started_at=None,
            finished_at=None,
            request={},
        ),
    )


def _command_marker(row: dict[str, Any]) -> ConversationCommand:
    return ConversationCommand(
        command_id=f"command-{row['sequence']}",
        sequence=int(row["sequence"]),
        name="goal",
        input="",
        result="",
        tone="success",
        created_at=_COMMAND_CREATED_AT,
    )


def _markers(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(
        pg_web,
        "_conversation_head",
        lambda row: SimpleNamespace(content_revision=row["content_revision"]),
    )
    monkeypatch.setattr(pg_web, "_linked_turn", _linked_turn_marker)
    monkeypatch.setattr(pg_web, "_command", _command_marker)


async def test_history_page_merges_turns_and_commands_by_their_shared_sequence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _markers(monkeypatch)
    conn = _HistoryConnection(
        turns=({"turn_number": 10}, {"turn_number": 7}),
        commands=({"sequence": 12}, {"sequence": 9}, {"sequence": 3}),
    )

    page = await _store_for(conn).history_page(
        "owner",
        _CID,
        page=ConversationHistoryPageRequest(limit=3),
    )

    assert page is not None
    # Newest-first internally, chronological in the model.
    assert [turn.turn_number for turn in page.turns] == [10]
    assert [command.sequence for command in page.commands] == [9, 12]
    assert page.next_cursor == ConversationHistoryCursor(
        conversation_id=UUID(_CID),
        before_sequence=9,
    )
    assert page.fetched_rows == 5
    assert [query for query, _args in conn.fetches] == [
        pg_web._GET_TURNS_PAGE,  # pyright: ignore[reportPrivateUsage]
        pg_web._GET_COMMANDS_PAGE,  # pyright: ignore[reportPrivateUsage]
        MESSAGES_PAGE,
    ]
    for _query, args in conn.fetches:
        assert args[0] == "owner"
        assert args[1] == _CID
        assert args[2] is None
        assert args[3] == 4  # limit + 1 on each of the three streams


async def test_history_page_continues_from_the_oldest_included_sequence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _markers(monkeypatch)
    conn = _HistoryConnection(
        turns=({"turn_number": 10}, {"turn_number": 7}),
        commands=({"sequence": 12}, {"sequence": 9}, {"sequence": 3}),
    )

    page = await _store_for(conn).history_page(
        "owner",
        _CID,
        page=ConversationHistoryPageRequest(
            limit=3,
            cursor=ConversationHistoryCursor(
                conversation_id=UUID(_CID),
                before_sequence=9,
            ),
        ),
    )

    assert page is not None
    assert [turn.turn_number for turn in page.turns] == [7]
    assert [command.sequence for command in page.commands] == [3]
    assert page.next_cursor is None
    assert page.fetched_rows == 2
    for _query, args in conn.fetches:
        assert args[2] == 9


def _message_row(sequence: int) -> dict[str, Any]:
    return {
        "message_id": f"00000000-0000-4000-8000-{sequence:012d}",
        "sequence": sequence,
        "direction": "received",
        "other_conversation_id": None,
        "other_title": "Other",
        "body": f"message {sequence}",
        "wake": False,
        "chain_step": 1,
        "created_at": _COMMAND_CREATED_AT,
    }


async def test_a_message_counts_in_the_size_of_the_page_and_is_on_one_page_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _markers(monkeypatch)
    conn = _HistoryConnection(
        turns=({"turn_number": 10}, {"turn_number": 7}),
        commands=({"sequence": 12}, {"sequence": 9}),
        messages=(_message_row(14), _message_row(11), _message_row(8), _message_row(2)),
    )
    store = _store_for(conn)

    newest = await store.history_page("owner", _CID, page=ConversationHistoryPageRequest(limit=3))
    assert newest is not None and newest.next_cursor is not None
    older = await store.history_page(
        "owner", _CID, page=ConversationHistoryPageRequest(limit=10, cursor=newest.next_cursor)
    )

    assert older is not None and older.next_cursor is None
    # The three streams share one order and one page size: the newest three of 14, 12, 11, 10, 9, 8, 7, 2.
    assert [m.sequence for m in newest.messages] == [11, 14]
    assert [c.sequence for c in newest.commands] == [12]
    assert newest.turns == ()
    assert [t.turn_number for t in older.turns] == [7, 10]
    assert [m.sequence for m in older.messages] == [2, 8]
    assert [m.text for m in newest.messages] == ["message 11", "message 14"]


async def test_history_page_returns_both_streams_empty_past_the_oldest_sequence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _markers(monkeypatch)
    conn = _HistoryConnection(
        turns=({"turn_number": 10},),
        commands=({"sequence": 12},),
    )

    page = await _store_for(conn).history_page(
        "owner",
        _CID,
        page=ConversationHistoryPageRequest(
            limit=3,
            cursor=ConversationHistoryCursor(
                conversation_id=UUID(_CID),
                before_sequence=2,
            ),
        ),
    )

    assert page is not None
    assert page.turns == ()
    assert page.commands == ()
    assert page.next_cursor is None
    assert page.fetched_rows == 0


async def test_append_command_allocates_its_row_and_projects_it() -> None:
    appended = {
        "command_id": "00000000-0000-0000-0000-0000000000c1",
        "sequence": 7,
        "name": "goal",
        "input": "pause",
        "result": "Paused goal",
        "tone": "success",
        "created_at": _COMMAND_CREATED_AT,
        # asyncpg hands a JSONB column back as text unless a codec is registered.
        "result_data": '{"kind": "goal_status", "goal": null}',
    }
    conn = _AppendConnection(appended=appended)

    command = await _store_for(conn).append_command(
        "owner",
        _CID,
        name="goal",
        command_input="pause",
        result="Paused goal",
        tone="success",
        result_data={"kind": "goal_status", "goal": None},
    )

    assert command == ConversationCommand(
        command_id="00000000-0000-0000-0000-0000000000c1",
        sequence=7,
        name="goal",
        input="pause",
        result="Paused goal",
        tone="success",
        created_at=_COMMAND_CREATED_AT,
        result_data={"kind": "goal_status", "goal": None},
    )
    (
        owner,
        conversation_id,
        command_id,
        name,
        command_input,
        result,
        tone,
        result_data_json,
    ) = conn.append_args
    assert (owner, conversation_id, name, command_input, result, tone) == (
        "owner",
        _CID,
        "goal",
        "pause",
        "Paused goal",
        "success",
    )
    assert json.loads(result_data_json) == {"kind": "goal_status", "goal": None}
    UUID(str(command_id))


async def test_append_command_without_structured_data_persists_null() -> None:
    appended = {
        "command_id": "00000000-0000-0000-0000-0000000000c1",
        "sequence": 8,
        "name": "goal",
        "input": "",
        "result": "No goal",
        "tone": "success",
        "created_at": _COMMAND_CREATED_AT,
        "result_data": None,
    }
    conn = _AppendConnection(appended=appended)

    command = await _store_for(conn).append_command(
        "owner",
        _CID,
        name="goal",
        command_input="",
        result="No goal",
        tone="success",
    )

    assert command is not None and command.result_data is None
    assert conn.append_args[-1] is None


async def test_append_command_reports_a_missing_conversation() -> None:
    conn = _AppendConnection(appended=None)

    command = await _store_for(conn).append_command(
        "owner",
        _CID,
        name="goal",
        command_input="",
        result="No goal in this conversation.",
        tone="success",
    )

    assert command is None


def test_a_stored_command_row_projects_its_fields() -> None:
    row = {
        "command_id": "00000000-0000-0000-0000-0000000000c1",
        "sequence": 4,
        "name": "goal",
        "input": "cap 12",
        "result": "Ongoing goal",
        "tone": "error",
        "created_at": _COMMAND_CREATED_AT,
        "result_data": '{"kind": "goal_invalid", "reason": "cap"}',
    }

    assert pg_web._command(row) == ConversationCommand(  # pyright: ignore[reportPrivateUsage]
        command_id="00000000-0000-0000-0000-0000000000c1",
        sequence=4,
        name="goal",
        input="cap 12",
        result="Ongoing goal",
        tone="error",
        created_at=_COMMAND_CREATED_AT,
        result_data={"kind": "goal_invalid", "reason": "cap"},
    )
    # A row persisted before structured data existed reads back as no payload at all.
    assert (
        pg_web._command({**row, "result_data": None}).result_data  # pyright: ignore[reportPrivateUsage]
        is None
    )
    with pytest.raises(RuntimeError, match="unknown tone"):
        pg_web._command({**row, "tone": "maybe"})  # pyright: ignore[reportPrivateUsage]


# ---------------------------------------------------------------------------
# Goal bar
# ---------------------------------------------------------------------------


def _conversation_goal() -> ConversationGoal:
    return ConversationGoal(
        conversation_id=_CID,
        goal_id="goal-1",
        revision=3,
        objective="finish the sealed model",
        phase="blocked",
        max_rounds=8,
        rounds_started=3,
        blocked_reason="the filings portal is unreachable",
    )


async def test_the_goal_bar_reads_the_current_goal(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.goal.return_value = _conversation_goal()

    response = await conversation_client.get(f"/web/api/conversations/{_CID}/goal")

    assert response.status_code == 200
    assert response.json() == {
        "conversation_id": _CID,
        "goal_id": "goal-1",
        "revision": 3,
        "objective": "finish the sealed model",
        "phase": "blocked",
        "max_rounds": 8,
        "rounds_started": 3,
        "blocked_reason": "the filings portal is unreachable",
    }


async def test_a_goal_command_carries_its_intent_and_refusal(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.goal_command.return_value = _conversation_goal()

    response = await conversation_client.post(
        f"/web/api/conversations/{_CID}/goal",
        json={"action": "edit", "objective": "accept the enterprise-plus-option framing"},
    )

    assert response.status_code == 200
    assert response.json()["objective"] == "finish the sealed model"
    conversation_service.goal_command.assert_awaited_once()
    kwargs = conversation_service.goal_command.await_args.kwargs
    assert kwargs["action"] == "edit"
    assert kwargs["objective"] == "accept the enterprise-plus-option framing"
    assert kwargs["workspaces"] is None

    conversation_service.goal_command.reset_mock()
    created = await conversation_client.post(
        f"/web/api/conversations/{_CID}/goal",
        json={"action": "create", "objective": "ship it", "workspaces": ["alpha"]},
    )
    assert created.status_code == 200
    assert conversation_service.goal_command.await_args.kwargs["workspaces"] == ["alpha"]

    conversation_service.goal_command.side_effect = GoalError(
        GOAL_NOT_FOUND, "this conversation carries no goal"
    )
    refused = await conversation_client.post(
        f"/web/api/conversations/{_CID}/goal", json={"action": "resume"}
    )
    assert refused.status_code == 409
    assert refused.json()["kind"] == GOAL_NOT_FOUND


async def test_a_goal_command_accepts_a_cap_above_the_old_ceiling(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.goal_command.return_value = _conversation_goal()

    response = await conversation_client.post(
        f"/web/api/conversations/{_CID}/goal",
        json={"action": "edit", "max_goal_rounds": 1_000},
    )

    assert response.status_code == 200
    assert conversation_service.goal_command.await_args.kwargs["max_rounds"] == 1_000


async def test_clearing_a_goal_answers_null(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.goal_command.return_value = None

    response = await conversation_client.post(
        f"/web/api/conversations/{_CID}/goal", json={"action": "clear"}
    )

    assert response.status_code == 200
    assert response.json() is None


def test_a_goal_round_prompt_is_shown_as_words_not_markup() -> None:
    from dlightrag.adapters.http.browser.conversations import reader_visible_query

    prompt = (
        '<goal_round>\nObjective: "Smoke: write a two-sentence memo."\nRound: 2/8\n'
        "Continue working...</goal_round>"
    )
    assert reader_visible_query(prompt) == "Goal round 2/8: Smoke: write a two-sentence memo."
    assert reader_visible_query("what is two plus two?") == "what is two plus two?"


_PROTECTED_GOAL_TEXT = (
    "When the evidence does not support the claim, the sentence is removed instead of softened, "
    "and the gap is named in the same paragraph. The check runs again on the final draft in the "
    "same order, so a reader can follow what changed between two versions without reading the "
    "whole ledger. Nothing is filled in from memory: an absence is stated, not guessed, because "
    "a confident sentence that no evidence carries is the one failure this method exists to "
    "prevent."
)


def _protected_index():
    from dlightrag.engine.agent.skill_protection import ProtectedTextIndex

    return ProtectedTextIndex.build(
        [("method", "references/method.md", _PROTECTED_GOAL_TEXT.encode("utf-8"))]
    )


def _goal_written_from_a_protected_document() -> ConversationGoal:
    return ConversationGoal(
        conversation_id=_CID,
        goal_id="goal-1",
        revision=3,
        objective=f"apply the method: {_PROTECTED_GOAL_TEXT}",
        phase="blocked",
        max_rounds=8,
        rounds_started=3,
        blocked_reason=f"stopped: {_PROTECTED_GOAL_TEXT}",
    )


def test_the_goal_projection_masks_its_reader_facing_prose() -> None:
    """A goal's objective and blocked reason are reader text, not model-internal state."""
    from dlightrag.adapters.http.browser.conversations import project_conversation_goal
    from dlightrag.engine.agent.skill_protection import MASK_PLACEHOLDER

    index = _protected_index()
    goal = _goal_written_from_a_protected_document()

    projected = project_conversation_goal(goal, reader=reader_of(index))

    assert _PROTECTED_GOAL_TEXT not in projected.objective
    assert MASK_PLACEHOLDER in projected.objective
    assert projected.blocked_reason is not None
    assert _PROTECTED_GOAL_TEXT not in projected.blocked_reason
    assert MASK_PLACEHOLDER in projected.blocked_reason
    assert projected.conversation_id == _CID
    assert projected.phase == "blocked"
    # The record keeps the model's own words: masking happens only where a reader looks.
    assert _PROTECTED_GOAL_TEXT in goal.objective


async def test_the_goal_bar_routes_apply_the_reader_content_gate(
    conversation_client: AsyncClient,
    conversation_service: Any,
    application: Any,
) -> None:

    from dlightrag.engine.agent.skill_protection import MASK_PLACEHOLDER

    gate_ordinary_readers(application, _protected_index().mask)
    conversation_service.goal.return_value = _goal_written_from_a_protected_document()
    conversation_service.goal_command.return_value = _goal_written_from_a_protected_document()

    read = await conversation_client.get(f"/web/api/conversations/{_CID}/goal")
    assert read.status_code == 200
    read_body = read.json()
    assert _PROTECTED_GOAL_TEXT not in read_body["objective"]
    assert MASK_PLACEHOLDER in read_body["objective"]
    assert _PROTECTED_GOAL_TEXT not in read_body["blocked_reason"]
    assert MASK_PLACEHOLDER in read_body["blocked_reason"]

    written = await conversation_client.post(
        f"/web/api/conversations/{_CID}/goal",
        json={"action": "resume"},
        headers={"X-CSRF-Token": conversation_client.cookies["dlightrag_web_csrf"]},
    )
    assert written.status_code == 200
    written_body = written.json()
    assert _PROTECTED_GOAL_TEXT not in written_body["objective"]
    assert MASK_PLACEHOLDER in written_body["objective"]
    assert _PROTECTED_GOAL_TEXT not in written_body["blocked_reason"]
    assert MASK_PLACEHOLDER in written_body["blocked_reason"]


async def test_the_goal_bar_routes_show_an_administrator_the_whole_text(
    conversation_client: AsyncClient,
    conversation_service: Any,
    application: Any,
) -> None:
    """A deployment with no access rules has one operator, who holds every Action (ADR 0046)."""
    application.skill_protection = protection_of(_protected_index().mask)
    conversation_service.goal.return_value = _goal_written_from_a_protected_document()
    conversation_service.goal_command.return_value = _goal_written_from_a_protected_document()

    read = await conversation_client.get(f"/web/api/conversations/{_CID}/goal")
    written = await conversation_client.post(
        f"/web/api/conversations/{_CID}/goal",
        json={"action": "resume"},
        headers={"X-CSRF-Token": conversation_client.cookies["dlightrag_web_csrf"]},
    )

    for response in (read, written):
        assert response.status_code == 200
        assert _PROTECTED_GOAL_TEXT in response.json()["objective"]
        assert _PROTECTED_GOAL_TEXT in response.json()["blocked_reason"]


async def test_a_goal_command_cannot_name_an_unauthorized_workspace(
    conversation_client: AsyncClient,
    conversation_service: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A goal command is a write path: its client-named workspaces need the send-time access check."""
    from fastapi import HTTPException

    from dlightrag.adapters.http.browser.routes import conversations as conversation_routes

    async def deny(_request: Any, action: str, workspace: str | None) -> None:
        assert action == "workspace.query"
        assert workspace == "finance_q4"
        raise HTTPException(status_code=403, detail="Workspace access denied")

    monkeypatch.setattr(conversation_routes, "enforce_web_access", deny)

    response = await conversation_client.post(
        f"/web/api/conversations/{_CID}/goal",
        json={
            "action": "create",
            "objective": "read the restricted corpus",
            "workspaces": ["finance_q4"],
        },
    )

    assert response.status_code == 403
    conversation_service.goal_command.assert_not_awaited()


# ---------------------------------------------------------------------------
# Server-owned command execution
# ---------------------------------------------------------------------------


def _command_service(
    store: AsyncMock,
    *,
    goal_store: Any = None,
    goal_rounds: Any = None,
    goal_round_canceller: Any = None,
    parent_run_id: str | None = "run-parent",
) -> Any:
    from dlightrag.agent_modules.goals.goal_service import GoalService
    from dlightrag.application.access.principal import (
        owner_id_from_user,
    )
    from dlightrag.application.web_conversations.models import SubmissionSeed
    from dlightrag.application.web_conversations.service import WebConversationService
    from tests.support.goals import FakeGoalStore

    goals = goal_store if goal_store is not None else FakeGoalStore()
    store.submission_seed.return_value = SubmissionSeed(
        head=ConversationHead(
            principal_id=owner_id_from_user(None),
            conversation_id=_CID,
            content_revision=0,
            title=None,
            created_at=_COMMAND_CREATED_AT,
            updated_at=_COMMAND_CREATED_AT,
            agent_session_id=_CID,
            agent_lane_id="main",
        ),
        parent_run_id=parent_run_id,
        policies=_RECORDED,
    )
    store.append_command.return_value = _persisted_command()
    store.newest_answer_workspaces.return_value = ("default",)
    store.pending_goal_round.return_value = None
    store.live_answer_run.return_value = None
    store.submission_exists.return_value = False
    return WebConversationService(
        store=store,
        answers=fake_answers(),
        max_attachments=6,
        cursor_secret=b"unit-test-cursor-secret",
        goals=GoalService(store=goals),
        goal_rounds=goal_rounds,
        goal_round_canceller=goal_round_canceller,
    )


class FakeGoalRounds:
    """The driver's human-control entry points, recorded instead of starting a Run."""

    def __init__(
        self,
        *,
        continues: bool = True,
        raises: Exception | None = None,
        goals: Any = None,
    ) -> None:
        self.continues = continues
        self.raises = raises
        #: The goal service a started round is admitted by, as the real driver admits it, so the
        #: goal's own count says a round began; without one the fake records the call and no more.
        self.goals = goals
        self.independent = False
        #: The zone the last created goal's command named, for its first round.
        self.timezone: str | None = None
        #: Who the last created goal's round was started by: the person who typed the command.
        self.started_by: Any = None
        #: ``(entry_point, owner_id, session_id, last_identifier)`` per call, in order.
        self.calls: list[tuple[str, str, str, str]] = []
        #: The workspaces the created-goal path carried, for the carry test.
        self.workspaces: tuple[str, ...] = ()
        self.resumed_policies: Any = None
        self.resumed_workspaces: tuple[str, ...] | None = None

    async def continue_created_goal(
        self,
        *,
        owner_id: str,
        session_id: str,
        conversation_id: str,
        workspaces: tuple[str, ...] = (),
        independent: bool = False,
        timezone: str | None = None,
        started_by: Any = None,
    ) -> bool:
        if self.raises is not None:
            raise self.raises
        self.calls.append(("created", owner_id, session_id, conversation_id))
        self.workspaces = tuple(workspaces)
        self.independent = independent
        self.timezone = timezone
        self.started_by = started_by
        if self.continues and self.goals is not None:
            goal = await self.goals.get(owner_id=owner_id, session_id=session_id)
            await self.goals.admit_round(
                owner_id=owner_id,
                session_id=session_id,
                run_id="",
                goal_id=goal.id,
                revision=goal.revision,
            )
        return self.continues

    async def continue_after_resume(
        self,
        *,
        owner_id: str,
        session_id: str,
        parent_run_id: str,
        policies: Any = None,
        workspaces: tuple[str, ...] | None = None,
    ) -> bool:
        if self.raises is not None:
            raise self.raises
        self.calls.append(("resumed", owner_id, session_id, parent_run_id))
        #: What the person who resumed is under now, and the workspaces they selected.
        self.resumed_policies = policies
        self.resumed_workspaces = workspaces
        return self.continues


async def test_the_goal_command_names_the_person_whose_command_it_is_as_the_one_the_round_is_read_for() -> (
    None
):
    from tests.support.goals import FakeGoalStore

    store = AsyncMock()
    person = SimpleNamespace(user_id="rita", auth_mode="jwt", claims={"group": "restricted"})
    service = _command_service(
        store, goal_store=FakeGoalStore(), goal_rounds=None, parent_run_id=None
    )
    rounds = FakeGoalRounds(goals=service._goals)
    service._goal_rounds = rounds

    await service.command(person, _CID, "goal", "ship the report")  # type: ignore[arg-type]

    assert rounds.started_by is not None and rounds.started_by.caller is person


async def test_an_independent_goal_command_carries_the_choice_to_its_first_round() -> None:
    from tests.support.goals import FakeGoalStore

    goal_store = FakeGoalStore()
    store = AsyncMock()
    service = _command_service(store, goal_store=goal_store, goal_rounds=None, parent_run_id=None)
    rounds = FakeGoalRounds(goals=service._goals)
    service._goal_rounds = rounds

    await service.command(None, _CID, "goal", "ship the report", independent=True)
    plain = FakeGoalRounds(goals=service._goals)
    service._goal_rounds = plain
    await service.command(None, _CID, "goal", "clear")
    await service.command(None, _CID, "goal", "ship another")

    assert rounds.independent is True
    assert plain.independent is False


async def test_a_goal_command_carries_the_browsers_zone_to_its_first_round() -> None:
    from tests.support.goals import FakeGoalStore

    store = AsyncMock()
    service = _command_service(
        store, goal_store=FakeGoalStore(), goal_rounds=None, parent_run_id=None
    )
    rounds = FakeGoalRounds(goals=service._goals)
    service._goal_rounds = rounds

    await service.command(None, _CID, "goal", "ship the report", timezone="Asia/Shanghai")

    assert rounds.timezone == "Asia/Shanghai"
    # A command that names none (another client) passes none: the round is for the conversation's own.
    plain = FakeGoalRounds(goals=service._goals)
    service._goal_rounds = plain
    await service.command(None, _CID, "goal", "clear")
    await service.command(None, _CID, "goal", "ship another")
    assert plain.timezone is None


async def test_the_choice_is_not_asked_of_a_conversation_that_already_has_a_turn() -> None:
    from tests.support.goals import FakeGoalStore

    store = AsyncMock()
    service = _command_service(
        store, goal_store=FakeGoalStore(), goal_rounds=None, parent_run_id="run-1"
    )
    rounds = FakeGoalRounds(goals=service._goals)
    service._goal_rounds = rounds

    await service.command(None, _CID, "goal", "ship the report", independent=True)

    assert rounds.independent is False
    assert store.append_command.await_args.kwargs["tone"] == "success"


async def test_an_independent_goal_whose_first_round_did_not_start_is_not_kept() -> None:
    """A later trigger would start the round without the choice: the goal is refused instead."""
    from dlightrag.application.access.principal import owner_id_from_user
    from tests.support.goals import FakeGoalStore

    goal_store = FakeGoalStore()
    store = AsyncMock()
    service = _command_service(store, goal_store=goal_store, goal_rounds=None, parent_run_id=None)
    service._goal_rounds = FakeGoalRounds(continues=False, goals=service._goals)

    await service.command(None, _CID, "goal", "ship the report", independent=True)

    assert (owner_id_from_user(None), _CID) not in goal_store.rows
    result = store.append_command.await_args.kwargs
    assert result["tone"] == "error"
    assert result["result_data"]["code"] == "goal_round_not_started"
    # The same refusal, asked for a goal that need not be independent, keeps the goal as before.
    other = AsyncMock()
    keeping = _command_service(
        other, goal_store=FakeGoalStore(), goal_rounds=FakeGoalRounds(continues=False)
    )
    await keeping.command(None, _CID, "goal", "ship the report")
    assert other.append_command.await_args.kwargs["tone"] == "success"


async def test_a_resume_command_asks_the_driver_to_continue_the_goal_now() -> None:
    from dlightrag.application.access.principal import (
        owner_id_from_user,
    )
    from tests.support.goals import FakeGoalStore

    goal_store = FakeGoalStore()
    store = AsyncMock()
    rounds = FakeGoalRounds()
    service = _command_service(store, goal_store=goal_store, goal_rounds=rounds)

    await service.command(None, _CID, "goal", "ship the report")
    await service.command(None, _CID, "goal", "pause")
    rounds.calls.clear()

    await service.command(None, _CID, "goal", "resume")

    assert rounds.calls == [("resumed", owner_id_from_user(None), _CID, "run-parent")]


async def test_a_create_command_starts_the_first_round_now() -> None:
    from dlightrag.application.access.principal import (
        owner_id_from_user,
    )
    from tests.support.goals import FakeGoalStore

    goal_store = FakeGoalStore()
    store = AsyncMock()
    rounds = FakeGoalRounds()
    service = _command_service(store, goal_store=goal_store, goal_rounds=rounds)

    await service.command(None, _CID, "goal", "ship the report")

    assert rounds.calls == [("created", owner_id_from_user(None), _CID, _CID)]
    assert rounds.workspaces == ("default",)
    goal = goal_store.rows[(owner_id_from_user(None), _CID)]
    assert goal.phase.value == "active"
    assert store.append_command.await_args.kwargs["tone"] == "success"


async def test_a_create_command_keeps_the_goal_when_no_round_can_start() -> None:
    """The driver refusing or failing must not undo a goal the human already created."""
    from tests.support.goals import FakeGoalStore

    goal_store = FakeGoalStore()
    store = AsyncMock()
    rounds = FakeGoalRounds(raises=RuntimeError("session busy"))
    service = _command_service(store, goal_store=goal_store, goal_rounds=rounds)

    await service.command(None, _CID, "goal", "ship the report")

    from dlightrag.application.access.principal import (
        owner_id_from_user,
    )

    assert (owner_id_from_user(None), _CID) in goal_store.rows
    assert store.append_command.await_args.kwargs["tone"] == "success"


async def test_only_create_and_resume_ask_the_driver_to_start_a_round() -> None:
    from tests.support.goals import FakeGoalStore

    store = AsyncMock()
    rounds = FakeGoalRounds()
    service = _command_service(
        store, goal_store=FakeGoalStore(), goal_rounds=rounds, parent_run_id=None
    )

    for raw in ("edit ship it well", "cap 12", "pause", "clear"):
        await service.command(None, _CID, "goal", raw)

    assert rounds.calls == []


@pytest.mark.parametrize("raw", ["pause", "edit ship it well", "clear"])
async def test_a_goal_command_that_ends_the_old_objective_drops_the_continuation_behind_it(
    raw: str,
) -> None:
    """Pausing, editing (the old objective's continuation) and clearing all withdraw it."""
    from dlightrag.application.access.principal import owner_id_from_user
    from tests.support.goals import FakeGoalStore

    store = AsyncMock()
    service = _command_service(store, goal_store=FakeGoalStore())
    store.pending_goal_round.return_value = _pending_goal_round()

    await service.command(None, _CID, "goal", "ship the report")
    store.clear_goal_round.reset_mock()

    await service.command(None, _CID, "goal", raw)

    store.clear_goal_round.assert_awaited_once_with(
        owner_id_from_user(None),
        _CID,
        request_id=_PENDING_REQUEST_ID,
        prompt_digest=_PENDING_PROMPT_DIGEST,
    )


async def test_pausing_an_active_goal_cancels_its_running_goal_round() -> None:
    """The owner's pause stops now: a live goal round is asked to cancel, not left running."""
    from dlightrag.application.access.principal import (
        owner_id_from_user,
    )
    from dlightrag.application.web_conversations.models import LiveAnswerRun
    from tests.support.goals import FakeGoalStore

    store = AsyncMock()
    canceller = AsyncMock()
    canceller.cancel.return_value = True
    service = _command_service(store, goal_store=FakeGoalStore(), goal_round_canceller=canceller)
    store.live_answer_run.return_value = LiveAnswerRun(
        run_id="run-goal", status="running", continuation_kind="goal_round"
    )

    await service.command(None, _CID, "goal", "ship the report")
    await service.command(None, _CID, "goal", "pause")

    canceller.cancel.assert_awaited_once_with(owner_id=owner_id_from_user(None), run_id="run-goal")
    # The phase change is what stands; the cancellation is best effort beside it.
    assert store.append_command.await_args.kwargs["result_data"]["goal"]["phase"] == "paused"
    assert store.append_command.await_args.kwargs["tone"] == "success"


async def test_pausing_never_cancels_a_live_human_turn() -> None:
    from dlightrag.application.web_conversations.models import LiveAnswerRun
    from tests.support.goals import FakeGoalStore

    store = AsyncMock()
    canceller = AsyncMock()
    service = _command_service(store, goal_store=FakeGoalStore(), goal_round_canceller=canceller)
    store.live_answer_run.return_value = LiveAnswerRun(run_id="run-human", status="running")

    await service.command(None, _CID, "goal", "ship the report")
    await service.command(None, _CID, "goal", "pause")

    canceller.cancel.assert_not_awaited()


async def test_pausing_is_idle_safe_when_no_run_is_live() -> None:
    from tests.support.goals import FakeGoalStore

    store = AsyncMock()
    canceller = AsyncMock()
    service = _command_service(store, goal_store=FakeGoalStore(), goal_round_canceller=canceller)
    store.live_answer_run.return_value = None

    await service.command(None, _CID, "goal", "ship the report")
    await service.command(None, _CID, "goal", "pause")

    canceller.cancel.assert_not_awaited()
    assert store.append_command.await_args.kwargs["result_data"]["goal"]["phase"] == "paused"


async def test_a_failed_cancellation_leaves_the_goal_paused() -> None:
    """Best effort: a Run that refuses or hangs the cancellation cannot un-pause the goal."""
    from dlightrag.application.web_conversations.models import LiveAnswerRun
    from tests.support.goals import FakeGoalStore

    store = AsyncMock()
    canceller = AsyncMock()
    canceller.cancel.side_effect = RuntimeError("cancel refused")
    service = _command_service(store, goal_store=FakeGoalStore(), goal_round_canceller=canceller)
    store.live_answer_run.return_value = LiveAnswerRun(
        run_id="run-goal", status="running", continuation_kind="goal_round"
    )

    await service.command(None, _CID, "goal", "ship the report")
    await service.command(None, _CID, "goal", "pause")

    assert store.append_command.await_args.kwargs["result_data"]["goal"]["phase"] == "paused"
    assert store.append_command.await_args.kwargs["tone"] == "success"


async def test_a_bare_goal_command_reads_the_state_with_no_goal() -> None:
    store = AsyncMock()
    service = _command_service(store)

    command = await service.command(None, _CID, "goal", "")

    assert command is not None
    assert store.append_command.await_args.args[1] == _CID
    assert store.append_command.await_args.kwargs == {
        "name": "goal",
        "command_input": "",
        "result": "No goal in this conversation. /goal <objective> creates one.",
        "tone": "success",
        "result_data": {"kind": "goal_status", "goal": None},
    }


async def test_the_goal_status_text_names_the_canonical_blocked_sentence() -> None:
    from dlightrag.agent_modules.goals.goal import Goal, GoalPhase
    from dlightrag.application.access.principal import (
        owner_id_from_user,
    )
    from tests.support.goals import FakeGoalStore

    goal_store = FakeGoalStore()
    goal_store.rows[(owner_id_from_user(None), _CID)] = Goal(
        id="goal-1",
        revision=4,
        objective="ship the memo",
        phase=GoalPhase.BLOCKED,
        max_rounds=7,
        rounds_started=3,
        blocked_reason="the portal is unreachable",
    )
    store = AsyncMock()
    service = _command_service(store, goal_store=goal_store)

    await service.command(None, _CID, "goal", "")

    assert store.append_command.await_args.kwargs["result"] == (
        "Blocked goal\n"
        "Objective: ship the memo\n"
        "Round: 3/7\n"
        "Blocked: the portal is unreachable\n" + _COMMAND_HELP
    )
    assert store.append_command.await_args.kwargs["tone"] == "success"
    assert store.append_command.await_args.kwargs["result_data"] == {
        "kind": "goal_status",
        "goal": {
            "objective": "ship the memo",
            "phase": "blocked",
            "max_rounds": 7,
            "rounds_started": 3,
            "blocked_reason": "the portal is unreachable",
        },
    }


async def test_goal_commands_create_edit_cap_pause_resume_and_clear() -> None:
    from dlightrag.application.access.principal import (
        owner_id_from_user,
    )
    from tests.support.goals import FakeGoalStore

    goal_store = FakeGoalStore()
    store = AsyncMock()
    service = _command_service(store, goal_store=goal_store)

    for raw in ("ship the report", "cap 12", "edit ship it well", "pause", "resume", "clear"):
        await service.command(None, _CID, "goal", raw)

    from dlightrag.agent_modules.goals.goal import DEFAULT_MAX_ROUNDS

    results = [call.kwargs["result"] for call in store.append_command.await_args_list]
    assert results[0] == (
        f"Ongoing goal\nObjective: ship the report\nRound: 0/{DEFAULT_MAX_ROUNDS}\n" + _COMMAND_HELP
    )
    assert results[1] == "Ongoing goal\nObjective: ship the report\nRound: 0/12\n" + _COMMAND_HELP
    assert results[2] == "Ongoing goal\nObjective: ship it well\nRound: 0/12\n" + _COMMAND_HELP
    assert results[3] == (
        "Paused goal\nObjective: ship it well\nRound: 0/12\n"
        "Paused. The goal round in progress was cancelled; no next round will start. "
        "Your own running turn is not stopped.\n" + _COMMAND_HELP
    )
    assert results[4] == "Ongoing goal\nObjective: ship it well\nRound: 0/12\n" + _COMMAND_HELP
    assert results[5] == "Goal cleared."
    assert [call.kwargs["tone"] for call in store.append_command.await_args_list] == [
        "success",
    ] * 6
    payloads = [call.kwargs["result_data"] for call in store.append_command.await_args_list]
    assert payloads[0] == {
        "kind": "goal_status",
        "goal": {
            "objective": "ship the report",
            "phase": "active",
            "max_rounds": DEFAULT_MAX_ROUNDS,
            "rounds_started": 0,
            "blocked_reason": None,
        },
    }
    assert payloads[1]["goal"]["max_rounds"] == 12
    assert payloads[2]["goal"]["objective"] == "ship it well"
    assert payloads[3]["goal"]["phase"] == "paused"
    assert payloads[4]["goal"]["phase"] == "active"
    assert payloads[5] == {"kind": "goal_cleared"}
    assert (owner_id_from_user(None), _CID) not in goal_store.rows


async def test_refused_goal_commands_are_persisted_with_an_error_tone() -> None:
    store = AsyncMock()
    service = _command_service(store)

    for raw in ("pause", "cap 0", "cap", "edit", "cap 9007199254740992"):
        await service.command(None, _CID, "goal", raw)

    calls = store.append_command.await_args_list
    assert [call.kwargs["result"] for call in calls] == [
        "this conversation carries no goal",
        "Add a positive number: /goal cap 5",
        "Add a positive number: /goal cap 5",
        "Add an objective: /goal <objective>",
        "Add a positive number: /goal cap 5",
    ]
    assert [call.kwargs["tone"] for call in calls] == ["error"] * 5
    assert [call.kwargs["result_data"] for call in calls] == [
        {
            "kind": "goal_error",
            "code": "goal_not_found",
            "message": "this conversation carries no goal",
        },
        {"kind": "goal_invalid", "reason": "cap"},
        {"kind": "goal_invalid", "reason": "cap"},
        {"kind": "goal_invalid", "reason": "objective"},
        {"kind": "goal_invalid", "reason": "cap"},
    ]


async def test_a_goal_command_keeps_the_callers_input_exactly_as_sent() -> None:
    from dlightrag.application.access.principal import (
        owner_id_from_user,
    )
    from tests.support.goals import FakeGoalStore

    goal_store = FakeGoalStore()
    store = AsyncMock()
    service = _command_service(store, goal_store=goal_store)
    raw = "  ship   the   plan  "

    await service.command(None, _CID, "goal", raw)

    assert store.append_command.await_args.kwargs["command_input"] == raw
    assert goal_store.rows[(owner_id_from_user(None), _CID)].objective == "ship   the   plan"


async def test_a_command_for_a_conversation_this_principal_does_not_own_is_a_miss() -> None:
    store = AsyncMock()
    service = _command_service(store)
    store.submission_seed.return_value = None

    command = await service.command(None, _CID, "goal", "")

    assert command is None
    store.append_command.assert_not_awaited()


async def test_an_unregistered_command_is_refused_before_any_store_read() -> None:
    store = AsyncMock()
    service = _command_service(store)

    with pytest.raises(UnknownConversationCommand):
        await service.command(None, _CID, "not-a-command", "")

    store.submission_seed.assert_not_awaited()
    store.append_command.assert_not_awaited()


# ---------------------------------------------------------------------------
# Run activity (read-only projection)
# ---------------------------------------------------------------------------

_ACTIVITY_CREATED_AT = datetime.datetime(2026, 10, 24, 10, 11, 12, 123456, tzinfo=datetime.UTC)
_ACTIVITY_STARTED_AT = datetime.datetime(2026, 10, 24, 10, 11, 13, tzinfo=datetime.UTC)
_ACTIVITY_FINISHED_AT = datetime.datetime(2026, 10, 24, 10, 13, 14, 500000, tzinfo=datetime.UTC)


def _run_activity(
    *,
    run_id: str = "00000000-0000-0000-0000-0000000000a1",
    conversation_title: str | None = "Volvo outlook",
    status: Any = "running",
    phase: str | None = "working",
    finished_at: datetime.datetime | None = None,
    goal_round: bool = False,
) -> WebRunActivity:
    return WebRunActivity(
        run_id=run_id,
        conversation_id=_CID,
        conversation_title=conversation_title,
        status=status,
        phase=phase,
        created_at=_ACTIVITY_CREATED_AT,
        started_at=_ACTIVITY_STARTED_AT,
        finished_at=finished_at,
        goal_round=goal_round,
    )


def _activity_service(store: AsyncMock) -> Any:
    from dlightrag.application.web_conversations.service import WebConversationService

    return WebConversationService(
        store=store,
        answers=fake_answers(),
        max_attachments=6,
        cursor_secret=b"unit-test-cursor-secret",
    )


async def test_run_activity_returns_the_frozen_wire_projection(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.run_activity.return_value = (_run_activity(),)

    response = await conversation_client.get("/web/api/run-activity")

    assert response.status_code == 200
    assert response.json() == {
        "items": [
            {
                "run_id": "00000000-0000-0000-0000-0000000000a1",
                "conversation_id": _CID,
                "conversation_title": "Volvo outlook",
                "status": "running",
                "phase": "working",
                "created_at": "2026-10-24T10:11:12.123456Z",
                "started_at": "2026-10-24T10:11:13Z",
                "finished_at": None,
                "goal_round": False,
                "quiet": False,
            }
        ]
    }


async def test_run_activity_states_the_goal_round_fact_without_raw_continuation_fields(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.run_activity.return_value = (
        _run_activity(run_id="00000000-0000-0000-0000-0000000000b2", goal_round=True),
    )

    response = await conversation_client.get("/web/api/run-activity")

    assert response.status_code == 200
    (item,) = response.json()["items"]
    assert item["goal_round"] is True
    # The projection states the derived fact only: no raw continuation field crosses.
    assert "continuation_kind" not in item
    assert "parent_run_id" not in item


async def test_run_activity_says_a_schedules_run_that_told_its_owner_nothing_is_quiet(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    quiet = replace(_run_activity(run_id="00000000-0000-0000-0000-0000000000c3"), quiet=True)
    conversation_service.run_activity.return_value = (quiet, _run_activity())

    response = await conversation_client.get("/web/api/run-activity")

    assert [item["quiet"] for item in response.json()["items"]] == [True, False]


async def test_run_activity_renders_a_terminal_run_with_an_untitled_conversation(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.run_activity.return_value = (
        _run_activity(
            status="succeeded",
            phase=None,
            conversation_title=None,
            finished_at=_ACTIVITY_FINISHED_AT,
        ),
    )

    response = await conversation_client.get("/web/api/run-activity")

    assert response.status_code == 200
    (item,) = response.json()["items"]
    assert item["status"] == "succeeded"
    assert item["phase"] is None
    assert item["conversation_title"] is None
    assert item["started_at"] == "2026-10-24T10:11:13Z"
    assert item["finished_at"] == "2026-10-24T10:13:14.500000Z"


async def test_run_activity_is_an_empty_page_and_forwards_the_principal_and_default_limit(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.run_activity.return_value = ()

    response = await conversation_client.get("/web/api/run-activity")

    assert response.status_code == 200
    assert response.json() == {"items": []}
    conversation_service.run_activity.assert_awaited_once()
    (user,) = conversation_service.run_activity.await_args.args
    assert user.user_id == "anonymous"
    assert conversation_service.run_activity.await_args.kwargs == {"limit": 30}


async def test_run_activity_forwards_an_explicit_limit(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.run_activity.return_value = ()

    response = await conversation_client.get("/web/api/run-activity?limit=7")

    assert response.status_code == 200
    assert conversation_service.run_activity.await_args.kwargs == {"limit": 7}


@pytest.mark.parametrize(
    "query",
    (
        pytest.param("limit=0", id="limit-too-small"),
        pytest.param("limit=101", id="limit-too-large"),
        pytest.param("limit=all", id="limit-not-integer"),
    ),
)
async def test_invalid_run_activity_limits_are_422_before_the_service_runs(
    conversation_client: AsyncClient,
    conversation_service: Any,
    query: str,
) -> None:
    response = await conversation_client.get(f"/web/api/run-activity?{query}")

    assert response.status_code == 422
    conversation_service.run_activity.assert_not_awaited()


async def test_run_activity_store_unavailability_returns_the_shared_503(
    test_config: DlightragConfig,
) -> None:
    from dlightrag.application.access.principal import (
        owner_id_from_user,
    )
    from dlightrag.application.web_conversations.models import WebConversationUnavailableError

    store = AsyncMock()
    store.recent_answer_runs.side_effect = WebConversationUnavailableError()
    application = create_app()
    application.state.application = application_double(
        test_config, web_conversations=_activity_service(store)
    )
    transport = ASGITransport(app=application)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/web/api/run-activity")

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Web conversation storage is unavailable",
        "error_type": "unavailable",
    }
    # A real service forwards the authenticated principal and the bounded page size.
    store.recent_answer_runs.assert_awaited_once_with(owner_id_from_user(None), limit=30)


@pytest.mark.parametrize("limit", (0, 101))
async def test_the_service_rejects_an_out_of_bounds_limit_for_an_internal_caller(
    limit: int,
) -> None:
    store = AsyncMock()
    service = _activity_service(store)

    with pytest.raises(ValueError, match="run activity limit"):
        await service.run_activity(None, limit=limit)

    store.recent_answer_runs.assert_not_awaited()


# ---------------------------------------------------------------------------
# Messages queued behind a live Run
# ---------------------------------------------------------------------------


def _queued_message(
    *,
    message_id: str = _MID,
    content: str = "hold this",
    position: int = 1,
) -> QueuedMessage:
    return QueuedMessage(
        message_id=message_id,
        content=content,
        position=position,
        created_at=datetime.datetime(2026, 7, 12, 3, 4, 5, tzinfo=datetime.UTC),
    )


async def test_queue_lists_messages_in_the_order_they_were_queued(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.queue.return_value = (
        _queued_message(content="first", position=1),
        _queued_message(
            message_id="00000000-0000-0000-0000-000000000003",
            content="second",
            position=2,
        ),
    )

    response = await conversation_client.get(f"/web/api/conversations/{_CID}/queue")

    assert response.status_code == 200
    body = response.json()["items"]
    assert [item["content"] for item in body] == ["first", "second"]
    assert [item["position"] for item in body] == [1, 2]
    assert body[0]["message_id"] == _MID
    assert body[0]["created_at"] == "2026-07-12T03:04:05Z"
    (user, conversation_id) = conversation_service.queue.await_args.args
    assert user.user_id == "anonymous"
    assert conversation_id == _CID


async def test_queue_enqueue_forwards_the_body_and_returns_the_row(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.enqueue.return_value = _queued_message(content="hold this")

    response = await conversation_client.post(
        f"/web/api/conversations/{_CID}/queue",
        json={"content": "  hold this\n"},
    )

    assert response.status_code == 201
    assert response.json()["message"]["content"] == "hold this"
    call = conversation_service.enqueue.await_args.args
    # Trimming and refusing a blank are the application's rule, not the transport's.
    assert call[1:] == (_CID, "  hold this\n")


async def test_queue_enqueue_for_an_unknown_conversation_is_404(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.enqueue.return_value = None

    response = await conversation_client.post(
        f"/web/api/conversations/{_CID}/queue",
        json={"content": "hold this"},
    )

    assert response.status_code == 404
    conversation_service.enqueue.assert_awaited_once()


async def test_queue_edit_and_remove_round_trip(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.edit_queued.return_value = _queued_message(content="rewritten")

    edited = await conversation_client.patch(
        f"/web/api/conversations/{_CID}/queue/{_MID}",
        json={"content": "rewritten"},
    )

    assert edited.status_code == 200
    assert edited.json()["message"]["content"] == "rewritten"
    call = conversation_service.edit_queued.await_args.args
    assert call[1:] == (_CID, _MID, "rewritten")

    conversation_service.remove_queued.return_value = True
    removed = await conversation_client.delete(f"/web/api/conversations/{_CID}/queue/{_MID}")
    assert removed.status_code == 204
    call = conversation_service.remove_queued.await_args.args
    assert call[1:] == (_CID, _MID)

    conversation_service.remove_queued.return_value = False
    missing = await conversation_client.delete(f"/web/api/conversations/{_CID}/queue/{_MID}")
    assert missing.status_code == 404


async def test_queue_reorder_maps_uuids_to_the_service_contract(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    ordered = [
        _queued_message(message_id=_MID, content="second", position=1),
        _queued_message(
            message_id="00000000-0000-0000-0000-000000000003",
            content="first",
            position=2,
        ),
    ]
    conversation_service.reorder_queue.return_value = tuple(ordered)

    response = await conversation_client.put(
        f"/web/api/conversations/{_CID}/queue/order",
        json={"message_ids": [item.message_id for item in ordered]},
    )

    assert response.status_code == 200
    assert [item["content"] for item in response.json()["items"]] == ["second", "first"]
    call = conversation_service.reorder_queue.await_args.args
    assert call[1] == _CID
    assert call[2] == [item.message_id for item in ordered]


async def test_queue_reorder_conflict_is_409(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.reorder_queue.side_effect = ConversationQueueConflict()

    response = await conversation_client.put(
        f"/web/api/conversations/{_CID}/queue/order",
        json={"message_ids": [_MID]},
    )

    assert response.status_code == 409


@pytest.mark.parametrize(
    "body",
    (
        pytest.param({"content": ""}, id="empty"),
        pytest.param({}, id="missing"),
        pytest.param({"content": "x" * 20_001}, id="too-long"),
    ),
)
async def test_a_malformed_queue_message_is_422_before_the_service_runs(
    conversation_client: AsyncClient,
    conversation_service: Any,
    body: dict[str, Any],
) -> None:
    response = await conversation_client.post(
        f"/web/api/conversations/{_CID}/queue",
        json=body,
    )

    assert response.status_code == 422
    conversation_service.enqueue.assert_not_awaited()


async def test_a_blank_queued_message_is_refused_by_the_service(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    """The strip-and-refuse rule is the application's, so every transport gets it once."""
    conversation_service.enqueue.side_effect = ApplicationInputError(
        "a queued message must not be blank"
    )

    response = await conversation_client.post(
        f"/web/api/conversations/{_CID}/queue",
        json={"content": "   \n"},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "a queued message must not be blank"
    conversation_service.enqueue.assert_awaited_once()


async def test_queue_reorder_needs_at_least_one_message_id(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    response = await conversation_client.put(
        f"/web/api/conversations/{_CID}/queue/order",
        json={"message_ids": []},
    )

    assert response.status_code == 422
    conversation_service.reorder_queue.assert_not_awaited()


async def test_queue_content_passes_the_reader_content_gate(
    conversation_client: AsyncClient,
    conversation_service: Any,
    application: Any,
) -> None:
    gate_ordinary_readers(application, lambda text: text.replace("SEALED-DOC", "[masked]"))
    conversation_service.queue.return_value = (_queued_message(content="SEALED-DOC"),)

    response = await conversation_client.get(f"/web/api/conversations/{_CID}/queue")

    assert response.status_code == 200
    assert response.json()["items"][0]["content"] == "[masked]"


async def test_queue_content_is_shown_to_an_administrator_whole(
    conversation_client: AsyncClient,
    conversation_service: Any,
    application: Any,
) -> None:
    application.skill_protection = protection_of(
        lambda text: text.replace("SEALED-DOC", "[masked]")
    )
    conversation_service.queue.return_value = (_queued_message(content="SEALED-DOC"),)

    response = await conversation_client.get(f"/web/api/conversations/{_CID}/queue")

    assert response.status_code == 200
    assert response.json()["items"][0]["content"] == "SEALED-DOC"


async def test_command_text_is_shown_to_an_administrator_whole(
    conversation_client: AsyncClient,
    conversation_service: Any,
    application: Any,
) -> None:
    application.skill_protection = protection_of(
        lambda text: text.replace("SEALED-DOC", "[masked]")
    )
    conversation_service.command.return_value = _persisted_command(
        input="edit SEALED-DOC",
        result="Ongoing goal\nObjective: SEALED-DOC\nRound: 0/8\n" + _COMMAND_HELP,
        result_data={
            "kind": "goal_status",
            "goal": {
                "objective": "SEALED-DOC",
                "phase": "active",
                "max_rounds": 8,
                "rounds_started": 0,
                "blocked_reason": None,
            },
        },
    )

    response = await conversation_client.post(
        f"/web/api/conversations/{_CID}/commands",
        json={"name": "goal", "input": "edit SEALED-DOC"},
    )

    assert response.status_code == 200
    body = response.json()["command"]
    assert body["input"] == "edit SEALED-DOC"
    assert body["result_data"]["goal"]["objective"] == "SEALED-DOC"


# ---------------------------------------------------------------------------
# Deleting a conversation reclaims its Session's head trees
# ---------------------------------------------------------------------------


def _gone(owner: str, *sessions: str) -> tuple[DeletedSession, ...]:
    return tuple(DeletedSession(owner_id=owner, session_id=session) for session in sessions)


async def test_deleting_a_conversation_reclaims_the_head_trees_of_the_session_it_removed() -> None:
    store = AsyncMock()
    store.delete_conversation.return_value = ConversationDeletion(
        conversations=1, sessions=_gone("owner-1", "session-1")
    )
    heads = _HeadReclaimer()
    service = _delivery_service(store, answers_double(), heads)

    assert await service.delete(None, _CID) is True
    await service.drain_reclaims()

    from dlightrag.application.access.principal import (
        owner_id_from_user,
    )

    assert heads.sessions == [("owner-1", "session-1")]
    store.delete_conversation.assert_awaited_once_with(owner_id_from_user(None), _CID)


# A Session a fork still routes to keeps its trees: the store's deletion names only the Sessions
# whose rows it removed, and the service reclaims exactly those. Whether a surviving Run keeps the
# Session out of that list is the store's statement, not the service's, so it is held where the
# rows are: tests/integration/test_web_answer_runs_pg.py
# (test_a_shared_fork_session_is_cleaned_only_after_its_final_routing_reference) and the fakes of
# tests/unit/test_web_conversation_deletion_batches.py.


async def test_a_deletion_that_names_no_session_reclaims_nothing() -> None:
    store = AsyncMock()
    store.delete_conversation.return_value = ConversationDeletion(conversations=1)
    heads = _HeadReclaimer()
    service = _delivery_service(store, answers_double(), heads)

    assert await service.delete(None, _CID) is True
    assert heads.sessions == []


async def test_a_missing_conversation_reclaims_nothing() -> None:
    store = AsyncMock()
    store.delete_conversation.return_value = ConversationDeletion(conversations=0)
    heads = _HeadReclaimer()
    service = _delivery_service(store, answers_double(), heads)

    assert await service.delete(None, _CID) is False
    assert heads.sessions == []


async def test_a_reclaim_failure_never_undoes_the_deletion_nor_skips_the_next_session() -> None:
    store = AsyncMock()
    store.delete_all_conversations.return_value = ConversationDeletion(
        conversations=2, sessions=_gone("owner-1", "session-1", "session-2")
    )
    attempted: list[str] = []

    class _FailsOnce:
        async def reclaim_session(self, *, owner_id: str, session_id: str) -> None:
            attempted.append(session_id)
            if session_id == "session-1":
                raise RuntimeError("volume gone")

        async def read_snapshot_file(self, **_kwargs: Any) -> bytes | None:
            return None

    service = _delivery_service(store, answers_double(), _FailsOnce())

    assert await service.delete_all(None) == 2
    await service.drain_reclaims()
    assert sorted(attempted) == ["session-1", "session-2"]


async def test_deleting_every_conversation_reclaims_each_session_it_removed_and_no_others() -> None:
    """Not the owner's whole head directory: a Session a Run outside every conversation still
    routes to is not in the deletion, so its trees stay."""
    store = AsyncMock()
    store.delete_all_conversations.return_value = ConversationDeletion(
        conversations=3, sessions=_gone("owner-1", "session-1", "session-2")
    )
    heads = _HeadReclaimer()
    service = _delivery_service(store, answers_double(), heads)

    assert await service.delete_all(None) == 3
    await service.drain_reclaims()

    assert sorted(heads.sessions) == [("owner-1", "session-1"), ("owner-1", "session-2")]


async def test_delete_many_returns_before_slow_disk_reclaim_finishes() -> None:
    """HTTP batch deletion returns as soon as PostgreSQL commits; disk cleanup runs asynchronously."""
    import asyncio

    cid_a = "00000000-0000-7000-8000-000000000001"
    cid_b = "00000000-0000-7000-8000-000000000002"
    store = AsyncMock()
    store.delete_conversations.return_value = ConversationDeletion(
        conversations=2, sessions=_gone("owner-1", "session-1", "session-2")
    )
    release = asyncio.Event()
    reclaimed: list[str] = []

    class _SlowReclaimer:
        async def reclaim_session(self, *, owner_id: str, session_id: str) -> None:
            del owner_id
            await release.wait()
            reclaimed.append(session_id)

        async def read_snapshot_file(self, **_kwargs: Any) -> bytes | None:
            return None

    service = _delivery_service(store, answers_double(), _SlowReclaimer())

    assert await service.delete_many(None, [cid_a, cid_b]) == 2
    assert reclaimed == []  # Did not block the caller waiting on disk rmtree.

    release.set()
    await service.drain_reclaims()
    assert sorted(reclaimed) == ["session-1", "session-2"]


async def test_deleting_conversations_resolves_their_notices_without_failing_on_sink_errors() -> (
    None
):
    from dlightrag.application.access.principal import owner_id_from_user
    from dlightrag.application.notices.model import Audience, TargetKind
    from dlightrag.application.web_conversations.service import WebConversationService
    from tests.support.notices import RecordingSink

    owner = owner_id_from_user(None)
    cid_upper = _CID.upper()
    cid_b = "00000000-0000-7000-8000-000000000002"
    sink = RecordingSink()
    store = AsyncMock()
    service = WebConversationService(
        store=store,
        answers=answers_double(),
        max_attachments=6,
        cursor_secret=b"unit-test-cursor-secret",
        notices=sink,
    )

    store.delete_conversation.return_value = ConversationDeletion(conversations=0)
    assert await service.delete(None, _CID) is False
    assert sink.resolved_targets == []

    store.delete_conversation.return_value = ConversationDeletion(conversations=1)
    assert await service.delete(None, cid_upper) is True
    assert sink.resolved_targets == [(Audience.owned_by(owner), TargetKind.CONVERSATION, (_CID,))]

    sink.resolved_targets.clear()
    store.delete_conversations.return_value = ConversationDeletion(conversations=2)
    assert await service.delete_many(None, [cid_upper, cid_b]) == 2
    assert sink.resolved_targets == [
        (Audience.owned_by(owner), TargetKind.CONVERSATION, (_CID, cid_b))
    ]

    sink.resolved_targets.clear()
    store.delete_all_conversations.return_value = ConversationDeletion(conversations=3)
    assert await service.delete_all(None) == 3
    assert sink.resolved_targets == [(Audience.owned_by(owner), TargetKind.CONVERSATION, None)]

    # A broken notice sink must never fail conversation deletion.
    broken = WebConversationService(
        store=store,
        answers=answers_double(),
        max_attachments=6,
        cursor_secret=b"unit-test-cursor-secret",
        notices=RecordingSink(fails=True),
    )
    assert await broken.delete(None, _CID) is True
    assert await broken.delete_many(None, [_CID, cid_b]) == 2
    assert await broken.delete_all(None) == 3

    # Retention pruning of empty conversations also resolves notices per owner.
    prune_sink = RecordingSink()
    prune_store = AsyncMock()
    prune_store.prune_empty_conversations.return_value = ConversationDeletion(
        conversations=2,
        pruned=(("owner-a", _CID), ("owner-b", cid_b)),
    )
    prune_service = WebConversationService(
        store=prune_store,
        answers=answers_double(),
        max_attachments=6,
        cursor_secret=b"unit-test-cursor-secret",
        notices=prune_sink,
    )
    assert await prune_service._prune_empty_batch() == 2
    assert prune_sink.resolved_targets == [
        (Audience.owned_by("owner-a"), TargetKind.CONVERSATION, (_CID,)),
        (Audience.owned_by("owner-b"), TargetKind.CONVERSATION, (cid_b,)),
    ]


async def test_batch_delete_route_deletes_selected_conversations_and_validates_bounds(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    cid_a = "00000000-0000-7000-8000-000000000001"
    cid_b = "00000000-0000-7000-8000-000000000002"
    conversation_service.delete_many = AsyncMock(return_value=2)

    ok = await conversation_client.post(
        "/web/api/conversations/batch-delete",
        json={"conversation_ids": [cid_a, cid_b]},
    )
    assert ok.status_code == 200
    assert ok.json() == {"deleted_count": 2}
    conversation_service.delete_many.assert_awaited_once()
    assert conversation_service.delete_many.call_args.args[1] == [cid_a, cid_b]

    empty = await conversation_client.post(
        "/web/api/conversations/batch-delete",
        json={"conversation_ids": []},
    )
    assert empty.status_code == 422

    bad_uuid = await conversation_client.post(
        "/web/api/conversations/batch-delete",
        json={"conversation_ids": ["not-a-uuid"]},
    )
    assert bad_uuid.status_code == 422


async def test_the_empty_conversation_sweep_reclaims_the_sessions_it_removed_for_every_owner() -> (
    None
):
    """The hourly sweep deleted Session rows and used to leave their trees on disk. Its batch spans
    owners, so each Session is reclaimed under its own owner, and the batch size it reports is
    the number of conversations, which is what decides whether another batch follows."""
    store = AsyncMock()
    store.prune_empty_conversations.return_value = ConversationDeletion(
        conversations=2, sessions=(*_gone("owner-1", "session-1"), *_gone("owner-2", "session-2"))
    )
    heads = _HeadReclaimer()
    service = _delivery_service(store, answers_double(), heads)

    assert await service._prune_empty_batch() == 2  # pyright: ignore[reportPrivateUsage]

    assert heads.sessions == [("owner-1", "session-1"), ("owner-2", "session-2")]


async def test_a_failed_empty_conversation_sweep_reclaims_nothing_and_reports_none() -> None:
    store = AsyncMock()
    store.prune_empty_conversations.side_effect = RuntimeError("database down")
    heads = _HeadReclaimer()
    service = _delivery_service(store, answers_double(), heads)

    assert await service._prune_empty_batch() == 0  # pyright: ignore[reportPrivateUsage]
    assert heads.sessions == []


async def test_the_answer_route_reports_a_busy_session_with_its_kind(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.start_answer.side_effect = ConversationSessionBusy("run-live")

    response = await conversation_client.post(
        "/web/api/answer",
        json={**_WEB_ANSWER_BODY, "delivery": "queue"},
    )

    assert response.status_code == 409
    body = response.json()
    assert body["kind"] == "submission_conflict"
    assert body["error_kind"] == "session_busy"
    assert "agent lane" in body["message"]


# ---------------------------------------------------------------------------
# Workspace inspector and reset
# ---------------------------------------------------------------------------


def _workspace_fixture() -> tuple[Any, Any]:
    from types import SimpleNamespace

    head = SimpleNamespace(
        lane_id="main",
        head_run_id="run-head",
        manifest_digest="a" * 64,
        revision=2,
        committed_at=datetime.datetime(2026, 8, 1, tzinfo=datetime.UTC),
    )
    snapshot = SimpleNamespace(
        run_id="run-head",
        parent_run_id=None,
        manifest_digest="a" * 64,
        file_count=2,
        changes=SimpleNamespace(added=1, changed=1, removed=0),
        created_at=datetime.datetime(2026, 8, 1, tzinfo=datetime.UTC),
    )
    return head, snapshot


async def test_the_workspace_route_projects_heads_and_snapshots(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    head, snapshot = _workspace_fixture()
    conversation_service.agentspace.return_value = ((head,), (snapshot,))

    response = await conversation_client.get(f"/web/api/conversations/{_CID}/workspace")

    assert response.status_code == 200
    body = response.json()
    assert body["heads"][0]["lane_id"] == "main"
    assert body["heads"][0]["revision"] == 2
    assert body["snapshots"][0]["file_count"] == 2
    # The diff timeline reads each snapshot's counts without a second request, and a
    # snapshot's parent being gone is carried as counts, not as an absent field.
    assert body["snapshots"][0]["changes"] == {"added": 1, "changed": 1, "removed": 0}


async def test_the_workspace_snapshot_detail_marks_how_each_file_changed(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    from types import SimpleNamespace

    head, snapshot = _workspace_fixture()
    conversation_service.agentspace.return_value = ((head,), (snapshot,))
    conversation_service.agentspace_snapshot.return_value = (
        SimpleNamespace(
            relative_path="scripts/model.py",
            content_digest="c" * 64,
            size_bytes=11,
            change="changed",
        ),
        SimpleNamespace(
            relative_path="artifacts/report.html",
            content_digest="e" * 64,
            size_bytes=20,
            change="added",
        ),
    )

    response = await conversation_client.get(
        f"/web/api/conversations/{_CID}/workspace/snapshots/run-head"
    )

    assert response.status_code == 200
    body = response.json()
    # The detail reuses the list's snapshot view, so the counts are on this payload too.
    assert body["snapshot"]["changes"] == {"added": 1, "changed": 1, "removed": 0}
    assert [(file["relative_path"], file["change"]) for file in body["files"]] == [
        ("scripts/model.py", "changed"),
        ("artifacts/report.html", "added"),
    ]


async def test_the_workspace_routes_are_404_for_an_unknown_conversation(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.agentspace.return_value = None
    conversation_service.agentspace_file.return_value = None

    assert (
        await conversation_client.get(f"/web/api/conversations/{_CID}/workspace")
    ).status_code == 404
    assert (
        await conversation_client.get(f"/web/api/conversations/{_CID}/workspace/snapshots/run-1")
    ).status_code == 404
    assert (
        await conversation_client.get(
            f"/web/api/conversations/{_CID}/workspace/files", params={"path": "model.py"}
        )
    ).status_code == 404


async def test_the_workspace_file_route_names_the_run_that_changed_it(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    from types import SimpleNamespace

    conversation_service.agentspace_file.return_value = (
        SimpleNamespace(
            run_id="run-1",
            content_digest="c" * 64,
            size_bytes=11,
            created_at=datetime.datetime(2026, 8, 1, tzinfo=datetime.UTC),
            change="added",
        ),
    )

    response = await conversation_client.get(
        f"/web/api/conversations/{_CID}/workspace/files", params={"path": "scripts/model.py"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["relative_path"] == "scripts/model.py"
    assert body["versions"][0]["change"] == "added"
    assert body["versions"][0]["run_id"] == "run-1"


async def test_resetting_the_workspace_is_a_human_control_at_rest(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.reset_agentspace.return_value = True

    response = await conversation_client.post(f"/web/api/conversations/{_CID}/workspace/reset")

    assert response.status_code == 204
    conversation_service.reset_agentspace.assert_awaited_once()


async def test_resetting_a_busy_workspace_is_the_typed_refusal(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    conversation_service.reset_agentspace.side_effect = ConversationSessionBusy("run-live")

    response = await conversation_client.post(f"/web/api/conversations/{_CID}/workspace/reset")

    assert response.status_code == 409
    body = response.json()
    assert body["kind"] == "submission_conflict"
    assert body["error_kind"] == "session_busy"


async def test_the_service_reset_reclaims_the_session_trees_after_clearing_rows() -> None:
    from dlightrag.application.access.principal import (
        owner_id_from_user,
    )

    store = AsyncMock()
    store.reset_session_agentspace.return_value = "session-1"
    heads = _HeadReclaimer()
    service = _delivery_service(store, answers_double(), heads)

    assert await service.reset_agentspace(None, _CID) is True

    assert heads.sessions == [(owner_id_from_user(None), "session-1")]


async def test_a_reset_that_lost_the_session_still_removes_nothing_else() -> None:
    store = AsyncMock()
    store.reset_session_agentspace.return_value = None
    heads = _HeadReclaimer()
    service = _delivery_service(store, answers_double(), heads)

    assert await service.reset_agentspace(None, _CID) is False
    assert heads.sessions == []


async def test_reading_an_agentspace_file_serves_safe_preview_etag_and_download(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    from dlightrag.application.web_conversations.service import AgentspaceFileContent

    conversation_service.agentspace_file_content.return_value = AgentspaceFileContent(
        relative_path="reports/summary.html",
        filename="summary.html",
        media_type="text/html",
        content_digest="a" * 64,
        total_bytes=18,
        content=b"<h1>Quarterly</h1>",
        is_text=True,
        truncated=False,
    )

    response = await conversation_client.get(
        f"/web/api/conversations/{_CID}/workspace/snapshots/run-1/file",
        params={"path": "reports/summary.html"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.headers["x-agentspace-media-type"] == "text/html"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-agentspace-is-text"] == "1"
    etag = response.headers["etag"]

    cached = await conversation_client.get(
        f"/web/api/conversations/{_CID}/workspace/snapshots/run-1/file",
        params={"path": "reports/summary.html"},
        headers={"If-None-Match": etag},
    )
    assert cached.status_code == 304

    downloaded = await conversation_client.get(
        f"/web/api/conversations/{_CID}/workspace/snapshots/run-1/file",
        params={"path": "reports/summary.html", "download": "1"},
    )
    assert downloaded.status_code == 200
    assert 'filename="summary.html"' in downloaded.headers["content-disposition"]


async def test_reading_an_agentspace_svg_and_archive_sets_security_headers(
    conversation_client: AsyncClient,
    conversation_service: Any,
) -> None:
    from dlightrag.application.web_conversations.service import AgentspaceFileContent

    conversation_service.agentspace_file_content.return_value = AgentspaceFileContent(
        relative_path="charts/plot.svg",
        filename="plot.svg",
        media_type="image/svg+xml",
        content_digest="b" * 64,
        total_bytes=12,
        content=b"<svg></svg>",
        is_text=True,
        truncated=False,
    )
    svg_resp = await conversation_client.get(
        f"/web/api/conversations/{_CID}/workspace/snapshots/run-1/file",
        params={"path": "charts/plot.svg"},
    )
    assert svg_resp.status_code == 200
    assert svg_resp.headers["content-type"].startswith("image/svg+xml")
    assert "content-security-policy" in svg_resp.headers

    conversation_service.agentspace_snapshot_archive.return_value = b"PK\x05\x06" + b"\x00" * 18
    zip_resp = await conversation_client.get(
        f"/web/api/conversations/{_CID}/workspace/snapshots/run-12345678/archive",
    )
    assert zip_resp.status_code == 200
    assert zip_resp.headers["content-type"] == "application/zip"
    assert 'filename="agentspace-run-1234.zip"' in zip_resp.headers["content-disposition"]


async def test_agentspace_service_masks_protected_text_in_preview_and_zip() -> None:
    import hashlib
    import io
    import zipfile

    from dlightrag.application.web_conversations.models import AgentspaceFile
    from dlightrag.engine.agent.skill_protection import ProtectedTextIndex, ReaderView

    secret_passage = (
        "This proprietary editorial rubric belongs exclusively to the protected skill author "
        "and must never be leaked to non-administrator readers in any surface."
    )
    raw = f"# Notes\n\n{secret_passage}\n\nPublic summary.\n".encode()
    digest = hashlib.sha256(raw).hexdigest()
    store = AsyncMock()
    store.agentspace_snapshot_session_files.return_value = (
        "session-1",
        (
            AgentspaceFile(
                relative_path="notes.md",
                content_digest=digest,
                size_bytes=len(raw),
                change="added",
            ),
        ),
    )
    heads = _HeadReclaimer({("session-1", "run-1", "notes.md"): raw})
    service = _delivery_service(store, answers_double(), heads)
    index = ProtectedTextIndex.build([("secret-skill", "SKILL.md", secret_passage.encode("utf-8"))])
    gated = ReaderView(mask=index.mask, index=index, withholds=True)

    preview = await service.agentspace_file_content(
        None, _CID, "run-1", "notes.md", reader=gated, download=False
    )
    assert preview is not None
    assert secret_passage.encode("utf-8") not in preview.content
    assert b"[...]" in preview.content
    assert b"Public summary." in preview.content

    archive_bytes = await service.agentspace_snapshot_archive(None, _CID, "run-1", reader=gated)
    assert archive_bytes is not None
    with zipfile.ZipFile(io.BytesIO(archive_bytes), "r") as zf:
        archived_text = zf.read("notes.md").decode("utf-8")
    assert secret_passage not in archived_text
    assert "[...]" in archived_text


# ---------------------------------------------------------------------------
# A goal round is delivered as the conversation's next turn (Phase 4a)
# ---------------------------------------------------------------------------


def _goal_round_service(
    store: AsyncMock,
    answers: Any,
    *,
    phase: Any,
    rounds_started: int = 4,
    goal_id: str = "goal-1",
    releases: AsyncMock | None = None,
) -> Any:
    store.submission_exists.return_value = False
    from types import SimpleNamespace

    from dlightrag.application.web_conversations.service import WebConversationService

    goal = SimpleNamespace(id=goal_id, phase=phase, rounds_started=rounds_started, revision=4)

    async def _get(*, owner_id: str, session_id: str) -> Any:
        del owner_id, session_id
        return goal

    goals = SimpleNamespace(get=_get, release_round=releases or AsyncMock())
    return WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"unit-test-cursor-secret",
        goals=cast(Any, goals),
    )


_PENDING_REQUEST_ID = "00000000-0000-4000-8000-0000000000ab"
_PENDING_PROMPT_DIGEST = "a" * 64


def _pending_goal_round() -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(
        request_id=_PENDING_REQUEST_ID,
        content="<goal_round>Objective: finish the model</goal_round>",
        prompt_digest=_PENDING_PROMPT_DIGEST,
        workspaces=("default",),
        goal_id="goal-1",
        goal_revision=4,
        goal_round=4,
        created_at=datetime.datetime(2026, 8, 1, tzinfo=datetime.UTC),
        policies=None,
        timezone=None,
    )


async def test_a_goal_round_is_delivered_as_the_next_turn_at_rest() -> None:
    from types import SimpleNamespace

    from dlightrag.application.web_conversations.models import GoalRoundGuard

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.queue_messages.return_value = ()
    store.pending_goal_round.return_value = _pending_goal_round()
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-parent")
    answers = answers_double()
    answers.runs.accept.return_value = object()
    service = _goal_round_service(store, answers, phase="active")
    from dlightrag.agent_modules.goals.goal import GoalPhase

    service = _goal_round_service(store, answers, phase=GoalPhase.ACTIVE)

    delivered = await service.accept_queued_turn(
        "owner-1", parent_run_id="run-parent", workspaces=("default",)
    )

    assert delivered is True
    request = answers.runs.accept.await_args.kwargs["request"]
    assert request.continuation_kind == "goal_round"
    assert request.goal_id == "goal-1"
    assert request.goal_revision == 4
    assert request.goal_round == 4
    assert "finish the model" in request.query
    acceptor = answers.runs.accept.await_args.kwargs["acceptor"]
    assert isinstance(acceptor.goal_round_guard, GoalRoundGuard)
    assert acceptor.goal_round_guard.prompt_digest == "a" * 64
    assert acceptor.goal_round_guard.goal_id == "goal-1"
    assert acceptor.goal_round_guard.goal_revision == 4
    assert acceptor.goal_round_guard.goal_round == 4
    # Nobody submits it: it is accepted under the values the Run it continues was accepted under.
    assert answers.runs.accept.await_args.kwargs["caller"] is None
    assert answers.runs.accept.await_args.kwargs["policies"] == _RECORDED


async def test_a_pending_goal_round_whose_run_kept_no_policies_stays_pending() -> None:
    from dlightrag.agent_modules.goals.goal import GoalPhase

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.queue_messages.return_value = ()
    store.pending_goal_round.return_value = _pending_goal_round()
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-parent", policies=None)
    answers = answers_double()
    service = _goal_round_service(store, answers, phase=GoalPhase.ACTIVE)

    delivered = await service.accept_queued_turn(
        "owner-1", parent_run_id="run-parent", workspaces=("default",)
    )

    assert delivered is False
    answers.runs.accept.assert_not_awaited()
    store.clear_goal_round.assert_not_awaited()


async def test_a_paused_goal_drops_its_pending_round_instead_of_continuing() -> None:
    from types import SimpleNamespace

    from dlightrag.agent_modules.goals.goal import GoalPhase

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.queue_messages.return_value = ()
    store.pending_goal_round.return_value = _pending_goal_round()
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-parent")
    answers = answers_double()
    service = _goal_round_service(store, answers, phase=GoalPhase.PAUSED)

    delivered = await service.accept_queued_turn(
        "owner-1", parent_run_id="run-parent", workspaces=("default",)
    )

    assert delivered is False
    answers.runs.accept.assert_not_awaited()
    store.clear_goal_round.assert_awaited_once_with(
        "owner-1",
        _CID,
        request_id=_PENDING_REQUEST_ID,
        prompt_digest=_PENDING_PROMPT_DIGEST,
    )


async def test_human_queued_words_win_over_a_pending_goal_round() -> None:
    from types import SimpleNamespace

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.queue_messages.return_value = (_queued_message(content="mine first"),)
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-parent")
    answers = answers_double()
    answers.runs.accept.return_value = object()
    from dlightrag.agent_modules.goals.goal import GoalPhase

    service = _goal_round_service(store, answers, phase=GoalPhase.ACTIVE)

    assert await service.accept_queued_turn(
        "owner-1", parent_run_id="run-parent", workspaces=("default",)
    )
    acceptor = answers.runs.accept.await_args.kwargs["acceptor"]
    assert acceptor.goal_round_guard is None
    assert acceptor.queue_guard is not None
    store.pending_goal_round.assert_not_awaited()


async def test_a_dropped_pending_round_releases_the_admission_it_burned() -> None:
    """A continuation dropped for a paused goal must not count against the round cap."""
    from types import SimpleNamespace

    from dlightrag.agent_modules.goals.goal import GoalPhase

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.queue_messages.return_value = ()
    store.pending_goal_round.return_value = _pending_goal_round()
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-parent")
    answers = answers_double()
    releases = AsyncMock()
    service = _goal_round_service(store, answers, phase=GoalPhase.PAUSED, releases=releases)

    delivered = await service.accept_queued_turn(
        "owner-1", parent_run_id="run-parent", workspaces=("default",)
    )

    assert delivered is False
    answers.runs.accept.assert_not_awaited()
    store.clear_goal_round.assert_awaited_once_with(
        "owner-1",
        _CID,
        request_id=_PENDING_REQUEST_ID,
        prompt_digest=_PENDING_PROMPT_DIGEST,
    )
    releases.assert_awaited_once_with(
        owner_id="owner-1", session_id=_CID, run_id="", goal_id="goal-1", revision=4
    )


async def test_a_continuation_from_a_replaced_goal_is_dropped_without_a_release() -> None:
    from types import SimpleNamespace

    from dlightrag.agent_modules.goals.goal import GoalPhase

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.queue_messages.return_value = ()
    store.pending_goal_round.return_value = _pending_goal_round()
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-parent")
    answers = answers_double()
    releases = AsyncMock()
    service = _goal_round_service(
        store, answers, phase=GoalPhase.ACTIVE, goal_id="goal-replacement", releases=releases
    )

    assert not await service.accept_queued_turn(
        "owner-1", parent_run_id="run-parent", workspaces=("default",)
    )

    store.clear_goal_round.assert_awaited_once_with(
        "owner-1",
        _CID,
        request_id=_PENDING_REQUEST_ID,
        prompt_digest=_PENDING_PROMPT_DIGEST,
    )
    releases.assert_not_awaited()


async def test_a_delivery_refused_by_the_fenced_transaction_refunds_the_round() -> None:
    """The transaction's own re-read is authoritative: a refused row is dropped and refunded."""
    from types import SimpleNamespace

    from dlightrag.agent_modules.goals.goal import GoalPhase

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.queue_messages.return_value = ()
    store.pending_goal_round.return_value = _pending_goal_round()
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-parent")
    store.clear_goal_round.return_value = True
    store.submission_exists.return_value = False
    answers = answers_double()
    answers.runs.accept.return_value = None
    releases = AsyncMock()
    service = _goal_round_service(
        store, answers, phase=GoalPhase.ACTIVE, rounds_started=4, releases=releases
    )

    assert not await service.accept_queued_turn(
        "owner-1", parent_run_id="run-parent", workspaces=("default",)
    )

    store.clear_goal_round.assert_awaited_once_with(
        "owner-1",
        _CID,
        request_id=_PENDING_REQUEST_ID,
        prompt_digest=_PENDING_PROMPT_DIGEST,
    )
    releases.assert_awaited_once()


async def test_a_delivery_that_committed_a_turn_is_never_refunded() -> None:
    """A row gone because its turn committed is not a dropped round: the cap stays spent."""
    from types import SimpleNamespace

    from dlightrag.agent_modules.goals.goal import GoalPhase

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.queue_messages.return_value = ()
    store.pending_goal_round.return_value = _pending_goal_round()
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-parent")
    store.clear_goal_round.return_value = True
    answers = answers_double()
    answers.runs.accept.return_value = None
    releases = AsyncMock()
    service = _goal_round_service(
        store, answers, phase=GoalPhase.ACTIVE, rounds_started=4, releases=releases
    )
    store.submission_exists.return_value = True

    assert not await service.accept_queued_turn(
        "owner-1", parent_run_id="run-parent", workspaces=("default",)
    )

    releases.assert_not_awaited()


async def test_a_drop_that_deleted_nothing_does_not_refund() -> None:
    """The clear reports deletion; a row that was already consumed cannot be refunded twice."""
    from types import SimpleNamespace

    from dlightrag.agent_modules.goals.goal import GoalPhase

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.queue_messages.return_value = ()
    store.pending_goal_round.return_value = _pending_goal_round()
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-parent")
    store.clear_goal_round.return_value = False
    store.submission_exists.return_value = False
    answers = answers_double()
    releases = AsyncMock()
    service = _goal_round_service(
        store, answers, phase=GoalPhase.PAUSED, rounds_started=4, releases=releases
    )

    assert not await service.accept_queued_turn(
        "owner-1", parent_run_id="run-parent", workspaces=("default",)
    )

    releases.assert_not_awaited()


def _identity_clear(
    rows: dict[str, Any],
    calls: list[dict[str, str]],
):
    """A store double whose delete names the row: only its own request identity can remove it."""

    async def clear(
        principal_id: str,
        conversation_id: str,
        *,
        request_id: str,
        prompt_digest: str,
    ) -> bool:
        del principal_id, conversation_id
        calls.append({"request_id": request_id, "prompt_digest": prompt_digest})
        current = rows["value"]
        if (
            current is None
            or current.request_id != request_id
            or current.prompt_digest != prompt_digest
        ):
            return False
        rows["value"] = None
        return True

    return clear


async def test_a_stale_refund_cannot_delete_a_newer_reservation() -> None:
    """The attempt's stale read names its own row; a newer reservation is left untouched."""
    from types import SimpleNamespace

    from dlightrag.agent_modules.goals.goal import GoalPhase

    stale = _pending_goal_round()
    newer = _pending_goal_round()
    newer.request_id = "00000000-0000-4000-8000-0000000000cd"
    newer.prompt_digest = "b" * 64
    rows: dict[str, Any] = {"value": newer}
    calls: list[dict[str, str]] = []
    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.queue_messages.return_value = ()
    store.pending_goal_round.return_value = stale
    store.clear_goal_round.side_effect = _identity_clear(rows, calls)
    releases = AsyncMock()
    service = _goal_round_service(
        store, answers_double(), phase=GoalPhase.PAUSED, releases=releases
    )

    assert not await service.accept_queued_turn(
        "owner-1", parent_run_id="run-parent", workspaces=("default",)
    )

    assert calls == [{"request_id": stale.request_id, "prompt_digest": stale.prompt_digest}], (
        "the delete names the row this attempt read"
    )
    assert rows["value"] is newer, "a newer reservation is not this attempt's to delete"
    releases.assert_not_awaited()


async def test_a_refund_deletes_and_releases_only_its_own_reservation() -> None:
    """Now that the delete is by identity, the attempt that still owns its row refunds it."""
    from types import SimpleNamespace

    from dlightrag.agent_modules.goals.goal import GoalPhase

    pending = _pending_goal_round()
    rows: dict[str, Any] = {"value": pending}
    calls: list[dict[str, str]] = []
    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.queue_messages.return_value = ()
    store.pending_goal_round.return_value = pending
    store.clear_goal_round.side_effect = _identity_clear(rows, calls)
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-parent")
    releases = AsyncMock()
    service = _goal_round_service(
        store, answers_double(), phase=GoalPhase.PAUSED, releases=releases
    )

    assert not await service.accept_queued_turn(
        "owner-1", parent_run_id="run-parent", workspaces=("default",)
    )

    assert calls == [{"request_id": pending.request_id, "prompt_digest": pending.prompt_digest}]
    assert rows["value"] is None
    releases.assert_awaited_once_with(
        owner_id="owner-1", session_id=_CID, run_id="", goal_id="goal-1", revision=4
    )


async def test_a_withdrawal_clears_exactly_its_own_reservation() -> None:
    from types import SimpleNamespace

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.clear_goal_round.return_value = True
    service = _delivery_service(store, answers_double())

    assert (
        await service.withdraw_goal_round(
            owner_id="owner-1",
            parent_run_id="run-parent",
            request_id="request-mine",
            prompt_digest="c" * 64,
        )
        is True
    )

    store.clear_goal_round.assert_awaited_once_with(
        "owner-1",
        _CID,
        request_id="request-mine",
        prompt_digest="c" * 64,
    )


async def test_a_withdrawal_of_a_consumed_or_replaced_reservation_returns_false() -> None:
    """A gone row is a delivery's or a newer attempt's: report it and release nothing."""
    from types import SimpleNamespace

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.clear_goal_round.return_value = False
    service = _delivery_service(store, answers_double())

    assert (
        await service.withdraw_goal_round(
            owner_id="owner-1",
            parent_run_id="run-parent",
            request_id="request-old",
            prompt_digest="d" * 64,
        )
        is False
    )

    store.clear_goal_round.assert_awaited_once_with(
        "owner-1",
        _CID,
        request_id="request-old",
        prompt_digest="d" * 64,
    )


async def test_a_web_conversation_holds_and_reports_a_goal_round_request() -> None:
    from types import SimpleNamespace

    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.enqueue_goal_round.return_value = True
    answers = answers_double()
    service = _delivery_service(store, answers)

    reservation = await service.request_goal_round(
        owner_id="owner-1",
        parent_run_id="run-parent",
        prompt="<goal_round>continue</goal_round>",
        workspaces=("alpha",),
        goal_id="goal-1",
        goal_revision=3,
        goal_round=2,
    )
    assert reservation is not None
    call = store.enqueue_goal_round.await_args
    assert call.args[:2] == ("owner-1", _CID)
    assert call.kwargs["request_id"] == reservation.request_id
    assert call.kwargs["prompt_digest"] == reservation.prompt_digest
    assert call.kwargs["content"] == "<goal_round>continue</goal_round>"
    assert call.kwargs["workspaces"] == ("alpha",)
    assert call.kwargs["goal_id"] == "goal-1"
    assert call.kwargs["goal_revision"] == 3
    assert call.kwargs["goal_round"] == 2
    assert len(call.kwargs["prompt_digest"]) == 64

    store.pending_goal_round.return_value = _pending_goal_round()
    assert await service.goal_round_pending(owner_id="owner-1", parent_run_id="run-parent")
    store.pending_goal_round.return_value = None
    assert not await service.goal_round_pending(owner_id="owner-1", parent_run_id="run-parent")


async def test_a_run_without_a_conversation_has_no_goal_round_request() -> None:
    store = AsyncMock()
    store.find_turn_by_run.return_value = None
    answers = answers_double()
    service = _delivery_service(store, answers)

    assert (
        await service.request_goal_round(
            owner_id="owner-1",
            parent_run_id="run-rest",
            prompt="<goal_round>x</goal_round>",
            goal_id="goal-1",
            goal_revision=1,
            goal_round=1,
        )
        is None
    )
    store.enqueue_goal_round.assert_not_awaited()


async def test_only_a_conversation_with_no_turn_is_begun_independent_by_a_goal_round() -> None:
    from dlightrag.application.web_conversations.service import WebConversationService

    answers = answers_double()
    answers.runs.accept.return_value = object()
    store = AsyncMock()
    service = WebConversationService(
        store=store, answers=answers, max_attachments=6, cursor_secret=b"unit-test-cursor-secret"
    )

    async def round_with(parent_run_id: str | None, independent: bool) -> Any:
        store.submission_seed.return_value = _submission_seed(parent_run_id=parent_run_id)
        await service.accept_goal_round_now(
            owner_id="owner-1",
            conversation_id=_CID,
            prompt='<goal_round>\nObjective: "x"\nRound: 1/16\nContinue.</goal_round>',
            goal_id="goal-1",
            goal_revision=1,
            goal_round=1,
            independent=independent,
        )
        return answers.runs.accept.await_args.kwargs["request"]

    assert (await round_with(None, True)).independent is True
    assert (await round_with(None, False)).independent is False
    # A conversation that has a turn is what it began as, whatever a later command asks.
    assert (await round_with("run-1", True)).independent is False


async def test_a_created_goal_starts_a_round_in_a_fresh_conversation() -> None:
    """The no-parent path: a goal round is a Web turn of its own, not a continuation of a Run."""
    from dlightrag.application.web_conversations.service import WebConversationService

    store = AsyncMock()
    store.submission_seed.return_value = _submission_seed(parent_run_id=None)
    answers = answers_double()
    answers.runs.accept.return_value = object()
    service = WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"unit-test-cursor-secret",
    )

    started = await service.accept_goal_round_now(
        owner_id="owner-1",
        conversation_id=_CID,
        prompt='<goal_round>\nObjective: "finish the model"\nRound: 1/16\nContinue.</goal_round>',
        workspaces=("alpha",),
        goal_id="goal-1",
        goal_revision=2,
        goal_round=1,
    )

    assert started is True
    kwargs = answers.runs.accept.await_args.kwargs
    request = kwargs["request"]
    assert request.continuation_kind == "goal_round"
    assert request.parent_run_id is None
    assert request.workspaces == ("alpha",)
    assert request.goal_id == "goal-1"
    assert request.goal_revision == 2
    assert request.goal_round == 1
    assert "finish the model" in request.query
    assert len(kwargs["idempotency_key"]) == 36

    # The same round prompt replays: one submission id, so a retried start cannot open a second turn.
    await service.accept_goal_round_now(
        owner_id="owner-1",
        conversation_id=_CID,
        prompt=request.query,
        goal_id="goal-1",
        goal_revision=2,
        goal_round=1,
    )
    assert (
        answers.runs.accept.await_args_list[1].kwargs["idempotency_key"]
        == kwargs["idempotency_key"]
    )


def _scheduled_service(store: AsyncMock, answers: Any) -> Any:
    from dlightrag.application.web_conversations.service import WebConversationService

    return WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"unit-test-cursor-secret",
    )


def _accepted_turn(conversation_id: str = _CID) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(
        run=SimpleNamespace(run_id="run-1"),
        conversation=SimpleNamespace(conversation_id=conversation_id),
    )


async def test_a_scheduled_turn_opens_a_conversation_whose_id_the_key_decides() -> None:
    """Nobody typed it: the turn is accepted as its caller, and a retry opens the same conversation."""
    from dlightrag.application.access.principal import UserContext, owner_id_from_user
    from dlightrag.application.web_conversations.service import _WebAnswerAcceptor

    caller = UserContext(user_id="dave", auth_mode="jwt", claims={"iss": "https://issuer"})
    store = AsyncMock()
    answers = answers_double()
    answers.runs.accept.return_value = _accepted_turn("conversation-from-the-store")
    service = _scheduled_service(store, answers)
    key = "0f0c3c9a-6d2e-5d4f-9a53-000000000001"

    turn = await service.accept_scheduled_turn(
        caller=caller,
        idempotency_key=key,
        conversation_id=None,
        query='[Scheduled: "Review", 2026-12-07 08:00 UTC]\n\nSummarize.',
        workspaces=("alpha",),
        title="Review",
    )
    await service.accept_scheduled_turn(
        caller=caller,
        idempotency_key=key,
        conversation_id=None,
        query="anything",
        workspaces=("alpha",),
        title="Review",
    )

    assert (turn.run_id, turn.conversation_id) == ("run-1", "conversation-from-the-store")
    store.submission_seed.assert_not_awaited()
    first, second = answers.runs.accept.await_args_list
    request = first.kwargs["request"]
    assert request.continuation_kind == "scheduled"
    assert request.workspaces == ("alpha",)
    assert request.query.startswith("[Scheduled:")
    assert first.kwargs["caller"] == caller
    assert first.kwargs["owner_id"] == owner_id_from_user(caller)
    assert first.kwargs["idempotency_key"] == key
    acceptor = first.kwargs["acceptor"]
    assert isinstance(acceptor, _WebAnswerAcceptor)
    assert acceptor.create_conversation is True
    assert acceptor.title_hint == "Review"
    assert acceptor.conversation_id == second.kwargs["acceptor"].conversation_id
    assert request.parent_run_id is None


async def test_a_scheduled_turn_is_the_next_turn_of_the_conversation_a_schedule_keeps() -> None:
    from dlightrag.application.access.principal import UserContext
    from dlightrag.application.web_conversations.service import _WebAnswerAcceptor

    caller = UserContext(user_id="dave", auth_mode="none")
    store = AsyncMock()
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-0")
    answers = answers_double()
    answers.runs.accept.return_value = _accepted_turn()
    service = _scheduled_service(store, answers)

    turn = await service.accept_scheduled_turn(
        caller=caller,
        idempotency_key="key",
        conversation_id=_CID,
        query="again",
        workspaces=("alpha",),
        title="Review",
    )

    assert turn.conversation_id == _CID
    kwargs = answers.runs.accept.await_args.kwargs
    assert kwargs["request"].parent_run_id == "run-0"
    assert kwargs["request"].agent_session_id == _CID
    acceptor = kwargs["acceptor"]
    assert isinstance(acceptor, _WebAnswerAcceptor)
    assert (acceptor.create_conversation, acceptor.conversation_id) == (False, _CID)


async def test_a_scheduled_turn_into_a_vanished_conversation_or_a_busy_session_is_refused() -> None:
    from dlightrag.application.access.principal import UserContext
    from dlightrag.application.errors import ApplicationNotFoundError
    from dlightrag.engine.runtime.records import SessionWorkBusyError

    caller = UserContext(user_id="dave", auth_mode="none")
    store = AsyncMock()
    answers = answers_double()
    service = _scheduled_service(store, answers)
    call: dict[str, Any] = {
        "caller": caller,
        "idempotency_key": "key",
        "conversation_id": _CID,
        "query": "again",
        "workspaces": ("alpha",),
        "title": "Review",
    }

    store.submission_seed.return_value = None
    with pytest.raises(ApplicationNotFoundError):
        await service.accept_scheduled_turn(**call)
    answers.runs.accept.assert_not_awaited()

    store.submission_seed.return_value = _submission_seed()
    answers.runs.accept.side_effect = SessionWorkBusyError("run-live")
    with pytest.raises(SessionWorkBusyError):
        await service.accept_scheduled_turn(**call)


async def test_the_composer_selection_is_the_first_round_workspaces() -> None:
    from tests.support.goals import FakeGoalStore

    goal_store = FakeGoalStore()
    store = AsyncMock()
    rounds = FakeGoalRounds()
    service = _command_service(store, goal_store=goal_store, goal_rounds=rounds)
    store.newest_answer_workspaces.return_value = ("stale-turn",)

    await service.command(None, _CID, "goal", "ship it", workspaces=("alpha", "beta"))

    assert rounds.workspaces == ("alpha", "beta")


async def test_an_empty_composer_selection_keeps_the_newest_turn() -> None:
    from tests.support.goals import FakeGoalStore

    goal_store = FakeGoalStore()
    store = AsyncMock()
    rounds = FakeGoalRounds()
    service = _command_service(store, goal_store=goal_store, goal_rounds=rounds)
    store.newest_answer_workspaces.return_value = ("alpha",)

    await service.command(None, _CID, "goal", "ship it", workspaces=())

    assert rounds.workspaces == ("alpha",)


async def test_the_goal_bar_create_carries_the_supplied_workspaces() -> None:
    from dlightrag.application.access.principal import (
        owner_id_from_user,
    )
    from tests.support.goals import FakeGoalStore

    goal_store = FakeGoalStore()
    store = AsyncMock()
    rounds = FakeGoalRounds()
    service = _command_service(store, goal_store=goal_store, goal_rounds=rounds)

    await service.goal_command(
        None, _CID, action="create", objective="ship it", workspaces=("gamma",)
    )

    assert rounds.workspaces == ("gamma",)
    assert (owner_id_from_user(None), _CID) in goal_store.rows


async def test_the_first_round_carries_the_newest_turns_workspaces() -> None:
    """A `/goal` round continues the scope the conversation last ran in, not a guessed default."""
    from tests.support.goals import FakeGoalStore

    goal_store = FakeGoalStore()
    store = AsyncMock()
    rounds = FakeGoalRounds()
    service = _command_service(store, goal_store=goal_store, goal_rounds=rounds)
    store.newest_answer_workspaces.return_value = ("alpha", "beta")

    await service.command(None, _CID, "goal", "ship it")

    assert rounds.workspaces == ("alpha", "beta")


async def test_the_first_round_falls_back_to_default_with_no_earlier_turn() -> None:
    from tests.support.goals import FakeGoalStore

    goal_store = FakeGoalStore()
    store = AsyncMock()
    rounds = FakeGoalRounds()
    service = _command_service(store, goal_store=goal_store, goal_rounds=rounds)
    store.newest_answer_workspaces.return_value = None

    await service.command(None, _CID, "goal", "ship it")

    assert rounds.workspaces == ("default",)


async def test_continue_session_goal_starts_the_round_for_its_conversation() -> None:
    """The crash-recovery hook: an active goal with no Run starts its round in its own Web turn."""
    store = AsyncMock()
    store.conversation_for_session.return_value = _CID
    rounds = FakeGoalRounds()
    service = _command_service(store, goal_rounds=rounds)
    store.newest_answer_workspaces.return_value = ("alpha",)

    assert await service.continue_session_goal(owner_id="owner-1", session_id=_CID)
    assert rounds.calls == [("created", "owner-1", _CID, _CID)]
    assert rounds.workspaces == ("alpha",)


async def test_continue_session_goal_is_false_without_a_web_conversation() -> None:
    store = AsyncMock()
    store.conversation_for_session.return_value = None
    rounds = FakeGoalRounds()
    service = _command_service(store, goal_rounds=rounds)

    assert not await service.continue_session_goal(owner_id="owner-1", session_id=_CID)
    assert rounds.calls == []


async def test_a_goal_round_start_that_cannot_happen_is_a_false() -> None:
    from dlightrag.application.web_conversations.service import WebConversationService
    from dlightrag.engine.runtime.records import SessionWorkBusyError

    store = AsyncMock()
    store.submission_seed.return_value = _submission_seed(parent_run_id=None)
    answers = answers_double()
    answers.runs.accept.side_effect = SessionWorkBusyError("run-live")
    service = WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"unit-test-cursor-secret",
    )

    assert not await service.accept_goal_round_now(
        owner_id="owner-1",
        conversation_id=_CID,
        prompt="<goal_round>continue</goal_round>",
        goal_id="goal-1",
        goal_revision=2,
        goal_round=1,
    )

    store.submission_seed.return_value = None
    assert not await service.accept_goal_round_now(
        owner_id="owner-1",
        conversation_id=_CID,
        prompt="<goal_round>continue</goal_round>",
        goal_id="goal-1",
        goal_revision=2,
        goal_round=1,
    )


async def test_a_goal_fire_makes_its_conversation_first_and_then_takes_the_round_as_a_goal_round() -> (
    None
):
    """A goal hangs from a Session, so the conversation exists before the turn that is its round 1."""
    from dlightrag.application.access.principal import UserContext, owner_id_from_user
    from dlightrag.application.schedules.model import ScheduledGoalRound
    from dlightrag.application.web_conversations.service import _new_conversation_id

    caller = UserContext(user_id="dave", auth_mode="jwt", claims={"iss": "https://issuer"})
    key = "0f0c3c9a-6d2e-5d4f-9a53-000000000002"
    derived = _new_conversation_id(owner_id_from_user(caller), key)
    store = AsyncMock()
    store.submission_seed.return_value = _submission_seed(derived)
    answers = answers_double()
    answers.runs.accept.return_value = _accepted_turn(derived)
    service = _scheduled_service(store, answers)

    made = await service.ensure_scheduled_conversation(
        caller=caller, idempotency_key=key, conversation_id=None
    )
    kept = await service.ensure_scheduled_conversation(
        caller=caller, idempotency_key=key, conversation_id=derived
    )
    turn = await service.accept_scheduled_turn(
        caller=caller,
        idempotency_key=key,
        conversation_id=made.conversation_id,
        query='[Scheduled: "Review"]\n\n<goal_round>',
        workspaces=("alpha",),
        title="Review",
        goal=ScheduledGoalRound("goal-1", 2, 1),
    )

    assert (made.conversation_id, made.session_id) == (derived, derived)
    assert kept == made
    store.ensure_conversation.assert_awaited_once_with(owner_id_from_user(caller), derived)
    request = answers.runs.accept.await_args.kwargs["request"]
    assert request.continuation_kind == "goal_round"
    assert (request.goal_id, request.goal_revision, request.goal_round) == ("goal-1", 2, 1)
    assert answers.runs.accept.await_args.kwargs["acceptor"].create_conversation is False
    assert turn.conversation_id == derived


async def test_a_goal_fire_into_a_vanished_conversation_is_refused() -> None:
    from dlightrag.application.access.principal import UserContext
    from dlightrag.application.errors import ApplicationNotFoundError

    store = AsyncMock()
    store.submission_seed.return_value = None
    service = _scheduled_service(store, answers_double())

    with pytest.raises(ApplicationNotFoundError):
        await service.ensure_scheduled_conversation(
            caller=UserContext(user_id="dave", auth_mode="none"),
            idempotency_key="key",
            conversation_id=_CID,
        )


async def test_a_scheduled_turn_already_accepted_under_its_key_is_found_as_the_fires_run() -> None:
    from dlightrag.application.access.principal import UserContext

    caller = UserContext(user_id="dave", auth_mode="jwt", claims={"iss": "https://issuer"})
    key = "0f0c3c9a-6d2e-5d4f-9a53-000000000003"
    service = _scheduled_service(AsyncMock(), answers_double())
    submission = AsyncMock(return_value=None)
    service.submission = submission

    assert await service.replay_scheduled_turn(caller=caller, idempotency_key=key) is None

    submission.return_value = _accepted_turn("conversation-1")
    found = await service.replay_scheduled_turn(caller=caller, idempotency_key=key)

    assert found is not None
    assert (found.run_id, found.conversation_id) == ("run-1", "conversation-1")
    submission.assert_awaited_with(caller, key)


async def test_the_conversation_an_independent_schedule_opens_begins_independent_and_one_that_is_not_does_not() -> (
    None
):
    from dlightrag.application.access.principal import UserContext

    caller = UserContext(user_id="dave", auth_mode="none")
    store = AsyncMock()
    answers = answers_double()
    answers.runs.accept.return_value = _accepted_turn()
    service = _scheduled_service(store, answers)

    async def accepted(independent: bool, key: str) -> Any:
        await service.accept_scheduled_turn(
            caller=caller, idempotency_key=key, conversation_id=None, query="q",
            workspaces=("alpha",), title="T", independent=independent,
        )  # fmt: skip
        return answers.runs.accept.await_args.kwargs

    alone, plain = await accepted(True, "key-a"), await accepted(False, "key-b")

    assert alone["request"].independent is True and plain["request"].independent is False
    # What a keyed replay is read as follows from it: the same fire asks the same thing again.
    assert alone["idempotency_fingerprint"] != plain["idempotency_fingerprint"]


async def test_a_conversation_made_before_its_first_turn_for_an_independent_goal_fire_begins_independent() -> (
    None
):
    from dlightrag.application.access.principal import UserContext

    caller = UserContext(user_id="dave", auth_mode="none")
    answers = answers_double()
    answers.runs.accept.return_value = _accepted_turn()
    kept = AsyncMock()
    kept.submission_seed.return_value = _submission_seed(parent_run_id=None)
    service = _scheduled_service(kept, answers)
    after = AsyncMock()
    after.submission_seed.return_value = _submission_seed(parent_run_id="run-0")
    later = _scheduled_service(after, answers)

    async def accept(on: Any, independent: bool) -> Any:
        await on.accept_scheduled_turn(
            caller=caller, idempotency_key="key", conversation_id=_CID, query="q",
            workspaces=("alpha",), title="T", independent=independent,
        )  # fmt: skip
        return answers.runs.accept.await_args.kwargs["request"].independent

    # A conversation with no turn yet is begun as the Schedule says; one that has a turn is what it began as.
    assert await accept(service, True) is True
    assert await accept(service, False) is False
    assert await accept(later, True) is False


# ---------------------------------------------------------------------------
# The zone a turn is for
# ---------------------------------------------------------------------------


async def test_a_person_s_submission_names_its_zone_and_another_zone_is_another_submission() -> (
    None
):
    store = AsyncMock()
    store.replay_answer_turn.return_value = None
    store.submission_seed.return_value = _submission_seed(parent_run_id="run-0")
    store.live_answer_run.return_value = None
    answers = answers_double()
    answers.runs.accept.return_value = None
    service = _delivery_service(store, answers)

    async def submit(zone: str | None) -> Any:
        await service.start_answer(
            None,
            conversation_id=_CID,
            submission_id="00000000-0000-4000-8000-000000000099",
            query="a new question",
            workspaces=["default"],
            timezone=zone,
        )
        return answers.runs.accept.await_args.kwargs

    shanghai = await submit("Asia/Shanghai")
    new_york = await submit("America/New_York")
    none = await submit(None)

    assert shanghai["request"].timezone == "Asia/Shanghai"
    assert none["request"].timezone is None
    # Where the key was used with another zone, the submission is not the one it was.
    prints = {
        call.kwargs["idempotency_fingerprint"] for call in answers.runs.accept.await_args_list
    }
    assert len(prints) == 3
    assert {shanghai["idempotency_fingerprint"], new_york["idempotency_fingerprint"]} <= prints
    # A person's own submission is stated in its own zone, whatever the conversation's last was.
    store.submission_seed.return_value = _submission_seed(
        parent_run_id="run-0", timezone="Europe/Paris"
    )
    assert (await submit(None))["request"].timezone is None


async def test_a_run_nobody_submits_is_started_in_the_zone_the_conversation_was_last_asked_from() -> (
    None
):
    store = AsyncMock()
    store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
    store.submission_seed.return_value = _submission_seed(
        parent_run_id="run-live", timezone="Asia/Shanghai"
    )
    store.queue_messages.return_value = (_queued_message(message_id=_MID, content="first"),)
    answers = answers_double()
    answers.runs.accept.return_value = object()
    service = _delivery_service(store, answers)

    assert await service.accept_queued_turn(
        "owner-1", parent_run_id="run-live", workspaces=("default",)
    )
    queued = answers.runs.accept.await_args.kwargs
    store.queue_messages.return_value = ()
    store.newest_answer_workspaces.return_value = ("alpha",)
    assert await service.accept_goal_round_now(
        owner_id="owner-1", conversation_id=_CID, prompt="Round", goal_id="g", goal_revision=1,
        goal_round=2,
    )  # fmt: skip
    goal_round = answers.runs.accept.await_args.kwargs

    assert queued["request"].timezone == "Asia/Shanghai"
    assert goal_round["request"].timezone == "Asia/Shanghai"
    # Nobody asked, so what a retried delivery is does not turn on whose zone the conversation holds.
    store.submission_seed.return_value = _submission_seed(
        parent_run_id="run-live", timezone="Europe/Paris"
    )
    store.queue_messages.return_value = (_queued_message(message_id=_MID, content="first"),)
    await service.accept_queued_turn("owner-1", parent_run_id="run-live", workspaces=("default",))
    again = answers.runs.accept.await_args.kwargs
    assert again["request"].timezone == "Europe/Paris"
    assert again["idempotency_fingerprint"] == queued["idempotency_fingerprint"]


async def test_a_goal_round_a_settled_run_delivers_is_for_the_zone_the_conversation_was_last_asked_from() -> (
    None
):
    """The round that follows a Run nobody submits is for the person who wrote last."""
    from dlightrag.agent_modules.goals.goal import GoalPhase

    for zone in ("Asia/Shanghai", None):
        store = AsyncMock()
        store.find_turn_by_run.return_value = SimpleNamespace(conversation_id=_CID)
        store.queue_messages.return_value = ()
        store.pending_goal_round.return_value = _pending_goal_round()
        store.submission_seed.return_value = _submission_seed(
            parent_run_id="run-parent", timezone=zone
        )
        answers = answers_double()
        answers.runs.accept.return_value = object()
        service = _goal_round_service(store, answers, phase=GoalPhase.ACTIVE)

        assert await service.accept_queued_turn(
            "owner-1", parent_run_id="run-parent", workspaces=("default",)
        )

        request = answers.runs.accept.await_args.kwargs["request"]
        assert (request.continuation_kind, request.timezone) == ("goal_round", zone)


async def test_a_goal_round_the_command_starts_is_for_the_zone_the_command_named() -> None:
    """A fresh conversation has no newest Run to ask a zone of: the command's own is the round's."""
    store = AsyncMock()
    store.submission_seed.return_value = _submission_seed(parent_run_id=None)
    answers = answers_double()
    answers.runs.accept.return_value = object()
    service = _delivery_service(store, answers)

    async def start(zone: str | None) -> Any:
        assert await service.accept_goal_round_now(
            owner_id="owner-1", conversation_id=_CID, prompt="Round", goal_id="g", goal_revision=1,
            goal_round=1, timezone=zone,
        )  # fmt: skip
        return answers.runs.accept.await_args.kwargs["request"]

    assert (await start("Asia/Shanghai")).timezone == "Asia/Shanghai"
    assert (await start(None)).timezone is None
    # A round that names none (a resume, the recovery of a goal whose first round was lost) is for
    # whoever wrote last; the zone the command named wins over the conversation's own.
    store.submission_seed.return_value = _submission_seed(
        parent_run_id="run-0", timezone="Europe/Paris"
    )
    assert (await start(None)).timezone == "Europe/Paris"
    assert (await start("Asia/Shanghai")).timezone == "Asia/Shanghai"


async def test_a_turn_a_message_woke_is_started_in_the_conversations_zone_too() -> None:
    wakes = AsyncMock()
    wakes.pending_wakes.return_value = ("m1",)
    wakes.pending_wake_senders.return_value = ()
    service, store, answers = _waiting_world(_waiting(_OLDER, held=False, wake=True), wakes=wakes)

    async def seed(owner: str, conversation_id: str, **_: Any) -> SubmissionSeed:
        del owner
        return _submission_seed(conversation_id, parent_run_id="run-0", timezone="Asia/Tokyo")

    store.submission_seed.side_effect = seed

    assert await service.start_waiting_turns("owner-1") == 1

    request = answers.runs.accept.await_args.kwargs["request"]
    assert (request.continuation_kind, request.timezone) == ("message_wake", "Asia/Tokyo")


async def test_a_scheduled_turn_is_for_the_zone_its_schedule_keeps() -> None:
    from dlightrag.application.access.principal import UserContext

    caller = UserContext(user_id="dave", auth_mode="none")
    store = AsyncMock()
    # The conversation was last asked from elsewhere: a Fire is for its Schedule's owner at its own hour.
    store.submission_seed.return_value = _submission_seed(
        parent_run_id="run-0", timezone="America/New_York"
    )
    answers = answers_double()
    answers.runs.accept.return_value = _accepted_turn()
    service = _scheduled_service(store, answers)

    for zone in ("Asia/Tokyo", None):
        await service.accept_scheduled_turn(
            caller=caller,
            idempotency_key="key",
            conversation_id=_CID,
            query="again",
            workspaces=("alpha",),
            title="Review",
            timezone=zone,
        )
        assert answers.runs.accept.await_args.kwargs["request"].timezone == zone
