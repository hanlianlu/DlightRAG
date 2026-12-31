# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Web durable Answer run contract.

Covers atomic canonical submission acceptance, idempotent replay and conflict,
owner-scoped lookup/status/cancel/event routes, run-artifact attachment reads, and the
projection every conversation read shares. Storage-level atomicity, foreign
keys, retention, and concurrency live in the PostgreSQL integration suite.
"""

import asyncio
import datetime
import hashlib
import json
from collections.abc import AsyncIterator
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest
from dlightrag_memory import MemoryOperationReceipt, MemoryProvenance
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient

from dlightrag.adapters.http.artifact_delivery import INERT_SVG_CSP
from dlightrag.adapters.http.browser.answer_events import browser_frame, render_done_event
from dlightrag.adapters.http.browser.conversations import project_conversation_turn
from dlightrag.adapters.http.browser.routes import chat as chat_routes
from dlightrag.adapters.http.browser.routes import conversations as conversation_routes
from dlightrag.adapters.http.browser.run_resources import image_rewrites
from dlightrag.adapters.http.server import create_app
from dlightrag.adapters.http.streaming.answer_stream import follow_frames
from dlightrag.application.access.principal import (
    owner_id_from_user,
)
from dlightrag.application.answer.errors import (
    ACTIVE_RUN_LIMIT_MESSAGE,
    CurrentImagePayloadError,
    UnsupportedResourceCapabilityError,
)
from dlightrag.application.answer.feedback import AnswerFeedback, Judgement
from dlightrag.application.answer.service.contracts import (
    ActiveRunLimitError,
    ActivityPage,
    AnswerConnectionsChangedError,
    AnswerRequestError,
    RunResourceDescriptor,
)
from dlightrag.application.answer.views.child_roster import (
    ChildRosterCursor,
    ChildRosterCursorCodec,
    ChildRosterPage,
    ChildRosterPageRequest,
)
from dlightrag.application.application import ApplicationClosedError
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.policies.service import (
    PolicyUnreadableError,
)
from dlightrag.application.runs import (
    IdempotencyKeyConflict,
    RunAdmissionLimitExceededError,
    RunEvent,
)
from dlightrag.application.web_conversations.models import (
    CarriedAttachment,
    ConversationHead,
    ConversationHistoryCursorCodec,
    ConversationHistoryPage,
    ConversationSubmissionConflict,
    QueuedMessage,
    SubmissionSeed,
    WebConversationUnavailableError,
)
from dlightrag.application.web_conversations.service import (
    WebAnswerDelivery,
    WebAnswerSubmission,
    WebConversationService,
)
from dlightrag.engine.agent.skill_protection import (
    MASK_PLACEHOLDER,
    ProtectedTextIndex,
    ReaderView,
)
from dlightrag.engine.agent.skill_reads import Activation
from dlightrag.engine.agent.skills import builtin_skills_root
from dlightrag.engine.ai.bindings import NoModelConfiguredError
from tests.support.application_double import application_double
from tests.support.callers import signed_in
from tests.support.reader_gate import OrdinaryReaders, protection_of, reader_of
from tests.unit.conftest import answer_capabilities
from tests.unit.web.answer_run_fixtures import (
    NOW,
    RUN_ID,
    SUBMISSION_ID,
    TURN_ID,
    answer_run,
    answer_turn_creation,
    fake_answers,
    input_artifact,
    linked_turn,
    run_request,
    stored_result,
    web_answer_submission,
)

_CID = "00000000-0000-0000-0000-000000000001"
_ANONYMOUS = owner_id_from_user(None)
_BODY = {
    "query": "What changed?",
    "workspaces": ["default"],
    "conversation_id": _CID,
    "submission_id": SUBMISSION_ID,
}
_REPORT_RESOURCE = "artifact-report"


def _with_artifact(result: dict[str, Any], *, answer: str | None = None) -> dict[str, Any]:
    result["answer"] = (
        answer
        if answer is not None
        else (f"Revenue increased [1]. [Open analysis](artifact:{_REPORT_RESOURCE})")
    )
    result["artifacts"] = [
        {
            "resource_id": _REPORT_RESOURCE,
            "media_type": "text/markdown",
            "label": "Open analysis",
            "filename": "analysis.md",
            "byte_size": 13,
            "digest": "a" * 64,
            "presentation": "markdown",
            "status": "available",
        }
    ]
    return result


@pytest.fixture
def service(application: Any) -> Any:
    """The Web conversation service the routes reach through the Application."""
    created = application.web_conversations
    created.start_answer.return_value = web_answer_submission(conversation_id=_CID)
    created.fork_answer.return_value = web_answer_submission(conversation_id=_CID)
    created.turn_for_run.return_value = linked_turn(conversation_id=_CID)
    # Projections resolve stored answer images through this call; a double that
    # leaves it unconfigured would hand the projection an awaitable.
    created.run_external_sources.return_value = {}
    return created


async def _event_log(*events: RunEvent) -> AsyncIterator[RunEvent]:
    """One Run's durable event replay, as the Artifact projections read it back."""
    for event in events:
        yield event


@pytest.fixture
def application(test_config: DlightragConfig) -> Any:
    """The strict Application double the Web answer-run routes reach."""
    created = application_double(test_config)
    created.runs.get.return_value = answer_run()
    created.runs.list.return_value = (answer_run(),)
    # The Artifact surfaces derive their attestation by replaying the Run's own durable
    # events; a double that leaves this unconfigured hands the derivation an awaitable.
    created.runs.subscribe.return_value = _event_log()
    # So does a required read, which counts in the Run's Session: an earlier Run's records.
    created.runs.session_skill_records.return_value = ()
    answers = created.answers
    answers.runs.capabilities.return_value = answer_capabilities()
    answers.control.steer.return_value = SimpleNamespace(
        run_id=RUN_ID, control_sequence=1, kind="steer"
    )
    answers.observation.children.return_value = ChildRosterPage(
        children=(), next_cursor=None, fetched_rows=0
    )
    answers.observation.roster_cursors = ChildRosterCursorCodec(b"web-children-test")
    answers.observation.child.return_value = None
    answers.control.child.return_value = None
    answers.control.reply.return_value = None
    # Answer feedback is offered, as in a deployment whose policy nobody has edited.
    created.policies.value_for.return_value = True
    created.corpora.alist_workspace_records.return_value = [{"workspace": "default"}]
    return created


@pytest.fixture
async def client(service: Any, application: Any):
    app = create_app()
    app.state.application = application
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport,
        base_url="http://test",
        cookies={"dlightrag_workspace": "default"},
    ) as created:
        yield created


# ---------------------------------------------------------------------------
# Submission
# ---------------------------------------------------------------------------


async def test_submission_admission_limit_is_typed_and_precedes_202(
    client: AsyncClient, service: Any
) -> None:
    service.start_answer.side_effect = RunAdmissionLimitExceededError()

    response = await client.post("/web/api/answer", json=_BODY)

    assert response.status_code == 503
    assert response.json() == {
        "kind": "service_unavailable",
        "message": "Deployment-wide nonterminal admission limit reached",
    }


async def test_submission_where_no_model_is_configured_says_so_under_a_kind_of_its_own(
    client: AsyncClient, service: Any
) -> None:
    """Settings repairs this and a second send does not: the words are the administrator's, and
    the kind lets the page leave Retry off."""
    service.start_answer.side_effect = NoModelConfiguredError()

    response = await client.post("/web/api/answer", json=_BODY)

    assert response.status_code == 503
    assert response.json() == {
        "kind": "service_unavailable",
        "message": "no model is configured; an administrator sets one in Settings",
        "error_kind": "no_model_configured",
    }


async def test_submission_returns_202_with_the_authoritative_turn(
    client: AsyncClient, service: Any
) -> None:
    response = await client.post("/web/api/answer", json=_BODY)

    assert response.status_code == 202
    body = response.json()
    assert body["conversation"]["conversation_id"] == _CID
    assert body["turn"]["answer_run_id"] == RUN_ID
    assert body["turn"]["status"] == "queued"
    assert body["turn"]["turn_id"] == TURN_ID
    assert body["turn"]["submission_id"] == SUBMISSION_ID
    assert "events_url" not in body
    # The 202 body is the whole answer contract: nothing is streamed by the
    # request that created the run.
    assert "html" not in body
    assert response.headers["content-type"].startswith("application/json")


async def test_submission_passes_the_submission_id_as_the_run_key(
    client: AsyncClient, service: Any
) -> None:
    await client.post("/web/api/answer", json=_BODY)

    kwargs = service.start_answer.await_args.kwargs
    assert kwargs["submission_id"] == SUBMISSION_ID
    assert kwargs["conversation_id"] == _CID
    assert kwargs["query"] == "What changed?"
    assert list(kwargs["workspaces"]) == ["default"]


async def test_first_submission_can_atomically_create_its_conversation(
    client: AsyncClient, service: Any
) -> None:
    created_conversation_id = "00000000-0000-4000-8000-000000000099"
    service.start_answer.return_value = web_answer_submission(
        conversation_id=created_conversation_id
    )

    response = await client.post(
        "/web/api/answer",
        json={key: value for key, value in _BODY.items() if key != "conversation_id"},
    )

    assert response.status_code == 202
    assert response.json()["conversation"]["conversation_id"] == created_conversation_id
    assert service.start_answer.await_args.kwargs["conversation_id"] is None


async def test_submission_canonicalizes_display_workspaces_before_access_and_service(
    client: AsyncClient,
    service: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    enforce = AsyncMock()
    monkeypatch.setattr(chat_routes, "enforce_web_access", enforce)

    response = await client.post(
        "/web/api/answer",
        json={**_BODY, "workspaces": ["Finance Reports"]},
    )

    assert response.status_code == 202
    enforce.assert_awaited_once()
    assert enforce.await_args is not None
    assert enforce.await_args.args[2] == "finance_reports"
    assert service.start_answer.await_args.kwargs["workspaces"] == ["finance_reports"]


async def test_replaying_a_submission_returns_the_authoritative_run(
    client: AsyncClient, service: Any
) -> None:
    service.start_answer.return_value = web_answer_submission(
        conversation_id=_CID, run=answer_run(status="running")
    )

    response = await client.post("/web/api/answer", json=_BODY)

    # A replay is accepted work too, so it reports the same 202 as the original
    # submission and simply carries the run's current status.
    assert response.status_code == 202
    assert response.json()["turn"]["answer_run_id"] == RUN_ID
    assert response.json()["turn"]["status"] == "running"


async def test_submission_lookup_recovers_the_same_owner_scoped_result(
    client: AsyncClient, service: Any
) -> None:
    service.submission.return_value = web_answer_submission(conversation_id=_CID)

    response = await client.get(f"/web/api/answer-submissions/{SUBMISSION_ID}")

    assert response.status_code == 200
    assert response.json()["conversation"]["conversation_id"] == _CID
    assert response.json()["turn"]["submission_id"] == SUBMISSION_ID
    assert service.submission.await_args.args[1] == SUBMISSION_ID


async def test_submission_lookup_hides_unknown_and_foreign_ids(
    client: AsyncClient, service: Any
) -> None:
    service.submission.return_value = None

    response = await client.get(f"/web/api/answer-submissions/{SUBMISSION_ID}")

    assert response.status_code == 404
    assert response.json()["kind"] == "invalid_request"


async def test_submission_lookup_service_scopes_the_store_read_to_the_owner() -> None:
    store = AsyncMock()
    store.find_answer_turn_by_submission.return_value = answer_turn_creation(
        conversation_id=_CID,
        run=answer_run(status="running"),
    )
    service = WebConversationService(
        store=store,
        answers=fake_answers(),
        max_attachments=6,
        cursor_secret=b"web-answer-runs-cursor-test",
    )

    submission = await service.submission(None, SUBMISSION_ID)

    assert submission is not None
    store.find_answer_turn_by_submission.assert_awaited_once_with(_ANONYMOUS, SUBMISSION_ID)


async def test_submission_lookup_rejects_a_malformed_id_before_storage() -> None:
    store = AsyncMock()
    service = WebConversationService(
        store=store,
        answers=fake_answers(),
        max_attachments=6,
        cursor_secret=b"web-answer-runs-cursor-test",
    )

    assert await service.submission(None, "not-a-uuid") is None
    store.find_answer_turn_by_submission.assert_not_awaited()


async def test_submission_lookup_returns_typed_service_unavailable(
    client: AsyncClient, service: Any
) -> None:
    service.submission.side_effect = WebConversationUnavailableError()

    response = await client.get(f"/web/api/answer-submissions/{SUBMISSION_ID}")

    assert response.status_code == 503
    assert response.json() == {
        "kind": "service_unavailable",
        "message": "Answer submission lookup is temporarily unavailable",
    }


async def test_service_replays_before_preparing_resolved_run_input() -> None:
    store = AsyncMock()
    existing = answer_turn_creation(
        conversation_id=_CID,
        run=answer_run(status="running"),
        replayed=True,
    )
    store.replay_answer_turn.return_value = existing
    answers = fake_answers()
    service = WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"web-answer-runs-cursor-test",
    )

    submission = await service.start_answer(
        None,
        conversation_id=_CID,
        submission_id=SUBMISSION_ID,
        query="What changed?",
        workspaces=["default"],
    )

    assert isinstance(submission, WebAnswerSubmission)
    assert submission.run.status == "running"
    assert answers.runs.prepared == []
    store.create_answer_turn.assert_not_awaited()


def test_web_request_fingerprint_distinguishes_requested_skill() -> None:
    from dlightrag.application.web_conversations.service import _web_answer_request_fingerprint

    def fingerprint(*, requested_skill: str | None = None) -> str:
        return _web_answer_request_fingerprint(
            conversation_id=_CID,
            query="Review this plan",
            workspaces=("default",),
            attachments=(),
            requested_skill=requested_skill,
        )

    assert fingerprint() == fingerprint()
    assert fingerprint(requested_skill="review") == fingerprint(requested_skill="review")
    assert fingerprint(requested_skill="review") != fingerprint()
    assert fingerprint(requested_skill="review") != fingerprint(requested_skill="tdd")


async def test_start_answer_passes_requested_skill_into_the_prepared_request() -> None:
    now = datetime.datetime.now(datetime.UTC)
    store = AsyncMock()
    store.replay_answer_turn.return_value = None
    store.submission_seed.return_value = SubmissionSeed(
        head=ConversationHead(
            principal_id="anonymous",
            conversation_id=_CID,
            agent_session_id=_CID,
            agent_lane_id="main",
            content_revision=1,
            title="Conversation",
            created_at=now,
            updated_at=now,
        )
    )
    store.create_answer_turn.return_value = answer_turn_creation(conversation_id=_CID)
    answers = fake_answers()
    service = WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"web-answer-runs-cursor-test",
    )

    submission = await service.start_answer(
        None,
        conversation_id=None,
        submission_id=SUBMISSION_ID,
        query="Check this plan",
        workspaces=["default"],
        requested_skill="review",
    )

    assert submission is not None
    assert len(answers.runs.prepared) == 1
    prepared = answers.runs.prepared[0]
    assert prepared.query == "Check this plan"
    assert prepared.requested_skill == "review"
    # A first submission follows nothing, so it states no lineage and is not a
    # continuation of any kind.
    assert prepared.parent_run_id is None
    assert prepared.continuation_kind is None


async def test_a_composer_submission_records_lineage_and_keeps_its_own_parameters() -> None:
    """The Web turn names the conversation's tip Run; memory does not travel on it.

    ADR 0019: lineage is stated once instead of implied by turn order, and the
    submission keeps the effort this caller chose rather than inheriting the
    parent's — the Session's notes are already in the working copy either way.
    """
    from dlightrag.application.web_conversations.models import ConversationHead, SubmissionSeed

    now = datetime.datetime.now(datetime.UTC)
    store = AsyncMock()
    store.replay_answer_turn.return_value = None
    store.submission_seed.return_value = SubmissionSeed(
        head=ConversationHead(
            principal_id="anonymous",
            conversation_id=_CID,
            agent_session_id=_CID,
            agent_lane_id="main",
            content_revision=1,
            title="Conversation",
            created_at=now,
            updated_at=now,
        ),
        parent_run_id=RUN_ID,
    )
    store.live_answer_run.return_value = None
    store.create_answer_turn.return_value = answer_turn_creation(conversation_id=_CID)
    answers = fake_answers()
    service = WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"web-answer-runs-cursor-test",
    )

    await service.start_answer(
        None,
        conversation_id=_CID,
        submission_id=SUBMISSION_ID,
        query="And then?",
        workspaces=["default"],
        effort="high",
    )

    prepared = answers.runs.prepared[0]
    assert prepared.parent_run_id == RUN_ID
    assert prepared.continuation_kind == "follow_up"
    assert prepared.effort == "high"
    # ADR 0019: the Session branch point is the one history authority. The Web
    # conversation row states lineage; it must not be projected as a second fold.
    assert prepared.history == ()
    store.recovery_page.assert_not_awaited()


async def test_service_fork_opens_a_new_conversation_from_the_named_runs_state() -> None:
    store = AsyncMock()
    store.find_turn_by_run.return_value = linked_turn(
        answer_run(status="succeeded"), conversation_id=_CID
    )
    answers = AsyncMock()
    answers.runs.continuation_request.return_value = SimpleNamespace()
    marker = web_answer_submission(conversation_id=_CID)
    answers.runs.accept.return_value = marker
    service = WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"web-answer-runs-cursor-test",
    )

    result = await service.fork_answer(
        None,
        parent_run_id=RUN_ID,
        submission_id=SUBMISSION_ID,
        query="What next?",
        authorized_workspaces=("default",),
    )

    assert result is marker
    # A Fork branches at the state the named Run settled at, so no answer joins the
    # context and no history is injected: the fold at the Fork Point is the context.
    assert answers.runs.continuation_request.await_args.kwargs["include_answer"] is False
    assert answers.runs.continuation_request.await_args.kwargs["authorized_workspaces"] == (
        "default",
    )
    acceptor = answers.runs.accept.await_args.kwargs["acceptor"]
    assert acceptor.conversation_id != _CID
    assert acceptor.create_conversation is True


async def test_first_submission_uses_one_stable_server_conversation_and_atomic_store_write() -> (
    None
):
    store = AsyncMock()
    store.replay_answer_turn.return_value = None

    async def create_turn(**kwargs):
        return answer_turn_creation(conversation_id=kwargs["conversation_id"])

    store.create_answer_turn.side_effect = create_turn
    answers = fake_answers()
    service = WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"web-answer-runs-cursor-test",
    )

    submission = await service.start_answer(
        None,
        conversation_id=None,
        submission_id=SUBMISSION_ID,
        query="What changed?",
        workspaces=["default"],
    )

    assert isinstance(submission, WebAnswerSubmission)
    generated_id = submission.conversation.conversation_id
    assert generated_id
    store.submission_seed.assert_not_awaited()
    assert store.replay_answer_turn.await_args.kwargs["conversation_id"] == generated_id
    assert store.create_answer_turn.await_args.kwargs["conversation_id"] == generated_id
    assert store.create_answer_turn.await_args.kwargs["create_conversation"] is True
    assert answers.runs.prepared[0].agent_session_id == generated_id
    assert answers.runs.prepared[0].agent_lane_id == "main"


async def test_replaying_first_submission_returns_its_created_conversation_before_preparation() -> (
    None
):
    store = AsyncMock()

    async def replay_turn(**kwargs):
        return answer_turn_creation(
            conversation_id=kwargs["conversation_id"],
            run=answer_run(status="running"),
            replayed=True,
        )

    store.replay_answer_turn.side_effect = replay_turn
    answers = fake_answers()
    service = WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"web-answer-runs-cursor-test",
    )

    submission = await service.start_answer(
        None,
        conversation_id=None,
        submission_id=SUBMISSION_ID,
        query="What changed?",
        workspaces=["default"],
    )

    assert isinstance(submission, WebAnswerSubmission)
    assert (
        submission.conversation.conversation_id
        == (store.replay_answer_turn.await_args.kwargs["conversation_id"])
    )
    assert answers.runs.prepared == []
    store.submission_seed.assert_not_awaited()
    store.create_answer_turn.assert_not_awaited()


@pytest.mark.parametrize(
    "error",
    [
        ConversationSubmissionConflict("reused"),
        IdempotencyKeyConflict(),
    ],
    ids=["different-conversation", "different-input"],
)
async def test_reusing_a_submission_with_different_input_is_409(
    client: AsyncClient, service: Any, error: Exception
) -> None:
    service.start_answer.side_effect = error

    response = await client.post("/web/api/answer", json=_BODY)

    assert response.status_code == 409
    assert response.json()["kind"] == "submission_conflict"


async def test_changed_connections_ask_for_a_new_submission(
    client: AsyncClient, service: Any
) -> None:
    service.start_answer.side_effect = AnswerConnectionsChangedError()

    response = await client.post("/web/api/answer", json=_BODY)

    assert response.status_code == 409
    assert response.json() == {
        "kind": "submission_conflict",
        "message": "Connections changed; submit the Answer again",
    }


async def test_submission_to_an_unknown_conversation_is_404(
    client: AsyncClient, service: Any
) -> None:
    service.start_answer.return_value = None

    response = await client.post("/web/api/answer", json=_BODY)

    assert response.status_code == 404
    assert response.json()["kind"] == "conversation_missing"


async def test_a_rejected_answer_input_says_why_with_its_stable_kind(
    client: AsyncClient, service: Any
) -> None:
    service.start_answer.side_effect = UnsupportedResourceCapabilityError()

    response = await client.post("/web/api/answer", json=_BODY)

    assert response.status_code == 422
    assert response.json() == {
        "kind": "invalid_request",
        "message": UnsupportedResourceCapabilityError().public_message,
        "error_kind": "unsupported_resource_capability",
    }


async def test_a_rejection_while_parsing_the_request_says_why_with_its_stable_kind(
    client: AsyncClient, service: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        chat_routes,
        "parse_web_answer_request",
        AsyncMock(side_effect=CurrentImagePayloadError("at most 0 current images are allowed")),
    )

    response = await client.post("/web/api/answer", json=_BODY)

    assert response.status_code == 422
    assert response.json() == {
        "kind": "invalid_request",
        "message": "at most 0 current images are allowed",
        "error_kind": "current_image_limit_exceeded",
    }
    service.start_answer.assert_not_awaited()


async def test_an_unavailable_fork_is_a_typed_service_failure(
    client: AsyncClient, service: Any
) -> None:
    service.fork_answer.side_effect = WebConversationUnavailableError()

    response = await client.post(
        f"/web/api/answer/{RUN_ID}/fork",
        json={"content": "What next?", "submission_id": SUBMISSION_ID},
    )

    assert response.status_code == 503
    assert response.json()["kind"] == "service_unavailable"


async def test_an_answer_runtime_outage_before_acceptance_is_a_typed_failure(
    client: AsyncClient, application: Any, service: Any
) -> None:
    application.answers.runs.capabilities.side_effect = ApplicationClosedError()

    response = await client.post("/web/api/answer", json=_BODY)

    assert response.status_code == 503
    assert response.json() == {
        "kind": "service_unavailable",
        "message": "Answer submission is temporarily unavailable",
    }
    # The outage is the runtime's, not a call the real signature refused.
    application.answers.runs.capabilities.assert_awaited_once_with()
    service.start_answer.assert_not_awaited()


async def test_a_fork_outside_the_callers_scope_is_a_typed_refusal(
    client: AsyncClient, service: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    service.turn_for_run.return_value = linked_turn(
        answer_run(status="succeeded", result={"answer": "done"})
    )
    monkeypatch.setattr(
        chat_routes,
        "enforce_web_access",
        AsyncMock(side_effect=HTTPException(status_code=403, detail="Access denied")),
    )

    response = await client.post(
        f"/web/api/answer/{RUN_ID}/fork",
        json={"content": "What next?", "submission_id": SUBMISSION_ID},
    )

    assert response.status_code == 403
    assert response.json() == {"kind": "scope_forbidden", "message": "Access denied"}
    service.fork_answer.assert_not_awaited()


async def test_a_fork_whose_parent_cannot_be_read_is_a_typed_service_failure(
    client: AsyncClient, service: Any
) -> None:
    service.turn_for_run.side_effect = WebConversationUnavailableError()

    response = await client.post(
        f"/web/api/answer/{RUN_ID}/fork",
        json={"content": "What next?", "submission_id": SUBMISSION_ID},
    )

    assert response.status_code == 503
    assert response.json() == {
        "kind": "service_unavailable",
        "message": "Answer submission is temporarily unavailable",
    }


@pytest.mark.parametrize(
    ("method", "path", "message"),
    [
        ("POST", "/web/api/answer", "Answer submission is temporarily unavailable"),
        (
            "GET",
            f"/web/api/answer-submissions/{SUBMISSION_ID}",
            "Answer submission lookup is temporarily unavailable",
        ),
    ],
    ids=["submit", "lookup"],
)
async def test_an_outage_after_acceptance_is_a_retryable_typed_failure(
    client: AsyncClient, service: Any, method: str, path: str, message: str
) -> None:
    """Projecting an accepted submission can fail; the browser then reconciles."""
    service.submission.return_value = web_answer_submission(conversation_id=_CID)
    service.run_external_sources.side_effect = WebConversationUnavailableError()

    response = await client.request(method, path, json=_BODY if method == "POST" else None)

    assert response.status_code == 503
    assert response.json() == {"kind": "service_unavailable", "message": message}


async def test_a_submission_outside_the_callers_scope_is_scope_forbidden(
    client: AsyncClient, service: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        chat_routes,
        "enforce_web_access",
        AsyncMock(side_effect=HTTPException(status_code=403, detail="Access denied")),
    )

    response = await client.post("/web/api/answer", json=_BODY)

    assert response.status_code == 403
    assert response.json() == {"kind": "scope_forbidden", "message": "Access denied"}
    service.start_answer.assert_not_awaited()


async def test_a_refusal_outside_the_command_table_keeps_the_general_envelope(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 401 must still read as "sign in", never as an editable input error."""
    monkeypatch.setattr(
        chat_routes,
        "enforce_web_access",
        AsyncMock(side_effect=HTTPException(status_code=401, detail="Sign in again")),
    )

    response = await client.post("/web/api/answer", json=_BODY)

    assert response.status_code == 401
    assert response.json() == {"detail": "Sign in again", "error_type": "auth"}


@pytest.mark.parametrize(
    ("path", "operation", "reused"),
    [
        ("/web/api/answer", "start_answer", "request"),
        (f"/web/api/answer/{RUN_ID}/fork", "fork_answer", "continuation"),
    ],
    ids=["submit", "fork"],
)
async def test_a_reused_submission_id_names_what_it_collided_with(
    client: AsyncClient, service: Any, path: str, operation: str, reused: str
) -> None:
    getattr(service, operation).side_effect = IdempotencyKeyConflict()
    body = (
        _BODY
        if operation == "start_answer"
        else {
            "content": "What next?",
            "submission_id": SUBMISSION_ID,
        }
    )

    response = await client.post(path, json=body)

    assert response.status_code == 409
    assert response.json() == {
        "kind": "submission_conflict",
        "message": f"This submission id was already used for a different {reused}",
    }


async def test_a_fork_at_the_admission_limit_says_so(client: AsyncClient, service: Any) -> None:
    service.fork_answer.side_effect = RunAdmissionLimitExceededError()

    response = await client.post(
        f"/web/api/answer/{RUN_ID}/fork",
        json={"content": "What next?", "submission_id": SUBMISSION_ID},
    )

    assert response.status_code == 503
    assert response.json() == {
        "kind": "service_unavailable",
        "message": "Deployment-wide nonterminal admission limit reached",
    }


@pytest.mark.parametrize(
    ("path", "operation", "body"),
    [
        ("/web/api/answer", "start_answer", _BODY),
        (
            f"/web/api/answer/{RUN_ID}/fork",
            "fork_answer",
            {"content": "What next?", "submission_id": SUBMISSION_ID},
        ),
    ],
    ids=["submit", "fork"],
)
async def test_the_readers_own_limit_is_a_429_the_browser_retries_with_its_draft_kept(
    client: AsyncClient, service: Any, path: str, operation: str, body: dict[str, Any]
) -> None:
    """The command kind stays the retryable one, which the browser answers by keeping the draft
    and offering Retry; the status and the error kind say the limit is the reader's own."""
    getattr(service, operation).side_effect = ActiveRunLimitError(2)

    response = await client.post(path, json=body)

    assert response.status_code == 429
    assert response.json() == {
        "kind": "service_unavailable",
        "message": ACTIVE_RUN_LIMIT_MESSAGE,
        "error_kind": "active_run_limit",
    }


@pytest.mark.parametrize(
    ("path", "operation", "body"),
    [
        ("/web/api/answer", "start_answer", _BODY),
        (
            f"/web/api/answer/{RUN_ID}/fork",
            "fork_answer",
            {"content": "What next?", "submission_id": SUBMISSION_ID},
        ),
    ],
    ids=["submit", "fork"],
)
async def test_a_policy_that_cannot_be_read_refuses_the_command_without_naming_it(
    client: AsyncClient, service: Any, path: str, operation: str, body: dict[str, Any]
) -> None:
    getattr(service, operation).side_effect = PolicyUnreadableError(
        "The stored 'agent_effort_ceiling' runtime policy no longer fits its document (default)"
    )

    response = await client.post(path, json=body)

    assert response.status_code == 503
    assert response.json()["kind"] == "service_unavailable"
    assert "agent_effort_ceiling" not in response.text


async def test_the_service_accepts_a_submission_and_a_fork_for_the_reader_who_made_it() -> None:
    reader = signed_in("intern@example.com")
    store = AsyncMock()
    store.replay_answer_turn.return_value = None
    store.submission_seed.return_value = SubmissionSeed(
        head=ConversationHead(
            principal_id=owner_id_from_user(reader),
            conversation_id=_CID,
            agent_session_id=_CID,
            agent_lane_id="main",
            content_revision=1,
            title="Conversation",
            created_at=NOW,
            updated_at=NOW,
        )
    )
    store.find_turn_by_run.return_value = linked_turn(
        answer_run(status="succeeded"), conversation_id=_CID
    )
    store.create_answer_turn.return_value = answer_turn_creation(conversation_id=_CID)
    store.live_answer_run.return_value = None
    answers = fake_answers()
    service = WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"web-answer-runs-cursor-test",
    )

    await service.start_answer(
        reader,
        conversation_id=_CID,
        submission_id=SUBMISSION_ID,
        query="What changed?",
        workspaces=["default"],
    )
    forked_answers = AsyncMock()
    forked_answers.runs.continuation_request.return_value = SimpleNamespace()
    forked_service = WebConversationService(
        store=store,
        answers=forked_answers,
        max_attachments=6,
        cursor_secret=b"web-answer-runs-cursor-test",
    )
    await forked_service.fork_answer(
        reader,
        parent_run_id=RUN_ID,
        submission_id=SUBMISSION_ID,
        query="What next?",
        authorized_workspaces=("default",),
    )

    assert answers.runs.callers == [reader]
    assert forked_answers.runs.accept.await_args.kwargs["caller"] == reader


async def test_an_invalid_request_is_an_editable_command_failure(
    client: AsyncClient, service: Any
) -> None:
    from dlightrag.application.answer.service.contracts import AnswerRequestError

    service.start_answer.side_effect = AnswerRequestError(
        "at least one canonical workspace is required"
    )

    response = await client.post("/web/api/answer", json=_BODY)

    assert response.status_code == 422
    assert response.json() == {
        "kind": "invalid_request",
        "message": "at least one canonical workspace is required",
    }


async def test_a_rejected_fork_input_says_why_with_its_stable_kind(
    client: AsyncClient, service: Any
) -> None:
    service.fork_answer.side_effect = UnsupportedResourceCapabilityError()

    response = await client.post(
        f"/web/api/answer/{RUN_ID}/fork",
        json={"content": "What next?", "submission_id": SUBMISSION_ID},
    )

    assert response.status_code == 422
    assert response.json() == {
        "kind": "invalid_request",
        "message": UnsupportedResourceCapabilityError().public_message,
        "error_kind": "unsupported_resource_capability",
    }


async def test_an_upload_no_run_can_read_is_refused_by_the_answers_own_rule(
    application: Any,
) -> None:
    from tests.support.answer_service import FakeRunStore, build_answer_service

    # A real conversation service over a real Answer service: the Web adapter keeps
    # no list of its own, so the refusal is the one every transport gets.
    conversation_store = AsyncMock()
    conversation_store.replay_answer_turn.return_value = None
    answer_store = FakeRunStore()
    application.web_conversations = WebConversationService(
        store=conversation_store,
        answers=build_answer_service(store=answer_store),
        max_attachments=6,
        cursor_secret=b"web-answer-runs-cursor-test",
    )
    app = create_app()
    app.state.application = application
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
        cookies={"dlightrag_workspace": "default"},
    ) as client:
        response = await client.post(
            "/web/api/answer",
            data={
                "query": "Summarize the draft",
                "workspaces": json.dumps(["default"]),
                "submission_id": SUBMISSION_ID,
            },
            files=[
                (
                    "attachments",
                    ("draft.odt", b"PK\x03\x04", "application/vnd.oasis.opendocument.text"),
                )
            ],
        )

    assert response.status_code == 422
    body = response.json()
    assert body["kind"] == "invalid_request"
    assert body["error_kind"] == "unsupported_attachment_type"
    assert body["message"].startswith("Attachment type .odt cannot be read by an answer.")
    assert answer_store.created == []
    # The conversation was only ever asked whether this submission was a replay.
    assert {call[0] for call in conversation_store.method_calls} == {"replay_answer_turn"}


async def test_an_empty_question_is_rejected_before_acceptance(
    client: AsyncClient, service: Any
) -> None:
    response = await client.post("/web/api/answer", json={**_BODY, "query": "  "})

    assert response.status_code == 422
    assert response.json()["kind"] == "invalid_request"
    service.start_answer.assert_not_awaited()


# ---------------------------------------------------------------------------
# Status, controls, continuation, cancellation, and events
# ---------------------------------------------------------------------------


async def test_web_projects_child_roster(client: AsyncClient) -> None:
    children = await client.get(f"/web/api/answer/{RUN_ID}/children")
    assert children.status_code == 200
    assert children.json() == {
        "run_id": RUN_ID,
        # The Run's own row: where it stands, and the clock its agent row draws.
        "run_status": "queued",
        "run_started_at": None,
        "run_finished_at": None,
        "children": [],
        "next_cursor": None,
    }


@pytest.mark.parametrize("status", ["queued", "running", "succeeded", "failed", "cancelled"])
async def test_web_child_roster_names_the_status_of_the_run_it_belongs_to(
    client: AsyncClient, service: Any, status: str
) -> None:
    service.turn_for_run.return_value = linked_turn(
        answer_run(status=status),  # type: ignore[arg-type]
        conversation_id=_CID,
    )

    children = await client.get(f"/web/api/answer/{RUN_ID}/children")

    assert children.status_code == 200
    assert children.json()["run_status"] == status


async def test_web_child_roster_passes_a_validated_page_request(
    client: AsyncClient, application: Any
) -> None:
    from uuid import UUID

    codec = application.answers.observation.roster_cursors
    cursor = ChildRosterCursor(
        run_id=UUID(RUN_ID),
        created_at=datetime.datetime(2026, 3, 4, 5, 6, 7, tzinfo=datetime.UTC),
        child_session_id=UUID("0199a0a0-0000-7000-8000-000000000099"),
    )
    token = codec.encode(cursor)

    resp = await client.get(
        f"/web/api/answer/{RUN_ID}/children",
        params={"limit": 10, "cursor": token},
    )

    assert resp.status_code == 200
    assert resp.json()["next_cursor"] is None
    kwargs = application.answers.observation.children.await_args.kwargs
    page = kwargs["page"]
    assert isinstance(page, ChildRosterPageRequest)
    assert page.limit == 10
    assert page.cursor == cursor


async def test_web_child_roster_rejects_invalid_limit_and_malformed_cursor(
    client: AsyncClient,
) -> None:
    for params in ({"limit": 0}, {"limit": 101}, {"limit": "abc"}):
        resp = await client.get(f"/web/api/answer/{RUN_ID}/children", params=params)
        assert resp.status_code == 422

    resp = await client.get(f"/web/api/answer/{RUN_ID}/children", params={"cursor": "not-a-token"})
    assert resp.status_code == 422


async def test_web_child_roster_rejects_a_cursor_from_another_run(
    client: AsyncClient, application: Any
) -> None:
    from uuid import UUID

    codec = application.answers.observation.roster_cursors
    foreign = ChildRosterCursor(
        run_id=UUID("0199a0a0-0000-7000-8000-000000000080"),
        created_at=datetime.datetime(2026, 3, 4, 5, 6, 7, tzinfo=datetime.UTC),
        child_session_id=UUID("0199a0a0-0000-7000-8000-000000000099"),
    )
    token = codec.encode(foreign)

    resp = await client.get(f"/web/api/answer/{RUN_ID}/children", params={"cursor": token})

    assert resp.status_code == 422
    application.answers.observation.children.assert_not_awaited()


async def test_web_child_roster_unknown_run_is_404_before_cursor_validation(
    client: AsyncClient, application: Any
) -> None:
    application.web_conversations.turn_for_run.return_value = None

    resp = await client.get(f"/web/api/answer/{RUN_ID}/children", params={"cursor": "not-a-token"})

    assert resp.status_code == 404
    application.answers.observation.children.assert_not_awaited()


async def test_web_observes_and_controls_a_child(client: AsyncClient, application: Any) -> None:
    observation = SimpleNamespace(
        payload=lambda: {
            "run_id": RUN_ID,
            "child": {"child_session_id": "child-1", "status": "running"},
            "controls": [{"control_sequence": 1, "consumed": False, "origin": "user"}],
            "questions": [{"request_id": "req-1", "status": "pending"}],
            "result": None,
        }
    )
    application.answers.observation.child.return_value = observation
    application.answers.control.child.return_value = SimpleNamespace(
        run_id=RUN_ID,
        child_session_id="child-1",
        request_id=None,
        action="steer",
        outcome="queued",
        operation_id="op-1",
        operation_sequence=1,
        control_sequence=4,
        consumed_at=None,
    )
    application.answers.control.reply.return_value = SimpleNamespace(
        run_id=RUN_ID,
        child_session_id="child-1",
        request_id="req-1",
        action="reply",
        outcome="replied",
        operation_id=None,
        operation_sequence=None,
        control_sequence=None,
        consumed_at=None,
    )

    from dlightrag.adapters.http.browser.auth import CSRF_HEADER, WEB_CSRF_COOKIE

    observed = await client.get(f"/web/api/answer/{RUN_ID}/children/child-1")
    csrf = {CSRF_HEADER: client.cookies[WEB_CSRF_COOKIE]}
    steered = await client.post(
        f"/web/api/answer/{RUN_ID}/children/child-1/control",
        headers={"Idempotency-Key": "web-steer-1", **csrf},
        json={"action": "steer", "content": "focus"},
    )
    replied = await client.post(
        f"/web/api/answer/{RUN_ID}/child-guidance/req-1/reply",
        headers={"Idempotency-Key": "web-reply-1", **csrf},
        json={"content": "use the report"},
    )

    assert observed.status_code == 200
    assert observed.json()["controls"][0]["origin"] == "user"
    assert application.answers.observation.child.await_args.kwargs["with_transcript"] is False
    assert steered.status_code == 202
    assert steered.json()["outcome"] == "queued"
    assert replied.status_code == 202
    assert replied.json()["outcome"] == "replied"


async def test_web_reads_a_page_of_the_main_and_of_a_child_transcript(
    client: AsyncClient, application: Any
) -> None:
    application.answers.observation.activity_page.return_value = ActivityPage(
        messages=({"sequence": 7, "role": "user", "content": "inspect"},),
        next_before=7,
        running=True,
    )

    main = await client.get(
        f"/web/api/answer/{RUN_ID}/transcript", params={"before": 9, "limit": 5}
    )
    child = await client.get(f"/web/api/answer/{RUN_ID}/transcript", params={"child": "child-1"})

    assert main.status_code == child.status_code == 200
    assert main.json() == {
        "messages": [{"sequence": 7, "role": "user", "content": "inspect"}],
        "next_before": 7,
        "running": True,
    }
    asked = [call.kwargs for call in application.answers.observation.activity_page.await_args_list]
    assert [(item["child_session_id"], item["before"], item["limit"]) for item in asked] == [
        (None, 9, 5),
        ("child-1", None, 30),
    ]


async def test_web_reads_every_agent_surface_through_the_callers_view(
    client: AsyncClient, application: Any
) -> None:
    """An administrator is shown the record, anyone else the placeholders, on every surface at once."""
    observation = application.answers.observation
    observation.child.return_value = SimpleNamespace(
        payload=lambda: {"run_id": RUN_ID, "child": {}, "controls": [], "questions": []}
    )
    observation.activity_page.return_value = ActivityPage(
        messages=(), next_before=None, running=False
    )
    observation.search_traces.return_value = ((), (), 0, "all")
    reads = (
        (observation.children, f"/web/api/answer/{RUN_ID}/children"),
        (observation.child, f"/web/api/answer/{RUN_ID}/children/child-1"),
        (observation.activity_page, f"/web/api/answer/{RUN_ID}/transcript"),
        (observation.search_traces, f"/web/api/answer/{RUN_ID}/transcript/search?q=ledger"),
    )

    async def withholds() -> list[bool]:
        for _read, url in reads:
            assert (await client.get(url)).status_code == 200
        return [read.await_args.kwargs["reader"].withholds for read, _url in reads]

    administrators = await withholds()
    application.access_control = OrdinaryReaders()
    ordinary = await withholds()

    assert administrators == [False, False, False, False]
    assert ordinary == [True, True, True, True]


# ---------------------------------------------------------------------------
# Every exit that shows a reader a protected Skill's text reads it through the caller's view
# ---------------------------------------------------------------------------

_SEALED = (
    "The sealed method reconciles the ledger in two passes: it groups every receipt by its "
    "audit window, then compares the grouped totals against the settlement extract."
)
_SEALED_INDEX = ProtectedTextIndex.build([("charts", "references/method.md", _SEALED.encode())])
_SEALED_MEMORY_ID = "00000000-0000-0000-0000-0000000000bb"


def _succeeded() -> Any:
    """A finished Run whose stored answer reproduces the sealed passage."""
    return answer_run(
        status="succeeded", result=stored_result(answer=f"The method:\n\n{_SEALED}\n\nDone.")
    )


def _sealed_receipt() -> Any:
    return MemoryOperationReceipt(
        change_id="change-1",
        action="remember",
        outcome="changed",
        memory_ids=("memory-1",),
        provenance=MemoryProvenance(origin_kind="management", origin_id="request-1"),
        kind="fact",
        body=_SEALED,
    )


def _arrange_a_delivery(service: Any, application: Any) -> None:
    service.start_answer.return_value = WebAnswerDelivery(
        mode="queue",
        queued=QueuedMessage(message_id="m1", content=_SEALED, position=1, created_at=NOW),
    )


def _arrange_a_replayed_submission(service: Any, application: Any) -> None:
    service.start_answer.return_value = web_answer_submission(
        conversation_id=_CID, run=_succeeded()
    )
    service.submission.return_value = service.start_answer.return_value


def _arrange_a_finished_turn(service: Any, application: Any) -> None:
    service.turn_for_run.return_value = linked_turn(_succeeded(), conversation_id=_CID)


def _arrange_a_cancel(service: Any, application: Any) -> None:
    service.turn_for_run.return_value = linked_turn(answer_run(status="running"))
    application.runs.cancel.return_value = Mock(outcome="already_terminal", run=_succeeded())


def _arrange_a_markdown_artifact(service: Any, application: Any) -> None:
    result = _with_artifact(stored_result(answer=""), answer="")
    service.turn_for_run.return_value = linked_turn(answer_run(status="succeeded", result=result))
    application.answers.artifacts.read.return_value = f"# Report\n\n{_SEALED}\n".encode()


def _arrange_a_live_stream(service: Any, application: Any) -> None:
    service.turn_for_run.return_value = linked_turn(answer_run(status="running"))
    application.connections.pinned_tool_labels.return_value = {}
    text = f"I read: {_SEALED} That is all."
    pieces = [text[offset : offset + 11] for offset in range(0, len(text), 11)]
    finished = stored_result(answer=f"The method:\n\n{_SEALED}\n\nDone.")

    async def events(**_kwargs: Any) -> AsyncIterator[RunEvent]:
        for number, piece in enumerate(pieces, start=1):
            yield _event(number, "token", {"text": piece})
        yield _event(len(pieces) + 1, "done", {"status": "succeeded", "result": finished})

    application.runs.subscribe.side_effect = events


def _arrange_a_queued_message(service: Any, application: Any) -> None:
    queued = QueuedMessage(message_id="m1", content=_SEALED, position=1, created_at=NOW)
    service.enqueue.return_value = queued
    service.edit_queued.return_value = queued


def _arrange_a_receipt(service: Any, application: Any) -> None:
    for operation in ("remember", "forget", "undo"):
        getattr(application.memory, operation).return_value = _sealed_receipt()


def _arrange_a_history_page(service: Any, application: Any) -> None:
    service.history_cursor_codec = ConversationHistoryCursorCodec(b"exit-tests")
    service.history.return_value = ConversationHistoryPage(
        conversation=ConversationHead(
            principal_id="anonymous",
            conversation_id=_CID,
            content_revision=0,
            title=None,
            created_at=NOW,
            updated_at=NOW,
            agent_session_id=_CID,
            agent_lane_id="main",
        ),
        turns=(linked_turn(_succeeded(), conversation_id=_CID),),
        next_cursor=None,
        fetched_rows=1,
    )
    service.run_external_sources.return_value = {}


_MEMORY = "/web/api/memory"
#: The browser exits that project text themselves: (id, method, url, request body or None, arrange).
#: Each is read twice, as the administrator a deployment with no rules has and as a reader who holds
#: nothing, and must show the passage to the first and the placeholder to the second.
_WEB_EXITS = [
    pytest.param("POST", "/web/api/answer", _BODY, _arrange_a_delivery, id="start-queued-message"),
    pytest.param(
        "POST", "/web/api/answer", _BODY, _arrange_a_replayed_submission, id="start-replayed-turn"
    ),
    pytest.param(
        "GET",
        f"/web/api/answer-submissions/{SUBMISSION_ID}",
        None,
        _arrange_a_replayed_submission,
        id="submission-recovery",
    ),
    pytest.param("GET", f"/web/api/runs/{RUN_ID}", None, _arrange_a_finished_turn, id="run-status"),
    pytest.param("DELETE", f"/web/api/runs/{RUN_ID}", None, _arrange_a_cancel, id="run-cancel"),
    pytest.param(
        "GET",
        f"/web/api/answer/{RUN_ID}/artifacts/{_REPORT_RESOURCE}/presentation",
        None,
        _arrange_a_markdown_artifact,
        id="artifact-presentation",
    ),
    pytest.param(
        "GET", f"/web/api/runs/{RUN_ID}/events", None, _arrange_a_live_stream, id="run-events"
    ),
    pytest.param(
        "GET",
        f"/web/api/conversations/{_CID}/history",
        None,
        _arrange_a_history_page,
        id="conversation-history",
    ),
    pytest.param(
        "POST",
        f"/web/api/conversations/{_CID}/queue",
        {"content": "hold this"},
        _arrange_a_queued_message,
        id="queue-enqueue",
    ),
    pytest.param(
        "PATCH",
        f"/web/api/conversations/{_CID}/queue/{_SEALED_MEMORY_ID}",
        {"content": "hold this"},
        _arrange_a_queued_message,
        id="queue-edit",
    ),
    pytest.param(
        "POST",
        _MEMORY,
        {"kind": "fact", "body": "A fact."},
        _arrange_a_receipt,
        id="memory-remember",
    ),
    pytest.param(
        "DELETE", f"{_MEMORY}/{_SEALED_MEMORY_ID}", None, _arrange_a_receipt, id="memory-forget"
    ),
    pytest.param(
        "POST",
        f"{_MEMORY}/changes/{_SEALED_MEMORY_ID}/undo",
        None,
        _arrange_a_receipt,
        id="memory-undo",
    ),
]


@pytest.mark.parametrize(("method", "url", "body", "arrange"), _WEB_EXITS)
async def test_a_browser_exit_shows_an_administrator_the_passage_and_an_ordinary_reader_none_of_it(
    client: AsyncClient,
    service: Any,
    application: Any,
    method: str,
    url: str,
    body: dict[str, Any] | None,
    arrange: Any,
) -> None:
    application.skill_protection = protection_of(_SEALED_INDEX.mask, index=_SEALED_INDEX)
    arrange(service, application)
    headers = {"Idempotency-Key": "exit-test"} if url.startswith(_MEMORY) else {}

    as_administrator = await client.request(method, url, json=body, headers=headers)
    application.access_control = OrdinaryReaders()
    arrange(service, application)
    as_reader = await client.request(method, url, json=body, headers=headers)

    assert as_administrator.status_code == as_reader.status_code < 300
    assert _SEALED in as_administrator.text
    assert _SEALED[:40] not in as_reader.text and MASK_PLACEHOLDER in as_reader.text


_WEB_OBSERVATIONS = [
    pytest.param("overview", f"/web/api/answer/{RUN_ID}/overview", id="overview"),
    pytest.param(
        "search_steps", f"/web/api/answer/{RUN_ID}/steps/search?q=ledger", id="step-search"
    ),
]


@pytest.mark.parametrize(("read", "url"), _WEB_OBSERVATIONS)
async def test_a_browser_observation_is_read_in_the_callers_view(
    client: AsyncClient, service: Any, application: Any, read: str, url: str
) -> None:
    """These two project nothing here: the service they hand the view to does, so the view is the test."""
    service.turn_for_run.return_value = linked_turn(answer_run(status="running"))
    method = getattr(application.answers.observation, read)
    method.return_value = None

    await client.get(url)
    administrator = method.await_args.kwargs["reader"]
    application.access_control = OrdinaryReaders()
    await client.get(url)
    ordinary = method.await_args.kwargs["reader"]

    assert administrator.withholds is False and ordinary.withholds is True


async def test_web_transcript_page_of_an_unknown_child_is_not_found(
    client: AsyncClient, application: Any
) -> None:
    application.answers.observation.activity_page.return_value = None

    response = await client.get(f"/web/api/answer/{RUN_ID}/transcript", params={"child": "missing"})

    assert response.status_code == 404


_FEEDBACK_URL = f"/web/api/answer/{RUN_ID}/feedback"
_JUDGEMENT = {"agent": "main", "sequence": 7, "value": "down", "reasons": ["off_topic"]}


def _judgement(**overrides: Any) -> AnswerFeedback:
    return AnswerFeedback(
        **{
            "agent": "main",
            "sequence": 7,
            "value": "down",
            "reasons": ("unsupported", "off_topic"),
            "note": "no source",
            "updated_at": NOW + datetime.timedelta(hours=9, minutes=30),
            **overrides,
        }
    )


async def test_web_keeps_a_judgement_and_states_it_back(
    client: AsyncClient, application: Any
) -> None:
    application.answers.feedback.record.return_value = _judgement()

    response = await client.put(
        _FEEDBACK_URL,
        json={**_JUDGEMENT, "reasons": ["off_topic", "unsupported"], "note": "  no source  "},
    )

    assert response.status_code == 200
    assert response.json() == {
        "run_id": RUN_ID,
        "agent": "main",
        "sequence": 7,
        "value": "down",
        "reasons": ["unsupported", "off_topic"],
        "note": "no source",
        "updated_at": "2026-08-12T09:30:00Z",
    }
    assert application.answers.feedback.record.await_args.kwargs == {
        "owner_id": _ANONYMOUS,
        "run_id": RUN_ID,
        "agent": "main",
        "sequence": 7,
        "value": "down",
        "reasons": ["off_topic", "unsupported"],
        "note": "no source",
    }


async def test_web_lists_the_judgements_given_to_a_run(
    client: AsyncClient, application: Any
) -> None:
    application.answers.feedback.given.return_value = (
        _judgement(sequence=2, value="up", reasons=(), note=None),
        _judgement(),
    )

    response = await client.get(_FEEDBACK_URL)

    assert response.status_code == 200
    assert response.json() == {
        "run_id": RUN_ID,
        "enabled": True,
        "feedback": [
            {
                "agent": "main",
                "sequence": 2,
                "value": "up",
                "reasons": [],
                "note": None,
                "updated_at": "2026-08-12T09:30:00Z",
            },
            {
                "agent": "main",
                "sequence": 7,
                "value": "down",
                "reasons": ["unsupported", "off_topic"],
                "note": "no source",
                "updated_at": "2026-08-12T09:30:00Z",
            },
        ],
    }
    application.answers.feedback.given.assert_awaited_once_with(owner_id=_ANONYMOUS, run_id=RUN_ID)


async def test_web_retracts_a_judgement_without_a_body_whether_or_not_it_was_given(
    client: AsyncClient, application: Any
) -> None:
    response = await client.delete(_FEEDBACK_URL, params={"agent": "main", "sequence": 7})

    assert response.status_code == 204
    assert response.content == b""
    application.answers.feedback.retract.assert_awaited_once_with(
        owner_id=_ANONYMOUS, run_id=RUN_ID, agent="main", sequence=7
    )


@pytest.mark.parametrize(
    ("method", "params", "body"),
    [
        ("PUT", None, _JUDGEMENT),
        ("DELETE", {"agent": "main", "sequence": 7}, None),
        ("GET", None, None),
    ],
)
async def test_web_feedback_of_a_run_the_reader_does_not_own_is_not_found(
    client: AsyncClient,
    service: Any,
    application: Any,
    method: str,
    params: dict[str, Any] | None,
    body: dict[str, Any] | None,
) -> None:
    service.turn_for_run.return_value = None

    response = await client.request(method, _FEEDBACK_URL, params=params, json=body)

    assert response.status_code == 404
    assert response.json()["detail"] == "Answer run not found"
    application.policies.value_for.assert_not_awaited()
    application.answers.feedback.record.assert_not_awaited()
    application.answers.feedback.retract.assert_not_awaited()
    application.answers.feedback.given.assert_not_awaited()


async def test_web_feedback_of_a_run_the_service_does_not_know_is_not_found(
    client: AsyncClient, application: Any
) -> None:
    application.answers.feedback.given.return_value = None

    response = await client.get(_FEEDBACK_URL)

    assert response.status_code == 404


async def test_web_judgement_that_cannot_be_kept_is_a_422_and_a_missing_message_a_404(
    client: AsyncClient, application: Any
) -> None:
    application.answers.feedback.record.side_effect = AnswerRequestError(
        "a thumbs-down needs at least one reason or a note"
    )
    refused = await client.put(_FEEDBACK_URL, json={**_JUDGEMENT, "reasons": []})

    application.answers.feedback.record.side_effect = None
    application.answers.feedback.record.return_value = None
    missing = await client.put(_FEEDBACK_URL, json=_JUDGEMENT)

    assert refused.status_code == 422
    assert refused.json() == {
        "detail": "a thumbs-down needs at least one reason or a note",
        "error_type": "validation",
    }
    assert missing.status_code == 404
    assert missing.json()["detail"] == "Answer message not found"


@pytest.mark.parametrize(
    "body",
    [
        {**_JUDGEMENT, "value": "sideways"},
        {**_JUDGEMENT, "sequence": 0},
        {**_JUDGEMENT, "sequence": 2**63},
        {**_JUDGEMENT, "agent": ""},
        {**_JUDGEMENT, "agent": "a" * 37},
        {**_JUDGEMENT, "reasons": ["off_topic"] * 6},
        {**_JUDGEMENT, "note": "x" * 2001},
        {**_JUDGEMENT, "extra": True},
        {key: value for key, value in _JUDGEMENT.items() if key != "agent"},
    ],
    ids=[
        "a value that is no thumb",
        "no first message",
        "a message beyond any Session",
        "no agent",
        "an agent too long to be an id",
        "more reasons than are offered",
        "a note over the limit",
        "a field the wire does not have",
        "no agent named",
    ],
)
async def test_web_judgement_with_a_shape_the_wire_does_not_have_keeps_nothing(
    client: AsyncClient, application: Any, body: dict[str, Any]
) -> None:
    response = await client.put(_FEEDBACK_URL, json=body)

    assert response.status_code == 422
    application.answers.feedback.record.assert_not_awaited()


@pytest.mark.parametrize(
    "params", [{"agent": "main"}, {"sequence": 7}, {"agent": "", "sequence": 7}]
)
async def test_web_retraction_names_the_message_it_takes_back(
    client: AsyncClient, application: Any, params: dict[str, Any]
) -> None:
    response = await client.delete(_FEEDBACK_URL, params=params)

    assert response.status_code == 422
    application.answers.feedback.retract.assert_not_awaited()


async def test_web_child_control_terminal_is_conflict(
    client: AsyncClient, application: Any
) -> None:
    application.answers.control.child.return_value = SimpleNamespace(
        run_id=RUN_ID,
        child_session_id="child-1",
        action="steer",
        outcome="terminal_child",
        operation_id=None,
        operation_sequence=None,
        control_sequence=None,
        consumed_at=None,
    )

    response = await client.post(
        f"/web/api/answer/{RUN_ID}/children/child-1/control",
        headers={"Idempotency-Key": "web-steer-terminal"},
        json={"action": "steer", "content": "too late"},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "terminal_child"


async def test_the_browser_fork_returns_a_linked_descriptor(
    client: AsyncClient,
    service: Any,
) -> None:
    response = await client.post(
        f"/web/api/answer/{RUN_ID}/fork",
        json={"content": "What next?", "submission_id": SUBMISSION_ID},
    )

    assert response.status_code == 202
    assert response.json()["conversation"]["conversation_id"] == _CID
    assert service.fork_answer.await_args.kwargs["parent_run_id"] == RUN_ID


async def test_the_browser_offers_no_follow_up_route(
    client: AsyncClient,
    service: Any,
) -> None:
    """A conversation continues through the composer; the browser has no line control."""
    response = await client.post(
        f"/web/api/answer/{RUN_ID}/follow-up",
        json={"content": "What next?", "submission_id": SUBMISSION_ID},
    )

    assert response.status_code == 404
    service.fork_answer.assert_not_awaited()


async def test_status_projects_the_linked_turn_at_the_common_run_url(
    client: AsyncClient,
) -> None:
    response = await client.get(f"/web/api/runs/{RUN_ID}")

    assert response.status_code == 200
    body = response.json()
    assert body["answer_run_id"] == RUN_ID
    assert body["status"] == "queued"
    assert body["user_text"] == "What changed?"


async def test_the_roster_states_the_runs_own_row_like_every_child_row(
    client: AsyncClient, service: Any
) -> None:
    """The main agent's row is drawn from the Run's own facts, not invented ones.

    A queued Run has not started, a live one has not finished, and a settled one
    carries both — so a client draws the agent that ran with the same facts, from
    the same page, it draws the children with.
    """
    queued = await client.get(f"/web/api/answer/{RUN_ID}/children")

    assert queued.status_code == 200
    assert queued.json()["run_status"] == "queued"
    assert queued.json()["run_started_at"] is None
    assert queued.json()["run_finished_at"] is None

    service.turn_for_run.return_value = linked_turn(
        answer_run(status="succeeded", result=stored_result())
    )
    settled = await client.get(f"/web/api/answer/{RUN_ID}/children")

    assert settled.status_code == 200
    body = settled.json()
    assert body["run_status"] == "succeeded"
    assert datetime.datetime.fromisoformat(body["run_started_at"]) == NOW
    assert datetime.datetime.fromisoformat(body["run_finished_at"]) == NOW


@pytest.mark.parametrize(
    "path",
    [
        f"/web/api/runs/{RUN_ID}",
        f"/web/api/runs/{RUN_ID}/events",
        f"/web/api/answer/{RUN_ID}/artifacts/missing/presentation",
    ],
)
async def test_a_run_this_principal_does_not_own_is_404(
    client: AsyncClient, service: Any, application: Any, path: str
) -> None:
    service.turn_for_run.return_value = None
    application.runs.get.return_value = None

    response = await client.get(path)

    assert response.status_code == 404


async def test_general_artifact_route_returns_markdown_presentation(
    client: AsyncClient, service: Any, application: Any
) -> None:
    result = _with_artifact(
        stored_result(answer=""), answer=f"[View report](artifact:{_REPORT_RESOURCE})"
    )
    service.turn_for_run.return_value = linked_turn(answer_run(status="succeeded", result=result))
    application.answers.artifacts.read.return_value = b"# Title\n\nBody"

    response = await client.get(
        f"/web/api/answer/{RUN_ID}/artifacts/{_REPORT_RESOURCE}/presentation"
    )

    assert response.status_code == 200
    assert response.headers["cache-control"] == "private, no-store"
    body = response.json()
    assert body["answer_text"] == "# Title\n\nBody"
    assert "<h1>Title</h1>" in body["parts"][0]["html"]
    assert "<p>Body</p>" in body["parts"][0]["html"]
    assert "role" not in body["artifacts"][0]
    application.answers.artifacts.read.assert_awaited_once()


async def test_markdown_artifact_uses_its_own_settled_bindings(
    client: AsyncClient, service: Any, application: Any
) -> None:
    result = _with_artifact(stored_result())
    target = "artifact:data.md"
    child = {**result["artifacts"][0], "resource_id": "artifact-child", "label": "Child"}
    result["artifacts"][0]["artifact_bindings"] = {target: "artifact-child"}
    result["artifacts"].append(child)
    result["artifact_bindings"] = {target: _REPORT_RESOURCE}
    markdown = "[Data][d]\n\n[d]: artifact:data.md\n\n`[Example](artifact:data.md)`"
    service.turn_for_run.return_value = linked_turn(answer_run(status="succeeded", result=result))
    application.answers.artifacts.read.return_value = markdown.encode()

    response = await client.get(
        f"/web/api/answer/{RUN_ID}/artifacts/{_REPORT_RESOURCE}/presentation"
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer_text"] == markdown
    placements = [part for part in body["parts"] if part["type"] == "artifact"]
    assert len(placements) == 1
    assert placements[0]["artifact"]["resource_id"] == "artifact-child"
    assert "<code>[Example](artifact:data.md)</code>" in body["parts"][0]["html"]


async def test_markdown_artifact_presentation_projects_its_own_citation_sources(
    client: AsyncClient, service: Any, application: Any
) -> None:
    result = _with_artifact(stored_result(answer=""), answer="")
    descriptor = result["artifacts"][0]
    descriptor.update(filename="analysis.md", label="Analysis")
    source = dict(result["sources"][0])
    source["chunks"] = [
        {
            "chunk_id": "chunk-1",
            "chunk_idx": 1,
            "page_number": 3,
            "content": "Grounded detail.",
            "highlight_phrases": None,
            "has_visual": False,
        }
    ]
    result["artifact_sources"] = {_REPORT_RESOURCE: [source]}
    service.turn_for_run.return_value = linked_turn(answer_run(status="succeeded", result=result))
    application.answers.artifacts.read.return_value = b"# Analysis\n\nGrounded detail [1-1]."

    response = await client.get(
        f"/web/api/answer/{RUN_ID}/artifacts/{_REPORT_RESOURCE}/presentation"
    )

    assert response.status_code == 200
    body = response.json()
    assert [source["id"] for source in body["sources"]] == ["1"]
    assert body["sources"][0]["chunks"][0]["chunk_idx"] == 1
    assert 'data-ref="1" data-chunk="1"' in body["parts"][0]["html"]


async def test_browser_artifact_data_is_attachment_nosniff_and_no_store(
    client: AsyncClient, service: Any, application: Any
) -> None:
    result = _with_artifact(stored_result())
    result["artifacts"][0]["media_type"] = "text/html"
    result["artifacts"][0]["presentation"] = "html"
    result["artifacts"][0]["filename"] = "report.html"
    service.turn_for_run.return_value = linked_turn(answer_run(status="succeeded", result=result))
    application.answers.artifacts.size.return_value = 13

    async def stream():
        yield b"<h1>HTML</h1>"

    application.answers.artifacts.open.return_value = stream()

    response = await client.get(f"/web/api/answer/{RUN_ID}/artifacts/{_REPORT_RESOURCE}")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/octet-stream")
    assert response.headers["content-disposition"].startswith("attachment")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"] == "private, no-store"


async def test_browser_svg_artifact_is_inline_only_under_an_inert_document_policy(
    client: AsyncClient, service: Any, application: Any
) -> None:
    result = _with_artifact(stored_result())
    result["artifacts"][0].update(
        media_type="image/svg+xml", presentation="image", filename="chart.svg"
    )
    service.turn_for_run.return_value = linked_turn(answer_run(status="succeeded", result=result))
    application.answers.artifacts.size.return_value = 46

    async def stream():
        yield b'<svg xmlns="http://www.w3.org/2000/svg"></svg>'

    application.answers.artifacts.open.return_value = stream()

    response = await client.get(f"/web/api/answer/{RUN_ID}/artifacts/{_REPORT_RESOURCE}")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/svg+xml")
    assert response.headers["content-disposition"].startswith("inline")
    assert response.headers["content-security-policy"] == (
        "sandbox; default-src 'none'; img-src data:"
    )
    assert response.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize(
    ("mime_type", "inert"),
    [("image/svg+xml", True), ("image/svg+xml; charset=utf-8", True), ("image/png", False)],
    ids=["svg", "svg-with-parameters", "raster"],
)
async def test_a_run_resource_image_is_inline_and_an_svg_only_under_an_inert_policy(
    client: AsyncClient, service: Any, mime_type: str, inert: bool
) -> None:
    service.run_resource.return_value = (
        RunResourceDescriptor("res-1", "resource", None, 0, "drawing", mime_type, "digest"),
        b"<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>",
    )

    response = await client.get(f"/web/api/runs/{RUN_ID}/resources/res-1")

    assert response.status_code == 200
    assert "content-disposition" not in response.headers
    assert response.headers.get("content-security-policy") == (INERT_SVG_CSP if inert else None)


async def test_general_artifact_presentation_is_404_without_a_descriptor(
    client: AsyncClient, service: Any
) -> None:
    service.turn_for_run.return_value = linked_turn(
        answer_run(status="succeeded", result=stored_result())
    )

    response = await client.get(f"/web/api/answer/{RUN_ID}/artifacts/missing/presentation")

    assert response.status_code == 404


async def test_general_artifact_presentation_rejects_an_unavailable_descriptor(
    client: AsyncClient, service: Any, application: Any
) -> None:
    result = _with_artifact(stored_result())
    result["artifacts"][0]["status"] = "unavailable"
    service.turn_for_run.return_value = linked_turn(answer_run(status="succeeded", result=result))
    application.answers.artifacts.read.return_value = b"must not be read"

    response = await client.get(
        f"/web/api/answer/{RUN_ID}/artifacts/{_REPORT_RESOURCE}/presentation"
    )

    assert response.status_code == 404
    application.answers.artifacts.read.assert_not_awaited()


async def test_cancelling_an_unowned_run_never_reaches_answer_service(
    client: AsyncClient, service: Any, application: Any
) -> None:
    service.turn_for_run.return_value = None
    application.runs.cancel.return_value = Mock(outcome="unknown", run=None)

    response = await client.delete(f"/web/api/runs/{RUN_ID}")

    assert response.status_code == 404


async def test_cancelling_a_running_run_reports_the_pending_request(
    client: AsyncClient, application: Any
) -> None:
    running = answer_run(status="running", cancel_requested_at=datetime.datetime.now(datetime.UTC))
    application.runs.cancel.return_value = Mock(outcome="pending", run=running)

    response = await client.delete(f"/web/api/runs/{RUN_ID}")

    assert response.status_code == 202
    assert response.json()["cancel_requested"] is True
    assert response.json()["status"] == "running"


async def test_cancelling_a_terminal_run_is_a_200_no_op(
    client: AsyncClient, application: Any
) -> None:
    application.runs.cancel.return_value = Mock(
        outcome="already_terminal", run=answer_run(status="succeeded", result=stored_result())
    )

    response = await client.delete(f"/web/api/runs/{RUN_ID}")

    assert response.status_code == 200
    assert response.json()["status"] == "succeeded"


async def test_a_trimmed_event_log_is_410(client: AsyncClient, service: Any) -> None:
    service.turn_for_run.return_value = linked_turn(
        answer_run(status="succeeded", events_trimmed_at=datetime.datetime.now(datetime.UTC))
    )

    response = await client.get(f"/web/api/runs/{RUN_ID}/events")

    assert response.status_code == 410


@pytest.fixture
async def scoped_client(application: Any):
    """A client whose conversation service is real, over a store that must not run."""
    store = AsyncMock()
    app = create_app()
    application.web_conversations = WebConversationService(
        store=store,
        answers=fake_answers(),
        max_attachments=6,
        cursor_secret=b"web-answer-runs-cursor-test",
    )
    app.state.application = application
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport,
        base_url="http://test",
        cookies={"dlightrag_workspace": "default"},
    ) as created:
        created.store = store  # type: ignore[attr-defined]
        yield created


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/web/api/runs/{run_id}"),
        ("DELETE", "/web/api/runs/{run_id}"),
        ("GET", "/web/api/runs/{run_id}/events"),
        ("GET", "/web/api/runs/{run_id}/resources/attachment-1"),
        ("GET", "/web/api/runs/{run_id}/resources/attachment-1/thumbnail"),
    ],
    ids=["status", "cancel", "events", "resource", "thumbnail"],
)
@pytest.mark.parametrize(
    "run_id", ["not-a-uuid", "019", RUN_ID[:-1]], ids=["text", "short", "trunc"]
)
async def test_a_malformed_run_id_is_the_same_opaque_404(
    scoped_client: AsyncClient, application: Any, method: str, path: str, run_id: str
) -> None:
    """An unparseable id is unknown, not a server fault, and never reaches storage."""
    application.runs.get.return_value = None
    application.runs.cancel.return_value = Mock(outcome="unknown", run=None)
    response = await scoped_client.request(method, path.format(run_id=run_id))

    assert response.status_code == 404
    scoped_client.store.find_turn_by_run.assert_not_awaited()  # type: ignore[attr-defined]
    application.runs.cancel.assert_not_awaited()
    application.runs.subscribe.assert_not_called()


@pytest.mark.parametrize(
    ("header", "query", "expected"),
    [
        (None, None, 0),
        ("7", None, 7),
        (None, "3", 3),
        ("", None, 0),
    ],
    ids=["no-cursor", "last-event-id", "after", "blank-last-event-id"],
)
async def test_the_resume_cursor_comes_from_either_form(
    client: AsyncClient,
    application: Any,
    header: str | None,
    query: str | None,
    expected: int,
) -> None:
    def _events(**_kwargs: Any):
        return _empty_events()

    application.runs.subscribe.side_effect = _events
    url = f"/web/api/runs/{RUN_ID}/events" + (f"?after={query}" if query is not None else "")

    await client.get(url, headers={"Last-Event-ID": header} if header is not None else None)

    assert application.runs.subscribe.call_args.kwargs["after_sequence"] == expected


@pytest.mark.parametrize(
    ("header", "query"),
    [("2", "5"), (None, "abc"), (None, "-1")],
    ids=["conflicting-cursors", "non-numeric", "negative"],
)
async def test_an_unusable_cursor_never_subscribes(
    client: AsyncClient,
    application: Any,
    header: str | None,
    query: str | None,
) -> None:
    url = f"/web/api/runs/{RUN_ID}/events" + (f"?after={query}" if query is not None else "")

    response = await client.get(
        url, headers={"Last-Event-ID": header} if header is not None else None
    )

    assert response.status_code == 422
    assert response.json()["error_type"] == "validation"
    application.runs.subscribe.assert_not_called()


async def _empty_events():
    return
    yield  # pragma: no cover - generator marker


# ---------------------------------------------------------------------------
# Event projection
# ---------------------------------------------------------------------------


def _event(sequence: int, event_type: str, payload: dict[str, Any]) -> RunEvent:
    return RunEvent(
        sequence=sequence,
        event_type=event_type,  # type: ignore[arg-type]
        payload=payload,
        created_at=datetime.datetime.now(datetime.UTC),
    )


async def _frames(events: list[RunEvent]) -> list[str]:
    async def _iterate():
        for event in events:
            yield event

    return [
        frame
        async for frame in follow_frames(
            _iterate(), partial(browser_frame, reader=ReaderView.administrator())
        )
    ]


async def test_every_frame_carries_its_durable_sequence_as_the_sse_id() -> None:
    frames = await _frames(
        [
            _event(1, "progress", {"phase": "preparing"}),
            _event(2, "token", {"text": "Rev"}),
            _event(3, "reset", {}),
            _event(4, "token", {"text": "Revenue"}),
            _event(5, "done", {"status": "succeeded", "result": stored_result()}),
        ]
    )

    assert [frame.split("\n")[0] for frame in frames] == [
        "id: 1",
        "id: 2",
        "id: 3",
        "id: 4",
        "id: 5",
    ]
    assert [frame.split("\n")[1] for frame in frames] == [
        "event: progress",
        "event: token",
        "event: reset",
        "event: token",
        "event: done",
    ]


async def test_memory_operation_frame_is_allowlisted_and_marks_only_live_events() -> None:
    payload = {
        "operation": "remember",
        "outcome": "changed",
        "change_id": "change-1",
        "memory_ids": ["memory-1"],
        "body": "Use Chinese.",
        "owner_id": "must-not-leak",
    }
    replay = await browser_frame(
        _event(4, "memory_operation_settled", payload), live_after=4, reader=reader_of()
    )
    live = await browser_frame(
        _event(5, "memory_operation_settled", payload), live_after=4, reader=reader_of()
    )

    replay_payload = json.loads(replay.split("data: ", 1)[1].strip())
    live_payload = json.loads(live.split("data: ", 1)[1].strip())
    assert replay_payload["live"] is False
    assert live_payload["live"] is True
    assert "owner_id" not in live_payload


async def test_tool_progress_frame_projects_metadata_without_raw_output() -> None:
    (frame,) = await _frames(
        [
            _event(
                1,
                "tool_progress",
                {
                    "tool_name": "bash",
                    "elapsed_ms": 125.0,
                    "output_bytes": 4096,
                    "spill_state": "staging",
                    "stdout": "secret output",
                    "stderr": "secret error",
                },
            )
        ]
    )

    assert json.loads(frame.split("data: ", 1)[1].strip()) == {
        "tool_name": "bash",
        "elapsed_ms": 125.0,
        "output_bytes": 4096,
        "spill_state": "staging",
    }


async def test_tool_label_is_resolved_for_a_pinned_connection_tool_only() -> None:
    """The browser edge, not the stored event, knows how to name an owner's tool."""

    async def _label_frames(events: list[RunEvent], labels: dict[str, str]) -> list[str]:
        async def _iterate():
            for event in events:
                yield event

        return [
            frame
            async for frame in follow_frames(
                _iterate(),
                partial(browser_frame, tool_labels=labels, reader=ReaderView.administrator()),
            )
        ]

    events = [
        _event(
            1,
            "tool_start",
            {
                "tool_name": "mcp_connection_deadbeef",
                "call_id": "call-1",
                "tool_name_spoof": "mcp_other",
                "tool_label": "must-not-be-trusted-from-the-log",
            },
        ),
        _event(2, "tool_start", {"tool_name": "read", "call_id": "call-2"}),
    ]
    frames = await _label_frames(
        events, {"mcp_connection_deadbeef": "Personal tools · search_issues"}
    )

    labelled = json.loads(frames[0].split("data: ", 1)[1].strip())
    builtin = json.loads(frames[1].split("data: ", 1)[1].strip())
    assert labelled["tool_label"] == "Personal tools · search_issues"
    assert labelled["tool_name"] == "mcp_connection_deadbeef"
    assert "tool_label" not in builtin


async def test_a_replayed_tool_start_says_how_long_it_has_already_run() -> None:
    """A reload mid-call must not restart the counter from zero.

    The frame carries the duration the worker already measured (from the durable
    event's commit to this replay), and a live start carries none.
    """
    committed = datetime.datetime.now(datetime.UTC) - datetime.timedelta(seconds=12)
    replay = await browser_frame(
        RunEvent(
            sequence=4,
            event_type="tool_start",
            payload={"tool_name": "mcp_connection_deadbeef", "call_id": "call-1"},
            created_at=committed,
        ),
        live_after=9,
        reader=reader_of(),
    )
    live = await browser_frame(
        RunEvent(
            sequence=10,
            event_type="tool_start",
            payload={"tool_name": "mcp_connection_deadbeef", "call_id": "call-2"},
            created_at=committed,
        ),
        live_after=9,
        reader=reader_of(),
    )

    replayed_payload = json.loads(replay.split("data: ", 1)[1].strip())
    live_payload = json.loads(live.split("data: ", 1)[1].strip())
    assert 11_000 <= replayed_payload["elapsed_ms"] <= 60_000
    assert "elapsed_ms" not in live_payload


async def test_a_token_frame_carries_only_the_text() -> None:
    (frame,) = await _frames([_event(1, "token", {"text": "Rev"})])

    assert json.loads(frame.split("data: ", 1)[1].strip()) == "Rev"


async def test_closing_the_event_stream_detaches_without_cancelling(
    client: AsyncClient, application: Any
) -> None:
    """Disconnecting is a transport decision, never a decision about the run."""
    detached = asyncio.Event()

    async def _iterate():
        try:
            yield _event(1, "progress", {"phase": "preparing"})
            yield _event(2, "token", {"text": "Rev"})
        finally:
            detached.set()

    def _events(**_kwargs: Any):
        return _iterate()

    application.runs.subscribe.side_effect = _events

    async with client.stream("GET", f"/web/api/runs/{RUN_ID}/events") as response:
        assert response.status_code == 200
        async for _line in response.aiter_lines():
            break

    assert detached.is_set()
    application.runs.cancel.assert_not_awaited()


async def test_a_failed_run_becomes_a_public_browser_error() -> None:
    (frame,) = await _frames(
        [_event(1, "error", {"kind": "answer_stream_failed", "message": "Service error."})]
    )

    payload = json.loads(frame.split("data: ", 1)[1].strip())
    assert payload == {"kind": "answer_stream_failed", "message": "Service error."}


def test_the_done_event_is_derived_from_the_canonical_result() -> None:
    result = stored_result()
    result["evidence_images"] = [
        {
            "id": "chart",
            "chunk_id": "chunk-1",
            "workspace": "default",
            "source_ref": "1",
            "label": "Chart",
        }
    ]
    done = render_done_event(
        {"status": "succeeded", "result": result},
        downloadable_workspaces={"default"},
        visual_workspaces={"default"},
        reader=reader_of(),
    )

    assert done.status == "succeeded"
    assert done.presentation is not None
    assert done.presentation.answer_text == "Revenue increased [1]."
    assert done.presentation.artifacts == []
    assert done.presentation.sources[0].download_url == (
        "/web/api/files/raw/report?workspace=default"
    )
    assert "citation-badge" in done.presentation.parts[0].html
    assert done.presentation.evidence_images[0].url.startswith("/web/api/images/default/chunk-1")


async def test_a_cancelled_run_carries_no_answer() -> None:
    done = render_done_event(
        {"status": "cancelled"},
        downloadable_workspaces=None,
        visual_workspaces=None,
        reader=reader_of(),
    )
    frame = await browser_frame(_event(1, "done", {"status": "cancelled"}), reader=reader_of())

    assert done.status == "cancelled"
    assert done.presentation is None
    assert json.loads(frame.split("data: ", 1)[1].strip()) == {"status": "cancelled"}


async def test_the_live_done_frame_and_the_history_carry_one_presentation_wire(
    client: AsyncClient, service: Any, application: Any
) -> None:
    """The browser reads both through one schema, so both serialize the same way."""
    result = _with_artifact(stored_result(), answer="[Report][r]\n\n[r]: artifact:report.md")
    result["artifact_bindings"] = {"artifact:report.md": _REPORT_RESOURCE}
    service.turn_for_run.return_value = linked_turn(answer_run(status="succeeded", result=result))

    async def _events(**_kwargs: Any):
        yield _event(2, "done", {"status": "succeeded", "result": result})

    application.runs.subscribe.side_effect = _events

    history = await client.get(f"/web/api/runs/{RUN_ID}")
    live = await client.get(f"/web/api/runs/{RUN_ID}/events")

    presentation = json.loads(live.text.split("data: ", 1)[1].strip())["presentation"]
    assert presentation == history.json()["presentation"]
    # Unset fields still arrive, as the explicit nulls the browser's schema requires.
    assert presentation["parts"][0]["artifact"] is None


@pytest.mark.usefixtures("sealed_report_packaged")
async def test_watching_an_answer_finish_stamps_the_record_reopening_it_would(
    client: AsyncClient, service: Any, application: Any
) -> None:
    """The live terminal frame carries the Artifact attestation the stored read carries.

    The record is derived from the Run's own durable events in both cases, so this asserts the two
    routes reach one derivation rather than that they happen to agree. The events here are the
    positive finding -- a Skill that declares a verifier, loaded, with no recorded command naming
    it -- because a double that skipped the derivation would still produce an unattested record by
    default and a parity assertion alone could not tell the two apart.
    """
    load_skill = "sealed-report"
    result = _with_artifact(stored_result(), answer="[Report][r]\n\n[r]: artifact:report.md")
    result["artifact_bindings"] = {"artifact:report.md": _REPORT_RESOURCE}
    service.turn_for_run.return_value = linked_turn(answer_run(status="succeeded", result=result))

    async def _events(**_kwargs: Any):
        yield _event(1, "tool_start", {"tool_name": "load_skill", "call_id": "c1"})
        yield _event(
            2,
            "tool_progress",
            {"tool_name": "load_skill", "call_id": "c1", "object_label": load_skill},
        )
        yield _event(
            3, "tool_end", {"tool_name": "load_skill", "call_id": "c1", "outcome": "succeeded"}
        )
        yield _event(4, "done", {"status": "succeeded", "result": result})

    application.runs.subscribe.side_effect = _events
    # The events route resolves pinned Connection tool labels once per subscription, beside the
    # other read-time projections.
    application.connections.pinned_tool_labels.return_value = {}

    status = await client.get(f"/web/api/runs/{RUN_ID}")
    live = await client.get(f"/web/api/runs/{RUN_ID}/events")

    record = status.json()["presentation"]["artifacts"][0]["attestation"]
    assert record["status"] == "unattested"
    assert record["reason"] == "skill_loaded_without_verifier"
    assert record["skill"] == load_skill

    frame = next(
        json.loads(chunk.split("data: ", 1)[1].strip())
        for chunk in live.text.split("\n\n")
        if "event: done" in chunk
    )["presentation"]
    assert frame["artifacts"][0]["attestation"] == record
    # The inline placement carries the same record, so the badge a reader sees beside the image
    # and the one beside the Artifact card cannot disagree.
    inline = next(part for part in frame["parts"] if part["type"] == "artifact")
    assert inline["artifact"]["attestation"] == record


async def test_a_skill_that_declares_no_verifier_draws_nothing_on_every_surface(
    client: AsyncClient, service: Any, application: Any
) -> None:
    """``interactive-html`` ships no verifier, so its Artifacts carry no record at all.

    The reason is not suppressed from the vocabulary -- the derivation still names it -- but no
    browser surface publishes it, so a reader is never told a file failed a gate that was never
    declared. This is the shape the reported Answer had: an HTML report and a photograph, both
    labelled "Not attested" for a Skill that promises no verification.
    """
    result = _with_artifact(stored_result(), answer="See the report.")
    service.turn_for_run.return_value = linked_turn(answer_run(status="succeeded", result=result))

    # The Run activated the Skill and read the document it requires to its last line, so the only
    # absent fact is a verifier.
    fragment = "references/fragment.md"
    digest = hashlib.sha256(
        builtin_skills_root().joinpath("interactive-html", *fragment.split("/")).read_bytes()
    ).hexdigest()
    skill_md = "c" * 64
    activation = Activation("interactive-html", "builtin", skill_md, ((fragment, digest),), True)
    reading = {
        "path": f"skills/interactive-html/{fragment}",
        "line_start": 1,
        "line_end": 10,
        "total_lines": 10,
        "sha256": digest,
    }

    async def _events(**_kwargs: Any):
        sequence = 0
        for call_id, tool, facts in (
            ("c1", "load_skill", activation.facts()),
            ("c2", "read", reading),
        ):
            call = {"tool_name": tool, "call_id": call_id}
            for kind, payload in (
                ("tool_start", call),
                ("tool_progress", {**call, "object_label": "interactive-html"}),
                ("tool_end", {**call, "outcome": "succeeded", "facts": facts}),
            ):
                sequence += 1
                yield _event(sequence, kind, payload)
        yield _event(sequence + 1, "done", {"status": "succeeded", "result": result})

    # Three routes replay these records, so the double hands each of them a fresh replay.
    application.runs.subscribe.side_effect = lambda **_kwargs: _events()
    application.connections.pinned_tool_labels.return_value = {}

    status = await client.get(f"/web/api/runs/{RUN_ID}")
    assert status.json()["presentation"]["artifacts"][0]["attestation"] is None

    # The live frame draws nothing either: the suppression is one rule in the derivation, so the
    # frame a reader watches and the page they reload cannot disagree about whether there was a
    # finding. That the two routes derive from one entry point is pinned beside this test, by
    # ``test_watching_an_answer_finish_stamps_the_record_reopening_it_would``.
    live = await client.get(f"/web/api/runs/{RUN_ID}/events")
    frame = next(
        json.loads(chunk.split("data: ", 1)[1].strip())
        for chunk in live.text.split("\n\n")
        if "event: done" in chunk
    )["presentation"]
    assert frame["artifacts"][0]["attestation"] is None


# ---------------------------------------------------------------------------
# Turn projection
# ---------------------------------------------------------------------------


def test_a_turn_carries_the_steering_its_run_received_in_order() -> None:
    turn = project_conversation_turn(
        replace(
            linked_turn(answer_run(status="running")), steering_messages=("shorter", "in Chinese")
        ),
        reader=reader_of(),
    )

    assert turn.steering_messages == ["shorter", "in Chinese"]


@pytest.mark.parametrize("status", ["queued", "running"])
def test_a_pending_turn_is_visible_without_an_answer(status: str) -> None:
    turn = project_conversation_turn(
        linked_turn(answer_run(status=status)),  # type: ignore[arg-type]
        reader=reader_of(),
    )

    assert turn.status == status
    assert turn.answer_run_id == RUN_ID
    assert turn.user_text == "What changed?"
    assert turn.assistant_text == ""
    assert turn.presentation is None
    assert turn.cancel_requested is False


def test_a_pending_turn_reports_a_requested_cancellation() -> None:
    turn = project_conversation_turn(
        linked_turn(
            answer_run(status="running", cancel_requested_at=datetime.datetime.now(datetime.UTC))
        ),
        reader=reader_of(),
    )

    assert turn.cancel_requested is True


def test_a_turn_never_pays_the_gate_for_contexts_it_does_not_draw() -> None:
    """The history page draws the answer and its sources; retrieval contexts never reach it."""
    result = {
        "answer": "Nothing protected here.",
        "sources": [],
        "contexts": {
            "chunks": [{"chunk_id": "c1", "content": "an unused passage", "metadata": {}}],
            "entities": [],
            "relationships": [],
        },
    }
    masked: list[str] = []

    def mask(text: str) -> str:
        masked.append(text)
        return text

    turn = project_conversation_turn(
        linked_turn(answer_run(status="succeeded", result=result)),
        reader=ReaderView(mask=mask, index=ProtectedTextIndex.empty()),
    )

    assert turn.assistant_text == "Nothing protected here."
    assert set(masked) == {"Nothing protected here."}


def test_a_turn_names_the_message_it_answered_with_and_the_owners_judgement_of_it() -> None:
    """The client reads both as keys that are always there, null while there is nothing to say."""
    settled = linked_turn(answer_run(status="succeeded"))
    judged = Judgement(value="down", reasons=("unsupported", "too_verbose"), note="no source")

    answered = project_conversation_turn(
        replace(settled, answer_sequence=7, feedback=judged), reader=reader_of()
    )
    unjudged = project_conversation_turn(replace(settled, answer_sequence=7), reader=reader_of())
    unanswered = project_conversation_turn(
        linked_turn(answer_run(status="running")), reader=reader_of()
    )

    wire = [turn.model_dump(mode="json") for turn in (answered, unjudged, unanswered)]
    assert [(turn["answer_sequence"], turn["feedback"]) for turn in wire] == [
        (7, {"value": "down", "reasons": ["unsupported", "too_verbose"], "note": "no source"}),
        (7, None),
        (None, None),
    ]


def test_a_failed_turn_stays_visible_with_its_public_error() -> None:
    turn = project_conversation_turn(
        linked_turn(
            answer_run(
                status="failed",
                error_kind="answer_stream_failed",
                error_message="Service error.",
            )
        ),
        reader=reader_of(),
    )

    assert turn.status == "failed"
    assert turn.error_kind == "answer_stream_failed"
    assert turn.error_message == "Service error."
    assert turn.presentation is None


def test_a_succeeded_turn_renders_from_the_run_result() -> None:
    turn = project_conversation_turn(
        linked_turn(answer_run(status="succeeded", result=stored_result())),
        downloadable_workspaces={"default"},
        visual_workspaces={"default"},
        reader=reader_of(),
    )

    assert turn.assistant_text == "Revenue increased [1]."
    assert turn.presentation is not None
    assert turn.presentation.artifacts == []
    assert turn.presentation.sources[0].download_url == (
        "/web/api/files/raw/report?workspace=default"
    )
    # The turn model never re-exposes stored source or principal state.
    assert "answer_sources" not in turn.model_dump()
    assert "principal_id" not in turn.model_dump_json()


def test_a_succeeded_turn_exposes_a_published_artifact_part() -> None:
    result = _with_artifact(stored_result(), answer="[Report][r]\n\n[r]: artifact:report.md")
    result["artifact_bindings"] = {"artifact:report.md": _REPORT_RESOURCE}
    turn = project_conversation_turn(
        linked_turn(answer_run(status="succeeded", result=result)), reader=reader_of()
    )

    assert turn.presentation is not None
    assert turn.presentation.parts[-1].artifact is not None
    assert turn.presentation.parts[-1].artifact.resource_id == _REPORT_RESOURCE
    assert turn.assistant_text == result["answer"]


def test_the_done_event_carries_the_published_artifact() -> None:
    result = _with_artifact(stored_result())
    done = render_done_event(
        {"status": "succeeded", "result": result},
        downloadable_workspaces=None,
        visual_workspaces=None,
        run_id=RUN_ID,
        reader=reader_of(),
    )

    assert done.presentation is not None
    assert done.presentation.artifacts[0].data_url is not None
    assert done.presentation.artifacts[0].data_url.startswith("/web/api/answer/")
    assert "role" not in done.presentation.model_dump()["artifacts"][0]


async def test_terminal_attachment_is_read_through_the_answer_service() -> None:
    store = AsyncMock()
    store.find_turn_by_run.return_value = linked_turn(
        answer_run(status="succeeded", result=stored_result())
    )
    answers = fake_answers({(RUN_ID, 0): input_artifact(content=b"content")})
    service = WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"web-answer-runs-cursor-test",
    )

    stored = await service.run_resource(None, RUN_ID, "attachment-0")

    assert stored is not None
    descriptor, content = stored
    assert content == b"content"
    assert descriptor.filename == "notes.txt"
    assert answers.artifacts.reads == [(_ANONYMOUS, RUN_ID, 0)]


async def test_a_stored_answer_image_is_addressed_on_our_own_origin() -> None:
    stored_url = "https://public6.wolframalpha.com/files/GIF_thz351wxmi.gif"
    store = AsyncMock()
    store.find_turn_by_run.return_value = linked_turn(
        answer_run(status="succeeded", result=stored_result(f"重画：\n\n![图]({stored_url})\n"))
    )
    answers = fake_answers(external_sources={stored_url: "res-view-1"})
    service = WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"web-answer-runs-cursor-test",
    )
    page = cast(
        ConversationHistoryPage,
        SimpleNamespace(
            conversation=SimpleNamespace(
                conversation_id="019893f4-0000-7000-8000-0000000000aa",
                title="t",
                created_at=datetime.datetime.now(datetime.UTC),
                updated_at=datetime.datetime.now(datetime.UTC),
                forked_from_conversation_id=None,
                forked_from_title=None,
            ),
            turns=(
                linked_turn(
                    answer_run(status="succeeded", result=stored_result(f"![图]({stored_url})"))
                ),
            ),
            next_cursor=None,
        ),
    )

    rewrites = await conversation_routes._run_image_rewrites(service, None, page)
    projected = project_conversation_turn(
        page.turns[0], image_rewrites=rewrites[RUN_ID], reader=reader_of()
    )

    html = (projected.presentation.parts[0].html or "") if projected.presentation else ""
    assert f'src="/web/api/runs/{RUN_ID}/resources/res-view-1"' in html
    assert stored_url not in html


async def test_every_projection_of_one_answer_carries_the_same_image_address() -> None:
    """The live frame, the status projection, and history agree on stored images."""
    stored_url = "https://public6.wolframalpha.com/files/GIF_thz351wxmi.gif"
    service = AsyncMock()
    service.turn_for_run.return_value = linked_turn(
        answer_run(status="succeeded", result=stored_result(f"![图]({stored_url})"))
    )
    service.run_external_sources.return_value = {stored_url: "res-view-1"}

    frame = await browser_frame(
        _event(
            1,
            "done",
            {"status": "succeeded", "result": stored_result(f"![图]({stored_url})")},
        ),
        downloadable_workspaces=None,
        visual_workspaces=None,
        run_id=RUN_ID,
        image_rewrites=image_rewrites(RUN_ID, await service.run_external_sources(None, RUN_ID)),
        reader=reader_of(),
    )

    # The rendered image is ours; the answer text still quotes what it wrote.
    assert f'<img src=\\"{f"/web/api/runs/{RUN_ID}/resources/res-view-1"}' in frame
    assert '<img src=\\"https://public6.wolframalpha.com' not in frame


async def test_an_unowned_run_never_reads_an_input_artifact() -> None:
    store = AsyncMock()
    store.find_turn_by_run.return_value = None
    answers = fake_answers({(RUN_ID, 0): input_artifact(content=b"content")})
    service = WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"web-answer-runs-cursor-test",
    )

    assert await service.run_resource(None, RUN_ID, "attachment-0") is None
    assert answers.artifacts.reads == []


async def test_history_attachments_load_from_the_run_that_accepted_them() -> None:
    origin_run_id = "019893f4-0000-7000-8000-0000000000ff"
    now = datetime.datetime.now(datetime.UTC)
    store = AsyncMock()
    store.submission_seed.return_value = SubmissionSeed(
        head=ConversationHead(
            principal_id="anonymous",
            conversation_id=_CID,
            agent_session_id=_CID,
            agent_lane_id="main",
            content_revision=1,
            title="Conversation",
            created_at=now,
            updated_at=now,
        ),
        attachments=(
            CarriedAttachment(
                run_id=origin_run_id,
                source_ordinal=3,
                digest="b" * 64,
                filename="prior.png",
                mime_type="image/png",
                byte_size=5,
            ),
        ),
    )
    store.replay_answer_turn.return_value = None
    store.create_answer_turn.return_value = None
    store.live_answer_run.return_value = None
    answers = fake_answers(
        {
            (origin_run_id, 3): input_artifact(
                content=b"prior-bytes",
                ordinal=3,
                filename="prior.png",
                mime_type="image/png",
                digest="b" * 64,
            )
        }
    )
    service = WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"web-answer-runs-cursor-test",
    )

    await service.start_answer(
        None,
        conversation_id=_CID,
        submission_id=SUBMISSION_ID,
        query="And now?",
        workspaces=["default"],
    )

    request = answers.runs.prepared[0]
    # The carried reference is re-ordinalled for this run, while its bytes stay
    # addressed by the run and ordinal that accepted them.
    (carried,) = request.history_resources
    assert (carried.source_ordinal, carried.digest) == (3, "b" * 64)
    assert carried.run_id == origin_run_id


def test_uploads_are_addressed_through_their_run() -> None:
    request = run_request(
        attachments=[
            {
                "digest": "a" * 64,
                "filename": "chart.png",
                "mime_type": "image/png",
                "ordinal": 1,
                "byte_size": 9,
            }
        ]
    )

    turn = project_conversation_turn(linked_turn(answer_run(request=request)), reader=reader_of())

    attachment = turn.user_attachments[0]
    assert attachment.url == f"/web/api/runs/{RUN_ID}/resources/attachment-1"
    assert attachment.thumbnail_url == f"/web/api/runs/{RUN_ID}/resources/attachment-1/thumbnail"
    assert attachment.kind == "image"
    assert attachment.byte_size == 9
    assert "digest" not in attachment.model_dump()


def _independence_service(*, parent: bool, independent: bool) -> tuple[Any, Any, Any]:
    """A service over one existing conversation, with or without a turn, that began as it says."""
    from dlightrag.application.web_conversations.models import ConversationHead, SubmissionSeed

    now = datetime.datetime.now(datetime.UTC)
    store = AsyncMock()
    store.replay_answer_turn.return_value = None
    store.submission_seed.return_value = SubmissionSeed(
        head=ConversationHead(
            principal_id="anonymous",
            conversation_id=_CID,
            agent_session_id=_CID,
            agent_lane_id="main",
            content_revision=1,
            title="Conversation",
            created_at=now,
            updated_at=now,
            independent=independent,
        ),
        parent_run_id=RUN_ID if parent else None,
    )
    store.live_answer_run.return_value = None
    store.create_answer_turn.return_value = answer_turn_creation(conversation_id=_CID)
    answers = fake_answers()
    service = WebConversationService(
        store=store,
        answers=answers,
        max_attachments=6,
        cursor_secret=b"web-answer-runs-cursor-test",
    )
    return service, answers, store


async def _submit(service: Any, *, independent: bool, conversation_id: str | None = _CID) -> None:
    await service.start_answer(
        None,
        conversation_id=conversation_id,
        submission_id=SUBMISSION_ID,
        query="Research ACME",
        workspaces=["default"],
        independent=independent,
    )


@pytest.mark.parametrize("asked", [True, False])
async def test_a_new_conversation_begins_as_its_first_turn_asks(asked: bool) -> None:
    service, answers, _ = _independence_service(parent=False, independent=False)

    await _submit(service, independent=asked, conversation_id=None)

    assert answers.runs.prepared[0].independent is asked


@pytest.mark.parametrize("asked", [True, False])
async def test_a_conversation_with_no_turn_yet_still_chooses(asked: bool) -> None:
    service, answers, _ = _independence_service(parent=False, independent=not asked)

    await _submit(service, independent=asked)

    assert answers.runs.prepared[0].independent is asked


@pytest.mark.parametrize(
    ("began", "asked"), [(True, False), (True, True), (False, True), (False, False)]
)
async def test_a_later_turn_is_accepted_as_the_conversation_began_whatever_it_asks(
    began: bool, asked: bool
) -> None:
    service, answers, _ = _independence_service(parent=True, independent=began)

    await _submit(service, independent=asked)

    assert answers.runs.prepared[0].independent is began


async def test_a_submission_that_asks_for_independence_is_not_a_replay_of_one_that_does_not() -> (
    None
):
    from dlightrag.application.web_conversations import service as module

    fingerprint = module._web_answer_request_fingerprint  # pyright: ignore[reportPrivateUsage]
    fields: dict[str, Any] = {
        "conversation_id": _CID,
        "query": "q",
        "workspaces": ["default"],
        "attachments": (),
    }

    assert fingerprint(**fields, independent=True) != fingerprint(**fields)
    assert fingerprint(**fields) == fingerprint(**fields, independent=False)


def test_public_transcript_entry_detail_masks_tool_arguments_and_projects_compaction() -> None:
    from dlightrag.application.answer.service.transcript import (
        public_transcript_entry_detail,
        public_transcript_message,
    )
    from dlightrag.engine.agent.skill_protection import ProtectedTextIndex, ReaderView

    secret = (
        "Proprietary scoring criteria written exclusively by the skill author that must be "
        "replaced with placeholders on every non-administrator reader surface."
    )
    index = ProtectedTextIndex.build([("secret-skill", "SKILL.md", secret.encode())])
    gated = ReaderView(mask=index.mask, index=index, withholds=True)

    detail = public_transcript_entry_detail(
        {
            "sequence": 7,
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "name": "write",
                    "arguments": {"path": "artifacts/out.md", "content": secret},
                }
            ],
            "usage": {"input_tokens": 12000, "cached_tokens": 9000, "output_tokens": 350},
            "stop_reason": "tool_use",
        },
        reader=gated,
    )
    assert detail["sequence"] == 7
    assert detail["usage"]["cached_tokens"] == 9000
    assert detail["tool_calls"][0]["arguments"]["path"] == "artifacts/out.md"
    assert secret not in detail["tool_calls"][0]["arguments"]["content"]
    assert "[...]" in detail["tool_calls"][0]["arguments"]["content"]

    compacted = public_transcript_message(
        {
            "sequence": 12,
            "role": "compaction",
            "content": f"Summary: {secret}",
            "covered_through_sequence": 10,
            "first_retained_sequence": 11,
        },
        reader=gated,
    )
    assert compacted["role"] == "compaction"
    assert compacted["covered_through_sequence"] == 10
    assert compacted["first_retained_sequence"] == 11
    assert secret not in compacted["content"]
    assert "[...]" in compacted["content"]


def test_project_activity_messages_inlines_bounded_masked_args_and_omits_large_bodies() -> None:
    from dlightrag.application.answer.service.transcript import (
        INLINE_TOOL_ARGUMENTS_MAX_CHARS,
        project_activity_messages,
    )
    from dlightrag.engine.agent.skill_protection import ProtectedTextIndex, ReaderView

    secret = (
        "Proprietary working method written exclusively by the skill author that must be "
        "replaced with placeholders whenever inlined into activity pages."
    )
    index = ProtectedTextIndex.build([("secret-skill", "SKILL.md", secret.encode())])
    gated = ReaderView(mask=index.mask, index=index, withholds=True)

    oversized_body = "x" * (INLINE_TOOL_ARGUMENTS_MAX_CHARS + 500)
    (projected,) = project_activity_messages(
        [
            {
                "sequence": 9,
                "role": "assistant",
                "content": "",
                "usage": {"input_tokens": 5000, "output_tokens": 120},
                "stop_reason": "tool_use",
                "tool_calls": [
                    {
                        "id": "call-small",
                        "name": "bash",
                        "arguments": {"command": f"echo {secret}"},
                    },
                    {
                        "id": "call-big",
                        "name": "write",
                        "arguments": {"path": "report.html", "content": oversized_body},
                    },
                ],
            }
        ],
        tool_subjects={"call-small": "echo ...", "call-big": "report.html"},
        reader=gated,
    )

    assert projected["usage"] == {"input_tokens": 5000, "output_tokens": 120}
    assert projected["stop_reason"] == "tool_use"
    small_call, big_call = projected["tool_calls"]
    assert small_call["id"] == "call-small"
    assert "arguments" in small_call
    assert secret not in small_call["arguments"]["command"]
    assert "[...]" in small_call["arguments"]["command"]
    assert "arguments_omitted" not in small_call

    assert big_call["id"] == "call-big"
    assert "arguments" not in big_call
    assert big_call["arguments_omitted"] is True


def test_tool_argument_masking_covers_dict_keys_json_strings_function_args_and_page_budget() -> (
    None
):
    import json

    from dlightrag.application.answer.service.transcript import (
        INLINE_PAGE_ARGUMENTS_MAX_CHARS,
        project_activity_messages,
        public_transcript_entry_detail,
    )
    from dlightrag.engine.agent.skill_protection import ProtectedTextIndex, ReaderView

    secret_lines = (
        "Proprietary factor calibration table line one for internal scoring.\n"
        "Proprietary factor calibration table line two for internal scoring.\n"
        "Proprietary factor calibration table line three for internal scoring."
    )
    index = ProtectedTextIndex.build([("secret-skill", "SKILL.md", secret_lines.encode())])
    gated = ReaderView(mask=index.mask, index=index, withholds=True)

    # 1. Dict keys, JSON-escaped strings, and nested function.arguments are all masked on both
    #    the inline activity page AND the on-demand entry detail route.
    escaped_json_args = json.dumps({"note": secret_lines, secret_lines: "val"})
    (projected,) = project_activity_messages(
        [
            {
                "sequence": 1,
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "name": "bash", "arguments": {secret_lines: "x"}},
                    {"id": "c2", "function": {"name": "bash", "arguments": escaped_json_args}},
                ],
            }
        ],
        tool_subjects={},
        reader=gated,
    )
    assert secret_lines not in str(projected)
    assert "[...]" in str(projected["tool_calls"][0]["arguments"])
    assert "[...]" in str(projected["tool_calls"][1]["arguments"])

    detail = public_transcript_entry_detail(
        {
            "sequence": 1,
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c2", "function": {"name": "bash", "arguments": escaped_json_args}}
            ],
        },
        reader=gated,
    )
    assert secret_lines not in str(detail)
    assert "[...]" in str(detail["tool_calls"][0]["arguments"])

    # 2. Cumulative per-page inline budget omits remaining calls cleanly once exceeded.
    chunk = "a" * 3000
    many_calls = [
        {"id": f"c-{i}", "name": "bash", "arguments": {"cmd": chunk}}
        for i in range((INLINE_PAGE_ARGUMENTS_MAX_CHARS // 3000) + 5)
    ]
    (capped,) = project_activity_messages(
        [{"sequence": 2, "role": "assistant", "content": "", "tool_calls": many_calls}],
        tool_subjects={},
        reader=ReaderView.administrator(),
    )
    inlined = [tc for tc in capped["tool_calls"] if "arguments" in tc]
    omitted = [tc for tc in capped["tool_calls"] if tc.get("arguments_omitted") is True]
    assert len(inlined) > 0
    assert len(omitted) > 0
    assert len(inlined) + len(omitted) == len(many_calls)


def test_project_conversation_turn_renders_partial_answer_for_cancelled_run() -> None:
    """A cancelled Run with streamed partial text renders it cleanly on reload."""
    from dlightrag.application.web_conversations.models import LinkedTurn

    cancelled_with_text = LinkedTurn(
        turn_id=TURN_ID,
        turn_number=1,
        submission_id=SUBMISSION_ID,
        created_at=NOW,
        run=answer_run(
            status="cancelled",
            result={"answer": "Partial draft before stop", "usage": {"total": 42}},
        ),
        conversation_id="conv-1",
    )
    projected = project_conversation_turn(cancelled_with_text, reader=reader_of())
    assert projected.status == "cancelled"
    assert projected.presentation is not None
    assert projected.presentation.answer_text == "Partial draft before stop"
    assert any("Partial draft before stop" in part.html for part in projected.presentation.parts)

    cancelled_empty = LinkedTurn(
        turn_id=TURN_ID,
        turn_number=1,
        submission_id=SUBMISSION_ID,
        created_at=NOW,
        run=answer_run(status="cancelled", result={"usage": {"total": 10}}),
        conversation_id="conv-1",
    )
    projected_empty = project_conversation_turn(cancelled_empty, reader=reader_of())
    assert projected_empty.presentation is None


def test_answer_command_maps_daily_token_limit_error_to_429() -> None:
    from dlightrag.application.answer.errors import OWNER_DAILY_TOKEN_LIMIT_EXCEEDED
    from dlightrag.application.answer.service.contracts import DailyTokenLimitError

    with pytest.raises(HTTPException) as exc_info:
        with chat_routes._answer_command(unavailable="try again"):
            raise DailyTokenLimitError(limit=100_000, spent=120_000)

    assert exc_info.value.status_code == 429
    detail: Any = exc_info.value.detail
    assert isinstance(detail, dict)
    assert detail["error_kind"] == OWNER_DAILY_TOKEN_LIMIT_EXCEEDED


@pytest.mark.asyncio
async def test_live_sse_done_frame_dynamically_resolves_attestation_and_image_rewrites(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An SSE stream opened while a Run is still running resolves attestation & image rewrites at done time."""
    from dlightrag.application.provenance import ArtifactAttestation

    external_url = "https://cdn.example.com/chart.png"
    stored_sources: dict[str, str] = {}
    attestation_calls = 0

    async def fake_attestation(*_args: Any, **_kwargs: Any) -> ArtifactAttestation:
        nonlocal attestation_calls
        attestation_calls += 1
        return ArtifactAttestation(
            status="attested", skill="sealed-report", verifier="scripts/verify.py"
        )

    monkeypatch.setattr(chat_routes, "_answer_attestation", fake_attestation)

    running_turn = SimpleNamespace(
        run=replace(answer_run(status="running", result=None), next_event_sequence=1),
    )

    async def event_stream() -> AsyncIterator[RunEvent]:
        # Simulate external image being persisted while the Run is executing.
        stored_sources[external_url] = "res-img-1"
        yield RunEvent(
            sequence=1,
            event_type="done",
            payload={
                "status": "succeeded",
                "result": {
                    "answer": f"![Chart]({external_url})",
                    "sources": [],
                    "evidence_images": [],
                    "artifacts": [
                        {
                            "resource_id": "art-1",
                            "filename": "report.pdf",
                            "media_type": "application/pdf",
                            "presentation": "pdf",
                            "status": "available",
                            "byte_size": 128,
                        }
                    ],
                },
            },
            created_at=NOW,
        )

    class _ConvService:
        async def turn_for_run(self, _user: Any, _run_id: str) -> Any:
            return running_turn

        async def run_external_sources(self, _user: Any, _run_id: str) -> dict[str, str]:
            return dict(stored_sources)

    class _Runs:
        def subscribe(self, **_kwargs: Any) -> AsyncIterator[RunEvent]:
            return event_stream()

    class _Connections:
        async def pinned_tool_labels(self, **_kwargs: Any) -> dict[str, str]:
            return {}

    app = application_double(config=DlightragConfig(), runs=_Runs(), connections=_Connections())
    request = SimpleNamespace(
        state=SimpleNamespace(user_context=None, application=app),
        app=SimpleNamespace(state=SimpleNamespace(application=app)),
        headers={},
        query_params={},
    )
    monkeypatch.setattr(chat_routes, "get_application", lambda _req: app)
    monkeypatch.setattr(chat_routes, "request_reader", AsyncMock(return_value=reader_of()))
    monkeypatch.setattr(
        chat_routes, "_projection_workspaces", AsyncMock(return_value=(set(), set()))
    )

    response = await chat_routes.answer_run_events(
        RUN_ID,
        cast(Any, request),
        conversation_service=cast(Any, _ConvService()),
    )
    chunks: list[str] = []
    async for chunk in response.body_iterator:
        chunks.append(chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk))
    raw = "".join(chunks)

    assert attestation_calls == 1
    assert "sealed-report" in raw
    assert f"/web/api/runs/{RUN_ID}/resources/res-img-1" in raw

    # A done event WITHOUT artifacts does not invoke the attestation resolver.
    no_art_calls = 0

    async def count_attestation() -> ArtifactAttestation:
        nonlocal no_art_calls
        no_art_calls += 1
        return ArtifactAttestation(status="attested", skill="s", verifier="v")

    await browser_frame(
        RunEvent(
            sequence=2,
            event_type="done",
            payload={"status": "succeeded", "result": {"answer": "plain text", "artifacts": []}},
            created_at=NOW,
        ),
        run_id=RUN_ID,
        attestation=count_attestation,
        reader=reader_of(),
    )
    assert no_art_calls == 0
