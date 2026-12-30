# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Web inbox routes for Notices (ADR 0042 §5): listing, summary, read receipts, Done,
owner scoping, ``deployment_notices.read`` gating, locale rendering, CSRF double-submit, and the
``/web/notices/{notice_id}`` page route."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

import jwt
import pytest
from httpx import ASGITransport, AsyncClient

from dlightrag.adapters.http.browser.auth import CSRF_HEADER, WEB_CSRF_COOKIE
from dlightrag.adapters.http.server import create_app
from dlightrag.application.access.control import AccessAction
from dlightrag.application.access.principal import UserContext, owner_id_from_user
from dlightrag.application.config.sections import (
    AccessControlConfig,
    AccessControlRuleConfig,
    DlightragConfig,
)
from dlightrag.application.notices.core_types import (
    GOAL_BLOCKED,
    MODELS_UNAVAILABLE,
    OPERATOR_NOTE,
    SCHEDULE_FIRE_FAILED,
    SCHEDULE_PAUSED,
    GoalBlockedParams,
    ModelsParams,
    OperatorNoteParams,
    ScheduleFireParams,
    ScheduleParams,
    core_registry,
)
from dlightrag.application.notices.model import (
    DEPLOYMENT,
    Audience,
    Severity,
    Target,
)
from dlightrag.application.notices.service import Notices
from dlightrag.application.notices.settings import NoticesSettings
from tests.support.application_double import application_double
from tests.support.config_helpers import mutate_config
from tests.support.notices import FakeNoticeStore
from tests.support.schedules import Clock

_SECRET = "test-only-web-notices-jwt-key-32!"
_TEAM = "https://team.cloudflareaccess.com"
_ADMIN = "admin@example.com"
_OPERATOR = "ops@example.com"
_ALICE = "alice@example.com"
_BOB = "bob@example.com"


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


def _owner(email: str) -> Audience:
    return Audience.owned_by(
        owner_id_from_user(
            UserContext(user_id=email, auth_mode="jwt", claims={"iss": _TEAM, "email": email})
        )
    )


async def _default_settings() -> NoticesSettings:
    return NoticesSettings()


@pytest.fixture
def clock() -> Clock:
    return Clock(datetime.datetime(2026, 12, 6, 10, 0, tzinfo=datetime.UTC))


@pytest.fixture
def notice_store(clock: Clock) -> FakeNoticeStore:
    return FakeNoticeStore(clock)


@pytest.fixture
def wired(
    test_config: DlightragConfig, notice_store: FakeNoticeStore
) -> tuple[DlightragConfig, Any, Notices]:
    mutate_config(test_config, "access.auth_mode", "jwt")
    mutate_config(test_config, "access.jwt_verification_key", _SECRET)
    mutate_config(
        test_config,
        "access.control",
        AccessControlConfig(
            rules=[
                AccessControlRuleConfig(
                    claim="email", value=_ADMIN, workspaces=["*"], actions=["admin"]
                ),
                AccessControlRuleConfig(
                    claim="email",
                    value=_OPERATOR,
                    workspaces=["*"],
                    actions=[AccessAction.DEPLOYMENT_NOTICES_READ],
                ),
                AccessControlRuleConfig(
                    claim="iss", value=_TEAM, workspaces=["*"], actions=["common_user"]
                ),
            ],
        ),
    )
    double = application_double(test_config)
    service = Notices(
        store=notice_store,
        registry=core_registry(),
        access=double.access_control,
        settings=_default_settings,
    )
    double.notices = service
    return test_config, double, service


@pytest.fixture
def notices_service(
    wired: tuple[DlightragConfig, Any, Notices],
) -> tuple[DlightragConfig, Notices]:
    cfg, _double, service = wired
    return cfg, service


@pytest.fixture
async def client(wired: tuple[DlightragConfig, Any, Notices]):
    cfg, double, _service = wired
    app = create_app()
    app.state.config = cfg
    app.state.application = double
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        yield http


@pytest.mark.asyncio
async def test_list_summary_owner_scoping_and_deployment_gating(
    client: AsyncClient, notices_service: tuple[DlightragConfig, Notices], clock: Clock
) -> None:
    _, service = notices_service
    alice = _owner(_ALICE)
    bob = _owner(_BOB)

    # Raise owner notices for Alice, one for Bob, and two deployment notices.
    await service.raise_notice(
        SCHEDULE_PAUSED.draft(
            alice,
            "sched-1",
            ScheduleParams(name="Morning brief"),
            target=Target.schedule("sched-1"),
        )
    )
    clock.advance(minutes=1)
    await service.raise_notice(
        SCHEDULE_FIRE_FAILED.draft(
            alice,
            "sched-2",
            ScheduleFireParams(name="Digest", error_kind="timeout", slot=clock.now),
            severity=Severity.INFO,
            target=Target.schedule("sched-2"),
        )
    )
    clock.advance(minutes=1)
    await service.raise_notice(
        GOAL_BLOCKED.draft(
            bob,
            "goal-1",
            GoalBlockedParams(rounds=2, max_rounds=4),
            target=Target.conversation("conv-bob"),
        )
    )
    clock.advance(minutes=1)
    await service.raise_notice(
        MODELS_UNAVAILABLE.draft(
            DEPLOYMENT,
            "head",
            ModelsParams(state="unreadable"),
            severity=Severity.ALERT,
            target=Target.settings("models"),
        )
    )
    clock.advance(minutes=1)
    await service.raise_notice(
        OPERATOR_NOTE.draft(
            DEPLOYMENT,
            "note-1",
            OperatorNoteParams(title="Backup finished", body="Nightly snapshot succeeded"),
            severity=Severity.ACTION,
        )
    )

    # Alice (common_user) sees only her own notices, newest opening first.
    alice_list = await client.get("/web/api/notices", headers=_as(_ALICE))
    assert alice_list.status_code == 200
    body = alice_list.json()
    assert body["next_cursor"] is None
    assert [n["type"] for n in body["notices"]] == ["schedule.fire_failed", "schedule.paused"]
    first = body["notices"][0]
    assert set(first.keys()) == {
        "notice_id",
        "type",
        "audience",
        "severity",
        "title",
        "body",
        "target",
        "resolution",
        "opened_seq",
        "opened_at",
        "last_raised_at",
        "occurrences",
        "resolved_at",
        "read",
    }
    assert first["audience"] == "owner"
    assert first["severity"] == "info"
    assert first["resolution"] == "reader"
    assert first["target"] == {"kind": "schedule", "ref": "sched-2"}
    assert first["read"] is False
    assert first["resolved_at"] is None

    # Alice summary: 1 action, 0 alert, 1 info (deployment notices excluded).
    alice_summary = await client.get("/web/api/notices/summary", headers=_as(_ALICE))
    assert alice_summary.status_code == 200
    assert alice_summary.json() == {"unread": {"action": 1, "alert": 0, "info": 1}}

    # Bob sees only Bob's notice.
    bob_list = await client.get("/web/api/notices", headers=_as(_BOB))
    assert bob_list.status_code == 200
    assert [n["type"] for n in bob_list.json()["notices"]] == ["goal.blocked"]

    # Admin (holds admin preset -> deployment_notices.read) sees deployment notices.
    admin_list = await client.get("/web/api/notices", headers=_as(_ADMIN))
    assert admin_list.status_code == 200
    assert [n["type"] for n in admin_list.json()["notices"]] == [
        "operator.note",
        "models.unavailable",
    ]
    admin_summary = await client.get("/web/api/notices/summary", headers=_as(_ADMIN))
    assert admin_summary.status_code == 200
    assert admin_summary.json() == {"unread": {"action": 1, "alert": 1, "info": 0}}

    # Operator (explicit deployment_notices.read) also sees deployment notices.
    ops_list = await client.get("/web/api/notices", headers=_as(_OPERATOR))
    assert ops_list.status_code == 200
    assert [n["type"] for n in ops_list.json()["notices"]] == [
        "operator.note",
        "models.unavailable",
    ]


@pytest.mark.asyncio
async def test_locale_rendering_and_pagination_cursor(
    client: AsyncClient, notices_service: tuple[DlightragConfig, Notices], clock: Clock
) -> None:
    _, service = notices_service
    alice = _owner(_ALICE)

    for idx in range(3):
        clock.advance(minutes=1)
        await service.raise_notice(
            SCHEDULE_PAUSED.draft(
                alice,
                f"sched-{idx}",
                ScheduleParams(name=f"Job {idx}"),
                target=Target.schedule(f"sched-{idx}"),
            )
        )

    # English vs Chinese rendering.
    en_res = await client.get("/web/api/notices", params={"locale": "en"}, headers=_as(_ALICE))
    zh_res = await client.get("/web/api/notices", params={"locale": "zh-CN"}, headers=_as(_ALICE))
    assert en_res.status_code == 200
    assert zh_res.status_code == 200
    assert en_res.json()["notices"][0]["title"] != zh_res.json()["notices"][0]["title"]
    assert "Job 2" in zh_res.json()["notices"][0]["title"]

    # Pagination with limit=2 and cursor.
    page1 = await client.get("/web/api/notices", params={"limit": 2}, headers=_as(_ALICE))
    assert page1.status_code == 200
    data1 = page1.json()
    assert len(data1["notices"]) == 2
    assert data1["next_cursor"] == str(data1["notices"][-1]["opened_seq"])

    page2 = await client.get(
        "/web/api/notices",
        params={"limit": 2, "cursor": data1["next_cursor"]},
        headers=_as(_ALICE),
    )
    assert page2.status_code == 200
    data2 = page2.json()
    assert len(data2["notices"]) == 1
    assert data2["next_cursor"] is None
    assert data2["notices"][0]["opened_seq"] < data1["notices"][-1]["opened_seq"]

    # Malformed cursor -> 422.
    bad = await client.get("/web/api/notices", params={"cursor": "not-a-seq"}, headers=_as(_ALICE))
    assert bad.status_code == 422


@pytest.mark.asyncio
async def test_mark_read_and_mark_all_read_up_to_opened_seq(
    client: AsyncClient, notices_service: tuple[DlightragConfig, Notices], clock: Clock
) -> None:
    _, service = notices_service
    alice = _owner(_ALICE)
    bob = _owner(_BOB)

    await service.raise_notice(SCHEDULE_PAUSED.draft(alice, "s1", ScheduleParams(name="First")))
    clock.advance(minutes=1)
    await service.raise_notice(SCHEDULE_PAUSED.draft(alice, "s2", ScheduleParams(name="Second")))
    clock.advance(minutes=1)
    await service.raise_notice(SCHEDULE_PAUSED.draft(bob, "sb", ScheduleParams(name="Bob's")))

    listed = (await client.get("/web/api/notices", headers=_as(_ALICE))).json()["notices"]
    second_id = listed[0]["notice_id"]
    up_to_seq = listed[0]["opened_seq"]

    # Alice cannot mark Bob's notice read -> 404.
    bob_id = (await client.get("/web/api/notices", headers=_as(_BOB))).json()["notices"][0][
        "notice_id"
    ]
    unseen = await client.post(f"/web/api/notices/{bob_id}/read", headers=_as(_ALICE, client))
    assert unseen.status_code == 404

    # Mark one read -> 204, summary drops from 2 to 1.
    mark_one = await client.post(f"/web/api/notices/{second_id}/read", headers=_as(_ALICE, client))
    assert mark_one.status_code == 204
    summary = (await client.get("/web/api/notices/summary", headers=_as(_ALICE))).json()
    assert summary == {"unread": {"action": 1, "alert": 0, "info": 0}}

    # A third notice opens AFTER Alice's listing.
    clock.advance(minutes=1)
    await service.raise_notice(SCHEDULE_PAUSED.draft(alice, "s3", ScheduleParams(name="Third")))

    # Mark all read up to the newest seq Alice saw leaves Third unread!
    mark_all = await client.post(
        "/web/api/notices/read",
        json={"up_to_opened_seq": up_to_seq},
        headers=_as(_ALICE, client),
    )
    assert mark_all.status_code == 204
    after = (await client.get("/web/api/notices", headers=_as(_ALICE))).json()["notices"]
    by_title = {n["title"]: n["read"] for n in after}
    assert any("Third" in t and not read for t, read in by_title.items())
    assert all(read for t, read in by_title.items() if "Third" not in t)

    # A second read up to the newest opening takes the rest. The body names `up_to_opened_seq` and nothing else.
    mark_rest = await client.post(
        "/web/api/notices/read",
        json={"up_to_opened_seq": after[0]["opened_seq"]},
        headers=_as(_ALICE, client),
    )
    assert mark_rest.status_code == 204
    assert (await client.get("/web/api/notices/summary", headers=_as(_ALICE))).json() == {
        "unread": {"action": 0, "alert": 0, "info": 0}
    }
    for refused in ({}, {"opened_seq": after[0]["opened_seq"]}):
        bad_body = await client.post(
            "/web/api/notices/read", json=refused, headers=_as(_ALICE, client)
        )
        assert bad_body.status_code == 422


@pytest.mark.asyncio
async def test_done_resolves_reader_notice_and_refuses_producer_or_unseen(
    client: AsyncClient, notices_service: tuple[DlightragConfig, Notices]
) -> None:
    _, service = notices_service
    alice = _owner(_ALICE)

    await service.raise_notice(
        SCHEDULE_FIRE_FAILED.draft(
            alice,
            "s-reader",
            ScheduleFireParams(
                name="One-shot",
                error_kind="timeout",
                slot=datetime.datetime(2026, 12, 6, 9, 0, tzinfo=datetime.UTC),
            ),
            severity=Severity.ACTION,
        )
    )
    await service.raise_notice(
        SCHEDULE_PAUSED.draft(
            alice,
            "s-producer",
            ScheduleParams(name="Recurring"),
        )
    )
    await service.raise_notice(
        OPERATOR_NOTE.draft(
            DEPLOYMENT,
            "op-1",
            OperatorNoteParams(title="Maintenance", body="Cleared cache"),
            severity=Severity.INFO,
        )
    )

    alice_notices = (await client.get("/web/api/notices", headers=_as(_ALICE))).json()["notices"]
    by_type = {n["type"]: n["notice_id"] for n in alice_notices}
    admin_notices = (await client.get("/web/api/notices", headers=_as(_ADMIN))).json()["notices"]
    op_id = admin_notices[0]["notice_id"]

    # Done on producer-resolved notice -> 409 Conflict.
    refused = await client.post(
        f"/web/api/notices/{by_type['schedule.paused']}/done", headers=_as(_ALICE, client)
    )
    assert refused.status_code == 409

    # Done on deployment notice by common user -> 404 Not Found.
    hidden = await client.post(f"/web/api/notices/{op_id}/done", headers=_as(_ALICE, client))
    assert hidden.status_code == 404

    # Done on reader-resolved notice -> 204 and moves from open to resolved.
    done = await client.post(
        f"/web/api/notices/{by_type['schedule.fire_failed']}/done", headers=_as(_ALICE, client)
    )
    assert done.status_code == 204

    open_after = (
        await client.get("/web/api/notices", params={"state": "open"}, headers=_as(_ALICE))
    ).json()["notices"]
    assert [n["type"] for n in open_after] == ["schedule.paused"]

    resolved_after = (
        await client.get("/web/api/notices", params={"state": "resolved"}, headers=_as(_ALICE))
    ).json()["notices"]
    assert [n["type"] for n in resolved_after] == ["schedule.fire_failed"]
    assert resolved_after[0]["resolved_at"] is not None


@pytest.mark.asyncio
async def test_csrf_double_submit_enforced_on_notice_writes(
    client: AsyncClient, notices_service: tuple[DlightragConfig, Notices]
) -> None:
    _, service = notices_service
    alice = _owner(_ALICE)
    await service.raise_notice(SCHEDULE_PAUSED.draft(alice, "s1", ScheduleParams(name="Job")))

    # Initial GET issues the double-submit CSRF cookie.
    res = await client.get("/web/api/notices", headers=_as(_ALICE))
    assert res.status_code == 200
    csrf_token = res.cookies.get(WEB_CSRF_COOKIE) or client.cookies.get(WEB_CSRF_COOKIE)
    assert csrf_token
    notice_id = res.json()["notices"][0]["notice_id"]

    # Browser write carrying the cookie without the matching header is rejected (403).
    no_header = await client.post(f"/web/api/notices/{notice_id}/read", headers=_as(_ALICE))
    assert no_header.status_code == 403

    # With the matching X-CSRF-Token header, it succeeds (204).
    with_header = await client.post(
        f"/web/api/notices/{notice_id}/read",
        headers={**_as(_ALICE), CSRF_HEADER: csrf_token},
    )
    assert with_header.status_code == 204


@pytest.mark.asyncio
async def test_notice_page_route_serves_app_shell(
    client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = tmp_path / "index.html"
    index.write_text("<!doctype html><title>DlightRAG</title>", encoding="utf-8")
    monkeypatch.setattr("dlightrag.adapters.http.browser.app_shell.APP_DIR", tmp_path)

    res = await client.get("/web/notices/notice-123", headers=_as(_ALICE))
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "DlightRAG" in res.text


@pytest.mark.asyncio
async def test_mark_target_read_route_clears_viewed_conversation_unread_and_resolves_ends_when_read(
    client: AsyncClient, notices_service: tuple[DlightragConfig, Notices]
) -> None:
    from dlightrag.application.notices.core_types import GOAL_COMPLETED, GoalCompletedParams

    _, service = notices_service
    alice = _owner(_ALICE)
    bob = _owner(_BOB)
    cid_a = "13aa4ea2-f9d7-5bb5-bd92-e5e8c34a02df"
    cid_b = "1b403067-afeb-5081-af44-9041011080a1"

    await service.raise_notice(
        GOAL_COMPLETED.draft(
            alice,
            "g-done-a",
            GoalCompletedParams(rounds=1, max_rounds=10),
            target=Target.conversation(cid_a),
        )
    )
    await service.raise_notice(
        GOAL_BLOCKED.draft(
            alice,
            "g-blocked-a",
            GoalBlockedParams(rounds=1, max_rounds=10),
            target=Target.conversation(cid_a),
        )
    )
    await service.raise_notice(
        GOAL_COMPLETED.draft(
            alice,
            "g-done-b",
            GoalCompletedParams(rounds=1, max_rounds=10),
            target=Target.conversation(cid_b),
        )
    )
    await service.raise_notice(
        GOAL_COMPLETED.draft(
            bob,
            "g-bob-a",
            GoalCompletedParams(rounds=1, max_rounds=10),
            target=Target.conversation(cid_a),
        )
    )

    resp = await client.post(
        "/web/api/notices/read-target",
        json={"kind": "conversation", "ref": cid_a},
        headers=_as(_ALICE, client),
    )
    assert resp.status_code == 200
    assert resp.json() == {"unread": {"action": 1, "alert": 0, "info": 0}}

    alice_open = (
        await client.get("/web/api/notices", params={"state": "open"}, headers=_as(_ALICE))
    ).json()["notices"]
    by_type = {n["type"]: n for n in alice_open}
    assert set(by_type) == {"goal.blocked", "goal.completed"}
    assert by_type["goal.blocked"]["read"] is True
    assert by_type["goal.completed"]["target"] == {"kind": "conversation", "ref": cid_b}
    assert by_type["goal.completed"]["read"] is False

    bob_summary = (await client.get("/web/api/notices/summary", headers=_as(_BOB))).json()
    assert bob_summary == {"unread": {"action": 1, "alert": 0, "info": 0}}
