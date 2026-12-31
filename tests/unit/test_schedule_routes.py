# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The REST and Web routes for an owner's Schedules (ADR 0007 §3).

The service is the real one over the Schedule store stand-in, so what these tests observe through
HTTP is what an owner meets: how a refusal is spelled, whose Schedules a caller sees, and what the
workspaces a caller names must clear before the service stores them.
"""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import jwt
import pytest
from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient

from dlightrag.adapters.http.browser.auth import WEB_CSRF_COOKIE
from dlightrag.adapters.http.errors import install_error_handlers
from dlightrag.adapters.http.rest.auth import get_current_user
from dlightrag.adapters.http.rest.routes import schedules as rest_routes
from dlightrag.adapters.http.server import create_app
from dlightrag.application.access.control import AccessAction
from dlightrag.application.access.principal import UserContext
from dlightrag.application.config.sections import (
    AccessControlConfig,
    AccessControlRuleConfig,
    DlightragConfig,
    SchedulesSettings,
)
from dlightrag.application.schedules.errors import ScheduleStateError
from dlightrag.application.schedules.model import (
    CheckLog,
    CheckResult,
    FireOrigin,
    FirePlan,
    FireState,
    ScheduleState,
)
from dlightrag.application.schedules.service import FIRES_PAGE_MAX, ScheduleService
from dlightrag.application.schedules.store import DueFire
from tests.support.application_double import application_double
from tests.support.config_helpers import mutate_config
from tests.support.schedules import Clock, FakeScheduleStore, manual_fire

#: A Monday, ten minutes past ten UTC.
NOW = datetime(2026, 12, 7, 10, 0, 20, tzinfo=UTC)
ISSUER = "https://team.example.com"
KEY = "test-only-web-jwt-key-32-bytes!!"
FAR = "2099-06-01T08:00:00+02:00"

BODY: dict[str, Any] = {
    "name": "Weekly review",
    "prompt": "Summarize the week.",
    "workspaces": ["alpha"],
    "zone": "Europe/Stockholm",
    "cron": "0 8 * * 1",
}


class _Firer:
    """What starts a Fire's Run, answering as a Run that began, or refusing as a busy moment."""

    refusal: ScheduleStateError | None = None

    def __init__(self) -> None:
        self.started: list[DueFire] = []

    async def start(self, due: DueFire) -> Any:
        if self.refusal is not None:
            raise self.refusal
        self.started.append(due)
        return replace(
            due.fire, state=FireState.STARTED, run_id="run-1", conversation_id="conversation-1"
        )


class _Parts:
    def __init__(self, config: DlightragConfig, **settings: Any) -> None:
        self.clock = Clock(NOW)
        self.store = FakeScheduleStore(self.clock)
        self.firer = _Firer()
        self.service = ScheduleService(
            store=self.store,
            firer=cast(Any, self.firer),
            settings=SchedulesSettings(**settings) if settings else config.schedules,
            clock=self.clock,
        )
        self.application = application_double(config, schedules=self.service)


@pytest.fixture
def parts(test_config: DlightragConfig) -> _Parts:
    return _Parts(test_config)


def _only_alpha_for_alice(config: DlightragConfig) -> None:
    """Everyone from the team signs in, and may query one workspace: ``alpha``."""
    mutate_config(
        config,
        "access.control",
        AccessControlConfig(
            rules=[
                AccessControlRuleConfig(
                    claim="iss",
                    value=ISSUER,
                    workspaces=["alpha"],
                    actions=[AccessAction.WORKSPACE_QUERY],
                )
            ]
        ),
    )


def _rest_app(application: Any) -> FastAPI:
    """The REST routes alone, with whoever the ``X-Test-User`` header names signed in."""
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(rest_routes.router)
    app.state.application = application

    async def signed_in(request: Request) -> UserContext:
        name = request.headers.get("X-Test-User", "alice")
        return UserContext(user_id=name, auth_mode="jwt", claims={"iss": ISSUER})

    app.dependency_overrides[get_current_user] = signed_in
    return app


@pytest.fixture
async def rest(parts: _Parts):
    async with AsyncClient(
        transport=ASGITransport(app=_rest_app(parts.application)), base_url="http://test"
    ) as client:
        yield client


async def _create(client: AsyncClient, user: str = "alice", **changes: Any) -> dict[str, Any]:
    response = await client.post(
        "/schedules", json={**BODY, **changes}, headers={"X-Test-User": user}
    )
    assert response.status_code == 201, response.text
    return response.json()


def _as(user: str) -> dict[str, str]:
    return {"X-Test-User": user}


# ---------------------------------------------------------------------------
# REST
# ---------------------------------------------------------------------------


async def test_an_owner_creates_lists_and_reads_a_schedule_with_the_deployments_default_ceiling(
    rest: AsyncClient, test_config: DlightragConfig
) -> None:
    created = await _create(rest)

    assert created == {
        "schedule_id": created["schedule_id"],
        "name": "Weekly review",
        "prompt": "Summarize the week.",
        "workspaces": ["alpha"],
        "target": "new_conversation",
        "conversation_id": None,
        "zone": "Europe/Stockholm",
        "cron": "0 8 * * 1",
        "at": None,
        "max_tokens_per_day": test_config.schedules.default_max_tokens_per_day,
        "goal_max_rounds": None,
        "independent": False,
        "state": "active",
        "pause_reason": None,
        "next_fire_at": "2026-12-14T07:00:00.000000Z",
        "created_at": "2026-12-07T10:00:20.000000Z",
        "updated_at": "2026-12-07T10:00:20.000000Z",
        "changed_by": "owner",
        "change_reason": None,
        "check": None,
    }
    listed = (await rest.get("/schedules", headers=_as("alice"))).json()
    assert listed == {
        "schedules": [created],
        "default_max_tokens_per_day": test_config.schedules.default_max_tokens_per_day,
    }
    assert (
        await rest.get(f"/schedules/{created['schedule_id']}", headers=_as("alice"))
    ).json() == created


async def test_a_single_time_and_a_goal_are_stored_as_named(rest: AsyncClient) -> None:
    once = await _create(rest, cron=None, at=FAR, target="same_conversation")
    goal = await _create(rest, goal_max_rounds=4, max_tokens_per_day=500)

    assert (once["cron"], once["at"], once["next_fire_at"]) == (
        None,
        "2099-06-01T06:00:00.000000Z",
        "2099-06-01T06:00:00.000000Z",
    )
    assert once["target"] == "same_conversation"
    assert (goal["goal_max_rounds"], goal["max_tokens_per_day"]) == (4, 500)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"cron": "*/5 * * * *"}, "at least 60 minutes"),
        ({"cron": "0 8 * *"}, "five fields"),
        ({"cron": None}, "needs a recurrence or a single time"),
        ({"cron": None, "at": "2020-01-01T00:00:00Z"}, "in the future"),
        ({"cron": None, "at": "2099-06-01T08:00:00"}, "body.at"),
        ({"zone": "Mars/Olympus"}, "not an IANA time zone"),
        ({"workspaces": []}, "body.workspaces"),
        ({"name": "   "}, "needs a name"),
        ({"max_tokens_per_day": 0}, "body.max_tokens_per_day"),
        ({"nickname": "x"}, "body.nickname"),
    ],
)
async def test_a_schedule_the_owner_must_change_is_refused_with_422_and_the_reason(
    rest: AsyncClient, parts: _Parts, changes: dict[str, Any], reason: str
) -> None:
    response = await rest.post("/schedules", json={**BODY, **changes}, headers=_as("alice"))

    assert response.status_code == 422
    assert response.json()["error_type"] == "validation"
    assert reason in response.json()["detail"]
    assert parts.store.schedules == {}


async def test_the_per_owner_active_cap_is_a_409_that_says_how_many(
    test_config: DlightragConfig,
) -> None:
    capped = _Parts(test_config, max_active_per_owner=1)
    async with AsyncClient(
        transport=ASGITransport(app=_rest_app(capped.application)), base_url="http://test"
    ) as client:
        first = await _create(client)
        refused = await client.post("/schedules", json=BODY, headers=_as("alice"))
        other = await client.post("/schedules", json=BODY, headers=_as("bob"))
        await client.post(f"/schedules/{first['schedule_id']}/pause", headers=_as("alice"))
        again = await client.post("/schedules", json=BODY, headers=_as("alice"))

    assert refused.status_code == 409
    assert refused.json() == {
        "detail": "an owner may hold at most 1 active Schedules",
        "error_type": "conflict",
    }
    assert (other.status_code, again.status_code) == (201, 201)


async def test_nobody_but_the_owner_sees_or_changes_a_schedule(rest: AsyncClient) -> None:
    created = await _create(rest)
    path = f"/schedules/{created['schedule_id']}"

    assert (await rest.get("/schedules", headers=_as("bob"))).json()["schedules"] == []
    for method, url, body in (
        ("GET", path, None),
        ("PATCH", path, {"name": "Mine now"}),
        ("DELETE", path, None),
        ("POST", f"{path}/pause", None),
        ("POST", f"{path}/resume", None),
        ("POST", f"{path}/run", None),
        ("GET", f"{path}/fires", None),
    ):
        response = await rest.request(method, url, json=body, headers=_as("bob"))
        assert response.status_code == 404, (method, url)
        assert response.json()["error_type"] == "not_found"
    assert (await rest.get(path, headers=_as("alice"))).json() == created


async def test_an_edit_changes_the_named_parts_and_a_new_cadence_recomputes_the_next_slot(
    rest: AsyncClient,
) -> None:
    created = await _create(rest)
    path = f"/schedules/{created['schedule_id']}"

    renamed = await rest.patch(path, json={"name": "Monday review"}, headers=_as("alice"))
    assert renamed.status_code == 200
    assert renamed.json()["name"] == "Monday review"
    assert renamed.json()["next_fire_at"] == created["next_fire_at"]

    moved = await rest.patch(
        path, json={"cron": "30 9 * * 2", "zone": "Asia/Tokyo"}, headers=_as("alice")
    )
    assert (moved.json()["cron"], moved.json()["zone"]) == ("30 9 * * 2", "Asia/Tokyo")
    assert moved.json()["next_fire_at"] == "2026-12-08T00:30:00.000000Z"

    refused = await rest.patch(path, json={"cron": "* * * * *"}, headers=_as("alice"))
    assert refused.status_code == 422
    assert (await rest.get(path, headers=_as("alice"))).json()["cron"] == "30 9 * * 2"

    plain = await rest.patch(path, json={"goal_max_rounds": 3}, headers=_as("alice"))
    assert plain.status_code == 422
    assert "does not start a goal" in plain.json()["detail"]


async def test_a_schedule_is_independent_as_it_was_made_and_no_request_changes_it(
    rest: AsyncClient, web: AsyncClient
) -> None:
    for client, root in ((rest, "/schedules"), (web, "/web/api/schedules")):
        headers = _as("alice") if client is rest else {}
        made = await client.post(root, json={**BODY, "independent": True}, headers=headers)
        plain = await client.post(root, json=BODY, headers=headers)
        assert made.status_code == plain.status_code == 201
        assert (made.json()["independent"], plain.json()["independent"]) == (True, False)
        path = f"{root}/{made.json()['schedule_id']}"
        for change in ({"independent": False}, {"independent": True, "name": "x"}):
            refused = await client.patch(path, json=change, headers=headers)
            assert refused.status_code == 422
        # Every other change leaves it as it was made, and so do a pause and a resume.
        assert (await client.patch(path, json={"name": "Renamed"}, headers=headers)).json()[
            "independent"
        ] is True
        assert (await client.post(f"{path}/pause", headers=headers)).json()["independent"] is True
        assert (await client.post(f"{path}/resume", headers=headers)).json()["independent"] is True
        assert (await client.get(path, headers=headers)).json()["independent"] is True


async def test_pausing_resuming_and_deleting_a_schedule(rest: AsyncClient) -> None:
    created = await _create(rest)
    path = f"/schedules/{created['schedule_id']}"

    paused = (await rest.post(f"{path}/pause", headers=_as("alice"))).json()
    assert (paused["state"], paused["pause_reason"]) == ("paused", None)
    resumed = (await rest.post(f"{path}/resume", headers=_as("alice"))).json()
    assert (resumed["state"], resumed["pause_reason"]) == ("active", None)

    gone = await rest.delete(path, headers=_as("alice"))
    assert (gone.status_code, gone.content) == (204, b"")
    assert (await rest.get(path, headers=_as("alice"))).status_code == 404
    assert (await rest.delete(path, headers=_as("alice"))).status_code == 404


async def test_a_completed_schedule_refuses_to_pause_resume_or_edit_with_409(
    rest: AsyncClient, parts: _Parts
) -> None:
    created = await _create(rest, cron=None, at=FAR)
    path = f"/schedules/{created['schedule_id']}"
    stored = parts.store.schedules[created["schedule_id"]]
    parts.store.schedules[created["schedule_id"]] = replace(stored, state=ScheduleState.COMPLETED)

    for method, url, body in (
        ("POST", f"{path}/pause", None),
        ("POST", f"{path}/resume", None),
        ("PATCH", path, {"name": "again"}),
    ):
        response = await rest.request(method, url, json=body, headers=_as("alice"))
        assert response.status_code == 409, (method, url)
        assert response.json()["error_type"] == "conflict"


async def test_running_now_answers_the_fire_and_a_refused_moment_is_a_409(
    rest: AsyncClient, parts: _Parts
) -> None:
    created = await _create(rest)
    path = f"/schedules/{created['schedule_id']}/run"

    started = await rest.post(path, headers=_as("alice"))
    assert started.status_code == 200
    assert started.json() | {"fire_id": "-"} == {
        "fire_id": "-",
        "schedule_id": created["schedule_id"],
        "slot": "2026-12-07T10:00:20.000000Z",
        "state": "started",
        "reason": None,
        "run_id": "run-1",
        "conversation_id": "conversation-1",
        "missed_count": None,
        "last_slot": None,
        "origin": "external",
        "input_preview": None,
        "last_error": None,
        "flag_message": None,
        "plan": None,
        "created_at": "2026-12-07T10:00:20.000000Z",
        "updated_at": "2026-12-07T10:00:20.000000Z",
    }

    # Another request while that Fire is still working is refused: one open Fire at a time.
    taken = await rest.post(path, headers=_as("alice"))
    assert taken.status_code == 409
    assert "already has a fire" in taken.json()["detail"]


async def test_fires_page_newest_first_by_a_cursor_that_names_the_last_slot(
    rest: AsyncClient, parts: _Parts
) -> None:
    created = await _create(rest)
    schedule = parts.store.schedules[created["schedule_id"]]
    for day in range(5):
        await manual_fire(parts.store, schedule, NOW + timedelta(days=day), fires_kept=200)
    path = f"/schedules/{created['schedule_id']}/fires"

    first = (await rest.get(path, params={"limit": 2}, headers=_as("alice"))).json()
    assert [fire["slot"][:10] for fire in first["fires"]] == ["2026-12-11", "2026-12-10"]
    assert first["next_cursor"] == "2026-12-10T10:00:20.000000Z"

    second = (
        await rest.get(
            path, params={"limit": 2, "cursor": first["next_cursor"]}, headers=_as("alice")
        )
    ).json()
    assert [fire["slot"][:10] for fire in second["fires"]] == ["2026-12-09", "2026-12-08"]

    last = (
        await rest.get(
            path, params={"limit": 2, "cursor": second["next_cursor"]}, headers=_as("alice")
        )
    ).json()
    assert [fire["slot"][:10] for fire in last["fires"]] == ["2026-12-07"]
    assert last["next_cursor"] is None

    everything = (await rest.get(path, headers=_as("alice"))).json()
    assert len(everything["fires"]) == 5 and everything["next_cursor"] is None

    refused = await rest.get(path, params={"cursor": "2026-12-10"}, headers=_as("alice"))
    assert refused.status_code == 422
    assert "query.cursor" in refused.json()["detail"]
    assert (await rest.get(path, params={"limit": 201}, headers=_as("alice"))).status_code == 422


async def test_a_fire_states_what_its_run_told_its_owner_and_what_it_decided_about_the_schedule(
    rest: AsyncClient, parts: _Parts
) -> None:
    created = await _create(rest)
    schedule = parts.store.schedules[created["schedule_id"]]
    due = await manual_fire(parts.store, schedule, NOW, fires_kept=200)
    assert due is not None
    look = NOW + timedelta(days=70)
    await parts.store.record_flag(schedule.owner_id, due.fire.fire_id, "Results are due 15 Feb.")
    await parts.store.record_plan(
        schedule.owner_id,
        due.fire.fire_id,
        FirePlan("next", look, "Nothing moves before the results."),
    )

    (fire,) = (
        await rest.get(f"/schedules/{created['schedule_id']}/fires", headers=_as("alice"))
    ).json()["fires"]

    assert fire["flag_message"] == "Results are due 15 Feb."
    assert fire["plan"] == {
        "kind": "next",
        "at": "2027-02-15T10:00:20.000000Z",
        "reason": "Nothing moves before the results.",
    }
    (listed,) = (await rest.get("/schedules", headers=_as("alice"))).json()["schedules"]
    assert listed["change_reason"] is None


async def test_fires_kept_beyond_one_page_are_all_reached_by_the_cursor(
    rest: AsyncClient, parts: _Parts
) -> None:
    created = await _create(rest)
    schedule = parts.store.schedules[created["schedule_id"]]
    for minute in range(FIRES_PAGE_MAX + 5):
        await manual_fire(
            parts.store, schedule, NOW + timedelta(minutes=minute), fires_kept=FIRES_PAGE_MAX + 5
        )
    path = f"/schedules/{created['schedule_id']}/fires"

    first = (await rest.get(path, params={"limit": FIRES_PAGE_MAX}, headers=_as("alice"))).json()
    assert len(first["fires"]) == FIRES_PAGE_MAX and first["next_cursor"] is not None
    rest_of_them = (
        await rest.get(
            path,
            params={"limit": FIRES_PAGE_MAX, "cursor": first["next_cursor"]},
            headers=_as("alice"),
        )
    ).json()

    assert len(rest_of_them["fires"]) == 5 and rest_of_them["next_cursor"] is None


async def test_a_preview_names_the_next_five_slots_in_utc_and_on_the_zones_clock(
    rest: AsyncClient,
) -> None:
    response = await rest.post(
        "/schedules/preview",
        json={"zone": "Europe/Stockholm", "cron": "0 8 * * 1"},
        headers=_as("alice"),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["zone"] == "Europe/Stockholm"
    slots = body["slots"]
    assert len(slots) == 5
    instants = [datetime.fromisoformat(slot["at"]) for slot in slots]
    assert instants == sorted(instants) and len(set(instants)) == 5
    assert instants[0] > NOW
    for slot, instant in zip(slots, instants, strict=True):
        local = datetime.fromisoformat(slot["local"])
        assert local == instant
        assert (local.hour, local.minute, local.weekday()) == (8, 0, 0)
        assert local.utcoffset() in (timedelta(hours=1), timedelta(hours=2))


async def test_a_preview_of_a_single_time_is_that_time_and_a_bad_cadence_is_the_422_saving_would_meet(
    rest: AsyncClient,
) -> None:
    once = await rest.post(
        "/schedules/preview", json={"zone": "Asia/Tokyo", "at": FAR}, headers=_as("alice")
    )
    assert once.json()["slots"] == [
        {"at": "2099-06-01T06:00:00.000000Z", "local": "2099-06-01T15:00:00+09:00"}
    ]

    for changes, reason in (
        ({"cron": "*/5 * * * *"}, "at least 60 minutes"),
        ({"cron": "nonsense"}, "five fields"),
        ({"cron": "0 8 * * 1", "at": FAR}, "not both"),
        ({"cron": "0 8 * * 1", "zone": "Nowhere/Land"}, "not an IANA time zone"),
    ):
        refused = await rest.post(
            "/schedules/preview",
            json={"zone": "Europe/Stockholm", **changes},
            headers=_as("alice"),
        )
        assert refused.status_code == 422, changes
        assert reason in refused.json()["detail"], changes


async def test_a_preview_of_a_schedule_that_checks_is_held_to_the_check_interval_it_would_be_saved_under(
    rest: AsyncClient,
) -> None:
    every_five = {"zone": "Europe/Stockholm", "cron": "*/5 * * * *"}

    refused = await rest.post("/schedules/preview", json=every_five, headers=_as("alice"))
    allowed = await rest.post(
        "/schedules/preview", json={**every_five, "check": True}, headers=_as("alice")
    )
    too_close = await rest.post(
        "/schedules/preview",
        json={"zone": "Europe/Stockholm", "cron": "* * * * *", "check": True},
        headers=_as("alice"),
    )

    assert refused.status_code == 422
    assert allowed.status_code == 200 and len(allowed.json()["slots"]) == 5
    assert too_close.status_code == 422 and "at least 5 minutes" in too_close.json()["detail"]


async def test_the_workspaces_a_caller_names_must_clear_the_query_check_before_the_service_stores_them(
    test_config: DlightragConfig,
) -> None:
    _only_alpha_for_alice(test_config)
    parts = _Parts(test_config)
    async with AsyncClient(
        transport=ASGITransport(app=_rest_app(parts.application)), base_url="http://test"
    ) as client:
        created = await _create(client)
        denied = await client.post(
            "/schedules", json={**BODY, "workspaces": ["alpha", "beta"]}, headers=_as("alice")
        )
        edit_denied = await client.patch(
            f"/schedules/{created['schedule_id']}",
            json={"workspaces": ["beta"]},
            headers=_as("alice"),
        )

    assert denied.status_code == edit_denied.status_code == 403
    assert denied.json()["error_type"] == "auth"
    assert [schedule.workspaces for schedule in parts.store.schedules.values()] == [("alpha",)]


# ---------------------------------------------------------------------------
# Web
# ---------------------------------------------------------------------------


@pytest.fixture
async def web(parts: _Parts):
    app = create_app()
    app.state.application = parts.application
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test", follow_redirects=False
    ) as client:
        yield client


async def test_settings_creates_edits_runs_and_deletes_a_schedule_through_the_web_routes(
    web: AsyncClient, parts: _Parts, test_config: DlightragConfig
) -> None:
    empty = (await web.get("/web/api/schedules")).json()
    assert empty == {
        "schedules": [],
        "default_max_tokens_per_day": test_config.schedules.default_max_tokens_per_day,
    }
    csrf = {"X-CSRF-Token": web.cookies["dlightrag_web_csrf"]}

    created = await web.post("/web/api/schedules", json=BODY, headers=csrf)
    assert created.status_code == 201
    schedule = created.json()
    path = f"/web/api/schedules/{schedule['schedule_id']}"
    assert schedule["next_fire_at"] == "2026-12-14T07:00:00.000000Z"

    assert (await web.get(path)).json() == schedule
    edited = (await web.patch(path, json={"name": "Monday review"}, headers=csrf)).json()
    assert edited["name"] == "Monday review"
    assert (await web.post(f"{path}/pause", headers=csrf)).json()["state"] == "paused"
    assert (await web.post(f"{path}/resume", headers=csrf)).json()["state"] == "active"

    fire = (await web.post(f"{path}/run", headers=csrf)).json()
    assert (fire["state"], fire["run_id"], fire["conversation_id"]) == (
        "started",
        "run-1",
        "conversation-1",
    )
    fires = (await web.get(f"{path}/fires")).json()
    assert [item["fire_id"] for item in fires["fires"]] == [fire["fire_id"]]
    assert fires["next_cursor"] is None

    preview = (
        await web.post(
            "/web/api/schedules/preview", json={"zone": "UTC", "cron": "0 * * * *"}, headers=csrf
        )
    ).json()
    assert len(preview["slots"]) == 5

    assert (await web.delete(path, headers=csrf)).status_code == 204
    assert (await web.get(path)).status_code == 404
    assert parts.store.schedules == {}


async def test_the_web_routes_answer_a_refusal_in_the_general_envelope(web: AsyncClient) -> None:
    refused = await web.post("/web/api/schedules", json={**BODY, "cron": "0 8 * *"})
    assert refused.status_code == 422
    assert refused.json()["error_type"] == "validation"
    assert "five fields" in refused.json()["detail"]

    missing = await web.post("/web/api/schedules/11111111-1111-4111-8111-111111111111/pause")
    assert (missing.status_code, missing.json()["error_type"]) == (404, "not_found")


async def test_a_signed_in_owner_sees_only_their_schedules_and_writes_carry_the_csrf_token(
    web: AsyncClient, parts: _Parts, test_config: DlightragConfig
) -> None:
    mutate_config(test_config, "access.auth_mode", "jwt")
    mutate_config(test_config, "access.jwt_verification_key", KEY)
    _only_alpha_for_alice(test_config)

    def owner(subject: str) -> dict[str, str]:
        """What the browser of one signed-in owner sends, the double-submit token included."""
        claims = {"iss": ISSUER, "sub": subject, "exp": datetime.now(UTC) + timedelta(hours=1)}
        headers = {"Authorization": f"Bearer {jwt.encode(claims, KEY, algorithm='HS256')}"}
        if csrf := web.cookies.get(WEB_CSRF_COOKIE):
            headers["X-CSRF-Token"] = csrf
        return headers

    assert (await web.get("/web/api/schedules", headers=owner("alice"))).status_code == 200

    unguarded = await web.post(
        "/web/api/schedules", json=BODY, headers=_without_csrf(owner("alice"))
    )
    assert unguarded.status_code == 403
    assert parts.store.schedules == {}

    created = await web.post("/web/api/schedules", json=BODY, headers=owner("alice"))
    assert created.status_code == 201
    path = f"/web/api/schedules/{created.json()['schedule_id']}"

    assert (await web.get("/web/api/schedules", headers=owner("bob"))).json()["schedules"] == []
    assert (await web.get(path, headers=owner("bob"))).status_code == 404
    assert (await web.delete(path, headers=owner("bob"))).status_code == 404
    assert (await web.get(path, headers=owner("alice"))).status_code == 200

    denied = await web.post(
        "/web/api/schedules", json={**BODY, "workspaces": ["beta"]}, headers=owner("alice")
    )
    assert denied.status_code == 403
    assert len(parts.store.schedules) == 1


def _without_csrf(headers: dict[str, str]) -> dict[str, str]:
    return {name: value for name, value in headers.items() if name != "X-CSRF-Token"}


async def test_a_schedule_that_carries_a_check_command_shows_it_whole_with_what_its_checks_did(
    rest: AsyncClient, parts: _Parts
) -> None:
    created = await _create(rest)
    assert created["check"] is None
    schedule = parts.store.schedules[created["schedule_id"]]
    at = NOW - timedelta(minutes=3)
    parts.store.schedules[schedule.schedule_id] = replace(
        schedule,
        check="python3 watch/check.py --since last_seen.json",
        log=CheckLog(
            failures=1,
            last_at=at,
            last_result=CheckResult.FAILED,
            last_note="it did not end within 120 seconds: curl: timeout",
            day=NOW.date(),
            count=7,
            seconds=340,
            held="[checked 2026-12-07 09:55 UTC]\nnew filing",
        ),
    )

    read = (await rest.get(f"/schedules/{created['schedule_id']}", headers=_as("alice"))).json()

    assert read["check"] == {
        "command": "python3 watch/check.py --since last_seen.json",
        "last_at": "2026-12-07T09:57:20.000000Z",
        "last_result": "failed",
        "last_note": "it did not end within 120 seconds: curl: timeout",
        "checks_today": 7,
        "seconds_today": 340,
        "limit_seconds": 3_600,
        "failures": 1,
        "held": True,
    }


async def test_a_fire_a_check_started_says_so_and_shows_the_first_line_of_what_it_printed(
    rest: AsyncClient, parts: _Parts
) -> None:
    created = await _create(rest)
    schedule = parts.store.schedules[created["schedule_id"]]
    due = await parts.store.insert_fire(
        schedule,
        NOW,
        origin=FireOrigin.CHECK,
        input_text="\n\nnew annual report dated 2026-12-01\nsecond line " + "x" * 300,
        fires_kept=200,
    )
    assert due is not None

    (fire,) = (
        await rest.get(f"/schedules/{created['schedule_id']}/fires", headers=_as("alice"))
    ).json()["fires"]

    assert fire["origin"] == "check"
    assert fire["input_preview"] == "new annual report dated 2026-12-01"
    assert "manual" not in fire


async def test_the_line_shown_of_what_a_check_printed_has_no_character_that_bends_the_words(
    rest: AsyncClient, parts: _Parts
) -> None:
    created = await _create(rest)
    schedule = parts.store.schedules[created["schedule_id"]]
    await parts.store.insert_fire(
        schedule,
        NOW,
        origin=FireOrigin.CHECK,
        input_text="filing \u202etxt.exe\u202c\u200b ready",
        fires_kept=200,
    )

    (fire,) = (
        await rest.get(f"/schedules/{created['schedule_id']}/fires", headers=_as("alice"))
    ).json()["fires"]

    assert fire["input_preview"] == "filing txt.exe ready"


# ---------------------------------------------------------------------------
# An external call that triggers a Schedule (ADR 0007 §3)
# ---------------------------------------------------------------------------


def _finish_open_fires(parts: _Parts) -> None:
    """The Runs the doubled firer started have ended, so the Schedule has no Fire working."""
    for held in parts.store.held.values():
        held.fire = replace(held.fire, state=FireState.SUCCEEDED, run_id="run-1")


async def test_an_external_call_fires_the_schedule_now_marked_external_and_carrying_its_text(
    rest: AsyncClient, parts: _Parts
) -> None:
    created = await _create(rest)
    path = f"/schedules/{created['schedule_id']}/run"

    called = await rest.post(
        path, json={"text": "Build 4471 failed on main.\nSecond line."}, headers=_as("alice")
    )

    assert called.status_code == 200
    fire = called.json()
    assert fire["origin"] == "external"
    assert fire["input_preview"] == "Build 4471 failed on main."
    assert fire["state"] == "started"
    (due,) = parts.firer.started
    assert due.fire.origin is FireOrigin.EXTERNAL
    assert due.fire.input_text == "Build 4471 failed on main.\nSecond line."
    # It is a Fire the caller asked for, as Run now's is: its slot is this moment, and the caller is who it acts as.
    assert due.fire.manual and due.fire.slot == NOW
    assert due.schedule.principal.user_id == "alice"


async def test_an_external_call_may_carry_no_text_and_is_still_marked_external(
    rest: AsyncClient, parts: _Parts
) -> None:
    created = await _create(rest)
    path = f"/schedules/{created['schedule_id']}/run"

    bare = (await rest.post(path, headers=_as("alice"))).json()
    _finish_open_fires(parts)
    parts.clock.advance(seconds=1)
    blank = (await rest.post(path, json={"text": "  \n "}, headers=_as("alice"))).json()

    assert (bare["origin"], bare["input_preview"]) == ("external", None)
    assert (blank["origin"], blank["input_preview"]) == ("external", None)
    assert [due.fire.input_text for due in parts.firer.started] == [None, None]


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        ({"text": "x" * 8_001}, "text"),
        ({"text": "a\u0000b"}, "NUL"),
        ({"text": "ok", "origin": "check"}, "origin"),
    ],
)
async def test_an_external_text_that_is_too_long_or_not_text_is_refused_not_cut(
    rest: AsyncClient, parts: _Parts, body: dict[str, Any], fragment: str
) -> None:
    created = await _create(rest)

    refused = await rest.post(
        f"/schedules/{created['schedule_id']}/run", json=body, headers=_as("alice")
    )

    assert refused.status_code == 422
    assert fragment in refused.json()["detail"]
    assert parts.firer.started == [] and parts.store.fires == []


@pytest.mark.parametrize("settings", [{"external_triggers_per_hour": 2}])
async def test_a_schedule_takes_only_so_many_external_calls_an_hour_and_says_when_to_try_again(
    test_config: DlightragConfig, settings: dict[str, Any]
) -> None:
    parts = _Parts(test_config, **settings)
    async with AsyncClient(
        transport=ASGITransport(app=_rest_app(parts.application)), base_url="http://test"
    ) as rest:
        created = await _create(rest)
        path = f"/schedules/{created['schedule_id']}/run"
        for minute in (0, 10):
            parts.clock.now = NOW + timedelta(minutes=minute)
            assert (await rest.post(path, headers=_as("alice"))).status_code == 200
            _finish_open_fires(parts)

        parts.clock.now = NOW + timedelta(minutes=20)
        refused = await rest.post(path, json={"text": "again"}, headers=_as("alice"))

        assert refused.status_code == 429
        assert refused.json()["error_kind"] == "schedule_trigger_limit"
        assert "2 times an hour" in refused.json()["detail"]
        # The oldest of the two is an hour old at 11:00:20: forty minutes on.
        assert refused.headers["Retry-After"] == str(40 * 60)
        assert len(parts.store.fires) == 2

        # The limit is the Schedule's own, and a place frees as the oldest call ages out.
        other = await _create(rest, name="Another")
        assert (
            await rest.post(f"/schedules/{other['schedule_id']}/run", headers=_as("alice"))
        ).status_code == 200
        parts.clock.now = NOW + timedelta(minutes=61)
        assert (await rest.post(path, headers=_as("alice"))).status_code == 200


async def test_the_limit_counts_only_external_calls_not_the_owners_own_run_now(
    test_config: DlightragConfig,
) -> None:
    parts = _Parts(test_config, external_triggers_per_hour=1)
    alice = UserContext(user_id="alice", auth_mode="jwt", claims={"iss": ISSUER})
    async with AsyncClient(
        transport=ASGITransport(app=_rest_app(parts.application)), base_url="http://test"
    ) as rest:
        created = await _create(rest)
        for _ in range(3):
            # The owner's own Run now is not an external call and is not counted.
            assert await parts.service.run_now(alice, created["schedule_id"]) is not None
            _finish_open_fires(parts)
            parts.clock.advance(seconds=1)
        path = f"/schedules/{created['schedule_id']}/run"
        assert (await rest.post(path, headers=_as("alice"))).status_code == 200
        _finish_open_fires(parts)
        parts.clock.advance(seconds=1)
        assert (await rest.post(path, headers=_as("alice"))).status_code == 429

    assert [fire.origin for fire in parts.store.fires].count(FireOrigin.MANUAL) == 3


async def test_the_owners_run_now_in_the_web_is_manual_and_takes_no_text(
    web: AsyncClient, parts: _Parts
) -> None:
    schedule = (await web.post("/web/api/schedules", json=BODY)).json()

    started = await web.post(
        f"/web/api/schedules/{schedule['schedule_id']}/run", json={"text": "ignored"}
    )

    assert started.status_code == 200
    assert (started.json()["origin"], started.json()["input_preview"]) == ("manual", None)
    assert parts.firer.started[0].fire.input_text is None


async def test_a_call_that_does_not_name_a_caller_the_api_knows_triggers_nothing(
    parts: _Parts, test_config: DlightragConfig
) -> None:
    mutate_config(test_config, "access.auth_mode", "simple")
    mutate_config(test_config, "access.api_token", "secret-token")
    app = create_app()
    app.state.application = parts.application
    schedule = await parts.service.create(
        UserContext(user_id="alice", auth_mode="simple", claims={}),
        name="Watch",
        prompt="Look.",
        workspaces=["alpha"],
        zone="UTC",
        cron="0 8 * * 1",
    )
    path = f"/schedules/{schedule.schedule_id}/run"

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        nobody = await client.post(path, json={"text": "go"})
        wrong = await client.post(
            path, json={"text": "go"}, headers={"Authorization": "Bearer another-token"}
        )

    assert nobody.status_code == wrong.status_code == 401
    assert parts.firer.started == [] and parts.store.fires == []
