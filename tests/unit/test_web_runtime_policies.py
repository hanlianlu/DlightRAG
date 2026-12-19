# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Runtime Policy routes, and answer feedback as the first thing a policy decides.

The access control is the real one over signed callers, and the policy service is the real one
over a store that keeps its documents in memory, so what these tests observe is who may edit a
policy and what the very next rating request of each caller meets.
"""

import datetime
from typing import Any

import jwt
import pytest
from httpx import ASGITransport, AsyncClient

from dlightrag.adapters.http.server import create_app
from dlightrag.application.access.control import AccessAction
from dlightrag.application.access.standing import STANDING
from dlightrag.application.access.workspaces import WorkspaceRecord
from dlightrag.application.answer.feedback import AnswerFeedback
from dlightrag.application.answer.service.contracts import AgentEffortOffer
from dlightrag.application.config.sections import (
    AccessControlConfig,
    AccessControlRuleConfig,
    DlightragConfig,
)
from dlightrag.application.corpus_admin.workspace_catalog import (
    WorkspaceCatalogCursorCodec,
    WorkspaceCatalogPage,
)
from dlightrag.application.policies.service import (
    AGENT_EFFORT_CEILING,
    ANSWER_FEEDBACK,
    RuntimePolicies,
    StoredPolicy,
)
from tests.support.application_double import application_double, delegate
from tests.support.config_helpers import mutate_config
from tests.support.policy_store import InMemoryPolicyStore
from tests.unit.conftest import answer_capabilities
from tests.unit.web.answer_run_fixtures import NOW, RUN_ID, linked_turn

_SECRET = "test-only-web-jwt-key-32-bytes!!"
_TEAM = "https://team.cloudflareaccess.com"
_ADMIN = "admin@example.com"
_OPERATOR = "ops@example.com"
_ALICE = "alice@example.com"
_BOB = "bob@example.com"

_POLICY_URL = f"/web/api/runtime-policies/{ANSWER_FEEDBACK}"
_BOOTSTRAP_URL = "/web/api/bootstrap"
_FEEDBACK_URL = f"/web/api/answer/{RUN_ID}/feedback"
_JUDGEMENT = {"agent": "main", "sequence": 7, "value": "up"}
_RETRACTION = {"agent": "main", "sequence": 7}
_OFF_FOR_ALICE = {
    "default": True,
    "rules": [{"claim": "email", "value": _ALICE, "then": False}],
}
_ON_FOR_BOB_ONLY = {
    "default": False,
    "rules": [{"claim": "email", "value": _BOB, "then": True}],
}


def _as(email: str) -> dict[str, str]:
    """What a scripted client signed in as ``email`` sends."""
    claims = {
        "iss": _TEAM,
        "sub": email,
        "email": email,
        "exp": datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=1),
    }
    return {"Authorization": f"Bearer {jwt.encode(claims, _SECRET, algorithm='HS256')}"}


@pytest.fixture
def store() -> InMemoryPolicyStore:
    return InMemoryPolicyStore()


@pytest.fixture
def application(test_config: DlightragConfig, store: InMemoryPolicyStore):
    """Everyone from the team is a common user; one administrator, and one operator who holds
    the one action that manages policies."""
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
                    actions=[AccessAction.RUNTIME_POLICY_MANAGE],
                ),
                AccessControlRuleConfig(
                    claim="iss", value=_TEAM, workspaces=["*"], actions=["common_user"]
                ),
            ],
        ),
    )
    created = application_double(test_config, policies=RuntimePolicies(store=store))
    created.web_conversations.turn_for_run.return_value = linked_turn()
    created.answers.feedback.record.return_value = AnswerFeedback(
        agent="main", sequence=7, value="up", reasons=(), note=None, updated_at=NOW
    )
    created.answers.feedback.given.return_value = ()
    # What the bootstrap reads besides the policy: one workspace everyone from the team may query.
    created.answers.runs.capabilities.return_value = answer_capabilities()
    created.answers.runs.agent_effort_offer.return_value = AgentEffortOffer(("low", "high"), None)
    workspace: WorkspaceRecord = {
        "workspace": "default",
        "display_name": "Default",
        "embedding_model": "e",
        "created_at": None,
        "updated_at": None,
    }
    created.corpora.alist_workspace_records.return_value = [workspace]
    created.corpora.list_workspace_records_page.return_value = WorkspaceCatalogPage(
        items=(workspace,), next_cursor=None, fetched_rows=1
    )
    created.corpora.workspace_catalog_cursor_codec = WorkspaceCatalogCursorCodec(b"bootstrap-test")
    return created


@pytest.fixture
async def client(application):
    app = create_app()
    app.state.application = application
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as created:
        yield created


async def _send(client: AsyncClient, method: str, url: str, caller: str, **request: Any) -> Any:
    """One request as ``caller``, a scripted client that keeps no cookies between requests."""
    client.cookies.clear()
    headers = {**_as(caller), **request.pop("headers", {})}
    return await client.request(method, url, headers=headers, **request)


@pytest.mark.parametrize(
    ("caller", "may"),
    [(_ADMIN, True), (_OPERATOR, True), (_ALICE, False)],
    ids=["an administrator", "an operator holding the action", "an editor"],
)
async def test_only_a_manager_reads_or_replaces_a_policy(
    client: AsyncClient, store: InMemoryPolicyStore, caller: str, may: bool
) -> None:
    read = await _send(client, "GET", _POLICY_URL, caller)
    replaced = await _send(client, "PUT", _POLICY_URL, caller, json=_OFF_FOR_ALICE)

    assert (read.status_code, replaced.status_code) == ((200, 200) if may else (403, 403))
    assert (ANSWER_FEEDBACK in store.rows) is may, "a refused caller changes nothing"


async def test_a_caller_nobody_signed_in_manages_nothing(
    client: AsyncClient, store: InMemoryPolicyStore
) -> None:
    read = await client.get(_POLICY_URL)
    replaced = await client.put(_POLICY_URL, json=_OFF_FOR_ALICE)

    assert (read.status_code, replaced.status_code) == (401, 401)
    assert store.rows == {}


async def test_a_policy_nobody_wrote_reads_as_its_code_default(client: AsyncClient) -> None:
    response = await _send(client, "GET", _POLICY_URL, _ADMIN)

    assert response.status_code == 200
    held = response.json()
    assert held["key"] == ANSWER_FEEDBACK
    assert held["policy"] == held["default"] == {"default": True, "rules": []}
    assert (held["version"], held["updated_at"], held["updated_by"]) == ("0", None, None)


async def test_what_a_replacement_answers_is_what_a_read_then_finds(
    client: AsyncClient, store: InMemoryPolicyStore
) -> None:
    sloppy = {
        "default": True,
        "rules": [{"claim": " email ", "value": f" {_ALICE} ", "then": False}],
    }

    replaced = await _send(client, "PUT", _POLICY_URL, _ADMIN, json=sloppy)
    read = await _send(client, "GET", _POLICY_URL, _ADMIN)

    assert replaced.status_code == 200
    answered = replaced.json()
    assert answered["policy"] == _OFF_FOR_ALICE
    assert (answered["updated_at"], answered["updated_by"]) == ("2026-10-09T08:00:00Z", _ADMIN)
    assert read.json() == answered
    assert store.rows[ANSWER_FEEDBACK].value == _OFF_FOR_ALICE


async def test_a_policy_the_application_does_not_know_is_not_found_to_a_manager_only(
    client: AsyncClient, store: InMemoryPolicyStore
) -> None:
    url = "/web/api/runtime-policies/no_such_policy"

    manager = [
        await _send(client, "GET", url, _ADMIN),
        await _send(client, "PUT", url, _ADMIN, json={"default": True}),
    ]
    editor = [
        await _send(client, "GET", url, _ALICE),
        await _send(client, "PUT", url, _ALICE, json={"default": True}),
    ]

    assert [response.status_code for response in manager] == [404, 404]
    assert ANSWER_FEEDBACK in manager[0].json()["detail"]
    assert [response.status_code for response in editor] == [403, 403]
    assert store.rows == {}


@pytest.mark.parametrize(
    "body",
    [{"default": "yes", "rules": []}, ["default"]],
    ids=["a document the policy cannot hold", "a body that is no document"],
)
async def test_a_document_the_policy_cannot_hold_is_refused_and_replaces_nothing(
    client: AsyncClient, store: InMemoryPolicyStore, body: Any
) -> None:
    await _send(client, "PUT", _POLICY_URL, _ADMIN, json=_OFF_FOR_ALICE)

    response = await _send(client, "PUT", _POLICY_URL, _ADMIN, json=body)

    assert response.status_code == 422
    assert store.rows[ANSWER_FEEDBACK].value == _OFF_FOR_ALICE, "what was kept stays"


async def test_a_change_to_the_policy_holds_on_the_very_next_rating_request(
    client: AsyncClient, application: Any
) -> None:
    async def rate(caller: str) -> int:
        return (await _send(client, "PUT", _FEEDBACK_URL, caller, json=_JUDGEMENT)).status_code

    async def retract(caller: str) -> int:
        return (
            await _send(client, "DELETE", _FEEDBACK_URL, caller, params=_RETRACTION)
        ).status_code

    # Nobody edited the policy: everyone is offered feedback.
    assert (await rate(_ALICE), await rate(_BOB)) == (200, 200)

    # Off for one person: she is refused at once when she rates and he is not, but taking back a
    # judgement she gave only removes her own data, so it still works for her.
    assert (await _send(client, "PUT", _POLICY_URL, _ADMIN, json=_OFF_FOR_ALICE)).status_code == 200
    refused = await _send(client, "PUT", _FEEDBACK_URL, _ALICE, json=_JUDGEMENT)
    assert (refused.status_code, refused.json()["detail"]) == (
        403,
        "Answer feedback is turned off for you",
    )
    assert (await retract(_ALICE), await retract(_BOB)) == (204, 204)
    assert await rate(_BOB) == 200
    assert application.answers.feedback.record.await_count == 3, "her rating was never attempted"
    assert application.answers.feedback.retract.await_count == 2, "her judgement is taken back"

    # The other way round: off for everyone but the people a rule turns it on for.
    assert (
        await _send(client, "PUT", _POLICY_URL, _ADMIN, json=_ON_FOR_BOB_ONLY)
    ).status_code == 200
    assert (await rate(_ALICE), await rate(_BOB)) == (403, 200)

    # And back on for everyone, by replacing the document whole.
    assert (
        await _send(client, "PUT", _POLICY_URL, _ADMIN, json={"default": True})
    ).status_code == 200
    assert (await rate(_ALICE), await rate(_BOB)) == (200, 200)


async def test_a_reader_the_policy_turns_feedback_off_for_is_told_so_and_given_no_judgements(
    client: AsyncClient, application: Any
) -> None:
    await _send(client, "PUT", _POLICY_URL, _ADMIN, json=_OFF_FOR_ALICE)

    alice = await _send(client, "GET", _FEEDBACK_URL, _ALICE)
    bob = await _send(client, "GET", _FEEDBACK_URL, _BOB)

    assert alice.json() == {"run_id": RUN_ID, "enabled": False, "feedback": []}
    assert bob.json() == {"run_id": RUN_ID, "enabled": True, "feedback": []}
    application.answers.feedback.given.assert_awaited_once()


async def test_the_bootstrap_tells_each_reader_whether_the_policy_offers_them_feedback(
    client: AsyncClient,
) -> None:
    async def offered(*callers: str) -> tuple[bool, ...]:
        answers = [await _send(client, "GET", _BOOTSTRAP_URL, caller) for caller in callers]
        assert [answer.status_code for answer in answers] == [200] * len(callers)
        return tuple(answer.json()["answer_feedback_enabled"] for answer in answers)

    # Nobody edited the policy: its code default offers it to everyone.
    assert await offered(_ALICE, _BOB, _ADMIN) == (True, True, True)

    # Off for one person, and the very next bootstrap says so.
    await _send(client, "PUT", _POLICY_URL, _ADMIN, json=_OFF_FOR_ALICE)
    assert await offered(_ALICE, _BOB, _ADMIN) == (False, True, True)

    # The other way round: off for everyone but the people a rule turns it on for.
    await _send(client, "PUT", _POLICY_URL, _ADMIN, json=_ON_FOR_BOB_ONLY)
    assert await offered(_ALICE, _BOB, _ADMIN) == (False, True, False)


async def test_a_kept_policy_that_no_longer_validates_is_unavailable_until_an_admin_replaces_it(
    client: AsyncClient, application: Any, store: InMemoryPolicyStore
) -> None:
    unreadable = {"default": True, "rules": [{"claim": "email", "value": _ALICE, "then": "maybe"}]}
    store.rows[ANSWER_FEEDBACK] = StoredPolicy(unreadable, NOW, _ADMIN)

    rated = await _send(client, "PUT", _FEEDBACK_URL, _BOB, json=_JUDGEMENT)
    read = await _send(client, "GET", _POLICY_URL, _ADMIN)
    booted = await _send(client, "GET", _BOOTSTRAP_URL, _BOB)

    # The page still loads, with the thumbs off: a document nobody can read must not take the whole
    # product down, and must not offer what it may have switched off.
    assert booted.status_code == 200
    assert booted.json()["answer_feedback_enabled"] is False

    assert rated.status_code == 503, "never the code default for a document unread"
    assert rated.json()["error_type"] == "unavailable"
    detail = rated.json()["detail"]
    assert ANSWER_FEEDBACK in detail
    assert "rules.0.then" in detail
    assert _ALICE not in detail
    assert "maybe" not in detail
    # The administrator's page still shows the policy, with no document and the reason, so it can be replaced.
    assert read.status_code == 200
    assert read.json()["policy"] is None
    reason = read.json()["unreadable"]
    assert "rules.0.then" in reason
    assert _ALICE not in reason
    assert "maybe" not in reason
    application.answers.feedback.record.assert_not_awaited()

    replaced = await _send(client, "PUT", _POLICY_URL, _ADMIN, json=_OFF_FOR_ALICE)
    rated_again = await _send(client, "PUT", _FEEDBACK_URL, _BOB, json=_JUDGEMENT)

    assert (replaced.status_code, rated_again.status_code) == (200, 200)


async def test_the_bootstrap_offers_each_reader_the_efforts_the_ceiling_leaves_them(
    client: AsyncClient, application: Any
) -> None:
    from tests.support.answer_service import build_answer_service

    # The real offer over the real policies, so what the page is told is what a Run is held to.
    delegate(
        application.answers.runs,
        build_answer_service(policies=application.policies).runs,
        "agent_effort_offer",
    )
    url = f"/web/api/runtime-policies/{AGENT_EFFORT_CEILING}"
    lowered_for_alice = {
        "default": "max",
        "rules": [{"claim": "email", "value": _ALICE, "then": "low"}],
    }

    async def offered(caller: str) -> dict[str, Any]:
        response = await _send(client, "GET", _BOOTSTRAP_URL, caller)
        assert response.status_code == 200
        return response.json()["agent_effort"]

    # Nobody wrote a ceiling: everyone is offered every level the model can express.
    everyone = {"levels": ["low", "high", "max"], "default": None}
    assert (await offered(_ALICE), await offered(_BOB)) == (everyone, everyone)

    # Lowered for one person, and the very next bootstrap says so: she is offered the one level
    # her Answers run at, and the control marks it, since it is what she gets by choosing nothing.
    assert (await _send(client, "PUT", url, _ADMIN, json=lowered_for_alice)).status_code == 200
    assert await offered(_ALICE) == {"levels": ["low"], "default": "low"}
    assert await offered(_BOB) == everyone


async def test_the_bootstrap_still_loads_while_the_ceiling_cannot_be_read(
    client: AsyncClient, store: InMemoryPolicyStore, application: Any
) -> None:
    from tests.support.answer_service import build_answer_service

    delegate(
        application.answers.runs,
        build_answer_service(policies=application.policies).runs,
        "agent_effort_offer",
    )
    store.rows[AGENT_EFFORT_CEILING] = StoredPolicy({"default": "xhigh"}, NOW, _ADMIN)

    booted = await _send(client, "GET", _BOOTSTRAP_URL, _BOB)

    # Nothing is offered, as nothing may be: a submission is refused until the document is
    # replaced, and the page, which does not depend on it, loads.
    assert booted.status_code == 200
    assert booted.json()["agent_effort"] == {"levels": [], "default": None}


# ---------------------------------------------------------------------------
# The policy `standing`: how long an identity kept with no one present is trusted
# ---------------------------------------------------------------------------

_STANDING_URL = f"/web/api/runtime-policies/{STANDING}"


@pytest.mark.parametrize(
    ("caller", "may"),
    [(_ADMIN, True), (_OPERATOR, True), (_ALICE, False)],
    ids=["an administrator", "an operator holding the action", "an editor"],
)
async def test_only_a_manager_reads_or_sets_how_long_an_identity_is_trusted(
    client: AsyncClient, store: InMemoryPolicyStore, caller: str, may: bool
) -> None:
    read = await _send(client, "GET", _STANDING_URL, caller)
    replaced = await _send(client, "PUT", _STANDING_URL, caller, json={"max_age_days": 7})

    assert (read.status_code, replaced.status_code) == ((200, 200) if may else (403, 403))
    assert (STANDING in store.rows) is may, "a caller who may not changes nothing"


async def test_how_long_an_identity_is_trusted_is_thirty_days_until_an_administrator_writes_it(
    client: AsyncClient, store: InMemoryPolicyStore
) -> None:
    unwritten = await _send(client, "GET", _STANDING_URL, _ADMIN)
    replaced = await _send(client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": 7})
    read = await _send(client, "GET", _STANDING_URL, _ADMIN)

    assert unwritten.json()["policy"] == {"max_age_days": 30}
    assert (unwritten.json()["updated_at"], unwritten.json()["updated_by"]) == (None, None)
    assert replaced.json()["policy"] == {"max_age_days": 7}
    # who changed it and when is what the policy keeps of the change
    assert (replaced.json()["updated_at"], replaced.json()["updated_by"]) == (
        "2026-10-09T08:00:00Z",
        _ADMIN,
    )
    assert read.json() == replaced.json()
    assert store.rows[STANDING].value == {"max_age_days": 7}


@pytest.mark.parametrize(
    "body",
    [
        {"max_age_days": 7, "rules": [{"claim": "email", "value": _ALICE, "then": 1}]},
        {"max_age_days": 7, "rules": []},
        {"default": 7, "rules": []},
    ],
    ids=["a rule for one person", "an empty list of rules", "the shape of a targeted policy"],
)
async def test_the_policy_takes_no_rules_and_says_why(
    client: AsyncClient, store: InMemoryPolicyStore, body: Any
) -> None:
    await _send(client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": 14})

    response = await _send(client, "PUT", _STANDING_URL, _ADMIN, json=body)

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "takes no rules" in detail and "no caller to tell apart" in detail
    assert _ALICE not in detail, "a refusal never repeats what was submitted"
    assert store.rows[STANDING].value == {"max_age_days": 14}, "what was kept stays"


@pytest.mark.parametrize(
    "days", [0, -1, 3_651, "30", 30.5, True, None], ids=lambda value: repr(value)
)
async def test_a_number_of_days_the_policy_cannot_hold_is_refused_naming_the_field(
    client: AsyncClient, store: InMemoryPolicyStore, days: Any
) -> None:
    response = await _send(client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": days})

    assert response.status_code == 422
    assert "max_age_days" in response.json()["detail"]
    assert STANDING not in store.rows


async def test_a_field_the_policy_does_not_have_is_refused(
    client: AsyncClient, store: InMemoryPolicyStore
) -> None:
    response = await _send(
        client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": 7, "days": 7}
    )

    assert response.status_code == 422 and "days" in response.json()["detail"]
    assert STANDING not in store.rows


# ---------------------------------------------------------------------------
# The administrator's page: every policy listed, written on the version read, and its history
# ---------------------------------------------------------------------------

_LIST_URL = "/web/api/runtime-policies"
_ALL = (
    "answer_feedback",
    "agent_effort_ceiling",
    "active_answer_runs",
    "sandbox_egress",
    "standing",
)


def _versions(body: dict[str, Any]) -> dict[str, str]:
    return {item["key"]: item["version"] for item in body["policies"]}


@pytest.mark.parametrize(
    ("caller", "status"),
    [(_ADMIN, 200), (_OPERATOR, 200), (_ALICE, 403)],
    ids=["an administrator", "an operator holding the action", "an editor"],
)
async def test_only_a_manager_lists_the_policies_or_reads_their_history(
    client: AsyncClient, caller: str, status: int
) -> None:
    listed = await _send(client, "GET", _LIST_URL, caller)
    history = await _send(client, "GET", f"{_POLICY_URL}/changes", caller)

    assert (listed.status_code, history.status_code) == (status, status)
    if status == 403:
        assert "policies" not in listed.json()
        assert "changes" not in history.json()


async def test_a_caller_nobody_signed_in_lists_nothing(client: AsyncClient) -> None:
    assert (await client.get(_LIST_URL)).status_code == 401
    assert (await client.get(f"{_POLICY_URL}/changes")).status_code == 401


async def test_the_list_holds_every_policy_the_application_registers_with_what_a_form_needs(
    client: AsyncClient,
) -> None:
    from dlightrag.application.policies.service import POLICIES

    response = await _send(client, "GET", _LIST_URL, _ADMIN)

    assert response.status_code == 200
    listed = {item["key"]: item for item in response.json()["policies"]}
    assert list(listed) == list(POLICIES), "the page is drawn from the registry, in its order"
    for key, item in listed.items():
        assert item["title"] and item["description"], key
        assert item["policy"] == item["default"], f"{key} is unwritten, so it holds its default"
        assert (item["updated_at"], item["updated_by"], item["version"]) == (None, None, "0")
        assert item["targeted"] is POLICIES[key].targeted
        assert item["shape"]["kind"] == ("targeted" if item["targeted"] else "object")
        assert item["unreadable"] is None
    assert listed[STANDING]["shape"]["fields"][0]["shape"] == {
        "kind": "integer",
        "minimum": 1,
        "maximum": 3650,
    }
    assert listed[ANSWER_FEEDBACK]["shape"]["value"] == {"kind": "boolean"}


async def test_a_policy_the_application_adds_is_on_the_list_with_a_form_and_no_other_change(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import MappingProxyType

    from pydantic import BaseModel, ConfigDict, Field

    from dlightrag.application.policies import service

    class _Fresh(BaseModel):
        model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

        enabled: bool = Field(default=False, title="Enabled", description="A new switch.")
        burst: int = Field(default=3, ge=1, le=9, title="Burst", description="A new number.")

    fresh = service.Policy(
        "a_fresh_policy",
        _Fresh,
        _Fresh(),
        service._words(("A fresh policy", "It is new."), ("全新策略", "它是新的。")),
    )
    monkeypatch.setattr(
        service, "POLICIES", MappingProxyType({**service.POLICIES, fresh.key: fresh})
    )

    listed = (await _send(client, "GET", _LIST_URL, _ADMIN)).json()["policies"]
    in_chinese = (await _send(client, "GET", f"{_LIST_URL}?locale=zh", _ADMIN)).json()["policies"]
    replaced = await _send(
        client, "PUT", f"{_LIST_URL}/a_fresh_policy", _ADMIN, json={"enabled": True, "burst": 4}
    )

    item = next(item for item in listed if item["key"] == "a_fresh_policy")
    assert (item["title"], item["policy"]) == ("A fresh policy", {"enabled": False, "burst": 3})
    assert [field["shape"] for field in item["shape"]["fields"]] == [
        {"kind": "boolean"},
        {"kind": "integer", "minimum": 1, "maximum": 9},
    ]
    assert next(i for i in in_chinese if i["key"] == "a_fresh_policy")["title"] == "全新策略"
    assert replaced.status_code == 200
    assert replaced.json()["policy"] == {"enabled": True, "burst": 4}


async def test_the_words_come_in_the_language_asked_for_and_in_english_otherwise(
    client: AsyncClient,
) -> None:
    async def title(locale: str) -> str:
        response = await _send(client, "GET", f"{_STANDING_URL}?locale={locale}", _ADMIN)
        assert response.status_code == 200
        return response.json()["title"]

    english = await title("en")
    assert await title("zh") != english
    assert await title("zh-Hans") == await title("zh") != english
    assert await title("fr") == english, "a language the web does not speak reads in English"


async def test_what_a_change_does_at_once_is_said_by_the_policy_that_has_one(
    client: AsyncClient,
) -> None:
    listed = {
        item["key"]: item
        for item in (await _send(client, "GET", f"{_LIST_URL}?locale=en", _ADMIN)).json()[
            "policies"
        ]
    }

    assert "Schedule" in listed[STANDING]["consequence"]
    assert "stops" in listed[STANDING]["consequence"]
    assert listed[ANSWER_FEEDBACK]["consequence"]


async def test_a_write_on_the_version_read_succeeds_and_names_the_next_one(
    client: AsyncClient, store: InMemoryPolicyStore
) -> None:
    read = (await _send(client, "GET", _STANDING_URL, _ADMIN)).json()
    first = await _send(
        client,
        "PUT",
        _STANDING_URL,
        _ADMIN,
        json={"max_age_days": 7},
        headers={"If-Match": read["version"]},
    )
    second = await _send(
        client,
        "PUT",
        _STANDING_URL,
        _ADMIN,
        json={"max_age_days": 9},
        headers={"If-Match": first.json()["version"]},
    )

    assert (first.status_code, second.status_code) == (200, 200)
    assert first.json()["version"] != "0" != second.json()["version"] != first.json()["version"]
    assert store.rows[STANDING].value == {"max_age_days": 9}


async def test_a_write_on_a_version_someone_has_written_since_is_refused_and_changes_nothing(
    client: AsyncClient, store: InMemoryPolicyStore
) -> None:
    read = (await _send(client, "GET", _STANDING_URL, _ADMIN)).json()
    # Another administrator writes first, from the same read.
    other = await _send(
        client,
        "PUT",
        _STANDING_URL,
        _OPERATOR,
        json={"max_age_days": 3},
        headers={"If-Match": read["version"]},
    )
    late = await _send(
        client,
        "PUT",
        _STANDING_URL,
        _ADMIN,
        json={"max_age_days": 90},
        headers={"If-Match": read["version"]},
    )

    assert other.status_code == 200
    assert late.status_code == 409
    assert late.json()["error_type"] == "conflict"
    assert _OPERATOR in late.json()["detail"], "it says who wrote since"
    assert store.rows[STANDING].value == {"max_age_days": 3}, "the earlier write stands"
    assert [change.changed_by for change in store.changes[STANDING]] == [_OPERATOR]
    # What the page then shows of the policy is what the other wrote, on the version to write over.
    now = (await _send(client, "GET", _STANDING_URL, _ADMIN)).json()
    assert (now["policy"], now["updated_by"]) == ({"max_age_days": 3}, _OPERATOR)
    retried = await _send(
        client,
        "PUT",
        _STANDING_URL,
        _ADMIN,
        json={"max_age_days": 90},
        headers={"If-Match": now["version"]},
    )
    assert retried.status_code == 200


async def test_a_write_that_names_no_version_replaces_what_is_there(
    client: AsyncClient, store: InMemoryPolicyStore
) -> None:
    await _send(client, "PUT", _STANDING_URL, _OPERATOR, json={"max_age_days": 3})

    unconditional = await _send(client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": 90})

    assert unconditional.status_code == 200
    assert store.rows[STANDING].value == {"max_age_days": 90}


async def test_a_policy_nobody_wrote_is_written_once_by_the_first_of_two_writers(
    client: AsyncClient, store: InMemoryPolicyStore
) -> None:
    first = await _send(
        client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": 7}, headers={"If-Match": "0"}
    )
    second = await _send(
        client, "PUT", _STANDING_URL, _OPERATOR, json={"max_age_days": 8}, headers={"If-Match": "0"}
    )

    assert (first.status_code, second.status_code) == (200, 409)
    assert store.rows[STANDING].value == {"max_age_days": 7}


async def test_a_refused_document_keeps_no_change_and_leaves_the_version_where_it_was(
    client: AsyncClient, store: InMemoryPolicyStore
) -> None:
    before = (await _send(client, "GET", _STANDING_URL, _ADMIN)).json()["version"]

    refused = await _send(
        client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": 0}, headers={"If-Match": before}
    )

    assert refused.status_code == 422
    assert "max_age_days" in refused.json()["detail"], "the field it is about is named"
    assert STANDING not in store.rows
    assert STANDING not in store.changes
    assert (await _send(client, "GET", _STANDING_URL, _ADMIN)).json()["version"] == before


async def test_every_write_is_kept_with_who_when_and_the_documents_before_and_after(
    client: AsyncClient,
) -> None:
    await _send(client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": 7})
    await _send(client, "PUT", _STANDING_URL, _OPERATOR, json={"max_age_days": 14})

    history = await _send(client, "GET", f"{_STANDING_URL}/changes", _ADMIN)

    assert history.status_code == 200
    assert history.json() == {
        "changes": [
            {
                "change_id": 2,
                "changed_at": "2026-10-09T08:01:00Z",
                "changed_by": _OPERATOR,
                "previous": {"max_age_days": 7},
                "value": {"max_age_days": 14},
            },
            {
                "change_id": 1,
                "changed_at": "2026-10-09T08:00:00Z",
                "changed_by": _ADMIN,
                "previous": {"max_age_days": 30},  # the code default held until the first write
                "value": {"max_age_days": 7},
            },
        ],
        "next_before": None,
    }


async def test_the_history_answers_the_newest_changes_and_no_more_than_asked(
    client: AsyncClient,
) -> None:
    for days in (2, 3, 4):
        await _send(client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": days})

    newest_two = await _send(client, "GET", f"{_STANDING_URL}/changes?limit=2", _ADMIN)
    too_many = await _send(client, "GET", f"{_STANDING_URL}/changes?limit=101", _ADMIN)

    assert [change["value"]["max_age_days"] for change in newest_two.json()["changes"]] == [4, 3]
    assert too_many.status_code == 422


async def test_the_history_of_a_policy_the_application_does_not_know_is_not_found(
    client: AsyncClient,
) -> None:
    response = await _send(client, "GET", f"{_LIST_URL}/no_such_policy/changes", _ADMIN)

    assert response.status_code == 404


async def test_the_bootstrap_offers_the_policies_page_only_to_a_manager(
    client: AsyncClient,
) -> None:
    async def offered(caller: str) -> bool:
        response = await _send(client, "GET", _BOOTSTRAP_URL, caller)
        assert response.status_code == 200
        return response.json()["can_manage_runtime_policies"]

    assert (await offered(_ADMIN), await offered(_OPERATOR), await offered(_ALICE)) == (
        True,
        True,
        False,
    )


async def test_a_policy_with_a_word_for_nothing_gives_it_in_the_language_asked_for(
    client: AsyncClient,
) -> None:
    async def shape_of_value(locale: str) -> dict[str, Any]:
        response = await _send(
            client, "GET", f"{_LIST_URL}/active_answer_runs?locale={locale}", _ADMIN
        )
        return response.json()["shape"]["value"]

    assert (await shape_of_value("en"))["none_label"] == "no limit"
    assert (await shape_of_value("zh"))["none_label"] == "不限"
    ceiling = await _send(client, "GET", f"{_LIST_URL}/agent_effort_ceiling", _ADMIN)
    assert "none_label" not in ceiling.json()["shape"]["value"], (
        "a value that is never nothing has no word for it"
    )


async def test_a_write_answers_with_the_state_it_wrote_and_not_one_a_later_writer_made(
    client: AsyncClient, store: InMemoryPolicyStore
) -> None:
    """The version in the answer is the one the page writes on next: it names what was saved, so a write
    by someone else a moment later is met as a conflict and not silently written over."""

    def someone_writes_after(key: str) -> None:
        store.after_write = None
        store.rows[key] = StoredPolicy({"max_age_days": 99}, NOW, _OPERATOR)

    store.after_write = someone_writes_after

    written = await _send(client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": 7})

    assert written.json()["policy"] == {"max_age_days": 7}
    assert written.json()["updated_by"] == _ADMIN
    retried = await _send(
        client,
        "PUT",
        _STANDING_URL,
        _ADMIN,
        json={"max_age_days": 8},
        headers={"If-Match": written.json()["version"]},
    )
    assert retried.status_code == 409


async def test_the_history_is_read_a_page_at_a_time_to_the_oldest_change_kept(
    client: AsyncClient,
) -> None:
    for days in range(1, 6):
        await _send(client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": days})
    url = f"{_STANDING_URL}/changes"

    async def page(**params: int) -> dict[str, Any]:
        response = await _send(client, "GET", url, _ADMIN, params=params)
        assert response.status_code == 200
        return response.json()

    first = await page(limit=2)
    second = await page(limit=2, before=first["next_before"])
    third = await page(limit=2, before=second["next_before"])

    days = lambda body: [change["value"]["max_age_days"] for change in body["changes"]]  # noqa: E731
    assert (days(first), days(second), days(third)) == ([5, 4], [3, 2], [1])
    assert first["next_before"] == first["changes"][-1]["change_id"]
    assert third["next_before"] is None, "the oldest change kept ends the walk"
    assert (await page(limit=5))["next_before"] is None, "a page that holds all of it has no next"
    assert (await _send(client, "GET", url, _ADMIN, params={"before": 0})).status_code == 422


async def test_a_write_between_two_pages_shifts_neither(client: AsyncClient) -> None:
    for days in range(1, 5):
        await _send(client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": days})
    url = f"{_STANDING_URL}/changes"
    first = (await _send(client, "GET", url, _ADMIN, params={"limit": 2})).json()

    await _send(client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": 99})
    second = (
        await _send(client, "GET", url, _ADMIN, params={"limit": 2, "before": first["next_before"]})
    ).json()

    assert [c["value"]["max_age_days"] for c in first["changes"]] == [4, 3]
    assert [c["value"]["max_age_days"] for c in second["changes"]] == [2, 1], (
        "no change shown twice, none skipped"
    )


async def test_restoring_the_default_deletes_the_stored_document_and_the_policy_follows_the_code(
    client: AsyncClient, store: InMemoryPolicyStore
) -> None:
    await _send(client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": 7})
    read = (await _send(client, "GET", _STANDING_URL, _ADMIN)).json()

    restored = await _send(
        client, "DELETE", _STANDING_URL, _OPERATOR, headers={"If-Match": read["version"]}
    )

    assert restored.status_code == 200
    body = restored.json()
    # Shown as the default it follows: never written, or restored, it is the same thing.
    assert body["policy"] == body["default"] == {"max_age_days": 30}
    assert (body["version"], body["updated_by"], body["updated_at"]) == ("0", None, None)
    assert STANDING not in store.rows, (
        "nothing is stored: a default the code changes later reaches it"
    )
    history = (await _send(client, "GET", f"{_STANDING_URL}/changes", _ADMIN)).json()["changes"]
    assert history[0]["changed_by"] == _OPERATOR
    assert history[0]["previous"] == {"max_age_days": 7} and history[0]["value"] is None


async def test_restoring_a_policy_that_holds_nothing_changes_nothing_and_records_nothing(
    client: AsyncClient, store: InMemoryPolicyStore
) -> None:
    restored = await _send(client, "DELETE", _STANDING_URL, _ADMIN, headers={"If-Match": "0"})

    assert restored.status_code == 200 and restored.json()["version"] == "0"
    assert store.changes.get(STANDING, []) == []


async def test_a_restore_on_a_version_someone_has_written_since_is_refused_and_changes_nothing(
    client: AsyncClient, store: InMemoryPolicyStore
) -> None:
    read = (await _send(client, "GET", _STANDING_URL, _ADMIN)).json()
    await _send(client, "PUT", _STANDING_URL, _OPERATOR, json={"max_age_days": 3})

    late = await _send(
        client, "DELETE", _STANDING_URL, _ADMIN, headers={"If-Match": read["version"]}
    )

    assert late.status_code == 409
    assert store.rows[STANDING].value == {"max_age_days": 3}


async def test_only_a_manager_restores_a_policy(client: AsyncClient) -> None:
    assert (await _send(client, "DELETE", _STANDING_URL, _ALICE)).status_code == 403


async def test_the_first_write_after_a_restore_records_the_code_default_as_what_it_replaced(
    client: AsyncClient,
) -> None:
    await _send(client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": 7})
    await _send(client, "DELETE", _STANDING_URL, _ADMIN)
    await _send(client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": 9})

    history = (await _send(client, "GET", f"{_STANDING_URL}/changes", _ADMIN)).json()["changes"]

    assert [(c["previous"], c["value"]) for c in history] == [
        ({"max_age_days": 30}, {"max_age_days": 9}),
        ({"max_age_days": 7}, None),
        ({"max_age_days": 30}, {"max_age_days": 7}),
    ]


async def test_where_there_are_no_access_rules_the_list_says_every_signed_in_user_may_change_them(
    client: AsyncClient, application: Any
) -> None:
    from dlightrag.application.access.control import AllowAllAccessControl

    ruled = await _send(client, "GET", "/web/api/runtime-policies", _ADMIN)
    assert ruled.json()["access_note"] is None

    application.access_control = AllowAllAccessControl()
    open_to_all_en = await _send(client, "GET", "/web/api/runtime-policies?locale=en", _ADMIN)
    open_to_all_zh = await _send(client, "GET", "/web/api/runtime-policies?locale=zh", _ADMIN)

    assert "no access rules" in open_to_all_en.json()["access_note"]
    assert "every signed-in user" in open_to_all_en.json()["access_note"]
    assert "没有配置访问规则" in open_to_all_zh.json()["access_note"]


async def test_a_write_and_a_restore_answer_in_the_language_they_were_asked_in(
    client: AsyncClient,
) -> None:
    written = await _send(
        client, "PUT", f"{_STANDING_URL}?locale=zh", _ADMIN, json={"max_age_days": 7}
    )
    restored = await _send(client, "DELETE", f"{_STANDING_URL}?locale=zh", _ADMIN)
    english = await _send(client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": 8})

    assert written.json()["title"] == "人不在场时对已保存身份的信任期"
    assert restored.json()["title"] == "人不在场时对已保存身份的信任期"
    assert english.json()["title"] == "Trust in an identity kept while its person is away"


async def test_the_version_is_taken_quoted_or_not_on_a_write_and_a_restore(
    client: AsyncClient, store: InMemoryPolicyStore
) -> None:
    first = (await _send(client, "PUT", _STANDING_URL, _ADMIN, json={"max_age_days": 7})).json()

    quoted = await _send(
        client,
        "PUT",
        _STANDING_URL,
        _ADMIN,
        json={"max_age_days": 8},
        headers={"If-Match": f'"{first["version"]}"'},
    )
    restored = await _send(
        client,
        "DELETE",
        _STANDING_URL,
        _ADMIN,
        headers={"If-Match": f'  "{quoted.json()["version"]}"  '},
    )

    assert (quoted.status_code, restored.status_code) == (200, 200)
    assert STANDING not in store.rows


async def test_the_history_never_asks_the_store_for_more_than_a_page_of_the_most_it_keeps(
    store: InMemoryPolicyStore,
) -> None:
    asked: list[int] = []
    inner = store.read_runtime_policy_changes

    async def spy(key: str, limit: int, before: int | None = None) -> Any:
        asked.append(limit)
        return await inner(key, limit, before)

    store.read_runtime_policy_changes = spy  # type: ignore[method-assign]
    policies = RuntimePolicies(store=store)

    await policies.changes(STANDING, 100_000)
    await policies.changes(STANDING, 0)

    # The most it keeps, and one more to know there is a next page; and at least one.
    assert asked == [101, 2]
