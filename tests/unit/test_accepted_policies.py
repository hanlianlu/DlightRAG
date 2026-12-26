# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Runtime Policy values a Run is accepted under are kept with it, and a Run nobody submits takes them.

A rule can tighten what a caller's Runs may do (the highest agent effort, how many Answers they may have
working, how far the sandbox reaches). Read for no one, those policies give the defaults, which are the widest
values a rule can tighten, so the Runs a person did not submit (a message the reader queued, a goal's next round,
a turn a message woke) are accepted under the values the Run they continue was accepted under (ADR 0042).
"""

from __future__ import annotations

import datetime
from types import SimpleNamespace
from typing import Any

import pytest

from dlightrag.application.access.principal import UserContext
from dlightrag.application.answer.accepted_policies import (
    POLICIES_KEY,
    AcceptedPolicies,
    accepted_under,
    narrowest,
)
from dlightrag.application.answer.records.envelope import accepted_input_envelope
from dlightrag.application.policies.service import (
    ACTIVE_ANSWER_RUNS,
    AGENT_EFFORT_CEILING,
    SANDBOX_EGRESS,
    RuntimePolicies,
)
from tests.support.answer_service import (
    ANSWER_OWNER,
    FakeRunStore,
    answer_run_request,
    build_answer_service,
)
from tests.support.policy_store import InMemoryPolicyStore
from tests.support.standing import utc_now

TIGHTENED = AcceptedPolicies(effort_ceiling="low", active_run_limit=1, sandbox_egress="allowlist")
WIDE = AcceptedPolicies(effort_ceiling="max", active_run_limit=None, sandbox_egress="open")
RESTRICTED = SimpleNamespace(user_id="rita", auth_mode="jwt", claims={"group": "restricted"})


def rule(then: Any) -> dict[str, Any]:
    return {"claim": "group", "value": "restricted", "then": then}


async def tightening(policies: RuntimePolicies) -> None:
    """Rules that tighten every policy a Run is accepted under for the restricted group."""
    await policies.write(AGENT_EFFORT_CEILING, {"default": "max", "rules": [rule("low")]}, "admin")
    await policies.write(ACTIVE_ANSWER_RUNS, {"default": None, "rules": [rule(1)]}, "admin")
    await policies.write(SANDBOX_EGRESS, {"default": "open", "rules": [rule("allowlist")]}, "admin")


async def widening(policies: RuntimePolicies) -> None:
    """What an administrator writes later: nothing is tightened for anyone any more."""
    for key, default in (
        (AGENT_EFFORT_CEILING, "max"),
        (ACTIVE_ANSWER_RUNS, None),
        (SANDBOX_EGRESS, "open"),
    ):
        await policies.write(key, {"default": default, "rules": []}, "admin")


def accepting() -> tuple[Any, FakeRunStore, RuntimePolicies]:
    policies = RuntimePolicies(store=InMemoryPolicyStore())
    store = FakeRunStore()
    return build_answer_service(store=store, policies=policies), store, policies


def values_of(row: dict[str, Any]) -> AcceptedPolicies | None:
    return AcceptedPolicies.from_json(row["prepared_input"][POLICIES_KEY])


def test_a_record_that_cannot_be_read_whole_is_read_as_none_and_never_filled_from_a_default() -> (
    None
):
    assert AcceptedPolicies.from_json(TIGHTENED.as_json()) == TIGHTENED
    assert AcceptedPolicies.from_json(WIDE.as_json()) == WIDE
    good = TIGHTENED.as_json()
    for broken in (
        None,
        "low",
        {},
        {**good, "effort_ceiling": "medium"},
        {**good, "effort_ceiling": None},
        {**good, "sandbox_egress": "closed"},
        {**good, "sandbox_egress": None},
        {**good, "active_run_limit": 0},
        {**good, "active_run_limit": True},
        {**good, "active_run_limit": "1"},
        {k: v for k, v in good.items() if k != "active_run_limit"},
    ):
        assert AcceptedPolicies.from_json(broken) is None, broken


def test_the_accepted_input_a_run_outlives_its_execution_by_keeps_the_values() -> None:
    kept = accepted_input_envelope({"query": "q", POLICIES_KEY: TIGHTENED.as_json()})
    none = accepted_input_envelope({"query": "q"})

    assert AcceptedPolicies.from_json(kept[POLICIES_KEY]) == TIGHTENED
    assert POLICIES_KEY not in none


async def test_a_run_a_person_submits_is_accepted_under_what_the_rules_say_and_keeps_it() -> None:
    service, store, policies = accepting()
    await tightening(policies)

    await service.runs.create(
        request=answer_run_request(), owner_id=ANSWER_OWNER, caller=RESTRICTED
    )
    await service.runs.create(request=answer_run_request(), owner_id=ANSWER_OWNER, caller=None)

    restricted, anyone = store.created
    assert values_of(restricted) == TIGHTENED and values_of(anyone) == WIDE
    # What the Run executes with is the same fact, and what survives it is the accepted input.
    prepared = restricted["prepared_input"]
    assert (prepared["effort_ceiling"], prepared["sandbox_egress"]) == ("low", "allowlist")
    envelope = restricted["envelope"]
    assert envelope.active_run_limit == 1
    assert AcceptedPolicies.from_json(envelope.accepted_input[POLICIES_KEY]) == TIGHTENED


async def test_a_run_nobody_submits_is_accepted_under_the_values_it_is_given_and_not_under_what_the_rules_say_now() -> (
    None
):
    service, store, policies = accepting()
    await tightening(policies)
    await widening(policies)  # an administrator relaxes everything after the person's Run

    await service.runs.create(
        request=answer_run_request(), owner_id=ANSWER_OWNER, caller=None, policies=TIGHTENED
    )
    await service.runs.create(request=answer_run_request(), owner_id=ANSWER_OWNER, caller=None)

    inherited, defaulted = store.created
    assert values_of(inherited) == TIGHTENED
    assert (
        inherited["prepared_input"]["effort_ceiling"],
        inherited["prepared_input"]["sandbox_egress"],
    ) == (
        "low",
        "allowlist",
    )
    assert inherited["envelope"].active_run_limit == 1
    # Without them it would have been the defaults, which is what the three paths used to take.
    assert values_of(defaulted) == WIDE and defaulted["envelope"].active_run_limit is None


async def test_the_values_a_run_carries_are_the_next_ones_the_chain_does_not_widen() -> None:
    service, store, policies = accepting()
    await tightening(policies)
    await service.runs.create(
        request=answer_run_request(), owner_id=ANSWER_OWNER, caller=RESTRICTED
    )
    await widening(policies)

    first = values_of(store.created[0])
    assert first is not None
    await service.runs.create(
        request=answer_run_request(), owner_id=ANSWER_OWNER, caller=None, policies=first
    )
    second = values_of(store.created[1])
    assert second is not None
    await service.runs.create(
        request=answer_run_request(), owner_id=ANSWER_OWNER, caller=None, policies=second
    )

    assert [values_of(row) for row in store.created] == [TIGHTENED, TIGHTENED, TIGHTENED]


async def test_a_policy_that_cannot_be_read_still_refuses_a_run_a_person_submits() -> None:
    from dlightrag.application.policies.service import PolicyUnreadableError

    service, _store, policies = accepting()
    await policies.write(SANDBOX_EGRESS, {"default": "open", "rules": []}, "admin")
    policies._store.rows[SANDBOX_EGRESS] = SimpleNamespace(  # type: ignore[attr-defined,assignment]  # noqa: SLF001
        value={"default": "sideways"}, updated_at=None, updated_by="x"
    )

    with pytest.raises(PolicyUnreadableError):
        await service.runs.create(
            request=answer_run_request(), owner_id=ANSWER_OWNER, caller=RESTRICTED
        )


# ---------------------------------------------------------------------------
# What the access rules looked at, kept with the values, and asked again by a Run nobody submits
# ---------------------------------------------------------------------------


class FinanceRules:
    """The access rules of a deployment where one claim reads one workspace: ``group=finance`` reads
    ``finance``. ``rules`` is what is in force now, ``seen`` is who they were asked of."""

    def __init__(self, *, rules: dict[str, set[str]]) -> None:
        self.rules = rules
        self.asked: list[tuple[dict[str, Any], str, tuple[str, ...]]] = []
        #: ``(group, workspaces)`` of each person's submission the rules were asked about.
        self.required: list[tuple[Any, tuple[str, ...]]] = []

    async def require_query(self, caller: Any, /, *, workspaces: Any) -> None:
        self.required.append((getattr(caller, "claims", {}).get("group"), tuple(workspaces)))

    async def standing(self, caller: Any, /, *, confirmed_at: Any = None) -> dict[str, Any]:
        claims = getattr(caller, "claims", {})
        kept = {"group": claims["group"]} if "group" in claims else {}
        return {"auth_mode": "jwt", "claims": kept, "confirmed_at": confirmed_at}

    async def readable(self, standing: Any, /, *, owner_id: str, workspaces: Any) -> list[str]:
        self.asked.append((dict(standing), owner_id, tuple(workspaces)))
        group = standing["claims"].get("group")
        return [w for w in workspaces if w in self.rules.get(group, set())]


def accepting_under(rules: FinanceRules) -> tuple[Any, FakeRunStore]:
    store = FakeRunStore()
    return build_answer_service(store=store, access=rules), store


def standing_of(row: dict[str, Any]) -> dict[str, Any]:
    kept = AcceptedPolicies.from_json(row["prepared_input"][POLICIES_KEY])
    assert kept is not None
    return dict(kept.standing)


def test_the_standing_a_record_keeps_is_read_back_and_a_record_without_one_is_not_read() -> None:
    kept = AcceptedPolicies(
        effort_ceiling="low", active_run_limit=1, sandbox_egress="allowlist",
        standing={"auth_mode": "jwt", "claims": {"group": "finance"}},
    )  # fmt: skip
    assert AcceptedPolicies.from_json(kept.as_json()) == kept
    assert AcceptedPolicies.from_json({**TIGHTENED.as_json(), "standing": {}}) == TIGHTENED
    without = {k: v for k, v in kept.as_json().items() if k != "standing"}
    for broken in (
        without,
        {**kept.as_json(), "standing": None},
        {**kept.as_json(), "standing": "x"},
    ):
        assert AcceptedPolicies.from_json(broken) is None, broken


async def test_a_run_a_person_submits_keeps_what_the_rules_look_at_of_them_and_asks_nothing() -> (
    None
):
    rules = FinanceRules(
        rules={}
    )  # no rule reads anything: a person's workspaces were authorized before
    service, store = accepting_under(rules)

    await service.runs.create(
        request=answer_run_request(),
        owner_id=ANSWER_OWNER,
        caller=SimpleNamespace(
            user_id="rita", auth_mode="jwt", claims={"group": "finance", "sub": "x"}
        ),
    )

    assert standing_of(store.created[0]) == {
        "auth_mode": "jwt",
        "claims": {"group": "finance"},
        "confirmed_at": None,
    }
    # Whether they may query is asked of the rules at the one acceptance, whichever transport named the
    # workspaces; what they look at of the person is not asked again (``readable`` is for a Run nobody submits).
    assert rules.required == [("finance", tuple(answer_run_request().workspaces))]
    assert rules.asked == []


async def test_a_run_nobody_submits_reads_the_workspaces_the_rules_still_give_its_owner() -> None:
    rules = FinanceRules(rules={"finance": {"finance", "legal"}})
    service, store = accepting_under(rules)
    standing = {"auth_mode": "jwt", "claims": {"group": "finance"}}
    inherited = AcceptedPolicies("low", 1, "allowlist", standing=standing)

    await service.runs.create(
        request=answer_run_request(workspaces=("finance", "legal", "hr")),
        owner_id=ANSWER_OWNER, caller=None, policies=inherited,
    )  # fmt: skip

    # Asked now, of what was seen, for the owner (whose creations count): hr is not theirs to read.
    assert rules.asked == [(standing, ANSWER_OWNER, ("finance", "legal", "hr"))]
    assert store.created[0]["prepared_input"]["workspaces"] == ["finance", "legal"]
    assert standing_of(store.created[0]) == standing, "the chain carries what was seen, not more"


async def test_a_rule_withdrawn_since_reaches_a_run_nobody_submits_and_none_is_started() -> None:
    from dlightrag.application.errors import WorkspaceAccessRevokedError

    rules = FinanceRules(rules={"finance": {"finance"}})
    service, store = accepting_under(rules)
    inherited = AcceptedPolicies(
        "low", 1, "allowlist", standing={"auth_mode": "jwt", "claims": {"group": "finance"}}
    )
    rules.rules.clear()  # the administrator withdrew the rule after the person's Run

    with pytest.raises(WorkspaceAccessRevokedError):
        await service.runs.create(
            request=answer_run_request(), owner_id=ANSWER_OWNER, caller=None, policies=inherited
        )

    assert store.created == []


async def test_a_keyed_replay_of_an_accepted_run_is_answered_whatever_the_rules_say_now() -> None:
    from dlightrag.engine.runtime.records import RunCreation
    from tests.support.answer_service import run_record

    rules = FinanceRules(rules={})  # nothing reads anything now
    replayed = RunCreation(run=run_record(status="running"), replayed=True)
    store = FakeRunStore(replay=replayed)
    service = build_answer_service(store=store, access=rules)
    inherited = AcceptedPolicies(
        "low", 1, "allowlist", standing={"auth_mode": "jwt", "claims": {"group": "finance"}}
    )

    again = await service.runs.create(
        request=answer_run_request(), owner_id=ANSWER_OWNER, caller=None, policies=inherited,
        idempotency_key="k",
    )  # fmt: skip

    assert again.replayed is True and again.run.run_id == replayed.run.run_id
    assert rules.asked == [] and store.created == []


async def test_a_deployment_with_no_access_rules_records_nothing_and_narrows_nothing() -> None:
    service, store, _policies = accepting()

    await service.runs.create(
        request=answer_run_request(workspaces=("finance", "legal")), owner_id=ANSWER_OWNER,
        caller=None, policies=WIDE,
    )  # fmt: skip

    assert store.created[0]["prepared_input"]["workspaces"] == ["finance", "legal"]
    assert standing_of(store.created[0]) == {}


# ---------------------------------------------------------------------------
# How long a Run nobody submits is trusted on what was seen of its person (the Runtime Policy standing)
# ---------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = datetime.datetime(2026, 12, 1, 9, 0, tzinfo=datetime.UTC)

    async def __call__(self) -> datetime.datetime:
        return self.now

    def later(self, **delta: float) -> None:
        self.now += datetime.timedelta(**delta)


PERSON = UserContext(user_id="fiona", auth_mode="jwt", claims={"iss": "https://t", "group": "g"})


def aging(days: int = 30) -> tuple[Any, FakeRunStore, Clock, Any]:
    """The real access control under a clock the test moves, with one rule that reads ``finance``."""
    from dlightrag.application.access.control import (
        AccessRule,
        AccessSettings,
        access_control_from_settings,
    )
    from tests.support.standing import age_of

    class Creators:
        async def workspace_creators(self, workspaces: Any) -> dict[str, str]:
            return {}

    clock = Clock()
    control = access_control_from_settings(
        AccessSettings(
            rules=(
                AccessRule(
                    claim="group", value="g", workspaces=("finance",), actions=("workspace.query",)
                ),
            ),
        ),
        creators=Creators(),
        clock=clock,
        standing_age=age_of(days),
    )
    store = FakeRunStore()
    return build_answer_service(store=store, access=control), store, clock, control


def kept_by(row: dict[str, Any]) -> AcceptedPolicies:
    kept = AcceptedPolicies.from_json(row["prepared_input"][POLICIES_KEY])
    assert kept is not None
    return kept


async def automatic(service: Any, after: dict[str, Any]) -> dict[str, Any]:
    """A Run nobody submits, accepted under what the Run before it kept; the row it left."""
    before = kept_by(after)
    await service.runs.create(
        request=answer_run_request(), owner_id=ANSWER_OWNER, caller=None, policies=before
    )
    return after


async def test_a_run_nobody_submits_is_refused_once_what_was_seen_of_its_person_is_too_old() -> (
    None
):
    from dlightrag.application.errors import StandingExpiredError

    service, store, clock, _control = aging()
    await service.runs.create(request=answer_run_request(), owner_id=ANSWER_OWNER, caller=PERSON)
    person = store.created[0]
    clock.later(days=30)
    await automatic(service, person)  # as old as it may be, and still trusted
    clock.later(seconds=1)

    with pytest.raises(StandingExpiredError):
        await automatic(service, person)

    assert len(store.created) == 2, "the refused Run was not stored"


async def test_what_a_run_nobody_submits_passes_on_is_when_its_person_confirmed_not_when_it_started() -> (
    None
):
    from dlightrag.application.errors import StandingExpiredError

    service, store, clock, _control = aging()
    await service.runs.create(request=answer_run_request(), owner_id=ANSWER_OWNER, caller=PERSON)
    confirmed = kept_by(store.created[0]).standing["confirmed_at"]
    clock.later(days=20)
    await automatic(service, store.created[0])
    clock.later(
        days=9
    )  # a chain of Runs of nobody's keeps the time of the person's, however long it runs
    await automatic(service, store.created[1])

    assert [kept_by(row).standing["confirmed_at"] for row in store.created] == [confirmed] * 3
    clock.later(
        days=2
    )  # 31 days since the person spoke, though the last Run here started 2 days ago
    with pytest.raises(StandingExpiredError):
        await automatic(service, store.created[2])


async def test_a_persons_next_turn_in_the_conversation_renews_it_for_the_runs_after_it() -> None:
    from dlightrag.application.errors import StandingExpiredError

    service, store, clock, _control = aging()
    await service.runs.create(request=answer_run_request(), owner_id=ANSWER_OWNER, caller=PERSON)
    clock.later(days=31)
    with pytest.raises(StandingExpiredError):
        await automatic(service, store.created[0])

    await service.runs.create(request=answer_run_request(), owner_id=ANSWER_OWNER, caller=PERSON)
    renewed = store.created[1]
    clock.later(days=29)
    await automatic(service, renewed)

    assert kept_by(renewed).standing["confirmed_at"] == "2027-01-01T09:00:00+00:00"


async def test_what_a_schedules_owner_last_confirmed_is_what_the_fires_conversation_is_trusted_on() -> (
    None
):
    from dlightrag.application.errors import StandingExpiredError

    service, store, clock, _control = aging()
    confirmed = clock.now - datetime.timedelta(days=29)
    await service.runs.create(
        request=answer_run_request(), owner_id=ANSWER_OWNER, caller=PERSON, confirmed_at=confirmed
    )

    assert kept_by(store.created[0]).standing["confirmed_at"] == confirmed.isoformat()
    clock.later(days=2)  # the Fire was today, its owner last confirmed 31 days ago
    with pytest.raises(StandingExpiredError):
        await automatic(service, store.created[0])


async def test_a_run_nobody_submits_is_held_to_no_age_where_no_rule_looks_at_anyone() -> None:
    from dlightrag.application.access.control import AccessSettings, access_control_from_settings
    from tests.support.standing import age_of

    class Creators:
        async def workspace_creators(self, workspaces: Any) -> dict[str, str]:
            return {}

    # No access rules: every signed-in caller holds everything, and nothing was seen of anyone.
    store = FakeRunStore()
    unruled = build_answer_service(
        store=store,
        access=access_control_from_settings(
            AccessSettings(rules=()), creators=Creators(), standing_age=age_of(1), clock=utc_now
        ),
    )
    await unruled.runs.create(request=answer_run_request(), owner_id=ANSWER_OWNER, caller=PERSON)

    # There is no time on the record to be too old, so what follows is held to no age at all.
    assert kept_by(store.created[0]).standing == {}
    await automatic(unruled, store.created[0])
    await automatic(unruled, store.created[1])
    assert len(store.created) == 3


# ---------------------------------------------------------------------------
# The one rule: what someone or something triggers is no wider than what triggers it
# ---------------------------------------------------------------------------


def values(
    effort: Any = "max", limit: int | None = None, egress: Any = "open", **standing: Any
) -> AcceptedPolicies:
    return AcceptedPolicies(
        effort_ceiling=effort, active_run_limit=limit, sandbox_egress=egress, standing=standing
    )


@pytest.mark.parametrize(
    ("recorded", "present", "expected"),
    [
        (values("max"), values("low"), "low"),
        (values("low"), values("max"), "low"),
        (values("high"), values("max"), "high"),
        (values("high"), values("high"), "high"),
    ],
)
def test_the_effort_is_the_lower(
    recorded: AcceptedPolicies, present: AcceptedPolicies, expected: str
) -> None:
    assert narrowest(recorded, present).effort_ceiling == expected


@pytest.mark.parametrize(
    ("recorded", "present", "expected"),
    [(None, None, None), (None, 3, 3), (3, None, 3), (3, 1, 1), (1, 3, 1)],
)
def test_the_limit_is_the_smaller_and_none_is_no_limit(
    recorded: int | None, present: int | None, expected: int | None
) -> None:
    assert narrowest(values(limit=recorded), values(limit=present)).active_run_limit == expected


@pytest.mark.parametrize(
    ("recorded", "present", "expected"),
    [
        ("open", "open", "open"),
        ("open", "allowlist", "allowlist"),
        ("allowlist", "open", "allowlist"),
        ("allowlist", "allowlist", "allowlist"),
    ],
)
def test_the_egress_is_the_allowlist_if_either_says_so(
    recorded: Any, present: Any, expected: str
) -> None:
    assert narrowest(values(egress=recorded), values(egress=present)).sandbox_egress == expected


def test_the_standing_is_the_one_confirmed_last_and_the_later_argument_stands_at_a_tie() -> None:
    old = values(claims="old", confirmed_at="2026-12-01T09:00:00+00:00")
    new = values(claims="new", confirmed_at="2026-12-02T09:00:00+00:00")
    undated = values(claims="undated")

    assert narrowest(old, new).standing["claims"] == "new"
    assert narrowest(new, old).standing["claims"] == "new"
    assert narrowest(undated, old).standing["claims"] == "old", (
        "a standing with no date is the oldest"
    )
    assert narrowest(old, undated).standing["claims"] == "old"
    again = values(claims="again", confirmed_at="2026-12-01T09:00:00+00:00")
    assert narrowest(old, again).standing["claims"] == "again"
    assert narrowest(undated, values(claims="also undated")).standing["claims"] == "also undated"


def test_dates_are_compared_as_instants_whatever_zone_they_are_written_in() -> None:
    earlier = values(claims="earlier", confirmed_at="2026-12-01T10:00:00+02:00")  # 08:00 UTC
    later = values(claims="later", confirmed_at="2026-12-01T09:00:00+00:00")
    naive = values(claims="naive", confirmed_at="2026-12-01T08:30:00")  # read as UTC

    assert narrowest(earlier, later).standing["claims"] == "later"
    assert narrowest(later, earlier).standing["claims"] == "later"
    assert narrowest(earlier, naive).standing["claims"] == "naive"


def test_a_record_and_several_triggers_are_the_narrowest_of_them_all() -> None:
    result = narrowest(
        values("max", None, "open"), values("high", 5, "open"), values("max", 2, "allowlist")
    )

    assert (result.effort_ceiling, result.active_run_limit, result.sandbox_egress) == (
        "high",
        2,
        "allowlist",
    )


def test_what_nothing_triggers_is_the_record_and_what_has_no_record_is_the_trigger_or_nothing() -> (
    None
):
    recorded, trigger = values("low", 1, "allowlist"), values("max")

    assert accepted_under(recorded) == recorded
    assert accepted_under(recorded, None) == recorded
    assert accepted_under(None, trigger) == trigger
    assert accepted_under(None) is None
    assert accepted_under(None, None) is None
    assert accepted_under(recorded, trigger).effort_ceiling == "low"  # type: ignore[union-attr]


async def test_owner_daily_token_limit_policy_narrows_and_propagates_to_envelope() -> None:
    from dlightrag.application.answer.service.contracts import DailyTokenLimitError
    from dlightrag.application.policies.service import OWNER_DAILY_TOKEN_LIMIT
    from dlightrag.engine.runtime.records import OwnerDailyTokenLimitExceededError

    service, store, policies = accepting()
    await policies.write(
        OWNER_DAILY_TOKEN_LIMIT,
        {"default": None, "rules": [rule(250_000)]},
        "admin",
    )

    await service.runs.create(
        request=answer_run_request(), owner_id=ANSWER_OWNER, caller=RESTRICTED
    )
    await service.runs.create(request=answer_run_request(), owner_id=ANSWER_OWNER, caller=None)

    restricted, anyone = store.created
    assert restricted["envelope"].owner_daily_token_limit == 250_000
    assert anyone["envelope"].owner_daily_token_limit is None
    kept = values_of(restricted)
    assert kept is not None and kept.owner_daily_token_limit == 250_000

    # Narrowing keeps the smaller finite daily token cap.
    narrowed = narrowest(
        AcceptedPolicies("max", None, "open", owner_daily_token_limit=500_000),
        AcceptedPolicies("max", None, "open", owner_daily_token_limit=100_000),
    )
    assert narrowed.owner_daily_token_limit == 100_000

    # Backwards-compatible decoding of records written before owner_daily_token_limit existed.
    legacy_payload = {
        "effort_ceiling": "low",
        "active_run_limit": 1,
        "sandbox_egress": "allowlist",
        "standing": {},
    }
    decoded_legacy = AcceptedPolicies.from_json(legacy_payload)
    assert decoded_legacy is not None and decoded_legacy.owner_daily_token_limit is None

    # Exceeding the store cap translates cleanly to DailyTokenLimitError.
    async def fail_cap(*_args: Any, **_kwargs: Any) -> Any:
        raise OwnerDailyTokenLimitExceededError(250_000, spent=260_000)

    store.accept_run = fail_cap  # type: ignore[method-assign]
    with pytest.raises(DailyTokenLimitError) as exc_info:
        await service.runs.create(
            request=answer_run_request(), owner_id=ANSWER_OWNER, caller=RESTRICTED
        )
    assert exc_info.value.limit == 250_000
    assert exc_info.value.spent == 260_000
