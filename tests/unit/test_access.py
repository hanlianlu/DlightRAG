# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Behavioral contract for the transport-neutral Access module."""

import datetime
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

import pytest

from dlightrag.application.access.control import (
    ACTION_PRESETS,
    AccessAction,
    AccessDeniedError,
    access_control_from_settings,
    corpus_mutation_access_action,
    unknown_action_patterns,
)
from dlightrag.application.access.principal import (
    DEPLOYMENT_OWNER_ID,
    UserContext,
    owner_id_from_user,
)
from dlightrag.application.access.workspaces import (
    AccessGate,
    WorkspaceRecord,
)
from dlightrag.application.config.sections import (
    AccessControlConfig,
    AccessControlRuleConfig,
    DlightragConfig,
)
from dlightrag.application.errors import StandingExpiredError, StandingUnconfirmedError
from dlightrag.application.settings.projections import access_settings
from tests.support.config_helpers import mutate_config, replace_config
from tests.support.standing import Age, age_of, utc_now


class _Creators:
    """The registry's creator column, as the policy reads it."""

    def __init__(self, creators: Mapping[str, str] | None = None) -> None:
        self._creators = dict(creators or {})

    async def workspace_creators(self, workspaces: Sequence[str]) -> dict[str, str]:
        return {name: self._creators[name] for name in workspaces if name in self._creators}


class _WorkspaceCatalog:
    async def alist_workspace_records(self) -> list[WorkspaceRecord]:
        return [
            {"workspace": "finance", "display_name": "Finance"},
            {"workspace": "legal", "display_name": "Legal"},
        ]


class _FinanceOnlyAccess:
    async def check(self, subject: Any, action: str, *, workspace: str | None = None) -> None:
        raise AssertionError("all-workspace expansion must use the filtered catalog")

    async def filter_workspaces(
        self,
        subject: Any,
        action: str,
        workspaces: Sequence[str],
    ) -> list[str]:
        assert action == AccessAction.WORKSPACE_QUERY
        return [workspace for workspace in workspaces if workspace == "finance"]

    async def filter_run_submitters(
        self, subject: Any, *, workspace: str, submitters: AbstractSet[str]
    ) -> set[str]:
        return set()

    async def require_query(self, subject: Any, /, *, workspaces: Sequence[str]) -> None:
        return None

    async def fingerprint(self) -> str:
        return "finance-only"

    async def standing(self, subject: Any, /, *, confirmed_at: Any = None) -> dict[str, object]:
        return {}

    async def readable(
        self, standing: Any, /, *, owner_id: str, workspaces: Sequence[str]
    ) -> list[str]:
        return [workspace for workspace in workspaces if workspace == "finance"]


async def test_all_workspaces_expands_only_to_authorized_catalog_entries() -> None:
    gate = AccessGate(
        _FinanceOnlyAccess(),
        UserContext(user_id="alice", auth_mode="jwt"),
    )
    resolved = await gate.resolve_query_workspaces(
        _WorkspaceCatalog(),
        default_workspace="legal",
        workspaces=None,
        all_workspaces=True,
    )

    assert resolved == ["finance"]


async def test_allow_all_access_control_is_default(test_config: DlightragConfig) -> None:
    access_control = access_control_from_settings(
        access_settings(test_config), creators=_Creators(), standing_age=age_of(), clock=utc_now
    )

    await access_control.check(
        UserContext(user_id="anonymous", auth_mode="none"),
        AccessAction.WORKSPACE_RESET,
        workspace="finance",
    )


async def test_jwt_claims_access_control_matches_claim_workspace_and_action(
    test_config: DlightragConfig,
) -> None:
    mutate_config(test_config, "access.auth_mode", "jwt")
    mutate_config(test_config, "access.jwt_verification_key", "test-key")
    test_config = replace_config(
        test_config,
        "access.control",
        AccessControlConfig(
            rules=[
                AccessControlRuleConfig(
                    claim="groups",
                    value="finance-rag-readers",
                    workspaces=["Finance Reports"],
                    actions=["workspace.query", "workspace.list_files"],
                )
            ],
        ),
    )
    access_control = access_control_from_settings(
        access_settings(test_config), creators=_Creators(), standing_age=age_of(), clock=utc_now
    )
    user = UserContext(
        user_id="alice",
        auth_mode="jwt",
        claims={"groups": ["finance-rag-readers"]},
    )

    await access_control.check(user, AccessAction.WORKSPACE_QUERY, workspace="finance_reports")
    assert await access_control.filter_workspaces(
        user,
        AccessAction.WORKSPACE_QUERY,
        ["finance_reports", "legal"],
    ) == ["finance_reports"]

    with pytest.raises(AccessDeniedError):
        await access_control.check(user, AccessAction.WORKSPACE_RESET, workspace="finance_reports")


_TEAM = "https://team.cloudflareaccess.com"

# Read-only is no preset: a deployment that wants it names the read Actions.
_READ_ONLY_ACTIONS = [
    AccessAction.WORKSPACE_QUERY,
    AccessAction.WORKSPACE_LIST_FILES,
    AccessAction.WORKSPACE_DOWNLOAD_SOURCE,
    AccessAction.WORKSPACE_READ_METADATA,
    AccessAction.WORKSPACE_READ_VISUAL_ASSET,
]


def _person(subject: str, email: str) -> UserContext:
    return UserContext(
        user_id=subject,
        auth_mode="jwt",
        claims={"iss": _TEAM, "sub": subject, "email": email},
    )


async def test_people_hold_the_workspaces_they_create_and_see_no_one_elses(
    test_config: DlightragConfig,
) -> None:
    """The admin holds everything; everyone else reads the default and owns their own."""
    mutate_config(test_config, "access.auth_mode", "jwt")
    mutate_config(test_config, "access.jwt_verification_key", "test-key")
    test_config = replace_config(
        test_config,
        "access.control",
        AccessControlConfig(
            rules=[
                AccessControlRuleConfig(
                    claim="email", value="admin@example.com", workspaces=["*"], actions=["admin"]
                ),
                AccessControlRuleConfig(
                    claim="iss",
                    value=_TEAM,
                    workspaces=["default"],
                    actions=_READ_ONLY_ACTIONS,
                ),
                AccessControlRuleConfig(
                    claim="iss",
                    value=_TEAM,
                    workspaces=["*"],
                    actions=[AccessAction.WORKSPACE_CREATE],
                ),
            ],
        ),
    )
    admin = _person("admin", "admin@example.com")
    alice = _person("alice", "alice@example.com")
    bob = _person("bob", "bob@example.com")
    access = access_control_from_settings(
        access_settings(test_config),
        creators=_Creators(
            {"alice_notes": owner_id_from_user(alice), "bob_notes": owner_id_from_user(bob)}
        ),
        standing_age=age_of(),
        clock=utc_now,
    )
    catalog = ["default", "alice_notes", "bob_notes"]

    assert await access.filter_workspaces(alice, AccessAction.WORKSPACE_QUERY, catalog) == [
        "default",
        "alice_notes",
    ]
    assert await access.filter_workspaces(admin, AccessAction.WORKSPACE_QUERY, catalog) == catalog
    for action in (
        AccessAction.WORKSPACE_INGEST,
        AccessAction.WORKSPACE_RESET,
        AccessAction.WORKSPACE_DELETE,
    ):
        await access.check(alice, action, workspace="alice_notes")
        await access.check(admin, action, workspace="bob_notes")
        for refused in ("default", "bob_notes"):
            with pytest.raises(AccessDeniedError):
                await access.check(alice, action, workspace=refused)
    await access.check(alice, AccessAction.WORKSPACE_CREATE, workspace="alice_drafts")
    # Operator facts and deployment-wide changes stay with the rules.
    with pytest.raises(AccessDeniedError):
        await access.check(alice, AccessAction.WORKSPACE_STORAGE_STATUS, workspace="alice_notes")
    with pytest.raises(AccessDeniedError):
        await access.check(alice, AccessAction.MODELS_MANAGE)
    await access.check(admin, AccessAction.MODELS_MANAGE)
    with pytest.raises(AccessDeniedError):
        await access.check(alice, AccessAction.RUNTIME_POLICY_MANAGE, workspace="alice_notes")


async def test_a_run_shows_to_its_submitter_and_never_to_the_next_holder_of_its_name(
    test_config: DlightragConfig,
) -> None:
    """A deleted workspace keeps showing its runs to whoever submitted them, and to no one
    who later creates the same name; a workspace without a creator shows its rule holders
    every run. Seeing a run never lets anyone change it without current access."""
    mutate_config(test_config, "access.auth_mode", "jwt")
    mutate_config(test_config, "access.jwt_verification_key", "test-key")
    test_config = replace_config(
        test_config,
        "access.control",
        AccessControlConfig(
            rules=[
                AccessControlRuleConfig(
                    claim="iss",
                    value=_TEAM,
                    workspaces=["default"],
                    actions=_READ_ONLY_ACTIONS,
                )
            ],
        ),
    )
    alice = _person("alice", "alice@example.com")
    bob = _person("bob", "bob@example.com")
    alice_id, bob_id = owner_id_from_user(alice), owner_id_from_user(bob)
    settings = access_settings(test_config)
    # Alice deleted "notes": its registry row, and so its creator, are gone.
    gone = access_control_from_settings(
        settings, creators=_Creators(), standing_age=age_of(), clock=utc_now
    )
    # Bob then created "notes" again.
    recreated = access_control_from_settings(
        settings, creators=_Creators({"notes": bob_id}), standing_age=age_of(), clock=utc_now
    )
    both = {alice_id, bob_id}

    assert await gone.filter_run_submitters(alice, workspace="notes", submitters=both) == {alice_id}
    assert await recreated.filter_run_submitters(bob, workspace="notes", submitters=both) == {
        bob_id
    }
    assert await recreated.filter_run_submitters(
        bob, workspace="default", submitters={"admin"}
    ) == {"admin"}

    # Alice still sees her old run, but cannot resume it into Bob's "notes";
    # Bob holds "notes" but never sees, so never resumes, Alice's run.
    ingest = corpus_mutation_access_action("ingest")
    await AccessGate(recreated, alice).check_run(
        workspace="notes", submitted_by=alice_id, change=None
    )
    for gate in (AccessGate(recreated, alice), AccessGate(recreated, bob)):
        with pytest.raises(AccessDeniedError):
            await gate.check_run(workspace="notes", submitted_by=alice_id, change=ingest)
    await AccessGate(recreated, bob).check_run(
        workspace="notes", submitted_by=bob_id, change=ingest
    )


def _rule_access_control(role: str, actions: list[str], test_config: DlightragConfig):
    """One rule matching ``roles: [finance.<role>]`` and granting the Actions it names."""
    mutate_config(test_config, "access.auth_mode", "jwt")
    mutate_config(test_config, "access.jwt_verification_key", "test-key")
    test_config = replace_config(
        test_config,
        "access.control",
        AccessControlConfig(
            rules=[
                AccessControlRuleConfig(
                    claim="roles",
                    value=f"finance.{role}",
                    workspaces=["finance"],
                    actions=actions,
                )
            ],
        ),
    )
    user = UserContext(
        user_id="alice",
        auth_mode="jwt",
        claims={"roles": [f"finance.{role}"]},
    )
    return access_control_from_settings(
        access_settings(test_config), creators=_Creators(), standing_age=age_of(), clock=utc_now
    ), user


async def test_naming_the_read_actions_allows_reads_and_denies_writes(
    test_config: DlightragConfig,
) -> None:
    access_control, user = _rule_access_control("read-only", _READ_ONLY_ACTIONS, test_config)

    await access_control.check(user, AccessAction.WORKSPACE_QUERY, workspace="finance")
    await access_control.check(user, AccessAction.WORKSPACE_READ_METADATA, workspace="finance")
    with pytest.raises(AccessDeniedError):
        await access_control.check(user, AccessAction.WORKSPACE_INGEST, workspace="finance")
    with pytest.raises(AccessDeniedError):
        await access_control.check(user, AccessAction.WORKSPACE_RESET, workspace="finance")


async def test_common_user_preset_allows_corpus_edits_but_not_workspace_admin(
    test_config: DlightragConfig,
) -> None:
    access_control, user = _rule_access_control("common_user", ["common_user"], test_config)

    await access_control.check(user, AccessAction.WORKSPACE_QUERY, workspace="finance")
    await access_control.check(user, AccessAction.WORKSPACE_INGEST, workspace="finance")
    await access_control.check(user, AccessAction.WORKSPACE_DELETE_FILES, workspace="finance")
    with pytest.raises(AccessDeniedError):
        await access_control.check(user, AccessAction.WORKSPACE_RESET, workspace="finance")
    with pytest.raises(AccessDeniedError):
        await access_control.check(user, AccessAction.MODELS_MANAGE)


async def test_admin_preset_allows_every_action(test_config: DlightragConfig) -> None:
    access_control, user = _rule_access_control("admin", ["admin"], test_config)

    for action in (
        AccessAction.WORKSPACE_QUERY,
        AccessAction.WORKSPACE_INGEST,
        AccessAction.WORKSPACE_CREATE,
        AccessAction.WORKSPACE_RESET,
        AccessAction.WORKSPACE_DELETE,
        AccessAction.MODELS_MANAGE,
        AccessAction.RUNTIME_POLICY_MANAGE,
    ):
        await access_control.check(user, action, workspace="finance")


async def test_only_admin_or_a_rule_naming_the_action_manages_runtime_policies(
    test_config: DlightragConfig,
) -> None:
    """A policy lists the people it targets, so no preset below `admin` holds it, and it is
    deployment-wide: a rule that names it over some workspaces does not reach it."""
    mutate_config(test_config, "access.auth_mode", "jwt")
    mutate_config(test_config, "access.jwt_verification_key", "test-key")
    mutate_config(
        test_config,
        "access.control",
        AccessControlConfig(
            rules=[
                AccessControlRuleConfig(
                    claim="roles", value=role, workspaces=workspaces, actions=actions
                )
                for role, workspaces, actions in (
                    ("read-only", ["*"], _READ_ONLY_ACTIONS),
                    ("common_user", ["*"], ["common_user"]),
                    ("scoped-admin", ["finance"], ["admin"]),
                    ("scoped-manager", ["finance"], [AccessAction.RUNTIME_POLICY_MANAGE]),
                    ("admin", ["*"], ["admin"]),
                    ("manager", ["*"], [AccessAction.RUNTIME_POLICY_MANAGE]),
                )
            ],
        ),
    )
    access = access_control_from_settings(
        access_settings(test_config), creators=_Creators(), standing_age=age_of(), clock=utc_now
    )

    for role, holds in (
        ("read-only", False),
        ("common_user", False),
        ("scoped-admin", False),
        ("scoped-manager", False),
        ("admin", True),
        ("manager", True),
    ):
        person = UserContext(user_id=role, auth_mode="jwt", claims={"roles": [role]})
        if holds:
            await access.check(person, AccessAction.RUNTIME_POLICY_MANAGE)
        else:
            with pytest.raises(AccessDeniedError):
                await access.check(person, AccessAction.RUNTIME_POLICY_MANAGE)


@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        ("ingest", AccessAction.WORKSPACE_INGEST),
        ("replace", AccessAction.WORKSPACE_INGEST),
        ("retry", AccessAction.WORKSPACE_INGEST),
        ("delete", AccessAction.WORKSPACE_DELETE_FILES),
        ("reset", AccessAction.WORKSPACE_RESET),
        ("delete_workspace", AccessAction.WORKSPACE_DELETE),
        ("unknown", AccessAction.WORKSPACE_DELETE),
    ],
)
def test_corpus_mutation_action_mapping_fails_closed(mutation: str, expected: str) -> None:
    assert corpus_mutation_access_action(mutation) == expected


async def test_workspace_wildcard_rule_matches_any_canonical_workspace(
    test_config: DlightragConfig,
) -> None:
    test_config = replace_config(
        test_config,
        "access.control",
        AccessControlConfig(
            rules=[
                AccessControlRuleConfig(
                    claim="roles",
                    value="reader",
                    workspaces=["*"],
                    actions=[AccessAction.WORKSPACE_QUERY],
                )
            ],
        ),
    )
    access_control = access_control_from_settings(
        access_settings(test_config), creators=_Creators(), standing_age=age_of(), clock=utc_now
    )
    user = UserContext(user_id="alice", auth_mode="jwt", claims={"roles": ["reader"]})

    await access_control.check(user, AccessAction.WORKSPACE_QUERY, workspace="finance_reports")
    await access_control.check(user, AccessAction.WORKSPACE_QUERY, workspace="legal")


def test_jwt_principal_uses_trust_domain_and_subject() -> None:
    alice = UserContext(
        user_id="alice",
        auth_mode="jwt",
        claims={"iss": "https://issuer.example"},
    )
    bob = UserContext(
        user_id="bob",
        auth_mode="jwt",
        claims={"iss": "https://issuer.example"},
    )

    assert owner_id_from_user(alice) == owner_id_from_user(alice)
    assert owner_id_from_user(alice) != owner_id_from_user(bob)


def test_simple_principals_are_the_deployment_owner() -> None:
    first = UserContext(user_id="header-a", auth_mode="simple")
    second = UserContext(user_id="header-b", auth_mode="simple")

    assert owner_id_from_user(first) == owner_id_from_user(second) == DEPLOYMENT_OWNER_ID


def test_direct_in_process_calls_share_the_deployment_owner() -> None:
    assert owner_id_from_user(None) == DEPLOYMENT_OWNER_ID
    assert owner_id_from_user(UserContext(user_id="anonymous", auth_mode="none")) == (
        DEPLOYMENT_OWNER_ID
    )


def test_two_presets_state_a_place_and_not_a_role() -> None:
    """`common_user` reads a corpus and contributes to it; `admin` is every Action."""
    assert set(ACTION_PRESETS) == {"common_user", "admin"}
    assert ACTION_PRESETS["admin"] == ("*",)
    common_user = set(ACTION_PRESETS["common_user"])
    assert common_user == {
        AccessAction.WORKSPACE_QUERY,
        AccessAction.WORKSPACE_LIST_FILES,
        AccessAction.WORKSPACE_DOWNLOAD_SOURCE,
        AccessAction.WORKSPACE_READ_METADATA,
        AccessAction.WORKSPACE_READ_VISUAL_ASSET,
        AccessAction.WORKSPACE_INGEST,
        AccessAction.WORKSPACE_UPDATE_METADATA,
        AccessAction.WORKSPACE_DELETE_FILES,
    }
    # Operator-facing and deployment-wide Actions stay with `admin`, never a common user.
    for operator_only in (
        AccessAction.WORKSPACE_CREATE,
        AccessAction.WORKSPACE_RESET,
        AccessAction.WORKSPACE_DELETE,
        AccessAction.WORKSPACE_STORAGE_STATUS,
        AccessAction.MODELS_MANAGE,
        AccessAction.RUNTIME_POLICY_MANAGE,
        AccessAction.DEPLOYMENT_NOTICES_READ,
    ):
        assert operator_only not in common_user


@pytest.mark.parametrize(
    "pattern",
    ["reader", "editor", "commonuser", "commom_user", "workpsace.query", "", "workspace."],
)
def test_a_pattern_that_can_never_match_a_product_action_is_unknown(pattern: str) -> None:
    """These grant nothing, so Access configuration refuses them instead of loading them."""
    assert unknown_action_patterns([pattern]) == (pattern,)


@pytest.mark.parametrize(
    "pattern",
    ["admin", "common_user", "*", AccessAction.WORKSPACE_QUERY, "workspace.*"],
)
def test_a_preset_an_action_and_an_action_namespace_are_known(pattern: str) -> None:
    assert unknown_action_patterns([pattern]) == ()


# ---------------------------------------------------------------------------
# What the rules looked at of a caller, kept with a Run, and asked again with no caller
# ---------------------------------------------------------------------------


class _Clock:
    """The time of the process, moved by the test."""

    def __init__(self) -> None:
        self.now = datetime.datetime(2026, 12, 1, 9, 0, tzinfo=datetime.UTC)

    async def __call__(self) -> datetime.datetime:
        return self.now

    def later(self, **delta: float) -> None:
        self.now += datetime.timedelta(**delta)


def _finance_rules(
    test_config: DlightragConfig, *, claim_value: str = "finance", extra_claim: str | None = None
) -> DlightragConfig:
    """Rules where the ``groups`` claim ``claim_value`` reads ``finance_reports`` (and a rule for nobody
    here is how a rule is withdrawn: with none at all every signed-in caller holds everything)."""
    mutate_config(test_config, "access.auth_mode", "jwt")
    mutate_config(test_config, "access.jwt_verification_key", "test-key")
    return replace_config(
        test_config,
        "access.control",
        AccessControlConfig(
            rules=[
                AccessControlRuleConfig(
                    claim="groups",
                    value=claim_value,
                    workspaces=["finance_reports"],
                    actions=["workspace.query"],
                ),
                *(
                    [
                        AccessControlRuleConfig(
                            claim=extra_claim,
                            value="any",
                            workspaces=["finance_reports"],
                            actions=["workspace.query"],
                        )
                    ]
                    if extra_claim is not None
                    else []
                ),
            ],
        ),
    )


async def test_the_standing_keeps_the_claims_the_rules_name_and_the_rules_are_asked_as_they_stand_now(
    test_config: DlightragConfig,
) -> None:
    alice = UserContext(
        user_id="alice",
        auth_mode="jwt",
        claims={"iss": _TEAM, "groups": ["finance"], "email": "alice@example.com", "exp": 1},
    )
    owner = owner_id_from_user(alice)
    configured = _finance_rules(test_config)
    clock = _Clock()
    then = access_control_from_settings(
        access_settings(configured), creators=_Creators(), clock=clock, standing_age=age_of()
    )

    standing = await then.standing(alice)

    # What no rule names is not kept: an identity is not stored for what nothing reads. It says when
    # its person confirmed it.
    assert standing == {
        "auth_mode": "jwt",
        "seen": ["groups"],
        "claims": {"groups": ["finance"]},
        "confirmed_at": clock.now.isoformat(),
    }
    workspaces = ["finance_reports", "legal"]
    assert await then.readable(standing, owner_id=owner, workspaces=workspaces) == [
        "finance_reports"
    ]
    # The administrator moves the rule to another group: the same standing, asked now, reads nothing.
    withdrawn = access_control_from_settings(
        access_settings(_finance_rules(test_config, claim_value="legal")),
        creators=_Creators(),
        clock=clock,
        standing_age=age_of(),
    )
    assert await withdrawn.readable(standing, owner_id=owner, workspaces=workspaces) == []


async def test_a_workspace_its_owner_created_is_read_from_the_owner_with_no_caller(
    test_config: DlightragConfig,
) -> None:
    alice = UserContext(user_id="alice", auth_mode="jwt", claims={"iss": _TEAM})
    owner = owner_id_from_user(alice)
    clock = _Clock()
    access = access_control_from_settings(
        access_settings(_finance_rules(test_config)),
        creators=_Creators({"alice_notes": owner, "bob_notes": "someone-else"}),
        clock=clock,
        standing_age=age_of(),
    )

    standing = await access.standing(alice)

    assert standing == {
        "auth_mode": "jwt",
        "seen": ["groups"],
        "claims": {},
        "confirmed_at": clock.now.isoformat(),
    }
    assert await access.readable(
        standing, owner_id=owner, workspaces=["alice_notes", "bob_notes", "finance_reports"]
    ) == ["alice_notes"]
    # A creator that is not this owner does not give it: a name reused by someone else is not theirs.
    assert (
        await access.readable(standing, owner_id="another-owner", workspaces=["alice_notes"]) == []
    )


async def test_a_standing_that_is_not_a_signed_in_one_reads_nothing_where_there_are_rules(
    test_config: DlightragConfig,
) -> None:
    access = access_control_from_settings(
        access_settings(_finance_rules(test_config)),
        creators=_Creators(),
        standing_age=age_of(),
        clock=utc_now,
    )
    anonymous = await access.standing(UserContext(user_id="anonymous", auth_mode="none"))

    assert anonymous == {"auth_mode": "none", "claims": {}}
    # Whatever claims it carries, a caller that was not signed in is not one a rule can name.
    unsigned = {"auth_mode": "simple", "claims": {"groups": ["finance"]}}
    assert (
        await access.readable(
            unsigned, owner_id=DEPLOYMENT_OWNER_ID, workspaces=["finance_reports"]
        )
        == []
    )
    assert (
        await access.readable(
            anonymous, owner_id=DEPLOYMENT_OWNER_ID, workspaces=["finance_reports"]
        )
        == []
    )
    # What was never taken under rules (a deployment that had none, a record that cannot be read) is no
    # answer to ask them about: the person's next message in the conversation is.
    for unread in ({}, {"auth_mode": "jwt", "claims": "groups=finance"}):
        with pytest.raises(StandingUnconfirmedError):
            await access.readable(
                unread, owner_id=DEPLOYMENT_OWNER_ID, workspaces=["finance_reports"]
            )


async def test_a_deployment_with_no_rules_keeps_nothing_and_withholds_nothing(
    test_config: DlightragConfig,
) -> None:
    access = access_control_from_settings(
        access_settings(test_config), creators=_Creators(), standing_age=age_of(), clock=utc_now
    )

    assert (
        await access.standing(UserContext(user_id="alice", auth_mode="jwt", claims={"a": 1})) == {}
    )
    assert await access.readable({}, owner_id="o", workspaces=["a", "b"]) == ["a", "b"]


# ---------------------------------------------------------------------------
# How long what was seen of a person is trusted with no one present: one rule, one setting
# ---------------------------------------------------------------------------

ALICE = UserContext(user_id="alice", auth_mode="jwt", claims={"iss": _TEAM, "groups": ["finance"]})


def _aging(test_config: DlightragConfig, *, days: int = 30) -> tuple[Any, _Clock, Age]:
    """The access control under rules, a clock the test moves, and the age as the policy says it now."""
    age = Age(days)
    clock = _Clock()
    return (
        access_control_from_settings(
            access_settings(_finance_rules(test_config)),
            creators=_Creators(),
            clock=clock,
            standing_age=age,
        ),
        clock,
        age,
    )


def test_the_age_an_identity_is_trusted_for_is_a_runtime_policy_and_no_key_of_the_configuration(
    test_config: DlightragConfig,
) -> None:
    from pydantic import ValidationError

    from dlightrag.application.config.sections import AccessSectionSettings

    # The setting the first version of this had in the access section is gone: the key is an unknown one.
    with pytest.raises(ValidationError, match="standing_max_age_days"):
        AccessSectionSettings(standing_max_age_days=7)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="access.standing_max_age_days"):
        DlightragConfig(access={"standing_max_age_days": 7})  # type: ignore[arg-type]
    # So is the one a Schedule's age had, and a deployment that still writes either is told so at start.
    with pytest.raises(ValidationError, match="schedules.principal_max_age_days"):
        DlightragConfig(schedules={"principal_max_age_days": 30})  # type: ignore[arg-type]
    assert not hasattr(access_settings(test_config), "standing_age")


async def test_a_standing_is_trusted_for_the_age_and_no_longer_and_a_person_renews_it(
    test_config: DlightragConfig,
) -> None:
    access, clock, _age = _aging(test_config)
    owner = owner_id_from_user(ALICE)
    standing = await access.standing(ALICE)  # the person speaks

    clock.later(days=30)  # as old as it may be
    assert await access.readable(standing, owner_id=owner, workspaces=["finance_reports"]) == [
        "finance_reports"
    ]
    clock.later(seconds=1)  # one second more, and no one is trusted to be there
    with pytest.raises(StandingExpiredError) as expired:
        await access.readable(standing, owner_id=owner, workspaces=["finance_reports"])
    assert expired.value.max_age_days == 30 and "renews it" in str(expired.value)

    renewed = await access.standing(ALICE)  # their next turn in the conversation
    assert renewed["confirmed_at"] == clock.now.isoformat()
    assert await access.readable(renewed, owner_id=owner, workspaces=["finance_reports"]) == [
        "finance_reports"
    ]


async def test_the_age_is_asked_for_at_each_judgement_so_a_change_reaches_a_standing_already_recorded(
    test_config: DlightragConfig,
) -> None:
    access, clock, age = _aging(test_config, days=30)
    owner = owner_id_from_user(ALICE)
    standing = await access.standing(ALICE)
    clock.later(days=10)
    assert await access.readable(standing, owner_id=owner, workspaces=["finance_reports"]) == [
        "finance_reports"
    ]

    age.days = (
        7  # an administrator lowers it: ten days is now too old, for what was recorded before
    )
    with pytest.raises(StandingExpiredError) as lowered:
        await access.readable(standing, owner_id=owner, workspaces=["finance_reports"])
    assert lowered.value.max_age_days == 7, "what the owner is told is the age as it is now"

    age.days = 90  # and raises it: it is trusted again, as it was never recorded again
    assert await access.readable(standing, owner_id=owner, workspaces=["finance_reports"]) == [
        "finance_reports"
    ]


async def test_the_time_a_standing_was_confirmed_is_the_persons_and_not_when_it_was_recorded(
    test_config: DlightragConfig,
) -> None:
    """A Schedule's identity says when its owner last confirmed it, which is not the Fire's own time."""
    access, clock, _age = _aging(test_config)
    confirmed = clock.now - datetime.timedelta(days=29)

    standing = await access.standing(ALICE, confirmed_at=confirmed)

    assert standing["confirmed_at"] == confirmed.isoformat()
    clock.later(days=2)  # the Fire's own day is nothing: its owner last confirmed 31 days ago
    with pytest.raises(StandingExpiredError):
        await access.readable(
            standing, owner_id=owner_id_from_user(ALICE), workspaces=["finance_reports"]
        )


@pytest.mark.parametrize(
    "unstamped",
    [
        {"auth_mode": "jwt", "seen": ["groups"], "claims": {"groups": ["finance"]}},
        {
            "auth_mode": "jwt",
            "seen": ["groups"],
            "claims": {"groups": ["finance"]},
            "confirmed_at": "yesterday",
        },
        {
            "auth_mode": "jwt",
            "seen": ["groups"],
            "claims": {"groups": ["finance"]},
            "confirmed_at": 20261201,
        },
    ],
)
async def test_a_standing_that_says_no_time_is_read_as_too_old(
    test_config: DlightragConfig, unstamped: dict[str, Any]
) -> None:
    access, _clock, _age = _aging(test_config)

    with pytest.raises(StandingExpiredError):
        await access.readable(
            unstamped, owner_id=owner_id_from_user(ALICE), workspaces=["finance_reports"]
        )


async def test_an_identity_that_was_not_signed_in_has_nothing_that_ages(
    test_config: DlightragConfig,
) -> None:
    access, clock, _age = _aging(test_config)
    unsigned = await access.standing(UserContext(user_id="anonymous", auth_mode="simple"))
    clock.later(days=400)

    assert "confirmed_at" not in unsigned
    # It reads nothing where there are rules, as before; and it is not asked how old it is.
    assert await access.readable(unsigned, owner_id=DEPLOYMENT_OWNER_ID, workspaces=["x"]) == []


async def test_a_deployment_with_no_access_rules_keeps_nothing_that_ages(
    test_config: DlightragConfig,
) -> None:
    clock = _Clock()
    access = access_control_from_settings(
        access_settings(test_config), creators=_Creators(), clock=clock, standing_age=age_of()
    )

    standing = await access.standing(ALICE)
    clock.later(days=3650)

    # Nothing looked at anyone, so there is nothing that could be too old, and the Runs nobody submits
    # are held to no age here, however long it is since the person spoke.
    assert standing == {} and "confirmed_at" not in standing
    assert await access.readable(standing, owner_id="o", workspaces=["a", "b"]) == ["a", "b"]


def test_an_age_is_counted_from_when_it_was_confirmed_and_a_date_without_a_zone_is_utc() -> None:
    from dlightrag.application.access.standing import StandingAge

    age = StandingAge(days=30)
    confirmed = datetime.datetime(2026, 11, 1, 9, 0)
    on_the_day = datetime.datetime(2026, 12, 1, 9, 0, tzinfo=datetime.UTC)

    assert not age.expired(confirmed, on_the_day)
    assert age.expired(confirmed, on_the_day + datetime.timedelta(microseconds=1))


async def test_a_claim_that_is_not_plain_data_is_kept_as_text(
    test_config: DlightragConfig,
) -> None:
    configured = _finance_rules(test_config)
    access = access_control_from_settings(
        access_settings(configured), creators=_Creators(), standing_age=age_of(), clock=utc_now
    )
    stamped = datetime.datetime(2026, 1, 2, tzinfo=datetime.UTC)

    standing = await access.standing(
        UserContext(user_id="a", auth_mode="jwt", claims={"groups": [stamped, "finance"]})
    )

    assert standing["claims"] == {"groups": ["2026-01-02 00:00:00+00:00", "finance"]}


async def test_what_the_rules_now_look_at_that_was_never_kept_is_unconfirmed_and_not_a_lost_workspace(
    test_config: DlightragConfig,
) -> None:
    """A rule that comes to name a claim, or rules where there were none, say nothing about what a person
    was not asked: the way out is a message from them, not workspaces they can no longer read."""
    owner = owner_id_from_user(ALICE)
    first, clock, _age = _aging(test_config)
    kept = await first.standing(ALICE)
    # The deployment is started again with a rule over one more claim than the standing was taken for.
    wider = access_control_from_settings(
        access_settings(_finance_rules(test_config, extra_claim="department")),
        creators=_Creators(),
        clock=clock,
        standing_age=age_of(),
    )

    with pytest.raises(StandingUnconfirmedError) as refused:
        await wider.readable(kept, owner_id=owner, workspaces=["finance_reports"])

    assert "a message from them here renews it" in str(refused.value)
    # What a deployment with no rules kept (nothing) is the same.
    with pytest.raises(StandingUnconfirmedError):
        await first.readable({}, owner_id=owner, workspaces=["finance_reports"])
    # And a person's next message takes the standing again, under the rules as they are.
    again = await wider.standing(ALICE)
    assert again["seen"] == ["department", "groups"]
    assert await wider.readable(again, owner_id=owner, workspaces=["finance_reports"]) == [
        "finance_reports"
    ]
