# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Authorization policy for DlightRAG product resources."""

import hashlib
import json
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Protocol

from dlightrag.application.access.principal import Principal, owner_id_from_user
from dlightrag.application.access.standing import StandingAgeSource
from dlightrag.application.errors import StandingExpiredError, StandingUnconfirmedError
from dlightrag.application.standing_record import CONFIRMED_AT, confirmed_at_of

type AccessSubject = Principal | None

#: The instant the deployment's database reads: the one every process agrees on, so that when an identity was
#: confirmed and whether it has aged out are judged on one clock and not on each host's own.
type DatabaseClock = Callable[[], Awaitable[datetime]]


@dataclass(frozen=True, slots=True)
class AccessRule:
    claim: str
    value: str
    workspaces: tuple[str, ...]
    actions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AccessSettings:
    # No rules: every authenticated caller holds everything.
    rules: tuple[AccessRule, ...] = ()


class AccessAction:
    WORKSPACE_QUERY = "workspace.query"
    WORKSPACE_INGEST = "workspace.ingest"
    WORKSPACE_LIST_FILES = "workspace.list_files"
    WORKSPACE_DELETE_FILES = "workspace.delete_files"
    WORKSPACE_DOWNLOAD_SOURCE = "workspace.download_source"
    WORKSPACE_READ_METADATA = "workspace.read_metadata"
    WORKSPACE_UPDATE_METADATA = "workspace.update_metadata"
    WORKSPACE_READ_VISUAL_ASSET = "workspace.read_visual_asset"
    WORKSPACE_CREATE = "workspace.create"
    WORKSPACE_RESET = "workspace.reset"
    WORKSPACE_DELETE = "workspace.delete"
    # Storage/promotion facts are operator-facing: only the admin preset (and
    # explicitly granted rules) carry this action; ordinary readers/editors
    # never see tier, promotion state, or retry details.
    WORKSPACE_STORAGE_STATUS = "workspace.storage_status"
    # What an administrator decides about the deployment's models: its Model Connections and
    # the capability catalogue. Deployment-wide, so a rule needs every workspace.
    MODELS_MANAGE = "models.manage"
    # Reading and changing the Runtime Policies. Deployment-wide like the catalogue, so a rule
    # needs every workspace, and in no preset: a policy names the people it targets.
    RUNTIME_POLICY_MANAGE = "runtime_policy.manage"
    # Reading the deployment's Notices (ADR 0131): the Model Bindings, an operator's note. Deployment-wide
    # like the two above, so a rule needs every workspace, and only the admin preset carries it.
    DEPLOYMENT_NOTICES_READ = "deployment_notices.read"
    # Reading a protected Skill's own text where a reader is otherwise shown a placeholder: the
    # transcript, the Inspector, a run's events and its answer. The administrator can read the
    # Skill's files on the server, so the mask protects them from nothing. Deployment-wide like
    # the Actions above, so a rule needs every workspace, and only the admin preset carries it.
    PROTECTED_SKILL_TEXT_READ = "protected_skill_text.read"


# What a caller may do with a corpus it can reach, and nothing that changes it.
_READ_ACTIONS: tuple[str, ...] = (
    AccessAction.WORKSPACE_QUERY,
    AccessAction.WORKSPACE_LIST_FILES,
    AccessAction.WORKSPACE_DOWNLOAD_SOURCE,
    AccessAction.WORKSPACE_READ_METADATA,
    AccessAction.WORKSPACE_READ_VISUAL_ASSET,
)
# An ordinary caller reads a corpus and contributes to it: ingestion, metadata
# updates, and file deletion. No preset is read-only; a deployment that wants a
# read-only grant names the read Actions themselves, which every rule may do.
_COMMON_USER_ACTIONS: tuple[str, ...] = (
    *_READ_ACTIONS,
    AccessAction.WORKSPACE_INGEST,
    AccessAction.WORKSPACE_UPDATE_METADATA,
    AccessAction.WORKSPACE_DELETE_FILES,
)
# A workspace's creator holds everything a common user does on it, and may reset
# or delete it. Operator-facing storage status stays with deployment rules.
CREATOR_ACTIONS: tuple[str, ...] = (
    *_COMMON_USER_ACTIONS,
    AccessAction.WORKSPACE_RESET,
    AccessAction.WORKSPACE_DELETE,
)
# The presets a rule may name. Two, so a rule states a place in the deployment
# rather than a role: an administrator, or an ordinary caller.
ACTION_PRESETS: dict[str, tuple[str, ...]] = {
    "common_user": _COMMON_USER_ACTIONS,
    "admin": ("*",),
}
_ACTION_NAMES: frozenset[str] = frozenset(
    value
    for name, value in vars(AccessAction).items()
    if not name.startswith("_") and isinstance(value, str)
)


def unknown_action_patterns(patterns: Sequence[str]) -> tuple[str, ...]:
    """The patterns among these that could never match a product Action.

    A rule matches nothing through such a pattern, so a deployment that wrote one
    would deny the callers it meant to allow and say nothing about it. Access
    configuration refuses them instead of loading them.
    """
    return tuple(pattern for pattern in patterns if not _action_pattern_is_known(pattern))


def _action_pattern_is_known(pattern: str) -> bool:
    """Whether this pattern names a preset, an Action, or an Action namespace."""
    if pattern == "*" or pattern in ACTION_PRESETS or pattern in _ACTION_NAMES:
        return True
    return pattern.endswith(".*") and any(name.startswith(pattern[:-1]) for name in _ACTION_NAMES)


# Keyed by Corpus Mutation action; a test keeps it in step with that action list,
# which this package may not import.
CORPUS_MUTATION_ACCESS_ACTIONS: Mapping[str, str] = MappingProxyType(
    {
        "ingest": AccessAction.WORKSPACE_INGEST,
        "replace": AccessAction.WORKSPACE_INGEST,
        "retry": AccessAction.WORKSPACE_INGEST,
        "delete": AccessAction.WORKSPACE_DELETE_FILES,
        "reset": AccessAction.WORKSPACE_RESET,
        "delete_workspace": AccessAction.WORKSPACE_DELETE,
    }
)


def corpus_mutation_access_action(action: object) -> str:
    """Map one mutation's accepted action to its authorization boundary.

    Unknown values fail closed to the strongest corpus mutation permission.
    """
    return CORPUS_MUTATION_ACCESS_ACTIONS.get(str(action or ""), AccessAction.WORKSPACE_DELETE)


class AccessDeniedError(PermissionError):
    """Raised when an authenticated user is not authorized for a resource."""


class WorkspaceCreators(Protocol):
    """The owner that created each of these workspaces, where one did."""

    async def workspace_creators(self, workspaces: Sequence[str]) -> Mapping[str, str]: ...


class AccessControl(Protocol):
    async def check(
        self,
        subject: AccessSubject,
        action: str,
        *,
        workspace: str | None = None,
    ) -> None: ...

    async def filter_workspaces(
        self,
        subject: AccessSubject,
        action: str,
        workspaces: Sequence[str],
    ) -> list[str]: ...

    async def filter_run_submitters(
        self,
        subject: AccessSubject,
        *,
        workspace: str,
        submitters: Set[str],
    ) -> set[str]:
        """The submitters among these whose Runs on ``workspace`` the subject may see."""
        ...

    async def require_query(self, subject: AccessSubject, /, *, workspaces: Sequence[str]) -> None:
        """Refuse, with ``AccessDeniedError``, a submission that would query a workspace the subject may not.

        What a Run accepted for a person who is present reads is asked here, at the one place that
        accepts it, whichever transport the person came through and whichever way its workspaces were
        named (the composer's choice, a conversation's last selection, a Schedule's, a continuation's).
        """
        ...

    async def fingerprint(self) -> str:
        """What the answers these rules give depend on, as one short string: the rules themselves and how
        long an identity is trusted without its person.

        Equal strings mean a refusal made under one still holds under the other (for what can only be
        asked of the rules again); a rule written or an age changed makes them differ, so a look that
        skipped what was refused looks at it again.
        """
        ...

    async def standing(
        self, subject: AccessSubject, /, *, confirmed_at: datetime | None = None
    ) -> dict[str, object]:
        """What these rules look at of a caller: the claims they name and nothing else, and when.

        A Run is accepted for the caller who was present, and a Run nobody submits that follows it
        asks the rules again with no caller to ask. This is what it asks them with: kept in the
        accepted Run, plain data, and as small as the rules allow, so no identity is kept that
        no rule reads. ``confirmed_at`` is when the person last confirmed it (now, for a person's own
        turn; a Schedule's identity says when its owner last did): a Run nobody submits is trusted
        on it for the Runtime Policy ``standing`` and no longer.
        """
        ...

    async def readable(
        self,
        standing: Mapping[str, object],
        /,
        *,
        owner_id: str,
        workspaces: Sequence[str],
    ) -> list[str]:
        """Which of these workspaces the caller a ``standing`` was taken of may query, by today's rules.

        The rules are the ones now in force and the claims are the ones that were seen, so a rule
        withdrawn since reaches the answer and a claim the identity provider has withdrawn since
        does not: nothing here can see a new token, which is why a standing that was confirmed too
        long ago is not asked at all and raises ``StandingExpiredError`` instead. The workspace's
        creator is read from the owner, which needs no caller.
        """
        ...


class AllowAllAccessControl:
    async def check(
        self,
        subject: AccessSubject,
        action: str,
        *,
        workspace: str | None = None,
    ) -> None:
        return None

    async def filter_workspaces(
        self,
        subject: AccessSubject,
        action: str,
        workspaces: Sequence[str],
    ) -> list[str]:
        return list(workspaces)

    async def filter_run_submitters(
        self,
        subject: AccessSubject,
        *,
        workspace: str,
        submitters: Set[str],
    ) -> set[str]:
        return set(submitters)

    async def require_query(self, subject: AccessSubject, /, *, workspaces: Sequence[str]) -> None:
        return None

    async def fingerprint(self) -> str:
        return "no-rules"

    async def standing(
        self, subject: AccessSubject, /, *, confirmed_at: datetime | None = None
    ) -> dict[str, object]:
        # No rule looks at anyone, so nothing is kept that could age.
        return {}

    async def readable(
        self,
        standing: Mapping[str, object],
        /,
        *,
        owner_id: str,
        workspaces: Sequence[str],
    ) -> list[str]:
        return list(workspaces)


class JwtClaimsAccessControl:
    """Deployment rules over JWT claims; each workspace's creator also holds it."""

    def __init__(
        self,
        settings: AccessSettings,
        creators: WorkspaceCreators,
        *,
        standing_age: StandingAgeSource,
        clock: DatabaseClock,
    ) -> None:
        self._rules = settings.rules
        self._standing_age = standing_age
        self._creators = creators
        self._clock = clock

    async def check(
        self,
        subject: AccessSubject,
        action: str,
        *,
        workspace: str | None = None,
    ) -> None:
        if workspace is None:
            allowed = self._ruled(subject, action, None)
        else:
            allowed = bool(await self.filter_workspaces(subject, action, [workspace]))
        if allowed:
            return
        target = f" workspace={workspace}" if workspace else ""
        raise AccessDeniedError(f"Access denied for action={action}{target}")

    async def filter_workspaces(
        self,
        subject: AccessSubject,
        action: str,
        workspaces: Sequence[str],
    ) -> list[str]:
        ruled = {workspace for workspace in workspaces if self._ruled(subject, action, workspace)}
        created = await self._created(
            subject, action, [workspace for workspace in workspaces if workspace not in ruled]
        )
        return [workspace for workspace in workspaces if workspace in ruled | created]

    async def filter_run_submitters(
        self,
        subject: AccessSubject,
        *,
        workspace: str,
        submitters: Set[str],
    ) -> set[str]:
        """A Run shows to its submitter; others see it by listing its workspace's files.

        A workspace its creator holds shows others only the Runs that creator
        submitted, so a deleted workspace's history never passes to whoever
        creates the same name next.
        """
        own = (
            {owner_id_from_user(subject)} & submitters
            if subject is not None and subject.auth_mode == "jwt"
            else set()
        )
        others = submitters - own
        if not others or not await self.filter_workspaces(
            subject, AccessAction.WORKSPACE_LIST_FILES, [workspace]
        ):
            return own
        creator = (await self._creators.workspace_creators([workspace])).get(workspace)
        return own | (others if creator is None else others & {creator})

    async def require_query(self, subject: AccessSubject, /, *, workspaces: Sequence[str]) -> None:
        allowed = set(
            await self.filter_workspaces(subject, AccessAction.WORKSPACE_QUERY, workspaces)
        )
        for workspace in workspaces:
            if workspace not in allowed:
                raise AccessDeniedError(
                    f"Access denied for action={AccessAction.WORKSPACE_QUERY} workspace={workspace}"
                )

    async def fingerprint(self) -> str:
        rules = [
            [rule.claim, rule.value, list(rule.workspaces), list(rule.actions)]
            for rule in self._rules
        ]
        days = (await self._standing_age()).days
        canonical = json.dumps([rules, days], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    async def standing(
        self, subject: AccessSubject, /, *, confirmed_at: datetime | None = None
    ) -> dict[str, object]:
        if subject is None or subject.auth_mode != "jwt":
            # An identity that is not signed in has nothing the rules read, and nothing that ages.
            return {"auth_mode": "none" if subject is None else subject.auth_mode, "claims": {}}
        names = sorted({rule.claim for rule in self._rules})
        return {
            "auth_mode": "jwt",
            # What the rules were looking at when this was taken, which says a claim that is absent here was
            # absent of the person, and one the rules did not name then was never looked at.
            "seen": names,
            "claims": {
                name: json.loads(json.dumps(subject.claims[name], default=str))
                for name in names
                if name in subject.claims
            },
            CONFIRMED_AT: (confirmed_at or await self._clock()).isoformat(),
        }

    async def readable(
        self,
        standing: Mapping[str, object],
        /,
        *,
        owner_id: str,
        workspaces: Sequence[str],
    ) -> list[str]:
        auth_mode = standing.get("auth_mode")
        if auth_mode is not None and auth_mode != "jwt":
            return []  # an identity that was not signed in is not one a rule can name
        claims = standing.get("claims")
        seen = standing.get("seen")
        names = {rule.claim for rule in self._rules}
        if (
            auth_mode is None
            or not isinstance(claims, Mapping)
            or not isinstance(seen, list)
            or not names <= set(seen)
        ):
            # What the person's turn kept was not taken under these rules: it is no old answer to what they
            # say now, it never was one (the deployment had no rules, or the rules now name a claim it did
            # not keep). Their next message in the conversation is what asks the rules about them.
            raise StandingUnconfirmedError
        confirmed = confirmed_at_of(standing)
        age = await self._standing_age()  # as it is set now, not as it was when this was recorded
        if confirmed is None or age.expired(confirmed, await self._clock()):
            # What was seen of the person is too old to ask the rules about, or says when nowhere:
            # their next turn in the conversation takes it again.
            raise StandingExpiredError(age.days)
        action = AccessAction.WORKSPACE_QUERY
        ruled = {workspace for workspace in workspaces if self._ruled_by(claims, action, workspace)}
        created = await self._created_by(
            owner_id, action, [workspace for workspace in workspaces if workspace not in ruled]
        )
        return [workspace for workspace in workspaces if workspace in ruled | created]

    def _ruled(self, subject: AccessSubject, action: str, workspace: str | None) -> bool:
        if subject is None or subject.auth_mode != "jwt":
            return False
        return self._ruled_by(subject.claims, action, workspace)

    def _ruled_by(self, claims: Mapping[str, object], action: str, workspace: str | None) -> bool:
        return any(
            claim_matches(claims, rule.claim, rule.value)
            and _action_matches(rule.actions, action)
            and _workspace_matches(rule.workspaces, workspace)
            for rule in self._rules
        )

    async def _created(
        self,
        subject: AccessSubject,
        action: str,
        workspaces: Sequence[str],
    ) -> set[str]:
        """The workspaces among these that this subject created, for a creator action."""
        if subject is None or subject.auth_mode != "jwt":
            return set()
        return await self._created_by(owner_id_from_user(subject), action, workspaces)

    async def _created_by(self, owner_id: str, action: str, workspaces: Sequence[str]) -> set[str]:
        """The workspaces among these that this owner created, for a creator action."""
        if not workspaces or action not in CREATOR_ACTIONS:
            return set()
        creators = await self._creators.workspace_creators(workspaces)
        return {workspace for workspace in workspaces if creators.get(workspace) == owner_id}


def access_control_from_settings(
    settings: AccessSettings,
    *,
    creators: WorkspaceCreators,
    standing_age: StandingAgeSource,
    clock: DatabaseClock,
) -> AccessControl:
    if settings.rules:
        return JwtClaimsAccessControl(settings, creators, standing_age=standing_age, clock=clock)
    return AllowAllAccessControl()


def claim_matches(claims: Mapping[str, object], claim_name: str, expected: str) -> bool:
    """Whether a verified claim holds the expected value.

    A claim of one value holds it when they are equal, and a claim of several (a list of roles
    or groups) holds it when it is one of them. Access Rules and Runtime Policies both name the
    callers they apply to this way.
    """
    raw = claims.get(claim_name)
    if isinstance(raw, str):
        return raw == expected
    if isinstance(raw, Iterable) and not isinstance(raw, (bytes, Mapping)):
        return expected in {str(value) for value in raw}
    return str(raw) == expected if raw is not None else False


def _action_matches(patterns: Sequence[str], action: str) -> bool:
    return any(_pattern_allows_action(pattern, action) for pattern in patterns)


def _pattern_allows_action(pattern: str, action: str) -> bool:
    preset = ACTION_PRESETS.get(pattern)
    if preset is not None:
        return any(_pattern_allows_action(entry, action) for entry in preset)
    return (
        pattern == "*"
        or pattern == action
        or (pattern.endswith(".*") and action.startswith(pattern[:-1]))
    )


def _workspace_matches(patterns: Sequence[str], workspace: str | None) -> bool:
    return any(pattern == "*" or pattern == workspace for pattern in patterns)


__all__ = [
    "ACTION_PRESETS",
    "AccessRule",
    "AccessSettings",
    "AccessAction",
    "AccessControl",
    "AccessDeniedError",
    "AccessSubject",
    "AllowAllAccessControl",
    "DatabaseClock",
    "JwtClaimsAccessControl",
    "WorkspaceCreators",
    "access_control_from_settings",
    "claim_matches",
    "unknown_action_patterns",
]
