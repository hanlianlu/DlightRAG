# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Browser-session adapter for the Runtime Policies an administrator edits.

Every route needs ``runtime_policy.manage``: a policy lists the people it targets, and a write changes what every
user is offered at once. The page behind it (Settings, Runtime policies) is drawn from :class:`WebPolicy`, which
the application derives from the policy's own definition, so a policy the application adds appears there
without a change to the page.
"""

from datetime import UTC
from typing import Annotated, Any

from fastapi import APIRouter, Body, Header, Query, Request
from pydantic import BaseModel

from dlightrag.adapters.http.browser.deps import (
    enforce_web_access,
    get_application,
    web_actor,
)
from dlightrag.application.access.control import AccessAction, AllowAllAccessControl
from dlightrag.application.answer.views.child_roster import stamp
from dlightrag.application.policies.service import (
    PolicyChange,
    PolicyDescription,
    open_administration_note,
)

router = APIRouter()

#: How many changes the history of one policy answers at most.
_CHANGES_MAX = 100


class WebPolicy(BaseModel):
    """One policy as the administrator's page needs it.

    ``policy`` is the document it holds now (``None`` when the stored one no longer fits, which ``unreadable``
    says), ``default`` the document it holds until one is written, and ``shape`` how a form draws the document:
    the closed vocabulary of ``application/policies/shape.py``. ``version`` is the token a write names in
    ``If-Match`` to say which state it was made from."""

    key: str
    title: str
    description: str
    consequence: str | None
    targeted: bool
    shape: dict[str, Any]
    default: dict[str, Any]
    policy: dict[str, Any] | None
    version: str
    updated_at: str | None
    updated_by: str | None
    unreadable: str | None


class WebPolicies(BaseModel):
    policies: list[WebPolicy]
    # Said once, above them all, where the deployment has no access rules: every signed-in user may then read and
    # change these settings, which the page does not hide. Null where rules decide who may.
    access_note: str | None


class WebPolicyChange(BaseModel):
    change_id: int
    changed_at: str
    changed_by: str
    previous: dict[str, Any] | None
    # Null is the policy restored to its default: nothing is stored for it from then on.
    value: dict[str, Any] | None


class WebPolicyChanges(BaseModel):
    changes: list[WebPolicyChange]
    # Where the next page starts (`before` of the next request); null when this page held the oldest change kept.
    next_before: int | None


def _view(described: PolicyDescription) -> WebPolicy:
    return WebPolicy(
        key=described.key,
        title=described.title,
        description=described.description,
        consequence=described.consequence,
        targeted=described.targeted,
        shape=dict(described.shape),
        default=dict(described.default),
        policy=None if described.document is None else dict(described.document),
        version=described.version,
        updated_at=stamp(described.updated_at),
        updated_by=described.updated_by,
        unreadable=described.unreadable,
    )


def _change_view(change: PolicyChange) -> WebPolicyChange:
    return WebPolicyChange(
        change_id=change.change_id,
        changed_at=change.changed_at.astimezone(UTC).isoformat().replace("+00:00", "Z"),
        changed_by=change.changed_by,
        previous=None if change.previous is None else dict(change.previous),
        value=None if change.value is None else dict(change.value),
    )


@router.get("/runtime-policies", response_model=WebPolicies)
async def list_runtime_policies(
    request: Request, locale: Annotated[str, Query(max_length=32)] = "en"
) -> WebPolicies:
    """Every policy the application knows, with what each holds, its default, its shape and who wrote it last."""
    await enforce_web_access(request, AccessAction.RUNTIME_POLICY_MANAGE, None)
    application = get_application(request)
    described = await application.policies.describe(locale)
    return WebPolicies(
        policies=[_view(item) for item in described],
        access_note=(
            open_administration_note(locale)
            if isinstance(application.access_control, AllowAllAccessControl)
            else None
        ),
    )


@router.get("/runtime-policies/{key}", response_model=WebPolicy)
async def read_runtime_policy(
    key: str, request: Request, locale: Annotated[str, Query(max_length=32)] = "en"
) -> WebPolicy:
    """One policy as the list gives it."""
    await enforce_web_access(request, AccessAction.RUNTIME_POLICY_MANAGE, None)
    return _view(await get_application(request).policies.describe_one(key, locale))


@router.put("/runtime-policies/{key}", response_model=WebPolicy)
async def write_runtime_policy(
    key: str,
    document: Annotated[dict[str, Any], Body()],
    request: Request,
    locale: Annotated[str, Query(max_length=32)] = "en",
    if_match: Annotated[str | None, Header(alias="If-Match")] = None,
) -> WebPolicy:
    """Replace a policy's document whole. It holds from the next request on.

    ``If-Match`` names the ``version`` the writer read; a policy written since is refused with 409 and left as it
    is. Without it the write replaces whatever is there, which is for a script that reads nothing first."""
    await enforce_web_access(request, AccessAction.RUNTIME_POLICY_MANAGE, None)
    policies = get_application(request).policies
    written = await policies.write(
        key,
        document,
        web_actor(request),
        expected_version=None if if_match is None else if_match.strip().strip('"'),
    )
    return _view(policies.describe_state(written, locale))


@router.delete("/runtime-policies/{key}", response_model=WebPolicy)
async def restore_runtime_policy(
    key: str,
    request: Request,
    locale: Annotated[str, Query(max_length=32)] = "en",
    if_match: Annotated[str | None, Header(alias="If-Match")] = None,
) -> WebPolicy:
    """Return a policy to its code default: the stored document is deleted, so the policy follows the code.

    The change is kept in the history with the document it replaced. ``If-Match`` names the ``version`` the writer
    read, as a write does; a policy that holds no document is answered as it is."""
    await enforce_web_access(request, AccessAction.RUNTIME_POLICY_MANAGE, None)
    policies = get_application(request).policies
    restored = await policies.restore(
        key,
        web_actor(request),
        expected_version=None if if_match is None else if_match.strip().strip('"'),
    )
    return _view(policies.describe_state(restored, locale))


@router.get("/runtime-policies/{key}/changes", response_model=WebPolicyChanges)
async def list_runtime_policy_changes(
    key: str,
    request: Request,
    limit: Annotated[int, Query(ge=1, le=_CHANGES_MAX)] = 20,
    before: Annotated[int | None, Query(ge=1)] = None,
) -> WebPolicyChanges:
    """A page of one policy's changes, newest first: who wrote it, when, and what it held before and after.

    ``before`` is the ``next_before`` of the page before it, so a reader walks the whole history kept."""
    await enforce_web_access(request, AccessAction.RUNTIME_POLICY_MANAGE, None)
    page = await get_application(request).policies.changes(key, limit, before)
    return WebPolicyChanges(
        changes=[_change_view(change) for change in page.changes], next_before=page.next_before
    )


__all__ = ["router"]
