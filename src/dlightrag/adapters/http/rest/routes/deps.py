# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Common dependencies for API routes."""

from collections.abc import Sequence

from fastapi import HTTPException, Request

from dlightrag.adapters.http.application import get_application
from dlightrag.application.access.control import (
    AccessDeniedError,
    AccessSubject,
)
from dlightrag.application.access.workspaces import (
    AccessGate,
    NoQueryableWorkspacesError,
    WorkspaceRecord,
    WorkspaceSelectionConflictError,
)
from dlightrag.application.corpus_admin.service import (
    workspace_id_for_name,
    workspace_ids_for_names,
)
from dlightrag.application.skills import reader_view
from dlightrag.engine.agent.skill_protection import ReaderView


def idempotency_key(request: Request) -> str | None:
    """Return a meaningful caller replay key, preserving its exact value."""
    value = request.headers.get("Idempotency-Key")
    return value if value and value.strip() else None


def resolve_workspace(ws: str | None, request: Request) -> str:
    if ws:
        return workspace_id_for_name(ws)
    return get_application(request).config.deployment.workspace_id


def get_access_gate(request: Request, subject: AccessSubject) -> AccessGate:
    return AccessGate(get_application(request).access_control, subject)


async def request_reader(request: Request, user: AccessSubject) -> ReaderView:
    """What the caller is shown of a protected Skill's text (ADR 0046, ADR 0061).

    The one place a REST surface asks: an administrator is shown the record as it stands, anyone
    else the placeholders.
    """
    application = get_application(request)
    return await reader_view(application.skill_protection, application.access_control, user)


async def enforce_access(
    request: Request,
    user: AccessSubject,
    action: str,
    *,
    workspace: str | None = None,
) -> None:
    try:
        await get_access_gate(request, user).check(action, workspace=workspace)
    except AccessDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from None


async def filter_workspace_records(
    request: Request,
    user: AccessSubject,
    action: str,
    records: Sequence[WorkspaceRecord],
) -> list[WorkspaceRecord]:
    return await get_access_gate(request, user).filter_workspace_records(action, records)


async def authorized_workspaces(
    request: Request,
    user: AccessSubject,
    workspaces: list[str],
    action: str,
) -> set[str]:
    """Return the subset of workspaces this caller may use for one action."""
    return await get_access_gate(request, user).authorized_workspace_ids(action, workspaces)


async def resolve_authorized_query_workspaces(
    request: Request,
    user: AccessSubject,
    *,
    workspaces: list[str] | None,
    all_workspaces: bool,
) -> list[str]:
    """Resolve query targets after applying the caller's existing ACL."""
    try:
        return await get_access_gate(request, user).resolve_query_workspaces(
            get_application(request).corpora,
            default_workspace=get_application(request).config.deployment.workspace_id,
            workspaces=workspace_ids_for_names(workspaces) if workspaces is not None else None,
            all_workspaces=all_workspaces,
        )
    except NoQueryableWorkspacesError:
        raise HTTPException(
            status_code=403,
            detail="No workspaces are available for query",
        ) from None
    except WorkspaceSelectionConflictError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except AccessDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from None
