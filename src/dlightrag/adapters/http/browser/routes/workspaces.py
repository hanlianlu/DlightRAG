# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Web routes for workspace management."""

import logging
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, Form, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse

from dlightrag.adapters.http.browser.deps import (
    enforce_web_access,
    filter_web_workspace_records,
    get_application,
    get_web_access_gate,
)
from dlightrag.adapters.http.browser.file_models import WebCorpusRunReceipt
from dlightrag.adapters.http.browser.routes.corpus_runs import corpus_run_receipt
from dlightrag.adapters.http.browser.workspace_models import (
    WebBootstrapWorkspace,
    project_workspace_records,
)
from dlightrag.application.access.control import AccessAction
from dlightrag.application.access.principal import (
    owner_id_from_user,
)
from dlightrag.application.access.workspaces import WorkspaceRecord
from dlightrag.application.answer.client_contracts import ClientContractModel
from dlightrag.application.corpus_admin.service import workspace_id_for_name
from dlightrag.application.corpus_admin.workspace_catalog import (
    WORKSPACE_CATALOG_PAGE_DEFAULT_LIMIT,
    WORKSPACE_CATALOG_PAGE_MAX_LIMIT,
    WorkspaceCatalogCursorError,
    WorkspaceCatalogPageRequest,
)
from dlightrag.application.errors import ApplicationError
from dlightrag.engine.rag.workspace.workspaces import (
    normalize_workspace,
)

if TYPE_CHECKING:
    from dlightrag.application.application import Application

logger = logging.getLogger(__name__)

router = APIRouter()


def _ordered_unique(workspaces: list[str]) -> list[str]:
    result: list[str] = []
    for workspace in workspaces:
        if workspace and workspace not in result:
            result.append(workspace)
    return result


async def _visible_workspace_names(request: Request, application: Application) -> list[str]:
    records: list[WorkspaceRecord] = [
        {"workspace": workspace} for workspace in await application.corpora.list_workspaces()
    ]
    visible = await filter_web_workspace_records(request, AccessAction.WORKSPACE_QUERY, records)
    return [str(row["workspace"]) for row in visible]


def _default_workspace(request: Request, workspaces: list[str]) -> str:
    """The deployment's default workspace when visible, else the first visible one."""
    default = get_application(request).config.deployment.workspace_id
    if default in workspaces:
        return default
    return workspaces[0] if workspaces else ""


def _set_workspace_cookies(
    response: Response,
    request: Request,
    visible_workspaces: list[str],
    *,
    active_workspaces: list[str] | None = None,
    primary_workspace: str | None = None,
) -> None:
    """Persist selector state using only canonical workspace names.

    All workspace values are server-trusted (sourced from the DB or
    normalized via ``normalize_workspace`` before reaching this function),
    so cookie values are set directly without runtime sanitization.
    """
    canonical_visible = _ordered_unique(
        [normalize_workspace(w) for w in visible_workspaces if normalize_workspace(w)]
    )
    visible = set(canonical_visible)
    if not visible:
        response.delete_cookie("dlightrag_workspace", path="/")
        response.delete_cookie("dlightrag_workspace_ids", path="/")
        return

    canonical_active = _ordered_unique(
        [
            normalize_workspace(w)
            for w in (active_workspaces or [])
            if normalize_workspace(w) in visible
        ]
    )
    active = canonical_active
    if not active:
        fallback = (
            normalize_workspace(primary_workspace)
            if primary_workspace and normalize_workspace(primary_workspace) in visible
            else _default_workspace(request, canonical_visible)
        )
        active = [fallback] if fallback else []
    primary = (
        normalize_workspace(primary_workspace)
        if primary_workspace and normalize_workspace(primary_workspace) in active
        else active[0]
    )
    joined = ",".join(active)
    secure = request.url.scheme == "https"
    response.set_cookie(
        key="dlightrag_workspace",
        value=primary,
        httponly=False,
        samesite="lax",
        secure=secure,
        path="/",
    )
    response.set_cookie(
        key="dlightrag_workspace_ids",
        value=joined,
        httponly=False,
        samesite="lax",
        secure=secure,
        path="/",
    )


def _require_confirmation(name: str, confirm: str) -> None:
    """Type-to-confirm: the typed name must be this workspace's."""
    if not name:
        raise HTTPException(status_code=400, detail="Workspace name cannot be empty")
    if normalize_workspace(name) != normalize_workspace(confirm):
        raise HTTPException(status_code=400, detail="Confirmation name does not match")


class WebWorkspacesPage(ClientContractModel):
    workspaces: list[WebBootstrapWorkspace]
    next_cursor: str | None = None


@router.get("/workspaces", response_model=WebWorkspacesPage)
async def list_workspaces_page(
    request: Request,
    limit: Annotated[
        int,
        Query(ge=1, le=WORKSPACE_CATALOG_PAGE_MAX_LIMIT),
    ] = WORKSPACE_CATALOG_PAGE_DEFAULT_LIMIT,
    cursor: Annotated[str | None, Query(min_length=1, max_length=1024)] = None,
) -> dict[str, Any]:
    """Return one bounded ascending workspace-catalog page for the picker."""
    application = get_application(request)
    try:
        decoded_cursor = (
            application.corpora.workspace_catalog_cursor_codec.decode(cursor)
            if cursor is not None
            else None
        )
        page_request = WorkspaceCatalogPageRequest(limit=limit, cursor=decoded_cursor)
    except (WorkspaceCatalogCursorError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    page = await application.corpora.list_workspace_records_page(page=page_request)
    records = await filter_web_workspace_records(
        request,
        AccessAction.WORKSPACE_QUERY,
        list(page.items),
    )
    return {
        "workspaces": await project_workspace_records(
            get_web_access_gate(request),
            records,
            default_workspace=application.config.deployment.workspace_id,
        ),
        "next_cursor": (
            application.corpora.workspace_catalog_cursor_codec.encode(page.next_cursor)
            if page.next_cursor is not None
            else None
        ),
    }


@router.post("/workspaces/create", response_model=WebBootstrapWorkspace)
async def create_workspace(
    request: Request,
    workspace_name: str = Form(default=""),
):
    """Create a workspace, attributed to the caller, and return it as the Web lists it."""
    from dlightrag.application.corpus_admin.service import validate_workspace_name

    application = get_application(request)

    try:
        name = validate_workspace_name(workspace_name)
        ws = workspace_id_for_name(name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    await enforce_web_access(request, AccessAction.WORKSPACE_CREATE, ws)

    # Initialize workspace (creates the WorkspaceRag); the registry keeps it unique.
    try:
        created = await application.corpora.create_workspace(
            ws,
            display_name=name,
            created_by=owner_id_from_user(getattr(request.state, "user_context", None)),
        )
    except ApplicationError:
        # An existing name, a read-only replica, or unavailable storage answer as themselves.
        raise
    except Exception:
        logger.exception("Workspace creation failed")
        raise HTTPException(
            status_code=500,
            detail="Failed to create workspace; see server logs for details.",
        ) from None

    (item,) = await project_workspace_records(
        get_web_access_gate(request),
        [created],
        default_workspace=application.config.deployment.workspace_id,
    )
    response = JSONResponse(item.model_dump(mode="json"))
    visible_workspaces = await _visible_workspace_names(request, application)
    _set_workspace_cookies(
        response,
        request,
        visible_workspaces,
        active_workspaces=[ws],
        primary_workspace=ws,
    )
    return response


@router.post("/workspaces/reset", response_model=WebCorpusRunReceipt, status_code=202)
async def reset_workspace(
    request: Request,
    workspace_name: str = Form(default=""),
    confirm_name: str = Form(default=""),
):
    """Accept a full Corpus Reset after type-to-confirm verification."""
    application = get_application(request)
    name = workspace_name.strip()
    confirm = confirm_name.strip()

    _require_confirmation(name, confirm)
    ws = workspace_id_for_name(name)
    await enforce_web_access(request, AccessAction.WORKSPACE_RESET, ws)

    try:
        creation = await application.corpus_mutations.create_reset(
            workspace=ws,
            submitted_by=owner_id_from_user(getattr(request.state, "user_context", None)),
        )
    except ApplicationError:
        raise
    except Exception:
        logger.exception("Workspace reset Run acceptance failed")
        raise HTTPException(
            status_code=503,
            detail="Failed to accept Corpus Reset; see server logs for details.",
        ) from None
    return corpus_run_receipt(creation.run, workspace=ws)


@router.post("/workspaces/delete", response_model=WebCorpusRunReceipt, status_code=202)
async def delete_workspace(
    request: Request,
    workspace_name: str = Form(default=""),
    confirm_name: str = Form(default=""),
):
    """Accept Workspace Delete after type-to-confirm verification."""
    application = get_application(request)
    name = workspace_name.strip()
    confirm = confirm_name.strip()

    _require_confirmation(name, confirm)
    ws = workspace_id_for_name(name)
    await enforce_web_access(request, AccessAction.WORKSPACE_DELETE, ws)
    try:
        creation = await application.corpus_mutations.create_workspace_delete(
            workspace=ws,
            submitted_by=owner_id_from_user(getattr(request.state, "user_context", None)),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except ApplicationError:
        raise
    except Exception:
        logger.exception("Workspace Delete Run acceptance failed")
        raise HTTPException(
            status_code=503,
            detail="Failed to accept Workspace Delete; see server logs for details.",
        ) from None
    return corpus_run_receipt(creation.run, workspace=ws)
