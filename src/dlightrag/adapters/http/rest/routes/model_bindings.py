# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""REST adapter for Model Bindings: which Connection's model each role calls (ADR 0127).

Every route needs ``models.manage``, a deployment-wide action. A reader replica reads the head
and its history but cannot publish.
"""

from fastapi import APIRouter, Depends, Request

from dlightrag.adapters.http.model_bindings import (
    BindingsResponse,
    BindingsRoute,
    DeleteRevisionResponse,
    PruneRevisionsResponse,
    PublicationResponse,
    PublishBindingsPayload,
    PublishedRevisionResponse,
    RestoreBindingsPayload,
    RevisionsResponse,
    bindings_response,
    delete_revision_response,
    prune_revisions_response,
    publication_response,
    published_response,
    revisions_response,
)
from dlightrag.adapters.http.rest.auth import get_current_user
from dlightrag.adapters.http.rest.routes.deps import enforce_access, get_application
from dlightrag.application.access.control import AccessAction
from dlightrag.application.access.principal import UserContext
from dlightrag.application.model_connections.publication import ModelBindingsAdmin

router = APIRouter(route_class=BindingsRoute)


async def _manager(request: Request, user: UserContext) -> ModelBindingsAdmin:
    await enforce_access(request, user, AccessAction.MODELS_MANAGE)
    return get_application(request).model_bindings


@router.get("/models/bindings", response_model=BindingsResponse)
async def read_model_bindings(
    request: Request, user: UserContext = Depends(get_current_user)
) -> BindingsResponse:
    bindings = await _manager(request, user)
    return bindings_response(await bindings.head())


@router.get("/models/bindings/revisions", response_model=RevisionsResponse)
async def list_model_bindings_revisions(
    request: Request, user: UserContext = Depends(get_current_user)
) -> RevisionsResponse:
    bindings = await _manager(request, user)
    return revisions_response(await bindings.revisions())


@router.post("/models/bindings/revisions/prune", response_model=PruneRevisionsResponse)
async def prune_model_bindings_revisions(
    request: Request, user: UserContext = Depends(get_current_user)
) -> PruneRevisionsResponse:
    bindings = await _manager(request, user)
    return prune_revisions_response(await bindings.prune_revisions(actor=user.user_id))


@router.get("/models/bindings/revisions/{revision}", response_model=PublishedRevisionResponse)
async def read_model_bindings_revision(
    revision: str, request: Request, user: UserContext = Depends(get_current_user)
) -> PublishedRevisionResponse:
    bindings = await _manager(request, user)
    return published_response(await bindings.revision(revision))


@router.delete("/models/bindings/revisions/{revision}", response_model=DeleteRevisionResponse)
async def delete_model_bindings_revision(
    revision: str, request: Request, user: UserContext = Depends(get_current_user)
) -> DeleteRevisionResponse:
    bindings = await _manager(request, user)
    return delete_revision_response(await bindings.delete_revision(revision, actor=user.user_id))


@router.post("/models/bindings/publish", response_model=PublicationResponse)
async def publish_model_bindings(
    payload: PublishBindingsPayload,
    request: Request,
    user: UserContext = Depends(get_current_user),
) -> PublicationResponse:
    bindings = await _manager(request, user)
    return publication_response(
        await bindings.publish(
            payload.document, expected_revision=payload.expected_revision, actor=user.user_id
        )
    )


@router.post("/models/bindings/restore", response_model=PublicationResponse)
async def restore_model_bindings(
    payload: RestoreBindingsPayload,
    request: Request,
    user: UserContext = Depends(get_current_user),
) -> PublicationResponse:
    bindings = await _manager(request, user)
    return publication_response(
        await bindings.restore(
            payload.revision, expected_revision=payload.expected_revision, actor=user.user_id
        )
    )


__all__ = ["router"]
