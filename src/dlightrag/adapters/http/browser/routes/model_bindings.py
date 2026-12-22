# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Browser-session adapter for Model Bindings, the administrator's Roles page in Settings (ADR 0127).

The routes of the REST adapter, for the signed-in browser: every one needs ``models.manage``.
"""

from fastapi import APIRouter, Request

from dlightrag.adapters.http.browser.deps import (
    enforce_web_access,
    get_application,
    web_actor,
)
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
from dlightrag.application.access.control import AccessAction
from dlightrag.application.model_connections.publication import ModelBindingsAdmin

router = APIRouter(route_class=BindingsRoute)


async def _manager(request: Request) -> ModelBindingsAdmin:
    await enforce_web_access(request, AccessAction.MODELS_MANAGE, None)
    return get_application(request).model_bindings


@router.get("/models/bindings", response_model=BindingsResponse)
async def read_model_bindings(request: Request) -> BindingsResponse:
    bindings = await _manager(request)
    return bindings_response(await bindings.head())


@router.get("/models/bindings/revisions", response_model=RevisionsResponse)
async def list_model_bindings_revisions(request: Request) -> RevisionsResponse:
    bindings = await _manager(request)
    return revisions_response(await bindings.revisions())


@router.post("/models/bindings/revisions/prune", response_model=PruneRevisionsResponse)
async def prune_model_bindings_revisions(request: Request) -> PruneRevisionsResponse:
    bindings = await _manager(request)
    return prune_revisions_response(await bindings.prune_revisions(actor=web_actor(request)))


@router.get("/models/bindings/revisions/{revision}", response_model=PublishedRevisionResponse)
async def read_model_bindings_revision(
    revision: str, request: Request
) -> PublishedRevisionResponse:
    bindings = await _manager(request)
    return published_response(await bindings.revision(revision))


@router.delete("/models/bindings/revisions/{revision}", response_model=DeleteRevisionResponse)
async def delete_model_bindings_revision(revision: str, request: Request) -> DeleteRevisionResponse:
    bindings = await _manager(request)
    return delete_revision_response(
        await bindings.delete_revision(revision, actor=web_actor(request))
    )


@router.post("/models/bindings/publish", response_model=PublicationResponse)
async def publish_model_bindings(
    payload: PublishBindingsPayload, request: Request
) -> PublicationResponse:
    bindings = await _manager(request)
    return publication_response(
        await bindings.publish(
            payload.document,
            expected_revision=payload.expected_revision,
            actor=web_actor(request),
        )
    )


@router.post("/models/bindings/restore", response_model=PublicationResponse)
async def restore_model_bindings(
    payload: RestoreBindingsPayload, request: Request
) -> PublicationResponse:
    bindings = await _manager(request)
    return publication_response(
        await bindings.restore(
            payload.revision,
            expected_revision=payload.expected_revision,
            actor=web_actor(request),
        )
    )


__all__ = ["router"]
