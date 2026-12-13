# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Browser-session adapter for Model Connections, the administrator's page in Settings (ADR 0127).

The routes of the REST adapter, for the signed-in browser: every one needs ``models.manage``, and
no response carries a secret.
"""

from uuid import UUID

from fastapi import APIRouter, Request

from dlightrag.adapters.http.browser.deps import (
    enforce_web_access,
    get_application,
    web_actor,
)
from dlightrag.adapters.http.model_connections import (
    CheckConnectionPayload,
    CreateConnectionPayload,
    ModelConnectionResponse,
    ModelConnectionsResponse,
    RenameConnectionPayload,
    RotateConnectionPayload,
    RotationResponse,
    connection_response,
    connections_response,
    rotation_response,
)
from dlightrag.application.access.control import AccessAction
from dlightrag.application.model_connections.service import ModelConnections

router = APIRouter()


async def _manager(request: Request) -> ModelConnections:
    await enforce_web_access(request, AccessAction.MODELS_MANAGE, None)
    return get_application(request).model_connections


@router.get("/models/connections", response_model=ModelConnectionsResponse)
async def list_model_connections(request: Request) -> ModelConnectionsResponse:
    connections = await _manager(request)
    return connections_response(await connections.list_connections())


@router.post("/models/connections", response_model=ModelConnectionResponse, status_code=201)
async def create_model_connection(
    payload: CreateConnectionPayload, request: Request
) -> ModelConnectionResponse:
    connections = await _manager(request)
    return connection_response(
        await connections.create(
            name=payload.name,
            base_url=payload.base_url,
            secret=payload.secret(),
            actor=web_actor(request),
        )
    )


@router.get("/models/connections/{connection_id}", response_model=ModelConnectionResponse)
async def read_model_connection(connection_id: UUID, request: Request) -> ModelConnectionResponse:
    connections = await _manager(request)
    return connection_response(await connections.read(str(connection_id)))


@router.patch("/models/connections/{connection_id}", response_model=ModelConnectionResponse)
async def rename_model_connection(
    connection_id: UUID, payload: RenameConnectionPayload, request: Request
) -> ModelConnectionResponse:
    connections = await _manager(request)
    return connection_response(
        await connections.rename(str(connection_id), name=payload.name, actor=web_actor(request))
    )


@router.post("/models/connections/{connection_id}/rotate", response_model=RotationResponse)
async def rotate_model_connection(
    connection_id: UUID, payload: RotateConnectionPayload, request: Request
) -> RotationResponse:
    connections = await _manager(request)
    return rotation_response(
        await connections.rotate(
            str(connection_id),
            secret=payload.secret(),
            key_slots=payload.key_slots,
            headers=payload.headers,
            keep_headers=payload.keep_headers,
            use=payload.use,
            actor=web_actor(request),
        )
    )


@router.post("/models/connections/{connection_id}/check", response_model=ModelConnectionResponse)
async def check_model_connection(
    connection_id: UUID, payload: CheckConnectionPayload, request: Request
) -> ModelConnectionResponse:
    connections = await _manager(request)
    return connection_response(
        await connections.check(str(connection_id), use=payload.use, actor=web_actor(request))
    )


@router.post("/models/connections/{connection_id}/retire", response_model=ModelConnectionResponse)
async def retire_model_connection(connection_id: UUID, request: Request) -> ModelConnectionResponse:
    connections = await _manager(request)
    return connection_response(
        await connections.retire(str(connection_id), actor=web_actor(request))
    )


@router.post("/models/connections/{connection_id}/revoke", response_model=ModelConnectionResponse)
async def revoke_model_connection(connection_id: UUID, request: Request) -> ModelConnectionResponse:
    connections = await _manager(request)
    return connection_response(
        await connections.revoke(str(connection_id), actor=web_actor(request))
    )


__all__ = ["router"]
