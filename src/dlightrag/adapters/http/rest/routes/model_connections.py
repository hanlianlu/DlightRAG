# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""REST adapter for Model Connections: where models are called and with which key (ADR 0127).

Every route needs ``models.manage``, a deployment-wide action: ordinary callers never see a
Connection. Secrets are write-only.
"""

from uuid import UUID

from fastapi import APIRouter, Depends, Request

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
from dlightrag.adapters.http.rest.auth import get_current_user
from dlightrag.adapters.http.rest.routes.deps import enforce_access, get_application
from dlightrag.application.access.control import AccessAction
from dlightrag.application.access.principal import UserContext
from dlightrag.application.model_connections.service import ModelConnections

router = APIRouter()


async def _manager(request: Request, user: UserContext) -> ModelConnections:
    await enforce_access(request, user, AccessAction.MODELS_MANAGE)
    return get_application(request).model_connections


@router.get("/models/connections", response_model=ModelConnectionsResponse)
async def list_model_connections(
    request: Request, user: UserContext = Depends(get_current_user)
) -> ModelConnectionsResponse:
    connections = await _manager(request, user)
    return connections_response(await connections.list_connections())


@router.post("/models/connections", response_model=ModelConnectionResponse, status_code=201)
async def create_model_connection(
    payload: CreateConnectionPayload,
    request: Request,
    user: UserContext = Depends(get_current_user),
) -> ModelConnectionResponse:
    connections = await _manager(request, user)
    return connection_response(
        await connections.create(
            name=payload.name,
            base_url=payload.base_url,
            secret=payload.secret(),
            actor=user.user_id,
        )
    )


@router.get("/models/connections/{connection_id}", response_model=ModelConnectionResponse)
async def read_model_connection(
    connection_id: UUID, request: Request, user: UserContext = Depends(get_current_user)
) -> ModelConnectionResponse:
    connections = await _manager(request, user)
    return connection_response(await connections.read(str(connection_id)))


@router.patch("/models/connections/{connection_id}", response_model=ModelConnectionResponse)
async def rename_model_connection(
    connection_id: UUID,
    payload: RenameConnectionPayload,
    request: Request,
    user: UserContext = Depends(get_current_user),
) -> ModelConnectionResponse:
    connections = await _manager(request, user)
    return connection_response(
        await connections.rename(str(connection_id), name=payload.name, actor=user.user_id)
    )


@router.post("/models/connections/{connection_id}/rotate", response_model=RotationResponse)
async def rotate_model_connection(
    connection_id: UUID,
    payload: RotateConnectionPayload,
    request: Request,
    user: UserContext = Depends(get_current_user),
) -> RotationResponse:
    connections = await _manager(request, user)
    return rotation_response(
        await connections.rotate(
            str(connection_id),
            secret=payload.secret(),
            key_slots=payload.key_slots,
            headers=payload.headers,
            keep_headers=payload.keep_headers,
            use=payload.use,
            actor=user.user_id,
        )
    )


@router.post("/models/connections/{connection_id}/check", response_model=ModelConnectionResponse)
async def check_model_connection(
    connection_id: UUID,
    payload: CheckConnectionPayload,
    request: Request,
    user: UserContext = Depends(get_current_user),
) -> ModelConnectionResponse:
    connections = await _manager(request, user)
    return connection_response(
        await connections.check(str(connection_id), use=payload.use, actor=user.user_id)
    )


@router.post("/models/connections/{connection_id}/retire", response_model=ModelConnectionResponse)
async def retire_model_connection(
    connection_id: UUID, request: Request, user: UserContext = Depends(get_current_user)
) -> ModelConnectionResponse:
    connections = await _manager(request, user)
    return connection_response(await connections.retire(str(connection_id), actor=user.user_id))


@router.post("/models/connections/{connection_id}/revoke", response_model=ModelConnectionResponse)
async def revoke_model_connection(
    connection_id: UUID, request: Request, user: UserContext = Depends(get_current_user)
) -> ModelConnectionResponse:
    connections = await _manager(request, user)
    return connection_response(await connections.revoke(str(connection_id), actor=user.user_id))


__all__ = ["router"]
