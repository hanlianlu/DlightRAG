# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Shared HTTP contract for Model Connection routes.

A secret is write-only: a request may carry keys and request headers, and no response ever does.
A body that does not parse names its field and never repeats its value, so a mistyped key is not
echoed back.
"""

from collections.abc import Mapping
from datetime import datetime
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from dlightrag.application.model_connections.models import (
    ConnectionState,
    LastCheck,
    ModelConnectionView,
    RotationResult,
)
from dlightrag.application.model_connections.secret import (
    MAX_KEYS,
    ConnectionSecret,
    KeySlot,
)
from dlightrag.application.model_connections.uses import ConnectionUse


class _Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class _SecretPayload(ConnectionSecret):
    """A body that carries a secret beside what else it says, flat, as the keys and headers."""

    def secret(self) -> ConnectionSecret:
        return ConnectionSecret(keys=self.keys, headers=self.headers)


class CreateConnectionPayload(_SecretPayload):
    """A new Connection: a name, an endpoint that never changes, and its secret."""

    name: str
    #: ``null`` is the SDK's own default endpoint.
    base_url: str | None = None


class RenameConnectionPayload(_Payload):
    name: str


class RotateConnectionPayload(_Payload):
    """A Connection's new secret (either full replacement via ``keys`` or granular per-slot
    rotation via ``key_slots``), and the use to check it for, if any."""

    keys: tuple[SecretStr, ...] | None = None
    key_slots: tuple[KeySlot, ...] | None = None
    headers: Mapping[str, SecretStr] = {}
    keep_headers: bool = False
    #: Without a use there is nothing to call, and the Connection reads as unchecked afterwards.
    use: ConnectionUse | None = None

    @model_validator(mode="after")
    def _validate_secret_shape(self) -> Self:
        if (self.keys is None) == (self.key_slots is None):
            raise ValueError("rotate states either keys or key_slots, not both")
        if self.keys is not None:
            if self.keep_headers:
                raise ValueError("keep_headers requires key_slots")
            ConnectionSecret(keys=self.keys, headers=self.headers)
        elif self.key_slots is not None:
            if not 1 <= len(self.key_slots) <= MAX_KEYS:
                raise ValueError(f"a Connection holds between 1 and {MAX_KEYS} keys")
            if self.keep_headers and self.headers:
                raise ValueError("headers cannot be set when keep_headers is true")
            if not self.keep_headers and self.headers:
                ConnectionSecret(keys=(SecretStr("placeholder"),), headers=self.headers)
        return self

    def secret(self) -> ConnectionSecret | None:
        if self.keys is None:
            return None
        return ConnectionSecret(keys=self.keys, headers=self.headers)


class CheckConnectionPayload(_Payload):
    use: ConnectionUse


class ModelConnectionResponse(BaseModel):
    """A Connection as an administrator sees it: never a key, header value or envelope."""

    model_config = ConfigDict(from_attributes=True)

    connection_id: str
    name: str
    host: str | None
    state: ConnectionState
    secret_version: int
    key_tag: str | None
    key_tags: list[str] = Field(default_factory=list)
    last_check: LastCheck | None
    created_at: datetime
    created_by: str
    updated_at: datetime
    updated_by: str


class ModelConnectionsResponse(BaseModel):
    connections: list[ModelConnectionResponse]


class RotationFailureResponse(BaseModel):
    """One call the new key did not pass: where the published bindings make it (``null`` for a call
    the rotation named itself) and the class of its failure, which a client words."""

    model_config = ConfigDict(from_attributes=True)

    where: str | None
    error_class: str


class RotationResponse(BaseModel):
    connection: ModelConnectionResponse
    #: Each call the new key was saved but did not pass; empty when it passed every check.
    failures: list[RotationFailureResponse]


def connection_response(view: ModelConnectionView) -> ModelConnectionResponse:
    return ModelConnectionResponse.model_validate(view)


def connections_response(views: tuple[ModelConnectionView, ...]) -> ModelConnectionsResponse:
    return ModelConnectionsResponse(connections=[connection_response(view) for view in views])


def rotation_response(result: RotationResult) -> RotationResponse:
    return RotationResponse(
        connection=connection_response(result.connection),
        failures=[RotationFailureResponse.model_validate(item) for item in result.failures],
    )


__all__ = [
    "CheckConnectionPayload",
    "CreateConnectionPayload",
    "ModelConnectionResponse",
    "ModelConnectionsResponse",
    "RenameConnectionPayload",
    "RotateConnectionPayload",
    "RotationFailureResponse",
    "RotationResponse",
    "connection_response",
    "connections_response",
    "rotation_response",
]
