# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a Model Connection is, as the store keeps it and as an administrator sees it."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict

from dlightrag.application.errors import (
    ApplicationConflictError,
    ApplicationInputError,
    ApplicationUnavailableError,
)
from dlightrag.application.model_connections.secret import (
    MODEL_CONNECTION_LABEL,
    model_connection_binding,
)

#: ``active`` is usable; ``retired`` is referenced by no head and kept only for the Runs that pinned
#: it; ``revoked`` has had its secret erased and is never usable again.
type ConnectionState = Literal["active", "retired", "revoked"]
type CheckOutcome = Literal["ok", "failed"]
_MAX_NAME_CHARS = 120


def clean_connection_name(name: str) -> str:
    """A Connection's name as it is kept: stripped, 1 to 120 printable characters."""
    name = name.strip()
    if not 1 <= len(name) <= _MAX_NAME_CHARS or not name.isprintable():
        raise ApplicationInputError(
            f"A Connection's name is 1 to {_MAX_NAME_CHARS} printable characters"
        )
    return name


class ModelConnectionsSchemaError(RuntimeError):
    """The durable Model Connections schema is incompatible."""


class ModelConnectionsReadOnlyError(ApplicationUnavailableError):
    """This deployment may read Model Connections but not change them."""

    def __init__(self) -> None:
        super().__init__(
            "This deployment is a read-only replica: it cannot change Model Connections. "
            "Send the change to a writer."
        )


class ModelConnectionInUseError(ApplicationConflictError):
    """The published Model Bindings still call this Connection, so it is not retired."""

    def __init__(self) -> None:
        super().__init__(
            "The published Model Bindings still call this Connection: publish bindings "
            "without it first"
        )


class LastCheck(BaseModel):
    """How the last test call of a Connection went; never a response body."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    at: datetime
    outcome: CheckOutcome
    latency_ms: int
    #: A short, closed-vocabulary name of what failed (``unauthorized``, ``timeout``...), or None.
    error_class: str | None = None


@dataclass(frozen=True, slots=True)
class StoredModelConnection:
    """One Model Connection's row, without its secret."""

    connection_id: str
    name: str
    #: ``None`` is an SDK's own default endpoint. Fixed at creation: the endpoint is part of the
    #: model fingerprint, so a new endpoint is a new Connection.
    base_url: str | None
    state: ConnectionState
    secret_version: int
    #: ``None`` once the secret is erased.
    key_tag: str | None
    last_check: LastCheck | None
    created_at: datetime
    created_by: str
    updated_at: datetime
    updated_by: str


@dataclass(frozen=True, slots=True)
class SealedModelConnection:
    """A Connection's sealed secret, as the store hands it to be opened or sealed again."""

    connection_id: str
    secret_version: int
    key_id: str
    envelope: str = field(repr=False)

    @property
    def label(self) -> str:
        return MODEL_CONNECTION_LABEL

    @property
    def binding(self) -> tuple[str, str]:
        return model_connection_binding(self.connection_id, self.secret_version)

    @property
    def position(self) -> tuple[str]:
        """Connections are kept in the order of their ids."""
        return (self.connection_id,)


@dataclass(frozen=True, slots=True)
class ConnectionAccess:
    """What a call needs of a Connection, from one row at one moment: its endpoint, its state, the
    version of its secret and that secret sealed. No display field, so a name or a last check that
    this release cannot read never keeps a key from being opened."""

    connection_id: str
    base_url: str | None
    state: ConnectionState
    secret_version: int
    #: ``None`` once the secret is erased (the Connection was revoked).
    envelope: str | None = field(repr=False)


@dataclass(frozen=True, slots=True)
class ModelConnectionView:
    """What Settings shows of a Connection. No secret, key or header value, and no path or query
    of its endpoint: the host says where it is called, and the name says which account."""

    connection_id: str
    name: str
    #: The endpoint's host and port; ``None`` where the SDK's default endpoint is used.
    host: str | None
    state: ConnectionState
    secret_version: int
    key_tag: str | None
    last_check: LastCheck | None
    created_at: datetime
    created_by: str
    updated_at: datetime
    updated_by: str
    #: The 6-hex tag of every key currently sealed in the Connection, in pool order.
    key_tags: tuple[str, ...] = ()

    @classmethod
    def of(
        cls, stored: StoredModelConnection, *, key_tags: tuple[str, ...] | None = None
    ) -> ModelConnectionView:
        resolved_tags = (
            key_tags
            if key_tags is not None
            else (() if stored.key_tag is None else (stored.key_tag,))
        )
        return cls(
            connection_id=stored.connection_id,
            name=stored.name,
            host=None if stored.base_url is None else urlsplit(stored.base_url).netloc,
            state=stored.state,
            secret_version=stored.secret_version,
            key_tag=stored.key_tag,
            key_tags=resolved_tags,
            last_check=stored.last_check,
            created_at=stored.created_at,
            created_by=stored.created_by,
            updated_at=stored.updated_at,
            updated_by=stored.updated_by,
        )


@dataclass(frozen=True, slots=True)
class RotationFailure:
    """One place a rotated key did not pass its check: where the published Model Bindings make the
    call that failed, and the class of its failure. A client words both, in its own language."""

    #: ``None`` for a call the published bindings do not make: a rotation that named its own use.
    where: str | None
    error_class: str


@dataclass(frozen=True, slots=True)
class RotationResult:
    """A rotated Connection, and each place its new key did not pass its check (none, when it did
    or when there was nothing to check)."""

    connection: ModelConnectionView
    failures: tuple[RotationFailure, ...] = ()


__all__ = [
    "CheckOutcome",
    "ConnectionAccess",
    "ConnectionState",
    "LastCheck",
    "ModelConnectionInUseError",
    "ModelConnectionView",
    "ModelConnectionsReadOnlyError",
    "ModelConnectionsSchemaError",
    "RotationFailure",
    "RotationResult",
    "SealedModelConnection",
    "StoredModelConnection",
    "clean_connection_name",
]
