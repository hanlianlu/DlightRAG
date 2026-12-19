# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Transport-neutral caller identity and durable owner projection."""

import hashlib
import re
from collections.abc import Mapping
from typing import Protocol

from pydantic import BaseModel, Field


class Principal(Protocol):
    """Authenticated caller facts every transport's identity carries."""

    @property
    def user_id(self) -> str: ...

    @property
    def auth_mode(self) -> str: ...

    @property
    def claims(self) -> Mapping[str, object]: ...


class UserContext(BaseModel, frozen=True):
    """Authenticated caller facts shared by every transport."""

    user_id: str
    auth_mode: str
    claims: dict[str, object] = Field(default_factory=dict)


# Kept byte for byte: every row a none or simple deployment owns is keyed by it.
DEPLOYMENT_OWNER_ID = hashlib.sha256(b"none\0deployment\0anonymous").hexdigest()


def owner_id_from_principal(
    *,
    auth_mode: str,
    user_id: str,
    issuer: str | None = None,
) -> str:
    """Project an authenticated principal into a stable owner namespace.

    A ``none`` or ``simple`` deployment has one owner, the deployment's: every
    caller it admits is that owner. Only ``jwt`` tells people apart.
    """
    if auth_mode in {"none", "simple"}:
        return DEPLOYMENT_OWNER_ID
    namespace = f"jwt\0{issuer or 'unscoped'}\0{user_id}"
    return hashlib.sha256(namespace.encode("utf-8")).hexdigest()


_OWNER_ID = re.compile(r"[0-9a-f]{64}")


def is_owner_id(value: object) -> bool:
    """Whether ``value`` is an owner id in the form the runtime projects: 64 lowercase hex digits.

    Both projections above are a SHA-256 hex digest, so nothing else names an owner. A command
    that takes an owner id from a person's hands checks it here before the id is used to find
    anything on disk.
    """
    return isinstance(value, str) and _OWNER_ID.fullmatch(value) is not None


def owner_id_from_user(user: Principal | None) -> str:
    """Return the owner that scopes this caller's runs, events, and artifacts."""
    if user is None:
        return DEPLOYMENT_OWNER_ID
    return owner_id_from_principal(
        auth_mode=user.auth_mode,
        user_id=user.user_id,
        issuer=str(user.claims.get("iss") or "") or None,
    )


__all__ = [
    "DEPLOYMENT_OWNER_ID",
    "Principal",
    "UserContext",
    "is_owner_id",
    "owner_id_from_principal",
    "owner_id_from_user",
]
