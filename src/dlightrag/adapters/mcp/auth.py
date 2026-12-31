# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""MCP OAuth resource-server integration over DlightRAG authentication."""

from typing import cast

from mcp.server.auth.provider import AccessToken

from dlightrag.application.access.authentication import (
    AuthenticationError,
    authenticate_bearer_token,
    verify_bearer_token_async,
)
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.settings.projections import authentication_settings

_DEFAULT_AUTHENTICATE_BEARER_TOKEN = authenticate_bearer_token


def _token_scopes(claims: dict[str, object]) -> list[str]:
    value = claims.get("scope", claims.get("scp"))
    if isinstance(value, str):
        return list(dict.fromkeys(value.split()))
    if isinstance(value, list):
        items = cast(list[object], value)
        scopes = [item.strip() for item in items if isinstance(item, str) and item.strip()]
        return list(dict.fromkeys(scopes))
    return []


class DlightRAGTokenVerifier:
    """MCP TokenVerifier backed by DlightRAG's configured JWT verifier."""

    def __init__(self, config: DlightragConfig, *, resource: str | None = None) -> None:
        self._settings = authentication_settings(config, audience=resource)
        self._resource = resource

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            if authenticate_bearer_token is not _DEFAULT_AUTHENTICATE_BEARER_TOKEN:
                user = authenticate_bearer_token(token, self._settings)
            else:
                user = await verify_bearer_token_async(token, self._settings)
        except AuthenticationError as exc:
            if exc.kind != "verifier_misconfigured":
                return None
            raise

        claims = dict(user.claims)
        client_id = claims.get("azp") or claims.get("client_id") or user.user_id
        expires_at = claims.get("exp")
        return AccessToken(
            token=token,
            client_id=str(client_id),
            scopes=_token_scopes(user.claims),
            expires_at=expires_at if isinstance(expires_at, int) else None,
            resource=self._resource,
            subject=user.user_id,
            claims=claims,
        )
