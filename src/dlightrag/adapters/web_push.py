# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Web Push RFC 8291 encryption and RFC 8292 VAPID signing adapter (ADR 0131 Decision 12).

Uses ``pywebpush`` (``http-ece`` + ``cryptography``) and ``py-vapid`` for all cryptographic
operations, and ``httpx.AsyncClient`` (with redirects disabled) for outbound HTTPS delivery so
unit tests can exercise the full encryption/signing/header/retry pipeline over an in-process
transport.
"""

from __future__ import annotations

import base64
import json
import logging
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

import httpx
from cryptography.hazmat.primitives import serialization
from py_vapid import Vapid
from pywebpush import WebPusher

from dlightrag.application.config.sections import DEFAULT_PUSH_ENDPOINT_HOSTS
from dlightrag.application.notices.push import (
    PushMessage,
    PushSendResult,
    VapidKeyPair,
    validate_push_endpoint,
)

logger = logging.getLogger(__name__)

_VAPID_EXP_SECONDS = 12 * 3600
_DEFAULT_TIMEOUT_SECONDS = 15.0


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    stripped = value.strip()
    if stripped.isdigit():
        return float(int(stripped))
    try:
        target = parsedate_to_datetime(stripped)
        if target.tzinfo is None:
            target = target.replace(tzinfo=UTC)
        delta = (target - datetime.now(UTC)).total_seconds()
        return max(1.0, delta)
    except Exception:
        return None


class PyWebPushKeyGenerator:
    """Generate a P-256 VAPID key pair using ``py-vapid``."""

    def generate(self) -> VapidKeyPair:
        vapid = Vapid()
        vapid.generate_keys()
        private_pem = vapid.private_pem().decode("ascii")
        if vapid.public_key is None:
            raise RuntimeError("VAPID key generation produced no public key")
        raw_public = vapid.public_key.public_bytes(
            encoding=serialization.Encoding.X962,
            format=serialization.PublicFormat.UncompressedPoint,
        )
        public_key = base64.urlsafe_b64encode(raw_public).decode("ascii").rstrip("=")
        return VapidKeyPair(private_pem=private_pem, public_key=public_key)


class PyWebPushTransport:
    """Encrypts with ``pywebpush.WebPusher`` (``aes128gcm``) and signs with ``py_vapid.Vapid``."""

    def __init__(
        self,
        *,
        allowed_hosts: Sequence[str] = DEFAULT_PUSH_ENDPOINT_HOSTS,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self._allowed_hosts = tuple(allowed_hosts)
        self._transport = transport
        self._timeout = timeout

    async def send(
        self,
        *,
        endpoint: str,
        p256dh: str,
        auth: str,
        vapid_private_pem: str,
        sub_origin: str,
        message: PushMessage,
    ) -> PushSendResult:
        # Defense in depth: re-enforce the SSRF endpoint allowlist at the transport boundary.
        endpoint = validate_push_endpoint(endpoint, self._allowed_hosts)
        payload_bytes = json.dumps(
            message.payload, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        pusher = WebPusher(
            {
                "endpoint": endpoint,
                "keys": {"p256dh": p256dh, "auth": auth},
            }
        )
        encoded = pusher.encode(payload_bytes, content_encoding="aes128gcm")
        body = encoded.get("body", b"")
        if isinstance(body, str):
            body = body.encode("utf-8")

        parsed = urlsplit(endpoint)
        aud = f"{parsed.scheme}://{parsed.netloc}"
        vapid = Vapid.from_pem(vapid_private_pem.encode("ascii"))
        vapid_headers = vapid.sign(
            {
                "sub": sub_origin,
                "aud": aud,
                "exp": int(time.time()) + _VAPID_EXP_SECONDS,
            }
        )

        headers: dict[str, str] = {
            "Content-Encoding": "aes128gcm",
            "Content-Type": "application/octet-stream",
            "TTL": str(message.ttl),
            "Urgency": message.urgency,
            "Topic": message.topic,
        }
        for key, value in vapid_headers.items():
            headers[str(key)] = str(value)

        try:
            async with httpx.AsyncClient(
                transport=self._transport,
                follow_redirects=False,
                timeout=self._timeout,
            ) as client:
                response = await client.post(endpoint, content=body, headers=headers)
        except httpx.HTTPError as exc:
            logger.warning("Web Push request failed: %s", type(exc).__name__)
            return PushSendResult(kind="retry", detail=str(exc))

        if 200 <= response.status_code < 300:
            return PushSendResult(kind="sent")
        if response.status_code in (404, 410):
            return PushSendResult(kind="gone", detail=f"HTTP {response.status_code}")
        if response.status_code == 429 or response.status_code >= 500:
            return PushSendResult(
                kind="retry",
                retry_after_seconds=_parse_retry_after(response.headers.get("Retry-After")),
                detail=f"HTTP {response.status_code}",
            )
        # Other 4xx (e.g. 400/401/403): treat as retryable so 5 consecutive failures evict it.
        return PushSendResult(kind="retry", detail=f"HTTP {response.status_code}")


__all__ = ["PyWebPushKeyGenerator", "PyWebPushTransport"]
