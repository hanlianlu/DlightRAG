# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Web Push delivery planning, endpoint allowlist, and subscription lifecycle (ADR 0042 §5).

Web Push is the one out-of-band channel the product owns. This module holds:
- the endpoint SSRF boundary (``https`` on default port under ``notices.push.endpoint_hosts``);
- the pure delivery planner (alerts now, actions coalesced, hourly cap with summary at hour turn,
  ``info`` and resolved Notices skipped);
- the payload builder (<= 2 KiB, localized; its words are the server's, and the only text a Run wrote
  that it carries is ``schedule.flagged``'s one line and ``schedule.check_set``'s command, the body
  cut to fit);
- the ``PushService`` coordinating VAPID keys, sealed subscriptions, access checks at send time,
  and delivery with backoff and failure eviction.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal, Protocol
from urllib.parse import urlsplit

from pydantic import SecretStr

from dlightrag.application.access.control import (
    AccessAction,
    AccessControl,
    AccessDeniedError,
)
from dlightrag.application.access.principal import UserContext, owner_id_from_user
from dlightrag.application.access.standing import StandingAge, StandingAgeSource
from dlightrag.application.notices.model import NoticeRecord, Severity
from dlightrag.application.notices.registry import NoticeRegistry
from dlightrag.application.notices.settings import NoticesSettings
from dlightrag.application.policies.service import PolicyUnreadableError
from dlightrag.engine.credential_cipher import CredentialCipher, UnreadableEnvelope
from dlightrag.engine.credential_reseal import SealedStore

logger = logging.getLogger(__name__)

#: Seal labels under the deployment's CredentialCipher key ring.
VAPID_SEAL_LABEL = "web-push-vapid"
VAPID_SEAL_BINDING: tuple[str, ...] = ("vapid",)
SUBSCRIPTION_SEAL_LABEL = "web-push-subscription"

#: Delivery loop cadence and age/failure constants (ADR 0042 §5).
PUSH_DELIVERY_INTERVAL_SECONDS = 15.0
PUSH_SUBSCRIPTION_MAX_AGE = timedelta(days=90)
PUSH_MAX_FAILURES = 5
PUSH_TTL_SECONDS = 86_400
PUSH_MAX_PAYLOAD_BYTES = 2048
PUSH_CLAIM_BATCH_SIZE = 50
PUSH_CLAIM_LEASE_SECONDS = 60

_BASE_BACKOFF_SECONDS = 30.0
_MAX_BACKOFF_SECONDS = 3600.0
_SUMMARY_TOPIC = "notices"
_SUMMARY_TAG = "notices"
_LOCAL_ORIGINS = frozenset({"localhost", "127.0.0.1", "::1"})
_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


class PushDisabledError(RuntimeError):
    """Web Push is unavailable (no key ring configured or disabled by the notices policy)."""


class PushEndpointError(ValueError):
    """A push subscription endpoint or key payload failed validation."""


def endpoint_sha256(endpoint: str) -> str:
    """SHA-256 hex digest of a normalized push endpoint, kept plain for uniqueness."""
    return hashlib.sha256(endpoint.encode("utf-8")).hexdigest()


def validate_push_endpoint(endpoint: str, allowed_hosts: Sequence[str]) -> str:
    """Enforce the Web Push SSRF boundary: ``https`` on default port under ``allowed_hosts``."""
    cleaned = endpoint.strip()
    if not cleaned or len(cleaned) > 2048:
        raise PushEndpointError("Push endpoint must be a non-empty URL up to 2048 characters")
    if any(ord(ch) < 32 or ch.isspace() or ch == "\\" for ch in cleaned):
        raise PushEndpointError("Push endpoint contains illegal characters")
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() != "https":
        raise PushEndpointError("Push endpoint must use https")
    if parsed.username is not None or parsed.password is not None:
        raise PushEndpointError("Push endpoint must not include credentials")
    if parsed.fragment:
        raise PushEndpointError("Push endpoint must not include a fragment")
    try:
        port = parsed.port
    except ValueError as exc:
        raise PushEndpointError("Push endpoint has an invalid port") from exc
    if port is not None and port != 443:
        raise PushEndpointError("Push endpoint must use the default HTTPS port")
    hostname = parsed.hostname
    if not hostname:
        raise PushEndpointError("Push endpoint must include a hostname")
    host = hostname.lower()
    if (
        len(host) > 253
        or host.startswith(".")
        or host.endswith(".")
        or ".." in host
        or not all(_DNS_LABEL_RE.fullmatch(label) for label in host.split("."))
    ):
        raise PushEndpointError(f"Push endpoint host {host!r} is not a valid DNS hostname")
    normalized_allowed = [h.lower().rstrip(".") for h in allowed_hosts if h.strip()]
    if not any(host == allowed or host.endswith(f".{allowed}") for allowed in normalized_allowed):
        raise PushEndpointError(f"Push endpoint host {host!r} is not on the allowed list")
    return cleaned


def _decode_b64url(value: str, field_name: str) -> bytes:
    cleaned = value.strip()
    if not cleaned:
        raise PushEndpointError(f"Push subscription {field_name} key is required")
    padding = "=" * (-len(cleaned) % 4)
    try:
        return base64.urlsafe_b64decode(cleaned + padding)
    except Exception as exc:
        raise PushEndpointError(
            f"Push subscription {field_name} key is not valid base64url"
        ) from exc


def validate_push_keys(p256dh: str, auth: str) -> tuple[str, str]:
    """Validate Web Push ECDH public key (65-byte uncompressed P-256) and 16-byte auth secret."""
    p256dh_clean = p256dh.strip()
    auth_clean = auth.strip()
    raw_p256dh = _decode_b64url(p256dh_clean, "p256dh")
    raw_auth = _decode_b64url(auth_clean, "auth")
    if len(raw_p256dh) != 65 or raw_p256dh[0] != 0x04:
        raise PushEndpointError("Push subscription p256dh must be a 65-byte uncompressed P-256 key")
    if len(raw_auth) != 16:
        raise PushEndpointError("Push subscription auth secret must be 16 bytes")
    return p256dh_clean, auth_clean


def validate_origin(origin: str) -> str:
    """Validate and normalize the registration origin used as the VAPID ``sub`` claim."""
    cleaned = origin.strip().rstrip("/")
    parsed = urlsplit(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise PushEndpointError("Origin must be an absolute http(s) origin")
    if parsed.username is not None or parsed.password is not None:
        raise PushEndpointError("Origin must not contain credentials")
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise PushEndpointError("Origin must not contain a path, query, or fragment")
    if parsed.scheme == "http" and parsed.hostname.lower() not in _LOCAL_ORIGINS:
        raise PushEndpointError("Non-local origin must use https")
    try:
        port = parsed.port
    except ValueError as exc:
        raise PushEndpointError("Origin has an invalid port") from exc
    host = parsed.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    default_port = 443 if parsed.scheme == "https" else 80
    if port is not None and port != default_port:
        return f"{parsed.scheme}://{host}:{port}"
    return f"{parsed.scheme}://{host}"


def topic_for_key(key: str) -> str:
    """Derive a valid RFC 8030 Topic header (<= 32 URL-safe chars) from a Notice key."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")[:24]


_ELLIPSIS = "…"


def _encoded_payload_len(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _bounded_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Ensure the JSON-encoded payload fits strictly within ``PUSH_MAX_PAYLOAD_BYTES``."""
    if _encoded_payload_len(payload) <= PUSH_MAX_PAYLOAD_BYTES:
        return payload
    bounded = dict(payload)
    for field in ("body", "title"):
        if _encoded_payload_len(bounded) <= PUSH_MAX_PAYLOAD_BYTES:
            return bounded
        text = str(bounded.get(field, ""))
        if not text:
            continue
        # Binary-search the longest prefix (with ellipsis) whose JSON-serialized payload fits.
        lo, hi = 0, len(text)
        best = ""
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = f"{text[:mid].rstrip()}{_ELLIPSIS}" if mid > 0 else ""
            bounded[field] = candidate
            if _encoded_payload_len(bounded) <= PUSH_MAX_PAYLOAD_BYTES:
                best = candidate
                lo = mid + 1
            else:
                hi = mid - 1
        bounded[field] = best
    return bounded


def _summary_words(count: int, locale: str) -> tuple[str, str]:
    if locale.lower().startswith("zh"):
        return f"有 {count} 条通知需要处理", "打开通知列表查看。"
    return f"{count} notices need you", "Open Notices to review them."


@dataclass(frozen=True, slots=True)
class VapidKeyPair:
    """P-256 VAPID key pair: PEM private key (sealed in PG) and URL-safe base64 public key."""

    private_pem: str
    public_key: str


@dataclass(frozen=True, slots=True)
class StoredVapidKey:
    """The one-row VAPID key stored in PostgreSQL; satisfies ``SealedRecord`` for key ring reseal."""

    key_id: str
    envelope: str
    public_key: str

    @property
    def label(self) -> str:
        return VAPID_SEAL_LABEL

    @property
    def binding(self) -> tuple[str, ...]:
        return VAPID_SEAL_BINDING

    @property
    def position(self) -> tuple[str, ...]:
        return VAPID_SEAL_BINDING


@dataclass(frozen=True, slots=True)
class PushSubscriptionSecret:
    """The capability sealed inside a subscription's envelope."""

    endpoint: str
    p256dh: str
    auth: str

    def to_json(self) -> str:
        return json.dumps(
            {"endpoint": self.endpoint, "p256dh": self.p256dh, "auth": self.auth},
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, raw: str) -> PushSubscriptionSecret:
        data = json.loads(raw)
        return cls(
            endpoint=str(data["endpoint"]),
            p256dh=str(data["p256dh"]),
            auth=str(data["auth"]),
        )


@dataclass(frozen=True, slots=True)
class StoredPushSubscription:
    """One browser push subscription row; satisfies ``SealedRecord`` for key ring reseal."""

    subscription_id: str
    owner_id: str
    endpoint_hash: str
    key_id: str
    envelope: str
    principal: UserContext
    locale: str
    origin: str
    created_at: datetime
    renewed_at: datetime
    delivered_seq: int
    window_started_at: datetime | None
    sent_in_window: int
    failures: int
    next_attempt_at: datetime | None = None

    @property
    def label(self) -> str:
        return SUBSCRIPTION_SEAL_LABEL

    @property
    def binding(self) -> tuple[str, ...]:
        return (self.subscription_id,)

    @property
    def position(self) -> tuple[str, ...]:
        return (self.subscription_id,)


@dataclass(frozen=True, slots=True)
class PushMessage:
    """One outbound Web Push message ready for encryption and transport."""

    payload: dict[str, Any]
    topic: str
    urgency: Literal["high", "normal"]
    ttl: int = PUSH_TTL_SECONDS


@dataclass(frozen=True, slots=True)
class ClaimedSubscriptions:
    """One batch of due push subscriptions claimed under ``FOR UPDATE SKIP LOCKED``."""

    now: datetime
    max_seq: int
    subscriptions: tuple[StoredPushSubscription, ...]


@dataclass(frozen=True, slots=True)
class DeliveryPlan:
    """Pure output of ``plan_push_delivery``."""

    messages: tuple[PushMessage, ...]
    advance_seq: int | None
    window_started_at: datetime | None
    sent_in_window: int
    wait_until: datetime | None


@dataclass(frozen=True, slots=True)
class PushSendResult:
    """Outcome of one push service HTTP POST."""

    kind: Literal["sent", "gone", "retry"]
    retry_after_seconds: float | None = None
    detail: str = ""


def _single_message(
    notice: NoticeRecord,
    render: Callable[[NoticeRecord, str], tuple[str, str]],
    locale: str,
) -> PushMessage:
    title, body = render(notice, locale)
    payload = _bounded_payload(
        {
            "v": 1,
            "notice_id": notice.notice_id,
            "title": title,
            "body": body,
            "severity": str(notice.severity),
            "url": f"/web/notices/{notice.notice_id}",
            "tag": f"notice:{notice.key}",
        }
    )
    return PushMessage(
        payload=payload,
        topic=topic_for_key(notice.key),
        urgency="high" if notice.severity is Severity.ALERT else "normal",
    )


def _summary_message(notices: Sequence[NoticeRecord], locale: str) -> PushMessage:
    has_alert = any(n.severity is Severity.ALERT for n in notices)
    title, body = _summary_words(len(notices), locale)
    payload = _bounded_payload(
        {
            "v": 1,
            "count": len(notices),
            "title": title,
            "body": body,
            "severity": str(Severity.ALERT if has_alert else Severity.ACTION),
            "url": "/web/notices",
            "tag": _SUMMARY_TAG,
        }
    )
    return PushMessage(
        payload=payload,
        topic=_SUMMARY_TOPIC,
        urgency="high" if has_alert else "normal",
    )


def plan_push_delivery(
    *,
    openings: Sequence[NoticeRecord],
    render: Callable[[NoticeRecord, str], tuple[str, str]],
    locale: str,
    now: datetime,
    coalesce_seconds: int,
    hourly_cap: int,
    window_started_at: datetime | None,
    sent_in_window: int,
) -> DeliveryPlan:
    """Pure delivery planner (ADR 0042 §5).

    - ``alert`` openings go immediately (``Urgency: high``).
    - ``action`` openings wait until the oldest is ``coalesce_seconds`` old, then go as one
      message (the Notice's own words if there is one, or ``"N notices need you"`` linking to the
      inbox if there are more).
    - At most ``hourly_cap`` messages leave for one device in an hour; what the cap holds goes as
      one summary when the hour turns.
    - ``info`` and resolved Notices are skipped.
    """
    ordered = sorted(openings, key=lambda n: n.opened_seq)
    max_all_seq = ordered[-1].opened_seq if ordered else None
    eligible = [
        n
        for n in ordered
        if n.resolved_at is None and n.severity in (Severity.ALERT, Severity.ACTION)
    ]
    if not eligible:
        return DeliveryPlan(
            messages=(),
            advance_seq=max_all_seq,
            window_started_at=window_started_at,
            sent_in_window=sent_in_window,
            wait_until=None,
        )

    hour = timedelta(hours=1)
    window_expired = window_started_at is None or (now - window_started_at) >= hour
    was_capped = (
        window_started_at is not None
        and (now - window_started_at) >= hour
        and sent_in_window >= hourly_cap
        and any(n.opened_at < window_started_at + hour for n in eligible)
    )
    cur_window_start = now if (window_expired or window_started_at is None) else window_started_at
    cur_sent = 0 if window_expired else sent_in_window
    remaining = max(0, hourly_cap - cur_sent)

    if remaining == 0:
        return DeliveryPlan(
            messages=(),
            advance_seq=None,
            window_started_at=cur_window_start,
            sent_in_window=cur_sent,
            wait_until=cur_window_start + hour,
        )

    if was_capped:
        msg = (
            _single_message(eligible[0], render, locale)
            if len(eligible) == 1
            else _summary_message(eligible, locale)
        )
        return DeliveryPlan(
            messages=(msg,),
            advance_seq=max_all_seq,
            window_started_at=cur_window_start,
            sent_in_window=cur_sent + 1,
            wait_until=None,
        )

    alerts = [n for n in eligible if n.severity is Severity.ALERT]
    actions = [n for n in eligible if n.severity is Severity.ACTION]

    if alerts:
        messages: list[PushMessage] = []
        sent_alerts = alerts[:remaining]
        for alert in sent_alerts:
            messages.append(_single_message(alert, render, locale))
        budget_left = remaining - len(sent_alerts)
        last_alert_seq = sent_alerts[-1].opened_seq

        if len(sent_alerts) < len(alerts):
            # Hit hourly cap mid-alert-burst; hold remaining alerts until the hour turns.
            # Only advance seq if no unsent action preceded last_alert_seq.
            earlier_actions = [a for a in actions if a.opened_seq < last_alert_seq]
            advance = None if earlier_actions else last_alert_seq
            return DeliveryPlan(
                messages=tuple(messages),
                advance_seq=advance,
                window_started_at=cur_window_start,
                sent_in_window=cur_sent + len(messages),
                wait_until=cur_window_start + hour,
            )

        if not actions:
            return DeliveryPlan(
                messages=tuple(messages),
                advance_seq=max_all_seq,
                window_started_at=cur_window_start,
                sent_in_window=cur_sent + len(messages),
                wait_until=None,
            )

        oldest_action_at = min(a.opened_at for a in actions)
        ready_at = oldest_action_at + timedelta(seconds=coalesce_seconds)
        has_earlier_action = any(a.opened_seq < last_alert_seq for a in actions)
        if now >= ready_at or has_earlier_action:
            if budget_left > 0:
                action_msg = (
                    _single_message(actions[0], render, locale)
                    if len(actions) == 1
                    else _summary_message(actions, locale)
                )
                messages.append(action_msg)
                return DeliveryPlan(
                    messages=tuple(messages),
                    advance_seq=max_all_seq,
                    window_started_at=cur_window_start,
                    sent_in_window=cur_sent + len(messages),
                    wait_until=None,
                )
            # Budget exhausted by alerts; hold actions until the hour turns.
            return DeliveryPlan(
                messages=tuple(messages),
                advance_seq=None if has_earlier_action else last_alert_seq,
                window_started_at=cur_window_start,
                sent_in_window=cur_sent + len(messages),
                wait_until=cur_window_start + hour,
            )

        # Actions all opened after the last alert and are still coalescing.
        return DeliveryPlan(
            messages=tuple(messages),
            advance_seq=last_alert_seq,
            window_started_at=cur_window_start,
            sent_in_window=cur_sent + len(messages),
            wait_until=ready_at,
        )

    # Actions only.
    oldest_action_at = min(a.opened_at for a in actions)
    ready_at = oldest_action_at + timedelta(seconds=coalesce_seconds)
    if now < ready_at:
        return DeliveryPlan(
            messages=(),
            advance_seq=None,
            window_started_at=window_started_at,
            sent_in_window=sent_in_window,
            wait_until=ready_at,
        )

    msg = (
        _single_message(actions[0], render, locale)
        if len(actions) == 1
        else _summary_message(actions, locale)
    )
    return DeliveryPlan(
        messages=(msg,),
        advance_seq=max_all_seq,
        window_started_at=cur_window_start,
        sent_in_window=cur_sent + 1,
        wait_until=None,
    )


def backoff_seconds(failures: int, retry_after_seconds: float | None) -> float:
    """Compute retry delay from Retry-After or exponential backoff."""
    if retry_after_seconds is not None and retry_after_seconds > 0:
        return min(retry_after_seconds, _MAX_BACKOFF_SECONDS)
    return min(_BASE_BACKOFF_SECONDS * (2 ** max(0, failures - 1)), _MAX_BACKOFF_SECONDS)


# -- Ports -----------------------------------------------------------------------------------


class PushKeyStore(SealedStore[StoredVapidKey], Protocol):
    async def get(self) -> StoredVapidKey | None: ...

    async def ensure(self, *, key_id: str, envelope: str, public_key: str) -> StoredVapidKey:
        """Insert the VAPID key if absent, returning whatever stands."""
        ...

    async def replace(self, *, key_id: str, envelope: str, public_key: str) -> StoredVapidKey:
        """Replace the VAPID key (rotation)."""
        ...

    async def replace_and_drop_subscriptions(
        self, *, key_id: str, envelope: str, public_key: str
    ) -> int:
        """Atomically replace the VAPID key and drop all existing push subscriptions."""
        ...


class PushSubscriptionStore(SealedStore[StoredPushSubscription], Protocol):
    async def find_subscription_id(self, *, owner_id: str, endpoint_hash: str) -> str | None:
        """Return the existing subscription_id for ``(owner_id, endpoint_hash)``, if any."""
        ...

    async def upsert(
        self,
        *,
        subscription_id: str,
        owner_id: str,
        endpoint_hash: str,
        key_id: str,
        envelope: str,
        principal: UserContext,
        locale: str,
        origin: str,
    ) -> str:
        """Insert or renew a subscription; returns its subscription_id.

        An endpoint is one browser and belongs to whoever registers it now: the same
        ``endpoint_hash`` leaves every other owner in the same transaction.
        """
        ...

    async def delete_by_endpoint_hash(self, *, owner_id: str, endpoint_hash: str) -> bool: ...

    async def delete_by_id(self, subscription_id: str) -> None: ...

    async def delete_all(self) -> int: ...

    async def sweep_stale(self, *, max_age: timedelta) -> int: ...

    async def claim_due(self, *, limit: int, lease_seconds: int) -> ClaimedSubscriptions:
        """Claim subscriptions with pending openings (``FOR UPDATE SKIP LOCKED``)."""
        ...

    async def pending_openings(
        self,
        *,
        owner_id: str,
        include_deployment: bool,
        after_seq: int,
        types: Sequence[str],
    ) -> tuple[NoticeRecord, ...]: ...

    async def record_delivery(
        self,
        subscription_id: str,
        *,
        delivered_seq: int | None,
        window_started_at: datetime | None,
        sent_in_window: int,
        failures: int,
        next_attempt_at: datetime | None,
    ) -> None: ...


class VapidKeyGenerator(Protocol):
    def generate(self) -> VapidKeyPair: ...


class PushTransport(Protocol):
    async def send(
        self,
        *,
        endpoint: str,
        p256dh: str,
        auth: str,
        vapid_private_pem: str,
        sub_origin: str,
        message: PushMessage,
    ) -> PushSendResult: ...


# -- Service ---------------------------------------------------------------------------------


class PushService:
    """Coordinates VAPID keys, subscription registration, access checks, and delivery."""

    def __init__(
        self,
        *,
        keys: PushKeyStore,
        subscriptions: PushSubscriptionStore,
        registry: NoticeRegistry,
        access: AccessControl,
        settings: Callable[[], Awaitable[NoticesSettings]],
        cipher: CredentialCipher | None,
        transport: PushTransport,
        key_generator: VapidKeyGenerator,
        allowed_hosts: Sequence[str],
        standing_age: StandingAgeSource,
    ) -> None:
        self._keys = keys
        self._subscriptions = subscriptions
        self._registry = registry
        self._access = access
        self._settings = settings
        self._cipher = cipher
        self._transport = transport
        self._key_generator = key_generator
        self._allowed_hosts = tuple(allowed_hosts)
        #: How long the principal a subscription stored is trusted without a visit renewing it: the one rule
        #: and the one Runtime Policy (``standing``) a Schedule's identity and a conversation's recorded
        #: standing are held to as well, asked for when a subscription is judged and never held.
        self._standing_age = standing_age

    @property
    def has_key_ring(self) -> bool:
        return self._cipher is not None and self._cipher.active_key_id is not None

    async def ensure_vapid_key(self) -> StoredVapidKey | None:
        """Create and seal one VAPID key pair on writer first start when a key ring exists."""
        if not self.has_key_ring or self._cipher is None:
            return None
        existing = await self._keys.get()
        if existing is not None:
            return existing
        pair = self._key_generator.generate()
        key_id, envelope = self._cipher.seal(
            SecretStr(pair.private_pem), label=VAPID_SEAL_LABEL, binding=VAPID_SEAL_BINDING
        )
        return await self._keys.ensure(key_id=key_id, envelope=envelope, public_key=pair.public_key)

    async def bootstrap_vapid_public_key(self) -> str | None:
        """The VAPID public key for Web bootstrap, or ``None`` when push is disabled."""
        if not self.has_key_ring:
            return None
        try:
            policy = await self._settings()
        except PolicyUnreadableError:
            logger.warning("The notices policy is unreadable; Web Push is disabled")
            return None
        if not policy.push:
            return None
        stored = await self._keys.get()
        return None if stored is None else stored.public_key

    async def register_subscription(
        self,
        *,
        user: UserContext,
        endpoint: str,
        p256dh: str,
        auth: str,
        locale: str,
        origin: str,
    ) -> str:
        """Validate, seal, and store/renew one browser push subscription."""
        if not self.has_key_ring or self._cipher is None:
            raise PushDisabledError("Web Push requires a configured credential key ring")
        try:
            policy = await self._settings()
        except PolicyUnreadableError as exc:
            raise PushDisabledError("The notices policy is unreadable") from exc
        if not policy.push:
            raise PushDisabledError("Web Push is disabled by the notices policy")

        clean_endpoint = validate_push_endpoint(endpoint, self._allowed_hosts)
        clean_p256dh, clean_auth = validate_push_keys(p256dh, auth)
        clean_origin = validate_origin(origin)
        clean_locale = (locale.strip() or "en")[:32]
        owner_id = owner_id_from_user(user)
        ep_hash = endpoint_sha256(clean_endpoint)
        existing_id = await self._subscriptions.find_subscription_id(
            owner_id=owner_id, endpoint_hash=ep_hash
        )
        sub_id = existing_id or str(uuid.uuid4())
        secret = PushSubscriptionSecret(
            endpoint=clean_endpoint, p256dh=clean_p256dh, auth=clean_auth
        )
        secret_json = secret.to_json()
        key_id, envelope = self._cipher.seal(
            SecretStr(secret_json), label=SUBSCRIPTION_SEAL_LABEL, binding=(sub_id,)
        )
        stored_id = await self._subscriptions.upsert(
            subscription_id=sub_id,
            owner_id=owner_id,
            endpoint_hash=ep_hash,
            key_id=key_id,
            envelope=envelope,
            principal=user,
            locale=clean_locale,
            origin=clean_origin,
        )
        if stored_id != sub_id:
            # Concurrent first-insert race: re-seal bound to the winning subscription_id.
            key_id, envelope = self._cipher.seal(
                SecretStr(secret_json), label=SUBSCRIPTION_SEAL_LABEL, binding=(stored_id,)
            )
            await self._subscriptions.upsert(
                subscription_id=stored_id,
                owner_id=owner_id,
                endpoint_hash=ep_hash,
                key_id=key_id,
                envelope=envelope,
                principal=user,
                locale=clean_locale,
                origin=clean_origin,
            )
        return stored_id

    async def unregister_subscription(self, *, user: UserContext, endpoint: str) -> bool:
        """Delete the caller's subscription matching ``endpoint``."""
        cleaned = endpoint.strip()
        if not cleaned:
            raise PushEndpointError("Push endpoint is required")
        return await self._subscriptions.delete_by_endpoint_hash(
            owner_id=owner_id_from_user(user),
            endpoint_hash=endpoint_sha256(cleaned),
        )

    async def rotate_vapid_key(self) -> int:
        """Atomically replace the VAPID key pair and drop every existing push subscription."""
        if not self.has_key_ring or self._cipher is None:
            raise PushDisabledError("Web Push requires a configured credential key ring")
        pair = self._key_generator.generate()
        key_id, envelope = self._cipher.seal(
            SecretStr(pair.private_pem), label=VAPID_SEAL_LABEL, binding=VAPID_SEAL_BINDING
        )
        return await self._keys.replace_and_drop_subscriptions(
            key_id=key_id, envelope=envelope, public_key=pair.public_key
        )

    async def sweep(self) -> int:
        """Delete subscriptions not renewed for 90 days."""
        deleted = await self._subscriptions.sweep_stale(max_age=PUSH_SUBSCRIPTION_MAX_AGE)
        if deleted:
            logger.info("Swept %s stale push subscriptions", deleted)
        return deleted

    async def deliver_once(self) -> int:
        """One writer delivery look: claim due subscriptions, plan, and send."""
        if not self.has_key_ring or self._cipher is None:
            return 0
        try:
            policy = await self._settings()
        except PolicyUnreadableError:
            logger.warning("The notices policy is unreadable; no push is sent")
            return 0
        if not policy.push:
            return 0
        stored_key = await self._keys.get()
        if stored_key is None:
            return 0
        try:
            vapid_private_pem = self._cipher.open(
                stored_key.envelope, label=VAPID_SEAL_LABEL, binding=VAPID_SEAL_BINDING
            ).get_secret_value()
        except UnreadableEnvelope:
            logger.warning("VAPID private key envelope could not be opened; skipping push delivery")
            return 0

        claimed = await self._subscriptions.claim_due(
            limit=PUSH_CLAIM_BATCH_SIZE, lease_seconds=PUSH_CLAIM_LEASE_SECONDS
        )
        if not claimed.subscriptions:
            return 0

        # How long a device is trusted without its person is one Runtime Policy read once for the whole look, and
        # not once for each subscription each time: a document that cannot be read fails closed for the look.
        try:
            age: StandingAge | None = await self._standing_age()
        except PolicyUnreadableError:
            logger.warning("The standing policy is unreadable; no deployment notice is pushed")
            age = None
        total_sent = 0
        for sub in claimed.subscriptions:
            total_sent += await self._deliver_subscription(
                sub,
                now=claimed.now,
                claimed_max_seq=claimed.max_seq,
                policy=policy,
                vapid_private_pem=vapid_private_pem,
                standing_age=age,
            )
        return total_sent

    async def _can_receive_deployment(
        self, sub: StoredPushSubscription, now: datetime, standing_age: StandingAge | None
    ) -> bool:
        if standing_age is None or standing_age.expired(sub.renewed_at, now):
            return False
        try:
            await self._access.check(sub.principal, AccessAction.DEPLOYMENT_NOTICES_READ)
            return True
        except AccessDeniedError:
            return False
        except Exception:
            logger.warning(
                "Access check or policy read failed during push delivery for subscription %s; "
                "omitting deployment notices",
                sub.subscription_id,
                exc_info=True,
            )
            return False

    def _render(self, notice: NoticeRecord, locale: str) -> tuple[str, str]:
        notice_type = self._registry.get(notice.type)
        if notice_type is None:
            return notice.type, ""
        words = notice_type.render(notice.params, locale)
        return words.title, words.body

    async def _deliver_subscription(
        self,
        sub: StoredPushSubscription,
        *,
        now: datetime,
        claimed_max_seq: int,
        policy: NoticesSettings,
        vapid_private_pem: str,
        standing_age: StandingAge | None,
    ) -> int:
        if self._cipher is None:
            return 0
        try:
            secret = PushSubscriptionSecret.from_json(
                self._cipher.open(
                    sub.envelope, label=SUBSCRIPTION_SEAL_LABEL, binding=(sub.subscription_id,)
                ).get_secret_value()
            )
        except UnreadableEnvelope, ValueError, KeyError:
            logger.warning(
                "Push subscription %s envelope is unreadable; leaving untouched",
                sub.subscription_id,
            )
            return 0

        try:
            endpoint = validate_push_endpoint(secret.endpoint, self._allowed_hosts)
        except PushEndpointError:
            logger.warning(
                "Push subscription %s endpoint is no longer allowed; deleting",
                sub.subscription_id,
            )
            await self._subscriptions.delete_by_id(sub.subscription_id)
            return 0

        include_deployment = await self._can_receive_deployment(sub, now, standing_age)
        openings = await self._subscriptions.pending_openings(
            owner_id=sub.owner_id,
            include_deployment=include_deployment,
            after_seq=sub.delivered_seq,
            types=self._registry.names,
        )
        plan = plan_push_delivery(
            openings=openings,
            render=self._render,
            locale=sub.locale,
            now=now,
            coalesce_seconds=policy.push_coalesce_seconds,
            hourly_cap=policy.push_hourly_cap,
            window_started_at=sub.window_started_at,
            sent_in_window=sub.sent_in_window,
        )

        sent = 0
        for message in plan.messages:
            result = await self._transport.send(
                endpoint=endpoint,
                p256dh=secret.p256dh,
                auth=secret.auth,
                vapid_private_pem=vapid_private_pem,
                sub_origin=sub.origin,
                message=message,
            )
            if result.kind == "sent":
                sent += 1
                continue
            if result.kind == "gone":
                await self._subscriptions.delete_by_id(sub.subscription_id)
                return sent
            # Retryable failure (429 / 5xx / network error).
            failures = sub.failures + 1
            if failures >= PUSH_MAX_FAILURES:
                await self._subscriptions.delete_by_id(sub.subscription_id)
                return sent
            delay = backoff_seconds(failures, result.retry_after_seconds)
            base_sent = plan.sent_in_window - len(plan.messages)
            await self._subscriptions.record_delivery(
                sub.subscription_id,
                delivered_seq=None,
                window_started_at=plan.window_started_at,
                sent_in_window=max(0, base_sent + sent),
                failures=failures,
                next_attempt_at=now + timedelta(seconds=delay),
            )
            return sent

        advance_seq = plan.advance_seq
        if (
            advance_seq is None
            and not plan.messages
            and plan.wait_until is None
            and claimed_max_seq > sub.delivered_seq
        ):
            # Claimed because of an opening this subscriber cannot see (e.g. a deployment notice
            # for a non-admin) or an unknown type; advance past the snapshot so we do not re-claim.
            advance_seq = claimed_max_seq

        await self._subscriptions.record_delivery(
            sub.subscription_id,
            delivered_seq=advance_seq,
            window_started_at=plan.window_started_at,
            sent_in_window=plan.sent_in_window,
            failures=0,
            next_attempt_at=plan.wait_until,
        )
        return sent


__all__ = [
    "PUSH_CLAIM_BATCH_SIZE",
    "PUSH_CLAIM_LEASE_SECONDS",
    "PUSH_DELIVERY_INTERVAL_SECONDS",
    "PUSH_MAX_FAILURES",
    "PUSH_MAX_PAYLOAD_BYTES",
    "PUSH_SUBSCRIPTION_MAX_AGE",
    "PUSH_TTL_SECONDS",
    "SUBSCRIPTION_SEAL_LABEL",
    "VAPID_SEAL_BINDING",
    "VAPID_SEAL_LABEL",
    "ClaimedSubscriptions",
    "DeliveryPlan",
    "PushDisabledError",
    "PushEndpointError",
    "PushKeyStore",
    "PushMessage",
    "PushSendResult",
    "PushService",
    "PushSubscriptionSecret",
    "PushSubscriptionStore",
    "PushTransport",
    "StoredPushSubscription",
    "StoredVapidKey",
    "VapidKeyGenerator",
    "VapidKeyPair",
    "backoff_seconds",
    "endpoint_sha256",
    "plan_push_delivery",
    "topic_for_key",
    "validate_origin",
    "validate_push_endpoint",
    "validate_push_keys",
]
