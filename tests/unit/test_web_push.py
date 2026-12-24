# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Unit tests for ADR 0042 Slice 3: Web Push planner, allowlist, adapter, service, and CLI."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import UTC, datetime, timedelta
from typing import Any

import http_ece
import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from py_vapid import Vapid
from pydantic import SecretStr

from dlightrag.adapters.notices_cli import build_parser
from dlightrag.adapters.postgres.notices_push import PUSH_MIGRATION, PUSH_SCHEMA_TABLES
from dlightrag.adapters.postgres.owner_data import _WITHHELD_COLUMN_HINTS
from dlightrag.adapters.web_push import PyWebPushKeyGenerator, PyWebPushTransport
from dlightrag.application.access.control import (
    AccessAction,
    AccessDeniedError,
    AccessSubject,
)
from dlightrag.application.access.principal import UserContext, owner_id_from_user
from dlightrag.application.access.standing import StandingAge
from dlightrag.application.config.sections import DEFAULT_PUSH_ENDPOINT_HOSTS, NoticesPushConfig
from dlightrag.application.notices.core_types import CORE_TYPES
from dlightrag.application.notices.model import (
    DEPLOYMENT,
    Audience,
    NoticeRecord,
    Severity,
    Target,
    TargetKind,
)
from dlightrag.application.notices.push import (
    PUSH_MAX_FAILURES,
    PUSH_MAX_PAYLOAD_BYTES,
    PUSH_TTL_SECONDS,
    SUBSCRIPTION_SEAL_LABEL,
    VAPID_SEAL_BINDING,
    VAPID_SEAL_LABEL,
    ClaimedSubscriptions,
    PushDisabledError,
    PushEndpointError,
    PushMessage,
    PushSendResult,
    PushService,
    StoredPushSubscription,
    StoredVapidKey,
    backoff_seconds,
    plan_push_delivery,
    topic_for_key,
    validate_origin,
    validate_push_endpoint,
    validate_push_keys,
)
from dlightrag.application.notices.registry import NoticeRegistry
from dlightrag.application.notices.settings import NoticesSettings
from dlightrag.application.policies.service import PolicyUnreadableError
from dlightrag.engine.credential_cipher import CredentialCipher
from tests.support.standing import age_of

_BASE_TIME = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)


def _make_cipher() -> CredentialCipher:
    key = base64.urlsafe_b64encode(os.urandom(32)).decode("ascii")
    return CredentialCipher(SecretStr(json.dumps({"active": "k1", "keys": {"k1": key}})))


class _RoleAccessControl:
    def __init__(self, *, admin_role: str | None = "admin") -> None:
        self._admin_role = admin_role

    async def check(
        self,
        subject: AccessSubject,
        action: str,
        *,
        workspace: str | None = None,  # noqa: ARG002
    ) -> None:
        if action == AccessAction.DEPLOYMENT_NOTICES_READ:
            if self._admin_role is None:
                return
            if subject is None or subject.claims.get("role") != self._admin_role:
                raise AccessDeniedError("denied")

    async def filter_workspaces(
        self,
        subject: AccessSubject,  # noqa: ARG002
        action: str,  # noqa: ARG002
        workspaces: Sequence[str],
    ) -> list[str]:
        return list(workspaces)

    async def filter_run_submitters(
        self,
        subject: AccessSubject,  # noqa: ARG002
        *,
        workspace: str,  # noqa: ARG002
        submitters: AbstractSet[str],
    ) -> set[str]:
        return set(submitters)

    async def require_query(
        self,
        subject: AccessSubject,  # noqa: ARG002
        /,
        *,
        workspaces: Sequence[str],  # noqa: ARG002
    ) -> None:
        return None

    async def fingerprint(self) -> str:
        return "role"

    async def standing(
        self,
        subject: AccessSubject,  # noqa: ARG002
        /,
        *,
        confirmed_at: datetime | None = None,  # noqa: ARG002
    ) -> dict[str, object]:
        return {}

    async def readable(
        self,
        standing: Mapping[str, object],  # noqa: ARG002
        /,
        *,
        owner_id: str,  # noqa: ARG002
        workspaces: Sequence[str],
    ) -> list[str]:
        return list(workspaces)


def _make_subscription_keys() -> tuple[ec.EllipticCurvePrivateKey, str, bytes, str]:
    private_key = ec.generate_private_key(ec.SECP256R1())
    raw_pub = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.X962,
        format=serialization.PublicFormat.UncompressedPoint,
    )
    p256dh = base64.urlsafe_b64encode(raw_pub).decode("ascii").rstrip("=")
    raw_auth = os.urandom(16)
    auth = base64.urlsafe_b64encode(raw_auth).decode("ascii").rstrip("=")
    return private_key, p256dh, raw_auth, auth


def _notice(
    seq: int,
    *,
    severity: Severity = Severity.ACTION,
    audience: Audience | None = None,
    key: str | None = None,
    opened_at: datetime = _BASE_TIME,
    resolved_at: datetime | None = None,
    notice_type: str = "goal.blocked",
    params: dict[str, Any] | None = None,
) -> NoticeRecord:
    return NoticeRecord(
        notice_id=f"notice-{seq}",
        type=notice_type,
        audience=audience or Audience("alice"),
        key=key or f"goal.blocked:g-{seq}",
        severity=severity,
        params=params or {"goal": f"Goal {seq}", "reason": "needs approval"},
        target=Target(kind=TargetKind.CONVERSATION, ref=f"conv-{seq}"),
        opened_seq=seq,
        opened_at=opened_at,
        first_raised_at=opened_at,
        last_raised_at=opened_at,
        occurrences=1,
        resolved_at=resolved_at,
        resolved_by=None,
    )


def _render_stub(notice: NoticeRecord, locale: str) -> tuple[str, str]:
    return (f"[{locale}] Title {notice.notice_id}", f"Body for {notice.key}")


# -- Pure delivery planner tests --------------------------------------------------------------


def test_planner_sends_alert_immediately() -> None:
    alert = _notice(1, severity=Severity.ALERT, key="models.broken:chat", opened_at=_BASE_TIME)
    plan = plan_push_delivery(
        openings=[alert],
        render=_render_stub,
        locale="en",
        now=_BASE_TIME + timedelta(seconds=1),
        coalesce_seconds=120,
        hourly_cap=6,
        window_started_at=None,
        sent_in_window=0,
    )
    assert len(plan.messages) == 1
    msg = plan.messages[0]
    assert msg.urgency == "high"
    assert msg.ttl == PUSH_TTL_SECONDS
    assert msg.topic == topic_for_key("models.broken:chat")
    assert msg.payload["v"] == 1
    assert msg.payload["notice_id"] == "notice-1"
    assert msg.payload["tag"] == "notice:models.broken:chat"
    assert msg.payload["url"] == "/web/notices/notice-1"
    assert plan.advance_seq == 1
    assert plan.sent_in_window == 1
    assert plan.wait_until is None


def test_planner_coalesces_actions_and_summarizes_multiple() -> None:
    a1 = _notice(1, severity=Severity.ACTION, opened_at=_BASE_TIME)
    a2 = _notice(2, severity=Severity.ACTION, opened_at=_BASE_TIME + timedelta(seconds=30))

    # Before coalesce_seconds: waits, sends nothing.
    waiting = plan_push_delivery(
        openings=[a1, a2],
        render=_render_stub,
        locale="en",
        now=_BASE_TIME + timedelta(seconds=60),
        coalesce_seconds=120,
        hourly_cap=6,
        window_started_at=None,
        sent_in_window=0,
    )
    assert waiting.messages == ()
    assert waiting.advance_seq is None
    assert waiting.wait_until == _BASE_TIME + timedelta(seconds=120)

    # After coalesce_seconds: sends one summary message.
    ready = plan_push_delivery(
        openings=[a1, a2],
        render=_render_stub,
        locale="en",
        now=_BASE_TIME + timedelta(seconds=120),
        coalesce_seconds=120,
        hourly_cap=6,
        window_started_at=None,
        sent_in_window=0,
    )
    assert len(ready.messages) == 1
    msg = ready.messages[0]
    assert msg.urgency == "normal"
    assert msg.topic == "notices"
    assert msg.payload["count"] == 2
    assert msg.payload["title"] == "2 notices need you"
    assert msg.payload["url"] == "/web/notices"
    assert msg.payload["tag"] == "notices"
    assert ready.advance_seq == 2
    assert ready.sent_in_window == 1

    # Single action after coalesce uses the notice's own words.
    single = plan_push_delivery(
        openings=[a1],
        render=_render_stub,
        locale="en",
        now=_BASE_TIME + timedelta(seconds=120),
        coalesce_seconds=120,
        hourly_cap=6,
        window_started_at=None,
        sent_in_window=0,
    )
    assert len(single.messages) == 1
    assert single.messages[0].payload["notice_id"] == "notice-1"
    assert single.messages[0].payload["url"] == "/web/notices/notice-1"


def test_planner_enforces_hourly_cap_and_summarizes_at_hour_turn() -> None:
    alerts = [
        _notice(i, severity=Severity.ALERT, opened_at=_BASE_TIME + timedelta(minutes=10))
        for i in range(1, 4)
    ]
    # Already at cap (6/6) inside the current hour -> holds until hour turns.
    capped = plan_push_delivery(
        openings=alerts,
        render=_render_stub,
        locale="en",
        now=_BASE_TIME + timedelta(minutes=20),
        coalesce_seconds=120,
        hourly_cap=6,
        window_started_at=_BASE_TIME,
        sent_in_window=6,
    )
    assert capped.messages == ()
    assert capped.advance_seq is None
    assert capped.wait_until == _BASE_TIME + timedelta(hours=1)

    # Once the hour turns, everything held leaves as one summary.
    turned = plan_push_delivery(
        openings=alerts,
        render=_render_stub,
        locale="zh",
        now=_BASE_TIME + timedelta(hours=1, seconds=1),
        coalesce_seconds=120,
        hourly_cap=6,
        window_started_at=_BASE_TIME,
        sent_in_window=6,
    )
    assert len(turned.messages) == 1
    msg = turned.messages[0]
    assert msg.payload["count"] == 3
    assert "3" in msg.payload["title"]
    assert msg.urgency == "high"
    assert turned.advance_seq == 3
    assert turned.sent_in_window == 1


def test_planner_skips_info_and_resolved_notices() -> None:
    info = _notice(1, severity=Severity.INFO)
    resolved = _notice(2, severity=Severity.ALERT, resolved_at=_BASE_TIME + timedelta(seconds=5))
    plan = plan_push_delivery(
        openings=[info, resolved],
        render=_render_stub,
        locale="en",
        now=_BASE_TIME + timedelta(minutes=5),
        coalesce_seconds=120,
        hourly_cap=6,
        window_started_at=None,
        sent_in_window=0,
    )
    assert plan.messages == ()
    assert plan.advance_seq == 2
    assert plan.wait_until is None


def test_planner_bounds_payload_under_2kb() -> None:
    alert = _notice(1, severity=Severity.ALERT)
    for title, body in (
        ("T" * 500, "B" * 4000),
        ('"' * 300, ('\\"\\n你' * 600)),
    ):
        plan = plan_push_delivery(
            openings=[alert],
            render=lambda _n, _l, t=title, b=body: (t, b),
            locale="en",
            now=_BASE_TIME,
            coalesce_seconds=120,
            hourly_cap=6,
            window_started_at=None,
            sent_in_window=0,
        )
        encoded = json.dumps(
            plan.messages[0].payload, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        assert len(encoded) <= PUSH_MAX_PAYLOAD_BYTES


def test_planner_fresh_opening_hours_after_capped_window_still_coalesces() -> None:
    # Previous window 12:00-13:00 hit cap (6/6), but this action opened at 15:00 (after window end).
    fresh_action = _notice(
        10,
        severity=Severity.ACTION,
        opened_at=_BASE_TIME + timedelta(hours=3),
    )
    plan = plan_push_delivery(
        openings=[fresh_action],
        render=_render_stub,
        locale="en",
        now=_BASE_TIME + timedelta(hours=3, seconds=30),
        coalesce_seconds=120,
        hourly_cap=6,
        window_started_at=_BASE_TIME,
        sent_in_window=6,
    )
    assert plan.messages == ()
    assert plan.advance_seq is None
    assert plan.wait_until == _BASE_TIME + timedelta(hours=3, seconds=120)


# -- SSRF endpoint allowlist & key validation tests -------------------------------------------


def test_endpoint_allowlist_and_validation() -> None:
    for host in DEFAULT_PUSH_ENDPOINT_HOSTS:
        assert validate_push_endpoint(f"https://{host}/push/abc", DEFAULT_PUSH_ENDPOINT_HOSTS)
        assert validate_push_endpoint(f"https://sub.{host}/push/abc", DEFAULT_PUSH_ENDPOINT_HOSTS)

    for bad in (
        "http://fcm.googleapis.com/push/abc",
        "https://fcm.googleapis.com:8443/push/abc",
        "https://user:pass@fcm.googleapis.com/push/abc",
        "https://fcm.googleapis.com/push/abc#frag",
        "https://fcm.googleapis.com./push/abc",
        "https://.fcm.googleapis.com/push/abc",
        "https://sub..fcm.googleapis.com/push/abc",
        "https://bad_label.fcm.googleapis.com/push/abc",
        "https://fcm.googleapis.com\\@evil.example.com/push/abc",
        "https://evil.example.com/push/abc",
        "https://fcm.googleapis.com.evil.com/push/abc",
        "https://127.0.0.1/push/abc",
        "",
    ):
        with pytest.raises(PushEndpointError):
            validate_push_endpoint(bad, DEFAULT_PUSH_ENDPOINT_HOSTS)

    cfg = NoticesPushConfig.model_validate({"endpoint_hosts": ["FCM.GOOGLEAPIS.COM."]})
    assert cfg.endpoint_hosts == ("fcm.googleapis.com",)
    with pytest.raises(ValueError):
        NoticesPushConfig.model_validate({"endpoint_hosts": ["https://fcm.googleapis.com"]})

    _, p256dh, _, auth = _make_subscription_keys()
    assert validate_push_keys(p256dh, auth) == (p256dh, auth)
    with pytest.raises(PushEndpointError):
        validate_push_keys("not-a-key", auth)
    with pytest.raises(PushEndpointError):
        validate_push_keys(p256dh, "short")

    assert validate_origin("https://app.example.com/") == "https://app.example.com"
    assert validate_origin("http://localhost:8100") == "http://localhost:8100"
    with pytest.raises(PushEndpointError):
        validate_origin("http://app.example.com")


# -- Push adapter (RFC 8291 decrypt + VAPID JWT verify + headers + HTTP status) ---------------


@pytest.mark.asyncio
async def test_pywebpush_transport_encrypts_signs_and_sets_headers() -> None:
    sub_priv, p256dh, raw_auth, auth = _make_subscription_keys()
    vapid_pair = PyWebPushKeyGenerator().generate()
    endpoint = "https://fcm.googleapis.com/fcm/send/test-device-1"
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = request.content
        return httpx.Response(201)

    transport = PyWebPushTransport(transport=httpx.MockTransport(handler))
    message = PushMessage(
        payload={
            "v": 1,
            "notice_id": "n-1",
            "title": "Goal blocked",
            "body": "Open the conversation to resume.",
            "severity": "alert",
            "url": "/web/notices/n-1",
            "tag": "notice:goal.blocked:g-1",
        },
        topic=topic_for_key("goal.blocked:g-1"),
        urgency="high",
    )
    result = await transport.send(
        endpoint=endpoint,
        p256dh=p256dh,
        auth=auth,
        vapid_private_pem=vapid_pair.private_pem,
        sub_origin="https://dlight.example.com",
        message=message,
    )
    assert result.kind == "sent"
    assert captured["url"] == endpoint

    headers = {k.lower(): v for k, v in captured["headers"].items()}
    assert headers["ttl"] == str(PUSH_TTL_SECONDS)
    assert headers["urgency"] == "high"
    assert headers["topic"] == message.topic
    assert headers["content-encoding"] == "aes128gcm"

    # Verify RFC 8291 decryption with the test subscription's private key and auth secret.
    decrypted = http_ece.decrypt(
        captured["body"],
        private_key=sub_priv,
        auth_secret=raw_auth,
        version="aes128gcm",
    )
    assert json.loads(decrypted.decode("utf-8")) == message.payload

    # Verify VAPID JWT signature against the public key.
    auth_header = headers["authorization"]
    assert auth_header.startswith("vapid ")
    parts = dict(item.split("=", 1) for item in auth_header[6:].split(","))
    assert parts["k"] == vapid_pair.public_key
    assert Vapid.verify(auth_header) is True


@pytest.mark.asyncio
async def test_pywebpush_transport_handles_410_and_429() -> None:
    _, p256dh, _, auth = _make_subscription_keys()
    vapid_pair = PyWebPushKeyGenerator().generate()
    endpoint = "https://updates.push.services.mozilla.com/wpush/v2/sub-1"
    msg = PushMessage(
        payload={
            "v": 1,
            "notice_id": "n-1",
            "title": "t",
            "body": "b",
            "severity": "action",
            "url": "/web/notices/n-1",
            "tag": "notice:k",
        },
        topic="abc",
        urgency="normal",
    )

    gone_transport = PyWebPushTransport(
        transport=httpx.MockTransport(lambda _req: httpx.Response(410))
    )
    res_gone = await gone_transport.send(
        endpoint=endpoint,
        p256dh=p256dh,
        auth=auth,
        vapid_private_pem=vapid_pair.private_pem,
        sub_origin="https://dlight.example.com",
        message=msg,
    )
    assert res_gone.kind == "gone"

    retry_transport = PyWebPushTransport(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(429, headers={"Retry-After": "90"})
        )
    )
    res_retry = await retry_transport.send(
        endpoint=endpoint,
        p256dh=p256dh,
        auth=auth,
        vapid_private_pem=vapid_pair.private_pem,
        sub_origin="https://dlight.example.com",
        message=msg,
    )
    assert res_retry.kind == "retry"
    assert res_retry.retry_after_seconds == 90.0
    assert backoff_seconds(1, 90.0) == 90.0
    assert backoff_seconds(3, None) == 120.0


@pytest.mark.asyncio
async def test_pywebpush_transport_enforces_endpoint_allowlist() -> None:
    _, p256dh, _, auth = _make_subscription_keys()
    vapid_pair = PyWebPushKeyGenerator().generate()
    called = False

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(201)

    transport = PyWebPushTransport(
        allowed_hosts=DEFAULT_PUSH_ENDPOINT_HOSTS,
        transport=httpx.MockTransport(handler),
    )
    msg = PushMessage(
        payload={
            "v": 1,
            "notice_id": "n-1",
            "title": "t",
            "body": "b",
            "severity": "alert",
            "url": "/web/notices/n-1",
            "tag": "notice:k",
        },
        topic="abc",
        urgency="high",
    )
    with pytest.raises(PushEndpointError):
        await transport.send(
            endpoint="https://evil.example.com/push/1",
            p256dh=p256dh,
            auth=auth,
            vapid_private_pem=vapid_pair.private_pem,
            sub_origin="https://dlight.example.com",
            message=msg,
        )
    assert called is False


# -- Fake stores for PushService tests --------------------------------------------------------


class _FakeKeyStore:
    def __init__(self, subs: _FakeSubStore | None = None) -> None:
        self.key: StoredVapidKey | None = None
        self._subs = subs
        self.atomic_rotations = 0

    async def get(self) -> StoredVapidKey | None:
        return self.key

    async def ensure(self, *, key_id: str, envelope: str, public_key: str) -> StoredVapidKey:
        if self.key is None:
            self.key = StoredVapidKey(key_id=key_id, envelope=envelope, public_key=public_key)
        return self.key

    async def replace(self, *, key_id: str, envelope: str, public_key: str) -> StoredVapidKey:
        self.key = StoredVapidKey(key_id=key_id, envelope=envelope, public_key=public_key)
        return self.key

    async def replace_and_drop_subscriptions(
        self, *, key_id: str, envelope: str, public_key: str
    ) -> int:
        self.key = StoredVapidKey(key_id=key_id, envelope=envelope, public_key=public_key)
        self.atomic_rotations += 1
        return await self._subs.delete_all() if self._subs is not None else 0

    async def sealed_under(
        self, *, key_ids: Sequence[str], after: tuple[str, ...] | None, limit: int
    ) -> Sequence[StoredVapidKey]:
        if self.key and self.key.key_id in key_ids and after is None and limit > 0:
            return (self.key,)
        return ()

    async def reseal(self, record: StoredVapidKey, /, *, key_id: str, envelope: str) -> bool:
        if self.key is not None and self.key.envelope == record.envelope:
            self.key = StoredVapidKey(
                key_id=key_id, envelope=envelope, public_key=record.public_key
            )
            return True
        return False


class _FakeSubStore:
    def __init__(self) -> None:
        self.subs: dict[str, StoredPushSubscription] = {}
        self.notices: list[NoticeRecord] = []
        self.now: datetime = _BASE_TIME

    async def find_subscription_id(self, *, owner_id: str, endpoint_hash: str) -> str | None:
        for sid, existing in self.subs.items():
            if existing.owner_id == owner_id and existing.endpoint_hash == endpoint_hash:
                return sid
        return None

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
        for other_id, other in list(self.subs.items()):
            if other.endpoint_hash == endpoint_hash and other.owner_id != owner_id:
                del self.subs[other_id]
        for existing_id, existing in self.subs.items():
            if existing.owner_id == owner_id and existing.endpoint_hash == endpoint_hash:
                # Preserve PK (subscription_id), delivery cursors, and active lease/backoff.
                self.subs[existing_id] = StoredPushSubscription(
                    subscription_id=existing_id,
                    owner_id=existing.owner_id,
                    endpoint_hash=existing.endpoint_hash,
                    key_id=key_id,
                    envelope=envelope,
                    principal=principal,
                    locale=locale,
                    origin=origin,
                    created_at=existing.created_at,
                    renewed_at=self.now,
                    delivered_seq=existing.delivered_seq,
                    window_started_at=existing.window_started_at,
                    sent_in_window=existing.sent_in_window,
                    failures=0,
                    next_attempt_at=existing.next_attempt_at,
                )
                return existing_id
        self.subs[subscription_id] = StoredPushSubscription(
            subscription_id=subscription_id,
            owner_id=owner_id,
            endpoint_hash=endpoint_hash,
            key_id=key_id,
            envelope=envelope,
            principal=principal,
            locale=locale,
            origin=origin,
            created_at=self.now,
            renewed_at=self.now,
            delivered_seq=0,
            window_started_at=None,
            sent_in_window=0,
            failures=0,
            next_attempt_at=None,
        )
        return subscription_id

    async def delete_by_endpoint_hash(self, *, owner_id: str, endpoint_hash: str) -> bool:
        for sid, sub in list(self.subs.items()):
            if sub.owner_id == owner_id and sub.endpoint_hash == endpoint_hash:
                del self.subs[sid]
                return True
        return False

    async def delete_by_id(self, subscription_id: str) -> None:
        self.subs.pop(subscription_id, None)

    async def delete_all(self) -> int:
        count = len(self.subs)
        self.subs.clear()
        return count

    async def sweep_stale(self, *, max_age: timedelta) -> int:
        cutoff = self.now - max_age
        stale = [sid for sid, s in self.subs.items() if s.renewed_at < cutoff]
        for sid in stale:
            del self.subs[sid]
        return len(stale)

    async def claim_due(self, *, limit: int, lease_seconds: int) -> ClaimedSubscriptions:  # noqa: ARG002
        max_seq = max((n.opened_seq for n in self.notices), default=0)
        due = tuple(
            s
            for s in self.subs.values()
            if (s.next_attempt_at is None or s.next_attempt_at <= self.now)
            and any(n.opened_seq > s.delivered_seq for n in self.notices)
        )[:limit]
        return ClaimedSubscriptions(now=self.now, max_seq=max_seq, subscriptions=due)

    async def pending_openings(
        self,
        *,
        owner_id: str,
        include_deployment: bool,
        after_seq: int,
        types: Sequence[str],
    ) -> tuple[NoticeRecord, ...]:
        return tuple(
            n
            for n in self.notices
            if n.opened_seq > after_seq
            and n.type in types
            and (
                (n.audience.owner_id == owner_id)
                or (n.audience == DEPLOYMENT and include_deployment)
            )
        )

    async def record_delivery(
        self,
        subscription_id: str,
        *,
        delivered_seq: int | None,
        window_started_at: datetime | None,
        sent_in_window: int,
        failures: int,
        next_attempt_at: datetime | None,
    ) -> None:
        sub = self.subs.get(subscription_id)
        if sub is None:
            return
        self.subs[subscription_id] = StoredPushSubscription(
            subscription_id=sub.subscription_id,
            owner_id=sub.owner_id,
            endpoint_hash=sub.endpoint_hash,
            key_id=sub.key_id,
            envelope=sub.envelope,
            principal=sub.principal,
            locale=sub.locale,
            origin=sub.origin,
            created_at=sub.created_at,
            renewed_at=sub.renewed_at,
            delivered_seq=sub.delivered_seq if delivered_seq is None else delivered_seq,
            window_started_at=window_started_at,
            sent_in_window=sent_in_window,
            failures=failures,
            next_attempt_at=next_attempt_at,
        )

    async def sealed_under(
        self, *, key_ids: Sequence[str], after: tuple[str, ...] | None, limit: int
    ) -> Sequence[StoredPushSubscription]:
        return tuple(s for s in self.subs.values() if s.key_id in key_ids)[:limit]

    async def reseal(
        self, record: StoredPushSubscription, /, *, key_id: str, envelope: str
    ) -> bool:
        sub = self.subs.get(record.subscription_id)
        if sub is None or sub.envelope != record.envelope:
            return False
        self.subs[record.subscription_id] = StoredPushSubscription(
            **{**sub.__dict__, "key_id": key_id, "envelope": envelope}
        )
        return True


class _RecordingTransport:
    def __init__(self, result: PushSendResult = PushSendResult(kind="sent")) -> None:
        self.result = result
        self.sent: list[tuple[str, PushMessage]] = []

    async def send(
        self,
        *,
        endpoint: str,
        p256dh: str,  # noqa: ARG002
        auth: str,  # noqa: ARG002
        vapid_private_pem: str,  # noqa: ARG002
        sub_origin: str,  # noqa: ARG002
        message: PushMessage,
    ) -> PushSendResult:
        self.sent.append((endpoint, message))
        return self.result


@pytest.mark.asyncio
async def test_push_service_deployment_access_and_principal_age_and_eviction() -> None:
    cipher = _make_cipher()
    subs = _FakeSubStore()
    keys = _FakeKeyStore(subs)
    transport = _RecordingTransport()
    access = _RoleAccessControl(admin_role="admin")

    async def settings() -> NoticesSettings:
        return NoticesSettings(push=True, push_coalesce_seconds=120, push_hourly_cap=6)

    service = PushService(
        keys=keys,
        subscriptions=subs,
        registry=NoticeRegistry(CORE_TYPES),
        access=access,
        settings=settings,
        cipher=cipher,
        transport=transport,
        key_generator=PyWebPushKeyGenerator(),
        allowed_hosts=DEFAULT_PUSH_ENDPOINT_HOSTS,
        standing_age=age_of(30),
    )

    vapid = await service.ensure_vapid_key()
    assert vapid is not None
    assert await service.bootstrap_vapid_public_key() == vapid.public_key

    _, p256dh, _, auth = _make_subscription_keys()
    admin = UserContext(user_id="admin-1", auth_mode="jwt", claims={"role": "admin"})
    member = UserContext(user_id="user-1", auth_mode="jwt", claims={"role": "member"})

    admin_sub_id = await service.register_subscription(
        user=admin,
        endpoint="https://fcm.googleapis.com/fcm/send/admin",
        p256dh=p256dh,
        auth=auth,
        locale="en",
        origin="https://app.example.com",
    )
    member_sub_id = await service.register_subscription(
        user=member,
        endpoint="https://fcm.googleapis.com/fcm/send/member",
        p256dh=p256dh,
        auth=auth,
        locale="en",
        origin="https://app.example.com",
    )

    # Deployment alert: only admin receives it; member's delivered_seq advances past it.
    subs.notices.append(
        _notice(
            1,
            severity=Severity.ALERT,
            audience=DEPLOYMENT,
            notice_type="operator.note",
            key="operator.note:1",
            params={"title": "Maintenance", "body": "Restarting soon"},
        )
    )
    assert await service.deliver_once() == 1
    assert [ep for ep, _ in transport.sent] == ["https://fcm.googleapis.com/fcm/send/admin"]
    assert subs.subs[member_sub_id].delivered_seq == 1

    # A principal more than 30 days old stops receiving deployment notices.
    subs.now = _BASE_TIME + timedelta(days=30, minutes=1)
    subs.notices.append(
        _notice(
            2,
            severity=Severity.ALERT,
            audience=DEPLOYMENT,
            notice_type="operator.note",
            key="operator.note:2",
            params={"title": "Second", "body": "Too old"},
            opened_at=subs.now,
        )
    )
    assert await service.deliver_once() == 0
    assert subs.subs[admin_sub_id].delivered_seq == 2

    # 5 consecutive retry failures delete the subscription.
    transport.result = PushSendResult(kind="retry", retry_after_seconds=1.0)
    subs.notices.append(
        _notice(
            3,
            severity=Severity.ALERT,
            audience=Audience(owner_id_from_user(member)),
            key="goal.blocked:g-3",
            opened_at=subs.now,
        )
    )
    for _ in range(PUSH_MAX_FAILURES):
        subs.now += timedelta(seconds=5)
        await service.deliver_once()
    assert member_sub_id not in subs.subs

    # Rotate VAPID key atomically drops all remaining subscriptions.
    dropped = await service.rotate_vapid_key()
    assert dropped == 1
    assert keys.atomic_rotations == 1
    assert subs.subs == {}
    assert keys.key is not None and keys.key.public_key != vapid.public_key


@pytest.mark.asyncio
async def test_a_renewal_keeps_the_subscription_and_another_owner_takes_the_endpoint_over() -> None:
    cipher = _make_cipher()
    subs = _FakeSubStore()
    keys = _FakeKeyStore(subs)
    service = PushService(
        keys=keys,
        subscriptions=subs,
        registry=NoticeRegistry(CORE_TYPES),
        access=_RoleAccessControl(admin_role=None),
        settings=lambda: _async_settings(),
        cipher=cipher,
        transport=_RecordingTransport(),
        key_generator=PyWebPushKeyGenerator(),
        allowed_hosts=DEFAULT_PUSH_ENDPOINT_HOSTS,
        standing_age=age_of(30),
    )
    _, p256dh, _, auth = _make_subscription_keys()
    alice = UserContext(user_id="alice", auth_mode="jwt")
    bob = UserContext(user_id="bob", auth_mode="jwt")
    shared_endpoint = "https://fcm.googleapis.com/fcm/send/shared-device"

    alice_id = await service.register_subscription(
        user=alice,
        endpoint=shared_endpoint,
        p256dh=p256dh,
        auth=auth,
        locale="en",
        origin="https://app.example.com",
    )
    # Renewing Alice's subscription preserves her subscription_id and backoff next_attempt_at,
    # and the re-sealed envelope opens under the preserved subscription_id.
    backoff_at = _BASE_TIME + timedelta(minutes=5)
    await subs.record_delivery(
        alice_id,
        delivered_seq=4,
        window_started_at=_BASE_TIME,
        sent_in_window=2,
        failures=1,
        next_attempt_at=backoff_at,
    )
    renewed_id = await service.register_subscription(
        user=alice,
        endpoint=shared_endpoint,
        p256dh=p256dh,
        auth=auth,
        locale="zh",
        origin="https://app.example.com",
    )
    assert renewed_id == alice_id
    assert subs.subs[alice_id].next_attempt_at == backoff_at
    assert subs.subs[alice_id].delivered_seq == 4
    opened = cipher.open(
        subs.subs[alice_id].envelope,
        label=SUBSCRIPTION_SEAL_LABEL,
        binding=(alice_id,),
    ).get_secret_value()
    assert json.loads(opened)["endpoint"] == shared_endpoint

    # Bob signs in on the same browser: the endpoint is his now, under a subscription of his own.
    bob_id = await service.register_subscription(
        user=bob,
        endpoint=shared_endpoint,
        p256dh=p256dh,
        auth=auth,
        locale="zh",
        origin="https://app.example.com",
    )
    assert bob_id != alice_id
    assert set(subs.subs) == {bob_id}


async def _async_settings() -> NoticesSettings:
    return NoticesSettings(push=True, push_coalesce_seconds=120, push_hourly_cap=6)


@pytest.mark.asyncio
async def test_partial_batch_retry_records_plan_window_and_sent_count() -> None:
    cipher = _make_cipher()
    subs = _FakeSubStore()
    keys = _FakeKeyStore(subs)
    outcomes = iter(
        [PushSendResult(kind="sent"), PushSendResult(kind="retry", retry_after_seconds=30.0)]
    )

    class _SequenceTransport:
        async def send(self, **_kwargs: Any) -> PushSendResult:
            return next(outcomes)

    service = PushService(
        keys=keys,
        subscriptions=subs,
        registry=NoticeRegistry(CORE_TYPES),
        access=_RoleAccessControl(admin_role=None),
        settings=_async_settings,
        cipher=cipher,
        transport=_SequenceTransport(),
        key_generator=PyWebPushKeyGenerator(),
        allowed_hosts=DEFAULT_PUSH_ENDPOINT_HOSTS,
        standing_age=age_of(30),
    )
    await service.ensure_vapid_key()
    _, p256dh, _, auth = _make_subscription_keys()
    alice = UserContext(user_id="alice", auth_mode="none")
    sub_id = await service.register_subscription(
        user=alice,
        endpoint="https://fcm.googleapis.com/fcm/send/a",
        p256dh=p256dh,
        auth=auth,
        locale="en",
        origin="https://app.example.com",
    )
    # Seed an expired previous hour window with 5 sends.
    await subs.record_delivery(
        sub_id,
        delivered_seq=0,
        window_started_at=_BASE_TIME - timedelta(hours=2),
        sent_in_window=5,
        failures=0,
        next_attempt_at=None,
    )
    subs.notices.extend(
        [
            _notice(1, severity=Severity.ALERT, audience=Audience(owner_id_from_user(alice))),
            _notice(2, severity=Severity.ALERT, audience=Audience(owner_id_from_user(alice))),
        ]
    )
    sent = await service.deliver_once()
    assert sent == 1
    updated = subs.subs[sub_id]
    # Must record the new hour's window_started_at and sent_in_window == 1 (not stale 5 + 1).
    assert updated.window_started_at == _BASE_TIME
    assert updated.sent_in_window == 1
    assert updated.failures == 1


@pytest.mark.asyncio
async def test_push_service_fail_closed_without_cipher_or_unreadable_policy() -> None:
    keys = _FakeKeyStore()
    subs = _FakeSubStore()

    async def unreadable() -> NoticesSettings:
        raise PolicyUnreadableError("corrupt")

    service = PushService(
        keys=keys,
        subscriptions=subs,
        registry=NoticeRegistry(CORE_TYPES),
        access=_RoleAccessControl(admin_role=None),
        settings=unreadable,
        cipher=_make_cipher(),
        transport=_RecordingTransport(),
        key_generator=PyWebPushKeyGenerator(),
        allowed_hosts=DEFAULT_PUSH_ENDPOINT_HOSTS,
        standing_age=age_of(30),
    )
    assert await service.bootstrap_vapid_public_key() is None
    with pytest.raises(PushDisabledError):
        await service.register_subscription(
            user=UserContext(user_id="alice", auth_mode="none"),
            endpoint="https://fcm.googleapis.com/fcm/send/x",
            p256dh=_make_subscription_keys()[1],
            auth=_make_subscription_keys()[3],
            locale="en",
            origin="https://app.example.com",
        )


def test_push_schema_owner_data_and_cli_parser() -> None:
    sub_table = next(t for t in PUSH_SCHEMA_TABLES if t.name == "dlightrag_push_subscriptions")
    assert "owner_id" in sub_table.columns
    assert "envelope" in sub_table.columns
    assert "idx_dlightrag_push_subscriptions_owner_endpoint_hash" in sub_table.unique_indexes
    assert any(
        "CREATE UNIQUE INDEX" in stmt and "(owner_id, endpoint_hash)" in stmt
        for stmt in PUSH_MIGRATION.statements
    )
    assert any(hint in "envelope" for hint in _WITHHELD_COLUMN_HINTS)
    assert VAPID_SEAL_LABEL == "web-push-vapid"
    assert SUBSCRIPTION_SEAL_LABEL == "web-push-subscription"
    assert VAPID_SEAL_BINDING == ("vapid",)

    parser = build_parser()
    args = parser.parse_args(["rotate-push-key"])
    assert args.operation == "rotate-push-key"


async def _admin_deployment_push(
    age_days: int, *, age: Any = None
) -> tuple[PushService, _FakeSubStore, _RecordingTransport]:
    """A service whose one subscription is an administrator's, registered at the start of the day."""
    subs = _FakeSubStore()
    transport = _RecordingTransport()
    service = PushService(
        keys=_FakeKeyStore(subs),
        subscriptions=subs,
        registry=NoticeRegistry(CORE_TYPES),
        access=_RoleAccessControl(admin_role="admin"),
        settings=lambda: _async_settings(),
        cipher=_make_cipher(),
        transport=transport,
        key_generator=PyWebPushKeyGenerator(),
        allowed_hosts=DEFAULT_PUSH_ENDPOINT_HOSTS,
        standing_age=age_of(age_days) if age is None else age,
    )
    await service.ensure_vapid_key()
    _, p256dh, _, auth = _make_subscription_keys()
    await service.register_subscription(
        user=UserContext(user_id="admin-1", auth_mode="jwt", claims={"role": "admin"}),
        endpoint="https://fcm.googleapis.com/fcm/send/admin",
        p256dh=p256dh,
        auth=auth,
        locale="en",
        origin="https://app.example.com",
    )
    return service, subs, transport


async def _deployment_notice_at(subs: _FakeSubStore, seq: int, now: datetime) -> None:
    subs.now = now
    subs.notices.append(
        _notice(
            seq,
            severity=Severity.ALERT,
            audience=DEPLOYMENT,
            notice_type="operator.note",
            key=f"operator.note:{seq}",
            params={"title": f"Note {seq}", "body": "x"},
            opened_at=now,
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("days", [30, 5, 90])
async def test_how_long_a_subscriptions_principal_is_trusted_is_the_access_sections_setting(
    days: int,
) -> None:
    service, subs, transport = await _admin_deployment_push(days)

    # Within the age the subscription's principal still receives the deployment's Notices ...
    await _deployment_notice_at(subs, 1, _BASE_TIME + timedelta(days=days, minutes=-1))
    assert await service.deliver_once() == 1
    # ... and the moment it is more than that old it receives none, whatever it may read.
    await _deployment_notice_at(subs, 2, _BASE_TIME + timedelta(days=days, minutes=1))
    assert await service.deliver_once() == 0
    assert len(transport.sent) == 1


@pytest.mark.asyncio
async def test_a_subscription_exactly_as_old_as_the_age_is_not_past_it() -> None:
    """The one rule counts past the age, as a Schedule's identity and a conversation's standing are."""
    service, subs, transport = await _admin_deployment_push(30)

    await _deployment_notice_at(subs, 1, _BASE_TIME + timedelta(days=30))

    assert await service.deliver_once() == 1
    assert len(transport.sent) == 1


@pytest.mark.asyncio
async def test_how_long_a_principal_is_trusted_is_read_once_for_a_look_and_not_for_each_subscription() -> (
    None
):
    class Counting:
        reads = 0

        async def __call__(self) -> StandingAge:
            Counting.reads += 1
            return StandingAge(days=30)

    service, subs, _transport = await _admin_deployment_push(30, age=Counting())
    for device in ("b", "c", "d"):
        _, p256dh, _, auth = _make_subscription_keys()
        await service.register_subscription(
            user=UserContext(user_id="admin-1", auth_mode="jwt", claims={"role": "admin"}),
            endpoint=f"https://fcm.googleapis.com/fcm/send/{device}",
            p256dh=p256dh,
            auth=auth,
            locale="en",
            origin="https://app.example.com",
        )
    await _deployment_notice_at(subs, 1, _BASE_TIME + timedelta(days=1))

    assert await service.deliver_once() == 4  # four devices, each sent the Notice

    assert Counting.reads == 1


@pytest.mark.asyncio
async def test_a_visit_that_renews_the_subscription_renews_its_principal() -> None:
    service, subs, transport = await _admin_deployment_push(5)
    _, p256dh, _, auth = _make_subscription_keys()
    subs.now = _BASE_TIME + timedelta(days=4)
    await service.register_subscription(  # the same device, on the Web again
        user=UserContext(user_id="admin-1", auth_mode="jwt", claims={"role": "admin"}),
        endpoint="https://fcm.googleapis.com/fcm/send/admin",
        p256dh=p256dh,
        auth=auth,
        locale="en",
        origin="https://app.example.com",
    )

    await _deployment_notice_at(subs, 1, _BASE_TIME + timedelta(days=8))

    assert await service.deliver_once() == 1, "8 days after the first visit, 4 after the second"
    assert len(transport.sent) == 1
