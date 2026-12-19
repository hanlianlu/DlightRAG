# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The deployment's Model Connections: what an administrator does with them (ADR 0127).

A Model Connection is one account at one endpoint. It is created with a name, an endpoint that
never changes, and a secret (keys, and the request headers a gateway needs) that the deployment
key ring seals; it is renamed, has its secret rotated, retired, revoked, and checked with one real
call. Nothing here returns a secret: a view names the Connection, the host it calls and a tag to
tell its keys apart, and every change leaves an audit row and one log line.
"""

import asyncio
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Protocol

from pydantic import SecretStr, ValidationError

from dlightrag.application.errors import (
    ApplicationConflictError,
    ApplicationInputError,
    ApplicationNotFoundError,
    ApplicationUnavailableError,
)
from dlightrag.application.model_connections.audit import AuditEntry
from dlightrag.application.model_connections.bindings import BoundUse
from dlightrag.application.model_connections.checks import ConnectionChecker
from dlightrag.application.model_connections.models import (
    ConnectionAccess,
    LastCheck,
    ModelConnectionInUseError,
    ModelConnectionsReadOnlyError,
    ModelConnectionView,
    RotationFailure,
    RotationResult,
    SealedModelConnection,
    StoredModelConnection,
    clean_connection_name,
)
from dlightrag.application.model_connections.secret import (
    ConnectionSecret,
    KeySlot,
    SealedSecret,
    SecretSealer,
    key_tag_of,
)
from dlightrag.application.model_connections.uses import ConnectionUse
from dlightrag.engine.ai.settings import reject_url_credentials
from dlightrag.engine.credential_cipher import CredentialCipher
from dlightrag.engine.credential_reseal import SealedStore
from dlightrag.engine.endpoint_policy import EndpointPolicy

_MAX_BASE_URL_CHARS = 2048


class ModelConnectionsStore(SealedStore[SealedModelConnection], Protocol):
    """Where Model Connections are kept. Every change is one transaction with its audit row, and a
    change to a secret also wakes every process (``pg_notify``). A change that is compared with
    what the caller read answers ``None`` when it no longer holds."""

    async def initialize(self, *, validate_only: bool) -> None: ...

    async def connections(self) -> tuple[StoredModelConnection, ...]:
        """Every Connection, oldest first."""
        ...

    async def connection(self, connection_id: str) -> StoredModelConnection | None: ...

    async def sealed(self, connection_id: str) -> SealedModelConnection | None:
        """The Connection's sealed secret, or ``None`` when it has none (it was revoked)."""
        ...

    async def access(self, connection_ids: Sequence[str]) -> Mapping[str, ConnectionAccess]:
        """What a call needs of each Connection, read by one statement so that its endpoint, state,
        secret version and sealed secret are of one moment. It reads no display field. An id that
        is no Connection's is absent."""
        ...

    async def create(
        self, connection: StoredModelConnection, secret: SealedSecret, *, audit: AuditEntry
    ) -> None: ...

    async def rename(
        self, connection_id: str, *, name: str, actor: str, at: datetime, audit: AuditEntry
    ) -> StoredModelConnection | None: ...

    async def rotate(
        self,
        connection_id: str,
        *,
        expected_version: int,
        secret: SealedSecret,
        key_tag: str,
        actor: str,
        at: datetime,
        audit: AuditEntry,
    ) -> StoredModelConnection | None:
        """Replace an active Connection's secret, one version on, and clear its last check."""
        ...

    async def retire(
        self, connection_id: str, *, actor: str, at: datetime, audit: AuditEntry
    ) -> StoredModelConnection | None:
        """Retire an active Connection. Its secret stays."""
        ...

    async def revoke(
        self,
        connection_id: str,
        *,
        expected_version: int,
        actor: str,
        at: datetime,
        audit: AuditEntry,
    ) -> StoredModelConnection | None:
        """Erase the secret of an active or retired Connection and mark it revoked, a version on."""
        ...

    async def record_check(
        self, connection_id: str, *, secret_version: int, check: LastCheck, audit: AuditEntry
    ) -> StoredModelConnection | None:
        """Record how a check of this version of the secret went, unless the secret moved."""
        ...

    async def start_listener(self, on_change: Callable[[], Awaitable[None]]) -> None:
        """Run ``on_change`` after every change to a secret, and whenever the hub resynchronizes."""
        ...

    async def aclose(self) -> None: ...


def _canonical_id(connection_id: str) -> str:
    """The one spelling of a Connection's id: its envelope is bound to it, and an id that is not
    a Connection's is one no Connection has."""
    try:
        return str(uuid.UUID(connection_id))
    except ValueError:
        raise ApplicationNotFoundError("Model Connection not found") from None


class ModelConnections:
    """Create, rename, rotate, retire, revoke, check and read Model Connections.

    REST and the browser routes cross this interface; no transport owns sealing, the endpoint
    policy, the audit, or what a view may say.
    """

    def __init__(
        self,
        *,
        store: ModelConnectionsStore,
        cipher: CredentialCipher,
        endpoint_policy: EndpointPolicy,
        checker: ConnectionChecker,
        head_uses: Callable[[str], Sequence[BoundUse]],
        read_only: bool = False,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        """``head_uses`` says where, and over which wire, the published Model Bindings call a
        Connection: its keys are checked for those wires when they rotate, and while there are any
        it cannot be retired."""
        self._store = store
        self._sealer = SecretSealer(cipher)
        self._policy = endpoint_policy
        self._checker = checker
        self._head_uses = head_uses
        self._read_only = read_only
        self._clock = clock

    async def start(self, *, validate_only: bool = False) -> None:
        await self._store.initialize(validate_only=validate_only)

    async def list_connections(self) -> tuple[ModelConnectionView, ...]:
        return await self._views_of(await self._store.connections())

    async def read(self, connection_id: str) -> ModelConnectionView:
        return await self._view_of(await self._require(connection_id))

    async def endpoint_of(self, connection_id: str) -> str | None:
        """The endpoint a Connection was created with (``None``: the SDK's own). It is not a
        secret and never changes, so it reads without the key ring."""
        return (await self._require(connection_id)).base_url

    async def admit(self, *, name: str, base_url: str | None) -> str:
        """The name ``create`` keeps for a new Connection, once it and the endpoint pass the checks
        ``create`` makes, the endpoint's resolution included; nothing is written."""
        cleaned = clean_connection_name(name)
        await self._admit_endpoint(base_url)
        return cleaned

    async def create(
        self, *, name: str, base_url: str | None, secret: ConnectionSecret, actor: str
    ) -> ModelConnectionView:
        self._require_writable()
        name = await self.admit(name=name, base_url=base_url)
        connection_id, at = str(uuid.uuid4()), self._clock()
        sealed = self._sealer.seal(secret, connection_id=connection_id, secret_version=1)
        stored = StoredModelConnection(
            connection_id=connection_id,
            name=name,
            base_url=base_url,
            state="active",
            secret_version=1,
            key_tag=secret.key_tag,
            last_check=None,
            created_at=at,
            created_by=actor,
            updated_at=at,
            updated_by=actor,
        )
        audit = AuditEntry(
            at=at, actor=actor, action="create", subject=connection_id, secret_version=1
        )
        await self._store.create(stored, sealed, audit=audit)
        audit.record()
        return ModelConnectionView.of(stored, key_tags=secret.key_tags)

    async def rename(self, connection_id: str, *, name: str, actor: str) -> ModelConnectionView:
        self._require_writable()
        connection_id, name = _canonical_id(connection_id), clean_connection_name(name)
        at = self._clock()
        audit = AuditEntry(at=at, actor=actor, action="rename", subject=connection_id)
        renamed = await self._store.rename(
            connection_id, name=name, actor=actor, at=at, audit=audit
        )
        if renamed is None:
            raise ApplicationNotFoundError("Model Connection not found")
        audit.record()
        return await self._view_of(renamed)

    async def rotate(
        self,
        connection_id: str,
        *,
        secret: ConnectionSecret | None = None,
        key_slots: Sequence[KeySlot] | None = None,
        headers: Mapping[str, SecretStr] | None = None,
        keep_headers: bool = False,
        use: ConnectionUse | None,
        actor: str,
    ) -> RotationResult:
        """Replace or partially rotate the Connection's secret. The new secret is saved even when
        its check fails: the old key may already be dead, so the failure is recorded and returned,
        place by place, for the client to word. It is checked for ``use``, or without one for every
        wire the published Model Bindings call the Connection over; with none of those there is
        nothing to check, and it reads as unchecked."""
        self._require_writable()
        stored = await self._require_active(connection_id)
        resolved_secret = await self._resolve_rotation_secret(
            stored,
            secret=secret,
            key_slots=key_slots,
            headers=headers,
            keep_headers=keep_headers,
        )
        called = self._head_uses(stored.connection_id)
        uses = (use,) if use is not None else tuple(dict.fromkeys(bound.use for bound in called))
        if uses:
            await self._admit_endpoint(stored.base_url)
        for checked_use in uses:
            self._checker.validate(checked_use, base_url=stored.base_url, secret=resolved_secret)
        version, at = stored.secret_version + 1, self._clock()
        sealed = self._sealer.seal(
            resolved_secret, connection_id=stored.connection_id, secret_version=version
        )
        audit = AuditEntry(
            at=at,
            actor=actor,
            action="rotate",
            subject=stored.connection_id,
            secret_version=version,
        )
        rotated = await self._store.rotate(
            stored.connection_id,
            expected_version=stored.secret_version,
            secret=sealed,
            key_tag=resolved_secret.key_tag,
            actor=actor,
            at=at,
            audit=audit,
        )
        if rotated is None:
            raise ApplicationConflictError(
                "This Connection changed while its key was being rotated; try again"
            )
        audit.record()
        if not uses:
            return RotationResult(
                ModelConnectionView.of(rotated, key_tags=resolved_secret.key_tags)
            )
        try:
            async with asyncio.TaskGroup() as group:
                checks = [
                    (
                        item,
                        group.create_task(
                            self._run_check(rotated, item, resolved_secret, actor=actor)
                        ),
                    )
                    for item in uses
                ]
        except ExceptionGroup as failed:
            # One check that could not be recorded stops the others; the caller meets its error.
            raise failed.exceptions[0] from None
        failures = tuple(
            RotationFailure(where, recorded.last_check.error_class or "error")
            for item, task in checks
            if (recorded := task.result()) is not None
            and recorded.last_check is not None
            and recorded.last_check.outcome == "failed"
            for where in _places_of(item, called)
        )
        # Concurrent checks each wrote the Connection's last check: what is stored is what shows.
        return RotationResult(
            ModelConnectionView.of(
                await self._store.connection(rotated.connection_id) or rotated,
                key_tags=resolved_secret.key_tags,
            ),
            failures,
        )

    async def check(
        self, connection_id: str, *, use: ConnectionUse, actor: str
    ) -> ModelConnectionView:
        """Make one real call over the wire ``use`` names, and record how it went."""
        self._require_writable()
        stored = await self._require_active(connection_id)
        # The key is about to be sent: to a host the deployment's policy still admits.
        await self._admit_endpoint(stored.base_url)
        sealed = await self._store.sealed(stored.connection_id)
        if sealed is None:
            raise ApplicationConflictError("This Connection has no secret to check")
        secret = self._sealer.open(
            sealed.envelope,
            connection_id=sealed.connection_id,
            secret_version=sealed.secret_version,
        )
        self._checker.validate(use, base_url=stored.base_url, secret=secret)
        checked = await self._run_check(
            stored, use, secret, actor=actor, secret_version=sealed.secret_version
        )
        if checked is None:
            raise ApplicationConflictError(
                "This Connection's key changed while it was being checked; check it again"
            )
        return ModelConnectionView.of(checked, key_tags=secret.key_tags)

    async def retire(self, connection_id: str, *, actor: str) -> ModelConnectionView:
        """Retire a Connection no published Model Bindings call. Its secret stays, so a Run pinned to a
        revision that names it keeps calling; only :meth:`revoke` erases it (ADR 0127 Decision 1)."""
        self._require_writable()
        stored = await self._require_active(connection_id)
        if self._head_uses(stored.connection_id):
            raise ModelConnectionInUseError
        at = self._clock()
        audit = AuditEntry(at=at, actor=actor, action="retire", subject=stored.connection_id)
        retired = await self._store.retire(stored.connection_id, actor=actor, at=at, audit=audit)
        if retired is None:
            raise ApplicationConflictError("This Connection changed while it was being retired")
        audit.record()
        return await self._view_of(retired)

    async def revoke(self, connection_id: str, *, actor: str) -> ModelConnectionView:
        """Erase the Connection's secret now.

        Runs resolve their keys from Connections, so one in flight on a revoked Connection fails at its
        next call with ``model_connection_revoked`` (ADR 0127).
        """
        self._require_writable()
        stored = await self._require(connection_id)
        if stored.state == "revoked":
            raise ApplicationConflictError("This Connection is already revoked")
        at, version = self._clock(), stored.secret_version + 1
        audit = AuditEntry(
            at=at,
            actor=actor,
            action="revoke",
            subject=stored.connection_id,
            secret_version=version,
        )
        revoked = await self._store.revoke(
            stored.connection_id,
            expected_version=stored.secret_version,
            actor=actor,
            at=at,
            audit=audit,
        )
        if revoked is None:
            raise ApplicationConflictError("This Connection changed while it was being revoked")
        audit.record()
        return ModelConnectionView.of(revoked)

    async def _run_check(
        self,
        stored: StoredModelConnection,
        use: ConnectionUse,
        secret: ConnectionSecret,
        *,
        actor: str,
        secret_version: int | None = None,
    ) -> StoredModelConnection | None:
        """Check ``secret`` and record the result against the version it belongs to; ``None``
        when the secret moved on meanwhile and the result belongs to nothing."""
        version = stored.secret_version if secret_version is None else secret_version
        check = await self._checker.run(use, base_url=stored.base_url, secret=secret)
        audit = AuditEntry(
            at=check.at,
            actor=actor,
            action="check",
            subject=stored.connection_id,
            secret_version=version,
            check=check,
        )
        recorded = await self._store.record_check(
            stored.connection_id, secret_version=version, check=check, audit=audit
        )
        if recorded is not None:
            audit.record()
        return recorded

    async def _views_of(
        self, items: Sequence[StoredModelConnection]
    ) -> tuple[ModelConnectionView, ...]:
        live_ids = [item.connection_id for item in items if item.key_tag is not None]
        access = await self._store.access(live_ids) if live_ids else {}
        return tuple(self._view_with_tags(item, access.get(item.connection_id)) for item in items)

    async def _view_of(self, stored: StoredModelConnection) -> ModelConnectionView:
        return (await self._views_of((stored,)))[0]

    def _view_with_tags(
        self, stored: StoredModelConnection, access: ConnectionAccess | None
    ) -> ModelConnectionView:
        if stored.key_tag is None or access is None or access.envelope is None:
            return ModelConnectionView.of(stored)
        try:
            secret = self._sealer.open(
                access.envelope,
                connection_id=access.connection_id,
                secret_version=access.secret_version,
            )
            return ModelConnectionView.of(stored, key_tags=secret.key_tags)
        except ApplicationConflictError, ApplicationUnavailableError:
            # A missing or rotated-out key ring must never block listing so an admin can rotate.
            return ModelConnectionView.of(stored)

    async def _resolve_rotation_secret(
        self,
        stored: StoredModelConnection,
        *,
        secret: ConnectionSecret | None,
        key_slots: Sequence[KeySlot] | None,
        headers: Mapping[str, SecretStr] | None,
        keep_headers: bool,
    ) -> ConnectionSecret:
        if (secret is None) == (key_slots is None):
            raise ApplicationInputError("rotate states either secret or key_slots, not both")
        if secret is not None:
            return secret
        if key_slots is None:
            raise ApplicationInputError("rotate states either secret or key_slots, not both")
        sealed = await self._store.sealed(stored.connection_id)
        if sealed is None or sealed.secret_version != stored.secret_version:
            raise ApplicationConflictError(
                "This Connection changed while its key was being rotated; try again"
            )
        current = self._sealer.open(
            sealed.envelope,
            connection_id=sealed.connection_id,
            secret_version=sealed.secret_version,
        )
        by_tag: dict[str, deque[SecretStr]] = {}
        for existing in current.keys:
            by_tag.setdefault(key_tag_of(existing.get_secret_value()), deque()).append(existing)
        merged_keys: list[SecretStr] = []
        for slot in key_slots:
            if slot.keep is not None:
                bucket = by_tag.get(slot.keep)
                if not bucket:
                    raise ApplicationConflictError(
                        f"Key {slot.keep} is no longer on this Connection; reload and try again"
                    )
                merged_keys.append(bucket.popleft())
            elif slot.replace is not None:
                merged_keys.append(slot.replace)
        merged_headers: Mapping[str, SecretStr] = (
            current.headers if keep_headers else (headers or {})
        )
        try:
            return ConnectionSecret(keys=tuple(merged_keys), headers=merged_headers)
        except ValidationError as exc:
            first = exc.errors()[0]["msg"] if exc.errors() else "invalid connection secret"
            raise ApplicationInputError(first) from None

    async def _admit_endpoint(self, base_url: str | None) -> None:
        """Refuse an endpoint the deployment's policy does not admit, names that lead to a
        private address included. Credentials belong in the keys and headers, never in the URL."""
        if base_url is None:
            return
        try:
            if len(base_url) > _MAX_BASE_URL_CHARS:
                raise ValueError("base_url is too long")
            reject_url_credentials(base_url, "base_url")
            await self._policy.admit_resolved(base_url)
        except (ValueError, TimeoutError) as exc:
            raise ApplicationInputError(
                f"base_url is not allowed on this deployment: {exc or 'its host did not resolve in time'}"
            ) from None

    async def _require(self, connection_id: str) -> StoredModelConnection:
        stored = await self._store.connection(_canonical_id(connection_id))
        if stored is None:
            raise ApplicationNotFoundError("Model Connection not found")
        return stored

    async def _require_active(self, connection_id: str) -> StoredModelConnection:
        stored = await self._require(connection_id)
        if stored.state != "active":
            raise ApplicationConflictError(f"This Connection is {stored.state}")
        return stored

    def _require_writable(self) -> None:
        if self._read_only:
            raise ModelConnectionsReadOnlyError()


def _places_of(use: ConnectionUse, called: Sequence[BoundUse]) -> tuple[str | None, ...]:
    """Where the published bindings call a wire, or ``None`` once where they do not."""
    return tuple(bound.where for bound in called if bound.use == use) or (None,)


__all__ = ["ModelConnections", "ModelConnectionsStore"]
