# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Apply a document of Connections and Model Bindings to a deployment (ADR 0127, Decision 9).

`dlightrag-models apply` and the first-start seed are this one path, through the services,
validation, live check and audit an administrator in Settings uses. Connections are matched by
name: created where there is none, given the document's keys where they differ, left alone where
they are the same. The Bindings are then published over the head in force, unless they already are
it, so applying a document twice changes nothing. Everything the document, the keys and the
deployment can refuse is judged before the first Connection is written.
"""

import uuid
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ValidationError

from dlightrag.application.errors import (
    ApplicationError,
    ApplicationInputError,
    ApplicationUnavailableError,
)
from dlightrag.application.model_connections.bindings import ModelBindings
from dlightrag.application.model_connections.document import ConnectionSpec, ModelsDocument
from dlightrag.application.model_connections.models import RotationFailure
from dlightrag.application.model_connections.publication import (
    ModelBindingsAdmin,
    ModelBindingsRejected,
    RejectedItem,
)
from dlightrag.application.model_connections.registry import (
    ModelBindingsRegistry,
    ModelSecretsUnreadable,
    OpenConnection,
)
from dlightrag.application.model_connections.secret import ConnectionSecret
from dlightrag.application.model_connections.service import ModelConnections

#: Options a provider takes as they are: a key of one of them named ``connection`` is theirs.
_PROVIDER_OPTIONS = frozenset({"model_kwargs", "agentic_model_kwargs"})


@dataclass(frozen=True, slots=True)
class AppliedConnection:
    name: str
    action: Literal["created", "rotated", "unchanged"]
    #: Each call a rotated key was saved but did not pass.
    failures: tuple[RotationFailure, ...] = ()


@dataclass(frozen=True, slots=True)
class ApplyResult:
    """What an application did, or why it did not: ``refused`` is empty when it was applied."""

    connections: tuple[AppliedConnection, ...] = ()
    #: The head in force afterwards, ``None`` where there is none.
    revision: str | None = None
    #: False where the bindings already were the head.
    published: bool = False
    refused: tuple[RejectedItem, ...] = ()


class ApplyInterrupted(ApplicationUnavailableError):
    """A write failed after others had been made: ``applied`` are the Connections already written,
    which stay, and which a corrected application finds again by name."""

    def __init__(self, name: str, applied: tuple[AppliedConnection, ...], cause: Exception) -> None:
        self.applied = applied
        reason = str(cause) if isinstance(cause, ApplicationError) else type(cause).__name__
        super().__init__(
            f"Applying stopped at Connection {name!r} ({reason}); the {len(applied)} Connection(s) "
            "applied before it stay as they are"
        )


@dataclass(frozen=True, slots=True)
class _Existing:
    """The active Connections of one name; of the only one, its endpoint (which no key ring is
    needed to read) and, where the key ring can open them, its keys."""

    ids: tuple[str, ...]
    base_url: str | None = None
    opened: OpenConnection | None = None

    def holds(self, secret: ConnectionSecret) -> bool:
        """Whether the Connection already has these keys, so that applying them writes nothing."""
        return self.opened is not None and self.opened.secret == secret


class ModelsApplier:
    def __init__(
        self,
        *,
        connections: ModelConnections,
        registry: ModelBindingsRegistry,
        bindings: ModelBindingsAdmin,
    ) -> None:
        self._connections = connections
        self._registry = registry
        self._bindings = bindings

    async def apply(
        self,
        document: ModelsDocument,
        secrets: Mapping[str, ConnectionSecret],
        *,
        actor: str,
        require_no_head: bool = False,
    ) -> ApplyResult:
        """Nothing is changed unless the document, the keys and the deployment agree and the
        bindings are valid. A publication that is then refused leaves the Connections it created or
        rotated, which a corrected application finds again by name. A write that fails part-way
        raises ``ApplyInterrupted`` with the Connections written so far.

        ``require_no_head`` publishes only where no head exists, even one that appears after
        this was called: the publication is an insert that loses to it, raising
        ``ModelBindingsRevisionConflict``, and a head is never replaced."""
        existing = await self._existing(document)
        # The bindings are judged with stand-in ids before any Connection is created.
        problems = [*_inconsistencies(document, secrets, existing), *check_document(document)]
        problems = problems or await self._refused_by_the_service(document, secrets, existing)
        if problems:
            return ApplyResult(refused=tuple(problems))
        ids: dict[str, str] = {}
        applied: list[AppliedConnection] = []
        for spec in document.connections:
            try:
                ids[spec.name], result = await self._connection(
                    spec, secrets[spec.name], existing.get(spec.name), actor=actor
                )
            except Exception as failed:
                raise ApplyInterrupted(spec.name, tuple(applied), failed) from failed
            applied.append(result)
        bindings = ModelBindings.model_validate(_by_id(document.bindings, ids, "", []))
        await self._registry.reload_head()
        current = self._registry.head_revision
        if bindings.revision == current and not require_no_head:
            return ApplyResult(tuple(applied), current)
        try:
            await self._bindings.publish(
                bindings, expected_revision=None if require_no_head else current, actor=actor
            )
        except ModelBindingsRejected as refused:
            return ApplyResult(tuple(applied), current, refused=refused.items)
        return ApplyResult(tuple(applied), bindings.revision, published=True)

    async def _existing(self, document: ModelsDocument) -> dict[str, _Existing]:
        named = {spec.name for spec in document.connections}
        ids: dict[str, list[str]] = defaultdict(list)
        for view in await self._connections.list_connections():
            if view.state == "active" and view.name in named:
                ids[view.name].append(view.connection_id)
        found: dict[str, _Existing] = {}
        for name, connection_ids in ids.items():
            base_url, opened = None, None
            if len(connection_ids) == 1:
                base_url = await self._connections.endpoint_of(connection_ids[0])
                try:
                    opened = await self._registry.open_connection(connection_ids[0])
                except ModelSecretsUnreadable:
                    pass  # A lost key ring: the document's keys replace them.
            found[name] = _Existing(tuple(connection_ids), base_url, opened)
        return found

    async def _refused_by_the_service(
        self,
        document: ModelsDocument,
        secrets: Mapping[str, ConnectionSecret],
        existing: Mapping[str, _Existing],
    ) -> list[RejectedItem]:
        """Each Connection to be written whose name or endpoint the service would refuse, judged
        by its own checks (the endpoint's resolution included) before the first one is written."""
        items: list[RejectedItem] = []
        for index, spec in enumerate(document.connections):
            found = existing.get(spec.name)
            if found is not None and found.holds(secrets[spec.name]):
                continue
            try:
                await self._connections.admit(name=spec.name, base_url=spec.base_url)
            except ApplicationInputError as refused:
                items.append(RejectedItem(f"connections[{index}]", "validation", str(refused)))
        return items

    async def _connection(
        self,
        spec: ConnectionSpec,
        secret: ConnectionSecret,
        existing: _Existing | None,
        *,
        actor: str,
    ) -> tuple[str, AppliedConnection]:
        if existing is None:
            created = await self._connections.create(
                name=spec.name, base_url=spec.base_url, secret=secret, actor=actor
            )
            return created.connection_id, AppliedConnection(spec.name, "created")
        (connection_id,) = existing.ids
        if existing.holds(secret):
            return connection_id, AppliedConnection(spec.name, "unchanged")
        rotated = await self._connections.rotate(
            connection_id, secret=secret, use=None, actor=actor
        )
        return connection_id, AppliedConnection(spec.name, "rotated", rotated.failures)


def check_document(document: ModelsDocument) -> list[RejectedItem]:
    """Each place the bindings name no Connection of the document, or the Model Bindings refuse,
    judged with stand-in ids: what needs no deployment and no key, so the setup wizard judges the
    seed it writes before it stages one."""
    stand_ins = {
        spec.name: str(uuid.uuid5(uuid.NAMESPACE_OID, spec.name)) for spec in document.connections
    }
    return _problems(document.bindings, stand_ins)


def _inconsistencies(
    document: ModelsDocument,
    secrets: Mapping[str, ConnectionSecret],
    existing: Mapping[str, _Existing],
) -> list[RejectedItem]:
    """Where the document, the keys and the deployment disagree."""
    named = {spec.name for spec in document.connections}
    items = [
        RejectedItem(
            f"keys.{name}", "validation", "keys for a Connection the document does not name"
        )
        for name in secrets
        if name not in named
    ]
    for index, spec in enumerate(document.connections):
        found, secret = existing.get(spec.name), secrets.get(spec.name)
        if secret is None:
            reason = "no keys were given for this Connection"
        elif {n.lower() for n in spec.headers} != {n.lower() for n in secret.headers}:
            reason = "the request headers named here and those given with the keys differ"
        elif found is not None and len(found.ids) > 1:
            reason = "more than one active Connection has this name; rename one in Settings"
        elif found is not None and found.base_url != spec.base_url:
            reason = "a Connection of this name has another endpoint, which cannot change"
        else:
            continue
        items.append(RejectedItem(f"connections[{index}]", "validation", reason))
    return items


def _problems(bindings: Mapping[str, Any], ids: Mapping[str, str]) -> list[RejectedItem]:
    """Each place the bindings name no Connection of the document, or the Model Bindings refuse."""
    unknown: list[RejectedItem] = []
    stated = _by_id(bindings, ids, "", unknown)
    if unknown:
        return unknown
    try:
        ModelBindings.model_validate(stated)
    except ValidationError as exc:
        return [
            RejectedItem(
                ".".join(map(str, error["loc"])),
                "validation",
                error["msg"].removeprefix("Value error, "),
            )
            for error in exc.errors(include_input=False)
        ]
    return []


def _by_id(
    value: object, ids: Mapping[str, str], where: str, unknown: list[RejectedItem]
) -> object:
    """The bindings with each ``connection`` named by its id; a name the document lacks is noted."""
    if isinstance(value, list):
        return [_by_id(item, ids, f"{where}[{index}]", unknown) for index, item in enumerate(value)]
    if not isinstance(value, Mapping):
        return value
    stated: dict[str, object] = {}
    for key, item in value.items():
        at = f"{where}.{key}" if where else str(key)
        if key == "connection" and isinstance(item, str):
            if item not in ids:
                reason = f"no Connection named {item!r} in this document"
                unknown.append(RejectedItem(at, "validation", reason))
            stated[key] = ids.get(item, item)
        else:
            stated[key] = item if key in _PROVIDER_OPTIONS else _by_id(item, ids, at, unknown)
    return stated


__all__ = [
    "AppliedConnection",
    "ApplyInterrupted",
    "ApplyResult",
    "ModelsApplier",
    "check_document",
]
