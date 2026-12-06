# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Single behavior owner for runtime model catalogue reads and publication."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from dlightrag.application.errors import ApplicationInputError, ApplicationUnavailableError
from dlightrag.application.model_connections.audit import CATALOGUE_SUBJECT, AuditEntry
from dlightrag.engine.ai.catalog import (
    MODEL_CATALOGUE,
    CatalogueEntry,
    CatalogueSnapshot,
    ModelCatalogue,
    catalogue_overlay_data,
    catalogue_overlay_revision,
    parse_catalogue_entry,
    parse_catalogue_overlay,
    reasoning_problem,
)
from dlightrag.engine.ai.fingerprints import model_endpoint_fingerprint
from dlightrag.engine.ai.reasoning import ReasoningConfigurationError
from dlightrag.engine.ai.settings import ModelSettings


class ModelCatalogueSchemaError(RuntimeError):
    """The durable runtime catalogue schema is incompatible."""


class ModelCatalogueUnavailableError(ApplicationUnavailableError):
    """The runtime catalogue has not completed PostgreSQL synchronization."""


class ModelCatalogueReadOnlyError(ApplicationUnavailableError):
    """This deployment may consume but not publish catalogue changes."""

    def __init__(self) -> None:
        super().__init__(
            "This deployment is a read-only replica: it cannot change the model "
            "catalogue. Send the change to a writer."
        )


class ModelCatalogueRevisionConflict(RuntimeError):
    """A writer used a stale effective catalogue revision."""

    def __init__(self, current_revision: str) -> None:
        self.current_revision = current_revision
        super().__init__(f"model catalogue revision changed; current={current_revision}")


class ModelCatalogueValidationError(ApplicationInputError):
    """A proposed overlay or configured role is invalid."""


class ModelCatalogueEntryNotFoundError(KeyError):
    """A custom endpoint or built-in override does not exist."""


@dataclass(frozen=True, slots=True)
class StoredModelCatalogue:
    revision: str
    overlay: object


class ModelCatalogueStore(Protocol):
    async def initialize(self, *, validate_only: bool) -> None: ...

    async def load(self) -> StoredModelCatalogue: ...

    async def publish(
        self,
        *,
        expected_revision: str,
        revision: str,
        overlay: object,
        audit: AuditEntry,
        check_bound_models: Callable[[Sequence[ModelSettings]], None],
    ) -> bool:
        """Publish ``overlay`` and its audit row in one transaction if the head is still at
        ``expected_revision``; ``False`` when it is not. ``check_bound_models`` judges the chat
        models the Model Bindings head states, as committed inside that transaction under the
        lock a bindings publication also takes; what it raises stops the publication."""
        ...

    async def start_listener(self, on_change: Callable[[], Awaitable[None]]) -> None: ...

    async def aclose(self) -> None: ...


@dataclass(frozen=True, slots=True)
class ModelCatalogueEntryView:
    provider: str
    model: str
    base_url: str | None
    profile: Mapping[str, object]
    source: str


@dataclass(frozen=True, slots=True)
class ModelCatalogueView:
    revision: str
    models: tuple[ModelCatalogueEntryView, ...]


class ModelCatalogueAdmin:
    """Validate, publish, reload, and project one effective model catalogue.

    REST, Web, and MCP adapters all cross this interface; no transport owns
    profile validation, optimistic concurrency, or overlay semantics.
    """

    def __init__(
        self,
        *,
        store: ModelCatalogueStore,
        configured_models: Callable[[], Sequence[ModelSettings]],
        catalogue: ModelCatalogue = MODEL_CATALOGUE,
        on_publish: Callable[[CatalogueSnapshot], None] | None = None,
        read_only: bool = False,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._store = store
        self._configured_models = configured_models
        self._catalogue = catalogue
        self._on_publish = on_publish
        self._read_only = read_only
        self._clock = clock
        self._ready = False
        self._stored_overlay_revision: str | None = None
        self._lock: asyncio.Lock | None = None

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def revision(self) -> str:
        self._require_ready()
        return self._catalogue.revision

    async def start(self, *, validate_only: bool = False) -> None:
        await self._store.initialize(validate_only=validate_only)
        await self._reload(require_match=True)
        await self._store.start_listener(self.reload)
        self._ready = True

    async def reload(self) -> None:
        """Re-read authoritative PostgreSQL state after a NOTIFY wake."""
        async with self._get_lock():
            await self._reload(require_match=True)

    def read(self) -> ModelCatalogueView:
        self._require_ready()
        return self._view(self._catalogue.snapshot)

    async def upsert(
        self,
        value: Mapping[str, Any],
        *,
        expected_revision: str,
        actor: str,
    ) -> ModelCatalogueView:
        try:
            entry = parse_catalogue_entry(dict(value))
        except (RuntimeError, ValueError) as exc:
            raise ModelCatalogueValidationError(str(exc)) from None
        async with self._get_lock():
            self._require_writable()
            self._require_expected_revision(expected_revision)
            overlay = {item.fingerprint: item for item in self._catalogue.overlay}
            overlay[entry.fingerprint] = entry
            snapshot = await self._publish(
                tuple(overlay.values()),
                expected_revision=expected_revision,
                actor=actor,
            )
            return self._view(snapshot)

    async def remove(
        self,
        *,
        provider: str,
        model: str,
        base_url: str | None,
        expected_revision: str,
        actor: str,
    ) -> ModelCatalogueView:
        """Remove a runtime entry and reveal its startup or built-in baseline."""
        fingerprint = model_endpoint_fingerprint(
            provider.strip().lower(),
            model.strip(),
            base_url,
        )
        async with self._get_lock():
            self._require_writable()
            self._require_expected_revision(expected_revision)
            overlay = {item.fingerprint: item for item in self._catalogue.overlay}
            if fingerprint not in overlay:
                raise ModelCatalogueEntryNotFoundError(
                    f"runtime model catalogue entry does not exist: {fingerprint.model}"
                )
            del overlay[fingerprint]
            snapshot = await self._publish(
                tuple(overlay.values()),
                expected_revision=expected_revision,
                actor=actor,
            )
            return self._view(snapshot)

    async def _publish(
        self,
        overlay: tuple[CatalogueEntry, ...],
        *,
        expected_revision: str,
        actor: str,
    ) -> CatalogueSnapshot:
        if not actor.strip():
            raise ModelCatalogueValidationError("catalogue actor cannot be empty")
        candidate = self._catalogue.preview(overlay)
        self._validate_configured_models(candidate, self._configured_models())
        stored_revision = self._stored_overlay_revision
        if stored_revision is None:
            raise ModelCatalogueUnavailableError(
                "runtime model catalogue has no synchronized overlay revision"
            )
        next_stored_revision = catalogue_overlay_revision(overlay)
        audit = AuditEntry(
            at=self._clock(),
            actor=actor,
            action="catalogue",
            subject=CATALOGUE_SUBJECT,
            from_revision=stored_revision,
            to_revision=next_stored_revision,
        )
        published = await self._store.publish(
            expected_revision=stored_revision,
            revision=next_stored_revision,
            overlay=catalogue_overlay_data(overlay),
            audit=audit,
            check_bound_models=lambda bound: self._validate_configured_models(candidate, bound),
        )
        if not published:
            await self._reload(require_match=True)
            raise ModelCatalogueRevisionConflict(self._catalogue.revision)
        audit.record()
        self._stored_overlay_revision = next_stored_revision
        snapshot = self._catalogue.replace_overlay(overlay)
        self._notify_publish(snapshot)
        return snapshot

    async def _reload(self, *, require_match: bool) -> None:
        stored = await self._store.load()
        if stored.revision == self._stored_overlay_revision:
            # The revision hashes the overlay, which this process already applied: a
            # periodic resynchronization costs one row read and rebuilds nothing.
            return
        try:
            overlay = parse_catalogue_overlay(stored.overlay)
            candidate = self._catalogue.preview(overlay)
            self._validate_configured_models(candidate, self._configured_models())
        except (RuntimeError, ValueError, ReasoningConfigurationError) as exc:
            raise ModelCatalogueValidationError(str(exc)) from None
        overlay_revision = catalogue_overlay_revision(overlay)
        if overlay_revision != stored.revision:
            if require_match:
                raise ModelCatalogueValidationError(
                    "stored model catalogue revision does not match its overlay content"
                )
            return
        self._stored_overlay_revision = stored.revision
        if candidate.revision != self._catalogue.revision or overlay != self._catalogue.overlay:
            snapshot = self._catalogue.replace_overlay(overlay)
            self._notify_publish(snapshot)

    @staticmethod
    def _validate_configured_models(
        snapshot: CatalogueSnapshot, models: Iterable[ModelSettings]
    ) -> None:
        for settings in models:
            if (problem := reasoning_problem(snapshot, settings)) is not None:
                raise ModelCatalogueValidationError(
                    f"catalogue would break configured model {settings.model!r}: {problem}"
                )

    def _require_writable(self) -> None:
        if self._read_only:
            raise ModelCatalogueReadOnlyError()

    def _require_expected_revision(self, expected_revision: str) -> None:
        self._require_ready()
        if expected_revision != self._catalogue.revision:
            raise ModelCatalogueRevisionConflict(self._catalogue.revision)

    def _require_ready(self) -> None:
        if not self._ready:
            raise ModelCatalogueUnavailableError(
                "runtime model catalogue has not synchronized with PostgreSQL"
            )

    def _notify_publish(self, snapshot: CatalogueSnapshot) -> None:
        if self._on_publish is not None:
            self._on_publish(snapshot)

    def _view(self, snapshot: CatalogueSnapshot) -> ModelCatalogueView:
        overlay = snapshot.overlay_fingerprints
        return ModelCatalogueView(
            revision=snapshot.revision,
            models=tuple(
                ModelCatalogueEntryView(
                    provider=entry.provider,
                    model=entry.model,
                    base_url=entry.base_url,
                    profile=entry.as_dict()["profile"],  # type: ignore[arg-type]
                    source="overlay" if entry.fingerprint in overlay else "builtin",
                )
                for entry in snapshot.entries
            ),
        )

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def aclose(self) -> None:
        self._ready = False
        await self._store.aclose()


__all__ = [
    "ModelCatalogueAdmin",
    "ModelCatalogueEntryNotFoundError",
    "ModelCatalogueEntryView",
    "ModelCatalogueReadOnlyError",
    "ModelCatalogueRevisionConflict",
    "ModelCatalogueSchemaError",
    "ModelCatalogueStore",
    "ModelCatalogueUnavailableError",
    "ModelCatalogueValidationError",
    "ModelCatalogueView",
    "StoredModelCatalogue",
]
