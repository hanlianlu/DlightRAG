# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What an administrator does with the Model Bindings: read the head, publish, restore (ADR 0127).

A publication is judged in order and refused at the first step that fails, with an item for each
place that failed; there is no override, because nothing needs an untested revision urgently and
the head in force keeps serving:

1. the document is valid, every Connection it names is usable for the wire it is used on, and the
   Agent Browser, where an Extract chain names it, is one the deployment has;
2. the catalogue can serve every reasoning level the document asks for;
3. the embedding does not move the space the stored vectors live in (Model Bindings that would
   put the corpus or Memory in another model or dimension are refused, naming each place);
4. a real call over every ``(Connection, wire)`` the head in force does not already make.

The catalogue is judged twice: once against this process's catalogue, so a refusal comes before
any call is made, and once inside the publication's transaction against the catalogue as
committed, under the lock a catalogue publication also takes, so the two heads are never
published past each other. The change and its audit row commit together.
"""

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Literal

from dlightrag.application.errors import (
    ApplicationConflictError,
    ApplicationInputError,
    ApplicationNotFoundError,
    ApplicationUnavailableError,
)
from dlightrag.application.model_connections.audit import (
    BINDINGS_SUBJECT,
    AuditEntry,
    PublicationChecks,
)
from dlightrag.application.model_connections.bindings import (
    BoundUse,
    BrowserEntry,
    ModelBindings,
    ModelBindingsSchemaError,
)
from dlightrag.application.model_connections.bindings_store import (
    CommittedState,
    ModelBindingsStore,
    PruneRevisionsResult,
    PublishedBindings,
    RevisionSummary,
)
from dlightrag.application.model_connections.checks import (
    ConnectionChecker,
)
from dlightrag.application.model_connections.embedding import EmbeddingGuard
from dlightrag.application.model_connections.models import ModelConnectionView
from dlightrag.application.model_connections.registry import (
    ModelBindingsRegistry,
    ModelConnectionRevoked,
    OpenConnection,
    ResolvedBindings,
)
from dlightrag.application.model_connections.service import ModelConnections
from dlightrag.application.model_connections.uses import ConnectionUse
from dlightrag.engine.ai.catalog import (
    CatalogueSnapshot,
    ModelCatalogue,
    parse_catalogue_overlay,
    reasoning_problem,
)

type PublicationStep = Literal["validation", "catalogue", "embedding", "live_check"]
#: What one real call is made for: a Connection, and the wire it is called over.
type Pair = tuple[str, ConnectionUse]
_HISTORY_LIMIT = 100
_DOES_NOT_READ_BACK = (
    "it does not read back from storage as it was written (PostgreSQL rewrites a number such "
    "as -0.0 or 1e22); write the number as it will be stored"
)


class ModelBindingsReadOnlyError(ApplicationUnavailableError):
    """This deployment may read the Model Bindings but not publish them."""

    def __init__(self) -> None:
        super().__init__(
            "This deployment is a read-only replica: it cannot publish Model Bindings. "
            "Send the change to a writer."
        )


class ModelBindingsRevisionConflict(ApplicationConflictError):
    """The head is not where the writer read it."""

    #: Stable for a client to tell this conflict from any other 409.
    error_kind = "bindings_revision_conflict"

    def __init__(self, current_revision: str | None) -> None:
        self.current_revision = current_revision
        super().__init__(f"Model Bindings revision changed; current={current_revision}")


class ModelBindingsRevisionInUseError(ApplicationConflictError):
    """A historical revision cannot be deleted because it is published or pinned by an active Run."""

    #: Stable for a client to tell an in-use deletion refusal from any other 409.
    error_kind = "bindings_revision_in_use"

    def __init__(self, revision: str, reason: Literal["active_head", "pinned_by_run"]) -> None:
        self.revision = revision
        self.reason = reason
        if reason == "active_head":
            detail = "The published Model Bindings revision cannot be deleted."
        else:
            detail = (
                "This Model Bindings revision is pinned by an in-flight Run and cannot be deleted."
            )
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class RejectedItem:
    """One place a publication failed a step: where the document asks for it, and why not."""

    where: str
    step: PublicationStep
    reason: str


class ModelBindingsRejected(ApplicationInputError):
    """A publication failed a step, and nothing was published."""

    def __init__(self, items: list[RejectedItem]) -> None:
        self.items = tuple(items)
        first = self.items[0]
        super().__init__(f"Model Bindings refused at {first.step} ({first.where}): {first.reason}")


@dataclass(frozen=True, slots=True)
class BindingsView:
    """The head as an administrator sees it, with the Connections it calls. Both are ``None`` where
    nothing was published yet; a ``revision`` without a ``document`` is a head this release cannot
    read, which a publication over it replaces."""

    revision: str | None
    document: ModelBindings | None
    connections: tuple[ModelConnectionView, ...]
    #: Whether the call that answered this view put a revision in force. A publication of what the
    #: head already is changes nothing, and says so here; a plain read of the head is not one.
    published: bool = True


class ModelBindingsAdmin:
    """Read, publish and restore the deployment's Model Bindings.

    REST and the browser routes cross this interface; no transport owns the steps of a
    publication, the audit, or what a refusal says.
    """

    def __init__(
        self,
        *,
        store: ModelBindingsStore,
        registry: ModelBindingsRegistry,
        connections: ModelConnections,
        checker: ConnectionChecker,
        catalogue: ModelCatalogue,
        embedding_guard: EmbeddingGuard,
        browser_enabled: Callable[[], bool],
        read_only: bool = False,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._store = store
        self._registry = registry
        self._connections = connections
        self._checker = checker
        self._catalogue = catalogue
        self._embedding_guard = embedding_guard
        self._browser_enabled = browser_enabled
        self._read_only = read_only
        self._clock = clock
        self._publishing = asyncio.Lock()

    async def head(self) -> BindingsView:
        published = self._registry.head()
        if published is None:
            # An unreadable head still has its revision: it is what a publication replaces.
            return BindingsView(self._registry.head_revision, None, ())
        return await self._view(published)

    async def revisions(self) -> tuple[RevisionSummary, ...]:
        return await self._store.revisions(limit=_HISTORY_LIMIT)

    async def revision(self, revision: str) -> PublishedBindings:
        """One revision as published, read from storage: it opens no key and does not need the
        Connections it names to be there."""
        published = await self._store.revision(revision)
        if published is None:
            raise ApplicationNotFoundError("Model Bindings revision not found")
        return published

    async def publish(
        self, document: ModelBindings, *, expected_revision: str | None, actor: str
    ) -> BindingsView:
        """Publish ``document`` over the head the writer read (``None``: nothing published yet)."""
        return await self._publish(
            document, expected_revision=expected_revision, actor=actor, action="publish"
        )

    async def restore(
        self, revision: str, *, expected_revision: str | None, actor: str
    ) -> BindingsView:
        """Publish an old revision again: it gets its old revision back, and the head moves to it.
        It is read from storage, which needs none of the Connections it names: one that has since
        gone is refused with the rest, place by place, as in any publication."""
        published = await self.revision(revision)
        return await self._publish(
            published.document, expected_revision=expected_revision, actor=actor, action="restore"
        )

    async def delete_revision(self, revision: str, *, actor: str) -> str:
        """Delete one unused historical revision; refuses the published head and revisions pinned
        by in-flight Runs."""
        if self._read_only:
            raise ModelBindingsReadOnlyError()
        async with self._publishing:
            at = self._clock()
            outcome, head = await self._store.delete_revision(revision, actor=actor, at=at)
            if outcome == "not_found":
                raise ApplicationNotFoundError("Model Bindings revision not found")
            if outcome in ("active_head", "pinned_by_run"):
                raise ModelBindingsRevisionInUseError(revision, outcome)
            AuditEntry(
                at=at,
                actor=actor,
                action="delete",
                subject=BINDINGS_SUBJECT,
                from_revision=revision,
                to_revision=head,
            ).record()
            self._registry.evict((revision,))
            return revision

    async def prune_revisions(self, *, actor: str) -> PruneRevisionsResult:
        """Delete all unused non-head historical revisions, keeping any pinned by in-flight Runs."""
        if self._read_only:
            raise ModelBindingsReadOnlyError()
        async with self._publishing:
            at = self._clock()
            result, head = await self._store.prune_revisions(actor=actor, at=at)
            for revision in result.deleted:
                AuditEntry(
                    at=at,
                    actor=actor,
                    action="prune",
                    subject=BINDINGS_SUBJECT,
                    from_revision=revision,
                    to_revision=head,
                ).record()
            if result.deleted:
                self._registry.evict(result.deleted)
            return result

    async def _publish(
        self,
        document: ModelBindings,
        *,
        expected_revision: str | None,
        actor: str,
        action: Literal["publish", "restore"],
    ) -> BindingsView:
        if self._read_only:
            raise ModelBindingsReadOnlyError()
        async with self._publishing:
            await self._registry.reload_head()
            head, current = self._registry.head(), self._registry.head_revision
            if expected_revision != current:
                raise ModelBindingsRevisionConflict(current)
            if document.revision == current:
                # Nothing changes, so no revision is made and no audit row is written.
                return replace(await self.head(), published=False)
            opened = await self._validate_connections(document)
            base_urls = {id_: found.stored.base_url for id_, found in opened.items()}
            self._refuse(self._catalogue_items(self._catalogue.snapshot, document, base_urls))
            self._refuse(
                [
                    RejectedItem("embedding", "embedding", reason)
                    for reason in await self._embedding_guard.refusals(document.embedding)
                ]
            )
            checks = await self._live_checks(document, head, actor)
            audit = AuditEntry(
                at=self._clock(),
                actor=actor,
                action=action,
                subject=BINDINGS_SUBJECT,
                checks=checks,
                from_revision=current,
                to_revision=document.revision,
            )
            try:
                published = await self._store.publish(
                    expected_revision=current,
                    document=document,
                    audit=audit,
                    check_committed=lambda committed: self._check_committed(
                        document, base_urls, committed
                    ),
                )
            except ModelBindingsSchemaError:
                raise ModelBindingsRejected(
                    [RejectedItem("document", "validation", _DOES_NOT_READ_BACK)]
                ) from None
            if not published:
                raise ModelBindingsRevisionConflict(await self._store.head_revision())
            audit.record()
            await self._registry.reload_head()
        return await self.head()

    async def _validate_connections(self, document: ModelBindings) -> dict[str, OpenConnection]:
        """Step 1: every Connection the document names exists, is active, and serves its uses, and
        a chain that names the Agent Browser names one this deployment has."""
        opened: dict[str, OpenConnection] = {}
        items: list[RejectedItem] = []
        if not self._browser_enabled():
            items += [
                RejectedItem(
                    f"web.extract[{index}]",
                    "validation",
                    "the Agent Browser is not enabled in this deployment",
                )
                for index, entry in enumerate(document.web.extract)
                if isinstance(entry, BrowserEntry)
            ]
        for bound in document.bound_uses():
            try:
                if bound.connection_id not in opened:
                    opened[bound.connection_id] = await self._registry.open_connection(
                        bound.connection_id
                    )
            except ApplicationNotFoundError:
                items.append(RejectedItem(bound.where, "validation", _unusable(None)))
                continue
            except ModelConnectionRevoked:
                items.append(RejectedItem(bound.where, "validation", _unusable("revoked")))
                continue
            connection = opened[bound.connection_id]
            if connection.stored.state != "active":
                items.append(
                    RejectedItem(bound.where, "validation", _unusable(connection.stored.state))
                )
                continue
            try:
                self._checker.validate(
                    bound.use, base_url=connection.stored.base_url, secret=connection.secret
                )
            except ApplicationInputError as exc:
                items.append(RejectedItem(bound.where, "validation", str(exc)))
        self._refuse(items)
        return opened

    def _check_committed(
        self,
        document: ModelBindings,
        base_urls: Mapping[str, str | None],
        committed: CommittedState,
    ) -> None:
        """Steps 1 and 2 again, inside the transaction, against what is committed now: a Connection
        retired or revoked since step 1, a catalogue another process published meanwhile."""
        self._refuse(
            [
                RejectedItem(bound.where, "validation", _unusable(state))
                for bound in document.bound_uses()
                if (state := committed.connection_states.get(bound.connection_id)) != "active"
            ]
        )
        overlay = parse_catalogue_overlay(committed.catalogue_overlay)
        self._refuse(self._catalogue_items(self._catalogue.preview(overlay), document, base_urls))

    @staticmethod
    def _catalogue_items(
        snapshot: CatalogueSnapshot, document: ModelBindings, base_urls: Mapping[str, str | None]
    ) -> list[RejectedItem]:
        """Step 2: the reasoning levels every chat assignment asks for resolve in this catalogue."""
        items: list[RejectedItem] = []
        for where, assignment in document.chat_assignments():
            settings = assignment.settings(
                base_url=base_urls[str(assignment.connection)], secret=None
            )
            if (problem := reasoning_problem(snapshot, settings)) is not None:
                items.append(RejectedItem(where, "catalogue", problem))
        return items

    async def _live_checks(
        self, document: ModelBindings, head: ResolvedBindings | None, actor: str
    ) -> PublicationChecks:
        """Step 4: one real call for every ``(Connection, wire)`` the head does not already make,
        all at once, under one bound; each result is recorded on its Connection."""
        wanted: dict[Pair, list[BoundUse]] = {}
        for bound in document.bound_uses():
            wanted.setdefault(_pair(bound), []).append(bound)
        held = set() if head is None else {_pair(bound) for bound in head.document.bound_uses()}
        pending = {pair: bounds for pair, bounds in wanted.items() if pair not in held}
        # Each call is bound by the checker, all at once, so the whole is bound by the longest.
        views = await asyncio.gather(
            *(
                self._connections.check(connection_id, use=use, actor=actor)
                for connection_id, use in pending
            ),
            return_exceptions=True,
        )
        items: list[RejectedItem] = []
        for bounds, view in zip(pending.values(), views, strict=True):
            if isinstance(view, ApplicationConflictError | ApplicationInputError):
                # The Connection ended, or its key moved, between the early checks and its call.
                items += [RejectedItem(bound.where, "live_check", str(view)) for bound in bounds]
                continue
            if isinstance(view, BaseException):
                raise view
            if view.last_check is not None and view.last_check.outcome == "failed":
                reason = view.last_check.error_class or "error"
                items += [RejectedItem(bound.where, "live_check", reason) for bound in bounds]
        self._refuse(items)
        return PublicationChecks(called=len(pending), reused=len(wanted) - len(pending))

    @staticmethod
    def _refuse(items: list[RejectedItem]) -> None:
        if items:
            raise ModelBindingsRejected(items)

    async def _view(self, published: ResolvedBindings) -> BindingsView:
        connections = [
            await self._connections.read(connection_id)
            for connection_id in published.document.connection_ids()
        ]
        return BindingsView(published.revision, published.document, tuple(connections))


def _unusable(state: str | None) -> str:
    return "this Connection does not exist" if state is None else f"this Connection is {state}"


def _pair(bound: BoundUse) -> Pair:
    return (bound.connection_id, bound.use)


__all__ = [
    "BindingsView",
    "ModelBindingsAdmin",
    "ModelBindingsReadOnlyError",
    "ModelBindingsRejected",
    "ModelBindingsRevisionConflict",
    "ModelBindingsRevisionInUseError",
    "PruneRevisionsResult",
    "RejectedItem",
]
