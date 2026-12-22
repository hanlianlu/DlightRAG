# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Where Model Bindings revisions are kept, as the registry and the publication read and write them."""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

from dlightrag.application.model_connections.audit import AuditEntry
from dlightrag.application.model_connections.bindings import ModelBindings

#: Outcome of deleting a single historical revision.
type DeleteRevisionOutcome = Literal["deleted", "not_found", "active_head", "pinned_by_run"]


@dataclass(frozen=True, slots=True)
class PruneRevisionsResult:
    """What a bulk prune removed, and how many non-head revisions stayed pinned by in-flight Runs."""

    deleted: tuple[str, ...]
    kept_in_use: int


@dataclass(frozen=True, slots=True)
class RevisionSummary:
    """Who published a revision, when, and on top of which; the history Settings lists."""

    revision: str
    parent_revision: str | None
    published_at: datetime
    published_by: str


@dataclass(frozen=True, slots=True)
class PublishedBindings:
    """One revision as published: its document is exactly what its revision names."""

    revision: str
    document: ModelBindings
    parent_revision: str | None
    published_at: datetime
    published_by: str


@dataclass(frozen=True, slots=True)
class CommittedState:
    """What a publication reads of the rest of the model configuration inside its own transaction,
    under the lock every publication takes, so that nothing it is judged against moves before it
    commits."""

    #: The runtime catalogue overlay the catalogue's head names, as stored.
    catalogue_overlay: object
    #: The state of each Connection the document names; one that does not exist is absent.
    connection_states: Mapping[str, str]


class ModelBindingsStore(Protocol):
    """Revisions are written once and never changed; the head names the one in force."""

    async def initialize(self, *, validate_only: bool) -> None: ...

    async def head_revision(self) -> str | None:
        """The revision in force, or ``None`` where nothing was ever published."""
        ...

    async def revision(self, revision: str) -> PublishedBindings | None: ...

    async def revisions(self, *, limit: int) -> tuple[RevisionSummary, ...]:
        """The newest revisions first."""
        ...

    async def publish(
        self,
        *,
        expected_revision: str | None,
        document: ModelBindings,
        audit: AuditEntry,
        check_committed: Callable[[CommittedState], None],
    ) -> bool:
        """Publish ``document`` and its audit row in one transaction if the head is still at
        ``expected_revision`` (``None``: there is no head yet); ``False`` when it is not.
        ``check_committed`` judges the state committed inside that transaction, and what it raises
        stops the publication. The revision is read back from storage and must be what was
        written, or the publication fails with ``ModelBindingsSchemaError``. Publishing a revision
        that exists keeps its row."""
        ...

    async def delete_revision(
        self, revision: str, *, actor: str, at: datetime
    ) -> tuple[DeleteRevisionOutcome, str | None]:
        """Delete one unused historical revision and write its audit row in one transaction.

        Returns ``(outcome, head_revision)``; refuses the active head and any revision pinned by a
        non-terminal (``queued`` or ``running``) Run.
        """
        ...

    async def prune_revisions(
        self, *, actor: str, at: datetime
    ) -> tuple[PruneRevisionsResult, str | None]:
        """Delete all unused non-head historical revisions and write one audit row per deletion.

        Returns ``(result, head_revision)``; keeps the active head and any revision pinned by a
        non-terminal Run, reporting how many non-head revisions were kept in ``kept_in_use``.
        """
        ...

    async def exclusive_seed[T](self, apply: Callable[[], Awaitable[T]]) -> T:
        """Run ``apply`` holding the deployment-wide first-start seed lock, so that of the writers
        starting together one applies the seed at a time and the others find its head."""
        ...

    async def start_listener(self, on_change: Callable[[], Awaitable[None]]) -> None: ...

    async def aclose(self) -> None: ...


__all__ = [
    "CommittedState",
    "DeleteRevisionOutcome",
    "ModelBindingsStore",
    "PruneRevisionsResult",
    "PublishedBindings",
    "RevisionSummary",
]
