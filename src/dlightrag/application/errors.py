# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Errors owned by the Application lifecycle."""

import math

from pydantic import ValidationError

from dlightrag.engine.ai.bindings import Bindings, BindingsSource, NoModelConfiguredError
from dlightrag.engine.dependencies import DependencyComponent, TransientDependencyError
from dlightrag.engine.runtime.errors import RunSchemaError


class ApplicationError(Exception):
    """A typed Application outcome whose message is safe to show the caller.

    Transports map each family once rather than per route: an unavailable
    outcome may succeed later, a conflict names durable state the caller can
    observe or change, and an input error names what the caller must change.
    A subclass belongs to exactly one family; the base is never raised.
    Anything else that escapes a use case is internal.
    """


class ApplicationUnavailableError(ApplicationError, RuntimeError):
    """The Application cannot take this request now; the same request may succeed later."""


class ApplicationConflictError(ApplicationError, RuntimeError):
    """The request conflicts with durable state the caller can observe or change."""


class ApplicationInputError(ApplicationError, ValueError):
    """The request itself is invalid; the caller must change it before retrying."""


class ApplicationNotFoundError(ApplicationError, LookupError):
    """The named thing does not exist, or no longer does."""


class ApplicationClosedError(ApplicationUnavailableError):
    """Raised when a closed Application is asked for one of its services."""

    def __init__(self, detail: str | None = None) -> None:
        super().__init__(detail or "Application is shutting down")


_UNAVAILABLE_DETAILS: dict[DependencyComponent, str] = {
    "corpus_storage": "Corpus storage is temporarily unavailable",
    "parser": "The document parser is temporarily unavailable",
    "providers": "The model provider is temporarily unavailable",
    "database": "The operational database is temporarily unavailable",
}


class DependencyUnavailableError(TransientDependencyError, ApplicationUnavailableError):
    """An Application use case cannot currently reach a dependency it needs."""

    def __init__(self, component: DependencyComponent, detail: str | None = None) -> None:
        super().__init__(component, detail or _UNAVAILABLE_DETAILS[component])


class CorpusUnavailableError(DependencyUnavailableError):
    """An Application use case cannot currently reach corpus state."""

    def __init__(self, detail: str | None = None) -> None:
        super().__init__("corpus_storage", detail)


class CorpusEmbeddingMismatchError(RuntimeError):
    """A workspace's vectors were made with another embedding than the one it is served with.

    Not an outage that waits: the operator rebuilds, and the message says so. The process stays
    up without that workspace, so that Settings is there to see it.
    """


def require_head(source: BindingsSource) -> Bindings:
    """The Model Bindings revision new work pins, read once; where there is none (unconfigured, or
    a head this release cannot read) the submission is refused (ADR 0127)."""
    head = source.head()
    if head is None:
        raise NoModelConfiguredError
    return head


def dependency_unavailable(component: DependencyComponent) -> DependencyUnavailableError:
    """The Application error for a dependency that is briefly out; its text names it."""
    if component == "corpus_storage":
        return CorpusUnavailableError()
    return DependencyUnavailableError(component)


def validation_reasons(exc: ValidationError, *, located: bool = True) -> str:
    """What a validation refused, as the one line a caller reads: a validator's own message and,
    unless ``located`` is false, the field it is about. The submitted value is never read."""
    reasons = []
    for item in exc.errors(include_input=False):
        reason = item["msg"].removeprefix("Value error, ")
        where = ".".join(map(str, item["loc"])) if located else ""
        reasons.append(f"{where}: {reason}" if where else reason)
    return "; ".join(reasons)


class StorageSchemaError(RuntimeError):
    """Durable storage schema is incompatible with this revision."""


class WorkspaceWriteFencedError(ApplicationConflictError):
    """A workspace write was refused while its promotion fence is active.

    Retryable: transports surface HTTP 409 with a ``Retry-After`` header.
    """

    def __init__(self, *, workspace: str, retry_after_seconds: float) -> None:
        self.workspace = workspace
        self.retry_after_seconds = retry_after_seconds
        super().__init__(
            f"Workspace '{workspace}' is being promoted to dedicated storage; "
            f"retry after {int(math.ceil(retry_after_seconds))} seconds"
        )


class WorkspaceAccessRevokedError(ApplicationConflictError):
    """A Run nobody submits was refused: its owner can no longer query any workspace it was started in.

    The access rules that let the Run it continues read them no longer do. Nothing is started; what
    waited (queued words, a goal's round, a message's wake) stays where it was, and its caller says
    so to the owner.
    """

    def __init__(self, message: str | None = None) -> None:
        super().__init__(
            message or "its owner can no longer query any of the workspaces it was started in"
        )


class StandingExpiredError(WorkspaceAccessRevokedError):
    """A Run nobody submits was refused: nobody has confirmed who it runs for in too long.

    What the access rules looked at of the person was taken when they last spoke in the conversation,
    and a Run with no one present is trusted on it only for ``max_age_days``. A person's next turn in
    the conversation takes it again, and the Runs after it are trusted from then.
    """

    def __init__(self, max_age_days: int) -> None:
        self.max_age_days = max_age_days
        super().__init__(
            f"the sign-in it runs under was last confirmed by its owner in this conversation more "
            f"than {max_age_days} days ago; a message from them here renews it"
        )


class StandingUnconfirmedError(WorkspaceAccessRevokedError):
    """A Run nobody submits was refused: the access rules look at something nobody has confirmed of its person.

    What was kept of them was taken when they last wrote in the conversation, and since then the rules
    changed to name a claim it did not keep (or there were no rules, and now there are). Nothing is lost and
    nothing is old: the rules have never been asked about this person here, and a message from them in the
    conversation is what asks them.
    """

    def __init__(self) -> None:
        super().__init__(
            "the access rules changed since its owner last wrote in this conversation, and what they now "
            "look at was never confirmed of them; a message from them here renews it"
        )


__all__ = [
    "ApplicationClosedError",
    "ApplicationConflictError",
    "ApplicationError",
    "ApplicationInputError",
    "ApplicationNotFoundError",
    "ApplicationUnavailableError",
    "CorpusUnavailableError",
    "DependencyUnavailableError",
    "RunSchemaError",
    "StandingExpiredError",
    "StandingUnconfirmedError",
    "StorageSchemaError",
    "WorkspaceAccessRevokedError",
    "WorkspaceWriteFencedError",
    "dependency_unavailable",
    "require_head",
    "validation_reasons",
]
