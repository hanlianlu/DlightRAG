# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Shared HTTP contract for Model Bindings routes.

The document is the one the application owns, in the shape ADR 0127 states: a body is parsed into
it, and what a body leaves out of an assignment is filled from the engine's defaults. Nothing
here carries a secret: the Connections a response names are the views Settings already shows.
"""

from collections import defaultdict
from collections.abc import Callable, Coroutine
from datetime import datetime
from typing import Any

from fastapi import Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict

from dlightrag.adapters.http.model_connections import (
    ModelConnectionResponse,
    connection_response,
)
from dlightrag.adapters.validation_errors import describe_invalid_fields
from dlightrag.application.model_connections.bindings import ModelBindings
from dlightrag.application.model_connections.bindings_store import (
    PruneRevisionsResult,
    PublishedBindings,
    RevisionSummary,
)
from dlightrag.application.model_connections.publication import (
    BindingsView,
    ModelBindingsRejected,
    RejectedItem,
)


class _Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class PublishBindingsPayload(_Payload):
    """The document to publish, over the head the writer read."""

    #: The revision of the head being replaced; ``null`` where nothing was published yet.
    expected_revision: str | None
    document: ModelBindings


class RestoreBindingsPayload(_Payload):
    revision: str
    expected_revision: str | None


class BindingsResponse(BaseModel):
    """The head and the Connections it calls; ``revision`` and ``document`` are null where
    nothing was published yet."""

    revision: str | None
    document: ModelBindings | None
    connections: list[ModelConnectionResponse]
    #: Where the document calls each of those Connections, by its id: the places of a use that is
    #: switched on, as the server counts them, so no client repeats the rule.
    uses: dict[str, list[str]]


class PublicationResponse(BindingsResponse):
    """The head after a publication or a restore. ``published`` is false where the document was
    the head already: nothing changed, and no revision was made."""

    published: bool


class RevisionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    revision: str
    parent_revision: str | None
    published_at: datetime
    published_by: str


class RevisionsResponse(BaseModel):
    revisions: list[RevisionResponse]


class PublishedRevisionResponse(RevisionResponse):
    document: ModelBindings


class DeleteRevisionResponse(BaseModel):
    deleted: str


class PruneRevisionsResponse(BaseModel):
    deleted: list[str]
    kept_in_use: int


def _uses_of(view: BindingsView) -> dict[str, list[str]]:
    uses: defaultdict[str, list[str]] = defaultdict(list)
    for bound in () if view.document is None else view.document.bound_uses():
        uses[bound.connection_id].append(bound.where)
    return dict(uses)


def bindings_response(view: BindingsView) -> BindingsResponse:
    return BindingsResponse(
        revision=view.revision,
        document=view.document,
        connections=[connection_response(connection) for connection in view.connections],
        uses=_uses_of(view),
    )


def publication_response(view: BindingsView) -> PublicationResponse:
    return PublicationResponse(
        **dict(bindings_response(view)),
        published=view.published,
    )


def revisions_response(revisions: tuple[RevisionSummary, ...]) -> RevisionsResponse:
    return RevisionsResponse(
        revisions=[RevisionResponse.model_validate(item) for item in revisions]
    )


def published_response(published: PublishedBindings) -> PublishedRevisionResponse:
    return PublishedRevisionResponse.model_validate(published)


def delete_revision_response(revision: str) -> DeleteRevisionResponse:
    return DeleteRevisionResponse(deleted=revision)


def prune_revisions_response(result: PruneRevisionsResult) -> PruneRevisionsResponse:
    return PruneRevisionsResponse(deleted=list(result.deleted), kept_in_use=result.kept_in_use)


def _place(location: tuple[Any, ...]) -> str:
    """A place of the document as a publication names it: ``web.search[0]``, ``chat.default.model``."""
    place = ""
    for part in location:
        place += f"[{part}]" if isinstance(part, int) else f"{'.' if place else ''}{part}"
    return place or "document"


def document_refusals(exc: RequestValidationError) -> list[RejectedItem] | None:
    """What a body refused on its document says, place by place as every publication step says
    it; ``None`` where something besides the document was refused, which stays the plain 422."""
    items: list[RejectedItem] = []
    for error in exc.errors():
        location = tuple(error.get("loc", ()))
        if location[:2] != ("body", "document"):
            return None
        reason = describe_invalid_fields([{**error, "loc": ()}]).removeprefix("request: ")
        items.append(RejectedItem(_place(location[2:]), "validation", reason))
    return items or None


class BindingsRoute(APIRoute):
    """A route of the bindings: a document the schema refuses is a refusal at the ``validation``
    step, listed place by place, like every other refusal of a publication."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def refusing_by_place(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as exc:
                if (items := document_refusals(exc)) is None:
                    raise
                raise ModelBindingsRejected(items) from None

        return refusing_by_place


__all__ = [
    "BindingsResponse",
    "BindingsRoute",
    "DeleteRevisionResponse",
    "PruneRevisionsResponse",
    "PublicationResponse",
    "PublishBindingsPayload",
    "PublishedRevisionResponse",
    "RestoreBindingsPayload",
    "RevisionsResponse",
    "bindings_response",
    "delete_revision_response",
    "prune_revisions_response",
    "publication_response",
    "published_response",
    "revisions_response",
]
