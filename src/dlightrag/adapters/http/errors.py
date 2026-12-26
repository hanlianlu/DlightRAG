# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""HTTP projection of typed failures, installed once per app.

Routes raise typed Application errors and let these handlers answer. A route
catches only what it translates differently: a browser command envelope, or a
refusal it deliberately masks as not found. A request part a route parses by
hand is refused through ``invalid_request``/``invalid_body``, so every
request-shape error is the same 422 FastAPI's own validation answers.
"""

import logging
import math
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from dlightrag_memory.errors import MemoryWriteRejectedError
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException

from dlightrag.adapters.http.rest.models import ErrorDetail
from dlightrag.adapters.validation_errors import describe_invalid_fields, invalid_fields
from dlightrag.application.access.control import AccessDeniedError
from dlightrag.application.answer.service.contracts import (
    ActiveRunLimitError,
    DailyTokenLimitError,
)
from dlightrag.application.corpus_admin.errors import MetadataValidationError
from dlightrag.application.errors import (
    ApplicationConflictError,
    ApplicationInputError,
    ApplicationNotFoundError,
    ApplicationUnavailableError,
    RunSchemaError,
    StorageSchemaError,
    WorkspaceWriteFencedError,
)
from dlightrag.application.model_catalogue.service import ModelCatalogueSchemaError
from dlightrag.application.model_connections.bindings import ModelBindingsSchemaError
from dlightrag.application.model_connections.models import ModelConnectionsSchemaError
from dlightrag.application.model_connections.publication import (
    ModelBindingsRejected,
    ModelBindingsRevisionConflict,
    ModelBindingsRevisionInUseError,
)
from dlightrag.application.notices.errors import NoticesSchemaError
from dlightrag.application.schedules.errors import ScheduleTriggerLimitError
from dlightrag.application.web_conversations.models import WebConversationSchemaError
from dlightrag.engine.agent.run.errors import InvalidToolConfigurationError, RunInputError
from dlightrag.engine.ai.bindings import NoModelConfiguredError

logger = logging.getLogger(__name__)

_SCHEMA_ERRORS = (
    StorageSchemaError,
    RunSchemaError,
    WebConversationSchemaError,
    ModelCatalogueSchemaError,
    ModelConnectionsSchemaError,
    ModelBindingsSchemaError,
    NoticesSchemaError,
)

#: OpenAPI for every route's 422, registered once on the app: the envelope the
#: handlers below answer, never FastAPI's list-shaped ``HTTPValidationError``.
INVALID_REQUEST_RESPONSES: dict[int | str, dict[str, Any]] = {
    422: {"model": ErrorDetail, "description": "Validation Error"},
}


def invalid_request(reason: str, *location: str) -> RequestValidationError:
    """Refuse a request part a route reads itself as FastAPI refuses the parts it reads.

    Multipart fields and event cursors are parsed by hand; raising this sends them
    through the shared 422 handler, which names ``location`` and ``reason``.
    """
    return RequestValidationError([{"type": "value_error", "loc": location, "msg": reason}])


def invalid_body(exc: ValidationError, *within: str) -> RequestValidationError:
    """Refuse a body a route validated itself, locating each field as FastAPI does."""
    return RequestValidationError(
        [
            {**error, "loc": ("body", *within, *error["loc"])}
            for error in exc.errors(include_input=False, include_url=False)
        ]
    )


def error_type_for_status(status: int) -> str:
    """Classify an HTTP status into the public ``error_type`` vocabulary."""
    if status in {401, 403}:
        return "auth"
    if status in {404, 410}:
        return "not_found"
    if status in {409, 412}:
        return "conflict"
    if status in {429, 503}:
        return "unavailable"
    if 400 <= status < 500:
        return "validation"
    return "internal"


def error_response(
    status: int,
    detail: str,
    *,
    error_type: str | None = None,
    error_kind: str | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """Answer ``{detail, error_type, error_kind?}``, classified by status unless given."""
    body = ErrorDetail(
        detail=detail,
        error_type=error_type or error_type_for_status(status),
        error_kind=error_kind,
    )
    return JSONResponse(status_code=status, content=body.model_dump(), headers=headers)


def install_error_handlers(app: FastAPI) -> None:
    """Map every typed failure family once, for every route of ``app``."""

    @app.exception_handler(HTTPException)
    async def http_exception(
        request: Request,  # noqa: ARG001
        exc: HTTPException,
    ) -> JSONResponse:
        """Wrap HTTP errors, routing's own included, keeping browser command envelopes."""
        if (
            isinstance(exc.detail, dict)
            and isinstance(exc.detail.get("kind"), str)
            and isinstance(exc.detail.get("message"), str)
        ):
            return JSONResponse(
                status_code=exc.status_code,
                content=exc.detail,
                headers=exc.headers,
            )
        return error_response(exc.status_code, str(exc.detail), headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(
        request: Request,  # noqa: ARG001
        exc: RequestValidationError,
    ) -> JSONResponse:
        """Name each invalid field and why; a submitted value is never echoed back."""
        return error_response(422, describe_invalid_fields(exc.errors()))

    @app.exception_handler(NoModelConfiguredError)
    @app.exception_handler(ApplicationUnavailableError)
    async def unavailable(
        request: Request,
        exc: ApplicationUnavailableError | NoModelConfiguredError,
    ) -> JSONResponse:
        # A translated outage keeps its cause's traceback; a plain refusal (a read-only
        # replica, the admission limit) is expected and needs only one line.
        logger.warning(
            "%s %s is unavailable: %s",
            request.method,
            request.url.path,
            exc,
            exc_info=exc if exc.__cause__ is not None else None,
        )
        return error_response(503, str(exc))

    @app.exception_handler(ActiveRunLimitError)
    @app.exception_handler(DailyTokenLimitError)
    async def active_run_limit(
        request: Request,  # noqa: ARG001
        exc: ActiveRunLimitError | DailyTokenLimitError,
    ) -> JSONResponse:
        """The caller's own limit of Answers in progress or daily tokens -> 429, under its kind.

        It is the caller who is over a limit, not the deployment that is out of capacity, so
        it is not the 503 an outage answers.
        """
        return error_response(429, str(exc), error_kind=exc.error_kind)

    @app.exception_handler(ScheduleTriggerLimitError)
    async def schedule_trigger_limit(
        request: Request,  # noqa: ARG001
        exc: ScheduleTriggerLimitError,
    ) -> JSONResponse:
        """A Schedule triggered from outside more often than it allows -> 429, with when to try again."""
        return error_response(
            429,
            str(exc),
            error_kind=exc.error_kind,
            headers={"Retry-After": str(max(1, math.ceil(exc.retry_after.total_seconds())))},
        )

    @app.exception_handler(ApplicationConflictError)
    async def conflict(
        request: Request,  # noqa: ARG001
        exc: ApplicationConflictError,
    ) -> JSONResponse:
        return error_response(409, str(exc))

    @app.exception_handler(ModelBindingsRevisionConflict)
    async def bindings_revision_conflict(
        request: Request,  # noqa: ARG001
        exc: ModelBindingsRevisionConflict,
    ) -> JSONResponse:
        """The head moved since the writer read it: a conflict a client tells from any other 409."""
        return error_response(409, str(exc), error_kind=exc.error_kind)

    @app.exception_handler(ModelBindingsRevisionInUseError)
    async def bindings_revision_in_use(
        request: Request,  # noqa: ARG001
        exc: ModelBindingsRevisionInUseError,
    ) -> JSONResponse:
        """A revision is published or pinned by an in-flight Run and cannot be deleted."""
        return error_response(409, str(exc), error_kind=exc.error_kind)

    @app.exception_handler(ApplicationNotFoundError)
    async def not_found(
        request: Request,  # noqa: ARG001
        exc: ApplicationNotFoundError,
    ) -> JSONResponse:
        return error_response(404, str(exc))

    @app.exception_handler(ModelBindingsRejected)
    async def bindings_rejected(
        request: Request,  # noqa: ARG001
        exc: ModelBindingsRejected,
    ) -> JSONResponse:
        """A publication refused at one step: each place that failed is named beside the 422."""
        body = ErrorDetail(detail=str(exc), error_type="validation").model_dump()
        return JSONResponse(
            status_code=422,
            content={**body, "results": [asdict(item) for item in exc.items]},
        )

    @app.exception_handler(ApplicationInputError)
    async def invalid_input(
        request: Request,  # noqa: ARG001
        exc: ApplicationInputError,
    ) -> JSONResponse:
        return error_response(422, str(exc))

    @app.exception_handler(WorkspaceWriteFencedError)
    async def write_fenced(
        request: Request,  # noqa: ARG001
        exc: WorkspaceWriteFencedError,
    ) -> JSONResponse:
        """A promotion fence clears; Retry-After rounds up so an early retry still meets it."""
        retry_after = max(1, math.ceil(exc.retry_after_seconds))
        return error_response(409, str(exc), headers={"Retry-After": str(retry_after)})

    @app.exception_handler(AccessDeniedError)
    async def access_denied(
        request: Request,  # noqa: ARG001
        exc: AccessDeniedError,
    ) -> JSONResponse:
        """An access-control denial; an OS permission failure stays an internal error."""
        return error_response(403, str(exc))

    @app.exception_handler(RunInputError)
    async def answer_input(
        request: Request,  # noqa: ARG001
        exc: RunInputError,
    ) -> JSONResponse:
        """Answer input rejection -> 422 with a stable error kind."""
        return error_response(422, str(exc), error_kind=exc.error_kind)

    @app.exception_handler(InvalidToolConfigurationError)
    async def invalid_tool_configuration(
        request: Request,  # noqa: ARG001
        exc: InvalidToolConfigurationError,
    ) -> JSONResponse:
        """Server tool-composition failure -> 500; the colliding names stay in the log."""
        logger.error("Answer tool composition is invalid", exc_info=exc)
        return error_response(
            500,
            exc.public_message,
            error_type="configuration",
            error_kind=exc.error_kind,
        )

    @app.exception_handler(MemoryWriteRejectedError)
    async def memory_write_rejected(
        request: Request,  # noqa: ARG001
        exc: MemoryWriteRejectedError,
    ) -> JSONResponse:
        return error_response(409, exc.public_message)

    @app.exception_handler(MetadataValidationError)
    async def metadata_validation(
        request: Request,  # noqa: ARG001
        exc: MetadataValidationError,
    ) -> JSONResponse:
        """Metadata is validated below the request model, so it needs its own mapping."""
        return error_response(400, str(exc))

    async def schema_incompatible(
        request: Request,  # noqa: ARG001
        exc: Exception,
    ) -> JSONResponse:
        """An incompatible schema is an operator fault; callers see no schema detail."""
        logger.error("Durable schema is incompatible with this revision", exc_info=exc)
        return error_response(503, "Durable storage is unavailable on this deployment")

    for schema_error in _SCHEMA_ERRORS:
        app.add_exception_handler(schema_error, schema_incompatible)


__all__ = [
    "INVALID_REQUEST_RESPONSES",
    "error_response",
    "error_type_for_status",
    "install_error_handlers",
    "invalid_body",
    "invalid_fields",
    "invalid_request",
]
