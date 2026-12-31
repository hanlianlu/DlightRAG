# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""System status and health API routes.

``/health`` is liveness only: it answers from in-process state and never touches
PostgreSQL, so an unauthenticated poll loop cannot turn it into database load.
``/ready`` projects the application-owned readiness verdict. Composition injects
the database/corpus probe; this transport imports no storage implementation.
"""

from typing import Annotated, Literal, Protocol, cast

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from dlightrag.application.config.sections import DlightragConfig, ServiceRole
from dlightrag.application.errors import ApplicationClosedError
from dlightrag.application.health import ApplicationHealth, ModelsState

router = APIRouter()


class _StatusModel(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class HealthComponentResponse(_StatusModel):
    status: Literal["healthy", "degraded", "starting", "unknown", "stopped"]
    detail: str | None = None


class AnswerImageCapabilityResponse(_StatusModel):
    status: str
    effective_max_images: int
    configured_ceiling: int
    model: str | None = None


#: The closed shape an operator reads: no Agent environment, or the sandbox runtime the Agent's
#: processes run in, with the secure runtime when one is configured. Produced by the sandbox
#: provider, validated here so the wire contract cannot drift into free text.
type AgentShellConfinementState = Annotated[
    str,
    StringConstraints(pattern=r"^(disabled|opensandbox:(docker|kubernetes)(\+kata)?)$"),
]


class AgentBrowserHealthResponse(_StatusModel):
    """The Agent Browser as configured; it never names the pool's endpoints.

    ``sandbox`` is the configured ``chromium_sandbox``, not a probe of what a host can start.
    ``accounts`` and ``mailbox`` say whether Agent Accounts and an Agent Mailbox are composed,
    not whether the bucket answers, and ``registration`` whether the deployment lets the Agent
    register new accounts, which no owner's own switch can exceed.
    """

    state: Literal["configured", "disabled"]
    endpoints: int = Field(ge=0)
    sandbox: bool
    accounts: bool
    registration: bool
    mailbox: bool


#: Words from a closed set, never free text: ``/health`` is open to anyone who can reach the port,
#: and a seed's reasons can name workspaces and Connections. They go to the log.
type FixedCode = Annotated[str, StringConstraints(pattern=r"^[a-z_]{1,32}$")]


class SeedFailureResponse(_StatusModel):
    """Where the first-start seed was not applied: a section of its document, and the step."""

    where: FixedCode
    step: FixedCode


class ModelsHealthResponse(_StatusModel):
    """Whether the Model Bindings can serve: the head's ``revision`` when ready, the ``failures``
    (at most ten of ``failure_count``) of a first-start seed that was not applied, or what to do
    about a corpus the embedding cannot serve."""

    state: ModelsState
    revision: str | None = None
    detail: str | None = None
    failures: list[SeedFailureResponse] | None = Field(default=None, max_length=10)
    failure_count: int | None = Field(default=None, ge=0)


class HealthResponse(_StatusModel):
    status: Literal["healthy", "degraded"]
    rag_initialized: bool
    service_role: ServiceRole
    agent_shell_confinement: AgentShellConfinementState
    agent_browser: AgentBrowserHealthResponse
    models: ModelsHealthResponse
    crafted_by: str
    maintained_by: str
    components: dict[str, HealthComponentResponse]
    warnings: list[str] | None = None
    answer_image_capability: AnswerImageCapabilityResponse | None = None


class ReadinessResponse(_StatusModel):
    status: Literal["ready", "not_ready"]
    service_role: ServiceRole
    detail: str | None = None


class _StatusApplication(Protocol):
    """Narrow view of the bound Application consumed by liveness/readiness probes."""

    @property
    def config(self) -> DlightragConfig: ...

    @property
    def health(self) -> ApplicationHealth: ...


def _status_application(request: Request) -> _StatusApplication:
    application = getattr(request.app.state, "application", None)
    if application is None:
        raise ApplicationClosedError("Application is not bound to this HTTP transport")
    return cast("_StatusApplication", application)


def _application_health(request: Request) -> ApplicationHealth:
    return _status_application(request).health


def _not_ready(*, service_role: ServiceRole, detail: str) -> JSONResponse:
    payload = ReadinessResponse(
        status="not_ready",
        service_role=service_role,
        detail=detail,
    )
    return JSONResponse(status_code=503, content=payload.model_dump(exclude_none=True))


@router.get("/health", response_model=HealthResponse, response_model_exclude_none=True)
async def health(request: Request) -> dict[str, object]:
    """Report process liveness and the capabilities this build exposes."""
    config = _status_application(request).config
    application_health = _application_health(request)

    warnings = application_health.warnings
    status: dict[str, object] = {
        "status": "degraded" if application_health.is_degraded else "healthy",
        "rag_initialized": application_health.is_ready,
        "service_role": config.deployment.service_role,
        "agent_shell_confinement": application_health.agent_shell_confinement,
        "agent_browser": application_health.agent_browser,
        "models": application_health.models,
        "crafted_by": "hllyu",
        "maintained_by": "HanlianLyu",
        "components": application_health.components,
        "answer_image_capability": application_health.answer_image_capability,
    }
    if warnings:
        status["warnings"] = warnings
    return status


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    response_model_exclude_none=True,
    responses={503: {"model": ReadinessResponse}},
)
async def readiness(request: Request) -> ReadinessResponse | JSONResponse:
    """Return whether this process can accept query traffic."""
    config = _status_application(request).config
    detail = await _application_health(request).readiness_detail()
    if detail is not None:
        return _not_ready(service_role=config.deployment.service_role, detail=detail)

    return ReadinessResponse(status="ready", service_role=config.deployment.service_role)
