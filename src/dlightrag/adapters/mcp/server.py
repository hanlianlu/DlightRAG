# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""MCP server for agent integration (stdio + streamable-http).

Entry point: dlightrag-mcp
External agents manage source-backed knowledge and delegate durable answers and
research. Web and REST serve personal management, operations, and child control.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import Annotated, Any

from mcp import MCPError
from mcp.server import MCPServer
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.settings import AuthSettings
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.types import INVALID_REQUEST, CallToolResult, InputRequiredResult, TextContent
from pydantic import BaseModel, Field, ValidationError
from starlette.middleware.cors import CORSMiddleware
from starlette.types import ASGIApp

import dlightrag
from dlightrag import create_application
from dlightrag.adapters.mcp.auth import DlightRAGTokenVerifier
from dlightrag.adapters.mcp.contracts import (
    ConversationMessage,
    CreateWorkspaceInput,
)
from dlightrag.adapters.mcp.errors import ToolRejection
from dlightrag.adapters.validation_errors import invalid_fields
from dlightrag.application.access.control import (
    AccessAction,
    AccessDeniedError,
)
from dlightrag.application.access.principal import (
    owner_id_from_principal,
)
from dlightrag.application.access.scope import (
    RequestScope,
    current_request_scope,
    request_scope_context,
)
from dlightrag.application.access.workspaces import (
    AccessGate,
    NoQueryableWorkspacesError,
    WorkspaceRecord,
)
from dlightrag.application.answer.client_contracts import (
    MAX_HISTORY_MESSAGES,
    MAX_QUERY_IMAGES,
    AnswerAttachmentLink,
    QueryImage,
)
from dlightrag.application.answer.service.contracts import (
    ActiveRunLimitError,
    DailyTokenLimitError,
)
from dlightrag.application.application import Application, ApplicationClosedError
from dlightrag.application.config.loading import get_config
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.corpus_admin.service import (
    workspace_id_for_name,
    workspace_ids_for_names,
)
from dlightrag.application.errors import (
    ApplicationConflictError,
    ApplicationInputError,
    ApplicationNotFoundError,
    ApplicationUnavailableError,
)
from dlightrag.application.runs import (
    RunView,
)
from dlightrag.application.skills import reader_view
from dlightrag.engine.agent.run.errors import InvalidToolConfigurationError, RunInputError
from dlightrag.engine.agent.skill_protection import ReaderView
from dlightrag.engine.ai.bindings import NoModelConfiguredError

logger = logging.getLogger(__name__)
# Set only while run_stdio() is active so Streamable HTTP always fails closed even if config says stdio.
_STDIO_TRANSPORT: ContextVar[bool] = ContextVar("mcp_stdio_transport", default=False)

QueryImagesParam = Annotated[
    list[QueryImage],
    Field(
        max_length=MAX_QUERY_IMAGES,
        description=f"User-attached image URLs or data URI blocks (max {MAX_QUERY_IMAGES})",
    ),
]
AttachmentsParam = Annotated[
    list[AnswerAttachmentLink],
    Field(
        description=(
            "Answer attachments as HTTPS link descriptors ({url, filename?}). MCP accepts "
            "links only; local paths, raw bytes, and base64 are rejected."
        ),
    ),
]
HistoryParam = Annotated[
    list[ConversationMessage] | None,
    Field(
        max_length=MAX_HISTORY_MESSAGES,
        description=(
            "Prior conversation turns as role/content messages, which the answering agent "
            "reads before the question. Independent requests re-send the turns they want; "
            "the newest turns that fit the model's context are kept, older ones become a "
            "summary, and an accepted run keeps what remains for recovery."
        ),
    ),
]
FederatedRerankParam = Annotated[
    bool,
    Field(
        description=(
            "Apply one cross-workspace rerank pass over the merged federation pool "
            "before selecting the top chunks. Defaults to off; the round-robin "
            "fairness cap is used instead."
        ),
    ),
]
IdempotencyKeyParam = Annotated[
    str | None,
    Field(
        default=None,
        max_length=255,
        description=(
            "Optional replay key scoped to the calling identity. Repeating it with the "
            "same request returns the same run instead of starting a second one; "
            "repeating it with a different request is rejected."
        ),
    ),
]


def owner_id() -> str:
    """Project the current MCP principal into the shared run owner namespace."""
    scope = current_request_scope()
    return owner_id_from_principal(
        auth_mode=scope.auth_mode,
        user_id=scope.user_id,
        issuer=str(scope.claims.get("iss") or "") or None,
    )


def run_descriptor(record: RunView) -> dict[str, Any]:
    """Project one run's lifecycle and continuation lineage."""
    accepted = record.request_input()
    return {
        "run_id": record.run_id,
        "run_kind": record.run_kind,
        "lane": record.lane,
        "status": record.status,
        "cancel_requested": record.cancel_requested,
        "parent_run_id": accepted.get("parent_run_id"),
        "continuation_kind": accepted.get("continuation_kind"),
        "created_at": record.created_at.isoformat(),
    }


# Caller-facing refusals surface verbatim; any other failure, including a bare
# ValueError or an operating system PermissionError, stays behind the generic
# internal-failure text. One list, so a new refusal cannot be surfaced in one
# branch and hidden in the other.
_REJECTIONS: tuple[type[BaseException], ...] = (
    ToolRejection,
    AccessDeniedError,
    ApplicationInputError,
    ApplicationNotFoundError,
    ApplicationConflictError,
    ApplicationUnavailableError,
    NoModelConfiguredError,
)


def parse_args[M: BaseModel](model: type[M], values: object, *, within: str | None = None) -> M:
    """Validate a tool's own arguments, refusing them by field and never by value.

    Only a caller's arguments go through here; a stored record that fails its model
    is a server fault and stays behind the internal-failure text.
    """
    try:
        return model.model_validate(values)
    except ValidationError as exc:
        raise ToolRejection(invalid_fields(exc, within=within)) from None


def _is_argument_validation(exc: BaseException) -> bool:
    """The SDK's own argument check raises ToolError; a crash inside a tool does not."""
    return isinstance(exc, ToolError) and not isinstance(exc, UnexpectedToolError)


class DlightRAGMCPServer(MCPServer):
    """MCPServer with DlightRAG's strict input and text-error contract."""

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        context: Context | None = None,
    ) -> CallToolResult | InputRequiredResult:
        try:
            await self._reject_unknown_arguments(name, arguments or {})
            return await super().call_tool(name, arguments or {}, context=context)
        except MCPError:
            raise
        except Exception as exc:
            # MCPServer wraps tool-body errors as ToolError(...) from the original, so
            # inspect __cause__ as well. Server misconfiguration is a server failure;
            # user-facing validation/authorization messages are surfaced as rejections;
            # unexpected internals hide behind a generic message.
            surfaced = (InvalidToolConfigurationError, *_REJECTIONS)
            inner = exc if isinstance(exc, surfaced) else exc.__cause__
            if isinstance(inner, InvalidToolConfigurationError):
                logger.exception("MCP tool '%s' failed: %s", name, inner)
                text = f"Error [{inner.error_kind}]: {inner.public_message}"
            elif isinstance(inner, ValidationError) and _is_argument_validation(exc):
                logger.warning("MCP tool '%s' rejected its arguments", name)
                text = f"Error: {invalid_fields(inner)}"
            elif isinstance(inner, RunInputError):
                logger.warning("MCP tool '%s' rejected: %s", name, inner)
                text = f"Error [{inner.error_kind}]: {inner.public_message}"
            elif isinstance(inner, (ActiveRunLimitError, DailyTokenLimitError)):
                # The caller's own limit: it names its kind as input rejections do, so an agent
                # can wait for one of its runs to end or its window to clear instead of retrying.
                logger.warning("MCP tool '%s' rejected: %s", name, inner)
                text = f"Error [{inner.error_kind}]: {inner}"
            elif isinstance(inner, _REJECTIONS):
                logger.warning("MCP tool '%s' rejected: %s", name, inner)
                text = f"Error: {inner}"
            else:
                logger.exception("MCP tool '%s' failed", name)
                text = "Error: internal tool failure"
            return CallToolResult(
                content=[TextContent(type="text", text=text)],
                is_error=True,
            )

    async def _reject_unknown_arguments(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> None:
        tool = next((tool for tool in await self.list_tools() if tool.name == name), None)
        if tool is None:
            raise ToolRejection(f"Unknown tool: {name}")
        allowed = set(tool.input_schema.get("properties", {}))
        unknown = sorted(set(arguments) - allowed)
        if unknown:
            raise ToolRejection(f"Unexpected argument(s) for {name}: {', '.join(unknown)}")

    def configure_http_auth(
        self,
        auth: AuthSettings | None,
        token_verifier: DlightRAGTokenVerifier | None,
    ) -> None:
        """Bind or clear Streamable HTTP authentication against the active configuration."""
        self.settings.auth = auth
        self._token_verifier = token_verifier


class DlightRAGRequestScopeMiddleware:
    """Project an MCP OAuth principal into DlightRAG's request scope."""

    async def __call__(
        self,
        ctx: ServerRequestContext[Any, Any],
        call_next: CallNext,
    ) -> HandlerResult:
        config = current_config()
        access_token = get_access_token()
        if access_token is not None:
            scope = RequestScope(
                user_id=access_token.subject or access_token.client_id,
                auth_mode=config.access.auth_mode,
                claims=dict(access_token.claims or {}),
            )
        elif config.access.auth_mode == "none" or _STDIO_TRANSPORT.get():
            scope = current_request_scope()
        else:
            raise MCPError(INVALID_REQUEST, "Authentication required")
        with request_scope_context(scope):
            return await call_next(ctx)


def current_config() -> DlightragConfig:
    return get_config()


_application: Application | None = None


async def ensure_application() -> Application:
    """Return the lifespan-bound Application; never compose a fallback service."""
    if _application is None:
        raise ApplicationClosedError("Application is not bound to this MCP transport")
    return _application


async def _close_application() -> None:
    global _application
    application, _application = _application, None
    if application is not None:
        await application.aclose()


@asynccontextmanager
async def _mcp_lifespan(_: MCPServer[Any]) -> AsyncGenerator[None]:
    global _application
    if _application is not None:
        raise RuntimeError("Application is already bound to this MCP transport")
    _application = await create_application()
    try:
        yield
    finally:
        await _close_application()


def _http_auth(
    config: DlightragConfig,
    *,
    for_http: bool = False,
) -> tuple[AuthSettings | None, DlightRAGTokenVerifier | None]:
    if (not for_http and config.interfaces.mcp.transport != "streamable-http") or (
        config.access.auth_mode == "none"
    ):
        return None, None
    resource = config.interfaces.mcp.resource_server_url
    auth = AuthSettings.model_validate(
        {
            "issuer_url": config.access.jwt_issuer or "http://localhost",
            "resource_server_url": resource,
        }
    )
    return auth, DlightRAGTokenVerifier(config, resource=resource)


_auth, _token_verifier = _http_auth(current_config())
mcp_app = DlightRAGMCPServer(
    "dlightrag",
    version=dlightrag.__version__,
    log_level="INFO",
    warn_on_duplicate_tools=True,
    lifespan=_mcp_lifespan,
    middleware=[DlightRAGRequestScopeMiddleware()],
    auth=_auth,
    token_verifier=_token_verifier,
)


def normalize_workspace_argument(args: CreateWorkspaceInput) -> tuple[str, str]:
    from dlightrag.application.corpus_admin.service import validate_workspace_name

    label = validate_workspace_name(args.workspace)
    display_name = validate_workspace_name(args.display_name or label)
    return workspace_id_for_name(label), display_name


async def enforce_access(
    action: str,
    workspace: str | None = None,
    *,
    application: Application,
) -> None:
    try:
        await access_gate(application).check(action, workspace=workspace)
    except AccessDeniedError as exc:
        raise ToolRejection(str(exc)) from None


def access_gate(application: Application) -> AccessGate:
    return AccessGate(application.access_control, current_request_scope())


async def request_reader(application: Application) -> ReaderView:
    """What the calling principal is shown of a protected Skill's text (ADR 0046)."""
    return await reader_view(
        application.skill_protection, application.access_control, current_request_scope()
    )


async def filter_workspace_records(
    records: list[WorkspaceRecord],
    *,
    application: Application,
) -> list[WorkspaceRecord]:
    return await access_gate(application).filter_workspace_records(
        AccessAction.WORKSPACE_QUERY, records
    )


async def authorized_workspace_names(
    action: str,
    workspaces: list[str],
    *,
    application: Application,
) -> set[str]:
    return await access_gate(application).authorized_workspace_ids(action, workspaces)


async def resolve_authorized_query_workspaces(
    application: Application,
    *,
    workspaces: list[str] | None,
    all_workspaces: bool,
) -> list[str]:
    """Resolve MCP query targets after applying the current request ACL."""
    try:
        return await access_gate(application).resolve_query_workspaces(
            application.corpora,
            default_workspace=application.config.deployment.workspace_id,
            workspaces=workspace_ids_for_names(workspaces) if workspaces is not None else None,
            all_workspaces=all_workspaces,
        )
    except NoQueryableWorkspacesError:
        raise ToolRejection("No workspaces are available for query") from None
    except AccessDeniedError as exc:
        raise ToolRejection(str(exc)) from None


def workspace_id(application: Application, workspace: str | None) -> str:
    """The canonical id for a workspace argument, or the deployment's own."""
    if not workspace:
        return application.config.deployment.workspace_id
    return workspace_id_for_name(workspace)


def _register_tools() -> None:
    from dlightrag.adapters.mcp.tools import register as register_mcp_tools

    register_mcp_tools()


_register_tools()


# ═══════════════════════════════════════════════════════════════════
# Server startup
# ═══════════════════════════════════════════════════════════════════


def create_mcp_http_app() -> ASGIApp:
    """Create the production Streamable HTTP ASGI app."""
    from mcp.server.transport_security import TransportSecuritySettings

    config = current_config()
    auth, verifier = _http_auth(config, for_http=True)
    mcp_app.configure_http_auth(auth, verifier)
    transport_security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(config.interfaces.mcp.allowed_hosts),
        allowed_origins=list(config.interfaces.mcp.allowed_origins),
    )
    http_app: ASGIApp = mcp_app.streamable_http_app(
        streamable_http_path="/mcp",
        json_response=True,
        stateless_http=True,
        transport_security=transport_security,
        host=config.interfaces.mcp.host,
    )
    if not config.access.cors_allow_origins:
        return http_app
    return CORSMiddleware(
        http_app,
        allow_origins=config.access.cors_allow_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "Mcp-Method",
            "Mcp-Name",
            "Mcp-Protocol-Version",
        ],
    )


async def run_stdio() -> None:
    """Run MCP server over stdio transport."""
    token = _STDIO_TRANSPORT.set(True)
    try:
        await mcp_app.run_stdio_async()
    finally:
        _STDIO_TRANSPORT.reset(token)


async def run_streamable_http() -> None:
    """Run the MCP 2.0 Streamable HTTP server."""
    import uvicorn

    config = current_config()
    uvicorn_config = uvicorn.Config(
        create_mcp_http_app(),
        host=config.interfaces.mcp.host,
        port=config.interfaces.mcp.port,
        log_level="info",
    )
    await uvicorn.Server(uvicorn_config).serve()


def run() -> None:
    """Run the configured MCP transport."""
    config = current_config()
    logging.basicConfig(
        level=getattr(logging, config.observability.log_level.upper(), logging.INFO)
    )

    if config.interfaces.mcp.transport == "streamable-http":
        logger.info(
            "Starting MCP server (streamable-http) on %s:%d",
            config.interfaces.mcp.host,
            config.interfaces.mcp.port,
        )
        asyncio.run(run_streamable_http())
    else:
        logger.info("Starting MCP server (stdio)")
        asyncio.run(run_stdio())


__all__ = ["create_mcp_http_app", "mcp_app", "run"]
