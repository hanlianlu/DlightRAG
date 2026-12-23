# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""FastAPI app factory for DlightRAG REST server.

Entry point: dlightrag-api
Endpoint logic lives in the ``rest.routes`` and ``browser.routes`` packages; this
module handles app lifecycle, middleware, exception handlers, and router mounting.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from dlightrag import create_application
from dlightrag.adapters.http.errors import INVALID_REQUEST_RESPONSES, install_error_handlers
from dlightrag.adapters.http.rest.middleware import (
    RequestBodyLimitMiddleware,
    RequestIdMiddleware,
    install_request_id_log_record_factory,
)
from dlightrag.adapters.http.rest.models import ANSWER_REQUEST_PART_MAX_BYTES
from dlightrag.adapters.http.rest.routes import router
from dlightrag.application.answer.client_contracts import MAX_QUERY_IMAGES

if TYPE_CHECKING:
    from dlightrag.application.config.sections import DlightragConfig

logger = logging.getLogger(__name__)

# Room for the query, workspace list and identifiers that travel beside the images.
_JSON_BODY_OVERHEAD_BYTES = 64 * 1024
# Multipart framing: boundaries, part headers, and the small text fields beside files.
_MULTIPART_FRAMING_BYTES = 64 * 1024
# Ingest and Web workspace uploads additionally carry a per-request metadata envelope.
_MULTIPART_ENVELOPE_BYTES = 2 * 1024 * 1024 + _MULTIPART_FRAMING_BYTES


def _request_body_limits(cfg: DlightragConfig) -> tuple[int, dict[str, int]]:
    """Derive the receive-layer caps once, before any body is parsed.

    These are transport ceilings that keep an oversized or chunked body out of
    memory and temporary storage. They deliberately sit above each route's
    semantic limits — attachment count, per-item bytes, total bytes, pixels —
    which stay in the routes because only the route knows what the parts mean.
    """
    # Base64 inflates an image by 4/3.
    encoded_image_bytes = ((cfg.answer.generation.image_max_bytes + 2) // 3) * 4
    answer_multipart_max = (
        cfg.answer.generation.max_total_attachment_bytes
        + ANSWER_REQUEST_PART_MAX_BYTES
        + _MULTIPART_FRAMING_BYTES
    )
    return (
        max(
            _JSON_BODY_OVERHEAD_BYTES + MAX_QUERY_IMAGES * encoded_image_bytes,
            ANSWER_REQUEST_PART_MAX_BYTES,
        ),
        {
            "/answer": answer_multipart_max,
            "/web/api/answer": answer_multipart_max,
            "/runs/corpus/ingest/upload": cfg.corpus.ingestion.max_upload_bytes
            + _MULTIPART_ENVELOPE_BYTES,
            "/runs/corpus/replace/upload": cfg.corpus.ingestion.max_upload_bytes
            + _MULTIPART_ENVELOPE_BYTES,
            "/runs/corpus/ingest/uploads": cfg.max_upload_batch_bytes + _MULTIPART_ENVELOPE_BYTES,
            "/runs/corpus/replace/uploads": cfg.max_upload_batch_bytes + _MULTIPART_ENVELOPE_BYTES,
            "/web/api/files/upload": cfg.max_upload_batch_bytes + _MULTIPART_ENVELOPE_BYTES,
        },
    )


# ═══════════════════════════════════════════════════════════════════
# Lifespan
# ═══════════════════════════════════════════════════════════════════


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    try:
        application = await create_application(config=_app.state.config, web_enabled=True)
    except Exception:
        logger.exception("Failed to initialize DlightRAG application")
        raise
    _app.state.application = application
    try:
        yield
    finally:
        await application.aclose()


# ═══════════════════════════════════════════════════════════════════
# Factory
# ═══════════════════════════════════════════════════════════════════


def create_app() -> FastAPI:
    """Create the REST API with the bundled browser app mounted beside it."""
    from dlightrag.adapters.http.browser.auth import WebAuthMiddleware
    from dlightrag.adapters.http.browser.routes import router as web_router
    from dlightrag.adapters.http.browser.static_files import STATIC_DIR, WebStaticFiles
    from dlightrag.application.config.loading import get_config

    cfg = get_config()

    application = FastAPI(
        title="dlightrag",
        description="DlightRAG - an agent that runs long, reads deep, and remembers",
        version=__import__("dlightrag").__version__,
        lifespan=lifespan,
        responses=INVALID_REQUEST_RESPONSES,
    )
    application.state.config = cfg

    # Install the body limiter before response middleware so its 413 replies still
    # receive CORS and request-ID headers.
    max_body_bytes, multipart_path_max_bytes = _request_body_limits(cfg)
    application.add_middleware(
        RequestBodyLimitMiddleware,
        max_bytes=max_body_bytes,
        multipart_path_max_bytes=multipart_path_max_bytes,
    )

    # -- Response compression (Starlette's default exclusions already bypass SSE and binary media) --
    application.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)

    # -- Request ID middleware --
    application.add_middleware(RequestIdMiddleware)

    # -- CORS middleware, only for origins the deployment names --
    # Browsers refuse '*' with credentials, so credentials need explicit origins.
    if cfg.access.cors_allow_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.access.cors_allow_origins,
            allow_credentials=cfg.access.cors_allow_origins != ("*",),
            allow_methods=["*"],
            allow_headers=["*"],
        )

    install_error_handlers(application)

    # -- Well-known documents, before any session middleware --
    from dlightrag.adapters.http.well_known import router as well_known_router

    application.include_router(well_known_router)

    # -- API routes --
    application.include_router(router)

    # -- Web frontend --
    application.add_middleware(WebAuthMiddleware, config_getter=lambda cfg=cfg: cfg)
    application.include_router(web_router)
    if STATIC_DIR.exists():
        application.mount(
            "/static",
            WebStaticFiles(directory=str(STATIC_DIR)),
            name="static",
        )

    return application


def get_app() -> FastAPI:
    """ASGI factory entry point (e.g. uvicorn dlightrag.adapters.http.server:get_app --factory)."""
    return create_app()


def main() -> None:
    """Entry point for dlightrag-api."""
    import argparse

    import uvicorn

    from dlightrag.application.config.loading import get_config, load_config, set_config

    parser = argparse.ArgumentParser(
        description="dlightrag REST API server",
        suggest_on_error=True,
    )
    parser.add_argument("--env-file", help="Path to .env configuration file")
    args = parser.parse_args()

    if args.env_file:
        config = load_config(args.env_file)
        set_config(config)
    else:
        config = get_config()
    install_request_id_log_record_factory()
    logging.basicConfig(
        level=getattr(logging, config.observability.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s",
    )

    uvicorn.run(
        "dlightrag.adapters.http.server:get_app",
        host=config.interfaces.api.host,
        port=config.interfaces.api.port,
        log_level=config.observability.log_level,
        factory=True,
    )


__all__ = ["create_app", "get_app", "main"]
