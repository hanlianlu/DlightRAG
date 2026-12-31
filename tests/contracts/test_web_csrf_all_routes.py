# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Every state-changing /web route rejects cross-origin and missing-CSRF browser mutations in auth_mode="none".

A hand-maintained prefix allowlist silently drifts whenever a new browser route is added, and
OpenAPI omits ``include_in_schema=False`` routes. This contract recursively walks the real
``web_router`` tree, verifies every mounted route lives under ``/web``, and exercises every
mutating route against foreign Origin, null Origin, and double-submit cookie mismatch.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from dlightrag.adapters.http.browser.auth import (
    _PUBLIC_WEB_PATHS,
    WEB_CSRF_COOKIE,
    WebAuthMiddleware,
)
from dlightrag.adapters.http.browser.routes import router as web_router
from dlightrag.application.config.sections import DlightragConfig

_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_PATH_PARAM = re.compile(r"\{[^}]+\}")


def _browser_app_no_auth() -> FastAPI:
    cfg = DlightragConfig(  # pyright: ignore[reportCallIssue, reportArgumentType]
        access={"auth_mode": "none"},
    )
    app = FastAPI()
    app.add_middleware(WebAuthMiddleware, config_getter=lambda: cfg)
    app.include_router(web_router)
    return app


def _iter_router_routes(
    routes: Iterable[Any], *, prefix: str = ""
) -> Iterator[tuple[str, frozenset[str]]]:
    """Walk router trees recursively, including _IncludedRouter and include_in_schema=False routes."""
    for route in routes:
        original_router = getattr(route, "original_router", None)
        if original_router is not None:
            include_context = getattr(route, "include_context", None)
            inc_prefix = getattr(include_context, "prefix", "") or ""
            yield from _iter_router_routes(original_router.routes, prefix=prefix + inc_prefix)
            continue
        sub_routes = getattr(route, "routes", None)
        if sub_routes is not None:
            sub_prefix = getattr(route, "path", "") or ""
            yield from _iter_router_routes(sub_routes, prefix=prefix + sub_prefix)
            continue
        path = prefix + (getattr(route, "path", "") or "")
        raw_methods = getattr(route, "methods", None) or ()
        methods = frozenset(method.upper() for method in raw_methods)
        yield path, methods


def test_every_mutating_web_route_rejects_csrf_and_cross_origin_in_no_auth_mode() -> None:
    app = _browser_app_no_auth()
    all_routes = list(_iter_router_routes(web_router.routes))
    assert all_routes, "web_router yielded no routes"

    non_web = [path for path, _methods in all_routes if not path.startswith("/web")]
    assert not non_web, f"Routes mounted on web_router outside /web: {non_web}"

    targets = sorted(
        {
            (method, _PATH_PARAM.sub("test-id", path), path)
            for path, methods in all_routes
            for method in methods
            if method in _MUTATING_METHODS
        }
    )
    assert len(targets) >= 20, f"expected >=20 mutating /web routes, found only {len(targets)}"

    client = TestClient(app, raise_server_exceptions=False)
    failures: list[str] = []

    def _check_rejected(label: str, method: str, path: str, headers: dict[str, str]) -> None:
        response = client.request(method, path, headers=headers)
        body = (
            response.json()
            if response.headers.get("content-type", "").startswith("application/json")
            else {}
        )
        if response.status_code != 403 or body.get("error_kind") != "cross_origin_rejected":
            failures.append(
                f"[{label}] {method} {path} -> HTTP {response.status_code} ({body!r}); "
                "expected 403 cross_origin_rejected"
            )

    for method, concrete_path, raw_path in targets:
        _check_rejected(
            "foreign-origin",
            method,
            concrete_path,
            {"Origin": "https://evil.example.com"},
        )
        _check_rejected(
            "null-origin",
            method,
            concrete_path,
            {"Origin": "null"},
        )
        if raw_path not in _PUBLIC_WEB_PATHS:
            _check_rejected(
                "missing-csrf-header",
                method,
                concrete_path,
                {"Cookie": f"{WEB_CSRF_COOKIE}=tok"},
            )

    assert not failures, (
        "Mutating /web routes accepted a CSRF or cross-origin request:\n  " + "\n  ".join(failures)
    )
