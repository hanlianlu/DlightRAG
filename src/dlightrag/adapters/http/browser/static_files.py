"""Static file serving and cache policy for the Vite-owned Web UI."""

from pathlib import Path

from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.responses import Response
from starlette.staticfiles import StaticFiles

from dlightrag.adapters.http.browser.etag import etag_matches
from dlightrag.adapters.http.browser.pygments_css import pygments_css

STATIC_DIR = Path(__file__).parent / "static"
APP_DIR = STATIC_DIR / "app"


class WebStaticFiles(StaticFiles):
    """Cache hashed Vite assets forever and keep mutable support files fresh."""

    async def get_response(self, path: str, scope) -> Response:  # type: ignore[override]
        # The Web's documents are served only by the /web routes, which authenticate them.
        if path.lower().endswith(".html"):
            raise HTTPException(status_code=404)
        if path == "pygments.css":
            body, etag = pygments_css()
            headers = {"ETag": etag, "Cache-Control": "no-cache", "Vary": "Accept-Encoding"}
            if etag_matches(Headers(scope=scope).getlist("if-none-match"), etag):
                return Response(status_code=304, headers=headers)
            return Response(body, media_type="text/css", headers=headers)
        response = await super().get_response(path, scope)
        if response.status_code >= 400:
            return response
        if path.startswith("app/assets/"):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
            return response
        # Vendored third-party assets are large and versioned with the package;
        # their default ETag/Last-Modified validators allow cheap 304 responses.
        if path.startswith("vendor/"):
            return response
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        return response


__all__ = ["APP_DIR", "STATIC_DIR", "WebStaticFiles"]
