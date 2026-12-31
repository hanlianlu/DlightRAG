# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Safe anonymous GET acquisition for public HTTP(S) resources.

The module is deliberately product-neutral. It validates every redirect hop,
forbids HTTPS-to-HTTP downgrade, bounds response bytes, and pins each connection
to an IP address returned by the validated DNS lookup. Connecting to that
validated address, rather than resolving the hostname again inside the
transport, closes the DNS rebinding/TOCTOU gap.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from dlightrag.engine.network_admission import (
    PublicHttpPolicyError,
    ResolvedTarget,
    avalidate_public_http_url,
    normalize_host_patterns,
    normalize_public_http_url_identity,
    public_network_admission,
    redirect_target,
    resolve_public_target,
    url_scheme,
    validate_agent_public_url,
    validate_public_http_url,
    validate_public_web_url,
)

_MAX_REDIRECTS = 5
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


@dataclass(frozen=True, slots=True)
class PublicHttpPresentation:
    """Bounded representation preferences allowed on an Agent URL read."""

    user_agent: str | None = None
    accept: str | None = None
    accept_language: str | None = None

    def __post_init__(self) -> None:
        for name, value, limit in (
            ("user_agent", self.user_agent, 256),
            ("accept", self.accept, 512),
            ("accept_language", self.accept_language, 256),
        ):
            if value is None:
                continue
            if not value.strip() or len(value) > limit or "\r" in value or "\n" in value:
                raise ValueError(f"invalid public HTTP {name}")

    def headers(self) -> dict[str, str]:
        values = {
            "user-agent": self.user_agent,
            "accept": self.accept,
            "accept-language": self.accept_language,
        }
        return {name: value for name, value in values.items() if value is not None}


@dataclass(frozen=True, slots=True)
class PublicHttpDefaults:
    """Headers a read carries unless its caller's own presentation names them.

    ``base`` goes to every hop. ``by_domain`` goes only to a hop whose host is that domain or one
    of its subdomains, and each hop is judged by the host it lands on, so a header scoped to a
    domain never follows a redirect off it. Names are lower case, as in ``PublicHttpPresentation``.
    """

    base: Mapping[str, str] = field(default_factory=dict[str, str])
    by_domain: Mapping[str, Mapping[str, str]] = field(default_factory=dict[str, Mapping[str, str]])

    def for_host(self, host: str) -> dict[str, str]:
        headers = dict(self.base)
        for domain, scoped in self.by_domain.items():
            if host == domain or host.endswith(f".{domain}"):
                headers.update(scoped)
        return headers


@dataclass(frozen=True, slots=True)
class PublicHttpFetch:
    """One complete bounded response and its canonical final URL."""

    content: bytes
    final_url: str
    media_type: str | None
    status_code: int


@dataclass(frozen=True, slots=True)
class PublicHttpPrefix:
    """At most the requested prefix, never a promise of a complete document."""

    content: bytes
    final_url: str
    media_type: str | None
    status_code: int


class PublicHttpStatusError(httpx.HTTPStatusError):
    """An answer that is not a success: its status, and the address that gave it after redirects.

    ``request.url`` is the pinned IP address the request went to; ``final_url`` is the site's own.
    """

    def __init__(self, error: httpx.HTTPStatusError, *, final_url: str) -> None:
        super().__init__(str(error), request=error.request, response=error.response)
        self.status_code = int(error.response.status_code)
        self.final_url = final_url


@dataclass(frozen=True, slots=True)
class PublicHttpDownload:
    """Metadata for one complete bounded response streamed to disk."""

    final_url: str
    media_type: str | None
    status_code: int
    size_bytes: int


async def fetch_public_http(
    url: str,
    *,
    max_bytes: int,
    timeout: float = 120.0,
    presentation: PublicHttpPresentation | None = None,
    defaults: PublicHttpDefaults | None = None,
    allow_private_hosts: Sequence[str] = (),
    agent_url: bool = False,
) -> PublicHttpFetch:
    """Fetch one public HTTP(S) URL under redirect, SSRF, and byte bounds."""
    limit = max(1, int(max_bytes))

    async def consume(response: Any) -> tuple[bytes, int]:
        chunks: list[bytes] = []
        written = 0
        async for chunk in response.aiter_bytes():
            if not chunk:
                continue
            written += len(chunk)
            if written > limit:
                raise ValueError(f"url fetch exceeds maximum size of {limit} bytes")
            chunks.append(chunk)
        return b"".join(chunks), written

    async with public_network_admission(), asyncio.timeout(timeout):
        (content, _), target, response = await _follow_and_consume(
            url,
            timeout=timeout,
            presentation=presentation or PublicHttpPresentation(),
            defaults=defaults or PublicHttpDefaults(),
            allow_private_hosts=normalize_host_patterns(allow_private_hosts),
            agent_url=agent_url,
            consume=consume,
        )
    return PublicHttpFetch(
        content=content,
        final_url=normalize_public_http_url_identity(target.url),
        media_type=_media_type(response),
        status_code=int(response.status_code),
    )


async def fetch_public_http_prefix(
    url: str,
    *,
    max_bytes: int | Callable[[str | None, bytes], int],
    timeout: float = 120.0,
    presentation: PublicHttpPresentation | None = None,
    agent_url: bool = False,
) -> PublicHttpPrefix:
    """Read a bounded prefix and close the stream without draining the body.

    Metadata readers do not need a complete page: a large body must not discard
    declarations already within the prefix. Complete-document consumers still
    use ``fetch_public_http`` and retain its oversize rejection. Both entries use
    the same redirect validation, public DNS pinning and anonymous transport.

    A reader whose bound depends on what answered gives ``max_bytes`` as a function
    of the declared media type and the first bytes of the body.
    """
    bound: Callable[[str | None, bytes], int]
    if callable(max_bytes):
        bound, chunk_size = max_bytes, 65_536
    else:
        fixed = int(max_bytes)

        def _fixed_bound(_media_type: str | None, _head: bytes) -> int:
            return fixed

        bound, chunk_size = _fixed_bound, min(max(1, fixed), 65_536)

    async def consume(response: Any) -> bytes:
        chunks: list[bytes] = []
        remaining: int | None = None
        async for chunk in response.aiter_bytes(chunk_size=chunk_size):
            if not chunk:
                continue
            if remaining is None:
                remaining = max(1, int(bound(_media_type(response), chunk)))
            piece = chunk[:remaining]
            chunks.append(piece)
            remaining -= len(piece)
            if not remaining:
                break
        return b"".join(chunks)

    async with public_network_admission(), asyncio.timeout(timeout):
        content, target, response = await _follow_and_consume(
            url,
            timeout=timeout,
            presentation=presentation or PublicHttpPresentation(),
            allow_private_hosts=frozenset(),
            agent_url=agent_url,
            consume=consume,
        )
    return PublicHttpPrefix(
        content=content,
        final_url=normalize_public_http_url_identity(target.url),
        media_type=_media_type(response),
        status_code=int(response.status_code),
    )


async def download_public_http(
    url: str,
    destination: Path,
    *,
    max_bytes: int,
    timeout: float = 120.0,
    allow_private_hosts: Sequence[str] = (),
) -> PublicHttpDownload:
    """Stream one public HTTP(S) response to *destination* under the same policy."""
    limit = max(1, int(max_bytes))

    async def consume(response: Any) -> tuple[None, int]:
        written = 0
        with destination.open("wb") as out:
            async for chunk in response.aiter_bytes():
                if not chunk:
                    continue
                written += len(chunk)
                if written > limit:
                    raise ValueError(f"url ingest exceeds maximum size of {limit} bytes")
                out.write(chunk)
        return None, written

    try:
        async with public_network_admission(), asyncio.timeout(timeout):
            (_, size), target, response = await _follow_and_consume(
                url,
                timeout=timeout,
                presentation=PublicHttpPresentation(),
                allow_private_hosts=normalize_host_patterns(allow_private_hosts),
                agent_url=False,
                consume=consume,
            )
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    return PublicHttpDownload(
        final_url=normalize_public_http_url_identity(target.url),
        media_type=_media_type(response),
        status_code=int(response.status_code),
        size_bytes=size,
    )


async def _follow_and_consume[T](
    url: str,
    *,
    timeout: float,
    presentation: PublicHttpPresentation,
    allow_private_hosts: frozenset[str],
    agent_url: bool,
    consume: Callable[[Any], Awaitable[T]],
    defaults: PublicHttpDefaults = PublicHttpDefaults(),
) -> tuple[T, ResolvedTarget, Any]:
    current_url = url
    cookies = _FetchCookies()
    for _ in range(_MAX_REDIRECTS + 1):
        if agent_url:
            validate_agent_public_url(current_url)
        target = await resolve_public_target(
            current_url,
            allow_private_hosts=allow_private_hosts,
        )
        headers = {
            **defaults.for_host(target.host),
            **presentation.headers(),
            **cookies.for_url(target.url),
        }
        async with _pinned_stream(target, timeout=timeout, headers=headers) as response:
            if response.status_code in _REDIRECT_STATUSES:
                cookies.take(target.url, response)
                current_url = redirect_target(
                    target.url,
                    response,
                    current_scheme=url_scheme(target.url),
                )
                continue
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as error:
                raise PublicHttpStatusError(
                    error, final_url=normalize_public_http_url_identity(target.url)
                ) from error
            value = await consume(response)
            return value, target, response
    raise PublicHttpPolicyError("url fetch exceeded maximum redirects")


class _FetchCookies:
    """What a site sets while one fetch follows its redirects: sent back as a browser would, by the cookie's own domain and
    path, and forgotten with the fetch. A page that shows a notice first and knows its visitor by a cookie else sends the
    fetch round in a circle until its redirects are spent."""

    def __init__(self) -> None:
        self._held = httpx.Cookies()

    def for_url(self, url: str) -> dict[str, str]:
        "The cookie header of a request to ``url``, or nothing."
        request = httpx.Request("GET", url)
        self._held.set_cookie_header(request)
        return {name: value for name, value in request.headers.items() if name == "cookie"}

    def take(self, url: str, response: Any) -> None:
        "Keep what ``response``, the answer to a request for ``url``, sets."
        # the request itself went to a pinned address: a cookie belongs to the site that was asked
        self._held.extract_cookies(
            httpx.Response(
                response.status_code,
                headers=[
                    ("set-cookie", value)
                    for value in httpx.Headers(response.headers).get_list("set-cookie")
                ],
                request=httpx.Request("GET", url),
            )
        )


def _pinned_request_params(
    target: ResolvedTarget,
    address: str,
    *,
    timeout: httpx.Timeout,
    headers: Mapping[str, str],
) -> tuple[str, dict[str, str], dict[str, Any]]:
    parts = urlsplit(target.url)
    explicit_port = parts.port is not None
    address_host = f"[{address}]" if ":" in address else address
    netloc = f"{address_host}:{target.port}" if explicit_port else address_host
    pinned_url = urlunsplit((parts.scheme, netloc, parts.path, parts.query, ""))
    default_port = 80 if parts.scheme.lower() == "http" else 443
    original_host = f"[{target.host}]" if ":" in target.host else target.host
    authority = f"{original_host}:{target.port}" if target.port != default_port else original_host
    request_headers = {
        "host": authority,
        # Prevent a pooled IP-origin connection from crossing logical hostnames.
        "connection": "close",
        **headers,
    }
    extensions: dict[str, Any] = {
        "timeout": timeout.as_dict(),
    }
    if parts.scheme.lower() == "https":
        extensions["sni_hostname"] = target.host
    return pinned_url, request_headers, extensions


def _pinned_stream(
    target: ResolvedTarget,
    *,
    timeout: float,
    headers: Mapping[str, str],
) -> _OwnedStream:
    """Open one request against validated addresses with original Host/TLS SNI.

    Tries each resolved address in order on connection failure (e.g. IPv6
    unreachable before IPv4). Each attempt builds its own anonymous client: no
    auth, environment proxies or pooled connection can follow it across hosts,
    and no cookie but what ``_FetchCookies`` sends back to the site that set it.
    """
    return _OwnedStream(target, timeout=timeout, headers=headers)


class _OwnedStream:
    def __init__(
        self,
        target: ResolvedTarget,
        *,
        timeout: float,
        headers: Mapping[str, str],
    ) -> None:
        self._target = target
        self._timeout = timeout
        self._headers = headers
        self._client: httpx.AsyncClient | None = None
        self._stream: Any = None

    async def __aenter__(self) -> Any:
        last_error: httpx.ConnectError | httpx.ConnectTimeout | None = None
        address_count = len(self._target.addresses)
        # Bound per-address connect timeout when multiple addresses are available so a blackholed
        # first address (e.g. IPv6) fails over to the next address within the outer request budget.
        attempt_timeout = (
            httpx.Timeout(self._timeout, connect=min(self._timeout / address_count, 5.0))
            if address_count > 1
            else httpx.Timeout(self._timeout)
        )
        for index, address in enumerate(self._target.addresses):
            pinned_url, request_headers, extensions = _pinned_request_params(
                self._target,
                address,
                timeout=attempt_timeout,
                headers=self._headers,
            )
            client = httpx.AsyncClient(
                follow_redirects=False,
                timeout=attempt_timeout,
                trust_env=False,
            )
            stream = client.stream(
                "GET", pinned_url, headers=request_headers, extensions=extensions
            )
            try:
                response = await stream.__aenter__()
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                await client.aclose()
                last_error = exc
                if index + 1 < len(self._target.addresses):
                    continue
                raise
            except BaseException:
                await client.aclose()
                raise
            self._client = client
            self._stream = stream
            return response
        if last_error is not None:
            raise last_error
        raise PublicHttpPolicyError("url fetch requires a resolvable host")

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._stream is not None:
                await self._stream.__aexit__(exc_type, exc, tb)
        finally:
            if self._client is not None:
                await self._client.aclose()


def _media_type(response: Any) -> str | None:
    value = str((getattr(response, "headers", {}) or {}).get("content-type") or "").strip()
    return value or None


__all__ = [
    "PublicHttpDefaults",
    "PublicHttpDownload",
    "PublicHttpFetch",
    "PublicHttpPresentation",
    "PublicHttpPrefix",
    "PublicHttpPolicyError",
    "PublicHttpStatusError",
    "avalidate_public_http_url",
    "download_public_http",
    "fetch_public_http",
    "fetch_public_http_prefix",
    "normalize_public_http_url_identity",
    "public_network_admission",
    "validate_agent_public_url",
    "validate_public_http_url",
    "validate_public_web_url",
]
