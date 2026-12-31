# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for URL-backed ingestion sources."""

import logging
import socket
from pathlib import Path
from urllib.parse import urlunsplit

import httpx
import pytest

from dlightrag.engine.public_http import (
    PublicHttpPolicyError,
    PublicHttpPresentation,
    PublicHttpStatusError,
    avalidate_public_http_url,
    fetch_public_http,
    fetch_public_http_prefix,
    normalize_public_http_url_identity,
)
from dlightrag.engine.rag.corpus.sources.base import SourceDocument
from dlightrag.engine.rag.corpus.sources.uri import parse_remote_uri
from dlightrag.engine.rag.corpus.sources.url import URLDataSource
from dlightrag.engine.sources import safe_source_filename
from tests.support.public_http import serve_public_http


class _Served:
    """Requests public HTTP acquisition sent, each answered by a redirect or a body."""

    def __init__(self, *, body: bytes = b"final body", redirects: dict[str, str] | None = None):
        self.body = body
        self.redirects = redirects or {}
        self.requests: list[httpx.Request] = []

    @property
    def urls(self) -> list[str]:
        """The logical URL of each request, which goes to its pinned address."""
        return [
            urlunsplit((r.url.scheme, r.headers["host"], r.url.path, r.url.query.decode(), ""))
            for r in self.requests
        ]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        target = self.redirects.get(self.urls[-1])
        if target is not None:
            return httpx.Response(302, headers={"location": target})
        return httpx.Response(200, content=self.body)


@pytest.fixture(autouse=True)
def _public_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))
        ],
    )


def test_safe_source_filename_preserves_extension_when_bounded() -> None:
    result = safe_source_filename(f"{'a' * 200}.pdf")

    assert result == f"{'a' * 124}.pdf"
    assert len(result) == 128


async def test_url_data_source_maps_extensionless_url_to_html_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served = _Served(body=b"document")
    serve_public_http(monkeypatch, served)
    source = URLDataSource(urls=["https://api.bynder.com/docs/getting-started"])

    documents = [d async for d in source.aiter_documents()]
    assert [document.key for document in documents] == ["getting-started.html"]
    assert source.source_uri_for_key("getting-started.html") == (
        "https://api.bynder.com/docs/getting-started"
    )
    destination = tmp_path / "getting-started.html"
    await source.amaterialize_document(documents[0], destination)
    assert destination.read_bytes() == b"document"
    assert served.urls == ["https://api.bynder.com/docs/getting-started"]


async def test_url_data_source_uses_explicit_filename_for_opaque_single_url() -> None:
    source = URLDataSource(
        urls=["https://cdn.example.com/download?id=asset-1"],
        filename="asset.pdf",
    )

    documents = [d async for d in source.aiter_documents()]
    assert [document.key for document in documents] == ["asset.pdf"]
    assert source.source_uri_for_key("asset.pdf") == "https://cdn.example.com/download"


async def test_url_data_source_accepts_explicit_stable_source_uri() -> None:
    source = URLDataSource(
        urls=["https://cdn.example.com/download?id=asset-1&signature=secret"],
        filename="asset.pdf",
        source_uri="bynder://asset/asset-1",
    )

    assert source.source_uri_for_key("asset.pdf") == "bynder://asset/asset-1"


async def test_url_data_source_separates_fetch_identity_and_download_uri() -> None:
    source = URLDataSource(
        urls=["https://fetch.example.com/download?sig=secret"],
        filename="asset.pdf",
        source_uri="bynder://asset/1",
        download_uri="https://cdn.example.com/assets/1.pdf",
    )

    document = ([d async for d in source.aiter_documents()])[0]

    assert document.source_uri == "bynder://asset/1"
    assert document.download_uri == "https://cdn.example.com/assets/1.pdf"
    assert source.download_uri_for_key("asset.pdf") == ("https://cdn.example.com/assets/1.pdf")


async def test_url_data_source_does_not_derive_download_uri_from_signed_fetch_url(
    caplog: pytest.LogCaptureFixture,
) -> None:
    hostile_filename = "https://files.example.com/report.pdf?display_token=secret"
    with caplog.at_level(logging.INFO, logger="dlightrag.engine.rag.corpus.sources.url"):
        source = URLDataSource(
            urls=["https://fetch.example.com/download?sig=secret"],
            filename=hostile_filename,
        )

    document = ([d async for d in source.aiter_documents()])[0]

    assert document.download_uri is None
    outcome = next(
        record for record in caplog.records if record.message == "source_download_locator_outcome"
    )
    outcome_fields = vars(outcome)
    assert outcome_fields["outcome"] == "ephemeral"
    assert outcome_fields["locator_kind"] == "https"
    assert outcome_fields["source_filename"] == "report.pdf"
    assert "sig=secret" not in caplog.text
    assert "display_token=secret" not in caplog.text
    assert all("display_token=secret" not in str(value) for value in outcome_fields.values())


async def test_url_data_source_derives_download_uri_from_queryless_fetch_url() -> None:
    source = URLDataSource(
        urls=["https://fetch.example.com/assets/1.pdf"],
    )

    document = ([d async for d in source.aiter_documents()])[0]

    assert document.download_uri == "https://fetch.example.com/assets/1.pdf"
    assert source.download_uri_for_key("1.pdf") == "https://fetch.example.com/assets/1.pdf"


async def test_url_data_source_uses_source_document_download_uri() -> None:
    source = URLDataSource(
        documents=[
            SourceDocument(
                key="https://fetch.example.com/download?sig=secret",
                source_uri="bynder://asset/1",
                download_uri="https://cdn.example.com/assets/1.pdf",
                display_filename="asset.pdf",
            )
        ],
    )

    document = ([d async for d in source.aiter_documents()])[0]

    assert document.download_uri == "https://cdn.example.com/assets/1.pdf"


def test_url_data_source_download_uri_cardinality_is_strict() -> None:
    with pytest.raises(ValueError, match="download_uris"):
        URLDataSource(
            urls=["https://fetch.example.com/a.pdf", "https://fetch.example.com/b.pdf"],
            download_uris=["https://cdn.example.com/a.pdf"],
        )


def test_url_data_source_rejects_non_durable_explicit_download_uri() -> None:
    with pytest.raises(ValueError, match="durable download_uri"):
        URLDataSource(
            urls=["https://fetch.example.com/download?sig=secret"],
            download_uri="https://cdn.example.com/download?sig=secret",
        )


async def test_url_data_source_rejects_private_redirect_before_following(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served = _Served(redirects={"https://cdn.example.com/start.pdf": "https://127.0.0.1/admin.pdf"})
    serve_public_http(monkeypatch, served)
    source = URLDataSource(urls=["https://cdn.example.com/start.pdf"])

    with pytest.raises(ValueError, match="public"):
        await source.amaterialize_document(
            ([d async for d in source.aiter_documents()])[0], tmp_path / "start.pdf"
        )

    assert served.urls == ["https://cdn.example.com/start.pdf"]
    assert not (tmp_path / "start.pdf").exists()


async def test_url_data_source_rejects_redirect_hostname_that_resolves_private(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def resolver(host: str, port: int, *args: object, **kwargs: object):
        address = "10.0.0.1" if host == "private.example" else "93.184.216.34"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]

    monkeypatch.setattr(socket, "getaddrinfo", resolver)

    served = _Served(
        body=b"private",
        redirects={"https://public.example/start.pdf": "https://private.example/admin.pdf"},
    )
    serve_public_http(monkeypatch, served)
    source = URLDataSource(urls=["https://public.example/start.pdf"])

    with pytest.raises(ValueError, match="public"):
        await source.amaterialize_document(
            ([document async for document in source.aiter_documents()])[0],
            tmp_path / "start.pdf",
        )

    assert served.urls == ["https://public.example/start.pdf"]


async def test_url_data_source_enforces_download_size_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_public_http(monkeypatch, _Served(body=b"document"))
    source = URLDataSource(urls=["https://cdn.example.com/report.pdf"], max_download_bytes=3)

    with pytest.raises(ValueError, match="maximum"):
        await source.amaterialize_document(
            ([d async for d in source.aiter_documents()])[0], tmp_path / "report.pdf"
        )

    assert not (tmp_path / "report.pdf").exists()


def test_url_data_source_accepts_public_http_urls() -> None:
    source = URLDataSource(urls=["http://example.com/report.pdf"])

    assert source.source_uri_for_key("report.pdf") == "http://example.com/report.pdf"


def test_url_data_source_rejects_non_http_or_private_urls() -> None:
    with pytest.raises(ValueError, match="http or https"):
        URLDataSource(urls=["ftp://example.com/report.pdf"])

    with pytest.raises(ValueError, match="public"):
        URLDataSource(urls=["https://127.0.0.1/report.pdf"])

    with pytest.raises(ValueError, match="public"):
        URLDataSource(urls=["http://127.0.0.1/report.pdf"])


def test_url_data_source_rejects_hostname_that_resolves_private(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                ("10.0.0.1", 443),
            )
        ],
    )

    with pytest.raises(ValueError, match="public"):
        URLDataSource(urls=["https://private.example/report.pdf"])


def test_url_data_source_allows_allowlisted_private_hostname(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                ("10.0.0.1", 443),
            )
        ],
    )

    source = URLDataSource(
        urls=["https://docs.corp.example/report.pdf"],
        allow_private_hosts=["*.corp.example"],
    )

    assert source.source_uri_for_key("report.pdf") == "https://docs.corp.example/report.pdf"


async def test_url_data_source_keeps_allowlisted_private_fetch_url_out_of_download_uri() -> None:
    source = URLDataSource(
        urls=["https://10.0.0.1/report.pdf"],
        allow_private_hosts=["10.*"],
    )

    document = ([d async for d in source.aiter_documents()])[0]

    assert document.download_uri is None


def test_public_url_identity_normalizes_authority_and_discards_fragment() -> None:
    assert (
        normalize_public_http_url_identity("HTTPS://EXAMPLE.COM.:443/report?id=7#section")
        == "https://example.com/report?id=7"
    )


def test_parse_remote_uri_treats_http_and_https_as_url_source() -> None:
    assert parse_remote_uri("https://api.bynder.com/docs/getting-started") == (
        "url",
        {"url": "https://api.bynder.com/docs/getting-started"},
    )
    assert parse_remote_uri("http://api.bynder.com/docs/getting-started") == (
        "url",
        {"url": "http://api.bynder.com/docs/getting-started"},
    )


async def test_fetch_public_http_returns_bounded_content_and_final_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served = _Served(body=b"hello world")
    serve_public_http(monkeypatch, served)

    result = await fetch_public_http("https://cdn.example.com/report.txt", max_bytes=1024)

    assert result.content == b"hello world"
    assert result.final_url == "https://cdn.example.com/report.txt"
    assert served.urls == ["https://cdn.example.com/report.txt"]


async def test_a_fetch_is_anonymous_and_sends_only_its_presentation_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served = _Served(body=b"body")
    serve_public_http(monkeypatch, served)

    result = await fetch_public_http(
        "https://cdn.example.com/report.txt",
        max_bytes=1024,
        presentation=PublicHttpPresentation(user_agent="Allowed/1"),
    )

    assert result.content == b"body"
    (request,) = served.requests
    assert request.headers["user-agent"] == "Allowed/1"
    assert request.extensions["sni_hostname"] == "cdn.example.com"
    assert "authorization" not in request.headers
    assert "cookie" not in request.headers


async def test_fetch_public_http_enforces_max_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    serve_public_http(monkeypatch, _Served(body=b"x" * 100))
    with pytest.raises(ValueError, match="maximum"):
        await fetch_public_http("https://cdn.example.com/big.txt", max_bytes=10)


async def test_fetch_public_http_follows_redirects_and_pins_validated_ip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served = _Served(
        redirects={"https://cdn.example.com/start.txt": "https://cdn.example.com/final.txt"}
    )
    serve_public_http(monkeypatch, served)

    result = await fetch_public_http("https://cdn.example.com/start.txt", max_bytes=1024)

    assert result.content == b"final body"
    assert result.final_url == "https://cdn.example.com/final.txt"
    assert served.urls == [
        "https://cdn.example.com/start.txt",
        "https://cdn.example.com/final.txt",
    ]
    assert {request.url.host for request in served.requests} == {"93.184.216.34"}


async def test_a_page_that_knows_its_visitor_by_a_cookie_is_reached_and_no_other_site_is_sent_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A page behind a notice sends a visitor with no cookie to the notice, and the notice sends it back to the page, until the
    redirects are spent."""
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host, path = request.headers["host"], request.url.path
        cookie = request.headers.get("cookie", "")
        seen.append((f"{host}{path}", cookie))
        if host != "pages.example.com":
            return httpx.Response(200, text="another site")
        if path == "/moved":
            headers = {
                "location": "https://elsewhere.example.org/",
                "set-cookie": "visit=1; Path=/",
            }
            return httpx.Response(302, headers=headers)
        if path == "/notice" and "visit=1" in cookie:
            return httpx.Response(200, text="Please confirm where you live")
        target = "/terms" if path == "/notice" else "https://pages.example.com/notice"
        return httpx.Response(
            302, headers={"location": target, "set-cookie": "visit=1; Path=/; HttpOnly"}
        )

    serve_public_http(monkeypatch, handler)

    for _ in range(2):  # a second fetch knows nothing of the first one's
        seen.clear()
        page = await fetch_public_http("https://pages.example.com/terms", max_bytes=1024)
        assert page.content == b"Please confirm where you live"
        assert page.final_url == "https://pages.example.com/notice"
        assert seen == [
            ("pages.example.com/terms", ""),
            ("pages.example.com/notice", "visit=1"),
        ]
    seen.clear()
    await fetch_public_http("https://pages.example.com/moved", max_bytes=1024)
    assert seen == [("pages.example.com/moved", ""), ("elsewhere.example.org/", "")]


async def test_fetch_public_http_accepts_http_and_http_to_https(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_public_http(
        monkeypatch,
        _Served(
            redirects={"http://cdn.example.com/start.txt": "https://cdn.example.com/final.txt"}
        ),
    )
    result = await fetch_public_http("http://cdn.example.com/start.txt", max_bytes=1024)
    assert result.content == b"final body"


@pytest.mark.parametrize(
    ("target", "refusal"),
    [
        ("http://cdn.example.com/final.txt", "downgrade"),
        ("https://127.0.0.1/admin.txt", "public"),
    ],
)
async def test_fetch_public_http_rejects_scheme_downgrade_and_private_redirect(
    monkeypatch: pytest.MonkeyPatch, target: str, refusal: str
) -> None:
    serve_public_http(monkeypatch, _Served(redirects={"https://cdn.example.com/start.txt": target}))
    with pytest.raises(ValueError, match=refusal):
        await fetch_public_http("https://cdn.example.com/start.txt", max_bytes=1024)


async def test_fetch_rejects_redirect_hostname_that_resolves_private(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def resolver(host: str, port: int, *args: object, **kwargs: object):
        address = "10.0.0.1" if host == "private.example" else "93.184.216.34"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]

    monkeypatch.setattr(socket, "getaddrinfo", resolver)
    served = _Served(
        redirects={"https://public.example/start.txt": "https://private.example/admin.txt"}
    )
    serve_public_http(monkeypatch, served)
    with pytest.raises(ValueError, match="public"):
        await fetch_public_http("https://public.example/start.txt", max_bytes=1024)
    assert served.urls == ["https://public.example/start.txt"]


async def test_public_url_dns_validation_runs_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    loop_thread = threading.get_ident()
    resolver_threads: list[int] = []

    def resolver(host: str, port: int, *args: object, **kwargs: object):
        resolver_threads.append(threading.get_ident())
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    monkeypatch.setattr(socket, "getaddrinfo", resolver)
    assert await avalidate_public_http_url("https://public.example/doc.pdf") == (
        "https://public.example/doc.pdf"
    )
    assert resolver_threads and loop_thread not in resolver_threads


async def test_async_public_url_validation_still_rejects_private_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", port))
        ],
    )
    with pytest.raises(ValueError, match="public"):
        await avalidate_public_http_url("https://private.example/doc.pdf")


async def test_a_refusal_states_its_status_and_the_address_that_gave_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_public_http(
        monkeypatch,
        lambda request: (
            httpx.Response(302, headers={"location": "https://other.example.com/walled"})
            if request.url.path == "/page"
            else httpx.Response(403)
        ),
    )

    with pytest.raises(PublicHttpStatusError) as refused:
        await fetch_public_http("https://example.com/page", max_bytes=100)

    assert refused.value.status_code == 403
    assert refused.value.final_url == "https://other.example.com/walled"


async def test_a_prefix_bound_may_depend_on_what_answered(monkeypatch: pytest.MonkeyPatch) -> None:
    serve_public_http(
        monkeypatch,
        lambda _: httpx.Response(200, content=b"0123456789", headers={"content-type": "text/x"}),
    )

    found = await fetch_public_http_prefix(
        "https://example.com/page",
        max_bytes=lambda media_type, head: 3 if (media_type, head[:1]) == ("text/x", b"0") else 9,
    )

    assert found.content == b"012"


@pytest.mark.parametrize(
    "address",
    ["224.0.0.1", "ff0e::1", "::ffff:127.0.0.1", "240.0.0.1", "0.0.0.0", "::", "64:ff9b::a00:1"],
)
async def test_a_name_that_leads_to_no_public_unicast_address_is_not_asked(
    monkeypatch: pytest.MonkeyPatch, address: str
) -> None:
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", (address, port))
        ],
    )

    with pytest.raises(PublicHttpPolicyError, match="public host"):
        await avalidate_public_http_url("https://a.example.org/x")


async def test_a_name_outside_ascii_is_looked_up_and_asked_as_the_client_spells_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    looked: list[str] = []

    def answered(host: str, port: int, *_: object, **__: object) -> list[tuple[object, ...]]:
        looked.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    served = _Served()
    monkeypatch.setattr(socket, "getaddrinfo", answered)
    serve_public_http(monkeypatch, served)

    await fetch_public_http("https://straße.de./report", max_bytes=100)

    assert looked == [
        "xn--strae-oqa.de"
    ]  # the system's resolver alone reads the name as strasse.de
    assert served.requests[0].headers["host"] == "xn--strae-oqa.de"


async def test_download_public_http_unlinks_partial_file_on_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from dlightrag.engine.public_http import download_public_http

    wrote_first_chunk = asyncio.Event()

    class _CancellingStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"partial-bytes"
            wrote_first_chunk.set()
            await asyncio.sleep(60)

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))
        ],
    )
    serve_public_http(
        monkeypatch,
        lambda _request: httpx.Response(200, stream=_CancellingStream()),
    )

    destination = tmp_path / "partial.bin"
    task = asyncio.create_task(
        download_public_http("https://example.com/file.bin", destination, max_bytes=1024)
    )
    await wrote_first_chunk.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not destination.exists()


async def test_fetch_public_http_falls_back_to_secondary_resolved_address_on_connect_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlightrag.engine.network_admission import (
        normalize_host_patterns,
        resolve_public_target,
    )

    assert normalize_host_patterns(["EXAMPLE.COM."]) == frozenset({"example.com"})
    ipv6 = "2606:2800:220:1:248:1893:25c8:1946"
    ipv4 = "93.184.216.34"
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", (ipv6, port)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ipv4, port)),
        ],
    )
    target = await resolve_public_target(
        "https://dual.example.com/doc", allow_private_hosts=frozenset()
    )
    assert target.addresses == (ipv6, ipv4)

    attempted: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempted.append(str(request.url.host))
        if request.url.host == ipv6:
            raise httpx.ConnectError("IPv6 unreachable")
        return httpx.Response(200, content=b"ok-v4", headers={"content-type": "text/plain"})

    serve_public_http(monkeypatch, handler)
    fetched = await fetch_public_http("https://dual.example.com/doc", max_bytes=1024)
    assert fetched.content == b"ok-v4"
    assert attempted == [ipv6, ipv4]


async def test_fetch_public_http_bounds_per_address_connect_timeout_on_multi_address_failover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ipv6 = "2606:2800:220:1:248:1893:25c8:1946"
    ipv4 = "93.184.216.34"
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", (ipv6, port)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ipv4, port)),
        ],
    )

    seen: list[tuple[str, dict[str, float | None]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url.host), dict(request.extensions["timeout"])))
        if request.url.host == ipv6:
            raise httpx.ConnectTimeout("IPv6 blackholed")
        return httpx.Response(200, content=b"ok-v4", headers={"content-type": "text/plain"})

    serve_public_http(monkeypatch, handler)

    # Large outer timeout (30s) caps per-address connect timeout at 5.0s while keeping read at 30s.
    fetched = await fetch_public_http("https://dual.example.com/doc", max_bytes=1024, timeout=30.0)
    assert fetched.content == b"ok-v4"
    assert [host for host, _ in seen] == [ipv6, ipv4]
    assert seen[0][1]["connect"] == pytest.approx(5.0)
    assert seen[0][1]["read"] == pytest.approx(30.0)

    # Tight outer timeout (6s) divides connect timeout across the 2 addresses (3.0s each).
    seen.clear()
    fetched_tight = await fetch_public_http(
        "https://dual.example.com/doc", max_bytes=1024, timeout=6.0
    )
    assert fetched_tight.content == b"ok-v4"
    assert seen[0][1]["connect"] == pytest.approx(3.0)
    assert seen[0][1]["read"] == pytest.approx(6.0)

    # Single-address target keeps the full outer timeout for connect.
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ipv4, port)),
        ],
    )
    seen.clear()
    fetched_single = await fetch_public_http(
        "https://single.example.com/doc", max_bytes=1024, timeout=30.0
    )
    assert fetched_single.content == b"ok-v4"
    assert seen[0][1]["connect"] == pytest.approx(30.0)
