# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a check puts on the wire, through the production adapters against a loopback server.

A Connection's request headers are credentials: they travel as HTTP headers and never in the body
a provider's SDK builds from the options it is given. One check is one request, and it is sent
nowhere an answer from the endpoint redirects it.
"""

import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from pydantic import SecretStr

from dlightrag.application.model_connections.checks import ConnectionChecker
from dlightrag.application.model_connections.secret import ConnectionSecret
from dlightrag.application.model_connections.uses import (
    ChatUse,
    ConnectionUse,
    EmbeddingUse,
    RerankUse,
)
from dlightrag.engine.ai.scheduler import ModelScheduler

GATEWAY_SECRET = "gateway-secret-value"


@dataclass
class Received:
    path: str
    headers: dict[str, str]
    body: str


@dataclass
class Loopback:
    port: int
    requests: list[Received] = field(default_factory=list)
    status: int = 429
    redirect_to: str | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


@pytest.fixture
def loopback() -> Iterator[Loopback]:
    received: list[Received] = []
    state = Loopback(port=0, requests=received)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("content-length", 0))).decode()
            headers = {name.lower(): value for name, value in self.headers.items()}
            received.append(Received(self.path, headers, body))
            self.send_response(307 if state.redirect_to else state.status)
            if state.redirect_to:
                self.send_header("location", f"{state.url}{state.redirect_to}")
            self.send_header("content-type", "application/json")
            payload = b'{"error": {"message": "refused"}}'
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *arguments: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    state.port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield state
    server.shutdown()
    server.server_close()


def secret(**headers: str) -> ConnectionSecret:
    return ConnectionSecret(
        keys=(SecretStr("sk-test-0123456789"),),
        headers={name: SecretStr(value) for name, value in headers.items()},
    )


def checker() -> ConnectionChecker:
    return ConnectionChecker(scheduler=ModelScheduler(max_concurrency=2), timeout=10)


CHAT_WIRES = [
    pytest.param(ChatUse(provider="openai", model="m"), "/v1", "/v1/chat/completions", id="chat"),
    pytest.param(
        ChatUse(provider="openai", model="m", api_family="response"),
        "/v1",
        "/v1/responses",
        id="response",
    ),
    pytest.param(ChatUse(provider="anthropic", model="m"), "", "/v1/messages", id="anthropic"),
]


@pytest.mark.parametrize(("use", "base", "path"), CHAT_WIRES)
async def test_a_connections_headers_travel_as_http_headers_and_never_in_the_body(
    loopback: Loopback, use: ConnectionUse, base: str, path: str
) -> None:
    result = await checker().run(
        use, base_url=f"{loopback.url}{base}", secret=secret(**{"X-Gateway-Key": GATEWAY_SECRET})
    )

    (request,) = loopback.requests
    assert request.path == path
    assert request.headers["x-gateway-key"] == GATEWAY_SECRET
    assert GATEWAY_SECRET not in request.body
    assert "extra_headers" not in json.loads(request.body)
    assert (result.outcome, result.error_class) == ("failed", "rate_limited")


@pytest.mark.parametrize(
    ("use", "base"),
    [
        pytest.param(ChatUse(provider="openai", model="m"), "/v1", id="chat"),
        pytest.param(ChatUse(provider="anthropic", model="m"), "", id="anthropic"),
        pytest.param(
            EmbeddingUse(provider="openai_compatible", model="m", dim=8), "/v1", id="embedding"
        ),
        pytest.param(RerankUse(strategy="local_reranker", model="m"), "/rerank", id="rerank"),
    ],
)
async def test_a_check_is_one_request_and_is_sent_nowhere_an_answer_redirects_it(
    loopback: Loopback, use: ConnectionUse, base: str
) -> None:
    loopback.redirect_to = "/elsewhere"

    result = await checker().run(use, base_url=f"{loopback.url}{base}", secret=secret())

    (request,) = loopback.requests
    assert request.path != "/elsewhere"
    assert result.outcome == "failed"


@pytest.mark.parametrize(
    ("use", "base"),
    [
        pytest.param(ChatUse(provider="openai", model="m"), "/v1", id="chat"),
        pytest.param(ChatUse(provider="anthropic", model="m"), "", id="anthropic"),
        pytest.param(
            EmbeddingUse(provider="openai_compatible", model="m", dim=8), "/v1", id="embedding"
        ),
    ],
)
async def test_a_rate_limited_check_is_asked_once_and_says_so(
    loopback: Loopback, use: ConnectionUse, base: str
) -> None:
    result = await checker().run(use, base_url=f"{loopback.url}{base}", secret=secret())

    assert len(loopback.requests) == 1
    assert (result.outcome, result.error_class) == ("failed", "rate_limited")
