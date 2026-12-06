# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The live check: one real call through the production adapter, and nothing the provider said."""

import asyncio
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from dlightrag.application.errors import ApplicationInputError
from dlightrag.application.model_connections.checks import ConnectionChecker, error_class
from dlightrag.application.model_connections.secret import ConnectionSecret
from dlightrag.application.model_connections.uses import (
    ChatUse,
    ConnectionUse,
    EmbeddingUse,
    RerankUse,
    WebUse,
)
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.web_sources.contracts import WebSourceUnavailable
from dlightrag.engine.web_sources.providers import WEB_PROVIDERS
from tests.support.model_connections import ProviderCalls, fake_providers

KEY = "sk-test-0123456789"
NOW = datetime(2026, 12, 4, tzinfo=UTC)


def keys(*values: str, **headers: str) -> ConnectionSecret:
    return ConnectionSecret(
        keys=tuple(SecretStr(value) for value in values or (KEY,)),
        headers={name: SecretStr(value) for name, value in headers.items()},
    )


def checker(timeout: float = 5.0) -> ConnectionChecker:
    return ConnectionChecker(
        scheduler=ModelScheduler(max_concurrency=2), timeout=timeout, clock=lambda: NOW
    )


@pytest.fixture
def providers(monkeypatch: pytest.MonkeyPatch) -> ProviderCalls:
    return fake_providers(monkeypatch)


class Status(Exception):
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__("provider said something with a body")


async def test_a_chat_check_is_one_short_call_with_the_connections_key_and_endpoint(
    providers: ProviderCalls,
) -> None:
    use = ChatUse(provider="openai", model="gpt-test", api_family="response")

    result = await checker().run(
        use, base_url="https://gateway.example.com/v1", secret=keys(**{"X-Gateway": "g-1"})
    )

    assert (result.outcome, result.error_class, result.at) == ("ok", None, NOW)
    ((settings, request),) = providers.chat
    assert (settings.provider, settings.model, settings.api_family) == (
        "openai",
        "gpt-test",
        "response",
    )
    assert (settings.api_key, settings.base_url) == (KEY, "https://gateway.example.com/v1")
    assert settings.request_headers == {"X-Gateway": "g-1"} and not settings.model_kwargs
    assert settings.max_retries == 0
    assert request == {"max_tokens": 16}


@pytest.mark.parametrize(
    ("mode", "sent"), [("auto", False), ("json_object", True), ("json_schema", True)]
)
async def test_a_chat_check_tries_the_structured_output_mode_a_role_states(
    providers: ProviderCalls, mode: str, sent: bool
) -> None:
    use = ChatUse.model_validate({"provider": "openai", "model": "m", "structured_output": mode})

    await checker().run(use, base_url=None, secret=keys())

    ((settings, request),) = providers.chat
    assert settings.structured_output == mode
    assert ("structured_output" in request) is sent


async def test_an_embedding_must_come_back_with_exactly_the_dimension_asked_for(
    providers: ProviderCalls,
) -> None:
    use = EmbeddingUse(provider="voyage", model="voyage-3", dim=1024)

    assert (await checker().run(use, base_url=None, secret=keys())).outcome == "ok"
    providers.embedding_size = 512
    wrong = await checker().run(use, base_url=None, secret=keys())

    assert (wrong.outcome, wrong.error_class) == ("failed", "invalid_response")
    assert [settings.dim for settings in providers.embeddings] == [1024, 1024]


async def test_a_reranker_must_score_both_documents(providers: ProviderCalls) -> None:
    use = RerankUse(strategy="voyage_reranker", model="rerank-3-lite")

    assert (await checker().run(use, base_url=None, secret=keys())).outcome == "ok"
    providers.rerank_scores = 1
    short = await checker().run(use, base_url=None, secret=keys())

    assert (short.outcome, short.error_class) == ("failed", "invalid_response")


async def test_a_web_check_asks_every_key_of_the_pool_at_once_under_the_one_bound(
    providers: ProviderCalls,
) -> None:
    pool = keys("key-one-0001", "key-two-0002", "key-three-0003")
    # Each call waits for the other two: a check that asked one key at a time would time out.
    providers.web_gate = asyncio.Barrier(3)

    result = await checker(timeout=2).run(WebUse(adapter="tavily"), base_url=None, secret=pool)

    assert result.outcome == "ok"
    assert sorted(key for _, key in providers.web) == [
        "key-one-0001",
        "key-three-0003",
        "key-two-0002",
    ]


async def test_a_pool_fails_its_check_with_the_class_of_the_first_key_that_fails(
    providers: ProviderCalls,
) -> None:
    providers.fail_with = WebSourceUnavailable("tavily", "search", "payment_required", status=402)

    failed = await checker().run(
        WebUse(adapter="tavily"), base_url=None, secret=keys("key-one-0001", "key-two-0002")
    )

    assert (failed.outcome, failed.error_class) == ("failed", "payment_required")


@pytest.mark.parametrize("adapter", ["exa", "tavily", "deepseek"])
def test_a_web_adapter_that_calls_a_fixed_host_takes_a_connection_with_no_other_endpoint(
    providers: ProviderCalls, adapter: str
) -> None:
    host = WEB_PROVIDERS[adapter].host
    use = WebUse.model_validate({"adapter": adapter})

    checker().validate(use, base_url=None, secret=keys())
    checker().validate(use, base_url=f"https://{host}", secret=keys())
    for elsewhere in ("https://gateway.example.com", f"https://{host}:8443", f"https://x.{host}"):
        with pytest.raises(ApplicationInputError, match=host):
            checker().validate(use, base_url=elsewhere, secret=keys())


@pytest.mark.parametrize(
    ("use", "secret", "reason"),
    [
        (
            ChatUse(provider="openai", model="m"),
            keys("one-key-0001", "two-key-0002"),
            "exactly one key",
        ),
        (
            EmbeddingUse(provider="voyage", model="m", dim=8),
            keys("one-key-0001", "two-key-0002"),
            "exactly one key",
        ),
        (
            EmbeddingUse(provider="voyage", model="m", dim=8),
            keys(**{"X-Gateway": "g"}),
            "request headers",
        ),
        (
            RerankUse(strategy="voyage_reranker", model="m"),
            keys(**{"X-Gateway": "g"}),
            "request headers",
        ),
        (ChatUse(provider="gemini", model="m"), keys(**{"X-Gateway": "g"}), "request headers"),
        (WebUse(adapter="exa"), keys(**{"X-Gateway": "g"}), "request headers"),
        (ChatUse(provider="openai", model="m", api_family="interactions"), keys(), "interactions"),
        (RerankUse(strategy="local_reranker", model="m"), keys(), "endpoint"),
    ],
)
def test_a_use_a_connection_cannot_serve_is_refused_in_the_words_of_its_validator(
    use: ConnectionUse, secret: ConnectionSecret, reason: str
) -> None:
    with pytest.raises(ApplicationInputError, match=reason) as refused:
        checker().validate(use, base_url=None, secret=secret)

    assert "Value error" not in str(refused.value)


def test_a_chat_model_reranker_is_a_chat_use_not_a_rerank_one() -> None:
    with pytest.raises(ValueError, match="chat use"):
        RerankUse(strategy="chat_llm_reranker", model="m")


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (Status(401), "unauthorized"),
        (Status(402), "payment_required"),
        (Status(403), "forbidden"),
        (Status(404), "not_found"),
        (Status(429), "rate_limited"),
        (Status(400), "rejected"),
        (Status(503), "server_error"),
        (TimeoutError("read timed out"), "timeout"),
        (httpx.ConnectError("connection refused to 10.0.0.1"), "unreachable"),
        (ValueError("a vector of another size"), "invalid_response"),
        (RuntimeError("anything else"), "error"),
        (WebSourceUnavailable("exa", "search", "rate_limited", status=429), "rate_limited"),
    ],
)
async def test_a_failure_is_named_by_class_and_nothing_the_provider_said_is_kept(
    providers: ProviderCalls, failure: Exception, expected: str
) -> None:
    providers.fail_with = failure

    result = await checker().run(
        ChatUse(provider="openai", model="m"), base_url=None, secret=keys()
    )

    assert (result.outcome, result.error_class) == ("failed", expected)
    assert error_class(failure) == expected
    assert str(failure) not in result.model_dump_json()


async def test_a_call_that_does_not_answer_in_time_fails_as_a_timeout(
    monkeypatch: pytest.MonkeyPatch, providers: ProviderCalls
) -> None:
    from dlightrag.application.model_connections import checks

    class Hanging:
        def __init__(self, *_: Any, **__: Any) -> None: ...

        async def __call__(self, *_: Any, **__: Any) -> None:
            await asyncio.sleep(30)

        async def aclose(self) -> None: ...

    monkeypatch.setattr(checks, "CompletionModel", Hanging)

    result = await checker(timeout=0.05).run(
        ChatUse(provider="openai", model="m"), base_url=None, secret=keys()
    )

    assert (result.outcome, result.error_class) == ("failed", "timeout")
