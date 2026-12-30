# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The live check of a Model Connection: one real call, through the production adapter.

A Connection is trusted once a call made with its key, over the wire a use names, answers. The
call goes through the same adapters Runs use (the completion model, the embedding model, the
rerank providers, the Web sources), under the process's shared model scheduler and a bound of
its own. Its result is the time, the outcome, the latency and the class of the failure, never a
response: nothing the provider said is kept.
"""

import asyncio
import time
from collections.abc import Callable
from datetime import UTC, datetime
from urllib.parse import urlsplit

from pydantic import BaseModel, SecretStr, ValidationError

from dlightrag.application.errors import ApplicationInputError, validation_reasons
from dlightrag.application.model_connections.models import LastCheck
from dlightrag.application.model_connections.secret import ConnectionSecret
from dlightrag.application.model_connections.uses import (
    ChatUse,
    ConnectionUse,
    EmbeddingUse,
    RerankUse,
    WebUse,
)
from dlightrag.engine.ai.completion import CompletionModel
from dlightrag.engine.ai.embedding import create_embedding_model
from dlightrag.engine.ai.providers.base import provider_status_code
from dlightrag.engine.ai.providers.embed_providers import get_embed_provider
from dlightrag.engine.ai.providers.rerank_providers import RERANK_PROVIDERS
from dlightrag.engine.ai.rerank import create_rerank_model
from dlightrag.engine.ai.scheduler import ModelScheduler
from dlightrag.engine.ai.settings import EmbeddingSettings, ModelSettings, RerankSettings
from dlightrag.engine.ai.structured import StructuredOutput
from dlightrag.engine.ai.telemetry import NOOP_TELEMETRY
from dlightrag.engine.dependencies import is_transient_request_failure
from dlightrag.engine.web_sources.contracts import (
    WebSearchRequest,
    WebSourceUnavailable,
)
from dlightrag.engine.web_sources.providers import WEB_PROVIDERS

#: How long one check may take, whatever the wire: a key that cannot be tried in this long is not
#: one an administrator waits on.
CHECK_TIMEOUT_SECONDS = 30.0
#: A reply a model gives within a 16-token cap, so a check is cheap whatever it is pointed at.
_CHAT_MAX_TOKENS = 16

#: One check is one request: no wire retries, so a 429 is a 429 and a key is asked once.
_NO_RETRIES = 0
_STATUS_CLASSES = {
    401: "unauthorized",
    402: "payment_required",
    403: "forbidden",
    404: "not_found",
    408: "timeout",
    429: "rate_limited",
}


class _CheckReply(BaseModel):
    ok: bool


def error_class(exc: BaseException) -> str:
    """Name what failed in a short, fixed vocabulary that carries nothing the provider said."""
    if isinstance(exc, WebSourceUnavailable):
        return exc.reason
    if isinstance(exc, TimeoutError):
        return "timeout"
    if (status := provider_status_code(exc)) is not None:
        return _STATUS_CLASSES.get(status) or ("server_error" if status >= 500 else "rejected")
    if is_transient_request_failure(exc):
        return "unreachable"
    if isinstance(exc, ValueError):
        # A reply that is not what the wire promises: a vector of another dimension, say.
        return "invalid_response"
    return "error"


def _chat_settings(use: ChatUse, base_url: str | None, secret: ConnectionSecret) -> ModelSettings:
    options: dict[str, object] = {
        "provider": use.provider,
        "model": use.model,
        "api_key": secret.keys[0].get_secret_value(),
        "base_url": base_url,
        "structured_output": use.structured_output,
        "request_headers": {
            name: value.get_secret_value() for name, value in secret.headers.items()
        },
        "max_retries": _NO_RETRIES,
    }
    if use.api_family is not None:
        # An omitted wire is the provider's own, which Gemini's settings fill in themselves.
        options["api_family"] = use.api_family
    return ModelSettings.model_validate(options)


def _embedding_settings(
    use: EmbeddingUse, base_url: str | None, secret: ConnectionSecret
) -> EmbeddingSettings:
    return EmbeddingSettings(
        provider=use.provider,
        model=use.model,
        api_key=secret.keys[0].get_secret_value(),
        base_url=base_url,
        dim=use.dim,
    )


def _rerank_settings(
    use: RerankUse, base_url: str | None, secret: ConnectionSecret
) -> RerankSettings:
    return RerankSettings(
        strategy=use.strategy,
        model=use.model,
        api_key=secret.keys[0].get_secret_value(),
        base_url=base_url,
    )


class ConnectionChecker:
    """Make the one real call that shows a Connection works for a use."""

    def __init__(
        self,
        *,
        scheduler: ModelScheduler,
        timeout: float = CHECK_TIMEOUT_SECONDS,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._scheduler = scheduler
        self._timeout = timeout
        self._clock = clock

    def validate(
        self, use: ConnectionUse, *, base_url: str | None, secret: ConnectionSecret
    ) -> None:
        """Refuse a use this Connection cannot serve, before any call is made.

        What is refused here is the pairing of the Connection with the use (a host the adapter
        does not call, a pool a wire cannot rotate over, headers it cannot send, an option the
        wire does not have), never what the provider thinks of the key.
        """
        if (problem := self._problem(use, base_url, secret)) is not None:
            raise ApplicationInputError(problem)

    def _problem(
        self, use: ConnectionUse, base_url: str | None, secret: ConnectionSecret
    ) -> str | None:
        if isinstance(use, WebUse):
            host = WEB_PROVIDERS[use.adapter].host
            if base_url is not None and urlsplit(base_url).netloc.lower() != host:
                return (
                    f"The {use.adapter} adapter calls {host}: its Connection has no other endpoint"
                )
        elif len(secret.keys) != 1:
            return "A chat, embedding or rerank use takes a Connection with exactly one key"
        if secret.headers and not isinstance(use, ChatUse):
            return "This use cannot send a Connection's request headers"
        try:
            match use:
                case ChatUse():
                    _chat_settings(use, base_url, secret)
                case EmbeddingUse():
                    provider = get_embed_provider(use.provider)
                    if not (base_url or provider.default_base_url):
                        return "This embedding wire needs a Connection with an endpoint"
                    provider.capabilities(use.model).output_dimension.request_value(
                        use.dim, model=use.model
                    )
                case RerankUse():
                    if RERANK_PROVIDERS[use.strategy].requires_base_url and base_url is None:
                        return "This rerank wire needs a Connection with an endpoint"
                case WebUse():
                    pass
        except ValidationError as exc:
            return f"This use is not valid: {validation_reasons(exc, located=False)}"
        except ValueError as exc:
            return f"This use is not valid: {exc}"
        return None

    async def run(
        self, use: ConnectionUse, *, base_url: str | None, secret: ConnectionSecret
    ) -> LastCheck:
        """Call through the production adapter once; how it went, whatever the provider said.

        The pairing must have passed ``validate``: it is the caller's to ask, once, before it
        saves or sends anything.
        """
        started = time.monotonic()
        failure: str | None = None
        try:
            async with asyncio.timeout(self._timeout):
                await self._call(use, base_url, secret)
        except Exception as exc:  # noqa: BLE001 - the failure's class is the check's result
            failure = error_class(exc)
        return LastCheck(
            at=self._clock(),
            outcome="ok" if failure is None else "failed",
            latency_ms=round((time.monotonic() - started) * 1000),
            error_class=failure,
        )

    async def _call(
        self, use: ConnectionUse, base_url: str | None, secret: ConnectionSecret
    ) -> None:
        match use:
            case ChatUse():
                await self._chat(use, _chat_settings(use, base_url, secret))
            case EmbeddingUse():
                await self._embedding(use, _embedding_settings(use, base_url, secret))
            case RerankUse():
                await self._rerank(_rerank_settings(use, base_url, secret))
            case WebUse():
                await self._web(use, secret)

    async def _chat(self, use: ChatUse, settings: ModelSettings) -> None:
        # The key goes to the endpoint the Connection names, and nowhere an answer from it sends.
        model = CompletionModel(settings, scheduler=self._scheduler, telemetry=NOOP_TELEMETRY)
        # The role's own transport is part of what is tried: ``auto`` states none.
        structured = (
            None
            if use.structured_output == "auto"
            else StructuredOutput(name="connection_check", schema=_CheckReply)
        )
        request = {} if structured is None else {"structured_output": structured}
        try:
            await model(
                [{"role": "user", "content": 'Reply with {"ok": true}.'}],
                max_tokens=_CHAT_MAX_TOKENS,
                **request,
            )
        finally:
            await model.aclose()

    async def _embedding(self, use: EmbeddingUse, settings: EmbeddingSettings) -> None:
        model = create_embedding_model(
            settings,
            scheduler=self._scheduler,
            telemetry=NOOP_TELEMETRY,
            max_retries=_NO_RETRIES,
        )
        try:
            vector = await model.embed_text("connection check")
        finally:
            await model.aclose()
        if len(vector) != use.dim:
            raise ValueError("the embedding is not of the dimension asked for")

    async def _rerank(self, settings: RerankSettings) -> None:
        model = create_rerank_model(settings, scheduler=self._scheduler, telemetry=NOOP_TELEMETRY)
        try:
            scores = await model.score(
                "connection check", [("a check", None), ("another check", None)], top_n=2
            )
        finally:
            await model.aclose()
        if len(scores) != 2:
            raise ValueError("the reranker did not score both documents")

    async def _web(self, use: WebUse, secret: ConnectionSecret) -> None:
        build = WEB_PROVIDERS[use.adapter].build

        async def ask(key: SecretStr) -> None:
            source = build(key.get_secret_value())
            try:
                await source.search(
                    WebSearchRequest("connection check", max_results=1, effort="fast")
                )
            finally:
                await source.aclose()

        # Every key of the pool is one rotation will use, so every one has to answer, all at
        # once under the one bound, and the first of them in the pool's order to fail names it.
        outcomes = await asyncio.gather(*(ask(key) for key in secret.keys), return_exceptions=True)
        for outcome in outcomes:
            if isinstance(outcome, Exception):
                raise outcome


__all__ = ["CHECK_TIMEOUT_SECONDS", "ConnectionChecker", "error_class"]
