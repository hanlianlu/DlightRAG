# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Provider registry with lazy SDK loading."""

import importlib
from collections.abc import Mapping
from typing import Any, cast

from dlightrag.engine.ai.contracts import ApiFamily
from dlightrag.engine.ai.providers.base import CompletionProvider
from dlightrag.engine.ai.settings import ModelSettings

_PROVIDER_CLASSES: dict[str, str] = {
    "openai": "dlightrag.engine.ai.providers.openai_compatible.OpenAICompatibleProvider",
    "anthropic": "dlightrag.engine.ai.providers.anthropic_native.AnthropicProvider",
    "gemini": "dlightrag.engine.ai.providers.gemini_native.GeminiProvider",
}


def _provider_class(provider: str) -> type[CompletionProvider]:
    qualified = _PROVIDER_CLASSES.get(provider)
    if qualified is None:
        available = ", ".join(sorted(_PROVIDER_CLASSES))
        raise ValueError(f"Unknown provider {provider!r}. Available: {available}")
    module_path, class_name = qualified.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return cast(type[CompletionProvider], getattr(module, class_name))


def get_provider(
    provider: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    api_family: ApiFamily = "chat_completion",
    timeout: float = 120.0,
    max_retries: int = 3,
    request_headers: Mapping[str, str] | None = None,
) -> CompletionProvider:
    """Lazy-load and instantiate a provider by string name."""
    if api_family == "response" and provider != "openai":
        raise ValueError("response API family requires the openai provider")
    if api_family == "interactions" and provider != "gemini":
        raise ValueError("interactions API family requires the gemini provider")
    cls = cast(Any, _provider_class(provider))
    return cls(
        api_key=api_key,
        base_url=base_url,
        api_family=api_family,
        timeout=timeout,
        max_retries=max_retries,
        request_headers=request_headers,
    )


def provider_for(settings: ModelSettings) -> CompletionProvider:
    """Build the provider adapter one chat-model endpoint's settings select.

    Every client option the settings carry (credential, request headers, base URL, API
    family, timeout, and the SDK retry budget) is applied here and nowhere else. No client
    follows a redirect, so an endpoint cannot carry the credential headers to another host.
    """
    return get_provider(
        settings.provider,
        api_key=settings.api_key,
        base_url=settings.base_url,
        api_family=settings.api_family,
        timeout=settings.timeout,
        max_retries=settings.max_retries,
        request_headers=settings.request_headers,
    )


__all__ = ["get_provider", "provider_for"]
