# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The hosts of the vendors whose own endpoint changes what a request may carry."""

from urllib.parse import urlsplit

OPENAI_HOST = "api.openai.com"
OPENROUTER_HOST = "openrouter.ai"
DEEPSEEK_HOST = "api.deepseek.com"


def _host(base_url: str | None) -> str:
    return (urlsplit(base_url or "").hostname or "").casefold()


def is_official_openai_base_url(base_url: str | None) -> bool:
    """Return whether ``base_url`` targets OpenAI's own API endpoint.

    No base URL is the SDK's default, which is OpenAI's. Optional OpenAI-specific stateless
    optimizations (``prompt_cache_key``, ``prompt_cache_retention``, and
    ``include=["reasoning.encrypted_content"]``) are enabled only on OpenAI's own host so
    third-party OpenAI-compatible gateways never receive fields they reject.
    """
    return base_url is None or not base_url.strip() or _host(base_url) == OPENAI_HOST


def is_openrouter_base_url(base_url: str | None) -> bool:
    """Return whether ``base_url`` targets OpenRouter's API gateway."""
    return _host(base_url) == OPENROUTER_HOST


def is_deepseek_base_url(base_url: str | None) -> bool:
    """Return whether ``base_url`` targets DeepSeek's own API endpoint."""
    return _host(base_url) == DEEPSEEK_HOST


__all__ = [
    "DEEPSEEK_HOST",
    "OPENAI_HOST",
    "OPENROUTER_HOST",
    "is_deepseek_base_url",
    "is_official_openai_base_url",
    "is_openrouter_base_url",
]
