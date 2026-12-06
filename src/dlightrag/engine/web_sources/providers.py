# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The hosted Web providers: who builds each, and the one host it calls."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from dlightrag.engine.web_sources import deepseek, exa, tavily
from dlightrag.engine.web_sources.rotation import KeyedWebSourceAdapter


@dataclass(frozen=True, slots=True)
class WebProvider:
    #: Builds the adapter for one API key.
    build: Callable[[str], KeyedWebSourceAdapter]
    #: The host the adapter calls, which no endpoint of a Model Connection may replace.
    host: str


WEB_PROVIDERS: Mapping[str, WebProvider] = {
    "exa": WebProvider(exa.ExaWebSource, exa.API_HOST),
    "tavily": WebProvider(tavily.TavilyWebSource, tavily.API_HOST),
    "deepseek": WebProvider(deepseek.DeepSeekWebSource, deepseek.API_HOST),
}

__all__ = ["WEB_PROVIDERS", "WebProvider"]
