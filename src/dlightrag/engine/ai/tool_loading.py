# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Which models can be given a tool's definition after the history, when it is wanted (ADR 0137)."""

from dlightrag.engine.ai.settings import ModelSettings
from dlightrag.engine.ai.vendor_hosts import is_deepseek_base_url

#: A model is added after it was run through ``scripts/run_tool_choice_eval.py``: that the endpoint
#: takes the items does not say the model still picks its tools as well.
_COMPARED_MODELS = frozenset({"deepseek-flash"})


def can_load_tools(settings: ModelSettings) -> bool:
    """Whether a Run on this model may list seldom-used tools by name and load them when wanted."""
    return (
        settings.api_family == "response"
        and is_deepseek_base_url(settings.base_url)
        and settings.model in _COMPARED_MODELS
    )


__all__ = ["can_load_tools"]
