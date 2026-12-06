# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""How a Model Connection is used: the wire a call goes over.

A Connection says where and with which key; a use names the wire, so one Connection serves many
uses (ADR 0127, Decision 1). A use is what a test call is made for, and these are the fields
that decide what the call is.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from dlightrag.engine.ai.contracts import ApiFamily, ChatProvider
from dlightrag.engine.ai.settings import EmbeddingProvider, RerankStrategy

#: A model name is a short identifier; an assignment in the Model Bindings is judged by the same bound.
MAX_MODEL_CHARS = 256


class _Use(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class ChatUse(_Use):
    kind: Literal["chat"] = "chat"
    provider: ChatProvider
    model: str = Field(min_length=1, max_length=MAX_MODEL_CHARS)
    #: ``None`` is the provider's own wire.
    api_family: ApiFamily | None = None
    structured_output: Literal["auto", "json_schema", "json_object"] = "auto"


class EmbeddingUse(_Use):
    kind: Literal["embedding"] = "embedding"
    provider: EmbeddingProvider
    model: str = Field(min_length=1, max_length=MAX_MODEL_CHARS)
    dim: int = Field(ge=1)


class RerankUse(_Use):
    kind: Literal["rerank"] = "rerank"
    strategy: RerankStrategy
    model: str = Field(min_length=1, max_length=MAX_MODEL_CHARS)

    @field_validator("strategy")
    @classmethod
    def _http_strategy(cls, strategy: RerankStrategy) -> RerankStrategy:
        if strategy == "chat_llm_reranker":
            raise ValueError("a chat-model reranker is a chat use: name the chat wire")
        return strategy


class WebUse(_Use):
    kind: Literal["web"] = "web"
    adapter: Literal["exa", "tavily", "deepseek"]


type ConnectionUse = Annotated[
    ChatUse | EmbeddingUse | RerankUse | WebUse, Field(discriminator="kind")
]


__all__ = [
    "MAX_MODEL_CHARS",
    "ChatUse",
    "ConnectionUse",
    "EmbeddingUse",
    "RerankUse",
    "WebUse",
]
