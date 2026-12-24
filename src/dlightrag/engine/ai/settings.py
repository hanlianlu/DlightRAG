# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Canonical immutable settings consumed by AI model factories."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

from dlightrag.engine.ai.contracts import ApiFamily, ChatProvider, InputModality
from dlightrag.engine.ai.reasoning import (
    ReasoningLevel,
    conflicting_reasoning_keys,
)
from dlightrag.engine.endpoint_policy import EndpointPolicy

type ModelRole = Literal["extract", "keyword", "query", "vlm"]
MODEL_ROLE_NAMES: tuple[ModelRole, ...] = ("extract", "keyword", "query", "vlm")
# A selector includes the default endpoint, without making it a corpus role override.
type ChatModelSelector = ModelRole | Literal["default"]
CHAT_MODEL_SELECTORS: tuple[ChatModelSelector, ...] = (*MODEL_ROLE_NAMES, "default")
type EmbeddingProvider = Literal[
    "azure_cohere",
    "cohere",
    "gemini",
    "jina",
    "openai",
    "openai_compatible",
    "voyage",
]
type RerankStrategy = Literal[
    "chat_llm_reranker",
    "jina_reranker",
    "aliyun_reranker",
    "local_reranker",
    "voyage_reranker",
    "cohere_reranker",
    "azure_cohere",
]


def freeze_settings_value(value: Any) -> Any:
    """Recursively freeze collection-valued settings."""
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): freeze_settings_value(item) for key, item in value.items()}
        )
    if isinstance(value, list | tuple):
        return tuple(freeze_settings_value(item) for item in value)
    if isinstance(value, set | frozenset):
        return frozenset(freeze_settings_value(item) for item in value)
    return value


def thaw_settings_value(value: Any) -> Any:
    """Return ordinary provider/serializer-safe containers."""
    if isinstance(value, Mapping):
        return {str(key): thaw_settings_value(item) for key, item in value.items()}
    if isinstance(value, tuple | frozenset):
        return [thaw_settings_value(item) for item in value]
    return value


def reject_url_credentials(value: str, field: str) -> str:
    """Return a service URL, refusing one whose authority carries userinfo.

    A URL is logged, and some are returned or published (the model catalogue lists
    ``base_url``; OAuth metadata carries the callback), so a ``user:password@``
    written into one travels with it. Every service takes its credential from its
    own secret setting instead. The error names the field and never the value.
    """
    try:
        authority = urlsplit(value).netloc
    except ValueError:
        raise ValueError(f"{field} must be a valid URL") from None
    if "@" in authority:
        raise ValueError(f"{field} must not include credentials (user:password@)")
    return value


def _credential_free_url(value: str, info: ValidationInfo) -> str:
    return reject_url_credentials(value, info.field_name or "URL")


#: A configured service URL: any URL setting DlightRAG calls, verifies against, or
#: publishes. It never carries credentials (see ``reject_url_credentials``).
ServiceUrl = Annotated[str, AfterValidator(_credential_free_url)]


def _canonical_provider(value: Any) -> Any:
    return value.strip().lower() if isinstance(value, str) else value


#: The providers whose API takes no sampling parameter, each with that API's name.
_APIS_WITHOUT_SAMPLING: Mapping[str, str] = {"anthropic": "Messages", "gemini": "Interactions"}


def _refuse_temperature(provider: str, temperature: float | None) -> None:
    """A configured sampling parameter is an error where the provider's API has none."""
    api = _APIS_WITHOUT_SAMPLING.get(provider)
    if api is not None and temperature is not None:
        raise ValueError(
            f"temperature is not supported for {provider}: the {api} API accepts no "
            "sampling parameters, so leave temperature unset (null)"
        )


class FrozenSettings(BaseModel):
    """Strict, frozen base for all canonical settings."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, arbitrary_types_allowed=True, hide_input_in_errors=True
    )


class ModelSettings(FrozenSettings):
    """One chat-model endpoint and its provider options."""

    provider: ChatProvider = "openai"
    model: str
    api_key: str | None = Field(default=None, repr=False)
    base_url: ServiceUrl | None = None
    #: The Model Connection these settings call through, when they came from one: the account a
    #: call is billed to, which a step records. A name, never a credential (ADR 0127).
    connection_id: str | None = None
    api_family: ApiFamily = "chat_completion"
    structured_output: Literal["auto", "json_schema", "json_object"] = "auto"
    temperature: float | None = Field(default=None, ge=0)
    timeout: float = Field(default=240.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    reasoning: ReasoningLevel | None = None
    agentic_reasoning: ReasoningLevel | None = None
    #: Credential-bearing HTTP headers a gateway needs, sent as real request headers on every
    #: call. Never ``model_kwargs``, which the wires send in the request body.
    request_headers: Mapping[str, str] = Field(default_factory=dict, repr=False)
    # Provider options may carry credentials of their own, never request headers (above).
    model_kwargs: Mapping[str, Any] = Field(default_factory=dict, repr=False)
    agentic_model_kwargs: Mapping[str, Any] = Field(default_factory=dict, repr=False)

    @model_validator(mode="before")
    @classmethod
    def _gemini_wire(cls, value: Any) -> Any:
        """Gemini has one wire, the Interactions API, so its API family is never a choice."""
        if (
            isinstance(value, Mapping)
            and "api_family" not in value
            and _canonical_provider(value.get("provider")) == "gemini"
        ):
            return {**value, "api_family": "interactions"}
        return value

    @field_validator("provider", mode="before")
    @classmethod
    def _fold_provider(cls, value: Any) -> Any:
        return _canonical_provider(value)

    @field_validator("request_headers", "model_kwargs", "agentic_model_kwargs", mode="after")
    @classmethod
    def _freeze_mapping(cls, value: Mapping[str, Any]) -> Mapping[str, Any]:
        return freeze_settings_value(value)

    @model_validator(mode="after")
    def _validate_model_options(self) -> Self:
        if self.api_family == "response" and self.provider != "openai":
            raise ValueError("response API family requires the openai provider")
        if self.provider == "gemini" and self.api_family != "interactions":
            raise ValueError("gemini always uses the interactions API family; omit api_family")
        if self.api_family == "interactions" and self.provider != "gemini":
            raise ValueError("interactions API family requires the gemini provider")
        _refuse_temperature(self.provider, self.temperature)
        if self.provider == "gemini" and self.request_headers:
            raise ValueError("gemini cannot send request headers")
        if self.provider == "anthropic" and self.structured_output == "json_object":
            raise ValueError("Anthropic native structured output requires json_schema")
        if self.reasoning is not None:
            conflicts = conflicting_reasoning_keys(self.model_kwargs)
            if conflicts:
                raise ValueError(
                    "reasoning conflicts with model_kwargs fields: " + ", ".join(conflicts)
                )
        if self.effective_agentic_reasoning is not None and self.raw_agentic_reasoning_keys:
            raise ValueError(
                "agentic_reasoning conflicts with agentic model kwargs fields: "
                + ", ".join(self.raw_agentic_reasoning_keys)
            )
        return self

    @property
    def raw_agentic_reasoning_keys(self) -> tuple[str, ...]:
        """Reasoning controls this role's raw kwargs own, if any.

        A typed level and raw provider fields are mutually exclusive here, so one fact
        answers both the configuration check above and what a caller may choose: a role
        that owns its reasoning this way has no typed level to re-level.
        """
        return conflicting_reasoning_keys({**self.model_kwargs, **self.agentic_model_kwargs})

    @property
    def effective_agentic_reasoning(self) -> ReasoningLevel | None:
        """Inherit ordinary reasoning only when the agentic field was omitted."""
        if "agentic_reasoning" in self.model_fields_set:
            return self.agentic_reasoning
        return self.reasoning

    @field_serializer("request_headers", "model_kwargs", "agentic_model_kwargs")
    def _serialize_mappings(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return thaw_settings_value(value)

    def model_kwargs_copy(self) -> dict[str, Any]:
        return thaw_settings_value(self.model_kwargs)

    def agentic_model_kwargs_copy(self) -> dict[str, Any]:
        return {
            **self.model_kwargs_copy(),
            **thaw_settings_value(self.agentic_model_kwargs),
        }


class EmbeddingSettings(FrozenSettings):
    provider: EmbeddingProvider = "voyage"
    model: str = "voyage-multimodal-3.5"
    api_key: str | None = Field(default=None, repr=False)
    base_url: ServiceUrl | None = None
    #: The Model Connection these settings call through, when they came from one: a client of
    #: another Connection is another client even at the same endpoint (ADR 0127).
    connection_id: str | None = None
    dim: int = Field(default=1024, ge=1)
    max_token_size: int = Field(default=8192, ge=1)
    input_modality: InputModality = "auto"
    startup_probe: bool = True
    timeout: float = Field(default=120.0, gt=0)
    max_concurrency: int = Field(default=16, ge=1)
    batch_size: int = Field(default=64, ge=1)


class RerankSettings(FrozenSettings):
    enabled: bool = True
    strategy: RerankStrategy = "chat_llm_reranker"
    model: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    base_url: ServiceUrl | None = None
    input_modality: InputModality = "auto"
    score_threshold: float | None = Field(default=None, ge=0)
    max_concurrency: int = Field(default=8, ge=1)
    batch_size: int = Field(default=8, ge=1)


class LightRagQueueSettings(FrozenSettings):
    """The queues LightRAG sizes when a workspace is built. They are the process's, not a Model
    Bindings revision's: a revision's own timeout applies inside its client (ADR 0127)."""

    #: Seconds a queued model call may take; LightRAG gives up on it at twice this.
    llm_timeout: int = Field(default=240, ge=1)
    embedding_timeout: int = Field(default=120, ge=1)
    #: Concurrent embedding calls per workspace runtime.
    embedding_concurrency: int = Field(default=16, ge=1)
    embedding_batch_size: int = Field(default=64, ge=1)


class ModelsSettings(FrozenSettings):
    """The process's model settings. Which endpoint, key and model each use calls is in the Model
    Bindings (ADR 0127), not here."""

    max_concurrency: int = Field(default=16, ge=1)
    lightrag: LightRagQueueSettings = Field(default_factory=LightRagQueueSettings)
    #: Which hosts an administrator may point a Model Connection at (ADR 0127).
    endpoint_policy: EndpointPolicy = Field(default_factory=EndpointPolicy)


__all__ = [
    "EmbeddingProvider",
    "EmbeddingSettings",
    "FrozenSettings",
    "LightRagQueueSettings",
    "MODEL_ROLE_NAMES",
    "ModelRole",
    "ModelSettings",
    "ModelsSettings",
    "RerankSettings",
    "RerankStrategy",
    "ServiceUrl",
    "freeze_settings_value",
    "reject_url_credentials",
    "thaw_settings_value",
]
