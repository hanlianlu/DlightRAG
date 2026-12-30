# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Model Bindings: which Connection's model each role calls, and with what options (ADR 0127).

One typed document, frozen and closed to unknown keys. A chat role is a complete assignment or
the literal ``inherit``; nothing is inherited by leaving a key out. An assignment carries every
non-secret option the engine's settings carry and names the Connection that holds the endpoint
and the keys. The engine's own validators judge it: each assignment is built into the engine
settings it describes, so no rule is written twice, and the options the document leaves out are
filled from the engine's defaults, so a revision states every option and its meaning never moves
when a default does.

A revision is ``sha256:`` over the document's canonical JSON, and revisions are immutable.
"""

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

from dlightrag.application.errors import validation_reasons
from dlightrag.application.model_connections.secret import ConnectionSecret
from dlightrag.application.model_connections.uses import (
    MAX_MODEL_CHARS,
    ChatUse,
    ConnectionUse,
    EmbeddingUse,
    RerankUse,
    WebUse,
)
from dlightrag.engine.ai.contracts import ApiFamily, ChatProvider, InputModality
from dlightrag.engine.ai.reasoning import ReasoningLevel
from dlightrag.engine.ai.settings import (
    CHAT_MODEL_SELECTORS,
    ChatModelSelector,
    EmbeddingProvider,
    EmbeddingSettings,
    ModelSettings,
    RerankSettings,
    RerankStrategy,
    freeze_settings_value,
    thaw_settings_value,
)
from dlightrag.engine.ai.telemetry import hides_secret_value, is_secret_key

#: What a Connection holds, and so no assignment may state.
_CONNECTION_OWNED = frozenset({"api_key", "base_url", "request_headers", "connection_id"})
_CHAT_FIELDS = tuple(name for name in ModelSettings.model_fields if name not in _CONNECTION_OWNED)
_EMBEDDING_FIELDS = tuple(
    name for name in EmbeddingSettings.model_fields if name not in _CONNECTION_OWNED
)
#: The reranker's options the engine settings judge; its model and Connection are the document's.
_RERANK_FIELDS = (
    "enabled",
    "strategy",
    "model",
    "input_modality",
    "score_threshold",
    "max_concurrency",
    "batch_size",
)

#: A chat role that takes the default assignment of the same revision, said out loud.
type Inherit = Literal["inherit"]
#: A model name, bounded as the use it is called for bounds it, so a document that validates is
#: one whose uses can all be built.
type ModelName = Annotated[str, Field(min_length=1, max_length=MAX_MODEL_CHARS)]


class ModelBindingsSchemaError(RuntimeError):
    """A stored Model Bindings revision does not read back as what was published."""


class _Frozen(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, hide_input_in_errors=True, allow_inf_nan=False
    )


def _engine_settings[T: BaseModel](
    engine: type[T], raw: Mapping[str, Any], names: Iterable[str], *, stated: Iterable[str] = ()
) -> T:
    """Build the engine settings the document's own fields describe, so the engine judges them.
    The ``stated`` fields say what the assignment is, and an engine default may not stand in."""
    if missing := [name for name in stated if name not in raw]:
        raise ValueError(f"{', '.join(missing)} must be stated")
    try:
        return engine.model_validate({name: raw[name] for name in names if name in raw})
    except ValidationError as exc:
        raise ValueError(validation_reasons(exc)) from None


#: Option names that hold request headers, which wires send beside the credential: a header that
#: carries one belongs in the Connection's secret, not in a revision that is stored for good.
_HEADER_CONTAINERS = frozenset({"extra_headers", "default_headers", "headers"})


def _refuse_unstorable_options(value: object, *, field: str) -> None:
    """Provider options are kept in every revision for good, and read back as they were written:
    none may carry a credential or a header, or a number that is not one."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field} holds a number that is not finite")
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).lower() in _HEADER_CONTAINERS:
                raise ValueError(
                    f"{field} holds {key!r}: request headers belong in the Connection's headers"
                )
            if is_secret_key(key) and hides_secret_value(key, item):
                raise ValueError(
                    f"{field} holds {key!r}, which names a secret: credentials belong in the "
                    "Connection's keys and headers"
                )
            _refuse_unstorable_options(item, field=field)
    elif isinstance(value, list | tuple):
        for item in value:
            _refuse_unstorable_options(item, field=field)


def _canonical_numbers(value: object) -> object:
    """The same options with every integral float an int, however deep: JSON has one kind of
    number, so ``1.0`` and ``1`` are one value and one revision, whichever client wrote them (a
    browser's ``JSON.stringify`` cannot write ``1.0``). A provider reads the number on the wire.
    Beyond the integers a browser holds exactly it writes an exponent (``1e+300``), so those stay
    floats rather than growing into hundreds of digits."""
    if isinstance(value, Mapping):
        return {key: _canonical_numbers(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_canonical_numbers(item) for item in value]
    if isinstance(value, float) and value.is_integer() and abs(value) <= _EXACT_INTEGER_LIMIT:
        return int(value)
    return value


#: The largest integer a double, and so a browser's number, holds exactly (JavaScript's largest safe integer).
_EXACT_INTEGER_LIMIT = 2**53 - 1


def _assignment_or_inherit(value: Any) -> Any:
    """One reading of a role, so a refusal is one message and not one per branch of the union."""
    if value == "inherit" or isinstance(value, ChatAssignment):
        return value
    if not isinstance(value, Mapping):
        raise ValueError('state a complete assignment, or "inherit"')
    try:
        return ChatAssignment.model_validate(value)
    except ValidationError as exc:
        raise ValueError(validation_reasons(exc)) from None


type Role = Annotated[ChatAssignment | Inherit, BeforeValidator(_assignment_or_inherit)]
type Scorer = Annotated[
    ChatAssignment | Inherit | None,
    BeforeValidator(lambda value: None if value is None else _assignment_or_inherit(value)),
]


class ChatAssignment(_Frozen):
    """A complete chat model: the Connection it calls and every option of the call."""

    connection: UUID
    provider: ChatProvider
    model: ModelName
    api_family: ApiFamily
    structured_output: Literal["auto", "json_schema", "json_object"]
    temperature: float | None
    timeout: float
    max_retries: int
    reasoning: ReasoningLevel | None
    agentic_reasoning: ReasoningLevel | None
    model_kwargs: Mapping[str, Any]
    agentic_model_kwargs: Mapping[str, Any]

    @model_validator(mode="before")
    @classmethod
    def _engine_judges(cls, raw: Any) -> Any:
        if not isinstance(raw, Mapping):
            return raw
        settings = _engine_settings(ModelSettings, raw, _CHAT_FIELDS, stated=("provider", "model"))
        stated = {name: getattr(settings, name) for name in _CHAT_FIELDS}
        # An omitted agentic level follows the ordinary one: the document says which it is.
        stated["agentic_reasoning"] = settings.effective_agentic_reasoning
        return {**raw, **stated}

    @field_validator("model_kwargs", "agentic_model_kwargs", mode="after")
    @classmethod
    def _options(cls, options: Mapping[str, Any], info: ValidationInfo) -> Mapping[str, Any]:
        _refuse_unstorable_options(options, field=str(info.field_name))
        return freeze_settings_value(_canonical_numbers(options))

    @field_serializer("model_kwargs", "agentic_model_kwargs")
    def _thaw(self, options: Mapping[str, Any]) -> dict[str, Any]:
        return thaw_settings_value(options)

    def settings(self, *, base_url: str | None, secret: ConnectionSecret | None) -> ModelSettings:
        """The engine's settings for this call; without a ``secret``, only for reading options."""
        fields = {**self.model_dump(exclude={"connection"}), "connection_id": str(self.connection)}
        if secret is not None:
            fields["api_key"] = secret.keys[0].get_secret_value()
            fields["request_headers"] = {
                name: value.get_secret_value() for name, value in secret.headers.items()
            }
        return ModelSettings.model_validate({**fields, "base_url": base_url})

    def use(self) -> ChatUse:
        return ChatUse(
            provider=self.provider,
            model=self.model,
            api_family=self.api_family,
            structured_output=self.structured_output,
        )


class EmbeddingAssignment(_Frozen):
    connection: UUID
    provider: EmbeddingProvider
    model: ModelName
    dim: int
    max_token_size: int
    input_modality: InputModality
    startup_probe: bool
    timeout: float
    max_concurrency: int
    batch_size: int

    @model_validator(mode="before")
    @classmethod
    def _engine_judges(cls, raw: Any) -> Any:
        if not isinstance(raw, Mapping):
            return raw
        settings = _engine_settings(
            EmbeddingSettings, raw, _EMBEDDING_FIELDS, stated=("provider", "model", "dim")
        )
        return {**raw, **{name: getattr(settings, name) for name in _EMBEDDING_FIELDS}}

    def settings(
        self, *, base_url: str | None, secret: ConnectionSecret | None
    ) -> EmbeddingSettings:
        """The engine's settings; without a ``secret``, only for reading options."""
        return EmbeddingSettings.model_validate(
            {
                **self.model_dump(exclude={"connection"}),
                "connection_id": str(self.connection),
                "api_key": None if secret is None else secret.keys[0].get_secret_value(),
                "base_url": base_url,
            }
        )


class RerankBinding(_Frozen):
    """How passages are reranked: a hosted wire on a Connection, or a chat model that scores."""

    enabled: bool
    strategy: RerankStrategy
    input_modality: InputModality
    score_threshold: float | None
    max_concurrency: int
    batch_size: int
    #: What a reranker that is turned off needs of a wire is nothing: none is checked or called.
    #: A hosted wire's Connection and model; ``None`` for the chat reranker.
    connection: UUID | None = None
    model: ModelName | None = None
    #: The chat reranker's model, a complete assignment or ``inherit``; ``None`` for a hosted wire.
    scorer: Scorer = None

    @model_validator(mode="before")
    @classmethod
    def _engine_judges(cls, raw: Any) -> Any:
        if not isinstance(raw, Mapping):
            return raw
        settings = _engine_settings(RerankSettings, raw, _RERANK_FIELDS)
        return {**raw, **{name: getattr(settings, name) for name in _RERANK_FIELDS}}

    @model_validator(mode="after")
    def _one_wire(self) -> Self:
        if not self.enabled:
            return self
        if self.strategy == "chat_llm_reranker":
            if self.scorer is None or self.connection is not None or self.model is not None:
                raise ValueError(
                    "a chat reranker names its model in `scorer` (an assignment or inherit) "
                    "and has no `connection` or `model` of its own"
                )
        elif self.scorer is not None or self.connection is None or self.model is None:
            raise ValueError(
                f"the {self.strategy} reranker names the `connection` and `model` it calls "
                "and has no `scorer`"
            )
        return self

    def settings(self, *, base_url: str | None, secret: ConnectionSecret | None) -> RerankSettings:
        """The engine's settings; the chat reranker's model is ``ChatAssignment.settings``."""
        return RerankSettings(
            **{name: getattr(self, name) for name in _RERANK_FIELDS},
            api_key=None if secret is None else secret.keys[0].get_secret_value(),
            base_url=base_url,
        )


class WebEntry(_Frozen):
    adapter: Literal["exa", "tavily", "deepseek"]
    connection: UUID


class BrowserEntry(_Frozen):
    """The Agent Browser, which holds no key and is bound per Run."""

    adapter: Literal["browser"]


type WebChainEntry = Annotated[WebEntry | BrowserEntry, Field(discriminator="adapter")]


class WebBindings(_Frozen):
    """Independent, ordered Search and Extract chains; an empty chain turns the operation off."""

    search: tuple[WebEntry, ...]
    extract: tuple[WebChainEntry, ...]

    @field_validator("search", "extract", mode="after")
    @classmethod
    def _one_position_per_adapter(cls, chain: tuple[Any, ...]) -> tuple[Any, ...]:
        adapters = [entry.adapter for entry in chain]
        if len(set(adapters)) != len(adapters):
            raise ValueError("a chain names an adapter once; its keys rotate inside its position")
        return chain


class ChatRoles(_Frozen):
    extract: Role
    keyword: Role
    query: Role
    vlm: Role


class Bindings(_Frozen):
    default: ChatAssignment
    roles: ChatRoles


@dataclass(frozen=True, slots=True)
class BoundUse:
    """One place the document calls a Connection, and over which wire."""

    where: str
    connection_id: str
    use: ConnectionUse


def _canonical_json(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _revision_of(canonical_json: str) -> str:
    return f"sha256:{hashlib.sha256(canonical_json.encode()).hexdigest()}"


class ModelBindings(_Frozen):
    """The deployment's model configuration, minus the endpoints and keys its Connections hold."""

    chat: Bindings
    embedding: EmbeddingAssignment
    rerank: RerankBinding
    web: WebBindings

    def chat_assignment(self, selector: ChatModelSelector) -> ChatAssignment:
        """The complete assignment a chat selector runs on, ``inherit`` followed to the default."""
        if selector not in CHAT_MODEL_SELECTORS:
            raise ValueError(f"unknown chat model selector: {selector}")
        if selector == "default":
            return self.chat.default
        role = getattr(self.chat.roles, selector)
        return self.chat.default if role == "inherit" else role

    def chat_assignments(self) -> tuple[tuple[str, ChatAssignment], ...]:
        """Every chat assignment the document states, with where it states it."""
        found = [("chat.default", self.chat.default)]
        found += [
            (f"chat.roles.{name}", role)
            for name in CHAT_MODEL_SELECTORS
            if name != "default"
            and isinstance(role := getattr(self.chat.roles, name), ChatAssignment)
        ]
        if self.rerank.enabled and isinstance(self.rerank.scorer, ChatAssignment):
            found.append(("rerank.scorer", self.rerank.scorer))
        return tuple(found)

    def bound_uses(self) -> tuple[BoundUse, ...]:
        """Every call the document asks of a Connection, in document order."""
        uses = [
            BoundUse(where, str(assignment.connection), assignment.use())
            for where, assignment in self.chat_assignments()
        ]
        embedding = self.embedding
        uses.append(
            BoundUse(
                "embedding",
                str(embedding.connection),
                EmbeddingUse(provider=embedding.provider, model=embedding.model, dim=embedding.dim),
            )
        )
        rerank = self.rerank
        if rerank.enabled and rerank.connection is not None and rerank.model is not None:
            uses.append(
                BoundUse(
                    "rerank",
                    str(rerank.connection),
                    RerankUse(strategy=rerank.strategy, model=rerank.model),
                )
            )
        for operation, chain in (("search", self.web.search), ("extract", self.web.extract)):
            uses += [
                BoundUse(
                    f"web.{operation}[{index}]",
                    str(entry.connection),
                    WebUse(adapter=entry.adapter),
                )
                for index, entry in enumerate(chain)
                if isinstance(entry, WebEntry)
            ]
        return tuple(uses)

    def connection_ids(self) -> tuple[str, ...]:
        """The Connections the document calls, in document order and once each."""
        return tuple(dict.fromkeys(use.connection_id for use in self.bound_uses()))

    def canonical_json(self) -> str:
        return _canonical_json(self.model_dump(mode="json"))

    @property
    def revision(self) -> str:
        return _revision_of(self.canonical_json())

    @classmethod
    def from_stored(cls, revision: str, document_json: str) -> Self:
        """Read back a revision. Its identity is the text that was published, so the stored JSON,
        as read, must hash to it; it is then read with the current model, which gives an option
        added since its default. A revision that no longer fits the model is unreadable."""
        try:
            stored = json.loads(document_json)
            if _revision_of(_canonical_json(stored)) != revision:
                raise ModelBindingsSchemaError(f"Model Bindings {revision} does not match its text")
            return cls.model_validate(stored)
        except ValueError as exc:
            raise ModelBindingsSchemaError(f"Model Bindings {revision} cannot be read") from exc


__all__ = [
    "BoundUse",
    "BrowserEntry",
    "ChatAssignment",
    "EmbeddingAssignment",
    "ModelBindings",
    "ModelBindingsSchemaError",
    "RerankBinding",
    "WebEntry",
]
