# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The documents `models apply` and the first-start seed carry (ADR 0127, Decision 9).

One file states the deployment's Connections (a name, an endpoint, the names of the request headers
a gateway needs) and its Model Bindings, which call a Connection by that name. It never holds a key:
those come beside it as one mapping of Connection name to its secret, on standard input for the
command and under ``secrets`` in the seed. No message here repeats a value of either.
"""

from collections.abc import Mapping
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from dlightrag.application.errors import ApplicationInputError, validation_reasons
from dlightrag.application.model_connections.models import clean_connection_name
from dlightrag.application.model_connections.secret import ConnectionSecret


class _Closed(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class ConnectionSpec(_Closed):
    name: str
    #: ``null`` is the SDK's own endpoint. It never changes once the Connection exists.
    base_url: str | None = None
    #: The names of the credential-bearing request headers; their values come with the keys.
    headers: tuple[str, ...] = ()

    @field_validator("name")
    @classmethod
    def _as_the_service_keeps_it(cls, name: str) -> str:
        """The name a Connection is kept under, so that applying again finds it by name."""
        return clean_connection_name(name)


class ModelsDocument(_Closed):
    connections: tuple[ConnectionSpec, ...]
    #: ADR 0127's document, each ``connection`` naming a Connection of this file.
    bindings: Mapping[str, Any]

    @model_validator(mode="after")
    def _one_connection_per_name(self) -> Self:
        names = [connection.name for connection in self.connections]
        if len(set(names)) != len(names):
            raise ValueError("connections: a name is stated twice")
        return self


class SeedDocument(ModelsDocument):
    """The seed: the same document with the keys inline, as the command takes them on stdin."""

    #: Never in a repr: the keys must not reach a log through an object that holds them.
    secrets: Mapping[str, Any] = Field(repr=False)


def load_mapping(text: str, *, what: str) -> dict[str, Any]:
    """One YAML 1.2 mapping (JSON is one), the version in which ``off`` is a word, not a boolean.
    A syntax error names its line and nothing that stood there."""
    parser = YAML(typ="safe")
    parser.version = (1, 2)
    parser.allow_duplicate_keys = False
    try:
        loaded = parser.load(text)
    except YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        raise ApplicationInputError(
            f"{what} is not valid YAML" + (f" (line {mark.line + 1})" if mark else "")
        ) from None
    if not isinstance(loaded, dict):
        raise ApplicationInputError(f"{what} must be a mapping")
    return loaded


def parse_document[T: ModelsDocument](document: type[T], raw: Mapping[str, Any], *, what: str) -> T:
    try:
        return document.model_validate(raw)
    except ValidationError as exc:
        raise ApplicationInputError(f"{what}: {validation_reasons(exc)}") from None


def parse_secrets(raw: Mapping[str, Any]) -> dict[str, ConnectionSecret]:
    """Each Connection's secret: a key, a list of keys, or ``{keys, headers}``."""
    found: dict[str, ConnectionSecret] = {}
    for name, value in raw.items():
        if isinstance(value, Mapping):
            keys = value.get("keys")
            fields = {**value, "keys": [keys] if isinstance(keys, str) else keys}
        elif isinstance(value, str | list):
            fields = {"keys": [value] if isinstance(value, str) else value}
        else:
            raise ApplicationInputError(f"the keys of Connection {name!r} are not a key or keys")
        try:
            found[str(name)] = ConnectionSecret.model_validate(fields)
        except ValidationError as exc:
            raise ApplicationInputError(
                f"the keys of Connection {name!r}: {validation_reasons(exc)}"
            ) from None
    return found


__all__ = [
    "ConnectionSpec",
    "ModelsDocument",
    "SeedDocument",
    "load_mapping",
    "parse_document",
    "parse_secrets",
]
