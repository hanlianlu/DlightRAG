# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Model Connection's secret: what it holds, and how the deployment key ring seals it.

The secret is one sealed document, ``{"keys": [...], "headers": {...}}``: one or more
interchangeable keys (ADR 0102's pool) and the credential-bearing request headers a gateway
needs. It is sealed under its own label and bound to its Connection and its ``secret_version``,
so an envelope never opens as another consumer's, for another Connection, or after a rotation.
Nothing here ever puts a key or a header value in an error, a log or a repr.
"""

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Self

from pydantic import BaseModel, ConfigDict, SecretStr, field_validator, model_validator

from dlightrag.application.connections.policy import (
    MAX_ENDPOINT_HEADERS,
    MAX_HEADER_VALUE_CHARS,
    credential_header_problem,
)
from dlightrag.application.errors import ApplicationConflictError, ApplicationUnavailableError
from dlightrag.engine.credential_cipher import CredentialCipher, KeyRingError, UnreadableEnvelope

#: A Model Connection's envelope is sealed under this label, so it never opens as another
#: consumer's of the ring.
MODEL_CONNECTION_LABEL = "model-connection"

#: One Connection's pool: a handful of interchangeable keys of one account, not a key store.
MAX_KEYS = 16
_KEY = re.compile(r"[\x21-\x7e]{1,4096}")
_HEADER_VALUE = re.compile(r"[\x20-\x7e]{1," + str(MAX_HEADER_VALUE_CHARS) + r"}")
#: How many hex digits of a key's digest tell it apart from another in Settings.
_KEY_TAG_DIGITS = 6


def is_key(value: str) -> bool:
    """Whether ``value`` can be a key: printable, no space, not empty and not too long."""
    return _KEY.fullmatch(value) is not None


def key_tag_of(key: str) -> str:
    """The first hex digits of a key's SHA-256: enough to tell keys apart in Settings or a listing,
    never the key or any of its characters."""
    return hashlib.sha256(key.encode()).hexdigest()[:_KEY_TAG_DIGITS]


def model_connection_binding(connection_id: str, secret_version: int) -> tuple[str, str]:
    """What a Connection's envelope is sealed to: the Connection and this version of its secret."""
    return (connection_id, str(secret_version))


class ConnectionSecret(BaseModel):
    """The keys and request headers of one Model Connection, as an administrator writes them."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    keys: tuple[SecretStr, ...]
    headers: Mapping[str, SecretStr] = {}

    @field_validator("keys")
    @classmethod
    def _keys(cls, keys: tuple[SecretStr, ...]) -> tuple[SecretStr, ...]:
        if not 1 <= len(keys) <= MAX_KEYS:
            raise ValueError(f"a Connection holds between 1 and {MAX_KEYS} keys")
        values = [key.get_secret_value() for key in keys]
        if not all(is_key(value) for value in values):
            raise ValueError("a key is empty, too long, or holds a space or control character")
        if len(set(values)) != len(values):
            raise ValueError("a key is listed twice")
        return keys

    @field_validator("headers")
    @classmethod
    def _headers(cls, headers: Mapping[str, SecretStr]) -> Mapping[str, SecretStr]:
        if len(headers) > MAX_ENDPOINT_HEADERS:
            raise ValueError("too many request headers")
        names = [name.lower() for name in headers]
        if len(set(names)) != len(names):
            raise ValueError("a request header name is stated twice")
        for name, value in headers.items():
            if (problem := credential_header_problem(name, "")) is not None:
                raise ValueError(problem)
            if not _HEADER_VALUE.fullmatch(value.get_secret_value()):
                raise ValueError("a request header value is empty, too long, or not printable")
        return headers

    @property
    def key_tags(self) -> tuple[str, ...]:
        """The 6-hex tag of every key in pool order (:func:`key_tag_of`)."""
        return tuple(key_tag_of(key.get_secret_value()) for key in self.keys)

    @property
    def key_tag(self) -> str:
        """The tag of the first key (:func:`key_tag_of`)."""
        return self.key_tags[0]

    def as_document(self) -> SecretStr:
        return SecretStr(
            json.dumps(
                {
                    "keys": [key.get_secret_value() for key in self.keys],
                    "headers": {
                        name: value.get_secret_value() for name, value in self.headers.items()
                    },
                },
                separators=(",", ":"),
            )
        )

    @classmethod
    def from_document(cls, document: SecretStr) -> Self:
        return cls.model_validate_json(document.get_secret_value())


_KEY_TAG_RE = re.compile(r"^[0-9a-f]{6}$")


class KeySlot(BaseModel):
    """One slot in a granular key rotation: either keep an existing key by its 6-hex tag,
    or supply a new write-only replacement/added key."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    keep: str | None = None
    replace: SecretStr | None = None

    @model_validator(mode="after")
    def _one_choice(self) -> Self:
        if (self.keep is None) == (self.replace is None):
            raise ValueError("a key slot states either keep or replace, not both")
        if self.keep is not None and _KEY_TAG_RE.fullmatch(self.keep) is None:
            raise ValueError("keep must name a 6-character key tag")
        if self.replace is not None and not is_key(self.replace.get_secret_value()):
            raise ValueError("a key is empty, too long, or holds a space or control character")
        return self


@dataclass(frozen=True, slots=True)
class SealedSecret:
    """A sealed secret: the ring key that sealed it, and its envelope."""

    key_id: str
    envelope: str = field(repr=False)


class SecretSealer:
    """The deployment key ring as Model Connections use it, with errors an administrator can read."""

    def __init__(self, cipher: CredentialCipher) -> None:
        self._cipher = cipher

    def seal(
        self, secret: ConnectionSecret, *, connection_id: str, secret_version: int
    ) -> SealedSecret:
        try:
            key_id, envelope = self._cipher.seal(
                secret.as_document(),
                label=MODEL_CONNECTION_LABEL,
                binding=model_connection_binding(connection_id, secret_version),
            )
        except KeyRingError:
            raise ApplicationUnavailableError("Credential deployment keyring is missing") from None
        return SealedSecret(key_id, envelope)

    def open(self, envelope: str, *, connection_id: str, secret_version: int) -> ConnectionSecret:
        try:
            document = self._cipher.open(
                envelope,
                label=MODEL_CONNECTION_LABEL,
                binding=model_connection_binding(connection_id, secret_version),
            )
            return ConnectionSecret.from_document(document)
        except KeyRingError:
            raise ApplicationUnavailableError("Credential deployment keyring is missing") from None
        except UnreadableEnvelope, ValueError:
            # Its ring key is gone (a lost ring, a retired key removed early): nobody can use this
            # secret again, so an administrator enters the keys anew.
            raise ApplicationConflictError(
                "This Connection's keys can no longer be opened by this deployment's key ring; "
                "rotate the Connection to enter them again"
            ) from None


__all__ = [
    "MAX_KEYS",
    "MODEL_CONNECTION_LABEL",
    "ConnectionSecret",
    "KeySlot",
    "SealedSecret",
    "SecretSealer",
    "is_key",
    "key_tag_of",
    "model_connection_binding",
]
