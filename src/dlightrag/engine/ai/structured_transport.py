# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""How a request asks for a structured reply.

:class:`StructuredTransport` chooses the response format, states the schema in words where the
format cannot carry it, and decides when a refused schema earns one resend without it.

The schema-capable transport is the default, but a minority of compatible
endpoints reject the ``json_schema`` ``response_format`` type outright. That is
a fact about one model endpoint, not about a conversation, so an explicit
rejection is remembered per model fingerprint and later requests go straight to
``json_object`` instead of paying the same 400 again. An endpoint may serve the type
and yet refuse it beside Tools, so what a request with Tools was refused is remembered
for requests with Tools.

Two gates stay separate on purpose. Downgrading one request is cheap, so
:func:`rejects_json_schema` also accepts a schema-validation complaint. Memory
is permanent for the process, so only :func:`confirms_json_schema_unsupported`
wording — the endpoint declaring the type unavailable — is remembered; a
malformed-schema complaint must not silently become a permanent downgrade.
"""

import json
import logging
from typing import Any

from dlightrag.engine.ai.fingerprints import ModelInvocationFingerprint
from dlightrag.engine.ai.messages import ToolChoice, ToolDefinition
from dlightrag.engine.ai.settings import ModelSettings
from dlightrag.engine.ai.structured import StructuredOutput

logger = logging.getLogger(__name__)

_JSON_OBJECT_HINT = "Respond with JSON."
_SCHEMA_INSTRUCTION = "Reply with one JSON object that fits this JSON Schema:"
_JSON_OBJECT_FORMAT = {"type": "json_object"}
#: Any structured-output transport token; one must appear for either gate.
_SCHEMA_TOKENS = ("response_format", "json_schema", "schema")
#: The endpoint declaring the structured-output transport unavailable.
_UNAVAILABLE_MARKERS = (
    "unavailable",
    "unsupported",
    "not supported",
    "not available",
    "does not support",
    "unknown",
    "unrecognized",
    "unrecognised",
)
#: A rejected request is worth one json_object retry but proves no capability.
_REJECTION_MARKERS = (*_UNAVAILABLE_MARKERS, "invalid")


def _mentions_structured_transport(text: str) -> bool:
    return any(token in text for token in _SCHEMA_TOKENS)


def rejects_json_schema(exc: BaseException) -> bool:
    """True when one json_object retry is a sensible reaction to this error."""
    text = str(exc).casefold()
    return _mentions_structured_transport(text) and any(
        marker in text for marker in _REJECTION_MARKERS
    )


def confirms_json_schema_unsupported(exc: BaseException) -> bool:
    """True only when the endpoint declared the json_schema transport unavailable."""
    text = str(exc).casefold()
    return _mentions_structured_transport(text) and any(
        marker in text for marker in _UNAVAILABLE_MARKERS
    )


class JsonSchemaTransportCache:
    """Negative cache of model fingerprints that rejected the json_schema type, alone or beside Tools."""

    def __init__(self) -> None:
        self._rejected: set[tuple[ModelInvocationFingerprint, bool]] = set()

    def rejected(self, fingerprint: ModelInvocationFingerprint, *, beside_tools: bool) -> bool:
        """What was refused alone is refused beside Tools too; the other way round says nothing."""
        return (fingerprint, False) in self._rejected or (
            beside_tools and (fingerprint, True) in self._rejected
        )

    def remember_rejected(
        self, fingerprint: ModelInvocationFingerprint, *, beside_tools: bool
    ) -> None:
        self._rejected.add((fingerprint, beside_tools))

    def clear(self) -> None:
        self._rejected.clear()


#: One process shares the transport lesson across every model.
JSON_SCHEMA_TRANSPORT_CACHE = JsonSchemaTransportCache()


def _content_mentions_json(content: Any) -> bool:
    if isinstance(content, str):
        return "json" in content.casefold()
    if isinstance(content, list):
        for part in content:
            if isinstance(part, str) and "json" in part.casefold():
                return True
            if isinstance(part, dict) and "json" in str(part.get("text") or "").casefold():
                return True
    return False


def _append_instruction(content: Any, instruction: str) -> Any:
    if isinstance(content, str):
        return f"{content.rstrip()}\n{instruction}"
    if isinstance(content, list):
        return [*content, {"type": "text", "text": instruction}]
    return instruction


class StructuredTransport:
    """How one model's requests ask for a structured reply."""

    def __init__(self, settings: ModelSettings, fingerprint: ModelInvocationFingerprint) -> None:
        self._settings = settings
        self._fingerprint = fingerprint

    def response_format(
        self,
        structured_output: StructuredOutput,
        requested: dict[str, Any] | None = None,
        *,
        beside_tools: bool = False,
    ) -> dict[str, Any]:
        """The format that asks for ``structured_output``, or the one the caller ``requested``.

        Every protocol in ``ChatProvider`` serves a strict schema, so ``auto`` and
        ``json_schema`` agree; only the operator's explicit ``json_object`` differs. An endpoint
        that has declared the ``json_schema`` type unavailable is asked for a JSON object.
        """
        chosen = requested or (
            _JSON_OBJECT_FORMAT
            if self._settings.structured_output == "json_object"
            else structured_output.json_schema_response_format()
        )
        if (
            isinstance(chosen, dict)
            and chosen.get("type") == "json_schema"
            and JSON_SCHEMA_TRANSPORT_CACHE.rejected(self._fingerprint, beside_tools=beside_tools)
        ):
            return _JSON_OBJECT_FORMAT
        return chosen

    @staticmethod
    def tool_turn_format(
        response_format: dict[str, Any] | None,
        *,
        tools: list[ToolDefinition],
        tool_choice: ToolChoice,
    ) -> dict[str, Any] | None:
        """The format a tool turn sends beside its tools.

        In JSON mode an endpoint may answer with JSON instead of calling a tool, so a JSON
        object is asked for only of a turn that can call none.
        """
        if response_format == _JSON_OBJECT_FORMAT and tools and tool_choice != "none":
            return None
        return response_format

    @staticmethod
    def messages_for(
        messages: list[dict[str, Any]],
        response_format: dict[str, Any] | None,
        structured_output: StructuredOutput | None,
    ) -> list[dict[str, Any]]:
        """Fold into the system message what a json_object request has to say in words.

        The response format promises valid JSON and nothing of its shape, so a request with a
        ``StructuredOutput`` states its schema. One without only needs the word JSON somewhere,
        which the providers require.
        """
        if response_format is None or response_format.get("type") != "json_object":
            return messages
        if structured_output is not None:
            schema = json.dumps(structured_output.json_schema(), ensure_ascii=False)
            instruction = f"{_SCHEMA_INSTRUCTION}\n{schema}"
        elif any(_content_mentions_json(message.get("content")) for message in messages):
            return messages
        else:
            instruction = _JSON_OBJECT_HINT
        if messages and messages[0].get("role") == "system":
            first = dict(messages[0])
            first["content"] = _append_instruction(first.get("content"), instruction)
            return [first, *messages[1:]]
        return [{"role": "system", "content": instruction}, *messages]

    def json_object_resend(
        self,
        exc: BaseException,
        *,
        structured_output: StructuredOutput | None,
        response_format: object,
        beside_tools: bool = False,
    ) -> dict[str, Any] | None:
        """The format to send the request with once more after ``exc``, or ``None``.

        Only a refused ``json_schema`` request of an OpenAI-compatible endpoint earns it, so the
        resent request, which is not one, earns no other. A declared lack of the type is
        remembered for the process.
        """
        if not (
            structured_output is not None
            and self._settings.provider == "openai"
            and isinstance(response_format, dict)
            and response_format.get("type") == "json_schema"
            and rejects_json_schema(exc)
        ):
            return None
        if confirms_json_schema_unsupported(exc):
            JSON_SCHEMA_TRANSPORT_CACHE.remember_rejected(
                self._fingerprint, beside_tools=beside_tools
            )
        logger.warning(
            "Strict structured output failed for %s; retrying with json_object: %s",
            self._settings.model,
            exc,
        )
        return _JSON_OBJECT_FORMAT


__all__ = [
    "JSON_SCHEMA_TRANSPORT_CACHE",
    "JsonSchemaTransportCache",
    "StructuredTransport",
    "confirms_json_schema_unsupported",
    "rejects_json_schema",
]
