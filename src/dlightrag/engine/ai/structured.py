# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Structured-output contracts for small LLM planning tasks."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from dlightrag.engine.ai.json_output import extract_json


def json_schema_from_response_format(
    response_format: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Extract a JSON Schema from DlightRAG's internal response_format contract."""
    if not response_format or response_format.get("type") != "json_schema":
        return None
    json_schema = response_format.get("json_schema")
    if not isinstance(json_schema, dict) or not isinstance(json_schema.get("schema"), dict):
        raise ValueError("json_schema response_format requires json_schema.schema")
    return json_schema["schema"]


#: Keywords whose value maps names to schemas: their keys are names, never keywords.
_SCHEMA_MAPS = frozenset({"properties", "$defs"})
#: Keywords whose value is a schema or a list of schemas. Every other value is literal data.
_SUBSCHEMAS = frozenset({"items", "prefixItems", "additionalProperties", "anyOf", "oneOf", "allOf"})
#: What a strict reply does not take or has no use for: every property is required, so a default says
#: nothing; a title repeats the name it sits under; ``anyOf`` says what a discriminated union needs.
_DROPPED_KEYWORDS = frozenset({"default", "title", "discriminator"})
#: What a reply is validated against and never constrained to: some providers refuse these keywords, and
#: DeepSeek bends a value until it fits one and says nothing (a list is cut to its ``maxItems``, 140 is
#: written as the ``maximum``). The description says them instead.
_BOUNDS = (
    "format",
    "pattern",
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minItems",
    "maxItems",
    "uniqueItems",
)
_DEFINITION_PREFIX = "#/$defs/"


def _referenced_definitions(node: Any) -> Iterator[str]:
    """The names of the definitions a schema node points at, at any depth."""
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str):
            yield ref.removeprefix(_DEFINITION_PREFIX)
        for value in node.values():
            yield from _referenced_definitions(value)
    elif isinstance(node, list):
        for item in node:
            yield from _referenced_definitions(item)


def _is_recursive(name: str, definitions: dict[str, Any]) -> bool:
    pending = list(_referenced_definitions(definitions[name]))
    seen: set[str] = set()
    while pending:
        current = pending.pop()
        if current == name:
            return True
        if current not in seen:
            seen.add(current)
            pending.extend(_referenced_definitions(definitions[current]))
    return False


def _strict_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Turn a pydantic schema into the strict subset the providers share."""
    definitions: dict[str, Any] = schema.get("$defs", {})
    recursive = {name for name in definitions if _is_recursive(name, definitions)}

    def strict(node: Any) -> Any:
        if isinstance(node, list):
            return [strict(item) for item in node]
        if not isinstance(node, dict):
            return node
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in _DROPPED_KEYWORDS or key in _BOUNDS:
                continue
            if key in _SCHEMA_MAPS:
                out[key] = {name: strict(child) for name, child in value.items()}
            elif key in _SUBSCHEMAS:
                out["anyOf" if key == "oneOf" else key] = strict(value)
            else:
                out[key] = value
        if bounds := ", ".join(f"{key}: {node[key]}" for key in _BOUNDS if key in node):
            out["description"] = " ".join(filter(None, [node.get("description"), f"({bounds})"]))
        if "$ref" in out and len(out) > 1:
            # Strict mode refuses keywords beside ``$ref``: lay them over the definition itself, or,
            # for a definition that contains itself, keep the reference and drop them.
            name = out["$ref"].removeprefix(_DEFINITION_PREFIX)
            if name in recursive:
                return {"$ref": out.pop("$ref")}
            del out["$ref"]
            return {**strict(definitions[name]), **out}
        if out.get("type") == "object" and "properties" in out:
            out["required"] = list(out["properties"])
            out["additionalProperties"] = False
        return out

    if "$ref" in schema:
        # A recursive root model is written as a pointer into its own definitions; a root is an object.
        root = definitions[schema["$ref"].removeprefix(_DEFINITION_PREFIX)]
        schema = {**root, "$defs": definitions}
    return strict(schema)


@dataclass(frozen=True)
class StructuredOutput:
    """Pydantic-backed structured-output request and validation contract."""

    name: str
    schema: type[BaseModel]
    strict: bool = True

    def json_schema(self) -> dict[str, Any]:
        """The schema a reply is asked to fit, in the strict subset."""
        return _strict_json_schema(self.schema.model_json_schema())

    def json_schema_response_format(self) -> dict[str, Any]:
        """Return DlightRAG's internal JSON-schema response_format contract."""
        return {
            "type": "json_schema",
            "json_schema": {
                "name": self.name,
                "schema": self.json_schema(),
                "strict": self.strict,
            },
        }

    def parse(self, raw: Any) -> BaseModel:
        """Validate raw model output against the contract."""
        if isinstance(raw, self.schema):
            return raw
        if isinstance(raw, BaseModel):
            return self.schema.model_validate(raw.model_dump())
        if isinstance(raw, dict):
            return self.schema.model_validate(raw)
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("empty structured output")
        return self.schema.model_validate_json(extract_json(raw))
