# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a form needs to know of a policy's document, derived from the model that validates it.

A policy's document is a pydantic model, and the model is the one place that says what the document may
hold. The page an administrator edits policies on is drawn from this description and never from a list of its
own, so a policy added to the application appears there with the form its model implies: a boolean is a
switch, an integer a bounded number, a string a field, a literal a choice. What is no form field (a union, a
mapping) is the one kind a form is not drawn for, ``json``, which the page falls back to a checked text for.

The description is plain data, a closed vocabulary of kinds:

``boolean``; ``integer`` and ``number`` (``minimum``, ``maximum``, ``exclusive_minimum``, ``exclusive_maximum``,
each only where the model states it); ``string`` (``min_length``, ``max_length``); ``choice`` (``options``);
``nullable`` (``of``: the value, or nothing; ``none_label``: the policy's own word for nothing, such as "no
limit", where it has one); ``list`` (``item``, ``max_items``); ``object`` (``fields``, each with
its ``name``, ``title``, ``description``, ``default`` and ``shape``); ``json``; and, for the one shape every
targeted policy has, ``targeted``: the value a policy holds (``value``), how many rules it takes (``max_rules``)
and the longest claim name and claim value a rule names.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Final

from pydantic import BaseModel

#: The locales a policy's words are written in; the first is the model's own.
LOCALES = ("en", "zh")

type Json = dict[str, Any]


#: The closed vocabulary a description is written in: each kind and the keys it carries beside ``kind``. The page
#: that draws a form from it keeps the same list (``frontend/api/policy-shape-vocabulary.json`` is this, and a test on
#: each side holds it), so a kind added here that the page does not draw, or the reverse, fails a test instead of
#: reading as hand-written JSON.
VOCABULARY: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "boolean": (),
        "integer": ("minimum", "maximum", "exclusive_minimum", "exclusive_maximum"),
        "number": ("minimum", "maximum", "exclusive_minimum", "exclusive_maximum"),
        "string": ("min_length", "max_length"),
        "choice": ("options",),
        "nullable": ("of", "none_label"),
        "list": ("item", "max_items"),
        "object": ("fields",),
        "targeted": ("value", "max_rules", "claim_max_length", "match_max_length"),
        "json": (),
    }
)

#: What each field of an ``object`` carries.
FIELD_KEYS: Final[tuple[str, ...]] = ("name", "title", "description", "default", "shape")


def describe_document(
    document: type[BaseModel], *, targeted: bool, locale: str, nothing: str | None = None
) -> Json:
    """The shape of a policy's document, with its field words in ``locale`` (English where none is written).

    ``nothing`` is the policy's word for a value that is nothing ("no limit"), which every nullable value of the
    document carries as ``none_label``, so a page that shows one says it as the policy does."""
    schema = document.model_json_schema()
    defs = schema.get("$defs", {})
    if not targeted:
        return _shape(schema, defs, locale, nothing)
    properties = schema["properties"]
    rules = properties["rules"]
    rule = _resolve(rules["items"], defs)
    return {
        "kind": "targeted",
        "value": _shape(properties["default"], defs, locale, nothing),
        "max_rules": rules.get("maxItems"),
        "claim_max_length": rule["properties"]["claim"].get("maxLength"),
        "match_max_length": rule["properties"]["value"].get("maxLength"),
    }


def _resolve(schema: Mapping[str, Any], defs: Mapping[str, Any]) -> Json:
    reference = schema.get("$ref")
    if isinstance(reference, str):
        return dict(defs[reference.rsplit("/", 1)[-1]])
    return dict(schema)


def _text(schema: Mapping[str, Any], name: str, locale: str) -> str | None:
    """A field's ``title`` or ``description``, in ``locale`` where the model wrote one, else the English."""
    if locale != LOCALES[0]:
        written = schema.get(f"{name}_{locale}")
        if isinstance(written, str) and written:
            return written
    value = schema.get(name)
    return value if isinstance(value, str) and value else None


def _bound(schema: Mapping[str, Any], source: str, name: str) -> Json:
    return {name: schema[source]} if source in schema else {}


def _shape(
    schema: Mapping[str, Any], defs: Mapping[str, Any], locale: str, nothing: str | None
) -> Json:
    schema = _resolve(schema, defs)
    union = schema.get("anyOf")
    if isinstance(union, list):
        present = [member for member in union if member.get("type") != "null"]
        if len(present) == 1 and len(union) == 2:
            return {
                "kind": "nullable",
                "of": _shape(present[0], defs, locale, nothing),
                **({"none_label": nothing} if nothing else {}),
            }
        return {"kind": "json"}
    options = schema.get("enum")
    if isinstance(options, list):
        return {"kind": "choice", "options": options}
    kind = schema.get("type")
    if kind == "boolean":
        return {"kind": "boolean"}
    if kind in ("integer", "number"):
        return {
            "kind": kind,
            **_bound(schema, "minimum", "minimum"),
            **_bound(schema, "maximum", "maximum"),
            **_bound(schema, "exclusiveMinimum", "exclusive_minimum"),
            **_bound(schema, "exclusiveMaximum", "exclusive_maximum"),
        }
    if kind == "string":
        return {
            "kind": "string",
            **_bound(schema, "minLength", "min_length"),
            **_bound(schema, "maxLength", "max_length"),
        }
    if kind == "array" and "items" in schema:
        return {
            "kind": "list",
            "item": _shape(schema["items"], defs, locale, nothing),
            **_bound(schema, "maxItems", "max_items"),
        }
    properties = schema.get("properties")
    if kind == "object" and isinstance(properties, dict) and properties:
        return {
            "kind": "object",
            "fields": [
                {
                    "name": name,
                    "title": _text(field, "title", locale) or name,
                    "description": _text(field, "description", locale) or "",
                    "default": field.get("default"),
                    "shape": _shape(field, defs, locale, nothing),
                }
                for name, field in properties.items()
            ],
        }
    return {"kind": "json"}


__all__ = ["FIELD_KEYS", "LOCALES", "VOCABULARY", "describe_document"]


if __name__ == "__main__":  # pragma: no cover - the snapshot the page's test reads
    import json

    print(
        json.dumps(
            {
                "kinds": {kind: list(keys) for kind, keys in VOCABULARY.items()},
                "field": list(FIELD_KEYS),
            },
            indent=2,
        )
    )
