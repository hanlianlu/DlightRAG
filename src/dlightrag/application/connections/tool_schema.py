# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The input schema of a server's Tool: whether a call can be checked against it, the check, and the
words a model provider reads it in.

A server writes its schemas in the JSON Schema dialect its libraries speak, often draft 7, and names
it in ``$schema``; one that names none is in 2020-12, the protocol's default. The protocol has a
schema read in its own dialect, so a catalogue holds it as it was written, but for the patterns only
the server can read (:func:`read_schema`), and a call's arguments are checked in that dialect. The model
providers read 2020-12 alone: for them what an older dialect writes otherwise is put its way
(:func:`in_2020_12`).

A server is not trusted with what this deployment asks. A ``$ref`` may name any address and the
protocol forbids fetching one, but the library fetches by default, so it is given nothing to fetch
with, and a schema that refers out of itself is no Tool's.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any
from urllib.parse import unquote

from jsonschema import (
    Draft4Validator,
    Draft6Validator,
    Draft7Validator,
    Draft201909Validator,
    Draft202012Validator,
    SchemaError,
)
from referencing import Registry, Specification
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT4, DRAFT6, DRAFT7, DRAFT201909, DRAFT202012


@dataclass(frozen=True)
class _Dialect:
    "A JSON Schema dialect: what checks a value by a schema in it, and where a schema in it holds others."

    validator: Any
    places: Specification[Any]


_LATEST = _Dialect(Draft202012Validator, DRAFT202012)
#: The dialects a schema may declare, by the address ``$schema`` names each by: without its scheme and
#: the empty fragment, which servers write either way.
_DIALECTS: Mapping[str, _Dialect] = {
    "json-schema.org/draft-04/schema": _Dialect(Draft4Validator, DRAFT4),
    "json-schema.org/draft-06/schema": _Dialect(Draft6Validator, DRAFT6),
    "json-schema.org/draft-07/schema": _Dialect(Draft7Validator, DRAFT7),
    "json-schema.org/draft/2019-09/schema": _Dialect(Draft201909Validator, DRAFT201909),
    "json-schema.org/draft/2020-12/schema": _LATEST,
}

#: The documents a reference may be looked up in beside the schema itself: none, and no way to get one.
_NOTHING_ELSE: Registry[Any] = Registry()

#: The keywords that hold data, in which a key spelled like a keyword is none, and those that hold
#: schemas by name.
_DATA = frozenset({"const", "default", "enum", "examples"})
_NAMED_SCHEMAS = frozenset(
    {
        "$defs",
        "definitions",
        "dependencies",
        "dependentSchemas",
        "patternProperties",
        "properties",
    }
)


class UnusableSchema(ValueError):
    "Why no Tool can be called by a schema, in words of our own and a glimpse of the server's."


def read_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """A server's schema as a catalogue holds it: as it was written, without a pattern that is no expression
    here. JSON Schema writes one for ECMAScript, and Python has no ``\\p{L}``, nor has a model provider that
    checks with it; the server holds a call to its own.

    Refused is one no Tool can be called by, or no model provider told: in a dialect that is not supported,
    not valid in its own, or that refers to what is not in it."""
    dialect = _dialect_of(schema)
    if dialect is None:
        raise UnusableSchema(f"declares an unknown dialect: {_glimpse(schema['$schema'])}")
    try:
        held = _each(schema, _without_an_unreadable_pattern)
        astray = _astray(held, dialect) or _astray(in_2020_12(held), _LATEST)
    except SchemaError as error:
        raise UnusableSchema(f"is not valid at {_glimpse(error.json_path)}") from None
    except Exception as error:  # noqa: BLE001 - a schema that makes the library fail is at fault itself
        raise UnusableSchema(f"cannot be read ({type(error).__name__})") from None
    if astray is not None:
        raise UnusableSchema(f"refers to what is no schema in it: {_glimpse(astray)}")
    return held


def accepts(schema: Mapping[str, Any], arguments: Any) -> bool:
    "Whether ``arguments`` are those ``schema`` asks for, in its own dialect; nothing it refers to is fetched."
    dialect = _dialect_of(schema) or _LATEST
    try:
        return dialect.validator(schema, registry=_NOTHING_ELSE).is_valid(arguments)
    except Exception:  # noqa: BLE001 - a schema that cannot be followed asks for nothing that could be given
        return False


def in_2020_12(schema: Mapping[str, Any]) -> dict[str, Any]:
    """A schema as a model provider is told it: the list of a tuple's items and what may follow it, what
    the presence of one property asks of the others, draft 4's exclusive bounds and draft 7's names, the
    way 2020-12 writes them, and each pointer to where that then stands. One with none of these is as
    its server wrote it."""
    if (_dialect_of(schema) or _LATEST) is _LATEST:
        return dict(schema)
    stated = _each(schema, partial(_restated, whole=schema))
    written = {keyword: value for keyword, value in schema.items() if keyword != "$schema"}
    return dict(schema) if stated == written else stated


def _dialect_of(schema: Mapping[str, Any]) -> _Dialect | None:
    "The dialect a schema declares, or the default; None for one that is not known."
    if (declared := schema.get("$schema")) is None:
        return _LATEST
    address = str(declared).removeprefix("http://").removeprefix("https://").removesuffix("#")
    return _DIALECTS.get(address)


def _astray(schema: Mapping[str, Any], dialect: _Dialect) -> str | None:
    "The first reference of a schema, valid in ``dialect``, that is to no schema in it; ``SchemaError`` where it is not valid."
    dialect.validator.check_schema(schema)
    whole = dialect.places.create_resource(schema)
    # Read once for the names in it: a look-up that finds none would else read the whole again.
    registry = _NOTHING_ELSE.with_resource(whole.id() or "", whole).crawl()
    waiting = [(whole, registry.resolver_with_root(whole))]
    while waiting:
        part, resolver = waiting.pop()
        if isinstance(part.contents, Mapping):
            for keyword in ("$ref", "$dynamicRef", "$recursiveRef"):
                if isinstance(reference := part.contents.get(keyword), str):
                    try:
                        found = resolver.lookup(reference).contents
                    except Unresolvable:
                        return reference
                    if not isinstance(found, Mapping | bool):
                        return reference
        waiting.extend((inner, resolver.in_subresource(inner)) for inner in part.subresources())
    return None


def _glimpse(text: object) -> str:
    "A server's words as a line of the log may show them: escaped, and not many."
    return repr(str(text)[:120])


def _steps(pointer: str) -> list[str]:
    parts = pointer.split("/")[1:]
    return [unquote(part).replace("~1", "/").replace("~0", "~") for part in parts]


def _each(schema: Any, put: Callable[[dict[str, Any]], dict[str, Any]]) -> Any:
    "A schema with every schema in it, the innermost first, as ``put`` puts one; the data in it stays as it is."
    if isinstance(schema, list):
        return [_each(part, put) for part in schema]
    if not isinstance(schema, Mapping):
        return schema
    parts: dict[str, Any] = {}
    for keyword, value in schema.items():
        if keyword in _DATA:
            parts[keyword] = value
        elif keyword in _NAMED_SCHEMAS and isinstance(value, Mapping):
            parts[keyword] = {name: _each(part, put) for name, part in value.items()}
        else:
            parts[keyword] = _each(value, put)
    return put(parts)


def _without_an_unreadable_pattern(schema: dict[str, Any]) -> dict[str, Any]:
    if isinstance(pattern := schema.get("pattern"), str):
        try:
            re.compile(pattern)
        except re.error, OverflowError, RecursionError:
            del schema["pattern"]
    return schema


def _restated(stated: dict[str, Any], whole: Mapping[str, Any]) -> dict[str, Any]:
    "One schema of ``whole``, those in it restated already, the way 2020-12 writes it."
    stated.pop("$schema", None)  # it is 2020-12 now, which is what a schema that names none is in
    if isinstance(pointer := stated.get("$ref"), str) and pointer.startswith("#/"):
        stated["$ref"] = _moved(pointer, whole)
    if isinstance(name := stated.get("$id"), str) and name.startswith("#"):
        del stated["$id"]
        stated["$anchor"] = name[1:]
    after = stated.pop("additionalItems", None)
    if isinstance(stated.get("items"), list):
        stated["prefixItems"] = stated.pop("items")
        if after is not None:
            stated["items"] = after
    if isinstance(asked := stated.get("dependencies"), dict):
        del stated["dependencies"]
        for name, what in asked.items():
            keyword = "dependentRequired" if isinstance(what, list) else "dependentSchemas"
            stated.setdefault(keyword, {})[name] = what
    for exclusive, bound in (("exclusiveMinimum", "minimum"), ("exclusiveMaximum", "maximum")):
        if isinstance(stated.get(exclusive), bool) and stated.pop(exclusive):
            stated[exclusive] = stated.pop(bound)  # draft 4 has no exclusive bound without it
    return stated


def _moved(pointer: str, whole: Mapping[str, Any]) -> str:
    "Where what a pointer leads to in the schema as it was written stands once it is restated."
    steps, at, by_name = ["#"], whole, False
    for written, step in zip(pointer.split("/")[1:], _steps(pointer), strict=True):
        if isinstance(at, Mapping):
            if not by_name and step == "dependencies":
                written = "dependentSchemas"
            elif not by_name and isinstance(at.get("items"), list):
                written = {"items": "prefixItems", "additionalItems": "items"}.get(step, written)
            by_name = not by_name and step in _NAMED_SCHEMAS
            at = at.get(step)
        elif isinstance(at, list) and step.isdecimal() and int(step) < len(at):
            at = at[int(step)]
        else:
            return pointer  # it leads nowhere, as the check of the schema says
        steps.append(written)
    return "/".join(steps)


__all__ = ["UnusableSchema", "accepts", "in_2020_12", "read_schema"]
