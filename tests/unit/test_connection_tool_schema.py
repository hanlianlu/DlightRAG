# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A server's Tool schema: read in the dialect it declares, told to a model in 2020-12, and closed in itself."""

from __future__ import annotations

import json
import logging
import urllib.request
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from types import SimpleNamespace
from typing import Any, cast

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from dlightrag.adapters.postgres import connections as pg_connections
from dlightrag.adapters.postgres.connections import PGConnectionsStore
from dlightrag.application.connections import service
from dlightrag.application.connections.models import CatalogueTool, ConnectionsError
from dlightrag.application.connections.policy import ConnectionPolicy
from dlightrag.application.connections.tool_schema import (
    UnusableSchema,
    accepts,
    in_2020_12,
    read_schema,
)
from dlightrag.engine.agent.run.bindings import RunConnectionBinding
from dlightrag.engine.agent.session.effects import canonical_json

DRAFT_4, DRAFT_7 = (f"http://json-schema.org/draft-0{number}/schema#" for number in (4, 7))


def _object(dialect: str | None = DRAFT_7, **properties: Any) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    return schema if dialect is None else {"$schema": dialect, **schema}


_PAIR = {"type": "array", "items": [{"type": "integer"}, {"type": "string"}]}
_ASKS = {**_object(a={}, b={}, c={}), "dependencies": {"a": ["b"], "b": {"required": ["c"]}}}


@pytest.mark.parametrize(
    ("schema", "taken", "refused"),
    [
        pytest.param(_object(a=_PAIR), {"a": [1, "x", None]}, {"a": ["x", 1]}, id="a pair"),
        pytest.param(
            _object(a={**_PAIR, "additionalItems": False}),
            {"a": [1, "x"]},
            {"a": [1, "x", 2]},
            id="a pair and nothing after it",
        ),
        pytest.param(
            _object(a={"anyOf": [{"type": "null"}, {"not": _PAIR}]}),
            {"a": None},
            {"a": [1, "x"]},
            id="a pair deep in the schema",
        ),
        pytest.param(
            {**_object(a={"$ref": "#/definitions/pair"}), "definitions": {"pair": _PAIR}},
            {"a": [1]},
            {"a": ["x"]},
            id="a pair that is referred to",
        ),
        # how zod-to-json-schema writes a schema it has met before
        pytest.param(
            _object(pair=_PAIR, other={"$ref": "#/properties/pair/items/1"}),
            {"other": "x"},
            {"other": 1},
            id="a reference into a pair",
        ),
        pytest.param(
            _object(
                dependencies={"type": "string"},
                items={"type": "integer"},
                a={"$ref": "#/properties/dependencies"},
                b={"$ref": "#/properties/items"},
            ),
            {"a": "x", "b": 1},
            {"a": 1},
            id="properties named as keywords are",
        ),
        pytest.param(
            {
                **_object(a={"$ref": "Pair"}, b={"$ref": "#word"}),
                "definitions": {
                    "p": {"$id": "Pair", **_PAIR},
                    "w": {"$id": "#word", "type": "string"},
                },
            },
            {"a": [1], "b": "x"},
            {"b": 1},
            id="references by the names given in it",
        ),
        pytest.param(
            _object(a={"$ref": "#/components/pair"}) | {"components": {"pair": _PAIR}},
            {"a": [1]},
            {"a": ["x"]},
            id="a pair under a keyword of the server's own",
        ),
        pytest.param(_ASKS, {"a": 1, "b": 1, "c": 1}, {"a": 1}, id="what a property asks for"),
        pytest.param(_ASKS, {"c": 1}, {"b": 1}, id="the schema a property asks for"),
        pytest.param(
            _object(DRAFT_4, a={"minimum": 1, "exclusiveMinimum": True, "maximum": 9}),
            {"a": 9},
            {"a": 1},
            id="draft 4's exclusive bound",
        ),
        pytest.param(_object(None, a={"type": "integer"}), {"a": 1}, {"a": "x"}, id="no dialect"),
    ],
)
def test_a_schema_is_read_in_its_dialect_and_means_the_same_as_a_model_is_told_it(
    schema: dict[str, Any], taken: dict[str, Any], refused: dict[str, Any]
) -> None:
    before = repr(schema)
    read_schema(schema)
    stated = in_2020_12(schema)

    assert repr(schema) == before
    Draft202012Validator.check_schema(stated)
    for form in (schema, stated):
        assert accepts(form, taken) and not accepts(form, refused)


def test_a_schema_that_reads_the_same_in_2020_12_is_told_as_its_server_wrote_it() -> None:
    """So a Run accepted under a plan that pins it goes on under it."""
    schema = _object(a={"$ref": "#/definitions/n"}) | {"definitions": {"n": {"type": "integer"}}}
    assert in_2020_12(schema) == schema


def test_what_an_older_dialect_asks_is_added_to_what_the_server_wrote_and_changes_nothing_of_it() -> (
    None
):
    schema = _ASKS | {"dependentRequired": {"c": ["a"]}}
    before = repr(schema)
    assert in_2020_12(schema)["dependentRequired"] == {"c": ["a"], "a": ["b"]}
    assert repr(schema) == before


def test_what_is_data_in_a_schema_is_left_as_it_is() -> None:
    data = {"items": [1, 2], "dependencies": {"a": ["b"]}, "exclusiveMinimum": True, "$ref": "x"}
    schema = _object(a={"const": data, "default": data, "enum": [data], "examples": [data]})

    read_schema(schema)
    assert in_2020_12(schema)["properties"] == schema["properties"]


@pytest.mark.parametrize(
    ("schema", "why"),
    [
        (_object(a={"type": "integer", "exclusiveMinimum": True}), "not valid at .*exclusiveMin"),
        (_object(None, a=_PAIR), r"not valid at .*properties\.a\.items"),
        (_object("https://example.com/our-own"), "unknown dialect: 'https://example.com"),
        (_object(a={"$ref": "#/definitions/none"}), "no schema in it: '#/definitions/none'"),
        (_object(a={"$ref": "#none"}), "no schema in it: '#none'"),
        (_object(a={"$ref": "http://169.254.169.254/latest"}), "no schema in it: 'http://169"),
        (_object(a={"items": {"$ref": "other.json#/a"}}), "no schema in it: 'other.json#/a'"),
        (_object(None, a={"$dynamicRef": "//intranet/x"}), "no schema in it: '//intranet/x'"),
        (_object(a={"$ref": "#/title"}) | {"title": "t"}, "no schema in it: '#/title'"),
    ],
)
def test_a_schema_no_tool_can_be_called_by_says_why(schema: dict[str, Any], why: str) -> None:
    with pytest.raises(UnusableSchema, match=why):
        read_schema(schema)


@pytest.mark.parametrize(
    "pattern", [r"^[^\p{C}]*$", r"^(?<a>x)$", "(" * 9_000 + ")" * 9_000, "a{9999999999}"]
)
def test_a_pattern_only_the_server_can_read_is_left_to_the_server(pattern: str) -> None:
    """The patterns of a server written in TypeScript are ECMAScript's; the rest of its schema still holds a call."""
    both = {"type": "string", "allOf": [{"maxLength": 5}, {"pattern": pattern}, {"pattern": "^a"}]}
    schema = _object(a=both, pattern={"const": {"pattern": pattern}})

    held = read_schema(schema)

    assert held["properties"]["a"]["allOf"] == [{"maxLength": 5}, {}, {"pattern": "^a"}]
    assert held["properties"]["pattern"] == schema["properties"]["pattern"]  # a name, and data
    assert accepts(held, {"a": "abc"})
    assert not accepts(held, {"a": "b"}) and not accepts(held, {"a": "abcdef"})


def test_a_servers_words_reach_the_log_escaped_and_not_many() -> None:
    with pytest.raises(UnusableSchema) as raised:
        read_schema(_object(a={"$ref": "\x1b[31m\n" + "x" * 100_000}))
    assert len(str(raised.value)) < 300 and str(raised.value).isprintable()


def test_no_address_a_schema_refers_to_is_ever_fetched(monkeypatch: pytest.MonkeyPatch) -> None:
    """The library asks for a reference it does not have, and the server that wrote it would choose what this deployment asks.
    A catalogue kept from before a schema was held to itself reaches the check of a call's arguments as it is."""
    asked: list[object] = []
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, *_, **__: asked.append(url))
    address = "http://169.254.169.254/latest"

    for dialect in (None, DRAFT_4, DRAFT_7, "https://example.com/our-own"):
        assert not accepts(_object(dialect, a={"$ref": address}), {"a": 1})
        assert not accepts({**_object(dialect, a={"$ref": "x"}), "$id": address}, {"a": 1})
    assert asked == []


def test_a_call_is_checked_in_the_servers_dialect_and_the_model_is_told_2020_12() -> None:
    schema = _object(a={**_PAIR, "additionalItems": False})
    declared = service._catalogue_declaration(_published(schema))

    assert declared.input_model.model_validate({"a": [1, "x"]}).model_dump() == {"a": [1, "x"]}
    with pytest.raises(ValidationError, match="do not match"):
        declared.input_model.model_validate({"a": [1, "x", 2]})
    told = declared.input_model.model_json_schema()
    assert told["properties"]["a"]["prefixItems"] == _PAIR["items"]
    assert told["properties"]["a"]["items"] is False


def _published(schema: dict[str, Any]) -> CatalogueTool:
    return CatalogueTool("remote", "", schema, local_name="local")


@pytest.mark.parametrize("schema", [_object(None), _object(a={}), _object(a=_PAIR)])
async def test_the_dispatch_gate_admits_a_call_of_the_tool_a_plan_pinned(
    schema: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plan pins the digest of what the model is told, whatever dialect the server wrote; the gate reads the catalogue."""
    tool, arguments, intent = _published(schema), {"a": [1]}, SimpleNamespace(value="intent")
    pinned = service._catalogue_declaration(tool)
    effect = SimpleNamespace(
        intent_id=intent,
        tool_name="local",
        call_id="call",
        replay_policy="never",
        read_only=False,
        contract_version=2,
        input_schema_digest=pinned.input_schema_digest,
        effective_input_digest=sha256(canonical_json(arguments).encode()).hexdigest(),
    )

    class Pending:
        batch, source_index = SimpleNamespace(items=[effect]), 0

    class Database:
        "What the gate reads: the Run's pinned generation, then the effect that waits and its arguments."

        @asynccontextmanager
        async def transaction(self) -> AsyncIterator[None]:
            yield

        async def fetch(self, statement: str, *_: Any) -> list[dict[str, Any]]:
            if "answer_connection_pins" not in statement:
                return [{"payload_json": "{}"}]
            catalogue = json.dumps([asdict(tool)])
            return [{**asdict(binding), "catalogue_json": catalogue}]

        async def fetchval(self, *_: Any) -> str:
            return json.dumps({"arguments": arguments})

    async def answer(value: Any, *_: Any, **__: Any) -> Any:
        return value

    owner, run = (str(uuid.UUID(int=number)) for number in (1, 2))
    binding = RunConnectionBinding(owner, "c" * 32, 1, 1, "d" * 64)
    store = PGConnectionsStore.__new__(PGConnectionsStore)
    monkeypatch.setattr(store, "_run_once", lambda operation: operation(Database()))
    monkeypatch.setattr(store, "_authorized_generation", partial(answer, "admitted"))
    monkeypatch.setattr(store, "_live_execution", partial(answer, True))
    monkeypatch.setattr(pg_connections, "ToolEffectPending", Pending)
    monkeypatch.setattr(pg_connections, "decode_operation_state", lambda _: Pending())

    admitted = await store.dispatch_gate(
        claim=cast(Any, SimpleNamespace(owner_id=owner, run_id=run)),
        bindings=(binding,),
        runtime=cast(
            Any,
            SimpleNamespace(
                tool_name="local",
                execution_scope=run,
                intent_id=intent,
                call_id="call",
            ),
        ),
        tool=tool,
        arguments=arguments,
    )
    assert admitted == "admitted"


def _catalogue(*schemas: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"name": f"tool_{index}", "description": "", "input_schema": schema}
        for index, schema in enumerate(schemas)
    ]


def test_one_tool_with_an_unusable_schema_costs_the_connection_that_tool_alone(
    caplog: pytest.LogCaptureFixture,
) -> None:
    nothing = cast(Any, object())
    connections = service.Connections(
        store=nothing, mcp=nothing, cipher=nothing, policy=ConnectionPolicy()
    )
    validate = partial(connections._validate_catalogue, endpoint="https://tools.example/mcp?key=1")
    pair, broken = _object(a=_PAIR), _object(a={"type": "integer", "exclusiveMinimum": True})
    service._say_left_out.cache_clear()

    with caplog.at_level(logging.WARNING):
        taken = validate(_catalogue(pair, broken))
        assert taken == validate(_catalogue(pair, broken))
    assert [(tool.remote_name, tool.input_schema) for tool in taken] == [("tool_0", pair)]
    said = [record.getMessage() for record in caplog.records]
    assert len(said) == 1 and "tools.example left out: tool_1" in said[0] and "key" not in said[0]

    with pytest.raises(ConnectionsError, match="no tool has a usable input schema"):
        validate(_catalogue(broken))
