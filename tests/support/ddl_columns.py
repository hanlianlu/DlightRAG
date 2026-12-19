# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a baseline's own ``CREATE TABLE`` statements say of each column an insert must fill.

A test double of the catalog answers from this and not from a list a test wrote by hand, so a
table or a column added to a baseline is in its answers the moment it is in the baseline.
``tests/integration/test_reader_role_pg.py`` holds the double to PostgreSQL: for every table of
every baseline the columns read here are the ones the real catalog reports.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_CREATE_TABLE = re.compile(r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z_]\w*)\s*\(", re.I)
_TABLE_CONSTRAINT = frozenset(
    {"CONSTRAINT", "PRIMARY", "UNIQUE", "CHECK", "FOREIGN", "EXCLUDE", "LIKE"}
)
_PRIMARY_KEY_COLUMNS = re.compile(r"PRIMARY\s+KEY\s*\(([^)]*)\)", re.I)
_NOT_NULL = re.compile(r"\bNOT\s+NULL\b", re.I)
_INLINE_PRIMARY_KEY = re.compile(r"\bPRIMARY\s+KEY\b", re.I)
_DEFAULT = re.compile(r"\bDEFAULT\b|^\s*\w*SERIAL\b", re.I)
_GENERATED = re.compile(r"\bGENERATED\b", re.I)


@dataclass(frozen=True, slots=True)
class DdlColumn:
    """One column as its ``CREATE TABLE`` states it."""

    name: str
    not_null: bool
    defaulted: bool
    generated: bool

    @property
    def required(self) -> bool:
        """Whether every insert must fill it: NOT NULL, no default, not generated or an identity."""
        return self.not_null and not self.defaulted and not self.generated


def tables_of(statements: Iterable[str]) -> dict[str, dict[str, DdlColumn]]:
    """Every table the statements create, with the columns it is created with."""
    tables: dict[str, dict[str, DdlColumn]] = {}
    for statement in statements:
        text = _without_comments(statement)
        for found in _CREATE_TABLE.finditer(text):
            tables[found.group(1)] = _columns(_parenthesized(text, found.end()))
    return tables


def required_columns(columns: dict[str, DdlColumn]) -> set[str]:
    return {name for name, column in columns.items() if column.required}


def _without_comments(statement: str) -> str:
    return re.sub(r"--[^\n]*", "", statement)


def _parenthesized(text: str, start: int) -> str:
    """The text from ``start`` to the parenthesis that closes the one before it."""
    depth, quoted = 1, False
    for index in range(start, len(text)):
        char = text[index]
        if char == "'":
            quoted = not quoted
        elif not quoted and char == "(":
            depth += 1
        elif not quoted and char == ")":
            depth -= 1
            if depth == 0:
                return text[start:index]
    raise ValueError("a CREATE TABLE whose parenthesis is never closed")


def _top_level_items(body: str) -> list[str]:
    items, depth, quoted, begin = [], 0, False, 0
    for index, char in enumerate(body):
        if char == "'":
            quoted = not quoted
        elif quoted:
            continue
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            items.append(body[begin:index])
            begin = index + 1
    items.append(body[begin:])
    return [item.strip() for item in items if item.strip()]


def _without_groups(text: str) -> str:
    """The text with every parenthesized group emptied, so a CHECK's or a DEFAULT's own words are
    not read as the column's."""
    previous = None
    while previous != text:
        previous = text
        text = re.sub(r"\([^()]*\)", "()", text)
    return text


def _columns(body: str) -> dict[str, DdlColumn]:
    columns: dict[str, DdlColumn] = {}
    primary_key: list[str] = []
    for item in _top_level_items(body):
        first = item.split(None, 1)[0].upper()
        if first in _TABLE_CONSTRAINT:
            found = _PRIMARY_KEY_COLUMNS.search(item)
            if found:
                primary_key += [name.strip().strip('"') for name in found.group(1).split(",")]
            continue
        name, _, definition = item.partition(" ")
        name = name.strip('"')
        plain = _without_groups(definition)
        columns[name] = DdlColumn(
            name=name,
            not_null=bool(_NOT_NULL.search(plain) or _INLINE_PRIMARY_KEY.search(plain)),
            defaulted=bool(_DEFAULT.search(plain)),
            generated=bool(_GENERATED.search(plain)),
        )
    for name in primary_key:
        column = columns[name]
        columns[name] = DdlColumn(name, True, column.defaulted, column.generated)
    return columns
