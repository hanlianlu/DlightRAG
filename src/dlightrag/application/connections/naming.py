# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The names a model calls Connection tools by.

A published tool is named ``mcp__<connection>__<tool>``: ``<connection>`` comes from the owner's
label for the Connection and ``<tool>`` from the server's own name for the tool, so the name says
whose tool it is and what its server calls it. A name holds only letters, digits, and ``_``,
starts with a letter, and fits 64 characters: the subset every supported provider accepts.

A short hash appears only where readable text alone would collide or not fit: in ``<tool>`` when
sanitizing merges two server names or the name is too long, and in ``<connection>`` when the label
keeps no letter or digit, or another of the owner's Connections already holds it.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence

from dlightrag.engine.agent.run.bindings import (
    CONNECTION_HASH_CHARS,
    CONNECTION_NAME_SEPARATOR,
    CONNECTION_TOOL_PREFIX,
    connection_name_hash,
    connection_name_parts,
    split_connection_tool,
)

from .models import CatalogueTool, ConnectionsError, RemoteTool

#: The longest tool name every supported provider accepts.
MAX_TOOL_NAME = 64
_NOT_NAME = re.compile(r"[^A-Za-z0-9_]")


def name_catalogue(
    tools: Sequence[RemoteTool],
    *,
    label: str,
    connection_id: str,
    others: Iterable[str] = (),
) -> tuple[CatalogueTool, ...]:
    """Name one catalogue for publication.

    ``others`` are names from the latest catalogue each of the owner's other live Connections
    published, at least one from each. Their Connection parts are taken, so however the
    owner's Connections are bound together no two tools share a name, and no built-in tool's
    name starts with the Connection prefix. The same label, catalogue, and taken parts always
    give the same names.
    """
    taken = {split[0] for name in others if (split := split_connection_tool(name)) is not None}
    # A Connection id is longer than any label part and unique to its owner, so it is never taken.
    part = next(
        part for part in connection_name_parts(label, connection_id) if part and part not in taken
    )
    prefix = CONNECTION_TOOL_PREFIX + part + CONNECTION_NAME_SEPARATOR
    room = MAX_TOOL_NAME - len(prefix)
    sanitized = {tool.remote_name: _NOT_NAME.sub("_", tool.remote_name) for tool in tools}
    uses = Counter(sanitized.values())
    named: list[CatalogueTool] = []
    for tool in tools:
        text = sanitized[tool.remote_name]
        # A server name sanitizing leaves alone keeps its text. One that sanitizing merged into
        # another's, or that does not fit, keeps what fits and gains a hash of the server name.
        if len(text) > room or (uses[text] > 1 and text != tool.remote_name):
            digest = connection_name_hash(tool.remote_name)
            text = f"{text[: room - CONNECTION_HASH_CHARS - 1]}_{digest}"
        named.append(
            CatalogueTool(
                tool.remote_name,
                tool.description,
                tool.input_schema,
                read_only_hint=tool.read_only_hint,
                local_name=prefix + text,
            )
        )
    if len({tool.local_name for tool in named}) != len(named):
        # Only names built to collide get here, and such a catalogue is rejected whole.
        raise ConnectionsError(
            "catalogue: names still collide after hashing; the catalogue is rejected whole"
        )
    return tuple(named)
