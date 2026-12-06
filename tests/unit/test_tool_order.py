# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The tools and the system prompt each Run shape is composed with, held in order (ADR 0124, step 2).

The plan sorts its tools by name, so its digest alone would not see a reordering, and a provider
request carries the tools in the order composition gives them. Each record holds, for one shape,
the declared names in order, the bound names in order, the plan's digest, and the hashes of the
system prompt and of the external-connection reference message that Session sends. The common
record holds what no shape varies: the sentence naming the tools a Child never holds, and the
tools it forbids. These are the core's shapes, which hold no Module of the vertical, so the
record is one file for every tree and the stripped core is held to it, not to a copy made again
(`export_core.py` makes it again only after the product is renamed, which changes the hashes).
Re-record, once a change is decided to be intended, with
``DLIGHTRAG_UPDATE_GOLDENS=1 uv run pytest tests/unit/test_tool_order.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.support.modules import bound, declared
from tests.support.tool_order import (
    COMMON,
    assert_every_record_has_a_shape,
    assert_recorded,
    common_record,
    shape_record,
)
from tests.support.tool_shapes import EVERYTHING, SHAPES

RECORD = Path(__file__).resolve().parent.parent / "fixtures" / "tool_order" / "shapes.json"


@pytest.mark.parametrize("name", [COMMON, *SHAPES])
def test_the_shape_is_composed_as_it_was_recorded(
    name: str, tmp_path: Path, update_goldens: bool
) -> None:
    actual = (
        common_record(EVERYTHING, tmp_path)
        if name == COMMON
        else shape_record(SHAPES[name], tmp_path)
    )
    assert_recorded(
        RECORD, names={COMMON, *SHAPES}, name=name, actual=actual, update=update_goldens
    )


def test_every_record_belongs_to_a_shape() -> None:
    assert_every_record_has_a_shape(RECORD, names={COMMON, *SHAPES})


@pytest.mark.parametrize("name", SHAPES)
def test_a_shape_binds_what_it_declares(name: str, tmp_path: Path) -> None:
    """Acceptance and execution compose one list, in one order."""
    assert [tool.name for tool in bound(SHAPES[name], tmp_path)] == [
        tool.name for tool in declared(SHAPES[name], tmp_path)
    ]
