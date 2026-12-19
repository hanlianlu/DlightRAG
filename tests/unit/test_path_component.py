# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What may name one directory entry, and the owner id form that command-line input must take."""

from __future__ import annotations

from pathlib import Path

import pytest

from dlightrag.application.access.principal import DEPLOYMENT_OWNER_ID, is_owner_id
from dlightrag.engine.agent.path_component import MAX_COMPONENT_BYTES, is_path_component
from dlightrag.engine.agent.run.agentspace import AgentspaceIntegrityError, session_heads_root


@pytest.mark.parametrize(
    "value",
    ["a", "a" * 64, "00000000-0000-7000-8000-000000000001", "owner-1", "x" * MAX_COMPONENT_BYTES],
)
def test_one_name_is_a_path_component(value: str) -> None:
    assert is_path_component(value)


@pytest.mark.parametrize(
    "value",
    [
        "",
        ".",
        "..",
        "a/b",
        "/a",
        "a/",
        "../a",
        "a\\b",
        "a\0b",
        "a\nb",
        "a\tb",
        "x" * (MAX_COMPONENT_BYTES + 1),
        "\u00e9" * 128,  # 256 bytes
        "a\ud800b",  # a lone surrogate cannot be a name
        None,
        7,
        b"a",
    ],
)
def test_what_is_not_one_name_is_refused(value: object) -> None:
    assert not is_path_component(value)


def test_the_head_trees_of_a_session_are_named_by_one_component(tmp_path: Path) -> None:
    """The path a head is staged under is as strict as the one a removal checks."""
    assert session_heads_root(tmp_path, "o", "s-1").name == "s-1"
    for session_id in ("", "..", "a/b", "a\0b"):
        with pytest.raises(AgentspaceIntegrityError):
            session_heads_root(tmp_path, "o", session_id)


def test_an_owner_id_is_the_projected_digest() -> None:
    assert is_owner_id(DEPLOYMENT_OWNER_ID)
    assert is_owner_id("0123456789abcdef" * 4)
    for value in ("", "..", "A" * 64, "a" * 63, "a" * 65, "a" * 63 + "\n", None, 5):
        assert not is_owner_id(value)
