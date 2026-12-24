# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The layers an Agent's processes may see: declared in code, and refused inside the trees it may not."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from dlightrag.engine.agent.environment.layers import DeclaredLayer, DeclaredLayers


def test_a_declared_layer_that_overlaps_a_forbidden_tree_is_refused(tmp_path: Path) -> None:
    """The corpus and the project tree are refused where a capability declares itself.

    Composition is the only place a layer can be added, so refusing there is what
    keeps "retrieval is the path to knowledge" a property of the build instead of a
    configuration choice (ADR 0122).
    """
    corpus = tmp_path / "corpus"
    corpus.mkdir()

    for path in (corpus, corpus / "inputs", tmp_path):
        with pytest.raises(ValueError, match="overlaps"):
            DeclaredLayers(
                forbidden=(corpus,), declared=(DeclaredLayer(path=path, capability="sneaky"),)
            )

    allowed = DeclaredLayers(
        forbidden=(corpus,),
        declared=(DeclaredLayer(path=tmp_path / "skills", capability="skills"),),
    )
    assert allowed.declared[0].capability == "skills"


def test_the_composition_root_refuses_the_corpus_and_the_project_tree(test_config: Any) -> None:
    """A deployment cannot hand the Agent the corpus by configuring it away.

    The deny set is built where the application is composed, so it cannot be a value
    an operator changes: this is the "retrieval is the path to knowledge" guard
    (ADR 0122), and the test pins it where composition decides it.
    """
    from dlightrag._compose import agent_layers

    layers = agent_layers(test_config, ())

    assert test_config.working_dir_path in layers.forbidden
    assert Path.cwd() in layers.forbidden
    for tree in layers.forbidden:
        with pytest.raises(ValueError, match="overlaps"):
            DeclaredLayers(
                forbidden=(tree,),
                declared=(DeclaredLayer(path=tree / "anything", capability="sneaky"),),
            )


def test_no_skill_root_is_a_layer_the_sandbox_mounts(test_config: Any) -> None:
    """A Run's Skills are copied into its workspace, so nothing of them is declared (ADR 0122).

    A source checkout keeps the packaged built-ins in the project tree, which the Agent may not
    see at all, and an owner's shard is read by the serving process alone.
    """
    from dlightrag._compose import agent_layers

    assert agent_layers(test_config, ()).declared == ()


def test_a_skills_root_inside_the_project_tree_is_refused(test_config: Any) -> None:
    """A Skill's files are copied into the workspace, so a root inside the project tree would
    copy what the Agent may not see."""
    from dlightrag._compose import agent_layers
    from tests.support.config_helpers import replace_config

    inside = Path.cwd() / "skills-in-the-project"
    config = replace_config(test_config, "answer.agent.skills_root", str(inside))

    with pytest.raises(ValueError, match="overlaps"):
        agent_layers(config, ())
