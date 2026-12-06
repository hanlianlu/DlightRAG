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
    configuration choice (ADR 0024).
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


def test_a_layer_declared_for_one_owner_is_refused_inside_a_forbidden_tree_too(
    tmp_path: Path,
) -> None:
    working = tmp_path / "working"
    layers = DeclaredLayers(
        forbidden=(working,),
        per_owner=lambda owner: (DeclaredLayer(path=working / owner, capability="skills"),),
    )
    with pytest.raises(ValueError, match="overlaps"):
        layers.for_owner("alice")


def test_the_composition_root_refuses_the_corpus_and_the_project_tree(test_config: Any) -> None:
    """A deployment cannot hand the Agent the corpus by configuring it away.

    The deny set is built where the application is composed, so it cannot be a value
    an operator changes: this is the "retrieval is the path to knowledge" guard
    (ADR 0024), and the test pins it where composition decides it.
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


def _owner_layers(layers: DeclaredLayers, owner: str) -> set[Path]:
    "The layers an owner's Runs may read."
    return {layer.resolved() for layer in layers.for_owner(owner)}


def test_the_declaration_names_the_roots_skills_are_loaded_from(test_config: Any) -> None:
    """The capability declares what it reads, beside the capability (ADR 0024).

    The packaged built-ins are deliberately not declared: the serving process loads them through
    its own ``load_skill`` tool, and their assets are in the sandbox image, which is the
    application's own. A source checkout keeps them in the project tree, which the Agent may not
    see at all.
    """
    from dlightrag._compose import agent_layers
    from dlightrag.application.settings.projections import agent_skills_root, owner_skills_root
    from dlightrag.engine.agent.skills import builtin_skills_root, owner_skill_root

    alice = _owner_layers(agent_layers(test_config, ()), "alice")

    assert alice == {
        agent_skills_root(test_config),
        owner_skill_root(owner_skills_root(test_config), "alice"),
    }
    assert Path(str(builtin_skills_root())).resolve() not in alice


def test_one_owners_skills_are_not_another_owners(test_config: Any) -> None:
    """Owner publishing is per owner, so the mount is the shard and never the parent.

    Declaring the shared owner root would hand every Run's shell every owner's
    published skills; the shard is the unit an Agent may see (ADR 0024, owner
    isolation).
    """
    from dlightrag._compose import agent_layers
    from dlightrag.application.settings.projections import agent_skills_root, owner_skills_root
    from dlightrag.engine.agent.skills import owner_skill_root

    layers = agent_layers(test_config, ())
    alice = _owner_layers(layers, "alice")
    bob = _owner_layers(layers, "bob")

    assert alice & bob == {agent_skills_root(test_config)}
    assert owner_skills_root(test_config) not in alice | bob
    assert owner_skill_root(owner_skills_root(test_config), "bob") not in alice


def test_a_skills_root_inside_the_project_tree_is_refused(test_config: Any) -> None:
    """A Skill root inside the project tree would expose what the Agent may not see."""
    from dlightrag._compose import agent_layers
    from tests.support.config_helpers import replace_config

    inside = Path.cwd() / "skills-in-the-project"
    config = replace_config(test_config, "answer.agent.skills_root", str(inside))

    with pytest.raises(ValueError, match="overlaps"):
        agent_layers(config, ())
