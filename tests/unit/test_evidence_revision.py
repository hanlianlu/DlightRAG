# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The door refuses a Run whose Evidence is stored in another shape than this code reads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from dlightrag.engine.evidence.model import EVIDENCE_SCHEMA_REVISION
from tests.support.answer_driver import ScriptedRetrieval, answer_world


@pytest.mark.parametrize("pinned", ["evidence-v0", None], ids=["another-revision", "no-revision"])
async def test_a_run_holding_evidence_of_another_revision_is_refused_at_the_door(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pinned: str | None
) -> None:
    world = answer_world(
        monkeypatch, tmp_path, mode="research", retrieval=ScriptedRetrieval(), script=[]
    )
    accepted = world.prepared_input

    async def stale(*args: Any, **kwargs: Any) -> dict[str, Any]:
        prepared = await accepted(*args, **kwargs)
        if pinned is None:
            del prepared["evidence_schema_revision"]
        else:
            prepared["evidence_schema_revision"] = pinned
        return prepared

    monkeypatch.setattr(world, "prepared_input", stale)

    attempt = await world.run("How many vessel calls?", run_id="run-1", fails=True)

    assert attempt.outcome == "failed:incompatible_answer_run"
    assert world.provider.requests == [], "the Run never reached its model"


async def test_a_run_accepted_now_pins_the_current_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world = answer_world(
        monkeypatch, tmp_path, mode="research", retrieval=ScriptedRetrieval(), script=[]
    )

    prepared = await world.prepared_input("q", run_id="run-1", attachments=())

    assert prepared["evidence_schema_revision"] == EVIDENCE_SCHEMA_REVISION


@pytest.mark.parametrize("mode", ["research", "fast"])
async def test_a_run_accepted_before_every_mode_was_pinned_a_plan_is_refused_at_the_door(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    world = answer_world(monkeypatch, tmp_path, mode=mode, retrieval=ScriptedRetrieval(), script=[])
    accepted = world.prepared_input

    async def before_plans(*args: Any, **kwargs: Any) -> dict[str, Any]:
        prepared = await accepted(*args, **kwargs)
        # A Research Run's plan was alone in its field, and a Fast Run had none.
        prepared.pop("fast_run_plan", None)
        if mode == "fast":
            prepared["agent_run_plan"] = None
        else:
            prepared["agent_run_plan"]["schema_version"] = 2
            del prepared["agent_run_plan"]["answer_shape"]
        return prepared

    monkeypatch.setattr(world, "prepared_input", before_plans)

    attempt = await world.run("How many vessel calls?", run_id="run-1", fails=True)

    assert attempt.outcome == "failed:incompatible_answer_run"
    assert world.provider.requests == [], "the Run never reached its model"
