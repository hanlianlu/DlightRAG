# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""How a Run shape is composed, as a record: the declared and bound tool names in order, the plan's
digest, and the hashes of the prompt and reference message a Session of it sends (ADR 0001).

The core's record and the vertical's are made by the same functions over different shapes, so the
core's is the same in every tree and the vertical's exists only where the vertical does.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection
from pathlib import Path
from typing import Any

from dlightrag.engine.agent.run.children.subagents import subagent_declarations
from dlightrag.engine.agent.run.composer import (
    child_forbidden_tools,
    child_guidance_sentence,
)
from dlightrag.engine.agent.session.plan import AgentRunPlan
from tests.support.modules import bound, declared, prompt_of, references_of, registry_of
from tests.support.tool_shapes import ToolShape

#: The record that no shape of a file varies.
COMMON = "_common"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def common_record(everything: ToolShape, root: Path) -> dict[str, Any]:
    """The sentence naming the tools a Child never holds, in a process holding ``everything``."""
    registry = registry_of(everything, root)
    spawn = {
        tool.name: tool
        for tool in subagent_declarations(
            forbidden=child_guidance_sentence(registry), model_guidance=None
        )
    }["spawn_agent"]
    return {
        "child_forbidden_tools": sorted(child_forbidden_tools(registry)),
        "spawn_description_sha256": _sha256(spawn.description),
    }


def shape_record(shape: ToolShape, root: Path) -> dict[str, Any]:
    """What one shape declares and binds, in order, and what its Session sends."""
    declarations = declared(shape, root)
    tools = bound(shape, root)
    external = references_of(shape, root)
    return {
        "declared": [tool.name for tool in declarations],
        "bound": [tool.name for tool in tools],
        "plan_digest": AgentRunPlan.from_tools(
            declarations, model_role="query", context_policy_revision="tool-order"
        ).digest,
        "control_prompt_sha256": _sha256(prompt_of(shape, root)),
        "external_context_sha256": _sha256(external) if external else None,
    }


def assert_recorded(
    record: Path, *, names: Collection[str], name: str, actual: dict[str, Any], update: bool
) -> None:
    """``actual`` is what ``record`` holds under ``name``; with ``update``, record it first."""
    if update:
        records = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
        records = {key: value for key, value in records.items() if key in names}
        records[name] = actual
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(
            json.dumps(records, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
    assert record.is_file(), f"{record} is missing: record it with DLIGHTRAG_UPDATE_GOLDENS=1"
    recorded = json.loads(record.read_text(encoding="utf-8")).get(name)
    assert recorded == actual, f"{name} is composed differently from its record"


def assert_every_record_has_a_shape(record: Path, *, names: Collection[str]) -> None:
    assert set(json.loads(record.read_text(encoding="utf-8"))) == set(names)
