# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Validate optional local execution paths without importing Application."""

from __future__ import annotations

from pathlib import Path

from dlightrag.engine.agent.environment.execution import (
    ExecutionMode,
)


def default_local_agentspace_root() -> Path:
    """Single-machine default: outside the repo, never the corpus working_dir."""
    return (Path.home() / ".dlightrag" / "agent_workspaces").resolve()


def validate_agent_execution(
    *,
    execution_environment: ExecutionMode,
    workspace_root: str | None,
    working_dir: str,
) -> Path | None:
    """Resolve the Agent Workspace root one enabled mode may use, or None."""
    if execution_environment == "disabled":
        return None
    raw = (workspace_root or "").strip()
    if not raw or raw in {"null", "None"}:
        root = default_local_agentspace_root()
    else:
        root = Path(raw).expanduser()
        if not root.is_absolute():
            raise ValueError(
                "agent.workspace_root must be an absolute path when execution is enabled"
            )
    root.mkdir(parents=True, exist_ok=True)
    working = Path(working_dir).expanduser().resolve()
    resolved = root.resolve()
    if resolved == working or resolved.is_relative_to(working) or working.is_relative_to(resolved):
        raise ValueError("agent.workspace_root must not overlap working_dir")
    return resolved


__all__ = [
    "default_local_agentspace_root",
    "validate_agent_execution",
]
