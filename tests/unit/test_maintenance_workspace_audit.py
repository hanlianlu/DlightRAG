# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for the read-only Agent Workspace audit command."""

import sys
from pathlib import Path

import pytest


def test_workspace_audit_rejects_a_relative_root() -> None:
    from dlightrag.adapters.postgres.workspace_audit import build_parser, validate_args

    args = build_parser().parse_args(["--root", "relative/path"])

    with pytest.raises(SystemExit, match="--root must be an absolute path"):
        validate_args(args)


def test_workspace_audit_rejects_a_negative_sample() -> None:
    from dlightrag.adapters.postgres.workspace_audit import build_parser, validate_args

    args = build_parser().parse_args(["--sample", "-1"])

    with pytest.raises(SystemExit, match="--sample must be >= 0"):
        validate_args(args)


def test_workspace_audit_main_says_nothing_was_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The operator's command must be read-only and must say so, for every kind of tree it reads."""
    from dlightrag.adapters.postgres import workspace_audit
    from dlightrag.engine.runtime.sweep_gate import TreeAudit

    async def audit(**_kwargs: object) -> workspace_audit.WorkspaceAudit:
        return workspace_audit.WorkspaceAudit(
            run_roots=TreeAudit(
                trees=3, orphan_count=2, orphans=("ab/one", "cd/two"), unreadable=0
            ),
            session_heads=TreeAudit(
                trees=5,
                orphan_count=5,
                orphans=("ab/0123/_session-heads/three",),
                unreadable=1,
                mismatch="The database holds no Agent Session and the volume holds 5 trees",
            ),
            corpus_stages=TreeAudit(
                trees=4, orphan_count=1, orphans=("default/.runs/four",), unreadable=0
            ),
        )

    monkeypatch.setattr(workspace_audit, "run_audit", audit)
    monkeypatch.setattr(workspace_audit, "resolve_agentspace_root", lambda **_kwargs: tmp_path)
    monkeypatch.setattr(workspace_audit, "get_config", lambda: _config())
    monkeypatch.setattr(workspace_audit, "set_config", lambda _config: None)
    monkeypatch.setattr(workspace_audit, "load_config", lambda _path: _config())
    monkeypatch.setattr(sys, "argv", ["dlightrag-workspace-audit"])

    workspace_audit.main()

    printed = capsys.readouterr().out
    assert "run roots: 3 found, 2 without a Run row" in printed
    assert "orphan: ab/one" in printed
    assert "Session head trees: 5 found, 5 without an Agent Session row, 1 unreadable" in printed
    assert "warning: The database holds no Agent Session" in printed
    assert "stages: 4 found, 1 without a Run row" in printed
    assert "orphan: default/.runs/four" in printed
    assert printed.rstrip().endswith("Nothing was deleted.")


def test_workspace_audit_still_reads_the_corpus_stages_where_there_is_no_agent_root(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dlightrag.adapters.postgres import workspace_audit
    from dlightrag.engine.runtime.sweep_gate import TreeAudit

    async def audit(**kwargs: object) -> workspace_audit.WorkspaceAudit:
        assert kwargs["root"] is None
        return workspace_audit.WorkspaceAudit(
            run_roots=None,
            session_heads=None,
            corpus_stages=TreeAudit(trees=0, orphan_count=0, orphans=(), unreadable=0),
        )

    monkeypatch.setattr(workspace_audit, "run_audit", audit)
    monkeypatch.setattr(workspace_audit, "resolve_agentspace_root", lambda **_kwargs: None)
    monkeypatch.setattr(workspace_audit, "get_config", lambda: _config())
    monkeypatch.setattr(workspace_audit, "set_config", lambda _config: None)
    monkeypatch.setattr(sys, "argv", ["dlightrag-workspace-audit"])

    workspace_audit.main()

    printed = capsys.readouterr().out
    assert "No Agent Workspace root" in printed and "stages: 0 found" in printed


def _config() -> object:
    from types import SimpleNamespace

    return SimpleNamespace(
        observability=SimpleNamespace(log_level="INFO"),
        corpus_dir_path=Path("/corpus"),
        answer=SimpleNamespace(
            agent=SimpleNamespace(execution_environment="disabled", workspace_root=None)
        ),
    )
