# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Concurrent symlink TOCTOU confinement tests for host-side Agentspace file operations."""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path

import pytest

from dlightrag.agent_modules.artifacts.publication import (
    ArtifactValidationError,
    PublicationLimits,
    prepare_artifact_attachment,
)
from dlightrag.engine.agent.environment.access import AccessScheduler
from dlightrag.engine.agent.environment.agentspace import AgentspaceEnvironment
from dlightrag.engine.agent.environment.errors import PathRejected
from dlightrag.engine.agent.environment.sandbox import CompletedProcess, ProcessOutputSink
from dlightrag.engine.agent.run.agentspace import (
    AgentspaceIntegrityError,
    archive_carried_agentspace,
    stage_session_head,
)
from dlightrag.engine.agent.tools.files import ReadArgs, WriteArgs, read_tool, write_tool
from tests.support.tool_helpers import tool_runtime


class _NoopSandbox:
    async def run(
        self,
        argv,
        *,
        env,
        cwd=None,
        timeout_seconds=None,
        on_output: ProcessOutputSink | None = None,
    ) -> CompletedProcess:
        del argv, env, cwd, timeout_seconds, on_output
        return CompletedProcess(returncode=0, timed_out=False)

    async def aclose(self) -> bool:
        return True


def _run_swap_thread(
    stop: threading.Event,
    *,
    target: Path,
    legit_file: Path,
    secret_file: Path,
) -> threading.Thread:
    """Rapidly toggle ``target`` between a regular workspace file and a symlink to ``secret_file``."""
    link_tmp = target.parent / f".swap-link-{target.name}"
    reg_tmp = target.parent / f".swap-reg-{target.name}"

    def _worker() -> None:
        i = 0
        while not stop.is_set():
            try:
                if i % 2 == 0:
                    try:
                        os.unlink(link_tmp)
                    except FileNotFoundError:
                        pass
                    os.symlink(secret_file, link_tmp)
                    os.replace(link_tmp, target)
                else:
                    reg_tmp.write_bytes(legit_file.read_bytes())
                    os.replace(reg_tmp, target)
            except OSError:
                pass
            i += 1

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    return thread


def test_read_tool_never_escapes_under_concurrent_file_symlink_race(tmp_path: Path) -> None:
    secret_dir = tmp_path / "outside"
    secret_dir.mkdir()
    secret_file = secret_dir / "secret.env"
    secret_marker = "TOP_SECRET_API_KEY_DO_NOT_LEAK"
    secret_file.write_text(secret_marker, encoding="utf-8")

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    legit_source = tmp_path / "legit.txt"
    legit_source.write_text("benign workspace content\n", encoding="utf-8")
    target = workspace / "note.txt"
    target.write_text("benign workspace content\n", encoding="utf-8")

    env = AgentspaceEnvironment(workspace, sandbox=_NoopSandbox())
    scheduler = AccessScheduler()
    tool = read_tool(env, scheduler)

    stop = threading.Event()
    racer = _run_swap_thread(stop, target=target, legit_file=legit_source, secret_file=secret_file)

    async def _hammer() -> int:
        rejected = 0
        runtime = tool_runtime()
        for _ in range(3000):
            result = await tool.execute(ReadArgs(path="note.txt"), runtime)
            assert secret_marker not in result.text_content
            if result.is_error:
                rejected += 1
        return rejected

    try:
        rejected = asyncio.run(_hammer())
        assert rejected >= 0
    finally:
        stop.set()
        racer.join(timeout=5)


def test_write_tool_never_overwrites_outside_target_under_symlink_race(tmp_path: Path) -> None:
    secret_dir = tmp_path / "outside"
    secret_dir.mkdir()
    secret_file = secret_dir / "victim.txt"
    original = "ORIGINAL_HOST_CONTENT"
    secret_file.write_text(original, encoding="utf-8")

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    legit_source = tmp_path / "legit.txt"
    legit_source.write_text("ok\n", encoding="utf-8")
    target = workspace / "out.txt"
    target.write_text("ok\n", encoding="utf-8")

    env = AgentspaceEnvironment(workspace, sandbox=_NoopSandbox())
    scheduler = AccessScheduler()
    tool = write_tool(env, scheduler)

    stop = threading.Event()
    racer = _run_swap_thread(stop, target=target, legit_file=legit_source, secret_file=secret_file)

    async def _hammer() -> None:
        runtime = tool_runtime()
        for i in range(800):
            # Reset integrity latch if a write caught a link mid-race so we keep exercising
            # the write path under active competition.
            env._integrity_violations = ()  # noqa: SLF001
            await tool.execute(WriteArgs(path="out.txt", content=f"payload-{i}\n"), runtime)
            assert secret_file.read_text(encoding="utf-8") == original

    try:
        asyncio.run(_hammer())
        assert secret_file.read_text(encoding="utf-8") == original
    finally:
        stop.set()
        racer.join(timeout=5)


def test_dir_symlink_swap_never_allows_outside_read_or_write(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "creds.txt"
    secret.write_text("SECRET_CREDS", encoding="utf-8")

    workspace = tmp_path / "workspace"
    sub = workspace / "sub"
    sub.mkdir(parents=True)
    (sub / "creds.txt").write_text("inside", encoding="utf-8")

    env = AgentspaceEnvironment(workspace, sandbox=_NoopSandbox())
    resolved = env.resolve("sub/creds.txt")

    # Swap parent directory `sub` to a symlink pointing outside after resolve().
    (sub / "creds.txt").unlink()
    sub.rmdir()
    os.symlink(outside, sub)

    with pytest.raises(PathRejected):
        env.read_bytes(resolved)
    with pytest.raises(PathRejected):
        env.write_bytes(resolved, b"pwned")
    with pytest.raises(PathRejected):
        env.stat_kind(resolved)
    with pytest.raises(PathRejected):
        env.list_directory(sub)
    assert secret.read_text(encoding="utf-8") == "SECRET_CREDS"


def test_artifact_publication_and_head_staging_reject_symlinks_without_following(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("OUTSIDE_SECRET", encoding="utf-8")

    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    artifacts.mkdir(parents=True)
    os.symlink(secret, artifacts / "report.txt")

    with pytest.raises(ArtifactValidationError) as exc:
        prepare_artifact_attachment(
            artifacts,
            path="report.txt",
            label="report",
            limits=PublicationLimits(),
        )
    assert exc.value.kind == "unsafe_file"

    heads = tmp_path / "heads"
    with pytest.raises(AgentspaceIntegrityError):
        stage_session_head(workspace=workspace, heads_root=heads, run_id="run-1")
    with pytest.raises(AgentspaceIntegrityError):
        archive_carried_agentspace(workspace)
