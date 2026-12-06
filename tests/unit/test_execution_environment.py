# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Path policy, encoding, atomic writes, and the Agentspace environment's hand-off to its sandbox."""

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from dlightrag.engine.agent.environment.agentspace import AgentspaceEnvironment
from dlightrag.engine.agent.environment.errors import PathRejected
from dlightrag.engine.agent.environment.execution import SandboxExecutionAdapter
from dlightrag.engine.agent.environment.layers import DeclaredLayer, DeclaredLayers
from dlightrag.engine.agent.environment.sandbox import (
    CompletedProcess,
    ProcessOutputSink,
    SandboxBinding,
    SandboxSpec,
)
from dlightrag.engine.agent.environment.text import decode_agentspace_text, encode_agentspace_text
from tests.support.host_sandbox import HostEnvironment


def test_rejects_absolute_parent_and_symlink_escape(tmp_path: Path) -> None:
    env = HostEnvironment(tmp_path)
    with pytest.raises(PathRejected):
        env.resolve("/etc/passwd")
    with pytest.raises(PathRejected):
        env.resolve("../secret")
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("nope", encoding="utf-8")
    (tmp_path / "link").symlink_to(outside)
    with pytest.raises(PathRejected):
        env.resolve("link")


def test_write_is_atomic_and_creates_parents(tmp_path: Path) -> None:
    env = HostEnvironment(tmp_path)
    target = env.resolve("notes/hello.txt")
    env.write_bytes(target, b"hello")
    assert target.read_text(encoding="utf-8") == "hello"
    leftovers = list(target.parent.glob(".dlightrag-write-*"))
    assert leftovers == []


def test_atomic_overwrite_preserves_mode_and_extended_attributes(tmp_path: Path) -> None:
    target = tmp_path / "script.sh"
    target.write_bytes(b"old")
    target.chmod(0o751)
    xattr_name = "user.dlightrag-test"
    xattrs_supported = False
    set_xattr = getattr(os, "setxattr", None)
    get_xattr = getattr(os, "getxattr", None)
    if callable(set_xattr) and callable(get_xattr):
        try:
            set_xattr(target, xattr_name, b"kept")
            xattrs_supported = True
        except OSError:
            pass
    env = HostEnvironment(tmp_path)

    env.write_bytes(target, b"new")

    assert target.read_bytes() == b"new"
    assert target.stat().st_mode & 0o777 == 0o751
    if xattrs_supported and callable(get_xattr):
        assert get_xattr(target, xattr_name) == b"kept"


def test_write_failure_after_parent_creation_restores_accounting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = HostEnvironment(tmp_path)

    def fail_mkstemp(*_args: object, **_kwargs: object) -> tuple[int, str]:
        raise OSError("temporary creation failed")

    monkeypatch.setattr("tempfile.mkstemp", fail_mkstemp)
    with pytest.raises(OSError, match="temporary creation failed"):
        env.write_bytes(env.resolve("new/parent/file.txt"), b"content")

    assert not (tmp_path / "new").exists()
    assert env._usage_entries == 0
    assert env._usage_bytes == 0
    assert env.integrity_violations == ()
    assert env.quota_violation is None


def test_write_quota_uses_incremental_accounting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = HostEnvironment(tmp_path)

    def fail_rescan() -> tuple[int, int]:
        raise AssertionError("ordinary writes must not rescan the workspace")

    monkeypatch.setattr(env, "_scan_agentspace_usage", fail_rescan)
    env.write_bytes(env.resolve("one.txt"), b"one")
    env.write_bytes(env.resolve("nested/two.txt"), b"two")
    assert (tmp_path / "nested" / "two.txt").read_bytes() == b"two"


def test_utf8_and_bom_tagged_utf16_round_trip() -> None:
    utf8 = decode_agentspace_text("café\n".encode())
    assert utf8.text == "café\n"
    tagged = decode_agentspace_text(b"\xff\xfeh\x00i\x00")
    assert tagged.text == "hi"
    with pytest.raises(ValueError, match="not UTF-8"):
        decode_agentspace_text(b"\x80\x81not-utf8")
    crlf = decode_agentspace_text(b"a\r\nb\r\n")
    assert crlf.newline == "\r\n"
    assert crlf.text == "a\nb\n"
    assert encode_agentspace_text(crlf, "a\nb\n") == b"a\r\nb\r\n"


def test_directory_listing_is_sorted_one_level(tmp_path: Path) -> None:
    env = HostEnvironment(tmp_path)
    (tmp_path / "b").mkdir()
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    names = [entry.name for entry in env.list_directory(tmp_path)]
    assert names == ["a.txt", "b"]


class _RecordingSandbox:
    """A process port that records what it was asked to run and whether it was closed."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], dict[str, str], Path, float | None]] = []
        self.closed = 0

    async def run(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        cwd: Path,
        timeout_seconds: float | None = None,
        on_output: ProcessOutputSink | None = None,
    ) -> CompletedProcess:
        self.calls.append((tuple(argv), dict(env), cwd, timeout_seconds))
        return CompletedProcess(returncode=0)

    async def aclose(self) -> None:
        self.closed += 1


async def test_a_process_runs_in_the_sandbox_from_the_root_with_the_layers_variables(
    tmp_path: Path,
) -> None:
    """Files are the Agentspace's own; only the process crosses the port, and the layer names ride along."""
    sandbox = _RecordingSandbox()
    env = AgentspaceEnvironment(tmp_path, sandbox=sandbox, layer_environment={"DATA_DIR": "/data"})

    completed = await env.run(("ls",), env={"HOME": "/h"}, timeout_seconds=5)

    assert completed == CompletedProcess(returncode=0)
    assert sandbox.calls == [(("ls",), {"HOME": "/h", "DATA_DIR": "/data"}, tmp_path.resolve(), 5)]
    with pytest.raises(ValueError, match="empty"):
        await env.run((), env={})


async def test_closing_the_environment_kills_its_sandbox(tmp_path: Path) -> None:
    sandbox = _RecordingSandbox()
    await AgentspaceEnvironment(tmp_path, sandbox=sandbox).aclose()
    assert sandbox.closed == 1


async def test_the_adapter_mounts_the_workspace_and_the_owners_layers_and_closes_them(
    tmp_path: Path,
) -> None:
    from tests.support.host_sandbox import HostSandboxProvider

    provider = HostSandboxProvider()
    shared = DeclaredLayer(path=tmp_path / "shared", capability="shared", environment=(("S", "1"),))
    owned = DeclaredLayer(path=tmp_path / "alice", capability="alice")
    adapter = SandboxExecutionAdapter(
        DeclaredLayers(
            declared=(shared,),
            per_owner=lambda owner: (owned,) if owner == "alice" else (),
        ),
        provider,
    )
    binding = SandboxBinding(run_id="r", owner_id="alice", fencing_epoch=2, egress="open")

    env = adapter.create(tmp_path / "workspace", binding)

    [spec] = provider.opened
    assert spec == SandboxSpec(
        binding=binding, workspace=(tmp_path / "workspace").resolve(), layers=(shared, owned)
    )
    assert adapter.state == "opensandbox:docker"
    await adapter.aclose()
    with pytest.raises(RuntimeError, match="closed"):
        adapter.create(tmp_path / "later", binding)
    with pytest.raises(RuntimeError, match="closed"):
        await env.run(("true",), env={})
