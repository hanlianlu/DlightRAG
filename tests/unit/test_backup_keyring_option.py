# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A backup that leaves the key ring out: what ``scripts/backup.sh`` writes, and that ``scripts/restore.sh`` takes it.

The scripts run for real; only the ``docker`` they call is a stand-in whose volumes are folders
(``tests/support/fake_docker.py``). The database dump is left out of the restore (the PostgreSQL restore
needs a real server), so what is checked there is the working-directory volume and what the script says.
"""

from __future__ import annotations

import os
import subprocess
import tarfile
from pathlib import Path

import pytest

from tests.support import fake_docker

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
_RING = "connection-keyring.json"
_DATA_VOLUME = "dlightrag-backuptest_dlightrag_data"


class _Rig:
    def __init__(self, root: Path) -> None:
        self.root = root
        (root / "bin").mkdir()
        fake_docker.install(root / "bin")
        self.backups = root / "backups"
        data = root / "docker" / "volumes" / _DATA_VOLUME
        (data / "sub").mkdir(parents=True)
        (data / _RING).write_text("ring")
        (data / f".{_RING}.AbC123").write_text("half-written ring")
        (data / "state.txt").write_text("working directory")
        (data / "sub" / "kept.txt").write_text("nested")

    def _environment(self, project: str, **settings: str) -> dict[str, str]:
        return {
            "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}",
            "HOME": str(self.root),
            "FAKE_DOCKER_ROOT": str(self.root / "docker"),
            "COMPOSE_PROJECT_NAME": project,
            **settings,
        }

    def _run(
        self, script: str, *arguments: str, **environment: str
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(_SCRIPTS / script), *arguments],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )

    def backup(self, **settings: str) -> subprocess.CompletedProcess[str]:
        return self._run(
            "backup.sh",
            **self._environment("dlightrag-backuptest", BACKUP_ROOT=str(self.backups), **settings),
        )

    def finished_backup(self) -> Path:
        (folder,) = (
            path
            for path in self.backups.iterdir()
            if path.is_dir() and not path.name.endswith(".partial")
        )
        return folder

    def restore(self, backup: Path) -> subprocess.CompletedProcess[str]:
        env_file = self.root / "env-file"
        env_file.write_text(
            ""
        )  # restore.sh needs the file to exist; the PostgreSQL step that reads it is not run
        return self._run(
            "restore.sh",
            str(backup),
            **self._environment("dlightrag-restoretest", ENV_FILE=str(env_file)),
        )

    def restored(self) -> Path:
        return self.root / "docker" / "volumes" / "dlightrag-restoretest_dlightrag_data"


@pytest.fixture
def rig(tmp_path: Path) -> _Rig:
    return _Rig(tmp_path)


def _members(backup: Path) -> set[str]:
    with tarfile.open(backup / "dlightrag_data.tar.gz") as archive:
        return {name.removeprefix("./") for name in archive.getnames()}


def _without_the_database_dump(backup: Path) -> None:
    """The restore of the dump runs a PostgreSQL server; the volumes are what these tests restore."""
    (backup / "postgres_data.dump").unlink()
    manifest = backup / "manifest.txt"
    manifest.write_text(
        "".join(
            line
            for line in manifest.read_text().splitlines(keepends=True)
            if "postgres_data.dump" not in line
        )
    )


def test_a_backup_keeps_the_key_ring_unless_asked_to_leave_it_out(rig: _Rig) -> None:
    result = rig.backup()

    assert result.returncode == 0, result.stderr
    assert _members(rig.finished_backup()) >= {
        _RING,
        f".{_RING}.AbC123",
        "state.txt",
        "sub/kept.txt",
    }
    manifest = (rig.finished_backup() / "manifest.txt").read_text()
    assert "key ring" not in manifest
    assert "key ring" not in result.stdout


def test_a_backup_without_the_key_ring_has_every_other_file_and_says_so(rig: _Rig) -> None:
    result = rig.backup(BACKUP_EXCLUDE_KEYRING="1")

    assert result.returncode == 0, result.stderr
    backup = rig.finished_backup()
    members = _members(backup)
    assert not {name for name in members if _RING in name}
    assert {"state.txt", "sub/kept.txt"} <= members
    comments = [
        line for line in (backup / "manifest.txt").read_text().splitlines() if line.startswith("#")
    ]
    assert any(f"NOT included: the key ring {_RING}" in line for line in comments)
    assert "the key ring connection-keyring.json is not in the backup either" in result.stdout
    # The other volumes are archived as they always are, and the manifest still lists every file.
    listed = {
        line.split()[2]
        for line in (backup / "manifest.txt").read_text().splitlines()
        if not line.startswith("#")
    }
    assert {
        "dlightrag_data.tar.gz",
        "dlightrag_agent_workspaces.tar.gz",
        "postgres_data.dump",
    } <= listed


def test_the_option_accepts_only_zero_or_one(rig: _Rig) -> None:
    result = rig.backup(BACKUP_EXCLUDE_KEYRING="yes")

    assert result.returncode == 1
    assert "BACKUP_EXCLUDE_KEYRING must be 0 or 1" in result.stderr
    assert not rig.backups.exists()


def test_a_backup_without_the_key_ring_restores_and_says_what_that_leaves(rig: _Rig) -> None:
    assert rig.backup(BACKUP_EXCLUDE_KEYRING="1").returncode == 0
    backup = rig.finished_backup()
    _without_the_database_dump(backup)

    result = rig.restore(backup)

    assert result.returncode == 0, result.stderr
    assert (rig.restored() / "state.txt").read_text() == "working directory"
    assert (rig.restored() / "sub" / "kept.txt").read_text() == "nested"
    assert not (rig.restored() / _RING).exists()
    assert "the backup has no key ring (connection-keyring.json)" in result.stdout
    assert "sealed_unreadable" in result.stdout
    assert "enters the keys again" in result.stdout


def test_a_backup_with_the_key_ring_restores_without_that_notice(rig: _Rig) -> None:
    assert rig.backup().returncode == 0
    backup = rig.finished_backup()
    _without_the_database_dump(backup)

    result = rig.restore(backup)

    assert result.returncode == 0, result.stderr
    assert (rig.restored() / _RING).read_text() == "ring"
    assert "sealed_unreadable" not in result.stdout
    assert "key ring" not in result.stdout
