# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""When ``scripts/backup-to-disk.sh`` backs up, when it stays quiet, and what it tells the owner.

The disk, the notification and the backup itself are stand-ins on ``PATH``: a ``diskutil`` that knows
one mounted volume, a notification command that records its message, and a ``scripts/backup.sh`` that
records the environment it was given and writes a finished backup folder. What the script decides is what
is tested; ``scripts/backup.sh`` itself is covered by ``test_backup_keyring_option.py``.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "backup-to-disk.sh"
_DAY = 86400
_VOLUME = "Backup Disk"

_DISKUTIL = """#!/bin/sh
# `diskutil info PATH`: PATH is a mounted volume only if it is $FAKE_MOUNTED_PATH, named $FAKE_VOLUME_NAME.
if [ "$1" = info ] && [ "$2" = "$FAKE_MOUNTED_PATH" ]; then
    printf '   Device Identifier:         disk9s1\\n   Volume Name:               %s\\n   Mount Point:               %s\\n' \\
        "$FAKE_VOLUME_NAME" "$FAKE_MOUNTED_PATH"
    exit 0
fi
echo "Could not find disk: $2" >&2
exit 1
"""
_NOTIFY = """#!/bin/sh
printf '%s\\n' "$1" >>"$FAKE_NOTIFICATIONS"
"""
_BACKUP = """#!/bin/sh
printf 'root=%s keep=%s exclude_keyring=%s\\n' "$BACKUP_ROOT" "$BACKUP_KEEP" "$BACKUP_EXCLUDE_KEYRING" >>"$FAKE_BACKUP_CALLS"
echo "backup: the stand-in ran"
if [ "${FAKE_BACKUP_EXIT:-0}" != 0 ]; then
    echo "backup: the stand-in fails" >&2
    exit "$FAKE_BACKUP_EXIT"
fi
folder="$BACKUP_ROOT/$(date -u +%Y-%m-%dT%H%MZ)"
mkdir -p "$folder" && : >"$folder/manifest.txt"
"""


class _Rig:
    """A disk mounted under ``Volumes``, a state folder, and the stand-ins, in a test's temporary folder."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.mount = root / "Volumes" / _VOLUME
        self.dest = self.mount / "DlightRAGBackup"
        self.state = root / "state"
        self.checkout = root / "checkout"
        self.calls = root / "backup-calls"
        self.notifications = root / "notifications"
        (root / "bin").mkdir()
        self._stub(root / "bin" / "diskutil", _DISKUTIL)
        self._stub(root / "notify", _NOTIFY)
        (self.checkout / "scripts").mkdir(parents=True)
        self._stub(self.checkout / "scripts" / "backup.sh", _BACKUP)
        self.mount.mkdir(parents=True)
        self.mounted_as: str | None = (
            _VOLUME  # what diskutil says the volume at the mount point is called
        )

    @staticmethod
    def _stub(path: Path, text: str) -> None:
        path.write_text(text)
        path.chmod(0o755)

    def run(self, *arguments: str, **settings: str) -> subprocess.CompletedProcess[str]:
        environment = {
            "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}",
            "HOME": str(self.root),
            "BACKUP_DISK_BACKGROUND": "1",  # no re-execution under taskpolicy
            "BACKUP_DISK_VOLUME_NAME": _VOLUME,
            "BACKUP_DISK_MOUNT": str(self.mount),
            "BACKUP_DISK_STATE_DIR": str(self.state),
            "BACKUP_DISK_CHECKOUT": str(self.checkout),
            "BACKUP_DISK_NOTIFY_CMD": str(self.root / "notify"),
            "BACKUP_DISK_MIN_FREE_GB": "0",
            "FAKE_MOUNTED_PATH": str(self.mount) if self.mounted_as is not None else "",
            "FAKE_VOLUME_NAME": self.mounted_as or "",
            "FAKE_BACKUP_CALLS": str(self.calls),
            "FAKE_NOTIFICATIONS": str(self.notifications),
        }
        environment.update(settings)
        environment = {name: value for name, value in environment.items() if value != "<unset>"}
        return subprocess.run(
            ["bash", str(_SCRIPT), *arguments],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )

    def record_success(self, days_ago: float, *, where: str = "local") -> None:
        """Write the state a backup `days_ago` leaves, in this machine's folder or on the disk."""
        folder = self.state if where == "local" else self.dest
        folder.mkdir(parents=True, exist_ok=True)
        epoch = int(time.time() - days_ago * _DAY)
        (folder / "state").write_text(f"epoch={epoch}\nbackup=2026-01-01T0800Z\ntime=earlier\n")

    def backups_started(self) -> list[str]:
        return self.calls.read_text().splitlines() if self.calls.exists() else []

    def messages(self) -> list[str]:
        return self.notifications.read_text().splitlines() if self.notifications.exists() else []


@pytest.fixture
def rig(tmp_path: Path) -> _Rig:
    return _Rig(tmp_path)


def _disk_is_away(rig: _Rig) -> None:
    rig.mount.rmdir()


def _only_a_leftover_folder(rig: _Rig) -> None:
    rig.mounted_as = None  # the folder is there, but diskutil knows no volume mounted at it


def _another_disk(rig: _Rig) -> None:
    rig.mounted_as = "Photos"


_NOT_THE_DISK: list[tuple[Callable[[_Rig], None], str]] = [
    (_disk_is_away, "does not exist; is the disk connected"),
    (_only_a_leftover_folder, "is not a mounted volume"),
    (_another_disk, "is named 'Photos', expected 'Backup Disk'"),
]


@pytest.mark.parametrize(("arrange", "_why"), _NOT_THE_DISK)
def test_auto_does_nothing_and_says_nothing_when_the_disk_is_not_there(
    rig: _Rig, arrange: Callable[[_Rig], None], _why: str
) -> None:
    arrange(rig)

    result = rig.run("--auto")

    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")
    assert rig.backups_started() == []
    assert rig.messages() == []
    assert not rig.state.exists()


@pytest.mark.parametrize(("arrange", "why"), _NOT_THE_DISK)
def test_a_manual_backup_refuses_a_volume_that_is_not_the_named_disk(
    rig: _Rig, arrange: Callable[[_Rig], None], why: str
) -> None:
    arrange(rig)

    result = rig.run()

    assert result.returncode == 1
    assert why in result.stderr
    assert rig.backups_started() == []
    assert not rig.state.exists()


@pytest.mark.parametrize("where", ["local", "disk"])
def test_auto_does_not_back_up_before_the_interval_has_passed(rig: _Rig, where: str) -> None:
    rig.record_success(days_ago=3, where=where)

    result = rig.run("--auto")

    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")
    assert rig.backups_started() == []
    # It did not even prepare the disk: the folder is there only where the disk's own state put it.
    assert rig.dest.exists() == (where == "disk")
    assert not (rig.dest / "backup.log").exists()


def test_the_newer_of_the_two_states_decides_whether_a_backup_is_due(rig: _Rig) -> None:
    rig.record_success(days_ago=30, where="local")  # an old record on this machine
    rig.record_success(
        days_ago=2, where="disk"
    )  # a newer one on the disk, written by another machine

    assert rig.run("--auto").returncode == 0
    assert rig.backups_started() == []


@pytest.mark.parametrize("days_ago", [None, 8])
def test_auto_backs_up_the_first_time_and_once_the_interval_has_passed(
    rig: _Rig, days_ago: float | None
) -> None:
    if days_ago is not None:
        rig.record_success(days_ago=days_ago)
    started = int(time.time())

    result = rig.run("--auto")

    assert result.returncode == 0, result.stderr
    assert rig.backups_started() == [f"root={rig.dest} keep=2 exclude_keyring=1"]
    for state in (rig.state / "state", rig.dest / "state"):
        fields = dict(line.split("=", 1) for line in state.read_text().splitlines())
        assert int(fields["epoch"]) >= started
        assert fields["backup"].endswith("Z")
    log = (rig.dest / "backup.log").read_text()
    assert "backup: the stand-in ran" in log
    assert "complete" in log
    assert rig.messages() == []


def test_a_backup_just_made_is_not_made_again_on_the_next_mount(rig: _Rig) -> None:
    assert rig.run("--auto").returncode == 0

    second = rig.run("--auto")

    assert (second.returncode, second.stdout, second.stderr) == (0, "", "")
    assert len(rig.backups_started()) == 1


def test_the_settings_reach_the_backup(rig: _Rig) -> None:
    folder = rig.mount / "Elsewhere" / "Copies"

    result = rig.run(
        BACKUP_DISK_DIR=str(folder),
        BACKUP_DISK_KEEP="5",
        BACKUP_DISK_WITH_KEYRING="1",
        BACKUP_KEEP="9",  # an ambient BACKUP_* setting does not leak into the disk's backup
        BACKUP_ROOT="/nowhere",
        BACKUP_EXCLUDE_KEYRING="1",
    )

    assert result.returncode == 0, result.stderr
    assert rig.backups_started() == [f"root={folder} keep=5 exclude_keyring=0"]
    assert (folder / "backup.log").exists()
    assert (folder / "state").exists()


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ({"BACKUP_DISK_VOLUME_NAME": "<unset>"}, "BACKUP_DISK_VOLUME_NAME is not set"),
        ({"BACKUP_DISK_VOLUME_NAME": "Volumes/Other"}, "not a path"),
        ({"BACKUP_DISK_DIR": "<root>/elsewhere"}, "is not inside"),
        ({"BACKUP_DISK_DIR": "<mount>"}, "is not inside"),
        ({"BACKUP_DISK_DIR": "<mount>/../escaped"}, "must not contain '..'"),
        ({"BACKUP_DISK_KEEP": "0"}, "BACKUP_DISK_KEEP must be at least 1"),
        ({"BACKUP_DISK_EVERY_DAYS": "weekly"}, "must be a whole number"),
        ({"BACKUP_DISK_WITH_KEYRING": "yes"}, "must be 0 or 1"),
        ({"BACKUP_DISK_MIN_FREE_GB": "999999999"}, "not enough free space"),
    ],
)
def test_a_setting_that_cannot_work_is_refused_before_anything_is_written(
    rig: _Rig, setting: dict[str, str], message: str
) -> None:
    resolved = {
        name: value.replace("<root>", str(rig.root)).replace("<mount>", str(rig.mount))
        for name, value in setting.items()
    }

    result = rig.run(**resolved)

    assert result.returncode == 1
    assert message in result.stderr
    assert rig.backups_started() == []
    assert not (rig.state / "state").exists()


def test_a_missing_checkout_is_reported_instead_of_run(rig: _Rig) -> None:
    (rig.checkout / "scripts" / "backup.sh").unlink()

    result = rig.run()

    assert result.returncode == 1
    assert "has no scripts/backup.sh" in result.stderr


def test_an_overdue_backup_is_reported_once_a_day_while_the_disk_is_away(rig: _Rig) -> None:
    _disk_is_away(rig)
    rig.record_success(days_ago=11)

    assert rig.run("--auto").returncode == 0
    assert rig.run("--auto").returncode == 0

    assert rig.messages() == ["DlightRAG backup is overdue - connect Backup Disk"]

    # The next day the notice is due again.
    (rig.state / "last-overdue-notified").write_text(f"{date.today() - timedelta(days=1)}\n")
    assert rig.run("--auto").returncode == 0
    assert len(rig.messages()) == 2


@pytest.mark.parametrize("days_ago", [None, 5])
def test_no_overdue_notice_before_the_deadline_or_before_the_first_backup(
    rig: _Rig, days_ago: float | None
) -> None:
    _disk_is_away(rig)
    if days_ago is not None:
        rig.record_success(days_ago=days_ago)

    result = rig.run("--auto")

    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")
    assert rig.messages() == []


def test_an_unattended_failure_is_reported_once_a_day_and_is_not_recorded_as_a_success(
    rig: _Rig,
) -> None:
    rig.record_success(days_ago=8)
    before = (rig.state / "state").read_text()

    first = rig.run("--auto", FAKE_BACKUP_EXIT="3")
    second = rig.run("--auto", FAKE_BACKUP_EXIT="3")

    assert first.returncode == second.returncode == 1
    assert "scripts/backup.sh failed (exit 3)" in first.stderr
    assert rig.messages() == [f"DlightRAG backup failed - see {rig.state / 'launchd.log'}"]
    assert (rig.state / "state").read_text() == before
    assert not (rig.dest / "state").exists()
    assert "the stand-in fails" in (rig.dest / "backup.log").read_text()


def test_a_manual_failure_exits_non_zero_without_a_notification(rig: _Rig) -> None:
    result = rig.run(FAKE_BACKUP_EXIT="3")

    assert result.returncode == 1
    assert rig.messages() == []


def _a_finished_process_id() -> int:
    process = subprocess.Popen(["true"])
    process.wait()
    return process.pid


def test_a_backup_does_not_start_while_another_one_runs(rig: _Rig) -> None:
    (rig.state / "lock").mkdir(parents=True)
    (rig.state / "lock" / "pid").write_text(f"{os.getpid()}\n")  # a process that is alive: this one

    quiet = rig.run("--auto")
    manual = rig.run()

    assert (quiet.returncode, quiet.stdout, quiet.stderr) == (0, "", "")
    assert manual.returncode == 1
    assert "another backup to the disk is running" in manual.stderr
    assert rig.backups_started() == []
    assert (rig.state / "lock" / "pid").exists()  # the running backup's lock is left alone


def test_a_lock_left_by_a_dead_process_is_taken_over_and_released(rig: _Rig) -> None:
    (rig.state / "lock").mkdir(parents=True)
    (rig.state / "lock" / "pid").write_text(f"{_a_finished_process_id()}\n")

    result = rig.run()

    assert result.returncode == 0, result.stderr
    assert "removing a stale lock" in result.stderr
    assert len(rig.backups_started()) == 1
    assert not (rig.state / "lock").exists()


def test_only_the_unfinished_work_of_an_interrupted_backup_is_removed_from_the_disk(
    rig: _Rig,
) -> None:
    rig.dest.mkdir()
    unfinished = [
        rig.dest / "2026-01-01T0800Z.partial",
        rig.dest / "2026-01-01T0800Z.partial.manifest",
    ]
    (unfinished[0] / "inside").mkdir(parents=True)
    unfinished[1].write_text("half")
    kept = [rig.dest / "2026-01-01T0900Z", rig.dest / "notes.partial", rig.dest / "keep.txt"]
    kept[0].mkdir()
    (kept[0] / "manifest.txt").write_text("")
    kept[1].mkdir()
    kept[2].write_text("mine")
    outside = rig.mount / "2026-01-01T0800Z.partial"
    outside.mkdir()

    result = rig.run()

    assert result.returncode == 0, result.stderr
    assert not any(path.exists() for path in unfinished)
    assert all(path.exists() for path in kept)
    assert outside.exists()


def test_help_describes_the_settings_and_an_unknown_argument_is_refused(rig: _Rig) -> None:
    helped = rig.run("--help")
    refused = rig.run("--every-minute")

    assert helped.returncode == 0
    assert "BACKUP_DISK_VOLUME_NAME" in helped.stdout
    assert "--auto" in helped.stdout
    assert refused.returncode == 2
    assert "unknown argument" in refused.stderr
