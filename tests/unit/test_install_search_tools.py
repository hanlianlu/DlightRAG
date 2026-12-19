# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""CI installs the search tools the image ships: the installer takes every pin from the Dockerfile.

The Dockerfile's ``ARG`` lines are the one place ripgrep's and fd's versions and archive digests
are written. The installer reads them, so a bump there reaches CI with no second edit, and an
archive that does not match the Dockerfile's digest is refused.
"""

import hashlib
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_STUB_ARCHIVE = b"not an archive"

# Stand-ins for what the installer calls: `uname` names the machine, and `curl` writes the stub to
# the file after --output and logs the URL it was asked for, so no test touches the network.
_UNAME = """#!/bin/sh
case "$1" in -s) echo Linux ;; -m) echo "$FAKE_MACHINE" ;; esac
"""
_CURL = """#!/bin/sh
while [ "$#" -gt 1 ]; do
    [ "$1" = "--output" ] && output="$2"
    shift
done
echo "$1" >> "$FETCH_LOG"
printf 'not an archive' > "$output"
"""


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A repository holding the installer and a copy of the Dockerfile to edit."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(_ROOT / "scripts/install-search-tools.sh", tmp_path / "scripts")
    shutil.copy(_ROOT / "Dockerfile", tmp_path)
    return tmp_path


def _pin(checkout: Path, name: str, value: str) -> None:
    dockerfile = checkout / "Dockerfile"
    text = dockerfile.read_text(encoding="utf-8")
    edited, count = re.subn(rf"^ARG {name}=.*$", f"ARG {name}={value}", text, flags=re.MULTILINE)
    assert count == 1, f"the Dockerfile does not pin {name} exactly once"
    dockerfile.write_text(edited, encoding="utf-8")


def _install(checkout: Path, machine: str) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    stubs = checkout / "stubs"
    stubs.mkdir()
    for name, body in (("uname", _UNAME), ("curl", _CURL)):
        (stubs / name).write_text(body, encoding="utf-8")
        (stubs / name).chmod(stubs.stat().st_mode | stat.S_IXUSR)
    log = checkout / "fetches.log"
    path = f"{stubs}:/usr/bin:/bin:/usr/sbin:/sbin"
    completed = subprocess.run(  # noqa: S603 - a repository script with stub tools on PATH
        [str(checkout / "scripts/install-search-tools.sh"), str(checkout / "out")],
        capture_output=True,
        text=True,
        env={"PATH": path, "FAKE_MACHINE": machine, "FETCH_LOG": str(log)},
        check=False,
    )
    fetched = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return completed, fetched


@pytest.mark.parametrize(
    ("machine", "arch", "digest_arch"),
    [("x86_64", "x86_64", "X86_64"), ("arm64", "aarch64", "AARCH64")],
)
def test_the_installer_fetches_the_versions_and_digests_the_dockerfile_pins(
    checkout: Path, machine: str, arch: str, digest_arch: str
) -> None:
    digest = hashlib.sha256(_STUB_ARCHIVE).hexdigest()
    _pin(checkout, "RIPGREP_VERSION", "9.9.9")
    _pin(checkout, "FD_VERSION", "8.8.8")
    _pin(checkout, f"RIPGREP_SHA256_{digest_arch}", digest)
    _pin(checkout, f"FD_SHA256_{digest_arch}", digest)

    _completed, fetched = _install(checkout, machine)

    # Both archives were fetched at the Dockerfile's versions and passed its digests: the run only
    # gets to the second archive, and past it to the extraction, when the digest it read matches.
    assert fetched == [
        f"https://github.com/BurntSushi/ripgrep/releases/download/9.9.9/ripgrep-9.9.9-{arch}-unknown-linux-gnu.tar.gz",
        f"https://github.com/sharkdp/fd/releases/download/v8.8.8/fd-v8.8.8-{arch}-unknown-linux-gnu.tar.gz",
    ]


def test_the_installer_refuses_an_archive_that_is_not_the_one_the_dockerfile_pins(
    checkout: Path,
) -> None:
    completed, fetched = _install(checkout, "x86_64")

    assert completed.returncode != 0
    assert len(fetched) == 1, "the run goes on past an archive whose digest differs"
    assert not (checkout / "out/bin/rg").exists()


def test_the_installer_names_a_pin_the_dockerfile_lacks(checkout: Path) -> None:
    dockerfile = checkout / "Dockerfile"
    text = dockerfile.read_text(encoding="utf-8")
    dockerfile.write_text(text.replace("ARG FD_SHA256_X86_64=", "ARG FD_DIGEST_X86_64="), "utf-8")

    completed, fetched = _install(checkout, "x86_64")

    assert completed.returncode != 0
    assert "FD_SHA256_X86_64" in completed.stderr
    assert fetched == []
