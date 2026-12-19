# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A stand-in for the ``docker`` CLI, for the shell scripts that back up and restore the volumes.

``scripts/backup.sh`` and ``scripts/restore.sh`` only ever talk to Docker through a few commands, and
the volumes are directories under ``$FAKE_DOCKER_ROOT/volumes/<volume name>``. This answers those
commands from the real ``docker-compose.yml`` (the volume keys and the PostgreSQL image) and runs what a
container would run on the host, with ``/v`` (where ``restore.sh`` mounts a volume) mapped to the
volume's directory. It is not a Docker: a command it does not know exits 99 and says so, so a script that
starts calling something new fails the test that runs it instead of passing against a guess.

``install(directory)`` writes the ``docker`` executable a test puts first on ``PATH``.
"""

from __future__ import annotations

import json
import os
import re
import stat
import sys
from pathlib import Path
from typing import Any, NoReturn

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_COMPOSE_FILE = _ROOT / "docker-compose.yml"
_NOT_KNOWN = 99
_RUN_OPTIONS_WITH_A_VALUE = {
    "--user",
    "--entrypoint",
    "-v",
    "--name",
    "-e",
    "--shm-size",
    "--label",
}


def install(directory: Path) -> None:
    """Put a ``docker`` into ``directory`` that runs this module under the interpreter running the test."""
    docker = directory / "docker"
    docker.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{Path(__file__).resolve()}" "$@"\n')
    docker.chmod(docker.stat().st_mode | stat.S_IXUSR)


def volume_directory(volume: str) -> Path:
    """Where the fake keeps the volume with this Docker name."""
    return Path(os.environ["FAKE_DOCKER_ROOT"]) / "volumes" / volume


def _unknown(arguments: list[str]) -> NoReturn:
    print(f"fake docker: no answer for: docker {' '.join(arguments)}", file=sys.stderr)
    sys.exit(_NOT_KNOWN)


def _compose_config(arguments: list[str]) -> None:
    project = arguments[arguments.index("-p") + 1]
    compose: dict[str, Any] = yaml.safe_load(_COMPOSE_FILE.read_text())
    postgres: dict[str, Any] = compose["services"]["postgres"]
    config = {
        "volumes": {key: {"name": f"{project}_{key}"} for key in compose["volumes"]},
        "services": {"postgres": {"image": postgres.get("image", "fake-postgres:1")}},
    }
    print(json.dumps(config))


def _inspect(arguments: list[str]) -> None:
    # `docker inspect -f '{{range .Mounts}}{{if eq .Name "VOLUME"}}{{.Destination}}{{end}}{{end}}' CONTAINER`
    named = re.search(r'eq \.Name "([^"]+)"', arguments[2])
    if named is None:
        _unknown(arguments)
    directory = volume_directory(named.group(1))
    directory.mkdir(parents=True, exist_ok=True)
    print(directory)


def _exec(arguments: list[str]) -> None:
    command = arguments[2:] if arguments[1] != "-i" else arguments[3:]
    if command[0] == "tar":
        os.execvp("tar", command)
    if command[0] == "sh" and "pg_dump" in command[-1]:
        sys.stdout.buffer.write(b"PGDMP fake dump\n")
        return
    if command[:2] == ["python", "-"]:
        # The in-container helper that takes a tarball of the directory it is given under a lock.
        os.execvp("tar", ["tar", "-cf", "-", "-C", command[2], "."])
    _unknown(arguments)


def _run(arguments: list[str]) -> None:
    """`docker run --rm [-i] --user 0 --entrypoint sh -v VOLUME:/v[:ro] IMAGE -c COMMAND`."""
    index, mount, entrypoint = 1, "", ""
    while arguments[index].startswith("-"):
        option = arguments[index]
        if option in _RUN_OPTIONS_WITH_A_VALUE:
            value = arguments[index + 1]
            if option == "-v":
                mount = value
            elif option == "--entrypoint":
                entrypoint = value
            index += 1
        elif option not in {"--rm", "-i"}:
            _unknown(arguments)
        index += 1
    if entrypoint != "sh" or not mount:
        _unknown(arguments)
    command = arguments[index + 1 :]  # after the image
    volume = mount.split(":")[0]
    host_directory = volume_directory(volume)
    host_directory.mkdir(parents=True, exist_ok=True)
    # The container's /v, wherever it stands as a word of the command.
    mapped = [
        re.sub(r"(?<![\w./-])/v(?=[\s/\"')]|$)", str(host_directory), word) for word in command
    ]
    os.execvp("sh", ["sh", *mapped])


def main(arguments: list[str]) -> None:
    match arguments:
        case ["info"] | ["image", "inspect", _]:
            return
        case ["compose", *_] if "config" in arguments:
            _compose_config(arguments)
        case ["ps", "-q", *filters]:
            labelled = [f for f in filters if f.startswith("label=com.docker.compose.service=")]
            if labelled:
                print("fake-" + labelled[0].rsplit("=", 1)[1])
        case ["inspect", "-f", *_]:
            _inspect(arguments)
        case ["exec", *_]:
            _exec(arguments)
        case ["volume", "inspect", volume]:
            sys.exit(0 if volume_directory(volume).is_dir() else 1)
        case ["volume", "create", *options]:
            volume_directory(options[-1]).mkdir(parents=True, exist_ok=True)
        case ["run", *_]:
            _run(arguments)
        case _:
            _unknown(arguments)


if __name__ == "__main__":
    main(sys.argv[1:])
