#!/usr/bin/env bash
# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
#
# Back up everything the Docker Compose deployment keeps outside git, from the running stack, into
# one folder: ${BACKUP_ROOT:-~/dlightrag-backups}/<UTC date and time>/. Nothing is rebuilt,
# restarted or stopped; every archive is read through `docker exec` in a container that already
# mounts the volume.
#
#   postgres_data.dump                         pg_dump --format=custom of the database (one snapshot)
#   <volume key>.tar.gz                    one tarball per application volume, named by its key in
#                                          docker-compose.yml (dlightrag_data, ...)
#   manifest.txt                           SHA-256 and size of each file; restore checks them first
#
# The secrets file .env is not copied: move it to the new machine by hand, through a secure channel.
# The key ring connection-keyring.json is in the working-directory tarball unless BACKUP_EXCLUDE_KEYRING=1
# leaves it out, for a backup that goes to storage the owner does not control (an external disk that is
# carried about); the database then restores with its Connections sealed until the keys are entered again.
# `scripts/restore.sh` (make restore BACKUP=<folder>) puts a backup back into a fresh checkout's
# volumes. docs/operations.md (Backup And Moving To Another Machine) is the procedure.
#
# Overrides: COMPOSE_PROJECT_NAME (default: the checkout's directory name, as Compose derives it),
# BACKUP_ROOT, BACKUP_KEEP (keep the newest N backups and delete older ones; default 0 keeps all),
# BACKUP_EXCLUDE_KEYRING (1 leaves the key ring out of the working-directory tarball; default 0).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"

say() { printf 'backup: %s\n' "$*"; }
fail() {
    printf 'backup: %s\n' "$*" >&2
    exit 1
}

# Compose's own default project name: the directory's name, lower-cased, without other characters.
default_project="$(basename "${root}" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9_-')"
project="${COMPOSE_PROJECT_NAME:-${default_project}}"
# The Docker name Compose gives a volume: the project's prefix and its key, or the explicit `name:`
# of the three a sandbox mounts, which is the project's name and a hyphen.
volume_name() { # volume_name KEY
    docker compose -p "${project}" -f "${root}/docker-compose.yml" config --format json |
        python3 -c 'import json, sys; print(json.load(sys.stdin)["volumes"][sys.argv[1]]["name"])' "$1"
}
backup_root="${BACKUP_ROOT:-${HOME}/dlightrag-backups}"
keep="${BACKUP_KEEP:-0}"
case "${keep}" in '' | *[!0-9]*) fail "BACKUP_KEEP must be a whole number (got '${keep}')" ;; esac
exclude_keyring="${BACKUP_EXCLUDE_KEYRING:-0}"
case "${exclude_keyring}" in 0 | 1) ;; *) fail "BACKUP_EXCLUDE_KEYRING must be 0 or 1 (got '${exclude_keyring}')" ;; esac
# The key ring (src/dlightrag/engine/credential_cipher.py KEYRING_FILE) sits at the root of the
# working directory, with the temporary file its writer names after it and any copy kept beside it.
keyring_file=connection-keyring.json

command -v docker >/dev/null 2>&1 || fail "docker is not on PATH"
docker info >/dev/null 2>&1 || fail "the Docker daemon is not reachable; start Docker Desktop first"
if command -v sha256sum >/dev/null 2>&1; then
    sha256() { sha256sum "$1" | cut -d' ' -f1; }
else
    sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }
fi

running_container() { # running_container SERVICE
    docker ps -q \
        --filter "label=com.docker.compose.project=${project}" \
        --filter "label=com.docker.compose.service=$1" | head -n 1
}

mount_of() { # mount_of CONTAINER VOLUME: where the container mounts the named volume
    docker inspect -f "{{range .Mounts}}{{if eq .Name \"$2\"}}{{.Destination}}{{end}}{{end}}" "$1"
}

api="$(running_container dlightrag-api)"
pg="$(running_container postgres)"
[ -n "${api}" ] || fail "no running dlightrag-api container in Compose project '${project}'; back up from the running stack (set COMPOSE_PROJECT_NAME if the project has another name)"
[ -n "${pg}" ] || fail "no running postgres container in Compose project '${project}'"

stamp="$(date -u +%Y-%m-%dT%H%MZ)"
dest="${backup_root}/${stamp}"
work="${dest}.partial"
[ ! -e "${dest}" ] || fail "${dest} already exists; wait a minute and run it again"

umask 077
mkdir -p "${backup_root}"
rm -rf "${work}"
mkdir "${work}"
finished=0
cleanup() { [ "${finished}" -eq 1 ] || rm -rf "${work}"; }
trap cleanup EXIT

# tar exits 1 when a file changed while it was read (a Run writing its workspace): the archive is
# still whole, so that is reported and kept; 2 and above are failures.
check_tar() { # check_tar WHAT DOCKER_STATUS GZIP_STATUS
    [ "$3" -eq 0 ] || fail "$1: gzip failed (exit $3)"
    case "$2" in
    0) ;;
    1) say "$1: a file changed while it was read; the archive holds the version tar saw" ;;
    *) fail "$1: tar failed (exit $2)" ;;
    esac
}

archive_volume() { # archive_volume KEY [TAR_OPTION...]: tar one application volume from the API container
    local key="$1" volume path
    shift
    volume="$(volume_name "${key}")"
    path="$(mount_of "${api}" "${volume}")"
    [ -n "${path}" ] || fail "the API container does not mount ${volume}"
    say "archiving ${volume} (${path})"
    set +e
    docker exec "${api}" tar -cf - "$@" -C "${path}" . | gzip -6 >"${work}/${key}.tar.gz"
    local status=("${PIPESTATUS[@]}")
    set -e
    check_tar "${volume}" "${status[0]}" "${status[1]}"
}

# -- PostgreSQL: one consistent snapshot ------------------------------------------------------
pg_volume="$(volume_name postgres_data)"
[ -n "$(mount_of "${pg}" "${pg_volume}")" ] || fail "the postgres container does not mount ${pg_volume}"
say "dumping the PostgreSQL database (pg_dump, custom format)"
# The user and database are the container's own; they are expanded inside it and never printed.
# shellcheck disable=SC2016
docker exec "${pg}" sh -c 'exec pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" --format=custom' \
    >"${work}/postgres_data.dump" || fail "pg_dump failed"

# -- application volumes ------------------------------------------------------------------------
for key in dlightrag_data dlightrag_agent_workspaces dlightrag_owner_skills; do
    if [ "${key}" = dlightrag_data ] && [ "${exclude_keyring}" = 1 ]; then
        say "leaving the key ring ${keyring_file} out of the working-directory tarball"
        archive_volume "${key}" "--exclude=./${keyring_file}*" "--exclude=./.${keyring_file}.*"
    else
        archive_volume "${key}"
    fi
done


# -- manifest -----------------------------------------------------------------------------------
say "writing the manifest"
{
    printf '# DlightRAG backup, created %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf '# Compose project: %s; code: %s\n' "${project}" "$(git rev-parse HEAD 2>/dev/null || echo unknown)"
    printf '# NOT included: the secrets file .env. Move it to the new machine by hand, through a secure\n'
    printf '# channel; never put it next to this folder in shared storage.\n'
    if [ "${exclude_keyring}" = 1 ]; then
        printf '# NOT included: the key ring %s (BACKUP_EXCLUDE_KEYRING=1). A database restored from this\n' "${keyring_file}"
        printf '# folder keeps its Connections but cannot open them until an administrator enters the keys\n'
        printf '# again, or the ring file is put back into the working directory.\n'
    fi
    printf '# Restore into a fresh checkout: make restore BACKUP=<this folder> (docs/operations.md).\n'
    printf '# sha256 bytes file\n'
    for file in "${work}"/*; do
        printf '%s %s %s\n' "$(sha256 "${file}")" "$(wc -c <"${file}" | tr -d ' ')" "$(basename "${file}")"
    done
} >"${work}.manifest"
mv "${work}.manifest" "${work}/manifest.txt"

mv "${work}" "${dest}"
finished=1
say "done: ${dest}"
grep -v '^#' "${dest}/manifest.txt" | while read -r _ bytes file; do
    say "  $(printf '%12s' "${bytes}") bytes  ${file}"
done
say "the secrets file .env is not in the backup; move it by hand"
[ "${exclude_keyring}" -eq 0 ] || say "the key ring ${keyring_file} is not in the backup either (BACKUP_EXCLUDE_KEYRING=1)"

# -- retention ----------------------------------------------------------------------------------
if [ "${keep}" -gt 0 ]; then
    # Only finished backups this script wrote: a dated folder with a manifest.
    old="$(find "${backup_root}" -mindepth 1 -maxdepth 1 -type d \
        -name '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9][0-9][0-9]Z' \
        -exec test -f '{}/manifest.txt' ';' -print | sort -r | tail -n +"$((keep + 1))")"
    if [ -n "${old}" ]; then
        while IFS= read -r folder; do
            say "BACKUP_KEEP=${keep}: deleting the older backup ${folder}"
            rm -rf "${folder}"
        done <<<"${old}"
    fi
fi
