#!/usr/bin/env bash
# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
#
# Restore a backup that scripts/backup.sh wrote into the Docker volumes of this checkout's Compose
# project, typically on a new machine before its first `docker compose up`:
#
#   scripts/restore.sh <backup folder>          (make restore BACKUP=<backup folder>)
#
# It first checks the SHA-256 and size of every file the backup's manifest lists, and refuses to
# write into a volume that already holds data unless FORCE=1, which empties that volume first. It
# refuses outright while a running container uses one of the volumes. Each <key>.tar.gz goes into
# the volume <project>_<key>; postgres_data.dump is restored with pg_restore into the PostgreSQL volume,
# through a temporary PostgreSQL container that initialises it with the user, password and database
# of .env, exactly as the Compose service would. Volumes are created with Compose's labels, so the
# next `docker compose up` adopts them. A backup taken with BACKUP_EXCLUDE_KEYRING=1 (the one
# `make backup-disk` writes) has no key ring in its working-directory tarball: it restores like any
# other, and the run ends by saying what that leaves (the Connections cannot be opened until the keys
# are entered again or the ring is put back).
#
# Needs: the copied .env (ENV_FILE overrides the path) and the PostgreSQL image the Compose
# service names, built by `docker compose build postgres` (PG_IMAGE overrides it).
# COMPOSE_PROJECT_NAME picks the project, as for Compose itself; a throwaway name restores beside
# a live deployment to test a backup (every volume, the three a sandbox mounts included, is named
# from the project, so none reaches the live one), and those volumes are then removed with
# `docker volume rm`.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"

say() { printf 'restore: %s\n' "$*"; }
fail() {
    printf 'restore: %s\n' "$*" >&2
    exit 1
}

backup="${1:-}"
[ -n "${backup}" ] || fail "usage: make restore BACKUP=<backup folder> [FORCE=1]"
backup="${backup/#\~/${HOME}}" # zsh leaves the ~ of `make restore BACKUP=~/...` as it is
[ -d "${backup}" ] || fail "${backup} is not a folder"
backup="$(cd "${backup}" && pwd)"
manifest="${backup}/manifest.txt"
[ -f "${manifest}" ] || fail "${backup} has no manifest.txt; it is not a finished backup"

default_project="$(basename "${root}" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9_-')"
project="${COMPOSE_PROJECT_NAME:-${default_project}}"
case "${project}" in *_*) fail "the Compose project name '${project}' has an underscore, and the volumes a sandbox mounts are named from it, which accept none; set COMPOSE_PROJECT_NAME to a name with hyphens" ;; esac
# The Docker name Compose gives a volume: the project's prefix and its key, or the explicit `name:`
# of the three a sandbox mounts, which is the project's name and a hyphen.
volume_name() { # volume_name KEY
    docker compose -p "${project}" -f "${root}/docker-compose.yml" config --format json |
        python3 -c 'import json, sys; print(json.load(sys.stdin)["volumes"][sys.argv[1]]["name"])' "$1"
}
force="${FORCE:-0}"
env_file="${ENV_FILE:-${root}/.env}"
# The image the Compose postgres service runs, so a restore initialises the same major's cluster.
pg_image="${PG_IMAGE:-$(docker compose -p "${project}" -f "${root}/docker-compose.yml" config --format json |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["services"]["postgres"]["image"])')}"

command -v docker >/dev/null 2>&1 || fail "docker is not on PATH"
docker info >/dev/null 2>&1 || fail "the Docker daemon is not reachable; start Docker Desktop first"
docker image inspect "${pg_image}" >/dev/null 2>&1 || fail "the image ${pg_image} is missing; run 'docker compose build postgres' first"
[ -f "${env_file}" ] || fail "${env_file} is missing; copy the deployment's .env here first (it is never in a backup)"
if command -v sha256sum >/dev/null 2>&1; then
    sha256() { sha256sum "$1" | cut -d' ' -f1; }
else
    sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }
fi

# -- 1. every file is whole ---------------------------------------------------------------------
say "verifying ${backup}"
files=()
while read -r digest bytes file; do
    case "${file}" in '' | */* | .*) fail "manifest.txt lists an unexpected name: '${file}'" ;; esac
    [ -f "${backup}/${file}" ] || fail "${file} is listed in the manifest but missing"
    [ "$(wc -c <"${backup}/${file}" | tr -d ' ')" = "${bytes}" ] || fail "${file}: size differs from the manifest"
    [ "$(sha256 "${backup}/${file}")" = "${digest}" ] || fail "${file}: SHA-256 differs from the manifest"
    files+=("${file}")
done < <(grep -v '^#' "${manifest}")
[ "${#files[@]}" -gt 0 ] || fail "manifest.txt lists no files"
for path in "${backup}"/*; do
    name="$(basename "${path}")"
    [ "${name}" = manifest.txt ] && continue
    grep -qxF "${name}" < <(printf '%s\n' "${files[@]}") || fail "${name} is in the folder but not in the manifest"
done
say "all ${#files[@]} files match the manifest"

# -- 2. which volume each file goes to, and whether that is allowed -----------------------------
volume_of() { # volume_of FILE
    case "$1" in
    postgres_data.dump) volume_name postgres_data ;;
    *.tar.gz) volume_name "${1%.tar.gz}" ;;
    *) fail "$1: no volume restores from this kind of file" ;;
    esac
}

# Runs a throwaway container from the PostgreSQL image with the volume at /v; it has sh and tar.
in_volume() { # in_volume VOLUME COMMAND...
    local volume="$1"
    shift
    docker run --rm -i --user 0 --entrypoint sh -v "${volume}:/v" "${pg_image}" -c "$@"
}

is_empty() { # is_empty VOLUME
    # shellcheck disable=SC2016 # expanded by the container's shell
    docker run --rm --entrypoint sh -v "$1:/v:ro" "${pg_image}" -c '[ -z "$(ls -A /v)" ]'
}

refusals=()
for file in "${files[@]}"; do
    volume="$(volume_of "${file}")"
    users="$(docker ps -q --filter "volume=${volume}")"
    [ -z "${users}" ] || refusals+=("${volume} is in use by a running container; stop the stack first (docker compose stop)")
    if docker volume inspect "${volume}" >/dev/null 2>&1 && ! is_empty "${volume}"; then
        if [ "${force}" = 1 ]; then
            say "${volume} holds data; FORCE=1, so it is emptied first"
        else
            refusals+=("${volume} already holds data; set FORCE=1 to replace it")
        fi
    fi
done
if [ "${#refusals[@]}" -gt 0 ]; then
    for refusal in "${refusals[@]}"; do printf 'restore: %s\n' "${refusal}" >&2; done
    fail "nothing was changed"
fi

prepare_volume() { # prepare_volume VOLUME KEY: exists with Compose's labels, and is empty
    local volume="$1" key="$2"
    if ! docker volume inspect "${volume}" >/dev/null 2>&1; then
        docker volume create \
            --label "com.docker.compose.project=${project}" \
            --label "com.docker.compose.volume=${key}" \
            "${volume}" >/dev/null
    fi
    in_volume "${volume}" 'find /v -mindepth 1 -delete'
}

# -- 3. the volume tarballs ---------------------------------------------------------------------
keyring_file=connection-keyring.json # src/dlightrag/engine/credential_cipher.py KEYRING_FILE
ring_missing=0
for file in "${files[@]}"; do
    case "${file}" in *.tar.gz) ;; *) continue ;; esac
    volume="$(volume_of "${file}")"
    say "restoring ${volume}"
    prepare_volume "${volume}" "${file%.tar.gz}"
    in_volume "${volume}" 'tar -xzf - -C /v --numeric-owner --same-permissions' <"${backup}/${file}"
    # The working directory is where the key ring lives; a backup may have left it out on purpose.
    if [ "${file}" = dlightrag_data.tar.gz ] && ! in_volume "${volume}" "[ -e /v/${keyring_file} ]" </dev/null; then
        ring_missing=1
    fi
done

# -- 4. PostgreSQL ------------------------------------------------------------------------------
if grep -qxF postgres_data.dump < <(printf '%s\n' "${files[@]}"); then
    volume="$(volume_of postgres_data.dump)"
    say "restoring ${volume}"

    # The deployment's database settings, read from .env as Compose interpolates them; the values
    # are passed to Docker by name from this process's environment, never on a command line.
    env_value() { # env_value KEY DEFAULT
        local line value
        line="$(grep -E "^[[:space:]]*(export[[:space:]]+)?$1=" "${env_file}" | tail -n 1 || true)"
        value="${line#*=}"
        value="${value%$'\r'}"
        case "${value}" in \"*\") value="${value:1:${#value}-2}" ;; \'*\') value="${value:1:${#value}-2}" ;; esac
        printf '%s' "${value:-$2}"
    }
    POSTGRES_USER="$(env_value DLIGHTRAG_STORAGE__POSTGRES__USER dlightrag)"
    POSTGRES_PASSWORD="$(env_value DLIGHTRAG_STORAGE__POSTGRES__PASSWORD dlightrag)"
    POSTGRES_DB="$(env_value DLIGHTRAG_STORAGE__POSTGRES__DATABASE dlightrag)"
    export POSTGRES_USER POSTGRES_PASSWORD POSTGRES_DB

    prepare_volume "${volume}" postgres_data
    container="${project}-restore-postgres"
    docker rm -f "${container}" >/dev/null 2>&1 || true
    stop_postgres() { docker rm -f "${container}" >/dev/null 2>&1 || true; }
    trap stop_postgres EXIT
    docker run -d --name "${container}" \
        -e POSTGRES_USER -e POSTGRES_PASSWORD -e POSTGRES_DB \
        -v "${volume}:/var/lib/postgresql" --shm-size 1g \
        "${pg_image}" postgres -c shared_preload_libraries=pg_textsearch,pg_jieba >/dev/null

    # The image's first start initialises the cluster with a server on the socket only, then
    # restarts it; TCP answers only once the real server is up.
    waited=0
    until docker exec "${container}" pg_isready -q -h 127.0.0.1 -U "${POSTGRES_USER}" -d "${POSTGRES_DB}"; do
        [ "${waited}" -lt 180 ] || {
            docker logs --tail 20 "${container}" >&2 || true
            fail "the temporary PostgreSQL did not come up within 180s"
        }
        sleep 2
        waited=$((waited + 2))
    done

    dumped_db="$(docker exec -i "${container}" pg_restore --list <"${backup}/postgres_data.dump" | sed -n 's/^;[[:space:]]*dbname: //p' | head -n 1)"
    [ "${dumped_db}" = "${POSTGRES_DB}" ] || fail "the dump is of database '${dumped_db}', but .env names '${POSTGRES_DB}'"

    # The new cluster's own copy of the database (made by the image from init.sql) gives way to
    # the dump's, which pg_restore --create makes with the dump's settings and owner.
    docker exec -i "${container}" psql -q -h 127.0.0.1 -U "${POSTGRES_USER}" -d postgres \
        -v ON_ERROR_STOP=1 -v db="${POSTGRES_DB}" <<'SQL'
DROP DATABASE IF EXISTS :"db" WITH (FORCE);
SQL
    docker exec -i "${container}" pg_restore -h 127.0.0.1 -U "${POSTGRES_USER}" -d postgres \
        --create --exit-on-error <"${backup}/postgres_data.dump" || fail "pg_restore failed"
    docker exec "${container}" vacuumdb -q -h 127.0.0.1 -U "${POSTGRES_USER}" -d "${POSTGRES_DB}" --analyze-only
    docker stop --time 60 "${container}" >/dev/null
    stop_postgres
    trap - EXIT
fi

say "done: the volumes of Compose project '${project}' hold the backup"
if [ "${ring_missing}" -eq 1 ]; then
    say "the backup has no key ring (${keyring_file}): the restored database keeps its Connections but cannot open them."
    say "  Every one reads sealed_unreadable (/health says models: sealed_unreadable) and Runs that need a model defer, until an"
    say "  administrator enters the keys again (Settings, or dlightrag-models apply) or the ring file is put back into the working directory."
fi
say "next: docker compose up -d"
