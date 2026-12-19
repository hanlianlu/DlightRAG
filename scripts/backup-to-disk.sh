#!/usr/bin/env bash
# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
#
# Back up the Docker Compose deployment to an external disk, only while that disk is connected.
#
#   scripts/backup-to-disk.sh [--auto | --help]
#
#   (no argument)  back up now; refuse if the disk is not connected
#   --auto         for launchd (scripts/macos/): do nothing, quietly, unless the disk is mounted and the
#                  last successful backup is BACKUP_DISK_EVERY_DAYS or more old; if the disk is away and
#                  the last success is more than BACKUP_DISK_OVERDUE_DAYS old, post one notification a day;
#                  an unattended failure posts one notification a day
#
# Nothing here is scheduled. launchd starts `--auto` every time a volume mounts, and this script decides.
#
# The backup itself is scripts/backup.sh of the checkout, run with BACKUP_ROOT=<folder on the disk>,
# BACKUP_KEEP=<copies to keep> and, unless BACKUP_DISK_WITH_KEYRING=1, BACKUP_EXCLUDE_KEYRING=1: a disk that
# is carried about is not trusted with the key ring, which opens the sealed model keys. The only things
# this script ever deletes are inside the target folder: backup.sh's own retention of old backups, and the
# unfinished folder an interrupted backup leaves.
#
# Environment (docs/operations.md, Backup To An External Disk):
#   BACKUP_DISK_VOLUME_NAME   the disk's volume name; required, there is no default
#   BACKUP_DISK_MOUNT         where it mounts (default /Volumes/<volume name>)
#   BACKUP_DISK_DIR           the target folder, inside the volume (default <mount>/DlightRAGBackup)
#   BACKUP_DISK_EVERY_DAYS    back up when the last success is this old (default 7)
#   BACKUP_DISK_OVERDUE_DAYS  notify that the backup is overdue after this many days (default 10)
#   BACKUP_DISK_KEEP          copies to keep on the disk, at least 1 (default 2)
#   BACKUP_DISK_MIN_FREE_GB   refuse when the volume has less free space than this (default 20)
#   BACKUP_DISK_WITH_KEYRING  1 puts the key ring into the backup (default: left out)
#   BACKUP_DISK_STATE_DIR     this machine's state (default ~/Library/Application Support/DlightRAGBackup)
#   BACKUP_DISK_CHECKOUT      the checkout to back up (default: the one this script is in)
#   BACKUP_DISK_NOTIFY_CMD    an executable that takes the message (default: a macOS notification)
set -euo pipefail
umask 077
# launchd starts jobs with the PATH its plist names; these are what a Mac with Docker Desktop and Homebrew has.
export PATH="$PATH:/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"

# ---------------------------------------------------------------- background priority
#
# Run at nice 10 with the background QoS (taskpolicy -b: low CPU and disk priority), so the copy never
# competes with interactive work. BACKUP_DISK_BACKGROUND marks the second start.

if [ -z "${BACKUP_DISK_BACKGROUND:-}" ] && [ "${1:-}" != "--help" ] && [ "${1:-}" != "-h" ] &&
    [ -x /usr/sbin/taskpolicy ]; then
    export BACKUP_DISK_BACKGROUND=1
    exec /usr/bin/nice -n 10 /usr/sbin/taskpolicy -b "${BASH}" "$0" "$@"
fi

# ---------------------------------------------------------------- arguments

AUTO=0
case "${1:-}" in
"") ;;
--auto) AUTO=1 ;;
-h | --help)
    awk 'NR > 3 && /^#/ { sub(/^# ?/, ""); print; next } NR > 3 { exit }' "$0"
    exit 0
    ;;
*)
    echo "unknown argument: $1 (try --help)" >&2
    exit 2
    ;;
esac

# ---------------------------------------------------------------- configuration

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="${BACKUP_DISK_STATE_DIR:-${HOME}/Library/Application Support/DlightRAGBackup}"
NOTIFY_CMD="${BACKUP_DISK_NOTIFY_CMD:-}" # default: osascript; tests set an executable taking the message
LOCAL_STATE="${STATE_DIR}/state"
LOCK="${STATE_DIR}/lock"
# The plist (scripts/macos/) sends launchd's output here.
LAUNCHD_LOG="${STATE_DIR}/launchd.log"

# Set by load_config.
VOLUME_NAME="" VOLUME="" DEST="" LOG="" DISK_STATE=""
EVERY_DAYS="" OVERDUE_DAYS="" KEEP="" MIN_FREE_GB="" CHECKOUT="" EXCLUDE_KEYRING=1

log_to_disk=0 # only once the volume is known to be the disk: a folder left under /Volumes is not it
log() {
    local line
    line="$(date '+%Y-%m-%d %H:%M:%S') $*"
    echo "${line}" >&2
    if [ "${log_to_disk}" -eq 1 ]; then
        echo "${line}" >>"${LOG}"
    fi
}

die() {
    log "FAILED: $*"
    exit 1
}

have_lock=0
on_exit() {
    local rc=$?
    if [ "${have_lock}" -eq 1 ]; then
        rm -rf "${LOCK}"
    fi
    if [ "${rc}" -ne 0 ]; then
        log "the backup to the disk did not complete (exit ${rc})"
        # An unattended run must not fail silently.
        if [ "${AUTO}" -eq 1 ]; then
            maybe_notify_failed
        fi
    fi
}
trap on_exit EXIT

whole_number() { # whole_number NAME VALUE MINIMUM
    case "$2" in '' | *[!0-9]*) die "$1 must be a whole number (got '$2')" ;; esac
    [ "$2" -ge "$3" ] || die "$1 must be at least $3 (got '$2')"
}

load_config() {
    VOLUME_NAME="${BACKUP_DISK_VOLUME_NAME:-}"
    [ -n "${VOLUME_NAME}" ] || die "BACKUP_DISK_VOLUME_NAME is not set; name the disk's volume (docs/operations.md, Backup To An External Disk)"
    case "${VOLUME_NAME}" in */*) die "BACKUP_DISK_VOLUME_NAME must be a volume name, not a path (got '${VOLUME_NAME}')" ;; esac
    VOLUME="${BACKUP_DISK_MOUNT:-/Volumes/${VOLUME_NAME}}"
    DEST="${BACKUP_DISK_DIR:-${VOLUME}/DlightRAGBackup}"
    # The target folder is inside the volume, strictly: the volume's root is not a place for backups.
    case "${DEST}" in
    "${VOLUME}"/*) ;;
    *) die "the target folder ${DEST} is not inside ${VOLUME}" ;;
    esac
    case "/${DEST}/" in */../*) die "the target folder ${DEST} must not contain '..'" ;; esac
    LOG="${DEST}/backup.log"
    DISK_STATE="${DEST}/state"

    EVERY_DAYS="${BACKUP_DISK_EVERY_DAYS:-7}"
    OVERDUE_DAYS="${BACKUP_DISK_OVERDUE_DAYS:-10}"
    KEEP="${BACKUP_DISK_KEEP:-2}"
    MIN_FREE_GB="${BACKUP_DISK_MIN_FREE_GB:-20}"
    whole_number BACKUP_DISK_EVERY_DAYS "${EVERY_DAYS}" 0
    whole_number BACKUP_DISK_OVERDUE_DAYS "${OVERDUE_DAYS}" 0
    whole_number BACKUP_DISK_KEEP "${KEEP}" 1
    whole_number BACKUP_DISK_MIN_FREE_GB "${MIN_FREE_GB}" 0

    case "${BACKUP_DISK_WITH_KEYRING:-0}" in
    0) EXCLUDE_KEYRING=1 ;;
    1) EXCLUDE_KEYRING=0 ;;
    *) die "BACKUP_DISK_WITH_KEYRING must be 0 or 1 (got '${BACKUP_DISK_WITH_KEYRING}')" ;;
    esac
    CHECKOUT="${BACKUP_DISK_CHECKOUT:-$(cd "${script_dir}/.." && pwd)}"
}

# ---------------------------------------------------------------- the disk

# Prints why the disk cannot be used, or nothing if it can.
volume_problem() {
    local info mount_point volume_name
    [ -d "${VOLUME}" ] || {
        echo "${VOLUME} does not exist; is the disk connected?"
        return 0
    }
    if ! command -v diskutil >/dev/null 2>&1; then
        # Not macOS, where only a manual run is meant to happen: the mount table is what there is to ask,
        # and a volume's name is not in it.
        mountpoint -q "${VOLUME}" 2>/dev/null || echo "${VOLUME} is not a mounted volume"
        return 0
    fi
    # A leftover folder under /Volumes on the internal disk is not a mount: ask diskutil.
    info="$(diskutil info "${VOLUME}" 2>/dev/null || true)"
    mount_point="$(printf '%s\n' "${info}" | sed -n 's/^ *Mount Point: *//p' | head -n 1)"
    volume_name="$(printf '%s\n' "${info}" | sed -n 's/^ *Volume Name: *//p' | head -n 1)"
    [ "${mount_point}" = "${VOLUME}" ] || {
        echo "${VOLUME} is not a mounted volume (diskutil says mount point '${mount_point}')"
        return 0
    }
    [ "${volume_name}" = "${VOLUME_NAME}" ] || echo "the volume at ${VOLUME} is named '${volume_name}', expected '${VOLUME_NAME}'"
}

# ---------------------------------------------------------------- state and notifications

# The time of the last success is kept on the disk and in STATE_DIR, so that "overdue" is known while
# the disk is away.
read_epoch() { sed -n 's/^epoch=\([0-9]*\)$/\1/p' "$1" 2>/dev/null | head -n 1 || true; }

write_state() { # write_state BACKUP_NAME
    local file tmp
    for file in "${DISK_STATE}" "${LOCAL_STATE}"; do
        mkdir -p "$(dirname "${file}")"
        tmp="${file}.tmp"
        printf 'epoch=%s\nbackup=%s\ntime=%s\n' "$(date +%s)" "$1" "$(date '+%Y-%m-%dT%H:%M:%S%z')" >"${tmp}"
        mv -f "${tmp}" "${file}"
    done
}

last_success_epoch() { # prints the newest epoch on record, or nothing
    local best="" epoch file
    for file in "${LOCAL_STATE}" "${DISK_STATE}"; do
        epoch="$(read_epoch "${file}")"
        if [ -n "${epoch}" ] && { [ -z "${best}" ] || [ "${epoch}" -gt "${best}" ]; }; then
            best="${epoch}"
        fi
    done
    printf '%s' "${best}"
}

# True if a backup is due: none on record, or the last is EVERY_DAYS or more old.
backup_due() {
    local last
    last="$(last_success_epoch)"
    [ -z "${last}" ] || [ $(($(date +%s) - last)) -ge $((EVERY_DAYS * 86400)) ]
}

notify() {
    if [ -n "${NOTIFY_CMD}" ]; then
        "${NOTIFY_CMD}" "$1" || true
    else
        # The message is an argument of the script, never part of it.
        osascript -e 'on run argv' -e 'display notification (item 1 of argv) with title "DlightRAG backup"' \
            -e 'end run' "$1" >/dev/null 2>&1 || true
    fi
}

auto_log() {
    mkdir -p "${STATE_DIR}"
    echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >>"${STATE_DIR}/auto.log"
}

# Posts MESSAGE unless the notification kept in STATE_DIR/MARKER went out today.
notify_once_a_day() { # notify_once_a_day MARKER MESSAGE LOG_LINE
    local today
    today="$(date +%F)"
    [ "$(cat "${STATE_DIR}/$1" 2>/dev/null || true)" != "${today}" ] || return 0
    notify "$2"
    mkdir -p "${STATE_DIR}"
    echo "${today}" >"${STATE_DIR}/$1"
    auto_log "notified: $3"
}

# The disk is away and the last backup is old.
maybe_notify_overdue() { # maybe_notify_overdue LAST_EPOCH
    [ -n "$1" ] || return 0
    [ $(($(date +%s) - $1)) -gt $((OVERDUE_DAYS * 86400)) ] || return 0
    notify_once_a_day last-overdue-notified "DlightRAG backup is overdue - connect ${VOLUME_NAME}" \
        "the last backup is more than ${OVERDUE_DAYS} days old and the disk is not connected"
}

# An unattended backup failed.
maybe_notify_failed() {
    notify_once_a_day last-failed-notified "DlightRAG backup failed - see ${LAUNCHD_LOG}" \
        "the unattended backup failed"
}

# ---------------------------------------------------------------- the target folder

# The finished backups in the target folder, oldest first: the dated folders with a manifest that
# backup.sh writes, and nothing else.
finished_backups() {
    local folder
    for folder in "${DEST}"/*; do
        if [ -d "${folder}" ] && [ ! -L "${folder}" ] && [ -f "${folder}/manifest.txt" ] &&
            [[ "${folder##*/}" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{4}Z$ ]]; then
            echo "${folder##*/}"
        fi
    done | sort
}

# A backup that was cut short (the disk pulled out, a power cut) leaves its work folder behind, and
# backup.sh only removes the one of its own run. Called with the lock held, so no run is writing one.
remove_unfinished() {
    local leftover
    for leftover in "${DEST}"/*.partial "${DEST}"/*.partial.manifest; do
        [ -e "${leftover}" ] && [ ! -L "${leftover}" ] || continue
        [[ "${leftover##*/}" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{4}Z\.partial(\.manifest)?$ ]] || continue
        log "removing ${leftover##*/}, left by an interrupted backup"
        rm -rf -- "${leftover}"
    done
}

# ---------------------------------------------------------------- main

# Takes the lock; returns 1 if a backup is already running.
take_lock() {
    local holder
    mkdir -p "${STATE_DIR}"
    if ! mkdir "${LOCK}" 2>/dev/null; then
        holder="$(cat "${LOCK}/pid" 2>/dev/null || true)"
        if [ -n "${holder}" ] && kill -0 "${holder}" 2>/dev/null; then
            return 1
        fi
        log "removing a stale lock"
        rm -rf "${LOCK}"
        mkdir "${LOCK}" || die "cannot take the lock ${LOCK}"
    fi
    have_lock=1
    echo $$ >"${LOCK}/pid"
}

main() {
    load_config

    if [ "${AUTO}" -eq 1 ]; then
        # Every "nothing to do" path ends here with exit 0 and no log.
        if [ -n "$(volume_problem)" ]; then
            maybe_notify_overdue "$(last_success_epoch)"
            return 0
        fi
        backup_due || return 0
    else
        local problem
        problem="$(volume_problem)"
        [ -z "${problem}" ] || die "${problem}"
    fi

    [ -x "${CHECKOUT}/scripts/backup.sh" ] || die "${CHECKOUT} has no scripts/backup.sh; set BACKUP_DISK_CHECKOUT to the checkout"
    mkdir -p "${DEST}"
    chmod 700 "${DEST}" 2>/dev/null || true # a no-op on a volume that keeps no owners (exFAT)
    log_to_disk=1

    if ! take_lock; then
        # A run that is already going is not an error for launchd, which may start this on every mount.
        [ "${AUTO}" -eq 0 ] || return 0
        die "another backup to the disk is running"
    fi
    # Another run may have finished between the first check and the lock.
    if [ "${AUTO}" -eq 1 ]; then backup_due || return 0; fi

    local free_gb
    free_gb="$(df -Pk "${VOLUME}" | awk 'NR == 2 { print int($4 / 1048576) }')"
    [ "${free_gb}" -ge "${MIN_FREE_GB}" ] || die "not enough free space on ${VOLUME}: ${free_gb} GB free, at least ${MIN_FREE_GB} GB needed"

    remove_unfinished
    log "start$([ "${AUTO}" -eq 1 ] && echo ' (auto)'): ${CHECKOUT} -> ${DEST}"
    # Keep the Mac awake while the script runs (it ends with the script).
    if command -v caffeinate >/dev/null; then
        caffeinate -i -w $$ >/dev/null 2>&1 &
    fi

    local status=0
    BACKUP_ROOT="${DEST}" BACKUP_KEEP="${KEEP}" BACKUP_EXCLUDE_KEYRING="${EXCLUDE_KEYRING}" \
        "${CHECKOUT}/scripts/backup.sh" 2>&1 | tee -a "${LOG}" || status=$?
    [ "${status}" -eq 0 ] || die "scripts/backup.sh failed (exit ${status})"

    local name
    name="$(finished_backups | tail -n 1)"
    [ -n "${name}" ] || die "scripts/backup.sh finished but ${DEST} holds no finished backup"
    write_state "${name}"
    log "backup ${name} complete; $(finished_backups | wc -l | tr -d ' ') kept, $(df -Ph "${VOLUME}" | awk 'NR == 2 { print $4 }') free on ${VOLUME}"
}

main
