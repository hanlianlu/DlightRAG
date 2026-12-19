#!/usr/bin/env bash
# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
#
# Install, or update, the LaunchAgent that backs up to an external disk whenever that disk is connected
# (macOS only; docs/operations.md, Backup To An External Disk):
#
#   scripts/macos/install-backup-agent.sh <volume name>
#
# It can be run again at any time. It
#   - copies scripts/backup-to-disk.sh to ~/Library/Application Support/DlightRAGBackup/, the stable
#     copy launchd runs; the checkout is only where scripts/backup.sh is read from at run time,
#   - builds the launcher (backup-launcher.swift) there and signs it ad hoc, unless the installed one was
#     built from the same source: a rebuilt launcher loses its Full Disk Access grant,
#   - writes ~/Library/LaunchAgents/io.dlightrag.backup-to-disk.plist (StartOnMount; no schedule), and
#   - reloads the agent.
# The volume name is the disk's name in Finder. COMPOSE_PROJECT_NAME, when set here, is passed on to the
# backup (the default is the checkout folder's name, as for `make backup`).
#
# It does not grant Full Disk Access and does not run a backup.
set -euo pipefail

fail() {
    printf 'install-backup-agent: %s\n' "$*" >&2
    exit 1
}
say() { printf 'install-backup-agent: %s\n' "$*"; }

[ "$(uname -s)" = Darwin ] || fail "this installs a macOS LaunchAgent; on another system run 'make backup-disk' by hand"
volume_name="${1:-}"
[ -n "${volume_name}" ] && [ "$#" -eq 1 ] || fail "usage: scripts/macos/install-backup-agent.sh <volume name>"
case "${volume_name}" in */*) fail "the volume name is the disk's name, not a path (got '${volume_name}')" ;; esac

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
checkout="$(cd "${here}/../.." && pwd)"
[ -x "${checkout}/scripts/backup.sh" ] && [ -f "${checkout}/scripts/backup-to-disk.sh" ] || fail "${checkout} is not a DlightRAG checkout"
# A linked worktree can be removed, and the agent would then point at nothing.
[ -d "${checkout}/.git" ] || fail "${checkout} is a linked worktree or not a clone; run this from the main checkout"

label=io.dlightrag.backup-to-disk
app_dir="${HOME}/Library/Application Support/DlightRAGBackup"
agent_plist="${HOME}/Library/LaunchAgents/${label}.plist"
domain="gui/$(id -u)"

# Prints the template with each __NAME__ replaced by the XML-escaped value of PLIST_NAME in the environment.
# awk reads the value as it is: bash's ${text//pattern/value} treats quotes and & in the value differently
# between the bash 3.2 macOS ships and a newer one.
fill_template() { # fill_template TEMPLATE
    awk '
        function xml(text) { gsub(/&/, "\\&amp;", text); gsub(/</, "\\&lt;", text); gsub(/>/, "\\&gt;", text); return text }
        {
            out = ""; rest = $0
            while (match(rest, /__[A-Z_]+__/)) {
                name = "PLIST_" substr(rest, RSTART + 2, RLENGTH - 4)
                out = out substr(rest, 1, RSTART - 1) ((name in ENVIRON) ? xml(ENVIRON[name]) : substr(rest, RSTART, RLENGTH))
                rest = substr(rest, RSTART + RLENGTH)
            }
            print out rest
        }' "$1"
}

mkdir -p "${app_dir}" "${HOME}/Library/LaunchAgents"
work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT

# 1. The stable copy of the script. A running bash reads its script as it goes, so the copy is made beside
# the old one and renamed over it: a backup that is running keeps the file it started with.
cp "${checkout}/scripts/backup-to-disk.sh" "${app_dir}/.backup-to-disk.sh.new"
chmod 755 "${app_dir}/.backup-to-disk.sh.new"
mv -f "${app_dir}/.backup-to-disk.sh.new" "${app_dir}/backup-to-disk.sh"
say "script: ${app_dir}/backup-to-disk.sh"

# 2. The launcher, rebuilt only when its source changed.
launcher_built=0
if [ -x "${app_dir}/backup-launcher" ] && cmp -s "${here}/backup-launcher.swift" "${app_dir}/backup-launcher.swift"; then
    say "launcher: unchanged, so its Full Disk Access grant stays valid"
else
    command -v swiftc >/dev/null 2>&1 || fail "swiftc is not installed; run 'xcode-select --install'"
    swiftc -O "${here}/backup-launcher.swift" -o "${work}/backup-launcher"
    codesign -f -s - -i io.dlightrag.backup-launcher "${work}/backup-launcher"
    mv -f "${work}/backup-launcher" "${app_dir}/backup-launcher"
    cp "${here}/backup-launcher.swift" "${app_dir}/backup-launcher.swift"
    launcher_built=1
    say "launcher: built ${app_dir}/backup-launcher"
fi

# 3. The agent's plist, from the template.
PLIST_APP_DIR="${app_dir}" PLIST_VOLUME_NAME="${volume_name}" PLIST_CHECKOUT="${checkout}" \
    fill_template "${here}/${label}.plist" >"${work}/${label}.plist"
if [ -n "${COMPOSE_PROJECT_NAME:-}" ]; then
    plutil -insert EnvironmentVariables.COMPOSE_PROJECT_NAME -string "${COMPOSE_PROJECT_NAME}" "${work}/${label}.plist"
fi
plutil -lint "${work}/${label}.plist" >/dev/null || fail "the rendered plist is not valid"
mv -f "${work}/${label}.plist" "${agent_plist}"
say "agent: ${agent_plist}"

# 4. Reload it. bootout returns before the old job is gone, and a bootstrap right after it can fail with
# "Input/output error", so the bootstrap is tried again for a few seconds.
launchctl bootout "${domain}/${label}" >/dev/null 2>&1 || true
loaded=0
for _ in 1 2 3 4 5; do
    if launchctl bootstrap "${domain}" "${agent_plist}" 2>/dev/null; then
        loaded=1
        break
    fi
    sleep 1
done
[ "${loaded}" -eq 1 ] || launchctl bootstrap "${domain}" "${agent_plist}" || fail "launchctl could not load ${agent_plist}"
say "loaded ${label} for the disk named '${volume_name}'"

if [ "${launcher_built}" -eq 1 ]; then
    say "next: System Settings > Privacy & Security > Full Disk Access: add ${app_dir}/backup-launcher and switch it on"
fi
say "to try it once the disk is connected: launchctl kickstart ${domain}/${label}"
