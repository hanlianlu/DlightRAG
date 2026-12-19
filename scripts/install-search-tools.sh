#!/usr/bin/env bash
# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
#
# Install the Agent's search tools, ripgrep and fd, at the Dockerfile's pins into DIR (default
# .search-tools): DIR/bin/rg and DIR/bin/fd. The versions and the SHA-256 of each archive are the
# Dockerfile's own `ARG` lines, so CI tests the tools the image ships and cannot drift from them.
# Linux only, on the image's two architectures (the Dockerfile pins no other archive); a
# development machine installs both from its package manager (`brew install ripgrep fd`). Afterwards:
#   export PATH="DIR/bin:$PATH"
set -euo pipefail

dir="${1:-.search-tools}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dockerfile="${root}/Dockerfile"

case "$(uname -s)-$(uname -m)" in
Linux-x86_64) arch=x86_64 digest_arch=X86_64 ;;
Linux-aarch64 | Linux-arm64) arch=aarch64 digest_arch=AARCH64 ;;
*)
    echo "install-search-tools: only Linux x86_64 and aarch64 are pinned; install ripgrep and fd with your package manager" >&2
    exit 1
    ;;
esac

pinned() { # pinned ARG_NAME: the Dockerfile's value of the ARG, which must be there
    local value
    value="$(sed -n "s/^ARG $1=//p" "${dockerfile}")"
    if [ -z "${value}" ]; then
        echo "install-search-tools: ${dockerfile} pins no ${1}" >&2
        exit 1
    fi
    echo "${value}"
}

ripgrep_version="$(pinned RIPGREP_VERSION)"
ripgrep_sha256="$(pinned "RIPGREP_SHA256_${digest_arch}")"
fd_version="$(pinned FD_VERSION)"
fd_sha256="$(pinned "FD_SHA256_${digest_arch}")"

fetch() { # fetch URL SHA256 FILE
    curl --fail --silent --show-error --location --retry 3 --output "$3" "$1"
    echo "$2  $3" | sha256sum --check --quiet -
}

work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT
mkdir -p "${dir}/bin"

fetch "https://github.com/BurntSushi/ripgrep/releases/download/${ripgrep_version}/ripgrep-${ripgrep_version}-${arch}-unknown-linux-gnu.tar.gz" \
    "${ripgrep_sha256}" "${work}/rg.tar.gz"
fetch "https://github.com/sharkdp/fd/releases/download/v${fd_version}/fd-v${fd_version}-${arch}-unknown-linux-gnu.tar.gz" \
    "${fd_sha256}" "${work}/fd.tar.gz"
tar --extract --gzip --file "${work}/rg.tar.gz" --strip-components=1 --directory "${dir}/bin" --wildcards '*/rg'
tar --extract --gzip --file "${work}/fd.tar.gz" --strip-components=1 --directory "${dir}/bin" --wildcards '*/fd'

"${dir}/bin/rg" --version | sed -n 1p
"${dir}/bin/fd" --version
