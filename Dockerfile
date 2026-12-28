# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
# DlightRAG - multimodal RAG

ARG UV_VERSION=0.14.0

FROM python:3.14.11-slim-trixie AS uv-bin
ARG UV_VERSION
RUN python -m pip install --no-cache-dir "uv==${UV_VERSION}"

# The Agent's search tools. Agent processes run in a sandbox of this same image, so these are the
# `rg` and `fd` they find on their PATH, and the one place their versions are decided (ADR 0122).
# Each archive is checked against the SHA-256 GitHub publishes for it; raise a version and its
# digests together. scripts/install-search-tools.sh reads these ARG lines, so CI tests the tools the
# image ships; keep each digest on an ARG line of its own, named <TOOL>_SHA256_<X86_64|AARCH64>.
FROM python:3.14.11-slim-trixie AS search-tools
ARG TARGETARCH
ARG RIPGREP_VERSION=16.0.0
ARG RIPGREP_SHA256_X86_64=165451eaf35f977c0bd6cff1fb93e4fcce0ebd87e90a4b5e976507baf50f4a03
ARG RIPGREP_SHA256_AARCH64=0b0bddcfaf42be1f3c56bf929d70defd1a2d96f2577aecbd7029a3734ddb4740
ARG FD_VERSION=10.5.2
ARG FD_SHA256_X86_64=985e24041e9ef6e9a38e9e088743405dde23d7220aa96740f091862167d9ff28
ARG FD_SHA256_AARCH64=4b144f38bd7352cd4c95020b58e8e575476e60edcdf1dc5e0733e3d01efba6dd
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN case "${TARGETARCH:-$(dpkg --print-architecture)}" in \
        amd64) arch=x86_64; rg_sha="${RIPGREP_SHA256_X86_64}"; fd_sha="${FD_SHA256_X86_64}" ;; \
        arm64) arch=aarch64; rg_sha="${RIPGREP_SHA256_AARCH64}"; fd_sha="${FD_SHA256_AARCH64}" ;; \
        *) echo "no pinned rg/fd for this architecture" >&2; exit 1 ;; \
    esac \
    && mkdir -p /search-tools /tmp/dl && cd /tmp/dl \
    && curl -fsSLo rg.tar.gz "https://github.com/BurntSushi/ripgrep/releases/download/${RIPGREP_VERSION}/ripgrep-${RIPGREP_VERSION}-${arch}-unknown-linux-gnu.tar.gz" \
    && curl -fsSLo fd.tar.gz "https://github.com/sharkdp/fd/releases/download/v${FD_VERSION}/fd-v${FD_VERSION}-${arch}-unknown-linux-gnu.tar.gz" \
    && echo "${rg_sha}  rg.tar.gz" | sha256sum -c - \
    && echo "${fd_sha}  fd.tar.gz" | sha256sum -c - \
    && tar -xzf rg.tar.gz --strip-components=1 -C /search-tools --wildcards '*/rg' \
    && tar -xzf fd.tar.gz --strip-components=1 -C /search-tools --wildcards '*/fd'

# Match GitHub Actions so one npm version produces the same cross-platform lock behavior.
FROM node:26.15.1-slim AS frontend
WORKDIR /app
COPY frontend/package.json frontend/package-lock.json frontend/
RUN --mount=type=cache,target=/root/.npm npm --prefix frontend ci
COPY frontend/ frontend/
# Vite writes HTML and hashed assets into ../src/dlightrag/adapters/http/browser/static/app, which the wheel picks up.
RUN npm --prefix frontend run build

FROM python:3.14.11-slim-trixie AS dependencies

WORKDIR /app
ENV UV_LINK_MODE=copy
# Ship bytecode in the venv: without it every container (re)creation compiles each imported
# module from source (seconds on the api's first import, and a SyntaxWarning from lightrag.py).
ENV UV_COMPILE_BYTECODE=1
COPY --from=uv-bin /usr/local/bin/uv /bin/

COPY pyproject.toml uv.lock ./
COPY packages/memory/pyproject.toml packages/memory/pyproject.toml
COPY packages/mineru/pyproject.toml packages/mineru/pyproject.toml
COPY packages/observability/pyproject.toml packages/observability/pyproject.toml
# Deps only — prefer wheels; pure-Python `http-ece` (via pywebpush) publishes only an sdist.
# The slim base has no C toolchain, so any native package missing a wheel still fails fast.
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_HTTP_TIMEOUT=300 uv sync --frozen --no-dev --no-install-workspace

# LightRAG's default tokenizer (tiktoken o200k_base via gpt-4o-mini) downloads its 3.6 MB
# encoding file from the public internet at every process start; bake it into the image.
RUN TIKTOKEN_CACHE_DIR=/opt/tiktoken /app/.venv/bin/python -c "import tiktoken; tiktoken.encoding_for_model('gpt-4o-mini')"

# This repository's own packages, as wheels. The final stage installs them over the dependencies, so
# that a change of the code ships a layer of its own size and not the dependencies' gigabytes again.
FROM dependencies AS packages
COPY LICENSE NOTICE README.md ./
COPY packages/ packages/
COPY src/ src/
COPY --from=frontend /app/src/dlightrag/adapters/http/browser/static/app/ src/dlightrag/adapters/http/browser/static/app/
RUN --mount=type=cache,target=/root/.cache/uv \
    for package in dlightrag dlightrag-memory dlightrag-observability; do \
        UV_HTTP_TIMEOUT=300 uv build --wheel --package "$package" --out-dir /wheels || exit 1; \
    done

# Charts (built-in charts Skill): the upstream resvg CLI, built from its pinned crates.io
# release because upstream publishes no linux-aarch64 binary. The binary links its crates
# statically, so the license files of every crate the locked build used ship with it, one
# directory per crate.
FROM rust:1.100.1-slim-trixie AS resvg
ARG RESVG_VERSION=0.51.0
RUN cargo install --locked resvg --version ${RESVG_VERSION} --root /out \
    && mkdir -p /out/licenses \
    && cd /usr/local/cargo/registry/src/*/ \
    && find . -mindepth 2 -maxdepth 2 -type f \
        \( -iname '*licen[cs]e*' -o -iname 'COPYING*' -o -iname 'NOTICE*' -o -iname 'COPYRIGHT*' \) \
        -exec cp --parents {} /out/licenses/ \;

# Charts: ECharts draws on the image's node, so only echarts.min.js and its licenses ship, beside
# the two commands (echarts-render, html-report), the one palette and house theme they share, and
# the report runtime.
FROM node:26.15.1-slim AS chart-render
WORKDIR /build
COPY chart-render/package.json chart-render/package-lock.json ./
RUN npm ci --omit=dev --no-audit --no-fund \
    && mkdir -p /out/licenses \
    && cp node_modules/echarts/dist/echarts.min.js /out/ \
    && cp node_modules/echarts/LICENSE node_modules/echarts/NOTICE node_modules/echarts/licenses/LICENSE-d3 /out/licenses/ \
    && cp node_modules/zrender/LICENSE /out/licenses/LICENSE-zrender
COPY chart-render/echarts_render.py chart-render/html_report.py chart-render/ssr.cjs chart-render/theme.js chart-render/theme.json chart-render/palette.json /out/
COPY chart-render/report/core.js chart-render/report/explore.js chart-render/report/runtime.js chart-render/report/report.css chart-render/report/preview.cjs /out/report/
RUN chmod 755 /out/echarts_render.py /out/html_report.py

# The font set (OFL-1.1) charts and documents draw in: Noto Sans SC, JP and KR for those scripts,
# and Source Sans 3 for the Latin they all stop short of beyond Latin-1. Pinned to one noto-cjk
# commit and one source-sans commit and checked by digest. A remote ADD arrives 0600, unreadable to
# app, and ADD --chmod leaves its parent directory closed, so the files are opened here before the
# final stage copies them; scripts/install-fonts.sh installs this same set on a development machine.
FROM python:3.14.11-slim-trixie AS fonts
ARG NOTO_CJK=https://raw.githubusercontent.com/notofonts/noto-cjk/f8d157532fbfaeda587e826d4cd5b21a49186f7c/Sans
ARG SOURCE_SANS=https://raw.githubusercontent.com/adobe-fonts/source-sans/87b37a2daaed80fcb8e8ccb0085c4d72ddade12e
ADD --checksum=sha256:faa6c9df652116dde789d351359f3d7e5d2285a2b2a1f04a2d7244df706d5ea9 ${NOTO_CJK}/SubsetOTF/SC/NotoSansSC-Regular.otf /fonts/NotoSansSC-Regular.otf
ADD --checksum=sha256:c6cb5a93abaa9edc8ee7463b7ebb7f42d618d40e6ed2f7a5371c97b0b64767c0 ${NOTO_CJK}/SubsetOTF/SC/NotoSansSC-Bold.otf /fonts/NotoSansSC-Bold.otf
ADD --checksum=sha256:dff723ba59d57d136764a04b9b2d03205544f7cd785a711442d6d2d085ac5073 ${NOTO_CJK}/SubsetOTF/JP/NotoSansJP-Regular.otf /fonts/NotoSansJP-Regular.otf
ADD --checksum=sha256:1b0edfb500b73a4fa8a4fcaae1bbbd403994e08e73e3e0da37e70d3853f42c5f ${NOTO_CJK}/SubsetOTF/JP/NotoSansJP-Bold.otf /fonts/NotoSansJP-Bold.otf
ADD --checksum=sha256:69975a0ac8472717870aefeab0a4d52739308d90856b9955313b2ad5e0148d68 ${NOTO_CJK}/SubsetOTF/KR/NotoSansKR-Regular.otf /fonts/NotoSansKR-Regular.otf
ADD --checksum=sha256:5a6ceb287ed2fc6cfc6213144ebea68cbd94b20fc9eb873d8486493bf02d9bda ${NOTO_CJK}/SubsetOTF/KR/NotoSansKR-Bold.otf /fonts/NotoSansKR-Bold.otf
ADD --checksum=sha256:6a73f9541c2de74158c0e7cf6b0a58ef774f5a780bf191f2d7ec9cc53efe2bf2 ${NOTO_CJK}/LICENSE /fonts/LICENSE-noto-cjk
ADD --checksum=sha256:4644c81b86ec9caaa76b634889968ed3c4f4f52f054855933acc7c2b21e53b0f ${SOURCE_SANS}/TTF/SourceSans3-Regular.ttf /fonts/SourceSans3-Regular.ttf
ADD --checksum=sha256:9214b9d95e4231c609802815c2646c98174e2102d0d37f88978a7f8e71006e6a ${SOURCE_SANS}/TTF/SourceSans3-Bold.ttf /fonts/SourceSans3-Bold.ttf
ADD --checksum=sha256:192afd78f0f54a3c69eaf02d43f4d9a821e9d6110e41d3d25d61a7385cd580e4 ${SOURCE_SANS}/TTF/SourceSans3-It.ttf /fonts/SourceSans3-It.ttf
ADD --checksum=sha256:7978291fc1bf314db887e0366853b33c5cf2e964c7b95cfb9ce403a6ec46a842 ${SOURCE_SANS}/TTF/SourceSans3-BoldIt.ttf /fonts/SourceSans3-BoldIt.ttf
ADD --checksum=sha256:56af9b9c6715597e458284a474dc118a50a4150e9d547c70f7b4a33c3e6a9328 ${SOURCE_SANS}/LICENSE.md /fonts/LICENSE-source-sans-3.md
RUN chmod 755 /fonts && chmod 644 /fonts/*

FROM python:3.14.11-slim-trixie
LABEL maintainer="HanlianLyu"

WORKDIR /app

# Only the node binary is copied, so install the one library it links that the
# slim base lacks (libatomic1); without it every node process fails to start.
# curl is the Agent's: its commands may reach public addresses, and the slim base has none.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libatomic1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=frontend /usr/local/bin/node /usr/local/bin/node
COPY --from=search-tools /search-tools/fd /search-tools/rg /usr/local/bin/
# uv, so an Agent process in a sandbox of this image can install a Python library it needs into its own
# workspace (`uv run --with`, `uv pip install --target`) without touching the read-only venv. The version
# is the builder's: UV_VERSION above. Its cache lives under the process's HOME, which is in the workspace.
COPY --from=uv-bin /usr/local/bin/uv /usr/local/bin/uv
# The least the search tools rely on (fd 10.5.0, ripgrep 15.2.0): a build that pins less fails here, not
# in a Run.
RUN test "$(printf '%s\n' 15.2.0 "$(rg --version | sed -n '1s/^ripgrep \([0-9.]*\).*/\1/p')" | sort -V | head -n 1)" = 15.2.0 \
    && test "$(printf '%s\n' 10.5.0 "$(fd --version | sed 's/^fd //')" | sort -V | head -n 1)" = 10.5.0
# Charts: echarts-render draws with ECharts on the node above and rasterizes with resvg, in the
# fonts the image ships.
COPY --from=resvg /out/bin/resvg /usr/local/bin/resvg
COPY --from=resvg /out/licenses/ /usr/local/share/doc/resvg/
COPY --from=fonts /fonts/ /usr/local/share/fonts/dlightrag/
COPY --from=chart-render /out/ /usr/local/lib/echarts-render/
RUN ln -s /usr/local/lib/echarts-render/echarts_render.py /usr/local/bin/echarts-render \
    && ln -s /usr/local/lib/echarts-render/html_report.py /usr/local/bin/html-report
# Create non-root user BEFORE copying files to avoid chown layer duplication
RUN groupadd --gid 1000 app && useradd --uid 1000 --gid app --create-home app \
    && mkdir -p /app/dlightrag_storage /home/app/.dlightrag/agent_workspaces \
    /home/app/.dlightrag/skills /home/app/.dlightrag/owner_skills \
    && chown app:app /app/dlightrag_storage /home/app/.dlightrag/agent_workspaces \
    /home/app/.dlightrag/skills /home/app/.dlightrag/owner_skills

# The venv stays root-owned, read-only for app. Dependencies are the lockfile's, preflighted rather
# than installed at runtime: neither the service (LightRAG's pipmaster) nor an Agent process, which
# runs in a sandbox of this same image, can change what the image ships. Bytecode is compiled as it is
# installed, so nothing needs to write here.
COPY --from=dependencies /app/.venv /app/.venv
# The tiktoken encoding file baked in the dependencies stage: root-owned, read-only for app (it
# never writes it). TIKTOKEN_CACHE_DIR points every process of the image at it.
COPY --from=dependencies /opt/tiktoken /opt/tiktoken
RUN --mount=type=bind,from=packages,source=/wheels,target=/wheels \
    uv pip install --python /app/.venv --no-deps --no-index --no-cache --compile-bytecode /wheels/*.whl

ENV PATH="/app/.venv/bin:$PATH" \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken

EXPOSE 8100 8101

# The sandbox's privilege floor and Landlock (ADR 0122): execd reads this file in every sandbox made
# from this image. It is root-owned and read-only for app, so no process of an Agent can loosen it.
COPY docker/opensandbox-isolation.toml /etc/opensandbox/isolation.toml
ENV EXECD_ISOLATION_CONFIG=/etc/opensandbox/isolation.toml

USER app

# Charts need node, resvg, ECharts and the font set together as the app user: fail the build, not a
# Run. The second chart draws with the scripts the image only recently gained — a Korean title and
# axis, a Turkish subtext, a Japanese label — one script per field, because resvg gives a text
# element one family and boxes what that family lacks. `echarts-render` exits 0 after naming the
# characters no font has, so its note is the thing to assert on.
RUN printf '%s' '{"title":{"text":"冒烟测试 Smoke"},"xAxis":{"type":"category","data":["甲","乙"]},"yAxis":{},"series":[{"type":"bar","data":[1,2]}]}' \
    | echarts-render - /tmp/chart-smoke.png && test -s /tmp/chart-smoke.png && rm /tmp/chart-smoke.png \
    && printf '%s' '{"title":{"text":"한국어 매출","subtext":"Türkçe ıİşğ · źródło: test"},"xAxis":{"type":"category","data":["서울","부산","東京"]},"yAxis":{},"series":[{"type":"bar","data":[3,2,1]}]}' \
    | echarts-render - /tmp/chart-fonts-smoke.png 2> /tmp/chart-fonts-smoke.err \
    && test -s /tmp/chart-fonts-smoke.png && ! grep -q "no font has" /tmp/chart-fonts-smoke.err \
    && rm /tmp/chart-fonts-smoke.png /tmp/chart-fonts-smoke.err

# Reports need the same tools and the runtime files: build a one-chart report and its previews as the
# app user, so a toolkit that cannot run fails the build, not a Run.
RUN printf '%s' '<h1>冒烟测试 Smoke</h1><figure class="chart" data-chart="a"></figure><script type="application/json" id="chart-a">{"option":{"title":{"text":"冒烟测试","subtext":"单位：个 · 来源：测试"},"xAxis":{"type":"category","data":["甲","乙"]},"yAxis":{},"series":[{"type":"bar","data":[1,2]}]}}</script>' > /tmp/report-smoke.html \
    && html-report build /tmp/report-smoke.html /tmp/report-smoke.out.html --preview /tmp/report-smoke \
    && test -s /tmp/report-smoke.out.html && test -s /tmp/report-smoke/a-360.png && test -s /tmp/report-smoke/a-900.png \
    && rm -r /tmp/report-smoke.html /tmp/report-smoke.out.html /tmp/report-smoke

# Documents (office-documents Skill) embed the same fonts through fpdf2, and app cannot change the
# venv: an Agent that wants either has what it needs and no way to install around it. The page is the
# Skill's own rule — each language in its own family, the others as fallbacks — and the assertion is
# fpdf2's missing-glyph warning, because a glyph the chosen font lacks is otherwise dropped in
# silence.
RUN python -c "import io, logging; from fpdf import FPDF; d = '/usr/local/share/fonts/dlightrag/'; faces = {'latin': ('SourceSans3-Regular.ttf', 'SourceSans3-Bold.ttf'), 'sc': ('NotoSansSC-Regular.otf', 'NotoSansSC-Bold.otf'), 'jp': ('NotoSansJP-Regular.otf', 'NotoSansJP-Bold.otf'), 'kr': ('NotoSansKR-Regular.otf', 'NotoSansKR-Bold.otf')}; pages = {'latin': 'English Ångström Straße ẞ français œuvre Ÿ español ñ ¿Qué? Türkçe ıİşğ Polski ąćęłńóśźż Čeština řčšžůě Magyar őű Română șț', 'sc': '中文 简体 臺灣 单位：个 · 来源：测试', 'jp': '日本語 かな 直骨海 東京都', 'kr': '한국어 서울 대한민국'}; log = io.StringIO(); logging.getLogger().addHandler(logging.StreamHandler(log)); p = FPDF(); p.add_page(); [p.add_font(f, s, d + v) for f, pair in faces.items() for s, v in (('', pair[0]), ('B', pair[1]))]; [(p.set_font(f, 'B', 12), p.set_fallback_fonts([o for o in faces if o != f], exact_match=False), p.cell(text=t), p.ln(8)) for f, t in pages.items()]; assert p.output(); assert 'missing the following glyphs' not in log.getvalue(), log.getvalue()" \
    && ! touch /app/.venv/.app-may-not-write 2>/dev/null


# Default image role; deployments can override it for MCP or maintenance commands.
CMD ["dlightrag-api"]
