# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
# PostgreSQL 19 with pgvector + pg_textsearch + pg_jieba for dlightrag.
#
# Every extension is an apt package; nothing is built from source. pgvector and
# pg_textsearch come from PGDG, which the official image already configures. pg_jieba
# comes from Pigsty's repository, whose key is vendored in apt/ and whose apt preference
# admits that one package and nothing else.
#
# No Apache AGE: the graph lives in plain tables via LightRAG's
# PGTableGraphStorage, so this image needs no graph extension.

FROM postgres:19.0-trixie

# Each extension is pinned to its latest stable upstream release; the trailing * takes the
# repository's current packaging of it, so a rebuild of the same release still installs.
ARG PGVECTOR_VERSION=0.8.7-*
ARG PG_TEXTSEARCH_VERSION=1.6.0*
ARG PG_JIEBA_VERSION=2.0.1-*

COPY apt/pigsty.asc /etc/apt/keyrings/pigsty.asc
COPY apt/pigsty.sources /etc/apt/sources.list.d/pigsty.sources
COPY apt/pigsty.pref /etc/apt/preferences.d/pigsty.pref

RUN export DEBIAN_FRONTEND=noninteractive \
    && apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        "postgresql-${PG_MAJOR}-pgvector=${PGVECTOR_VERSION}" \
        "postgresql-${PG_MAJOR}-pg-textsearch=${PG_TEXTSEARCH_VERSION}" \
        "postgresql-${PG_MAJOR}-pg-jieba=${PG_JIEBA_VERSION}" \
    && rm -rf /var/lib/apt/lists/*

# Auto-create extensions on database init
COPY init.sql /docker-entrypoint-initdb.d/
