# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Model Bindings registry for a command that is no Application (ADR 0127).

A command line that calls a model (``dlightrag-rebuild-vdb``, a data layer's reports, the
evaluation scripts) has no configuration file to read a model from: the endpoints,
keys and roles are the database's. It reads them the way a reader replica does, through the same
registry, against the database its configuration points at and with the key ring in its working
directory.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from dlightrag.adapters.postgres.core._pool import pg_pool
from dlightrag.adapters.postgres.model_bindings import PGModelBindingsStore
from dlightrag.adapters.postgres.model_connections import PGModelConnectionsStore
from dlightrag.application.config.sections import DlightragConfig
from dlightrag.application.model_connections.registry import ModelBindingsRegistry
from dlightrag.engine.credential_cipher import KEYRING_FILE, deployment_cipher


@asynccontextmanager
async def standalone_registry(config: DlightragConfig) -> AsyncIterator[ModelBindingsRegistry]:
    """The registry of the database ``config`` points at, started read-only, so that it publishes
    nothing and never creates a key ring, and closed with the pool on exit."""
    pg_pool.bind(config)
    registry = ModelBindingsRegistry(
        bindings=PGModelBindingsStore(),
        connections=PGModelConnectionsStore(),
        cipher=deployment_cipher(config.working_dir_path / KEYRING_FILE, create=False),
    )
    try:
        await registry.start(validate_only=True)
        yield registry
    finally:
        await registry.aclose()
        await pg_pool.close()


__all__ = ["standalone_registry"]
