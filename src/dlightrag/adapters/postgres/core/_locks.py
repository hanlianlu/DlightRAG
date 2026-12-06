# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Stable PostgreSQL advisory-lock identities."""

import hashlib


def advisory_lock_key(namespace: str, scope: str) -> int:
    """Return one stable signed 64-bit key for ``namespace`` and ``scope``."""
    digest = hashlib.blake2b(f"{namespace}:{scope}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=True)


# Taken, transaction-scoped, by every publication that moves a head of model configuration, so
# each validates against the other heads' committed state (ADR 0127, Decision 2).
MODEL_CONFIGURATION_LOCK_KEY = advisory_lock_key("dlightrag_model_configuration", "publication")

# Held, session-scoped, for the whole of a first-start seed's application. Not the publication's
# key: that one is taken inside the transactions the seed's own publications run in.
MODEL_SEED_LOCK_KEY = advisory_lock_key("dlightrag_model_configuration", "seed")

# Held, session-scoped, shared by every writer process for as long as it lives, and exclusively by
# `dlightrag-rebuild-vdb` for as long as it runs: a rebuild never runs beside a writer, and a
# writer never starts beside a rebuild, so one corpus never holds two embedding spaces.
VECTOR_REBUILD_LOCK_KEY = advisory_lock_key("dlightrag_vector_rebuild", "writers")

__all__ = [
    "MODEL_CONFIGURATION_LOCK_KEY",
    "MODEL_SEED_LOCK_KEY",
    "VECTOR_REBUILD_LOCK_KEY",
    "advisory_lock_key",
]
