# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The four LightRAG storage implementations a corpus runs on.

All four are PostgreSQL. A deployment does not choose them: the product depends on
PostgreSQL alone, so they are named here once, and the constructor, the reader attach,
the vector rebuild and the embedding baselines all read the same names.
"""

KV_STORAGE = "PGKVStorage"
VECTOR_STORAGE = "PGVectorStorage"
GRAPH_STORAGE = "PGTableGraphStorage"
DOC_STATUS_STORAGE = "PGDocStatusStorage"

_STORAGE_SELECTIONS = (
    ("KV_STORAGE", KV_STORAGE),
    ("VECTOR_STORAGE", VECTOR_STORAGE),
    ("GRAPH_STORAGE", GRAPH_STORAGE),
    ("DOC_STATUS_STORAGE", DOC_STATUS_STORAGE),
)


def verify_lightrag_storage_implementations() -> None:
    """Fail at start when LightRAG no longer offers one of the four names under its type."""
    from lightrag.kg import verify_storage_implementation

    for storage_type, name in _STORAGE_SELECTIONS:
        verify_storage_implementation(storage_type, name)


__all__ = [
    "DOC_STATUS_STORAGE",
    "GRAPH_STORAGE",
    "KV_STORAGE",
    "VECTOR_STORAGE",
    "verify_lightrag_storage_implementations",
]
