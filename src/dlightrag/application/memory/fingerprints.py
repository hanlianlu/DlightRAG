# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The fingerprints the release before ADR 0127 gave Memory's vectors, and the space each names
(ADR 0127, Decision 4).

That release stamped a vector with ``provider:model`` and, where the provider had an endpoint,
``@`` and the SHA-256 of it, so a second account for the same model dropped every old row from the
dense leg. A fingerprint is now the vector space (``vector_space``: the model and its dimension),
which is the Memory package's own format; what is DlightRAG's is the knowledge of the old shapes.
A writer hands :func:`restated_space` to the store's ``restate_fingerprints`` once, after the store
has its schema. The rule is idempotent: what is already a space, or is not a shape DlightRAG
wrote, is left alone, and a later start finds nothing to do.
"""

import re

from dlightrag_memory.ports import vector_space

# The embedding wire protocols that release fingerprinted, as it wrote them: the history of its
# rows, not the providers this process knows now. A model name may hold ``:``, ``@`` and ``/``.
_LEGACY_FINGERPRINT = re.compile(
    r"(?:azure_cohere|cohere|gemini|jina|openai|openai_compatible|voyage):"
    r"(?P<model>.+?)(?:@[0-9a-f]{64})?"
)


def restated_space(fingerprint: str, dim: int) -> str | None:
    """The vector space an old fingerprint names, in the column's dimension, which every vector
    in it has; ``None`` where the fingerprint is not a shape DlightRAG wrote."""
    found = _LEGACY_FINGERPRINT.fullmatch(fingerprint)
    return None if found is None else vector_space(found["model"], dim)


__all__ = ["restated_space"]
