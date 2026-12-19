# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Storage-neutral Product Document visibility barrier contracts."""

import pytest

from dlightrag.engine.rag.retrieval.metadata_fields import (
    INGEST_FINALIZATION_COMPLETE_FIELD,
)
from dlightrag.engine.rag.retrieval.visibility import (
    bounded_visibility_candidate_limit,
    ingest_finalization_complete,
)


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({INGEST_FINALIZATION_COMPLETE_FIELD: True}, True),
        ({INGEST_FINALIZATION_COMPLETE_FIELD: False}, False),
        ({INGEST_FINALIZATION_COMPLETE_FIELD: None}, False),
        ({}, False),
        (None, False),
        ({INGEST_FINALIZATION_COMPLETE_FIELD: 1}, False),
    ],
)
def test_visibility_marker_is_exactly_true(metadata: object, expected: bool) -> None:
    assert ingest_finalization_complete(metadata) is expected


def test_visibility_overfetch_has_a_fixed_upper_bound() -> None:
    assert bounded_visibility_candidate_limit(10) == 40
    assert bounded_visibility_candidate_limit(10_000) == 20_000
    assert bounded_visibility_candidate_limit(100_000) == 20_000
