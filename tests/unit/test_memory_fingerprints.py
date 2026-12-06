# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The rule that restates the fingerprints the release before ADR 0127 gave Memory's vectors."""

import pytest
from dlightrag_memory.ports import vector_space

from dlightrag.application.memory.fingerprints import restated_space

_HASH = "ab" * 32


@pytest.mark.parametrize(
    ("fingerprint", "model"),
    [
        (f"voyage:voyage-multimodal-3.5@{_HASH}", "voyage-multimodal-3.5"),
        # The old code left the endpoint out where it had none.
        ("voyage:voyage-multimodal-3.5", "voyage-multimodal-3.5"),
        (f"openai_compatible:nomic-embed-text:latest@{_HASH}", "nomic-embed-text:latest"),
        (f"openai_compatible:@cf/baai/bge-m3@{_HASH}", "@cf/baai/bge-m3"),
        (f"jina:BAAI/bge-m3@{_HASH}", "BAAI/bge-m3"),
        ("azure_cohere:embed-v4", "embed-v4"),
    ],
)
def test_a_shape_the_earlier_release_wrote_names_its_model_in_the_columns_dimension(
    fingerprint: str, model: str
) -> None:
    assert restated_space(fingerprint, 1024) == vector_space(model, 1024)


@pytest.mark.parametrize(
    "fingerprint",
    [
        # Already a space: a later start finds nothing to do.
        vector_space("voyage-multimodal-3.5", 1024),
        # Not what DlightRAG wrote: a provider it never fingerprinted, and a shape of no provider.
        f"acme:their-model@{_HASH}",
        "test:retired@local",
        "none",
    ],
)
def test_what_dlightrag_did_not_write_is_left_alone(fingerprint: str) -> None:
    assert restated_space(fingerprint, 1024) is None
