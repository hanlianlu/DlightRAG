# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for the embedding adapter LightRAG calls."""

from unittest.mock import AsyncMock, MagicMock

from dlightrag.engine.ai.settings import EmbeddingSettings


async def test_rag_embedding_adapter_injects_context_and_numpy_shape() -> None:
    from dlightrag.engine.rag.lightrag.models import build_lightrag_embedding

    embedder = MagicMock()
    embedder.supports_asymmetric = True
    embedder.embed_texts = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    settings = EmbeddingSettings(
        provider="openai_compatible",
        model="embed-model",
        dim=3,
        max_token_size=2048,
    )

    embedding_func = build_lightrag_embedding(settings, embedder)
    result = await embedding_func.func(["hello"], context="query")

    assert result.tolist() == [[0.1, 0.2, 0.3]]
    assert embedding_func.embedding_dim == 3
    assert embedding_func.max_token_size == 2048
    assert embedding_func.supports_asymmetric is True
    embedder.embed_texts.assert_awaited_once_with(["hello"], context="query")
