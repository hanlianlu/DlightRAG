# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""``standalone_registry``: how a command line with no Application reads the Model Bindings (ADR 0127)."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dlightrag.adapters.postgres.standalone_registry import standalone_registry
from tests.support.model_connections import Deployment, standalone_models


def config(directory: Path) -> Any:
    return SimpleNamespace(working_dir_path=directory)


async def published() -> Deployment:
    deployment = await Deployment().start()
    await deployment.publish_directly(deployment.document())
    return deployment


async def test_it_yields_a_read_only_registry_at_the_published_head_and_closes_the_pool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    deployment = await published()
    pool = standalone_models(monkeypatch, deployment, tmp_path)
    started: list[bool] = []
    initialize = deployment.bindings_store.initialize

    async def record(*, validate_only: bool) -> None:
        started.append(validate_only)
        await initialize(validate_only=validate_only)

    monkeypatch.setattr(deployment.bindings_store, "initialize", record)

    async with standalone_registry(config(tmp_path)) as registry:
        head = registry.head()
        assert head is not None and head.revision == deployment.bindings_store.head
        # The key is opened with the ring file in the working directory, never one of the config's.
        assert head.chat("extract").api_key == "sk-chat-1"
        assert pool.closed == 0

    assert started == [True]
    assert pool.bound is not None and pool.closed == 1


async def test_the_pool_is_closed_when_the_block_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pool = standalone_models(monkeypatch, await published(), tmp_path)

    with pytest.raises(RuntimeError, match="interrupted"):
        async with standalone_registry(config(tmp_path)):
            raise RuntimeError("interrupted")

    assert pool.closed == 1


async def test_without_a_key_ring_none_is_created_and_the_registry_still_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    standalone_models(monkeypatch, await published(), tmp_path, keyring=False)

    async with standalone_registry(config(tmp_path)) as registry:
        assert registry.head_state == "sealed_unreadable"

    assert list(tmp_path.iterdir()) == []
