# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Lightweight CLI sessions avoid full-process side effects."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from dlightrag._compose import model_applier_session, notices_session
from dlightrag.application.config.sections import DlightragConfig
from tests.support.config_helpers import mutate_config


def _hostile_process_config(test_config: DlightragConfig, tmp_path: Path) -> DlightragConfig:
    """A config where full-process composition would mutate PIL, check sandbox mounts, or make dirs."""
    mutate_config(test_config, "deployment.working_dir", str(tmp_path / "work"))
    mutate_config(test_config, "answer.agent.skills_root", str(tmp_path / "work" / "skills"))
    mutate_config(
        test_config, "answer.agent.owner_skills_root", str(tmp_path / "work" / "owner_skills")
    )
    mutate_config(test_config, "answer.agent.execution_environment", "opensandbox")
    mutate_config(test_config, "answer.agent.workspace_root", str(tmp_path / "agentspaces"))
    mutate_config(test_config, "answer.agent.sandbox.storage.backend", "host")
    return test_config


async def test_model_applier_session_avoids_full_process_side_effects(
    monkeypatch: pytest.MonkeyPatch,
    test_config: DlightragConfig,
    tmp_path: Path,
) -> None:
    config = _hostile_process_config(test_config, tmp_path)
    original_max_pixels = Image.MAX_IMAGE_PIXELS
    sentinel_pixels = 123_456
    Image.MAX_IMAGE_PIXELS = sentinel_pixels

    def _forbid_sandbox(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("CLI model_applier_session must not validate OpenSandbox mounts")

    monkeypatch.setattr("dlightrag._compose.sandbox_settings", _forbid_sandbox)

    monkeypatch.setattr(
        "dlightrag.application.model_catalogue.service.ModelCatalogueAdmin.start",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "dlightrag.application.model_catalogue.service.ModelCatalogueAdmin.aclose",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "dlightrag.application.model_connections.service.ModelConnections.start",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "dlightrag.application.model_connections.registry.ModelBindingsRegistry.start",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "dlightrag.application.model_connections.registry.ModelBindingsRegistry.aclose",
        AsyncMock(return_value=None),
    )

    try:
        async with model_applier_session(config) as applier:
            assert applier is not None
        assert Image.MAX_IMAGE_PIXELS == sentinel_pixels
        assert not (tmp_path / "work" / "skills").exists()
        assert not (tmp_path / "work" / "owner_skills").exists()
    finally:
        Image.MAX_IMAGE_PIXELS = original_max_pixels


async def test_notices_session_avoids_full_process_side_effects(
    monkeypatch: pytest.MonkeyPatch,
    test_config: DlightragConfig,
    tmp_path: Path,
) -> None:
    config = _hostile_process_config(test_config, tmp_path)
    original_max_pixels = Image.MAX_IMAGE_PIXELS
    sentinel_pixels = 654_321
    Image.MAX_IMAGE_PIXELS = sentinel_pixels

    def _forbid_sandbox(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("CLI notices_session must not validate OpenSandbox mounts")

    monkeypatch.setattr("dlightrag._compose.sandbox_settings", _forbid_sandbox)

    monkeypatch.setattr(
        "dlightrag.application.notices.service.Notices.start",
        AsyncMock(return_value=None),
    )

    try:
        async with notices_session(config) as (notices, push):
            assert notices is not None
            assert push is not None
        assert Image.MAX_IMAGE_PIXELS == sentinel_pixels
        assert not (tmp_path / "work" / "skills").exists()
        assert not (tmp_path / "work" / "owner_skills").exists()
    finally:
        Image.MAX_IMAGE_PIXELS = original_max_pixels


async def test_model_applier_session_still_closes_catalogue_when_registry_close_fails(
    monkeypatch: pytest.MonkeyPatch,
    test_config: DlightragConfig,
    tmp_path: Path,
) -> None:
    config = _hostile_process_config(test_config, tmp_path)
    catalogue_close = AsyncMock(return_value=None)
    monkeypatch.setattr(
        "dlightrag.application.model_catalogue.service.ModelCatalogueAdmin.start",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "dlightrag.application.model_catalogue.service.ModelCatalogueAdmin.aclose",
        catalogue_close,
    )
    monkeypatch.setattr(
        "dlightrag.application.model_connections.service.ModelConnections.start",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "dlightrag.application.model_connections.registry.ModelBindingsRegistry.start",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "dlightrag.application.model_connections.registry.ModelBindingsRegistry.aclose",
        AsyncMock(side_effect=RuntimeError("registry close failed")),
    )

    with pytest.raises(RuntimeError, match="registry close failed"):
        async with model_applier_session(config):
            pass

    assert catalogue_close.await_count == 1
