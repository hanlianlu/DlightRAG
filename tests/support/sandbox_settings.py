# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Settings for the OpenSandbox adapter's unit tests."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from dlightrag.adapters.opensandbox import OpenSandboxSettings


def host_settings(**overrides: Any) -> OpenSandboxSettings:
    """A single-operator sandbox service whose trees are bound at their own paths."""
    settings = OpenSandboxSettings(
        url="http://opensandbox:8090",
        api_key=None,
        image="dlightrag:local",
        runtime="docker",
        secure_runtime=None,
        backend="host",
        volumes=(),
        hosts=(),
        egress_allow=(),
        unmounted=frozenset(),
        cpu="1",
        memory="2Gi",
        ttl_seconds=3600,
    )
    return replace(settings, **overrides)
