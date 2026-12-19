# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The search tools the Agent's grep and find run, and what a test does without them."""

import os
import shutil

import pytest


def require_search_tools(*names: str) -> None:
    """Skip a test that runs a search tool when a developer machine lacks it; fail it in CI.

    The image ships `rg` and `fd` at the Dockerfile's pins, and the tests run the same executables.
    A gate that can silently not run is no gate, so CI, which installs them with
    scripts/install-search-tools.sh, treats their absence as a failure. A development machine
    installs both from its package manager (`brew install ripgrep fd`).
    """
    for name in names:
        if shutil.which(name) is not None:
            continue
        message = (
            f"{name} is not on PATH; scripts/install-search-tools.sh installs the image's rg and fd"
        )
        if os.environ.get("CI"):
            pytest.fail(message)
        pytest.skip(message)
