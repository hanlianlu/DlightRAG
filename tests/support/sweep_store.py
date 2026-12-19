# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The reads a sweep of the workspace volume makes, for a test double that names only some of them."""

from __future__ import annotations

from collections.abc import Sequence


class SweepStoreRows:
    """What a database that belongs to the volume answers by default.

    It holds Runs and Sessions, and none of the Sessions a test lists has a row. A test double
    inherits it and overrides what its test is about (a Run row, an empty database, a failing read).
    """

    async def any_run(self) -> bool:
        return True

    async def any_agent_session(self) -> bool:
        return True

    async def agent_sessions_present(self, *, session_ids: Sequence[str]) -> frozenset[str]:
        return frozenset()
