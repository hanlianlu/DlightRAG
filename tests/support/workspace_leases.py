# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A fake workspace pool's way to hold a workspace, over the ``acquire`` it already has."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any


def leasing[P](pool: P) -> P:
    """``pool`` with the ``lease`` an operation holds its workspace through: its ``acquire``, kept
    for the length of the operation."""
    fake: Any = pool

    @asynccontextmanager
    async def lease(workspace: str) -> AsyncIterator[Any]:
        yield await fake.acquire(workspace)

    fake.lease = lease
    return pool
