# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The first-start seed's advisory lock: a bounded wait of its own, and an unlock that cannot
replace what was applied."""

import logging
from contextlib import asynccontextmanager
from typing import Any

import pytest

from dlightrag.adapters.postgres import model_bindings
from dlightrag.adapters.postgres.model_bindings import PGModelBindingsStore
from dlightrag.application.errors import ApplicationUnavailableError


class _Session:
    def __init__(self, *, held_by_another: bool = False, unlock_fails: bool = False) -> None:
        self.held_by_another, self.unlock_fails = held_by_another, unlock_fails
        self.tried = 0

    async def fetchval(self, query: str, *args: Any) -> bool:
        assert "pg_try_advisory_lock" in query  # a wait is polled: no statement waits on the lock
        self.tried += 1
        return not self.held_by_another

    async def execute(self, query: str, *args: Any) -> None:
        if self.unlock_fails:
            raise ConnectionResetError("the session is gone")


class _Pool:
    def __init__(self, session: _Session) -> None:
        self._session = session

    @asynccontextmanager
    async def acquire(self):  # type: ignore[no-untyped-def]
        yield self._session


async def test_a_writer_waits_for_anothers_seed_only_as_long_as_its_own_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_bindings, "SEED_LOCK_WAIT_SECONDS", 0.2)
    monkeypatch.setattr(model_bindings, "SEED_LOCK_POLL_SECONDS", 0.05)
    session = _Session(held_by_another=True)
    ran = False

    async def apply() -> None:
        nonlocal ran
        ran = True

    with pytest.raises(ApplicationUnavailableError, match="seed lock"):
        await PGModelBindingsStore(pool=_Pool(session)).exclusive_seed(apply)

    assert session.tried > 1 and not ran


async def test_an_unlock_that_fails_is_logged_and_does_not_replace_the_result(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def apply() -> str:
        return "applied"

    caplog.set_level(logging.WARNING)

    result = await PGModelBindingsStore(pool=_Pool(_Session(unlock_fails=True))).exclusive_seed(
        apply
    )

    assert result == "applied"
    assert any("could not be released" in record.getMessage() for record in caplog.records)
