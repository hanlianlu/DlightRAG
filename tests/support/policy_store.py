# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Runtime Policy store that keeps its documents in memory, as the real one keeps them in a row.

It holds what the real store holds - the document as it was written, who wrote it, and when, and the
history of every write - and nothing else, so a test reads back exactly what the product stored.
"""

import copy
import datetime
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from dlightrag.application.policies.service import (
    HISTORY_KEEP,
    UNWRITTEN,
    PolicyChange,
    PolicyVersionConflict,
    StoredPolicy,
    version_of,
)

_FIRST_WRITE = datetime.datetime(2026, 10, 9, 8, 0, tzinfo=datetime.UTC)


class InMemoryPolicyStore:
    """Documents by key; every write is a minute after the one before it."""

    def __init__(self) -> None:
        self.rows: dict[str, StoredPolicy] = {}
        self.changes: dict[str, list[PolicyChange]] = {}
        self.writes = 0
        self._change_ids = 0
        #: Called with the key after each write has been stored: another writer, a moment later.
        self.after_write: Callable[[str], None] | None = None

    async def read_runtime_policy(self, key: str) -> StoredPolicy | None:
        return self.rows.get(key)

    async def write_runtime_policy(
        self,
        key: str,
        value: Mapping[str, Any],
        actor: str,
        *,
        expected_version: str | None = None,
        previous_if_unwritten: Mapping[str, Any] | None = None,
    ) -> StoredPolicy:
        current = self.rows.get(key)
        if expected_version is not None:
            held = UNWRITTEN if current is None else version_of(current.updated_at)
            if held != expected_version:
                raise PolicyVersionConflict(current)
        stored = StoredPolicy(
            value=copy.deepcopy(dict(value)),
            updated_at=_FIRST_WRITE + datetime.timedelta(minutes=self.writes),
            updated_by=actor,
        )
        self.writes += 1
        previous = current.value if current is not None else previous_if_unwritten
        changes = self.changes.setdefault(key, [])
        self._change_ids += 1
        changes.insert(
            0,
            PolicyChange(
                change_id=self._change_ids,
                changed_at=stored.updated_at,
                changed_by=actor,
                previous=None if previous is None else copy.deepcopy(dict(previous)),
                value=copy.deepcopy(dict(value)),
            ),
        )
        del changes[HISTORY_KEEP:]
        self.rows[key] = stored
        if self.after_write is not None:
            self.after_write(key)
        return stored

    async def restore_runtime_policy_default(
        self, key: str, actor: str, *, expected_version: str | None = None
    ) -> bool:
        current = self.rows.get(key)
        if expected_version is not None:
            held = UNWRITTEN if current is None else version_of(current.updated_at)
            if held != expected_version:
                raise PolicyVersionConflict(current)
        if current is None:
            return False
        del self.rows[key]
        changes = self.changes.setdefault(key, [])
        self._change_ids += 1
        changes.insert(
            0,
            PolicyChange(
                change_id=self._change_ids,
                changed_at=_FIRST_WRITE + datetime.timedelta(minutes=self.writes),
                changed_by=actor,
                previous=copy.deepcopy(dict(current.value)),
                value=None,
            ),
        )
        self.writes += 1
        del changes[HISTORY_KEEP:]
        return True

    async def read_runtime_policy_changes(
        self, key: str, limit: int, before: int | None = None
    ) -> Sequence[PolicyChange]:
        older = [c for c in self.changes.get(key, []) if before is None or c.change_id < before]
        return older[:limit]
