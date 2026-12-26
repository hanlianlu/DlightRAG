# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The fenced row lock a worker takes on the Run it still holds."""

from typing import Any

# Locks the Run row only while this worker's claim is still the live one: the
# same owner and fencing epoch, still running. Every fenced write that is more
# than one statement takes this lock first, so a reclaimed Run refuses a stale
# worker and one lock order holds across writers. The row carries what a
# settlement decides by once it holds the lock.
_LOCK_LEASED_RUN = """
SELECT durable_progress_version,
       cancel_requested_at IS NOT NULL AS cancel_requested
FROM dlightrag_runs
WHERE owner_id = $1 AND run_id = $2
  AND lease_owner = $3 AND fencing_epoch = $4
  AND status = 'running'
FOR UPDATE
"""


_SHARE_LEASED_RUN = """
SELECT 1
FROM dlightrag_runs
WHERE owner_id = $1 AND run_id = $2
  AND lease_owner = $3 AND fencing_epoch = $4
  AND status = 'running'
FOR SHARE
"""


async def lock_leased_run(
    conn: Any, owner_id: str, run_id: Any, lease_owner: str, fencing_epoch: int
) -> Any | None:
    """Lock the Run row inside the caller's transaction if the lease is still held.

    Returns its ``durable_progress_version`` and ``cancel_requested``, or
    ``None`` once the lease is lost.
    """
    return await conn.fetchrow(_LOCK_LEASED_RUN, owner_id, run_id, lease_owner, fencing_epoch)


async def hold_run_lease(
    conn: Any, owner_id: str, run_id: Any, lease_owner: str, fencing_epoch: int
) -> bool:
    """Lock the Run row exclusively inside the caller's transaction if the lease is still held."""
    return await lock_leased_run(conn, owner_id, run_id, lease_owner, fencing_epoch) is not None


async def share_run_lease(
    conn: Any, owner_id: str, run_id: Any, lease_owner: str, fencing_epoch: int
) -> bool:
    """Take a shared row lock (``FOR SHARE``) on the Run row while the lease is still held.

    Allows concurrent Child Session transactions and heartbeats to verify the parent's
    ``(status='running', lease_owner, fencing_epoch)`` in parallel without serializing on
    the single parent row, while still conflicting with any concurrent reclaim, cancellation,
    or terminalization ``UPDATE`` / ``FOR UPDATE`` on ``dlightrag_runs``. Callers must NOT
    update ``dlightrag_runs`` inside the same transaction (to avoid lock-upgrade deadlocks).
    """
    return (
        await conn.fetchval(_SHARE_LEASED_RUN, owner_id, run_id, lease_owner, fencing_epoch)
        is not None
    )


__all__ = ["hold_run_lease", "lock_leased_run", "share_run_lease"]
