# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a sandbox service failure means for the Run, in the engine's own words.

A failure of the service is an outage the Run defers on, a refusal of this deployment's request
is a configuration problem no retry fixes, and a process call that broke in transit is that
call's own failure, which the Agent reads. Nothing here falls back to a host process.
"""

from __future__ import annotations

from opensandbox.exceptions import (
    InvalidArgumentException,
    SandboxApiException,
    SandboxException,
)

from dlightrag.engine.agent.environment.sandbox import SandboxRefused, SandboxUnavailable

#: The server's code for a sandbox whose container could not start: a published port already in use
#: is one cause, and the next attempt finds another (ADR 0122, step 0).
_START_FAILED = "SANDBOX_START_FAILED"
#: The server's code for a sandbox it does not know: killed, expired, or never created.
_NOT_FOUND = "SANDBOX_NOT_FOUND"
#: The server's code (1.3.1, a 409) for a sandbox it knows whose container is not running, such as
#: one stopped from outside; no process can run in it again, so the next call creates another.
_NOT_RUNNING = "SANDBOX_NOT_RUNNING"
#: Statuses that are the service's moment, not this deployment's request: a timeout, too early, too
#: many requests, and 409, a create that lost to a delete (the sandbox was deleted before it was
#: ready, 1.3.0 on Kubernetes), which the next attempt does not meet again.
_TRANSIENT_STATUSES = frozenset({408, 409, 425, 429})


def error_code(exc: BaseException) -> str:
    """The service's own code for a failure, or an empty string."""
    return str(getattr(getattr(exc, "error", None), "code", "") or "")


def is_start_failure(exc: BaseException) -> bool:
    return error_code(exc).endswith(_START_FAILED)


def is_missing(exc: BaseException) -> bool:
    """Whether the service says the sandbox is gone, or no longer running."""
    return isinstance(exc, SandboxApiException) and (
        exc.status_code == 404 or error_code(exc).endswith((_NOT_FOUND, _NOT_RUNNING))
    )


def classify_lifecycle(exc: SandboxException) -> SandboxUnavailable | SandboxRefused:
    """The Run's failure for a create, renew or probe the service did not carry out.

    The service not answering, a server error, a start that failed again and a create that lost
    to a delete are outages; a request the service refuses (a missing volume, a rejected policy, a
    bad key, an invalid parameter) is a refusal.
    """
    if isinstance(exc, InvalidArgumentException):
        return SandboxRefused()
    if isinstance(exc, SandboxApiException):
        status = exc.status_code
        if is_start_failure(exc) or status in _TRANSIENT_STATUSES or (status or 0) >= 500:
            return SandboxUnavailable()
        return SandboxRefused()
    return SandboxUnavailable()


__all__ = ["classify_lifecycle", "error_code", "is_missing", "is_start_failure"]
