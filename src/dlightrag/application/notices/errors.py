# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What the Notices service tells a caller it refused, in the Application's error families."""

from __future__ import annotations

from dlightrag.application.errors import ApplicationConflictError, ApplicationNotFoundError


class NoticesSchemaError(RuntimeError):
    """The Notices tables are missing or incompatible with this revision."""


class NoticeNotFoundError(ApplicationNotFoundError):
    """No Notice has this id for this reader. One that is another's is the same miss."""

    def __init__(self) -> None:
        super().__init__("No such notice")


class NoticeResolutionError(ApplicationConflictError):
    """A reader cannot mark a Notice Done that its producer resolves: it would only come back."""

    def __init__(self) -> None:
        super().__init__(
            "This notice leaves when the thing it points at is fixed; it cannot be marked done"
        )


__all__ = ["NoticeNotFoundError", "NoticeResolutionError", "NoticesSchemaError"]
