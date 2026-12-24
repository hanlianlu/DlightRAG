# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What a Skill about one subject declares, and the preparation a Run does for it (ADR 0090).

A Skill whose frontmatter names a ``subject`` is about one thing the Run must name before the Skill's
kit is of any use. ``materialize_skill`` takes that subject, calls the one preparer the Skill names
(a Run's own pinned capability, bound by the host that composed the Run), states what it did in the
receipt and writes it to the file the Skill declares, so the Skill's scripts can read what happened.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class SubjectDeclaration:
    """The subject a Skill is about, and what the runtime does for it when the kit is materialized."""

    kind: str
    """What the subject is, in the Skill's own word: a label in the record, not a type the runtime knows."""
    prepare: str
    """The name of the preparer the Run is composed with; a Run that holds none prepares nothing and says so."""
    record: str
    """The workspace-relative file the outcome is written to, for the Skill's scripts to read."""


@dataclass(frozen=True, slots=True)
class SubjectPreparation:
    """What a preparer did for the subject."""

    status: str
    """One word the Skill's scripts can branch on."""
    text: str
    """The account the Agent reads in the receipt."""
    detail: Mapping[str, Any] = field(default_factory=dict)
    """The facts behind it, as JSON-able values, kept in the record."""


#: A Run's preparer: the subject as the Agent typed it in, its preparation. A ``ValueError`` says the
#: subject is not one the preparer can use, before anything was done; any other answer is the preparation's.
type SubjectPreparer = Callable[[Mapping[str, str]], Awaitable[SubjectPreparation]]


__all__ = ["SubjectDeclaration", "SubjectPreparation", "SubjectPreparer"]
