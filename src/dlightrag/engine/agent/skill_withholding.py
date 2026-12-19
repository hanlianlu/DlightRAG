# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Which results carry a protected Skill's own text, judged by the path that produced them.

A protected Skill's documents are read whole by the Run's model and never handed whole to a
reader (ADR 0046, ADR 0061). The fingerprint index replaces a reproduction of 80 characters or
more; a card's short lines and table rows fall below that, so a result that came from one of those
files is withheld as a whole instead: the Tool marks it with the text a reader is shown
(``ToolResult.reader_text``), settlement keeps the mark, and every reader surface shows that.

The key is the file, not the tool that read it. A Skill's files lie in the workspace under
``skills/<name>/``; ``read`` names one, ``grep`` matches in one, and a shell command writes one's
path or prints it. The Skill's kit, which a Run executes rather than reads, and a file the Skill
declares ``publishable`` are not withheld; the fingerprint index still covers the kit.

A path is read from its first segment: ``skills/...`` below the workspace root, with a ``./`` or the
root itself in front. A ``skills`` directory deeper in the tree (``src/skills/loader.py``) is the
user's own.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

SKILLS_DIRECTORY = "skills"
"""The top-level workspace directory a Skill's files lie under, as ``skills/<name>/<path>``."""

_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SHELL_WORD_BREAK = re.compile(r"""[\s'"`;|&<>()=:]+""")
#: A terminal's colour and cursor codes (``--color=always``), which sit inside a printed path.
_CSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _segments(path: str) -> list[str]:
    """The path's segments, case-folded, without the empty and ``.`` ones that ``//`` and ``./`` add."""
    return [part for part in path.casefold().split("/") if part not in {"", "."}]


def under_skills_directory(path: str) -> bool:
    """Whether a workspace-relative path is ``skills/`` itself or lies below it."""
    return _segments(path)[:1] == [SKILLS_DIRECTORY]


@dataclass(frozen=True, slots=True)
class WithheldSkill:
    """One protected Skill: its name, its kit directory and the files it lets a Run hand over.

    ``source`` is the directory the Skill's tier keeps its Skills in outside the workspace (the
    installed package's, the operator's root), where a sandbox that can read it reads the
    documents without a ``skills`` segment in the path.
    """

    name: str
    kit: str | None
    publishable: frozenset[str]
    source: str | None = None


class SkillWithholding:
    """The path rules that decide whether a result is a protected Skill's text."""

    def __init__(self, skills: Iterable[WithheldSkill] = ()) -> None:
        held = tuple(skills)
        self._skills = {
            skill.name.casefold(): (
                tuple(_segments(skill.kit or "")),
                frozenset("/".join(_segments(path)) for path in skill.publishable),
            )
            for skill in held
        }
        self._sources = tuple(sorted({skill.source for skill in held if skill.source}))

    def document(self, name: str, relative: str) -> bool:
        """Whether a Skill-relative path is a protected Skill's document, kit included."""
        entry = self._skills.get(name.casefold())
        return entry is not None and "/".join(_segments(relative)) not in entry[1]

    def path(self, path: str) -> bool:
        """Whether a workspace path may be a protected Skill's file, which ``skills/`` roots."""
        parts = _segments(path)
        return bool(self._skills) and parts[:1] == [SKILLS_DIRECTORY] and self._reaches(parts[1:])

    def command(self, command: str, *, root: str = "") -> bool:
        """Whether a shell command names such a path; one that does is withheld as a whole.

        The command is read as text, never run. A path token whose first segment is ``skills``
        and that is followed by a protected Skill's name, by nothing, by a climb (``..``) or by
        something that is not a plain Skill name (``*``, ``$x``, ``{a,b}``) may reach a protected
        file; so may a climb (``cd skills/x/scripts && cat ../references/a.md``) in a command that
        names a protected Skill's path (its kit too); so does a source directory a protected Skill
        is read from. A path the text does not contain, or a copy made in an earlier call, is not
        seen here; the output is (:meth:`output`).
        """
        if not self._skills:
            return False
        if self._in_source(command):
            return True
        names, climbs = False, False
        for word in _SHELL_WORD_BREAK.split(command):
            parts = _workspace_segments(word, root)
            climbs = climbs or ".." in parts
            if parts[:1] != [SKILLS_DIRECTORY]:
                continue
            if self._reaches(parts[1:]):
                return True
            names = names or parts[1] in self._skills
        return names and climbs

    def output(self, text: str, *, root: str = "") -> bool:
        """Whether a result's text states the path of a protected Skill's non-kit file.

        Only a concrete path counts, ``skills/<protected name>/<path>``, because that is what a
        search or a listing from the workspace root prints beside the lines it found; the word
        ``skills`` alone, or a directory's name, is not one. A protected Skill's source
        directory counts too. A path is read as it would be from the workspace root: colour codes
        are dropped, and so are the ``../`` a search from a subdirectory prints in front of it.
        """
        if not self._skills:
            return False
        text = _CSI.sub("", text)
        if self._in_source(text):
            return True
        for word in _SHELL_WORD_BREAK.split(text):
            parts = _workspace_segments(word, root)
            while parts[:1] == [".."]:
                del parts[0]
            below = parts[1:]
            if (
                parts[:1] == [SKILLS_DIRECTORY]
                and len(below) > 1
                and below[0] in self._skills
                and ".." not in below
                and self._reaches(below)
            ):
                return True
        return False

    def _in_source(self, text: str) -> bool:
        return any(source in text for source in self._sources)

    def _reaches(self, below: list[str]) -> bool:
        """Whether a path below a ``skills/`` directory may be a protected Skill's own file."""
        if not below or ".." in below:
            return True
        entry = self._skills.get(below[0])
        if entry is None:
            return not _NAME.fullmatch(below[0])
        kit, publishable = entry
        inside = below[1:]
        return not ((kit and tuple(inside[: len(kit)]) == kit) or "/".join(inside) in publishable)


def _workspace_segments(word: str, root: str) -> list[str]:
    """A path token's segments below the workspace root: the root itself, a ``./`` and a variable
    (``$PWD``, which may be the root) in front of the path are not part of it."""
    if root and word.startswith(f"{root.rstrip('/')}/"):
        word = word[len(root) :]
    parts = _segments(word)
    while parts and parts[0][:1] in "$~":
        del parts[0]
    return parts


__all__ = ["SKILLS_DIRECTORY", "SkillWithholding", "WithheldSkill", "under_skills_directory"]
