# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A code name a comment or a living document puts in backticks is one the code has.

Nobody runs a comment, so it goes on naming what was renamed or removed, and the next reader
looks for it, or writes it again. The check states a fact and no more: every dotted part of the
name is an identifier or a word of a string in the code, or a file of that name is there. Whether
the sentence around the name is true is not checked.

A name of another project (a vendor's field, a library's internals) stands in
``outside_names.txt`` with whose it is, and leaves it when nothing names it any more.
``docs/upgrading.md`` is not read: what it names is what a release took away.
"""

from __future__ import annotations

import ast
import builtins
import io
import keyword
import re
import subprocess
import sys
import tokenize
import warnings
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import pytest

from tests.support.settings_models import names_a_config_field

ROOT = Path(__file__).resolve().parents[2]
OUTSIDE_NAMES = Path(__file__).with_name("outside_names.txt")
BUILTIN_SKILLS = "src/dlightrag/engine/agent/builtin_skills/"

#: A backticked identifier, dotted or not, or a file name with its folders; a Sphinx role's
#: ``~`` and a call's empty parentheses are not part of the name.
_TICKED = re.compile(
    r"`~?((?:[\w.-]+/)*[\w.-]+\.(?:py|ts|sh|md)|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)(?:\(\))?`"
)
_FILE_NAME = re.compile(r"[\w.-]+\.(?:py|ts|sh|md)\b")
_FILE_SUFFIXES = (".py", ".ts", ".sh", ".md")
_WORD = re.compile(r"[A-Za-z_]\w*")

_C_STYLE = re.compile(r"(?s:/\*.*?\*/)|^[ \t]*//.*", re.MULTILINE)
_HASH = re.compile(r"^[ \t]*#.*", re.MULTILINE)
#: What is a comment, and so no code, in each kind of file whose words are code. A comment at the
#: end of a line is left in: telling it from a string's ``#`` or ``//`` takes a parser.
_COMMENTS = {
    **dict.fromkeys((".ts", ".js", ".mjs", ".cjs", ".json"), _C_STYLE),
    **dict.fromkeys((".yaml", ".yml", ".toml", ".sh"), _HASH),
    ".css": re.compile(r"/\*.*?\*/", re.DOTALL),
    ".sql": re.compile(r"(?s:/\*.*?\*/)|^[ \t]*--.*", re.MULTILINE),
    ".html": re.compile(r"<!--.*?-->", re.DOTALL),
}


@dataclass
class Code:
    """What the repository's code holds, its comments and docstrings aside."""

    words: set[str] = field(
        default_factory=lambda: {*dir(builtins), *sys.stdlib_module_names, *keyword.kwlist}
    )
    paths: set[str] = field(default_factory=set)
    said_files: set[str] = field(default_factory=set)

    def add(self, name: str, text: str) -> list[tuple[int, str]]:
        """Read one tracked file, and return the ``(line, text)`` of its comments if it is Python."""
        self.paths.add(name)
        self.words.update(_WORD.findall(name))
        if name.endswith(".py"):
            return self._add_python(name, text)
        path = PurePosixPath(name)
        comments = (
            _HASH
            if path.name.startswith(("Dockerfile", "Makefile"))
            else _COMMENTS.get(path.suffix)
        )
        if comments is not None:
            self._add_string(comments.sub(" ", text))
        return []

    def _add_string(self, text: str) -> None:
        self.words.update(_WORD.findall(text))
        self.said_files.update(_FILE_NAME.findall(text))

    def _add_python(self, name: str, text: str) -> list[tuple[int, str]]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(text, filename=name)
        prose = [
            (token.start[0], token.string)
            for token in tokenize.generate_tokens(io.StringIO(text).readline)
            if token.type == tokenize.COMMENT
        ]
        # A string that is a statement of its own says something to the reader, not to the program.
        documentation: set[int] = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                documentation.add(id(node.value))
                prose.extend(enumerate(node.value.value.split("\n"), start=node.lineno))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                if isinstance(node.value, str) and id(node) not in documentation:
                    self._add_string(node.value)
                continue
            # Every other string an AST node holds is an identifier: a name, an attribute, an
            # argument, a keyword, an imported module.
            for _, value in ast.iter_fields(node):
                for item in value if isinstance(value, list) else [value]:
                    if isinstance(item, str):
                        self.words.update(_WORD.findall(item))
        return prose

    def has(self, name: str) -> bool:
        if name.endswith(_FILE_SUFFIXES):
            wanted = re.sub(r"^(?:\.\.?/)+", "", name)
            # A Run's workspace holds a built-in Skill at ``skills/<name>/``.
            wanted = re.sub(r"^skills/", "builtin_skills/", wanted)
            return PurePosixPath(wanted).name in self.said_files or any(
                path == wanted or path.endswith(f"/{wanted}") for path in self.paths
            )
        # A setting's variable is made of its field's path, so no line of code spells it.
        return all(part in self.words for part in name.split(".")) or (
            name.startswith("DLIGHTRAG_") and "__" in name and names_a_config_field(name)
        )


def is_code_name(name: str) -> bool:
    """A file name, or an identifier written as code writes one: with ``_`` or an inner capital.

    One character after the last ``_`` is a subscript of the mathematics (``X_t``, ``K_n``).
    """
    if name.endswith(_FILE_SUFFIXES):
        return True
    if re.search(r"_[A-Za-z0-9]$", name):
        return False
    return "_" in name or re.search(r"[a-z][A-Z]", name) is not None


def names_in(lines: Iterable[tuple[int, str]]) -> Iterator[tuple[int, str]]:
    for number, line in lines:
        for match in _TICKED.finditer(line):
            if is_code_name(match[1]):
                yield number, match[1]


#: Read as said of the code today, beside the documents of ``docs/`` and of the built-in Skills. The rest of
#: ``docs/research`` is evidence with a date.
_IN_FORCE = frozenset(
    {
        "README.md",
        "AGENTS.md",
        "CONTEXT.md",
    }
)


def is_living_document(name: str) -> bool:
    path = PurePosixPath(name)
    return (
        path.suffix == ".md"
        and name != "docs/upgrading.md"
        and (
            name in _IN_FORCE
            or path.parent.as_posix() in ("docs", "docs/adr")
            or name.startswith(BUILTIN_SKILLS)
        )
    )


def unknown_names(files: Mapping[str, str]) -> list[tuple[str, int, str]]:
    """``(path, line, name)`` of every name that ``files``, a repository's text, does not have."""
    code = Code()
    named: list[tuple[str, int, str]] = []
    for path, text in files.items():
        prose = code.add(path, text)
        if is_living_document(path):
            prose = list(enumerate(text.split("\n"), start=1))
        named.extend((path, number, name) for number, name in names_in(prose))
    return sorted({found for found in named if not code.has(found[2])})


def _tracked_texts() -> dict[str, str]:
    listed = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    texts: dict[str, str] = {}
    for name in filter(None, listed.stdout.split("\0")):
        path = ROOT / name
        if not path.is_file():  # deleted and not yet staged, or a link to a directory
            continue
        try:
            texts[name] = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:  # a binary file is still a file a comment may name
            texts[name] = ""
    return texts


def _outside_names() -> dict[str, str]:
    names: dict[str, str] = {}
    for line in OUTSIDE_NAMES.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, _, owner = (part.strip() for part in line.partition(":"))
        assert owner, f"{OUTSIDE_NAMES.name}: write `name: whose it is`, not {line!r}"
        assert name not in names, f"{OUTSIDE_NAMES.name}: {name} stands twice"
        names[name] = owner
    return names


def test_every_name_in_a_comment_or_a_living_document_is_in_the_code() -> None:
    outside = _outside_names()
    unknown = unknown_names(_tracked_texts())

    gone = [f"{path}:{line} {name}" for path, line, name in unknown if name not in outside]
    assert not gone, (
        "These comments or documents name what the code does not have. Call each what it is "
        "called now, or take the sentence out; if the name is another project's, add it to "
        f"tests/contracts/{OUTSIDE_NAMES.name} with whose it is.\n" + "\n".join(gone)
    )
    idle = sorted(outside.keys() - {name for _, _, name in unknown})
    assert not idle, (
        f"Take these lines out of tests/contracts/{OUTSIDE_NAMES.name}: no comment or document "
        "names them any more, or the code has them now.\n" + "\n".join(idle)
    )


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("src/a.py", "# see `gone_name`\n"),
        ("src/a.py", '"""See :func:`~pkg.gone_name`."""\n'),
        ("src/a.py", 'x = 1\n"""As ``GoneName()`` does."""\n'),
        ("docs/a.md", "Run `tools/gone_name.sh`.\n"),
    ],
    ids=["comment", "role", "attribute-docstring", "document"],
)
def test_a_name_the_code_does_not_have_is_found(path: str, text: str) -> None:
    ((found_in, _, name),) = unknown_names({path: text})

    assert found_in == path
    assert "gone" in name.lower()


def test_a_name_counts_as_there_only_when_code_holds_it() -> None:
    files = {
        "src/a.py": "# `kept_name`, `said_name`, `yaml_name`, `a.py`, `made.md`, `X_t`, `plain`\n"
        "# `only_in_a_comment`\n"
        "def kept_name():\n    return 'said_name', 'made.md'\n",
        "deploy.yaml": "# only_in_a_comment:\nyaml_name: 1\n",
    }

    assert unknown_names(files) == [("src/a.py", 2, "only_in_a_comment")]
