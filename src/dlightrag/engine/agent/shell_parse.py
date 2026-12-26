# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Shared shell command lexical parsing for kernel and Run-layer analyzers.

Consolidates shell segment splitting (quotes, escapes, line continuations, heredocs),
wrapper unwrapping (``env``, ``nice``, ``timeout``, ``xargs``, ``uv run``, ``command``,
``exec``, ``nohup``, ``time``), word-boundary tokenization, and ANSI CSI stripping so
verifier detection, source-access promotion, and Skill path withholding share one parser.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Final

_ENV_ASSIGN_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_HEREDOC_RE: Final[re.Pattern[str]] = re.compile(
    r"<<(-?)\s*(?:'([^']+)'|\"([^\"]+)\"|([^\s;&|<>]+))"
)
_SHELL_WORD_BREAK: Final[re.Pattern[str]] = re.compile(r"""[\s'"`;|&<>()=:]+""")
#: Terminal CSI colour/cursor sequences and OSC sequences (e.g. ``--color=always``, window titles).
_CSI_RE: Final[re.Pattern[str]] = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"
)
_SHELL_LEAD_KEYWORDS: Final[frozenset[str]] = frozenset(
    {"(", "{", "!", "do", "then", "else", "elif"}
)
_UV_RUN_VALUE_FLAGS: Final[frozenset[str]] = frozenset(
    {
        "--with",
        "--with-editable",
        "--with-requirements",
        "--python",
        "-p",
        "--directory",
        "--project",
        "--from",
        "--extra",
        "--group",
        "--env-file",
        "--index",
        "--default-index",
        "--cache-dir",
    }
)
_XARGS_VALUE_FLAGS: Final[frozenset[str]] = frozenset({"-n", "-P", "-I", "-L", "-d", "-s", "-E"})
_TIMEOUT_VALUE_FLAGS: Final[frozenset[str]] = frozenset({"-s", "-k", "--signal", "--kill-after"})


@dataclass(frozen=True, slots=True)
class ShellSegment:
    """One simple-command segment of a shell command line and its trailing operator.

    ``terminator`` is one of ``""``, ``"&&"``, ``"||"``, ``";"``, ``"|"``, ``"|&"``,
    ``"&"``, or ``"\\n"``.
    """

    text: str
    terminator: str = ""


def strip_ansi(text: str) -> str:
    """Remove ANSI CSI escape sequences from terminal output."""
    return _CSI_RE.sub("", text)


def shell_words(text: str) -> list[str]:
    """Split shell command or output text into candidate path/word tokens."""
    return _SHELL_WORD_BREAK.split(text)


def split_shell_segments(command: str) -> list[ShellSegment]:
    """Split a shell command into individual simple-command segments with terminators.

    Respects single/double quotes, backslash escapes, ``\\\\\\n`` line continuations,
    redirection operators (``2>&1``, ``&>``, ``>|``), and heredoc bodies so operators
    inside inline scripts (``python3 -c "a; b"``) or heredocs stay attached to their
    invoking command.
    """
    segments: list[ShellSegment] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    pending_heredocs: list[tuple[str, bool]] = []
    i = 0
    length = len(command)

    def flush(terminator: str) -> None:
        part = "".join(buf).strip()
        if part:
            segments.append(ShellSegment(text=part, terminator=terminator))
        buf.clear()

    while i < length:
        ch = command[i]
        if in_single:
            buf.append(ch)
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\" and i + 1 < length:
                if command[i + 1] == "\n":
                    buf.append(" ")
                    i += 2
                    continue
                buf.append(ch)
                buf.append(command[i + 1])
                i += 2
                continue
            buf.append(ch)
            if ch == '"':
                in_double = False
            i += 1
            continue
        if ch == "\\" and i + 1 < length:
            if command[i + 1] == "\n":
                buf.append(" ")
                i += 2
                continue
            buf.append(ch)
            buf.append(command[i + 1])
            i += 2
            continue
        if ch == "'":
            in_single = True
            buf.append(ch)
            i += 1
            continue
        if ch == '"':
            in_double = True
            buf.append(ch)
            i += 1
            continue
        if ch == "#" and (not buf or buf[-1] in (" ", "\t", "\r", "\n", "(", ")")):
            # Unquoted '#' at a token boundary starts a shell comment through the newline.
            nl = command.find("\n", i + 1)
            i = length if nl == -1 else nl
            continue
        if ch == "<" and i + 1 < length and command[i + 1] == "<":
            if i + 2 < length and command[i + 2] == "<":
                buf.append("<<<")
                i += 3
                continue
            match = _HEREDOC_RE.match(command, i)
            if match is not None:
                strip_tabs = bool(match.group(1))
                delimiter = match.group(2) or match.group(3) or match.group(4) or ""
                if delimiter:
                    pending_heredocs.append((delimiter, strip_tabs))
                buf.append(match.group(0))
                i = match.end()
                continue
        if ch == "\n":
            if pending_heredocs:
                buf.append(ch)
                i += 1
                for delimiter, strip_tabs in pending_heredocs:
                    while i < length:
                        nl = command.find("\n", i)
                        line_end = length if nl == -1 else nl
                        line = command[i:line_end]
                        buf.append(line)
                        if nl != -1:
                            buf.append("\n")
                            i = nl + 1
                        else:
                            i = length
                        check = line.lstrip("\t") if strip_tabs else line
                        if check == delimiter:
                            break
                pending_heredocs.clear()
                flush("\n")
                continue
            flush("\n")
            i += 1
            continue
        if ch == ";":
            flush(";")
            i += 1
            continue
        if ch == "|":
            if buf and buf[-1] == ">":
                buf.append(ch)
                i += 1
                continue
            if i + 1 < length and command[i + 1] in ("|", "&"):
                flush(command[i : i + 2])
                i += 2
            else:
                flush("|")
                i += 1
            continue
        if ch == "&":
            # Keep redirection operators (>&1, 2>&1, &>, &>>) attached to the segment.
            if (buf and buf[-1] == ">") or (i + 1 < length and command[i + 1] == ">"):
                buf.append(ch)
                i += 1
                continue
            if i + 1 < length and command[i + 1] == "&":
                flush("&&")
                i += 2
            else:
                flush("&")
                i += 1
            continue
        buf.append(ch)
        i += 1
    flush("")
    return segments


def _strip_heredoc_bodies(segment: str) -> str:
    """Remove heredoc body lines from one command segment while preserving multiline quotes."""
    if "<<" not in segment:
        return segment
    out: list[str] = []
    in_single = False
    in_double = False
    pending_heredocs: list[tuple[str, bool]] = []
    i = 0
    length = len(segment)
    while i < length:
        ch = segment[i]
        if in_single:
            out.append(ch)
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\" and i + 1 < length:
                out.append(ch)
                out.append(segment[i + 1])
                i += 2
                continue
            out.append(ch)
            if ch == '"':
                in_double = False
            i += 1
            continue
        if ch == "\\" and i + 1 < length:
            out.append(ch)
            out.append(segment[i + 1])
            i += 2
            continue
        if ch == "'":
            in_single = True
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_double = True
            out.append(ch)
            i += 1
            continue
        if ch == "<" and i + 1 < length and segment[i + 1] == "<":
            if i + 2 < length and segment[i + 2] == "<":
                out.append("<<<")
                i += 3
                continue
            match = _HEREDOC_RE.match(segment, i)
            if match is not None:
                strip_tabs = bool(match.group(1))
                delimiter = match.group(2) or match.group(3) or match.group(4) or ""
                if delimiter:
                    pending_heredocs.append((delimiter, strip_tabs))
                out.append(match.group(0))
                i = match.end()
                continue
        if ch == "\n" and pending_heredocs:
            i += 1
            for delimiter, strip_tabs in pending_heredocs:
                while i < length:
                    nl = segment.find("\n", i)
                    line_end = length if nl == -1 else nl
                    line = segment[i:line_end]
                    i = length if nl == -1 else nl + 1
                    check = line.lstrip("\t") if strip_tabs else line
                    if check == delimiter:
                        break
            pending_heredocs.clear()
            if i < length:
                out.append("\n")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def unwrap_command_tokens(segment: str, *, strict: bool = False) -> list[str]:
    """Tokenize the command line of one segment and strip leading wrappers/assignments.

    Unwraps shell lead keywords, ``VAR=value`` environment assignments, leading
    redirections, and transparent wrapper invocations (``command``, ``exec``, ``nohup``,
    ``time``, ``env``, ``nice``, ``timeout``, ``xargs``, ``uv run``).

    Heredoc bodies are stripped first and the full remaining segment is tokenized before
    falling back to its first line so multiline quoted arguments stay intact. When
    ``strict`` is true, malformed quoting returns an empty list; otherwise it falls back
    to whitespace splitting.
    """
    candidate = _strip_heredoc_bodies(segment).strip()
    try:
        tokens = shlex.split(candidate, posix=True)
    except ValueError:
        first_line = candidate.split("\n", 1)[0]
        try:
            tokens = shlex.split(first_line, posix=True)
        except ValueError:
            if strict:
                return []
            tokens = first_line.split()
    index = 0
    count = len(tokens)
    while index < count:
        tok = tokens[index]
        if tok in _SHELL_LEAD_KEYWORDS:
            index += 1
            continue
        if tok.startswith(("(", "{")):
            stripped = tok.lstrip("({")
            if stripped:
                tokens[index] = stripped
            else:
                index += 1
            continue
        if _ENV_ASSIGN_RE.match(tok):
            index += 1
            continue
        if tok in ("<", ">", ">>", "2>", "1>", "&>", "&>>"):
            index += 2
            continue
        if tok.startswith(("<", ">", "2>", "1>", "&>")):
            index += 1
            continue
        cmd = PurePosixPath(tok).name
        if cmd in ("command", "exec", "nohup", "time"):
            index += 1
            while index < count and tokens[index].startswith("-"):
                index += 1
            continue
        if cmd == "env":
            index += 1
            while index < count:
                cur = tokens[index]
                if cur in ("-u", "--unset", "-C", "--chdir"):
                    index += 2
                elif cur.startswith("-") or _ENV_ASSIGN_RE.match(cur):
                    index += 1
                else:
                    break
            continue
        if cmd == "nice":
            index += 1
            while index < count and tokens[index].startswith("-"):
                cur = tokens[index]
                index += 2 if cur == "-n" else 1
            continue
        if cmd == "timeout":
            index += 1
            while index < count and tokens[index].startswith("-"):
                cur = tokens[index]
                index += 2 if cur in _TIMEOUT_VALUE_FLAGS else 1
            # Skip duration positional argument.
            if index < count:
                index += 1
            continue
        if cmd == "xargs":
            index += 1
            while index < count and tokens[index].startswith("-"):
                cur = tokens[index]
                index += 2 if cur in _XARGS_VALUE_FLAGS else 1
            continue
        if cmd == "uv" and index + 1 < count and tokens[index + 1] == "run":
            index += 2
            while index < count and tokens[index].startswith("-"):
                cur = tokens[index]
                if cur == "--":
                    index += 1
                    break
                index += 2 if cur in _UV_RUN_VALUE_FLAGS else 1
            continue
        return tokens[index:]
    return []


def segment_command_name(segment: str, *, strict: bool = False) -> str | None:
    """Return the invoked executable basename of one shell command segment."""
    tokens = unwrap_command_tokens(segment, strict=strict)
    if not tokens:
        return None
    return PurePosixPath(tokens[0]).name


__all__ = [
    "ShellSegment",
    "segment_command_name",
    "shell_words",
    "split_shell_segments",
    "strip_ansi",
    "unwrap_command_tokens",
]
