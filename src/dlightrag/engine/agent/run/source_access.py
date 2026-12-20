# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The record of how the Session reached each public source, kept in the workspace for a Skill's scripts.

A Skill that reports what it cited needs to say which of its sources the Run opened and which it only
saw named in a search result. A script run in the workspace cannot see the Run's Evidence or its
Resources, so the runtime writes what they say to the file the Skill declares (``source_access`` in
its frontmatter, ADR 0107) and keeps it current: after every call, once the Skill is active, the file
is the Session's record as it stands, and a call that changed nothing writes nothing.

The file is the runtime's claim about the Session and a Skill's scripts read it; it is not a check, and
nothing here refuses a call. A Skill that declares no such file has none made for it. The record is
the Session's, so a Child's reading counts as the Run's own (ADR 0057): a Child notes what it reached
in its own ledger, and the parent's ledger takes it in when the Child's outcome is adopted.

The access of each source is Evidence's to say (``engine/evidence/access.py``); this module is the one
place that writes it to the workspace, through the same write the ``write`` tool makes, so the file is
held by the workspace's quota and inventory like any other.
"""

from __future__ import annotations

import json
import logging
import re
import shlex
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Final

from pydantic import BaseModel

from dlightrag.engine.agent.environment.access import AccessScheduler, PathAccess
from dlightrag.engine.agent.environment.errors import PathRejected
from dlightrag.engine.agent.environment.execution import ExecutionEnvironment
from dlightrag.engine.agent.skill_delivery import DeliveryLedger
from dlightrag.engine.agent.tools.contracts import (
    AgentspaceInventoryFacts,
    AgentTool,
    ToolResult,
    ToolRuntime,
)
from dlightrag.engine.agent.tools.files import (
    agentspace_integrity_refusal,
    replace_agentspace_file,
)
from dlightrag.engine.evidence.access import SourceAccess, SourceReach, access_record
from dlightrag.engine.evidence.ledger import EvidenceLedger

logger = logging.getLogger(__name__)

_PROMOTING_TOOLS: Final[frozenset[str]] = frozenset({"read", "view", "grep", "bash"})

#: Commands and interpreters that actually read or parse file contents in ``bash``.
#: Metadata, listing, copy/move, and delete commands (``ls``, ``rm``, ``mv``, ``cp``, ``stat``,
#: ``wc``, ``touch``, ``chmod``, ``mkdir``, ``find``, ``basename``, ``dirname``, ``echo``) are
#: intentionally excluded so they never promote ``copied`` to ``read``.
_BASH_READER_COMMANDS: Final[frozenset[str]] = frozenset(
    {
        "cat",
        "head",
        "tail",
        "less",
        "more",
        "sed",
        "awk",
        "grep",
        "rg",
        "egrep",
        "fgrep",
        "jq",
        "yq",
        "python",
        "python3",
        "node",
        "perl",
        "ruby",
        "pdftotext",
        "strings",
        "cut",
        "sort",
        "uniq",
        "tr",
        "diff",
    }
)
_PYTHON_BIN_RE: Final[re.Pattern[str]] = re.compile(r"^python(\d+(\.\d+)*)?$")
_ENV_ASSIGN_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_HEREDOC_RE: Final[re.Pattern[str]] = re.compile(
    r"<<(-?)\s*(?:'([^']+)'|\"([^\"]+)\"|([^\s;&|<>]+))"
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


def record_bytes(sources: Iterable[SourceAccess]) -> bytes:
    """The file's content: every source the Session reached, once, by the address it is known by.

    ``given_urls`` are the other addresses the Run named the same source by, so a reader that cites
    one of them finds it; a source with none states none. A source whose Resource the Run never
    registered has a null ``resource_id``.
    """
    return (
        json.dumps({"resources": access_record(sources)}, indent=2, ensure_ascii=False) + "\n"
    ).encode()


def _workspace_relpath(environment: ExecutionEnvironment, raw_path: object) -> str | None:
    """Resolve a workspace-relative path argument to a canonical posix relative path."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    try:
        resolved = environment.resolve(raw_path)
    except PathRejected:
        return None
    try:
        rel = resolved.relative_to(environment.root).as_posix()
    except ValueError:
        return None
    return rel


def _result_text(result: ToolResult) -> str:
    return result.text_content


def _split_shell_segments(command: str) -> list[str]:
    """Split a shell command string into individual simple-command segments.

    Respects single/double quotes, backslash escapes, and heredoc bodies so operators inside
    inline scripts (``python3 -c "a; b"``) or heredocs stay attached to their invoking command.
    """
    segments: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    pending_heredocs: list[tuple[str, bool]] = []
    i = 0
    length = len(command)

    def flush() -> None:
        part = "".join(buf).strip()
        if part:
            segments.append(part)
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
            buf.append(ch)
            if ch == "\\" and i + 1 < length:
                buf.append(command[i + 1])
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue
        if ch == "\\" and i + 1 < length:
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
                flush()
                continue
            flush()
            i += 1
            continue
        if ch in (";", "|", "&"):
            flush()
            if ch in ("|", "&") and i + 1 < length and command[i + 1] == ch:
                i += 2
            else:
                i += 1
            continue
        buf.append(ch)
        i += 1
    flush()
    return segments


def _is_bash_reader_command(command_name: str) -> bool:
    return command_name in _BASH_READER_COMMANDS or bool(_PYTHON_BIN_RE.fullmatch(command_name))


def _segment_command_name(segment: str) -> str | None:
    """Return the invoked executable basename of one shell command segment, unwrapping wrappers."""
    first_line = segment.split("\n", 1)[0]
    try:
        tokens = shlex.split(first_line, posix=True)
    except ValueError:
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
        if tok in ("<", ">", ">>", "2>", "1>", "&>"):
            index += 2
            continue
        if tok.startswith(("<", ">", "2>", "1>", "&>")):
            index += 1
            continue
        cmd = Path(tok).name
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
        return cmd
    return None


def _references_materialized_path(
    text: str, mat_path: str, environment: ExecutionEnvironment
) -> bool:
    """Return whether ``text`` references ``mat_path`` by exact relpath or word-bounded filename."""
    escaped_rel = re.escape(mat_path)
    if "/" in mat_path:
        if re.search(rf"(?<![A-Za-z0-9_.-])(?:\./)?{escaped_rel}(?![A-Za-z0-9_./-])", text):
            return True
    else:
        if re.search(rf"(?<![A-Za-z0-9_./-])(?:\./)?{escaped_rel}(?![A-Za-z0-9_./-])", text):
            return True
        abs_path = re.escape((environment.root / mat_path).as_posix())
        if re.search(rf"(?<![A-Za-z0-9_.-]){abs_path}(?![A-Za-z0-9_./-])", text):
            return True
    name = Path(mat_path).name
    if name != mat_path and ("." in name or len(name) >= 5):
        escaped_name = re.escape(name)
        if re.search(rf"(?<![A-Za-z0-9_./-])(?:\./)?{escaped_name}(?![A-Za-z0-9_./-])", text):
            return True
    return False


def _promoted_materialized_reaches(
    tool_name: str,
    raw: BaseModel,
    result: ToolResult,
    *,
    environment: ExecutionEnvironment | None,
    materialized_paths: Mapping[str, SourceReach],
) -> list[SourceReach]:
    """Upgrade previously materialized (``copied``) resources to ``read`` once the workspace file
    is actually inspected via ``read``, ``view``, ``grep``, or a file-reading ``bash`` command."""
    if environment is None or not materialized_paths or result.is_error:
        return []
    promoted: list[SourceReach] = []
    if tool_name in ("read", "view"):
        rel = _workspace_relpath(environment, getattr(raw, "path", None))
        if rel is not None and (held := materialized_paths.get(rel)) is not None:
            promoted.append(replace(held, access="read"))
    elif tool_name == "grep":
        rel = _workspace_relpath(environment, getattr(raw, "path", "."))
        if rel is not None:
            if (held := materialized_paths.get(rel)) is not None:
                promoted.append(replace(held, access="read"))
            else:
                text = _result_text(result)
                prefix = "" if rel == "." else f"{rel}/"
                for mat_path, held in materialized_paths.items():
                    if prefix and not mat_path.startswith(prefix):
                        continue
                    if _references_materialized_path(text, mat_path, environment):
                        promoted.append(replace(held, access="read"))
    elif tool_name == "bash":
        command = getattr(raw, "command", None)
        if isinstance(command, str) and command:
            reader_segments = [
                segment
                for segment in _split_shell_segments(command)
                if (cmd := _segment_command_name(segment)) is not None
                and _is_bash_reader_command(cmd)
            ]
            if reader_segments:
                for mat_path, held in materialized_paths.items():
                    if any(
                        _references_materialized_path(segment, mat_path, environment)
                        for segment in reader_segments
                    ):
                        promoted.append(replace(held, access="read"))
    return promoted


def recording_source_access(
    tool: AgentTool,
    *,
    evidence: EvidenceLedger,
    ledger: DeliveryLedger | None,
    environment: ExecutionEnvironment | None,
    scheduler: AccessScheduler,
    keeps_file: bool,
) -> AgentTool:
    """The tool with what it did to a source noted, and the file of each active Skill kept current.

    A call that read the original of a Resource or copied it states that on its result
    (``ToolEffects.reached``), and the ledger notes it. When ``materialize`` copies a Resource into
    the workspace, ``evidence`` durably tracks the workspace path so subsequent ``read``, ``view``,
    ``grep``, or file-reading ``bash`` inspections of that file promote its reach from ``copied``
    to ``read`` — including within the same batch, across turns/resumes, and after Child→Parent
    evidence merges. The file is written after the call, in source order, for every Skill the
    Session has activated that declares one; the Child Session of a Run notes what it reached and
    leaves the file to the parent, whose ledger takes the Child's in.
    """
    warned: set[str] = set()
    tool_name = tool.name

    async def execute(raw: BaseModel, runtime: ToolRuntime) -> ToolResult:
        result = await tool.execute(raw, runtime)
        reached = () if result.is_error else result.effects.reached
        could_promote = (
            not result.is_error and tool_name in _PROMOTING_TOOLS and environment is not None
        )
        paths = ledger.source_access_paths() if keeps_file and ledger is not None else ()
        if not reached and not could_promote and not (paths and environment is not None):
            return result
        # The ledger is shared by the calls of a batch that run at once, and the record is what the
        # calls before this one left in it, so both recording and materialized-path promotion run
        # strictly in source order.
        await runtime.in_source_order()
        for fact in reached:
            reach = SourceReach(fact.resource_id, fact.url, fact.access, fact.given_urls)
            evidence.note_reach(reach)
            if tool_name == "materialize" and fact.access == "copied" and environment is not None:
                rel = _workspace_relpath(environment, getattr(raw, "path", None))
                if rel is not None:
                    evidence.note_materialized(rel, reach)
        if could_promote:
            for reach in _promoted_materialized_reaches(
                tool_name,
                raw,
                result,
                environment=environment,
                materialized_paths=evidence.materialized_reaches(),
            ):
                evidence.note_reach(reach)
        if not paths or environment is None:
            return result
        content = record_bytes(evidence.source_accesses())
        for path in paths:
            try:
                written = await _keep(environment, scheduler, path, content)
            except _Unkept:
                if path not in warned:
                    warned.add(path)
                    logger.warning("The source access record %s could not be kept current", path)
                continue
            if written is not None:
                result = _with_inventory(result, written)
        return result

    return replace(tool, execute=execute)


class _Unkept(Exception):
    """The record could not be written: a latched workspace, a quota, a path that is a directory.

    A stale file and a log line, never a failed call: the record states what the Session did, and
    what the Session did does not depend on it.
    """


async def _keep(
    environment: ExecutionEnvironment, scheduler: AccessScheduler, path: str, content: bytes
) -> AgentspaceInventoryFacts | None:
    """Write the record unless the workspace already holds exactly it; the inventory fact of a write."""
    if agentspace_integrity_refusal(environment) is not None:
        raise _Unkept
    try:
        target = environment.resolve(path)
    except PathRejected as exc:
        raise _Unkept from exc
    async with scheduler.hold(PathAccess(path=str(target), kind="read")):
        kind = environment.stat_kind(target)
        if kind == "file" and environment.read_bytes(target) == content:
            return None
    if kind == "directory":
        raise _Unkept
    written = await replace_agentspace_file(environment, scheduler, target, content)
    if isinstance(written, ToolResult):
        raise _Unkept
    return written


def _with_inventory(result: ToolResult, written: AgentspaceInventoryFacts) -> ToolResult:
    """The result with the file the runtime wrote counted in the workspace inventory it reports.

    The inventory of a call that scanned the whole workspace stays a whole scan, with the record
    last, so the file is in it as it stands after the write.
    """
    held = result.effects.workspace_inventory
    inventory = (
        written if held is None else replace(held, upserts=(*held.upserts, *written.upserts))
    )
    return replace(result, effects=replace(result.effects, workspace_inventory=inventory))


__all__ = ["record_bytes", "recording_source_access"]
