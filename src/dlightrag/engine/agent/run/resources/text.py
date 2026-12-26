# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Direct-text detection, strict decoding, line windows, and literal line search.

Decoding order is deterministic: a UTF byte-order mark, then a validated declared
charset, then a conservative ``charset-normalizer`` guess. Every path decodes
strictly and rejects replacement-character recovery so binary, mismatched, or
undecodable payloads surface as errors instead of lossy text.

A line is what ripgrep and ``wc -l`` count: it ends at a line feed and nowhere else (the kernel's
``split_lines``, which ``read`` pages a workspace file by too). The text a Resource reads is the text
``materialize(format='markdown')`` writes, so a line number printed here is the line number
``grep`` prints for the copy and ``read`` prints for it.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left
from dataclasses import dataclass

from charset_normalizer import from_bytes

from dlightrag.engine.agent.environment.errors import TOOL_RESULT_MAX_BYTES, TOOL_RESULT_MAX_LINES
from dlightrag.engine.agent.environment.text import line_count, split_lines
from dlightrag.engine.agent.run.resources.models import ResourceDecodeError, ResourceOffsetError
from dlightrag.engine.ai.tokens import estimate_tokens

# Bytes that legitimately appear in decoded single-/multi-byte text. High bytes
# stay in the set so UTF-8 and Latin text are not misread as binary; the decoder
# below still rejects them if no charset decodes the payload strictly.
_TEXT_BYTES = bytes(range(0x20, 0x7F)) + b"\t\n\r\f\b\x1b" + bytes(range(0x80, 0x100))
_BINARY_SAMPLE = 8192
_BINARY_RATIO = 0.30

# The token estimator's loosest bucket is four characters per token, so a token
# budget can never span more than this many characters.
_MAX_CHARS_PER_TOKEN = 4

#: How many matching lines a literal search lists, and how far around a match each is cut.
FIND_MAX_LINES = 50
FIND_CONTEXT_CHARS = 100
#: A run of white space within one line: any Unicode space but the line feed.
_SPACES = re.compile(r"[^\S\n]+")


def decode_text(content: bytes, *, declared_charset: str | None) -> str:
    """Decode *content* to text or raise :class:`ResourceDecodeError`."""
    if not content:
        return ""

    detected = _detect_bom(content)
    if detected is not None:
        encoding, offset = detected
        return _strict_decode(content[offset:], encoding)

    if declared_charset:
        return _strict_decode(content, declared_charset)

    if _looks_binary(content):
        raise ResourceDecodeError("resource content is not decodable text")

    best = from_bytes(content).best()
    if best is None:
        raise ResourceDecodeError("resource text encoding could not be determined")
    return _strict_decode(content, str(best.encoding))


def _strict_decode(data: bytes, encoding: str) -> str:
    try:
        decoded = data.decode(encoding)
    except (LookupError, UnicodeDecodeError) as exc:
        raise ResourceDecodeError(f"resource bytes are not valid {encoding}") from exc
    if "\ufffd" in decoded:
        raise ResourceDecodeError("resource text contains replacement characters")
    return decoded


def _detect_bom(content: bytes) -> tuple[str, int] | None:
    if content.startswith(b"\xef\xbb\xbf"):
        return ("utf-8-sig", 0)
    if content.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return ("utf-32", 0)
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return ("utf-16", 0)
    return None


def _looks_binary(content: bytes) -> bool:
    sample = content[:_BINARY_SAMPLE]
    if b"\x00" in sample:
        return True
    nontext = sample.translate(None, _TEXT_BYTES)
    return len(nontext) / len(sample) > _BINARY_RATIO


def line_offset(text: str, line: int) -> int | None:
    """The character offset where the 1-based *line* starts, or ``None`` past the last line."""
    position = 0
    for _ in range(line - 1):
        newline = text.find("\n", position)
        if newline < 0:
            return None
        position = newline + 1
    return position if position < len(text) else None


def line_window(
    text: str, *, offset: int, limit: int | None, max_window_tokens: int
) -> tuple[int, int]:
    """The character span from the 1-based line *offset* that one read of *text* can return.

    It ends at ``limit`` lines or where the token budget can reach, on a line boundary; the
    window builder then cuts it to the budget exactly. A read that names no ``limit`` is the
    default page of a workspace ``read``: the lines and bytes it is bounded to.
    """
    start = line_offset(text, offset)
    if start is None:
        raise ResourceOffsetError(offset, line_count(text))
    end = page_reach(text, start, max_window_tokens)
    if limit is None:
        end = min(end, _default_page_end(text, start))
    elif (after := line_offset(text, offset + limit)) is not None:
        end = min(end, after)
    return start, end


def page_reach(text: str, start: int, max_window_tokens: int) -> int:
    """Where a page of *max_window_tokens* tokens starting at *start* can reach at most: the end of
    the line the token budget lands in, or of the text. The window builder cuts it to the budget."""
    reach = start + max_window_tokens * _MAX_CHARS_PER_TOKEN
    if reach >= len(text):
        return len(text)
    newline = text.find("\n", reach - 1)
    return newline + 1 if newline >= 0 else len(text)


def _default_page_end(text: str, start: int) -> int:
    """Where the default page from *start* ends: whole lines within the line and byte bounds of a
    workspace ``read``, or the first line's leading characters when that line alone passes them."""
    size = 0
    end = start
    # A character is at least one byte, so this many characters are more than the bound allows.
    for number, line in enumerate(split_lines(text[start : start + TOOL_RESULT_MAX_BYTES + 1])):
        width = len(line.encode("utf-8"))
        if number == TOOL_RESULT_MAX_LINES or size + width > TOOL_RESULT_MAX_BYTES:
            break
        size += width
        end += len(line)
    if end > start:
        return end
    head = text[start : start + TOOL_RESULT_MAX_BYTES].encode("utf-8")[:TOOL_RESULT_MAX_BYTES]
    return start + len(head.decode("utf-8", errors="ignore"))


@dataclass(frozen=True, slots=True)
class LineMatches:
    """The first lines of a text that hold a literal, cut around the match, and how many there are.

    ``total`` counts the matching lines of the range searched, ``elsewhere`` those outside it.
    """

    shown: tuple[tuple[int, str], ...]
    total: int
    elsewhere: int = 0


def _fold(text: str) -> str:
    """What a search compares: compatibility-normalized (NFKC), case-folded, and with each run of
    white space within a line one space. Full-width digits and brackets, ligatures and no-break
    spaces read as their plain forms."""
    folded = unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", text).casefold())
    return _SPACES.sub(" ", folded)


def _folded_needle(needle: str) -> str:
    """The needle in the form a search compares: its white space is one space, then folded."""
    return _fold(re.sub(r"\s+", " ", needle))


def folded_contains(text: str, needle: str) -> bool:
    """Whether *text* holds *needle* by the rule ``find_lines`` matches by, within one line of it.

    The same fold (case, compatibility forms, white space), so a literal that finds a line of a
    Resource's text finds a name or a title the same way. A needle with nothing to match is
    refused, as ``find_lines`` refuses it.
    """
    wanted = _folded_needle(needle)
    if not wanted:
        raise ValueError("a find needs a needle")
    return wanted in _fold(text)


def _original_span(line: str, start: int, end: int) -> tuple[int, int]:
    """The span of *line* that folds to the characters from *start* to *end* of its folded form.

    Folding changes lengths: a ligature or ``ß`` widens, a run of spaces narrows, a mark composes
    into its base. A prefix of the line never folds shorter than a shorter prefix, so the first
    prefix that folds to ``start + 1`` characters ends the character the match opens on, and the
    first that folds to ``end`` ends the character it closes on.
    """

    def folded_length(length: int) -> int:
        return len(_fold(line[:length]))

    lengths = range(len(line) + 1)
    return (
        bisect_left(lengths, start + 1, key=folded_length) - 1,
        bisect_left(lengths, end, key=folded_length),
    )


def find_lines(
    text: str,
    needle: str,
    *,
    within: tuple[int, int] | None = None,
    limit: int = FIND_MAX_LINES,
    context: int = FIND_CONTEXT_CHARS,
) -> LineMatches:
    """The lines of *text* that hold *needle*, in order, as ``(line number, line)``.

    The match is literal, and *needle* and the text are compared in one folded form: ignoring
    case, with full-width and other compatibility forms read as their plain ones (``２０２４``
    is ``2024``, ``（同比）`` is ``(同比)``), and a run of white space of any kind in the needle
    or in a line standing for one space, since extracted text holds spaces that print as plain
    ones. The line is shown as written. A line longer than the match and ``context`` characters
    either side of it is cut there, an ellipsis on each cut side, and a line holds the match once
    however many times it occurs. ``within`` is the first and last line number searched, both
    included; matching lines outside it are only counted.
    """
    wanted = _folded_needle(needle)
    if not needle or not wanted:
        raise ValueError("a find needs a needle")
    # Folding keeps every line feed, so line *n* of the folded text is line *n* of the text.
    folded = _fold(text)
    shown: list[tuple[int, str]] = []
    total = 0
    elsewhere = 0
    line_start = 0
    line_number = 1
    original_start = 0
    original_number = 1
    position = 0
    while (hit := folded.find(wanted, position)) >= 0:
        start = folded.rfind("\n", 0, hit) + 1
        line_number += folded.count("\n", line_start, start)
        line_start = start
        end = folded.find("\n", hit)
        end = len(folded) if end < 0 else end
        position = end + 1
        if within and not within[0] <= line_number <= within[1]:
            elsewhere += 1
            continue
        total += 1
        if len(shown) < limit:
            while original_number < line_number:
                original_start = text.index("\n", original_start) + 1
                original_number += 1
            original_end = text.find("\n", original_start)
            line = text[original_start : len(text) if original_end < 0 else original_end]
            first, last = _original_span(line, hit - start, hit - start + len(wanted))
            low = max(0, first - context)
            high = min(len(line), last + context)
            shown.append(
                (
                    line_number,
                    ("…" if low else "") + line[low:high] + ("…" if high < len(line) else ""),
                )
            )
    return LineMatches(tuple(shown), total, elsewhere)


def build_text_windows(text: str, *, max_window_tokens: int) -> list[str]:
    """Split *text* into windows within the observation budget.

    Each window is an exact contiguous slice of *text*; concatenating every window
    in order reconstructs *text* with no drop or duplication. Windows normally span
    whole lines. A single line larger than one observation budget is split into
    character windows. They bound what a read returns; the read names the lines and
    characters of the span it returns itself.
    """
    if max_window_tokens < 1:
        raise ValueError("max_window_tokens must be positive")
    windows: list[str] = []
    pending: list[str] = []
    pending_tokens = 0

    def flush() -> None:
        nonlocal pending, pending_tokens
        if pending:
            windows.append("".join(pending))
            pending = []
            pending_tokens = 0

    for segment in split_lines(text):
        segment_tokens = max(1, estimate_tokens(segment))
        if segment_tokens > max_window_tokens:
            flush()
            windows.extend(_split_oversized_line(segment, max_window_tokens=max_window_tokens))
            continue
        if pending and pending_tokens + segment_tokens > max_window_tokens:
            flush()
        pending.append(segment)
        pending_tokens += segment_tokens
    flush()
    return windows


def _split_oversized_line(line: str, *, max_window_tokens: int) -> list[str]:
    """Split one over-budget physical line into character windows."""
    windows: list[str] = []
    start = 0
    while start < len(line):
        end = start + _fit_char_span(line, start, max_window_tokens=max_window_tokens)
        windows.append(line[start:end])
        start = end
    return windows


def _fit_char_span(line: str, start: int, *, max_window_tokens: int) -> int:
    """Return the largest character count from *start* within the token budget.

    The estimator never decreases as characters are appended, so a bisection
    finds the longest prefix that fits; at least one character always advances.
    """
    remaining = len(line) - start
    high = min(remaining, max_window_tokens * _MAX_CHARS_PER_TOKEN)
    if estimate_tokens(line[start : start + high]) <= max_window_tokens:
        return high
    low = 1
    while low < high:
        midpoint = (low + high + 1) // 2
        if estimate_tokens(line[start : start + midpoint]) <= max_window_tokens:
            low = midpoint
        else:
            high = midpoint - 1
    return low


__all__ = [
    "FIND_CONTEXT_CHARS",
    "FIND_MAX_LINES",
    "LineMatches",
    "build_text_windows",
    "decode_text",
    "find_lines",
    "folded_contains",
    "line_count",
    "line_window",
    "page_reach",
]
