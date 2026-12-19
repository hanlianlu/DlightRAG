# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Strict text decoding, line-ending preservation and the one way a text is split into lines."""

from __future__ import annotations

from dataclasses import dataclass

_UTF16_LE = b"\xff\xfe"
_UTF16_BE = b"\xfe\xff"
_UTF8_BOM = b"\xef\xbb\xbf"


@dataclass(frozen=True, slots=True)
class DecodedText:
    """File bytes decoded with the encoding and newline style to restore."""

    text: str
    encoding: str
    newline: str
    mixed_newlines: bool
    bom: bytes = b""


def decode_agentspace_text(data: bytes) -> DecodedText:
    """Decode UTF-8 or BOM-tagged UTF-16. Refuse charset guessing."""
    if data.startswith(_UTF16_LE):
        return _from_decoded(data.decode("utf-16-le").lstrip("\ufeff"), "utf-16-le", bom=_UTF16_LE)
    if data.startswith(_UTF16_BE):
        return _from_decoded(data.decode("utf-16-be").lstrip("\ufeff"), "utf-16-be", bom=_UTF16_BE)
    if data.startswith(_UTF8_BOM):
        return _from_decoded(data.decode("utf-8-sig"), "utf-8", bom=_UTF8_BOM)
    try:
        return _from_decoded(data.decode("utf-8"), "utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(
            "file is not UTF-8 or BOM-tagged UTF-16; convert it before reading"
        ) from exc


def encode_agentspace_text(decoded: DecodedText, text: str) -> bytes:
    """Restore the original encoding and newline style."""
    body = text
    if decoded.newline == "\r\n":
        body = text.replace("\n", "\r\n")
    elif decoded.newline == "\r":
        body = text.replace("\n", "\r")
    return decoded.bom + body.encode(decoded.encoding)


def _from_decoded(text: str, encoding: str, *, bom: bytes = b"") -> DecodedText:
    crlf = text.count("\r\n")
    stripped = text.replace("\r\n", "")
    cr = stripped.count("\r")
    lf = stripped.count("\n")
    mixed = sum(1 for count in (crlf, cr, lf) if count > 0) > 1
    if crlf and not cr and not lf:
        newline = "\r\n"
    elif cr and not crlf and not lf:
        newline = "\r"
    else:
        newline = "\n"
    return DecodedText(
        text=lf_text(text), encoding=encoding, newline=newline, mixed_newlines=mixed, bom=bom
    )


def lf_text(text: str) -> str:
    """*text* with every line break a line feed: a carriage return, alone or before one, is one.

    A workspace ``read`` shows a file this way, and a Resource's text is made this way, so the three
    readers (``read``, ``grep`` on a ``materialize(format='markdown')`` copy, ``read_resource``)
    count the same lines.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n")


def split_lines(text: str) -> list[str]:
    """*text* as its lines, each keeping its line feed; the last has none when the text has no final one.

    Only a line feed ends a line. ``str.splitlines`` also ends one at a form feed, U+2028 and a few
    more, which a converted document can hold and ripgrep does not count.
    """
    lines = [line + "\n" for line in text.split("\n")]
    lines[-1] = lines[-1][:-1]
    if not lines[-1]:
        lines.pop()
    return lines


def line_count(text: str) -> int:
    """How many lines *text* has, as :func:`split_lines` splits it."""
    return text.count("\n") + (1 if text and not text.endswith("\n") else 0)


__all__ = [
    "DecodedText",
    "decode_agentspace_text",
    "encode_agentspace_text",
    "lf_text",
    "line_count",
    "split_lines",
]
