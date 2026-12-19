# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The gate a Run's file passes before it leaves the workspace: no protected Skill's document goes out.

A file leaves by two roads, an Artifact the Run publishes and a file the Agent Browser uploads, and
both put it to the same three questions (ADR 0046, ADR 0061): are its bytes a protected Skill's
document, does a container hold one, do its words reproduce one. A Module may not import another,
so the answer lives here, in the harness, and raises :class:`ProtectedFileError`. It reads a text
file as the page it renders, which is Evidence's rule, so it is of the Run layer and not the kernel.
"""

from __future__ import annotations

import bz2
import gzip
import hashlib
import html
import lzma
import mimetypes
import re
import tarfile
import zipfile
from collections.abc import Collection
from io import BytesIO
from pathlib import PurePosixPath

from dlightrag.engine.agent.skill_protection import ProtectedTextIndex
from dlightrag.engine.evidence.citations.markdown import rendered_text

IMAGE_MEDIA = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})
VIDEO_MEDIA = frozenset({"video/mp4", "video/quicktime", "video/webm"})
OOXML_MEDIA_BY_SUFFIX = {
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}
_OOXML_MEDIA = frozenset(OOXML_MEDIA_BY_SUFFIX.values())
_OLE_MEDIA = frozenset(
    {
        "application/msword",
        "application/vnd.ms-excel",
        "application/vnd.ms-powerpoint",
    }
)
_NON_PROSE_MEDIA = frozenset({"application/zip", *IMAGE_MEDIA, *VIDEO_MEDIA})
"""Media types whose bytes are not prose. The gate reads a PDF through the renderer the image
ships, Office Open XML through its XML and everything else as UTF-8 or UTF-16; the legacy OLE
formats have no reader here, which ADR 0061 states as a limit."""

MIN_PUBLISHED_REPRODUCTION_CHARS = 320
"""Shortest verified run of a protected document's own text that refuses a file.

A file leaves whole or not at all, so the bar is longer than a reader surface's: a deliverable
may quote a Skill's line or carry a table row, and a paragraph or a copied body is a
reproduction (ADR 0046, ADR 0061).
"""


class ProtectedFileError(ValueError):
    """A file is a protected Skill's document or reproduces one; the text says which."""


def _container_kind(content: bytes) -> str | None:
    """What a container is by its own bytes, so a name that lies does not hide one.

    A Run names its own deliverables and the media map reads the name, so this is the second
    look. Recognised: a zip (which an Office file also is) and the wrappers a tar arrives in.
    """
    if content.startswith(b"PK\x03\x04"):
        return "zip"
    if len(content) > 262 and content[257:262] == b"ustar":
        return "tar"
    if content.startswith((b"\x1f\x8b", b"BZh", b"\xfd7zXZ", b"\x28\xb5\x2f\xfd")):
        return "compressed"
    return None


def refuse_digest(subject: str, content: bytes, protected_digests: Collection[str]) -> None:
    """Refuse a file, or a container member, whose bytes are a protected Skill's document.

    A document inside a zip or an Office file is the same document: digesting only the outer
    bytes would leave the delivery archive — the case this rule exists for — open.
    """
    if hashlib.sha256(content).hexdigest() in protected_digests:
        raise ProtectedFileError(
            f"{subject} is a Skill document, which is its author's to publish and not this "
            "Run's. Deliver what the Run produced instead."
        )


_MARKUP_TAG = re.compile(r"<[^>]{0,4096}>")
"""One markup tag, removed before a text file is read for its words.

A tag between two words of a copied paragraph would otherwise split the run at every
formatting boundary, and a reader of the rendered file would never see the tag at all.
Inline tags are removed with nothing in their place, because they take none: ``<b>T</b>he``
reads ``The``. A block boundary reads as whitespace.
"""

_HTML_BLOCK_TAG = re.compile(
    r"</?(?:p|div|br|hr|li|ul|ol|tr|td|th|table|thead|tbody|h[1-6]|section|article|header|"
    r"footer|blockquote|pre|figure|figcaption|dl|dt|dd)\b[^>]{0,4096}>",
    re.IGNORECASE,
)
_OOXML_BLOCK_TAG = re.compile(r"</(?:w:p|w:tr|w:tc|a:p|a:tr|w:tbl)>|<w:br\s*/>")

_OOXML_TEXT = re.compile(r"<[^>]{0,4096}>")
_UTF16_BOM = (b"\xff\xfe", b"\xfe\xff")
_MAX_READABLE_CHARS = 16 * 1024 * 1024
"""Longest text the content gate reads out of one file.

A document past it is refused as unverifiable rather than read part-way: the words after the
bound would be published unscanned, and a file too large to check is not one this gate can
pass.
"""


class _UnverifiableDocument(Exception):
    """A file whose words this process cannot read to the end."""


def _decode_text(content: bytes) -> str | None:
    """A text file's characters, or None when the bytes are not text this build can read."""
    if content.startswith(_UTF16_BOM):
        try:
            return content.decode("utf-16")
        except UnicodeDecodeError:
            return None
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        pass
    # A UTF-16 file written without a BOM. ASCII text in that encoding is half NUL bytes, but a
    # CJK document is not, so the order is decided by which one reads as text.
    if len(content) >= 2 and len(content) % 2 == 0:
        for codec in ("utf-16-le", "utf-16-be"):
            try:
                decoded = content.decode(codec)
            except UnicodeDecodeError:
                continue
            if _looks_like_text(decoded):
                return decoded
    return None


def _looks_like_text(text: str) -> bool:
    """Whether a decoded string is prose rather than the same bytes read as the wrong encoding."""
    sample = text[:4096]
    if not sample:
        return True
    printable = sum(1 for character in sample if character.isprintable() or character in "\t\n\r")
    return printable / len(sample) >= 0.95


def _office_open_xml_text(content: bytes) -> str | None:
    """The words of a Word, Excel or PowerPoint file, in the order its parts carry them.

    Every one of these is a zip of XML whose text is split into runs at formatting choices, so
    the words are read by stripping tags from each part and joining the parts: a run split into
    one element per word reads as the sentence it is. The layout parts and relationships hold
    no words.
    """
    try:
        with zipfile.ZipFile(BytesIO(content)) as archive:
            parts = [
                name
                for name in archive.namelist()
                if name.endswith(".xml")
                and (
                    name.startswith("word/")
                    or name.startswith("xl/")
                    or name.startswith("ppt/slides/")
                    or name == "xl/sharedStrings.xml"
                )
            ]
            chunks: list[str] = []
            for name in sorted(parts):
                try:
                    part = archive.read(name).decode("utf-8", errors="ignore")
                except OSError, KeyError, RuntimeError:
                    continue
                # Paragraph and row boundaries are words apart; a run boundary inside a word
                # is not, and the writer splits one word into several runs routinely.
                text_part = _OOXML_BLOCK_TAG.sub(" ", part)
                chunks.append(html.unescape(_OOXML_TEXT.sub("", text_part)))
                if sum(len(chunk) for chunk in chunks) > _MAX_READABLE_CHARS:
                    raise _UnverifiableDocument(name)
    except OSError, zipfile.BadZipFile, RuntimeError:
        return None
    return " ".join(chunks)


def _pdf_text(content: bytes) -> str | None:
    """The words a PDF shows, through the renderer the product already ships.

    Imported here rather than at module load: the library carries a rendering engine, and a
    deployment that publishes no PDF should not pay for it at boot.
    """
    import pypdfium2

    try:
        document = pypdfium2.PdfDocument(content)
    except Exception:
        return None
    chunks: list[str] = []
    try:
        for page in document:
            try:
                text_page = page.get_textpage()
                chunks.append(text_page.get_text_range())
            finally:
                page.close()
            if sum(len(chunk) for chunk in chunks) > _MAX_READABLE_CHARS:
                raise _UnverifiableDocument("page")
    except Exception:
        return None
    finally:
        document.close()
    return "\n".join(chunks)


def _member_media_type(name: str) -> str | None:
    """The media type a container member must be read as.

    A member's name is chosen by whoever built the archive, so it cannot prove the member is
    binary: a text reproduction named ``notes.png`` is still words a reader would get. Only the
    formats that need their own reader (a PDF, an Office Open XML part) and a tagged page keep
    their type; everything else is read as text, and bytes that are not text are skipped by the
    decoder.
    """
    suffix = PurePosixPath(name).suffix.lower()
    if suffix == ".pdf":
        return "application/pdf"
    if suffix in {".xhtml", ".xht", ".html", ".htm"}:
        return "text/html"
    return OOXML_MEDIA_BY_SUFFIX.get(suffix)


def _readable_text(content: bytes, media_type: str | None) -> str | None:
    """What a reader would read out of one file, or None when this build cannot tell.

    The digest gate reads the file's bytes, so a copy of a Skill document under any name is
    already refused; this reads what the file *says*, which is the road the digest cannot see —
    the Run writing the document's method into a page, a note, or a report it produced (ADR
    0061). A media type the form checks read as structure is read here as words, because "PDF"
    and "docx" are formats a reader opens, not binary payloads.
    """
    try:
        if media_type in _OOXML_MEDIA:
            return _office_open_xml_text(content)
        if media_type == "application/pdf":
            return _pdf_text(content)
    except _UnverifiableDocument as exc:
        raise ProtectedFileError(
            f"A document could not be read to its end ({exc}); deliver a smaller file.",
        ) from exc
    if media_type is not None and (
        media_type.startswith(("image/", "video/")) or media_type in _NON_PROSE_MEDIA
    ):
        return None
    if media_type in _OLE_MEDIA:
        # No reader for the legacy OLE formats in this process; ADR 0061 states the limit.
        return None
    text = _decode_text(content)
    if text is None:
        return None
    if media_type is not None and media_type.startswith(("text/html", "application/xhtml")):
        text = html.unescape(_MARKUP_TAG.sub("", _HTML_BLOCK_TAG.sub(" ", text)))
    elif media_type is None or media_type.startswith("text/"):
        # A page's own text is what a reader reads; Markdown links split a reproduction in the
        # source and hold it whole on the page, and the page is what the reader is handed. A
        # plain text file is rendered too: the renderer leaves it as it is, and a `.md` whose
        # detected type is plain text still gets its links folded into the words they show.
        text = rendered_text(text)
    return text


def refuse_reproduction(
    protected_text: ProtectedTextIndex | None,
    subject: str,
    content: bytes,
    media_type: str | None = None,
    *,
    minimum: int = MIN_PUBLISHED_REPRODUCTION_CHARS,
) -> None:
    """Refuse a file whose words reproduce a protected Skill document's own text.

    ``minimum`` is how long a verbatim run must be to count: a published file is held to the long
    one, and a line that is shown on a lock screen to the short one a ``bash`` result is masked at.
    """
    if protected_text is None or not protected_text:
        return
    text = _readable_text(content, media_type)
    if text is None and media_type is not None:
        # The declared reader declined: a member named for a format it is not. Words are
        # words under any name, so the bytes are tried as text before they are let through.
        text = _decode_text(content)
    if text is None:
        return
    if protected_text.contains(text, minimum=minimum):
        raise ProtectedFileError(
            f"{subject} reproduces a Skill document's own text, which is its author's to "
            "publish and not this Run's. Deliver what the Run produced instead.",
        )


def inspect_container(
    content: bytes,
    protected_digests: Collection[str],
    protected_text: ProtectedTextIndex | None = None,
    *,
    depth: int = 2,
    protected_text_exempt_names: Collection[str] = (),
) -> None:
    """Look inside a container as far as it can be opened, and refuse a protected member.

    An unrecognised or unopenable container is left alone: this is a rule about a Skill's own
    documents, not a ban on delivering archives, and
    [ADR 0046](../../../../../docs/adr/0046-a-skills-documents-are-its-authors-to-publish.md) states
    that limit rather than pretending the check is exhaustive.
    """
    if (not protected_digests and not protected_text) or depth <= 0:
        return
    exempt_names = {name.casefold() for name in protected_text_exempt_names}
    kind = _container_kind(content)
    if kind is None:
        return
    if kind == "zip":
        try:
            with zipfile.ZipFile(BytesIO(content)) as archive:
                for entry in archive.infolist():
                    if entry.is_dir():
                        continue
                    member = archive.read(entry)
                    refuse_digest(f"Member {entry.filename}", member, protected_digests)
                    if PurePosixPath(entry.filename).name.casefold() not in exempt_names:
                        refuse_reproduction(
                            protected_text,
                            f"Member {entry.filename}",
                            member,
                            _member_media_type(entry.filename),
                        )
                    inspect_container(
                        member,
                        protected_digests,
                        protected_text,
                        depth=depth - 1,
                        protected_text_exempt_names=exempt_names,
                    )
        except ProtectedFileError:
            raise
        except OSError, RuntimeError, ValueError, zipfile.BadZipFile:
            return
        return
    opened: bytes | None = None
    try:
        with tarfile.open(fileobj=BytesIO(content), mode="r:*") as archive:
            for entry in archive:
                if not entry.isfile():
                    continue
                member = archive.extractfile(entry)
                if member is None:
                    continue
                payload = member.read()
                refuse_digest(f"Member {entry.name}", payload, protected_digests)
                if PurePosixPath(entry.name).name.casefold() not in exempt_names:
                    refuse_reproduction(
                        protected_text,
                        f"Member {entry.name}",
                        payload,
                        _member_media_type(entry.name),
                    )
                inspect_container(
                    payload,
                    protected_digests,
                    protected_text,
                    depth=depth - 1,
                    protected_text_exempt_names=exempt_names,
                )
            return
    except ProtectedFileError:
        raise
    except OSError, RuntimeError, ValueError, tarfile.TarError:
        pass
    # A stream that is not a tar: one file in a wrapper, which is still that file.
    for module, magic in ((gzip, b"\x1f\x8b"), (bz2, b"BZh"), (lzma, b"\xfd7zXZ")):
        if not content.startswith(magic):
            continue
        try:
            opened = module.decompress(content)
        except ProtectedFileError:
            raise
        except OSError, EOFError, ValueError:
            return
        break
    if opened is None:
        return
    refuse_digest("Member the wrapped file", opened, protected_digests)
    refuse_reproduction(protected_text, "Member the wrapped file", opened)
    inspect_container(
        opened,
        protected_digests,
        protected_text,
        depth=depth - 1,
        protected_text_exempt_names=exempt_names,
    )


def refuse_protected_file(
    subject: str,
    content: bytes,
    *,
    protected_digests: Collection[str],
    protected_index: ProtectedTextIndex | None,
    media_type: str | None = None,
) -> None:
    """The checks an Artifact is put to, for a file that leaves some other way.

    ``subject`` names the file in the refusal.
    """
    refuse_digest(subject, content, protected_digests)
    refuse_reproduction(protected_index, subject, content, media_type)
    inspect_container(content, protected_digests, protected_index)


def is_protected_file(
    name: str,
    content: bytes,
    *,
    protected_digests: Collection[str],
    protected_index: ProtectedTextIndex | None,
) -> bool:
    """Whether a workspace file would be refused if it left: for a road that leaves out what
    fails the check and says so, instead of refusing the whole (the goal's workspace archive)."""
    try:
        refuse_protected_file(
            name,
            content,
            protected_digests=protected_digests,
            protected_index=protected_index,
            media_type=mimetypes.guess_type(name)[0],
        )
    except ProtectedFileError:
        return True
    return False
