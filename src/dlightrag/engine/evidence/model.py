# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Run's Evidence: typed, source-neutral records of what its sources actually returned.

A passage a Tool read, a page a search found, a figure the Agent looked at and a corpus chunk
retrieval selected are all ``PassageItem``s; what retrieval's graph step returned are
``GraphItem``s. Nothing here knows which source produced an item beyond its ``kind``, and
nothing in retrieval knows this module: a source maps its own result to items.

Document metadata is open-ended (a corpus owner adds fields of their own) and is shown to the
model in the order it was recorded, so ``SourceRef`` keeps it as ordered pairs and names the keys
code reads as properties of that one record.
"""

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final, Literal

from dlightrag.engine.evidence.citations.utils import context_chunk_key

#: Pinned into every accepted Answer Run. A Run accepted under another revision holds Evidence
#: in a shape this code cannot read, so the door refuses it.
EVIDENCE_SCHEMA_REVISION: Final = "evidence-v1"

#: Source kinds. A kind is a string the producer chooses; these are the three there are. Every
#: kind but the corpus belongs to the request that produced it rather than to a workspace.
CORPUS: Final = "corpus"
WEB_SEARCH: Final = "web_search"
WEB_ATTACHMENT: Final = "web_attachment"

#: What the public row calls the workspace of Evidence a request owns.
WEB_SEARCH_WORKSPACE: Final = "__web_search__"
ATTACHMENT_WORKSPACE: Final = "__attachment__"
REQUEST_OWNED_WORKSPACES: Final = frozenset({WEB_SEARCH_WORKSPACE, ATTACHMENT_WORKSPACE})

_HEADING_LINE: Final = re.compile(r"^#{1,6}[ \t]")

#: Document metadata exactly as its source recorded it, in recorded order.
type Metadata = tuple[tuple[str, object], ...]
type GraphKind = Literal["entity", "relationship"]


def web_chunk_id(source_uri: str, discriminator: str) -> str:
    """The chunk id of a Web passage: who it is is its address and what distinguishes it there.

    A search producer's passage is its text; a resource Tool's is the Tool and the text it read.
    The same page read twice is one passage, so the id is derived and never assigned.
    """
    # ``surrogatepass`` hashes text a store cannot keep as it hashes any other, so the ledger,
    # which is what refuses such text, is the one that sees it.
    digest = hashlib.sha256(
        f"{source_uri}\0{discriminator}".encode("utf-8", "surrogatepass")
    ).hexdigest()[:20]
    return f"webchunk-{digest}"


def request_workspace(kind: str) -> str | None:
    """The pseudo-workspace of Evidence a request owns, or None for a corpus passage."""
    if kind == CORPUS:
        return None
    return WEB_SEARCH_WORKSPACE if kind == WEB_SEARCH else ATTACHMENT_WORKSPACE


@dataclass(frozen=True, slots=True)
class ChildLineage:
    """Which Child Session's outcome, spawned by which call, brought an item into the Run."""

    child_session_id: str
    parent_call_id: str


@dataclass(frozen=True, slots=True)
class Provenance:
    """Where an item sits in the Run: its corpus workspace, and the Child it came through."""

    workspace: str | None = None
    child: ChildLineage | None = None


@dataclass(frozen=True, slots=True)
class SourceRef:
    """The document a passage was taken from, and what its source recorded about it."""

    kind: str
    #: Where the document is named: a corpus path, a page's title, a resource's title.
    name: str
    document_id: str | None = None
    metadata: Metadata = ()

    def __post_init__(self) -> None:
        # One reader takes the first of a repeated name and another the last, so a name is
        # recorded once.
        names = [name for name, _ in self.metadata]
        if len(set(names)) != len(names):
            raise ValueError("a source records each metadata name once")

    def value(self, key: str) -> object | None:
        for name, value in self.metadata:
            if name == key:
                return value
        return None

    @property
    def uri(self) -> str:
        return str(self.value("source_uri") or "")

    @property
    def title(self) -> str:
        return str(self.value("title") or "")

    @property
    def resource_id(self) -> str:
        return str(self.value("resource_id") or "")

    @property
    def origin(self) -> str:
        """How the Run came by the document (``admission_origin``), or an empty string."""
        return str(self.value("admission_origin") or "")

    @property
    def request_owned(self) -> bool:
        return self.kind != CORPUS


@dataclass(frozen=True, slots=True)
class VisualRef:
    """The picture a passage stands for. Never its bytes: those are the ledger's, and run-local."""

    mime_type: str | None = None
    #: This process holds the pixels. A durable round trip does not keep them, so a restored
    #: ledger says False and a picture it no longer holds is not offered as evidence.
    pixels: bool = False
    #: A reader of the stored Retrieval saw pixels here (its ``_has_visual_asset`` flag), or the
    #: Run that stored the passage held them: a durable round trip keeps that fact, not the bytes.
    recorded: bool = False
    sidecar_type: str | None = None
    sidecar_id: str | None = None
    #: Fast only: whether the answer model was sent the picture.
    sent: bool | None = None

    @property
    def has_asset(self) -> bool:
        return self.pixels or self.recorded or self.sidecar_type == "drawing"


@dataclass(frozen=True, slots=True)
class PassageItem:
    """One citable window of text (and perhaps a picture) from one document."""

    chunk_id: str
    #: The number the model cites the document by, as the producer or the ledger assigned it.
    reference_id: str
    text: str
    source: SourceRef
    page: int | None = None
    relevance: float | None = None
    visual: VisualRef | None = None
    provenance: Provenance = Provenance()

    @property
    def scope(self) -> str:
        """The workspace this passage's identity is scoped by: its corpus's, or its request's."""
        workspace = self.provenance.workspace
        return workspace or request_workspace(self.source.kind) or ""

    @property
    def key(self) -> str:
        """The passage's identity inside a Run; an empty chunk id has none."""
        return context_chunk_key(self.chunk_id, workspace=self.scope)

    @property
    def pixels(self) -> bool:
        return self.visual is not None and self.visual.pixels

    @property
    def pictured(self) -> bool:
        """A picture backs the passage: this process holds its pixels, or the answer model was
        sent them. A restored ledger holds no pixels and still knows what its model saw."""
        return self.visual is not None and (self.visual.pixels or self.visual.sent is True)

    @property
    def claimless(self) -> bool:
        """The text is only Markdown headings and no picture backs it, so no claim stands on it."""
        if not self.chunk_id or self.pictured:
            return False
        lines = [line.strip() for line in self.text.split("\n") if line.strip()]
        return bool(lines) and all(_HEADING_LINE.match(line) for line in lines)


@dataclass(frozen=True, slots=True)
class GraphItem:
    """One entity or relationship the source returned, kept as the source returned it."""

    kind: GraphKind
    row: Mapping[str, object]
    provenance: Provenance = Provenance()

    @classmethod
    def of(cls, kind: GraphKind, row: Mapping[str, object]) -> GraphItem:
        workspace = row.get("_workspace")
        return cls(kind, dict(row), Provenance(None if workspace is None else str(workspace)))

    @property
    def workspace(self) -> str | None:
        return self.provenance.workspace


type EvidenceItem = PassageItem | GraphItem


def _no_pixels() -> dict[str, str]:
    return {}


@dataclass(frozen=True, slots=True)
class Admission:
    """What a source hands the ledger: its items, and the pixels of those that have any.

    ``pixels`` maps a passage's key to its base64 image. It exists for the length of one
    admission and is the only way bytes enter the ledger.
    """

    items: tuple[EvidenceItem, ...] = ()
    pixels: Mapping[str, str] = field(default_factory=_no_pixels)


__all__ = [
    "ATTACHMENT_WORKSPACE",
    "CORPUS",
    "EVIDENCE_SCHEMA_REVISION",
    "REQUEST_OWNED_WORKSPACES",
    "WEB_ATTACHMENT",
    "WEB_SEARCH",
    "WEB_SEARCH_WORKSPACE",
    "Admission",
    "ChildLineage",
    "EvidenceItem",
    "GraphItem",
    "GraphKind",
    "Metadata",
    "PassageItem",
    "Provenance",
    "SourceRef",
    "VisualRef",
    "request_workspace",
    "web_chunk_id",
]
