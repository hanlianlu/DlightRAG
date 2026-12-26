# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""One request's factual memory: the sources its tools actually returned."""

import asyncio
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any, Protocol, cast

from dlightrag.engine.evidence.access import (
    SourceAccess,
    SourceReach,
    merge_source_accesses,
    source_accesses,
)
from dlightrag.engine.evidence.citations.indexer import CitationIndexer
from dlightrag.engine.evidence.codec import (
    access_from_json,
    access_to_json,
    graph_from_json,
    item_to_json,
    passage_from_json,
    reach_from_json,
    reach_to_json,
)
from dlightrag.engine.evidence.model import (
    EVIDENCE_SCHEMA_REVISION,
    WEB_ATTACHMENT,
    WEB_SEARCH,
    Admission,
    ChildLineage,
    EvidenceItem,
    GraphItem,
    GraphKind,
    PassageItem,
    Provenance,
)
from dlightrag.engine.evidence.public import public_graph_row
from dlightrag.engine.evidence.render import (
    build_excerpt_lane_blocks,
    build_image_label,
    chunk_label,
    document_name,
    format_kg_context,
    source_handle,
)

_NO_KG = "No knowledge graph context available."
_LISTS = ("passages", "entities", "relationships", "revived")


class ImageBudget(Protocol):
    """What the ledger asks of an image budget: bounded pixels in, a request block or nothing out."""

    def add_base64(self, value: str, *, label: str) -> dict[str, Any] | None: ...


@dataclass(frozen=True, slots=True)
class EvidenceDelta:
    new_chunks: int = 0
    new_entities: int = 0
    new_relationships: int = 0
    dropped_rows: int = 0

    @property
    def changed(self) -> bool:
        return bool(self.new_chunks or self.new_entities or self.new_relationships)


@dataclass(frozen=True, slots=True)
class ChildMerge:
    """What a Child's Evidence added, the handles of its sources, and ``tags``: each marker body
    of the Child's numbering (``a`` or ``a-b``) as this ledger numbers the same source or passage."""

    delta: EvidenceDelta
    handles: tuple[str, ...]
    tags: Mapping[str, str]


def has_unrepresentable_text(value: object) -> bool:
    """Return whether any string in ``value`` holds text a durable store cannot keep.

    PostgreSQL text and jsonb values cannot carry U+0000, and a lone surrogate
    cannot be encoded at all, so admitting either would fail a later durable
    write and end the Run that produced it. Evidence is the one admission path
    every retrieval source shares, which is why the check lives here instead of
    in each Tool or provider adapter.
    """
    if isinstance(value, str):
        if "\x00" in value:
            return True
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return True
        return False
    if isinstance(value, Mapping):
        return any(
            has_unrepresentable_text(key) or has_unrepresentable_text(item)
            for key, item in cast(Mapping[object, object], value).items()
        )
    if isinstance(value, list | tuple | set | frozenset):
        return any(has_unrepresentable_text(item) for item in cast(Iterable[object], value))
    if is_dataclass(value) and not isinstance(value, type):
        return any(has_unrepresentable_text(getattr(value, field.name)) for field in fields(value))
    return False


class EvidenceLedger:
    """Accumulate one answer's evidence under stable numeric citation ids.

    The ledger stores only the windows tools or initial retrieval actually
    returned, with stable source and locator identity. ``take_admitted_text``
    renders the items admitted since the previous call inside one batch budget:
    recent passages are kept verbatim and that batch's older ones collapse to compact
    re-readable handles that still preserve citation identity, and the caller
    freezes the text into the Tool result that admitted them. A Child's evidence is
    admitted the same way and never rendered here: the result that claims the Child
    names each of its sources by handle, so a Child's reading costs its parent a line
    per source instead of the sources' text, until the parent reads one itself and is shown it
    like any other. Evidence text and evidence pixels part
    company here: a durable state keeps no pixels, so ``visual_blocks`` serves them
    from one shared image budget as their own per-request lane instead.
    """

    def __init__(self, *, image_budget: ImageBudget | None = None) -> None:
        self._passages: list[PassageItem] = []
        self._entities: list[GraphItem] = []
        self._relationships: list[GraphItem] = []
        self._source_ids: dict[tuple[str, str, str], str] = {}
        #: What tools did with a source beyond a search finding it: read its original or copied it
        #: (``SourceReach``), kept with the passages so a Session's Evidence says it as it says them.
        self._reaches: dict[tuple[str, str], SourceReach] = {}
        #: Workspace relative paths holding materialized copies of public sources, kept durably so
        #: later reads across turns, resumes, or Child→Parent merges promote ``copied`` to ``read``.
        self._materialized: dict[str, SourceReach] = {}
        #: Public source accesses inherited from earlier Runs on the same Session branch, kept
        #: separate from this Run's own passages so citations remain Run-scoped while source
        #: access records remain Session-scoped (ADR 0090).
        self._session_accesses: tuple[SourceAccess, ...] = ()
        self._seen_passages: set[str] = set()
        self._seen_graph: dict[GraphKind, set[str]] = {"entity": set(), "relationship": set()}
        self._image_budget = image_budget
        #: Run-local pixels by passage key, until a durable round trip loses them.
        self._pixels: dict[str, str] = {}
        self._image_blocks: dict[str, dict[str, Any]] = {}
        self._pending_images: list[PassageItem] = []
        self._image_budget_lock = asyncio.Lock()
        #: Passages whose admitting Tool already carries their text in its own result.
        self._carried: set[str] = set()
        #: Keys of the passages and graph rows whose admitting result names their sources by
        #: handle, so no freeze renders them.
        self._named: set[str] = set()
        #: The keys of named items this Run then read itself, in the order it did: the next freeze
        #: renders each once, wherever it stands in the lists.
        self._revived: list[str] = []
        # Items the model has already been shown as frozen transcript text. The
        # ledger holds this cursor instead of a pending list so an ordinary
        # header skip advances it to "nothing new" without adhoc bookkeeping.
        self._shown: dict[str, int] = dict.fromkeys(_LISTS, 0)
        #: Where each in-flight Effect Intent's freeze began, so re-executing that
        #: intent reproduces the same bytes instead of reporting nothing new.
        self._intent_marks: dict[str, dict[str, int]] = {}
        #: Monotonic counter incremented on every durable ledger mutation so settlement can
        #: skip redundant JSON serialization and SHA-256 hashing on untouched tool calls.
        self._generation: int = 0

    @property
    def generation(self) -> int:
        """Monotonic revision of durable evidence state; increments on every durable mutation."""
        return self._generation

    @property
    def passages(self) -> Sequence[PassageItem]:
        return self._passages

    @property
    def entities(self) -> Sequence[GraphItem]:
        return self._entities

    @property
    def relationships(self) -> Sequence[GraphItem]:
        return self._relationships

    @property
    def items(self) -> tuple[EvidenceItem, ...]:
        """Everything admitted: passages, then entities, then relationships."""
        return (*self._passages, *self._entities, *self._relationships)

    @property
    def row_count(self) -> int:
        return len(self._passages) + len(self._entities) + len(self._relationships)

    @property
    def is_empty(self) -> bool:
        return (
            not self.row_count
            and not self._source_ids
            and not self._reaches
            and not self._materialized
            and not self._session_accesses
        )

    def note_reach(self, reach: SourceReach) -> None:
        """Keep that a tool read the original of a Resource or copied it, once for each way.

        A Resource is read or copied by many calls and the ledger needs to know only that it was, so
        a repeat changes nothing. The addresses a Resource is known by can grow (a read learns the
        address a redirect ended at), so the same statement with more of them replaces the first.
        """
        key = _reach_key(reach)
        held = self._reaches.get(key)
        if held is not None:
            known = {held.url, *held.given_urls}
            addresses = known | {reach.url, *reach.given_urls}
            if addresses == known:
                return
            reach = replace(reach, given_urls=tuple(sorted(addresses - {reach.url})))
        self._reaches[key] = reach
        self._generation += 1

    def note_materialized(self, workspace_path: str, reach: SourceReach) -> None:
        """Record that ``workspace_path`` holds a materialized copy of ``reach``.

        Kept durably with the ledger so a subsequent inspection of that workspace file — in the
        same batch, a later turn, after a resume, or in the parent after a Child merges its
        evidence — promotes the Resource's reach from ``copied`` to ``read``.
        """
        path = workspace_path.strip()
        if not path:
            return
        if self._materialized.get(path) == reach:
            return
        self._materialized[path] = reach
        self._generation += 1

    def materialized_reaches(self) -> Mapping[str, SourceReach]:
        """Workspace relative paths known to hold materialized copies of public sources."""
        return dict(self._materialized)

    def source_accesses(self) -> tuple[SourceAccess, ...]:
        """Every public source this ledger's Session reached, and the furthest way it did."""
        current = source_accesses(self._passages, self._reaches.values())
        if not self._session_accesses:
            return current
        return merge_source_accesses(self._session_accesses, current)

    def inherit_session_state(self, state: Mapping[str, Any]) -> None:
        """Inherit Session-level public source accesses and materialized paths from an earlier Run.

        Preserves the current Run's own citation numbering and passages untouched while carrying
        forward every URL the Session branch already read, copied, or excerpted (ADR 0090).
        """
        passages, _, _, reaches, materialized, prior_session = _decode_state(state)
        inherited = merge_source_accesses(prior_session, source_accesses(passages, reaches))
        updated_accesses = merge_source_accesses(self._session_accesses, inherited)
        changed = updated_accesses != self._session_accesses
        self._session_accesses = updated_accesses
        for path, reach in materialized.items():
            if path not in self._materialized:
                self._materialized[path] = reach
                changed = True
        if changed:
            self._generation += 1

    def pending_row_count(self) -> int:
        """Return how many admitted items no Tool result has frozen yet, and one would render."""
        return sum(len(rows) for rows in self._pending(self._shown))

    def durable_state(self) -> dict[str, Any]:
        """JSON-ready identity and items, without pixels or the run-local flags."""
        return {
            "revision": EVIDENCE_SCHEMA_REVISION,
            "passages": [item_to_json(item) for item in self._passages],
            "graph": [item_to_json(item) for item in (*self._entities, *self._relationships)],
            "source_ids": [[*key, value] for key, value in self._source_ids.items()],
            # Absent from a state written before a tool stated how it reached a source; a reader
            # takes that as none.
            **(
                {"reaches": [reach_to_json(reach) for reach in self._reaches.values()]}
                if self._reaches
                else {}
            ),
            **(
                {
                    "materialized": {
                        path: reach_to_json(reach)
                        for path, reach in sorted(self._materialized.items())
                    }
                }
                if self._materialized
                else {}
            ),
            **(
                {"session_accesses": [access_to_json(item) for item in self._session_accesses]}
                if self._session_accesses
                else {}
            ),
        }

    def citation_handles(self, *, matching: Iterable[PassageItem] | None = None) -> list[str]:
        """Parent-visible citation handles, one per source, in admission order.

        ``matching`` keeps only the sources of those passages, wherever the ledger admitted
        them, so a merged Child outcome names all of its sources.
        """
        identities = {item.key for item in matching} if matching is not None else None
        seen: set[str] = set()
        handles: list[str] = []
        for item in self._passages:
            if identities is not None and item.key not in identities:
                continue
            if not item.reference_id or item.reference_id in seen:
                continue
            seen.add(item.reference_id)
            handles.append(source_handle(item))
        return handles

    def restore_ledger_state(self, state: Mapping[str, Any]) -> None:
        """Replace the ledger with durable Session-recovered state."""
        passages, graph, source_ids, reaches, materialized, session_access = _decode_state(state)
        self._passages = passages
        self._entities = [item for item in graph if item.kind == "entity"]
        self._relationships = [item for item in graph if item.kind == "relationship"]
        self._source_ids = source_ids
        self._reaches = {_reach_key(reach): reach for reach in reaches}
        self._materialized = materialized
        self._session_accesses = session_access
        self._seen_passages = {item.key for item in passages}
        self._seen_graph = {
            "entity": {_graph_identity(item) for item in self._entities},
            "relationship": {_graph_identity(item) for item in self._relationships},
        }
        self._pixels = {}
        self._image_blocks = {}
        self._carried = set()
        self._named = set()
        self._revived = []
        # A recovered ledger was already rendered into the Session transcript by
        # the Tool results that admitted it; nothing is pending on restore, and
        # the pictures it held are gone with the process that held them.
        self._shown = self._lengths()
        self._pending_images = []
        self._generation += 1

    def merge_child_state(
        self,
        state: Mapping[str, Any],
        *,
        child_session_id: str,
        parent_call_id: str,
    ) -> ChildMerge:
        """Admit child items into the parent ledger with explicit lineage.

        The items are citable from here on, and none is ever frozen as text: the caller's
        result names the sources by the returned handles, and a parent that needs a
        source's text reads it again. The caller invokes this before settling the parent
        spawn intent, so the parent's ordinary fenced evidence settlement persists the
        merge atomically with the ToolResult.
        """
        passages, graph, _, reaches, materialized, _ = _decode_state(state)
        for reach in reaches:
            self.note_reach(reach)
        for path, reach in materialized.items():
            self.note_materialized(path, reach)
        lineage = ChildLineage(child_session_id, parent_call_id)
        # How an item arrived is its own bookkeeping, not the document's.
        merged: list[EvidenceItem] = [
            *(replace(item, provenance=_through(item.provenance, lineage)) for item in passages),
            *(replace(item, provenance=_through(item.provenance, lineage)) for item in graph),
        ]
        delta = self.add(Admission(tuple(merged)), named_by_handle=True)
        return ChildMerge(
            delta,
            tuple(self.citation_handles(matching=passages)),
            _child_tags(passages, self._passages),
        )

    def add(
        self,
        admission: Admission,
        *,
        carried_by_tool: bool = False,
        named_by_handle: bool = False,
    ) -> EvidenceDelta:
        """Admit items under this Run's numbering, skipping any it already holds.

        ``carried_by_tool`` says the admitting Tool's own result already carries these
        passages' text, so the next freeze labels them where they stand instead of
        rendering them again. The Tool declares this at admission; nothing infers it.
        ``named_by_handle`` says that result names their sources by handle, so no freeze
        renders them at all.
        """
        new_chunks = 0
        dropped_rows = 0
        counts: dict[GraphKind, int] = {"entity": 0, "relationship": 0}
        for item in admission.items:
            if not isinstance(item, PassageItem):
                continue
            if has_unrepresentable_text(item):
                dropped_rows += 1
                continue
            normalized = self._numbered(item)
            if normalized.key in self._seen_passages:
                if not named_by_handle:
                    self._revive(normalized.key, carried=carried_by_tool)
                continue
            self._seen_passages.add(normalized.key)
            self._passages.append(normalized)
            if carried_by_tool:
                self._carried.add(normalized.key)
            if named_by_handle:
                self._named.add(normalized.key)
            pixels = admission.pixels.get(item.key)
            if pixels and normalized.pixels and self._image_budget is not None:
                self._pixels[normalized.key] = pixels
                self._pending_images.append(normalized)
            new_chunks += 1

        for item in admission.items:
            if not isinstance(item, GraphItem):
                continue
            if has_unrepresentable_text(item):
                dropped_rows += 1
                continue
            identity = _graph_identity(item)
            seen = self._seen_graph[item.kind]
            if identity in seen:
                if not named_by_handle:
                    self._revive(identity, carried=False)
                continue
            seen.add(identity)
            if named_by_handle:
                self._named.add(identity)
            (self._entities if item.kind == "entity" else self._relationships).append(item)
            counts[item.kind] += 1
        if new_chunks or counts["entity"] or counts["relationship"]:
            self._generation += 1
        return EvidenceDelta(
            new_chunks=new_chunks,
            new_entities=counts["entity"],
            new_relationships=counts["relationship"],
            dropped_rows=dropped_rows,
        )

    def _revive(self, key: str, carried: bool) -> None:
        """An item a Child's result named by handle is read by this Run itself: it is now shown
        here like any item the Run read, so the next freeze renders it, or labels it where the
        Tool's own result carries its text."""
        if key not in self._named:
            return
        self._named.discard(key)
        self._revived.append(key)
        if carried:
            self._carried.add(key)

    async def aflush_images(self) -> None:
        """Budget newly admitted evidence images without blocking the event loop."""
        if self._image_budget is None:
            return
        async with self._image_budget_lock:
            items, self._pending_images = self._pending_images, []
            if not items:
                return
            task = asyncio.create_task(asyncio.to_thread(self._budget_images, items))
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                self._pending_images = [*items, *self._pending_images]
                await asyncio.gather(task, return_exceptions=True)
                raise
            except Exception:
                self._pending_images = [*items, *self._pending_images]
                raise

    def take_admitted_text(
        self,
        *,
        budget_tokens: int,
        intent_key: str | None = None,
    ) -> tuple[tuple[tuple[str, str], ...], str]:
        """Render the items admitted since the previous call as model-visible text.

        The durable agent freezes this text into the Tool result that admitted the
        passages, so a passage reaches the model once, at the position it arrived, and
        every later request reuses those exact bytes as a cacheable prefix. The
        previous shape re-rendered the whole ledger *after* the growing Session
        fold on every turn, so the pack sat past every matched cache prefix:
        measured prompts were billed at 88-100% cache miss while the fold itself
        stayed cached.

        Returns ``(labels, rendered)``. A passage the admitting Tool marked as already
        carried by its own model-visible result contributes only its ``[n-m]`` label,
        as a ``(passage text, label)`` pair so the caller can put the label directly above
        that passage, and the passage is not carried twice in one request.

        ``budget_tokens`` bounds one batch exactly as the old pack bounded the
        request: the newest passages render verbatim while the batch's older ones
        collapse to the re-readable handles that already carry citation identity.
        Images never render here; they belong to the run-local visual lane because
        their bytes are not durable.

        ``intent_key`` makes the freeze reproduce itself. The caller names the
        durable Effect Intent that admitted the items, so re-executing that same
        intent — a resume while the effect was still pending — renders those items
        again instead of reporting nothing new and committing an unlabelled Tool
        result. ``rollback_show`` retracts one such freeze when the caller could not
        use it after all.
        """
        if budget_tokens < 0:
            raise ValueError("evidence render budget cannot be negative")
        marks = self._intent_marks.setdefault(intent_key, {}) if intent_key is not None else None
        start = {
            key: min(self._shown[key], marks[key]) if marks and key in marks else self._shown[key]
            for key in _LISTS
        }
        if marks is not None:
            marks.update(start)
        chunks, entities, relationships = self._pending(start)
        self._shown = self._lengths()
        if not chunks and not entities and not relationships:
            return (), ""

        indexer = CitationIndexer()
        indexer.build_index(self._passages)

        labelled = [chunk for chunk in chunks if chunk.key in self._carried]
        rest = [chunk for chunk in chunks if chunk.key not in self._carried]
        kept_keys: set[str] = set()
        running = 0
        cutoff = False
        for chunk in reversed(rest):
            cost = _chunk_evidence_cost(chunk)
            if not cutoff and running + cost <= budget_tokens:
                running += cost
                kept_keys.add(chunk.key)
            else:
                cutoff = True
        kept = [chunk for chunk in rest if chunk.key in kept_keys]
        collapsed = [chunk for chunk in rest if chunk.key not in kept_keys]

        blocks: list[dict[str, Any]] = []
        kg = format_kg_context(entities, relationships, indexer)
        if kg != _NO_KG:
            blocks.append({"type": "text", "text": f"## Knowledge graph evidence\n{kg}"})
        blocks.extend(self._render_chunk_blocks(kept, indexer))
        handle_block = _collapsed_handle_block(collapsed)
        if handle_block is not None:
            blocks.append(handle_block)
        rendered = "\n\n".join(
            text
            for text in (
                str(block.get("text") or "").strip() for block in _drop_empty_headings(blocks)
            )
            if text
        )
        return tuple((chunk.text, _cited_label(chunk, indexer)) for chunk in labelled), rendered

    def rollback_show(self, intent_key: str) -> None:
        """Retract one Tool's freeze because the caller could not use its text.

        The items stay admitted; the next Tool result renders them the way any
        other pending item is rendered.
        """
        marks = self._intent_marks.pop(intent_key, None)
        if marks is None:
            return
        for key, position in marks.items():
            self._shown[key] = min(self._shown[key], position)

    def visual_blocks(self) -> list[dict[str, Any]]:
        """Return this run's budgeted evidence images as one bounded request lane.

        Evidence pixels are run-local: a durable state drops them, so a recovered
        Session cannot re-render them and they cannot enter the transcript the way
        evidence text does. The lane is re-rendered per request, which is where this
        design still pays a cache miss: bounded by the resolved image budget and never
        by the accumulated corpus.
        """
        held = [item for item in self._passages if item.pixels]
        if not held:
            return []
        indexer = CitationIndexer()
        indexer.build_index(self._passages)
        blocks: list[dict[str, Any]] = []
        for item in held:
            image_block = self._image_blocks.get(item.key)
            if image_block is None:
                continue
            ref_id = item.reference_id
            chunk_index = (
                indexer.get_chunk_idx(ref_id, item.chunk_id) if ref_id and item.chunk_id else None
            )
            blocks.append(
                {
                    "type": "text",
                    "text": build_image_label(
                        cite_tag=f"[{ref_id}-{chunk_index}]" if chunk_index is not None else "",
                        chunk=item,
                        filename=document_name(item),
                    ),
                }
            )
            blocks.append(image_block)
        return blocks

    def _pending(
        self, start: Mapping[str, int]
    ) -> tuple[list[PassageItem], list[GraphItem], list[GraphItem]]:
        """The items past ``start`` a freeze renders, and the named ones this Run has since read,
        in list order: all but those a result names by handle."""
        named = self._named
        revived = set(self._revived[start["revived"] :])

        def fresh[T](items: Sequence[T], position: int, identity: Callable[[T], str]) -> list[T]:
            return [
                item
                for index, item in enumerate(items)
                if identity(item) in revived or (index >= position and identity(item) not in named)
            ]

        return (
            fresh(self._passages, start["passages"], lambda item: item.key),
            fresh(self._entities, start["entities"], _graph_identity),
            fresh(self._relationships, start["relationships"], _graph_identity),
        )

    def _lengths(self) -> dict[str, int]:
        return {
            "passages": len(self._passages),
            "entities": len(self._entities),
            "relationships": len(self._relationships),
            "revived": len(self._revived),
        }

    def _render_chunk_blocks(
        self,
        chunks: Sequence[PassageItem],
        indexer: CitationIndexer,
    ) -> list[dict[str, Any]]:
        """Render chunk lanes only. Knowledge-graph evidence is a caller's choice.

        An incremental caller states the graph slice it admits; a full caller states
        the whole ledger. Rendering the whole graph from here would re-copy history
        into every later Tool result.
        """
        attachments: list[PassageItem] = []
        web: list[PassageItem] = []
        corpus: list[PassageItem] = []
        for item in chunks:
            if item.source.kind == WEB_ATTACHMENT:
                attachments.append(item)
            elif item.source.kind == WEB_SEARCH:
                web.append(item)
            else:
                corpus.append(item)

        blocks: list[dict[str, Any]] = []
        for title, lane in (
            ("## User-attached documents", attachments),
            ("## Knowledge-base evidence", corpus),
            ("## Open-web evidence", web),
        ):
            if not lane:
                continue
            blocks.append({"type": "text", "text": title})
            blocks.extend(build_excerpt_lane_blocks(lane, indexer=indexer))
        return blocks

    def _budget_image(self, item: PassageItem) -> None:
        pixels = self._pixels.get(item.key)
        if not pixels or self._image_budget is None:
            return
        key = item.key
        if not key or key in self._image_blocks:
            return
        block = self._image_budget.add_base64(
            pixels,
            label=item.chunk_id or item.source.name or "evidence_image",
        )
        if block is not None:
            self._image_blocks[key] = block

    def _budget_images(self, items: list[PassageItem]) -> None:
        for item in items:
            self._budget_image(item)

    def _numbered(self, item: PassageItem) -> PassageItem:
        """The item under this Run's document numbering."""
        original = item.reference_id
        uri = item.source.uri
        source_key = (item.scope, "uri", uri) if uri else (item.scope, "reference", original)
        reference_id = self._source_ids.setdefault(source_key, str(len(self._source_ids) + 1))
        return replace(item, reference_id=reference_id)


def _reach_key(reach: SourceReach) -> tuple[str, str]:
    """A statement of reach is who it is about and what was done: the Resource and the way."""
    return (reach.resource_id, reach.access)


def _child_tags(child: Sequence[PassageItem], parent: Sequence[PassageItem]) -> dict[str, str]:
    """Map the Child's citation markers to this ledger's, by the passages both hold.

    A marker names a document, or a passage by its place among the document's passages. Both
    ledgers hold each merged passage under one key, so its two markers pair exactly; one that
    pairs with nothing is absent, never guessed, and so is a document pairing with several.
    Where a document has a picture-only passage, the Child numbered its places while it held
    the picture, which a durable state does not keep: every marker of it falls back to the
    document.
    """
    held = {item.key: item for item in parent if item.key}
    child_index, parent_index = CitationIndexer(), CitationIndexer()
    child_index.build_index(child)
    parent_index.build_index(parent)
    documents: dict[str, list[PassageItem]] = {}
    for item in child:
        if item.reference_id:
            documents.setdefault(item.reference_id, []).append(item)
    tags: dict[str, str] = {}
    for document, items in documents.items():
        pairs = [(item, held[item.key]) for item in items if item.key in held]
        numbers = {mine.reference_id for _, mine in pairs}
        if len(numbers) != 1:
            continue
        (number,) = numbers
        tags[document] = number
        if any(
            not i.text and i.visual is not None and i.visual.recorded and not i.pixels
            for i in items
        ):
            tags.update({f"{document}-{place}": number for place in range(1, len(items) + 1)})
            continue
        for item, mine in pairs:
            theirs, ours = child_index.chunk_index(item), parent_index.chunk_index(mine)
            if theirs is not None and ours is not None:
                tags[f"{document}-{theirs}"] = f"{number}-{ours}"
    return tags


def _through(provenance: Provenance, lineage: ChildLineage) -> Provenance:
    return Provenance(provenance.workspace, lineage)


def _graph_identity(item: GraphItem) -> str:
    """A graph row is who it is by its whole public row, the Child it came through included."""
    return json.dumps(public_graph_row(item), ensure_ascii=False, sort_keys=True, default=str)


def _decode_state(
    state: Mapping[str, Any],
) -> tuple[
    list[PassageItem],
    list[GraphItem],
    dict[tuple[str, str, str], str],
    list[SourceReach],
    dict[str, SourceReach],
    tuple[SourceAccess, ...],
]:
    if state.get("revision") != EVIDENCE_SCHEMA_REVISION:
        raise ValueError("evidence state is of another revision")
    passages_json, graph_json, ids_json = (
        state.get("passages"),
        state.get("graph"),
        state.get("source_ids"),
    )
    if not (
        isinstance(passages_json, list)
        and isinstance(graph_json, list)
        and isinstance(ids_json, list)
    ):
        raise ValueError("evidence state is malformed")
    source_ids: dict[tuple[str, str, str], str] = {}
    for entry in cast(list[Any], ids_json):
        if not isinstance(entry, list) or len(cast(list[Any], entry)) != 4:
            raise ValueError("evidence state has a malformed source id")
        scope, kind, value, reference_id = (str(part) for part in cast(list[Any], entry))
        source_ids[(scope, kind, value)] = reference_id
    reaches_json = state.get("reaches", [])
    if not isinstance(reaches_json, list):
        raise ValueError("evidence state is malformed")
    materialized_json = state.get("materialized", {})
    if not isinstance(materialized_json, Mapping):
        raise ValueError("evidence state is malformed")
    materialized: dict[str, SourceReach] = {}
    for raw_path, raw_reach in cast(Mapping[Any, Any], materialized_json).items():
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("evidence state has a malformed materialized path")
        materialized[raw_path] = reach_from_json(raw_reach)
    session_accesses_json = state.get("session_accesses", [])
    if not isinstance(session_accesses_json, list):
        raise ValueError("evidence state is malformed")
    return (
        [passage_from_json(item) for item in cast(list[Any], passages_json)],
        [graph_from_json(item) for item in cast(list[Any], graph_json)],
        source_ids,
        [reach_from_json(item) for item in cast(list[Any], reaches_json)],
        materialized,
        tuple(access_from_json(item) for item in cast(list[Any], session_accesses_json)),
    )


def _cited_label(item: PassageItem, indexer: CitationIndexer) -> str:
    """Return one already-shown passage's citation label line."""
    chunk_index = indexer.chunk_index(item) if item.reference_id and item.chunk_id else None
    cite_tag = f"[{item.reference_id}-{chunk_index}]" if chunk_index is not None else ""
    return chunk_label(cite_tag=cite_tag, chunk=item, filename=document_name(item))


def _drop_empty_headings(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop a section heading whose items render no text in this batch.

    A visual-only passage renders no text block: its pixels belong to the run-local
    visual lane, so the batch text would otherwise open with a heading and nothing
    under it. A heading is kept when its own section — up to the next heading of the
    same or higher level — contains a block that is not itself a bare heading.
    """
    kept: list[dict[str, Any]] = []
    for position, block in enumerate(blocks):
        level = _bare_heading_level(block)
        if level:
            has_content = False
            for following in blocks[position + 1 :]:
                following_level = _bare_heading_level(following)
                if following_level and following_level <= level:
                    break
                if not following_level:
                    has_content = True
                    break
            if not has_content:
                continue
        kept.append(block)
    return kept


def _bare_heading_level(block: dict[str, Any]) -> int:
    """Return a block's heading depth, or 0 when it is not a heading alone."""
    text = str(block.get("text") or "").strip()
    if not text.startswith("#") or "\n" in text:
        return 0
    return len(text) - len(text.lstrip("#"))


def _chunk_evidence_cost(item: PassageItem) -> int:
    """Measure text only; image capacity is governed by resolved image policy."""
    from dlightrag.engine.ai.tokens import estimate_tokens

    return estimate_tokens(item.text)


def _collapsed_handle_block(collapsed: list[PassageItem]) -> dict[str, Any] | None:
    if not collapsed:
        return None
    seen: set[str] = set()
    lines: list[str] = []
    for item in collapsed:
        if item.reference_id in seen:
            continue
        seen.add(item.reference_id)
        lines.append(
            f"{source_handle(item)} - earlier evidence retained; re-read this source for full detail."
        )
    return {
        "type": "text",
        "text": "## Retained evidence (re-read for detail)\n" + "\n".join(lines),
    }


__all__ = [
    "ChildMerge",
    "EvidenceDelta",
    "EvidenceLedger",
    "ImageBudget",
    "has_unrepresentable_text",
]
