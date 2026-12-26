# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Immutable parent-linked views over one canonical Agent Session Tree."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from dlightrag.engine.agent.session.entries import SessionEntry
from dlightrag.engine.agent.session.ids import EntryId, SessionId


@dataclass(frozen=True, slots=True)
class SessionNode:
    """One immutable Entry at its physical parent placement."""

    entry: SessionEntry

    @property
    def parent_entry_id(self) -> EntryId | None:
        return self.entry.parent_entry_id


@dataclass(frozen=True, slots=True)
class AgentSessionGraph:
    """One immutable Entry Tree, optionally viewed from a selected Head."""

    session_id: SessionId
    nodes: tuple[SessionNode, ...]
    head_entry_id: EntryId | None = None
    # Entry index over the immutable nodes, built on first use and shared,
    # read-only, by every Head selected from this graph.
    _by_id: Mapping[EntryId, SessionNode] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @classmethod
    def from_entries(
        cls,
        session_id: SessionId,
        entries: tuple[SessionEntry, ...],
        *,
        head_entry_id: EntryId | None = None,
    ) -> AgentSessionGraph:
        """Validate physical placement and build one immutable Tree view."""
        by_id: dict[EntryId, SessionNode] = {}
        nodes: list[SessionNode] = []
        previous_sequence = 0
        roots = 0
        for entry in entries:
            if entry.session_id != session_id:
                raise ValueError("session graph entry belongs to another session")
            if entry.sequence <= previous_sequence:
                raise ValueError("session graph entry sequences must be strictly increasing")
            if entry.entry_id in by_id:
                raise ValueError("session graph entry identities must be unique")
            if entry.parent_entry_id is None:
                roots += 1
                if by_id:
                    raise ValueError("only the first Session Entry can be a root")
            elif entry.parent_entry_id not in by_id:
                raise ValueError("session graph entry parent must precede its child")
            node = SessionNode(entry=entry)
            by_id[entry.entry_id] = node
            nodes.append(node)
            previous_sequence = entry.sequence
        if entries and roots != 1:
            raise ValueError("a non-empty Session Tree requires exactly one root")
        selected = head_entry_id
        if selected is not None and selected not in by_id:
            raise KeyError(f"unknown Agent Session head: {selected}")
        graph = cls(
            session_id=session_id,
            nodes=tuple(nodes),
            head_entry_id=selected,
        )
        object.__setattr__(graph, "_by_id", MappingProxyType(by_id))
        return graph

    def append_entries(
        self,
        new_entries: tuple[SessionEntry, ...],
        *,
        head_entry_id: EntryId | None = None,
    ) -> AgentSessionGraph:
        """Incrementally validate and append new entries in O(len(new_entries)) work.

        Preserves every existing :class:`SessionNode` identity and avoids re-validating
        immutable historical entries on append-only commits.
        """
        if not new_entries:
            if head_entry_id is None:
                if self.head_entry_id is None:
                    return self
                unselected = AgentSessionGraph(
                    session_id=self.session_id,
                    nodes=self.nodes,
                    head_entry_id=None,
                )
                object.__setattr__(unselected, "_by_id", self._index())
                return unselected
            return self.select_head(head_entry_id)
        by_id = dict(self._index())
        previous_sequence = self.nodes[-1].entry.sequence if self.nodes else 0
        has_any = bool(self.nodes)
        appended: list[SessionNode] = []
        for entry in new_entries:
            if entry.session_id != self.session_id:
                raise ValueError("session graph entry belongs to another session")
            if entry.sequence <= previous_sequence:
                raise ValueError("session graph entry sequences must be strictly increasing")
            if entry.entry_id in by_id:
                raise ValueError("session graph entry identities must be unique")
            if entry.parent_entry_id is None:
                if has_any:
                    raise ValueError("only the first Session Entry can be a root")
                has_any = True
            elif entry.parent_entry_id not in by_id:
                raise ValueError("session graph entry parent must precede its child")
            else:
                has_any = True
            node = SessionNode(entry=entry)
            by_id[entry.entry_id] = node
            appended.append(node)
            previous_sequence = entry.sequence
        if head_entry_id is not None and head_entry_id not in by_id:
            raise KeyError(f"unknown Agent Session head: {head_entry_id}")
        graph = AgentSessionGraph(
            session_id=self.session_id,
            nodes=self.nodes + tuple(appended),
            head_entry_id=head_entry_id,
        )
        object.__setattr__(graph, "_by_id", MappingProxyType(by_id))
        return graph

    def select_head(self, head_entry_id: EntryId) -> AgentSessionGraph:
        by_id = self._index()
        if head_entry_id not in by_id:
            raise KeyError(f"unknown Agent Session head: {head_entry_id}")
        if self.head_entry_id == head_entry_id:
            return self
        selected = AgentSessionGraph(
            session_id=self.session_id,
            nodes=self.nodes,
            head_entry_id=head_entry_id,
        )
        object.__setattr__(selected, "_by_id", by_id)
        return selected

    def _index(self) -> Mapping[EntryId, SessionNode]:
        by_id = self._by_id
        if by_id is None:
            by_id = MappingProxyType({node.entry.entry_id: node for node in self.nodes})
            object.__setattr__(self, "_by_id", by_id)
        return by_id

    @property
    def entries(self) -> tuple[SessionEntry, ...]:
        return tuple(node.entry for node in self.nodes)

    def ancestry(self, head_entry_id: EntryId | None = None) -> tuple[SessionEntry, ...]:
        head = self.head_entry_id if head_entry_id is None else head_entry_id
        if head is None:
            return ()
        by_id = self._index()
        reverse: list[SessionEntry] = []
        current: EntryId | None = head
        while current is not None:
            node = by_id.get(current)
            if node is None:
                raise KeyError(f"unknown Agent Session head: {current}")
            reverse.append(node.entry)
            current = node.parent_entry_id
        return tuple(reversed(reverse))


__all__ = ["AgentSessionGraph", "SessionNode"]
