# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""How a Session reached each public source: it read the original, copied it, or saw an excerpt.

Evidence already says which pages a search found: every passage a search admitted is an excerpt of
its page. What a search cannot say is what a later call did with the page, so the Run's tools state
it (``SourceReach``) when they read the original or copy it into the workspace, and the ledger keeps
those statements with its passages, so they last as long as the Session's Evidence does and follow
the branch it continues, a Child's included.

``source_accesses`` is the one place the three kinds are put together: a source is as far reached as
the furthest thing done to it (read, then copied, then only seen as an excerpt). A source with no
public address is not listed, and a source the Run never met is simply absent: the reader of the
record is the one who says it was not seen.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Final, Literal, cast
from urllib.parse import urlsplit

from dlightrag.engine.evidence.model import WEB_SEARCH, PassageItem

type Reach = Literal["read", "copied"]
type Access = Literal["read", "copied", "excerpt"]

#: The kinds of access, furthest first.
ACCESS_ORDER: Final[tuple[Access, ...]] = ("read", "copied", "excerpt")
_ACCESS_BY_NAME: Final[dict[str, Access]] = {kind: kind for kind in ACCESS_ORDER}


@dataclass(frozen=True, slots=True)
class SourceReach:
    """That a tool read the original of one Resource or copied it, under the addresses it is known by."""

    resource_id: str
    url: str
    access: Reach
    given_urls: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SourceAccess:
    """One public source and the furthest way the Session reached it."""

    url: str
    resource_id: str | None
    access: Access
    given_urls: tuple[str, ...] = ()


@dataclass(slots=True)
class _Source:
    """The addresses that are one source, and what is known of it."""

    reaches: list[SourceReach] = field(default_factory=lambda: [])
    seen: dict[str, str | None] = field(default_factory=lambda: {})
    """The addresses of the passages that were excerpts of it, each with the Resource's handle."""


def source_accesses(
    passages: Iterable[PassageItem], reaches: Iterable[SourceReach]
) -> tuple[SourceAccess, ...]:
    """Every public source the Session reached, once each, in the order of their addresses.

    A reach names a Resource by its address and by the others the Run gave it, so those addresses
    are one source. A passage of a page found on the open web is an excerpt of it unless a reach says
    more. A source is listed under the address of its furthest reach (the Resource's own), and
    otherwise under the address its passages carry.
    """
    reached = tuple(reaches)
    parent: dict[str, str] = {}

    def find(address: str) -> str:
        parent.setdefault(address, address)
        while parent[address] != address:
            parent[address] = parent[parent[address]]
            address = parent[address]
        return address

    for reach in reached:
        for address in (reach.url, *reach.given_urls):
            parent[find(address)] = find(reach.url)
    sources: dict[str, _Source] = {}
    for reach in reached:
        sources.setdefault(find(reach.url), _Source()).reaches.append(reach)
    for passage in passages:
        address = passage.source.uri
        if passage.source.kind != WEB_SEARCH or not _is_http(address):
            continue
        source = sources.setdefault(find(address), _Source())
        source.seen.setdefault(address, passage.source.resource_id or None)
    return tuple(sorted((_access_of(source) for source in sources.values()), key=_by_url))


def access_record(sources: Iterable[SourceAccess]) -> list[dict[str, Any]]:
    """The record of how each public source was reached, as a Run's result and a Skill's file state it.

    One entry for each source: the address it is listed under, the Resource the Run holds it as (none if
    it never registered one), how far it was reached, and the other addresses the Run gave it.
    """
    return [
        {
            "url": source.url,
            "resource_id": source.resource_id,
            "access": source.access,
            **({"given_urls": list(source.given_urls)} if source.given_urls else {}),
        }
        for source in sources
    ]


def access_by_address(record: object) -> dict[str, Access]:
    """How far each address a stored record names was reached; nothing for a result that holds no record.

    A result settled before the record was kept has none, which is a fact about that Run and not a
    reading of it: no address of it is said to have been reached any way. An address two entries name is
    as far reached as the furthest of them.
    """
    reached: dict[str, Access] = {}
    if not isinstance(record, list):
        return reached
    for entry in cast(list[object], record):
        if not isinstance(entry, dict):
            continue
        fields = cast(dict[str, object], entry)
        way = _ACCESS_BY_NAME.get(str(fields.get("access")))
        if way is None:
            continue
        given = fields.get("given_urls")
        addresses = [
            fields.get("url"),
            *(cast(list[object], given) if isinstance(given, list) else []),
        ]
        for address in addresses:
            if not isinstance(address, str) or not address:
                continue
            held = reached.get(address)
            if held is None or ACCESS_ORDER.index(way) < ACCESS_ORDER.index(held):
                reached[address] = way
    return reached


def _access_of(source: _Source) -> SourceAccess:
    if not source.reaches:
        address, handle = min(source.seen.items())
        return SourceAccess(address, handle, "excerpt")
    furthest = min(
        source.reaches,
        key=lambda reach: (ACCESS_ORDER.index(reach.access), reach.url, reach.resource_id),
    )
    given = {
        address for reach in source.reaches for address in (reach.url, *reach.given_urls)
    } | set(source.seen)
    return SourceAccess(
        furthest.url,
        furthest.resource_id,
        furthest.access,
        tuple(sorted(given - {furthest.url})),
    )


def _by_url(source: SourceAccess) -> str:
    return source.url


def merge_source_accesses(*groups: Iterable[SourceAccess]) -> tuple[SourceAccess, ...]:
    """Merge multiple ``SourceAccess`` snapshots into one deduplicated Session-level view.

    Sources sharing any address (canonical URL or alias in ``given_urls``) collapse into one entry
    holding the furthest access tier (``read`` > ``copied`` > ``excerpt``) and the union of all
    known addresses.
    """
    items = [item for group in groups for item in group]
    if not items:
        return ()
    parent: dict[str, str] = {}

    def find(address: str) -> str:
        parent.setdefault(address, address)
        while parent[address] != address:
            parent[address] = parent[parent[address]]
            address = parent[address]
        return address

    for item in items:
        for address in (item.url, *item.given_urls):
            parent[find(address)] = find(item.url)
    buckets: dict[str, list[SourceAccess]] = {}
    for item in items:
        buckets.setdefault(find(item.url), []).append(item)
    merged: list[SourceAccess] = []
    for bucket in buckets.values():
        furthest = min(
            bucket,
            key=lambda entry: (
                ACCESS_ORDER.index(entry.access),
                entry.url,
                entry.resource_id or "",
            ),
        )
        all_urls = {
            address for entry in bucket for address in (entry.url, *entry.given_urls) if address
        }
        resource_id = furthest.resource_id or next(
            (entry.resource_id for entry in bucket if entry.resource_id),
            None,
        )
        merged.append(
            SourceAccess(
                url=furthest.url,
                resource_id=resource_id,
                access=furthest.access,
                given_urls=tuple(sorted(all_urls - {furthest.url})),
            )
        )
    return tuple(sorted(merged, key=_by_url))


def _is_http(address: str) -> bool:
    parts = urlsplit(address)
    return parts.scheme in ("http", "https") and bool(parts.netloc)


__all__ = [
    "ACCESS_ORDER",
    "Access",
    "Reach",
    "SourceAccess",
    "SourceReach",
    "access_by_address",
    "access_record",
    "merge_source_accesses",
    "source_accesses",
]
