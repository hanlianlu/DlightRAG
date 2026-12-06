# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Moving every envelope still sealed under a retired ring key to the active one.

A deployment rotates its key ring by adding a key and making it active; each consumer of the
ring (Connection Grants, Agent Accounts, Model Connections) then has envelopes sealed under the
older key, which the writer opens with that key and seals again under the new one so the old key
can go. The consumers differ in what they store and in how a re-seal must not lose to a newer
write; they share this walk, so it exists once.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from dlightrag.engine.credential_cipher import CredentialCipher, UnreadableEnvelope


class SealedRecord(Protocol):
    """One envelope a consumer's store holds, and what opens it again."""

    @property
    def label(self) -> str:
        """The label the envelope was sealed under."""
        ...

    @property
    def binding(self) -> tuple[str, ...]:
        """What the envelope is bound to: the row it belongs to."""
        ...

    @property
    def envelope(self) -> str: ...

    @property
    def position(self) -> tuple[str, ...]:
        """Where the record sits in the store's order, so the next page starts after it."""
        ...


class SealedStore[Record: SealedRecord](Protocol):
    """A consumer's envelopes, as the writer's upkeep reads and replaces them."""

    async def sealed_under(
        self, *, key_ids: Sequence[str], after: tuple[str, ...] | None, limit: int
    ) -> Sequence[Record]:
        """At most ``limit`` live records sealed under ``key_ids``, in the store's order, that
        come after the position ``after``; ``None`` starts at the first."""
        ...

    async def reseal(self, record: Record, /, *, key_id: str, envelope: str) -> bool:
        """Replace the envelope ``record`` holds, unless it changed meanwhile."""
        ...


@dataclass(frozen=True, slots=True)
class ResealPage:
    """What one page of a store's upkeep did, and where the next one starts."""

    resealed: int
    #: The position the next page starts after; ``None`` once the store was walked to its end.
    resume: tuple[str, ...] | None


async def reseal_page[Record: SealedRecord](
    store: SealedStore[Record],
    cipher: CredentialCipher,
    *,
    after: tuple[str, ...] | None,
    limit: int,
) -> ResealPage:
    """One page of a store's records sealed under a retired key: seal each again under the
    active key.

    A pass over a store is its pages, one at a time and a round apart, so a ring rotation drains
    over rounds and never answers with one burst of writes and wake-ups. An envelope no key opens
    is left alone, for its owner to enter the secret again, and the next page starts after it, so
    the ones left alone, or lost to a newer write, never keep a later record from being read.
    """
    retired = cipher.retired_key_ids
    if not retired:
        return ResealPage(0, None)
    page = await store.sealed_under(key_ids=retired, after=after, limit=limit)
    resealed = 0
    for record in page:
        try:
            secret = cipher.open(record.envelope, label=record.label, binding=record.binding)
        except UnreadableEnvelope:
            continue
        key_id, envelope = cipher.seal(secret, label=record.label, binding=record.binding)
        if await store.reseal(record, key_id=key_id, envelope=envelope):
            resealed += 1
    return ResealPage(resealed, page[-1].position if len(page) == limit else None)


__all__ = ["ResealPage", "SealedRecord", "SealedStore", "reseal_page"]
