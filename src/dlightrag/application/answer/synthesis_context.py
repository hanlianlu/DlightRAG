# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Answer-context packing after retrieval and rerank."""

from dataclasses import dataclass, field, replace
from typing import Any

from dlightrag.engine.evidence.ledger import ImageBudget
from dlightrag.engine.evidence.model import (
    Admission,
    EvidenceItem,
    GraphItem,
    PassageItem,
    VisualRef,
)


@dataclass
class PackedAnswerContext:
    """Evidence and image blocks that are actually sent to the answer model."""

    admission: Admission
    image_blocks_by_key: dict[str, dict[str, Any]] = field(default_factory=dict)
    trace: dict[str, Any] = field(default_factory=dict)


class AnswerContextPacker:
    """Pack reranked retrieval evidence into answer-model prompt material.

    Retrieval can return more visual chunks than the answer model image budget
    can carry. Pure visual chunks whose image cannot be sent are removed from
    the answer context; mixed text+image chunks keep their text. This keeps
    citation indexes aligned with what the answer model actually saw.
    """

    def pack(
        self,
        admission: Admission,
        *,
        image_budget: ImageBudget,
    ) -> PackedAnswerContext:
        """Pack images and passages without mutating the admission.

        LightRAG mix-mode entities and relationships are independent graph
        context. Chunk image admission must not remove them based on
        ``source_id`` provenance.
        """
        image_blocks: dict[str, dict[str, Any]] = {}
        images_sent = 0
        images_skipped = 0
        input_chunks = 0

        packed: list[EvidenceItem] = []
        graph: list[GraphItem] = []
        for item in admission.items:
            if isinstance(item, GraphItem):
                graph.append(item)
                continue
            input_chunks += 1
            key = item.key
            pixels = admission.pixels.get(key)
            image_block: dict[str, Any] | None = None
            if pixels:
                image_block = image_budget.add_base64(
                    pixels,
                    label=item.chunk_id or item.source.name or "chunk_image",
                )
                if image_block is not None:
                    images_sent += 1
                else:
                    images_skipped += 1

            if item.text.strip() or image_block is not None:
                if image_block is not None and key:
                    image_blocks[key] = image_block
                    packed.append(_sent(item, True))
                elif pixels:
                    packed.append(_sent(item, False))
                else:
                    packed.append(item)
        packed_count = len(packed)
        trace = {
            "answer_context_input_chunks": input_chunks,
            "answer_context_chunks": packed_count,
            "answer_context_images_sent": images_sent,
            "answer_context_images_skipped": images_skipped,
        }
        return PackedAnswerContext(
            admission=Admission((*packed, *graph), admission.pixels),
            image_blocks_by_key=image_blocks,
            trace=trace,
        )


def _sent(item: PassageItem, sent: bool) -> PassageItem:
    """The passage, stating whether the answer model was sent its picture."""
    return replace(item, visual=replace(item.visual or VisualRef(pixels=True), sent=sent))


__all__ = ["AnswerContextPacker", "PackedAnswerContext"]
