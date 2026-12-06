# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The request Fast sends to its model: what retrieval admitted, packed under the model's window.

Fast answers from the excerpts it was handed and has no tools, so its request is composed whole and
once: the system prompt, the conversation, the excerpts and pictures retrieval admitted under one
image budget, the question under the clock, and the owner's recalled memory last. Images are
inlined as ``image_url`` content blocks, so there is no separate VLM path: the provider decides how
to handle multimodal content. Packing is bounded by the answer model's resolved profile and the
current immutable context policy, and it drops the reranked tail whole, never truncating or
reordering what it keeps. Sources are projected from the validated inline citation markers.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from dlightrag.agent_modules.profile_memory.memory import standing_memory_message
from dlightrag.application.answer.errors import CurrentImagePayloadError
from dlightrag.application.answer.prompts.answer import fast_answer_prompt
from dlightrag.application.answer.prompts.identity import clock_line
from dlightrag.application.answer.synthesis_context import AnswerContextPacker
from dlightrag.engine.agent.context import ContextContribution, ContextProjector
from dlightrag.engine.agent.run.errors import RunInputOverflowError
from dlightrag.engine.agent.run.images import RunImageBudget, RunImagePolicy
from dlightrag.engine.agent.session.fold import PriorTurns
from dlightrag.engine.ai.capacity import CONTEXT_POLICY, ContextPolicy, ModelProfile
from dlightrag.engine.ai.tokens import estimate_content_tokens, estimate_messages_tokens
from dlightrag.engine.evidence.ledger import EvidenceLedger, has_unrepresentable_text
from dlightrag.engine.evidence.model import Admission, EvidenceItem, GraphItem, PassageItem

NO_CONTEXT_DISCLAIMER = (
    "**General Knowledge Notice:** The answer below is NOT grounded in your knowledge base."
)


@dataclass
class _PreparedEvidence:
    ledger: EvidenceLedger
    blocks: list[dict[str, Any]]
    trace: dict[str, Any]


@dataclass
class FastRequest:
    """The request Fast sends, and the evidence its answer is checked against."""

    #: What the request admitted, numbered as the request prints it.
    ledger: EvidenceLedger
    messages: list[dict[str, Any]]
    trace: dict[str, Any]
    max_output_tokens: int | None

    @property
    def items(self) -> tuple[EvidenceItem, ...]:
        return self.ledger.items


class FastComposer:
    """Compose Fast's request from the evidence retrieval admitted, with citation support.

    Current-request and chunk images are inlined under one budget. ``compose`` is the whole of
    it: the same request for the same inputs, which is what a durable request snapshot holds.
    """

    def __init__(
        self,
        *,
        image_policy: RunImagePolicy,
        model_profile: ModelProfile,
        context_policy: ContextPolicy = CONTEXT_POLICY,
    ) -> None:
        self._image_policy = image_policy
        self._model_profile = model_profile
        self._context_policy = context_policy

    def history_input_measure(
        self,
        query: str,
        memory_text: str = "",
        episodic_summary: str = "",
        current_images: list[dict[str, Any]] | None = None,
    ) -> Callable[..., int]:
        """Return the exact zero-evidence final-call serializer for history fitting."""

        def measure(
            history: list[dict[str, Any]],
            projected_summary: str = "",
        ) -> int:
            budget = self._image_policy.new_budget()
            current_image_blocks = self._prepare_current_image_blocks(
                current_images,
                image_budget=budget,
            )
            # Zero evidence renders nothing: the request is its images, clock and question.
            messages = self._compose_user_messages(
                fast_answer_prompt(),
                query,
                [],
                current_image_blocks=current_image_blocks,
                history_messages=history,
                episodic_summary="\n\n".join(
                    part for part in (episodic_summary, projected_summary) if part.strip()
                ),
                memory_text=memory_text,
            )
            return estimate_messages_tokens(messages)

        return measure

    def compose(
        self,
        query: str,
        admission: Admission,
        *,
        conversation_history: PriorTurns | None = None,
        memory_text: str = "",
        current_images: list[dict[str, Any]] | None = None,
        image_budget: RunImageBudget | None = None,
    ) -> FastRequest:
        prior_turns = conversation_history or PriorTurns()
        original_history = list(prior_turns.messages)

        def build(
            history: list[dict[str, Any]],
            candidate: Admission,
        ) -> tuple[FastRequest, int, int]:
            # The executor has already admitted current and retained images to
            # the Fast Run budget. Packing trials start at that same ceiling;
            # neither recharge those occurrences nor grant chunks a fresh budget.
            budget = (
                replace(image_budget)
                if image_budget is not None
                else self._image_policy.new_budget()
            )
            current_image_blocks = (
                list(current_images or ())
                if image_budget is not None
                else self._prepare_current_image_blocks(current_images, image_budget=budget)
            )
            evidence = self._prepare_evidence(candidate, image_budget=budget)
            if not evidence.ledger.items:
                evidence.trace["answer_no_context"] = True
            self._apply_image_trace(
                evidence.trace,
                budget=budget,
                current_image_count=len(current_images or ()),
            )
            messages = self._compose_user_messages(
                fast_answer_prompt(),
                query,
                evidence.blocks,
                current_image_blocks=current_image_blocks,
                history_messages=history,
                episodic_summary=prior_turns.episodic_summary,
                memory_text=memory_text,
            )
            evidence_tokens = estimate_content_tokens(evidence.blocks)
            total_tokens = estimate_messages_tokens(messages)
            call = FastRequest(
                ledger=evidence.ledger,
                messages=messages,
                trace=evidence.trace,
                max_output_tokens=None,
            )
            return call, evidence_tokens, total_tokens

        input_limit = self._context_policy.hard_input_limit(self._model_profile)
        retrieved_chunk_count = sum(isinstance(item, PassageItem) for item in admission.items)
        result, evidence_tokens, total_tokens = build(original_history, admission)
        capacity_chunks = [item for item in result.items if isinstance(item, PassageItem)]
        graph = [item for item in result.items if isinstance(item, GraphItem)]
        capacity_dropped_chunk_count = 0
        while total_tokens > input_limit and capacity_chunks:
            capacity_chunks.pop()
            capacity_dropped_chunk_count += 1
            result, evidence_tokens, total_tokens = build(
                original_history,
                Admission((*capacity_chunks, *graph), admission.pixels),
            )
        if total_tokens > input_limit:
            raise RunInputOverflowError(
                "Answer input exceeds the resolved model input limit after all whole "
                "capacity-adjustable chunks were removed; the retained non-chunk context "
                f"and fixed envelope use {total_tokens} > {input_limit} estimated input tokens"
            )
        admitted_chunk_count = sum(isinstance(item, PassageItem) for item in result.items)
        overhead_tokens = total_tokens - evidence_tokens
        evidence_capacity = max(0, input_limit - overhead_tokens)
        result.max_output_tokens = self._context_policy.output_allowance(
            self._model_profile,
            input_tokens=total_tokens,
        )
        result.trace.update(
            {
                "answer_input_limit_tokens": input_limit,
                "context_policy_revision": self._context_policy.revision,
                "answer_evidence_tokens": evidence_tokens,
                "answer_evidence_capacity_tokens": evidence_capacity,
                "answer_input_tokens": total_tokens,
                "answer_history_messages": len(original_history),
                "answer_retrieved_chunk_count": retrieved_chunk_count,
                "answer_capacity_admitted_chunk_count": admitted_chunk_count,
                "answer_capacity_dropped_chunk_count": capacity_dropped_chunk_count,
            }
        )
        if result.max_output_tokens is not None:
            result.trace["answer_output_allowance_tokens"] = result.max_output_tokens
        return result

    def _compose_user_messages(
        self,
        system_prompt: str,
        query: str,
        evidence_blocks: list[dict[str, Any]],
        *,
        current_image_blocks: list[dict[str, Any]] | None = None,
        history_messages: list[dict[str, Any]],
        episodic_summary: str = "",
        memory_text: str = "",
    ) -> list[dict[str, Any]]:
        """Place budgeted image blocks into the final message structure.

        The standing memory block rides as its own user-role message after the
        current request — never inside the system prompt (Pi/Kimi convention).

        The clock is the current request's own line, placed before the question that
        can depend on it: Fast has no tools, so nothing in the environment can tell
        the model what "now" is. It costs one line and no cache — this message is
        fresh every turn and never enters the reusable prefix.
        """
        content: list[dict[str, Any]] = []
        content.extend(current_image_blocks or ())
        content.extend(evidence_blocks)
        content.append({"type": "text", "text": clock_line(datetime.now(UTC))})
        content.append({"type": "text", "text": f"## Question\n{query}"})
        contributions = [
            ContextContribution(
                source="answer.system",
                authority="system",
                messages=({"role": "system", "content": system_prompt},),
            )
        ]
        if episodic_summary:
            contributions.append(
                ContextContribution(
                    source="conversation.episodic",
                    authority="conversation",
                    messages=({"role": "user", "content": episodic_summary},),
                )
            )
        if history_messages:
            contributions.append(
                ContextContribution(
                    source="conversation.tail",
                    authority="conversation",
                    messages=tuple(history_messages),
                )
            )
        contributions.append(
            ContextContribution(
                source="answer.evidence" if evidence_blocks else "answer.question",
                authority="evidence" if evidence_blocks else "user",
                messages=({"role": "user", "content": content},),
            )
        )
        memory_message = standing_memory_message(memory_text)
        if memory_message is not None:
            contributions.append(
                ContextContribution(
                    source="profile.memory",
                    authority="profile",
                    messages=(memory_message,),
                )
            )
        return list(ContextProjector().project(contributions).messages)

    @staticmethod
    def _prepare_current_image_blocks(
        current_images: list[dict[str, Any]] | None,
        *,
        image_budget: RunImageBudget,
    ) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        for index, image in enumerate(current_images or (), start=1):
            bounded = image_budget.add_user_image(image, label=f"current_image_{index}")
            if bounded is None:
                raise CurrentImagePayloadError(
                    f"current image current_image_{index} could not fit the answer image budget"
                )
            blocks.extend(
                (
                    {"type": "text", "text": f"[current image {index}]"},
                    bounded,
                )
            )
        return blocks

    @staticmethod
    def _apply_image_trace(
        trace: dict[str, Any],
        *,
        budget: RunImageBudget,
        current_image_count: int,
    ) -> None:
        rag_context = int(trace.get("answer_context_images_sent", 0))
        trace["answer_images_current"] = current_image_count
        trace["answer_images_rag"] = rag_context
        trace["answer_images_total"] = current_image_count + rag_context
        trace["answer_image_budget_used_bytes"] = budget.used_bytes

    @staticmethod
    def _prepare_evidence(
        admission: Admission,
        *,
        image_budget: RunImageBudget,
    ) -> _PreparedEvidence:
        """Pack retrieval and render it the way the Evidence ledger renders all evidence.

        Fast and Research share one renderer and one citation identity: the ledger
        numbers documents by first appearance, labels each excerpt from that numbering,
        and its passages are the evidence the answer is finalized against. A retrieved
        passage's own reference id ranks documents by frequency, so it is never what the
        model is shown.

        An item the ledger would refuse, because no durable store can hold its text, is
        dropped before packing, so its picture spends none of the image budget.
        """
        admissible = Admission(
            tuple(item for item in admission.items if not has_unrepresentable_text(item)),
            admission.pixels,
        )
        packed = AnswerContextPacker().pack(admissible, image_budget=image_budget)
        evidence = EvidenceLedger()
        evidence.add(packed.admission)
        blocks, _indexer = evidence.render_blocks(packed.image_blocks_by_key)
        return _PreparedEvidence(ledger=evidence, blocks=blocks, trace=dict(packed.trace))


__all__ = ["NO_CONTEXT_DISCLAIMER", "FastComposer", "FastRequest"]
