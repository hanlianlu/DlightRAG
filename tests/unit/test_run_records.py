# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Tests for the run records a worker holds: reclaim arithmetic, the claim binding, the outcomes a
run ends in, and the host updates a settlement carries."""

from typing import get_args

import pytest

from dlightrag.engine.runtime.records import (
    Deferred,
    Failed,
    ReclaimDecision,
    ReclaimState,
    RunExecutionContext,
    RunExecutionOutcome,
    Succeeded,
    WaitingForRepair,
    advance_reclaim,
)
from dlightrag.engine.runtime.settlements import (
    CompleteBlobDescriptor,
    EffectHostUpdate,
    OpaqueEvidenceResourceWrite,
    OpaqueEvidenceWrite,
    OpaqueFetchedResourceWrite,
)


class TestReclaimArithmetic:
    def test_first_reclaim_without_progress_counts_one(self) -> None:
        decision = advance_reclaim(
            ReclaimState(
                durable_progress_version=0,
                last_reclaim_progress_version=0,
                reclaims_without_progress=0,
            )
        )
        assert decision == ReclaimDecision(
            abandoned=False, reclaims_without_progress=1, last_reclaim_progress_version=0
        )

    def test_fourth_reclaim_without_progress_abandons(self) -> None:
        state = ReclaimState(
            durable_progress_version=5,
            last_reclaim_progress_version=5,
            reclaims_without_progress=3,
        )
        decision = advance_reclaim(state)
        assert decision.abandoned
        assert decision.reclaims_without_progress == 4

    def test_third_reclaim_without_progress_still_claims(self) -> None:
        decision = advance_reclaim(
            ReclaimState(
                durable_progress_version=5,
                last_reclaim_progress_version=5,
                reclaims_without_progress=2,
            )
        )
        assert not decision.abandoned

    def test_progress_between_reclaims_resets_counter_to_one(self) -> None:
        # Durable progress advanced past the last reclaim's observed version:
        # the no-progress counter resets and this reclaim counts as one.
        decision = advance_reclaim(
            ReclaimState(
                durable_progress_version=9,
                last_reclaim_progress_version=5,
                reclaims_without_progress=3,
            )
        )
        assert decision == ReclaimDecision(
            abandoned=False, reclaims_without_progress=1, last_reclaim_progress_version=9
        )

    def test_max_reclaims_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            advance_reclaim(
                ReclaimState(
                    durable_progress_version=0,
                    last_reclaim_progress_version=0,
                    reclaims_without_progress=0,
                ),
                max_reclaims=0,
            )


class TestRunExecutionOutcome:
    def test_the_outcomes_a_run_can_end_in_are_a_closed_value_union(self) -> None:
        assert set(get_args(RunExecutionOutcome.__value__)) == {
            Succeeded,
            Failed,
            Deferred,
            WaitingForRepair,
        }


class TestRunExecutionContext:
    def test_context_is_frozen_and_carries_the_claim_binding(self) -> None:
        from dlightrag.engine.agent.session.memory import MemoryAgentSessionRepository
        from tests.support.in_memory_session_repository import NoHostUpdate

        context = RunExecutionContext(
            owner_id="owner",
            run_id="run",
            worker_id="worker",
            lease_owner="worker",
            fencing_epoch=3,
            session_repository=MemoryAgentSessionRepository[NoHostUpdate](),
        )
        from dataclasses import FrozenInstanceError

        with pytest.raises(FrozenInstanceError):
            context.fencing_epoch = 4  # type: ignore[misc]


class TestEffectHostUpdate:
    def test_evidence_write_validates_digests_and_ordinal(self) -> None:
        with pytest.raises(ValueError):
            OpaqueEvidenceWrite(
                session_id="s",
                intent_id="i",
                result_ordinal=-1,
                content_digest="a" * 64,
                locator_digest="b" * 64,
                content=b"c",
                locator=b"l",
            )
        with pytest.raises(ValueError):
            OpaqueEvidenceWrite(
                session_id="s",
                intent_id="i",
                result_ordinal=0,
                content_digest="short",
                locator_digest="b" * 64,
                content=b"c",
                locator=b"l",
            )

    def test_complete_blob_requires_chunk_sum_match(self) -> None:
        with pytest.raises(ValueError):
            CompleteBlobDescriptor(digest="a" * 64, total_bytes=10, chunks=(b"abc",))

    def test_complete_blob_requires_chunks_to_hash_to_their_digest(self) -> None:
        from dlightrag.engine.runtime.blob_chunks import blob_digest

        content = b"abc"
        descriptor = CompleteBlobDescriptor(
            digest=blob_digest(content),
            total_bytes=len(content),
            chunks=(content,),
        )

        assert descriptor.digest == blob_digest(content)
        with pytest.raises(ValueError):
            CompleteBlobDescriptor(digest="a" * 64, total_bytes=len(content), chunks=(content,))

    def test_aggregate_has_all_atomic_effect_channels(self) -> None:
        from dataclasses import fields

        assert {field.name for field in fields(EffectHostUpdate)} == {
            "evidence",
            "resources",
            "fetched",
            "committed_outputs",
            "workspace_inventory",
            "artifact_attachment",
            "memory_operation",
        }

    def test_fetched_resource_write_validates_digests(self) -> None:
        with pytest.raises(ValueError):
            OpaqueFetchedResourceWrite(
                resource_id="r",
                ordinal=0,
                safe_name="n",
                media_type="text/plain",
                capabilities={},
                blob_digest="a" * 64,
                source_locator_digest="short",
                source_locator=b"l",
                session_id="s",
                intent_id="i",
            )

    def test_evidence_resource_write_validates_identity(self) -> None:
        with pytest.raises(ValueError):
            OpaqueEvidenceResourceWrite(
                resource_id="  ",
                safe_name="n",
                media_type="text/plain",
                capabilities={},
                session_id="s",
                intent_id="i",
                result_ordinal=0,
                locator_digest="a" * 64,
            )
