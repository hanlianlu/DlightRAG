# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Answer-owned routing record written at accept, resolved, and settled on."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from dlightrag.application.answer.mode import canonical_answer_mode
from dlightrag.engine.agent.session.plan import RunShape


@dataclass(frozen=True, slots=True)
class RoutingAcceptance:
    """Facts persisted on the Routing Record when a run is accepted."""

    requested_mode: str
    valid_modes: tuple[str, ...]
    context_policy_revision: str
    model_fingerprints: Mapping[str, Any]
    agent_session_id: str
    agent_lane_id: str
    source_lane_id: str | None = None
    resolved_mode: str | None = None

    @classmethod
    def fallback(cls, prepared_input: Mapping[str, Any]) -> RoutingAcceptance:
        """Best-effort row for accept seams that do not yet pass policy."""
        from dlightrag.engine.ai.capacity import CONTEXT_POLICY_REVISION

        requested = canonical_answer_mode(str(prepared_input.get("mode") or "") or None)
        return cls(
            requested_mode=requested,
            # A Run that asked for one mode can resolve to no other; only `auto` may route.
            valid_modes=("fast", "research") if requested == "auto" else (requested,),
            context_policy_revision=str(
                prepared_input.get("context_policy_revision") or CONTEXT_POLICY_REVISION
            ),
            model_fingerprints={},
            agent_session_id=str(prepared_input["agent_session_id"]),
            agent_lane_id=str(prepared_input.get("agent_lane_id") or "main"),
            source_lane_id=(
                str(prepared_input["source_lane_id"])
                if prepared_input.get("source_lane_id")
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class RoutingRecord:
    """Durable routing row as the worker reads it."""

    requested_mode: str
    valid_modes: tuple[str, ...]
    resolved_mode: str | None
    agent_session_id: str
    agent_lane_id: str
    source_lane_id: str | None
    #: The state this Run settled at: the Lane head it ended on and the projection
    #: active there. A Fork branches from exactly this pair, so a Run that never
    #: recorded one is not forkable rather than forkable from wherever the Lane has
    #: since moved.
    fork_point_entry_id: str | None = None
    fork_point_projection_id: str | None = None


def decide_resolved_mode(
    *,
    requested_mode: str,
    valid_modes: frozenset[str],
) -> RunShape | None:
    """Return a mode that needs no LLM, or None when the router must run."""
    requested = canonical_answer_mode(requested_mode)
    if requested in valid_modes:
        return requested  # type: ignore[return-value]
    if requested == "auto" and len(valid_modes) == 1:
        only = next(iter(valid_modes))
        if only in {"fast", "research"}:
            return only  # type: ignore[return-value]
    if requested == "auto" and valid_modes >= {"fast", "research"}:
        return None
    raise ValueError(f"cannot resolve {requested} against {sorted(valid_modes)}")


class AnswerRoutingStore(Protocol):
    """Lease-fenced load, Resolved Mode CAS, and Fork Point recording."""

    async def load_routing(self, *, owner_id: str, run_id: str) -> RoutingRecord | None: ...

    async def resolve(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        resolved_mode: str,
    ) -> str | None: ...

    async def record_fork_point(
        self,
        *,
        owner_id: str,
        run_id: str,
        worker_id: str,
        fencing_epoch: int,
        entry_id: str | None,
        projection_id: str | None,
    ) -> bool: ...


__all__ = [
    "AnswerRoutingStore",
    "RoutingAcceptance",
    "RoutingRecord",
    "decide_resolved_mode",
]
