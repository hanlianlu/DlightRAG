# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""A Run's claim on the Agentspace: binding its epoch and materializing the Session's notes, and staging
the Session head a succeeded attempt carries on.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import cast

from dlightrag.engine.agent.environment.execution import (
    ExecutionEnvironmentAdapter,
    ExecutionMode,
)
from dlightrag.engine.agent.environment.sandbox import pinned_egress
from dlightrag.engine.agent.run.agentspace import (
    AgentspaceHeadTarget,
    AgentspaceIntegrityError,
    AgentspaceSeed,
    RunAgentspace,
    bind_run_agentspace,
    carried_manifest_digest,
    head_run_agentspace,
    prune_session_head_trees,
    session_heads_root,
    stage_session_head,
)
from dlightrag.engine.agent.run.session_notes import (
    SessionNotesBinding,
    SessionNotesPlane,
    read_working_copy_or_reason,
)
from dlightrag.engine.runtime.agentspace import (
    AgentspaceHeadCommit,
    AgentspaceHeadReader,
    AgentspaceStore,
    SessionNoteRecord,
    SessionNotesLimits,
)
from dlightrag.engine.runtime.coordinator import RunSession
from dlightrag.engine.runtime.errors import RunExecutionError

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ClaimedAgentspace:
    """What the Run's claim on the Agentspace gave it."""

    bound: RunAgentspace | None
    notes: SessionNotesBinding
    plane: SessionNotesPlane | None
    head_target: AgentspaceHeadTarget | None


async def claim_run_agentspace(
    *,
    session: RunSession,
    workspace_store: AgentspaceStore | None,
    session_id: str | None,
    research: bool = False,
    execution_environment: ExecutionMode,
    workspace_root: str | None,
    working_dir: str,
    session_notes_limits: SessionNotesLimits,
    execution_adapter: ExecutionEnvironmentAdapter | None,
) -> ClaimedAgentspace:
    """Bind this Run's Agent Workspace epoch and materialize the Session's notes.

    Fast composes no tools, so its workspace is inert: it exists so a later
    Research turn of the same Session can read what Fast's memory holds, and so
    Fast's own compaction can name it. A disabled execution environment has no
    root, so this returns nothing and there is no memory to materialize. Memory
    degrades rather than failing the Run: an unreadable plane costs this Run the
    notes, not the answer. A workspace volume that does not answer defers the Run
    as a dependency outage; content recovery refuses fails it.
    """
    from dlightrag.engine.agent.run.execution_settings import validate_agent_execution

    root = validate_agent_execution(
        execution_environment=execution_environment,
        workspace_root=workspace_root,
        working_dir=working_dir,
    )
    adapter = execution_adapter
    if root is None or adapter is None:
        return ClaimedAgentspace(None, SessionNotesBinding(), None, None)
    binding = SessionNotesBinding()
    notes: tuple[SessionNoteRecord, ...] = ()
    plane: SessionNotesPlane | None = None
    prepared = session.prepared_input if isinstance(session.prepared_input, Mapping) else {}
    lane_id = str(prepared.get("agent_lane_id") or "main")
    parent_run_id = str(prepared["parent_run_id"]) if prepared.get("parent_run_id") else None
    fork_point_run_id = parent_run_id if prepared.get("source_lane_id") is not None else None
    head_target: AgentspaceHeadTarget | None = None
    seed: AgentspaceSeed | None = None
    expected_head_run_id: str | None = None
    lineage_parent: str | None = None
    if session_id:
        head_target = AgentspaceHeadTarget(
            heads_root=session_heads_root(root, session.owner_id, session_id),
            session_id=session_id,
            expected_head_run_id=None,
        )
    if workspace_store is not None and session_id:
        plane = SessionNotesPlane(
            store=workspace_store,
            session_id=session_id,
            limits=session_notes_limits,
        )
        # A fresh epoch materializes the Session's notes; a recovered one already
        # holds what this Run had, and must not be materialized over.
        if session.workspace_epoch is None:
            binding = await plane.load()
            notes = binding.records
    reader = (
        cast(AgentspaceHeadReader, workspace_store)
        if workspace_store is not None and hasattr(workspace_store, "load_session_agentspace_head")
        else None
    )
    branch_head = None
    if research and head_target is not None and reader is not None:
        branch_head = await reader.load_session_agentspace_head(
            session_id=head_target.session_id, lane_id=lane_id
        )
        expected_head_run_id = branch_head.head_run_id if branch_head is not None else None
    if (
        research
        and session.workspace_epoch is None
        and head_target is not None
        and reader is not None
    ):
        seed_run_id: str | None = None
        seed_digest: str | None = None
        if fork_point_run_id is not None:
            # A fork branches from the snapshot of the Run it took its turn at; the
            # branch head may be newer than that Run, so the fork point wins.
            snapshot = await reader.load_run_agentspace_snapshot(run_id=fork_point_run_id)
            if snapshot is not None:
                seed_run_id = snapshot.run_id
                seed_digest = snapshot.manifest_digest
            else:
                logger.warning(
                    "Fork point %s has no workspace snapshot; using the branch head",
                    fork_point_run_id,
                )
        if seed_run_id is None and parent_run_id is not None and branch_head is not None:
            seed_run_id = branch_head.head_run_id
            seed_digest = branch_head.manifest_digest
        if seed_run_id is not None and seed_digest is not None:
            seed = AgentspaceSeed(
                head_run_id=seed_run_id,
                manifest_digest=seed_digest,
                workspace=head_run_agentspace(head_target.heads_root, seed_run_id),
            )
            lineage_parent = seed_run_id
    if head_target is not None:
        head_target = replace(
            head_target,
            expected_head_run_id=expected_head_run_id,
            seeded_manifest_digest=(seed.manifest_digest if seed is not None else None),
            lane_id=lane_id,
            parent_run_id=lineage_parent,
        )
        if session.workspace_epoch is None:
            # A fresh epoch is the safe moment to collect head trees no row names:
            # this attempt holds the lane and has just read the authoritative head.
            try:
                kept = {expected_head_run_id} if expected_head_run_id else set()
                if hasattr(workspace_store, "load_session_snapshot_run_ids"):
                    snapshot_ids = await workspace_store.load_session_snapshot_run_ids(  # type: ignore[attr-defined]
                        session_id=head_target.session_id
                    )
                    if isinstance(snapshot_ids, (list, tuple)):
                        kept.update(str(run_id) for run_id in snapshot_ids)
                await asyncio.to_thread(
                    prune_session_head_trees,
                    head_target.heads_root,
                    keep_run_ids=frozenset(kept),
                )
            except Exception:
                logger.warning(
                    "Could not prune stale Session workspace heads for run %s",
                    session.run_id,
                    exc_info=True,
                )
    try:
        bound = await bind_run_agentspace(
            workspace_root=root,
            owner_id=session.owner_id,
            run_id=session.run_id,
            fencing_epoch=session.execution.fencing_epoch,
            recorded_epoch=session.workspace_epoch,
            store=workspace_store,
            execution_adapter=adapter,
            egress=pinned_egress(session.prepared_input or {}),
            notes=(notes if session.workspace_epoch is None else ()),
            seed=seed,
        )
    except AgentspaceIntegrityError as exc:
        # Reading again reads the same content, so the Run fails. What was refused
        # stays in the server log; the public error names no path or internal text.
        logger.warning("Agent Workspace of run %s refused: %s", session.run_id, exc)
        raise RunExecutionError(
            "workspace_integrity_error",
            "This Run's Agent Workspace failed its integrity check, so the Run cannot "
            "resume. Fork from it or start a new Run.",
        ) from exc
    if plane is not None:
        # The baseline is the working copy itself, on both paths: a recovered
        # attempt states what its own epoch holds (so its first request names
        # notes it can actually open), and any change this Run already made is
        # promoted at its next settlement rather than silently reverted.
        records, reason = read_working_copy_or_reason(bound.workspace, session_notes_limits)
        binding = SessionNotesBinding(
            records=records,
            degraded_reason=(binding.degraded_reason or reason or bound.notes_degraded),
        )
        plane.rebind(workspace=bound.workspace, records=binding.records)
    return ClaimedAgentspace(bound, binding, plane, head_target)


async def stage_run_session_head(
    *, session: RunSession, bound: RunAgentspace, target: AgentspaceHeadTarget
) -> None:
    """Copy this succeeded attempt's tree out as the Session's candidate head.

    The copy happens before the terminal transaction, so the pointer applied there can
    only ever name a tree that already exists; a failure here costs the next round its
    carry-over, never this answer, and leaves the previous head in place. A round that changed
    nothing commits nothing: the head it read already carries the same bytes.
    """
    if target.seeded_manifest_digest is not None:
        try:
            current = await asyncio.to_thread(carried_manifest_digest, bound.workspace)
        except Exception:
            current = None
        if current == target.seeded_manifest_digest:
            return
    try:
        staged = await asyncio.to_thread(
            stage_session_head,
            workspace=bound.workspace,
            heads_root=target.heads_root,
            run_id=session.run_id,
        )
    except Exception:
        logger.warning(
            "Could not stage the Session workspace head for run %s",
            session.run_id,
            exc_info=True,
        )
        return
    session.pending_workspace_head = AgentspaceHeadCommit(
        session_id=target.session_id,
        lane_id=target.lane_id,
        head_run_id=session.run_id,
        manifest_digest=staged.manifest_digest,
        expected_head_run_id=target.expected_head_run_id,
        parent_run_id=target.parent_run_id,
        manifest=staged.files,
    )


__all__ = [
    "ClaimedAgentspace",
    "claim_run_agentspace",
    "stage_run_session_head",
]
