# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Goals: one durable objective carried through a conversation, round after round."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Collection
from dataclasses import dataclass

from dlightrag.agent_modules.goals.goal import BLOCKED_AFTER_ROUNDS, DEFAULT_MAX_ROUNDS, GoalPhase
from dlightrag.agent_modules.goals.goal_service import GoalService
from dlightrag.agent_modules.goals.tools import (
    GOAL_TOOL_NAMES,
    GoalHost,
    goal_tool_declarations,
    goal_tools,
)
from dlightrag.engine.agent.run.agentspace import RunAgentspace, archive_carried_agentspace
from dlightrag.engine.agent.run.bindings import RunToolClaim
from dlightrag.engine.agent.run.contract import (
    EVERY_REQUEST,
    NO_FACTS,
    Accepted,
    Admission,
    Bound,
    ChildExclusion,
    Declared,
    DeclaredTool,
    Door,
    NoFacts,
    PromptSection,
    RunServices,
    Shape,
)
from dlightrag.engine.agent.run.protected_files import is_protected_file
from dlightrag.engine.agent.run.published_artifacts import artifact_resource_id
from dlightrag.engine.agent.skill_protection import ProtectedTextIndex
from dlightrag.engine.runtime.coordinator import RunSession
from dlightrag.engine.runtime.records import PendingPublication

logger = logging.getLogger(__name__)

GOAL_GUIDANCE = f"""\
You carry one goal at a time through this conversation with the goal tools.
`create_goal` is for a direct human request whose work will not fit one Run: a deliverable that \
needs several passes to gather, build and verify (a research report with its model and page, a \
change across several files, a long audit), even when the human never says "goal". Create it \
before you start that work, not midway through it. While the goal is active and unfinished \
the platform starts the next round of this same conversation automatically when this Run ends. A \
process restart does not stop it: the service that serves this conversation recovers active goals \
from their durable record and starts the next round again, even for a goal that has no Run to \
continue from yet, so continuation needs no human action. A single lookup, a chat reply, or a \
one-pass edit needs none, and one conversation carries one goal. The objective is yours to state, as the outcome the human asked for — not a weaker alternative \
invented to finish early, and not an escape hatch such as "or deliver an unsealed memo".

The platform manages your context: when it fills, earlier turns are compacted into a summary \
automatically and the Run goes on. Ending a Run does not free context, because the next round \
carries this same conversation. Never end a Run, hand off, or shorten an answer because you \
believe you are running out of context; end it only when the work this Run can do is done or the \
evidence suffices.

A goal round continues this same conversation, not a new one. The Session's committed \
workspace, its `notes/`, its published products and this conversation's earlier turns are already \
in front of you: inspect the current state instead of redoing work an earlier round finished. \
`tmp/` is scratch and is not carried; keep what the next round needs outside it. When work \
remains, leave a short `notes/goal.md` handoff — what is done, what is next, and any value the \
next round cannot cheaply re-derive. Read it once when a goal round begins or you take over a \
goal, not again at every step.

A Skill you loaded may say in its own words when its work is done; for a goal of that work, \
that is what achieved means, and the objective you state names it. The host can check one part of \
it, the sealed delivery: while a Skill you loaded declares a sealed artifact that this Run has \
not attested, because its seal was refused or never made, `update_goal complete` is a refusal and \
leaves the goal active. A delivery that passes is not the work done. A `load_skill` \
from an earlier round remains context for this one, but its files under `skills/` are not carried: \
load the Skill again when this Run must read or run its files or attach a deliverable it should \
attest; that load repeats SKILL.md only if it changed. A document a Skill requires you to read \
counts as read for the whole conversation once `read` has reached its last line, so a round does \
not read it again; a note names only a required document no round has read yet. Delivery \
attestation (the verifier, the seal) comes from this Run's own records.

`update_goal` acts on the goal as this Run last saw it, so it needs no `get_goal` first; if a human \
changed the goal meanwhile it is refused and shows the goal as it now stands. Mark the goal complete only when the objective is actually \
achieved (as a loaded Skill says its work is done, where it does) and the Run's loaded sealed \
Skill delivery is attested; a refused or missing seal is a \
refusal to complete, not a warning to answer around; call it before you \
answer in the Run that finishes it, otherwise the platform continues with another round. Mark it blocked only when the same blocking condition has persisted \
across at least {BLOCKED_AFTER_ROUNDS} goal rounds, put that concrete condition in \
`blocked_reason`, and do not block before that threshold has started; difficulty, uncertainty, or \
useful remaining work is not blocked. A human's `pause` is immediate: it stops the goal now, \
cancels the goal round already running, and starts no next round, while a human turn already \
running is not cancelled; `resume` is the human's decision. State `max_goal_rounds` on `create_goal` when the objective needs \
more than the default {DEFAULT_MAX_ROUNDS} rounds. A goal round is a continuation of this \
conversation, not a new request from the user.
"""


@dataclass(frozen=True, slots=True)
class GoalTurn:
    """What a turn knows of its goal: the goal it was admitted with, and its round number when the
    goal driver started it (a direct human turn has none)."""

    round: int | None
    goal: tuple[str, int] | None


class GoalsModule:
    key = "goals"
    child_exclusions = (
        ChildExclusion("goals", GOAL_TOOL_NAMES, "holding the Run's goal ({tools}), "),
    )

    def __init__(self, service: GoalService | None) -> None:
        self._service = service

    async def admit(self, door: Door) -> Admission[NoFacts]:
        """A turn is admitted with the goal as it stands, which is what the Run has seen: a goal
        that moves before the Run's first goal call is the Run's to be refused, not to overwrite.
        A goal round already carries the goal its driver admitted it with."""
        if self._service is None:
            return Admission(None)
        if door.continuation_kind == "goal_round" or not door.agent_session_id:
            return Admission(NO_FACTS)
        goal = await self._service.get(owner_id=door.owner_id, session_id=door.agent_session_id)
        if goal is None:
            return Admission(NO_FACTS)
        return Admission(NO_FACTS, {"goal_id": goal.id, "goal_revision": goal.revision})

    async def resolve(self, accepted: Accepted, claim: RunToolClaim) -> GoalTurn | None:
        """The goal the Run was admitted with, and for a goal round its number, which the goal
        tools read."""
        if self._service is None:
            return None
        goal_id, revision = accepted.prepared.get("goal_id"), accepted.prepared.get("goal_revision")
        admitted = (
            (goal_id, revision) if isinstance(goal_id, str) and isinstance(revision, int) else None
        )
        session_id = str(accepted.prepared.get("agent_session_id") or "")
        # A Run recovered after it changed the goal itself has seen that change: what it was
        # admitted with is the goal as it stood when the Run began, and holding its next update to
        # that would refuse the Run for a revision it wrote. A goal anyone else wrote since is not
        # its own, and the admitted pair stays what it is held to.
        own = (
            await self._service.written_by(
                owner_id=claim.owner_id, session_id=session_id, run_id=claim.run_id
            )
            if session_id
            else None
        )
        if own is not None:
            admitted = (own.id, own.revision)
        if accepted.prepared.get("continuation_kind") != "goal_round":
            return GoalTurn(None, admitted)
        current = await self._service.get(owner_id=claim.owner_id, session_id=session_id)
        # Fail closed: a round whose goal is gone is still a round, so the human-only actions
        # stay refused even though there is no row to check.
        return GoalTurn(1 if current is None else current.rounds_started, admitted)

    def restore(self, accepted: Accepted, run: RunServices) -> NoFacts | None:
        return NO_FACTS if self._service is not None else None

    def declare(self, pin: NoFacts, shape: Shape) -> Declared:
        # A Child spends no goal of the Run's (ADR 0019).
        if shape.child:
            return Declared()
        return Declared(
            tuple(DeclaredTool(tool, EVERY_REQUEST) for tool in goal_tool_declarations()),
            (PromptSection(GOAL_GUIDANCE, frozenset(GOAL_TOOL_NAMES), order=70),),
        )

    def bind(self, pin: NoFacts, shape: Shape, run: RunServices) -> Bound:
        if shape.child or self._service is None:
            return Bound({})
        resolved = run.facts.resolved.get(self.key)
        turn = resolved if isinstance(resolved, GoalTurn) else None
        host = GoalHost(
            service=self._service,
            owner_id=run.facts.owner_id,
            run_id=run.facts.run_id,
            session_id=run.facts.session_id,
            goal_round=None if turn is None else turn.round,
            completion_refusal=run.completion_refusal,
            seen=None if turn is None else turn.goal,
        )
        return Bound({tool.name: lambda tool=tool: tool for tool in goal_tools(host=host)})


async def archive_completed_goal(
    *,
    session: RunSession,
    bound: RunAgentspace,
    session_id: str,
    goal_service: GoalService | None,
    protected_digests: Collection[str] = frozenset(),
    protected_index: Callable[[], ProtectedTextIndex] | None = None,
) -> None:
    """Publish the finished goal's carried workspace as one Resource.

    A completed goal is the one moment the Session's working tree becomes the product
    rather than the process: archive exactly what a Session head carries (no scratch, no
    memory) under the Artifact handle namespace, so a later Run of this Session can adopt
    the finished state. A goal that completes without files has nothing to archive.

    The archive is a download, so each file in it passes the check an Artifact does and one that
    fails it is left out and named in the archive's note (ADR 0046).
    """
    if goal_service is None:
        return
    try:
        # Only the Run that wrote the goal's terminal COMPLETE revision archives the workspace;
        # follow-up turns in the same Session leave the already-archived completion alone.
        goal = await goal_service.written_by(
            owner_id=session.owner_id, session_id=session_id, run_id=session.run_id
        )
    except Exception:
        logger.warning(
            "Could not read the goal of run %s for its workspace archive",
            session.run_id,
            exc_info=True,
        )
        return
    if goal is None or goal.phase != GoalPhase.COMPLETE:
        return
    try:
        archive = await asyncio.to_thread(
            archive_carried_agentspace,
            bound.workspace,
            withheld=lambda name, data: is_protected_file(
                name,
                data,
                protected_digests=protected_digests,
                protected_index=protected_index() if protected_index else None,
            ),
        )
    except Exception:
        logger.warning(
            "Could not archive the completed goal workspace of run %s",
            session.run_id,
            exc_info=True,
        )
        return
    if archive is None:
        return
    relative_path = "workspace-snapshot.tar.gz"
    session.pending_publications.append(
        PendingPublication(
            resource_id=artifact_resource_id(relative_path),
            reference_kind="published_artifact",
            filename=relative_path,
            mime_type="application/gzip",
            content=archive,
            session_id=session_id,
            relative_path=relative_path,
            presentation="download",
            label="Completed goal workspace",
        )
    )
