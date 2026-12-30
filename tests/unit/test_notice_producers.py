# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""What the core producers tell through the sink, and that none of them can be failed by it (ADR 0042).

The Schedule that the look pauses is in ``test_schedule_firing.py``; here are the rest: the owner's
resume and delete, a goal a write leaves blocked, a Connection whose refresh found its sign-in
gone, the Model Bindings state, and the upkeep that reconciles them all from durable state.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast

from dlightrag.agent_modules.goals.goal import Goal, GoalPhase
from dlightrag.application.access.control import AllowAllAccessControl
from dlightrag.application.access.principal import UserContext, owner_id_from_user
from dlightrag.application.answer.continuation.goal_notices import BlockedGoal, NoticingGoalStore
from dlightrag.application.config.sections import SchedulesSettings
from dlightrag.application.connections.models import (
    ConnectionsError,
    NeedsAuthorization,
    RefreshClaim,
    StoredConnection,
)
from dlightrag.application.connections.policy import ConnectionPolicy
from dlightrag.application.connections.service import Connections
from dlightrag.application.health import ApplicationHealth
from dlightrag.application.model_connections.notices import ModelsNotices
from dlightrag.application.notices.core_types import (
    CONNECTION_NEEDS_AUTHORIZATION,
    GOAL_BLOCKED,
    GOAL_COMPLETED,
    MODELS_EMBEDDING_MISMATCH,
    MODELS_UNAVAILABLE,
    SCHEDULE_CHECK_CAPPED,
    SCHEDULE_CHECK_PAUSED,
    SCHEDULE_CHECK_SET,
    SCHEDULE_FIRE_FAILED,
    SCHEDULE_PAUSED,
    SCHEDULE_UNCONFIRMED,
    core_registry,
)
from dlightrag.application.notices.model import DEPLOYMENT, Audience, Severity, TargetKind
from dlightrag.application.notices.settings import NoticesSettings
from dlightrag.application.notices.upkeep import NoticeUpkeep
from dlightrag.application.schedules.model import ScheduleState
from dlightrag.application.schedules.service import ScheduleService
from dlightrag.engine.credential_cipher import CredentialCipher
from tests.support.goals import FakeGoalStore
from tests.support.notices import RecordingSink
from tests.support.schedules import Clock, FakeScheduleStore

NOW = datetime(2026, 12, 7, 10, 0, 20, tzinfo=UTC)
DAVE = UserContext(user_id="dave", auth_mode="jwt", claims={"iss": "https://issuer"})
OWNER = owner_id_from_user(DAVE)
AUDIENCE = Audience.owned_by(OWNER)


async def _notice_settings() -> NoticesSettings:
    return NoticesSettings()


# -- Schedules the owner resumes or deletes -------------------------------------------------


def _schedules(sink: RecordingSink) -> tuple[ScheduleService, FakeScheduleStore]:
    clock = Clock(NOW)
    store = FakeScheduleStore(clock)
    service = ScheduleService(
        store=store,
        firer=cast(Any, None),
        settings=SchedulesSettings(),
        clock=clock,
        notices=sink,
    )
    return service, store


async def _paused_by_platform(service: ScheduleService, store: FakeScheduleStore) -> Any:
    schedule = await service.create(
        DAVE,
        name="Weekly review",
        prompt="Summarize the week.",
        workspaces=["alpha"],
        zone="UTC",
        cron="0 8 * * 1",
    )
    await store.pause(OWNER, schedule.schedule_id, reason="it failed three times in a row")
    return schedule


async def test_resuming_a_schedule_resolves_its_paused_notice() -> None:
    sink = RecordingSink()
    service, store = _schedules(sink)
    schedule = await _paused_by_platform(service, store)

    await service.resume(DAVE, schedule.schedule_id)

    # Whichever of its two pause Notices (runs, or the check command) it had, it has no more.
    assert sink.resolved == [
        (AUDIENCE, SCHEDULE_PAUSED.key(schedule.schedule_id)),
        (AUDIENCE, SCHEDULE_CHECK_PAUSED.key(schedule.schedule_id)),
        # Resuming is the owner confirming who the Schedule acts as: what asked them to is over.
        (AUDIENCE, SCHEDULE_UNCONFIRMED.key(schedule.schedule_id)),
    ]


async def test_resuming_one_that_is_not_paused_resolves_nothing() -> None:
    sink = RecordingSink()
    service, store = _schedules(sink)
    schedule = await _paused_by_platform(service, store)
    await service.resume(DAVE, schedule.schedule_id)
    sink.resolved.clear()

    await service.resume(DAVE, schedule.schedule_id)

    assert sink.resolved == []


async def test_deleting_a_schedule_resolves_what_it_told_and_a_missing_one_resolves_nothing() -> (
    None
):
    sink = RecordingSink()
    service, store = _schedules(sink)
    schedule = await _paused_by_platform(service, store)

    assert await service.delete(DAVE, schedule.schedule_id)
    assert not await service.delete(DAVE, schedule.schedule_id)

    assert sink.resolved == [
        (AUDIENCE, SCHEDULE_PAUSED.key(schedule.schedule_id)),
        (AUDIENCE, SCHEDULE_CHECK_PAUSED.key(schedule.schedule_id)),
        (AUDIENCE, SCHEDULE_FIRE_FAILED.key(schedule.schedule_id)),
        (AUDIENCE, SCHEDULE_UNCONFIRMED.key(schedule.schedule_id)),
        (AUDIENCE, SCHEDULE_CHECK_SET.key(schedule.schedule_id)),
        (AUDIENCE, SCHEDULE_CHECK_CAPPED.key(schedule.schedule_id)),
    ]
    from dlightrag.application.notices.model import TargetKind

    assert sink.resolved_targets == [(AUDIENCE, TargetKind.SCHEDULE, (schedule.schedule_id,))]


async def test_deleting_a_schedule_canonicalizes_uppercase_uuid_for_notice_resolution() -> None:
    import uuid
    from unittest.mock import AsyncMock

    from dlightrag.application.notices.model import TargetKind

    sink = RecordingSink()
    store = AsyncMock()
    store.delete.return_value = True
    service = ScheduleService(
        store=store,
        firer=cast(Any, None),
        settings=SchedulesSettings(),
        clock=Clock(NOW),
        notices=sink,
    )
    canonical = str(uuid.uuid7())
    assert await service.delete(DAVE, canonical.upper()) is True
    assert sink.resolved_targets == [(AUDIENCE, TargetKind.SCHEDULE, (canonical,))]
    assert (AUDIENCE, SCHEDULE_PAUSED.key(canonical)) in sink.resolved


async def test_a_sink_that_cannot_resolve_never_fails_a_resume_or_a_delete() -> None:
    service, store = _schedules(RecordingSink(fails=True))
    schedule = await _paused_by_platform(service, store)

    resumed = await service.resume(DAVE, schedule.schedule_id)
    assert resumed is not None and resumed.state is ScheduleState.ACTIVE
    assert await service.delete(DAVE, schedule.schedule_id)


async def test_reconciling_tells_every_schedule_the_platform_paused_and_no_other() -> None:
    sink = RecordingSink()
    service, store = _schedules(sink)
    platform = await _paused_by_platform(service, store)
    owners = await service.create(
        DAVE, name="Mine", prompt="p", workspaces=["alpha"], zone="UTC", cron="0 9 * * 1"
    )
    await store.pause(OWNER, owners.schedule_id, reason=None)  # the owner's own pause

    await service.reconcile_notices()

    # One reconciliation for each of the two pause types, each stating only its own.
    assert [name for name, _ in sink.reconciled] == [
        SCHEDULE_PAUSED.name,
        SCHEDULE_CHECK_PAUSED.name,
    ]
    (_, paused), (_, check_paused) = sink.reconciled
    assert [draft.key for draft in paused] == [SCHEDULE_PAUSED.key(platform.schedule_id)]
    assert check_paused == []
    assert store.schedules[platform.schedule_id].state is ScheduleState.PAUSED


# -- goals a write leaves blocked ------------------------------------------------------------

SESSION = "session-1"


def _goal(
    phase: GoalPhase = GoalPhase.ACTIVE, *, goal_id: str = "goal-1", revision: int = 1
) -> Goal:
    return Goal(
        id=goal_id,
        revision=revision,
        objective="Ship the report",
        phase=phase,
        max_rounds=5,
        rounds_started=2,
        blocked_reason="needs a decision" if phase is GoalPhase.BLOCKED else None,
    )


class _Goals:
    """A goal store that also lists its blocked goals, as the PostgreSQL one does."""

    def __init__(self, sink: RecordingSink, conversations: dict[str, str] | None = None) -> None:
        self.rows = FakeGoalStore()
        self.conversations = conversations if conversations is not None else {SESSION: "chat-1"}
        self.store = NoticingGoalStore(
            cast(Any, self.rows),
            blocked=self,
            notices=sink,
            conversation_of=self._conversation_of,
        )

    async def _conversation_of(self, owner_id: str, session_id: str) -> str | None:
        assert owner_id == OWNER
        return self.conversations.get(session_id)

    async def list_blocked(self) -> tuple[BlockedGoal, ...]:
        return tuple(
            BlockedGoal(owner_id, session_id, goal)
            for (owner_id, session_id), goal in self.rows.rows.items()
            if goal.phase is GoalPhase.BLOCKED
        )


async def test_a_write_that_leaves_a_goal_blocked_raises_a_notice_pointing_at_its_conversation():
    sink = RecordingSink()
    goals = _Goals(sink)
    active = _goal()
    await goals.store.insert(owner_id=OWNER, session_id=SESSION, goal=active, run_id="r1")
    assert sink.raised == []

    await goals.store.replace(
        owner_id=OWNER,
        session_id=SESSION,
        previous=active,
        goal=replace(active, revision=2, phase=GoalPhase.BLOCKED, blocked_reason="why"),
        run_id="r1",
    )

    (raised,) = sink.raised
    assert raised.type == GOAL_BLOCKED.name
    assert raised.key == GOAL_BLOCKED.key("goal-1")
    assert raised.audience == AUDIENCE
    assert raised.severity is Severity.ACTION
    assert raised.target is not None
    assert (raised.target.kind, raised.target.ref) == (TargetKind.CONVERSATION, "chat-1")
    # The reason is read where the goal is; the Notice carries only counts.
    assert raised.params.model_dump() == {"rounds": 2, "max_rounds": 5}


async def test_a_write_that_completes_a_goal_raises_goal_completed_notice():
    sink = RecordingSink()
    goals = _Goals(sink)
    active = _goal()
    await goals.store.insert(owner_id=OWNER, session_id=SESSION, goal=active, run_id="r1")
    assert sink.raised == []

    completed = replace(active, revision=2, phase=GoalPhase.COMPLETE)
    await goals.store.replace(
        owner_id=OWNER,
        session_id=SESSION,
        previous=active,
        goal=completed,
        run_id="r2",
    )

    (raised,) = sink.raised
    assert raised.type == GOAL_COMPLETED.name
    assert raised.key == GOAL_COMPLETED.key("goal-1")
    assert raised.audience == AUDIENCE
    assert raised.severity is Severity.ACTION
    assert raised.target is not None
    assert (raised.target.kind, raised.target.ref) == (TargetKind.CONVERSATION, "chat-1")
    assert raised.params.model_dump() == {"rounds": 2, "max_rounds": 5}

    # Updating an already-complete goal does not emit a duplicate completion notice.
    sink.raised.clear()
    await goals.store.replace(
        owner_id=OWNER,
        session_id=SESSION,
        previous=completed,
        goal=replace(completed, revision=3),
        run_id="r3",
    )
    assert sink.raised == []


async def test_a_blocked_goal_that_is_resumed_cleared_or_replaced_resolves_its_notice():
    sink = RecordingSink()
    goals = _Goals(sink)
    blocked = _goal(GoalPhase.BLOCKED)
    key = (AUDIENCE, GOAL_BLOCKED.key("goal-1"))

    await goals.store.insert(owner_id=OWNER, session_id=SESSION, goal=blocked, run_id="r1")
    resumed = replace(blocked, revision=2, phase=GoalPhase.ACTIVE, blocked_reason=None)
    await goals.store.replace(
        owner_id=OWNER, session_id=SESSION, previous=blocked, goal=resumed, run_id="r1"
    )
    assert sink.resolved == [key]

    again = replace(resumed, revision=3, phase=GoalPhase.BLOCKED, blocked_reason="again")
    await goals.store.replace(
        owner_id=OWNER, session_id=SESSION, previous=resumed, goal=again, run_id="r1"
    )
    await goals.store.delete(owner_id=OWNER, session_id=SESSION, previous=again)
    assert sink.resolved == [key, key]


async def test_a_goal_that_stays_blocked_through_a_write_is_raised_again_not_resolved():
    sink = RecordingSink()
    goals = _Goals(sink)
    blocked = _goal(GoalPhase.BLOCKED)
    await goals.store.insert(owner_id=OWNER, session_id=SESSION, goal=blocked, run_id="r1")

    await goals.store.replace(
        owner_id=OWNER,
        session_id=SESSION,
        previous=blocked,
        goal=replace(blocked, revision=2, max_rounds=9),
        run_id="r1",
    )

    assert sink.resolved == []
    assert len(sink.raised) == 2


async def test_a_refused_write_tells_nobody():
    sink = RecordingSink()
    goals = _Goals(sink)
    blocked = _goal(GoalPhase.BLOCKED)
    await goals.store.insert(owner_id=OWNER, session_id=SESSION, goal=blocked, run_id="r1")
    sink.raised.clear()

    stale = await goals.store.replace(
        owner_id=OWNER,
        session_id=SESSION,
        previous=replace(blocked, revision=7),
        goal=replace(blocked, revision=8, phase=GoalPhase.ACTIVE, blocked_reason=None),
        run_id="r1",
    )

    assert stale is None
    assert sink.raised == [] and sink.resolved == []


async def test_a_sink_or_lookup_that_fails_never_changes_the_goal_write():
    sink = RecordingSink(fails=True)
    goals = _Goals(sink)
    blocked = _goal(GoalPhase.BLOCKED)

    written = await goals.store.insert(
        owner_id=OWNER, session_id=SESSION, goal=blocked, run_id="r1"
    )

    assert written == blocked
    assert await goals.store.load(owner_id=OWNER, session_id=SESSION) == blocked

    async def broken(owner_id: str, session_id: str) -> str | None:
        raise RuntimeError("the database went away")

    quiet = NoticingGoalStore(
        cast(Any, FakeGoalStore()),
        blocked=goals,
        notices=RecordingSink(),
        conversation_of=broken,
    )
    assert await quiet.insert(owner_id=OWNER, session_id=SESSION, goal=blocked, run_id="r1")


async def test_the_store_that_tells_the_owner_still_answers_who_wrote_a_goal():
    goals = _Goals(RecordingSink())
    goal = _goal()
    await goals.store.insert(owner_id=OWNER, session_id=SESSION, goal=goal, run_id="r1")

    assert (
        await goals.store.load_written_by(owner_id=OWNER, session_id=SESSION, run_id="r1") == goal
    )
    assert (
        await goals.store.load_written_by(owner_id=OWNER, session_id=SESSION, run_id="r2") is None
    )


async def test_a_goal_with_no_conversation_has_nowhere_to_point_and_is_not_raised():
    sink = RecordingSink()
    goals = _Goals(sink, conversations={})

    await goals.store.insert(
        owner_id=OWNER, session_id=SESSION, goal=_goal(GoalPhase.BLOCKED), run_id="r1"
    )

    assert sink.raised == []


async def test_reconciling_goals_tells_the_blocked_ones_with_their_conversations():
    sink = RecordingSink()
    goals = _Goals(sink, conversations={"s1": "chat-1", "s2": "chat-2"})
    await goals.rows.insert(
        owner_id=OWNER, session_id="s1", goal=_goal(GoalPhase.BLOCKED), run_id="r"
    )
    await goals.rows.insert(
        owner_id=OWNER, session_id="s2", goal=_goal(goal_id="goal-2"), run_id="r"
    )
    await goals.rows.insert(
        owner_id=OWNER, session_id="gone", goal=_goal(GoalPhase.BLOCKED, goal_id="g3"), run_id="r"
    )

    await goals.store.reconcile_notices()

    ((notice_type, drafts),) = sink.reconciled
    assert notice_type == GOAL_BLOCKED.name
    assert [draft.key for draft in drafts] == [GOAL_BLOCKED.key("goal-1")]


# -- Connections whose sign-in no longer works ----------------------------------------------


class _ConnectionStore:
    def __init__(self, waiting: tuple[NeedsAuthorization, ...] = ()) -> None:
        self.waiting = waiting
        self.published = True

    async def publish(self, **_: Any) -> bool:
        return self.published

    async def needs_authorization(self) -> tuple[NeedsAuthorization, ...]:
        return self.waiting


def _connection() -> StoredConnection:
    return StoredConnection(
        owner_id=OWNER,
        connection_id="c" * 32,
        revision=1,
        label="Notion",
        endpoint="https://mcp.example.com",
        enabled=True,
        activation_epoch=1,
        generation=1,
        grant_id=None,
        status="ready",
        catalogue=(),
        catalogue_created_at=None,
        last_error_kind=None,
    )


def _connections(
    sink: RecordingSink, store: _ConnectionStore, *, discovery_error: ConnectionsError | None
) -> Connections:
    connections = Connections(
        store=cast(Any, store),
        mcp=cast(Any, None),
        cipher=CredentialCipher(None),
        policy=ConnectionPolicy(),
        notices=sink,
    )

    async def discover(*_: Any, **__: Any) -> Any:
        if discovery_error is not None:
            raise discovery_error
        return (), None

    connections._discover = discover  # type: ignore[method-assign]
    return connections


def _claim() -> RefreshClaim:
    return RefreshClaim(_connection(), "worker", 1)


async def test_a_refresh_that_finds_the_sign_in_rejected_raises_a_notice_for_the_owner():
    sink = RecordingSink()
    connections = _connections(
        sink, _ConnectionStore(), discovery_error=ConnectionsError("unauthorized", 401)
    )

    await connections._refresh(_claim())

    (raised,) = sink.raised
    assert raised.type == CONNECTION_NEEDS_AUTHORIZATION.name
    assert raised.key == CONNECTION_NEEDS_AUTHORIZATION.key("c" * 32)
    assert raised.audience == AUDIENCE
    assert raised.params.model_dump() == {"label": "Notion"}
    assert raised.target is not None and raised.target.ref == "connections"


async def test_a_disabled_connection_raises_no_notice_and_an_open_one_is_resolved():
    """Disabling is the owner's choice: a refresh that began before it was made says nothing."""
    sink = RecordingSink()
    connections = _connections(
        sink, _ConnectionStore(), discovery_error=ConnectionsError("unauthorized", 401)
    )

    await connections._refresh(RefreshClaim(replace(_connection(), enabled=False), "worker", 1))

    assert sink.raised == []
    assert sink.resolved == [(AUDIENCE, CONNECTION_NEEDS_AUTHORIZATION.key("c" * 32))]


async def test_a_refresh_that_works_again_resolves_it_and_any_other_failure_does_not_raise_it():
    sink = RecordingSink()
    ready = _connections(sink, _ConnectionStore(), discovery_error=None)
    await ready._refresh(_claim())
    assert sink.resolved == [(AUDIENCE, CONNECTION_NEEDS_AUTHORIZATION.key("c" * 32))]

    other = RecordingSink()
    unreachable = _connections(
        other, _ConnectionStore(), discovery_error=ConnectionsError("unavailable", 503)
    )
    await unreachable._refresh(_claim())
    assert other.raised == []


async def test_a_refresh_whose_publication_was_lost_says_nothing():
    sink = RecordingSink()
    store = _ConnectionStore()
    store.published = False
    connections = _connections(sink, store, discovery_error=ConnectionsError("unauthorized", 401))

    await connections._refresh(_claim())

    assert sink.raised == [] and sink.resolved == []


async def test_a_sink_that_fails_never_fails_a_refresh():
    sink = RecordingSink(fails=True)
    connections = _connections(
        sink, _ConnectionStore(), discovery_error=ConnectionsError("unauthorized", 401)
    )

    await connections._refresh(_claim())


async def test_reconciling_connections_tells_each_one_that_needs_authorization():
    sink = RecordingSink()
    waiting = (
        NeedsAuthorization(OWNER, "a" * 32, "Notion"),
        NeedsAuthorization(OWNER, "b" * 32, "Linear"),
    )
    connections = _connections(sink, _ConnectionStore(waiting), discovery_error=None)

    await connections.reconcile_notices()

    ((notice_type, drafts),) = sink.reconciled
    assert notice_type == CONNECTION_NEEDS_AUTHORIZATION.name
    assert [draft.params.model_dump()["label"] for draft in drafts] == ["Notion", "Linear"]


# -- the Model Bindings ---------------------------------------------------------------------


def _models(health: ApplicationHealth, sink: RecordingSink) -> ModelsNotices:
    return ModelsNotices(health=health, notices=sink)


def _health() -> ApplicationHealth:
    return ApplicationHealth(readiness_probe=None)


async def test_models_that_cannot_serve_raise_an_alert_and_an_unconfigured_deployment_an_action():
    health, sink = _health(), RecordingSink()
    models = _models(health, sink)

    await models.reconcile()  # a deployment with no head yet
    health.set_model_bindings_head("unreadable", None)
    await models.reconcile()

    (_, unconfigured_drafts), (_, unreadable_drafts) = sink.reconciled
    (unconfigured,), (unreadable,) = unconfigured_drafts, unreadable_drafts
    assert (unconfigured.type, unconfigured.severity) == (MODELS_UNAVAILABLE.name, Severity.ACTION)
    assert unreadable.severity is Severity.ALERT
    assert unreadable.params.model_dump() == {"state": "unreadable"}
    assert unreadable.audience == DEPLOYMENT
    assert unreadable.target is not None and unreadable.target.ref == "models"


async def test_models_that_can_serve_say_there_is_nothing_to_tell():
    health, sink = _health(), RecordingSink()
    health.set_model_bindings_head("ready", "rev-1")

    await _models(health, sink).reconcile()

    assert sink.reconciled == [(MODELS_UNAVAILABLE.name, [])]


async def test_what_only_this_process_sees_is_not_in_what_the_head_says():
    """A corpus its embedding cannot serve, and a seed that failed here, are this process's
    findings: reconciling from the head must not state them, nor deny them."""
    health, sink = _health(), RecordingSink()
    health.set_model_bindings_head("ready", "rev-1")
    health.mark_embedding_mismatch("default")

    await _models(health, sink).reconcile()

    assert sink.reconciled == [(MODELS_UNAVAILABLE.name, [])]
    assert health.models_state == "embedding_mismatch"


async def test_a_corpus_the_embedding_cannot_serve_is_raised_where_it_is_found_and_resolved_where_built():
    health, sink = _health(), RecordingSink()
    models = _models(health, sink)

    await models.embedding_mismatch("sales")
    await models.embedding_cleared("sales")

    (raised,) = sink.raised
    assert (raised.type, raised.severity) == (MODELS_EMBEDDING_MISMATCH.name, Severity.ALERT)
    assert raised.key == MODELS_EMBEDDING_MISMATCH.key("sales")
    assert raised.params.model_dump() == {"workspace": "sales"}
    assert raised.audience == DEPLOYMENT
    assert sink.resolved == [(DEPLOYMENT, MODELS_EMBEDDING_MISMATCH.key("sales"))]
    assert sink.reconciled == [], "no pass of any process ends what only a build can end"


async def test_a_sink_that_fails_never_fails_the_build_that_found_a_corpus_unservable():
    models = _models(_health(), RecordingSink(fails=True))

    await models.embedding_mismatch("sales")
    await models.embedding_cleared("sales")


async def test_two_processes_one_that_saw_a_mismatch_and_one_that_did_not_agree_on_the_notices():
    """The first finds a corpus unservable; the second, whose own reading of the head is `ready`,
    reconciles every hour. Its pass states the head and nothing else, so the first's notice stays."""
    from dlightrag.application.notices.service import Notices
    from tests.support.notices import FakeNoticeStore

    clock = Clock(NOW)
    store = FakeNoticeStore(clock)

    def process() -> tuple[ApplicationHealth, ModelsNotices]:
        health = _health()
        health.set_model_bindings_head("ready", "rev-1")
        shared = Notices(
            store=store,
            registry=core_registry(),
            access=AllowAllAccessControl(),
            settings=_notice_settings,
        )
        return health, ModelsNotices(health=health, notices=shared)

    _, finder = process()
    _, other = process()
    await finder.embedding_mismatch("sales")
    clock.advance(minutes=1)

    await other.reconcile()
    clock.advance(minutes=1)
    await finder.reconcile()

    (notice,) = store.notices.values()
    assert notice.type == MODELS_EMBEDDING_MISMATCH.name
    assert notice.is_open

    await other.embedding_cleared("sales")  # any process that builds the workspace ends it

    assert not store.notices[notice.notice_id].is_open


async def test_the_head_changing_during_start_up_is_left_to_the_first_upkeep_pass():
    health, sink = _health(), RecordingSink()
    models = _models(health, sink)

    await models.head_changed()
    assert sink.reconciled == []

    health.mark_ready()
    health.set_model_bindings_head("unreadable", None)
    await models.head_changed()
    assert len(sink.reconciled) == 1


# -- the upkeep -----------------------------------------------------------------------------


async def test_the_upkeep_reconciles_every_producer_and_one_that_fails_costs_only_its_own():
    from dlightrag.application.notices.service import Notices
    from tests.support.notices import FakeNoticeStore

    ran: list[str] = []

    async def fine() -> None:
        ran.append("fine")

    async def broken() -> None:
        ran.append("broken")
        raise RuntimeError("cannot read its state")

    async def also_fine() -> None:
        ran.append("also fine")

    class Swept(Notices):
        swept = 0

        async def sweep(self) -> None:
            ran.append("sweep")

    notices = Swept(
        store=FakeNoticeStore(Clock(NOW)),
        registry=cast(Any, None),
        access=cast(Any, None),
        settings=cast(Any, None),
    )
    upkeep = NoticeUpkeep(
        notices=notices, producers={"one": fine, "two": broken, "three": also_fine}
    )

    await upkeep.run()

    assert ran == ["fine", "broken", "also fine", "sweep"]
